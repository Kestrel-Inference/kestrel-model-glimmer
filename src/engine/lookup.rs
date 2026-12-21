// SPDX-License-Identifier: Apache-2.0

//! Greedy prompt lookup. Proposals only come from this request. The
//! target scores every proposed token before it can reach the client.
use super::{EngineError, GlimmerEngine};

impl GlimmerEngine {
    pub(crate) fn load_lookup_vocabulary(
        &mut self,
        dir: &std::path::Path,
    ) -> Result<(), EngineError> {
        let tokenizer = kestrel_chat::tokenizer::TokenizerWrapper::load(dir)
            .map_err(|e| EngineError::InvalidArgument(format!("prompt lookup tokenizer: {e}")))?;
        self.numbers = Numbers::from_lookup(|s| tokenizer.token_id(s));
        Ok(())
    }

    /// Enable target-verified continuation of repeated token sequences.
    pub fn enable_prompt_lookup(&mut self, tokens: usize) -> Result<(), EngineError> {
        if tokens == 0
            || tokens >= self.prefill_chunk_tokens.min(self.plan.max_context)
            || self.draft.is_some()
        {
            return Err(EngineError::InvalidArgument("promptLookupTokens requires a positive count below the chunk and context limits and no DFlash2 sidecar".into()));
        }
        self.before_swap()?;
        self.model
            .allocate_verify_logits(&self.context, tokens + 1)?;
        self.lookup_tokens = tokens;
        Ok(())
    }
}

/// Prefer the longest matching suffix, then the longest available continuation.
/// A match can overlap the suffix (periodic input). Never cross the known
/// history boundary when taking the continuation.
pub(super) fn continuation(history: &[u32], anchor: u32, limit: usize) -> &[u32] {
    let history = &history[history.len().saturating_sub(8192)..];
    if limit == 0 || history.len() < 6 {
        return &[];
    }
    let mut best = 0;
    let mut start = 0;
    for end in (2..history.len() - 1).rev() {
        if history[end] != anchor {
            continue;
        }
        let matched = history[..end]
            .iter()
            .rev()
            .zip(history.iter().rev())
            .take(7)
            .take_while(|(a, b)| a == b)
            .count();
        let count = (history.len() - end - 1).min(limit);
        if matched >= 4
            && (matched > best || matched == best && count > limit.min(history.len() - start))
        {
            best = matched;
            start = end + 1;
            if matched == 7 && count == limit {
                break;
            }
        }
    }
    if best == 0 {
        return &[];
    }
    &history[start..history.len().min(start + limit)]
}

/// Only infer counters for decimal tokens confirmed by the tokenizer.
/// A suffix match on arbitrary token IDs is never treated as arithmetic.
#[derive(Default)]
pub(super) struct Numbers {
    by_id: std::collections::HashMap<u32, (i64, usize)>,
    by_value: std::collections::HashMap<(i64, usize), u32>,
}

impl Numbers {
    pub(super) fn from_lookup(lookup: impl Fn(&str) -> Option<u32>) -> Self {
        let mut numbers = Self::default();
        for width in 1..=3 {
            for value in 0..[0, 10, 100, 1000][width] {
                if let Some(id) = lookup(&format!("{value:0width$}")) {
                    numbers.by_id.insert(id, (value, width));
                    numbers.by_value.insert((value, width), id);
                }
            }
        }
        numbers
    }

    fn predict(&self, ids: [u32; 3], round: i64) -> Option<u32> {
        let [a, b, c] = ids;
        if a == b && b == c {
            return Some(a);
        }
        let &(x, _) = self.by_id.get(&a)?;
        let &(y, _) = self.by_id.get(&b)?;
        let &(z, width) = self.by_id.get(&c)?;
        if x + z != 2 * y || x == y {
            return None;
        }
        let next = (z - y).checked_mul(round)?.checked_add(z)?;
        (width..=3).find_map(|digits| self.by_value.get(&(next, digits)).copied())
    }

    pub(super) fn extend(
        &self,
        history: &[u32],
        limit: usize,
        vocab: usize,
        out: &mut Vec<u32>,
    ) -> bool {
        let start = out.len();
        for width in 4..=(history.len() / 3).min(128) {
            let (first, rest) = history[history.len() - 3 * width..].split_at(width);
            let (middle, last) = rest.split_at(width);
            let column = |i: usize| [first[i], middle[i], last[i]];
            let mut changes = 0;
            let stable = (0..width).all(|i| {
                changes += usize::from(first[i] != middle[i]);
                changes <= width / 3 && self.predict(column(i), 1).is_some()
            });
            if !stable {
                continue;
            }
            for j in 0..limit {
                let Some(round) = i64::try_from(j / width + 1).ok() else {
                    break;
                };
                let Some(next) = self.predict(column(j % width), round) else {
                    break;
                };
                if next as usize >= vocab {
                    break;
                }
                out.push(next);
            }
            return out.len() > start;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::continuation;
    #[test]
    fn counters_use_decoded_digits_instead_of_token_id_order() {
        let table = super::Numbers::from_lookup(|s| match s {
            "08" => Some(42),
            "09" => Some(2),
            "10" => Some(19),
            "11" => Some(4),
            _ => None,
        });
        let mut out = vec![];
        let history = [7, 42, 3, 8, 7, 2, 3, 8, 7, 19, 3, 8];
        assert!(table.extend(&history, 4, 64, &mut out));
        assert_eq!(out, [7, 4, 3, 8]);
    }

    #[test]
    fn periodic_prediction_checks_stability_and_vocab() {
        let numbers =
            super::Numbers::from_lookup(|s| s.parse::<u32>().ok().filter(|v| v.to_string() == s));
        let rows = [7, 11, 4, 8, 7, 12, 4, 8, 7, 13, 4, 8];
        let mut out = vec![];
        assert!(numbers.extend(&rows, 8, 16, &mut out));
        assert_eq!(out, [7, 14, 4, 8, 7, 15, 4, 8]);
        out.clear();
        assert!(!numbers.extend(&rows[..8], 8, 16, &mut out));
        assert!(!numbers.extend(&[2, 3, 1, 9, 4, 5, 8, 3, 4, 5, 2, 3], 8, 16, &mut out));
        assert!(out.is_empty());
        assert!(numbers.extend(&rows, 8, 14, &mut out));
        assert_eq!(out, [7]);
    }

    #[test]
    fn matches_only_known_continuations() {
        assert_eq!(
            continuation(&[6, 7, 1, 2, 3, 4, 5, 6, 7, 1, 2], 3, 8),
            [4, 5, 6, 7, 1, 2]
        );
        assert_eq!(continuation(&[6, 7, 1, 2, 3, 4, 5, 6, 7, 1, 2], 3, 1), [4]);
        assert!(continuation(&[6, 7, 1, 2, 3, 4, 5, 6, 7, 1, 2], 6, 3).is_empty());
        assert!(continuation(&[1, 2], 3, 3).is_empty());
        assert_eq!(continuation(&[1; 60], 1, 12), [1; 12]);
    }
}
