// SPDX-License-Identifier: Apache-2.0
#![allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]

//! Naive pure-Rust reference implementation of the Muse-Glimmer text forward
//! formulas from `modeling_muse_glimmer.py`, matching the reference backend's
//! f64 accumulation / f32 boundary behavior closely enough for tight e2e
//! logits comparisons.

use std::collections::BTreeMap;

use kestrel_model_glimmer::{GlimmerConfig, GlimmerTextConfig, LayerType, model_tensor_specs};

use super::TensorData;

struct NaiveLayer {
    input_layernorm: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    pre_feedforward_layernorm: Vec<f32>,
    post_feedforward_layernorm: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    attn_gate_proj: Vec<f32>,
    mlp_gate_up: Vec<f32>,
    mlp_down: Vec<f32>,
}

pub struct NaiveModel {
    config: GlimmerTextConfig,
    embed: Vec<f32>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    layers: Vec<NaiveLayer>,
}

impl NaiveModel {
    pub fn from_raw_weights(
        config: &GlimmerConfig,
        weights: &BTreeMap<String, TensorData>,
    ) -> Self {
        let text = config.text.clone();
        let specs = model_tensor_specs(&text);
        let embed = values_of(weights, &specs.embed.name);
        let final_norm = values_of(weights, &specs.final_norm.name);
        let lm_head = values_of(weights, &specs.lm_head.name);
        let mut layers = Vec::with_capacity(specs.layers.len());
        for layer in &specs.layers {
            let gate = values_of(weights, &layer.mlp_gate_proj.name);
            let up = values_of(weights, &layer.mlp_up_proj.name);
            let mut mlp_gate_up = Vec::with_capacity(gate.len() + up.len());
            mlp_gate_up.extend_from_slice(&gate);
            mlp_gate_up.extend_from_slice(&up);
            layers.push(NaiveLayer {
                input_layernorm: centered(values_of(weights, &layer.input_layernorm.name)),
                post_attention_layernorm: centered(values_of(
                    weights,
                    &layer.post_attention_layernorm.name,
                )),
                pre_feedforward_layernorm: centered(values_of(
                    weights,
                    &layer.pre_feedforward_layernorm.name,
                )),
                post_feedforward_layernorm: centered(values_of(
                    weights,
                    &layer.post_feedforward_layernorm.name,
                )),
                q_proj: values_of(weights, &layer.q_proj.name),
                k_proj: values_of(weights, &layer.k_proj.name),
                v_proj: values_of(weights, &layer.v_proj.name),
                o_proj: values_of(weights, &layer.o_proj.name),
                attn_gate_proj: values_of(weights, &layer.attn_gate_proj.name),
                mlp_gate_up,
                mlp_down: values_of(weights, &layer.mlp_down_proj.name),
            });
        }
        Self {
            config: text,
            embed,
            final_norm,
            lm_head,
            layers,
        }
    }

    pub fn logits(&self, tokens: &[u32]) -> Vec<f32> {
        self.logits_with_media(tokens, &[], &[])
    }

    /// Computes full-sequence logits with projected vision rows replacing the
    /// normalized embeddings at `media_positions` (matching the official
    /// masked-scatter injection point).
    pub fn logits_with_media(
        &self,
        tokens: &[u32],
        media_positions: &[u32],
        media_rows: &[Vec<f32>],
    ) -> Vec<f32> {
        assert_eq!(media_positions.len(), media_rows.len());
        let config = &self.config;
        let tokens_len = tokens.len();
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let head_dim = config.head_dim;
        let num_q_heads = config.num_attention_heads;
        let num_kv_heads = config.num_key_value_heads;
        let group = num_q_heads / num_kv_heads;
        let vocab = config.vocab_size;

        let mut hidden_states = vec![0.0f32; tokens_len * hidden];
        let ones = vec![1.0f32; hidden];
        for (sequence_index, &token) in tokens.iter().enumerate() {
            let slot = &mut hidden_states[sequence_index * hidden..(sequence_index + 1) * hidden];
            if let Some(row_index) = media_positions
                .iter()
                .position(|&position| position as usize == sequence_index)
            {
                let row = &media_rows[row_index];
                assert_eq!(row.len(), hidden, "media row width");
                slot.copy_from_slice(row);
                continue;
            }
            let token_index = token as usize;
            assert!(token_index < vocab, "token {token} outside vocab {vocab}");
            let row = &self.embed[token_index * hidden..(token_index + 1) * hidden];
            let normed = rms_norm(row, &ones, config.rms_norm_eps);
            slot.copy_from_slice(&normed);
        }

        for (layer_index, layer) in self.layers.iter().enumerate() {
            let input_norm = rms_norm_matrix(
                &hidden_states,
                tokens_len,
                hidden,
                &layer.input_layernorm,
                config.rms_norm_eps,
            );
            let mut q = gemm(&input_norm, &layer.q_proj, tokens_len, hidden, q_dim);
            let mut k = gemm(&input_norm, &layer.k_proj, tokens_len, hidden, kv_dim);
            let v = gemm(&input_norm, &layer.v_proj, tokens_len, hidden, kv_dim);
            let gate = gemm(
                &input_norm,
                &layer.attn_gate_proj,
                tokens_len,
                hidden,
                q_dim,
            );
            let q_norm_weight = vec![config.qk_scale_factor; head_dim];
            let k_norm_weight = vec![1.0f32; head_dim];
            for token in 0..tokens_len {
                for head in 0..num_q_heads {
                    let base = token * q_dim + head * head_dim;
                    let normed = rms_norm(
                        &q[base..base + head_dim],
                        &q_norm_weight,
                        config.rms_norm_eps,
                    );
                    q[base..base + head_dim].copy_from_slice(&normed);
                }
                for head in 0..num_kv_heads {
                    let base = token * kv_dim + head * head_dim;
                    let normed = rms_norm(
                        &k[base..base + head_dim],
                        &k_norm_weight,
                        config.rms_norm_eps,
                    );
                    k[base..base + head_dim].copy_from_slice(&normed);
                }
            }
            let rope_theta = config.layer_rope_theta[layer_index];
            if rope_theta > 0.0 {
                apply_rope_in_place(&mut q, tokens_len, num_q_heads, head_dim, rope_theta);
                apply_rope_in_place(&mut k, tokens_len, num_kv_heads, head_dim, rope_theta);
            }
            let sliding = config.layer_types[layer_index] == LayerType::SlidingAttention;
            let window = config.sliding_window.unwrap_or(0);
            let scale = (head_dim as f32).powf(-0.5);
            let mut attn_out = vec![0.0f32; tokens_len * q_dim];
            for token in 0..tokens_len {
                for head in 0..num_q_heads {
                    let kv_head = head / group;
                    let q_base = token * q_dim + head * head_dim;
                    let lower = if sliding {
                        (token + 1).saturating_sub(window)
                    } else {
                        0
                    };
                    let count = token + 1 - lower;
                    let mut scores = Vec::with_capacity(count);
                    for key_pos in lower..=token {
                        let k_base = key_pos * kv_dim + kv_head * head_dim;
                        let mut dot = 0.0f64;
                        for dim in 0..head_dim {
                            dot += f64::from(q[q_base + dim]) * f64::from(k[k_base + dim]);
                        }
                        scores.push(dot * f64::from(scale));
                    }
                    let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mut weights = Vec::with_capacity(count);
                    let mut sum = 0.0f64;
                    for score in scores {
                        let weight = (score - max_score).exp();
                        weights.push(weight);
                        sum += weight;
                    }
                    let mut accum = vec![0.0f64; head_dim];
                    for (offset, weight) in weights.iter().enumerate() {
                        let value_pos = lower + offset;
                        let v_base = value_pos * kv_dim + kv_head * head_dim;
                        let weight = weight / sum;
                        for dim in 0..head_dim {
                            accum[dim] += weight * f64::from(v[v_base + dim]);
                        }
                    }
                    let out_base = token * q_dim + head * head_dim;
                    for dim in 0..head_dim {
                        attn_out[out_base + dim] = accum[dim] as f32;
                    }
                }
            }
            let mut gated = vec![0.0f32; tokens_len * q_dim];
            for index in 0..attn_out.len() {
                let gate_value = f64::from(gate[index]);
                let sigmoid = (1.0 / (1.0 + (-gate_value).exp())) as f32;
                gated[index] = attn_out[index] * sigmoid;
            }
            let projected = gemm(&gated, &layer.o_proj, tokens_len, q_dim, hidden);
            let post_attn = rms_norm_matrix(
                &projected,
                tokens_len,
                hidden,
                &layer.post_attention_layernorm,
                config.post_norm_eps,
            );
            for index in 0..hidden_states.len() {
                hidden_states[index] += post_attn[index];
            }
            let pre_ffn = rms_norm_matrix(
                &hidden_states,
                tokens_len,
                hidden,
                &layer.pre_feedforward_layernorm,
                config.rms_norm_eps,
            );
            let gate_up = gemm(
                &pre_ffn,
                &layer.mlp_gate_up,
                tokens_len,
                hidden,
                intermediate * 2,
            );
            let mut mlp_mid = vec![0.0f32; tokens_len * intermediate];
            for token in 0..tokens_len {
                let row = &gate_up[token * intermediate * 2..(token + 1) * intermediate * 2];
                for index in 0..intermediate {
                    let gate_value = f64::from(row[index]);
                    let silu = gate_value / (1.0 + (-gate_value).exp());
                    mlp_mid[token * intermediate + index] =
                        (silu * f64::from(row[intermediate + index])) as f32;
                }
            }
            let down = gemm(&mlp_mid, &layer.mlp_down, tokens_len, intermediate, hidden);
            let post_ffn = rms_norm_matrix(
                &down,
                tokens_len,
                hidden,
                &layer.post_feedforward_layernorm,
                config.post_norm_eps,
            );
            for index in 0..hidden_states.len() {
                hidden_states[index] += post_ffn[index];
            }
        }
        let last_start = (tokens_len - 1) * hidden;
        let last_hidden = rms_norm(
            &hidden_states[last_start..tokens_len * hidden],
            &self.final_norm,
            config.rms_norm_eps,
        );
        let mut logits = gemm(&last_hidden, &self.lm_head, 1, hidden, vocab);
        let multiplier = f64::from(config.output_multiplier);
        let cap = f64::from(config.final_logit_softcapping);
        for logit in &mut logits {
            let scaled = f64::from(*logit) * multiplier / cap;
            *logit = (cap * scaled.tanh()) as f32;
        }
        logits
    }

    pub fn greedy(&self, prompt: &[u32], max_new_tokens: usize) -> Vec<u32> {
        self.greedy_with_media(prompt, &[], &[], max_new_tokens)
    }

    pub fn greedy_with_media(
        &self,
        prompt: &[u32],
        media_positions: &[u32],
        media_rows: &[Vec<f32>],
        max_new_tokens: usize,
    ) -> Vec<u32> {
        let mut tokens = prompt.to_vec();
        let mut output = Vec::with_capacity(max_new_tokens);
        for _ in 0..max_new_tokens {
            let logits = self.logits_with_media(&tokens, media_positions, media_rows);
            let mut best = 0u32;
            let mut best_value = f32::NEG_INFINITY;
            let mut found = false;
            for (index, &value) in logits.iter().enumerate() {
                if value.is_nan() {
                    continue;
                }
                if !found || value > best_value {
                    best_value = value;
                    best = index as u32;
                    found = true;
                }
            }
            tokens.push(best);
            output.push(best);
        }
        output
    }
}

fn values_of(weights: &BTreeMap<String, TensorData>, name: &str) -> Vec<f32> {
    weights
        .get(name)
        .unwrap_or_else(|| panic!("missing naive weight tensor {name}"))
        .values
        .clone()
}

fn centered(mut values: Vec<f32>) -> Vec<f32> {
    for value in &mut values {
        *value += 1.0;
    }
    values
}

fn rms_norm(input: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let len = input.len();
    assert_eq!(len, weight.len(), "rms_norm weight length");
    let sum: f64 = input
        .iter()
        .map(|&value| {
            let value = f64::from(value);
            value * value
        })
        .sum();
    let inv = 1.0 / (sum / len as f64 + f64::from(eps)).sqrt();
    input
        .iter()
        .zip(weight.iter())
        .map(|(&value, &weight)| (f64::from(value) * inv * f64::from(weight)) as f32)
        .collect()
}

fn rms_norm_matrix(
    input: &[f32],
    rows: usize,
    hidden: usize,
    weight: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut output = Vec::with_capacity(rows * hidden);
    for row in 0..rows {
        let normed = rms_norm(&input[row * hidden..(row + 1) * hidden], weight, eps);
        output.extend_from_slice(&normed);
    }
    output
}

fn gemm(
    input: &[f32],
    weight: &[f32],
    rows: usize,
    input_width: usize,
    output_width: usize,
) -> Vec<f32> {
    assert_eq!(weight.len(), output_width * input_width);
    let mut output = vec![0.0f32; rows * output_width];
    for row in 0..rows {
        let input_row = &input[row * input_width..(row + 1) * input_width];
        for col in 0..output_width {
            let weight_row = &weight[col * input_width..(col + 1) * input_width];
            let mut sum = 0.0f64;
            for index in 0..input_width {
                sum += f64::from(input_row[index]) * f64::from(weight_row[index]);
            }
            output[row * output_width + col] = sum as f32;
        }
    }
    output
}

fn apply_rope_in_place(
    values: &mut [f32],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    theta: f64,
) {
    let half = head_dim / 2;
    let mut inv_freq = Vec::with_capacity(half);
    for index in 0..half {
        let exponent = -2.0 * index as f64 / head_dim as f64;
        inv_freq.push(theta.powf(exponent));
    }
    for token in 0..tokens {
        for head in 0..heads {
            let base = token * heads * head_dim + head * head_dim;
            for pair in 0..half {
                let angle = token as f64 * inv_freq[pair];
                let cos = f64::from(angle.cos() as f32);
                let sin = f64::from(angle.sin() as f32);
                let first = f64::from(values[base + pair]);
                let second = f64::from(values[base + pair + half]);
                values[base + pair] = (first * cos - second * sin) as f32;
                values[base + pair + half] = (second * cos + first * sin) as f32;
            }
        }
    }
}
