// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Bounded host-memory multi-turn prefix cache for the Muse-Glimmer text
//! engine.
//!
//! The cache stores one host snapshot per session id:
//! - the exact processed token sequence (`tokens`) for prefix matching,
//! - for every full-attention layer, the raw K/V cache bytes of the logical
//!   blocks covering `[0..processed_len]` in logical block order (the host
//!   snapshot does not depend on physical block ids; capture reads each block
//!   from the sequence block table and restore writes each block to the freshly
//!   allocated physical block of the new sequence),
//! - for every sliding-attention layer, the raw sequence-0 ring K/V cache
//!   bytes (`R_blocks` blocks; the engine always runs its single active
//!   sequence at sequence index 0, so ring blocks `0..R_blocks-1` hold all
//!   history a sliding window can still attend to),
//! - the last forwarded logits row in the compute dtype.
//!
//! Dense compute-dtype caches and canonical quantized KV caches (int8/fp8/w4
//! raw UINT8 rows) are both copied byte-for-byte, so a hit restores exact
//! device state without numerical drift. All layer geometry and buffer byte
//! lengths are validated before capture and before restore; mismatches fail
//! closed.
//!
//! The cache is opt-in (`prefixCacheMb` / `KESTREL_PREFIX_CACHE_MB`, default 0
//! disables it). Host usage is bounded by the configured byte budget: every
//! snapshot is size-checked before capture, LRU victims are evicted before the
//! capture copy so cached entries plus an in-flight snapshot never exceed the
//! budget, and oversized snapshots are skipped (a cache miss, never a request
//! failure). Accounting includes the token vector, logits row, full-attention
//! block bytes and sliding-ring bytes (payload bytes, not Vec headers).
//!
//! Memory math for real Muse-Glimmer-1.5 (52 layers = 39 sliding + 13 full,
//! 2 KV heads, head_dim 128, vocab 202048, block_size 16, sliding_window 2048,
//! prefill chunk 512, BF16 compute) at a full 1M processed prefix:
//!
//! Full-attention K/V uses 13 layers * 65536 blocks * 16 tokens * 2 heads *
//! 256 B dense rows * 2 (K/V) = 13 GiB; with W4 rows (72 B) 3.66 GiB; with
//! INT8/FP8 rows (136 B) 6.91 GiB. This scales linearly with prefix blocks.
//!
//! Sliding rings (sequence 0) use 39 layers x 160 blocks x 16 tokens x 2 heads
//! x 2 (K/V) x row_bytes = 97.5 MiB dense BF16, 27.4 MiB W4, 51.8 MiB INT8;
//! this is fixed per snapshot regardless of prefix length. The logits row adds
//! 404,096 B (~0.4 MiB) fixed and token ids add 4 MiB at 1M tokens.
//!
//! Total ~13.1 GiB dense BF16, ~3.69 GiB W4 or ~6.97 GiB INT8 at 1M context.
//! Shorter prefixes scale full-attention blocks linearly while sliding rings,
//! logits and token overhead stay fixed, which is why the cache defaults off
//! and requires an explicit host byte budget.

use kestrel_backend::{Buffer, Context, Stream};
use kestrel_models::{ModelError, error::backend_error};

use crate::config::LayerType;
use crate::model::GlimmerModel;

const TOKEN_BYTES: u64 = 4;
pub(super) const PREFIX_CACHE_MB_ENV: &str = "KESTREL_PREFIX_CACHE_MB";
pub(super) const MIB: u64 = 1024 * 1024;

/// Reads the load-time prefix-cache environment fallback
/// `KESTREL_PREFIX_CACHE_MB` (non-negative integer MiB). Unset returns `None`;
/// explicit `0` yields `Some(0)` (disabled). Malformed, negative, non-integer
/// or overflowing values fail closed.
pub(super) fn prefix_cache_bytes_from_env_entries(
    entry: Option<(&'static str, std::ffi::OsString)>,
) -> Result<Option<u64>, ModelError> {
    let Some((env_name, raw)) = entry else {
        return Ok(None);
    };
    let text = raw
        .to_str()
        .ok_or_else(|| ModelError::Config(format!("{env_name} is not valid UTF-8")))?;
    let mb: u64 = text.trim().parse().map_err(|_| {
        ModelError::Config(format!(
            "{env_name} must be a non-negative integer number of MiB, got '{text}'"
        ))
    })?;
    let bytes = mb.checked_mul(MIB).ok_or_else(|| {
        ModelError::Config(format!("{env_name} value {mb} MiB overflows u64 bytes"))
    })?;
    Ok(Some(bytes))
}

/// Resolves the effective host prefix-cache byte budget from an explicit
/// option (`Some(0)` disables the env fallback) and the env fallback entry.
pub(super) fn resolve_prefix_cache_bytes_with(
    explicit: Option<u64>,
    env_entry: Option<(&'static str, std::ffi::OsString)>,
) -> Result<u64, ModelError> {
    match explicit {
        Some(bytes) => Ok(bytes),
        None => Ok(prefix_cache_bytes_from_env_entries(env_entry)?.unwrap_or(0)),
    }
}

/// Resolves the effective host prefix-cache byte budget, reading
/// `KESTREL_PREFIX_CACHE_MB` only during engine load when the config omitted an
/// explicit value.
pub(super) fn resolve_prefix_cache_bytes(explicit: Option<u64>) -> Result<u64, ModelError> {
    resolve_prefix_cache_bytes_with(
        explicit,
        std::env::var_os(PREFIX_CACHE_MB_ENV).map(|value| (PREFIX_CACHE_MB_ENV, value)),
    )
}

/// Cumulative telemetry for an enabled prefix cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    /// Tokens skipped by forward because a cached prefix matched.
    pub saved_tokens: u64,
    /// Tokens restored from host snapshot state (equal to matched prefix len).
    pub restored_tokens: u64,
    /// Snapshots successfully written to host memory.
    pub snapshots: u64,
    /// Snapshots skipped because they exceed the configured byte budget.
    pub skipped_snapshots: u64,
    /// Session snapshots evicted by LRU capacity pressure.
    pub evictions: u64,
    pub cached_sessions: usize,
    pub cached_bytes: u64,
    pub capacity_bytes: u64,
}

#[derive(Debug)]
pub(super) enum LayerSnapshot {
    Full {
        /// Flat host bytes: `block_count * block_bytes`, logical block order.
        k_blocks: Vec<u8>,
        v_blocks: Vec<u8>,
    },
    Sliding {
        /// Sequence-0 ring bytes: `R_blocks * block_bytes`.
        k_ring: Vec<u8>,
        v_ring: Vec<u8>,
    },
}

#[derive(Debug)]
pub(super) struct PrefixSnapshot {
    pub(super) tokens: Vec<u32>,
    pub(super) layers: Vec<LayerSnapshot>,
    pub(super) logits: Vec<u8>,
    bytes: u64,
}

#[derive(Debug)]
struct PrefixEntry {
    session_id: u64,
    snapshot: PrefixSnapshot,
}

/// Length-bounded LRU cache of host-memory session snapshots.
#[derive(Debug)]
pub(super) struct PrefixCache {
    budget_bytes: u64,
    /// Oldest (least recently used) entry first, most recently used last.
    entries: Vec<PrefixEntry>,
    used_bytes: u64,
    stats: PrefixCacheStats,
}

impl PrefixCache {
    pub(super) fn new(budget_bytes: u64) -> Self {
        Self {
            budget_bytes,
            entries: Vec::new(),
            used_bytes: 0,
            stats: PrefixCacheStats::default(),
        }
    }

    pub(super) fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    pub(super) fn stats(&self) -> PrefixCacheStats {
        let mut stats = self.stats;
        stats.cached_sessions = self.entries.len();
        stats.cached_bytes = self.used_bytes;
        stats.capacity_bytes = self.budget_bytes;
        stats
    }

    pub(super) fn record_skipped_snapshot(&mut self) {
        self.stats.skipped_snapshots = self.stats.skipped_snapshots.saturating_add(1);
    }

    /// Looks up a session snapshot whose processed token sequence is an exact
    /// prefix of `prompt`. On a hit the entry becomes most recently used and
    /// hit/restore counters update; returns the matched token count. Any
    /// non-matching lookup counts as a miss.
    pub(super) fn lookup(&mut self, session_id: u64, prompt: &[u32]) -> Option<usize> {
        debug_assert!(session_id != 0, "session id 0 bypasses the prefix cache");
        let Some(position) = self
            .entries
            .iter()
            .position(|entry| entry.session_id == session_id)
        else {
            self.stats.misses = self.stats.misses.saturating_add(1);
            return None;
        };
        let snapshot = &self.entries[position].snapshot;
        let tokens_len = snapshot.tokens.len();
        if prompt.len() < tokens_len || prompt[..tokens_len] != snapshot.tokens[..] {
            self.stats.misses = self.stats.misses.saturating_add(1);
            return None;
        }
        let matched = tokens_len;
        let entry = self.entries.remove(position);
        self.entries.push(entry);
        let matched_u64 = u64::try_from(matched).unwrap_or(u64::MAX);
        self.stats.hits = self.stats.hits.saturating_add(1);
        self.stats.saved_tokens = self.stats.saved_tokens.saturating_add(matched_u64);
        self.stats.restored_tokens = self.stats.restored_tokens.saturating_add(matched_u64);
        Some(matched)
    }

    pub(super) fn snapshot(&self, session_id: u64) -> Option<&PrefixSnapshot> {
        self.entries
            .iter()
            .rev()
            .find(|entry| entry.session_id == session_id)
            .map(|entry| &entry.snapshot)
    }

    /// Reserves room for a snapshot of `bytes` host bytes before capture:
    /// removes an existing same-session snapshot and evicts least-recently-used
    /// entries until `used_bytes + bytes <= budget_bytes`. Returns `false` (and
    /// records a skipped snapshot) when the snapshot alone exceeds the budget.
    /// Replacing the same session does not count as an eviction.
    pub(super) fn prepare_room(&mut self, session_id: u64, bytes: u64) -> bool {
        if session_id == 0 || bytes == 0 || bytes > self.budget_bytes {
            self.record_skipped_snapshot();
            return false;
        }
        if let Some(position) = self
            .entries
            .iter()
            .position(|entry| entry.session_id == session_id)
        {
            let replaced = self.entries.remove(position);
            self.used_bytes = self.used_bytes.saturating_sub(replaced.snapshot.bytes);
        }
        while self.used_bytes.saturating_add(bytes) > self.budget_bytes {
            if self.entries.is_empty() {
                self.record_skipped_snapshot();
                return false;
            }
            let evicted = self.entries.remove(0);
            self.used_bytes = self.used_bytes.saturating_sub(evicted.snapshot.bytes);
            self.stats.evictions = self.stats.evictions.saturating_add(1);
        }
        true
    }

    /// Commits a captured snapshot after [`Self::prepare_room`] reserved its
    /// host bytes. Fails closed (recording a skipped snapshot) if the snapshot
    /// does not fit the reserved budget.
    pub(super) fn commit(&mut self, session_id: u64, snapshot: PrefixSnapshot) -> bool {
        if session_id == 0
            || snapshot.tokens.is_empty()
            || snapshot.bytes == 0
            || snapshot.bytes > self.budget_bytes
            || self.used_bytes.saturating_add(snapshot.bytes) > self.budget_bytes
        {
            self.record_skipped_snapshot();
            return false;
        }
        debug_assert!(
            !self
                .entries
                .iter()
                .any(|entry| entry.session_id == session_id),
            "prepare_room must remove an existing same-session entry"
        );
        self.used_bytes = self.used_bytes.saturating_add(snapshot.bytes);
        self.entries.push(PrefixEntry {
            session_id,
            snapshot,
        });
        self.stats.snapshots = self.stats.snapshots.saturating_add(1);
        true
    }

    #[cfg(test)]
    pub(super) fn insert(&mut self, session_id: u64, snapshot: PrefixSnapshot) -> bool {
        if snapshot.tokens.is_empty() {
            self.record_skipped_snapshot();
            return false;
        }
        let bytes = snapshot.bytes;
        if !self.prepare_room(session_id, bytes) {
            return false;
        }
        self.commit(session_id, snapshot)
    }
}

fn to_u64(value: usize, what: &str) -> Result<u64, ModelError> {
    u64::try_from(value).map_err(|_| ModelError::Config(format!("{what} exceeds u64")))
}

fn checked_mul(left: u64, right: u64, what: &str) -> Result<u64, ModelError> {
    left.checked_mul(right)
        .ok_or_else(|| ModelError::Config(format!("{what} overflows u64")))
}

fn checked_add(left: u64, right: u64, what: &str) -> Result<u64, ModelError> {
    left.checked_add(right)
        .ok_or_else(|| ModelError::Config(format!("{what} overflows u64")))
}

fn to_usize(value: u64, what: &str) -> Result<usize, ModelError> {
    usize::try_from(value).map_err(|_| ModelError::Backend(format!("{what} exceeds usize")))
}

fn expect_buffer_len(buffer: &Buffer, expected: u64, what: &str) -> Result<(), ModelError> {
    if buffer.len() != expected {
        return Err(ModelError::Backend(format!(
            "prefix cache state buffer '{what}' has {} bytes, expected {expected} from config geometry",
            buffer.len()
        )));
    }
    Ok(())
}

enum LayerGeometry<'a> {
    Full {
        k_cache: &'a Buffer,
        v_cache: &'a Buffer,
    },
    Sliding {
        k_cache: &'a Buffer,
        v_cache: &'a Buffer,
    },
}

struct PrefixGeometry<'a> {
    model: &'a GlimmerModel,
    block_size: usize,
    block_bytes: u64,
    logits_bytes: u64,
    ring0_bytes: u64,
    layers: Vec<LayerGeometry<'a>>,
}

impl<'a> PrefixGeometry<'a> {
    fn new(model: &'a GlimmerModel) -> Result<Self, ModelError> {
        let text = &model.config.text;
        if model.block_size == 0 {
            return Err(ModelError::Config(
                "block_size must be positive for prefix cache geometry".to_string(),
            ));
        }
        if model.max_context == 0 || model.num_kv_blocks == 0 {
            return Err(ModelError::Config(
                "max_context and num_kv_blocks must be positive for prefix cache".to_string(),
            ));
        }
        if text.layer_types.len() != model.weights.layers.len() {
            return Err(ModelError::Backend(format!(
                "layer_types has {} entries but model has {} weight layers",
                text.layer_types.len(),
                model.weights.layers.len()
            )));
        }
        let row_bytes = model.kv_quant.row_bytes(text.head_dim, model.elem_size)?;
        let block_bytes = checked_mul(
            checked_mul(
                to_u64(model.block_size, "block_size")?,
                to_u64(text.num_key_value_heads, "num_key_value_heads")?,
                "prefix block bytes",
            )?,
            row_bytes,
            "prefix block bytes",
        )?;
        let logits_bytes = checked_mul(
            to_u64(text.vocab_size, "vocab_size")?,
            model.elem_size,
            "logits row bytes",
        )?;
        if model.logits.len() != logits_bytes {
            return Err(ModelError::Backend(format!(
                "logits buffer has {} bytes, expected {logits_bytes}",
                model.logits.len()
            )));
        }
        let mut ring0_bytes = 0u64;
        let mut layers = Vec::with_capacity(text.layer_types.len());
        for (layer_index, (layer_type, layer_weights)) in text
            .layer_types
            .iter()
            .zip(&model.weights.layers)
            .enumerate()
        {
            let k_cache = &layer_weights.kv_cache.k_cache;
            let v_cache = &layer_weights.kv_cache.v_cache;
            match layer_type {
                LayerType::FullAttention => {
                    let expected = checked_mul(
                        to_u64(model.num_kv_blocks, "num_kv_blocks")?,
                        block_bytes,
                        "full KV cache bytes",
                    )?;
                    expect_buffer_len(k_cache, expected, &format!("layer{layer_index}.k_cache"))?;
                    expect_buffer_len(v_cache, expected, &format!("layer{layer_index}.v_cache"))?;
                    layers.push(LayerGeometry::Full { k_cache, v_cache });
                }
                LayerType::SlidingAttention => {
                    let layout = model.sliding.as_ref().ok_or_else(|| {
                        ModelError::Backend(format!(
                            "layer {layer_index} is sliding but sliding KV layout is missing"
                        ))
                    })?;
                    if layout.block_size != model.block_size {
                        return Err(ModelError::Backend(format!(
                            "sliding KV layout block_size {} disagrees with model block_size {}",
                            layout.block_size, model.block_size
                        )));
                    }
                    let expected = checked_mul(
                        to_u64(layout.total_ring_blocks, "total_ring_blocks")?,
                        block_bytes,
                        "sliding KV ring bytes",
                    )?;
                    expect_buffer_len(k_cache, expected, &format!("layer{layer_index}.k_cache"))?;
                    expect_buffer_len(v_cache, expected, &format!("layer{layer_index}.v_cache"))?;
                    ring0_bytes = checked_mul(
                        to_u64(layout.ring_blocks, "ring_blocks")?,
                        block_bytes,
                        "sliding sequence-0 ring bytes",
                    )?;
                    layers.push(LayerGeometry::Sliding { k_cache, v_cache });
                }
            }
        }
        Ok(Self {
            model,
            block_size: model.block_size,
            block_bytes,
            logits_bytes,
            ring0_bytes,
            layers,
        })
    }

    fn validate_processed(&self, processed_len: usize) -> Result<usize, ModelError> {
        if processed_len == 0 {
            return Err(ModelError::InvalidInput(
                "prefix snapshot requires at least one processed token".to_string(),
            ));
        }
        if processed_len > self.model.max_context {
            return Err(ModelError::Backend(format!(
                "prefix snapshot processed length {processed_len} exceeds max_context {}",
                self.model.max_context
            )));
        }
        Ok(processed_len.div_ceil(self.block_size))
    }

    fn snapshot_bytes(&self, processed_len: usize) -> Result<u64, ModelError> {
        let block_count = self.validate_processed(processed_len)?;
        let mut total = checked_mul(
            to_u64(processed_len, "processed token count")?,
            TOKEN_BYTES,
            "snapshot token bytes",
        )?;
        total = checked_add(total, self.logits_bytes, "snapshot bytes")?;
        let blocks = to_u64(block_count, "snapshot block count")?;
        let full_bytes = checked_mul(
            checked_mul(blocks, self.block_bytes, "snapshot full blocks")?,
            2,
            "snapshot full K/V blocks",
        )?;
        let ring_bytes = checked_mul(self.ring0_bytes, 2, "snapshot sliding K/V rings")?;
        for layer in &self.layers {
            let layer_bytes = match layer {
                LayerGeometry::Full { .. } => full_bytes,
                LayerGeometry::Sliding { .. } => ring_bytes,
            };
            total = checked_add(total, layer_bytes, "snapshot bytes")?;
        }
        Ok(total)
    }
}

fn validate_block_table(
    block_table: &[i32],
    block_count: usize,
    num_kv_blocks: usize,
    what: &str,
) -> Result<(), ModelError> {
    if block_table.len() < block_count {
        return Err(ModelError::Backend(format!(
            "{what} has {} blocks, prefix snapshot requires {block_count}",
            block_table.len()
        )));
    }
    for (logical, &block_id) in block_table[..block_count].iter().enumerate() {
        if block_id < 0 || block_id as usize >= num_kv_blocks {
            return Err(ModelError::Backend(format!(
                "{what} logical block {logical} = {block_id} is outside {num_kv_blocks} KV blocks"
            )));
        }
    }
    Ok(())
}

fn host_bytes(len: usize) -> Result<Vec<u8>, ModelError> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len).map_err(|_| {
        ModelError::Backend(format!(
            "failed to allocate {len} host bytes for prefix cache snapshot"
        ))
    })?;
    bytes.resize(len, 0);
    Ok(bytes)
}

/// Exact payload byte size of a snapshot for `processed_len` tokens, used to
/// skip oversized snapshots before touching device memory.
pub(super) fn snapshot_bytes(
    model: &GlimmerModel,
    processed_len: usize,
) -> Result<u64, ModelError> {
    let geometry = PrefixGeometry::new(model)?;
    geometry.snapshot_bytes(processed_len)
}

fn snapshot_payload_bytes(snapshot: &PrefixSnapshot) -> Result<u64, ModelError> {
    let mut total = checked_mul(
        to_u64(snapshot.tokens.len(), "snapshot token count")?,
        TOKEN_BYTES,
        "snapshot token bytes",
    )?;
    total = checked_add(
        total,
        to_u64(snapshot.logits.len(), "snapshot logits length")?,
        "snapshot bytes",
    )?;
    for layer in &snapshot.layers {
        let (k, v) = match layer {
            LayerSnapshot::Full { k_blocks, v_blocks } => (k_blocks.len(), v_blocks.len()),
            LayerSnapshot::Sliding { k_ring, v_ring } => (k_ring.len(), v_ring.len()),
        };
        total = checked_add(total, to_u64(k, "snapshot K bytes")?, "snapshot bytes")?;
        total = checked_add(total, to_u64(v, "snapshot V bytes")?, "snapshot bytes")?;
    }
    Ok(total)
}

/// Captures the current sequence device state and logits row into a host
/// snapshot, reading full-attention blocks through `block_table`. The stream
/// is synchronized before and after the device-to-host copies so callers may
/// drop or mutate device buffers immediately.
pub(super) fn capture_snapshot(
    ctx: &Context,
    stream: &Stream,
    model: &GlimmerModel,
    tokens: Vec<u32>,
    block_table: &[i32],
) -> Result<PrefixSnapshot, ModelError> {
    let geometry = PrefixGeometry::new(model)?;
    let block_count = geometry.validate_processed(tokens.len())?;
    validate_block_table(
        block_table,
        block_count,
        model.num_kv_blocks,
        "sequence block table",
    )?;
    let block_bytes = to_usize(geometry.block_bytes, "block bytes")?;
    let full_total = block_count.checked_mul(block_bytes).ok_or_else(|| {
        ModelError::Backend("full snapshot block bytes overflow usize".to_string())
    })?;
    let ring0_bytes = to_usize(geometry.ring0_bytes, "sliding ring bytes")?;
    let logits_len = to_usize(geometry.logits_bytes, "logits row bytes")?;

    stream.sync().map_err(backend_error)?;
    let mut layers = Vec::with_capacity(geometry.layers.len());
    for layer in &geometry.layers {
        match layer {
            LayerGeometry::Full { k_cache, v_cache } => {
                let mut k_blocks = host_bytes(full_total)?;
                let mut v_blocks = host_bytes(full_total)?;
                for (logical, &block_id) in block_table[..block_count].iter().enumerate() {
                    let src_offset = checked_mul(
                        to_u64(block_id as usize, "physical block id")?,
                        geometry.block_bytes,
                        "physical block byte offset",
                    )?;
                    let start = logical.checked_mul(block_bytes).ok_or_else(|| {
                        ModelError::Backend("snapshot block offset overflows".to_string())
                    })?;
                    let end = start.checked_add(block_bytes).ok_or_else(|| {
                        ModelError::Backend("snapshot block offset overflows".to_string())
                    })?;
                    ctx.copy_d2h(stream, k_cache, src_offset, &mut k_blocks[start..end])
                        .map_err(backend_error)?;
                    ctx.copy_d2h(stream, v_cache, src_offset, &mut v_blocks[start..end])
                        .map_err(backend_error)?;
                }
                layers.push(LayerSnapshot::Full { k_blocks, v_blocks });
            }
            LayerGeometry::Sliding { k_cache, v_cache } => {
                let mut k_ring = host_bytes(ring0_bytes)?;
                let mut v_ring = host_bytes(ring0_bytes)?;
                if ring0_bytes > 0 {
                    ctx.copy_d2h(stream, k_cache, 0, &mut k_ring)
                        .map_err(backend_error)?;
                    ctx.copy_d2h(stream, v_cache, 0, &mut v_ring)
                        .map_err(backend_error)?;
                }
                layers.push(LayerSnapshot::Sliding { k_ring, v_ring });
            }
        }
    }
    let mut logits = host_bytes(logits_len)?;
    if logits_len > 0 {
        ctx.copy_d2h(stream, &model.logits, 0, &mut logits)
            .map_err(backend_error)?;
    }
    stream.sync().map_err(backend_error)?;

    let snapshot = PrefixSnapshot {
        tokens,
        layers,
        logits,
        bytes: 0,
    };
    let bytes = snapshot_payload_bytes(&snapshot)?;
    Ok(PrefixSnapshot { bytes, ..snapshot })
}

/// Restores a snapshot's full-attention logical blocks into the newly allocated
/// physical blocks and its sliding sequence-0 rings into the ring buffers.
/// All geometry and byte lengths are validated before any device copy; layout
/// mismatches fail closed.
pub(super) fn restore_prefix_state(
    ctx: &Context,
    stream: &Stream,
    model: &GlimmerModel,
    snapshot: &PrefixSnapshot,
    block_table: &[i32],
) -> Result<(), ModelError> {
    let geometry = PrefixGeometry::new(model)?;
    let block_count = geometry.validate_processed(snapshot.tokens.len())?;
    validate_block_table(
        block_table,
        block_count,
        model.num_kv_blocks,
        "restored sequence block table",
    )?;
    if snapshot.layers.len() != geometry.layers.len() {
        return Err(ModelError::Backend(format!(
            "prefix snapshot has {} layers, model layout requires {}",
            snapshot.layers.len(),
            geometry.layers.len()
        )));
    }
    let block_bytes = to_usize(geometry.block_bytes, "block bytes")?;
    let full_total = block_count.checked_mul(block_bytes).ok_or_else(|| {
        ModelError::Backend("restored full block bytes overflow usize".to_string())
    })?;
    let ring0_bytes = to_usize(geometry.ring0_bytes, "sliding ring bytes")?;
    let logits_len = to_usize(geometry.logits_bytes, "logits row bytes")?;
    if snapshot.logits.len() != logits_len {
        return Err(ModelError::Backend(format!(
            "prefix snapshot logits row has {} bytes, expected {logits_len}",
            snapshot.logits.len()
        )));
    }
    for (index, (layer_geometry, layer_snapshot)) in
        geometry.layers.iter().zip(&snapshot.layers).enumerate()
    {
        match (layer_geometry, layer_snapshot) {
            (LayerGeometry::Full { .. }, LayerSnapshot::Full { k_blocks, v_blocks }) => {
                if k_blocks.len() != full_total || v_blocks.len() != full_total {
                    return Err(ModelError::Backend(format!(
                        "prefix snapshot layer {index} K/V bytes ({}/{}) do not match expected {full_total}",
                        k_blocks.len(),
                        v_blocks.len()
                    )));
                }
            }
            (LayerGeometry::Sliding { .. }, LayerSnapshot::Sliding { k_ring, v_ring }) => {
                if k_ring.len() != ring0_bytes || v_ring.len() != ring0_bytes {
                    return Err(ModelError::Backend(format!(
                        "prefix snapshot layer {index} ring bytes ({}/{}) do not match expected {ring0_bytes}",
                        k_ring.len(),
                        v_ring.len()
                    )));
                }
            }
            _ => {
                return Err(ModelError::Backend(format!(
                    "prefix snapshot layer {index} kind does not match model layer type"
                )));
            }
        }
    }
    let expected_bytes = snapshot_payload_bytes(snapshot)?;
    if expected_bytes != snapshot.bytes {
        return Err(ModelError::Backend(format!(
            "prefix snapshot byte accounting mismatch: recorded {}, actual {expected_bytes}",
            snapshot.bytes
        )));
    }

    for (layer_geometry, layer_snapshot) in geometry.layers.iter().zip(&snapshot.layers) {
        match (layer_geometry, layer_snapshot) {
            (
                LayerGeometry::Full { k_cache, v_cache },
                LayerSnapshot::Full { k_blocks, v_blocks },
            ) => {
                for (logical, &block_id) in block_table[..block_count].iter().enumerate() {
                    let dst_offset = checked_mul(
                        to_u64(block_id as usize, "physical block id")?,
                        geometry.block_bytes,
                        "physical block byte offset",
                    )?;
                    let start = logical.checked_mul(block_bytes).ok_or_else(|| {
                        ModelError::Backend("snapshot block offset overflows".to_string())
                    })?;
                    let end = start.checked_add(block_bytes).ok_or_else(|| {
                        ModelError::Backend("snapshot block offset overflows".to_string())
                    })?;
                    ctx.copy_h2d(stream, &k_blocks[start..end], k_cache, dst_offset)
                        .map_err(backend_error)?;
                    ctx.copy_h2d(stream, &v_blocks[start..end], v_cache, dst_offset)
                        .map_err(backend_error)?;
                }
            }
            (
                LayerGeometry::Sliding { k_cache, v_cache },
                LayerSnapshot::Sliding { k_ring, v_ring },
            ) => {
                if !k_ring.is_empty() {
                    ctx.copy_h2d(stream, k_ring, k_cache, 0)
                        .map_err(backend_error)?;
                    ctx.copy_h2d(stream, v_ring, v_cache, 0)
                        .map_err(backend_error)?;
                }
            }
            _ => unreachable!("layer kinds validated above"),
        }
    }
    stream.sync().map_err(backend_error)
}

/// Restores the cached last logits row into the persistent model logits buffer
/// for zero-suffix (exact-prefix) reuse.
pub(super) fn restore_logits(
    ctx: &Context,
    stream: &Stream,
    model: &GlimmerModel,
    snapshot: &PrefixSnapshot,
) -> Result<(), ModelError> {
    let geometry = PrefixGeometry::new(model)?;
    let logits_len = to_usize(geometry.logits_bytes, "logits row bytes")?;
    if snapshot.logits.len() != logits_len {
        return Err(ModelError::Backend(format!(
            "prefix snapshot logits row has {} bytes, expected {logits_len}",
            snapshot.logits.len()
        )));
    }
    ctx.copy_h2d(stream, &snapshot.logits, &model.logits, 0)
        .map_err(backend_error)?;
    stream.sync().map_err(backend_error)
}

#[cfg(test)]
mod tests;
