// SPDX-License-Identifier: Apache-2.0

//! Parses `KestrelModelCreateArgs::options_json` into a
//! [`GlimmerEngineConfig`].
//!
//! Supported camelCase options: `denseQuant` (`none|w8|w4`),
//! `kvQuant` (`none|int8|fp8|w4`), `prefillChunkTokens` (positive integer
//! chunk size for prefill forwards), `vramReserveBytes`, `prefixCacheMb`
//! (non-negative integer MiB host budget for the multi-turn prefix cache,
//! default 0 = disabled), `dflash2ModelDir` (DFlash2 draft checkpoint dir;
//! defaults to `<model_dir>/dflash2` when present), `disableDflash2`
//! (boolean; conflicts with an explicit draft dir), and `dflash2DenseQuant`
//! (`none|w8|w4`). Unknown keys and malformed values fail closed.

use std::path::{Path, PathBuf};

use crate::GlimmerWeightQuant;
use crate::dflash2::default_dflash2_sidecar_dir;
use crate::engine::{DEFAULT_PREFILL_CHUNK_TOKENS, GlimmerEngineConfig};
use crate::kv_quant::GlimmerKvQuant;
use kestrel_dflash2::DraftDenseQuant;
use serde_json::{Map, Value};

pub(super) const DEFAULT_POST_LOAD_VRAM_RESERVE_BYTES: u64 = 512 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

pub(super) struct BaseCreateConfig<'a> {
    pub(super) max_context: usize,
    pub(super) max_sequences: usize,
    pub(super) block_size: usize,
    pub(super) compute_dtype: Option<u32>,
    pub(super) kv_blocks_override: Option<usize>,
    pub(super) model_dir: &'a Path,
}

pub(super) fn parse_engine_config(
    base: BaseCreateConfig<'_>,
    options_json: &[u8],
) -> Result<(GlimmerEngineConfig, bool), String> {
    let mut stream_mlp = false;
    let mut ram_limit = None;
    let options = parse_options_object(options_json)?;
    let mut dense_quant: Option<GlimmerWeightQuant> = None;
    let mut kv_quant: Option<GlimmerKvQuant> = None;
    let mut prefill_chunk_tokens: Option<usize> = None;
    let mut vram_reserve_bytes: Option<u64> = None;
    let mut prefix_cache_bytes: Option<u64> = None;
    let mut dflash2_model_dir: Option<PathBuf> = None;
    let mut disable_dflash2: Option<bool> = None;
    let mut dflash2_dense_quant: Option<DraftDenseQuant> = None;
    for (key, value) in &options {
        match key.as_str() {
            "streamMlp" => stream_mlp = bool_option(key, value)?,
            "tierRamMb" | "tierSsdMb" => {
                let bytes = u64_option(key, value)?
                    .checked_mul(1024 * 1024)
                    .ok_or_else(|| format!("{key} overflows bytes"))?;
                if key == "tierRamMb" {
                    ram_limit = Some(bytes);
                }
            }
            "denseQuant" => {
                let text = string_option(key, value)?;
                dense_quant = Some(
                    GlimmerWeightQuant::parse(&text).map_err(|error| format!("{key}: {error}"))?,
                );
            }
            "kvQuant" => {
                let text = string_option(key, value)?;
                kv_quant =
                    Some(GlimmerKvQuant::parse(&text).map_err(|error| format!("{key}: {error}"))?);
            }
            "prefillChunkTokens" => {
                prefill_chunk_tokens = Some(usize_option(key, value)?);
            }
            "vramReserveBytes" => {
                vram_reserve_bytes = Some(u64_option(key, value)?);
            }
            "prefixCacheMb" => {
                let mb = u64_option(key, value)?;
                let bytes = mb
                    .checked_mul(MIB)
                    .ok_or_else(|| format!("{key} value {mb} MiB overflows u64 bytes"))?;
                prefix_cache_bytes = Some(bytes);
            }
            "dflash2ModelDir" => {
                dflash2_model_dir = Some(path_option(key, value)?);
            }
            "disableDflash2" => {
                disable_dflash2 = Some(bool_option(key, value)?);
            }
            "dflash2DenseQuant" => {
                let text = string_option(key, value)?;
                let parsed =
                    DraftDenseQuant::parse(&text).map_err(|message| format!("{key}: {message}"))?;
                dflash2_dense_quant = Some(parsed);
            }
            other => {
                return Err(format!("unknown engine option `{other}`"));
            }
        }
    }
    if prefill_chunk_tokens == Some(0) {
        return Err("prefillChunkTokens must be positive".to_string());
    }
    if disable_dflash2 == Some(true) && dflash2_model_dir.is_some() {
        return Err("disableDflash2 cannot be combined with dflash2ModelDir".to_string());
    }
    let resolved_dflash2_dir = if disable_dflash2 == Some(true) {
        None
    } else if let Some(dir) = dflash2_model_dir {
        Some(dir)
    } else {
        default_dflash2_sidecar_dir(base.model_dir)
    };
    if let Some(limit) = ram_limit {
        let resolved = crate::prefix::resolve_prefix_cache_bytes(prefix_cache_bytes)
            .map_err(|e| e.to_string())?;
        if resolved > limit {
            return Err("prefixCacheMb exceeds tierRamMb".into());
        }
        prefix_cache_bytes = Some(resolved);
    }
    Ok((
        GlimmerEngineConfig {
            max_context: base.max_context,
            max_sequences: base.max_sequences,
            block_size: base.block_size,
            compute_dtype: base.compute_dtype,
            kv_blocks_override: base.kv_blocks_override,
            prefill_chunk_tokens: prefill_chunk_tokens.unwrap_or(DEFAULT_PREFILL_CHUNK_TOKENS),
            post_load_vram_reserve_bytes: vram_reserve_bytes
                .unwrap_or(DEFAULT_POST_LOAD_VRAM_RESERVE_BYTES),
            dense_quant,
            kv_quant,
            prefix_cache_bytes,
            dflash2_model_dir: resolved_dflash2_dir,
            disable_dflash2: disable_dflash2.unwrap_or(false),
            dflash2_dense_quant,
        },
        stream_mlp,
    ))
}

fn parse_options_object(options_json: &[u8]) -> Result<Map<String, Value>, String> {
    if options_json.is_empty() {
        return Ok(Map::new());
    }
    let text = std::str::from_utf8(options_json)
        .map_err(|error| format!("options_json is not valid UTF-8: {error}"))?;
    let value: Value = serde_json::from_str(text)
        .map_err(|error| format!("options_json is not valid JSON: {error}"))?;
    match value {
        Value::Object(map) => Ok(map),
        _ => Err("options_json must be a JSON object".to_string()),
    }
}

fn u64_option(key: &str, value: &Value) -> Result<u64, String> {
    match value {
        Value::Number(number) => number
            .as_u64()
            .ok_or_else(|| format!("{key} must be a non-negative integer")),
        Value::String(text) => text
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("{key} must be a non-negative integer, got '{text}'")),
        _ => Err(format!("{key} must be a non-negative integer")),
    }
}

fn usize_option(key: &str, value: &Value) -> Result<usize, String> {
    let raw = u64_option(key, value)?;
    let max = u64::try_from(usize::MAX).unwrap_or(u64::MAX);
    if raw > max {
        return Err(format!("{key} value {raw} does not fit in usize"));
    }
    usize::try_from(raw).map_err(|_| format!("{key} value {raw} does not fit in usize"))
}

fn string_option(key: &str, value: &Value) -> Result<String, String> {
    match value {
        Value::String(text) => Ok(text.clone()),
        _ => Err(format!("{key} must be a string")),
    }
}

fn path_option(key: &str, value: &Value) -> Result<PathBuf, String> {
    let text = string_option(key, value)?;
    if text.trim().is_empty() {
        return Err(format!("{key} must not be empty"));
    }
    Ok(PathBuf::from(text))
}

fn bool_option(key: &str, value: &Value) -> Result<bool, String> {
    match value {
        Value::Bool(flag) => Ok(*flag),
        Value::String(text) => match text.trim().to_ascii_lowercase().as_str() {
            "true" | "1" => Ok(true),
            "false" | "0" => Ok(false),
            _ => Err(format!("{key} must be a boolean, got '{text}'")),
        },
        Value::Number(number) => match number.as_u64() {
            Some(0) => Ok(false),
            Some(1) => Ok(true),
            _ => Err(format!("{key} must be a boolean")),
        },
        _ => Err(format!("{key} must be a boolean")),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use kestrel_dflash2::DraftDenseQuant;

    use crate::GlimmerWeightQuant;
    use crate::kv_quant::GlimmerKvQuant;

    use super::{
        BaseCreateConfig, DEFAULT_POST_LOAD_VRAM_RESERVE_BYTES, DEFAULT_PREFILL_CHUNK_TOKENS, MIB,
        parse_engine_config,
    };

    fn base() -> BaseCreateConfig<'static> {
        BaseCreateConfig {
            max_context: 128,
            max_sequences: 2,
            block_size: 16,
            compute_dtype: None,
            kv_blocks_override: Some(64),
            model_dir: Path::new("missing-model-dir"),
        }
    }

    fn parse(json: &str) -> Result<crate::engine::GlimmerEngineConfig, String> {
        parse_engine_config(base(), json.as_bytes()).map(|pair| pair.0)
    }

    #[test]
    fn empty_options_apply_defaults() {
        let config = parse("{}").expect("empty options");
        assert_eq!(config.max_context, 128);
        assert_eq!(config.max_sequences, 2);
        assert_eq!(config.block_size, 16);
        assert_eq!(config.compute_dtype, None);
        assert_eq!(config.kv_blocks_override, Some(64));
        assert_eq!(config.dense_quant, None);
        assert_eq!(config.kv_quant, None);
        assert_eq!(config.prefill_chunk_tokens, DEFAULT_PREFILL_CHUNK_TOKENS);
        assert_eq!(
            config.post_load_vram_reserve_bytes,
            DEFAULT_POST_LOAD_VRAM_RESERVE_BYTES
        );
        assert_eq!(config.prefix_cache_bytes, None);
        assert_eq!(config.dflash2_model_dir, None);
        assert!(!config.disable_dflash2);
        assert_eq!(config.dflash2_dense_quant, None);
        assert_eq!(
            parse_engine_config(base(), b"").expect("empty bytes").0,
            config
        );
    }

    #[test]
    fn options_override_quant_reserve_and_prefill_chunk() {
        let config =
            parse(r#"{"denseQuant":"W8","prefillChunkTokens":"256","vramReserveBytes":"1048576"}"#)
                .expect("valid options");
        assert_eq!(config.dense_quant, Some(GlimmerWeightQuant::W8PerChannel));
        assert_eq!(config.prefill_chunk_tokens, 256);
        assert_eq!(config.post_load_vram_reserve_bytes, 1_048_576);
        let numeric_chunk =
            parse(r#"{"prefillChunkTokens":64}"#).expect("numeric prefillChunkTokens");
        assert_eq!(numeric_chunk.prefill_chunk_tokens, 64);
        let w4 = parse(r#"{"denseQuant":"w4"}"#).expect("w4");
        assert_eq!(w4.dense_quant, Some(GlimmerWeightQuant::W4Group32));
        let dense = parse(r#"{"denseQuant":"none"}"#).expect("none");
        assert_eq!(dense.dense_quant, Some(GlimmerWeightQuant::Dense));
        let dflash = parse(r#"{"dflash2ModelDir":"draft-dir","dflash2DenseQuant":"none"}"#)
            .expect("dflash2 options");
        assert_eq!(
            dflash.dflash2_model_dir,
            Some(std::path::PathBuf::from("draft-dir"))
        );
        assert_eq!(dflash.dflash2_dense_quant, Some(DraftDenseQuant::Native));
        assert!(!dflash.disable_dflash2);
        let disabled = parse(r#"{"disableDflash2":"true"}"#).expect("disabled");
        assert!(disabled.disable_dflash2);
        assert!(disabled.dflash2_model_dir.is_none());
        for (json, expected) in [
            (r#"{"kvQuant":"none"}"#, GlimmerKvQuant::None),
            (r#"{"kvQuant":"int8"}"#, GlimmerKvQuant::Int8),
            (r#"{"kvQuant":"fp8"}"#, GlimmerKvQuant::Fp8),
            (r#"{"kvQuant":"w4"}"#, GlimmerKvQuant::W4),
        ] {
            let parsed = parse(json).expect("valid kvQuant");
            assert_eq!(parsed.kv_quant, Some(expected), "{json}");
        }
        for (json, expected) in [
            (r#"{"prefixCacheMb": 2}"#, 2 * MIB),
            (r#"{"prefixCacheMb": "3"}"#, 3 * MIB),
            (r#"{"prefixCacheMb": 0}"#, 0),
            (r#"{"prefixCacheMb": " 0 "}"#, 0),
        ] {
            let parsed = parse(json).expect("valid prefixCacheMb");
            assert_eq!(parsed.prefix_cache_bytes, Some(expected), "{json}");
        }
    }

    #[test]
    fn auto_sidecar_is_resolved_when_present() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "kestrel-glimmer-options-{}-{id}",
            std::process::id()
        ));
        let sidecar = dir.join("dflash2");
        std::fs::create_dir_all(&sidecar).expect("create sidecar");
        std::fs::write(sidecar.join("config.json"), b"{}").expect("write config");
        std::fs::write(sidecar.join("model.safetensors"), b"").expect("write weights");
        let parsed = parse_engine_config(
            BaseCreateConfig {
                max_context: 128,
                max_sequences: 2,
                block_size: 16,
                compute_dtype: None,
                kv_blocks_override: Some(64),
                model_dir: &dir,
            },
            b"{}",
        )
        .expect("auto sidecar")
        .0;
        assert_eq!(parsed.dflash2_model_dir, Some(sidecar.clone()));
        let disabled = parse_engine_config(
            BaseCreateConfig {
                max_context: 128,
                max_sequences: 2,
                block_size: 16,
                compute_dtype: None,
                kv_blocks_override: Some(64),
                model_dir: &dir,
            },
            br#"{"disableDflash2": true}"#,
        )
        .expect("disabled auto sidecar")
        .0;
        assert!(disabled.dflash2_model_dir.is_none());
        assert!(disabled.disable_dflash2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalid_options_are_rejected() {
        for (json, needle) in [
            (r#"{"unknownKey":1}"#, "unknown engine option"),
            ("not json", "not valid JSON"),
            (r#"[]"#, "JSON object"),
            (r#"{"denseQuant":"fp8"}"#, "denseQuant"),
            (r#"{"denseQuant":4}"#, "denseQuant"),
            (r#"{"kvQuant":"bf16"}"#, "kvQuant"),
            (r#"{"kvQuant":4}"#, "kvQuant"),
            (r#"{"kvQuant":""}"#, "kvQuant"),
            (r#"{"vramReserveBytes":-1}"#, "vramReserveBytes"),
            (r#"{"maxContext":128}"#, "unknown engine option"),
            (r#"{"prefillChunkTokens":0}"#, "prefillChunkTokens"),
            (r#"{"prefillChunkTokens":-1}"#, "prefillChunkTokens"),
            (r#"{"prefillChunkTokens":"x"}"#, "prefillChunkTokens"),
            (r#"{"prefixCacheMb":-1}"#, "prefixCacheMb"),
            (r#"{"prefixCacheMb":"-1"}"#, "prefixCacheMb"),
            (r#"{"prefixCacheMb":1.5}"#, "prefixCacheMb"),
            (r#"{"prefixCacheMb":true}"#, "prefixCacheMb"),
            (r#"{"prefixCacheMb":"abc"}"#, "prefixCacheMb"),
            (r#"{"prefixCacheMb":18446744073709551615}"#, "prefixCacheMb"),
            (
                r#"{"prefixCacheMb":"18446744073709551615"}"#,
                "prefixCacheMb",
            ),
            (r#"{"dflash2ModelDir":""}"#, "must not be empty"),
            (r#"{"dflash2ModelDir":4}"#, "dflash2ModelDir"),
            (r#"{"disableDflash2":"maybe"}"#, "disableDflash2"),
            (
                r#"{"disableDflash2":true,"dflash2ModelDir":"dir"}"#,
                "cannot be combined",
            ),
            (r#"{"dflash2DenseQuant":"fp8"}"#, "dflash2DenseQuant"),
            (r#"{"dflash2DenseQuant":4}"#, "dflash2DenseQuant"),
        ] {
            let error = parse(json).expect_err("invalid options must fail");
            assert!(error.contains(needle), "{json}: {error}");
        }
    }
}
