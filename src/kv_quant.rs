// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer KV-cache storage quantization option.
//!
//! `kvQuant` (`none|int8|fp8|w4`, default `none`) selects whether full and
//! sliding KV caches keep compute-dtype rows (generic paged attention) or
//! packed canonical quantized rows handled by the model-owned `glimmer.ops`
//! backend extension. The environment variable `KESTREL_KV_QUANT` is read once
//! during load when no explicit option was supplied.

use kestrel_model_glimmer_ext::{
    KESTREL_GLIMMER_KV_QUANT_FP8, KESTREL_GLIMMER_KV_QUANT_INT8, KESTREL_GLIMMER_KV_QUANT_W4,
};
use kestrel_models::ModelError;

const KV_QUANT_ENV: &str = "KESTREL_KV_QUANT";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GlimmerKvQuant {
    #[default]
    None,
    Int8,
    Fp8,
    W4,
}

impl GlimmerKvQuant {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "int8" => Ok(Self::Int8),
            "fp8" => Ok(Self::Fp8),
            "w4" => Ok(Self::W4),
            other => Err(format!(
                "unknown Glimmer KV quantization '{other}' (expected none, int8, fp8, or w4)"
            )),
        }
    }

    /// Reads `KESTREL_KV_QUANT` during load (never on a forward hot path).
    pub fn from_env() -> Result<Option<Self>, ModelError> {
        let Some(raw) = std::env::var_os(KV_QUANT_ENV) else {
            return Ok(None);
        };
        let text = raw
            .to_str()
            .ok_or_else(|| ModelError::Config(format!("{KV_QUANT_ENV} is not valid UTF-8")))?;
        Self::parse(text).map(Some).map_err(ModelError::Config)
    }

    pub fn is_quantized(self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Int8 => "int8",
            Self::Fp8 => "fp8",
            Self::W4 => "w4",
        }
    }

    pub fn quant_kind(self) -> Option<u32> {
        match self {
            Self::None => None,
            Self::Int8 => Some(KESTREL_GLIMMER_KV_QUANT_INT8),
            Self::Fp8 => Some(KESTREL_GLIMMER_KV_QUANT_FP8),
            Self::W4 => Some(KESTREL_GLIMMER_KV_QUANT_W4),
        }
    }

    /// Storage bytes for one KV row of `head_dim` elements.
    ///
    /// Dense mode uses `head_dim * elem_size`. Quantized modes use the
    /// canonical `glimmer.ops` row layout: `groups = head_dim / 32` FP16 scale
    /// values (2 bytes each) followed by `head_dim` bytes for int8/fp8 or
    /// `head_dim / 2` packed bytes for w4. Quantized modes require `head_dim`
    /// to be positive and divisible by 32.
    pub fn row_bytes(self, head_dim: usize, elem_size: u64) -> Result<u64, ModelError> {
        if head_dim == 0 {
            return Err(ModelError::Config(
                "head_dim must be positive for KV cache layout".to_string(),
            ));
        }
        let head_dim_u64 = head_dim as u64;
        match self {
            Self::None => {
                if elem_size == 0 {
                    return Err(ModelError::Config(
                        "compute element size must be positive".to_string(),
                    ));
                }
                head_dim_u64
                    .checked_mul(elem_size)
                    .ok_or_else(|| ModelError::Config("dense KV row bytes overflow".to_string()))
            }
            Self::Int8 | Self::Fp8 | Self::W4 => {
                if !head_dim.is_multiple_of(32) {
                    return Err(ModelError::Config(format!(
                        "kvQuant={} requires head_dim divisible by 32, got {head_dim}",
                        self.name()
                    )));
                }
                let groups = head_dim_u64 / 32;
                let data_bytes = match self {
                    Self::W4 => head_dim_u64 / 2,
                    _ => head_dim_u64,
                };
                groups
                    .checked_mul(2)
                    .and_then(|scales| scales.checked_add(data_bytes))
                    .ok_or_else(|| {
                        ModelError::Config("quantized KV row bytes overflow".to_string())
                    })
            }
        }
    }

    /// Bytes for one K (or V) cache tensor of `num_blocks` blocks.
    pub fn kv_cache_tensor_bytes(
        self,
        head_dim: usize,
        num_kv_heads: usize,
        num_blocks: usize,
        block_size: usize,
        elem_size: u64,
    ) -> Result<u64, ModelError> {
        if num_kv_heads == 0 || num_blocks == 0 || block_size == 0 {
            return Err(ModelError::Config(
                "KV cache dimensions must be positive".to_string(),
            ));
        }
        let row_bytes = self.row_bytes(head_dim, elem_size)?;
        let slots = (num_blocks as u64)
            .checked_mul(block_size as u64)
            .ok_or_else(|| ModelError::Config("KV cache slot count overflows".to_string()))?;
        slots
            .checked_mul(num_kv_heads as u64)
            .and_then(|rows| rows.checked_mul(row_bytes))
            .ok_or_else(|| ModelError::Config("KV cache byte size overflows".to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::GlimmerKvQuant;
    use kestrel_model_glimmer_ext::{
        KESTREL_GLIMMER_KV_QUANT_FP8, KESTREL_GLIMMER_KV_QUANT_INT8, KESTREL_GLIMMER_KV_QUANT_W4,
    };

    #[test]
    fn parser_accepts_supported_modes_and_rejects_unknown() {
        assert_eq!(GlimmerKvQuant::parse("none"), Ok(GlimmerKvQuant::None));
        assert_eq!(GlimmerKvQuant::parse(" INT8 "), Ok(GlimmerKvQuant::Int8));
        assert_eq!(GlimmerKvQuant::parse("fp8"), Ok(GlimmerKvQuant::Fp8));
        assert_eq!(GlimmerKvQuant::parse("w4"), Ok(GlimmerKvQuant::W4));
        assert!(GlimmerKvQuant::parse("bf16").is_err());
        assert!(GlimmerKvQuant::parse("").is_err());
        assert_eq!(GlimmerKvQuant::default(), GlimmerKvQuant::None);
        assert_eq!(GlimmerKvQuant::None.quant_kind(), None);
        assert_eq!(
            GlimmerKvQuant::Int8.quant_kind(),
            Some(KESTREL_GLIMMER_KV_QUANT_INT8)
        );
        assert_eq!(
            GlimmerKvQuant::Fp8.quant_kind(),
            Some(KESTREL_GLIMMER_KV_QUANT_FP8)
        );
        assert_eq!(
            GlimmerKvQuant::W4.quant_kind(),
            Some(KESTREL_GLIMMER_KV_QUANT_W4)
        );
    }

    #[test]
    fn row_bytes_follow_canonical_layout_and_reject_bad_head_dim() {
        assert_eq!(
            GlimmerKvQuant::None.row_bytes(128, 2).expect("row bytes"),
            256
        );
        assert_eq!(
            GlimmerKvQuant::Int8.row_bytes(128, 2).expect("row bytes"),
            136
        );
        assert_eq!(
            GlimmerKvQuant::Fp8.row_bytes(128, 2).expect("row bytes"),
            136
        );
        assert_eq!(GlimmerKvQuant::W4.row_bytes(128, 2).expect("row bytes"), 72);
        assert_eq!(GlimmerKvQuant::W4.row_bytes(32, 4).expect("row bytes"), 18);
        assert!(GlimmerKvQuant::W4.row_bytes(16, 2).is_err());
        assert!(GlimmerKvQuant::Int8.row_bytes(8, 2).is_err());
        assert!(GlimmerKvQuant::None.row_bytes(0, 2).is_err());
        assert!(GlimmerKvQuant::W4.row_bytes(0, 2).is_err());
        assert!(GlimmerKvQuant::None.row_bytes(128, 0).is_err());
    }

    #[test]
    fn cache_tensor_bytes_scale_with_geometry() {
        let bytes = GlimmerKvQuant::W4
            .kv_cache_tensor_bytes(128, 2, 65536, 16, 2)
            .expect("w4 cache bytes");
        assert_eq!(bytes, 150_994_944);
        let dense = GlimmerKvQuant::None
            .kv_cache_tensor_bytes(128, 2, 65536, 16, 2)
            .expect("dense cache bytes");
        assert_eq!(dense, 536_870_912);
        assert!(
            GlimmerKvQuant::W4
                .kv_cache_tensor_bytes(128, 0, 1, 16, 2)
                .is_err()
        );
        assert!(
            GlimmerKvQuant::W4
                .kv_cache_tensor_bytes(128, 1, 1, 0, 2)
                .is_err()
        );
        assert!(
            GlimmerKvQuant::W4
                .kv_cache_tensor_bytes(128, 1, 0, 16, 2)
                .is_err()
        );
    }
}
