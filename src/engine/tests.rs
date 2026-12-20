// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use kestrel_engine::{EngineError, StageBackend};

use super::{DEFAULT_PREFILL_CHUNK_TOKENS, GlimmerEngine, GlimmerEngineConfig};

fn config() -> GlimmerEngineConfig {
    GlimmerEngineConfig {
        max_context: 128,
        max_sequences: 2,
        block_size: 16,
        compute_dtype: None,
        kv_blocks_override: Some(64),
        prefill_chunk_tokens: DEFAULT_PREFILL_CHUNK_TOKENS,
        post_load_vram_reserve_bytes: 0,
        dense_quant: None,
        kv_quant: None,
        prefix_cache_bytes: Some(0),
        dflash2_model_dir: None,
        disable_dflash2: false,
        dflash2_dense_quant: None,
    }
}

#[test]
fn validates_limits_and_rejects_multi_stage() {
    assert!(config().validate_limits().is_ok());
    let mut zero_context = config();
    zero_context.max_context = 0;
    assert!(matches!(
        zero_context.validate_limits(),
        Err(EngineError::InvalidArgument(_))
    ));
    let mut zero_chunk = config();
    zero_chunk.prefill_chunk_tokens = 0;
    assert!(matches!(
        zero_chunk.validate_limits(),
        Err(EngineError::InvalidArgument(_))
    ));
    let mut conflict = config();
    conflict.disable_dflash2 = true;
    conflict.dflash2_model_dir = Some(Path::new("draft").to_path_buf());
    assert!(matches!(
        conflict.validate_limits(),
        Err(EngineError::InvalidArgument(_))
    ));
    let backends = [
        StageBackend {
            plugin_path: Path::new("unused-a").to_path_buf(),
            device_index: 0,
        },
        StageBackend {
            plugin_path: Path::new("unused-b").to_path_buf(),
            device_index: 0,
        },
    ];
    let error = GlimmerEngine::load_stages(&backends, Path::new("unused-model"), config())
        .err()
        .expect("multi-stage must fail");
    assert!(matches!(error, EngineError::Unsupported(_)));
}
