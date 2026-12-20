// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer-1.5 model package.
//!
//! Official `muse_glimmer` config parsing, HF safetensors weight loading
//! (text quantization + optional dense vision tower), dense hybrid
//! sliding/full-NoPE text forward, optional DFlash2 speculative decoding,
//! tokenizer/chat/media protocol with ATEM tool-call parsing, image media
//! plans (official image token layout, smart resize to `max_image_tokens`),
//! ViT-G/14 vision tower over `kestrel.vision.ops`, chunked-prefill media
//! embedding injection, and the Model Package ABI v1.0 cdylib surface.

#![deny(unsafe_op_in_unsafe_fn)]

mod abi;
pub mod config;
mod dflash2;
pub mod engine;
mod forward;
mod forward_quant;
mod inputs;
mod kv_layout;
mod kv_quant;
mod media;
pub mod model;
mod planning;
mod prefix;
pub mod protocol;
mod taps;
pub mod vision;
pub mod weights;

pub use config::{
    GlimmerConfig, GlimmerTextConfig, GlimmerVisionConfig, LayerType, VisionLayerType,
};
pub use dflash2::default_dflash2_sidecar_dir;
pub use engine::{DEFAULT_PREFILL_CHUNK_TOKENS, GlimmerEngine, GlimmerEngineConfig};
pub use kestrel_dflash2::{
    DFlash2Config, DraftDenseQuant, DraftLoadOptions, DraftRuntime, DraftRuntimeError, DraftTaps,
};
pub use kestrel_models::ModelError;
pub use kv_quant::GlimmerKvQuant;
pub use model::{GlimmerForwardInput, GlimmerForwardOutput, GlimmerMediaScatter, GlimmerModel};
pub use prefix::PrefixCacheStats;
pub use weights::{
    GlimmerWeightQuant, LayerTensorSpecs, ModelTensorSpecs, TensorSpec, model_tensor_specs,
};
