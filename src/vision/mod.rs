// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Muse-Glimmer vision preprocessing, geometry, weights and ViT forward.

pub mod geometry;
mod ops;
pub mod preprocess;
pub mod resize;
pub mod tower;
pub mod weights;

pub use geometry::{
    ENCODER_LAYER_NORM_EPS, IMAGE_MEAN, IMAGE_STD, MEDIA_PLACEHOLDER, VisionGrid,
    interpolate_position_embeddings, inverse_window_index, plan_vision_grid, smart_resize,
    vision_pixel_shuffle_indices, vision_position_ids, vision_rope_tables, vision_window_plan,
};
pub use preprocess::{pack_official_patches, pack_resized_image, resize_for_grid};
pub use resize::resize_rgb_lanczos;
pub use tower::{VisionEncodeOutput, VisionImage, VisionRuntime};
pub use weights::{
    VISION_PATCH_EMBED_TENSOR, checkpoint_has_vision_weights, checkpoint_has_vision_weights_dir,
    load_vision_runtime, vision_weight_bytes_estimate,
};

/// Vision tables and intermediate image features use FP32 after FP64 evaluation.
fn feature_f32(value: f64) -> f32 {
    value as f32
}
