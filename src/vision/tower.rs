// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Muse-Glimmer ViT-G/14 vision tower + adapter/projection forward over
//! `kestrel.vision.ops` and generic backend ops, mirroring
//! `modeling_muse_glimmer.py`.

use kestrel_backend::{Buffer, Context, Stream};
use kestrel_models::ModelError;
use kestrel_models::device;
use kestrel_models::error::backend_error;
use kestrel_vision::RgbImage;
use kestrel_vision_ext::VisionOps;
use kestrel_weights::encode_f32_values;

use crate::config::VisionLayerType;
use crate::vision::geometry::{
    ENCODER_LAYER_NORM_EPS, IMAGE_MEAN, IMAGE_STD, VisionGrid, interpolate_position_embeddings,
    inverse_window_index, vision_rope_tables, vision_window_plan,
};
use crate::vision::ops::{Scratch, VisionExecutor, copy_i32s, require_vision_ops};
use crate::vision::preprocess::{pack_official_patches, resize_for_grid};
use crate::vision::weights::VisionWeights;

/// Resized RGB image paired with its patch grid.
#[derive(Debug, Clone)]
pub struct VisionImage {
    pub grid_h: usize,
    pub grid_w: usize,
    pub image: RgbImage,
}

impl VisionImage {
    pub fn new(grid_h: usize, grid_w: usize, image: RgbImage) -> Result<Self, String> {
        if grid_h == 0 || grid_w == 0 {
            return Err("vision image grid dimensions must be positive".to_string());
        }
        Ok(Self {
            grid_h,
            grid_w,
            image,
        })
    }

    pub fn from_original(
        original: &RgbImage,
        grid: &VisionGrid,
        patch_size: usize,
    ) -> Result<Self, String> {
        let resized = resize_for_grid(original, grid)?;
        if grid.grid_h.checked_mul(patch_size) != Some(resized.height)
            || grid.grid_w.checked_mul(patch_size) != Some(resized.width)
        {
            return Err("resized vision image does not match planned patch grid".to_string());
        }
        Self::new(grid.grid_h, grid.grid_w, resized)
    }
}

/// Projected visual embeddings `[rows, text_hidden]` in compute dtype.
pub struct VisionEncodeOutput {
    pub buffer: Buffer,
    pub rows: usize,
}

/// Loaded vision tower + adapter/projection and the optional backend extension.
pub struct VisionRuntime {
    pub(crate) weights: VisionWeights,
    pub ops: Option<VisionOps>,
    pub compute_dtype: u32,
    pub elem_size: u64,
}

impl VisionRuntime {
    pub(crate) fn new(
        weights: VisionWeights,
        ops: Option<VisionOps>,
        compute_dtype: u32,
        elem_size: u64,
    ) -> Self {
        Self {
            weights,
            ops,
            compute_dtype,
            elem_size,
        }
    }

    pub fn extension_available(&self) -> bool {
        self.ops.is_some()
    }

    pub fn text_hidden_size(&self) -> usize {
        self.weights.text_hidden_size
    }

    /// Encodes resized images, processing one image at a time with bounded
    /// scratch sized to the largest single image in the batch. Output rows are
    /// concatenated in input image order.
    pub fn encode_batch(
        &self,
        ctx: &Context,
        stream: &Stream,
        images: &[VisionImage],
    ) -> Result<VisionEncodeOutput, ModelError> {
        let ops = require_vision_ops(self.ops)?;
        if images.is_empty() {
            return Err(ModelError::InvalidInput(
                "vision tower requires at least one image".to_string(),
            ));
        }
        let mut total_merged = 0usize;
        let mut max_patches = 0usize;
        let mut max_merged = 0usize;
        for (index, image) in images.iter().enumerate() {
            let (patches, merged) = validate_image_geometry(&self.weights, image, index)?;
            total_merged = total_merged.checked_add(merged).ok_or_else(|| {
                ModelError::InvalidInput("vision token total overflows".to_string())
            })?;
            max_patches = max_patches.max(patches);
            max_merged = max_merged.max(merged);
        }
        let text_hidden = self.weights.text_hidden_size as u64;
        let total_rows = u64::try_from(total_merged)
            .map_err(|_| ModelError::InvalidInput("vision token total exceeds u64".to_string()))?;
        let output = device::alloc_shape(ctx, &[total_rows, text_hidden], self.elem_size)?;
        let mut scratch =
            Scratch::allocate(ctx, &self.weights, self.elem_size, max_patches, max_merged)?;
        let exec = VisionExecutor {
            ctx,
            stream,
            ops,
            dtype: self.compute_dtype,
        };
        let mut output_row = 0usize;
        for (index, image) in images.iter().enumerate() {
            let (patches, merged) = validate_image_geometry(&self.weights, image, index)?;
            self.encode_single(
                &exec,
                &mut scratch,
                image,
                patches,
                merged,
                &output,
                output_row,
            )?;
            output_row += merged;
        }
        if output_row != total_merged {
            return Err(ModelError::Backend(format!(
                "vision tower produced {output_row} rows, expected {total_merged}"
            )));
        }
        stream.sync().map_err(backend_error)?;
        Ok(VisionEncodeOutput {
            buffer: output,
            rows: total_merged,
        })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    fn encode_single(
        &self,
        exec: &VisionExecutor<'_>,
        scratch: &mut Scratch,
        image: &VisionImage,
        patches: usize,
        merged: usize,
        output: &Buffer,
        output_row: usize,
    ) -> Result<(), ModelError> {
        let w = &self.weights;
        if IMAGE_MEAN[0] != IMAGE_MEAN[1]
            || IMAGE_MEAN[1] != IMAGE_MEAN[2]
            || IMAGE_STD[0] != IMAGE_STD[1]
            || IMAGE_STD[1] != IMAGE_STD[2]
        {
            return Err(ModelError::Unsupported(
                "Muse-Glimmer vision preprocessing expects uniform RGB normalization statistics"
                    .to_string(),
            ));
        }
        let patches_u64 = u64::try_from(patches)
            .map_err(|_| ModelError::InvalidInput("vision patch count exceeds u64".to_string()))?;
        let merged_u64 = u64::try_from(merged)
            .map_err(|_| ModelError::InvalidInput("vision merged count exceeds u64".to_string()))?;
        let hidden = w.hidden_size as u64;
        let intermediate = w.intermediate_size as u64;
        let patch_dim = w.patch_dim as u64;
        let merged_hidden = w.merged_hidden_size as u64;
        let projector = w.projector_hidden_size as u64;
        let text_hidden = w.text_hidden_size as u64;
        let heads = w.num_heads as u64;
        let head_dim = w.head_dim as u64;
        let merge_size = w.merge_size as u64;

        let mut raw = Vec::new();
        let (packed_h, packed_w) =
            pack_official_patches(&image.image, w.patch_size, w.patch_temporal, &mut raw)
                .map_err(ModelError::InvalidInput)?;
        if packed_h != image.grid_h || packed_w != image.grid_w {
            return Err(ModelError::InvalidInput(format!(
                "vision image patch grid {packed_h}x{packed_w} does not match {}x{}",
                image.grid_h, image.grid_w
            )));
        }
        if raw.len() as u64 != patches_u64 * patch_dim {
            return Err(ModelError::Backend(
                "vision packed patch buffer size mismatch".to_string(),
            ));
        }
        exec.ctx
            .copy_h2d(exec.stream, &raw, &scratch.raw, 0)
            .map_err(backend_error)?;

        // Window index + cumulative boundaries for window/full attention.
        let window_size = w
            .pos_emb_height
            .checked_mul(w.patch_size)
            .ok_or_else(|| ModelError::Config("vision window_size overflows".to_string()))?;
        let (window_index, cu_window) =
            vision_window_plan(image.grid_h, image.grid_w, window_size, w.patch_size)
                .map_err(ModelError::InvalidInput)?;
        let inverse_index =
            inverse_window_index(&window_index).map_err(ModelError::InvalidInput)?;
        if window_index.len() != patches || cu_window.len() < 2 || cu_window.len() > patches + 2 {
            return Err(ModelError::InvalidInput(
                "vision window plan shape mismatch".to_string(),
            ));
        }
        copy_i32s(exec.ctx, exec.stream, &scratch.window_index, &window_index)?;
        copy_i32s(
            exec.ctx,
            exec.stream,
            &scratch.inverse_index,
            &inverse_index,
        )?;
        let dimension = |value| {
            i32::try_from(value).map_err(|_| {
                ModelError::InvalidInput(format!("vision dimension {value} exceeds i32"))
            })
        };
        let cu_full = [0i32, dimension(patches)?];
        copy_i32s(exec.ctx, exec.stream, &scratch.cu_full, &cu_full)?;
        copy_i32s(exec.ctx, exec.stream, &scratch.cu_window, &cu_window)?;
        let grid_hw = [dimension(image.grid_h)?, dimension(image.grid_w)?];
        copy_i32s(exec.ctx, exec.stream, &scratch.grid_hw, &grid_hw)?;
        copy_i32s(exec.ctx, exec.stream, &scratch.cu_merge, &cu_full)?;

        // RoPE tables in windowed order.
        let (cos, sin) = vision_rope_tables(
            image.grid_h,
            image.grid_w,
            w.head_dim,
            w.rope_theta,
            &window_index,
        )
        .map_err(ModelError::InvalidInput)?;
        let half_dim = head_dim / 2;
        if cos.len() as u64 != patches_u64 * half_dim || sin.len() as u64 != patches_u64 * half_dim
        {
            return Err(ModelError::Backend(
                "vision RoPE table size mismatch".to_string(),
            ));
        }
        exec.ctx
            .copy_h2d(
                exec.stream,
                &device::f32s_to_ne_bytes(&cos),
                &scratch.cos,
                0,
            )
            .map_err(backend_error)?;
        exec.ctx
            .copy_h2d(
                exec.stream,
                &device::f32s_to_ne_bytes(&sin),
                &scratch.sin,
                0,
            )
            .map_err(backend_error)?;

        // Host-interpolated learned position table in raster patch order.
        let pos = interpolate_position_embeddings(
            &w.position_table,
            w.pos_emb_height,
            w.hidden_size,
            image.grid_h,
            image.grid_w,
        )
        .map_err(ModelError::InvalidInput)?;
        if pos.len() as u64 != patches_u64 * hidden {
            return Err(ModelError::Backend(
                "vision position embedding size mismatch".to_string(),
            ));
        }
        let pos_bytes = encode_f32_values(&pos, self.compute_dtype)
            .map_err(|error| ModelError::Weights(format!("vision position encode: {error}")))?;
        exec.ctx
            .copy_h2d(exec.stream, &pos_bytes, &scratch.pos_emb, 0)
            .map_err(backend_error)?;

        // 1) Official normalize+patchify layout, patch embedding + position.
        // The raw bytes are packed in official T,C,H,W order; with uniform
        // channel statistics the flags-0 normalize_patchify identity mapping
        // yields the exact normalized T,C,H,W patch layout expected by the
        // patch_embedding weight rows.
        exec.normalize_patchify(
            &scratch.raw,
            &scratch.patch_norm,
            IMAGE_MEAN,
            IMAGE_STD,
            patches_u64,
            w.patch_size as u64,
            w.patch_temporal as u64,
            patch_dim,
            0,
        )?;
        exec.linear(
            &scratch.patch_norm,
            &w.patch_embedding,
            None,
            &scratch.patch_emb,
            patches_u64,
            patch_dim,
            hidden,
        )?;
        exec.add(
            &scratch.patch_emb,
            &scratch.pos_emb,
            &scratch.hidden_a,
            patches_u64,
            hidden,
        )?;
        exec.layernorm(
            &scratch.hidden_a,
            &w.ln_pre_weight,
            &w.ln_pre_bias,
            &scratch.hidden_a,
            patches_u64,
            hidden,
            w.layer_norm_eps,
        )?;

        // 2) Window reorder then transformer layers.
        exec.row_gather(
            &scratch.hidden_a,
            &scratch.window_index,
            &scratch.hidden_b,
            patches_u64,
            hidden,
            false,
        )?;
        let mut current_is_b = true;
        for (layer_index, layer) in w.layers.iter().enumerate() {
            let current = if current_is_b {
                &scratch.hidden_b
            } else {
                &scratch.hidden_a
            };
            let next = if current_is_b {
                &scratch.hidden_a
            } else {
                &scratch.hidden_b
            };
            exec.layernorm(
                current,
                &layer.norm1_weight,
                &layer.norm1_bias,
                &scratch.normed,
                patches_u64,
                hidden,
                ENCODER_LAYER_NORM_EPS,
            )?;
            exec.linear(
                &scratch.normed,
                &layer.q_proj,
                Some(&layer.q_bias),
                &scratch.q,
                patches_u64,
                hidden,
                hidden,
            )?;
            exec.linear(
                &scratch.normed,
                &layer.k_proj,
                Some(&layer.k_bias),
                &scratch.k,
                patches_u64,
                hidden,
                hidden,
            )?;
            exec.linear(
                &scratch.normed,
                &layer.v_proj,
                Some(&layer.v_bias),
                &scratch.v,
                patches_u64,
                hidden,
                hidden,
            )?;
            exec.rope_2d(
                &scratch.q,
                &scratch.k,
                &scratch.cos,
                &scratch.sin,
                patches_u64,
                heads,
                head_dim,
                true,
            )?;
            let is_window = w.layer_types[layer_index] == VisionLayerType::WindowAttention;
            let (cu, num_seqs) = if is_window {
                let num_seqs = u32::try_from(cu_window.len() - 1).map_err(|_| {
                    ModelError::InvalidInput("vision window count overflow".to_string())
                })?;
                (&scratch.cu_window, num_seqs)
            } else {
                (&scratch.cu_full, 1u32)
            };
            exec.varlen_sdpa(
                &scratch.q,
                &scratch.k,
                &scratch.v,
                &scratch.attn_out,
                cu,
                num_seqs,
                patches_u64,
                heads,
                head_dim,
            )?;
            exec.linear(
                &scratch.attn_out,
                &layer.proj,
                Some(&layer.proj_bias),
                &scratch.normed,
                patches_u64,
                hidden,
                hidden,
            )?;
            exec.add(current, &scratch.normed, next, patches_u64, hidden)?;
            current_is_b = !current_is_b;
            let current = if current_is_b {
                &scratch.hidden_b
            } else {
                &scratch.hidden_a
            };
            let next = if current_is_b {
                &scratch.hidden_a
            } else {
                &scratch.hidden_b
            };
            exec.layernorm(
                current,
                &layer.norm2_weight,
                &layer.norm2_bias,
                &scratch.normed,
                patches_u64,
                hidden,
                ENCODER_LAYER_NORM_EPS,
            )?;
            exec.linear(
                &scratch.normed,
                &layer.fc1,
                Some(&layer.fc1_bias),
                &scratch.mlp_mid,
                patches_u64,
                hidden,
                intermediate,
            )?;
            let mlp_count = patches_u64.checked_mul(intermediate).ok_or_else(|| {
                ModelError::InvalidInput("vision GELU count overflows".to_string())
            })?;
            exec.gelu(&scratch.mlp_mid, &scratch.mlp_mid, mlp_count, false)?;
            exec.linear(
                &scratch.mlp_mid,
                &layer.fc2,
                Some(&layer.fc2_bias),
                &scratch.normed,
                patches_u64,
                intermediate,
                hidden,
            )?;
            exec.add(current, &scratch.normed, next, patches_u64, hidden)?;
            current_is_b = !current_is_b;
        }

        // 3) Reverse window reorder, ln_post, pixel-shuffle spatial merge.
        let current = if current_is_b {
            &scratch.hidden_b
        } else {
            &scratch.hidden_a
        };
        let reverse_dst = if current_is_b {
            &scratch.hidden_a
        } else {
            &scratch.hidden_b
        };
        exec.row_gather(
            current,
            &scratch.inverse_index,
            reverse_dst,
            patches_u64,
            hidden,
            false,
        )?;
        exec.layernorm(
            reverse_dst,
            &w.ln_post_weight,
            &w.ln_post_bias,
            reverse_dst,
            patches_u64,
            hidden,
            w.layer_norm_eps,
        )?;
        exec.spatial_merge_pixel_shuffle(
            reverse_dst,
            &scratch.grid_hw,
            &scratch.cu_merge,
            &scratch.merged,
            patches_u64,
            hidden,
            merge_size,
        )?;

        // 4) Adapter fc1 -> GELU -> fc2 -> GELU -> projection -> scaleless RMS.
        exec.linear(
            &scratch.merged,
            &w.adapter_fc1,
            None,
            &scratch.adapter_mid,
            merged_u64,
            merged_hidden,
            projector,
        )?;
        let adapter_count = merged_u64.checked_mul(projector).ok_or_else(|| {
            ModelError::InvalidInput("vision adapter count overflows".to_string())
        })?;
        exec.gelu(
            &scratch.adapter_mid,
            &scratch.adapter_mid,
            adapter_count,
            false,
        )?;
        exec.linear(
            &scratch.adapter_mid,
            &w.adapter_fc2,
            None,
            &scratch.adapter_out,
            merged_u64,
            projector,
            projector,
        )?;
        exec.gelu(
            &scratch.adapter_out,
            &scratch.adapter_out,
            adapter_count,
            false,
        )?;
        exec.linear(
            &scratch.adapter_out,
            &w.vision_projection,
            None,
            &scratch.proj_out,
            merged_u64,
            projector,
            text_hidden,
        )?;
        exec.rms_norm(
            &scratch.proj_out,
            &w.perception_norm_ones,
            &scratch.final_out,
            merged_u64,
            text_hidden,
            w.perception_norm_eps,
        )?;

        let row_bytes = text_hidden
            .checked_mul(self.elem_size)
            .ok_or_else(|| ModelError::Backend("vision output row bytes overflow".to_string()))?;
        let bytes = merged_u64
            .checked_mul(row_bytes)
            .ok_or_else(|| ModelError::Backend("vision output bytes overflow".to_string()))?;
        let dst_offset = u64::try_from(output_row)
            .ok()
            .and_then(|row| row.checked_mul(row_bytes))
            .ok_or_else(|| ModelError::Backend("vision output offset overflows".to_string()))?;
        exec.ctx
            .copy_d2d(
                exec.stream,
                output,
                dst_offset,
                &scratch.final_out,
                0,
                bytes,
            )
            .map_err(backend_error)?;
        Ok(())
    }
}

fn validate_image_geometry(
    weights: &VisionWeights,
    image: &VisionImage,
    index: usize,
) -> Result<(usize, usize), ModelError> {
    if image.grid_h == 0 || image.grid_w == 0 {
        return Err(ModelError::InvalidInput(format!(
            "vision image {index} grid must be positive"
        )));
    }
    if !image.grid_h.is_multiple_of(weights.merge_size)
        || !image.grid_w.is_multiple_of(weights.merge_size)
    {
        return Err(ModelError::InvalidInput(format!(
            "vision image {index} grid {}x{} is not divisible by merge_size {}",
            image.grid_h, image.grid_w, weights.merge_size
        )));
    }
    let expected_h = image
        .grid_h
        .checked_mul(weights.patch_size)
        .ok_or_else(|| ModelError::InvalidInput("vision image height overflows".to_string()))?;
    let expected_w = image
        .grid_w
        .checked_mul(weights.patch_size)
        .ok_or_else(|| ModelError::InvalidInput("vision image width overflows".to_string()))?;
    if image.image.height != expected_h || image.image.width != expected_w {
        return Err(ModelError::InvalidInput(format!(
            "vision image {index} pixels {}x{} do not match grid {}x{} * patch_size {}",
            image.image.width, image.image.height, image.grid_h, image.grid_w, weights.patch_size
        )));
    }
    let patches = image
        .grid_h
        .checked_mul(image.grid_w)
        .ok_or_else(|| ModelError::InvalidInput("vision patch count overflows".to_string()))?;
    let merged = (image.grid_h / weights.merge_size)
        .checked_mul(image.grid_w / weights.merge_size)
        .ok_or_else(|| ModelError::InvalidInput("vision merged count overflows".to_string()))?;
    Ok((patches, merged))
}
