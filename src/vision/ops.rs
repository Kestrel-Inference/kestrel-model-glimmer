// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Vision tower scratch allocation and typed op helpers over the generic
//! `kestrel.vision.ops` extension and generic backend ops.

use kestrel_backend::{Buffer, Context, PreparedWeight, Stream, TensorView};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT8};
use kestrel_models::device::{self, AddOp, LinearOp, RmsNormOp};
use kestrel_models::{ModelError, error::backend_error};
use kestrel_vision_ext::{
    GeluArgs, LayernormArgs, NormalizePatchifyArgs, Rope2dArgs, RowGatherArgs, SpatialMergeArgs,
    VarlenSdpaArgs, VisionOps,
};

use crate::vision::weights::VisionWeights;

pub(crate) fn require_vision_ops(ops: Option<VisionOps>) -> Result<VisionOps, ModelError> {
    ops.ok_or_else(|| {
        ModelError::Unsupported(
            "kestrel.vision.ops extension is unavailable for Muse-Glimmer vision".to_string(),
        )
    })
}

pub(crate) struct Scratch {
    pub(crate) raw: Buffer,
    pub(crate) patch_norm: Buffer,
    pub(crate) patch_emb: Buffer,
    pub(crate) pos_emb: Buffer,
    pub(crate) hidden_a: Buffer,
    pub(crate) hidden_b: Buffer,
    pub(crate) normed: Buffer,
    pub(crate) q: Buffer,
    pub(crate) k: Buffer,
    pub(crate) v: Buffer,
    pub(crate) attn_out: Buffer,
    pub(crate) mlp_mid: Buffer,
    pub(crate) cos: Buffer,
    pub(crate) sin: Buffer,
    pub(crate) window_index: Buffer,
    pub(crate) inverse_index: Buffer,
    pub(crate) cu_full: Buffer,
    pub(crate) cu_window: Buffer,
    pub(crate) grid_hw: Buffer,
    pub(crate) cu_merge: Buffer,
    pub(crate) merged: Buffer,
    pub(crate) adapter_mid: Buffer,
    pub(crate) adapter_out: Buffer,
    pub(crate) proj_out: Buffer,
    pub(crate) final_out: Buffer,
}

impl Scratch {
    pub(crate) fn allocate(
        ctx: &Context,
        weights: &VisionWeights,
        elem_size: u64,
        max_patches: usize,
        max_merged: usize,
    ) -> Result<Self, ModelError> {
        let patches = u64::try_from(max_patches.max(1))
            .map_err(|_| ModelError::InvalidInput("vision patch count overflows".to_string()))?;
        let merged = u64::try_from(max_merged.max(1))
            .map_err(|_| ModelError::InvalidInput("vision merged count overflows".to_string()))?;
        let hidden = weights.hidden_size as u64;
        let inter = weights.intermediate_size as u64;
        let patch_dim = weights.patch_dim as u64;
        let merged_hidden = weights.merged_hidden_size as u64;
        let projector = weights.projector_hidden_size as u64;
        let text_hidden = weights.text_hidden_size as u64;
        let half_dim = u64::try_from(weights.head_dim / 2)
            .map_err(|_| ModelError::Config("vision rope width overflows".to_string()))?;
        let indices = patches.checked_add(2).ok_or_else(|| {
            ModelError::InvalidInput("vision index capacity overflows".to_string())
        })?;
        let patch_bytes = patches.checked_mul(patch_dim).ok_or_else(|| {
            ModelError::InvalidInput("vision raw patch bytes overflow".to_string())
        })?;
        Ok(Self {
            raw: device::alloc_shape(ctx, &[patch_bytes], 1)?,
            patch_norm: device::alloc_shape(ctx, &[patches, patch_dim], elem_size)?,
            patch_emb: device::alloc_shape(ctx, &[patches, hidden], elem_size)?,
            pos_emb: device::alloc_shape(ctx, &[patches, hidden], elem_size)?,
            hidden_a: device::alloc_shape(ctx, &[patches, hidden], elem_size)?,
            hidden_b: device::alloc_shape(ctx, &[patches, hidden], elem_size)?,
            normed: device::alloc_shape(ctx, &[patches, hidden], elem_size)?,
            q: device::alloc_shape(ctx, &[patches, hidden], elem_size)?,
            k: device::alloc_shape(ctx, &[patches, hidden], elem_size)?,
            v: device::alloc_shape(ctx, &[patches, hidden], elem_size)?,
            attn_out: device::alloc_shape(ctx, &[patches, hidden], elem_size)?,
            mlp_mid: device::alloc_shape(ctx, &[patches, inter], elem_size)?,
            cos: device::alloc_shape(ctx, &[patches, half_dim], 4)?,
            sin: device::alloc_shape(ctx, &[patches, half_dim], 4)?,
            window_index: device::alloc_shape(ctx, &[patches], 4)?,
            inverse_index: device::alloc_shape(ctx, &[patches], 4)?,
            cu_full: device::alloc_shape(ctx, &[3], 4)?,
            cu_window: device::alloc_shape(ctx, &[indices], 4)?,
            grid_hw: device::alloc_shape(ctx, &[1, 2], 4)?,
            cu_merge: device::alloc_shape(ctx, &[2], 4)?,
            merged: device::alloc_shape(ctx, &[merged, merged_hidden], elem_size)?,
            adapter_mid: device::alloc_shape(ctx, &[merged, projector], elem_size)?,
            adapter_out: device::alloc_shape(ctx, &[merged, projector], elem_size)?,
            proj_out: device::alloc_shape(ctx, &[merged, text_hidden], elem_size)?,
            final_out: device::alloc_shape(ctx, &[merged, text_hidden], elem_size)?,
        })
    }
}

pub(crate) fn dense<'a>(
    buffer: &'a Buffer,
    dtype: u32,
    shape: &[u64],
) -> Result<TensorView<'a>, ModelError> {
    TensorView::dense(buffer, dtype, shape).map_err(backend_error)
}

pub(crate) struct VisionExecutor<'a> {
    pub(crate) ctx: &'a Context,
    pub(crate) stream: &'a Stream,
    pub(crate) ops: VisionOps,
    pub(crate) dtype: u32,
}

impl VisionExecutor<'_> {
    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub(crate) fn linear(
        &self,
        input: &Buffer,
        weight: &PreparedWeight,
        bias: Option<&Buffer>,
        out: &Buffer,
        rows: u64,
        input_width: u64,
        output_width: u64,
    ) -> Result<(), ModelError> {
        device::gemm(
            self.ctx,
            self.stream,
            self.dtype,
            &LinearOp {
                input,
                weight,
                bias,
                out,
                rows,
                input_width,
                output_width,
            },
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub(crate) fn layernorm(
        &self,
        input: &Buffer,
        weight: &Buffer,
        bias: &Buffer,
        out: &Buffer,
        rows: u64,
        cols: u64,
        eps: f32,
    ) -> Result<(), ModelError> {
        let rows_u32 = device::to_u32(rows, "vision layernorm rows")?;
        let cols_u32 = device::to_u32(cols, "vision layernorm cols")?;
        self.ops
            .layernorm(
                self.ctx,
                self.stream,
                &LayernormArgs {
                    input: dense(input, self.dtype, &[rows, cols])?,
                    weight: dense(weight, self.dtype, &[cols])?,
                    bias: Some(dense(bias, self.dtype, &[cols])?),
                    out: dense(out, self.dtype, &[rows, cols])?,
                    rows: rows_u32,
                    cols: cols_u32,
                    eps,
                },
            )
            .map_err(backend_error)
    }

    pub(crate) fn gelu(
        &self,
        input: &Buffer,
        out: &Buffer,
        count: u64,
        tanh: bool,
    ) -> Result<(), ModelError> {
        let count_u32 = device::to_u32(count, "vision gelu count")?;
        self.ops
            .gelu(
                self.ctx,
                self.stream,
                &GeluArgs {
                    input: dense(input, self.dtype, &[count])?,
                    out: dense(out, self.dtype, &[count])?,
                    count: count_u32,
                    flags: if tanh { 1 } else { 0 },
                },
            )
            .map_err(backend_error)
    }

    pub(crate) fn add(
        &self,
        a: &Buffer,
        b: &Buffer,
        out: &Buffer,
        rows: u64,
        cols: u64,
    ) -> Result<(), ModelError> {
        device::add(
            self.ctx,
            self.stream,
            self.dtype,
            &AddOp {
                a,
                b,
                out,
                rows,
                cols,
            },
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub(crate) fn rope_2d(
        &self,
        q: &Buffer,
        k: &Buffer,
        cos: &Buffer,
        sin: &Buffer,
        tokens: u64,
        heads: u64,
        head_dim: u64,
        neox: bool,
    ) -> Result<(), ModelError> {
        let tokens_u32 = device::to_u32(tokens, "vision rope tokens")?;
        let heads_u32 = device::to_u32(heads, "vision rope heads")?;
        let head_dim_u32 = device::to_u32(head_dim, "vision rope head_dim")?;
        let width = heads
            .checked_mul(head_dim)
            .ok_or_else(|| ModelError::Backend("vision heads*head_dim overflows".to_string()))?;
        let half_dim = head_dim / 2;
        self.ops
            .rope_2d(
                self.ctx,
                self.stream,
                &Rope2dArgs {
                    q: dense(q, self.dtype, &[tokens, width])?,
                    k: dense(k, self.dtype, &[tokens, width])?,
                    cos: dense(cos, KESTREL_DTYPE_F32, &[tokens, half_dim])?,
                    sin: dense(sin, KESTREL_DTYPE_F32, &[tokens, half_dim])?,
                    tokens: tokens_u32,
                    num_q_heads: heads_u32,
                    num_kv_heads: heads_u32,
                    head_dim: head_dim_u32,
                    flags: if neox { 1 } else { 0 },
                },
            )
            .map_err(backend_error)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub(crate) fn varlen_sdpa(
        &self,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        out: &Buffer,
        cu_seqlens: &Buffer,
        num_seqs: u32,
        tokens: u64,
        heads: u64,
        head_dim: u64,
    ) -> Result<(), ModelError> {
        let width = heads
            .checked_mul(head_dim)
            .ok_or_else(|| ModelError::Backend("vision attention width overflows".to_string()))?;
        let heads_u32 = device::to_u32(heads, "vision attention heads")?;
        let head_dim_u32 = device::to_u32(head_dim, "vision attention head_dim")?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        self.ops
            .varlen_sdpa(
                self.ctx,
                self.stream,
                &VarlenSdpaArgs {
                    q: dense(q, self.dtype, &[tokens, width])?,
                    k: dense(k, self.dtype, &[tokens, width])?,
                    v: dense(v, self.dtype, &[tokens, width])?,
                    out: dense(out, self.dtype, &[tokens, width])?,
                    cu_seqlens: dense(cu_seqlens, KESTREL_DTYPE_INT32, &[u64::from(num_seqs) + 1])?,
                    softmax_scale: scale,
                    num_seqs,
                    num_q_heads: heads_u32,
                    num_kv_heads: heads_u32,
                    head_dim: head_dim_u32,
                    flags: 0,
                },
            )
            .map_err(backend_error)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub(crate) fn row_gather(
        &self,
        src: &Buffer,
        indices: &Buffer,
        dst: &Buffer,
        rows: u64,
        cols: u64,
        zero_negative: bool,
    ) -> Result<(), ModelError> {
        self.ops
            .row_gather(
                self.ctx,
                self.stream,
                &RowGatherArgs {
                    src: dense(src, self.dtype, &[rows, cols])?,
                    indices: dense(indices, KESTREL_DTYPE_INT32, &[rows])?,
                    dst: dense(dst, self.dtype, &[rows, cols])?,
                    flags: if zero_negative { 1 } else { 0 },
                },
            )
            .map_err(backend_error)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub(crate) fn spatial_merge_pixel_shuffle(
        &self,
        input: &Buffer,
        grid_hw: &Buffer,
        cu_seqlens: &Buffer,
        output: &Buffer,
        num_patches: u64,
        hidden_size: u64,
        merge_size: u64,
    ) -> Result<(), ModelError> {
        let num_patches_u32 = device::to_u32(num_patches, "vision merge patches")?;
        let hidden_u32 = device::to_u32(hidden_size, "vision merge hidden")?;
        let merge_u32 = device::to_u32(merge_size, "vision merge size")?;
        let merged_hidden = hidden_size
            .checked_mul(merge_size)
            .and_then(|value| value.checked_mul(merge_size))
            .ok_or_else(|| ModelError::Backend("vision merged width overflows".to_string()))?;
        let merged_rows = num_patches
            .checked_div(merge_size * merge_size)
            .ok_or_else(|| ModelError::InvalidInput("vision merge size is zero".to_string()))?;
        self.ops
            .spatial_merge(
                self.ctx,
                self.stream,
                &SpatialMergeArgs {
                    input: dense(input, self.dtype, &[num_patches, hidden_size])?,
                    output: dense(output, self.dtype, &[merged_rows, merged_hidden])?,
                    grid_hw: dense(grid_hw, KESTREL_DTYPE_INT32, &[1, 2])?,
                    cu_seqlens: dense(cu_seqlens, KESTREL_DTYPE_INT32, &[2])?,
                    num_images: 1,
                    num_patches: num_patches_u32,
                    hidden_size: hidden_u32,
                    merge_size: merge_u32,
                    flags: 1,
                },
            )
            .map_err(backend_error)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub(crate) fn normalize_patchify(
        &self,
        src: &Buffer,
        dst: &Buffer,
        mean: [f32; 3],
        std: [f32; 3],
        num_patches: u64,
        patch_size: u64,
        temporal_patch_size: u64,
        patch_dim: u64,
        flags: u32,
    ) -> Result<(), ModelError> {
        let num_patches_u32 = device::to_u32(num_patches, "vision patchify patches")?;
        let patch_size_u32 = device::to_u32(patch_size, "vision patchify patch_size")?;
        let temporal_u32 =
            device::to_u32(temporal_patch_size, "vision patchify temporal_patch_size")?;
        let patch_dim_u32 = device::to_u32(patch_dim, "vision patchify patch_dim")?;
        self.ops
            .normalize_patchify(
                self.ctx,
                self.stream,
                &NormalizePatchifyArgs {
                    src: dense(src, KESTREL_DTYPE_UINT8, &[num_patches, patch_dim])?,
                    dst: dense(dst, self.dtype, &[num_patches, patch_dim])?,
                    mean,
                    std,
                    num_patches: num_patches_u32,
                    patch_size: patch_size_u32,
                    temporal_patch_size: temporal_u32,
                    patch_dim: patch_dim_u32,
                    flags,
                },
            )
            .map_err(backend_error)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub(crate) fn rms_norm(
        &self,
        input: &Buffer,
        weight: &Buffer,
        out: &Buffer,
        rows: u64,
        hidden: u64,
        eps: f32,
    ) -> Result<(), ModelError> {
        device::rms_norm(
            self.ctx,
            self.stream,
            self.dtype,
            &RmsNormOp {
                input,
                weight,
                out,
                rows,
                hidden,
                eps,
            },
        )
    }
}

pub(crate) fn copy_i32s(
    ctx: &Context,
    stream: &Stream,
    buffer: &Buffer,
    values: &[i32],
) -> Result<(), ModelError> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &value in values {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    ctx.copy_h2d(stream, &bytes, buffer, 0)
        .map_err(backend_error)
}

#[cfg(test)]
mod tests {
    use super::require_vision_ops;
    use kestrel_models::ModelError;

    #[test]
    fn missing_vision_extension_fails_closed() {
        let error = require_vision_ops(None).expect_err("missing extension must fail closed");
        assert!(matches!(error, ModelError::Unsupported(_)));
        assert!(error.to_string().contains("kestrel.vision.ops"));
    }
}
