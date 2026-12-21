// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Muse-Glimmer vision geometry matching the official image processor and
//! `transformers/vision_utils.py` helpers: smart resize under
//! `max_image_tokens`, window-index ordering, 2D position ids, axial RoPE
//! tables, position-table interpolation and pixel-shuffle indices.

use crate::config::GlimmerVisionConfig;

/// Neutral media placeholder emitted by the host chat sanitizer.
pub const MEDIA_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";
/// Official image normalization mean (all channels `0.5`).
pub const IMAGE_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
/// Official image normalization standard deviation (all channels `0.5`).
pub const IMAGE_STD: [f32; 3] = [0.5, 0.5, 0.5];
/// `MuseGlimmerVisionEncoderLayer` hardcodes `eps=1e-5` for `norm1`/`norm2`.
pub const ENCODER_LAYER_NORM_EPS: f32 = 1e-5;

/// Planned resized image geometry for one image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionGrid {
    pub resized_height: usize,
    pub resized_width: usize,
    /// Patch grid dimensions (`resized / patch_size`, divisible by `merge_size`).
    pub grid_h: usize,
    pub grid_w: usize,
    /// Post-merge grid (`grid / merge_size`) matching visual feature rows.
    pub merged_h: usize,
    pub merged_w: usize,
}

impl VisionGrid {
    #[inline]
    pub fn num_patches(self) -> usize {
        self.grid_h * self.grid_w
    }

    #[inline]
    pub fn num_merged_tokens(self) -> usize {
        self.merged_h * self.merged_w
    }

    /// Prompt tokens occupied by one image: `<|image_start|>`, the merged
    /// visual tokens and `<|image_end|>`.
    #[inline]
    pub fn prompt_token_count(self) -> usize {
        self.num_merged_tokens().saturating_add(2)
    }
}

/// Official `smart_resize`: pick the integer grid closest to the input aspect
/// ratio under the merged-token cap. Returns resized pixels.
pub fn smart_resize(
    height: usize,
    width: usize,
    patch_size: usize,
    max_tokens: usize,
) -> Result<(usize, usize), String> {
    if height == 0 || width == 0 || patch_size == 0 || max_tokens == 0 {
        return Err(
            "smart_resize requires positive height, width, patch_size and max_tokens".to_string(),
        );
    }
    let ideal_h = height as f64 / patch_size as f64;
    let ideal_w = width as f64 / patch_size as f64;
    let ratio = if ideal_h > 0.0 {
        ideal_w / ideal_h
    } else {
        1.0
    };
    let (mut ideal_h, mut ideal_w) = (ideal_h, ideal_w);
    if ideal_h * ideal_w > max_tokens as f64 {
        ideal_h = (max_tokens as f64 / ratio).sqrt();
        ideal_w = ideal_h * ratio;
    }
    let hs = [grid_index(ideal_h.floor())?, grid_index(ideal_h.ceil())?];
    let ws = [grid_index(ideal_w.floor())?, grid_index(ideal_w.ceil())?];
    let mut candidates = Vec::new();
    for h in hs {
        for w in ws {
            if h > 0 && w > 0 && h <= max_tokens / w {
                candidates.push((h, w));
            }
        }
    }
    if candidates.is_empty() {
        // Sub-cell axes still need one cell. Bound the long axis by the
        // remaining budget after rounding the short axis up to one.
        let h = grid_index(ideal_h.round_ties_even())?.clamp(1, max_tokens);
        let w = grid_index(ideal_w.round_ties_even())?.clamp(1, max_tokens / h);
        candidates.push((h, w));
    }
    let target_ratio = height as f64 / width as f64;
    let mut best = candidates[0];
    let mut best_error = ((best.0 as f64 / best.1 as f64) - target_ratio).abs();
    for &candidate in &candidates[1..] {
        let error = ((candidate.0 as f64 / candidate.1 as f64) - target_ratio).abs();
        if error < best_error {
            best = candidate;
            best_error = error;
        }
    }
    let resized_h = best
        .0
        .checked_mul(patch_size)
        .ok_or_else(|| "smart_resize height overflow".to_string())?;
    let resized_w = best
        .1
        .checked_mul(patch_size)
        .ok_or_else(|| "smart_resize width overflow".to_string())?;
    Ok((resized_h, resized_w))
}

pub(super) fn grid_index(value: f64) -> Result<usize, String> {
    if !(0.0..2f64.powi(usize::BITS.cast_signed())).contains(&value) || value.fract() != 0.0 {
        return Err("vision grid index is not a representable whole number".into());
    }
    Ok(value as usize)
}

/// Plans the resized geometry for one image using the official
/// `patch_size * merge_size` cell and `max_image_tokens` cap.
pub fn plan_vision_grid(
    vision: &GlimmerVisionConfig,
    width: usize,
    height: usize,
) -> Result<VisionGrid, String> {
    if width == 0 || height == 0 {
        return Err(format!(
            "image dimensions must be positive (got {width}x{height})"
        ));
    }
    if vision.patch_size == 0 || vision.merge_size == 0 {
        return Err("vision patch_size and merge_size must be positive".to_string());
    }
    let factor = vision
        .patch_size
        .checked_mul(vision.merge_size)
        .ok_or_else(|| "vision patch_size * merge_size overflows".to_string())?;
    let (resized_h, resized_w) = smart_resize(height, width, factor, vision.max_image_tokens)?;
    let grid_h = resized_h / vision.patch_size;
    let grid_w = resized_w / vision.patch_size;
    if !grid_h.is_multiple_of(vision.merge_size) || !grid_w.is_multiple_of(vision.merge_size) {
        return Err(format!(
            "vision grid {grid_h}x{grid_w} is not divisible by merge_size {}",
            vision.merge_size
        ));
    }
    Ok(VisionGrid {
        resized_height: resized_h,
        resized_width: resized_w,
        grid_h,
        grid_w,
        merged_h: grid_h / vision.merge_size,
        merged_w: grid_w / vision.merge_size,
    })
}

fn reserve_table<T>(len: usize) -> Result<Vec<T>, String> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|e| format!("vision table of {len} entries: {e}"))?;
    Ok(values)
}

/// Official `get_vision_position_ids` spatial ordering (no temporal frame
/// repetition for still images), returned as `[h_pos, w_pos]` pairs in the
/// encoder's merged block order.
pub fn vision_position_ids(
    grid_h: usize,
    grid_w: usize,
    spatial_merge_size: usize,
) -> Result<Vec<[usize; 2]>, String> {
    if grid_h == 0 || grid_w == 0 || spatial_merge_size == 0 {
        return Err("vision position ids require positive grid and merge size".to_string());
    }
    if !grid_h.is_multiple_of(spatial_merge_size) || !grid_w.is_multiple_of(spatial_merge_size) {
        return Err(format!(
            "grid {grid_h}x{grid_w} is not divisible by spatial_merge_size {spatial_merge_size}"
        ));
    }
    let count = grid_h
        .checked_mul(grid_w)
        .ok_or_else(|| "vision position id count overflows".to_string())?;
    let mut positions = reserve_table(count)?;
    let blocks_h = grid_h / spatial_merge_size;
    let blocks_w = grid_w / spatial_merge_size;
    for block_h in 0..blocks_h {
        for block_w in 0..blocks_w {
            for in_h in 0..spatial_merge_size {
                for in_w in 0..spatial_merge_size {
                    positions.push([
                        block_h * spatial_merge_size + in_h,
                        block_w * spatial_merge_size + in_w,
                    ]);
                }
            }
        }
    }
    Ok(positions)
}

/// Official `get_vision_window_index` for a single still image with
/// `spatial_merge_size = 1`: returns `(window_index, cu_window_seqlens)`.
///
/// `window_size` is `pos_emb_height * patch_size`; the window grid is
/// `window_size / spatial_merge_size / patch_size` patches per side. Padding
/// mirrors the official formula (a full padded window when the grid dimension
/// is already divisible); empty windows disappear through
/// `unique_consecutive` on the cumulative boundaries.
pub fn vision_window_plan(
    grid_h: usize,
    grid_w: usize,
    window_size: usize,
    patch_size: usize,
) -> Result<(Vec<i32>, Vec<i32>), String> {
    if grid_h == 0 || grid_w == 0 || patch_size == 0 || window_size == 0 {
        return Err("vision window plan dimensions must be positive".to_string());
    }
    if !window_size.is_multiple_of(patch_size) {
        return Err(format!(
            "vision window_size {window_size} is not divisible by patch_size {patch_size}"
        ));
    }
    let window = window_size / patch_size;
    if window == 0 {
        return Err("vision window patch size must be positive".to_string());
    }
    let total = grid_h
        .checked_mul(grid_w)
        .ok_or_else(|| "vision patch grid overflows".to_string())?;
    i32::try_from(total).map_err(|_| "vision window seqlens exceed i32")?;
    let windows = grid_h.div_ceil(window) * grid_w.div_ceil(window);
    let mut index = reserve_table(total)?;
    let mut cu = reserve_table(windows + 1)?;
    cu.push(0);
    // Only visit real patches. Empty padding windows have no sequence boundary.
    for top in (0..grid_h).step_by(window) {
        for left in (0..grid_w).step_by(window) {
            for row in top..top.saturating_add(window).min(grid_h) {
                for col in left..left.saturating_add(window).min(grid_w) {
                    index.push(
                        i32::try_from(row * grid_w + col)
                            .map_err(|_| "vision window index exceeds i32")?,
                    );
                }
            }
            cu.push(i32::try_from(index.len()).map_err(|_| "vision window seqlens exceed i32")?);
        }
    }
    Ok((index, cu))
}

/// Official axial 2D RoPE `(cos, sin)` tables `[tokens, head_dim / 2]` for the
/// windowed patch order, ready for `rope_2d` with the NeoX split-half flag.
///
/// `inv_freq` uses `head_dim / 2` spatial frequencies with
/// `theta^(-(2j)/(head_dim/2))`. Position ids are flipped and offset by `+1`
/// (`[w + 1, h + 1]`); flattened frequencies are `[w_freqs, h_freqs]` and
/// duplicated by `rope_2d`'s NeoX pairing.
pub fn vision_rope_tables(
    grid_h: usize,
    grid_w: usize,
    head_dim: usize,
    rope_theta: f64,
    window_index: &[i32],
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if head_dim < 4 || !head_dim.is_multiple_of(4) {
        return Err(format!(
            "vision head_dim {head_dim} must be positive and divisible by 4 for 2D RoPE"
        ));
    }
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err("vision rope_theta must be finite and positive".to_string());
    }
    let total = grid_h
        .checked_mul(grid_w)
        .ok_or("vision patch count overflows")?;
    if total == 0 || window_index.len() != total {
        return Err(format!(
            "invalid vision grid {grid_h}x{grid_w} for {} indices",
            window_index.len()
        ));
    }
    let half_dim = head_dim / 2;
    let quarter = half_dim / 2;
    let elements = total
        .checked_mul(half_dim)
        .ok_or("vision RoPE table size overflows")?;
    let mut cos = reserve_table(elements)?;
    let mut sin = reserve_table(elements)?;
    let mut inv_freq = reserve_table(quarter)?;
    for j in 0..quarter {
        let exponent = (2 * j) as f64 / half_dim as f64;
        inv_freq.push(super::feature_f32(1.0 / rope_theta.powf(exponent)));
    }
    for &window_value in window_index {
        let orig = usize::try_from(window_value)
            .map_err(|_| format!("negative window index {window_value}"))?;
        if orig >= total {
            return Err(format!(
                "vision window index {orig} out of range for {total} patches"
            ));
        }
        // Merge size one has ordinary raster order.
        let w_index = (orig % grid_w + 1) as f32;
        let h_index = (orig / grid_w + 1) as f32;
        for &freq in &inv_freq {
            let angle = w_index * freq;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
        for &freq in &inv_freq {
            let angle = h_index * freq;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    Ok((cos, sin))
}

fn axis_taps(index: usize, size: usize, side: usize) -> Result<([usize; 2], [f32; 2]), String> {
    let index_f = index as f32;
    let size_f = size as f32;
    let side_f = side as f32;
    // `index.to(float32)` arithmetic mirroring vision_utils.py.
    let src = (index_f + 0.5) * side_f / size_f - 0.5;
    let floor = src.floor();
    let mut taps = [0usize; 2];
    let mut weights = [0.0f32; 2];
    for (offset, (tap, weight)) in taps.iter_mut().zip(weights.iter_mut()).enumerate() {
        let raw = f64::from(floor) + offset as f64;
        if (0.0..side as f64).contains(&raw) {
            *tap = grid_index(raw)?;
            let distance = (src - (floor + offset as f32)).abs();
            *weight = (1.0 - distance).max(0.0);
        }
    }
    Ok((taps, weights))
}

/// Official `get_vision_interpolation_indices_and_weights` host evaluation for
/// still images: resamples the learned `side × side` position-embedding table
/// onto each image's patch grid with bilinear taps, `align_corners=False` and
/// zero padding. Returns `[num_patches, hidden]` position embeddings in patch
/// raster order.
pub fn interpolate_position_embeddings(
    table: &[f32],
    side: usize,
    hidden: usize,
    grid_h: usize,
    grid_w: usize,
) -> Result<Vec<f32>, String> {
    if side == 0 || hidden == 0 || grid_h == 0 || grid_w == 0 {
        return Err("position interpolation dimensions must be positive".to_string());
    }
    let expected = side
        .checked_mul(side)
        .and_then(|rows| rows.checked_mul(hidden))
        .ok_or_else(|| "position table size overflows".to_string())?;
    if table.len() != expected {
        return Err(format!(
            "position table has {} values, expected {expected}",
            table.len()
        ));
    }
    let patches = grid_h
        .checked_mul(grid_w)
        .ok_or_else(|| "position interpolation patch count overflows".to_string())?;
    // Official call passes `grid_thw[:, [0, 2, 1]]` (swapped W/H) into the
    // helper with `spatial_merge_size=1`: sequence index `within` decodes to
    // row = within // grid_h (target extent W) and col = within % grid_h
    // (target extent H). Precompute per-axis taps over those coordinate ranges.
    let entries = patches
        .checked_mul(hidden)
        .ok_or("position interpolation table overflows")?;
    let mut output = reserve_table(entries)?;
    let mut row_taps = reserve_table(grid_w)?;
    let mut col_taps = reserve_table(grid_h)?;
    for row in 0..grid_w {
        row_taps.push(axis_taps(row, grid_w, side)?);
    }
    for col in 0..grid_h {
        col_taps.push(axis_taps(col, grid_h, side)?);
    }
    let mut acc = reserve_table(hidden)?;
    acc.resize(hidden, 0.0f64);
    for patch in 0..patches {
        let row = patch / grid_h;
        let col = patch % grid_h;
        let (h_taps, h_weights) = row_taps[row];
        let (w_taps, w_weights) = col_taps[col];
        acc.fill(0.0);
        for (h_pos, &h_tap) in h_taps.iter().enumerate() {
            for (w_pos, &w_tap) in w_taps.iter().enumerate() {
                let weight = h_weights[h_pos] * w_weights[w_pos];
                if weight == 0.0 {
                    continue;
                }
                let base = (h_tap * side + w_tap) * hidden;
                let weight = weight as f64;
                for (channel, dst) in acc.iter_mut().enumerate() {
                    *dst += f64::from(table[base + channel]) * weight;
                }
            }
        }
        output.extend(acc.iter().copied().map(super::feature_f32));
    }
    Ok(output)
}

/// Official `get_vision_pixel_shuffle_index` for one image: `merge_size ×
/// merge_size` blocks emitted row-major with sub-patches row-major inside.
pub fn vision_pixel_shuffle_indices(
    grid_h: usize,
    grid_w: usize,
    merge_size: usize,
) -> Result<Vec<usize>, String> {
    if grid_h == 0 || grid_w == 0 || merge_size == 0 {
        return Err("pixel shuffle dimensions must be positive".to_string());
    }
    if !grid_h.is_multiple_of(merge_size) || !grid_w.is_multiple_of(merge_size) {
        return Err(format!(
            "grid {grid_h}x{grid_w} is not divisible by merge_size {merge_size}"
        ));
    }
    let count = grid_h
        .checked_mul(grid_w)
        .ok_or("pixel shuffle grid overflows")?;
    let mut indices = reserve_table(count)?;
    for block_h in 0..(grid_h / merge_size) {
        for block_w in 0..(grid_w / merge_size) {
            for in_h in 0..merge_size {
                for in_w in 0..merge_size {
                    let row = block_h * merge_size + in_h;
                    let col = block_w * merge_size + in_w;
                    indices.push(row * grid_w + col);
                }
            }
        }
    }
    Ok(indices)
}

/// Inverse permutation for `window_index` (official `argsort(window_index)`
/// applied as `hidden[reverse_indices, :]`), returned as gather indices.
pub fn inverse_window_index(window_index: &[i32]) -> Result<Vec<i32>, String> {
    let total = window_index.len();
    let mut inverse = vec![-1i32; total];
    for (position, &value) in window_index.iter().enumerate() {
        let orig = usize::try_from(value).map_err(|_| format!("negative window index {value}"))?;
        if orig >= total {
            return Err(format!("window index {orig} exceeds patch count {total}"));
        }
        if inverse[orig] != -1 {
            return Err(format!("window index value {orig} is duplicated"));
        }
        inverse[orig] =
            i32::try_from(position).map_err(|_| "window position exceeds i32".to_string())?;
    }
    Ok(inverse)
}

#[cfg(test)]
#[path = "geometry_tests.rs"]
mod tests;
