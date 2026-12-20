// SPDX-License-Identifier: Apache-2.0
#![allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]

//! Independent naive host reference for the Muse-Glimmer vision tower,
//! mirroring `modeling_muse_glimmer.py` formulas directly in f64/f32 Rust.

use std::collections::BTreeMap;

use kestrel_model_glimmer::GlimmerConfig;
use kestrel_model_glimmer::config::VisionLayerType;
use kestrel_model_glimmer::vision::{
    VisionGrid, interpolate_position_embeddings, inverse_window_index, plan_vision_grid,
    resize_rgb_lanczos, vision_pixel_shuffle_indices, vision_position_ids, vision_window_plan,
};
use kestrel_vision::RgbImage;

use super::TensorData;

pub struct NaiveVision {
    config: GlimmerConfig,
    tensors: BTreeMap<String, Vec<f32>>,
}

impl NaiveVision {
    pub fn from_raw_weights(
        config: &GlimmerConfig,
        weights: &BTreeMap<String, TensorData>,
    ) -> Self {
        let tensors = weights
            .iter()
            .map(|(name, data)| (name.clone(), data.values.clone()))
            .collect();
        Self {
            config: config.clone(),
            tensors,
        }
    }

    fn tensor(&self, name: &str) -> &[f32] {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("naive vision missing tensor {name}"))
    }

    pub fn encode(&self, original: &RgbImage) -> (Vec<Vec<f32>>, VisionGrid) {
        let vision = self.config.vision.as_ref().expect("vision config");
        let grid = plan_vision_grid(vision, original.width, original.height).expect("grid");
        let resized =
            resize_rgb_lanczos(original, grid.resized_height, grid.resized_width).expect("resize");
        let patch_size = vision.patch_size;
        let temporal = vision.patch_temporal;
        let hidden = vision.hidden_size;
        let intermediate = vision.intermediate_size;
        let heads = vision.num_attention_heads;
        let head_dim = hidden / heads;
        let merge = vision.merge_size;
        let merge_squared = merge * merge;
        let patches = grid.grid_h * grid.grid_w;
        let patch_dim = temporal * 3 * patch_size * patch_size;

        // Official normalized T,C,patch-row,patch-col patch layout.
        let mut patch_values = vec![0.0f32; patches * patch_dim];
        for patch_y in 0..grid.grid_h {
            for patch_x in 0..grid.grid_w {
                let patch_index = patch_y * grid.grid_w + patch_x;
                for t in 0..temporal {
                    for channel in 0..3 {
                        for dy in 0..patch_size {
                            for dx in 0..patch_size {
                                let y = patch_y * patch_size + dy;
                                let x = patch_x * patch_size + dx;
                                let byte =
                                    f64::from(resized.data[(y * resized.width + x) * 3 + channel]);
                                let value = ((byte / 255.0 - 0.5) / 0.5) as f32;
                                let offset = t * (3 * patch_size * patch_size)
                                    + channel * (patch_size * patch_size)
                                    + dy * patch_size
                                    + dx;
                                patch_values[patch_index * patch_dim + offset] = value;
                            }
                        }
                    }
                }
            }
        }
        let mut hidden_rows = linear(
            &patch_values,
            patches,
            patch_dim,
            self.tensor("model.vision_tower.patch_embedder.patch_embedding.weight"),
            None,
            hidden,
        );
        let pos = interpolate_position_embeddings(
            self.tensor("model.vision_tower.patch_embedder.position_embedding_table.weight"),
            vision.pos_emb_height,
            hidden,
            grid.grid_h,
            grid.grid_w,
        )
        .expect("position interp");
        for (dst, value) in hidden_rows.iter_mut().zip(pos.iter()) {
            *dst += *value;
        }
        let ln_pre_weight = self.tensor("model.vision_tower.ln_pre.weight");
        let ln_pre_bias = self.tensor("model.vision_tower.ln_pre.bias");
        let hidden_rows = layernorm(
            &hidden_rows,
            patches,
            hidden,
            ln_pre_weight,
            ln_pre_bias,
            vision.layer_norm_eps,
        );

        let window_size = vision.pos_emb_height * patch_size;
        let (window_index, cu_window) =
            vision_window_plan(grid.grid_h, grid.grid_w, window_size, patch_size)
                .expect("window plan");
        let inverse = inverse_window_index(&window_index).expect("inverse");
        let windowed = gather_rows(&hidden_rows, patches, hidden, &window_index);

        let base_positions = vision_position_ids(grid.grid_h, grid.grid_w, 1).expect("positions");
        let spatial_dim = head_dim / 2;
        let quarter = head_dim / 4;
        let inv_freq: Vec<f32> = (0..quarter)
            .map(|j| (1.0 / vision.rope_theta.powf((2 * j) as f64 / spatial_dim as f64)) as f32)
            .collect();
        let mut cos_table = Vec::with_capacity(patches * spatial_dim);
        let mut sin_table = Vec::with_capacity(patches * spatial_dim);
        for &window_value in &window_index {
            let original_index = window_value as usize;
            let position = base_positions[original_index];
            let w_index = (position[1] + 1) as f32;
            let h_index = (position[0] + 1) as f32;
            for &freq in &inv_freq {
                let angle = w_index * freq;
                cos_table.push(angle.cos());
                sin_table.push(angle.sin());
            }
            for &freq in &inv_freq {
                let angle = h_index * freq;
                cos_table.push(angle.cos());
                sin_table.push(angle.sin());
            }
        }
        let mut hidden_rows = windowed;
        let full_cu = [0i32, patches as i32];
        for (layer_index, layer_type) in vision.layer_types.iter().enumerate() {
            let base = format!("model.vision_tower.layers.{layer_index}");
            let norm1_weight = format!("{base}.norm1.weight");
            let norm1_bias = format!("{base}.norm1.bias");
            let normed = layernorm(
                &hidden_rows,
                patches,
                hidden,
                self.tensor(&norm1_weight),
                self.tensor(&norm1_bias),
                1e-5,
            );
            let q_weight = format!("{base}.attn.q_proj.weight");
            let q_bias = format!("{base}.attn.q_proj.bias");
            let k_weight = format!("{base}.attn.k_proj.weight");
            let k_bias = format!("{base}.attn.k_proj.bias");
            let v_weight = format!("{base}.attn.v_proj.weight");
            let v_bias = format!("{base}.attn.v_proj.bias");
            let mut q = linear(
                &normed,
                patches,
                hidden,
                self.tensor(&q_weight),
                Some(self.tensor(&q_bias)),
                hidden,
            );
            let mut k = linear(
                &normed,
                patches,
                hidden,
                self.tensor(&k_weight),
                Some(self.tensor(&k_bias)),
                hidden,
            );
            let v = linear(
                &normed,
                patches,
                hidden,
                self.tensor(&v_weight),
                Some(self.tensor(&v_bias)),
                hidden,
            );
            apply_vision_rope(
                &mut q, &mut k, patches, heads, head_dim, &cos_table, &sin_table,
            );
            let cu: &[i32] = match layer_type {
                VisionLayerType::WindowAttention => &cu_window,
                VisionLayerType::FullAttention => &full_cu,
            };
            let attn = attention(&q, &k, &v, patches, heads, head_dim, cu);
            let proj_weight = format!("{base}.attn.proj.weight");
            let proj_bias = format!("{base}.attn.proj.bias");
            let proj = linear(
                &attn,
                patches,
                hidden,
                self.tensor(&proj_weight),
                Some(self.tensor(&proj_bias)),
                hidden,
            );
            for (dst, value) in hidden_rows.iter_mut().zip(proj.iter()) {
                *dst += *value;
            }
            let norm2_weight = format!("{base}.norm2.weight");
            let norm2_bias = format!("{base}.norm2.bias");
            let normed = layernorm(
                &hidden_rows,
                patches,
                hidden,
                self.tensor(&norm2_weight),
                self.tensor(&norm2_bias),
                1e-5,
            );
            let fc1_weight = format!("{base}.mlp.fc1.weight");
            let fc1_bias = format!("{base}.mlp.fc1.bias");
            let mut mid = linear(
                &normed,
                patches,
                hidden,
                self.tensor(&fc1_weight),
                Some(self.tensor(&fc1_bias)),
                intermediate,
            );
            for value in &mut mid {
                *value = gelu(*value);
            }
            let fc2_weight = format!("{base}.mlp.fc2.weight");
            let fc2_bias = format!("{base}.mlp.fc2.bias");
            let mlp = linear(
                &mid,
                patches,
                intermediate,
                self.tensor(&fc2_weight),
                Some(self.tensor(&fc2_bias)),
                hidden,
            );
            for (dst, value) in hidden_rows.iter_mut().zip(mlp.iter()) {
                *dst += *value;
            }
        }
        let restored = gather_rows(&hidden_rows, patches, hidden, &inverse);
        let ln_post_weight = self.tensor("model.vision_tower.ln_post.weight");
        let ln_post_bias = self.tensor("model.vision_tower.ln_post.bias");
        let normalized = layernorm(
            &restored,
            patches,
            hidden,
            ln_post_weight,
            ln_post_bias,
            vision.layer_norm_eps,
        );
        let shuffle =
            vision_pixel_shuffle_indices(grid.grid_h, grid.grid_w, merge).expect("pixel shuffle");
        let merged_rows = patches / merge_squared;
        let merged_hidden = hidden * merge_squared;
        let mut merged = vec![0.0f32; merged_rows * merged_hidden];
        for block in 0..merged_rows {
            for channel in 0..hidden {
                for sub in 0..merge_squared {
                    let source_row = shuffle[block * merge_squared + sub];
                    merged[block * merged_hidden + channel * merge_squared + sub] =
                        normalized[source_row * hidden + channel];
                }
            }
        }
        let projector = self.config.projector_hidden_size;
        let text_hidden = self.config.text.hidden_size;
        let mut adapter = linear(
            &merged,
            merged_rows,
            merged_hidden,
            self.tensor("model.vision_adapter.fc1.weight"),
            None,
            projector,
        );
        for value in &mut adapter {
            *value = gelu(*value);
        }
        let mut adapter = linear(
            &adapter,
            merged_rows,
            projector,
            self.tensor("model.vision_adapter.fc2.weight"),
            None,
            projector,
        );
        for value in &mut adapter {
            *value = gelu(*value);
        }
        let projected = linear(
            &adapter,
            merged_rows,
            projector,
            self.tensor("model.vision_projection.weight"),
            None,
            text_hidden,
        );
        let rms_eps = self.config.text.rms_norm_eps;
        let mut rows = Vec::with_capacity(merged_rows);
        for row in 0..merged_rows {
            let src = &projected[row * text_hidden..(row + 1) * text_hidden];
            let sum: f64 = src.iter().map(|value| f64::from(*value).powi(2)).sum();
            let inv = 1.0 / (sum / text_hidden as f64 + f64::from(rms_eps)).sqrt();
            let out: Vec<f32> = src
                .iter()
                .map(|value| (f64::from(*value) * inv) as f32)
                .collect();
            rows.push(out);
        }
        (rows, grid)
    }
}

fn gather_rows(input: &[f32], rows: usize, cols: usize, indices: &[i32]) -> Vec<f32> {
    assert_eq!(indices.len(), rows);
    let mut output = vec![0.0f32; rows * cols];
    for (dst_row, &index) in indices.iter().enumerate() {
        let src_row = index as usize;
        output[dst_row * cols..(dst_row + 1) * cols]
            .copy_from_slice(&input[src_row * cols..(src_row + 1) * cols]);
    }
    output
}

fn linear(
    input: &[f32],
    rows: usize,
    input_width: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    output_width: usize,
) -> Vec<f32> {
    assert_eq!(weight.len(), output_width * input_width);
    if let Some(bias) = bias {
        assert_eq!(bias.len(), output_width);
    }
    let mut output = vec![0.0f32; rows * output_width];
    for row in 0..rows {
        let input_row = &input[row * input_width..(row + 1) * input_width];
        for col in 0..output_width {
            let weight_row = &weight[col * input_width..(col + 1) * input_width];
            let mut sum = 0.0f64;
            for index in 0..input_width {
                sum += f64::from(input_row[index]) * f64::from(weight_row[index]);
            }
            if let Some(bias) = bias {
                sum += f64::from(bias[col]);
            }
            output[row * output_width + col] = sum as f32;
        }
    }
    output
}

fn layernorm(
    input: &[f32],
    rows: usize,
    cols: usize,
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Vec<f32> {
    assert_eq!(weight.len(), cols);
    assert_eq!(bias.len(), cols);
    let mut output = vec![0.0f32; rows * cols];
    for row in 0..rows {
        let input_row = &input[row * cols..(row + 1) * cols];
        let mean: f64 = input_row.iter().map(|value| f64::from(*value)).sum::<f64>() / cols as f64;
        let var: f64 = input_row
            .iter()
            .map(|value| (f64::from(*value) - mean).powi(2))
            .sum::<f64>()
            / cols as f64;
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        for col in 0..cols {
            output[row * cols + col] = (((f64::from(input_row[col]) - mean) * inv)
                * f64::from(weight[col])
                + f64::from(bias[col])) as f32;
        }
    }
    output
}

fn apply_vision_rope(
    q: &mut [f32],
    k: &mut [f32],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = head_dim / 2;
    for token in 0..tokens {
        let cos_row = &cos[token * half..(token + 1) * half];
        let sin_row = &sin[token * half..(token + 1) * half];
        for values in [&mut *q, &mut *k] {
            for head in 0..heads {
                let base = token * heads * head_dim + head * head_dim;
                for pair in 0..half {
                    let first = f64::from(values[base + pair]);
                    let second = f64::from(values[base + pair + half]);
                    let c = f64::from(cos_row[pair]);
                    let s = f64::from(sin_row[pair]);
                    values[base + pair] = (first * c - second * s) as f32;
                    values[base + pair + half] = (second * c + first * s) as f32;
                }
            }
        }
    }
}

fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    cu_seqlens: &[i32],
) -> Vec<f32> {
    let width = heads * head_dim;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut output = vec![0.0f32; tokens * width];
    for segment in cu_seqlens.windows(2) {
        let start = segment[0] as usize;
        let end = segment[1] as usize;
        if start == end {
            continue;
        }
        for query in start..end {
            for head in 0..heads {
                let q_base = query * width + head * head_dim;
                let mut scores = Vec::with_capacity(end - start);
                let mut max_score = f64::NEG_INFINITY;
                for key in start..end {
                    let k_base = key * width + head * head_dim;
                    let mut dot = 0.0f64;
                    for dim in 0..head_dim {
                        dot += f64::from(q[q_base + dim]) * f64::from(k[k_base + dim]);
                    }
                    let score = dot * scale;
                    max_score = max_score.max(score);
                    scores.push(score);
                }
                let mut weights = Vec::with_capacity(scores.len());
                let mut sum = 0.0f64;
                for score in scores {
                    let weight = (score - max_score).exp();
                    sum += weight;
                    weights.push(weight);
                }
                let mut accum = vec![0.0f64; head_dim];
                for (offset, weight) in weights.iter().enumerate() {
                    let key = start + offset;
                    let v_base = key * width + head * head_dim;
                    let weight = weight / sum;
                    for dim in 0..head_dim {
                        accum[dim] += weight * f64::from(v[v_base + dim]);
                    }
                }
                let out_base = query * width + head * head_dim;
                for dim in 0..head_dim {
                    output[out_base + dim] = accum[dim] as f32;
                }
            }
        }
    }
    output
}

fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    if x > 6.0 {
        return sign;
    }
    if x <= 2.0 {
        let mut term = x;
        let mut sum = x;
        for n in 1..120 {
            term *= -x * x / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1e-16 * sum.abs() {
                break;
            }
        }
        return sign * (2.0 / std::f64::consts::PI.sqrt()) * sum;
    }
    // Numerical Recipes erfc approximation (absolute error ~1e-7).
    let t = 1.0 / (1.0 + 0.5 * x);
    let poly = -x * x - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let erfc = t * poly.exp();
    sign * (1.0 - erfc)
}

fn gelu(x: f32) -> f32 {
    let x = f64::from(x);
    (0.5 * x * (1.0 + erf_f64(x / std::f64::consts::SQRT_2))) as f32
}
