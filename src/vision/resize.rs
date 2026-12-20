// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Anti-aliased Lanczos3 RGB resize matching the official Muse-Glimmer
//! processor (`PILImageResampling.LANCZOS`, `antialias=True`): separable
//! kernel with half-pixel center alignment, filter support scaled by
//! `max(1, src/dst)` when downsampling and per-axis normalized taps.

use kestrel_vision::RgbImage;

const LANCZOS_SIDEBAND: f64 = 3.0;

fn sinc(value: f64) -> f64 {
    if value == 0.0 {
        1.0
    } else {
        let x = std::f64::consts::PI * value;
        x.sin() / x
    }
}

fn lanczos3(value: f64) -> f64 {
    if value.abs() >= LANCZOS_SIDEBAND {
        0.0
    } else {
        sinc(value) * sinc(value / LANCZOS_SIDEBAND)
    }
}

/// Per-output-sample normalized tap list `(source_index, weight)`.
fn axis_weights(src_len: usize, dst_len: usize) -> Vec<Vec<(usize, f64)>> {
    let scale = src_len as f64 / dst_len as f64;
    let filter_scale = scale.max(1.0);
    let support = LANCZOS_SIDEBAND * filter_scale;
    let mut result = Vec::with_capacity(dst_len);
    for dst in 0..dst_len {
        let center = (dst as f64 + 0.5) * scale - 0.5;
        let start = (center - support).floor() as i64;
        let end = (center + support).ceil() as i64;
        let mut taps: Vec<(usize, f64)> = Vec::new();
        let mut sum = 0.0f64;
        for src in start..=end {
            if src < 0 || src >= src_len as i64 {
                continue;
            }
            let weight = lanczos3((src as f64 - center) / filter_scale);
            if weight != 0.0 {
                taps.push((src as usize, weight));
                sum += weight;
            }
        }
        if taps.is_empty() {
            let nearest = center.round().clamp(0.0, (src_len - 1) as f64) as usize;
            taps.push((nearest, 1.0));
        } else if sum != 0.0 {
            for (_, weight) in &mut taps {
                *weight /= sum;
            }
        }
        result.push(taps);
    }
    result
}

/// Resizes an RGB8 image with anti-aliased Lanczos3 and clamps/rounds to u8
/// (matching the official tensor resize path).
pub fn resize_rgb_lanczos(
    img: &RgbImage,
    target_h: usize,
    target_w: usize,
) -> Result<RgbImage, String> {
    if target_h == 0 || target_w == 0 {
        return Err("resize_rgb_lanczos: target dims must be positive".to_string());
    }
    if img.height == target_h && img.width == target_w {
        return Ok(img.clone());
    }
    let x_weights = axis_weights(img.width, target_w);
    let y_weights = axis_weights(img.height, target_h);
    // Horizontal pass into an f32 intermediate [src_h, dst_w, 3].
    let mut temp = vec![0.0f32; img.height * target_w * 3];
    for y in 0..img.height {
        let src_row = y * img.width * 3;
        for (x, taps) in x_weights.iter().enumerate() {
            let mut acc = [0.0f64; 3];
            for &(src_x, weight) in taps {
                let base = src_row + src_x * 3;
                for (c, value) in acc.iter_mut().enumerate() {
                    *value += f64::from(img.data[base + c]) * weight;
                }
            }
            let dst = (y * target_w + x) * 3;
            for c in 0..3 {
                temp[dst + c] = acc[c] as f32;
            }
        }
    }
    // Vertical pass into u8 with clamp + round.
    let mut data = vec![0u8; target_h * target_w * 3];
    for (y, taps) in y_weights.iter().enumerate() {
        for x in 0..target_w {
            let mut acc = [0.0f64; 3];
            for &(src_y, weight) in taps {
                let base = (src_y * target_w + x) * 3;
                for (c, value) in acc.iter_mut().enumerate() {
                    *value += f64::from(temp[base + c]) * weight;
                }
            }
            let dst = (y * target_w + x) * 3;
            for c in 0..3 {
                data[dst + c] = acc[c].clamp(0.0, 255.0).round() as u8;
            }
        }
    }
    RgbImage::new(target_w, target_h, data).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::resize_rgb_lanczos;
    use kestrel_vision::RgbImage;

    #[test]
    fn lanczos_preserves_solid_color_and_dimensions() {
        let solid = RgbImage::solid(7, 5, [10, 20, 30]).expect("solid");
        let out = resize_rgb_lanczos(&solid, 11, 13).expect("resize");
        assert_eq!((out.width, out.height), (13, 11));
        for pixel in out.data.as_chunks::<3>().0 {
            assert_eq!(pixel, &[10, 20, 30]);
        }
        assert_eq!(resize_rgb_lanczos(&solid, 5, 7).expect("identity"), solid);
        assert!(resize_rgb_lanczos(&solid, 0, 4).is_err());
    }

    #[test]
    fn lanczos_downsample_preserves_average_approximately() {
        let mut data = Vec::new();
        for y in 0..30 {
            for x in 0..40 {
                data.push(if (x + y) % 2 == 0 { 200 } else { 40 });
                data.push(((x * 255) / 40) as u8);
                data.push(((y * 255) / 30) as u8);
            }
        }
        let img = RgbImage::new(40, 30, data).expect("checker");
        let out = resize_rgb_lanczos(&img, 15, 20).expect("downsample");
        assert_eq!((out.width, out.height), (20, 15));
        let avg: f64 = out
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| f64::from(p[0]))
            .sum::<f64>()
            / (out.data.len() / 3) as f64;
        // Checker average should approach 120 after anti-aliased sampling.
        assert!((avg - 120.0).abs() < 10.0, "avg {avg}");
    }
}
