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
fn axis_weights(src_len: usize, dst_len: usize) -> Result<Vec<Vec<(usize, f64)>>, String> {
    let scale = src_len as f64 / dst_len as f64;
    let filter_scale = scale.max(1.0);
    let support = LANCZOS_SIDEBAND * filter_scale;
    let last = src_len - 1;
    let source_index =
        |coordinate: f64| super::geometry::grid_index(coordinate.clamp(0.0, last as f64));
    let mut result = Vec::new();
    result
        .try_reserve_exact(dst_len)
        .map_err(|e| e.to_string())?;
    for dst in 0..dst_len {
        let center = (dst as f64 + 0.5) * scale - 0.5;
        let start = source_index((center - support).floor())?;
        let end = source_index((center + support).ceil())?;
        let mut taps: Vec<(usize, f64)> = Vec::new();
        let mut sum = 0.0f64;
        for src in start..=end {
            let weight = lanczos3((src as f64 - center) / filter_scale);
            if weight != 0.0 {
                taps.push((src, weight));
                sum += weight;
            }
        }
        if taps.is_empty() {
            let nearest = source_index(center.round())?;
            taps.push((nearest, 1.0));
        } else if sum != 0.0 {
            for (_, weight) in &mut taps {
                *weight /= sum;
            }
        }
        result.push(taps);
    }
    Ok(result)
}

fn rgb_len(height: usize, width: usize) -> Result<usize, String> {
    height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(3))
        .filter(|&n| n > 0 && n <= isize::MAX as usize)
        .ok_or_else(|| "RGB dimensions are empty or overflow".into())
}

pub(super) fn validate_rgb(img: &RgbImage) -> Result<(), String> {
    if rgb_len(img.height, img.width)? != img.data.len() {
        return Err("RGB payload does not match geometry".into());
    }
    Ok(())
}

/// Resizes an RGB8 image with anti-aliased Lanczos3 and clamps/rounds to u8
/// (matching the official tensor resize path).
pub fn resize_rgb_lanczos(
    img: &RgbImage,
    target_h: usize,
    target_w: usize,
) -> Result<RgbImage, String> {
    validate_rgb(img)?;
    let output_len = rgb_len(target_h, target_w)?;
    let temp_len = rgb_len(img.height, target_w)?;
    std::alloc::Layout::array::<f32>(temp_len).map_err(|e| e.to_string())?;
    if img.height == target_h && img.width == target_w {
        return Ok(img.clone());
    }
    let x_weights = axis_weights(img.width, target_w)?;
    let y_weights = axis_weights(img.height, target_h)?;
    // Horizontal pass into an f32 intermediate [src_h, dst_w, 3].
    let mut temp = vec![0.0f32; temp_len];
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
            temp[dst..dst + 3].copy_from_slice(&acc.map(super::feature_f32));
        }
    }
    // Vertical pass into u8 with clamp + round.
    let mut data = vec![0u8; output_len];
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
    fn checked_geometry_rejects_invalid_identity_and_oversized_output() {
        let mut img = RgbImage::solid(2, 2, [1, 2, 3]).unwrap();
        img.data.pop();
        assert!(resize_rgb_lanczos(&img, 2, 2).is_err());
        img.data.push(3);
        assert!(resize_rgb_lanczos(&img, usize::MAX, 1).is_err());
    }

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
