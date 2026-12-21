// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Muse-Glimmer image preprocessing: official patch byte layout and resized
//! image preparation.

use kestrel_vision::RgbImage;

use crate::vision::geometry::VisionGrid;

const CHANNELS: usize = 3;

/// Official `MuseGlimmerImageProcessor.patchify` flattened layout:
/// per patch (raster order, then temporal, then channel, patch rows, patch
/// columns) -> `temporal_patch_size * 3 * patch_size^2` values per row.
///
/// The official processor normalizes before patchifying; because the
/// normalization statistics are uniform across RGB channels, packing raw bytes
/// in this exact layout and calling `normalize_patchify` with flags 0 produces
/// the same normalized vector layout (documented assumption validated by
/// [`crate::vision::tower`]).
pub fn pack_official_patches(
    image: &RgbImage,
    patch_size: usize,
    temporal_patch_size: usize,
    out: &mut Vec<u8>,
) -> Result<(usize, usize), String> {
    super::resize::validate_rgb(image)?;
    if patch_size == 0 || temporal_patch_size == 0 {
        return Err("patch_size and temporal_patch_size must be positive".to_string());
    }
    if !image.height.is_multiple_of(patch_size) || !image.width.is_multiple_of(patch_size) {
        return Err(format!(
            "image {}x{} is not divisible by patch_size {patch_size}",
            image.height, image.width
        ));
    }
    let grid_h = image.height / patch_size;
    let grid_w = image.width / patch_size;
    let patch_dim = temporal_patch_size
        .checked_mul(CHANNELS)
        .and_then(|value| value.checked_mul(patch_size))
        .and_then(|value| value.checked_mul(patch_size))
        .ok_or_else(|| "vision patch_dim overflows".to_string())?;
    let total = grid_h
        .checked_mul(grid_w)
        .and_then(|patches| patches.checked_mul(patch_dim))
        .ok_or_else(|| "vision packed patch bytes overflow".to_string())?;
    out.try_reserve(total).map_err(|e| e.to_string())?;
    for patch_y in 0..grid_h {
        for patch_x in 0..grid_w {
            let y0 = patch_y * patch_size;
            let x0 = patch_x * patch_size;
            for _ in 0..temporal_patch_size {
                for channel in 0..CHANNELS {
                    for dy in 0..patch_size {
                        let row = ((y0 + dy) * image.width + x0) * CHANNELS;
                        for dx in 0..patch_size {
                            out.push(image.data[row + dx * CHANNELS + channel]);
                        }
                    }
                }
            }
        }
    }
    Ok((grid_h, grid_w))
}

/// Resizes a raw RGB8 image to the planned dimensions using Lanczos.
pub fn resize_for_grid(image: &RgbImage, grid: &VisionGrid) -> Result<RgbImage, String> {
    crate::vision::resize::resize_rgb_lanczos(image, grid.resized_height, grid.resized_width)
}

/// Packs the patches of a resized image and checks the expected grid.
pub fn pack_resized_image(
    image: &RgbImage,
    grid: &VisionGrid,
    patch_size: usize,
    temporal_patch_size: usize,
) -> Result<Vec<u8>, String> {
    if image.width != grid.resized_width || image.height != grid.resized_height {
        return Err(format!(
            "resized image {}x{} does not match planned {}x{}",
            image.width, image.height, grid.resized_width, grid.resized_height
        ));
    }
    let mut packed = Vec::new();
    let (grid_h, grid_w) =
        pack_official_patches(image, patch_size, temporal_patch_size, &mut packed)?;
    if grid_h != grid.grid_h || grid_w != grid.grid_w {
        return Err(format!(
            "packed patch grid {grid_h}x{grid_w} does not match planned {}x{}",
            grid.grid_h, grid.grid_w
        ));
    }
    Ok(packed)
}

#[cfg(test)]
mod tests {
    use super::pack_official_patches;
    use kestrel_vision::RgbImage;

    #[test]
    fn official_patch_layout_is_temporal_channel_row_col() {
        // 2x2 image with patch_size=1 and temporal=2:
        // each patch row is [t0 rgb, t1 rgb] in official T,C,ph,pw order.
        let pixels = vec![
            1, 2, 3, 4, 5, 6, // row 0: red-ish, blue-ish
            7, 8, 9, 10, 11, 12, // row 1
        ];
        let image = RgbImage::new(2, 2, pixels).expect("image");
        let mut packed = Vec::new();
        let (gh, gw) = pack_official_patches(&image, 1, 2, &mut packed).expect("pack");
        assert_eq!((gh, gw), (2, 2));
        // patch 0 = (0,0) pixel 1,2,3 duplicated temporally
        assert_eq!(&packed[0..6], &[1, 2, 3, 1, 2, 3]);
        // patch 1 = (0,1) pixel 4,5,6
        assert_eq!(&packed[6..12], &[4, 5, 6, 4, 5, 6]);
        // patch 2 = (1,0)
        assert_eq!(&packed[12..18], &[7, 8, 9, 7, 8, 9]);
        // patch 3 = (1,1)
        assert_eq!(&packed[18..24], &[10, 11, 12, 10, 11, 12]);
    }

    #[test]
    fn official_patch_layout_spatial_order_is_t_c_patch_rows_cols() {
        // patch_size=2 on 2x2 image, temporal=1: one patch with T=1, C=3,
        // then rows of the 2x2 patch: red plane, green plane, blue plane.
        let image = RgbImage::new(
            2,
            2,
            vec![
                1, 2, 3, 4, 5, 6, // row 0: (r,g,b) (r,g,b)
                7, 8, 9, 10, 11, 12, // row 1
            ],
        )
        .expect("image");
        let mut packed = Vec::new();
        pack_official_patches(&image, 2, 1, &mut packed).expect("pack");
        assert_eq!(packed, vec![1, 4, 7, 10, 2, 5, 8, 11, 3, 6, 9, 12]);
    }
}
