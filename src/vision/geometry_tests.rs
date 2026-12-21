// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

use super::{
    interpolate_position_embeddings, inverse_window_index, plan_vision_grid, smart_resize,
    vision_pixel_shuffle_indices, vision_position_ids, vision_rope_tables, vision_window_plan,
};
use crate::config::GlimmerVisionConfig;

fn official_vision_config() -> GlimmerVisionConfig {
    let json = include_str!("../../tests/fixtures/glimmer_official_config.json");
    let config = crate::config::GlimmerConfig::from_json_str(json).expect("official config");
    config.vision.expect("vision config")
}

#[test]
fn smart_resize_matches_official_cap_and_aspect_geometry() {
    // 1024 wide x 768 high -> ideal 27.43 h x 36.57 w cells (28px cells),
    // product ~1003 < 4096. Best aspect candidate is (27, 36) = 0.75.
    let g = plan_vision_grid(&official_vision_config(), 1024, 768).expect("grid");
    assert_eq!((g.merged_h, g.merged_w), (27, 36));
    assert_eq!((g.resized_height, g.resized_width), (27 * 28, 36 * 28));
    assert_eq!((g.grid_h, g.grid_w), (54, 72));
    assert_eq!(g.num_patches(), 54 * 72);
    assert_eq!(g.num_merged_tokens(), 27 * 36);
    assert_eq!(g.prompt_token_count(), 27 * 36 + 2);

    // A large square is clamped to sqrt(4096) cells per side = 64x64 cells.
    let capped = plan_vision_grid(&official_vision_config(), 4096, 4096).expect("capped");
    assert_eq!((capped.merged_h, capped.merged_w), (64, 64));
    assert_eq!(
        (capped.resized_height, capped.resized_width),
        (64 * 28, 64 * 28)
    );
    assert_eq!(capped.num_merged_tokens(), 4096);
    assert_eq!((capped.grid_h, capped.grid_w), (128, 128));

    // Large non-square clamps area to <= 4096 merged tokens with aspect ratio.
    let wide = plan_vision_grid(&official_vision_config(), 8192, 2048).expect("wide");
    assert_eq!(wide.merged_h, 32);
    assert_eq!(wide.merged_w, 128);
    assert_eq!(wide.num_merged_tokens(), 4096);

    // Tiny images still produce at least one merged cell.
    let tiny = plan_vision_grid(&official_vision_config(), 14, 14).expect("tiny");
    assert_eq!((tiny.merged_h, tiny.merged_w), (1, 1));
    assert_eq!((tiny.resized_height, tiny.resized_width), (28, 28));
    assert!(smart_resize(0, 10, 28, 4096).is_err());
    assert!(plan_vision_grid(&official_vision_config(), 0, 10).is_err());
}

#[test]
fn window_plan_matches_official_padding_and_cu_seqlens() {
    // Official Vit window: 32x32 patches (448 px). A 64x64 patch grid has 4
    // windows of 1024 tokens; divisible dimensions add an empty padded window
    // that unique_consecutive removes.
    let (index, cu) = vision_window_plan(64, 64, 448, 14).expect("window");
    assert_eq!(index.len(), 4096);
    assert_eq!(cu, vec![0, 1024, 2048, 3072, 4096]);
    assert_eq!(index[0], 0);
    assert_eq!(index[31], 31);
    assert_eq!(index[32], 64); // next window row starts at row 1
    assert_eq!(index[1023], 31 * 64 + 31);
    let inverse = inverse_window_index(&index).expect("inverse");
    for (pos, &orig) in index.iter().enumerate() {
        assert_eq!(inverse[orig as usize], pos as i32);
    }

    // 8x8 grid in an 4x4 patch window: window rows 2 valid + 1 empty; window
    // cols same. Empty windows collapse duplicate cumulative boundaries.
    let (idx8, cu8) = vision_window_plan(8, 8, 56, 14).expect("8x8");
    assert_eq!(idx8.len(), 64);
    // Windows: (0,0) 16, (0,1) 16, (0,2) empty, (1,0) 16, (1,1) 16, rest empty
    assert_eq!(cu8, vec![0, 16, 32, 48, 64]);
    assert_eq!(&idx8[0..4], &[0, 1, 2, 3]);
    assert_eq!(&idx8[16..20], &[4, 5, 6, 7]);

    // Non-square 3x5 grid with a 4-patch window: 3 padded rows make one window
    // row, 5 padded columns make two window columns: 3x4=12 then 3x1=3.
    let (idx, cu) = vision_window_plan(3, 5, 56, 14).expect("non-square");
    assert_eq!(idx.len(), 15);
    assert_eq!(cu, vec![0, 12, 15]);
    assert_eq!(idx[0..4], [0, 1, 2, 3]);
    assert_eq!(idx[12..15], [4, 9, 14]);
    assert!(vision_window_plan(4, 4, 0, 14).is_err());
    assert!(vision_window_plan(4, 4, 14, 0).is_err());
}

#[test]
fn position_ids_flip_and_axial_rope_follow_official_layout() {
    let positions = vision_position_ids(2, 3, 1).expect("positions");
    assert_eq!(
        positions,
        vec![[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]
    );
    // Window index reorders tokens; rope table uses flipped+1 coordinates.
    let window_index = vec![0, 2, 1, 3, 5, 4];
    let (cos, sin) = vision_rope_tables(2, 3, 4, 10_000.0, &window_index).expect("rope");
    assert_eq!(cos.len(), 6 * 2);
    assert_eq!(sin.len(), 6 * 2);
    // head_dim=4 => spatial_dim=2, one frequency inv_freq[0]=1.
    // Token 0 orig(0,0): positions [0,0] -> flip+1 = [1,1], angle=1.
    assert!((cos[0] - 1.0f32.cos()).abs() < 1e-6);
    assert!((cos[1] - 1.0f32.cos()).abs() < 1e-6);
    assert!((sin[0] - 1.0f32.sin()).abs() < 1e-6);
    // Token 1 window orig index 2 = (h=0,w=2) -> [w+1=3,h+1=1] => cos=[cos3,cos1].
    let base = 2;
    assert!((cos[base] - 3.0f32.cos()).abs() < 1e-6);
    assert!((sin[base] - 3.0f32.sin()).abs() < 1e-6);
    assert!((cos[base + 1] - 1.0f32.cos()).abs() < 1e-6);
    assert!((sin[base + 1] - 1.0f32.sin()).abs() < 1e-6);
    assert!(vision_rope_tables(2, 2, 6, 10_000.0, &[0, 1, 2, 3]).is_err());
}

#[test]
fn interpolation_handles_square_grids_and_zero_padding() {
    // With grid = table side, align_corners=False maps exact centers.
    let side = 2usize;
    let hidden = 1usize;
    let table = vec![10.0, 20.0, 30.0, 40.0];
    let out = interpolate_position_embeddings(&table, side, hidden, 2, 2).expect("interp");
    assert_eq!(out.len(), 4);
    for (actual, expected) in out.iter().zip([10.0, 20.0, 30.0, 40.0]) {
        assert!((actual - expected).abs() < 1e-5, "got {out:?}");
    }
    // Uniform table remains uniform; a delta table tests bilinear weighting.
    let uniform = interpolate_position_embeddings(&[10.0; 4], 2, 1, 2, 2).expect("uniform");
    assert!(uniform.iter().all(|value| (value - 10.0).abs() < 1e-5));
    // Bilinear zero-padding taps are not renormalized. With a 2x2 table and a
    // 4x4 target, patch (0,0) reads table[0,0] with weight 0.75*0.75 and
    // patch (3,3) reads table[1,1] with the same weight.
    let delta = vec![0.0, 0.0, 0.0, 1.0]; // bottom-right = 1 where table row=(1,1)
    let out = interpolate_position_embeddings(&delta, 2, 1, 4, 4).expect("4x4");
    assert_eq!(out.len(), 16);
    assert!(out[0].abs() < 1e-6, "out[0]={}", out[0]);
    assert!((out[15] - 0.5625).abs() < 1e-5, "out[15]={}", out[15]);
    // Patch (1,1) gets table[1,1]*0.25*0.25 = 0.0625.
    assert!((out[5] - 0.0625).abs() < 1e-5, "out[5]={}", out[5]);
}

#[test]
fn pixel_shuffle_indices_group_merge_blocks_row_major() {
    let indices = vision_pixel_shuffle_indices(4, 4, 2).expect("shuffle");
    assert_eq!(
        indices,
        vec![0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]
    );
    assert!(vision_pixel_shuffle_indices(3, 4, 2).is_err());
}

#[test]
fn checked_geometry_respects_budget_on_extreme_aspect_ratio() {
    assert_eq!(smart_resize(1, 100000, 28, 4).unwrap(), (28, 112));
    assert_eq!(smart_resize(100000, 1, 28, 4).unwrap(), (112, 28));
}

#[test]
fn rejects_unrepresentable_position_table() {
    assert!(interpolate_position_embeddings(&[1.0, 2.0], 1, 2, 1, usize::MAX).is_err());
}

#[test]
fn rejects_unrepresentable_rope_table() {
    assert!(vision_rope_tables(1, 1, usize::MAX - 3, 10000.0, &[0]).is_err());
}

#[test]
fn rejects_unrepresentable_patch_indices() {
    assert!(vision_pixel_shuffle_indices(usize::MAX, 2, 1).is_err());
    assert!(vision_position_ids(usize::MAX, 1, 1).is_err());
}

#[test]
fn rejects_unrepresentable_window_grid() {
    assert!(vision_window_plan(usize::MAX, 1, 2, 1).is_err());
}
