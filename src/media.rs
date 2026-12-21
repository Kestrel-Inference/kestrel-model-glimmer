// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Muse-Glimmer multimodal request validation, vision encoding/projection and
//! chunk-local scatter position planning.

use std::collections::{HashMap, HashSet};

use kestrel_backend::{Buffer, Context, Stream};
use kestrel_engine::RequestMedia;
use kestrel_model_protocol::fnv1a_64_rgb_image;
use kestrel_models::{ModelError, device};
use kestrel_vision::RgbImage;

use crate::config::GlimmerConfig;
use crate::vision::{VisionGrid, VisionImage, VisionRuntime, plan_vision_grid};

pub(crate) struct MediaProjection {
    pub(crate) buffer: Buffer,
    pub(crate) positions: Vec<u32>,
    pub(crate) text_hidden: usize,
}

fn vneg(message: impl Into<String>) -> ModelError {
    ModelError::InvalidInput(message.into())
}

/// Validates media descriptors against the prompt layout and vision config.
/// Only single-frame image media are supported; each image spans
/// `<|image_start|> + N × image_token + <|image_end|>` with `N = merged_h *
/// merged_w` and visual positions `first_visual..first_visual+N`.
pub(crate) fn validate_request_media(
    config: &GlimmerConfig,
    prompt: &[u32],
    media: &[RequestMedia],
) -> Result<Vec<VisionGrid>, ModelError> {
    if media.is_empty() {
        return Ok(Vec::new());
    }
    let vision = config.vision.as_ref().ok_or_else(|| {
        ModelError::Unsupported(
            "Muse-Glimmer checkpoint has no vision_config; image media is unsupported".to_string(),
        )
    })?;
    let image_token = config.image_token_id.ok_or_else(|| {
        ModelError::Unsupported(
            "Muse-Glimmer config lacks image_token_id; image media is unsupported".to_string(),
        )
    })?;
    let mut seen_indices = HashSet::with_capacity(media.len());
    let mut grids = Vec::with_capacity(media.len());
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(media.len());
    for (position, item) in media.iter().enumerate() {
        if !seen_indices.insert(item.media_index) {
            return Err(vneg(format!(
                "media[{position}] duplicate media_index {}",
                item.media_index
            )));
        }
        validate_rgb_payload(item)?;
        let grid = plan_vision_grid(vision, item.width as usize, item.height as usize).map_err(
            |error| {
                vneg(format!(
                    "media {} grid plan failed: {error}",
                    item.media_index
                ))
            },
        )?;
        let grid_h = u32::try_from(grid.merged_h)
            .map_err(|_| vneg(format!("media {} grid_h exceeds u32", item.media_index)))?;
        let grid_w = u32::try_from(grid.merged_w)
            .map_err(|_| vneg(format!("media {} grid_w exceeds u32", item.media_index)))?;
        if item.grid_t != 1 || item.grid_h != grid_h || item.grid_w != grid_w {
            return Err(vneg(format!(
                "media {} grid_t/h/w {}x{}x{} does not match planned merged grid 1x{}x{}",
                item.media_index, item.grid_t, item.grid_h, item.grid_w, grid_h, grid_w
            )));
        }
        let visual_count = grid.num_merged_tokens();
        let expected_token_count = grid.prompt_token_count();
        let expected_count_u32 = u32::try_from(expected_token_count).map_err(|_| {
            vneg(format!(
                "media {} token count exceeds u32",
                item.media_index
            ))
        })?;
        if item.token_count != expected_count_u32 {
            return Err(vneg(format!(
                "media {} token_count {} does not match planned token count {expected_count_u32}",
                item.media_index, item.token_count
            )));
        }
        let token_offset = usize::try_from(item.token_offset).map_err(|_| {
            vneg(format!(
                "media {} token_offset exceeds usize",
                item.media_index
            ))
        })?;
        let token_end = token_offset
            .checked_add(expected_token_count)
            .ok_or_else(|| vneg(format!("media {} token span overflows", item.media_index)))?;
        if token_end > prompt.len() {
            return Err(vneg(format!(
                "media {} token span {token_offset}..{token_end} exceeds prompt length {}",
                item.media_index,
                prompt.len()
            )));
        }
        let visual_count_u32 = u32::try_from(visual_count).map_err(|_| {
            vneg(format!(
                "media {} visual count exceeds u32",
                item.media_index
            ))
        })?;
        let first_visual = item.token_offset.checked_add(1).ok_or_else(|| {
            vneg(format!(
                "media {} visual offset overflows u32",
                item.media_index
            ))
        })?;
        let last_visual = first_visual.checked_add(visual_count_u32).ok_or_else(|| {
            vneg(format!(
                "media {} visual span overflows u32",
                item.media_index
            ))
        })?;
        let expected_positions: Vec<u32> = (first_visual..last_visual).collect();
        if item.visual_token_positions != expected_positions
            || item.visual_token_positions.len() != visual_count
        {
            return Err(vneg(format!(
                "media {} visual_token_positions do not match the planned row-major image token positions",
                item.media_index
            )));
        }
        for &visual_position in &expected_positions {
            let index = visual_position as usize;
            if prompt[index] != image_token {
                return Err(vneg(format!(
                    "media {} prompt token {} is {}, expected image token {image_token}",
                    item.media_index, index, prompt[index]
                )));
            }
        }
        spans.push((token_offset, token_end));
        grids.push(grid);
    }
    validate_prompt_spans(config, prompt, media, &mut spans, image_token)?;
    Ok(grids)
}

fn validate_prompt_spans(
    config: &GlimmerConfig,
    prompt: &[u32],
    media: &[RequestMedia],
    spans: &mut [(usize, usize)],
    image_token: u32,
) -> Result<(), ModelError> {
    spans.sort_unstable();
    for pair in spans.windows(2) {
        if pair[1].0 < pair[0].1 {
            return Err(vneg(
                "media token spans overlap; media plans must be non-overlapping in prompt order"
                    .to_string(),
            ));
        }
    }
    let mut marked = vec![false; prompt.len()];
    for item in media {
        for &position in &item.visual_token_positions {
            marked[position as usize] = true;
        }
    }
    for (index, &token) in prompt.iter().enumerate() {
        if config.video_token_id == Some(token) {
            return Err(ModelError::Unsupported(
                "Muse-Glimmer video tokens are not supported".to_string(),
            ));
        }
        if token == image_token && !marked[index] {
            return Err(vneg(format!(
                "prompt token {token} at index {index} is an image token outside any media span"
            )));
        }
    }
    Ok(())
}

fn validate_rgb_payload(item: &RequestMedia) -> Result<(), ModelError> {
    if item.kind != 0 {
        return Err(ModelError::Unsupported(format!(
            "media {} has kind {}; Muse-Glimmer vision supports image media only (kind 0); video/audio are unsupported",
            item.media_index, item.kind
        )));
    }
    if item.frame_count != 1 {
        return Err(ModelError::Unsupported(format!(
            "media {} has frame_count {}; Muse-Glimmer vision supports single-frame images only",
            item.media_index, item.frame_count
        )));
    }
    if item.width == 0 || item.height == 0 {
        return Err(vneg(format!(
            "media {} width and height must be positive",
            item.media_index
        )));
    }
    let expected_pixels = u64::from(item.width)
        .checked_mul(u64::from(item.height))
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(|| vneg(format!("media {} pixel size overflows", item.media_index)))?;
    if item.pixels.len() as u64 != expected_pixels {
        return Err(vneg(format!(
            "media {} pixels length {} does not match width*height*3={expected_pixels}",
            item.media_index,
            item.pixels.len()
        )));
    }
    let actual_hash = fnv1a_64_rgb_image(item.width, item.height, &item.pixels);
    if item.content_hash != actual_hash {
        return Err(vneg(format!(
            "media {} content_hash {} does not match payload hash {actual_hash}",
            item.media_index, item.content_hash
        )));
    }
    Ok(())
}

/// Resizes decoded image pixels for each unique image, runs the tower once per
/// unique image and assembles projected rows in media order.
pub(crate) fn encode_request_media(
    ctx: &Context,
    stream: &Stream,
    config: &GlimmerConfig,
    vision: &VisionRuntime,
    media: &[RequestMedia],
    grids: &[VisionGrid],
) -> Result<Option<MediaProjection>, ModelError> {
    if media.is_empty() {
        return Ok(None);
    }
    if media.len() != grids.len() {
        return Err(ModelError::Backend(
            "validated media grid count does not match request media".to_string(),
        ));
    }
    if !vision.extension_available() {
        return Err(ModelError::Unsupported(
            "kestrel.vision.ops extension is unavailable for Muse-Glimmer vision media".to_string(),
        ));
    }
    let text_hidden = config.text.hidden_size;
    if vision.text_hidden_size() != text_hidden {
        return Err(ModelError::Weights(format!(
            "vision tower text hidden size {} does not match text hidden_size {text_hidden}",
            vision.text_hidden_size()
        )));
    }
    let vision_config = config.vision.as_ref().ok_or_else(|| {
        ModelError::Unsupported("Muse-Glimmer vision_config is missing".to_string())
    })?;
    let patch_size = vision_config.patch_size;
    let UniqueImages {
        unique,
        unique_rows,
        media_unique,
    } = prepare_unique_images(media, grids, patch_size)?;
    let encoded = vision.encode_batch(ctx, stream, &unique)?;
    let mut unique_offsets = Vec::with_capacity(unique.len());
    let mut unique_total = 0usize;
    for &rows in &unique_rows {
        unique_offsets.push(unique_total);
        unique_total = unique_total
            .checked_add(rows)
            .ok_or_else(|| vneg("vision projected row total overflows"))?;
    }
    if encoded.rows != unique_total {
        return Err(ModelError::Backend(format!(
            "vision tower produced {} rows, expected {unique_total}",
            encoded.rows
        )));
    }
    let mut positions = Vec::new();
    let mut media_offsets = Vec::with_capacity(media.len());
    let mut total_rows = 0usize;
    for item in media {
        media_offsets.push(total_rows);
        total_rows = total_rows
            .checked_add(item.visual_token_positions.len())
            .ok_or_else(|| vneg("media projected row total overflows"))?;
        positions.extend_from_slice(&item.visual_token_positions);
    }
    if let [only] = media
        && unique.len() == 1
        && only.visual_token_positions.len() == encoded.rows
    {
        return Ok(Some(MediaProjection {
            buffer: encoded.buffer,
            positions,
            text_hidden,
        }));
    }
    let row_bytes_elements = u64::try_from(text_hidden)
        .ok()
        .and_then(|hidden| hidden.checked_mul(vision.elem_size))
        .ok_or_else(|| vneg("vision row bytes overflow"))?;
    let output = device::alloc_shape(
        ctx,
        &[
            u64::try_from(total_rows).map_err(|_| vneg("media row total exceeds u64"))?,
            u64::try_from(text_hidden).map_err(|_| vneg("text hidden exceeds u64"))?,
        ],
        vision.elem_size,
    )?;
    for (position, item) in media.iter().enumerate() {
        let rows = item.visual_token_positions.len();
        if rows == 0 {
            continue;
        }
        let unique_index = media_unique[position];
        let src_row = unique_offsets[unique_index];
        let dst_row = media_offsets[position];
        let bytes = u64::try_from(rows)
            .ok()
            .and_then(|rows| rows.checked_mul(row_bytes_elements))
            .ok_or_else(|| vneg("media projected copy bytes overflow"))?;
        let src_offset = u64::try_from(src_row)
            .ok()
            .and_then(|row| row.checked_mul(row_bytes_elements))
            .ok_or_else(|| vneg("vision source offset overflows"))?;
        let dst_offset = u64::try_from(dst_row)
            .ok()
            .and_then(|row| row.checked_mul(row_bytes_elements))
            .ok_or_else(|| vneg("media destination offset overflows"))?;
        ctx.copy_d2d(
            stream,
            &output,
            dst_offset,
            &encoded.buffer,
            src_offset,
            bytes,
        )
        .map_err(kestrel_models::error::backend_error)?;
    }
    Ok(Some(MediaProjection {
        buffer: output,
        positions,
        text_hidden,
    }))
}

struct UniqueImages {
    unique: Vec<VisionImage>,
    unique_rows: Vec<usize>,
    media_unique: Vec<usize>,
}

fn prepare_unique_images(
    media: &[RequestMedia],
    grids: &[VisionGrid],
    patch_size: usize,
) -> Result<UniqueImages, ModelError> {
    let mut unique: Vec<VisionImage> = Vec::new();
    let mut unique_rows: Vec<usize> = Vec::new();
    let mut index_by_key: HashMap<(u64, u32, u32, u32, u32), usize> = HashMap::new();
    let mut media_unique: Vec<usize> = Vec::with_capacity(media.len());
    for (position, item) in media.iter().enumerate() {
        let grid = &grids[position];
        let grid_h = u32::try_from(grid.grid_h)
            .map_err(|_| vneg(format!("media {} grid_h exceeds u32", item.media_index)))?;
        let grid_w = u32::try_from(grid.grid_w)
            .map_err(|_| vneg(format!("media {} grid_w exceeds u32", item.media_index)))?;
        let key = (item.content_hash, item.width, item.height, grid_h, grid_w);
        if let Some(&existing) = index_by_key.get(&key) {
            media_unique.push(existing);
            continue;
        }
        let original = RgbImage::new(
            item.width as usize,
            item.height as usize,
            item.pixels.clone(),
        )
        .map_err(|error| {
            vneg(format!(
                "media {} image buffer invalid: {error}",
                item.media_index
            ))
        })?;
        let image = VisionImage::from_original(&original, grid, patch_size).map_err(|error| {
            vneg(format!(
                "media {} image preprocessing failed: {error}",
                item.media_index
            ))
        })?;
        let unique_index = unique.len();
        unique.push(image);
        unique_rows.push(grid.num_merged_tokens());
        index_by_key.insert(key, unique_index);
        media_unique.push(unique_index);
    }
    Ok(UniqueImages {
        unique,
        unique_rows,
        media_unique,
    })
}

/// Builds chunk-local scatter positions for all visual rows: positions inside
/// `[chunk_start, chunk_end)` become offsets relative to the chunk, others
/// become `-1`. Returns `None` when no visual row falls inside the chunk.
pub(crate) fn chunk_scatter_positions(
    positions: &[u32],
    chunk_start: usize,
    chunk_end: usize,
) -> Result<Option<Vec<i32>>, ModelError> {
    let mut any = false;
    let mut relative = Vec::with_capacity(positions.len());
    for &position in positions {
        let position = position as usize;
        if position >= chunk_start && position < chunk_end {
            any = true;
            relative.push(
                i32::try_from(position - chunk_start)
                    .map_err(|_| vneg("visual scatter offset exceeds i32"))?,
            );
        } else {
            relative.push(-1);
        }
    }
    Ok(any.then_some(relative))
}

#[cfg(test)]
mod tests {
    use super::chunk_scatter_positions;

    #[test]
    fn scatter_offsets_do_not_wrap_into_negative_sentinels() {
        assert!(matches!(
            chunk_scatter_positions(&[u32::MAX - 1], 0, u32::MAX as usize),
            Err(super::ModelError::InvalidInput(_))
        ));
        assert_eq!(
            chunk_scatter_positions(&[1, 2, 3, 4], 2, 4).expect("range"),
            Some(vec![-1, 0, 1, -1])
        );
        assert_eq!(
            chunk_scatter_positions(&[1, 4], 2, 4).expect("outside"),
            None
        );
    }
}
