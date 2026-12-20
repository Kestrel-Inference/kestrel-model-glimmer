// SPDX-License-Identifier: Apache-2.0

//! Small FFI conversion helpers shared by the Model Package ABI adapter.

use std::ffi::{CStr, c_char};
use std::mem::size_of;
use std::path::PathBuf;

use kestrel_engine::{EngineError, RequestMedia};
use kestrel_model_abi::{
    KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED, KestrelModelBuffer,
    KestrelModelMediaInfo, KestrelModelMediaItem, KestrelStatus,
};
use kestrel_model_protocol::{ChatMediaInfo, fnv1a_64_rgb_image, validate_chat_media_info};

pub(super) fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

pub(super) fn copy_fixed(dest: &mut [u8], source: &[u8]) {
    if dest.is_empty() {
        return;
    }
    let max = dest.len() - 1;
    let len = source.len().min(max);
    dest[..len].copy_from_slice(&source[..len]);
    dest[len] = 0;
}

pub(super) fn c_path(ptr: *const c_char) -> Option<PathBuf> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: NUL-terminated string owned by the caller for this call.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    let text = cstr.to_str().ok()?;
    Some(PathBuf::from(text))
}

pub(super) fn copy_tokens(ptr: *const u32, len: u32) -> Result<Vec<u32>, KestrelStatus> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let count = usize::try_from(len).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    // SAFETY: caller guarantees ptr points to len u32 values for this call.
    let slice = unsafe { std::slice::from_raw_parts(ptr, count) };
    Ok(slice.to_vec())
}

pub(super) fn map_engine_error(error: &EngineError) -> KestrelStatus {
    match error {
        EngineError::InvalidArgument(_) => KESTREL_ERR_INVALID_ARG,
        EngineError::Unsupported(_) => KESTREL_ERR_UNSUPPORTED,
        EngineError::Model(model_error) => match model_error {
            kestrel_models::ModelError::InvalidInput(_) | kestrel_models::ModelError::Config(_) => {
                KESTREL_ERR_INVALID_ARG
            }
            kestrel_models::ModelError::Unsupported(_) => KESTREL_ERR_UNSUPPORTED,
            _ => KESTREL_ERR_INTERNAL,
        },
        _ => KESTREL_ERR_INTERNAL,
    }
}

/// Best-effort write of a UTF-8 error message into a caller-provided buffer.
/// Truncates to `capacity`; sets `length` to the number of bytes written.
pub(super) fn write_error_text(buffer: &mut KestrelModelBuffer, message: &str) {
    if buffer.data.is_null() || buffer.capacity == 0 {
        buffer.length = 0;
        return;
    }
    let capacity = usize::try_from(buffer.capacity).unwrap_or(usize::MAX);
    let bytes = message.as_bytes();
    let len = bytes.len().min(capacity);
    // SAFETY: caller guarantees data covers capacity bytes and capacity > 0.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.data, len);
    }
    buffer.length = len as u64;
}

pub(super) fn collect_chat_media(
    ptr: *const KestrelModelMediaInfo,
    count: u32,
) -> Result<Vec<ChatMediaInfo>, String> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err("media pointer is null".to_string());
    }
    let count = usize::try_from(count).map_err(|_| "media count is invalid".to_string())?;
    // SAFETY: caller guarantees ptr points to count entries for this call.
    let raw = unsafe { std::slice::from_raw_parts(ptr, count) };
    let mut media = Vec::with_capacity(count);
    for (index, item) in raw.iter().enumerate() {
        if (item.struct_size as usize) < size_of::<KestrelModelMediaInfo>() {
            return Err(format!("media[{index}] struct_size is too small"));
        }
        if item.flags != 0 || item.reserved0 != 0 || item.reserved1 != 0 {
            return Err(format!("media[{index}] reserved fields must be zero"));
        }
        media.push(ChatMediaInfo {
            media_index: item.media_index,
            kind: item.kind,
            width: item.width,
            height: item.height,
            frame_count: item.frame_count,
            content_hash: item.content_hash,
        });
    }
    validate_chat_media_info(&media).map_err(|error| error.message)?;
    Ok(media)
}

pub(super) fn copy_media_items(
    ptr: *const KestrelModelMediaItem,
    count: u32,
    prompt_len: usize,
) -> Result<Vec<RequestMedia>, String> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err("media pointer is null".to_string());
    }
    let count = usize::try_from(count).map_err(|_| "media count is invalid".to_string())?;
    // SAFETY: caller guarantees ptr points to count entries for this call.
    let raw = unsafe { std::slice::from_raw_parts(ptr, count) };
    let mut media: Vec<RequestMedia> = Vec::with_capacity(count);
    let mut seen_indices = std::collections::HashSet::with_capacity(count);
    for (index, item) in raw.iter().enumerate() {
        if (item.struct_size as usize) < size_of::<KestrelModelMediaItem>() {
            return Err(format!("media[{index}] struct_size is too small"));
        }
        if item.flags != 0 || item.reserved0 != 0 {
            return Err(format!("media[{index}] reserved fields must be zero"));
        }
        if item.kind > 2 {
            return Err(format!("media[{index}] invalid kind {}", item.kind));
        }
        if item.width == 0 || item.height == 0 || item.frame_count == 0 {
            return Err(format!(
                "media[{index}] dimensions and frame_count must be positive"
            ));
        }
        if !seen_indices.insert(item.media_index) {
            return Err(format!(
                "media[{index}] duplicate media_index {}",
                item.media_index
            ));
        }
        let expected = u64::from(item.frame_count)
            .checked_mul(u64::from(item.width))
            .and_then(|value| value.checked_mul(u64::from(item.height)))
            .and_then(|value| value.checked_mul(3))
            .ok_or_else(|| format!("media[{index}] pixel size overflow"))?;
        if item.pixels.length != expected {
            return Err(format!(
                "media[{index}] pixels length {} does not match {expected}",
                item.pixels.length
            ));
        }
        if item.pixels.data.is_null() {
            return Err(format!("media[{index}] pixels data is null"));
        }
        let pixel_len = usize::try_from(expected)
            .map_err(|_| format!("media[{index}] pixels length is invalid"))?;
        if pixel_len > isize::MAX as usize {
            return Err(format!("media[{index}] pixels length is too large"));
        }
        // SAFETY: caller guarantees pixels.data points to expected bytes for this call.
        let pixels = unsafe { std::slice::from_raw_parts(item.pixels.data, pixel_len) };
        let content_hash = fnv1a_64_rgb_image(item.width, item.height, pixels);
        if content_hash != item.content_hash {
            return Err(format!(
                "media[{index}] content_hash {} does not match payload hash {content_hash}",
                item.content_hash
            ));
        }
        let positions = if item.visual_token_positions.length == 0 {
            Vec::new()
        } else {
            if item.visual_token_positions.data.is_null() {
                return Err(format!(
                    "media[{index}] visual_token_positions data is null"
                ));
            }
            let pos_len = usize::try_from(item.visual_token_positions.length)
                .map_err(|_| format!("media[{index}] visual_token_positions length is invalid"))?;
            if pos_len > isize::MAX as usize / size_of::<u32>() {
                return Err(format!(
                    "media[{index}] visual_token_positions length is too large"
                ));
            }
            // SAFETY: caller guarantees data points to pos_len u32 values for this call.
            unsafe { std::slice::from_raw_parts(item.visual_token_positions.data, pos_len) }
                .to_vec()
        };
        if item.visual_token_count as usize != positions.len() {
            return Err(format!(
                "media[{index}] visual_token_count {} does not match positions length {}",
                item.visual_token_count,
                positions.len()
            ));
        }
        if item.token_count == 0 {
            return Err(format!("media[{index}] token_count must be positive"));
        }
        let end = u64::from(item.token_offset)
            .checked_add(u64::from(item.token_count))
            .ok_or_else(|| format!("media[{index}] token span overflow"))?;
        if end > prompt_len as u64 {
            return Err(format!(
                "media[{index}] token span {end} exceeds prompt length {prompt_len}"
            ));
        }
        if let Some(&position) = positions
            .iter()
            .find(|&&position| position as usize >= prompt_len)
        {
            return Err(format!(
                "media[{index}] visual token position {position} exceeds prompt length {prompt_len}"
            ));
        }
        if (item.grid_h == 0) != (item.grid_w == 0) {
            return Err(format!(
                "media[{index}] grid_h and grid_w must both be zero or positive"
            ));
        }
        if item.grid_t != 0 && (item.grid_h == 0 || item.grid_w == 0) {
            return Err(format!(
                "media[{index}] grid_t requires positive grid_h and grid_w"
            ));
        }
        media.push(RequestMedia {
            media_index: item.media_index,
            kind: item.kind,
            width: item.width,
            height: item.height,
            frame_count: item.frame_count,
            content_hash: item.content_hash,
            grid_t: item.grid_t,
            grid_h: item.grid_h,
            grid_w: item.grid_w,
            token_offset: item.token_offset,
            token_count: item.token_count,
            pixels: pixels.to_vec(),
            visual_token_positions: positions,
        });
    }
    Ok(media)
}

#[cfg(test)]
mod tests {
    use super::map_engine_error;
    use kestrel_engine::EngineError;
    use kestrel_model_abi::{
        KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED,
    };
    use kestrel_models::ModelError;

    #[test]
    fn engine_model_errors_map_to_abi_status() {
        assert_eq!(
            map_engine_error(&EngineError::Model(ModelError::Unsupported(
                "glimmer.ops missing".to_string()
            ))),
            KESTREL_ERR_UNSUPPORTED
        );
        assert_eq!(
            map_engine_error(&EngineError::Model(ModelError::Config("bad".to_string()))),
            KESTREL_ERR_INVALID_ARG
        );
        assert_eq!(
            map_engine_error(&EngineError::Model(ModelError::InvalidInput(
                "bad".to_string()
            ))),
            KESTREL_ERR_INVALID_ARG
        );
        assert_eq!(
            map_engine_error(&EngineError::Model(ModelError::Backend("bad".to_string()))),
            KESTREL_ERR_INTERNAL
        );
    }
}
