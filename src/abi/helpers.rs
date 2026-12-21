// SPDX-License-Identifier: Apache-2.0

//! Small FFI conversion helpers shared by the Model Package ABI adapter.

use std::ffi::{CStr, c_char};

use std::path::PathBuf;

use kestrel_engine::EngineError;
use kestrel_model_abi::{
    KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED, KestrelModelBuffer,
    KestrelStatus,
};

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
