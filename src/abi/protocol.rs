// SPDX-License-Identifier: Apache-2.0

//! Model Package ABI v1.0 protocol callbacks for the Muse-Glimmer model package.
//!
//! Implements tokenizer, chat rendering, output-parser creation and output
//! parser push over the versioned C ABI. Handles are plugin-owned opaque
//! boxed objects; all buffers follow the length/capacity/required retry
//! protocol with `KESTREL_ERR_BUFFER_TOO_SMALL`.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::null_mut;

use kestrel_model_abi::{
    KESTREL_ERR_BUFFER_TOO_SMALL, KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG, KESTREL_OK,
    KestrelModelBuffer, KestrelModelBytes, KestrelModelChatArgs, KestrelModelChatOutput,
    KestrelModelDetokenizeArgs, KestrelModelOutputParser, KestrelModelParserArgs,
    KestrelModelParserOutput, KestrelModelParserPushArgs, KestrelModelPlugin, KestrelModelProtocol,
    KestrelModelProtocolCreateArgs, KestrelModelTokenBuffer, KestrelModelTokenSpan,
    KestrelModelTokenizeArgs, KestrelStatus,
};
use kestrel_model_protocol::{
    ChatRenderMetadata, ModelProtocol, OutputParser, OutputParserOptions, ProtocolError,
    ProtocolErrorKind,
};
use serde_json::Value;

use crate::protocol::GlimmerProtocol;

use super::helpers::{c_path, collect_chat_media, usize_to_u64, write_error_text};

#[repr(C)]
struct ProtocolHandle {
    protocol: GlimmerProtocol,
}

#[repr(C)]
struct ParserHandle {
    parser: Box<dyn OutputParser>,
    pending: Option<PendingPush>,
}

/// Cached result of a push that did not fit the caller's event buffer.
///
/// The host retries `output_parser_push` with the same tokens after
/// `KESTREL_ERR_BUFFER_TOO_SMALL`; the tokens must not be consumed twice, so
/// the serialized events are kept until a matching retry succeeds.
struct PendingPush {
    tokens: Vec<u32>,
    final_flush: bool,
    events_json: Vec<u8>,
    flags: u32,
}

fn read_struct<T: Copy>(args: *const T) -> Result<T, KestrelStatus> {
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: every ABI in-struct starts with a readable u32 struct_size.
    let struct_size = unsafe { std::ptr::read_unaligned(args.cast::<u32>()) };
    if (struct_size as usize) < std::mem::size_of::<T>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: caller guarantees args covers struct_size >= size_of::<T>() bytes.
    Ok(unsafe { std::ptr::read_unaligned(args) })
}

fn output_struct_size_fits<T>(out: *const T) -> bool {
    // SAFETY: out was validated non-null by the caller and out-structs start
    // with a readable u32 struct_size.
    let struct_size = unsafe { std::ptr::read_unaligned(out.cast::<u32>()) };
    (struct_size as usize) >= std::mem::size_of::<T>()
}

fn borrowed_bytes(bytes: &KestrelModelBytes) -> Result<&[u8], KestrelStatus> {
    if bytes.length == 0 {
        return Ok(&[]);
    }
    if bytes.data.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let len = usize::try_from(bytes.length).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    if len > isize::MAX as usize {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: caller guarantees data points to length valid bytes for this call.
    Ok(unsafe { std::slice::from_raw_parts(bytes.data, len) })
}

fn borrowed_tokens(span: &KestrelModelTokenSpan) -> Result<&[u32], KestrelStatus> {
    if span.length == 0 {
        return Ok(&[]);
    }
    if span.data.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let len = usize::try_from(span.length).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    if len > isize::MAX as usize / std::mem::size_of::<u32>() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: caller guarantees data points to length u32 tokens for this call.
    Ok(unsafe { std::slice::from_raw_parts(span.data, len) })
}

fn write_byte_buffer(out: &mut KestrelModelBuffer, bytes: &[u8]) -> KestrelStatus {
    let required = usize_to_u64(bytes.len());
    if out.data.is_null() || out.capacity < required {
        out.length = required;
        return KESTREL_ERR_BUFFER_TOO_SMALL;
    }
    if !bytes.is_empty() {
        // SAFETY: caller guarantees data covers capacity >= required bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.data, bytes.len()) };
    }
    out.length = required;
    KESTREL_OK
}

fn write_token_buffer(out: &mut KestrelModelTokenBuffer, tokens: &[u32]) -> KestrelStatus {
    let required = usize_to_u64(tokens.len());
    if out.data.is_null() || out.capacity < required {
        out.length = required;
        return KESTREL_ERR_BUFFER_TOO_SMALL;
    }
    if !tokens.is_empty() {
        // SAFETY: caller guarantees data covers capacity >= required tokens.
        unsafe { std::ptr::copy_nonoverlapping(tokens.as_ptr(), out.data, tokens.len()) };
    }
    out.length = required;
    KESTREL_OK
}

unsafe fn write_optional_error_text(buffer: *mut KestrelModelBuffer, message: &str) {
    if buffer.is_null() {
        return;
    }
    // SAFETY: caller provides a writable error buffer (or null, checked above).
    unsafe { write_error_text(&mut *buffer, message) };
}

fn map_protocol_error(error: &ProtocolError) -> KestrelStatus {
    match error.kind {
        ProtocolErrorKind::InvalidArgument => KESTREL_ERR_INVALID_ARG,
        ProtocolErrorKind::Unsupported => kestrel_model_abi::KESTREL_ERR_UNSUPPORTED,
        ProtocolErrorKind::Internal | ProtocolErrorKind::Abi => KESTREL_ERR_INTERNAL,
    }
}

fn validate_protocol_options(bytes: &KestrelModelBytes) -> Result<(), KestrelStatus> {
    let slice = borrowed_bytes(bytes)?;
    if slice.is_empty() {
        return Ok(());
    }
    let value: Value = serde_json::from_slice(slice).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    if value.is_object() || value.is_null() {
        Ok(())
    } else {
        Err(KESTREL_ERR_INVALID_ARG)
    }
}

fn parse_request_json(bytes: &KestrelModelBytes) -> Result<serde_json::Map<String, Value>, String> {
    let slice = borrowed_bytes(bytes).map_err(|_| "request_json buffer is invalid".to_string())?;
    if slice.is_empty() {
        return Err("request_json must be a JSON object".to_string());
    }
    let text = std::str::from_utf8(slice)
        .map_err(|error| format!("request_json is not valid UTF-8: {error}"))?;
    let value: Value = serde_json::from_str(text)
        .map_err(|error| format!("request_json is not valid JSON: {error}"))?;
    match value {
        Value::Object(map) => Ok(map),
        _ => Err("request_json must be a JSON object".to_string()),
    }
}

pub(super) unsafe extern "C" fn protocol_create(
    _plugin: *mut KestrelModelPlugin,
    args: *const KestrelModelProtocolCreateArgs,
    protocol_out: *mut *mut KestrelModelProtocol,
) -> KestrelStatus {
    if protocol_out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: protocol_out is a non-null writable out pointer.
    unsafe { *protocol_out = null_mut() };
    let args = match read_struct(args) {
        Ok(args) => args,
        Err(status) => return status,
    };
    if args.flags != 0 {
        return KESTREL_ERR_INVALID_ARG;
    }
    let Some(model_dir) = c_path(args.model_dir) else {
        return KESTREL_ERR_INVALID_ARG;
    };
    if let Err(status) = validate_protocol_options(&args.options_json) {
        return status;
    }
    let loaded = catch_unwind(AssertUnwindSafe(|| GlimmerProtocol::new(&model_dir)));
    match loaded {
        Ok(Ok(protocol)) => {
            let handle = Box::new(ProtocolHandle { protocol });
            // SAFETY: protocol_out is non-null; handle ownership moves to caller.
            unsafe { *protocol_out = Box::into_raw(handle).cast::<KestrelModelProtocol>() };
            KESTREL_OK
        }
        Ok(Err(error)) => map_protocol_error(&error),
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}

pub(super) unsafe extern "C" fn protocol_destroy(
    protocol: *mut KestrelModelProtocol,
) -> KestrelStatus {
    if protocol.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: protocol was produced by Box::into_raw in protocol_create
        // and is destroyed once.
        unsafe { drop(Box::from_raw(protocol.cast::<ProtocolHandle>())) };
    }));
    match result {
        Ok(()) => KESTREL_OK,
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}

pub(super) unsafe extern "C" fn protocol_model_info(
    protocol: *mut KestrelModelProtocol,
    out: *mut KestrelModelBuffer,
) -> KestrelStatus {
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out is a non-null writable buffer struct.
    unsafe { (*out).length = 0 };
    if protocol.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: protocol handle is live for this call.
    let handle = unsafe { &*protocol.cast::<ProtocolHandle>() };
    // SAFETY: out is non-null and valid.
    let out = unsafe { &mut *out };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let info = handle.protocol.info()?;
        serde_json::to_vec(&info).map_err(|error| {
            ProtocolError::internal(format!("failed to serialize model info: {error}"))
        })
    }));
    match result {
        Ok(Ok(bytes)) => write_byte_buffer(out, &bytes),
        Ok(Err(error)) => map_protocol_error(&error),
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}

pub(super) unsafe extern "C" fn protocol_tokenize(
    protocol: *mut KestrelModelProtocol,
    args: *const KestrelModelTokenizeArgs,
    out: *mut KestrelModelTokenBuffer,
) -> KestrelStatus {
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out is a non-null writable token buffer struct.
    unsafe { (*out).length = 0 };
    if protocol.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let args = match read_struct(args) {
        Ok(args) => args,
        Err(status) => return status,
    };
    if args.flags & !1 != 0 {
        return KESTREL_ERR_INVALID_ARG;
    }
    let text = match borrowed_bytes(&args.text) {
        Ok(bytes) => match std::str::from_utf8(bytes) {
            Ok(text) => text,
            Err(_) => return KESTREL_ERR_INVALID_ARG,
        },
        Err(status) => return status,
    };
    let add_special = args.flags & 1 != 0;
    // SAFETY: protocol handle is live for this call.
    let handle = unsafe { &*protocol.cast::<ProtocolHandle>() };
    let result = catch_unwind(AssertUnwindSafe(|| {
        handle.protocol.tokenize(text, add_special)
    }));
    // SAFETY: out is non-null and valid.
    let out = unsafe { &mut *out };
    match result {
        Ok(Ok(tokens)) => write_token_buffer(out, &tokens),
        Ok(Err(error)) => map_protocol_error(&error),
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}

pub(super) unsafe extern "C" fn protocol_detokenize(
    protocol: *mut KestrelModelProtocol,
    args: *const KestrelModelDetokenizeArgs,
    out: *mut KestrelModelBuffer,
) -> KestrelStatus {
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out is a non-null writable byte buffer struct.
    unsafe { (*out).length = 0 };
    if protocol.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let args = match read_struct(args) {
        Ok(args) => args,
        Err(status) => return status,
    };
    if args.flags & !1 != 0 {
        return KESTREL_ERR_INVALID_ARG;
    }
    let tokens = match borrowed_tokens(&args.tokens) {
        Ok(tokens) => tokens,
        Err(status) => return status,
    };
    let skip_special = args.flags & 1 != 0;
    // SAFETY: protocol handle is live for this call.
    let handle = unsafe { &*protocol.cast::<ProtocolHandle>() };
    let result = catch_unwind(AssertUnwindSafe(|| {
        handle.protocol.detokenize(tokens, skip_special)
    }));
    // SAFETY: out is non-null and valid.
    let out = unsafe { &mut *out };
    match result {
        Ok(Ok(text)) => write_byte_buffer(out, text.as_bytes()),
        Ok(Err(error)) => map_protocol_error(&error),
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}

pub(super) unsafe extern "C" fn protocol_chat_render(
    protocol: *mut KestrelModelProtocol,
    args: *const KestrelModelChatArgs,
    out: *mut KestrelModelChatOutput,
) -> KestrelStatus {
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    if !output_struct_size_fits(out) {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out is non-null and covers at least KestrelModelChatOutput.
    let output = unsafe { &mut *out };
    output.tokens.length = 0;
    output.metadata_json.length = 0;
    output.error_text.length = 0;
    if protocol.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let args = match read_struct(args) {
        Ok(args) => args,
        Err(status) => {
            // SAFETY: output.error_text is a valid caller-provided buffer.
            unsafe { write_optional_error_text(&mut output.error_text, "invalid chat args") };
            return status;
        }
    };
    if args.flags != 0 {
        // SAFETY: output.error_text is a valid caller-provided buffer.
        unsafe { write_optional_error_text(&mut output.error_text, "chat flags must be 0") };
        return KESTREL_ERR_INVALID_ARG;
    }
    let media = match collect_chat_media(args.media, args.media_count) {
        Ok(media) => media,
        Err(message) => {
            // SAFETY: output.error_text is a valid caller-provided buffer.
            unsafe { write_optional_error_text(&mut output.error_text, &message) };
            return KESTREL_ERR_INVALID_ARG;
        }
    };
    let request = match parse_request_json(&args.request_json) {
        Ok(request) => request,
        Err(message) => {
            // SAFETY: output.error_text is a valid caller-provided buffer.
            unsafe { write_optional_error_text(&mut output.error_text, &message) };
            return KESTREL_ERR_INVALID_ARG;
        }
    };
    // SAFETY: protocol handle is live for this call.
    let handle = unsafe { &*protocol.cast::<ProtocolHandle>() };
    let rendered = catch_unwind(AssertUnwindSafe(|| {
        handle.protocol.chat_render_with_media(&request, &media)
    }));
    let rendered = match rendered {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => {
            // SAFETY: output.error_text is a valid caller-provided buffer.
            unsafe { write_optional_error_text(&mut output.error_text, &error.message) };
            return map_protocol_error(&error);
        }
        Err(_) => {
            // SAFETY: output.error_text is a valid caller-provided buffer.
            unsafe {
                write_optional_error_text(
                    &mut output.error_text,
                    "internal panic in protocol_chat_render",
                )
            };
            return KESTREL_ERR_INTERNAL;
        }
    };
    let metadata = if rendered.stop_token_ids.is_empty()
        && rendered.stop_strings.is_empty()
        && rendered.media.is_empty()
    {
        Vec::new()
    } else {
        let metadata = ChatRenderMetadata {
            stop_token_ids: rendered.stop_token_ids.clone(),
            stop_strings: rendered.stop_strings.clone(),
            media: rendered.media.clone(),
        };
        match serde_json::to_vec(&metadata) {
            Ok(bytes) => bytes,
            Err(error) => {
                let message = format!("failed to serialize chat metadata: {error}");
                // SAFETY: output.error_text is a valid caller-provided buffer.
                unsafe { write_optional_error_text(&mut output.error_text, &message) };
                return KESTREL_ERR_INTERNAL;
            }
        }
    };
    let tokens_len = usize_to_u64(rendered.tokens.len());
    let metadata_len = usize_to_u64(metadata.len());
    let tokens_fit = !output.tokens.data.is_null() && output.tokens.capacity >= tokens_len;
    let metadata_fit =
        !output.metadata_json.data.is_null() && output.metadata_json.capacity >= metadata_len;
    if !tokens_fit || !metadata_fit {
        output.tokens.length = tokens_len;
        output.metadata_json.length = metadata_len;
        return KESTREL_ERR_BUFFER_TOO_SMALL;
    }
    if !rendered.tokens.is_empty() {
        // SAFETY: tokens buffer covers capacity >= tokens_len tokens.
        unsafe {
            std::ptr::copy_nonoverlapping(
                rendered.tokens.as_ptr(),
                output.tokens.data,
                rendered.tokens.len(),
            )
        };
    }
    output.tokens.length = tokens_len;
    if !metadata.is_empty() {
        // SAFETY: metadata buffer covers capacity >= metadata_len bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                metadata.as_ptr(),
                output.metadata_json.data,
                metadata.len(),
            )
        };
    }
    output.metadata_json.length = metadata_len;
    output.error_text.length = 0;
    output.flags = u32::from(rendered.open_thinking);
    match (
        rendered.thinking_budget_max,
        rendered.thinking_close_token_id,
    ) {
        (Some(max_tokens), Some(close_token)) => {
            output.thinking_budget_max = max_tokens;
            output.thinking_close_token_id = close_token;
        }
        _ => {
            output.thinking_budget_max = 0;
            output.thinking_close_token_id = 0;
        }
    }
    KESTREL_OK
}

pub(super) unsafe extern "C" fn protocol_output_parser_create(
    protocol: *mut KestrelModelProtocol,
    args: *const KestrelModelParserArgs,
    parser_out: *mut *mut KestrelModelOutputParser,
    error_text: *mut KestrelModelBuffer,
) -> KestrelStatus {
    if parser_out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: parser_out is a non-null writable out pointer.
    unsafe { *parser_out = null_mut() };
    if protocol.is_null() || args.is_null() {
        // SAFETY: error_text may be null; helper handles it.
        unsafe { write_optional_error_text(error_text, "null protocol or parser args") };
        return KESTREL_ERR_INVALID_ARG;
    }
    let args = match read_struct(args) {
        Ok(args) => args,
        Err(status) => {
            // SAFETY: error_text may be null; helper handles it.
            unsafe { write_optional_error_text(error_text, "invalid parser args") };
            return status;
        }
    };
    if args.flags != 0 {
        // SAFETY: error_text may be null; helper handles it.
        unsafe { write_optional_error_text(error_text, "parser flags must be 0") };
        return KESTREL_ERR_INVALID_ARG;
    }
    let options_bytes = match borrowed_bytes(&args.options_json) {
        Ok(bytes) => bytes,
        Err(status) => {
            // SAFETY: error_text may be null; helper handles it.
            unsafe { write_optional_error_text(error_text, "options_json buffer is invalid") };
            return status;
        }
    };
    if options_bytes.is_empty() {
        // SAFETY: error_text may be null; helper handles it.
        unsafe { write_optional_error_text(error_text, "options_json must not be empty") };
        return KESTREL_ERR_INVALID_ARG;
    }
    let options = match serde_json::from_slice::<OutputParserOptions>(options_bytes) {
        Ok(options) => options,
        Err(error) => {
            let message = format!("invalid output parser options JSON: {error}");
            // SAFETY: error_text may be null; helper handles it.
            unsafe { write_optional_error_text(error_text, &message) };
            return KESTREL_ERR_INVALID_ARG;
        }
    };
    // SAFETY: protocol handle is live for this call.
    let handle = unsafe { &*protocol.cast::<ProtocolHandle>() };
    let created = catch_unwind(AssertUnwindSafe(|| {
        handle.protocol.create_output_parser(&options)
    }));
    match created {
        Ok(Ok(parser)) => {
            let handle = Box::new(ParserHandle {
                parser,
                pending: None,
            });
            // SAFETY: parser_out is a non-null out pointer; ownership moves to caller.
            unsafe { *parser_out = Box::into_raw(handle).cast::<KestrelModelOutputParser>() };
            // SAFETY: error_text may be null; set length only when non-null.
            unsafe {
                if !error_text.is_null() {
                    (*error_text).length = 0;
                }
            }
            KESTREL_OK
        }
        Ok(Err(error)) => {
            // SAFETY: error_text may be null; helper handles it.
            unsafe { write_optional_error_text(error_text, &error.message) };
            map_protocol_error(&error)
        }
        Err(_) => {
            // SAFETY: error_text may be null; helper handles it.
            unsafe {
                write_optional_error_text(
                    error_text,
                    "internal panic in protocol_output_parser_create",
                )
            };
            KESTREL_ERR_INTERNAL
        }
    }
}

pub(super) unsafe extern "C" fn output_parser_destroy(
    parser: *mut KestrelModelOutputParser,
) -> KestrelStatus {
    if parser.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: parser was produced by Box::into_raw in
        // protocol_output_parser_create and is destroyed once.
        unsafe { drop(Box::from_raw(parser.cast::<ParserHandle>())) };
    }));
    match result {
        Ok(()) => KESTREL_OK,
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}

pub(super) unsafe extern "C" fn output_parser_push(
    parser: *mut KestrelModelOutputParser,
    args: *const KestrelModelParserPushArgs,
    out: *mut KestrelModelParserOutput,
) -> KestrelStatus {
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    if !output_struct_size_fits(out) {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out is non-null and covers at least KestrelModelParserOutput.
    let output = unsafe { &mut *out };
    output.events_json.length = 0;
    output.error_text.length = 0;
    if parser.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let args = match read_struct(args) {
        Ok(args) => args,
        Err(status) => {
            // SAFETY: output.error_text is a valid caller-provided buffer.
            unsafe {
                write_optional_error_text(&mut output.error_text, "invalid parser push args")
            };
            return status;
        }
    };
    if args.flags & !1 != 0 {
        // SAFETY: output.error_text is a valid caller-provided buffer.
        unsafe {
            write_optional_error_text(
                &mut output.error_text,
                "parser push flags must contain only the final flush bit",
            )
        };
        return KESTREL_ERR_INVALID_ARG;
    }
    let tokens = match borrowed_tokens(&args.tokens) {
        Ok(tokens) => tokens,
        Err(status) => {
            // SAFETY: output.error_text is a valid caller-provided buffer.
            unsafe { write_optional_error_text(&mut output.error_text, "token span is invalid") };
            return status;
        }
    };
    let final_flush = args.flags & 1 != 0;
    // SAFETY: parser handle is live and exclusively borrowed by the host.
    let handle = unsafe { &mut *parser.cast::<ParserHandle>() };
    let retry = matches!(
        handle.pending.as_ref(),
        Some(pending) if pending.final_flush == final_flush && pending.tokens.as_slice() == tokens
    );
    let (events_bytes, flags) = if retry {
        let pending = handle
            .pending
            .as_ref()
            .expect("retry requires a pending result");
        (pending.events_json.clone(), pending.flags)
    } else {
        handle.pending = None;
        let pushed = catch_unwind(AssertUnwindSafe(|| handle.parser.push(tokens, final_flush)));
        let pushed = match pushed {
            Ok(Ok(pushed)) => pushed,
            Ok(Err(error)) => {
                // SAFETY: output.error_text is a valid caller-provided buffer.
                unsafe { write_optional_error_text(&mut output.error_text, &error.message) };
                return map_protocol_error(&error);
            }
            Err(_) => {
                // SAFETY: output.error_text is a valid caller-provided buffer.
                unsafe {
                    write_optional_error_text(
                        &mut output.error_text,
                        "internal panic in output_parser_push",
                    )
                };
                return KESTREL_ERR_INTERNAL;
            }
        };
        let events_bytes = match serde_json::to_vec(&pushed.events) {
            Ok(bytes) => bytes,
            Err(error) => {
                let message = format!("failed to serialize output events: {error}");
                // SAFETY: output.error_text is a valid caller-provided buffer.
                unsafe { write_optional_error_text(&mut output.error_text, &message) };
                return KESTREL_ERR_INTERNAL;
            }
        };
        let flags = u32::from(pushed.stopped) | (u32::from(pushed.has_tool_calls) << 1);
        (events_bytes, flags)
    };
    let status = write_byte_buffer(&mut output.events_json, &events_bytes);
    if status == KESTREL_ERR_BUFFER_TOO_SMALL {
        if !retry {
            handle.pending = Some(PendingPush {
                tokens: tokens.to_vec(),
                final_flush,
                events_json: events_bytes,
                flags,
            });
        }
        return status;
    }
    if status != KESTREL_OK {
        return status;
    }
    handle.pending = None;
    output.flags = flags;
    output.error_text.length = 0;
    KESTREL_OK
}
