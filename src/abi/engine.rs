// SPDX-License-Identifier: Apache-2.0

//! `engine_create` / `engine_destroy` / `engine_generate` / `engine_stats`
//! Model Package ABI v1.0 adapter.

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::null_mut;

use kestrel_engine::{FinishReason, GenerateRequest, SamplingParams, StageBackend, ThinkingBudget};
use kestrel_model_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_ERR_INTERNAL,
    KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED, KESTREL_MODEL_BATCH_ARGS_SIZE,
    KESTREL_MODEL_CREATE_ARGS_SIZE, KESTREL_MODEL_FINISH_LENGTH, KESTREL_MODEL_FINISH_STOP_TOKEN,
    KESTREL_MODEL_OUTPUT_SIZE, KESTREL_MODEL_REQUEST_SIZE, KESTREL_MODEL_STATS_SIZE, KESTREL_OK,
    KestrelModelBatchArgs, KestrelModelCreateArgs, KestrelModelEngine, KestrelModelOutput,
    KestrelModelPlugin, KestrelModelRequest, KestrelModelStats, KestrelModelTokenCallback,
    KestrelStatus, empty_model_batch_args, empty_model_create_args, empty_model_stats,
};

use crate::engine::GlimmerEngine;

use super::helpers::{c_path, copy_tokens, map_engine_error};
use super::options::{BaseCreateConfig, parse_engine_config};

#[repr(C)]
pub(super) struct GlimmerModelEngineHandle {
    pub(super) engine: GlimmerEngine,
}

/// # Safety
///
/// Returns a boxed handle converted to a raw pointer; the caller owns it and
/// must destroy it with `engine_destroy`.
pub(super) unsafe fn create_engine_handle(engine: GlimmerEngine) -> *mut KestrelModelEngine {
    let handle = Box::new(GlimmerModelEngineHandle { engine });
    Box::into_raw(handle).cast::<KestrelModelEngine>()
}

pub(super) unsafe extern "C" fn engine_create(
    _plugin: *mut KestrelModelPlugin,
    args: *const KestrelModelCreateArgs,
    engine_out: *mut *mut KestrelModelEngine,
) -> KestrelStatus {
    if args.is_null() || engine_out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out pointer was validated non-null above.
    unsafe { *engine_out = null_mut() };
    let raw = match read_create_args(args) {
        Ok(raw) => raw,
        Err(status) => return status,
    };
    if raw.flags != 0 {
        return KESTREL_ERR_INVALID_ARG;
    }
    let Some(model_dir) = c_path(raw.model_dir) else {
        return KESTREL_ERR_INVALID_ARG;
    };
    let Some(backend_plugin_path) = c_path(raw.backend_plugin_path) else {
        return KESTREL_ERR_INVALID_ARG;
    };
    let compute_dtype = match raw.compute_dtype {
        0 => None,
        KESTREL_DTYPE_F32 | KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => Some(raw.compute_dtype),
        _ => return KESTREL_ERR_UNSUPPORTED,
    };
    if raw.max_context == 0 || raw.max_sequences == 0 || raw.block_size == 0 {
        return KESTREL_ERR_INVALID_ARG;
    }
    let kv_blocks = if raw.kv_blocks == 0 {
        None
    } else {
        Some(raw.kv_blocks as usize)
    };
    let options_json = match options_bytes(&raw) {
        Ok(bytes) => bytes,
        Err(status) => return status,
    };
    let super::options::EngineOptions {
        config,
        mlp,
        startup,
        lookup,
        profile,
    } = match parse_engine_config(
        BaseCreateConfig {
            max_context: raw.max_context as usize,
            max_sequences: raw.max_sequences as usize,
            block_size: raw.block_size as usize,
            compute_dtype,
            kv_blocks_override: kv_blocks,
            model_dir: &model_dir,
        },
        options_json,
    ) {
        Ok(config) => config,
        Err(_) => return KESTREL_ERR_INVALID_ARG,
    };
    let backend = StageBackend {
        plugin_path: backend_plugin_path,
        device_index: raw.device_index,
    };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let start = (profile != crate::engine::profile::Mode::Off).then(std::time::Instant::now);
        let mut engine = GlimmerEngine::load_startup(&[backend], &model_dir, config, mlp, startup)?;
        if let Some(tokens) = lookup {
            engine.enable_prompt_lookup(tokens)?;
            engine.load_lookup_vocabulary(&model_dir)?;
        }
        engine.configure_profile(profile, start);
        Ok(engine)
    }));
    match result {
        Ok(Ok(engine)) => {
            // SAFETY: engine_out is non-null and valid; handle ownership moves to caller.
            unsafe { *engine_out = create_engine_handle(engine) };
            KESTREL_OK
        }
        Ok(Err(error)) => {
            crate::engine::profile::load_error(profile, &error);
            map_engine_error(&error)
        }
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}

pub(super) unsafe extern "C" fn engine_destroy(engine: *mut KestrelModelEngine) -> KestrelStatus {
    if engine.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: engine was produced by Box::into_raw in engine_create and destroyed once.
    unsafe {
        drop(Box::from_raw(engine.cast::<GlimmerModelEngineHandle>()));
    }
    KESTREL_OK
}

pub(super) unsafe extern "C" fn engine_stats(
    engine: *mut KestrelModelEngine,
    out: *mut KestrelModelStats,
) -> KestrelStatus {
    if engine.is_null() || out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: out is non-null; read struct_size before writing within caller capacity.
    let caller_size = unsafe { (*out).struct_size };
    if (caller_size as usize) < KESTREL_MODEL_STATS_SIZE as usize {
        return KESTREL_ERR_INVALID_ARG;
    }
    let mut stats = empty_model_stats();
    // SAFETY: engine is live for this call; handle was created by engine_create.
    let handle = unsafe { &*engine.cast::<GlimmerModelEngineHandle>() };
    let spec = handle.engine.spec_stats();
    stats.draft_rounds = spec.draft_rounds;
    stats.draft_proposed = spec.draft_proposed;
    stats.draft_accepted = spec.draft_accepted;
    stats.verified_tokens = spec.verified_tokens;
    stats.delivered_tokens = spec.delivered_tokens;
    stats.trimmed_tokens = spec.trimmed_tokens;
    stats.prefix_cache_available = u64::from(handle.engine.prefix_cache_enabled());
    if let Some(prefix) = handle.engine.prefix_cache_stats() {
        stats.prefix_hits = prefix.hits;
        stats.prefix_misses = prefix.misses;
        // Byte-bounded LRU: prefix_cached_blocks reports cached session
        // snapshots and prefix_matched_tokens reports skipped prefix tokens;
        // slot capacity/free fields stay zero because capacity is byte-based.
        stats.prefix_cached_blocks = prefix.cached_sessions as u64;
        stats.prefix_matched_tokens = prefix.saved_tokens;
        stats.prefix_evictions = prefix.evictions;
    }
    // SAFETY: caller validated struct_size >= KESTREL_MODEL_STATS_SIZE;
    // copy the full current struct.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&stats as *const KestrelModelStats).cast::<u8>(),
            out.cast::<u8>(),
            std::mem::size_of::<KestrelModelStats>(),
        )
    };
    KESTREL_OK
}

/// # Safety
/// The output and its token buffer must remain writable for this call.
unsafe fn write_output(
    ptr: *mut KestrelModelOutput,
    output: &kestrel_engine::GenerateOutput,
    limit: usize,
) -> Result<(), KestrelStatus> {
    if output.tokens.len() > limit {
        return Err(KESTREL_ERR_INTERNAL);
    }
    // SAFETY: the caller validated the output pointer and token buffer.
    let raw_output = unsafe { &mut *ptr };
    let Ok(tokens_len) = u32::try_from(output.tokens.len()) else {
        return Err(KESTREL_ERR_INTERNAL);
    };
    if tokens_len > raw_output.tokens_capacity {
        return Err(KESTREL_ERR_INTERNAL);
    }
    for (slot, &token) in output.tokens.iter().enumerate() {
        // SAFETY: write within caller allocation bounded above.
        unsafe { raw_output.tokens.add(slot).write(token) };
    }
    raw_output.tokens_len = tokens_len;
    raw_output.finish_reason = match output.finish_reason {
        FinishReason::Length => KESTREL_MODEL_FINISH_LENGTH,
        FinishReason::StopToken => KESTREL_MODEL_FINISH_STOP_TOKEN,
    };
    Ok(())
}

struct CallbackState {
    callback: KestrelModelTokenCallback,
    user_data: *mut c_void,
    failed: bool,
}

impl CallbackState {
    fn emit(&mut self, index: usize, token: u32, count: usize) {
        if self.failed {
            return;
        }
        let Some(index) = u32::try_from(index).ok().filter(|&i| (i as usize) < count) else {
            self.failed = true;
            return;
        };
        self.failed = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: the caller keeps the callback and its data live for this batch.
            unsafe { (self.callback)(self.user_data, index, token) };
        }))
        .is_err();
    }
}

/// # Safety
/// The caller provides `num_requests` entries for each non-null input array.
unsafe fn parse_batch(
    raw_args: &KestrelModelBatchArgs,
) -> Result<Vec<GenerateRequest>, KestrelStatus> {
    let count = raw_args.num_requests as usize;
    let session_ids = if !raw_args.session_ids.is_null() {
        // SAFETY: trailing array contains num_requests u64 entries for this call.
        Some(unsafe { std::slice::from_raw_parts(raw_args.session_ids, count) })
    } else {
        None
    };
    let thinking_budget_max = if !raw_args.thinking_budget_max.is_null() {
        // SAFETY: trailing array contains num_requests u32 entries for this call.
        Some(unsafe { std::slice::from_raw_parts(raw_args.thinking_budget_max, count) })
    } else {
        None
    };
    let thinking_close_tokens = if !raw_args.thinking_close_tokens.is_null() {
        // SAFETY: trailing array contains num_requests u32 entries for this call.
        Some(unsafe { std::slice::from_raw_parts(raw_args.thinking_close_tokens, count) })
    } else {
        None
    };
    if let Some(maxes) = thinking_budget_max
        && maxes.iter().any(|&max_tokens| max_tokens > 0)
        && thinking_close_tokens.is_none()
    {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut requests = Vec::with_capacity(count);
    for index in 0..count {
        // SAFETY: requests array has num_requests entries.
        let raw = unsafe { &*raw_args.requests.add(index) };
        let session_id = session_ids.map_or(0, |ids| ids[index]);
        let thinking_budget = match thinking_budget_max {
            Some(maxes) if maxes[index] > 0 => {
                let close_token = thinking_close_tokens.ok_or(KESTREL_ERR_INVALID_ARG)?[index];
                let max_tokens =
                    usize::try_from(maxes[index]).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
                Some(ThinkingBudget {
                    max_tokens,
                    close_token,
                })
            }
            _ => None,
        };
        requests.push(parse_request(raw, session_id, thinking_budget)?);
    }
    Ok(requests)
}

pub(super) unsafe extern "C" fn engine_generate(
    engine: *mut KestrelModelEngine,
    args: *const KestrelModelBatchArgs,
) -> KestrelStatus {
    if engine.is_null() || args.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let raw_args = match read_model_batch_args(args) {
        Ok(args) => args,
        Err(status) => return status,
    };
    if raw_args.num_requests == 0 {
        return KESTREL_OK;
    }
    if raw_args.requests.is_null() || raw_args.outputs.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let count = raw_args.num_requests as usize;
    // SAFETY: the request array is non-null and all inputs are live for the batch.
    let requests = match unsafe { parse_batch(&raw_args) } {
        Ok(requests) => requests,
        Err(status) => return status,
    };
    // SAFETY: outputs array has num_requests entries.
    let output_ptrs: Vec<*mut KestrelModelOutput> = (0..count)
        .map(|index| unsafe { raw_args.outputs.add(index) })
        .collect();
    for (index, ptr) in output_ptrs.iter().enumerate() {
        // SAFETY: ptr is valid; validate output buffer before calling engine.
        let output = unsafe { &**ptr };
        if (output.struct_size as usize) < KESTREL_MODEL_OUTPUT_SIZE as usize
            || output.tokens.is_null()
            || (output.tokens_capacity as usize) < requests[index].max_new_tokens
        {
            return KESTREL_ERR_INVALID_ARG;
        }
    }

    let mut callback_state = raw_args.on_token.map(|callback| CallbackState {
        callback,
        user_data: raw_args.user_data,
        failed: false,
    });
    // SAFETY: engine pointer came from engine_create; keep the boxed handle alive.
    let handle = unsafe { &mut *engine.cast::<GlimmerModelEngineHandle>() };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let mut on_token = |index: usize, token: u32| {
            if let Some(state) = callback_state.as_mut() {
                state.emit(index, token, count);
            }
        };
        if raw_args.on_token.is_some() {
            handle
                .engine
                .generate_batch_streaming(&requests, &mut on_token)
        } else {
            handle.engine.generate_batch(&requests)
        }
    }));
    if callback_state.as_ref().is_some_and(|state| state.failed) {
        return KESTREL_ERR_INTERNAL;
    }
    match result {
        Ok(Ok(outputs)) if outputs.len() == count => {
            for (index, (output, ptr)) in outputs.iter().zip(output_ptrs).enumerate() {
                // SAFETY: this batch's output slots and token buffers were validated before generation.
                if let Err(status) =
                    unsafe { write_output(ptr, output, requests[index].max_new_tokens) }
                {
                    return status;
                }
            }
            KESTREL_OK
        }
        Ok(Ok(_)) => KESTREL_ERR_INTERNAL,
        Ok(Err(error)) => map_engine_error(&error),
        Err(_) => KESTREL_ERR_INTERNAL,
    }
}

fn read_create_args(
    args: *const KestrelModelCreateArgs,
) -> Result<KestrelModelCreateArgs, KestrelStatus> {
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: args is non-null and its first field is the ABI-mandated struct_size.
    let struct_size = unsafe { std::ptr::read_unaligned(args.cast::<u32>()) };
    if (struct_size as usize) < KESTREL_MODEL_CREATE_ARGS_SIZE as usize {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut local = empty_model_create_args();
    // SAFETY: caller guarantees args covers struct_size >= KESTREL_MODEL_CREATE_ARGS_SIZE
    // bytes; copy the full current struct.
    unsafe {
        std::ptr::copy_nonoverlapping(
            args.cast::<u8>(),
            (&mut local as *mut KestrelModelCreateArgs).cast::<u8>(),
            std::mem::size_of::<KestrelModelCreateArgs>(),
        );
    }
    Ok(local)
}

fn options_bytes(args: &KestrelModelCreateArgs) -> Result<&[u8], KestrelStatus> {
    if args.options_json.length == 0 {
        return Ok(&[]);
    }
    if args.options_json.data.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let len = usize::try_from(args.options_json.length).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    if len > isize::MAX as usize {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: caller guarantees data points to length bytes valid for this call.
    Ok(unsafe { std::slice::from_raw_parts(args.options_json.data, len) })
}

fn read_model_batch_args(
    args: *const KestrelModelBatchArgs,
) -> Result<KestrelModelBatchArgs, KestrelStatus> {
    if args.is_null() {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    // SAFETY: args is non-null and its first field is the ABI-mandated struct_size.
    let struct_size = unsafe { std::ptr::read_unaligned(args.cast::<u32>()) };
    if (struct_size as usize) < KESTREL_MODEL_BATCH_ARGS_SIZE as usize {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let mut local = empty_model_batch_args();
    // SAFETY: caller guarantees args covers struct_size >= KESTREL_MODEL_BATCH_ARGS_SIZE
    // bytes; copy the full current struct.
    unsafe {
        std::ptr::copy_nonoverlapping(
            args.cast::<u8>(),
            (&mut local as *mut KestrelModelBatchArgs).cast::<u8>(),
            std::mem::size_of::<KestrelModelBatchArgs>(),
        );
    }
    Ok(local)
}

fn parse_request(
    raw: &KestrelModelRequest,
    session_id: u64,
    thinking_budget: Option<ThinkingBudget>,
) -> Result<GenerateRequest, KestrelStatus> {
    if (raw.struct_size as usize) < KESTREL_MODEL_REQUEST_SIZE as usize {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if raw.flags != 0 || raw.max_new_tokens == 0 || raw.max_new_tokens > i32::MAX as u32 {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    if !raw.min_p.is_finite() || !(0.0..=1.0).contains(&raw.min_p) {
        return Err(KESTREL_ERR_INVALID_ARG);
    }
    let prompt = copy_tokens(raw.prompt, raw.prompt_len)?;
    let stop_tokens = copy_tokens(raw.stop_tokens, raw.stop_len)?;
    let media = super::media::copy_media_items(raw.media, raw.media_count, prompt.len())
        .map_err(|_| KESTREL_ERR_INVALID_ARG)?;
    Ok(GenerateRequest {
        prompt,
        max_new_tokens: raw.max_new_tokens as usize,
        sampling: SamplingParams {
            temperature: raw.temperature,
            top_p: raw.top_p,
            top_k: raw.top_k,
            min_p: raw.min_p,
            seed: raw.seed,
        },
        stop_tokens,
        session_id,
        thinking_budget,
        media,
    })
}

#[cfg(test)]
mod tests {
    use kestrel_engine::ThinkingBudget;
    use kestrel_model_abi::{
        KESTREL_ERR_INVALID_ARG, KESTREL_MODEL_BATCH_ARGS_SIZE, KESTREL_MODEL_CREATE_ARGS_SIZE,
        KESTREL_MODEL_REQUEST_SIZE, KestrelModelBatchArgs, KestrelModelBytes,
        KestrelModelCreateArgs, KestrelModelRequest, empty_model_create_args, empty_model_request,
    };

    use super::{
        empty_model_batch_args, options_bytes, parse_request, read_create_args,
        read_model_batch_args,
    };

    fn raw_request() -> KestrelModelRequest {
        let mut request = empty_model_request();
        request.struct_size = KESTREL_MODEL_REQUEST_SIZE;
        request.max_new_tokens = 2;
        request
    }

    #[test]
    fn parse_request_requires_v1_0_full_size_and_validates_min_p() {
        let mut raw = raw_request();
        raw.min_p = 0.25;
        let parsed = parse_request(&raw, 0, None).expect("min_p request");
        assert_eq!(parsed.sampling.min_p, 0.25);

        for invalid in [-0.1f32, 1.1, f32::NAN, f32::INFINITY] {
            raw.min_p = invalid;
            assert_eq!(
                parse_request(&raw, 0, None).expect_err("invalid min_p"),
                KESTREL_ERR_INVALID_ARG
            );
        }
        let mut short = raw_request();
        short.struct_size = KESTREL_MODEL_REQUEST_SIZE - 1;
        assert_eq!(
            parse_request(&short, 0, None).expect_err("short request"),
            KESTREL_ERR_INVALID_ARG
        );
    }

    #[test]
    fn parse_request_carries_session_and_thinking_budget() {
        let budget = ThinkingBudget {
            max_tokens: 8,
            close_token: 3,
        };
        let parsed = parse_request(&raw_request(), 42, Some(budget)).expect("valid request");
        assert_eq!(parsed.session_id, 42);
        assert_eq!(parsed.thinking_budget, Some(budget));
        assert_eq!(parsed.max_new_tokens, 2);

        let plain = parse_request(&raw_request(), 0, None).expect("valid request");
        assert_eq!(plain.session_id, 0);
        assert_eq!(plain.thinking_budget, None);
    }

    #[test]
    fn read_batch_args_requires_full_v1_0_struct_and_preserves_pointers() {
        let session_ids = [7u64];
        let budget_max = [4u32];
        let close_tokens = [9u32];
        let mut args = empty_model_batch_args();
        args.struct_size = KESTREL_MODEL_BATCH_ARGS_SIZE;
        args.num_requests = 1;
        args.session_ids = session_ids.as_ptr();
        args.thinking_budget_max = budget_max.as_ptr();
        args.thinking_close_tokens = close_tokens.as_ptr();
        let copied =
            read_model_batch_args(&args as *const KestrelModelBatchArgs).expect("full batch args");
        assert_eq!(copied.struct_size, KESTREL_MODEL_BATCH_ARGS_SIZE);
        assert_eq!(copied.num_requests, 1);
        assert_eq!(copied.session_ids, session_ids.as_ptr());
        assert_eq!(copied.thinking_budget_max, budget_max.as_ptr());
        assert_eq!(copied.thinking_close_tokens, close_tokens.as_ptr());
    }

    #[test]
    fn read_batch_args_rejects_null_and_small_struct() {
        let error = read_model_batch_args(core::ptr::null()).expect_err("null args");
        assert_eq!(error, KESTREL_ERR_INVALID_ARG);

        let mut args = empty_model_batch_args();
        for short in [48u32, KESTREL_MODEL_BATCH_ARGS_SIZE - 1] {
            args.struct_size = short;
            let error = read_model_batch_args(&args as *const KestrelModelBatchArgs)
                .expect_err("small struct_size");
            assert_eq!(error, KESTREL_ERR_INVALID_ARG);
        }
    }

    #[test]
    fn read_create_args_requires_full_v1_0_struct_and_reads_options() {
        let options = b"{\"prefixStateSlots\":2}";
        let mut args = empty_model_create_args();
        args.max_context = 128;
        args.options_json = KestrelModelBytes {
            data: options.as_ptr(),
            length: options.len() as u64,
        };

        args.struct_size = KESTREL_MODEL_CREATE_ARGS_SIZE;
        let copied =
            read_create_args(&args as *const KestrelModelCreateArgs).expect("full create args");
        assert_eq!(copied.max_context, 128);
        assert_eq!(copied.options_json.length, options.len() as u64);
        assert_eq!(copied.options_json.data, options.as_ptr());

        for short in [56u32, KESTREL_MODEL_CREATE_ARGS_SIZE - 1] {
            args.struct_size = short;
            assert_eq!(
                read_create_args(&args as *const KestrelModelCreateArgs)
                    .expect_err("short create args"),
                KESTREL_ERR_INVALID_ARG
            );
        }
    }

    #[test]
    fn options_bytes_validates_pointer_and_length() {
        let empty = empty_model_create_args();
        assert!(options_bytes(&empty).expect("empty options").is_empty());

        let mut null_data = empty_model_create_args();
        null_data.options_json = KestrelModelBytes {
            data: core::ptr::null(),
            length: 4,
        };
        assert_eq!(
            options_bytes(&null_data).expect_err("null data with length"),
            KESTREL_ERR_INVALID_ARG
        );

        let bytes = b"{}";
        let mut valid = empty_model_create_args();
        valid.options_json = KestrelModelBytes {
            data: bytes.as_ptr(),
            length: bytes.len() as u64,
        };
        assert_eq!(options_bytes(&valid).expect("valid slice"), bytes);
    }

    #[test]
    fn parse_request_copies_media_items_and_validates_payloads() {
        use kestrel_model_abi::{
            KESTREL_MODEL_REQUEST_SIZE, KestrelModelBytes, KestrelModelMediaItem,
            KestrelModelTokenSpan, empty_model_media_item,
        };
        let pixels = vec![1u8, 2, 3];
        let hash = kestrel_model_protocol::fnv1a_64_rgb_image(1, 1, &pixels);
        let positions = [1u32];
        let empty_positions: [u32; 0] = [];
        let prompt = [5u32, 6];
        let mut media = empty_model_media_item();
        media.media_index = 0;
        media.kind = 0;
        media.width = 1;
        media.height = 1;
        media.frame_count = 1;
        media.grid_t = 0;
        media.grid_h = 1;
        media.grid_w = 1;
        media.token_offset = 0;
        media.token_count = 2;
        media.visual_token_count = 1;
        media.content_hash = hash;
        media.pixels = KestrelModelBytes {
            data: pixels.as_ptr(),
            length: pixels.len() as u64,
        };
        media.visual_token_positions = KestrelModelTokenSpan {
            data: positions.as_ptr(),
            length: 1,
        };
        let mut raw = raw_request();
        raw.struct_size = KESTREL_MODEL_REQUEST_SIZE;
        raw.prompt = prompt.as_ptr();
        raw.prompt_len = prompt.len() as u32;
        raw.media = &media;
        raw.media_count = 1;
        let parsed = parse_request(&raw, 0, None).expect("valid media request");
        assert_eq!(parsed.media.len(), 1);
        assert_eq!(parsed.media[0].pixels, pixels);
        assert_eq!(parsed.media[0].visual_token_positions, positions);
        assert_eq!(parsed.media[0].token_offset, 0);
        assert_eq!(parsed.media[0].token_count, 2);
        assert_eq!(parsed.media[0].content_hash, hash);

        let bad_hash = KestrelModelMediaItem {
            content_hash: hash.wrapping_add(1),
            ..media
        };
        raw.media = &bad_hash;
        assert_eq!(
            parse_request(&raw, 0, None).expect_err("bad hash"),
            KESTREL_ERR_INVALID_ARG
        );
        let bad_span = KestrelModelMediaItem {
            token_offset: 1,
            ..media
        };
        raw.media = &bad_span;
        assert_eq!(
            parse_request(&raw, 0, None).expect_err("span overflow"),
            KESTREL_ERR_INVALID_ARG
        );
        let bad_positions = KestrelModelMediaItem {
            visual_token_positions: KestrelModelTokenSpan {
                data: empty_positions.as_ptr(),
                length: 0,
            },
            ..media
        };
        raw.media = &bad_positions;
        assert_eq!(
            parse_request(&raw, 0, None).expect_err("position count mismatch"),
            KESTREL_ERR_INVALID_ARG
        );
        raw.media = &media;
        raw.struct_size = KESTREL_MODEL_REQUEST_SIZE - 1;
        assert_eq!(
            parse_request(&raw, 0, None).expect_err("short request rejected"),
            KESTREL_ERR_INVALID_ARG
        );
        raw.struct_size = KESTREL_MODEL_REQUEST_SIZE;
        assert_eq!(
            parse_request(&raw, 0, None)
                .expect("full request")
                .media
                .len(),
            1
        );
    }
}
