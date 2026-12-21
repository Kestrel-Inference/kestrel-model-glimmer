// SPDX-License-Identifier: Apache-2.0

//! Model Package ABI v1.0 adapter for Muse-Glimmer-1.5 models.
//!
//! This cdylib wraps the Glimmer text/vision engine, model and protocol behind
//! the versioned model package C ABI with the official `muse_glimmer` identity.
//! The static plugin capability mask keeps the text package flags; vision
//! media support is advertised dynamically in `protocol_model_info`
//! capabilities when the loaded checkpoint contains vision tower weights.

mod engine;
mod helpers;
mod media;
mod options;
mod protocol;

use kestrel_model_abi::{
    KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED, KESTREL_MODEL_ABI_MAJOR,
    KESTREL_MODEL_ABI_MINOR, KESTREL_MODEL_CAP_CHAT, KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS,
    KESTREL_MODEL_CAP_REASONING, KESTREL_MODEL_CAP_TOKENIZER, KESTREL_MODEL_CAP_TOOLS,
    KESTREL_MODEL_PLUGIN_INFO_SIZE, KESTREL_OK, KestrelModelApi, KestrelModelPlugin,
    KestrelModelPluginInfo, KestrelStatus,
};

use helpers::copy_fixed;

const PLUGIN_NAME: &[u8] = b"kestrel-model-glimmer";
const PACKAGE_VERSION: &[u8] = b"1.0.0";
const MODEL_FAMILY: &[u8] = b"muse_glimmer";
const MODEL_ARCHITECTURE: &[u8] = b"MuseGlimmerForConditionalGeneration";

const CAPABILITY_MASK: u64 = KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS
    | KESTREL_MODEL_CAP_TOKENIZER
    | KESTREL_MODEL_CAP_CHAT
    | KESTREL_MODEL_CAP_TOOLS
    | KESTREL_MODEL_CAP_REASONING;

#[repr(C)]
struct GlimmerPluginHandle {
    _private: u8,
}

static MODEL_API: KestrelModelApi = KestrelModelApi {
    struct_size: kestrel_model_abi::KESTREL_MODEL_API_SIZE,
    abi_major: KESTREL_MODEL_ABI_MAJOR,
    abi_minor: KESTREL_MODEL_ABI_MINOR,
    flags: 0,
    plugin_release: Some(plugin_release),
    engine_create: Some(engine::engine_create),
    engine_destroy: Some(engine::engine_destroy),
    engine_generate: Some(engine::engine_generate),
    engine_stats: Some(engine::engine_stats),
    protocol_create: Some(protocol::protocol_create),
    protocol_destroy: Some(protocol::protocol_destroy),
    protocol_model_info: Some(protocol::protocol_model_info),
    protocol_tokenize: Some(protocol::protocol_tokenize),
    protocol_detokenize: Some(protocol::protocol_detokenize),
    protocol_chat_render: Some(protocol::protocol_chat_render),
    protocol_output_parser_create: Some(protocol::protocol_output_parser_create),
    output_parser_destroy: Some(protocol::output_parser_destroy),
    output_parser_push: Some(protocol::output_parser_push),
};

/// # Safety
///
/// `out` must be null or point to a writable `KestrelModelPluginInfo` whose
/// first field (`struct_size`) is readable and whose size is at least
/// `KESTREL_MODEL_PLUGIN_INFO_SIZE` when non-zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_model_plugin_query_v1(
    want_major: u32,
    want_minor: u32,
    out: *mut KestrelModelPluginInfo,
) -> KestrelStatus {
    if want_major != KESTREL_MODEL_ABI_MAJOR || want_minor != KESTREL_MODEL_ABI_MINOR {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: `out` is non-null. Read only struct_size before writing within it.
    let caller_size = unsafe { (*out).struct_size };
    if (caller_size as usize) < KESTREL_MODEL_PLUGIN_INFO_SIZE as usize {
        return KESTREL_ERR_INVALID_ARG;
    }
    let mut info = KestrelModelPluginInfo {
        struct_size: kestrel_model_abi::KESTREL_MODEL_PLUGIN_INFO_SIZE,
        abi_major: KESTREL_MODEL_ABI_MAJOR,
        abi_minor: KESTREL_MODEL_ABI_MINOR,
        reserved0: 0,
        name: [0; 64],
        package_version: [0; 32],
        model_family: [0; 64],
        architecture: [0; 64],
        capability_mask: CAPABILITY_MASK,
        reserved1: 0,
    };
    copy_fixed(&mut info.name, PLUGIN_NAME);
    copy_fixed(&mut info.package_version, PACKAGE_VERSION);
    copy_fixed(&mut info.model_family, MODEL_FAMILY);
    copy_fixed(&mut info.architecture, MODEL_ARCHITECTURE);
    // SAFETY: caller validated struct_size >= KESTREL_MODEL_PLUGIN_INFO_SIZE;
    // copy the full current struct.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&info as *const KestrelModelPluginInfo).cast::<u8>(),
            out.cast::<u8>(),
            std::mem::size_of::<KestrelModelPluginInfo>(),
        )
    };
    KESTREL_OK
}

/// # Safety
///
/// `plugin_out` and `api_out` must be valid writable out-pointers. On success
/// the caller owns the returned plugin handle and must release it through
/// `KestrelModelApi::plugin_release`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_model_plugin_open_v1(
    abi_major: u32,
    abi_minor: u32,
    plugin_out: *mut *mut KestrelModelPlugin,
    api_out: *mut *const KestrelModelApi,
) -> KestrelStatus {
    if abi_major != KESTREL_MODEL_ABI_MAJOR || abi_minor != KESTREL_MODEL_ABI_MINOR {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if plugin_out.is_null() || api_out.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    let handle = Box::new(GlimmerPluginHandle { _private: 0 });
    let raw = Box::into_raw(handle).cast::<KestrelModelPlugin>();
    // SAFETY: both out pointers are non-null and valid.
    unsafe {
        *plugin_out = raw;
        *api_out = &MODEL_API;
    }
    KESTREL_OK
}

unsafe extern "C" fn plugin_release(plugin: *mut KestrelModelPlugin) -> KestrelStatus {
    if plugin.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: pointer was produced by Box::into_raw in open and is released once.
    unsafe {
        drop(Box::from_raw(plugin.cast::<GlimmerPluginHandle>()));
    }
    KESTREL_OK
}

#[cfg(test)]
mod tests {
    use std::mem::size_of;
    use std::ptr::null_mut;

    use kestrel_backend::ModelManifest;
    use kestrel_model_abi::{
        KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED, KESTREL_MODEL_ABI_MAJOR,
        KESTREL_MODEL_ABI_MINOR, KESTREL_MODEL_API_SIZE, KESTREL_MODEL_CAP_CHAT,
        KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS, KESTREL_MODEL_CAP_REASONING,
        KESTREL_MODEL_CAP_TOKENIZER, KESTREL_MODEL_CAP_TOOLS, KESTREL_OK, KestrelModelApi,
        empty_model_plugin_info,
    };
    use serde_json::Value;

    use super::{
        CAPABILITY_MASK, MODEL_API, MODEL_ARCHITECTURE, MODEL_FAMILY, PACKAGE_VERSION, PLUGIN_NAME,
        kestrel_model_plugin_open_v1, kestrel_model_plugin_query_v1, plugin_release,
    };

    const MANIFEST_JSON: &str = include_str!("../../model.json");

    fn fixed_bytes(buffer: &[u8]) -> &[u8] {
        let len = buffer
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(buffer.len());
        &buffer[..len]
    }

    #[test]
    fn query_reports_v1_0_glimmer_identity_and_capabilities() {
        let mut info = empty_model_plugin_info();
        let status = unsafe {
            kestrel_model_plugin_query_v1(
                KESTREL_MODEL_ABI_MAJOR,
                KESTREL_MODEL_ABI_MINOR,
                &mut info,
            )
        };
        assert_eq!(status, KESTREL_OK);
        assert_eq!(info.abi_major, KESTREL_MODEL_ABI_MAJOR);
        assert_eq!(info.abi_minor, KESTREL_MODEL_ABI_MINOR);
        assert_eq!(fixed_bytes(&info.name), PLUGIN_NAME);
        assert_eq!(fixed_bytes(&info.package_version), PACKAGE_VERSION);
        assert_eq!(fixed_bytes(&info.model_family), MODEL_FAMILY);
        assert_eq!(fixed_bytes(&info.architecture), MODEL_ARCHITECTURE);
        assert_eq!(
            info.capability_mask,
            KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS
                | KESTREL_MODEL_CAP_TOKENIZER
                | KESTREL_MODEL_CAP_CHAT
                | KESTREL_MODEL_CAP_TOOLS
                | KESTREL_MODEL_CAP_REASONING
        );
        assert_eq!(
            info.capability_mask & kestrel_model_abi::KESTREL_MODEL_CAP_DRAFTER_DFLASH2,
            0
        );
        assert_eq!(info.capability_mask, CAPABILITY_MASK);
        assert_eq!(
            info.struct_size,
            size_of::<kestrel_model_abi::KestrelModelPluginInfo>() as u32
        );
    }

    #[test]
    fn query_and_open_validate_abi_version_and_arguments() {
        let mut info = empty_model_plugin_info();
        assert_eq!(
            unsafe { kestrel_model_plugin_query_v1(2, KESTREL_MODEL_ABI_MINOR, &mut info) },
            KESTREL_ERR_UNSUPPORTED
        );
        assert_eq!(
            unsafe {
                kestrel_model_plugin_query_v1(
                    KESTREL_MODEL_ABI_MAJOR,
                    KESTREL_MODEL_ABI_MINOR + 1,
                    &mut info,
                )
            },
            KESTREL_ERR_UNSUPPORTED
        );
        assert_eq!(
            unsafe {
                kestrel_model_plugin_query_v1(
                    KESTREL_MODEL_ABI_MAJOR,
                    KESTREL_MODEL_ABI_MINOR,
                    null_mut(),
                )
            },
            KESTREL_ERR_INVALID_ARG
        );
        info.struct_size = 32;
        assert_eq!(
            unsafe {
                kestrel_model_plugin_query_v1(
                    KESTREL_MODEL_ABI_MAJOR,
                    KESTREL_MODEL_ABI_MINOR,
                    &mut info,
                )
            },
            KESTREL_ERR_INVALID_ARG
        );

        let mut plugin: *mut _ = null_mut();
        let mut api: *const KestrelModelApi = null_mut();
        assert_eq!(
            unsafe {
                kestrel_model_plugin_open_v1(1, KESTREL_MODEL_ABI_MINOR, null_mut(), &mut api)
            },
            KESTREL_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe {
                kestrel_model_plugin_open_v1(1, KESTREL_MODEL_ABI_MINOR, &mut plugin, null_mut())
            },
            KESTREL_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe { kestrel_model_plugin_open_v1(2, 0, &mut plugin, &mut api) },
            KESTREL_ERR_UNSUPPORTED
        );
        assert_eq!(
            unsafe {
                kestrel_model_plugin_open_v1(1, KESTREL_MODEL_ABI_MINOR + 1, &mut plugin, &mut api)
            },
            KESTREL_ERR_UNSUPPORTED
        );
        assert_eq!(
            unsafe { plugin_release(null_mut()) },
            KESTREL_ERR_INVALID_ARG
        );
    }

    #[test]
    fn open_returns_complete_v1_0_vtable_with_all_protocol_entries() {
        assert_eq!(
            size_of::<KestrelModelApi>(),
            KESTREL_MODEL_API_SIZE as usize
        );
        assert_eq!(size_of::<KestrelModelApi>(), 128);
        assert_eq!(MODEL_API.struct_size, KESTREL_MODEL_API_SIZE);
        assert_eq!(MODEL_API.abi_major, KESTREL_MODEL_ABI_MAJOR);
        assert_eq!(MODEL_API.abi_minor, KESTREL_MODEL_ABI_MINOR);
        let mut plugin: *mut _ = null_mut();
        let mut api: *const KestrelModelApi = null_mut();
        let status = unsafe {
            kestrel_model_plugin_open_v1(
                KESTREL_MODEL_ABI_MAJOR,
                KESTREL_MODEL_ABI_MINOR,
                &mut plugin,
                &mut api,
            )
        };
        assert_eq!(status, KESTREL_OK);
        assert!(!plugin.is_null());
        assert!(!api.is_null());
        let table = unsafe { &*api };
        assert_eq!(table.struct_size, KESTREL_MODEL_API_SIZE);
        assert_eq!(table.abi_minor, KESTREL_MODEL_ABI_MINOR);
        assert!(table.plugin_release.is_some());
        assert!(table.engine_create.is_some());
        assert!(table.engine_destroy.is_some());
        assert!(table.engine_generate.is_some());
        assert!(table.engine_stats.is_some());
        assert!(table.protocol_create.is_some());
        assert!(table.protocol_destroy.is_some());
        assert!(table.protocol_model_info.is_some());
        assert!(table.protocol_tokenize.is_some());
        assert!(table.protocol_detokenize.is_some());
        assert!(table.protocol_chat_render.is_some());
        assert!(table.protocol_output_parser_create.is_some());
        assert!(table.output_parser_destroy.is_some());
        assert!(table.output_parser_push.is_some());
        assert_eq!(unsafe { plugin_release(plugin) }, KESTREL_OK);
    }

    #[test]
    fn manifest_matches_plugin_identity_and_capabilities() {
        let manifest =
            ModelManifest::from_json_bytes(MANIFEST_JSON.as_bytes()).expect("valid model manifest");
        assert_eq!(manifest.name, std::str::from_utf8(PLUGIN_NAME).unwrap());
        assert_eq!(
            manifest.package_version,
            std::str::from_utf8(PACKAGE_VERSION).unwrap()
        );
        assert_eq!(manifest.abi_major, KESTREL_MODEL_ABI_MAJOR);
        assert_eq!(manifest.abi_minor, KESTREL_MODEL_ABI_MINOR);
        assert_eq!(
            manifest.model_family,
            std::str::from_utf8(MODEL_FAMILY).unwrap()
        );
        assert_eq!(
            manifest.architecture,
            std::str::from_utf8(MODEL_ARCHITECTURE).unwrap()
        );
        assert_eq!(
            manifest.capabilities,
            vec![
                "quantized_weights",
                "tokenizer",
                "chat",
                "tools",
                "reasoning",
            ]
        );
        assert!(manifest.runtime_dependencies.is_empty());
        assert_eq!(
            manifest.library.windows_x64.as_deref(),
            Some("kestrel_model_glimmer.dll")
        );
        assert_eq!(
            manifest.library.linux_x64.as_deref(),
            Some("libkestrel_model_glimmer.so")
        );
        assert_eq!(
            manifest.library.linux_arm64.as_deref(),
            Some("libkestrel_model_glimmer.so")
        );
        assert_eq!(
            manifest.library.macos_arm64.as_deref(),
            Some("libkestrel_model_glimmer.dylib")
        );
        let value: Value = serde_json::from_str(MANIFEST_JSON).expect("manifest JSON");
        assert_eq!(value["abiMajor"], 1);
        assert_eq!(value["abiMinor"], 0);
    }
}
