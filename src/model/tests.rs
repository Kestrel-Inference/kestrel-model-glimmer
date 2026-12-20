// SPDX-License-Identifier: Apache-2.0

use super::resolve_kv_extension;
use crate::kv_quant::GlimmerKvQuant;
use kestrel_backend::BackendError;
use kestrel_backend_abi::KESTREL_ERR_UNSUPPORTED;

#[test]
fn quantized_kv_fails_closed_when_extension_is_missing() {
    for quant in [
        GlimmerKvQuant::Int8,
        GlimmerKvQuant::Fp8,
        GlimmerKvQuant::W4,
    ] {
        let error = resolve_kv_extension(
            quant,
            Err(BackendError::status(
                "query_extension",
                KESTREL_ERR_UNSUPPORTED,
            )),
        )
        .expect_err("quantized KV must require glimmer.ops");
        assert!(matches!(error, kestrel_models::ModelError::Unsupported(_)));
        let message = error.to_string();
        assert!(message.contains("glimmer.ops"), "{message}");
        assert!(message.contains(quant.name()), "{message}");
    }
    let dense = resolve_kv_extension(
        GlimmerKvQuant::None,
        Err(BackendError::status(
            "query_extension",
            KESTREL_ERR_UNSUPPORTED,
        )),
    )
    .expect("dense KV allows host softcap fallback");
    assert!(dense.is_none());
}
