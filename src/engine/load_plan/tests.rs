// SPDX-License-Identifier: Apache-2.0

use super::fit_weights;
use kestrel_backend::DeviceCaps;
use kestrel_backend_abi::{KESTREL_DTYPE_F16, dtype_bit};
use kestrel_plan::{DeviceCandidate, PlanModel, PlanRequest};

const GIB: u64 = 1 << 30;

fn device(free: u64) -> DeviceCandidate {
    DeviceCandidate {
        plugin_id: "reference".into(),
        device_index: 0,
        caps: DeviceCaps {
            vendor: String::new(),
            device_name: String::new(),
            arch: String::new(),
            compute_major: 0,
            compute_minor: 0,
            vram_total_bytes: free,
            vram_free_bytes: free,
            memory_bandwidth_bytes_per_sec: 0,
            compute_units: 0,
            max_shared_mem_per_block: 0,
            warp_size: 0,
            concurrency_flags: 0,
            dtype_mask: dtype_bit(KESTREL_DTYPE_F16),
            quant_mask: 0,
            feature_mask: 0,
            max_concurrency_hint: 0,
        },
    }
}

fn request(context: usize) -> PlanRequest {
    PlanRequest {
        model: PlanModel {
            num_layers: 40,
            num_kv_layers: 10,
            num_kv_heads: 2,
            head_dim: 256,
            weight_bytes: 18 * GIB,
        },
        pipeline_stages: 1,
        block_size: 16,
        max_context: context,
        max_sequences: 1,
        preferred_dtype: Some(KESTREL_DTYPE_F16),
        kv_blocks_per_stage: None,
        kv_cache_resident: true,
    }
}

#[test]
fn placement_preserves_context_and_kv_budget() {
    let mut req = request(257);
    req.max_sequences = 2;
    for (available, force, resident) in [
        (24, false, 40),
        // 7.2 GiB usable less 1 GiB fixed, 2 GiB other weights and KV.
        // Ten 0.4 GiB sets fit, including one streamed layer.
        (8, false, 9),
        (24, true, 0),
        (0, false, 40),
    ] {
        let (plan, actual) = fit_weights(
            &[device(available * GIB)],
            req.clone(),
            GIB,
            &[GIB * 2 / 5; 40],
            force,
        )
        .expect("fits");
        assert_eq!(resident, actual);
        assert_eq!(plan.max_context, 257);
        assert_eq!(plan.stages[0].num_kv_blocks, 34);
    }
}
#[test]
fn explicit_kv_request_is_honored_or_rejected() {
    let mut req = request(128);
    req.kv_blocks_per_stage = Some(37);
    let (plan, _) = fit_weights(
        &[device(8 * GIB)],
        req.clone(),
        GIB,
        &[GIB * 2 / 5; 40],
        false,
    )
    .expect("fits");
    assert_eq!(plan.stages[0].num_kv_blocks, 37);
    req.kv_blocks_per_stage = Some(1_000_000);
    assert!(fit_weights(&[device(8 * GIB)], req, GIB, &[GIB * 2 / 5; 40], false).is_err());
}
#[test]
fn insufficient_even_after_streaming_is_an_error() {
    assert!(
        fit_weights(
            &[device(8 * GIB)],
            request(128),
            GIB,
            &[GIB / 10; 40],
            false
        )
        .is_err()
    );
}

#[test]
fn unequal_layers_always_reserve_the_largest_streamed_matrix_set() {
    let mut req = request(128);
    req.model.num_layers = 4;
    req.model.num_kv_layers = 1;
    let sizes = [GIB, GIB * 3, GIB * 8, GIB * 2];
    // Two resident MLPs would cost 4 + 4 + 8 GiB, one costs 4 + 1 + 8.
    let (_, resident) = fit_weights(&[device(16 * GIB)], req, 0, &sizes, false).unwrap();
    assert_eq!(resident, 1);
}

#[test]
fn budgets_drive_storage_without_overriding_pins() {
    use crate::engine::startup::EmbeddingPlacement::{Auto, Device, Host};
    use kestrel_dflash2::DraftDenseQuant::{Native, W4, W8};
    let choose = |free, ram, placement| {
        super::choose_storage(
            free,
            ram,
            placement,
            20,
            &[(Native, 130), (W8, 110), (W4, 90)],
        )
    };
    assert_eq!(choose(130, 20, Auto).unwrap(), (Native, false));
    assert_eq!(choose(110, 20, Auto).unwrap(), (Native, true));
    assert_eq!(choose(110, 0, Auto).unwrap(), (W8, false));
    assert_eq!(choose(89, 20, Auto).unwrap(), (W4, true));
    assert_eq!(choose(90, 20, Device).unwrap(), (W4, false));
    assert!(choose(160, 19, Host).is_err());
    assert_eq!(choose(0, 20, Auto).unwrap(), (Native, false));
    assert_eq!(
        super::choose_storage(50, 0, Device, 0, &[(W8, 100)]).unwrap(),
        (W8, false)
    );
}
