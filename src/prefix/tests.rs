// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

use std::ffi::OsString;

use kestrel_models::ModelError;

use super::{
    LayerSnapshot, PREFIX_CACHE_MB_ENV, PrefixCache, PrefixSnapshot,
    prefix_cache_bytes_from_env_entries, resolve_prefix_cache_bytes_with,
};

fn snapshot(tokens: &[u32], payload: usize) -> PrefixSnapshot {
    let layers = if payload == 0 {
        Vec::new()
    } else {
        vec![LayerSnapshot::Full {
            k_blocks: vec![7u8; payload],
            v_blocks: Vec::new(),
        }]
    };
    let bytes = tokens.len() as u64 * 4 + payload as u64;
    PrefixSnapshot {
        tokens: tokens.to_vec(),
        layers,
        logits: Vec::new(),
        bytes,
    }
}

#[test]
fn lookup_requires_exact_token_prefix() {
    let mut cache = PrefixCache::new(1024);
    assert!(cache.insert(1, snapshot(&[1, 2, 3], 10)));
    assert_eq!(cache.lookup(1, &[1, 2, 3, 4]), Some(3));
    let stats = cache.stats();
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.misses, 0);
    assert_eq!(stats.saved_tokens, 3);
    assert_eq!(stats.restored_tokens, 3);
    assert_eq!(stats.cached_sessions, 1);
    assert_eq!(stats.cached_bytes, 22);
    assert_eq!(stats.capacity_bytes, 1024);

    assert_eq!(cache.lookup(1, &[1, 2]), None);
    assert_eq!(cache.lookup(1, &[9, 2, 3]), None);
    assert_eq!(cache.lookup(2, &[1, 2, 3]), None);
    let stats = cache.stats();
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.misses, 3);
    assert_eq!(stats.saved_tokens, 3);
}

#[test]
fn lru_eviction_replacement_and_oversized_skip() {
    let mut cache = PrefixCache::new(100);
    assert!(cache.insert(1, snapshot(&[1], 40)));
    assert!(cache.insert(2, snapshot(&[2], 40)));
    assert_eq!(cache.stats().cached_bytes, 88);
    assert_eq!(cache.lookup(1, &[1]), Some(1));
    assert!(cache.insert(3, snapshot(&[3], 40)));
    let stats = cache.stats();
    assert_eq!(stats.evictions, 1);
    assert_eq!(stats.cached_sessions, 2);
    assert_eq!(stats.cached_bytes, 88);
    assert!(cache.snapshot(2).is_none());
    assert!(cache.snapshot(1).is_some());
    assert!(cache.snapshot(3).is_some());

    assert!(cache.insert(1, snapshot(&[1, 9], 10)));
    let stats = cache.stats();
    assert_eq!(stats.evictions, 1);
    assert_eq!(stats.snapshots, 4);
    assert_eq!(stats.cached_sessions, 2);
    assert_eq!(stats.cached_bytes, 88 - 44 + 18);

    assert!(!cache.insert(4, snapshot(&[4], 200)));
    let stats = cache.stats();
    assert_eq!(stats.skipped_snapshots, 1);
    assert_eq!(stats.cached_sessions, 2);
    assert!(cache.snapshot(4).is_none());
    assert!(!cache.insert(0, snapshot(&[5], 10)));
    assert!(cache.snapshot(0).is_none());
    assert_eq!(cache.stats().skipped_snapshots, 2);
}

#[test]
fn env_fallback_parses_mib_and_explicit_zero_disables_it() {
    assert_eq!(
        prefix_cache_bytes_from_env_entries(None).expect("unset env"),
        None
    );
    assert_eq!(
        prefix_cache_bytes_from_env_entries(Some((PREFIX_CACHE_MB_ENV, OsString::from(" 8 "))))
            .expect("8 MiB"),
        Some(8 * 1024 * 1024)
    );
    assert_eq!(
        prefix_cache_bytes_from_env_entries(Some((PREFIX_CACHE_MB_ENV, OsString::from("0"))))
            .expect("0 MiB"),
        Some(0)
    );
    for bad in ["-1", "1.5", "abc", "", "18446744073709551615"] {
        let error =
            prefix_cache_bytes_from_env_entries(Some((PREFIX_CACHE_MB_ENV, OsString::from(bad))))
                .expect_err("invalid env must fail closed");
        assert!(matches!(error, ModelError::Config(_)), "{bad}: {error}");
    }
    // Explicit 0 disables the env fallback (even if the env is malformed).
    assert_eq!(
        resolve_prefix_cache_bytes_with(
            Some(0),
            Some((PREFIX_CACHE_MB_ENV, OsString::from("not-a-number")))
        )
        .expect("explicit zero"),
        0
    );
    // Explicit value overrides the env fallback.
    assert_eq!(
        resolve_prefix_cache_bytes_with(
            Some(4096),
            Some((PREFIX_CACHE_MB_ENV, OsString::from("8")))
        )
        .expect("explicit bytes"),
        4096
    );
    // Absent explicit option falls back to the env, and unset env means off.
    assert_eq!(
        resolve_prefix_cache_bytes_with(None, Some((PREFIX_CACHE_MB_ENV, OsString::from("2"))))
            .expect("env fallback"),
        2 * 1024 * 1024
    );
    assert_eq!(
        resolve_prefix_cache_bytes_with(None, None).expect("no option no env"),
        0
    );
    assert!(
        resolve_prefix_cache_bytes_with(None, Some((PREFIX_CACHE_MB_ENV, OsString::from("-1"))))
            .is_err()
    );
}
