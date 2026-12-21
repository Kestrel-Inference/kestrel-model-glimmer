// SPDX-License-Identifier: Apache-2.0

//! Placement inputs are resolved once, before preparing any weights.
use super::MlpPolicy;
use std::path::Path;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum EmbeddingPlacement {
    #[default]
    Auto,
    Host,
    Device,
}
impl EmbeddingPlacement {
    pub(crate) fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "host" => Ok(Self::Host),
            "device" => Ok(Self::Device),
            _ => Err("embeddingPlacement must be auto, host or device".into()),
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Startup {
    pub(crate) embedding: EmbeddingPlacement,
    pub(crate) text_only: bool,
    pub(crate) auto_chunk: bool,
    pub(crate) auto_ram: bool,
    pub(crate) auto_reserve: bool,
}
pub(super) struct StorageReport {
    pub(super) elastic_kv: bool,
    pub(super) text_only: bool,
    pub(super) free: u64,
    pub(super) total: u64,
    pub(super) reserve: u64,
    pub(super) cache: u64,
    pub(super) embedding: EmbeddingPlacement,
    pub(super) auto_draft: bool,
    pub(super) text_bytes: u64,
}

impl Startup {
    pub(super) fn text_chunk(self, current: usize, text_bytes: u64, free: u64) -> usize {
        // On a spilling text path, reserve a smaller workspace before evicting
        // whole MLPs. Explicit prefill widths must not be silently changed.
        if self.auto_chunk && free > 0 && text_bytes > free {
            current.min(64)
        } else {
            current
        }
    }
    pub(super) fn resolve(
        self,
        free: u64,
        config: &mut super::GlimmerEngineConfig,
        mlp: &mut MlpPolicy,
        prefix: u64,
    ) {
        if self.auto_reserve && free > 0 {
            config.post_load_vram_reserve_bytes = (free / 256).clamp(64 << 20, 512 << 20);
        }
        if self.auto_ram {
            mlp.host_bytes = cache_budget(available_ram(), prefix);
        }
    }
}

fn cache_budget(available: Option<u64>, prefix: u64) -> u64 {
    // Leave room for the OS, mapped checkpoints and concurrent loaders.
    (available.unwrap_or(0) / 3).saturating_sub(prefix)
}

fn available_ram() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib = info
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?;
    let mut free = kib.checked_mul(1024)?;
    let groups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let relative = groups.lines().find_map(|line| line.strip_prefix("0::/"))?;
    if relative.split('/').any(|part| part == "..") {
        return None;
    }
    let root = Path::new("/sys/fs/cgroup");
    let path = root.join(relative);
    // A parent slice may be the limiting cgroup even for an unlimited leaf.
    for dir in path.ancestors().take_while(|p| p.starts_with(root)) {
        let raw = match std::fs::read_to_string(dir.join("memory.max")) {
            Ok(raw) => raw,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return None,
        };
        if raw.trim() == "max" {
            continue;
        }
        let max = raw.trim().parse::<u64>().ok()?;
        let current = std::fs::read_to_string(dir.join("memory.current"))
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()?;
        free = free.min(max.saturating_sub(current));
    }
    Some(free)
}

#[cfg(test)]
mod tests {
    #[test]
    fn choose_chunk_only_when_automatic_and_text_spills() {
        let adaptive = super::Startup {
            auto_chunk: true,
            ..Default::default()
        };
        assert_eq!(adaptive.text_chunk(512, 900, 800), 64);
        assert_eq!(adaptive.text_chunk(32, 900, 800), 32);
        assert_eq!(adaptive.text_chunk(512, 800, 900), 512);
        assert_eq!(adaptive.text_chunk(512, 900, 0), 512);
        assert_eq!(super::Startup::default().text_chunk(512, 900, 800), 512);
    }

    #[test]
    fn unknown_or_exhausted_host_memory_never_grants_cache() {
        assert_eq!(super::cache_budget(None, 0), 0);
        assert_eq!(super::cache_budget(Some(90), 40), 0);
        assert_eq!(super::cache_budget(Some(90), 10), 20);
    }
}
