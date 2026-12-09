//! Byte-bounded LRU cache of materialized expert weights.
//!
//! The cache serves the paths that cannot borrow weight slices in place:
//! device-offloaded experts (transferred on first use) and strided storage.
//! Entries are `Arc`-leased: an entry is only evictable when no request is
//! still holding a lease, which keeps in-flight gathers safe while the total
//! retained bytes stay within a cgroup-aware budget.
//!
//! The budget bounds **retained** memory only. Leases handed out but not
//! retained (fully-leased cache, or entries too big to fit) and the loads
//! concurrently in flight live outside it: with N workers each leasing one
//! expert, transient memory can exceed the budget several times over. A
//! process that must cap total expert memory needs a separate admission
//! policy on top of this cache.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::moe_cpu::stats::global_moe_cpu_stats;

const MIB: usize = 1024 * 1024;

/// Default lower bound of the expert cache budget.
pub const DEFAULT_CACHE_FLOOR_MIB: usize = 256;
/// Default upper bound of the expert cache budget.
pub const DEFAULT_CACHE_CEIL_MIB: usize = 8192;

/// Identifies one expert inside one routed layer.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    /// Layer identity from [`crate::moe_cpu::next_layer_id`].
    pub layer: u64,
    /// Expert index inside the layer's stacked experts.
    pub expert: u32,
}

struct CacheEntry {
    blocks: Arc<[u8]>,
    scales: Arc<[u8]>,
    bytes: usize,
    last_used: u64,
}

type SharedLoadResult = std::result::Result<LeasedExpert, Arc<str>>;

/// Shares one cold materialization among concurrent requests for the same expert.
/// The gate keeps the result available to waiters even when the cache cannot
/// retain the expert because it exceeds the budget or all entries are leased.
#[derive(Default)]
struct InFlightLoad {
    result: Mutex<Option<SharedLoadResult>>,
    ready: Condvar,
    // Test-only visibility makes the panic/wakeup regression deterministic.
    #[cfg(test)]
    waiters: std::sync::atomic::AtomicUsize,
}

impl InFlightLoad {
    fn wait(&self) -> candle_core::Result<LeasedExpert> {
        #[cfg(test)]
        self.waiters.fetch_add(1, Ordering::Relaxed);

        let waited = {
            let mut result = self
                .result
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while result.is_none() {
                result = self
                    .ready
                    .wait(result)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            match result.as_ref().expect("load result was checked") {
                Ok((blocks, scales)) => Ok((blocks.clone(), scales.clone())),
                Err(message) => Err(candle_core::Error::msg(message.to_string())),
            }
        };

        #[cfg(test)]
        self.waiters.fetch_sub(1, Ordering::Relaxed);
        waited
    }

    fn complete(&self, result: SharedLoadResult) {
        let mut slot = self
            .result
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *slot = Some(result);
        self.ready.notify_all();
    }
}

#[derive(Default)]
struct CacheInner {
    entries: HashMap<ExpertKey, CacheEntry>,
    used_bytes: usize,
    in_flight: HashMap<ExpertKey, Arc<InFlightLoad>>,
}

/// LRU cache retaining materialized expert tensors within a byte budget.
pub struct ExpertRamCache {
    inner: Mutex<CacheInner>,
    budget_bytes: usize,
    tick: AtomicU64,
}

/// Materialized `(blocks, scales)` byte pair leased from the cache.
pub type LeasedExpert = (std::sync::Arc<[u8]>, std::sync::Arc<[u8]>);

impl ExpertRamCache {
    /// New cache that retains at most `budget_bytes` of expert weights.
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(CacheInner::default()),
            budget_bytes,
            tick: AtomicU64::new(1),
        }
    }

    /// Configured byte budget.
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    /// Bytes currently retained.
    pub fn used_bytes(&self) -> usize {
        self.inner.lock().map(|guard| guard.used_bytes).unwrap_or(0)
    }

    /// Number of retained experts.
    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .map(|guard| guard.entries.len())
            .unwrap_or(0)
    }

    /// Whether no expert is retained.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drop every retained expert.
    pub fn clear(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.entries.clear();
            guard.used_bytes = 0;
        }
    }

    /// Return cached expert bytes, materializing them with `load` on a miss.
    ///
    /// `load` runs outside the cache lock, so device transfers of different
    /// experts overlap. The result is retained only while it fits the budget
    /// after evicting unreferenced least-recently-used entries; a result that
    /// cannot fit is still returned, just not retained. Note that the budget
    /// bounds retained entries only — leased-but-unretained bytes and
    /// concurrent in-flight loads are not counted against it (see the module
    /// docs).
    pub fn lease<F>(&self, key: ExpertKey, load: F) -> candle_core::Result<LeasedExpert>
    where
        F: FnOnce() -> candle_core::Result<LeasedExpert>,
    {
        let stats = global_moe_cpu_stats();
        let mut load = Some(load);

        // Same-key misses share one cold load. Different keys still load
        // concurrently because the materializer runs outside the cache lock.
        let (in_flight, is_loader) = {
            let mut guard = self.inner.lock().map_err(|_| {
                candle_core::Error::msg("MoE expert cache lock poisoned during lookup")
            })?;
            let tick = self.tick.fetch_add(1, Ordering::Relaxed);
            if let Some(entry) = guard.entries.get_mut(&key) {
                entry.last_used = tick;
                let blocks = entry.blocks.clone();
                let scales = entry.scales.clone();
                drop(guard);
                stats.record_cache_hit();
                return Ok((blocks, scales));
            }
            stats.record_cache_miss();

            if let Some(in_flight) = guard.in_flight.get(&key) {
                (Arc::clone(in_flight), false)
            } else {
                let in_flight = Arc::new(InFlightLoad::default());
                guard.in_flight.insert(key.clone(), Arc::clone(&in_flight));
                (in_flight, true)
            }
        };

        if !is_loader {
            return in_flight.wait();
        }

        let started = std::time::Instant::now();
        // A panic in the elected materializer must not strand same-key callers
        // on the Condvar. Wake them with an error, remove the in-flight entry,
        // then preserve the loader's original panic semantics.
        let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            load.take().expect("the elected loader owns the closure")()
        }));
        let loaded = match loaded {
            Ok(loaded) => loaded,
            Err(payload) => {
                in_flight.complete(Err(Arc::<str>::from("MoE expert materialization panicked")));
                self.finish_in_flight(&key, &in_flight);
                std::panic::resume_unwind(payload);
            }
        };
        match loaded {
            Err(error) => {
                in_flight.complete(Err(Arc::<str>::from(error.to_string())));
                self.finish_in_flight(&key, &in_flight);
                Err(error)
            }
            Ok((blocks, scales)) => {
                stats.record_expert_load(started.elapsed().as_nanos() as u64);
                let bytes = blocks.len().saturating_add(scales.len());

                // The byte budget caps retained memory. Single-flight also
                // prevents simultaneous requests for one oversized/unretained
                // expert from each allocating a separate copy.
                let retain_result = (|| -> candle_core::Result<()> {
                    if bytes == 0 || bytes > self.budget_bytes {
                        return Ok(());
                    }

                    let mut guard = self.inner.lock().map_err(|_| {
                        candle_core::Error::msg("MoE expert cache lock poisoned while inserting")
                    })?;
                    while guard.used_bytes.saturating_add(bytes) > self.budget_bytes {
                        let Some(victim) = oldest_unleased_key(&guard.entries) else {
                            // Everything is leased; serve this shared load without
                            // retaining it rather than exceeding the byte budget.
                            return Ok(());
                        };
                        if let Some(old) = guard.entries.remove(&victim) {
                            guard.used_bytes = guard.used_bytes.saturating_sub(old.bytes);
                            stats.record_cache_eviction();
                        }
                    }

                    let tick = self.tick.fetch_add(1, Ordering::Relaxed);
                    guard.entries.insert(
                        key.clone(),
                        CacheEntry {
                            blocks: blocks.clone(),
                            scales: scales.clone(),
                            bytes,
                            last_used: tick,
                        },
                    );
                    guard.used_bytes = guard.used_bytes.saturating_add(bytes);
                    Ok(())
                })();

                // Publish before removing the in-flight marker. A new request
                // sees either the retained entry or this completed shared load.
                in_flight.complete(Ok((blocks.clone(), scales.clone())));
                self.finish_in_flight(&key, &in_flight);
                retain_result?;
                Ok((blocks, scales))
            }
        }
    }

    #[cfg(test)]
    pub(super) fn in_flight_waiter_count(&self, key: &ExpertKey) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .in_flight
            .get(key)
            .map_or(0, |load| load.waiters.load(Ordering::Relaxed))
    }

    fn finish_in_flight(&self, key: &ExpertKey, in_flight: &Arc<InFlightLoad>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard
            .in_flight
            .get(key)
            .is_some_and(|current| Arc::ptr_eq(current, in_flight))
        {
            guard.in_flight.remove(key);
        }
    }
}

/// LRU key whose blocks and scales have no outstanding leases.
fn oldest_unleased_key(entries: &HashMap<ExpertKey, CacheEntry>) -> Option<ExpertKey> {
    entries
        .iter()
        .filter(|(_, entry)| {
            Arc::strong_count(&entry.blocks) == 1 && Arc::strong_count(&entry.scales) == 1
        })
        .min_by_key(|(_, entry)| entry.last_used)
        .map(|(key, _)| key.clone())
}

/// Host memory available to the process in bytes, from `/proc/meminfo`.
#[cfg(target_os = "linux")]
fn host_available_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = meminfo
        .lines()
        .find(|line| line.starts_with("MemAvailable:"))?;
    let kb: u64 = line["MemAvailable:".len()..]
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kb.saturating_mul(1024))
}

/// Fallback for platforms without `/proc/meminfo`.
#[cfg(not(target_os = "linux"))]
fn host_available_bytes() -> Option<u64> {
    None
}

/// Resolve a cgroup-v2 membership path under the mounted hierarchy.
/// A membership of `/` denotes the mount root, not a missing cgroup.
#[cfg(target_os = "linux")]
pub(super) fn cgroup_v2_dir(relative: &str) -> Option<std::path::PathBuf> {
    use std::path::{Component, Path};

    let relative = relative.trim().trim_start_matches('/');
    let relative_path = Path::new(relative);
    if relative_path
        .components()
        .any(|component| matches!(component, Component::ParentDir | Component::RootDir))
    {
        return None;
    }
    Some(Path::new("/sys/fs/cgroup").join(relative_path))
}


/// Compute headroom for a cgroup memory limit. If a finite limit is known but
/// current usage cannot be read or parsed, fail closed with zero headroom.
#[cfg(target_os = "linux")]
fn cgroup_memory_headroom(limit_text: Option<&str>, current_text: Option<&str>) -> Option<u64> {
    let limit = limit_text?
        .trim()
        .parse::<u64>()
        .ok()?;
    let used = current_text
        .and_then(|text| text.trim().parse::<u64>().ok())
        .unwrap_or(limit);
    Some(limit.saturating_sub(used))
}

#[cfg(test)]
mod cgroup_memory_tests {
    use super::cgroup_memory_headroom;

    #[test]
    fn finite_limit_uses_valid_current_usage() {
        assert_eq!(cgroup_memory_headroom(Some("2048"), Some("1536")), Some(512));
    }

    #[test]
    fn unreadable_or_invalid_current_usage_fails_closed() {
        assert_eq!(cgroup_memory_headroom(Some("2048"), None), Some(0));
        assert_eq!(cgroup_memory_headroom(Some("2048"), Some("bad")), Some(0));
    }

    #[test]
    fn usage_above_limit_saturates_to_zero() {
        assert_eq!(cgroup_memory_headroom(Some("2048"), Some("4096")), Some(0));
    }

    #[test]
    fn unlimited_or_invalid_limit_has_no_constraint() {
        assert_eq!(cgroup_memory_headroom(Some("max"), Some("100")), None);
        assert_eq!(cgroup_memory_headroom(Some("bad"), Some("100")), None);
        assert_eq!(cgroup_memory_headroom(None, Some("100")), None);
    }
}

/// cgroup v2 memory headroom for this process, constrained by every
/// finite ancestor limit (a parent may impose a tighter limit than the leaf).
#[cfg(target_os = "linux")]
fn cgroup_v2_headroom_bytes() -> Option<u64> {
    let cgroups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let relative = cgroups
        .lines()
        .find_map(|line| line.strip_prefix("0::"))?
        .trim();
    let base = cgroup_v2_dir(relative)?;
    let root = std::path::Path::new("/sys/fs/cgroup");
    let mut dir = base;
    let mut headroom = None;

    loop {
        let max_text = std::fs::read_to_string(dir.join("memory.max")).ok();
        if let Some(limit) = max_text
            .as_deref()
            .map(str::trim)
            .filter(|value| *value != "max")
            .and_then(|value| value.parse::<u64>().ok())
        {
            let current = std::fs::read_to_string(dir.join("memory.current")).ok();
            let available = cgroup_memory_headroom(Some(limit), current.as_deref())
                .expect("a finite cgroup limit has a headroom result");
            headroom = Some(headroom.map_or(available, |current: u64| current.min(available)));
        }

        if dir == root {
            break;
        }
        if !dir.pop() || !dir.starts_with(root) {
            break;
        }
    }
    headroom
}

#[cfg(not(target_os = "linux"))]
fn cgroup_v2_headroom_bytes() -> Option<u64> {
    None
}

/// Memory the MoE expert cache may use: the host headroom, further limited by
/// a finite cgroup v2 limit when one applies.
pub fn available_ram_bytes() -> Option<u64> {
    let host = host_available_bytes()?;
    Some(host.min(cgroup_v2_headroom_bytes().unwrap_or(u64::MAX)))
}

/// Clamp a quarter of `available` bytes into `[floor_mib, ceil_mib]` MiB.
///
/// The floor itself yields to scarce memory: on a host with only a few
/// hundred MiB free, insisting on `floor_mib` would reserve most of it for
/// the cache and OOM the rest of the engine. The floor is therefore capped
/// at half of `available`, so the cache never claims a majority of the
/// memory it detected.
pub fn clamp_expert_cache_budget(
    available: Option<u64>,
    floor_mib: usize,
    ceil_mib: usize,
) -> usize {
    let floor_bytes = floor_mib * MIB;
    let ceil_bytes = ceil_mib * MIB;
    let budget = match available {
        Some(available) => (available / 4).max(1),
        None => floor_bytes as u64,
    };
    let floor = match available {
        Some(available) => floor_bytes.min(available as usize / 2),
        None => floor_bytes,
    };
    (budget as usize).clamp(floor, ceil_bytes)
}

/// Default expert cache budget for this machine.
pub fn default_expert_cache_budget_bytes() -> usize {
    clamp_expert_cache_budget(
        available_ram_bytes(),
        DEFAULT_CACHE_FLOOR_MIB,
        DEFAULT_CACHE_CEIL_MIB,
    )
}

static GLOBAL_CACHE: OnceLock<ExpertRamCache> = OnceLock::new();

/// The process-wide expert cache, sized by [`default_expert_cache_budget_bytes`].
pub fn global_expert_cache() -> &'static ExpertRamCache {
    GLOBAL_CACHE.get_or_init(|| ExpertRamCache::new(default_expert_cache_budget_bytes()))
}

/// Pre-configure the process-wide expert cache budget.
///
/// Fails when the cache was already used. Call this before the first routed
/// gather (for example at engine startup).
pub fn configure_global_expert_cache(budget_bytes: usize) -> candle_core::Result<()> {
    GLOBAL_CACHE
        .set(ExpertRamCache::new(budget_bytes))
        .map(|_| ())
        .map_err(|_| {
            candle_core::Error::msg(
                "the global MoE expert cache was already initialized; configure it earlier",
            )
        })
}
