//! Process-wide MoE CPU telemetry.
//!
//! All counters are relaxed atomics so hot paths never contend. Snapshots are
//! taken with [`MoeCpuStats::snapshot`] and rendered by the example benchmark
//! (`examples/moe_cpu_bench.rs`) and the `--moe-stats` style logs.

use std::sync::atomic::{AtomicU64, Ordering};

/// Counters shared by every CPU MoE gather in the process.
pub struct MoeCpuStats {
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    cache_evictions: AtomicU64,
    bytes_borrowed: AtomicU64,
    bytes_copied: AtomicU64,
    load_ns_total: AtomicU64,
    load_ns_max: AtomicU64,
    expert_loads: AtomicU64,
    gather_calls: AtomicU64,
    gather_scalar_rows: AtomicU64,
    gather_simd_rows: AtomicU64,
    grouped_calls: AtomicU64,
    grouped_rows: AtomicU64,
}

impl MoeCpuStats {
    /// A zeroed counter set.
    pub const fn new() -> Self {
        Self {
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            cache_evictions: AtomicU64::new(0),
            bytes_borrowed: AtomicU64::new(0),
            bytes_copied: AtomicU64::new(0),
            load_ns_total: AtomicU64::new(0),
            load_ns_max: AtomicU64::new(0),
            expert_loads: AtomicU64::new(0),
            gather_calls: AtomicU64::new(0),
            gather_scalar_rows: AtomicU64::new(0),
            gather_simd_rows: AtomicU64::new(0),
            grouped_calls: AtomicU64::new(0),
            grouped_rows: AtomicU64::new(0),
        }
    }

    /// Reset every counter to zero.
    pub fn reset(&self) {
        for counter in [
            &self.cache_hits,
            &self.cache_misses,
            &self.cache_evictions,
            &self.bytes_borrowed,
            &self.bytes_copied,
            &self.load_ns_total,
            &self.load_ns_max,
            &self.expert_loads,
            &self.gather_calls,
            &self.gather_scalar_rows,
            &self.gather_simd_rows,
            &self.grouped_calls,
            &self.grouped_rows,
        ] {
            counter.store(0, Ordering::Relaxed);
        }
    }

    /// Point-in-time view of every counter.
    pub fn snapshot(&self) -> MoeCpuStatsSnapshot {
        let loads = self.expert_loads.load(Ordering::Relaxed);
        let load_ns_total = self.load_ns_total.load(Ordering::Relaxed);
        let hits = self.cache_hits.load(Ordering::Relaxed);
        let misses = self.cache_misses.load(Ordering::Relaxed);
        let lookups = hits.saturating_add(misses);
        MoeCpuStatsSnapshot {
            cache_hits: hits,
            cache_misses: misses,
            cache_evictions: self.cache_evictions.load(Ordering::Relaxed),
            cache_hit_rate: if lookups == 0 {
                0.0
            } else {
                hits as f64 / lookups as f64
            },
            bytes_borrowed_mib: Self::to_mib(self.bytes_borrowed.load(Ordering::Relaxed)),
            bytes_copied_mib: Self::to_mib(self.bytes_copied.load(Ordering::Relaxed)),
            expert_loads: loads,
            expert_load_mean_us: load_ns_total
                .checked_div(loads)
                .map_or(0.0, |mean_ns| mean_ns as f64 / 1_000.0),
            expert_load_max_us: self.load_ns_max.load(Ordering::Relaxed) as f64 / 1_000.0,
            gather_calls: self.gather_calls.load(Ordering::Relaxed),
            gather_scalar_rows: self.gather_scalar_rows.load(Ordering::Relaxed),
            gather_simd_rows: self.gather_simd_rows.load(Ordering::Relaxed),
            grouped_calls: self.grouped_calls.load(Ordering::Relaxed),
            grouped_rows: self.grouped_rows.load(Ordering::Relaxed),
        }
    }

    fn to_mib(bytes: u64) -> f64 {
        bytes as f64 / (1024.0 * 1024.0)
    }

    pub(crate) fn record_cache_hit(&self) {
        self.cache_hits.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_cache_miss(&self) {
        self.cache_misses.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_cache_eviction(&self) {
        self.cache_evictions.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_borrowed_bytes(&self, bytes: u64) {
        self.bytes_borrowed.fetch_add(bytes, Ordering::Relaxed);
    }

    pub(crate) fn record_copied_bytes(&self, bytes: u64) {
        self.bytes_copied.fetch_add(bytes, Ordering::Relaxed);
    }

    pub(crate) fn record_expert_load(&self, nanos: u64) {
        self.expert_loads.fetch_add(1, Ordering::Relaxed);
        self.load_ns_total.fetch_add(nanos, Ordering::Relaxed);
        self.load_ns_max.fetch_max(nanos, Ordering::Relaxed);
    }

    pub(crate) fn record_gather(&self, rows: usize, simd: bool) {
        self.gather_calls.fetch_add(1, Ordering::Relaxed);
        if simd {
            self.gather_simd_rows
                .fetch_add(rows as u64, Ordering::Relaxed);
        } else {
            self.gather_scalar_rows
                .fetch_add(rows as u64, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_grouped(&self, rows: usize) {
        self.grouped_calls.fetch_add(1, Ordering::Relaxed);
        self.grouped_rows.fetch_add(rows as u64, Ordering::Relaxed);
    }
}

impl Default for MoeCpuStats {
    fn default() -> Self {
        Self::new()
    }
}

/// Point-in-time copy of [`MoeCpuStats`], ready for display or JSON.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct MoeCpuStatsSnapshot {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_evictions: u64,
    /// Hits / (hits + misses); 0 when the cache was never consulted.
    pub cache_hit_rate: f64,
    pub bytes_borrowed_mib: f64,
    pub bytes_copied_mib: f64,
    pub expert_loads: u64,
    pub expert_load_mean_us: f64,
    pub expert_load_max_us: f64,
    pub gather_calls: u64,
    pub gather_scalar_rows: u64,
    pub gather_simd_rows: u64,
    pub grouped_calls: u64,
    pub grouped_rows: u64,
}

impl std::fmt::Display for MoeCpuStatsSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "MoE CPU stats:")?;
        writeln!(
            f,
            "  cache: hits={} misses={} evictions={} hit_rate={:.1}%",
            self.cache_hits,
            self.cache_misses,
            self.cache_evictions,
            self.cache_hit_rate * 100.0
        )?;
        writeln!(
            f,
            "  transfer: borrowed={:.1} MiB copied={:.1} MiB loads={} (mean {:.1} us, max {:.1} us)",
            self.bytes_borrowed_mib,
            self.bytes_copied_mib,
            self.expert_loads,
            self.expert_load_mean_us,
            self.expert_load_max_us
        )?;
        writeln!(
            f,
            "  kernels: gather_calls={} scalar_rows={} simd_rows={} grouped_calls={} grouped_rows={}",
            self.gather_calls,
            self.gather_scalar_rows,
            self.gather_simd_rows,
            self.grouped_calls,
            self.grouped_rows
        )
    }
}

static GLOBAL_STATS: MoeCpuStats = MoeCpuStats::new();

/// The process-wide MoE CPU counter set.
pub fn global_moe_cpu_stats() -> &'static MoeCpuStats {
    &GLOBAL_STATS
}
