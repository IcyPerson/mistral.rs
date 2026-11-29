//! Codec-shared CPU MoE infrastructure: bounded expert caching, SIMD kernel
//! dispatch, grouped prefill execution and telemetry.
//!
//! Priorities, in the order the pieces are meant to pay off:
//!
//! 1. **Zero copy first.** When expert weights already live in contiguous CPU
//!    storage, routed gathers borrow slices of that storage instead of
//!    materializing per-expert `Vec`s on every call.
//! 2. **[`ExpertRamCache`].** Paths that cannot borrow (device-offloaded or
//!    strided experts) materialize once and are re-served from a byte-bounded
//!    LRU cache with lease protection and a cgroup-aware budget
//!    ([`default_expert_cache_budget_bytes`]).
//! 3. **Kernel dispatch** ([`simd`]): AVX2 gather-based MXFP4 dots with a
//!    bit-exact scalar fallback, selected once per host.
//! 4. **Grouped execution** ([`grouped`], [`dense`]): routed rows are grouped
//!    per expert so weights stream once and the inner product runs as dense
//!    f32 FMA, cutting TTFT-critical prefill time. Packed MXFP4 stacks run
//!    [`grouped`] above a rows-per-expert threshold; dense f32/f16/bf16
//!    stacks (every safetensors MoE checkpoint) always run [`dense`].
//! 5. **Telemetry** ([`stats`]): cache hit/miss/eviction, borrowed versus
//!    copied bytes, expert load latency and per-kernel row counters; see
//!    `examples/moe_cpu_bench.rs` for the metric harness.
//!
//! The MXFP4 codec is the first consumer; the cache, stats and grouped
//! execution are codec-agnostic so other packed expert formats (NVFP4,
//! MXFP8, GGUF) can plug in their own `dequant_row` kernel.

mod cache;
mod dense;
mod grouped;
mod simd;
mod stats;

#[cfg(test)]
mod tests;

pub use cache::{
    available_ram_bytes, clamp_expert_cache_budget, configure_global_expert_cache,
    default_expert_cache_budget_bytes, global_expert_cache, ExpertKey, ExpertRamCache,
    DEFAULT_CACHE_CEIL_MIB, DEFAULT_CACHE_FLOOR_MIB,
};
pub use dense::try_dense_grouped_gather;
pub use grouped::{GroupedGather, GROUPED_MIN_ROWS_PER_EXPERT};
pub use simd::{
    dot_f32, mxfp4_dequant_row, mxfp4_kernel, mxfp4_kernel_is_simd, mxfp4_row_dot,
    set_mxfp4_kernel, Mxfp4Kernel,
};
pub use stats::{global_moe_cpu_stats, MoeCpuStats, MoeCpuStatsSnapshot};

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// One expert's packed weights, borrowed or cache-owned.
pub enum ExpertWeights<'a> {
    /// Borrowed from contiguous CPU storage: no copy and no cache entry.
    Borrowed { blocks: &'a [u8], scales: &'a [u8] },
    /// Owned by the bounded expert cache.
    Owned {
        blocks: Arc<[u8]>,
        scales: Arc<[u8]>,
    },
}

impl ExpertWeights<'_> {
    /// `(blocks, scales)` slices of this expert.
    pub fn parts(&self) -> (&[u8], &[u8]) {
        match self {
            Self::Borrowed { blocks, scales } => (blocks, scales),
            Self::Owned { blocks, scales } => (blocks, scales),
        }
    }

    /// Retained byte count of this expert.
    pub fn bytes(&self) -> usize {
        let (blocks, scales) = self.parts();
        blocks.len() + scales.len()
    }
}

static NEXT_LAYER_ID: AtomicU64 = AtomicU64::new(1);

/// Fresh identity for a routed layer whose experts may be cached.
///
/// Ids distinguish expert caches between layers even when tensor storage is
/// reused, and stay stable for the lifetime of the layer.
pub fn next_layer_id() -> u64 {
    NEXT_LAYER_ID.fetch_add(1, Ordering::Relaxed)
}
