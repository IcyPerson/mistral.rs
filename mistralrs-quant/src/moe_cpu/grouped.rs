//! Grouped routed gather for prefill-sized batches.
//!
//! Decode-sized calls run the fused kernel: every output element is an
//! independent dot over the packed expert row, which is optimal when a
//! handful of experts each serve one token. Prefill inverts that ratio —
//! every expert serves many rows — and re-reading plus re-dequantizing the
//! packed weights for every (row, output) pair dominates. The grouped path
//! therefore sorts routed rows by expert (counting sort), then for each
//! expert streams the packed weights once: blocks of output rows are
//! dequantized into a small scratch line and immediately consumed by dense
//! f32 dots against every routed activation row. Packed weight traffic stays
//! at one pass per expert, the inner product becomes FMA-bound, and the f32
//! scratch never exceeds a single output row.

use rayon::prelude::*;

use crate::moe_cpu::simd::{dot_f32, mxfp4_dequant_row};
use crate::moe_cpu::stats::global_moe_cpu_stats;
use crate::moe_cpu::ExpertWeights;

/// Minimum average routed rows per selected expert before the grouped path is
/// used instead of the fused per-element kernel.
pub const GROUPED_MIN_ROWS_PER_EXPERT: usize = 3;

/// Output rows of W dequantized per parallel chunk.
const GROUPED_BLOCK_N: usize = 32;

/// Inputs of one grouped routed gather. All weights are resolved upfront.
pub struct GroupedGather<'a> {
    /// f32 activations: `[rows, k]` when `x_has_topk`, else `[rows / topk, k]`.
    pub x: &'a [f32],
    /// Routed expert id per row, `[rows]`.
    pub indices: &'a [u32],
    /// Resolved weights per routed expert.
    pub weights: &'a [ExpertWeights<'a>],
    /// `slot_of_expert[e]` indexes `weights`, or `u32::MAX` when unrouted.
    pub slot_of_expert: &'a [u32],
    /// f32 bias: `[n]` shared or `[experts * n]` per-expert.
    pub bias: Option<&'a [f32]>,
    pub bias_is_per_expert: bool,
    pub topk: usize,
    pub x_has_topk: bool,
    /// Output dimension of the projection.
    pub n: usize,
    /// Input dimension of the projection.
    pub k: usize,
    pub num_experts: usize,
}

thread_local! {
    /// Per-worker dequant scratch, reused across experts and calls so the
    /// grouped path does not allocate ~E x (N / GROUPED_BLOCK_N) vectors of
    /// `k` floats per gather (11.5k allocations for E=128, N=2880). Grown
    /// once to the largest `k` seen, then zero-cost on reuse.
    static DEQUANT_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl GroupedGather<'_> {
    /// Run the grouped gather, writing `[n * rows]` output in n-major order
    /// (`out[n * rows + row]`); the caller owns the transpose.
    pub fn run(&self, out_n_major: &mut [f32]) {
        let rows = self.indices.len();
        if rows == 0 || self.n == 0 {
            return;
        }
        debug_assert_eq!(out_n_major.len(), self.n * rows);

        // Counting sort of routed rows by expert id.
        let mut offsets = vec![0u32; self.num_experts + 1];
        for &expert in self.indices {
            offsets[expert as usize + 1] += 1;
        }
        for expert in 0..self.num_experts {
            offsets[expert + 1] += offsets[expert];
        }
        let mut rows_by_expert = vec![0u32; rows];
        let mut cursor = offsets.clone();
        for (row, &expert) in self.indices.iter().enumerate() {
            let expert = expert as usize;
            rows_by_expert[cursor[expert] as usize] = row as u32;
            cursor[expert] += 1;
        }

        global_moe_cpu_stats().record_grouped(rows);

        let k_half = self.k / 2;
        let scales_row_len = self.k / 32;
        for expert in 0..self.num_experts {
            let start = offsets[expert] as usize;
            let end = offsets[expert + 1] as usize;
            if start == end {
                continue;
            }
            let routed = &rows_by_expert[start..end];
            let weights = &self.weights[self.slot_of_expert[expert] as usize];
            let (packed, scales) = weights.parts();
            let bias_base = if self.bias_is_per_expert {
                expert * self.n
            } else {
                0
            };
            let bias = self.bias;
            let x = self.x;
            let (topk, x_has_topk, k) = (self.topk, self.x_has_topk, self.k);

            out_n_major
                .par_chunks_mut(GROUPED_BLOCK_N * rows)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let n0 = chunk_idx * GROUPED_BLOCK_N;
                    let n_count = chunk.len() / rows;
                    DEQUANT_SCRATCH.with(|cell| {
                        let mut scratch = cell.borrow_mut();
                        scratch.resize(k, 0.0);
                        for n_local in 0..n_count {
                            let output_row = n0 + n_local;
                            mxfp4_dequant_row(
                                &mut scratch,
                                &packed[output_row * k_half..(output_row + 1) * k_half],
                                &scales[output_row * scales_row_len
                                    ..(output_row + 1) * scales_row_len],
                            );
                            let outputs = &mut chunk[n_local * rows..(n_local + 1) * rows];
                            // Column index is the global routed row id, so the
                            // n-major result transposes straight into [rows, n].
                            for &row_id in routed.iter() {
                                let row = row_id as usize;
                                let x_offset = if x_has_topk {
                                    row * k
                                } else {
                                    (row / topk) * k
                                };
                                let mut acc = dot_f32(&x[x_offset..x_offset + k], &scratch);
                                if let Some(bias) = bias {
                                    acc += bias[bias_base + output_row];
                                }
                                outputs[row] = acc;
                            }
                        }
                    });
                });
        }
    }
}
