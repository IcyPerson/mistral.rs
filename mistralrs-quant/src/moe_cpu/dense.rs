//! Zero-copy grouped routed gather for dense CPU expert stacks (f32/f16/bf16).
//!
//! Every MoE model that keeps its experts in plain float storage — safetensors
//! checkpoints of Mixtral, Qwen-MoE, DeepSeek, LFM and friends — used to pay an
//! `index_select` per routed occurrence: each (token, expert) pair copied a full
//! `[N, K]` expert matrix before a batched matmul could run. Decode copied
//! `topk` expert matrices per projection per token; prefill copied
//! `tokens * topk`.
//!
//! This module applies the MXFP4 playbook to dense stacks:
//!
//! 1. Borrow the contiguous CPU storage of the `[E, N, K]` stack — zero weight
//!    copies, no matter how many tokens route to one expert.
//! 2. Counting-sort routed rows by expert (as the packed grouped path does),
//!    then stream each selected expert once: f32 rows are consumed in place,
//!    f16/bf16 rows convert through a one-row thread-local scratch, exactly
//!    like a dequant kernel.
//! 3. Dense f32 dots (SIMD-dispatched) against the routed activation rows.
//!
//! Peak per-gather memory drops from `copies of expert matrices` to the
//! `[tokens, topk, N]` output itself, and each selected expert's weights are
//! read once per call regardless of how many rows selected it — the same
//! property that made the packed grouped path fast for prefill holds for the
//! decode ratio too, so dense stacks always run grouped.

use rayon::prelude::*;

use candle_core::{CpuStorage, DType, Device, Result, Storage, Tensor};
use half::{bf16, f16};

use crate::moe_cpu::simd::dot_f32;
use crate::moe_cpu::stats::global_moe_cpu_stats;

/// Output rows of W converted per parallel chunk.
const DENSE_BLOCK_N: usize = 32;

thread_local! {
    /// Per-worker f16/bf16 -> f32 conversion scratch, reused across experts
    /// and calls so the dense grouped path allocates nothing per gather.
    static CONVERT_SCRATCH: std::cell::RefCell<Vec<f32>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// A contiguous dense expert stack borrowed from CPU tensor storage.
enum DenseStack<'a> {
    F32(&'a [f32]),
    F16(&'a [f16]),
    BF16(&'a [bf16]),
}

/// `line[row_id] = dot(x_row(row_id), weights)` for every routed row id.
///
/// `x_row(row_id)` is `x[row_id * k..]` for per-route inputs and
/// `x[(row_id / topk) * k..]` for one input row shared across the topk experts.
fn dot_routed_rows(
    line: &mut [f32],
    routed: &[u32],
    x: &[f32],
    k: usize,
    topk: usize,
    x_has_topk: bool,
    weights: &[f32],
) {
    for &row_id in routed.iter() {
        let row_id = row_id as usize;
        let x_offset = if x_has_topk {
            row_id * k
        } else {
            row_id / topk * k
        };
        line[row_id] = dot_f32(&x[x_offset..x_offset + k], weights);
    }
}

/// Zero-copy grouped routed gather over a dense `[E, N, K]` CPU expert stack.
///
/// `w` is `[experts, N, K]` in f32/f16/bf16; `a` is `[T, 1, K]` (shared input)
/// or `[T, topk, K]` (per-route input, e.g. the down projection); `indices` is
/// `[T, topk]`. Returns `[T, topk, N]`, or `None` when the call does not fit
/// the contract (other devices or dtypes, rank-mismatched routing) so the
/// caller keeps its existing path. A strided stack materializes one
/// contiguous copy first — the historic `index_select` path errored on those
/// outright. Bias stays the caller's business, mirroring the gather contract.
///
/// Weights are borrowed in place: no `index_select` copies of expert matrices,
/// and each selected expert streams through the dot kernels once per call.
pub fn try_dense_grouped_gather(
    w: &Tensor,
    a: &Tensor,
    indices: &Tensor,
) -> Result<Option<Tensor>> {
    if !w.device().is_cpu() || !a.device().is_cpu() || !indices.device().is_cpu() {
        return Ok(None);
    }
    if !matches!(w.dtype(), DType::F32 | DType::F16 | DType::BF16) || a.dtype() != w.dtype() {
        return Ok(None);
    }
    let Some((experts, n, k)) = w.dims3().ok() else {
        return Ok(None);
    };
    if experts == 0 || n == 0 || k == 0 {
        return Ok(None);
    }
    let Some((tokens, mid, x_k)) = a.dims3().ok() else {
        return Ok(None);
    };
    let Some((index_tokens, topk)) = indices.dims2().ok() else {
        return Ok(None);
    };
    if index_tokens != tokens || x_k != k || topk == 0 {
        return Ok(None);
    }
    // x is either shared per token `[T, 1, K]` (broadcast across topk) or
    // per-route `[T, topk, K]`; anything else keeps the caller's path.
    let x_has_topk = mid == topk;
    if mid != 1 && !x_has_topk {
        return Ok(None);
    }
    let rows = tokens.checked_mul(topk).ok_or_else(|| {
        candle_core::Error::Msg("dense routed gather row count overflow".to_string())
    })?;
    let out_len = n.checked_mul(rows).ok_or_else(|| {
        candle_core::Error::Msg("dense routed gather output size overflow".to_string())
    })?;

    let indices_cpu = indices.to_dtype(DType::U32)?.contiguous()?;
    let indices_data: Vec<u32> = indices_cpu.flatten_all()?.to_vec1()?;
    debug_assert_eq!(indices_data.len(), rows);
    for &expert in &indices_data {
        if expert as usize >= experts {
            candle_core::bail!(
                "dense routed expert index {expert} is out of range for {experts} experts"
            );
        }
    }

    // Activation copy is tiny next to the weights; the weights themselves are
    // only ever read.
    let x_f32 = a.to_dtype(DType::F32)?.contiguous()?;
    let x_data: Vec<f32> = x_f32.flatten_all()?.to_vec1()?;

    // Counting sort of routed rows by expert id.
    let mut offsets = vec![0u32; experts + 1];
    for &expert in &indices_data {
        offsets[expert as usize + 1] += 1;
    }
    for expert in 0..experts {
        offsets[expert + 1] += offsets[expert];
    }
    let mut rows_by_expert = vec![0u32; rows];
    let mut cursor = offsets.clone();
    for (row, &expert) in indices_data.iter().enumerate() {
        let expert = expert as usize;
        rows_by_expert[cursor[expert] as usize] = row as u32;
        cursor[expert] += 1;
    }

    let stats = global_moe_cpu_stats();
    stats.record_grouped(rows);
    let routed_experts = (0..experts)
        .filter(|&expert| offsets[expert] != offsets[expert + 1])
        .count();
    let element_size = match w.dtype() {
        DType::F32 => 4,
        _ => 2,
    };
    stats
        .record_borrowed_bytes(routed_experts as u64 * (n as u64 * k as u64 * element_size as u64));

    // One gather over whatever contiguous float stack backs `weights`: borrow
    // the storage zero-copy (the read guard stays alive for the whole gather),
    // stream each selected expert once through the counting-sorted rows, and
    // allocate only the `[tokens, topk, N]` output.
    let gather_over = |weights: &Tensor| -> Result<Option<Tensor>> {
        let (w_storage, w_layout) = weights.storage_and_layout();
        let stack = match (&*w_storage, w_layout.contiguous_offsets()) {
            (Storage::Cpu(CpuStorage::F32(data)), Some((start, end))) => {
                Some(DenseStack::F32(&data[start..end]))
            }
            (Storage::Cpu(CpuStorage::F16(data)), Some((start, end))) => {
                Some(DenseStack::F16(&data[start..end]))
            }
            (Storage::Cpu(CpuStorage::BF16(data)), Some((start, end))) => {
                Some(DenseStack::BF16(&data[start..end]))
            }
            _ => None,
        };
        let Some(stack) = stack else {
            return Ok(None);
        };
        let stack_len = match &stack {
            DenseStack::F32(data) => data.len(),
            DenseStack::F16(data) => data.len(),
            DenseStack::BF16(data) => data.len(),
        };
        if stack_len != experts * n * k {
            return Ok(None);
        }

        let mut out_n_major = vec![0f32; out_len];
        let expert_stride = n * k;
        if rows > 0 {
            for expert in 0..experts {
                let start = offsets[expert] as usize;
                let end = offsets[expert + 1] as usize;
                if start == end {
                    continue;
                }
                let routed = &rows_by_expert[start..end];
                let weight_base = expert * expert_stride;
                out_n_major
                    .par_chunks_mut(DENSE_BLOCK_N * rows)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let n0 = chunk_idx * DENSE_BLOCK_N;
                        let n_count = chunk.len() / rows;
                        CONVERT_SCRATCH.with(|cell| {
                            let mut scratch = cell.borrow_mut();
                            for n_local in 0..n_count {
                                let output_row = n0 + n_local;
                                let row_offset = weight_base + output_row * k;
                                let line = &mut chunk[n_local * rows..(n_local + 1) * rows];
                                match &stack {
                                    DenseStack::F32(data) => dot_routed_rows(
                                        line,
                                        routed,
                                        &x_data,
                                        k,
                                        topk,
                                        x_has_topk,
                                        &data[row_offset..row_offset + k],
                                    ),
                                    DenseStack::F16(data) => {
                                        scratch.resize(k, 0.0);
                                        for (dst, src) in scratch
                                            .iter_mut()
                                            .zip(&data[row_offset..row_offset + k])
                                        {
                                            *dst = src.to_f32();
                                        }
                                        dot_routed_rows(
                                            line, routed, &x_data, k, topk, x_has_topk, &scratch,
                                        );
                                    }
                                    DenseStack::BF16(data) => {
                                        scratch.resize(k, 0.0);
                                        for (dst, src) in scratch
                                            .iter_mut()
                                            .zip(&data[row_offset..row_offset + k])
                                        {
                                            *dst = src.to_f32();
                                        }
                                        dot_routed_rows(
                                            line, routed, &x_data, k, topk, x_has_topk, &scratch,
                                        );
                                    }
                                }
                            }
                        });
                    });
            }
        }

        Ok(Some(
            Tensor::from_vec(out_n_major, (n, rows), &Device::Cpu)?
                .t()?
                .contiguous()?
                .to_dtype(a.dtype())?
                .reshape((tokens, topk, n))?,
        ))
    };

    if let Some(output) = gather_over(w)? {
        return Ok(Some(output));
    }
    // A strided stack never had a working CPU routed path — `index_select`
    // requires contiguous storage — so materialize one contiguous copy of
    // the expert stack instead of erroring, and gather through the borrowed
    // view of that copy.
    let contiguous = w.contiguous()?;
    stats.record_copied_bytes((experts * n * k) as u64 * element_size as u64);
    gather_over(&contiguous)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{QuantMethod, QuantMethodConfig};
    use candle_nn::Linear;

    const EXPERTS: usize = 5;
    const N: usize = 33;
    const K: usize = 40;
    const TOKENS: usize = 9;
    const TOPK: usize = 3;

    fn pattern(index: usize) -> f32 {
        ((index * 37 + 11) % 251) as f32 / 31.0 - 4.0
    }

    fn stack_tensor(experts: usize, n: usize, k: usize, dtype: DType) -> Result<Tensor> {
        let values = (0..experts * n * k).map(pattern).collect::<Vec<_>>();
        Tensor::from_vec(values, (experts, n, k), &Device::Cpu)?.to_dtype(dtype)
    }

    fn routing(tokens: usize, topk: usize, experts: usize) -> Result<Tensor> {
        Tensor::from_vec(
            (0..tokens * topk)
                .map(|slot| ((slot * 7 + slot / topk) % experts) as u32)
                .collect::<Vec<_>>(),
            (tokens, topk),
            &Device::Cpu,
        )
    }

    fn shared_input(tokens: usize, k: usize, dtype: DType) -> Result<Tensor> {
        let values = (0..tokens * k)
            .map(|index| ((index as f32 % 23.0) - 11.0) / 7.0)
            .collect::<Vec<_>>();
        Tensor::from_vec(values, (tokens, 1, k), &Device::Cpu)?.to_dtype(dtype)
    }

    /// Naive f32 reference over the same contract as the kernel: `mid` is 1 for
    /// a shared input or `topk` for a per-route input.
    #[allow(clippy::too_many_arguments)]
    fn naive_reference(
        w: &[f32],
        experts: usize,
        n: usize,
        k: usize,
        x: &[f32],
        tokens: usize,
        mid: usize,
        topk: usize,
        indices: &[u32],
    ) -> Vec<f32> {
        let x_has_topk = mid == topk;
        let mut out = vec![0f32; tokens * topk * n];
        for token in 0..tokens {
            for slot in 0..topk {
                let row = token * topk + slot;
                let expert = indices[row] as usize;
                assert!(expert < experts);
                let x_offset = if x_has_topk { row * k } else { token * k };
                for out_col in 0..n {
                    let w_base = expert * n * k + out_col * k;
                    let mut acc = 0f32;
                    for i in 0..k {
                        acc += x[x_offset + i] * w[w_base + i];
                    }
                    out[row * n + out_col] = acc;
                }
            }
        }
        out
    }

    fn assert_close_relative(actual: &[f32], expected: &[f32], tolerance_scale: f32) {
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let tolerance = tolerance_scale * (1.0 + expected.abs());
            assert!(
                (actual - expected).abs() <= tolerance,
                "index {index}: expected {expected}, got {actual}"
            );
        }
    }

    fn expected_for(w: &Tensor, x: &Tensor, indices: &Tensor, dtype: DType) -> Result<Vec<f32>> {
        let (experts, n, k) = w.dims3()?;
        let (tokens, mid, _) = x.dims3()?;
        let (index_tokens, topk) = indices.dims2()?;
        assert_eq!(index_tokens, tokens);
        let w_f32: Vec<f32> = w.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        let x_f32: Vec<f32> = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        let indices_data: Vec<u32> = indices.flatten_all()?.to_vec1()?;
        let expected = naive_reference(
            &w_f32,
            experts,
            n,
            k,
            &x_f32,
            tokens,
            mid,
            topk,
            &indices_data,
        );
        // Mimic the output dtype conversion so half-precision rounding is
        // compared like for like.
        Tensor::from_vec(expected, (tokens * topk, n), &Device::Cpu)?
            .to_dtype(dtype)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()
    }

    fn actual_f32(output: &Tensor) -> Result<Vec<f32>> {
        output.to_dtype(DType::F32)?.flatten_all()?.to_vec1()
    }

    #[test]
    fn dense_gather_matches_naive_reference() -> Result<()> {
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let tolerance = match dtype {
                DType::F32 => 1e-6 * K as f32 + 1e-4,
                _ => 2e-2,
            };
            let w = stack_tensor(EXPERTS, N, K, dtype)?;
            let indices = routing(TOKENS, TOPK, EXPERTS)?;

            // Shared input `[T, 1, K]`: one row per token serves all topk experts.
            let x_shared = shared_input(TOKENS, K, dtype)?;
            let out_shared = try_dense_grouped_gather(&w, &x_shared, &indices)?
                .expect("the dense path serves the shared input layout");
            assert_eq!(out_shared.dims(), &[TOKENS, TOPK, N]);
            assert_eq!(out_shared.dtype(), dtype);
            assert_close_relative(
                &actual_f32(&out_shared)?,
                &expected_for(&w, &x_shared, &indices, dtype)?,
                tolerance,
            );

            // Per-route input `[T, topk, K]`: the down projection's layout.
            let x_routed = x_shared
                .broadcast_as((TOKENS, TOPK, K))?
                .contiguous()?
                .to_dtype(dtype)?;
            let out_routed = try_dense_grouped_gather(&w, &x_routed, &indices)?
                .expect("the dense path serves the per-route input layout");
            assert_eq!(out_routed.dims(), &[TOKENS, TOPK, N]);
            assert_close_relative(
                &actual_f32(&out_routed)?,
                &expected_for(&w, &x_routed, &indices, dtype)?,
                tolerance,
            );
        }
        Ok(())
    }

    #[test]
    fn dense_gather_handles_skewed_routing() -> Result<()> {
        const SKEW_EXPERT: u32 = 2;
        let w = stack_tensor(EXPERTS, N, K, DType::F32)?;
        let indices = Tensor::from_vec(
            vec![SKEW_EXPERT; TOKENS * TOPK],
            (TOKENS, TOPK),
            &Device::Cpu,
        )?;
        let x = shared_input(TOKENS, K, DType::F32)?;
        let out = try_dense_grouped_gather(&w, &x, &indices)?.expect("all rows on one expert");
        assert_close_relative(
            &actual_f32(&out)?,
            &expected_for(&w, &x, &indices, DType::F32)?,
            1e-6 * K as f32 + 1e-4,
        );
        Ok(())
    }

    #[test]
    fn dense_gather_handles_empty_routing() -> Result<()> {
        let w = stack_tensor(EXPERTS, N, K, DType::F32)?;
        let indices = Tensor::from_vec(Vec::<u32>::new(), (0, TOPK), &Device::Cpu)?;
        let x = shared_input(0, K, DType::F32)?;
        let out = try_dense_grouped_gather(&w, &x, &indices)?.expect("empty routing");
        assert_eq!(out.dims(), &[0, TOPK, N]);
        Ok(())
    }

    #[test]
    fn dense_gather_rejects_out_of_range_expert() -> Result<()> {
        let w = stack_tensor(EXPERTS, N, K, DType::F32)?;
        let indices = Tensor::from_vec(vec![0u32, EXPERTS as u32], (1, 2), &Device::Cpu)?;
        let x = shared_input(1, K, DType::F32)?;
        assert!(try_dense_grouped_gather(&w, &x, &indices).is_err());
        Ok(())
    }

    fn unquant_layer(w: Tensor, bias: Option<Tensor>) -> Result<crate::UnquantLinear> {
        <crate::UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(Linear::new(
            w, bias,
        )))
    }

    #[test]
    fn dense_gather_serves_strided_stacks_through_a_copy() -> Result<()> {
        let contiguous = stack_tensor(EXPERTS, N, K, DType::F32)?;
        let strided = contiguous.transpose(0, 2)?.contiguous()?.transpose(0, 2)?;
        assert_eq!(strided.dims(), contiguous.dims());
        assert!(strided.is_contiguous() != contiguous.is_contiguous());
        assert!(contiguous.is_contiguous());

        let indices = routing(TOKENS, TOPK, EXPERTS)?;
        let x = shared_input(TOKENS, K, DType::F32)?;
        let expected = try_dense_grouped_gather(&contiguous, &x, &indices)?
            .expect("contiguous stacks borrow zero-copy");
        let actual = try_dense_grouped_gather(&strided, &x, &indices)?
            .expect("strided stacks materialize one contiguous copy");
        assert_close_relative(
            &actual_f32(&actual)?,
            &actual_f32(&expected)?,
            1e-6 * K as f32 + 1e-4,
        );

        // The layer serves both stacks identically, bias included. The
        // historic path errored on the strided stack outright
        // (`index_select` requires contiguous storage).
        let contiguous_layer = unquant_layer(contiguous, None)?;
        let strided_layer = unquant_layer(strided, None)?;
        let expected = contiguous_layer.gather_forward(&x, &indices)?;
        let actual = strided_layer.gather_forward(&x, &indices)?;
        assert_close_relative(
            &actual_f32(&actual)?,
            &actual_f32(&expected)?,
            1e-6 * K as f32 + 1e-4,
        );
        Ok(())
    }

    #[test]
    fn dense_gather_layer_adds_bias() -> Result<()> {
        let w = stack_tensor(EXPERTS, N, K, DType::F32)?;
        let indices = routing(TOKENS, TOPK, EXPERTS)?;
        let x = shared_input(TOKENS, K, DType::F32)?;

        let w_f32: Vec<f32> = w.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        let x_f32: Vec<f32> = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        let indices_data: Vec<u32> = indices.flatten_all()?.to_vec1()?;

        // Per-expert bias `[E, N]`.
        let per_expert_bias = Tensor::from_vec(
            (0..EXPERTS * N)
                .map(|index| (index % 13) as f32 * 0.25)
                .collect::<Vec<_>>(),
            (EXPERTS, N),
            &Device::Cpu,
        )?;
        let layer = unquant_layer(w.clone(), Some(per_expert_bias.clone()))?;
        let out = layer.gather_forward(&x, &indices)?;
        let mut expected = naive_reference(
            &w_f32,
            EXPERTS,
            N,
            K,
            &x_f32,
            TOKENS,
            1,
            TOPK,
            &indices_data,
        );
        let bias_f32: Vec<f32> = per_expert_bias.flatten_all()?.to_vec1()?;
        for row in 0..TOKENS * TOPK {
            let expert = indices_data[row] as usize;
            for out_col in 0..N {
                expected[row * N + out_col] += bias_f32[expert * N + out_col];
            }
        }
        assert_close_relative(&actual_f32(&out)?, &expected, 1e-4);

        // Shared bias `[N]`.
        let shared_bias = Tensor::from_vec(
            (0..N)
                .map(|index| (index % 17) as f32 * 0.5)
                .collect::<Vec<_>>(),
            N,
            &Device::Cpu,
        )?;
        let layer = unquant_layer(w, Some(shared_bias.clone()))?;
        let out = layer.gather_forward(&x, &indices)?;
        let mut expected = naive_reference(
            &w_f32,
            EXPERTS,
            N,
            K,
            &x_f32,
            TOKENS,
            1,
            TOPK,
            &indices_data,
        );
        let bias_f32: Vec<f32> = shared_bias.flatten_all()?.to_vec1()?;
        for row in 0..TOKENS * TOPK {
            for out_col in 0..N {
                expected[row * N + out_col] += bias_f32[out_col];
            }
        }
        assert_close_relative(&actual_f32(&out)?, &expected, 1e-4);
        Ok(())
    }

    #[test]
    fn dense_gather_records_borrowed_stats() -> Result<()> {
        let w = stack_tensor(EXPERTS, N, K, DType::F32)?;
        let indices = routing(TOKENS, TOPK, EXPERTS)?;
        let x = shared_input(TOKENS, K, DType::F32)?;

        let stats = crate::global_moe_cpu_stats();
        let before = stats.snapshot();
        try_dense_grouped_gather(&w, &x, &indices)?.expect("dense gather");
        let after = stats.snapshot();
        assert!(after.bytes_borrowed_mib > before.bytes_borrowed_mib);
        assert!(after.grouped_calls > before.grouped_calls);
        // Parallel tests share the process-wide counters, so this gather's rows
        // must be included in the delta but other tests' rows may be too.
        assert!(after.grouped_rows - before.grouped_rows >= (TOKENS * TOPK) as u64);
        Ok(())
    }

    #[test]
    #[ignore = "manual CPU microbenchmark; run with --ignored --nocapture"]
    fn dense_gather_benchmark() -> Result<()> {
        const BENCH_EXPERTS: usize = 16;
        const BENCH_N: usize = 1024;
        const BENCH_K: usize = 1024;
        const BENCH_TOPK: usize = 4;
        const BENCH_TOKENS: usize = 128;
        const ITERATIONS: usize = 5;

        let w = stack_tensor(BENCH_EXPERTS, BENCH_N, BENCH_K, DType::F32)?;
        let decode_x = shared_input(1, BENCH_K, DType::F32)?;
        let decode_indices = Tensor::from_vec(
            (0..BENCH_TOPK)
                .map(|slot| (slot * 5) as u32 % BENCH_EXPERTS as u32)
                .collect::<Vec<_>>(),
            (1, BENCH_TOPK),
            &Device::Cpu,
        )?;
        let prefill_x = shared_input(BENCH_TOKENS, BENCH_K, DType::F32)?;
        let prefill_indices = routing(BENCH_TOKENS, BENCH_TOPK, BENCH_EXPERTS)?;

        // The pre-PR algorithm: one index_select copy per routed occurrence,
        // then a batched matmul over the copies.
        let legacy = |x: &Tensor, indices: &Tensor| -> Result<Tensor> {
            let (tokens, _, k) = x.dims3()?;
            let topk = indices.dim(1)?;
            let flat = indices.flatten_all()?;
            let selected = w.index_select(&flat, 0)?;
            let expanded = x
                .broadcast_as((tokens, topk, k))?
                .contiguous()?
                .reshape((tokens * topk, k))?;
            let out = expanded
                .unsqueeze(1)?
                .matmul(&selected.transpose(1, 2)?)?
                .squeeze(1)?;
            out.reshape((tokens, topk, BENCH_N))
        };

        // Correctness gates before any timing.
        let dense_decode =
            try_dense_grouped_gather(&w, &decode_x, &decode_indices)?.expect("decode");
        let legacy_decode = legacy(&decode_x, &decode_indices)?;
        assert_close_relative(
            &actual_f32(&dense_decode)?,
            &actual_f32(&legacy_decode)?,
            1e-6 * BENCH_K as f32 + 1e-4,
        );
        let dense_prefill =
            try_dense_grouped_gather(&w, &prefill_x, &prefill_indices)?.expect("prefill");
        let legacy_prefill = legacy(&prefill_x, &prefill_indices)?;
        assert_close_relative(
            &actual_f32(&dense_prefill)?,
            &actual_f32(&legacy_prefill)?,
            1e-6 * BENCH_K as f32 + 1e-4,
        );

        let stats = crate::global_moe_cpu_stats();
        stats.reset();

        let mut decode_times = Vec::with_capacity(ITERATIONS);
        let mut legacy_decode_times = Vec::with_capacity(ITERATIONS);
        let mut prefill_times = Vec::with_capacity(ITERATIONS);
        let mut legacy_prefill_times = Vec::with_capacity(ITERATIONS);
        for _ in 0..ITERATIONS {
            let start = std::time::Instant::now();
            let _ = legacy(&decode_x, &decode_indices)?;
            legacy_decode_times.push(start.elapsed().as_secs_f64() * 1000.0);

            let start = std::time::Instant::now();
            let _ = try_dense_grouped_gather(&w, &decode_x, &decode_indices)?;
            decode_times.push(start.elapsed().as_secs_f64() * 1000.0);

            let start = std::time::Instant::now();
            let _ = legacy(&prefill_x, &prefill_indices)?;
            legacy_prefill_times.push(start.elapsed().as_secs_f64() * 1000.0);

            let start = std::time::Instant::now();
            let _ = try_dense_grouped_gather(&w, &prefill_x, &prefill_indices)?;
            prefill_times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        decode_times.sort_by(f64::total_cmp);
        legacy_decode_times.sort_by(f64::total_cmp);
        prefill_times.sort_by(f64::total_cmp);
        legacy_prefill_times.sort_by(f64::total_cmp);

        let legacy_decode_ms = legacy_decode_times[ITERATIONS / 2];
        let decode_ms = decode_times[ITERATIONS / 2];
        let legacy_prefill_ms = legacy_prefill_times[ITERATIONS / 2];
        let prefill_ms = prefill_times[ITERATIONS / 2];
        let borrowed_mib = BENCH_TOPK as f64 * (BENCH_N * BENCH_K * 4) as f64 / (1024.0 * 1024.0);
        eprintln!(
            "Dense CPU MoE gather: legacy_decode_ms={legacy_decode_ms:.2}, dense_decode_ms={decode_ms:.2}, decode_speedup={:.2}x, legacy_prefill_ms={legacy_prefill_ms:.2}, dense_prefill_ms={prefill_ms:.2}, prefill_speedup={:.2}x, prefill_tok_s={:.1}, borrowed_per_decode_call={borrowed_mib:.1}MiB (0 copied)",
            legacy_decode_ms / decode_ms,
            legacy_prefill_ms / prefill_ms,
            BENCH_TOKENS as f64 / (prefill_ms / 1000.0),
        );
        eprint!("{}", stats.snapshot());
        Ok(())
    }
}
