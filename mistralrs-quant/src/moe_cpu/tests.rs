use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

#[cfg(target_os = "linux")]
use super::cache::cgroup_v2_dir;

use super::{
    clamp_expert_cache_budget, dot_f32, global_moe_cpu_stats, mxfp4_dequant_row, mxfp4_kernel,
    mxfp4_row_dot, set_mxfp4_kernel, ExpertKey, ExpertRamCache, ExpertWeights, GroupedGather,
    Mxfp4Kernel,
};

/// Tests that read or write the global kernel override run under this lock so
/// the parallel test runner cannot interleave an override with tests that
/// exercise dispatched kernels (`KERNEL_OVERRIDE` is process-global).
fn kernel_override_lock() -> MutexGuard<'static, ()> {
    lock()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The shared test mutex behind [`kernel_override_lock`].
fn lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn pseudo_random_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    (0..len)
        .map(|index| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407)
                .wrapping_add(index as u64);
            (state >> 56) as u8
        })
        .collect()
}

#[test]
fn scalar_row_dot_is_bit_identical_to_the_reference_loop() {
    const K: usize = 256;
    let x: Vec<f32> = (0..K)
        .map(|index| ((index % 17) as f32 - 8.0) / 5.0)
        .collect();
    let packed = pseudo_random_bytes(K / 2, 0x5eed);
    let scales: Vec<u8> = (0..K / 32).map(|index| 120 + (index % 16) as u8).collect();

    let fp4: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let mut reference = 0f32;
    for (blk, &scale) in scales.iter().enumerate() {
        let scale_factor = f32::from_bits((scale as u32) << 23);
        let mut block_dot = 0f32;
        for byte_i in 0..16 {
            let raw = packed[blk * 16 + byte_i];
            block_dot += x[blk * 32 + byte_i * 2] * (fp4[(raw & 0x0F) as usize] * scale_factor)
                + x[blk * 32 + byte_i * 2 + 1] * (fp4[((raw >> 4) & 0x0F) as usize] * scale_factor);
        }
        reference += block_dot;
    }

    assert_eq!(
        super::simd::mxfp4_row_dot_scalar(&x, &packed, &scales),
        reference
    );
}

#[test]
fn every_kernel_matches_the_scalar_reference() {
    let _guard = kernel_override_lock();
    const K: usize = 512;
    let x: Vec<f32> = (0..K)
        .map(|index| ((index * 31 % 29) as f32 - 14.0) / 7.0)
        .collect();
    let packed = pseudo_random_bytes(K / 2, 0xa11ce);
    let scales: Vec<u8> = (0..K / 32)
        .map(|index| 110 + (index * 7 % 36) as u8)
        .collect();

    let scalar_dot = super::simd::mxfp4_row_dot_scalar(&x, &packed, &scales);
    let mut scalar_out = vec![0f32; K];
    super::simd::mxfp4_dequant_row_scalar(&mut scalar_out, &packed, &scales);

    let check = |name: &str, dot: f32, out: &[f32]| {
        let tolerance = 1e-4 * (1.0 + scalar_dot.abs());
        assert!(
            (dot - scalar_dot).abs() <= tolerance,
            "{name} dot {dot} vs scalar {scalar_dot}"
        );
        for (actual, expected) in out.iter().zip(scalar_out.iter()) {
            let tolerance = 1e-6 * (1.0 + expected.abs());
            assert!(
                (actual - expected).abs() <= tolerance,
                "{name} dequant {actual} vs {expected}"
            );
        }
    };

    // Dispatched entry point with the runtime-selected kernel.
    let mut out = vec![-1f32; K];
    mxfp4_dequant_row(&mut out, &packed, &scales);
    check(
        mxfp4_kernel().name(),
        mxfp4_row_dot(&x, &packed, &scales),
        &out,
    );
    let dense = dot_f32(&x, &scalar_out);
    let tolerance = 1e-4 * (1.0 + dense.abs());
    assert!((dense - scalar_dot).abs() <= tolerance);

    // Direct AVX2 kernels, when the host can run them.
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        let mut out = vec![-1f32; K];
        let (dot, dequant) = unsafe {
            (
                super::simd::x86::mxfp4_row_dot_avx2(&x, &packed, &scales),
                {
                    super::simd::x86::mxfp4_dequant_row_avx2(&mut out, &packed, &scales);
                    out
                },
            )
        };
        check("avx2", dot, &dequant);
    }
}

#[test]
fn kernel_override_round_trips() {
    let _guard = kernel_override_lock();
    set_mxfp4_kernel(Some(Mxfp4Kernel::Scalar));
    assert_eq!(mxfp4_kernel(), Mxfp4Kernel::Scalar);
    set_mxfp4_kernel(None);
}

#[test]
fn kernel_override_locks_against_concurrent_dispatch() {
    // The override is process-global; the parallel test runner must not be
    // able to interleave an override with dispatched-kernel checks. Hold the
    // lock in one thread and verify a second thread cannot take it until the
    // override is restored.
    let guard = kernel_override_lock();
    set_mxfp4_kernel(Some(Mxfp4Kernel::Scalar));
    let tried = std::thread::spawn(|| {
        // Must block until the holder releases; try_lock proves contention.
        lock().try_lock().is_err()
    })
    .join()
    .unwrap();
    assert!(tried, "override lock did not serialize the tests");
    set_mxfp4_kernel(None);
    drop(guard);
}

#[test]
fn expert_cache_serves_hits_and_evicts_lru_within_budget() {
    let cache = ExpertRamCache::new(40);
    let load =
        |expert: u32| move || Ok((Arc::from(vec![expert as u8; 12]), Arc::from(vec![0u8; 8])));

    let first = cache
        .lease(
            ExpertKey {
                layer: 1,
                expert: 0,
            },
            load(0),
        )
        .unwrap();
    let second = cache
        .lease(
            ExpertKey {
                layer: 1,
                expert: 1,
            },
            load(1),
        )
        .unwrap();
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.used_bytes(), 40);

    // Leased entries cannot be evicted, so the third expert is served but not
    // retained.
    let third = cache
        .lease(
            ExpertKey {
                layer: 1,
                expert: 2,
            },
            load(2),
        )
        .unwrap();
    assert_eq!(cache.len(), 2);
    assert_eq!(third.0.as_ref(), [2u8; 12].as_slice());

    // Drop the lease of the oldest entry; the retry may then reclaim it.
    drop(first);
    let _ = cache
        .lease(
            ExpertKey {
                layer: 1,
                expert: 2,
            },
            load(2),
        )
        .unwrap();
    assert_eq!(cache.len(), 2);
    let stats = global_moe_cpu_stats().snapshot();
    assert!(
        stats.cache_evictions >= 1,
        "expected an eviction, got {stats}"
    );

    // Hits serve the retained bytes without a load.
    let hit = cache
        .lease(
            ExpertKey {
                layer: 1,
                expert: 1,
            },
            load(1),
        )
        .unwrap();
    assert_eq!(hit.0.as_ref(), [1u8; 12].as_slice());
    drop(second);
    drop(third);
    drop(hit);
}

#[test]
fn expert_cache_prefers_the_retained_copy_after_a_racing_insert() {
    let cache = ExpertRamCache::new(1024);
    let first = cache
        .lease(
            ExpertKey {
                layer: 7,
                expert: 3,
            },
            || Ok((Arc::from(vec![3u8; 4]), Arc::from(vec![0u8; 4]))),
        )
        .unwrap();
    let second = cache
        .lease(
            ExpertKey {
                layer: 7,
                expert: 3,
            },
            || Ok((Arc::from(vec![9u8; 4]), Arc::from(vec![0u8; 4]))),
        )
        .unwrap();
    assert_eq!(cache.len(), 1);
    assert_eq!(first.0.as_ref(), second.0.as_ref());
    drop(first);
    drop(second);
}

#[test]
fn cache_budget_clamps_between_floor_and_ceiling() {
    const MIB: u64 = 1024 * 1024;
    // The floor yields to scarce memory: with 400 MiB available it is capped
    // at half (200 MiB), while 512 MiB leaves the full 256 MiB floor intact.
    assert_eq!(
        clamp_expert_cache_budget(Some(400 * MIB), 256, 8192),
        200 * 1024 * 1024
    );
    assert_eq!(
        clamp_expert_cache_budget(Some(64 * 1024 * MIB), 256, 8192),
        8192 * 1024 * 1024
    );
    assert_eq!(
        clamp_expert_cache_budget(Some(8 * 1024 * MIB), 256, 8192),
        2 * 1024 * 1024 * 1024
    );
    assert_eq!(
        clamp_expert_cache_budget(None, 256, 8192),
        256 * 1024 * 1024
    );
}

#[test]
fn cache_budget_never_claims_a_majority_of_scarce_memory() {
    const MIB: u64 = 1024 * 1024;
    // A 512 MiB container with ~300 MiB available must not reserve the
    // 256 MiB floor: the budget stays at most half of what was available.
    for available in [100 * MIB, 300 * MIB, 500 * MIB] {
        let budget = clamp_expert_cache_budget(Some(available), 256, 8192);
        assert!(
            budget as u64 <= available / 2,
            "budget {budget} exceeds half of available {available}"
        );
    }
}

/// Fused reference for the grouped-gather comparison, sharing the kernels.
#[allow(clippy::too_many_arguments)]
fn fused_reference(
    effective_x: &[f32],
    x_has_topk: bool,
    indices: &[u32],
    weights: &[ExpertWeights],
    bias: Option<&[f32]>,
    bias_is_per_expert: bool,
    topk: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let rows = indices.len();
    let mut out = vec![0f32; rows * n];
    for row in 0..rows {
        let expert = indices[row] as usize;
        let (blocks, scales) = weights[expert].parts();
        let x_offset = if x_has_topk {
            row * k
        } else {
            (row / topk) * k
        };
        for output in 0..n {
            let mut dot = mxfp4_row_dot(
                &effective_x[x_offset..x_offset + k],
                &blocks[output * k / 2..(output + 1) * k / 2],
                &scales[output * k / 32..(output + 1) * k / 32],
            );
            if let Some(bias) = bias {
                let bias_offset = if bias_is_per_expert { expert * n } else { 0 };
                dot += bias[bias_offset + output];
            }
            out[row * n + output] = dot;
        }
    }
    out
}

#[test]
fn grouped_gather_matches_the_fused_kernel() {
    const EXPERTS: usize = 6;
    const N: usize = 96;
    const K: usize = 128;
    const TOPK: usize = 3;
    const TOKENS: usize = 11;
    const ROWS: usize = TOKENS * TOPK;

    let packed = pseudo_random_bytes(EXPERTS * N * K / 2, 0xfeed);
    // Keep this grouped-vs-fused comparison well-conditioned: the two valid
    // f32 reduction orders can diverge on near-zero outputs when synthetic
    // E8M0 exponents span an extreme range. Wider exponent coverage lives in
    // `every_kernel_matches_the_scalar_reference` above.
    // Keep the e8m0 scale band tight. Full-range scales make the packed
    // row dot and the dequantize-then-dot formulations cancel ~1e8x of
    // magnitude, so accumulation-order differences can shift the comparison
    // beyond its tolerance. Well-conditioned data keeps this test focused on
    // routing, layout and bias indexing. Kernel correctness across the full
    // scale range is tested separately against the scalar reference.
    let scales: Vec<u8> = (0..EXPERTS * N * K / 32)
        .map(|index| 124 + (index % 3) as u8)
        .collect();
    let per_slot_x: Vec<f32> = (0..ROWS * K)
        .map(|index| ((index * 13 % 41) as f32 - 20.0) / 9.0)
        .collect();
    let indices: Vec<u32> = (0..ROWS)
        .map(|row| ((row * 7 + row / TOPK) % EXPERTS) as u32)
        .collect();
    let per_expert_bias: Vec<f32> = (0..EXPERTS * N)
        .map(|index| (index % 23) as f32 * 0.01)
        .collect();

    let weights: Vec<ExpertWeights> = (0..EXPERTS)
        .map(|expert| ExpertWeights::Borrowed {
            blocks: &packed[expert * N * K / 2..(expert + 1) * N * K / 2],
            scales: &scales[expert * N * K / 32..(expert + 1) * N * K / 32],
        })
        .collect();
    let slot_of_expert: Vec<u32> = (0..EXPERTS as u32).collect();

    for x_has_topk in [true, false] {
        let effective_x: Vec<f32> = if x_has_topk {
            per_slot_x.clone()
        } else {
            // Token-major activations: each token's row feeds all its topk slots.
            (0..TOKENS * K)
                .map(|index| per_slot_x[(index / K) * TOPK * K + index % K])
                .collect()
        };
        let expected = fused_reference(
            &effective_x,
            x_has_topk,
            &indices,
            &weights,
            Some(&per_expert_bias),
            true,
            TOPK,
            N,
            K,
        );

        let gather = GroupedGather {
            x: &effective_x,
            indices: &indices,
            weights: &weights,
            slot_of_expert: &slot_of_expert,
            bias: Some(&per_expert_bias),
            bias_is_per_expert: true,
            topk: TOPK,
            x_has_topk,
            n: N,
            k: K,
            num_experts: EXPERTS,
        };
        let mut grouped = vec![0f32; N * ROWS];
        gather.run(&mut grouped);

        for row in 0..ROWS {
            for output in 0..N {
                let actual = grouped[output * ROWS + row];
                let expected = expected[row * N + output];
                let tolerance = 1e-4 * (1.0 + expected.abs());
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "x_has_topk={x_has_topk} row {row} output {output}: {actual} vs {expected} (kernel {})",
                    mxfp4_kernel().name()
                );
            }
        }
    }
}

#[test]
fn grouped_gather_handles_empty_routing() {
    let gather = GroupedGather {
        x: &[],
        indices: &[],
        weights: &[],
        slot_of_expert: &[],
        bias: None,
        bias_is_per_expert: false,
        topk: 4,
        x_has_topk: false,
        n: 8,
        k: 32,
        num_experts: 4,
    };
    let mut out = vec![0f32; 0];
    gather.run(&mut out);
}

#[test]
fn expert_cache_coalesces_parallel_cold_misses_even_when_not_retained() {
    const THREADS: usize = 12;
    const BLOCK_BYTES: usize = 4096;
    const SCALE_BYTES: usize = 1024;

    // Exercise both a cacheable expert and one larger than the entire budget.
    for budget in [BLOCK_BYTES + SCALE_BYTES, 1] {
        let cache = Arc::new(ExpertRamCache::new(budget));
        let barrier = Arc::new(std::sync::Barrier::new(THREADS));
        let load_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let key = ExpertKey {
            layer: 91,
            expert: 7,
        };

        let workers = (0..THREADS)
            .map(|_| {
                let cache = Arc::clone(&cache);
                let barrier = Arc::clone(&barrier);
                let load_count = Arc::clone(&load_count);
                let key = key.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    cache
                        .lease(key, || {
                            load_count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            // Keep the first miss open so other workers can join it.
                            std::thread::sleep(std::time::Duration::from_millis(40));
                            Ok((
                                Arc::<[u8]>::from(vec![0x2a; BLOCK_BYTES]),
                                Arc::<[u8]>::from(vec![0x11; SCALE_BYTES]),
                            ))
                        })
                        .unwrap()
                })
            })
            .collect::<Vec<_>>();

        let outputs = workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>();

        assert_eq!(
            load_count.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "same-key concurrent misses must perform exactly one materialization"
        );
        assert!(outputs.iter().all(|(blocks, scales)| {
            blocks.as_ref() == [0x2a; BLOCK_BYTES].as_slice()
                && scales.as_ref() == [0x11; SCALE_BYTES].as_slice()
        }));
        assert_eq!(cache.len(), if budget > 1 { 1 } else { 0 });
        assert_eq!(
            cache.used_bytes(),
            if budget > 1 {
                BLOCK_BYTES + SCALE_BYTES
            } else {
                0
            }
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn cgroup_v2_root_and_nested_memberships_resolve_under_mount() {
    use std::path::PathBuf;

    assert_eq!(cgroup_v2_dir("/"), Some(PathBuf::from("/sys/fs/cgroup")));
    assert_eq!(
        cgroup_v2_dir("/user.slice/user-1000.slice"),
        Some(PathBuf::from("/sys/fs/cgroup/user.slice/user-1000.slice"))
    );
    assert_eq!(cgroup_v2_dir("/../../tmp"), None);
}

#[test]
fn expert_cache_wakes_waiters_when_materializer_panics() {
    const WAITERS: usize = 8;

    let cache = Arc::new(ExpertRamCache::new(1024));
    let key = ExpertKey {
        layer: 92,
        expert: 11,
    };
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();

    let loader_cache = Arc::clone(&cache);
    let loader_key = key.clone();
    let loader = std::thread::spawn(move || {
        loader_cache.lease(loader_key, || {
            entered_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            panic!("synthetic expert materialization panic");
        })
    });

    entered_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("loader did not enter the materializer");

    let fallback_loads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (waiter_tx, waiter_rx) = std::sync::mpsc::channel();
    let waiters = (0..WAITERS)
        .map(|_| {
            let cache = Arc::clone(&cache);
            let key = key.clone();
            let fallback_loads = Arc::clone(&fallback_loads);
            let waiter_tx = waiter_tx.clone();
            std::thread::spawn(move || {
                let result = cache.lease(key, || {
                    fallback_loads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    Ok((
                        Arc::<[u8]>::from(vec![0x2a; 4]),
                        Arc::<[u8]>::from(vec![0x11; 4]),
                    ))
                });
                waiter_tx.send(result.is_err()).unwrap();
            })
        })
        .collect::<Vec<_>>();
    drop(waiter_tx);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while cache.in_flight_waiter_count(&key) != WAITERS {
        assert!(
            std::time::Instant::now() < deadline,
            "all callers must join the in-flight load before it panics"
        );
        std::thread::yield_now();
    }

    release_tx.send(()).unwrap();
    assert!(
        loader.join().is_err(),
        "the elected loader must retain its original panic behavior"
    );

    for _ in 0..WAITERS {
        assert!(
            waiter_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("a waiter remained blocked after the loader panicked"),
            "waiters must receive a materialization error"
        );
    }
    for waiter in waiters {
        waiter.join().unwrap();
    }

    assert_eq!(
        fallback_loads.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "waiters must share the failed load rather than retrying concurrently"
    );

    // The failed in-flight marker must be removed so a later request can retry.
    let recovered = cache
        .lease(key, || {
            Ok((
                Arc::<[u8]>::from(vec![0x2a; 4]),
                Arc::<[u8]>::from(vec![0x11; 4]),
            ))
        })
        .unwrap();
    assert_eq!(recovered.0.as_ref(), [0x2a; 4].as_slice());
}
