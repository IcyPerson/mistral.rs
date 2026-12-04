//! Layer-level MoE CPU benchmark for MXFP4 routed gathers.
//!
//! Measures every metric needed to track CPU MoE work end to end:
//!
//! - cold first-call latency (TTFT proxy) and per-token decode latency
//!   (inter-token latency) with mean / p50 / p99,
//! - decode and prefill tokens/s,
//! - peak RAM (`VmHWM`) and zram usage (`/sys/block/zram0/mm_stat`) when present,
//! - CPU utilization and CPU time from `getrusage`,
//! - expert cache hit / miss / eviction, borrowed versus copied bytes and
//!   expert load latency from the process-wide MoE stats.
//!
//! Run with:
//!
//! ```bash
//! cargo run --release -p mistralrs-quant --example moe_cpu_bench -- \
//!   --experts 128 --n 2880 --k 2880 --topk 4 --prefill-tokens 512 \
//!   --decode-iterations 128
//! ```
//!
//! `--json` prints one machine-readable line for regression tracking, and
//! `--kernel scalar|avx2` pins the inner kernel for A/B runs.

use std::time::Instant;

use candle_core::{Device, Result, Tensor};
use mistralrs_quant::{MXFP4Layer, QuantMethod, MXFP4_BLOCK_SIZE};

struct Config {
    experts: usize,
    n: usize,
    k: usize,
    topk: usize,
    prefill_tokens: usize,
    decode_iterations: usize,
    json: bool,
    kernel: Option<String>,
    strided: bool,
}

fn parse_config() -> Config {
    let mut config = Config {
        experts: 32,
        n: 2048,
        k: 2048,
        topk: 4,
        prefill_tokens: 512,
        decode_iterations: 64,
        json: false,
        kernel: None,
        strided: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut value = || args.next().expect("missing flag value");
        match flag.as_str() {
            "--experts" => config.experts = value().parse().expect("usize"),
            "--n" => config.n = value().parse().expect("usize"),
            "--k" => config.k = value().parse().expect("usize"),
            "--topk" => config.topk = value().parse().expect("usize"),
            "--prefill-tokens" => config.prefill_tokens = value().parse().expect("usize"),
            "--decode-iterations" => config.decode_iterations = value().parse().expect("usize"),
            "--json" => config.json = true,
            "--kernel" => config.kernel = Some(value()),
            "--strided" => config.strided = true,
            other => panic!("unknown flag {other}"),
        }
    }
    assert!(config.experts >= 1 && config.n >= 1 && config.topk >= 1);
    config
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

fn build_layer(config: &Config) -> Result<MXFP4Layer> {
    let blocks = Tensor::from_vec(
        pseudo_random_bytes(config.experts * config.n * config.k / 2, 0x5eed_1234),
        (config.experts, config.n, config.k / 2),
        &Device::Cpu,
    )?;
    let scales = Tensor::from_vec(
        pseudo_random_bytes(
            config.experts * config.n * config.k / MXFP4_BLOCK_SIZE,
            0xfeed,
        )
        .into_iter()
        .map(|byte| 118 + byte % 20)
        .collect::<Vec<_>>(),
        (config.experts, config.n, config.k / MXFP4_BLOCK_SIZE),
        &Device::Cpu,
    )?;
    let blocks = if config.strided {
        // Strided stacks cannot be borrowed, so the benchmark exercises the
        // bounded expert cache instead of the zero-copy path.
        blocks.transpose(0, 2)?.contiguous()?.transpose(0, 2)?
    } else {
        blocks
    };
    Ok(MXFP4Layer::from_parts(blocks, scales, None))
}

fn routing(config: &Config, tokens: usize, salt: usize) -> Result<Tensor> {
    let rows = tokens * config.topk;
    let indices = (0..rows)
        .map(|row| {
            let token = row / config.topk;
            let slot = row % config.topk;
            let hash = (token as u64).wrapping_mul(2654435761)
                ^ (slot as u64).wrapping_mul(40503)
                ^ (salt as u64).wrapping_mul(0x9e37_79b9);
            ((hash >> 16) as usize % config.experts) as u32
        })
        .collect::<Vec<_>>();
    Tensor::from_vec(indices, (tokens, config.topk), &Device::Cpu)
}

fn activations(config: &Config, tokens: usize) -> Result<Tensor> {
    Tensor::from_vec(
        pseudo_random_bytes(tokens * config.k * 4, 0xacc7)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| {
                i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f32
                    / 2_147_483_648.0
            })
            .collect::<Vec<_>>(),
        (tokens, config.k),
        &Device::Cpu,
    )
}

/// High-water RSS in bytes from `/proc/self/status`.
fn peak_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    line.split_whitespace()
        .nth(1)
        .and_then(|kb| kb.parse::<u64>().ok())
        .map(|kb| kb * 1024)
}

/// `(orig_size, compressed_size)` from the zram disk, when zram is in use.
fn zram_bytes() -> Option<(u64, u64)> {
    let stat = std::fs::read_to_string("/sys/block/zram0/mm_stat").ok()?;
    let mut fields = stat.split_whitespace();
    let orig = fields.next()?.parse().ok()?;
    let compressed = fields.next()?.parse().ok()?;
    Some((orig, compressed))
}

/// `(user_seconds, system_seconds)` spent by this process when supported.
#[cfg(unix)]
fn cpu_seconds() -> Option<(f64, f64)> {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `rusage` is a plain C struct and `RUSAGE_SELF` addresses this process.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } != 0 {
        return None;
    }
    let secs = |tv: libc::timeval| tv.tv_sec as f64 + tv.tv_usec as f64 / 1e6;
    Some((secs(usage.ru_utime), secs(usage.ru_stime)))
}

/// Windows does not expose the POSIX `getrusage` interface used by this benchmark.
#[cfg(not(unix))]
fn cpu_seconds() -> Option<(f64, f64)> {
    None
}

fn percentile(mut samples: Vec<f64>, p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(f64::total_cmp);
    let index = (((samples.len() as f64) * p).ceil() as usize).saturating_sub(1);
    samples[index.min(samples.len() - 1)]
}

fn main() -> Result<()> {
    let config = parse_config();
    if !config.k.is_multiple_of(MXFP4_BLOCK_SIZE) {
        panic!("--k must be a multiple of {MXFP4_BLOCK_SIZE}");
    }

    match config.kernel.as_deref() {
        Some("scalar") => {
            mistralrs_quant::set_mxfp4_kernel(Some(mistralrs_quant::Mxfp4Kernel::Scalar))
        }
        #[cfg(target_arch = "x86_64")]
        Some("avx2") => mistralrs_quant::set_mxfp4_kernel(Some(mistralrs_quant::Mxfp4Kernel::Avx2)),
        Some(other) => panic!("unknown kernel {other}"),
        None => {}
    }

    let stats = mistralrs_quant::global_moe_cpu_stats();
    stats.reset();
    let wall_started = Instant::now();
    let cpu_start = cpu_seconds();

    // Layer construction is not measured; the cold call below is.
    let layer = build_layer(&config)?;
    let decode_x = activations(&config, 1)?;
    let prefill_x = activations(&config, config.prefill_tokens)?;
    let decode_indices = routing(&config, 1, 1)?;
    let prefill_indices = routing(&config, config.prefill_tokens, 2)?;

    // Cold first routed gather: the TTFT proxy at layer level.
    let cold_started = Instant::now();
    let cold = layer.gather_forward(&decode_x, &decode_indices)?;
    let cold_ms = cold_started.elapsed().as_secs_f64() * 1000.0;
    let cold_sum: f32 = cold.flatten_all()?.to_vec1::<f32>()?.iter().sum();
    assert!(cold_sum.is_finite());

    // Prefill throughput.
    let prefill_started = Instant::now();
    let prefill_out = layer.gather_forward(&prefill_x, &prefill_indices)?;
    let prefill_ms = prefill_started.elapsed().as_secs_f64() * 1000.0;
    let prefill_sum: f32 = prefill_out.flatten_all()?.to_vec1::<f32>()?.iter().sum();
    assert!(prefill_sum.is_finite());

    // Decode inter-token latencies over routed one-token calls.
    let mut decode_latencies_ms = Vec::with_capacity(config.decode_iterations);
    let mut decode_sum = 0f32;
    for iteration in 0..config.decode_iterations {
        let indices = if iteration == 0 {
            decode_indices.clone()
        } else {
            routing(&config, 1, 3 + iteration)?
        };
        let started = Instant::now();
        let output = layer.gather_forward(&decode_x, &indices)?;
        decode_latencies_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        decode_sum += output.flatten_all()?.to_vec1::<f32>()?[0];
    }
    assert!(decode_sum.is_finite());

    let cpu_end = cpu_seconds();
    let wall_s = wall_started.elapsed().as_secs_f64();
    let cpu_s = cpu_start
        .zip(cpu_end)
        .map(|(start, end)| (end.0 - start.0) + (end.1 - start.1));
    let cpu_utilization_pct = cpu_s.map(|seconds| 100.0 * seconds / wall_s);
    let snapshot = stats.snapshot();
    let peak_rss_mib = peak_rss_bytes().map(|b| b as f64 / (1024.0 * 1024.0));
    let zram = zram_bytes();
    let mean_itl = decode_latencies_ms.iter().sum::<f64>() / decode_latencies_ms.len() as f64;
    let decode_tok_s = 1000.0 / mean_itl;
    let prefill_tok_s = config.prefill_tokens as f64 / (prefill_ms / 1000.0);

    if config.json {
        let json = serde_json::json!({
            "kernel": mistralrs_quant::mxfp4_kernel().name(),
            "experts": config.experts,
            "n": config.n,
            "k": config.k,
            "topk": config.topk,
            "strided_stack": config.strided,
            "ttft_proxy_ms": cold_ms,
            "itl_mean_ms": mean_itl,
            "itl_p50_ms": percentile(decode_latencies_ms.clone(), 0.5),
            "itl_p99_ms": percentile(decode_latencies_ms.clone(), 0.99),
            "decode_tok_s": decode_tok_s,
            "prefill_tok_s": prefill_tok_s,
            "peak_ram_mib": peak_rss_mib,
            "zram_orig_mib": zram.map(|(orig, _)| orig as f64 / (1024.0 * 1024.0)),
            "zram_compressed_mib": zram.map(|(_, compr)| compr as f64 / (1024.0 * 1024.0)),
            "cpu_time_s": cpu_s,
            "cpu_utilization_pct": cpu_utilization_pct,
            "wall_s": wall_s,
            "cache_hits": snapshot.cache_hits,
            "cache_misses": snapshot.cache_misses,
            "cache_evictions": snapshot.cache_evictions,
            "cache_hit_rate": snapshot.cache_hit_rate,
            "bytes_borrowed_mib": snapshot.bytes_borrowed_mib,
            "bytes_copied_mib": snapshot.bytes_copied_mib,
            "expert_loads": snapshot.expert_loads,
            "expert_load_mean_us": snapshot.expert_load_mean_us,
            "expert_load_max_us": snapshot.expert_load_max_us,
            "grouped_calls": snapshot.grouped_calls,
            "gather_calls": snapshot.gather_calls,
        });
        println!("{json}");
        return Ok(());
    }

    println!("MoE CPU benchmark (MXFP4 routed gather)");
    println!(
        "  shape: experts={} n={} k={} topk={} kernel={} stack={}",
        config.experts,
        config.n,
        config.k,
        config.topk,
        mistralrs_quant::mxfp4_kernel().name(),
        if config.strided {
            "strided(cache)"
        } else {
            "contiguous(borrow)"
        }
    );
    println!("latency:");
    println!("  ttft_proxy_ms (cold first call): {cold_ms:.2}");
    println!("  itl_mean_ms: {mean_itl:.3}");
    println!(
        "  itl_p50_ms: {:.3}  itl_p99_ms: {:.3}",
        percentile(decode_latencies_ms.clone(), 0.5),
        percentile(decode_latencies_ms.clone(), 0.99)
    );
    println!("throughput:");
    println!("  decode_tok_s: {decode_tok_s:.1}");
    println!(
        "  prefill_tok_s: {prefill_tok_s:.1} ({} tokens)",
        config.prefill_tokens
    );
    println!("resources:");
    match peak_rss_mib {
        Some(rss) => println!("  peak_ram_mib (VmHWM): {rss:.1}"),
        None => println!("  peak_ram_mib: unavailable"),
    }
    match zram {
        Some((orig, compr)) => println!(
            "  zram_orig_mib: {:.1}  zram_compressed_mib: {:.1}",
            orig as f64 / (1024.0 * 1024.0),
            compr as f64 / (1024.0 * 1024.0)
        ),
        None => println!("  zram: not present"),
    }
    match (cpu_s, cpu_utilization_pct) {
        (Some(cpu_s), Some(cpu_utilization_pct)) => {
            println!("  cpu_time_s: {cpu_s:.2}  cpu_utilization_pct: {cpu_utilization_pct:.0}")
        }
        _ => println!("  cpu_time_s: unavailable on this platform"),
    }
    println!("cache & transfer:");
    println!(
        "  hits: {}  misses: {}  evictions: {}  hit_rate: {:.1}%",
        snapshot.cache_hits,
        snapshot.cache_misses,
        snapshot.cache_evictions,
        snapshot.cache_hit_rate * 100.0
    );
    println!(
        "  borrowed_mib: {:.1}  copied_mib: {:.1}",
        snapshot.bytes_borrowed_mib, snapshot.bytes_copied_mib
    );
    println!(
        "  expert_loads: {} (mean {:.1} us, max {:.1} us)",
        snapshot.expert_loads, snapshot.expert_load_mean_us, snapshot.expert_load_max_us
    );
    println!(
        "  gather_calls: {}  grouped_calls: {}  grouped_rows: {}",
        snapshot.gather_calls, snapshot.grouped_calls, snapshot.grouped_rows
    );
    Ok(())
}
