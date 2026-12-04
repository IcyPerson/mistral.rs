//! Runtime kernel dispatch and MXFP4 CPU kernels.
//!
//! The AVX2 kernel turns dequantization into a single gather per eight
//! weights: the packed byte of each value is widened to an `i32` lane, the
//! low or high nibble is selected with a per-lane variable shift, and
//! `_mm256_i32gather_ps` reads the sixteen-entry FP4 LUT (one cache line).
//! Per-value work drops from a lookup table read plus multiply to roughly one
//! vector op, and the E8M0 block scale is folded into the activation factor
//! so no per-lane scale multiply is needed.
//!
//! The scalar kernel intentionally preserves the historical per-block
//! accumulation order, so it stays bit-identical to the pre-SIMD
//! implementation and serves as the correctness reference.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

/// FP4 E2M1 decoded values indexed by raw nibble.
pub const FP4_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// `2^(scale - 127)` for one E8M0 byte, matching the historical LUT encoding
/// (0 encodes as 0.0 and 255 as +inf, exactly like `DEQUANT_LUT`).
#[inline]
pub fn e8m0_scale_factor(scale: u8) -> f32 {
    f32::from_bits((scale as u32) << 23)
}

/// Inner kernels available for MXFP4 routed gathers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mxfp4Kernel {
    /// Bit-exact reference loop.
    Scalar,
    /// AVX2+FMA gather kernel (x86-64 hosts).
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

impl Mxfp4Kernel {
    /// Stable name for logs and benchmark output.
    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => "avx2",
        }
    }
}

/// Best kernel for the current host.
pub fn detect_mxfp4_kernel() -> Mxfp4Kernel {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return Mxfp4Kernel::Avx2;
        }
    }
    Mxfp4Kernel::Scalar
}

static DETECTED_KERNEL: OnceLock<Mxfp4Kernel> = OnceLock::new();
static KERNEL_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Pin the kernel selection for the whole process (`None` restores runtime
/// detection). Intended for benchmarks and A/B tests, not tuning in production.
pub fn set_mxfp4_kernel(kernel: Option<Mxfp4Kernel>) {
    let code = match kernel {
        None => 0,
        Some(Mxfp4Kernel::Scalar) => 1,
        #[cfg(target_arch = "x86_64")]
        Some(Mxfp4Kernel::Avx2) => 2,
    };
    KERNEL_OVERRIDE.store(code, Ordering::Relaxed);
}

/// Kernel used by dispatching entry points right now.
pub fn mxfp4_kernel() -> Mxfp4Kernel {
    match KERNEL_OVERRIDE.load(Ordering::Relaxed) {
        1 => Mxfp4Kernel::Scalar,
        #[cfg(target_arch = "x86_64")]
        2 => Mxfp4Kernel::Avx2,
        _ => *DETECTED_KERNEL.get_or_init(detect_mxfp4_kernel),
    }
}

/// Whether the current dispatch selection is a SIMD kernel.
pub fn mxfp4_kernel_is_simd() -> bool {
    mxfp4_kernel() != Mxfp4Kernel::Scalar
}

/// Scalar MXFP4 row dot: `x` has `k` floats, the packed row `k/2` bytes and
/// the scales row `k/32` E8M0 bytes, with `k` a multiple of 32.
///
/// Bit-identical to the historical CPU implementation, including the
/// per-block partial-sum accumulation order.
pub fn mxfp4_row_dot_scalar(x: &[f32], packed_row: &[u8], scales_row: &[u8]) -> f32 {
    debug_assert_eq!(packed_row.len() * 2, x.len());
    debug_assert_eq!(scales_row.len() * 32, x.len());
    let mut dot = 0f32;
    for (blk, &scale) in scales_row.iter().enumerate() {
        let scale_factor = e8m0_scale_factor(scale);
        let bytes = &packed_row[blk * 16..(blk + 1) * 16];
        let xs = &x[blk * 32..(blk + 1) * 32];
        let mut block_dot = 0f32;
        for byte_i in 0..16 {
            let packed = bytes[byte_i];
            block_dot += xs[byte_i * 2] * (FP4_LUT[(packed & 0x0F) as usize] * scale_factor)
                + xs[byte_i * 2 + 1] * (FP4_LUT[((packed >> 4) & 0x0F) as usize] * scale_factor);
        }
        dot += block_dot;
    }
    dot
}

/// Dequantize one packed row into `out` (`k` floats).
pub fn mxfp4_dequant_row_scalar(out: &mut [f32], packed_row: &[u8], scales_row: &[u8]) {
    debug_assert_eq!(packed_row.len() * 2, out.len());
    debug_assert_eq!(scales_row.len() * 32, out.len());
    for (blk, &scale) in scales_row.iter().enumerate() {
        let scale_factor = e8m0_scale_factor(scale);
        let bytes = &packed_row[blk * 16..(blk + 1) * 16];
        let out_block = &mut out[blk * 32..(blk + 1) * 32];
        for byte_i in 0..16 {
            let packed = bytes[byte_i];
            out_block[byte_i * 2] = FP4_LUT[(packed & 0x0F) as usize] * scale_factor;
            out_block[byte_i * 2 + 1] = FP4_LUT[((packed >> 4) & 0x0F) as usize] * scale_factor;
        }
    }
}

/// Plain f32 dot product (grouped-path inner loop).
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0f32;
    for (a, b) in a.iter().zip(b.iter()) {
        acc += a * b;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
pub mod x86 {
    use super::{e8m0_scale_factor, FP4_LUT};
    use std::arch::x86_64::*;

    /// Load four packed bytes as an `i32` lane vector.
    ///
    /// Lane `k` must address value `k`: bytes hold two values each, so every
    /// byte is duplicated into two consecutive lanes and the per-lane shift
    /// `(k & 1) * 4` then selects its low or high nibble.
    #[inline(always)]
    unsafe fn nibble_indices(bytes: &[u8], shifts: __m256i, nibble_mask: __m256i) -> __m256i {
        let word = u32::from_le_bytes(
            bytes[..4]
                .try_into()
                .expect("four packed bytes per nibble group"),
        );
        let raw = _mm_cvtsi32_si128(word as i32);
        let duplicated = _mm_unpacklo_epi8(raw, raw);
        let lanes = _mm256_cvtepu8_epi32(duplicated);
        _mm256_and_si256(_mm256_srlv_epi32(lanes, shifts), nibble_mask)
    }

    #[inline(always)]
    unsafe fn hsum_ps256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo, hi);
        let sums = _mm_add_ps(sum128, _mm_movehdup_ps(sum128));
        _mm_cvtss_f32(_mm_add_ps(sums, _mm_movehl_ps(sums, sums)))
    }

    /// AVX2 MXFP4 row dot; see the module docs for the gather formulation.
    ///
    /// # Safety
    /// Requires AVX2 and FMA, and `k` a multiple of 32.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn mxfp4_row_dot_avx2(x: &[f32], packed_row: &[u8], scales_row: &[u8]) -> f32 {
        debug_assert_eq!(packed_row.len() * 2, x.len());
        debug_assert_eq!(scales_row.len() * 32, x.len());
        let lut = FP4_LUT.as_ptr();
        let nibble_mask = _mm256_set1_epi32(15);
        let shifts = _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4);
        let mut acc = _mm256_setzero_ps();
        for (blk, &scale) in scales_row.iter().enumerate() {
            let scale = _mm256_set1_ps(e8m0_scale_factor(scale));
            let packed = &packed_row[blk * 16..(blk + 1) * 16];
            let xs = &x[blk * 32..(blk + 1) * 32];
            for group in 0..4 {
                let indices =
                    nibble_indices(&packed[group * 4..group * 4 + 4], shifts, nibble_mask);
                let weights = _mm256_i32gather_ps(lut, indices, 4);
                let activations = _mm256_mul_ps(_mm256_loadu_ps(xs.as_ptr().add(group * 8)), scale);
                acc = _mm256_fmadd_ps(weights, activations, acc);
            }
        }
        hsum_ps256(acc)
    }

    /// AVX2 dequant of one packed row into `out`.
    ///
    /// # Safety
    /// Requires AVX2 and FMA, and `k` a multiple of 32.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn mxfp4_dequant_row_avx2(out: &mut [f32], packed_row: &[u8], scales_row: &[u8]) {
        debug_assert_eq!(packed_row.len() * 2, out.len());
        debug_assert_eq!(scales_row.len() * 32, out.len());
        let lut = FP4_LUT.as_ptr();
        let nibble_mask = _mm256_set1_epi32(15);
        let shifts = _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4);
        for (blk, &scale) in scales_row.iter().enumerate() {
            let scale = _mm256_set1_ps(e8m0_scale_factor(scale));
            let packed = &packed_row[blk * 16..(blk + 1) * 16];
            let out_block = &mut out[blk * 32..(blk + 1) * 32];
            for group in 0..4 {
                let indices =
                    nibble_indices(&packed[group * 4..group * 4 + 4], shifts, nibble_mask);
                let weights = _mm256_mul_ps(_mm256_i32gather_ps(lut, indices, 4), scale);
                _mm256_storeu_ps(out_block.as_mut_ptr().add(group * 8), weights);
            }
        }
    }

    /// AVX2 f32 dot for the grouped path.
    ///
    /// Four independent accumulators keep both FMA ports busy: a single
    /// accumulator chain serializes on FMA latency (~4-5 cycles per
    /// instruction), which left most of the machine's multiply throughput
    /// idle and let the batched-matmul legacy path win decode-shaped calls.
    ///
    /// # Safety
    /// Requires AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let unrolled = a.len() & !31;
        let mut i = 0;
        while i < unrolled {
            acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i)),
                _mm256_loadu_ps(b.as_ptr().add(i)),
                acc0,
            );
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i + 8)),
                _mm256_loadu_ps(b.as_ptr().add(i + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i + 16)),
                _mm256_loadu_ps(b.as_ptr().add(i + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i + 24)),
                _mm256_loadu_ps(b.as_ptr().add(i + 24)),
                acc3,
            );
            i += 32;
        }
        let mut acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let vectored = a.len() & !7;
        while i < vectored {
            acc = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i)),
                _mm256_loadu_ps(b.as_ptr().add(i)),
                acc,
            );
            i += 8;
        }
        let mut total = hsum_ps256(acc);
        while i < a.len() {
            total += a[i] * b[i];
            i += 1;
        }
        total
    }
}

/// Dispatching MXFP4 row dot.
pub fn mxfp4_row_dot(x: &[f32], packed_row: &[u8], scales_row: &[u8]) -> f32 {
    match mxfp4_kernel() {
        #[cfg(target_arch = "x86_64")]
        Mxfp4Kernel::Avx2 => unsafe { x86::mxfp4_row_dot_avx2(x, packed_row, scales_row) },
        Mxfp4Kernel::Scalar => mxfp4_row_dot_scalar(x, packed_row, scales_row),
    }
}

/// Dispatching MXFP4 row dequantize.
pub fn mxfp4_dequant_row(out: &mut [f32], packed_row: &[u8], scales_row: &[u8]) {
    match mxfp4_kernel() {
        #[cfg(target_arch = "x86_64")]
        Mxfp4Kernel::Avx2 => unsafe { x86::mxfp4_dequant_row_avx2(out, packed_row, scales_row) },
        Mxfp4Kernel::Scalar => mxfp4_dequant_row_scalar(out, packed_row, scales_row),
    }
}

/// Dispatching f32 dot product.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    match mxfp4_kernel() {
        #[cfg(target_arch = "x86_64")]
        Mxfp4Kernel::Avx2 => unsafe { x86::dot_f32_avx2(a, b) },
        Mxfp4Kernel::Scalar => dot_f32_scalar(a, b),
    }
}
