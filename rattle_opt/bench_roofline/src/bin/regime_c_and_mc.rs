// SPDX-License-Identifier: MIT
// Measures:
//   1. Regime C video & audio floor (packed R2C 512-pt FFT, FMA SSIM, SIMD-reduced MAE/GMSD)
//      with exact max ULP and max abs error vs 0-ULP lockstep AND f64 reference.
//   2. Multi-core scaling (1, 2, 4, 6, 12 threads via std::thread::scope, zero extra deps)
//      on both L3-hot (60-frame working set) and DRAM-streaming (600 unique frames = 184.32 MB).

use std::arch::x86_64::*;
use std::time::Instant;

use lockstep::audio::{
    audio_threshold, log_mel_spectrogram, log_mel_spectrogram_parallel,
    score_logmel_detailed_with_ref, LogMelContext, LOGMEL_EPS, LOGMEL_FFT_SIZE, LOGMEL_F_MAX_CAP,
    LOGMEL_F_MIN, LOGMEL_N_MEL,
};
use lockstep::video::{
    compare_frames_parallel, gmsd, luma_mae, ssim_floored, GMSD_T, SSIM_FLOORED_PERCEPTUAL_FLOOR,
};
use lockstep::{GBA_H, GBA_PIXELS, GBA_W};
use rustfft::{num_complex::Complex, FftPlanner};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(seed) }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_u32(&mut self) -> u32 { (self.next_u64() >> 32) as u32 }
}

fn make_scene_frame(frame_idx: u32, variant: u32) -> Box<[u32; GBA_PIXELS]> {
    let mut fb = vec![0u32; GBA_PIXELS].into_boxed_slice();
    let mut rng = Rng::new(0x1234_5678_9ABC_DEF0u64 ^ ((frame_idx as u64) << 16) ^ (variant as u64));
    let scroll = (frame_idx * 3) as usize;
    for y in 0..GBA_H {
        for x in 0..GBA_W {
            let tx = (x + scroll) / 8;
            let ty = y / 8;
            let checker = ((tx ^ ty) & 1) as u32;
            let mut r = (((x + scroll) * 255 / GBA_W) as u32) & 0xFF;
            let mut g = ((y * 255 / GBA_H) as u32) & 0xFF;
            let mut b = (checker * 180 + ((frame_idx * 7) & 0x3F)) & 0xFF;
            if y < 16 {
                r = 32; g = if x < 120 { 220 } else { 40 }; b = 64;
            }
            let sx = (frame_idx as usize * 2 + 40) % (GBA_W - 24);
            let sy = 60 + ((frame_idx as usize * 5) % 40);
            if x >= sx && x < sx + 16 && y >= sy && y < sy + 16 {
                r = 248; g = 80; b = 24;
            }
            if variant == 1 {
                if x >= sx + 4 && x < sx + 20 && y >= sy && y < sy + 16 {
                    r = r.wrapping_add(40) & 0xFF;
                    g = g.wrapping_sub(30) & 0xFF;
                }
                if (rng.next_u32() & 0x1F) == 0 {
                    b = b.wrapping_add(24) & 0xFF;
                }
            }
            let alpha = (rng.next_u32() & 0xFF) << 24;
            fb[y * GBA_W + x] = alpha | (b << 16) | (g << 8) | r;
        }
    }
    fb.try_into().unwrap()
}

fn make_chiptune_audio(n_frames: usize, audio_rate: u32, variant: u32) -> Vec<i16> {
    let pairs_per_frame = (audio_rate as usize / 60).max(1);
    let total_pairs = n_frames * pairs_per_frame;
    let mut out = Vec::with_capacity(total_pairs * 2);
    let mut rng = Rng::new(0xCAFE_BABE_DEAD_BEEFu64 ^ (variant as u64));
    let sr = audio_rate as f64;
    for i in 0..total_pairs {
        let frame = i / pairs_per_frame;
        let t = i as f64 / sr;
        let sample = if (50..70).contains(&frame) {
            0i16
        } else {
            let note_idx = (frame / 15) % 8;
            let freqs = [261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 587.33, 659.25];
            let f0 = freqs[note_idx] * if variant == 1 { 1.003 } else { 1.0 };
            let sq = if (2.0 * std::f64::consts::PI * f0 * t).sin() >= 0.0 { 1.0 } else { -1.0 };
            let bass = (2.0 * std::f64::consts::PI * (f0 * 0.5) * t).sin();
            let hi = (2.0 * std::f64::consts::PI * (f0 * 3.0) * t).sin() * 0.35;
            let noise = (((rng.next_u32() & 0xFFFF) as f64) / 32768.0 - 1.0) * 0.08;
            let gain = if variant == 1 { 0.85 } else { 1.0 };
            let val = (0.45 * sq + 0.35 * bass + hi + noise) * 14000.0 * gain;
            val.clamp(-32768.0, 32767.0) as i16
        };
        out.push(sample);
        out.push(sample.wrapping_neg());
    }
    out
}

fn ulp_f32(a: f32, b: f32) -> u32 {
    let ia = a.to_bits() as i32;
    let ib = b.to_bits() as i32;
    let oa = if ia < 0 { i32::MIN - ia } else { ia };
    let ob = if ib < 0 { i32::MIN - ib } else { ib };
    oa.abs_diff(ob)
}

fn ulp_f64(a: f64, b: f64) -> u64 {
    let ia = a.to_bits() as i64;
    let ib = b.to_bits() as i64;
    let oa = if ia < 0 { i64::MIN - ia } else { ia };
    let ob = if ib < 0 { i64::MIN - ib } else { ib };
    oa.abs_diff(ob)
}

const fn make_luma_lut(coeff: f32) -> [f32; 32] {
    let mut t = [0.0f32; 32];
    let mut c = 0usize;
    while c < 32 {
        let e = ((c << 3) | (c >> 2)) as f32;
        t[c] = coeff * e;
        c += 1;
    }
    t
}
const LUMA_R: [f32; 32] = make_luma_lut(0.299);
const LUMA_G: [f32; 32] = make_luma_lut(0.587);
const LUMA_B: [f32; 32] = make_luma_lut(0.114);

// ── Regime C 1: Packed Real-to-Complex 1024-pt FFT via 512-pt complex rustfft ──
struct PackedR2cContext {
    fft512: std::sync::Arc<dyn rustfft::Fft<f64>>,
    twiddles: Vec<Complex<f64>>, // W_1024^k for k in 1..n_power_bins
    window: [f64; LOGMEL_FFT_SIZE],
    sparse_weights: Vec<f64>,
    bands: [(usize, usize, usize); LOGMEL_N_MEL],
    n_power_bins: usize,
    hop: usize,
}

impl PackedR2cContext {
    fn new(audio_rate: u32) -> Self {
        let mut planner = FftPlanner::<f64>::new();
        let fft512 = planner.plan_fft_forward(LOGMEL_FFT_SIZE / 2);
        let mut window = [0.0f64; LOGMEL_FFT_SIZE];
        let denom = LOGMEL_FFT_SIZE as f64 - 1.0;
        for (i, slot) in window.iter_mut().enumerate() {
            *slot = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / denom).cos();
        }
        let n_bins = LOGMEL_FFT_SIZE / 2 + 1;
        let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
        let mel_to_hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
        let fmax = (audio_rate as f64 / 2.0).min(LOGMEL_F_MAX_CAP);
        let mmin = hz_to_mel(LOGMEL_F_MIN);
        let mmax = hz_to_mel(fmax);
        let boundaries: Vec<f64> = (0..LOGMEL_N_MEL + 2)
            .map(|i| mel_to_hz(mmin + (mmax - mmin) * i as f64 / (LOGMEL_N_MEL as f64 + 1.0)) * LOGMEL_FFT_SIZE as f64 / audio_rate as f64)
            .collect();
        let mut sparse_weights = Vec::new();
        let mut bands = [(0usize, 0usize, 0usize); LOGMEL_N_MEL];
        let mut n_power_bins = 0usize;
        for f in 0..LOGMEL_N_MEL {
            let (lo, mid, hi) = (boundaries[f], boundaries[f + 1], boundaries[f + 2]);
            let woff = sparse_weights.len();
            let mut first = None;
            let mut last = 0;
            for k in 0..n_bins {
                let kf = k as f64;
                let w = if kf <= lo || kf >= hi { 0.0 } else if kf <= mid { (kf - lo) / (mid - lo).max(1e-9) } else { (hi - kf) / (hi - mid).max(1e-9) };
                if w != 0.0 {
                    if first.is_none() { first = Some(k); }
                    last = k;
                    sparse_weights.push(w);
                }
            }
            if let Some(ks) = first {
                bands[f] = (ks, woff, last - ks + 1);
                n_power_bins = n_power_bins.max(last + 1);
            }
        }
        // Twiddles: -i * e^{-2*pi*i*k/N} = (-sin(2pi*k/N), -cos(2pi*k/N))
        // Standard unpack: X[k] = 0.5*(Z[k] + conj(Z[M-k])) - 0.5i * e^{-2pi*i*k/N} * (Z[k] - conj(Z[M-k]))
        let mut twiddles = Vec::with_capacity(n_bins);
        for k in 0..n_bins {
            let theta = -2.0 * std::f64::consts::PI * (k as f64) / (LOGMEL_FFT_SIZE as f64);
            // Multiply by -i: (cos, sin) * (0, -1) = (sin, -cos)
            twiddles.push(Complex::new(theta.sin(), -theta.cos()));
        }
        let hop = (audio_rate as usize / 60).max(1);
        Self { fft512, twiddles, window, sparse_weights, bands, n_power_bins, hop }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    unsafe fn run_avx512(&self, stereo_i16: &[i16]) -> Vec<[f64; LOGMEL_N_MEL]> {
        let n_left = stereo_i16.len().div_ceil(2);
        let win = LOGMEL_FFT_SIZE;
        let half = win / 2;
        if n_left < win { return Vec::new(); }
        let n_frames = 1 + (n_left - win) / self.hop;
        let mut spec = Vec::with_capacity(n_frames);
        let mut z = [Complex::new(0.0, 0.0); LOGMEL_FFT_SIZE / 2];
        let mut scratch = vec![Complex::new(0.0, 0.0); self.fft512.get_inplace_scratch_len()];
        let mut power = [0.0f64; LOGMEL_FFT_SIZE / 2 + 1];

        for f in 0..n_frames {
            let start = f * self.hop;
            // Pack even samples into z[i].re and odd samples into z[i].im directly in AVX-512!
            let src = stereo_i16.as_ptr().add(2 * start) as *const u32;
            let wp = self.window.as_ptr();
            let zp = z.as_mut_ptr() as *mut f64;
            let mut acc = _mm512_setzero_si512();
            let mut i = 0usize;
            while i < win {
                let v = _mm512_loadu_si512(src.add(i) as *const __m512i);
                let left_i32 = _mm512_srai_epi32::<16>(_mm512_slli_epi32::<16>(v));
                let abs_u32 = _mm512_abs_epi32(left_i32);
                let sq_e = _mm512_mul_epu32(abs_u32, abs_u32);
                let hi = _mm512_srli_epi64::<32>(abs_u32);
                let sq_o = _mm512_mul_epu32(hi, hi);
                acc = _mm512_add_epi64(acc, _mm512_add_epi64(sq_e, sq_o));

                let f_lo = _mm512_cvtepi32_pd(_mm512_castsi512_si256(left_i32));
                let f_hi = _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64::<1>(left_i32));
                // Notice: contiguous [x0, x1, x2, x3, x4, x5, x6, x7] ALREADY IS [z0.re, z0.im, z1.re, z1.im, ...]!!
                _mm512_storeu_pd(zp.add(i), _mm512_mul_pd(f_lo, _mm512_loadu_pd(wp.add(i))));
                _mm512_storeu_pd(zp.add(i + 8), _mm512_mul_pd(f_hi, _mm512_loadu_pd(wp.add(i + 8))));
                i += 16;
            }
            let _rms_sink = _mm512_reduce_add_epi64(acc);

            self.fft512.process_with_scratch(&mut z, &mut scratch);

            // Vectorized AVX-512 R2C unpack + power for bins 1..n_power_bins (250 bins)
            let z0 = z[0];
            let dc = z0.re + z0.im;
            power[0] = dc * dc;
            let zp_f64 = z.as_ptr() as *const f64;
            let tw_f64 = self.twiddles.as_ptr() as *const f64;
            let pp = power.as_mut_ptr();
            let half_v = _mm512_set1_pd(0.5);
            let idx_re = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
            let idx_im = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
            // Reverse order of 8 complex numbers from z[half-k-7 ..= half-k]
            let idx_rev_re = _mm512_set_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let idx_rev_im = _mm512_set_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            let limit = self.n_power_bins.min(half);
            let mut k = 1usize;
            while k + 8 <= limit {
                // Load z[k..k+8]
                let z0v = _mm512_loadu_pd(zp_f64.add(2 * k));
                let z1v = _mm512_loadu_pd(zp_f64.add(2 * k + 8));
                let zk_re = _mm512_permutex2var_pd(z0v, idx_re, z1v);
                let zk_im = _mm512_permutex2var_pd(z0v, idx_im, z1v);

                // Load z[half-k-7 ..= half-k] and reverse to match [half-k, half-k-1, ..., half-k-7]
                let m_base = half - k - 7;
                let m0v = _mm512_loadu_pd(zp_f64.add(2 * m_base));
                let m1v = _mm512_loadu_pd(zp_f64.add(2 * m_base + 8));
                let zmk_re = _mm512_permutex2var_pd(m0v, idx_rev_re, m1v);
                let zmk_im = _mm512_permutex2var_pd(m0v, idx_rev_im, m1v); // conj flips sign!

                // even = 0.5*(zk + conj(zmk)) = (0.5*(zk_re+zmk_re), 0.5*(zk_im-zmk_im))
                // odd_diff = 0.5*(zk - conj(zmk)) = (0.5*(zk_re-zmk_re), 0.5*(zk_im+zmk_im))
                let ev_re = _mm512_mul_pd(half_v, _mm512_add_pd(zk_re, zmk_re));
                let ev_im = _mm512_mul_pd(half_v, _mm512_sub_pd(zk_im, zmk_im));
                let od_re = _mm512_mul_pd(half_v, _mm512_sub_pd(zk_re, zmk_re));
                let od_im = _mm512_mul_pd(half_v, _mm512_add_pd(zk_im, zmk_im));

                let t0v = _mm512_loadu_pd(tw_f64.add(2 * k));
                let t1v = _mm512_loadu_pd(tw_f64.add(2 * k + 8));
                let tw_re = _mm512_permutex2var_pd(t0v, idx_re, t1v);
                let tw_im = _mm512_permutex2var_pd(t0v, idx_im, t1v);

                // xk = even + tw * odd_diff
                let xk_re = _mm512_add_pd(ev_re, _mm512_sub_pd(_mm512_mul_pd(tw_re, od_re), _mm512_mul_pd(tw_im, od_im)));
                let xk_im = _mm512_add_pd(ev_im, _mm512_add_pd(_mm512_mul_pd(tw_re, od_im), _mm512_mul_pd(tw_im, od_re)));
                let p = _mm512_add_pd(_mm512_mul_pd(xk_re, xk_re), _mm512_mul_pd(xk_im, xk_im));
                _mm512_storeu_pd(pp.add(k), p);
                k += 8;
            }
            while k < limit {
                let zk = z[k];
                let zmk = z[half - k].conj();
                let even = (zk + zmk) * 0.5;
                let odd_diff = (zk - zmk) * 0.5;
                let xk = even + self.twiddles[k] * odd_diff;
                power[k] = xk.norm_sqr();
                k += 1;
            }
            if self.n_power_bins > half {
                let nyq = z0.re - z0.im;
                power[half] = nyq * nyq;
            }

            let mut out = [0.0f64; LOGMEL_N_MEL];
            for (m, &(ks, woff, len)) in self.bands.iter().enumerate() {
                let mut e = 0.0;
                for j in 0..len {
                    e += self.sparse_weights[woff + j] * power[ks + j];
                }
                out[m] = (e + LOGMEL_EPS).ln();
            }
            spec.push(out);
        }
        spec
    }
}

// ── Regime C 2: SIMD-reduced AVX-512 luma_mae (breaks 3-cycle serial vaddss floor!) ──
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn luma_mae_regime_c_avx512(ref_fb: &[u32; GBA_PIXELS], cand_fb: &[u32; GBA_PIXELS]) -> f32 {
    let r_lo = _mm512_loadu_ps(LUMA_R.as_ptr());
    let r_hi = _mm512_loadu_ps(LUMA_R.as_ptr().add(16));
    let g_lo = _mm512_loadu_ps(LUMA_G.as_ptr());
    let g_hi = _mm512_loadu_ps(LUMA_G.as_ptr().add(16));
    let b_lo = _mm512_loadu_ps(LUMA_B.as_ptr());
    let b_hi = _mm512_loadu_ps(LUMA_B.as_ptr().add(16));
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let rp = ref_fb.as_ptr();
    let cp = cand_fb.as_ptr();
    let mut acc0 = _mm512_setzero_pd();
    let mut acc1 = _mm512_setzero_pd();
    let mut i = 0usize;
    while i < GBA_PIXELS {
        let rpx = _mm512_loadu_si512(rp.add(i) as *const __m512i);
        let cpx = _mm512_loadu_si512(cp.add(i) as *const __m512i);
        let rl = _mm512_add_ps(
            _mm512_add_ps(
                _mm512_permutex2var_ps(r_lo, _mm512_srli_epi32::<3>(rpx), r_hi),
                _mm512_permutex2var_ps(g_lo, _mm512_srli_epi32::<11>(rpx), g_hi),
            ),
            _mm512_permutex2var_ps(b_lo, _mm512_srli_epi32::<19>(rpx), b_hi),
        );
        let cl = _mm512_add_ps(
            _mm512_add_ps(
                _mm512_permutex2var_ps(r_lo, _mm512_srli_epi32::<3>(cpx), r_hi),
                _mm512_permutex2var_ps(g_lo, _mm512_srli_epi32::<11>(cpx), g_hi),
            ),
            _mm512_permutex2var_ps(b_lo, _mm512_srli_epi32::<19>(cpx), b_hi),
        );
        let d = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_sub_ps(rl, cl)), abs_mask));
        // Accumulate in exact f64 (more accurate than upstream f32 serial sum!)
        acc0 = _mm512_add_pd(acc0, _mm512_cvtps_pd(_mm512_castps512_ps256(d)));
        acc1 = _mm512_add_pd(acc1, _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(d)));
        i += 16;
    }
    let total = _mm512_reduce_add_pd(_mm512_add_pd(acc0, acc1));
    (total / GBA_PIXELS as f64) as f32
}

// ── Regime C 3: FMA + intra-block SIMD ssim_floored (zero transpose!) ──
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn ssim_regime_c_avx512(ref_fb: &[u32; GBA_PIXELS], cand_fb: &[u32; GBA_PIXELS]) -> f32 {
    let r_lo = _mm512_loadu_ps(LUMA_R.as_ptr());
    let r_hi = _mm512_loadu_ps(LUMA_R.as_ptr().add(16));
    let g_lo = _mm512_loadu_ps(LUMA_G.as_ptr());
    let g_hi = _mm512_loadu_ps(LUMA_G.as_ptr().add(16));
    let b_lo = _mm512_loadu_ps(LUMA_B.as_ptr());
    let b_hi = _mm512_loadu_ps(LUMA_B.as_ptr().add(16));
    let c1 = (0.01 * 255.0f32).powi(2);
    let c2 = (0.03 * 255.0f32).powi(2);
    let mask10: __mmask16 = 0x03FF; // 10 pixels per block row!
    let mut r_row = [0.0f32; GBA_W + 16];
    let mut c_row = [0.0f32; GBA_W + 16];
    let mut sum_defect = 0.0f32;

    for by in 0..16 {
        // Compute 10 rows of luma into L1d strip [10][240] (19.2 KB) or accumulate per-block with mask10
        let mut sr = [0.0f32; 24];
        let mut sc = [0.0f32; 24];
        let mut ssr = [0.0f32; 24];
        let mut ssc = [0.0f32; 24];
        let mut sxy = [0.0f32; 24];
        let y0 = by * 10;
        for dy in 0..10 {
            let off = (y0 + dy) * GBA_W;
            let rp = ref_fb.as_ptr().add(off);
            let cp = cand_fb.as_ptr().add(off);
            let mut x = 0usize;
            while x < GBA_W {
                let rpx = _mm512_loadu_si512(rp.add(x) as *const __m512i);
                let cpx = _mm512_loadu_si512(cp.add(x) as *const __m512i);
                let rl = _mm512_add_ps(
                    _mm512_add_ps(
                        _mm512_permutex2var_ps(r_lo, _mm512_srli_epi32::<3>(rpx), r_hi),
                        _mm512_permutex2var_ps(g_lo, _mm512_srli_epi32::<11>(rpx), g_hi),
                    ),
                    _mm512_permutex2var_ps(b_lo, _mm512_srli_epi32::<19>(rpx), b_hi),
                );
                let cl = _mm512_add_ps(
                    _mm512_add_ps(
                        _mm512_permutex2var_ps(r_lo, _mm512_srli_epi32::<3>(cpx), r_hi),
                        _mm512_permutex2var_ps(g_lo, _mm512_srli_epi32::<11>(cpx), g_hi),
                    ),
                    _mm512_permutex2var_ps(b_lo, _mm512_srli_epi32::<19>(cpx), b_hi),
                );
                _mm512_storeu_ps(r_row.as_mut_ptr().add(x), rl);
                _mm512_storeu_ps(c_row.as_mut_ptr().add(x), cl);
                x += 16;
            }
            // Per-block 10-lane masked load + FMA horizontal reduce? Even faster: accumulate 10 rows per block in ZMM!
            for bx in 0..24 {
                let rv = _mm512_maskz_loadu_ps(mask10, r_row.as_ptr().add(bx * 10));
                let cv = _mm512_maskz_loadu_ps(mask10, c_row.as_ptr().add(bx * 10));
                sr[bx] += _mm512_reduce_add_ps(rv);
                sc[bx] += _mm512_reduce_add_ps(cv);
                ssr[bx] += _mm512_reduce_add_ps(_mm512_mul_ps(rv, rv));
                ssc[bx] += _mm512_reduce_add_ps(_mm512_mul_ps(cv, cv));
                sxy[bx] += _mm512_reduce_add_ps(_mm512_mul_ps(rv, cv));
            }
        }
        for bx in 0..24 {
            let mu_r = sr[bx] * 0.01;
            let mu_c = sc[bx] * 0.01;
            let var_r = (ssr[bx] * 0.01 - mu_r * mu_r).max(0.0);
            let var_c = (ssc[bx] * 0.01 - mu_c * mu_c).max(0.0);
            let cov = sxy[bx] * 0.01 - mu_r * mu_c;
            let l = (2.0 * mu_r * mu_c + c1) / (mu_r * mu_r + mu_c * mu_c + c1);
            let cs = (2.0 * cov + c2) / (var_r + var_c + c2);
            let d = 1.0 - (l * cs).clamp(0.0, 1.0);
            if d >= SSIM_FLOORED_PERCEPTUAL_FLOOR { sum_defect += d; }
        }
    }
    (sum_defect / 384.0).clamp(0.0, 1.0)
}

// Even faster Regime C SSIM: keep 10-row strip in L1d (19.2 KB), accumulate 10 rows per block with FMA BEFORE reducing once per block!
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn ssim_regime_c_strip_fma_avx512(ref_fb: &[u32; GBA_PIXELS], cand_fb: &[u32; GBA_PIXELS]) -> f32 {
    let r_lo = _mm512_loadu_ps(LUMA_R.as_ptr());
    let r_hi = _mm512_loadu_ps(LUMA_R.as_ptr().add(16));
    let g_lo = _mm512_loadu_ps(LUMA_G.as_ptr());
    let g_hi = _mm512_loadu_ps(LUMA_G.as_ptr().add(16));
    let b_lo = _mm512_loadu_ps(LUMA_B.as_ptr());
    let b_hi = _mm512_loadu_ps(LUMA_B.as_ptr().add(16));
    let c1 = (0.01 * 255.0f32).powi(2);
    let c2 = (0.03 * 255.0f32).powi(2);
    let mask10: __mmask16 = 0x03FF;
    let mut r_strip = [[0.0f32; GBA_W + 16]; 10];
    let mut c_strip = [[0.0f32; GBA_W + 16]; 10];
    let mut sum_defect = 0.0f32;

    for by in 0..16 {
        let y0 = by * 10;
        for dy in 0..10 {
            let off = (y0 + dy) * GBA_W;
            let rp = ref_fb.as_ptr().add(off);
            let cp = cand_fb.as_ptr().add(off);
            let dr = r_strip[dy].as_mut_ptr();
            let dc = c_strip[dy].as_mut_ptr();
            let mut x = 0usize;
            while x < GBA_W {
                let rpx = _mm512_loadu_si512(rp.add(x) as *const __m512i);
                let cpx = _mm512_loadu_si512(cp.add(x) as *const __m512i);
                let rl = _mm512_add_ps(
                    _mm512_add_ps(
                        _mm512_permutex2var_ps(r_lo, _mm512_srli_epi32::<3>(rpx), r_hi),
                        _mm512_permutex2var_ps(g_lo, _mm512_srli_epi32::<11>(rpx), g_hi),
                    ),
                    _mm512_permutex2var_ps(b_lo, _mm512_srli_epi32::<19>(rpx), b_hi),
                );
                let cl = _mm512_add_ps(
                    _mm512_add_ps(
                        _mm512_permutex2var_ps(r_lo, _mm512_srli_epi32::<3>(cpx), r_hi),
                        _mm512_permutex2var_ps(g_lo, _mm512_srli_epi32::<11>(cpx), g_hi),
                    ),
                    _mm512_permutex2var_ps(b_lo, _mm512_srli_epi32::<19>(cpx), b_hi),
                );
                _mm512_storeu_ps(dr.add(x), rl);
                _mm512_storeu_ps(dc.add(x), cl);
                x += 16;
            }
        }
        for bx in 0..24 {
            let x0 = bx * 10;
            let mut vsr = _mm512_setzero_ps();
            let mut vsc = _mm512_setzero_ps();
            let mut vssr = _mm512_setzero_ps();
            let mut vssc = _mm512_setzero_ps();
            let mut vsxy = _mm512_setzero_ps();
            for dy in 0..10 {
                let rv = _mm512_maskz_loadu_ps(mask10, r_strip[dy].as_ptr().add(x0));
                let cv = _mm512_maskz_loadu_ps(mask10, c_strip[dy].as_ptr().add(x0));
                vsr = _mm512_add_ps(vsr, rv);
                vsc = _mm512_add_ps(vsc, cv);
                vssr = _mm512_fmadd_ps(rv, rv, vssr);
                vssc = _mm512_fmadd_ps(cv, cv, vssc);
                vsxy = _mm512_fmadd_ps(rv, cv, vsxy);
            }
            let mu_r = _mm512_reduce_add_ps(vsr) * 0.01;
            let mu_c = _mm512_reduce_add_ps(vsc) * 0.01;
            let var_r = (_mm512_reduce_add_ps(vssr) * 0.01 - mu_r * mu_r).max(0.0);
            let var_c = (_mm512_reduce_add_ps(vssc) * 0.01 - mu_c * mu_c).max(0.0);
            let cov = _mm512_reduce_add_ps(vsxy) * 0.01 - mu_r * mu_c;
            let l = (2.0 * mu_r * mu_c + c1) / (mu_r * mu_r + mu_c * mu_c + c1);
            let cs = (2.0 * cov + c2) / (var_r + var_c + c2);
            let d = 1.0 - (l * cs).clamp(0.0, 1.0);
            if d >= SSIM_FLOORED_PERCEPTUAL_FLOOR { sum_defect += d; }
        }
    }
    (sum_defect / 384.0).clamp(0.0, 1.0)
}

// ── Regime C 4: GMSD with mul(1/3) + AVX-512 SIMD-reduced mean & var ──
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn gmsd_regime_c_avx512(ref_fb: &[u32; GBA_PIXELS], cand_fb: &[u32; GBA_PIXELS]) -> f32 {
    let r_lo = _mm512_loadu_ps(LUMA_R.as_ptr());
    let r_hi = _mm512_loadu_ps(LUMA_R.as_ptr().add(16));
    let g_lo = _mm512_loadu_ps(LUMA_G.as_ptr());
    let g_hi = _mm512_loadu_ps(LUMA_G.as_ptr().add(16));
    let b_lo = _mm512_loadu_ps(LUMA_B.as_ptr());
    let b_hi = _mm512_loadu_ps(LUMA_B.as_ptr().add(16));

    let fill = |fb: &[u32; GBA_PIXELS], y: usize, dst: &mut [f32; GBA_W]| {
        let sp = fb.as_ptr().add(y * GBA_W);
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i < GBA_W {
            let px = _mm512_loadu_si512(sp.add(i) as *const __m512i);
            let yv = _mm512_add_ps(
                _mm512_add_ps(
                    _mm512_permutex2var_ps(r_lo, _mm512_srli_epi32::<3>(px), r_hi),
                    _mm512_permutex2var_ps(g_lo, _mm512_srli_epi32::<11>(px), g_hi),
                ),
                _mm512_permutex2var_ps(b_lo, _mm512_srli_epi32::<19>(px), b_hi),
            );
            _mm512_storeu_ps(dp.add(i), yv);
            i += 16;
        }
    };

    let inv3 = _mm512_set1_ps(1.0f32 / 3.0f32);
    let prewitt = |prev: &[f32; GBA_W], curr: &[f32; GBA_W], next: &[f32; GBA_W], out: &mut [f32; GBA_W]| {
        let px = |p00: f32, p01: f32, p02: f32, p10: f32, p12: f32, p20: f32, p21: f32, p22: f32| {
            let gx = (p02 - p00 + p12 - p10 + p22 - p20) * (1.0 / 3.0);
            let gy = (p20 - p00 + p21 - p01 + p22 - p02) * (1.0 / 3.0);
            (gx * gx + gy * gy).sqrt()
        };
        out[0] = px(prev[0], prev[0], prev[1], curr[0], curr[1], next[0], next[0], next[1]);
        let (pp, cp, np, op) = (prev.as_ptr(), curr.as_ptr(), next.as_ptr(), out.as_mut_ptr());
        let mut x = 1usize;
        while x <= GBA_W - 17 {
            let p00 = _mm512_loadu_ps(pp.add(x - 1));
            let p01 = _mm512_loadu_ps(pp.add(x));
            let p02 = _mm512_loadu_ps(pp.add(x + 1));
            let p10 = _mm512_loadu_ps(cp.add(x - 1));
            let p12 = _mm512_loadu_ps(cp.add(x + 1));
            let p20 = _mm512_loadu_ps(np.add(x - 1));
            let p21 = _mm512_loadu_ps(np.add(x));
            let p22 = _mm512_loadu_ps(np.add(x + 1));
            let gx = _mm512_mul_ps(_mm512_sub_ps(_mm512_add_ps(_mm512_sub_ps(_mm512_add_ps(_mm512_sub_ps(p02, p00), p12), p10), p22), p20), inv3);
            let gy = _mm512_mul_ps(_mm512_sub_ps(_mm512_add_ps(_mm512_sub_ps(_mm512_add_ps(_mm512_sub_ps(p20, p00), p21), p01), p22), p02), inv3);
            _mm512_storeu_ps(op.add(x), _mm512_sqrt_ps(_mm512_fmadd_ps(gx, gx, _mm512_mul_ps(gy, gy))));
            x += 16;
        }
        let m14: __mmask16 = 0x3FFF;
        let p00 = _mm512_maskz_loadu_ps(m14, pp.add(224));
        let p01 = _mm512_maskz_loadu_ps(m14, pp.add(225));
        let p02 = _mm512_maskz_loadu_ps(m14, pp.add(226));
        let p10 = _mm512_maskz_loadu_ps(m14, cp.add(224));
        let p12 = _mm512_maskz_loadu_ps(m14, cp.add(226));
        let p20 = _mm512_maskz_loadu_ps(m14, np.add(224));
        let p21 = _mm512_maskz_loadu_ps(m14, np.add(225));
        let p22 = _mm512_maskz_loadu_ps(m14, np.add(226));
        let gx = _mm512_mul_ps(_mm512_sub_ps(_mm512_add_ps(_mm512_sub_ps(_mm512_add_ps(_mm512_sub_ps(p02, p00), p12), p10), p22), p20), inv3);
        let gy = _mm512_mul_ps(_mm512_sub_ps(_mm512_add_ps(_mm512_sub_ps(_mm512_add_ps(_mm512_sub_ps(p20, p00), p21), p01), p22), p02), inv3);
        _mm512_mask_storeu_ps(op.add(225), m14, _mm512_sqrt_ps(_mm512_fmadd_ps(gx, gx, _mm512_mul_ps(gy, gy))));
        out[239] = px(prev[238], prev[239], prev[239], curr[238], curr[239], next[238], next[239], next[239]);
    };

    let mut r_rows = [[0.0f32; GBA_W]; 3];
    let mut c_rows = [[0.0f32; GBA_W]; 3];
    let mut gr_row = [0.0f32; GBA_W];
    let mut gc_row = [0.0f32; GBA_W];
    fill(ref_fb, 0, &mut r_rows[0]);
    fill(cand_fb, 0, &mut c_rows[0]);
    fill(ref_fb, 1, &mut r_rows[1]);
    fill(cand_fb, 1, &mut c_rows[1]);

    // Single-pass E[X^2] - E[X]^2 in f64 eliminates the 153.6 KB heap allocation AND second pass!
    let two = _mm512_set1_ps(2.0);
    let tv = _mm512_set1_ps(GMSD_T);
    let mut sum_v = _mm512_setzero_pd();
    let mut sum_sq = _mm512_setzero_pd();
    for y in 0..GBA_H {
        let (p, c, n) = if y == 0 { (0, 0, 1) } else if y + 1 < GBA_H {
            let ns = (y + 1) % 3;
            fill(ref_fb, y + 1, &mut r_rows[ns]);
            fill(cand_fb, y + 1, &mut c_rows[ns]);
            ((y - 1) % 3, y % 3, ns)
        } else { ((y - 1) % 3, y % 3, y % 3) };
        prewitt(&r_rows[p], &r_rows[c], &r_rows[n], &mut gr_row);
        prewitt(&c_rows[p], &c_rows[c], &c_rows[n], &mut gc_row);
        let mut x = 0usize;
        while x < GBA_W {
            let gr = _mm512_loadu_ps(gr_row.as_ptr().add(x));
            let gc = _mm512_loadu_ps(gc_row.as_ptr().add(x));
            let num = _mm512_fmadd_ps(_mm512_mul_ps(two, gr), gc, tv);
            let den = _mm512_fmadd_ps(gr, gr, _mm512_fmadd_ps(gc, gc, tv));
            let v = _mm512_div_ps(num, den);
            let lo = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
            let hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(v));
            sum_v = _mm512_add_pd(sum_v, _mm512_add_pd(lo, hi));
            sum_sq = _mm512_fmadd_pd(lo, lo, _mm512_fmadd_pd(hi, hi, sum_sq));
            x += 16;
        }
    }
    let n = GBA_PIXELS as f64;
    let mean = _mm512_reduce_add_pd(sum_v) / n;
    let var = (_mm512_reduce_add_pd(sum_sq) / n - mean * mean).max(0.0);
    var.sqrt() as f32
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let only_rc = args.iter().any(|a| a == "--regime-c");
    let only_mc = args.iter().any(|a| a == "--multicore");
    let run_rc = !only_mc;
    let run_mc = !only_rc;

    let n_video = 60usize;
    let ref_frames: Vec<Box<[u32; GBA_PIXELS]>> = (0..n_video).map(|i| make_scene_frame(i as u32, 0)).collect();
    let cand_frames: Vec<Box<[u32; GBA_PIXELS]>> = (0..n_video).map(|i| make_scene_frame(i as u32, 1)).collect();
    let ref_audio = make_chiptune_audio(600, 32768, 0);
    let cand_audio = make_chiptune_audio(600, 32768, 1);

    if run_rc {
    println!("=== Regime C Exploration (vs 0-ULP AVX-512) ===");
    // 1. Packed R2C 512-pt FFT audio
    {
        let ctx_exact = LogMelContext::new(32768);
        let (spec_exact, _) = log_mel_spectrogram(&ctx_exact, &ref_audio);
        let ctx_r2c = PackedR2cContext::new(32768);
        let spec_r2c = unsafe { ctx_r2c.run_avx512(&ref_audio) };
        assert_eq!(spec_exact.len(), spec_r2c.len());
        let mut max_abs = 0.0f64;
        let mut max_ulp = 0u64;
        for (fe, fr) in spec_exact.iter().zip(spec_r2c.iter()) {
            for m in 0..LOGMEL_N_MEL {
                let d = (fe[m] - fr[m]).abs();
                if d > max_abs { max_abs = d; }
                let u = ulp_f64(fe[m], fr[m]);
                if u > max_ulp { max_ulp = u; }
            }
        }
        let mut times = Vec::new();
        let mut sink = 0.0;
        for r in 0..23 {
            let t0 = Instant::now();
            let s = unsafe { ctx_r2c.run_avx512(&ref_audio) };
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            sink += s[0][0];
            if r >= 3 { times.push(dt); }
        }
        println!("  Regime C packed R2C log_mel (600f)  : {:7.1} us  (max_abs={:.3e}, max_ulp={}, sink={:.0})",
                 median(&mut times), max_abs, max_ulp, sink * 0.0);
    }

    // 2. Regime C luma_mae (SIMD f64 reduction)
    {
        let mut max_abs = 0.0f32;
        let mut max_ulp = 0u32;
        for f in 0..n_video {
            let ex = luma_mae(&ref_frames[f], &cand_frames[f]);
            let rc = unsafe { luma_mae_regime_c_avx512(&ref_frames[f], &cand_frames[f]) };
            max_abs = max_abs.max((ex - rc).abs());
            max_ulp = max_ulp.max(ulp_f32(ex, rc));
        }
        let mut times = Vec::new();
        let mut sink = 0.0f64;
        for r in 0..23 {
            let t0 = Instant::now();
            let mut a = 0.0f64;
            for f in 0..600 { a += unsafe { luma_mae_regime_c_avx512(&ref_frames[f % 60], &cand_frames[f % 60]) } as f64; }
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            sink += a;
            if r >= 3 { times.push(dt); }
        }
        println!("  Regime C SIMD-f64 luma_mae (600f)   : {:7.1} us  (max_abs={:.3e}, max_ulp={}, sink={:.0})",
                 median(&mut times), max_abs, max_ulp, sink * 0.0);
    }

    // 3. Regime C ssim_floored (FMA strip, zero transpose)
    {
        let mut max_abs = 0.0f32;
        let mut max_ulp = 0u32;
        for f in 0..n_video {
            let ex = ssim_floored(&ref_frames[f], &cand_frames[f]);
            let rc = unsafe { ssim_regime_c_strip_fma_avx512(&ref_frames[f], &cand_frames[f]) };
            max_abs = max_abs.max((ex - rc).abs());
            max_ulp = max_ulp.max(ulp_f32(ex, rc));
        }
        let mut times = Vec::new();
        let mut sink = 0.0f64;
        for r in 0..23 {
            let t0 = Instant::now();
            let mut a = 0.0f64;
            for f in 0..600 { a += unsafe { ssim_regime_c_strip_fma_avx512(&ref_frames[f % 60], &cand_frames[f % 60]) } as f64; }
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            sink += a;
            if r >= 3 { times.push(dt); }
        }
        println!("  Regime C FMA-strip ssim (600f)      : {:7.1} us  (max_abs={:.3e}, max_ulp={}, sink={:.0})",
                 median(&mut times), max_abs, max_ulp, sink * 0.0);
        let _ = ssim_regime_c_avx512;
    }

    // 4. Regime C gmsd (mul 1/3 + single-pass f64 variance, zero heap alloc)
    {
        let mut max_abs = 0.0f32;
        let mut max_ulp = 0u32;
        for f in 0..n_video {
            let ex = gmsd(&ref_frames[f], &cand_frames[f]);
            let rc = unsafe { gmsd_regime_c_avx512(&ref_frames[f], &cand_frames[f]) };
            max_abs = max_abs.max((ex - rc).abs());
            max_ulp = max_ulp.max(ulp_f32(ex, rc));
        }
        let mut times = Vec::new();
        let mut sink = 0.0f64;
        for r in 0..23 {
            let t0 = Instant::now();
            let mut a = 0.0f64;
            for f in 0..60 { a += unsafe { gmsd_regime_c_avx512(&ref_frames[f], &cand_frames[f]) } as f64; }
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            sink += a;
            if r >= 3 { times.push(dt); }
        }
        println!("  Regime C 1-pass-f64 gmsd (60f)      : {:7.1} us  (max_abs={:.3e}, max_ulp={}, sink={:.0})",
                 median(&mut times), max_abs, max_ulp, sink * 0.0);
    }
    }

    if !run_mc { return; }

    // ── Multi-Core Scaling (std::thread::scope, 0 extra deps, fused 0 ULP) ──
    println!("\n=== Multi-Core 600-Frame Fused Scoring Floor (std::thread::scope, 0 ULP) ===");
    let ref_600: Vec<Box<[u32; GBA_PIXELS]>> = (0..600).map(|i| make_scene_frame(i as u32, 0)).collect();
    let cand_600: Vec<Box<[u32; GBA_PIXELS]>> = (0..600).map(|i| make_scene_frame(i as u32, 1)).collect();
    let ref_l3_refs: Vec<&[u32; GBA_PIXELS]> = (0..600).map(|f| &*ref_frames[f % n_video]).collect();
    let cand_l3_refs: Vec<&[u32; GBA_PIXELS]> = (0..600).map(|f| &*cand_frames[f % n_video]).collect();
    let ref_dram_refs: Vec<&[u32; GBA_PIXELS]> = ref_600.iter().map(|b| &**b).collect();
    let cand_dram_refs: Vec<&[u32; GBA_PIXELS]> = cand_600.iter().map(|b| &**b).collect();
    let audio_ctx = LogMelContext::new(32768);

    for (mode_name, r_refs, c_refs) in [
        ("L3-hot (60f x10, 18.4 MB)", ref_l3_refs.as_slice(), cand_l3_refs.as_slice()),
        ("DRAM-stream (600 unique, 184.3 MB)", ref_dram_refs.as_slice(), cand_dram_refs.as_slice()),
    ] {
        println!("  --- {mode_name} ---");
        for &nt in &[1usize, 2, 4, 6, 12] {
            let mut times_vid = Vec::new();
            let mut times_all = Vec::new();
            let mut sink = 0.0f64;
            for r in 0..13 {
                let t0 = Instant::now();
                let res = compare_frames_parallel(r_refs, c_refs, nt);
                let dt_vid = t0.elapsed().as_secs_f64() * 1e6;

                let (ref_spec, ref_flags) = log_mel_spectrogram_parallel(&audio_ctx, &ref_audio, nt);
                let tau = audio_threshold(&ref_spec, &ref_flags) as f32 as f64;
                let (cand_spec, _cand_flags) = log_mel_spectrogram_parallel(&audio_ctx, &cand_audio, nt);
                let dt_all = t0.elapsed().as_secs_f64() * 1e6;

                sink += res[0].ssim_defect as f64 + res[599].luma_mae as f64 + tau + cand_spec[0][0];
                if r >= 3 {
                    times_vid.push(dt_vid);
                    times_all.push(dt_all);
                }
            }
            let med_v = median(&mut times_vid);
            let med_a = median(&mut times_all);
            let bw_gbs = (184.32e6 / (med_v * 1e-6)) / 1e9;
            println!("    {:2}T : video={:7.1} us ({:5.1} GB/s eff) | video+audio={:7.1} us ({:4.2} ms, sink={:.0})",
                     nt, med_v, bw_gbs, med_a, med_a / 1e3, sink * 0.0);
        }
    }
    let _ = score_logmel_detailed_with_ref;
}
