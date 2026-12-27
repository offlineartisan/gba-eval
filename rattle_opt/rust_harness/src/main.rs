// SPDX-License-Identifier: MIT
//! Direct Rust FFI parity verifier, oracle freezer, and pinned CPU-0 multi-arm
//! benchmark for `mechanize-work/gba-eval` (`harness/lockstep`) vs `libgba_eval_rattle.so`.

use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::Arc;
use std::time::Instant;

use lockstep::audio::{
    derive_threshold, envelope_correlation, l1_diff, log_mel_spectrogram, rms_stereo_left,
    score_logmel_detailed, LogMelContext, LOGMEL_EPS, LOGMEL_FFT_SIZE, LOGMEL_F_MAX_CAP,
    LOGMEL_F_MIN, LOGMEL_N_MEL,
};
use lockstep::video::{gmsd, luma_mae, ref_in_motion, ssim_floored};
use lockstep::{lockstep, InputReplay, Reference, GBA_H, GBA_PIXELS, GBA_W};
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use sha2::{Digest, Sha256};

const LOGMEL_N_BINS: usize = LOGMEL_FFT_SIZE / 2 + 1;

extern "C" {
    fn gba_eval_rattle_ssim_floored_base(
        ref_ptr: *const u32, ref_len: usize,
        cand_ptr: *const u32, cand_len: usize,
        r_buf_ptr: *mut f32, r_buf_len: usize,
        c_buf_ptr: *mut f32, c_buf_len: usize,
    ) -> f32;

    fn gba_eval_rattle_ssim_floored_opt(
        ref_ptr: *const u32, ref_len: usize,
        cand_ptr: *const u32, cand_len: usize,
    ) -> f32;

    fn gba_eval_rattle_luma_mae_base(
        ref_ptr: *const u32, ref_len: usize,
        cand_ptr: *const u32, cand_len: usize,
        r_buf_ptr: *mut f32, r_buf_len: usize,
        c_buf_ptr: *mut f32, c_buf_len: usize,
    ) -> f32;

    fn gba_eval_rattle_luma_mae_opt(
        ref_ptr: *const u32, ref_len: usize,
        cand_ptr: *const u32, cand_len: usize,
    ) -> f32;

    fn gba_eval_rattle_ssim_and_mae_fused_opt(
        ref_ptr: *const u32, ref_len: usize,
        cand_ptr: *const u32, cand_len: usize,
        out_metrics_ptr: *mut f32, out_metrics_len: usize,
    ) -> usize;

    fn gba_eval_rattle_gmsd_base(
        ref_ptr: *const u32, ref_len: usize,
        cand_ptr: *const u32, cand_len: usize,
        ref_luma_ptr: *mut f32, ref_luma_len: usize,
        cand_luma_ptr: *mut f32, cand_luma_len: usize,
        gr_ptr: *mut f32, gr_len: usize,
        gc_ptr: *mut f32, gc_len: usize,
        gms_ptr: *mut f32, gms_len: usize,
    ) -> f32;

    fn gba_eval_rattle_gmsd_opt(
        ref_ptr: *const u32, ref_len: usize,
        cand_ptr: *const u32, cand_len: usize,
        gms_ptr: *mut f32, gms_len: usize,
    ) -> f32;

    fn gba_eval_rattle_mel_energies_base(
        fft_re_ptr: *const f64, fft_re_len: usize,
        fft_im_ptr: *const f64, fft_im_len: usize,
        dense_ptr: *const f64, dense_len: usize,
        out_ptr: *mut f64, out_len: usize,
    );

    fn gba_eval_rattle_mel_energies_opt(
        fft_re_ptr: *const f64, fft_re_len: usize,
        fft_im_ptr: *const f64, fft_im_len: usize,
        n_power_bins: usize,
        band_k_start_ptr: *const u32, band_k_start_len: usize,
        band_w_off_ptr: *const u32, band_w_off_len: usize,
        band_len_ptr: *const u32, band_len_len: usize,
        sparse_w_ptr: *const f64, sparse_w_len: usize,
        out_ptr: *mut f64, out_len: usize,
    );

    fn gba_eval_rattle_stereo_left_rms_window_base(
        stereo_ptr: *const i16, stereo_len: usize,
        window_ptr: *const f64, window_len: usize,
        start_sample: usize,
        left_scratch_ptr: *mut f64, left_scratch_len: usize,
        out_re_ptr: *mut f64, out_re_len: usize,
    ) -> f64;

    fn gba_eval_rattle_stereo_left_rms_window_opt(
        stereo_ptr: *const i16, stereo_len: usize,
        window_ptr: *const f64, window_len: usize,
        start_sample: usize,
        out_re_ptr: *mut f64, out_re_len: usize,
    ) -> f64;

    fn gba_eval_rattle_l1_diff_base(
        a_ptr: *const f64, a_len: usize,
        b_ptr: *const f64, b_len: usize,
    ) -> f64;

    fn gba_eval_rattle_l1_diff_opt(
        a_ptr: *const f64, a_len: usize,
        b_ptr: *const f64, b_len: usize,
    ) -> f64;
}

/// Deterministic SplitMix64 PRNG matching `independent_ref.py`.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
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
                r = 32;
                g = if x < 120 { 220 } else { 40 };
                b = 64;
            }
            let sx = (frame_idx as usize * 2 + 40) % (GBA_W - 24);
            let sy = 60 + ((frame_idx as usize * 5) % 40);
            if x >= sx && x < sx + 16 && y >= sy && y < sy + 16 {
                r = 248;
                g = 80;
                b = 24;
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

struct RattleAudioPlan {
    fft: Arc<dyn Fft<f64>>,
    hop: usize,
    window: Vec<f64>,
    dense_filters: Vec<f64>,
    n_power_bins: usize,
    band_k_start: Vec<u32>,
    band_w_off: Vec<u32>,
    band_len: Vec<u32>,
    sparse_w: Vec<f64>,
}

impl RattleAudioPlan {
    fn new(audio_rate: u32) -> Self {
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(LOGMEL_FFT_SIZE);
        let hop = (audio_rate as usize / 60).max(1);
        let window: Vec<f64> = (0..LOGMEL_FFT_SIZE)
            .map(|i| {
                0.5 - 0.5
                    * (2.0 * std::f64::consts::PI * i as f64 / (LOGMEL_FFT_SIZE as f64 - 1.0)).cos()
            })
            .collect();

        let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
        let mel_to_hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
        let fmax = (audio_rate as f64 / 2.0).min(LOGMEL_F_MAX_CAP);
        let mel_min = hz_to_mel(LOGMEL_F_MIN);
        let mel_max = hz_to_mel(fmax);
        let mut boundaries = Vec::with_capacity(LOGMEL_N_MEL + 2);
        for i in 0..(LOGMEL_N_MEL + 2) {
            let m = mel_min + (mel_max - mel_min) * (i as f64) / (LOGMEL_N_MEL as f64 + 1.0);
            boundaries.push(mel_to_hz(m) * LOGMEL_FFT_SIZE as f64 / audio_rate as f64);
        }
        let mut dense_filters = vec![0.0f64; LOGMEL_N_MEL * LOGMEL_N_BINS];
        let mut band_k_start = vec![0u32; LOGMEL_N_MEL];
        let mut band_w_off = vec![0u32; LOGMEL_N_MEL];
        let mut band_len = vec![0u32; LOGMEL_N_MEL];
        let mut sparse_w = Vec::new();
        let mut max_bin = 0usize;

        for f in 0..LOGMEL_N_MEL {
            let lo = boundaries[f];
            let mid = boundaries[f + 1];
            let hi = boundaries[f + 2];
            let mut first_nz: Option<usize> = None;
            let mut last_nz: usize = 0;
            for k in 0..LOGMEL_N_BINS {
                let kf = k as f64;
                let w = if kf <= lo || kf >= hi {
                    0.0
                } else if kf <= mid {
                    (kf - lo) / (mid - lo).max(1e-9)
                } else {
                    (hi - kf) / (hi - mid).max(1e-9)
                };
                dense_filters[f * LOGMEL_N_BINS + k] = w;
                if w != 0.0 {
                    if first_nz.is_none() {
                        first_nz = Some(k);
                    }
                    last_nz = k;
                }
            }
            if let Some(ks) = first_nz {
                band_k_start[f] = ks as u32;
                band_w_off[f] = sparse_w.len() as u32;
                let len = last_nz - ks + 1;
                band_len[f] = len as u32;
                for k in ks..=last_nz {
                    sparse_w.push(dense_filters[f * LOGMEL_N_BINS + k]);
                }
                if last_nz + 1 > max_bin {
                    max_bin = last_nz + 1;
                }
            }
        }
        if sparse_w.is_empty() {
            sparse_w.push(0.0);
        }
        Self {
            fft,
            hop,
            window,
            dense_filters,
            n_power_bins: max_bin,
            band_k_start,
            band_w_off,
            band_len,
            sparse_w,
        }
    }

    fn run_spectrogram_rattle(&self, stereo_i16: &[i16], use_opt: bool) -> (Vec<[f64; LOGMEL_N_MEL]>, Vec<f64>) {
        let n_left = stereo_i16.len().div_ceil(2);
        if n_left < LOGMEL_FFT_SIZE {
            return (Vec::new(), Vec::new());
        }
        let n_frames = 1 + (n_left - LOGMEL_FFT_SIZE) / self.hop;
        let mut spec = Vec::with_capacity(n_frames);
        let mut rms_list = Vec::with_capacity(n_frames);
        let mut fft_buf = vec![Complex { re: 0.0, im: 0.0 }; LOGMEL_FFT_SIZE];
        let mut fft_scratch = vec![Complex { re: 0.0, im: 0.0 }; self.fft.get_inplace_scratch_len()];
        let mut win_re = vec![0.0f64; LOGMEL_FFT_SIZE];
        let mut left_scratch = vec![0.0f64; LOGMEL_FFT_SIZE];
        let mut fft_re = vec![0.0f64; LOGMEL_N_BINS];
        let mut fft_im = vec![0.0f64; LOGMEL_N_BINS];
        let mut energies = [0.0f64; LOGMEL_N_MEL];

        for f in 0..n_frames {
            let start = f * self.hop;
            let rms = if use_opt {
                unsafe {
                    gba_eval_rattle_stereo_left_rms_window_opt(
                        stereo_i16.as_ptr(), stereo_i16.len(),
                        self.window.as_ptr(), self.window.len(),
                        start,
                        win_re.as_mut_ptr(), win_re.len(),
                    )
                }
            } else {
                unsafe {
                    gba_eval_rattle_stereo_left_rms_window_base(
                        stereo_i16.as_ptr(), stereo_i16.len(),
                        self.window.as_ptr(), self.window.len(),
                        start,
                        left_scratch.as_mut_ptr(), left_scratch.len(),
                        win_re.as_mut_ptr(), win_re.len(),
                    )
                }
            };
            rms_list.push(rms);
            for i in 0..LOGMEL_FFT_SIZE {
                fft_buf[i] = Complex { re: win_re[i], im: 0.0 };
            }
            if use_opt {
                self.fft.process_with_scratch(&mut fft_buf, &mut fft_scratch);
            } else {
                self.fft.process(&mut fft_buf);
            }
            for k in 0..LOGMEL_N_BINS {
                fft_re[k] = fft_buf[k].re;
                fft_im[k] = fft_buf[k].im;
            }
            if use_opt {
                unsafe {
                    gba_eval_rattle_mel_energies_opt(
                        fft_re.as_ptr(), fft_re.len(),
                        fft_im.as_ptr(), fft_im.len(),
                        self.n_power_bins,
                        self.band_k_start.as_ptr(), self.band_k_start.len(),
                        self.band_w_off.as_ptr(), self.band_w_off.len(),
                        self.band_len.as_ptr(), self.band_len.len(),
                        self.sparse_w.as_ptr(), self.sparse_w.len(),
                        energies.as_mut_ptr(), energies.len(),
                    );
                }
            } else {
                unsafe {
                    gba_eval_rattle_mel_energies_base(
                        fft_re.as_ptr(), fft_re.len(),
                        fft_im.as_ptr(), fft_im.len(),
                        self.dense_filters.as_ptr(), self.dense_filters.len(),
                        energies.as_mut_ptr(), energies.len(),
                    );
                }
            }
            let mut frame = [0.0f64; LOGMEL_N_MEL];
            for m in 0..LOGMEL_N_MEL {
                frame[m] = (energies[m] + LOGMEL_EPS).ln();
            }
            spec.push(frame);
        }
        (spec, rms_list)
    }
}

fn check_ffi_parity() {
    println!("=== Direct Rust FFI Parity (lockstep vs rattle-base vs rattle-opt, 0 ULP) ===");
    let black = Box::new([0u32; GBA_PIXELS]);
    let black_alpha = Box::new([0xFF00_0000u32; GBA_PIXELS]);
    let white = Box::new([0xFFFF_FFFFu32; GBA_PIXELS]);
    let const_col = Box::new([0xAB7C_5428u32; GBA_PIXELS]);
    let mut corners = Box::new([0u32; GBA_PIXELS]);
    corners[0] = 0x00FF_FFFF;
    corners[GBA_W - 1] = 0x00F8_8040;
    corners[(GBA_H - 1) * GBA_W] = 0x0040_F880;
    corners[GBA_H * GBA_W - 1] = 0x0080_40F8;
    let scene0 = make_scene_frame(0, 0);
    let scene0_cand = make_scene_frame(0, 1);
    let scene1 = make_scene_frame(1, 0);
    let scene10 = make_scene_frame(10, 0);
    let scene10_cand = make_scene_frame(10, 1);

    let pairs: Vec<(&str, &[u32; GBA_PIXELS], &[u32; GBA_PIXELS])> = vec![
        ("black_vs_black_alpha", &black, &black_alpha),
        ("white_vs_black", &white, &black),
        ("const_vs_const", &const_col, &const_col),
        ("const_vs_white", &const_col, &white),
        ("corners_vs_black", &corners, &black),
        ("scene0_vs_cand", &scene0, &scene0_cand),
        ("scene0_vs_scene1", &scene0, &scene1),
        ("scene10_vs_cand", &scene10, &scene10_cand),
    ];

    let mut r_buf = vec![0.0f32; GBA_PIXELS];
    let mut c_buf = vec![0.0f32; GBA_PIXELS];
    let mut gr_buf = vec![0.0f32; GBA_PIXELS];
    let mut gc_buf = vec![0.0f32; GBA_PIXELS];
    let mut gms_buf = vec![0.0f32; GBA_PIXELS];

    for (name, a, b) in &pairs {
        let s_rs = ssim_floored(a, b);
        let s_base = unsafe {
            gba_eval_rattle_ssim_floored_base(
                a.as_ptr(), a.len(), b.as_ptr(), b.len(),
                r_buf.as_mut_ptr(), r_buf.len(), c_buf.as_mut_ptr(), c_buf.len(),
            )
        };
        let s_opt = unsafe {
            gba_eval_rattle_ssim_floored_opt(a.as_ptr(), a.len(), b.as_ptr(), b.len())
        };
        assert_eq!(s_rs.to_bits(), s_base.to_bits(), "ssim base mismatch on {name}: {s_rs} vs {s_base}");
        assert_eq!(s_rs.to_bits(), s_opt.to_bits(), "ssim opt mismatch on {name}: {s_rs} vs {s_opt}");

        let m_rs = luma_mae(a, b);
        let m_base = unsafe {
            gba_eval_rattle_luma_mae_base(
                a.as_ptr(), a.len(), b.as_ptr(), b.len(),
                r_buf.as_mut_ptr(), r_buf.len(), c_buf.as_mut_ptr(), c_buf.len(),
            )
        };
        let m_opt = unsafe {
            gba_eval_rattle_luma_mae_opt(a.as_ptr(), a.len(), b.as_ptr(), b.len())
        };
        assert_eq!(m_rs.to_bits(), m_base.to_bits(), "mae base mismatch on {name}: {m_rs} vs {m_base}");
        assert_eq!(m_rs.to_bits(), m_opt.to_bits(), "mae opt mismatch on {name}: {m_rs} vs {m_opt}");

        let mut fused_out = [0.0f32; 2];
        let fused_diff = unsafe {
            gba_eval_rattle_ssim_and_mae_fused_opt(
                a.as_ptr(), a.len(), b.as_ptr(), b.len(),
                fused_out.as_mut_ptr(), fused_out.len(),
            )
        };
        assert_eq!(s_rs.to_bits(), fused_out[0].to_bits(), "fused ssim mismatch on {name}");
        assert_eq!(m_rs.to_bits(), fused_out[1].to_bits(), "fused mae mismatch on {name}");
        assert_eq!(lockstep::diff_frame(a, b), fused_diff, "fused diff mismatch on {name}");

        let g_rs = gmsd(a, b);
        let g_base = unsafe {
            gba_eval_rattle_gmsd_base(
                a.as_ptr(), a.len(), b.as_ptr(), b.len(),
                r_buf.as_mut_ptr(), r_buf.len(), c_buf.as_mut_ptr(), c_buf.len(),
                gr_buf.as_mut_ptr(), gr_buf.len(), gc_buf.as_mut_ptr(), gc_buf.len(),
                gms_buf.as_mut_ptr(), gms_buf.len(),
            )
        };
        let g_opt = unsafe {
            gba_eval_rattle_gmsd_opt(
                a.as_ptr(), a.len(), b.as_ptr(), b.len(),
                gms_buf.as_mut_ptr(), gms_buf.len(),
            )
        };
        assert_eq!(g_rs.to_bits(), g_base.to_bits(), "gmsd base mismatch on {name}: {g_rs} vs {g_base}");
        assert_eq!(g_rs.to_bits(), g_opt.to_bits(), "gmsd opt mismatch on {name}: {g_rs} vs {g_opt}");
        println!("  video {name:20}: ssim=0ULP mae=0ULP gmsd=0ULP");
    }

    // Audio parity across multiple rates & edge cases
    let odd_audio: Vec<i16> = (0..4097).map(|i| ((i as i32 * 37) % 30000 - 15000) as i16).collect();
    let extreme_audio: Vec<i16> = (0..8192).map(|i| if (i / 2) % 2 == 0 { i16::MIN } else { i16::MAX }).collect();
    let chiptune_32k = make_chiptune_audio(120, 32768, 0);
    let chiptune_64k = make_chiptune_audio(30, 65536, 0);

    for (name, buf, rate) in [
        ("odd_len_32k", odd_audio.as_slice(), 32768u32),
        ("extreme_32k", extreme_audio.as_slice(), 32768u32),
        ("low_rate_160", extreme_audio.as_slice(), 160u32),
        ("chiptune_32k_120f", chiptune_32k.as_slice(), 32768u32),
        ("chiptune_64k_30f", chiptune_64k.as_slice(), 65536u32),
    ] {
        let ctx = LogMelContext::new(rate);
        let (spec_rs, _flags_rs) = log_mel_spectrogram(&ctx, buf);
        let plan = RattleAudioPlan::new(rate);
        let (spec_base, _) = plan.run_spectrogram_rattle(buf, false);
        let (spec_opt, _) = plan.run_spectrogram_rattle(buf, true);
        assert_eq!(spec_rs.len(), spec_base.len());
        assert_eq!(spec_rs.len(), spec_opt.len());
        for (fi, ((fr, fb), fo)) in spec_rs.iter().zip(spec_base.iter()).zip(spec_opt.iter()).enumerate() {
            for m in 0..LOGMEL_N_MEL {
                assert_eq!(fr[m].to_bits(), fb[m].to_bits(), "logmel base mismatch {name}[{fi}][{m}]");
                assert_eq!(fr[m].to_bits(), fo[m].to_bits(), "logmel opt mismatch {name}[{fi}][{m}]");
            }
        }
        if spec_rs.len() >= 2 {
            let d_rs = l1_diff(&spec_rs[0], &spec_rs[1]);
            let d_base = unsafe {
                gba_eval_rattle_l1_diff_base(spec_rs[0].as_ptr(), LOGMEL_N_MEL, spec_rs[1].as_ptr(), LOGMEL_N_MEL)
            };
            let d_opt = unsafe {
                gba_eval_rattle_l1_diff_opt(spec_rs[0].as_ptr(), LOGMEL_N_MEL, spec_rs[1].as_ptr(), LOGMEL_N_MEL)
            };
            assert_eq!(d_rs.to_bits(), d_base.to_bits(), "l1_diff base mismatch {name}");
            assert_eq!(d_rs.to_bits(), d_opt.to_bits(), "l1_diff opt mismatch {name}");
        }
        println!("  audio {name:20}: frames={:4} logmel=0ULP l1_diff=0ULP", spec_rs.len());
    }
    println!("FFI_PARITY_PASS: 0 ULP bit-exact across all video & audio kernels");
}

fn update_f32(h: &mut Sha256, v: f32) {
    h.update(v.to_le_bytes());
}
fn update_f64(h: &mut Sha256, v: f64) {
    h.update(v.to_le_bytes());
}

fn compute_oracle_digest(out_path: Option<&str>) -> String {
    let mut writer = out_path.map(|p| BufWriter::new(File::create(p).expect("create oracle file")));
    let mut sha = Sha256::new();

    let black = Box::new([0u32; GBA_PIXELS]);
    let black_alpha = Box::new([0xFF00_0000u32; GBA_PIXELS]);
    let white = Box::new([0xFFFF_FFFFu32; GBA_PIXELS]);
    let const_col = Box::new([0xAB7C_5428u32; GBA_PIXELS]);
    let quant5_a = make_scene_frame(3, 0);
    let mut quant5_b = quant5_a.clone();
    for (i, px) in quant5_b.iter_mut().enumerate() {
        let low = ((i as u32) & 7) | (((i as u32 * 3) & 7) << 8) | (((i as u32 * 5) & 7) << 16);
        *px = (*px & 0x00F8_F8F8) | low | (((i as u32) & 0xFF) << 24);
    }
    let mut corners = Box::new([0u32; GBA_PIXELS]);
    corners[0] = 0x00FF_FFFF;
    corners[GBA_W - 1] = 0x00F8_8040;
    corners[(GBA_H - 1) * GBA_W] = 0x0040_F880;
    corners[GBA_H * GBA_W - 1] = 0x0080_40F8;
    let scene0 = make_scene_frame(0, 0);
    let scene0_cand = make_scene_frame(0, 1);
    let scene1 = make_scene_frame(1, 0);
    let scene10 = make_scene_frame(10, 0);
    let scene10_cand = make_scene_frame(10, 1);

    let video_pairs: Vec<(&str, &[u32; GBA_PIXELS], &[u32; GBA_PIXELS])> = vec![
        ("black_vs_black_alpha", &black, &black_alpha),
        ("white_vs_black", &white, &black),
        ("const_vs_const", &const_col, &const_col),
        ("const_vs_white", &const_col, &white),
        ("quant5_invariance", &quant5_a, &quant5_b),
        ("corners_vs_black", &corners, &black),
        ("scene0_vs_cand", &scene0, &scene0_cand),
        ("scene0_vs_scene1", &scene0, &scene1),
        ("scene10_vs_cand", &scene10, &scene10_cand),
    ];

    if let Some(ref mut f) = writer {
        writeln!(f, "# VIDEO ORACLE").unwrap();
    }
    for (name, a, b) in &video_pairs {
        let s = ssim_floored(a, b);
        let m = luma_mae(a, b);
        let g = gmsd(a, b);
        let mot = ref_in_motion(a, b);
        update_f32(&mut sha, s);
        update_f32(&mut sha, m);
        update_f32(&mut sha, g);
        sha.update([mot as u8]);
        if let Some(ref mut f) = writer {
            writeln!(
                f,
                "video {name} ssim={s:.9} (0x{:08x}) mae={m:.9} (0x{:08x}) gmsd={g:.9} (0x{:08x}) motion={mot}",
                s.to_bits(), m.to_bits(), g.to_bits()
            ).unwrap();
        }
    }

    if let Some(ref mut f) = writer {
        writeln!(f, "# AUDIO ORACLE").unwrap();
    }
    let empty_audio: Vec<i16> = vec![];
    let short_audio: Vec<i16> = vec![1000, -1000, 2000, -2000];
    let silent_audio: Vec<i16> = vec![0i16; 8192];
    let odd_audio: Vec<i16> = (0..4097).map(|i| ((i as i32 * 37) % 30000 - 15000) as i16).collect();
    let extreme_audio: Vec<i16> = (0..8192).map(|i| if (i / 2) % 2 == 0 { i16::MIN } else { i16::MAX }).collect();
    let quiet_nonnull: Vec<i16> = (0..8192).map(|i| if (i / 2) % 4 < 2 { 12 } else { -12 }).collect();
    let replay_ref_32k = make_chiptune_audio(120, 32768, 0);
    let replay_cand_32k = make_chiptune_audio(120, 32768, 1);
    let replay_ref_64k = make_chiptune_audio(30, 65536, 0);
    let replay_cand_64k = make_chiptune_audio(30, 65536, 1);

    let audio_cases: Vec<(&str, &[i16], &[i16], u32)> = vec![
        ("empty", &empty_audio, &empty_audio, 32768),
        ("short", &short_audio, &short_audio, 32768),
        ("silent", &silent_audio, &silent_audio, 32768),
        ("odd_len", &odd_audio, &odd_audio, 32768),
        ("extreme_i16", &extreme_audio, &quiet_nonnull, 32768),
        ("quiet_vs_silent", &quiet_nonnull, &silent_audio, 32768),
        ("low_rate_160", &extreme_audio, &extreme_audio, 160),
        ("chiptune_32k_120f", &replay_ref_32k, &replay_cand_32k, 32768),
        ("chiptune_64k_30f", &replay_ref_64k, &replay_cand_64k, 65536),
    ];

    for (name, r_buf, c_buf, rate) in &audio_cases {
        let rms_r = rms_stereo_left(r_buf);
        let rms_c = rms_stereo_left(c_buf);
        let tau = derive_threshold(r_buf, *rate);
        let detailed = score_logmel_detailed(r_buf, c_buf, *rate, tau);
        let env = envelope_correlation(r_buf, c_buf, *rate);
        let ctx = LogMelContext::new(*rate);
        let (spec, flags) = log_mel_spectrogram(&ctx, r_buf);
        update_f64(&mut sha, rms_r);
        update_f64(&mut sha, rms_c);
        update_f64(&mut sha, tau);
        for frame in &spec {
            for &v in frame {
                update_f64(&mut sha, v);
            }
        }
        for fl in &flags {
            sha.update([fl.silent as u8, fl.null as u8]);
        }
        if let Some(ref s) = detailed {
            update_f64(&mut sha, s.mean);
            for opt in &s.per_frame {
                match opt {
                    None => sha.update([0u8]),
                    Some(v) => {
                        sha.update([1u8]);
                        update_f64(&mut sha, *v);
                    }
                }
            }
        }
        if let Some(ev) = env {
            update_f64(&mut sha, ev);
        }
        let l1_01 = if spec.len() >= 2 { l1_diff(&spec[0], &spec[1]) } else { 0.0 };
        update_f64(&mut sha, l1_01);
        if let Some(ref mut f) = writer {
            writeln!(
                f,
                "audio {name} rate={rate} n_spec={} rms_r={rms_r:.12} (0x{:016x}) tau={tau:.12} (0x{:016x}) score={:?} env={:?} l1_01={l1_01:.12}",
                spec.len(), rms_r.to_bits(), tau.to_bits(),
                detailed.as_ref().map(|s| (s.mean, format!("0x{:016x}", s.mean.to_bits()))),
                env.map(|v| (v, format!("0x{:016x}", v.to_bits()))),
            ).unwrap();
        }
    }
    let digest = format!("{:x}", sha.finalize());
    if let Some(ref mut f) = writer {
        writeln!(f, "# SHA256 {digest}").unwrap();
        f.flush().unwrap();
    }
    digest
}

fn median_us(times: &mut [f64]) -> f64 {
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = times.len();
    if n % 2 == 1 { times[n / 2] } else { 0.5 * (times[n / 2 - 1] + times[n / 2]) }
}

struct PrebakedRef {
    frames: Vec<Box<[u32; GBA_PIXELS]>>,
    audio_per_frame: Vec<Vec<i16>>,
    cursor: usize,
}

impl Reference for PrebakedRef {
    fn name(&self) -> &str { "prebaked" }
    fn run_frame(&mut self) {
        self.cursor += 1;
    }
    fn set_keys(&mut self, _keys: u16) {}
    fn framebuffer(&self) -> &[u32; GBA_PIXELS] {
        let idx = self.cursor.saturating_sub(1) % self.frames.len();
        &self.frames[idx]
    }
    fn drain_audio(&mut self) -> Vec<i16> {
        let idx = self.cursor.saturating_sub(1) % self.audio_per_frame.len();
        self.audio_per_frame[idx].clone()
    }
}

fn bench_arm(arm: &str, rounds: usize) {
    let n_video_frames = 60usize;
    let ref_frames: Vec<Box<[u32; GBA_PIXELS]>> =
        (0..n_video_frames).map(|i| make_scene_frame(i as u32, 0)).collect();
    let cand_frames: Vec<Box<[u32; GBA_PIXELS]>> =
        (0..n_video_frames).map(|i| make_scene_frame(i as u32, 1)).collect();
    let ref_audio_600 = make_chiptune_audio(600, 32768, 0);
    let cand_audio_600 = make_chiptune_audio(600, 32768, 1);
    let pairs_per_frame = 32768usize / 60;
    let ref_audio_chunks: Vec<Vec<i16>> = ref_audio_600.chunks(pairs_per_frame * 2).map(|c| c.to_vec()).collect();
    let cand_audio_chunks: Vec<Vec<i16>> = cand_audio_600.chunks(pairs_per_frame * 2).map(|c| c.to_vec()).collect();
    let replay = InputReplay::new();

    let warmup = 3;
    let mut t_ssim = Vec::with_capacity(rounds);
    let mut t_mae = Vec::with_capacity(rounds);
    let mut t_gmsd = Vec::with_capacity(rounds);
    let mut t_logmel = Vec::with_capacity(rounds);
    let mut t_audio_e2e = Vec::with_capacity(rounds);
    let mut t_lockstep = Vec::with_capacity(rounds);
    let mut sink = 0.0f64;

    let ctx = LogMelContext::new(32768);
    let plan = RattleAudioPlan::new(32768);

    // Precompute one realistic FFT output for isolated mel_energies microbenchmark?
    // Even better: measure full 600-frame log_mel_spectrogram end-to-end across all arms!
    for r in 0..(warmup + rounds) {
        match arm {
            "rust" => {
                let t0 = Instant::now();
                let mut acc = 0.0f64;
                for f in 0..600 {
                    let idx = f % n_video_frames;
                    acc += ssim_floored(&ref_frames[idx], &cand_frames[idx]) as f64;
                }
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += acc;
                if r >= warmup { t_ssim.push(dt); }

                let t0 = Instant::now();
                let mut acc = 0.0f64;
                for f in 0..600 {
                    let idx = f % n_video_frames;
                    acc += luma_mae(&ref_frames[idx], &cand_frames[idx]) as f64;
                }
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += acc;
                if r >= warmup { t_mae.push(dt); }

                let t0 = Instant::now();
                let mut acc = 0.0f64;
                for f in 0..60 {
                    let idx = f % n_video_frames;
                    acc += gmsd(&ref_frames[idx], &cand_frames[idx]) as f64;
                }
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += acc;
                if r >= warmup { t_gmsd.push(dt); }

                let t0 = Instant::now();
                let (spec, _) = log_mel_spectrogram(&ctx, &ref_audio_600);
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += spec[0][0];
                if r >= warmup { t_logmel.push(dt); }

                let t0 = Instant::now();
                let tau = derive_threshold(&ref_audio_600, 32768) as f32;
                let sc = score_logmel_detailed(&ref_audio_600, &cand_audio_600, 32768, tau as f64);
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += sc.map_or(0.0, |s| s.mean);
                if r >= warmup { t_audio_e2e.push(dt); }

                let mut r_mock = PrebakedRef {
                    frames: ref_frames.clone(),
                    audio_per_frame: ref_audio_chunks.clone(),
                    cursor: 0,
                };
                let mut c_mock = PrebakedRef {
                    frames: cand_frames.clone(),
                    audio_per_frame: cand_audio_chunks.clone(),
                    cursor: 0,
                };
                let t0 = Instant::now();
                let out = lockstep(&mut r_mock, &mut c_mock, 600, &replay, None);
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += out.result.video_score() + out.result.audio_score.unwrap_or(0.0);
                if r >= warmup { t_lockstep.push(dt); }
            }
            "rattle-base" => {
                let mut r_buf = vec![0.0f32; GBA_PIXELS];
                let mut c_buf = vec![0.0f32; GBA_PIXELS];
                let mut gr_buf = vec![0.0f32; GBA_PIXELS];
                let mut gc_buf = vec![0.0f32; GBA_PIXELS];
                let mut gms_buf = vec![0.0f32; GBA_PIXELS];

                let t0 = Instant::now();
                let mut acc = 0.0f64;
                for f in 0..600 {
                    let idx = f % n_video_frames;
                    acc += unsafe {
                        gba_eval_rattle_ssim_floored_base(
                            ref_frames[idx].as_ptr(), GBA_PIXELS,
                            cand_frames[idx].as_ptr(), GBA_PIXELS,
                            r_buf.as_mut_ptr(), GBA_PIXELS,
                            c_buf.as_mut_ptr(), GBA_PIXELS,
                        )
                    } as f64;
                }
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += acc;
                if r >= warmup { t_ssim.push(dt); }

                let t0 = Instant::now();
                let mut acc = 0.0f64;
                for f in 0..600 {
                    let idx = f % n_video_frames;
                    acc += unsafe {
                        gba_eval_rattle_luma_mae_base(
                            ref_frames[idx].as_ptr(), GBA_PIXELS,
                            cand_frames[idx].as_ptr(), GBA_PIXELS,
                            r_buf.as_mut_ptr(), GBA_PIXELS,
                            c_buf.as_mut_ptr(), GBA_PIXELS,
                        )
                    } as f64;
                }
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += acc;
                if r >= warmup { t_mae.push(dt); }

                let t0 = Instant::now();
                let mut acc = 0.0f64;
                for f in 0..60 {
                    let idx = f % n_video_frames;
                    acc += unsafe {
                        gba_eval_rattle_gmsd_base(
                            ref_frames[idx].as_ptr(), GBA_PIXELS,
                            cand_frames[idx].as_ptr(), GBA_PIXELS,
                            r_buf.as_mut_ptr(), GBA_PIXELS,
                            c_buf.as_mut_ptr(), GBA_PIXELS,
                            gr_buf.as_mut_ptr(), GBA_PIXELS,
                            gc_buf.as_mut_ptr(), GBA_PIXELS,
                            gms_buf.as_mut_ptr(), GBA_PIXELS,
                        )
                    } as f64;
                }
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += acc;
                if r >= warmup { t_gmsd.push(dt); }

                let t0 = Instant::now();
                let (spec, _) = plan.run_spectrogram_rattle(&ref_audio_600, false);
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += spec[0][0];
                if r >= warmup { t_logmel.push(dt); }
                let t0 = Instant::now();
                let mut acc = 0.0f64;
                let mut fused_out = [0.0f32; 2];
                for f in 0..600 {
                    let idx = f % n_video_frames;
                    let df = unsafe {
                        gba_eval_rattle_ssim_and_mae_fused_opt(
                            ref_frames[idx].as_ptr(), GBA_PIXELS,
                            cand_frames[idx].as_ptr(), GBA_PIXELS,
                            fused_out.as_mut_ptr(), 2,
                        )
                    };
                    acc += fused_out[0] as f64 + fused_out[1] as f64 + (df as f64) * 1e-6;
                }
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += acc;
                if r >= warmup { t_audio_e2e.push(dt); }
            }
            "rattle-opt" => {
                let mut gms_buf = vec![0.0f32; GBA_PIXELS];

                let t0 = Instant::now();
                let mut acc = 0.0f64;
                for f in 0..600 {
                    let idx = f % n_video_frames;
                    acc += unsafe {
                        gba_eval_rattle_ssim_floored_opt(
                            ref_frames[idx].as_ptr(), GBA_PIXELS,
                            cand_frames[idx].as_ptr(), GBA_PIXELS,
                        )
                    } as f64;
                }
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += acc;
                if r >= warmup { t_ssim.push(dt); }

                let t0 = Instant::now();
                let mut acc = 0.0f64;
                for f in 0..600 {
                    let idx = f % n_video_frames;
                    acc += unsafe {
                        gba_eval_rattle_luma_mae_opt(
                            ref_frames[idx].as_ptr(), GBA_PIXELS,
                            cand_frames[idx].as_ptr(), GBA_PIXELS,
                        )
                    } as f64;
                }
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += acc;
                if r >= warmup { t_mae.push(dt); }

                let t0 = Instant::now();
                let mut acc = 0.0f64;
                for f in 0..60 {
                    let idx = f % n_video_frames;
                    acc += unsafe {
                        gba_eval_rattle_gmsd_opt(
                            ref_frames[idx].as_ptr(), GBA_PIXELS,
                            cand_frames[idx].as_ptr(), GBA_PIXELS,
                            gms_buf.as_mut_ptr(), GBA_PIXELS,
                        )
                    } as f64;
                }
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += acc;
                if r >= warmup { t_gmsd.push(dt); }

                let t0 = Instant::now();
                let (spec, _) = plan.run_spectrogram_rattle(&ref_audio_600, true);
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += spec[0][0];
                if r >= warmup { t_logmel.push(dt); }
                let t0 = Instant::now();
                let mut acc = 0.0f64;
                let mut fused_out = [0.0f32; 2];
                for f in 0..600 {
                    let idx = f % n_video_frames;
                    let df = unsafe {
                        gba_eval_rattle_ssim_and_mae_fused_opt(
                            ref_frames[idx].as_ptr(), GBA_PIXELS,
                            cand_frames[idx].as_ptr(), GBA_PIXELS,
                            fused_out.as_mut_ptr(), 2,
                        )
                    };
                    acc += fused_out[0] as f64 + fused_out[1] as f64 + (df as f64) * 1e-6;
                }
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += acc;
                if r >= warmup { t_audio_e2e.push(dt); }
            }
            _ => {
                eprintln!("unknown arm: {arm}");
                std::process::exit(2);
            }
        }
    }

    println!("ARM={arm} rounds={rounds} sink={sink:.6}");
    println!("  ssim_floored_600f_us   = {:.1}", median_us(&mut t_ssim));
    println!("  luma_mae_600f_us       = {:.1}", median_us(&mut t_mae));
    println!("  gmsd_60f_us            = {:.1}", median_us(&mut t_gmsd));
    println!("  log_mel_spec_600f_us   = {:.1}", median_us(&mut t_logmel));
    if arm == "rust" {
        println!("  audio_e2e_600f_us      = {:.1}", median_us(&mut t_audio_e2e));
        println!("  lockstep_e2e_600f_us   = {:.1}", median_us(&mut t_lockstep));
    } else if arm == "rattle-opt" {
        println!("  fused_ssim_mae_600f_us = {:.1}", median_us(&mut t_audio_e2e));
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 3 && args[1] == "--freeze" {
        let digest = compute_oracle_digest(Some(&args[2]));
        println!("ORACLE_SHA256={digest}");
    } else if args.len() >= 3 && args[1] == "--verify-oracle" {
        let expected = &args[2];
        let got = compute_oracle_digest(None);
        assert_eq!(&got, expected, "ORACLE DIGEST MISMATCH: got {got} expected {expected}");
        println!("ORACLE_VERIFY_PASS SHA256={got}");
    } else if args.len() >= 2 && args[1] == "--ffi-parity" {
        check_ffi_parity();
    } else if args.len() >= 3 && args[1] == "--bench" {
        let arm = &args[2];
        let rounds = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);
        bench_arm(arm, rounds);
    } else {
        eprintln!("usage: gba_eval_rattle_harness (--freeze <path> | --verify-oracle <sha> | --ffi-parity | --bench <rust|rattle-base|rattle-opt> [rounds])");
        std::process::exit(2);
    }
}
