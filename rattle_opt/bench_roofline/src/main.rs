// SPDX-License-Identifier: MIT
// Fine-grained microsecond breakdown profiler for 600-frame `lockstep()` and audio sub-stages.

use std::time::Instant;
use lockstep::audio::{
    audio_threshold, log_mel_spectrogram, rms_stereo_left, score_logmel_detailed_with_ref,
    LogMelContext, LOGMEL_EPS, LOGMEL_FFT_SIZE, LOGMEL_F_MAX_CAP, LOGMEL_F_MIN, LOGMEL_N_MEL,
};
use lockstep::video::{defect_threshold_clamped, gmsd, luma_mae, ref_in_motion, ssim_floored};
use lockstep::{diff_frame, is_flat_frame, lockstep, InputReplay, Reference, GBA_H, GBA_PIXELS, GBA_W};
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
                r = 32;
                g = if x < 120 { 220 } else { 40 };
                b = 64;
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

struct PrebakedRef {
    frames: Vec<Box<[u32; GBA_PIXELS]>>,
    audio_per_frame: Vec<Vec<i16>>,
    cursor: usize,
}
impl Reference for PrebakedRef {
    fn name(&self) -> &str { "prebaked" }
    fn run_frame(&mut self) { self.cursor += 1; }
    fn set_keys(&mut self, _keys: u16) {}
    fn framebuffer(&self) -> &[u32; GBA_PIXELS] {
        &self.frames[self.cursor.saturating_sub(1) % self.frames.len()]
    }
    fn drain_audio(&mut self) -> Vec<i16> {
        self.audio_per_frame[self.cursor.saturating_sub(1) % self.audio_per_frame.len()].clone()
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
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

    let rounds = 15usize;
    let warmup = 3usize;
    let mut sink = 0.0f64;

    macro_rules! measure {
        ($label:expr, $body:expr) => {{
            let mut times = Vec::with_capacity(rounds);
            for r in 0..(warmup + rounds) {
                let t0 = Instant::now();
                let v: f64 = $body;
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += v;
                if r >= warmup { times.push(dt); }
            }
            let m = median(&mut times);
            println!("  {:38} : {:8.1} us", $label, m);
            m
        }};
    }

    println!("=== Detailed 600-Frame lockstep() Component Breakdown (Optimized Floor) ===");
    let t_total = {
        let mut times = Vec::with_capacity(rounds);
        for r in 0..(warmup + rounds) {
            let mut r_mock = PrebakedRef { frames: ref_frames.clone(), audio_per_frame: ref_audio_chunks.clone(), cursor: 0 };
            let mut c_mock = PrebakedRef { frames: cand_frames.clone(), audio_per_frame: cand_audio_chunks.clone(), cursor: 0 };
            let t0 = Instant::now();
            let out = lockstep(&mut r_mock, &mut c_mock, 600, &replay, None);
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            sink += out.result.video_score() + out.result.audio_score.unwrap_or(0.0);
            if r >= warmup { times.push(dt); }
        }
        let m = median(&mut times);
        println!("  {:38} : {:8.1} us", "lockstep() full e2e (600f)", m);
        m
    };

    let t_ssim_rc = measure!("ssim_floored(ref, cand) x600", {
        let mut a = 0.0f64;
        for f in 0..600 { a += ssim_floored(&ref_frames[f % 60], &cand_frames[f % 60]) as f64; }
        a
    });
    let t_flat = measure!("is_flat_frame(cand) x600", {
        let mut a = 0usize;
        for f in 0..600 { if is_flat_frame(&cand_frames[f % 60]) { a += 1; } }
        a as f64
    });
    let t_mae = measure!("luma_mae(ref, cand, 3%-diff) x600", {
        let mut a = 0.0f64;
        for f in 0..600 { a += luma_mae(&ref_frames[f % 60], &cand_frames[f % 60]) as f64; }
        a
    });
    let _t_mae_dense = measure!("luma_mae(prev, curr, ~100%-diff) x600", {
        let mut a = 0.0f64;
        for f in 1..=600 { a += luma_mae(&ref_frames[(f - 1) % 60], &ref_frames[f % 60]) as f64; }
        a
    });
    let t_diff = measure!("diff_frame(ref, cand) x600", {
        let mut a = 0usize;
        for f in 0..600 { a += diff_frame(&ref_frames[f % 60], &cand_frames[f % 60]); }
        a as f64
    });
    let t_mot = measure!("ref_in_motion(prev, curr) x599", {
        let mut a = 0usize;
        for f in 1..600 { if ref_in_motion(&ref_frames[(f - 1) % 60], &ref_frames[f % 60]) { a += 1; } }
        a as f64
    });
    let t_ssim_rr = measure!("ssim_floored(prev_ref, ref) x599", {
        let mut a = 0.0f64;
        for f in 1..600 { a += ssim_floored(&ref_frames[(f - 1) % 60], &ref_frames[f % 60]) as f64; }
        a
    });
    let t_copy = measure!("prev_ref_fb.copy_from_slice x600", {
        let mut prev = Box::new([0u32; GBA_PIXELS]);
        let mut a = 0u64;
        for f in 0..600 {
            prev.copy_from_slice(&*ref_frames[f % 60]);
            a += prev[f % 100] as u64;
        }
        a as f64
    });
    let t_rms = measure!("rms_stereo_left (ref+cand) x600", {
        let mut a = 0.0f64;
        for f in 0..600 {
            a += rms_stereo_left(&ref_audio_chunks[f % ref_audio_chunks.len()]);
            a += rms_stereo_left(&cand_audio_chunks[f % cand_audio_chunks.len()]);
        }
        a
    });
    let t_drain = measure!("drain_audio clone + extend x600x2", {
        let mut ra = Vec::new();
        let mut ca = Vec::new();
        for f in 0..600 {
            let r = ref_audio_chunks[f % ref_audio_chunks.len()].clone();
            let c = cand_audio_chunks[f % cand_audio_chunks.len()].clone();
            ra.extend_from_slice(&r);
            ca.extend_from_slice(&c);
        }
        (ra.len() + ca.len()) as f64
    });
    let t_ctx = measure!("LogMelContext::new(32768) x1", {
        let c = LogMelContext::new(32768);
        c.hop() as f64
    });
    let ctx = LogMelContext::new(32768);
    let t_logmel_ref = measure!("log_mel_spectrogram(ref, 600f)", {
        let (s, _) = log_mel_spectrogram(&ctx, &ref_audio_600);
        s[0][0]
    });
    let (ref_spec, ref_flags) = log_mel_spectrogram(&ctx, &ref_audio_600);
    let t_tau = measure!("audio_threshold(ref_spec)", {
        audio_threshold(&ref_spec, &ref_flags)
    });
    let tau = audio_threshold(&ref_spec, &ref_flags) as f32 as f64;
    let t_score = measure!("score_logmel_detailed_with_ref", {
        score_logmel_detailed_with_ref(&ctx, &ref_spec, &ref_flags, &cand_audio_600, tau).unwrap().mean
    });
    let t_def_th = measure!("defect_threshold_clamped(599f)", {
        let mut v: Vec<f32> = (0..599).map(|i| (i as f32) * 0.0001).collect();
        defect_threshold_clamped(&mut v) as f64
    });
    let _t_gmsd = measure!("gmsd (60 frames, standalone)", {
        let mut a = 0.0f64;
        for f in 0..60 { a += gmsd(&ref_frames[f], &cand_frames[f]) as f64; }
        a
    });

    let sum_parts = t_ssim_rc + t_flat + t_mae + t_diff + t_mot + t_ssim_rr + t_copy + t_rms + t_drain + t_ctx + t_logmel_ref + t_tau + t_score + t_def_th;
    println!("  ----------------------------------------");
    println!("  Sum of components                      : {:8.1} us (vs e2e {:.1} us, diff={:+.1} us)", sum_parts, t_total, t_total - sum_parts);

    // Sub-breakdown of log_mel_spectrogram (600 frames)
    println!("\n=== Sub-Breakdown of log_mel_spectrogram (599 STFT frames @ 32,768 Hz) ===");
    let hop = ctx.hop();
    let n_left = ref_audio_600.len().div_ceil(2);
    let n_frames = 1 + (n_left - LOGMEL_FFT_SIZE) / hop;
    let mut window = [0.0f64; LOGMEL_FFT_SIZE];
    for i in 0..LOGMEL_FFT_SIZE {
        window[i] = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (LOGMEL_FFT_SIZE as f64 - 1.0)).cos();
    }
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(LOGMEL_FFT_SIZE);
    let fft512 = planner.plan_fft_forward(LOGMEL_FFT_SIZE / 2);

    // Build sparse mel
    let n_bins = LOGMEL_FFT_SIZE / 2 + 1;
    let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel_to_hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let fmax = (32768.0f64 / 2.0).min(LOGMEL_F_MAX_CAP);
    let mmin = hz_to_mel(LOGMEL_F_MIN);
    let mmax = hz_to_mel(fmax);
    let boundaries: Vec<f64> = (0..LOGMEL_N_MEL + 2)
        .map(|i| mel_to_hz(mmin + (mmax - mmin) * i as f64 / (LOGMEL_N_MEL as f64 + 1.0)) * LOGMEL_FFT_SIZE as f64 / 32768.0)
        .collect();
    let mut bands = Vec::new();
    let mut sparse_w = Vec::new();
    let mut n_power = 0usize;
    for f in 0..LOGMEL_N_MEL {
        let (lo, mid, hi) = (boundaries[f], boundaries[f + 1], boundaries[f + 2]);
        let woff = sparse_w.len();
        let mut first = None;
        let mut last = 0;
        for k in 0..n_bins {
            let kf = k as f64;
            let w = if kf <= lo || kf >= hi { 0.0 } else if kf <= mid { (kf - lo) / (mid - lo).max(1e-9) } else { (hi - kf) / (hi - mid).max(1e-9) };
            if w != 0.0 {
                if first.is_none() { first = Some(k); }
                last = k;
                sparse_w.push(w);
            }
        }
        if let Some(ks) = first {
            bands.push((ks, woff, last - ks + 1));
            n_power = n_power.max(last + 1);
        }
    }

    let mut bufs: Vec<[Complex<f64>; LOGMEL_FFT_SIZE]> = vec![[Complex::new(0.0, 0.0); LOGMEL_FFT_SIZE]; n_frames];
    let mut scratch = vec![Complex::new(0.0, 0.0); fft.get_inplace_scratch_len()];
    let mut scratch512 = vec![Complex::new(0.0, 0.0); fft512.get_inplace_scratch_len()];

    measure!("1. Window + stereo-left RMS (599f)", {
        let mut rms_sum = 0.0;
        for f in 0..n_frames {
            let start = f * hop;
            let mut sq = 0.0;
            for i in 0..LOGMEL_FFT_SIZE {
                let s = ref_audio_600[2 * (start + i)] as f64;
                sq += s * s;
                bufs[f][i] = Complex::new(s * window[i], 0.0);
            }
            rms_sum += (sq / LOGMEL_FFT_SIZE as f64).sqrt();
        }
        rms_sum
    });
    let bufs_windowed = bufs.clone();
    measure!("2a. 1024-pt complex FFT (599f)", {
        let mut acc = 0.0;
        for f in 0..n_frames {
            bufs[f] = bufs_windowed[f];
            fft.process_with_scratch(&mut bufs[f], &mut scratch);
            acc += bufs[f][10].re;
        }
        acc
    });
    measure!("2b. 512-pt complex FFT (packed R2C base)", {
        let mut b512 = [Complex::new(0.0, 0.0); LOGMEL_FFT_SIZE / 2];
        let mut acc = 0.0;
        for f in 0..n_frames {
            for i in 0..LOGMEL_FFT_SIZE / 2 {
                b512[i] = Complex::new(bufs_windowed[f][2 * i].re, bufs_windowed[f][2 * i + 1].re);
            }
            fft512.process_with_scratch(&mut b512, &mut scratch512);
            acc += b512[10].re;
        }
        acc
    });
    let mut powers = vec![[0.0f64; 513]; n_frames];
    measure!("3. Power spectrum (n_power=251 x599f)", {
        let mut acc = 0.0;
        for f in 0..n_frames {
            for k in 0..n_power {
                powers[f][k] = bufs[f][k].norm_sqr();
            }
            acc += powers[f][10];
        }
        acc
    });
    let mut energies = vec![[0.0f64; LOGMEL_N_MEL]; n_frames];
    measure!("4. Sparse mel dot (479 nz x599f)", {
        let mut acc = 0.0;
        for f in 0..n_frames {
            for (m, &(ks, woff, len)) in bands.iter().enumerate() {
                let mut e = 0.0;
                for j in 0..len { e += sparse_w[woff + j] * powers[f][ks + j]; }
                energies[f][m] = e;
            }
            acc += energies[f][10];
        }
        acc
    });
    measure!("5. ln(e + eps) (40 x 599 = 23,960 calls)", {
        let mut acc = 0.0;
        for f in 0..n_frames {
            for m in 0..LOGMEL_N_MEL {
                acc += (energies[f][m] + LOGMEL_EPS).ln();
            }
        }
        acc
    });

    println!("(sink={sink:.3})");
}
