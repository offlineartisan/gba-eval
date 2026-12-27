#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independent high-precision Python reference for gba-eval lockstep audio & video kernels.

Implements the mathematical specifications from scratch (no Rust code shared) using
exact Python floats / Decimal arithmetic and verifies that the frozen upstream Rust
oracle agrees with the mathematical definition within IEEE-754 f32/f64 rounding.
"""

import cmath
import math
import struct
import sys
from decimal import Decimal, getcontext

getcontext().prec = 50

GBA_W = 240
GBA_H = 160
GBA_PIXELS = GBA_W * GBA_H
GMSD_T = 170.0
SSIM_FLOOR = 0.15
LOGMEL_FFT_SIZE = 1024
LOGMEL_N_MEL = 40
LOGMEL_F_MIN = 80.0
LOGMEL_F_MAX_CAP = 8000.0
LOGMEL_EPS = 1e-10


class SplitMix64:
    def __init__(self, seed: int):
        self.s = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.s = (self.s + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def next_u32(self) -> int:
        return (self.next_u64() >> 32) & 0xFFFFFFFF


def make_scene_frame(frame_idx: int, variant: int) -> list[int]:
    fb = [0] * GBA_PIXELS
    rng = SplitMix64(0x123456789ABCDEF0 ^ (frame_idx << 16) ^ variant)
    scroll = frame_idx * 3
    sx = (frame_idx * 2 + 40) % (GBA_W - 24)
    sy = 60 + ((frame_idx * 5) % 40)
    for y in range(GBA_H):
        ty = y // 8
        for x in range(GBA_W):
            tx = (x + scroll) // 8
            checker = (tx ^ ty) & 1
            r = ((x + scroll) * 255 // GBA_W) & 0xFF
            g = (y * 255 // GBA_H) & 0xFF
            b = (checker * 180 + ((frame_idx * 7) & 0x3F)) & 0xFF
            if y < 16:
                r = 32
                g = 220 if x < 120 else 40
                b = 64
            if sx <= x < sx + 16 and sy <= y < sy + 16:
                r = 248
                g = 80
                b = 24
            if variant == 1:
                if sx + 4 <= x < sx + 20 and sy <= y < sy + 16:
                    r = (r + 40) & 0xFF
                    g = (g - 30) & 0xFF
                if (rng.next_u32() & 0x1F) == 0:
                    b = (b + 24) & 0xFF
            alpha = (rng.next_u32() & 0xFF) << 24
            fb[y * GBA_W + x] = alpha | (b << 16) | (g << 8) | r
    return fb


def expand5(c5: int) -> int:
    return (c5 << 3) | (c5 >> 2)


def pixel_luma_exact_f64(px: int) -> float:
    r = expand5((px & 0xFF) >> 3)
    g = expand5(((px >> 8) & 0xFF) >> 3)
    b = expand5(((px >> 16) & 0xFF) >> 3)
    return 0.299 * r + 0.587 * g + 0.114 * b


def ref_ssim_floored_f64(ref_fb: list[int], cand_fb: list[int]) -> float:
    r = [pixel_luma_exact_f64(p) for p in ref_fb]
    c = [pixel_luma_exact_f64(p) for p in cand_fb]
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    sum_defect = 0.0
    n_total = 0
    for y in range(0, GBA_H, 10):
        for x in range(0, GBA_W, 10):
            sr = sc = ssr = ssc = sxy = 0.0
            for dy in range(10):
                base = (y + dy) * GBA_W + x
                for dx in range(10):
                    rv = r[base + dx]
                    cv = c[base + dx]
                    sr += rv
                    sc += cv
                    ssr += rv * rv
                    ssc += cv * cv
                    sxy += rv * cv
            mu_r = sr / 100.0
            mu_c = sc / 100.0
            var_r = max(ssr / 100.0 - mu_r * mu_r, 0.0)
            var_c = max(ssc / 100.0 - mu_c * mu_c, 0.0)
            cov = sxy / 100.0 - mu_r * mu_c
            l = (2.0 * mu_r * mu_c + c1) / (mu_r * mu_r + mu_c * mu_c + c1)
            cs = (2.0 * cov + c2) / (var_r + var_c + c2)
            block_ssim = min(max(l * cs, 0.0), 1.0)
            block_defect = 1.0 - block_ssim
            n_total += 1
            if block_defect >= SSIM_FLOOR:
                sum_defect += block_defect
    return min(max(sum_defect / n_total, 0.0), 1.0)


def ref_luma_mae_f64(ref_fb: list[int], cand_fb: list[int]) -> float:
    total = sum(abs(pixel_luma_exact_f64(a) - pixel_luma_exact_f64(b)) for a, b in zip(ref_fb, cand_fb))
    return total / GBA_PIXELS


def ref_gradient_mag_f64(luma: list[float]) -> list[float]:
    def at(x: int, y: int) -> float:
        xc = 0 if x < 0 else (GBA_W - 1 if x >= GBA_W else x)
        yc = 0 if y < 0 else (GBA_H - 1 if y >= GBA_H else y)
        return luma[yc * GBA_W + xc]

    out = [0.0] * GBA_PIXELS
    for y in range(GBA_H):
        for x in range(GBA_W):
            gx = (
                at(x + 1, y - 1) - at(x - 1, y - 1)
                + at(x + 1, y) - at(x - 1, y)
                + at(x + 1, y + 1) - at(x - 1, y + 1)
            ) / 3.0
            gy = (
                at(x - 1, y + 1) - at(x - 1, y - 1)
                + at(x, y + 1) - at(x, y - 1)
                + at(x + 1, y + 1) - at(x + 1, y - 1)
            ) / 3.0
            out[y * GBA_W + x] = math.hypot(gx, gy)
    return out


def ref_gmsd_f64(ref_fb: list[int], cand_fb: list[int]) -> float:
    gr = ref_gradient_mag_f64([pixel_luma_exact_f64(p) for p in ref_fb])
    gc = ref_gradient_mag_f64([pixel_luma_exact_f64(p) for p in cand_fb])
    gms = [(2.0 * a * b + GMSD_T) / (a * a + b * b + GMSD_T) for a, b in zip(gr, gc)]
    mean = sum(gms) / GBA_PIXELS
    var = sum((v - mean) ** 2 for v in gms) / GBA_PIXELS
    return math.sqrt(var)


def radix2_fft(x: list[complex]) -> list[complex]:
    n = len(x)
    a = list(x)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        ang = -2.0 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        half = length // 2
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * w
                a[i + k] = u + v
                a[i + k + half] = u - v
                w *= wlen
        length <<= 1
    return a


def ref_mel_filters(audio_rate: int) -> list[list[float]]:
    n_bins = LOGMEL_FFT_SIZE // 2 + 1
    fmax = min(audio_rate / 2.0, LOGMEL_F_MAX_CAP)
    hz_to_mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    m_min = hz_to_mel(LOGMEL_F_MIN)
    m_max = hz_to_mel(fmax)
    bounds = [
        mel_to_hz(m_min + (m_max - m_min) * i / (LOGMEL_N_MEL + 1.0)) * LOGMEL_FFT_SIZE / audio_rate
        for i in range(LOGMEL_N_MEL + 2)
    ]
    filters = []
    for f in range(LOGMEL_N_MEL):
        lo, mid, hi = bounds[f], bounds[f + 1], bounds[f + 2]
        row = []
        for k in range(n_bins):
            kf = float(k)
            if kf <= lo or kf >= hi:
                w = 0.0
            elif kf <= mid:
                w = (kf - lo) / max(mid - lo, 1e-9)
            else:
                w = (hi - kf) / max(hi - mid, 1e-9)
            row.append(w)
        filters.append(row)
    return filters


def ref_rms_decimal(stereo_i16: list[int]) -> Decimal:
    if len(stereo_i16) < 2:
        return Decimal(0)
    left = [Decimal(stereo_i16[i]) for i in range(0, len(stereo_i16), 2)]
    s = sum(x * x for x in left)
    return (s / Decimal(len(left))).sqrt()


def main():
    oracle_path = sys.argv[1] if len(sys.argv) > 1 else "rattle_opt/oracle/upstream_golden.txt"
    oracle_video = {}
    oracle_audio = {}
    with open(oracle_path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("video "):
                parts = line.split()
                name = parts[1]
                vals = {}
                for p in parts[2:]:
                    if "=" in p:
                        k, v = p.split("=", 1)
                        vals[k] = v
                oracle_video[name] = vals
            elif line.startswith("audio "):
                parts = line.split()
                name = parts[1]
                vals = {}
                for p in parts[2:]:
                    if "=" in p:
                        k, v = p.split("=", 1)
                        vals[k] = v
                oracle_audio[name] = vals

    black = [0] * GBA_PIXELS
    white = [0xFFFFFFFF] * GBA_PIXELS
    corners = [0] * GBA_PIXELS
    corners[0] = 0x00FFFFFF
    corners[GBA_W - 1] = 0x00F88040
    corners[(GBA_H - 1) * GBA_W] = 0x0040F880
    corners[GBA_H * GBA_W - 1] = 0x008040F8
    scene0 = make_scene_frame(0, 0)
    scene0_cand = make_scene_frame(0, 1)

    checks = [
        ("white_vs_black", white, black),
        ("corners_vs_black", corners, black),
        ("scene0_vs_cand", scene0, scene0_cand),
    ]
    print("=== Independent f64/Decimal Reference vs Upstream f32/f64 Oracle ===")
    max_ssim_err = 0.0
    max_mae_err = 0.0
    max_gmsd_err = 0.0
    for name, a, b in checks:
        rs = ref_ssim_floored_f64(a, b)
        rm = ref_luma_mae_f64(a, b)
        rg = ref_gmsd_f64(a, b)
        os_ = float(oracle_video[name]["ssim"])
        om_ = float(oracle_video[name]["mae"])
        og_ = float(oracle_video[name]["gmsd"])
        es, em, eg = abs(rs - os_), abs(rm - om_), abs(rg - og_)
        max_ssim_err = max(max_ssim_err, es)
        max_mae_err = max(max_mae_err, em)
        max_gmsd_err = max(max_gmsd_err, eg)
        print(f"  video {name:18s}: ssim_diff={es:.3e} mae_diff={em:.3e} gmsd_diff={eg:.3e}")
        assert es < 1e-5, f"ssim mismatch on {name}: {rs} vs {os_}"
        assert em < 1e-4, f"mae mismatch on {name}: {rm} vs {om_}"
        assert eg < 1e-5, f"gmsd mismatch on {name}: {rg} vs {og_}"

    # Verify extreme_i16 RMS against 50-digit Decimal
    extreme = [-32768 if (i // 2) % 2 == 0 else 32767 for i in range(8192)]
    dec_rms = float(ref_rms_decimal(extreme))
    ora_rms = float(oracle_audio["extreme_i16"]["rms_r"])
    rms_err = abs(dec_rms - ora_rms)
    print(f"  audio extreme_i16 RMS : decimal={dec_rms:.12f} upstream={ora_rms:.12f} diff={rms_err:.3e}")
    assert rms_err < 1e-11

    # Verify mel filterbank + radix-2 FFT log-mel frame 0 on extreme_i16
    filters = ref_mel_filters(32768)
    win = [0.5 - 0.5 * math.cos(2.0 * math.pi * i / (LOGMEL_FFT_SIZE - 1)) for i in range(LOGMEL_FFT_SIZE)]
    left = [float(extreme[2 * i]) for i in range(LOGMEL_FFT_SIZE)]
    spec0 = radix2_fft([complex(left[i] * win[i], 0.0) for i in range(LOGMEL_FFT_SIZE)])
    n_bins = LOGMEL_FFT_SIZE // 2 + 1
    p0 = [z.real * z.real + z.imag * z.imag for z in spec0[:n_bins]]
    mel0 = [math.log(sum(w * p0[k] for k, w in enumerate(row)) + LOGMEL_EPS) for row in filters]
    # Frame 1 (hop = 546)
    hop = 32768 // 60
    left1 = [float(extreme[2 * (hop + i)]) for i in range(LOGMEL_FFT_SIZE)]
    spec1 = radix2_fft([complex(left1[i] * win[i], 0.0) for i in range(LOGMEL_FFT_SIZE)])
    p1 = [z.real * z.real + z.imag * z.imag for z in spec1[:n_bins]]
    mel1 = [math.log(sum(w * p1[k] for k, w in enumerate(row)) + LOGMEL_EPS) for row in filters]
    m0 = sum(mel0) / LOGMEL_N_MEL
    m1 = sum(mel1) / LOGMEL_N_MEL
    l1_ref = sum(abs((a - b) - (m0 - m1)) for a, b in zip(mel0, mel1))
    ora_l1 = float(oracle_audio["extreme_i16"]["l1_01"])
    l1_err = abs(l1_ref - ora_l1)
    print(f"  audio extreme_i16 l1  : ref={l1_ref:.12f} upstream={ora_l1:.12f} diff={l1_err:.3e}")
    assert l1_err < 1e-10

    # Report mel filterbank sparsity statistics for 32768 Hz and 65536 Hz
    for rate in (32768, 65536):
        flts = ref_mel_filters(rate)
        nnz = sum(1 for row in flts for w in row if w != 0.0)
        total = LOGMEL_N_MEL * (LOGMEL_FFT_SIZE // 2 + 1)
        max_k = max((k for row in flts for k, w in enumerate(row) if w != 0.0), default=0)
        print(f"  mel_filterbank({rate} Hz): nnz={nnz}/{total} ({100.0 * nnz / total:.2f}%), max_nonzero_bin={max_k}")

    print(f"INDEPENDENT_REF_PASS max_ssim_err={max_ssim_err:.3e} max_mae_err={max_mae_err:.3e} max_gmsd_err={max_gmsd_err:.3e}")


if __name__ == "__main__":
    main()
