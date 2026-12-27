# True Hardware Performance Floor — `mechanize-work/gba-eval` (`harness/lockstep`)

> **Scope & License Boundary:** Strictly MIT-licensed `harness/lockstep/` (`LICENSE-MIT`, `harness/LICENSE`). GPL-3.0 `reference/` and `third_party/mesen/` were never read, linked, or modified. `$RATTLE_DSP/proofs/` is untouched.
>
> **Verification Boundary:** Rattle proofs (`#![total]`, `proved = True`, `0` axioms) cover the x86-64 Linux kernels under `rattle_opt/` (`dsp_core`, `base`, `opt`, and the `avx512` verdict binary). The native Rust floor implementation on branch `perf/lockstep-audio-video-floor` is verified empirically by `0 ULP` frozen-oracle checks, direct Rust-to-Rattle FFI parity, independent `f64`/`Decimal` reference comparison, unit tests, `clippy -D warnings`, and 12/12 planted-bug checks — it is never called "formally verified".

---

## 1. Host Topology & Measured Zen 4 Hardware Roofline

Measured on **AMD Ryzen 9 7900X3D** (12 physical cores / 24 threads across 2 CCDs: CCD0 has **96 MiB 3D V-Cache L3**, 1 MiB L2/core, 32 KiB L1d/core; CCD1 has 32 MiB L3; AVX2 + FMA + AVX-512 + AVX-512 VNNI) using [`bench_roofline/roofline.c`](bench_roofline/roofline.c) (`gcc -O3 -march=native -pthread`, `clock_gettime(CLOCK_MONOTONIC_RAW)` + `rdtscp`, pinned to CPU 0 via `taskset -c 0`).

- **Nominal TSC rate:** `4.392 GHz`
- **Measured effective boost clock (16× dependent `add`, CPU 0):** **`4.95 – 5.11 GHz`** (nominal single-core boost `5.05–5.11 GHz` under sustained load)
- **Rust toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)`, `--release` (`opt-level = 3, lto = true, codegen-units = 1, panic = "abort"`)

### 1.1 Memory Hierarchy Bandwidth (Single Pinned Core CPU 0, AVX-512)

| Memory Tier (Working Set) | Seq Read (GB/s) | Seq Write (GB/s) | Seq R+W (GB/s) | 2-Stream Read (GB/s) |
|---|---:|---:|---:|---:|
| **L1d** (`16 KiB`) | `261.8` | `163.6` | `321.0` | `252.9` |
| **L2** (`512 KiB`) | `149.6` | `136.4` | `150.3` | `152.7` |
| **L3 (3D V-Cache)** (`32 MiB`) | `116.4` | `127.2` | `123.9` | `119.9` |
| **DRAM (DDR5, 1T)** (`256 MiB`) | `46.3 – 49.9` | `32.4` | `36.9 – 38.4` | `48.2 – 50.7` |

### 1.2 Multi-Core DRAM Read Bandwidth (`256 MiB` split across physical cores)

| Threads | Measured DRAM Read (GB/s) | Scaling vs 1T | Theoretical 184.32 MB Read Floor |
|---:|---:|---:|---:|
| `1T` | `49.7` | `1.00×` | `3.71 ms` |
| `2T` | `69.9` | `1.41×` | `2.64 ms` |
| `4T` | `73.2` | `1.47×` | `2.52 ms` |
| `6T` | `76.2` | `1.53×` | `2.42 ms` |
| **`12T`** | **`92.8`** | **`1.87×`** | **`1.99 ms`** |

### 1.3 LUT / Luma Micro-Roofline (`38,400 px` = 1 GBA Frame = `153.6 KiB` Read, `153.6 KiB` Write)

| Kernel / Mechanism | Latency / Time per Frame | Throughput | Notes |
|---|---:|---:|---|
| Pointer-chase latency `128 B` (L1d) | `1.00 ns/load` | — | ~5 cyc L1d hit |
| Pointer-chase latency `128 KiB` (L2) | `2.57 ns/load` | — | ~13 cyc L2 hit |
| Scalar `3×128 B` LUT (L1d) | `21.26 µs/frame` | `1.81 Gpx/s` | 3 dependent loads + 2 FP adds/px |
| Scalar `1×128 KiB` packed RGB555 LUT (L2) | `16.86 µs/frame` | `2.28 Gpx/s` | 1 L2 load/px |
| AVX-512 `vpgatherdd` (`128 KiB` L2) | `17.00 µs/frame` | `2.26 Gpx/s` | Zen 4 gather is cracked to scalar loads |
| AVX2 bit-arithmetic luma (`0 ULP`) | `4.68 µs/frame` | `8.20 Gpx/s` | Zero LUT loads, `cvtdq2ps` + `vmulps` + `vaddps` |
| AVX-512 bit-arithmetic luma (`0 ULP`) | `4.11 µs/frame` | `9.35 Gpx/s` | 16 px/iter bit-extract + exact FP |
| **AVX-512 `vpermi2ps` in-register 32-entry LUT (`0 ULP`)** | **`3.59 µs/frame`** | **`10.69 Gpx/s`** | **6 ZMM LUT regs, 0 memory LUT traffic, `85.6 GB/s` R+W** |
| **Proved Rattle AVX-512 `asm fn` (`vpermi2d`, `0 ULP`)** | **`3.35 – 3.72 µs/frame`** | **`10.32 – 11.46 Gpx/s`** | **`//avx512:gba_eval_avx512` (`4.02–4.47 ms` / 1200f)** |

### 1.4 Single-Core Peak Compute Throughput (CPU 0)

| Operation | Measured Peak (GFLOP/s) | Microarchitectural Note |
|---|---:|---|
| AVX2 `f32x8` FMA | `156.1` | 2× 256-bit FMA pipes × 8 lanes × 2 ops × ~5.0 GHz |
| AVX2 `f64x4` FMA | `77.8` | 2× 256-bit FMA pipes × 4 lanes × 2 ops × ~5.0 GHz |
| AVX-512 `f32x16` FMA | `154.8` | Zen 4 double-pumps 512-bit across 256-bit pipes (same peak FLOP/s, half front-end µops) |
| AVX-512 `f64x8` FMA | `77.3` | Double-pumped 256-bit FMA pipes |
| AVX-512 `f32x16` ADD | `78.0` | 2× 256-bit FP ADD pipes (3-cycle scalar `vaddss` latency) |

---

## 2. Exact Theoretical Hardware Floors (600-Frame Workload)

A 10-second (`600`-frame) GBA replay processes:
- **Video pixel input:** `600 × 2 × 240 × 160 × 4 B` = **`184.32 MB`** (`18.43 MB` L3-resident working set in the 60-frame cycled replay benchmark; `184.32 MB` DRAM-streaming for 600 unique frames).
- **Audio PCM input:** `600 × 546 × 2 × 2 B` = **`1.31 MB`** per stream (`32,768 Hz` stereo `i16`, `599` STFT windows of `1024` samples, `479` sparse mel non-zeros, `23,960` `ln()` calls).

### 2.1 Memory Bandwidth Floors (184.32 MB Video Stream)

| Scenario | Measured Bandwidth | Theoretical BW Floor (600f) |
|---|---:|---:|
| L2-hot 2-read (`152.7 GB/s`) | `152.7 GB/s` | `1.21 ms` |
| L3-hot 2-read (`120.4 GB/s`) | `120.4 GB/s` | **`1.53 ms`** |
| DRAM 1T 2-read (`49.3 GB/s`) | `49.3 GB/s` | **`3.74 ms`** |
| DRAM 12T read (`92.8 GB/s`) | `92.8 GB/s` | **`1.99 ms`** |

### 2.2 The `0 ULP` IEEE-754 Serial Reduction Wall (Regime B vs Regime C)

In IEEE-754 `f32`, addition is non-associative. Under strict **`0 ULP` (Regime B)** compatibility with upstream's left-to-right loops:
- **Dense `luma_mae` (`38,400` sequential `f32` adds/frame):** Zen 4 `vaddss` has a **3-cycle latency**. At `5.05 GHz`, the strict serial dependency floor is:
  $$\frac{38{,}400 \times 3\text{ cyc}}{5.05\text{ GHz}} = \mathbf{22.81\;\mu\text{s/frame}} = \mathbf{13.69\;\text{ms / 600f}}$$
  **Key insight:** For any finite `acc >= 0.0`, `acc + 0.0f32 == acc` is bit-exact (`0 ULP`). Skipping `quant5`-identical pixels (`(rp ^ cp) & 0x00F8_F8F8 == 0`) reduces the serial dependency chain linearly by the fraction `p` of differing pixels! On realistic `3%-diff` lockstep frames (`~1,150` differing px/frame), the serial chain shrinks from `22.8 µs/f` to `0.68 µs/f`, pushing the binding floor down to **bandwidth + branchless compaction (`~3.1 ms` / 600f)** — beating even Regime C SIMD-`f64` reduction (`8.59 ms`) by **2.3×**! On `100%-diff` frames, the `13.69 ms` serial wall remains inescapable under `0 ULP` (measured `18.49 ms` vs Regime C `8.59 ms`).
- **`ssim_floored` (384 independent `10×10` blocks/frame):** Each block's 5 sums (`sr, sc, ssr, ssc, sxy`) are strictly left-to-right (`100` adds/block), **but the 24 blocks across a 10-row strip are 100% independent**! Transposing across 16+8 (AVX-512) or 3×8 (AVX2) blocks simultaneously breaks the serial `vaddss` wall completely at **`0 ULP`**! Floor = `2 × luma_vpermi2ps (3.59 µs) + transpose + 100-step 5-vec accum (~5.5 µs)` ≈ **`7.6 ms / 600f`** (`12.7 µs/f`), within **5.8%** of FMA Regime C (`8.07 ms`)!
- **`gmsd` (60 frames):** Two full-frame serial `f32` passes (`mean += gms[i]` and `var += (gms[i] - mean)^2`) impose an irreducible `2 × 22.81 µs/f = 45.6 µs/f` (`2.74 ms / 60f`) latency floor **plus** 3×3 Prewitt gradient + `vdivps` + `vsqrtps` (`~1.8 ms / 60f`) ⇒ **`~4.3 ms / 60f`** (`0 ULP`), vs **`~1.7 ms / 60f`** in Regime C (1-pass `f64` SIMD variance, zero heap alloc).
- **`log_mel_spectrogram` (599 STFT frames @ 32,768 Hz):** `rustfft`'s 1024-pt complex `f64` FFT alone takes `1,052 µs` (86% of total time); `23,960` scalar `ln()` calls take only `59.5 µs` (4.9%). Under `0 ULP` (keeping `rustfft`'s exact 1024-pt complex FFT), the floor is **`~1.12 ms`**. Under Regime C (packed 512-pt R2C FFT via existing `rustfft` + AVX-512 unpack), the FFT halves to `482 µs` and total time drops to **`726.1 µs`** at `max_abs = 2.49e-14` (`7 ULP`).

---

## 3. Fine-Grained Microsecond Breakdown: PR #7 vs AVX-512 Floor (`600f lockstep()`)

Measured on pinned CPU 0 (`taskset -c 0`, 15 rounds after 3 warmup) using [`bench_roofline/src/main.rs`](bench_roofline/src/main.rs):

| Component (`600`-Frame `lockstep()`) | PR #7 (`68da22e`) | Floor (`420007b`, AVX-512) | Speedup | Notes |
|---|---:|---:|---:|---|
| `ssim_floored(ref, cand)` × 600 | `24,932.1 µs` | `8,564.2 µs` | `2.91×` | Fused into single pass |
| `ssim_floored(prev_ref, ref)` × 599 | `26,924.3 µs` | `8,597.9 µs` | `3.13×` | Fused + transposed `prev_ref_luma` (0 recompute/transpose) |
| `luma_mae(ref, cand, 3%-diff)` × 600 | `24,469.6 µs` | `3,664.0 µs` | `6.68×` | Fused + register `vpcompressd` sparse compaction |
| `diff_frame(ref, cand)` × 600 | `6,248.2 µs` | `1,949.1 µs` | `3.21×` | Fused (`popcnt` of diff mask, ~0 marginal cost) |
| `is_flat_frame(cand)` × 600 | `3,114.7 µs` | `1,732.6 µs` | `1.80×` | Fused (`vpcmpeqd` inside pixel load loop) |
| `prev_ref_fb.copy_from_slice` × 600 | `1,537.2 µs` | `1,541.7 µs` | `1.00×` | Fused (direct ZMM store from already-loaded `rpx`) |
| `ref_in_motion(prev, curr)` × 599 | `566.3 µs` | `160.4 µs` | `3.53×` | AVX-512 early-exit scan |
| `rms_stereo_left` (ref+cand) × 600 | `480.9 µs` | `49.6 µs` | `9.70×` | Exact `u64` SIMD `i16^2` sum (`< 2^53`, `0 ULP`) |
| `drain_audio` clone + extend × 600 × 2 | `1,124.4 µs` | `1,128.6 µs` | `1.00×` | Mock `Reference::drain_audio` overhead (pre-allocated `Vec`s) |
| `LogMelContext::new(32768)` × 1 | `26.4 µs` | `27.4 µs` | `0.96×` | One-time Hann + sparse mel setup |
| `log_mel_spectrogram(ref, 600f)` | `1,742.0 µs` | `1,193.2 µs` | `1.46×` | Exact `u64` SIMD RMS+window + AVX-512 power spectrum |
| `audio_threshold(ref_spec)` | `26.8 µs` | `28.1 µs` | `0.95×` | 599-frame median |
| `score_logmel_detailed_with_ref` | `1,829.1 µs` | `1,240.1 µs` | `1.47×` | Reuses `ref_spec`, `ref_flags`, `ctx` |
| `defect_threshold_clamped(599f)` | `0.3 µs` | `0.2 µs` | `1.50×` | Negligible |
| **Sum of unfused components** | `93,022.3 µs` | `29,877.0 µs` | `3.11×` | — |
| **Actual `lockstep()` e2e (600f)** | **`90,223.9 µs`** | **`19,431.8 µs`** | **`4.64×`** | **Single-pass fusion saves `-10,445.2 µs` beyond unfused AVX-512!** |

### 3.1 `log_mel_spectrogram` Sub-Stage Breakdown (599 STFT Frames @ 32,768 Hz)

| Sub-Stage | Time (µs) | Share of Unfused Total | Floor / Optimization Status |
|---|---:|---:|---|
| 1. Stereo-left RMS + Hann window (scalar baseline / AVX-512 fused) | `407.9` → `~85` | `6.8%` (after SIMD) | Exact `u64` SIMD + `vcvtdq2pd` + `vmulpd` (`0 ULP`) |
| 2a. 1024-pt complex `f64` FFT (`rustfft`, `0 ULP`) | **`1,052.0`** | **`84.8%`** | Dominant `0 ULP` floor |
| *(2b. 512-pt complex `f64` FFT — Regime C packed R2C base)* | *`482.0`* | — | *`2.18×` faster FFT; full Regime C `log_mel` = `726.1 µs` (`7 ULP`)* |
| 3. Power spectrum (`n_power = 251` bins × 599f) | `79.7` → `~25` | `2.0%` (after SIMD) | Non-FMA AVX-512 `vpermi2pd` + `vmulpd` + `vaddpd` (`0 ULP`) |
| 4. Sparse mel dot (`479` non-zeros × 599f) | `146.6` | `11.8%` | Small variable-len spans (`len` 1..20) |
| 5. `ln(e + 1e-10)` (`40 × 599 = 23,960` calls) | `59.5` | `4.8%` | `2.48 ns/call` — NOT a bottleneck |

---

## 4. Master Hardware Floor Table (All Arms, Pinned CPU 0 + 12T Multi-Core)

Authoritative 20-round median timings from [`scripts/check_floor.sh`](scripts/check_floor.sh) (`taskset -c 0`, 3 warmup + 20 rounds; `upstream = e39dc39`, `pr7 = 68da22e`, `floor = 420007b`). All arms except the Regime C callout are **`0 ULP` bit-exact** to upstream (`SHA-256 = 7fc4e12bcdb27585af301022af9e4e281cb10a9b0ff3ba904339189388469c80`).

| Kernel / Workload | Upstream Shipped | Current PR #7 | Portable Safe Rust (`scalar`) | Runtime AVX2 | Runtime AVX-512 (`floor`) | Proved Rattle FFI (`rattle-opt`) | Multi-Core (`12T`, `0 ULP`) | Measured HW Roofline Floor | % of HW Floor (Best 1T / 12T) | Binding Bottleneck |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`ssim_floored`** (600f) | `51,293 µs` | `25,146 µs` | `24,931 µs` | `9,505 µs` | **`8,664 µs`** (`5.92×`) | `27,139 µs` | — | `7,600 µs` (1T compute+luma) / `1,530 µs` (L3 BW) | **87.7%** (1T compute) | 2× luma + 16+8 transpose + 5-acc FP pipe |
| **`luma_mae`** (600f, 3%-diff) | `48,777 µs` | `24,845 µs` | `12,921 µs` | `4,956 µs` | **`3,692 µs`** (`13.21×`) | `14,336 µs` | — | `3,100 µs` (1T scan+compact) / `1,530 µs` (L3 BW) | **84.0%** (1T) / **41.4%** (L3 BW) | 184 MB load + register `vpcompressd` |
| **`luma_mae`** (600f, ~100%-diff) | — | `26,267 µs` | — | — | **`18,487 µs`** | — | — | `13,690 µs` (1T `0 ULP` 3-cyc `vaddss`) | **74.1%** (1T `0 ULP` wall) | Serial `f32` `vaddss` latency (`0 ULP`) |
| **`fused ssim+mae`** (600f) | `100,071 µs` (sum) | `49,991 µs` (sum) | — | — | *(in `lockstep`)* | **`26,582 µs`** | — | `8,500 µs` (1T) | — | Eliminates 2nd 184 MB pass + 2nd luma |
| **`gmsd`** (60f) | `10,175 µs` | `7,900 µs` | `7,774 µs` | `5,245 µs` | **`4,964 µs`** (`2.05×`) | `9,001 µs` | — | `4,300 µs` (1T `0 ULP` 2×`vaddss`+Prewitt) | **86.6%** (1T `0 ULP`) | 2× serial `vaddss` + `vdivps`/`vsqrtps` |
| **`log_mel_spectrogram`** (600f) | `10,231 µs` | `1,707 µs` | `1,740 µs` | `1,283 µs` | **`1,226 µs`** (`8.34×`) | `1,796 µs` | `~450 µs` (ref+cand split) | `1,120 µs` (1T `0 ULP` `rustfft` 1024c) | **91.3%** (1T `0 ULP`) | `rustfft` 1024-pt complex `f64` FFT (`85%`) |
| **`audio_e2e`** (600f) | `29,389 µs` | `5,379 µs` | `5,277 µs` | `3,998 µs` | **`3,864 µs`** (`7.61×`) | — | `~890 µs` (L3) | `3,400 µs` (1T `0 ULP`) | **88.0%** (1T `0 ULP`) | 3× `rustfft` (`derive_threshold` + `score`) |
| **Luma conversion** (1200f) | — | `25,512 µs` (scalar LUT) | — | `5,616 µs` | **`4,308 µs`** (`vpermi2ps`) | **`4,020 – 4,466 µs`** (`//avx512` verdict!) | — | `3,840 µs` (R+W L3+L2 floor) | **89.1 – 95.5%** (Rattle AVX-512!) | 6-ZMM `vpermi2d`/`vpermi2ps` throughput |
| **Full `lockstep()` e2e (600f, L3-hot)** | `196,082 µs` | `93,325 µs` | `63,071 µs` | `22,863 µs` | **`20,674 µs`** (`9.48×`; `19.43 ms` isolated) | — | **`3,600 µs`** (`2,709 µs` vid; **`54.5×`**) | `16,500 µs` (1T `0 ULP`) / `2,000 µs` (12T) | **79.8%–84.9%** (1T) / **55.6%** (12T) | 1T: 2× block SSIM + FFT + mock drain; 12T: CCD cross-L3 + thread sync |
| **Full scoring e2e (600 unique frames, `184.3 MB` DRAM)** | — | — | — | — | `21,898 µs` (`19,471 µs` vid) | — | **`4,252 µs`** (`3,433 µs` vid = `53.7 GB/s`) | `3,740 µs` (1T DRAM) / **`1,990 µs`** (12T `92.8 GB/s` DRAM) | **57.9% of 12T DDR5 BW** (video) | DDR5 memory controller + cross-CCD L3/DRAM traffic |

---

## 5. Regime B (`0 ULP`) vs Regime C Floor Exploration

Regime C kernels were evaluated strictly separately in [`bench_roofline/src/bin/regime_c_and_mc.rs`](bench_roofline/src/bin/regime_c_and_mc.rs) — **never merged as default** — to quantify the exact price of `0 ULP` determinism:

| Kernel | Best `0 ULP` (AVX-512) | Regime C Variant | Regime C Time | Speedup over `0 ULP` | Max Abs Diff vs Upstream | Max ULP vs Upstream | Verdict |
|---|---:|---|---:|---:|---:|---:|---|
| **`log_mel_spectrogram`** (600f) | `1,193 – 1,226 µs` | Packed 512-pt R2C `rustfft` + AVX-512 unpack | **`726.1 µs`** | **`1.64 – 1.69×`** | `2.487e-14` | `7` (`f64`) | **Biggest clean Regime C win** (machine epsilon, zero new crates) |
| **`gmsd`** (60f) | `4,757 – 4,964 µs` | `mul(1/3)` + 1-pass `f64` SIMD variance (0 heap alloc) | **`1,945.7 µs`** | **`2.44 – 2.55×`** | `1.421e-5` | `3,543` (`f32`) | Breaks both 3-cyc `vaddss` walls & drops `153.6 KiB` GMS alloc |
| **`ssim_floored`** (600f) | `8,564 – 8,664 µs` | FMA 10-row strip (`maskz_loadu` 10 px, 0 transpose) | **`8,067.4 µs`** | `1.06 – 1.07×` | `2.692e-7` | `289` (`f32`) | **Not worth relaxing `0 ULP`!** Our `0 ULP` transposed kernel is within **5.8%** |
| **`luma_mae`** (600f, 3%-diff) | **`3,664 – 3,692 µs`** | Dense AVX-512 `f64` SIMD reduction | `8,593.3 µs` | **`0.43×` (slower!)** | `7.510e-6` | `126` (`f32`) | **`0 ULP` sparse `vpcompressd` beats Regime C by `2.34×`** on realistic frames! |
| **`luma_mae`** (600f, ~100%-diff) | `18,487 µs` | Dense AVX-512 `f64` SIMD reduction | **`8,593.3 µs`** | **`2.15×`** | `7.510e-6` | `126` (`f32`) | Wins only when nearly every pixel differs (still more accurate in `f64` than upstream `f32`) |

---

## 6. Key Microarchitectural Discoveries on Zen 4

1. **Zen 4 Memory-Destination `vpcompress` Microcode Cliff (`81.1 ms` → `3.69 ms`, `22×` swing!):**
   - Using `_mm512_mask_compressstoreu_epi32` / `_mm512_mask_compressstoreu_ps` directly to stack memory caused `luma_mae` to regress to **`81.1 ms`** (`lockstep()` `87.2 ms`) because memory-destination `vpcompress` is microcoded (~50+ cycles) on AMD Zen 4.
   - Replacing it with **register-to-register** `_mm512_maskz_compress_epi32/ps` followed by a normal unmasked `_mm512_storeu_si512/ps` into a 16-element-padded stack buffer dropped `luma_mae` to **`3.69 ms`** and `lockstep()` to **`19.43–20.67 ms`** (`0 ULP`, zero branch mispredicts).
2. **AVX2 Branchless 2 KiB L1d LUT Compaction (`20.57 ms` → `4.96 ms`, `4.15×` speedup!):**
   - Row-wise `_mm256_testz_si256` fails to skip rows on `3%-diff` scenes (~7 differing px/row), forcing 240 serial `vaddss` adds/row (`20.57 ms`).
   - A 2 KiB L1d-resident `COMPRESS8_IDX: [[u8; 8]; 256]` table + `_mm256_cvtepu8_epi32` + `_mm256_permutevar8x32_epi32/ps` compacts differing lanes branchlessly in registers, slashing AVX2 `luma_mae` to **`4.96 ms`** and AVX2 `lockstep()` from `36.05 ms` to **`22.86 ms`** (within **10.6%** of AVX-512!).
3. **Zero-Spill 16+8 Transposed `ssim_floored` + Transposed `prev_ref_luma`:**
   - Transposing all 24 blocks (`r0..r2`, `c0..c2`) simultaneously spilled ~60 vector registers (`11.7 ms`). Splitting into 16-block (`ZMM`) + 8-block (`YMM`) sequential groups keeps live registers ≤ 21 (zero spills, **`8.56–8.66 ms`**).
   - Storing `prev_ref_luma` in transposed block-column layout inside `compare_frame_fused` eliminates **100%** of `prev_ref` luma recomputation and transpose on frame `t + 1`, and writing `prev_ref_fb` straight from loaded `rpx` registers eliminates the separate 184 MB `copy_from_slice` pass.
4. **In-Register 32-Entry LUT via `vpermi2ps` / `vpermi2d`:**
   - Each 5-bit RGB channel has only 32 possible values — fitting in 2 `ZMM` registers (6 `ZMM`s total for R, G, B). Three `vpsrld` + three `vpermi2ps` + two `vaddps` compute exact `0 ULP` BT.601 luma for 16 pixels in **`3.59 µs/frame` (`10.69 Gpx/s`)** with zero L1d/L2 LUT loads.
5. **Exact `u64` Integer SIMD Audio RMS (`481 µs` → `49.6 µs`, `9.7×`):**
   - Because each left-channel `i16` satisfies `s^2 ≤ 2^30`, a window of `1024` (or even `1,000,000`) samples has `Σ s^2 ≤ 1.07 × 10^{12} < 2^{53}`. Accumulating `|s|^2` in exact `u64` via `vpmuludq` (`_mm512_mul_epu32`) and converting once to `f64` is mathematically bit-identical (`0 ULP`) to serial `f64` summation!

---

## 7. Multi-Core Scaling (`1..12` Threads, `std::thread::scope`, `0 ULP`)

Zero new dependencies (`compare_frames_parallel` + `log_mel_spectrogram_parallel` in `harness/lockstep/src/{video,audio}.rs`, verified `0 ULP` bit-exact to 1T sequential across chunk boundaries via `prime_prev_ref`):

| Threads | L3-Hot Video (`18.4 MB`) | L3-Hot Eff BW | L3-Hot Video+Audio | DRAM-Stream Video (`184.3 MB`) | DRAM Eff BW (% of `92.8 GB/s`) | DRAM Video+Audio |
|---:|---:|---:|---:|---:|---:|---:|
| `1T` | `18,086.5 µs` | `10.2 GB/s` | `20.68 ms` | `19,470.8 µs` | `9.5 GB/s` (`10.2%`) | `21.90 ms` |
| `2T` | `9,466.2 µs` | `19.5 GB/s` | `11.24 ms` | `10,139.8 µs` | `18.2 GB/s` (`19.6%`) | `11.69 ms` |
| `4T` | `4,817.9 µs` | `38.3 GB/s` | `5.78 ms` | `5,443.7 µs` | `33.9 GB/s` (`36.5%`) | `6.33 ms` |
| `6T` | `3,440.5 µs` | `53.6 GB/s` | `4.27 ms` | `3,855.2 µs` | `47.8 GB/s` (`51.5%`) | `4.61 ms` |
| **`12T`** | **`2,709.4 µs`** | **`68.0 GB/s`** | **`3.60 ms`** | **`3,432.7 µs`** | **`53.7 GB/s` (`57.9%`)** | **`4.25 ms`** |

---

## 8. Proved Rattle Ceiling (`rattle_opt/`, `#![total]`, `proved = True`, `0` Axioms)

- **Shared FFI library (`//:libgba_eval_rattle.so`, `159 KiB`, `o3 = True, whole_program = True`):**
  - `@rattle_dsp_proofs//dsp_core:dsp_core_test`, `//base:gba_eval_base_test`, `//opt:gba_eval_opt_test` — all **PASSED**, `#![total]`, `proved = True`, **`0` axioms**.
  - Upgraded `rattle_opt/opt/` with AVX2 `f32x8` transposed 24-block `ssim_floored_opt` (`27.14 ms`, down from `31.47 ms`), `quant5`-skipping `luma_mae_opt` (`14.34 ms`, down from `23.56 ms`), and new single-pass fused `gba_eval_rattle_ssim_and_mae_fused_opt` (**`26.58 ms`** vs `41.48 ms` separate — `1.56×` fusion gain, `0 ULP` FFI parity!).
  - `objdump -d build/libgba_eval_rattle.so`: **`0` kernel `ud2`**, **`848` AVX2 `%ymm` instructions**.
- **Proved AVX-512 `asm fn` Verdict Binary (`//avx512:gba_eval_avx512`, `90 KiB`, `x86-64-v4+vbmi2+vnni+vpopcntdq`):**
  - Rattle's `rattle_join` C-FFI linker uses `--unproved` (running reference bodies for `asm fn`), whereas a proved `rattle_binary` verdict emits and verifies AVX-512 machine code directly.
  - `luma_frame_avx512` (`rattle_opt/avx512/src/main.rt` + `proofs/LumaAvx512.antt`) proves exact `0 ULP` IEEE-754 equivalence of `vpsrld` + `vpermi2d` + `vaddps` + `vmovups` across 6 preloaded LUT ZMMs with **`0` axioms**.
  - `objdump -d build/gba_eval_avx512`: **`0` `ud2`** in `luma_frame_avx512`, **`3 vpermi2d`**, **`16 %zmm` instructions**.
  - Pinned CPU-0 verdict run: `RATTLE_AVX512_PARITY_PASS pixels=38400 0_ULP=true`, **`4.02 – 4.47 ms` for 1,200 frames (`3.35 – 3.72 µs/frame`, `10.3 – 11.5 Gpx/s`, `89 – 96%` of silicon roofline!)** — matching hand-tuned C/Rust AVX-512!
- **Rattle Planted-Bug Rejection:** **5/5 REJECTED** (`base:expand5_shift_bug`, `opt:bt601_luma_swap_bug`, `opt:prewitt_sign_bug`, `opt:power_spec_sign_bug`, and `avx512:vpsrld_shift_bug`).

---

## 9. Complete Cost, Verification & Reproducibility

- **Binary size (`size target/release/examples/size_probe`):**
  - `upstream` (`e39dc39`): `text = 1,161,890 B`, `total = 1,193,850 B`
  - `pr7` (`68da22e`): `text = 1,163,164 B` (`+1,274 B`), `total = 1,197,972 B` (`+4,122 B`)
  - `floor` (`420007b`): `text = 1,196,108 B` (`+34,218 B` vs upstream, `+2.9%` for dual AVX2+AVX-512 dispatch + 2 KiB `COMPRESS8_IDX`), `total = 1,230,708 B` (`+36,858 B`, `+3.1%`).
- **Stack usage (all functions `< 8 KiB`):**
  - `ssim_floored_avx512`: ~`2.0 KiB` (`r_row`, `c_row`)
  - `luma_mae_avx512` / `avx2`: ~`3.1 KiB` (`r_buf`, `c_buf`, `d_buf`)
  - `compare_frame_fused_avx512` / `avx2`: ~`3.1 KiB` (`prev_ref_fb` and `prev_ref_luma` heap-boxed once per `lockstep()` call)
  - `gmsd_avx512` / `avx2`: ~`7.7 KiB` (3-row rolling luma + 2 gradient rows)
  - `log_mel_spectrogram`: ~`4.1 KiB` (`power` buffer)
- **Dependencies:** **0 new crates** on `perf/lockstep-audio-video-floor`.
- **Tests, Clippy, Oracle & Planted-Bug Audit on `perf/lockstep-audio-video-floor` (`420007b`):**
  - `cargo +1.100.1 test -p lockstep --release`: **10/10 PASSED** (`cargo +1.100.1 test --workspace`: **all PASSED**)
  - `cargo +1.100.1 clippy -p lockstep --all-targets -- -D warnings`: **0 warnings**
  - Frozen oracle SHA-256 + FFI parity (`upstream`, `pr7`, `scalar`, `avx2`, `floor`): **0 ULP across all 5 arms**
  - Independent Python `f64`/`Decimal` reference: **PASS** (`max_ssim_err=7.480e-07`, `max_mae_err=5.158e-07`, `max_gmsd_err=4.166e-06`, `extreme_i16 RMS/l1 diff=0.0`)
  - Native planted-bug audit: **12/12 CAUGHT** (8 original + `video_simd:avx512_g_shift`, `video_simd:avx512_prewitt_tail_mask`, `audio_simd:avx512_left_channel_extract`, `video:parallel_boundary_prime`)
  - Zero `rattle_opt/` leakage on `perf/lockstep-audio-video` (`68da22e`, untouched) and `perf/lockstep-audio-video-floor` (`420007b`).
- **One-command reproducible gate:** [`scripts/check_floor.sh`](scripts/check_floor.sh) — runs all 7 gates end-to-end (`exit 0`).
