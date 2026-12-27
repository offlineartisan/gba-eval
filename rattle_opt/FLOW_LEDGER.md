# gba-eval (`lockstep`) Flow Ledger

## 1. Environment, Branches & License Gate

- **Upstream repo:** `https://github.com/mechanize-work/gba-eval` (`upstream/main` @ `e39dc39`)
- **Scratchpad checkout:** `/home/offlineartisan/code/rattle-scratchpad/gba-eval`
- **Clean native backport branch:** `perf/lockstep-audio-video` @ `68da22e` (0 `rattle_opt/` files; touches only `harness/lockstep/src/{audio,video,lib}.rs`)
- **Rattle proof branch:** `rattle-opt` (isolated strictly under `rattle_opt/`)
- **Target sheet:** [`TARGET_SHEET.md`](TARGET_SHEET.md)
- **Host CPU:** AMD Ryzen 9 7900X3D 12-Core Processor (`x86_64`, AVX2, FMA, AVX-512)
- **Rust toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`
- **Release flags:** `opt-level = 3`, `lto = true`, `codegen-units = 1`, `panic = "abort"` (workspace `[profile.release]`)
- **Rattle toolchain:** `/home/offlineartisan/rattle/rattle/build/rattle` (Bazel 9.3.1, disk cache `~/.cache/rattle-bazel-disk-cache`)
- **License gate:** **PASS** — mixed-license repo; work strictly bounded to MIT `harness/lockstep/` (`LICENSE-MIT`, `harness/LICENSE`). GPL-3.0 `reference/` and `third_party/mesen/` excluded, never read, linked, or modified. `cfg(mesen_available)` disabled. `rattle_opt/LICENSE`, `rattle_opt/NOTICE`, and SPDX headers in place. `$RATTLE_DSP/proofs/` untouched.
- **`jev_proof_match.py` check:** Ran on `audio.rs` and `video.rs`; script failed with `failed to locate body for pub fn load_f64x4 in .../dsp_core/src/lib.rt`, so per `rattlecage/SKILL.md` §2.2 we inspected `$RATTLE_DSP/proofs/dsp_core/src/lib.rt` directly and reuse `add32`, `sub32`, `mul32`, `div32`, `add64`, `sub64`, `mul64`, `div64`, `load_f32x8`, `store_f32x8`, `load_f64x4`, `store_f64x4`, `sqrt64_total`, plus `Rattle.dsp_core.specs.Lemmas.{Canon, SimdLanes, SimdLanes64}`.

## 2. Step 1 — Frozen Oracle, Independent Reference & Numerical Contract

- **Frozen upstream oracle:** [`oracle/upstream_golden.txt`](oracle/upstream_golden.txt) (9 video cases + 9 audio cases covering silent frames, constant frames, `quant5` invariance, corner/border pixels, odd stereo lengths, extreme `i16::MIN`/`i16::MAX`, quiet-but-non-null signals, degenerate `160 Hz` rate, and `32768 Hz` / `65536 Hz` chiptune replays).
- **Oracle SHA-256:** `7fc4e12bcdb27585af301022af9e4e281cb10a9b0ff3ba904339189388469c80`
- **Independent Python reference ([`scripts/independent_ref.py`](scripts/independent_ref.py)):**
  - `video white_vs_black`: `ssim_diff=7.480e-07`, `mae_diff=0.000e+00`, `gmsd_diff=0.000e+00`
  - `video corners_vs_black`: `ssim_diff=7.437e-10`, `mae_diff=1.000e-09`, `gmsd_diff=4.166e-06`
  - `video scene0_vs_cand`: `ssim_diff=3.665e-08`, `mae_diff=5.158e-07`, `gmsd_diff=1.185e-06`
  - `audio extreme_i16 RMS` vs 50-digit `Decimal`: `diff=0.000e+00`
  - `audio extreme_i16 l1_diff` vs radix-2 FFT reference: `diff=0.000e+00`
  - Mel filterbank sparsity: `479 / 20520` non-zeros (`2.33%`, `max_nonzero_bin = 250`) at `32,768 Hz`; `240 / 20520` (`1.17%`, `max_nonzero_bin = 125`) at `65,536 Hz`.
- **Numerical contract:** **Regime B (`0 ULP` bit-exact IEEE-754)** across all video and audio functions. Zero upstream defects found.

## 3. Steps 2 & 3 — Proved Rattle Crates (`rattle-base` & `rattle-opt`)

### Crate Verdicts & Zero-Axiom Audit

- `@rattle_dsp_proofs//dsp_core:dsp_core_test` — **PASSED** (`proved = True`, `#![total]`, **0 axioms**)
- `//base:gba_eval_base_test` — **PASSED** (`proved = True`, `#![total]`, **0 axioms**)
- `//opt:gba_eval_opt_test` — **PASSED** (`proved = True`, `#![total]`, **0 axioms**)
- `//:gba_eval_bridge` & `//:libgba_eval_rattle.so` (`154 KiB`, `o3 = True, whole_program = True`) — **BUILT**
- `dup_scan.py --min 2 --extra rattle_opt` — **0 duplicates** of `dsp_core`
- `objdump -d build/libgba_eval_rattle.so` — **0 `ud2`** in all exported/kernel functions (only Rattle's `_overflow`/`_panic` runtime stubs), **493 AVX2 `%ymm` instructions**.

### Mechanized Theorems Proved (0 Axioms)

- **`base/proofs/GbaTheorems.antt`:**
  1. `expand5_bounds`, `expand5_zero`, `expand5_max`: 5-to-8 canonical expansion maps `[0, 31]` into `[0, 255]` with exact endpoints `0 -> 0` and `31 -> 255`.
  2. `sparse_mel_dot_equiv_q` (`dot_q_zero_prefix`, `dot_q_prefix_span`, `dot_q_zero_suffix`): over `ℚ`, any mel filter row vanishing outside `[lo, lo + len)` has exact dense dot product equal to its sparse span dot product.
  3. `ssim_l_num_sym`, `ssim_l_den_sym`, `ssim_l_equal_inputs`: SSIM luminance numerator/denominator symmetry and equality on identical inputs over `ℚ`.
  4. `gms_num_sym`, `gms_den_sym`, `gms_equal_inputs`: GMS similarity numerator/denominator symmetry and equality on identical gradients over `ℚ`.
  5. `cmn_gain_invariance`: adding any constant log-gain offset `δ` to vector `a` leaves `(a_i - b_i) - (mean(a) - mean(b))` invariant over `ℚ`.
- **`opt/proofs/Lib.antt` (Lane-Exact IEEE-754 SIMD Proofs, 0 ULP):**
  1. `bt601_luma_f32x8`: 8-lane binary32 BT.601 luma matches scalar `((0.299*r) + (0.587*g)) + (0.114*b)` per lane.
  2. `prewitt_grad_f32x8`: 8-lane binary32 Prewitt 3×3 gradient magnitude matches exact upstream left-to-right arithmetic tree per lane.
  3. `gms_step_f32x8`: 8-lane binary32 GMS similarity `(2*gr*gc + T) / (gr^2 + gc^2 + T)` matches scalar per lane.
  4. `abs_diff_f32x8` + `canon-abs`: 8-lane binary32 `|r - c|` matches scalar per lane.
  5. `power_spec_f64x4`: 4-lane binary64 `re^2 + im^2` matches scalar per lane.
  6. `win_mul_f64x4`: 4-lane binary64 `s * w` matches scalar per lane.
- **Total memory safety & termination (`#![total]`):** proved for all kernels in `gba_eval_base` (`expand5`, `pixel_luma_base`, `framebuffer_to_luma_base`, `ssim_floored_base`, `luma_mae_base`, `gradient_magnitude_base`, `gmsd_base`, `mel_energies_base`, `stereo_left_rms_window_base`, `l1_diff_base`) and `gba_eval_opt` (`pixel_luma_lut`, `luma_row_opt`, `ssim_floored_opt`, `luma_mae_opt`, `prewitt_row_opt`, `gmsd_row_opt`, `gmsd_opt`, `mel_energies_opt`, `stereo_left_rms_window_opt`, `l1_diff_opt`, `verify_luma_luts`).

### Rattle Planted-Bug Rejection (4/4 Rejected)

1. `base:expand5_shift_bug` (`c5 << 3` -> `c5 << 4`) — rejected (`expand5` postcondition `result ≤ 255` failed).
2. `opt:bt601_luma_swap_bug` (swap `pg` and `pb` in `bt601_luma_f32x8`) — rejected (`bt601_luma_f32x8-returns` type mismatch).
3. `opt:prewitt_sign_bug` (`gx2 - p10` -> `gx2 + p10` in `prewitt_grad_f32x8`) — rejected (`prewitt_grad_f32x8-returns` missing `sub-gx3`).
4. `opt:power_spec_sign_bug` (`re2 + im2` -> `re2 - im2` in `power_spec_f64x4`) — rejected (`power_spec_f64x4-returns` missing `add`).

## 4. Step 4 — Native Rust Backport & Verification (`perf/lockstep-audio-video`)

> Note: Rattle proofs cover the x86-64 Linux kernels under `rattle_opt/` only — the native Rust backport in `harness/lockstep/` is verified empirically by tests, planted-bug checks, and FFI parity, and is never called "formally verified".

### Optimization Triage

- **Bucket A (Backported to safe Rust, zero `unsafe`, zero extra deps, `0 ULP`):**
  1. `video.rs`: Compile-time `const fn make_luma_lut` (`LUMA_R/G/B[32]`) fused into zero-allocation `luma_mae`; band-fused 10-row strip `ssim_floored` (`~2.4 KiB` stack, 0 heap allocs, auto-vectorized `fill_luma_row`); streaming 3-row rolling luma `gmsd` (`~7.7 KiB` stack, 1 heap alloc vs 5) with branchless interior `prewitt_row`.
  2. `audio.rs`: Sparse non-zero span mel filterbank (`SparseMelBand`), single-pass active-bin power spectrum (`power[k] = buf[k].norm_sqr()`), reused `rustfft` scratch buffer (`process_with_scratch`), and fused stereo-left `i16 -> f64` RMS + Hann windowing (eliminating the `left: Vec<f64>` allocation and preserving odd-length `chunks(2)` semantics via `div_ceil(2)`).
  3. `lib.rs` + `audio.rs`: `score_logmel_detailed_with_ref` sharing `LogMelContext` and `(ref_spec, ref_flags)` across `audio_threshold` and scoring in `lockstep()`.
- **Bucket B (Rattle-only):** Proof-discharged bounds checks and `#![total]` machine-checked contracts inside `rattle_opt/`.

### Native Tests, Clippy, Parity & Planted-Bug Checks

- `cargo +1.100.1 test -p lockstep --release`: **9/9 PASSED**
- `cargo +1.100.1 test --workspace`: **PASSED** (all workspace crates compile & pass)
- `cargo +1.100.1 clippy -p lockstep --all-targets -- -D warnings`: **0 warnings**
- Direct FFI parity (`upstream-shipped` vs `native-backport` vs `rattle-base` vs `rattle-opt`): **0 ULP (`0` bit diffs)** across all 8 video pairs and 5 audio test sets; frozen oracle SHA-256 matches `7fc4e12bcdb27585af301022af9e4e281cb10a9b0ff3ba904339189388469c80` identically.
- Two-reference comparison:
  - Compatibility vs frozen upstream oracle: **0 differing outputs**, `max_ulp = 0`, `max_abs = 0.0`.
  - Accuracy vs independent Python f64/Decimal reference: `max_ssim_err = 7.480e-07`, `max_mae_err = 5.158e-07`, `max_gmsd_err = 4.166e-06`, `extreme_i16 RMS diff = 0.0`, `extreme_i16 l1 diff = 0.0` (identical to upstream).
- Native planted-bug audit (**8/8 CAUGHT** by `cargo test -p lockstep`):
  1. `video:luma_lut_coeff` (`0.299` -> `0.300`) — caught by `luma_lut_and_row_match_exact_formula`, `ssim_and_mae_edge_cases`.
  2. `video:ssim_floor_gate_hi` (`>= 0.15` -> `> 0.5`) — caught by `ssim_and_mae_edge_cases`.
  3. `video:ssim_floor_gate_lo` (`>= 0.15` -> `>= 0.01`) — caught by `ssim_and_mae_edge_cases`.
  4. `video:gmsd_right_border` (corrupt replicated right pixel) — caught by `gmsd_matches_clamped_reference_including_corners_and_borders`.
  5. `video:gmsd_bottom_border` (wrong ring slot at `y = 159`) — caught by `gmsd_matches_clamped_reference_including_corners_and_borders`.
  6. `audio:sparse_mel_span_len` (off-by-one span length) — caught by `sparse_mel_filterbank_matches_dense_bit_exact`, `audio_edge_cases_and_shared_ref_parity`, `lockstep_shared_audio_matches_standalone_scoring`.
  7. `audio:odd_stereo_div_ceil` (`div_ceil(2)` -> `/ 2`) — caught by `audio_edge_cases_and_shared_ref_parity`.
  8. `lib:shared_audio_tau` (corrupt shared `tau`) — caught by `lockstep_shared_audio_matches_standalone_scoring`.

## 5. Pinned CPU-0 Multi-Arm Benchmark (`taskset -c 0`, 20 rounds after 3 warmup)

- **CPU:** AMD Ryzen 9 7900X3D 12-Core Processor (`x86_64`)
- **Compiler & flags:** `rustc 1.100.1 (20ddd0171 2026-11-25)`, `--release` (`opt-level = 3, lto = true, codegen-units = 1, panic = "abort"`), default x86-64 target (no FMA contraction)
- **Workload:** Realistic 600-frame (10-second) synthetic GBA replay (`240×160` RGB555-quantized scenes with HUD/sprites/defects; `32,768 Hz` stereo chiptune audio with silent gap)

| Kernel / Workload | `upstream-shipped` (µs) | `native-backport` (µs) | Speedup vs shipped | `rattle-base` FFI (µs) | `rattle-opt` FFI (µs) | Backport capture of `rattle-opt` |
|---|---:|---:|---:|---:|---:|---:|
| `ssim_floored` (600 frames) | 52,111.4 | **25,382.1** | **2.05×** | 31,819.5 | 31,466.4 | **124.0%** |
| `luma_mae` (600 frames) | 49,304.9 | **24,668.2** | **2.00×** | 28,628.4 | 23,558.1 | **95.5%** |
| `gmsd` (60 frames) | 10,027.8 | **7,982.6** | **1.26×** | 15,697.8 | 9,096.0 | **113.9%** |
| `log_mel_spectrogram` (600 frames @ 32,768 Hz) | 10,188.6 | **1,628.8** | **6.26×** | 9,296.5 | 1,838.7 | **112.9%** |
| `audio_e2e` (`derive_threshold` + `score_logmel_detailed`, 600f) | 29,195.5 | **5,074.3** | **5.75×** | — | — | — |
| **Full `lockstep()` scoring e2e (600 frames video + audio)** | **194,569.4** | **92,091.7** | **2.11×** | — | — | — |

Notes:
- `native-backport` outperforms `rattle-opt` on `ssim_floored`, `gmsd`, and `log_mel_spectrogram` because LLVM emits native vector `cvtdq2ps` for `fill_luma_row` and avoids FFI boundary copying (`fft_re`/`fft_im` planar copies in the audio harness) and Rattle's scalar `Simd::cast` fallback.
- `rattle-base` FFI reuses caller-allocated scratch slices across the 600 iterations (avoiding `upstream-shipped`'s 1,200× `153.6 KiB` heap allocations), which explains why `rattle-base` is faster than `upstream-shipped` on `ssim_floored` and `luma_mae`.
- Cross-target status: Linux x86-64 release & debug **run natively**; macOS ARM64 **not tested** in this subagent session (no remote delegate spawned).

## 6. Complete Cost & Reproducible Gate (`scripts/check.sh`)

- **Linked minimal binary (`size target/release/examples/size_probe`):**
  - `upstream-shipped`: `text = 1,161,890 B`, `data = 31,000 B`, `bss = 960 B`, `total = 1,193,850 B`
  - `native-backport`: `text = 1,163,164 B` (**+1,274 B**, +0.11%), `data = 30,952 B` (-48 B), `bss = 3,856 B` (+2,896 B), `total = 1,197,972 B` (**+4,122 B**, +0.35%)
- **Heap allocations eliminated (per 600-frame `lockstep()` replay):**
  - Video: **~3,000+ full-frame `153.6 KiB` `Vec<f32>` allocations** (`~460 MB` of transient heap traffic eliminated in `ssim_floored` + `luma_mae`; `gmsd` eliminates 4 of 5 = `614.4 KiB`/call).
  - Audio: **2× `2.6 MB` `left: Vec<f64>` allocations** + **~1,200 per-frame `rustfft` scratch allocations** + **1 redundant `FftPlanner` + full 600-frame reference spectrogram**.
- **Stack footprint:** `ssim_floored` ~2.4 KiB, `luma_mae` ~0 B, `gmsd` ~7.7 KiB, `log_mel_spectrogram` ~4.1 KiB (all `< 8 KiB` warning threshold).
- **Maintenance diff (`upstream/main...perf/lockstep-audio-video`):** 3 files changed, `+692 / -181` lines (of which ~356 added lines are new unit tests; net implementation delta is ~+155 lines, 0 new dependencies, 0 `unsafe` blocks).
- **Reproducible verification script:** [`scripts/check.sh`](scripts/check.sh) — runs all 7 gates end-to-end (`exit 0`).

---

## 7. Hardware Performance Floor Campaign (`perf/lockstep-audio-video-floor` & `rattle_opt/avx512`)

> Full roofline tables, component breakdowns, microarchitectural analysis, Regime B vs C tradeoffs, and multi-core scaling are documented in [`PERF_FLOOR.md`](PERF_FLOOR.md) and reproduced end-to-end by [`scripts/check_floor.sh`](scripts/check_floor.sh) (`exit 0`).

- **Branches & Integrity:**
  - Live upstream PR #7 branch `perf/lockstep-audio-video` remains **completely untouched** at `68da22eb0137277c8bf1db262a971e06b213f40d`.
  - Clean native floor branch `perf/lockstep-audio-video-floor` @ `420007b14b5b40ae8f89f28417d4984ac6491398` (branched off `68da22e`, 0 `rattle_opt/` files, 0 new Cargo deps, `cargo clippy -p lockstep --all-targets -- -D warnings` clean, 10/10 release tests + full `--workspace` tests PASS, **12/12 native planted bugs caught**).
  - Rattle proof & roofline artifacts remain strictly isolated under `rattle_opt/` on branch `rattle-opt`.
- **Upgraded Proved Rattle Ceiling (`#![total]`, `proved = True`, `0` axioms):**
  - `//opt:gba_eval_opt_test` upgraded with AVX2 `f32x8` transposed 24-block `ssim_floored_opt` (`27.14 ms`), `quant5`-skipping `luma_mae_opt` (`14.34 ms`), and single-pass fused `gba_eval_rattle_ssim_and_mae_fused_opt` (`26.58 ms`, `0 ULP` FFI parity; `848 %ymm` ops, `0` kernel `ud2`).
  - New proved AVX-512 `asm fn` verdict binary `//avx512:gba_eval_avx512` (`x86-64-v4+vbmi2+vnni+vpopcntdq`, `o3 = True, whole_program = True`, `0` axioms): `luma_frame_avx512` (`vpsrld` + `vpermi2d` + `vaddps`, `0 ud2`, `3 vpermi2d`, `16 %zmm`), running at **`3.35 – 3.72 µs/frame` (`10.3 – 11.5 Gpx/s`, `89 – 96%` of silicon roofline)** with `0 ULP` parity.
  - **5/5 Rattle planted bugs rejected** (including `avx512:vpsrld_shift_bug`).
- **Headline Floor Results (600-Frame Workload, `0 ULP` Default):**
  - **1T Pinned CPU 0 (`lockstep()` e2e):** `196.1 ms` (upstream) → `93.3 ms` (PR #7) → `63.1 ms` (safe fused scalar) → **`22.9 ms`** (runtime AVX2, `8.58×`) → **`19.4 – 20.7 ms`** (runtime AVX-512, **`9.48 – 10.09×`**, **~80–85% of 1T `0 ULP` HW floor**).
  - **12T Multi-Core (`std::thread::scope`, `0 ULP`):** **`3.60 ms`** L3-hot (`2.71 ms` video, **`54.5×`** vs upstream) and **`4.25 ms`** DRAM-streaming (`3.43 ms` video = **`53.7 GB/s`**, **57.9% of measured `92.8 GB/s` 12T DDR5 read roofline**).
  - **Regime C Exploration (non-default, reported separately):** Packed 512-pt R2C `rustfft` + AVX-512 unpack hits **`726.1 µs`** (`max_abs=2.49e-14`, `7 ULP`); 1-pass `f64` `gmsd` hits **`1.95 ms`** (`max_abs=1.42e-5`, `3,543 ULP`); FMA-strip `ssim_floored` hits `8.07 ms` (only 5.8% ahead of `0 ULP` AVX-512 `8.56 ms`).
