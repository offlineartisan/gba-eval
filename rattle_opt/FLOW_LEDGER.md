# gba-eval (`lockstep`) Flow Ledger

## 1. Environment & License Gate

- **Upstream base:** `mechanize-work/gba-eval` `upstream/main` @ `e39dc39`
- **Host CPU:** AMD Ryzen 9 7900X3D 12-Core Processor (`x86_64`, AVX2, FMA, AVX-512)
- **Rust toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`
- **Rattle toolchain:** `/home/offlineartisan/rattle/rattle/build/rattle` (Bazel 9.3.1, disk cache `~/.cache/rattle-bazel-disk-cache`)
- **License gate:** PASS — mixed-license repo; work strictly bounded to MIT `harness/lockstep/`. GPL-3.0 `reference/` and `third_party/mesen/` excluded and untouched. `rattle_opt/LICENSE`, `rattle_opt/NOTICE`, and SPDX headers in place. `$RATTLE_DSP` untouched.
- **`jev_proof_match.py` check:** Ran on `audio.rs` and `video.rs`; script failed with `failed to locate body for pub fn load_f64x4 in .../dsp_core/src/lib.rt`, so per `rattlecage/SKILL.md` §2.2 we inspected `$RATTLE_DSP/proofs/dsp_core/src/lib.rt` directly and reuse `add32`, `sub32`, `mul32`, `div32`, `add64`, `sub64`, `mul64`, `div64`, `load_f32x8`, `store_f32x8`, `load_f64x4`, `store_f64x4`, `load_u32x8`, `sqrt64_total`.

## 2. Step 1 — Frozen Oracle & Independent Reference

- **Frozen upstream oracle:** `rattle_opt/oracle/upstream_golden.txt`
- **Oracle SHA-256:** `7fc4e12bcdb27585af301022af9e4e281cb10a9b0ff3ba904339189388469c80`
- **Independent Python reference (`rattle_opt/scripts/independent_ref.py`):**
  - `video white_vs_black`: `ssim_diff=7.480e-07`, `mae_diff=0.0`, `gmsd_diff=0.0`
  - `video corners_vs_black`: `ssim_diff=7.437e-10`, `mae_diff=1.000e-09`, `gmsd_diff=4.166e-06`
  - `video scene0_vs_cand`: `ssim_diff=3.665e-08`, `mae_diff=5.158e-07`, `gmsd_diff=1.185e-06`
  - `audio extreme_i16 RMS` vs 50-digit Decimal: `diff=0.0`
  - `audio extreme_i16 l1_diff` vs radix-2 FFT reference: `diff=0.0`
  - Mel filterbank sparsity: `479 / 20520` non-zeros (`2.33%`, `max_nonzero_bin=250`) at 32768 Hz; `240 / 20520` (`1.17%`, `max_nonzero_bin=125`) at 65536 Hz.
- **Numerical contract:** Regime B (`0 ULP` bit-exact IEEE-754). Zero upstream numerical defects found.

### Shipped Baseline (Pinned CPU-0, `taskset -c 0`, 20 rounds after 3 warmup)

`rustc 1.100.1 --release` (`opt-level=3, lto=true, codegen-units=1, panic="abort"`), AMD Ryzen 9 7900X3D:

| Kernel / Workload | `upstream-shipped` Median (µs) |
|---|---:|
| `ssim_floored` (600 frames) | 49,348.2 |
| `luma_mae` (600 frames) | 46,970.4 |
| `gmsd` (60 frames) | 10,043.2 |
| `log_mel_spectrogram` (600 frames @ 32768 Hz) | 9,430.5 |
| `lockstep` audio e2e (`derive_threshold` + `score_logmel_detailed`, 600 frames) | 28,554.0 |

## 3. Step 2 — `rattle-base` (Pending)
## 4. Step 3 — `rattle-opt` (Pending)
## 5. Step 4 — Native Rust Backport & Multi-Target Verification (Pending)
## 6. Step 5 — Complete Cost & Check Script (Pending)
