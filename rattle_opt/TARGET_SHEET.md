# gba-eval (`lockstep`) Target Sheet

Complete execution-environment, license-boundary, numerical-contract, and upstream-policy dossier for `mechanize-work/gba-eval` (`harness/lockstep`).
Every target claim, exactness claim, and benchmark in `rattle_opt/` is scoped strictly to what this sheet records and executes.

## 1. Repository & Upstream Policy

| Field | Value | Source |
|---|---|---|
| **Upstream repository** | `https://github.com/mechanize-work/gba-eval` | `git remote -v` |
| **Scratchpad fork** | `https://github.com/offlineartisan/gba-eval` (`origin`) | Local clone |
| **Base commit** | `e39dc39` (`upstream/main`: `grader: raise per-frame fuel to 5B to avoid silent score understating (#4)`) | `git log -n 1` |
| **PR base branch** | **`main`** | `git branch -a`, `gh pr list` |
| **Branch convention** | Clean topic branch off `upstream/main` (`perf/lockstep-audio-video`); Rattle artifacts isolated on local `rattle-opt` branch | Workflow policy |
| **Rust edition & workspace** | Rust 2021 (`harness/lockstep/Cargo.toml`), workspace resolver 2 (`Cargo.toml`) | `Cargo.toml`, `harness/lockstep/Cargo.toml` |
| **Release profile** | `opt-level = 3`, `lto = true`, `codegen-units = 1`, `panic = "abort"` | `Cargo.toml` |
| **Formatting / lint gates** | Standard `rustfmt` (`cargo fmt --check`) and `cargo clippy -p lockstep --all-targets` (no custom `rustfmt.toml` or `.github/workflows/`) | Repo inspection |
| **Coding conventions** | Clean safe Rust (`u32`, `usize`, `f32`, `f64`, `i16`), doc comments on public constants/functions, section banner comments (`// ── ... ──`), no extra crate dependencies in `lockstep` | `harness/lockstep/src/{audio,video,lib}.rs` |
| **CI status** | No `.github/workflows/` directory; local-first verification (`cargo test`, `cargo clippy`, `cargo fmt`) | Repo inspection |

### License & Copyleft Boundary (Mixed-License Repository)

Per root [`LICENSE`](../LICENSE), [`LICENSE-MIT`](../LICENSE-MIT), [`LEGAL.md`](../LEGAL.md) §5 & §6.1, and [`harness/LICENSE`](../harness/LICENSE):

| Path | License | Status in This Engagement |
|---|---|---|
| `harness/` (`harness/lockstep/src/{audio,video,lib}.rs`, etc.) | **MIT** (`LICENSE-MIT`, Copyright (c) 2026 Mechanize, Inc.) | **IN SCOPE** — only MIT-licensed files are read, modeled, proved, and modified |
| `candidates/`, `quickstart/`, `spec/`, non-ROM `corpus/`, root configs | **MIT** | Not modified (read-only metadata inspection only) |
| `reference/` (`build-mesen.sh`, `mesen_step.cpp`, `mesen.wasm`) | **GPL-3.0-only** (`LICENSE-GPL3`) | **STRICTLY EXCLUDED** — never read, copied from, linked, or modified |
| `third_party/mesen/` | **GPL-3.0-only** (`third_party/mesen/LICENSE`) | **STRICTLY EXCLUDED** — never read, copied from, linked, or modified |
| `corpus/roms/` | Per-ROM (MIT/BSD/GPL/Unlicense/etc.) | **STRICTLY EXCLUDED** — no ROMs read or executed |

- **Per-file audit of `harness/`:** `grep -rnI -E 'SPDX-License-Identifier|GPL|LGPL|AGPL|MPL|Copyright|derived from|adapted from|based on|Csound|FFTW' harness/` confirmed zero copyleft headers or derived code inside `harness/lockstep/src/`; only `harness/LICENSE` mentions GPL-3.0 to explain why `harness/` itself remains MIT.
- **Optional GPL build flag check:** `harness/lockstep/build.rs` sets `cfg(mesen_available)` **only** if `reference/build-mesen/native/libmesen.a` exists on disk. That file is absent in this checkout; `cfg(mesen_available)` stays disabled and no GPL code is compiled or linked by any build or FFI harness.
- **Effective license of `rattle_opt/`:** **MIT** (matching `harness/LICENSE` and `LICENSE-MIT`), with one-way dependencies on `@rattle_dsp_proofs//dsp_core` (MIT) and `@rattle` (Apache-2.0). `rattle_opt/LICENSE`, `rattle_opt/NOTICE`, and per-file `SPDX-License-Identifier: MIT` headers are included.
- **Hard cleanroom boundary:** `No code, specs, constants, or test vectors from this fork may be copied into $RATTLE_DSP/proofs/dsp_core/.` `/home/offlineartisan/rattle` is strictly read-only in this session.

### Work in Flight (Open & Recent PRs)

Inspected via `gh pr list --repo mechanize-work/gba-eval --state all --limit 50 --json number,title,state,files`:

| PR | State | Files Touched | Overlap with `harness/lockstep/src/{audio,video,lib}.rs` |
|---|---|---|---|
| `#6` | OPEN | `CONTACT.md`, `LEGAL.md`, `README.md` | None |
| `#5` | OPEN | `harness/lockstep/src/replay.rs` | None (`replay.rs` untouched by us) |
| `#4` | MERGED | `corpus/grader.yaml`, `harness/grader/src/main.rs` | None (already in base `e39dc39`) |
| `#3` | MERGED | `.gitmodules`, `LEGAL.md`, `LICENSE`, `NOTICE` | None (already in base `e39dc39`) |
| `#2` | OPEN | `harness/grader/src/wasm_candidate.rs`, `harness/oracle/src/main.rs`, `quickstart/services/...` | None |

Zero open or recent PRs touch `audio.rs`, `video.rs`, or `lib.rs`.

## 2. Intended Execution Environments & Build Matrix

| Target / Preset | Hot-Path Backend | Compiler / Arch | Default FP Contraction | Stack Constraints | Verification Method |
|---|---|---|---|---|---|
| **Linux x86-64 release (`cargo test/build --release`)** | Portable Rust (`lockstep`) + `rustfft` 6.4.1 (AVX/FMA internally for FFT) | `rustc 1.100.1` (LLVM) / x86-64 (`opt-level=3, lto=true, codegen-units=1`) | **OFF** (Rust never contracts `a * b + c` to FMA unless explicit `mul_add`) | 8 MB main thread, 2–8 MB rayon worker threads (`grader` uses `rayon`) | **Run natively** on AMD Ryzen 9 7900X3D (pinned CPU-0 `taskset -c 0`) + Rattle FFI parity |
| **Linux x86-64 debug (`cargo test --workspace`)** | Portable Rust (`opt-level = 1` in `[profile.dev]`) | `rustc 1.100.1` / x86-64 | **OFF** | 2–8 MB | **Run natively** |
| **macOS ARM64 (`aarch64-apple-darwin`)** | Portable Rust (`lockstep`) + `rustfft` | `rustc` / Apple Silicon | **OFF** (Rust never auto-contracts `a * b + c` to FMA) | 8 MB main / 2 MB rayon workers | **Not tested** on remote hardware in this subagent run (subagents do not spawn delegates; linked Apple Silicon machine noted in environment) |
| **Docker quickstart (`quickstart/`)** | Linux x86-64 / ARM64 Rust release build | `rustc` | **OFF** | 2–8 MB | Covered by Linux x86-64 release target |

## 3. Configuration Options

| Option | Default | Effect on Output | Effect on Speed / Memory | Upstream Tests That Build It |
|---|---|---|---|---|
| `cfg(mesen_available)` (auto-set by `build.rs` when `reference/build-mesen/native/libmesen.a` exists) | **OFF** (default clone) | Enables `mod mesen` (GPL native shim); does not alter `audio.rs` or `video.rs` | None on `audio.rs` / `video.rs` | Disabled in default clone; excluded here (GPL) |
| Cargo profile `--release` vs default (`dev`) | `release` (`opt-level=3, lto=true, codegen-units=1, panic="abort"`) for grading; `dev` (`opt-level=1`) for dev tests | **0 ULP identical** (Rust does not contract FP ops across opt-levels) | Release enables LLVM auto-vectorization and LTO | Both `cargo test` and `cargo test --release` |
| `audio_rate: u32` runtime parameter | `32768` (GBA default); `65536` (SOUNDBIAS high-rate) | Changes `hop = (audio_rate/60).max(1)` and mel filterbank bin mapping | Higher rate narrows active bin range (`max_nonzero_bin` 250 at 32768 Hz vs 125 at 65536 Hz) | Tested at `32768`, `65536`, and edge `160` Hz |

## 4. Shipped-Build Impact Truth Table

| File & Function | Executed by Shipped Builds? | Callers in `harness/` |
|---|---|---|
| `harness/lockstep/src/video.rs`: `ssim_floored` | **YES — every frame** (1× ref vs cand + 1× prev_ref vs ref on every motion frame) | `lockstep::lockstep` (`lib.rs:253, 285`), `grader::ref_cache::write` (`ref_cache.rs:180`) |
| `harness/lockstep/src/video.rs`: `luma_mae` | **YES — every frame** | `lockstep::lockstep` (`lib.rs:265`) |
| `harness/lockstep/src/video.rs`: `gmsd` | **YES — public API** (exported in `lockstep::gmsd`) | Public library API (`lib.rs:25`) |
| `harness/lockstep/src/audio.rs`: `LogMelContext`, `log_mel_spectrogram`, `compute_logmel_one` | **YES — every replay** (called by `derive_threshold` and `score_logmel_detailed`) | `lockstep::lockstep` (`lib.rs:308-309`), `grader::ref_cache::write` (`ref_cache.rs:192`) |
| `harness/lockstep/src/lib.rs`: `lockstep()` audio scoring block | **YES — every graded testcase** | `grader/src/main.rs:459` |

Every target file executes directly on all shipped builds; there is no external BLAS/LAPACK or alternative backend that bypasses these functions.

## 5. Numerical & Cross-Backend API Contract (Regime B — `0 ULP`)

1. **Regime B (`0 ULP`, bit-exact IEEE-754):**
   - Every optimized video and audio function preserves **exact IEEE-754 operation order** (no FMA contraction, no algebraic reassociation of floating-point sums) and therefore produces **bit-for-bit identical (`0 ULP`)** `f32`/`f64` outputs vs unmodified `upstream/main` (`e39dc39`).
   - Specifically:
     - **BT.601 luma (`pixel_luma`):** `(0.299f32 * r + 0.587f32 * g) + 0.114f32 * b` with `c8 = (c5 << 3) | (c5 >> 2)` for 5-bit channel `c5 in 0..32`. Exact equivalence to both `f32x8` vectorized arithmetic and 32-entry precomputed `LUMA_R/G/B` LUTs.
     - **`ssim_floored`:** Exact per-10×10-block `(dy in 0..10, dx in 0..10)` accumulation of `(s_r, s_c, ss_r, ss_c, sxy)` and exact block-major `(by in 0..16, bx in 0..24)` accumulation of `sum_defect`.
     - **`luma_mae`:** Exact pixel-major `0..38400` accumulation of `|r_luma[i] - c_luma[i]|`.
     - **`gmsd` & `gradient_magnitude`:** Exact left-to-right Prewitt sums `((((p02 - p00) + p12) - p10) + p22) - p20` and `((((p20 - p00) + p21) - p01) + p22) - p02`, divided by `3.0f32`, then `(gx*gx + gy*gy).sqrt()`, exact 2-pass mean and variance.
     - **`log_mel_spectrogram` & mel filterbank:** Exact `re*re + im*im` power spectrum computed once per bin; exact sparse mel dot product skipping only `w == +0.0` terms where `power[k] >= +0.0` is finite (`e + 0.0 * p == e` in IEEE-754 for `e >= +0.0`); exact `rustfft` 1024-pt FFT using reused scratch via `process_with_scratch`; exact single-pass stereo-left `i16 -> f64` RMS + Hann windowing (preserving odd-length `chunks(2)` semantics).
     - **`lockstep()` audio reuse:** Computes `LogMelContext::new(audio_rate)` and `log_mel_spectrogram(&ctx, &ref_audio)` once instead of twice, preserving the exact `f64 -> f32 -> f64` `tau` truncation (`r.audio_diff_threshold = audio_threshold(...) as f32; ... r.audio_diff_threshold as f64`).
2. **Two References:**
   - **Compatibility reference (Frozen Oracle):** `rattle_opt/oracle/upstream_golden.txt` generated by unmodified `upstream/main` (`e39dc39`), SHA-256 `7fc4e12bcdb27585af301022af9e4e281cb10a9b0ff3ba904339189388469c80`, covering 9 video cases + 9 audio cases (edge cases + realistic replays).
   - **Accuracy reference (Independent Reference):** `rattle_opt/scripts/independent_ref.py`, implementing BT.601 luma, block SSIM, luma MAE, Prewitt GMSD, radix-2 FFT, mel filterbank, and 50-digit `Decimal` RMS from scratch in Python. Verified max diff vs upstream f32/f64 oracle: `ssim=7.48e-7`, `mae=5.16e-7`, `gmsd=4.17e-6`, `extreme_i16 RMS=0.0`, `extreme_i16 l1=0.0` (zero upstream defects).

## 6. Stack Frame Budget

`grader` runs testcases in parallel via `rayon` workers (default Linux thread stack 2–8 MB). Keeping stack scratch small is essential:
- `ssim_floored`: two 240-`f32` row buffers (`1,920 B`) + 5×24 block accumulators (`480 B`) = **~2.4 KB** stack scratch (zero heap allocations; down from 307.2 KB heap/call).
- `luma_mae`: two 240-`f32` row buffers or 8-wide chunks = **< 2 KB** stack scratch (zero heap allocations; down from 307.2 KB heap/call).
- `gmsd`: two 3-row rolling luma buffers (`6 × 240 × 4 = 5,760 B`) = **~5.8 KB** stack scratch (1 heap allocation of 153.6 KB for `gms` vs 5 heap allocations = 768 KB/call).
- `log_mel_spectrogram`: `[f64; 513]` power spectrum buffer (`4,104 B`) on stack; reused `fft_buf` and `fft_scratch` on heap (zero per-frame allocations; eliminates 2.6 MB `left: Vec<f64>` + 599 `rustfft` scratch allocations).
- Every function stays well under the **8 KB** warning gate (and far below the 32 KB hard fail gate).

## 7. Role of Rattle on Each Target

- **x86-64 Linux (`rattle_opt/` on branch `rattle-opt`):** Proved scalar (`base`) and AVX2 SIMD (`opt`) Rattle kernels (`#![total]`, `proved = True`, `0` axioms), compiled into `libgba_eval_rattle.so` and verified via direct Rust FFI parity & pinned CPU-0 multi-arm benchmarks against unmodified upstream and the native Rust backport.
- **Native Rust backport (`perf/lockstep-audio-video`):** Portable safe Rust optimizations in `harness/lockstep/src/{audio,video,lib}.rs` with zero Rattle dependencies. The Rust backport is verified empirically by tests, planted-bug checks, and FFI parity — **never** called "formally verified".
