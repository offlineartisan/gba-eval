#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# End-to-end reproducible hardware-floor verification gate for `mechanize-work/gba-eval` (`harness/lockstep`).
#
# Runs all 7 gates:
#   1. Zen 4 hardware roofline (L1d/L2/L3/DRAM BW, multi-core DRAM 1..12T, LUT/luma, FMA/ALU peak).
#   2. Proved Rattle crates (`dsp_core`, `base`, `opt`, `libgba_eval_rattle.so`, AND `avx512` verdict),
#      0-axiom audit, `dup_scan.py`, `objdump -d` (`0 ud2`, `%ymm` + `%zmm`/`vpermi2d`), and AVX-512 verdict run.
#   3. Rattle planted-bug rejection (5 bugs across `base`, `opt`, and `avx512`).
#   4. Direct Rust FFI parity (`0 ULP` + frozen oracle SHA-256) on `upstream/main`, `perf/lockstep-audio-video`,
#      and `perf/lockstep-audio-video-floor`.
#   5. Native Rust tests (`cargo test -p lockstep --release`), `clippy -D warnings`, 12 native planted-bug checks
#      on `perf/lockstep-audio-video-floor`, and zero `rattle_opt/` leakage check on both PR/floor branches.
#   6. Complete multi-arm pinned CPU-0 + multi-core benchmark:
#        Upstream Shipped | Current PR #7 | Portable Safe Rust | Runtime AVX2 | Runtime AVX-512 |
#        Proved Rattle FFI | Regime C Floor | Multi-Core (1, 2, 4, 6, 12T) L3-hot & DRAM-stream.
#   7. Complete cost (`size`), branch integrity (`perf/lockstep-audio-video == 68da22e`), and cleanroom check.
set -euo pipefail

RATTLE_DSP="${RATTLE_DSP:-/home/offlineartisan/rattle}"
RATTLE_OPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REPO_DIR="$(cd "$RATTLE_OPT_DIR/.." && pwd)"
SCRATCH_ROOT="${SCRATCH_ROOT:-$HOME/scratch/gba-eval-floor-check}"
BUILD_ROOT="$RATTLE_OPT_DIR/build"
DISK_CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"
UPSTREAM_BASE="${UPSTREAM_BASE:-upstream/main}"
PR7_BRANCH="${PR7_BRANCH:-perf/lockstep-audio-video}"
FLOOR_BRANCH="${FLOOR_BRANCH:-perf/lockstep-audio-video-floor}"
PR7_EXPECTED_SHA="68da22eb0137277c8bf1db262a971e06b213f40d"
ORACLE_SHA="7fc4e12bcdb27585af301022af9e4e281cb10a9b0ff3ba904339189388469c80"
CARGO_BIN="${CARGO_BIN:-cargo}"
RUST_TOOLCHAIN="${RUST_TOOLCHAIN:-+1.100.1}"

mkdir -p "$BUILD_ROOT" "$SCRATCH_ROOT" "$DISK_CACHE"
trap 'rm -rf "$SCRATCH_ROOT"' EXIT

echo "=== [1/7] Measured Zen 4 Hardware Roofline (Pinned CPU 0 + Multi-Core DRAM) ==="
gcc -O3 -march=native -pthread "$RATTLE_OPT_DIR/bench_roofline/roofline.c" -o "$SCRATCH_ROOT/roofline"
taskset -c 0 "$SCRATCH_ROOT/roofline"
"$SCRATCH_ROOT/roofline" --multicore

echo ""
echo "=== [2/7] Proved Rattle Crates (dsp_core, base, opt, avx512 verdict) + 0-Axiom + objdump ==="
(
    cd "$RATTLE_OPT_DIR"
    bazel test --nocache_test_results --disk_cache="$DISK_CACHE" \
        @rattle_dsp_proofs//dsp_core:dsp_core_test \
        //base:gba_eval_base_test \
        //opt:gba_eval_opt_test
    bazel build --disk_cache="$DISK_CACHE" \
        //:gba_eval_bridge \
        //:libgba_eval_rattle.so \
        //avx512:gba_eval_avx512
)
cp -f "$RATTLE_OPT_DIR/bazel-bin/libgba_eval_rattle.so" "$BUILD_ROOT/libgba_eval_rattle.so"
cp -f "$RATTLE_OPT_DIR/bazel-bin/avx512/gba_eval_avx512" "$BUILD_ROOT/gba_eval_avx512"
ls -lh "$BUILD_ROOT/libgba_eval_rattle.so" "$BUILD_ROOT/gba_eval_avx512"

if grep -rnE 'proved\s*=\s*False|axioms\s*=|\bunproved\b|\badmit\b|\bsorry\b' \
    "$RATTLE_OPT_DIR/BUILD.bazel" "$RATTLE_OPT_DIR/base" "$RATTLE_OPT_DIR/opt" \
    "$RATTLE_OPT_DIR/avx512" "$RATTLE_OPT_DIR/src" "$RATTLE_OPT_DIR/proofs" \
    "$RATTLE_DSP/proofs/dsp_core"; then
    echo "FAIL: forbidden axiom/unproved token found!"
    exit 1
fi
echo "Zero-axiom audit: PASS"

python3 "$RATTLE_DSP/docs/dsp/tools/dup_scan.py" --min 2 --extra "$RATTLE_OPT_DIR"

KERNEL_UD2=$(objdump -d "$BUILD_ROOT/libgba_eval_rattle.so" \
    | awk '/^[0-9a-f]+ <.*>:/{fn=$0} /\bud2\b/{if (fn !~ /<_overflow>:/ && fn !~ /<_panic>:/) print fn ": " $0}' \
    | wc -l)
YMM_OPS=$(objdump -d "$BUILD_ROOT/libgba_eval_rattle.so" | grep -c '%ymm' || true)
AVX512_VPERMI2=$(objdump -d "$BUILD_ROOT/gba_eval_avx512" | grep -c 'vpermi2d' || true)
AVX512_ZMM=$(objdump -d "$BUILD_ROOT/gba_eval_avx512" | grep -c '%zmm' || true)
AVX512_LUMA_UD2=$(objdump -d "$BUILD_ROOT/gba_eval_avx512" \
    | awk '/^[0-9a-f]+ <.*luma_frame_avx512.*>:/{in_fn=1} /^[0-9a-f]+ <.*>:/ && $0 !~ /luma_frame_avx512/{in_fn=0} in_fn && /\bud2\b/{print}' \
    | wc -l)
echo "objdump audit: so_kernel_ud2=$KERNEL_UD2 so_ymm_ops=$YMM_OPS avx512_vpermi2d=$AVX512_VPERMI2 avx512_zmm_ops=$AVX512_ZMM avx512_luma_ud2=$AVX512_LUMA_UD2"
if [ "$KERNEL_UD2" -ne 0 ] || [ "$AVX512_LUMA_UD2" -ne 0 ]; then
    echo "FAIL: unexpected ud2 in kernel code!"
    exit 1
fi
if [ "$YMM_OPS" -lt 400 ] || [ "$AVX512_VPERMI2" -lt 3 ]; then
    echo "FAIL: missing expected SIMD instructions!"
    exit 1
fi
echo "--- Run proved Rattle AVX-512 verdict binary (pinned CPU 0) ---"
taskset -c 0 "$BUILD_ROOT/gba_eval_avx512"

echo ""
echo "=== [3/7] Rattle Planted-Bug Rejection (5 bugs across base, opt, avx512) ==="
(
    cd "$RATTLE_OPT_DIR"
    python3 - "$DISK_CACHE" <<'PY'
import subprocess, sys
from pathlib import Path

disk_cache = sys.argv[1]

def check_rejected(rel_path, old, new, cmd, target, label):
    p = Path(rel_path)
    orig = p.read_text()
    assert old in orig, f"pattern not found for {label}"
    try:
        p.write_text(orig.replace(old, new, 1))
        args = ["bazel", cmd]
        if cmd == "test":
            args.append("--nocache_test_results")
        args += [f"--disk_cache={disk_cache}", target]
        res = subprocess.run(args, capture_output=True, text=True)
        if res.returncode == 0:
            print(f"FAIL: planted bug '{label}' was NOT rejected!")
            sys.exit(1)
        err = [l for l in (res.stdout + "\n" + res.stderr).splitlines() if l.strip().startswith("error:")]
        print(f"  REJECTED [{label}]: {err[0] if err else 'exit=' + str(res.returncode)}")
    finally:
        p.write_text(orig)

check_rejected("base/src/lib.rt", "{\n    (c5 << 3) | (c5 >> 2)\n}", "{\n    (c5 << 4) | (c5 >> 2)\n}", "test", "//base:gba_eval_base_test", "base:expand5_shift_bug")
check_rejected("opt/src/lib.rt", "let srg = pr + pg;\n    srg + pb", "let srg = pr + pb;\n    srg + pg", "test", "//opt:gba_eval_opt_test", "opt:bt601_luma_swap_bug")
check_rejected("opt/src/lib.rt", "let gx3 = gx2 - p10;", "let gx3 = gx2 + p10;", "test", "//opt:gba_eval_opt_test", "opt:prewitt_sign_bug")
check_rejected("opt/src/lib.rt", "    let im2 = im * im;\n    re2 + im2", "    let im2 = im * im;\n    re2 - im2", "test", "//opt:gba_eval_opt_test", "opt:power_spec_sign_bug")
check_rejected("avx512/src/main.rt", "vpsrld zmm2 zmm0 11,", "vpsrld zmm2 zmm0 12,", "build", "//avx512:gba_eval_avx512", "avx512:vpsrld_shift_bug")
print("Rattle planted-bug checks: PASS (5/5 rejected)")
PY
)

echo ""
echo "=== [4/7] Extract 5 Native Arms & Verify 0-ULP Oracle + FFI Parity ==="
# Arms:
#   upstream  = upstream/main (e39dc39)
#   pr7       = perf/lockstep-audio-video (68da22e)
#   floor     = perf/lockstep-audio-video-floor (Runtime AVX-512 default on Zen 4)
#   avx2      = perf/lockstep-audio-video-floor with has_avx512() forced false
#   scalar    = perf/lockstep-audio-video-floor with has_avx512() & has_avx2() forced false
for arm_name in upstream pr7 floor avx2 scalar; do
    tree="$SCRATCH_ROOT/tree_${arm_name}"
    mkdir -p "$tree"
    case "$arm_name" in
        upstream) ref="$UPSTREAM_BASE" ;;
        pr7)      ref="$PR7_BRANCH" ;;
        *)        ref="$FLOOR_BRANCH" ;;
    esac
    git -C "$REPO_DIR" archive "$ref" -- Cargo.toml harness/lockstep | tar -x -C "$tree"
    cat > "$tree/Cargo.toml" <<'EOF'
[workspace]
resolver = "2"
members = ["harness/lockstep"]

[profile.release]
opt-level = 3
lto = true
codegen-units = 1
panic = "abort"
EOF
    if [ "$arm_name" = "avx2" ]; then
        python3 - "$tree" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
for f in ["harness/lockstep/src/video_simd.rs", "harness/lockstep/src/audio_simd.rs"]:
    p = root / f
    s = p.read_text()
    idx = s.index("pub(crate) fn has_avx512() -> bool {")
    end = s.index("}", idx)
    p.write_text(s[:idx] + "pub(crate) fn has_avx512() -> bool { false }" + s[end+1:])
PY
    elif [ "$arm_name" = "scalar" ]; then
        python3 - "$tree" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
for f in ["harness/lockstep/src/video_simd.rs", "harness/lockstep/src/audio_simd.rs"]:
    p = root / f
    s = p.read_text()
    for fn in ["pub(crate) fn has_avx512() -> bool {", "pub(crate) fn has_avx2() -> bool {"]:
        idx = s.index(fn)
        end = s.index("}", idx)
        s = s[:idx] + fn + " false }" + s[end+1:]
    p.write_text(s)
PY
    fi

    hdir="$SCRATCH_ROOT/harness_${arm_name}"
    mkdir -p "$hdir"
    cp -r "$RATTLE_OPT_DIR/rust_harness/Cargo.toml" "$RATTLE_OPT_DIR/rust_harness/build.rs" "$RATTLE_OPT_DIR/rust_harness/src" "$hdir/"
    lpath="$tree/harness/lockstep"
    sed -i "s|path = \"../../harness/lockstep\"|path = \"$lpath\"|" "$hdir/Cargo.toml"
    sed -i "s|let manifest_dir = PathBuf::from(env!(\"CARGO_MANIFEST_DIR\"));|let _manifest_dir = PathBuf::from(env!(\"CARGO_MANIFEST_DIR\"));|" "$hdir/build.rs"
    sed -i "s|manifest_dir.parent().unwrap().join(\"build\")|PathBuf::from(\"$BUILD_ROOT\")|" "$hdir/build.rs"
    (cd "$hdir" && "$CARGO_BIN" "$RUST_TOOLCHAIN" build --release >/dev/null 2>&1)
done

for arm_name in upstream pr7 scalar avx2 floor; do
    echo "--- Parity ($arm_name) vs frozen oracle & libgba_eval_rattle.so ---"
    "$SCRATCH_ROOT/harness_${arm_name}/target/release/gba_eval_rattle_harness" --verify-oracle "$ORACLE_SHA"
    "$SCRATCH_ROOT/harness_${arm_name}/target/release/gba_eval_rattle_harness" --ffi-parity | tail -n 2
done
echo "--- Independent Python f64/Decimal Reference ---"
(cd "$REPO_DIR" && python3 "$RATTLE_OPT_DIR/scripts/independent_ref.py")

echo ""
echo "=== [5/7] Native Tests, Clippy, 12 Planted-Bug Checks & Zero-Leakage Audit ==="
for br in "$PR7_BRANCH" "$FLOOR_BRANCH"; do
    if git -C "$REPO_DIR" diff --name-only "$UPSTREAM_BASE...$br" \
        | grep -E '(^|/)rattle_opt/|\.rt$|\.antt$|MODULE\.bazel|BUILD\.bazel'; then
        echo "FAIL: Rattle leakage detected on $br!"
        exit 1
    fi
    echo "Zero rattle_opt leakage on $br: PASS"
done

(
    cd "$SCRATCH_ROOT/tree_floor"
    "$CARGO_BIN" "$RUST_TOOLCHAIN" test -p lockstep --release
    "$CARGO_BIN" "$RUST_TOOLCHAIN" clippy -p lockstep --all-targets -- -D warnings
    python3 - "$CARGO_BIN" "$RUST_TOOLCHAIN" <<'PY'
import subprocess, sys
from pathlib import Path

cargo_bin, tc = sys.argv[1], sys.argv[2]

def check_red(rel_path, old, new, label):
    p = Path(rel_path)
    orig = p.read_text()
    assert old in orig, f"pattern not found for {label}"
    try:
        p.write_text(orig.replace(old, new, 1))
        res = subprocess.run([cargo_bin, tc, "test", "-p", "lockstep"], capture_output=True, text=True)
        if res.returncode == 0:
            print(f"FAIL: native planted bug '{label}' stayed GREEN!")
            sys.exit(1)
        failed = [l.strip() for l in res.stdout.splitlines() if "FAILED" in l and l.startswith("test ")]
        print(f"  CAUGHT [{label}]: {', '.join(failed) if failed else 'compile/test error'}")
    finally:
        p.write_text(orig)

check_red("harness/lockstep/src/video.rs", "pub(crate) const LUMA_R: [f32; 32] = make_luma_lut(0.299);", "pub(crate) const LUMA_R: [f32; 32] = make_luma_lut(0.300);", "video:luma_lut_coeff")
check_red("harness/lockstep/src/video.rs", "if block_defect >= SSIM_FLOORED_PERCEPTUAL_FLOOR {", "if block_defect > 0.5 {", "video:ssim_floor_gate_hi")
check_red("harness/lockstep/src/video.rs", "if block_defect >= SSIM_FLOORED_PERCEPTUAL_FLOOR {", "if block_defect >= 0.01 {", "video:ssim_floor_gate_lo")
check_red("harness/lockstep/src/video.rs", "let last = GBA_W - 1;\n    out[last] = prewitt_px(\n        prev[last - 1], prev[last], prev[last],", "let last = GBA_W - 1;\n    out[last] = prewitt_px(\n        prev[last - 1], prev[last], 0.0,", "video:gmsd_right_border")
check_red("harness/lockstep/src/video.rs", "((y - 1) % 3, y % 3, y % 3)", "((y - 1) % 3, y % 3, 1)", "video:gmsd_bottom_border")
check_red("harness/lockstep/src/audio.rs", "let len = last_nz - k_start + 1;", "let len = last_nz - k_start;", "audio:sparse_mel_span_len")
check_red("harness/lockstep/src/audio.rs", "let n_left = stereo_i16.len().div_ceil(2);", "let n_left = stereo_i16.len() / 2;", "audio:odd_stereo_div_ceil")
check_red("harness/lockstep/src/lib.rs", "r.audio_diff_threshold = audio::audio_threshold(&ref_spec, &ref_flags) as f32;", "r.audio_diff_threshold = 1.0;", "lib:shared_audio_tau")
check_red("harness/lockstep/src/video_simd.rs", "let vg = _mm512_permutex2var_ps(self.g_lo, _mm512_srli_epi32::<11>(px), self.g_hi);", "let vg = _mm512_permutex2var_ps(self.g_lo, _mm512_srli_epi32::<12>(px), self.g_hi);", "video_simd:avx512_g_shift")
check_red("harness/lockstep/src/video_simd.rs", "let mask14: __mmask16 = 0x3FFF;", "let mask14: __mmask16 = 0x1FFF;", "video_simd:avx512_prewitt_tail_mask")
check_red("harness/lockstep/src/audio_simd.rs", "let left_i32 = _mm512_srai_epi32::<16>(_mm512_slli_epi32::<16>(v));", "let left_i32 = _mm512_srai_epi32::<16>(v);", "audio_simd:avx512_left_channel_extract")
check_red("harness/lockstep/src/video.rs", "if start > 0 {\n                    prime_prev_ref(ref_frames[start - 1], &mut prev_fb, &mut prev_luma);\n                }", "if start > 0 {\n                    prime_prev_ref(ref_frames[start], &mut prev_fb, &mut prev_luma);\n                }", "video:parallel_boundary_prime")
print("Native planted-bug checks: PASS (12/12 caught)")
PY
)

echo ""
echo "=== [6/7] Full Multi-Arm Pinned CPU-0 + Regime C + Multi-Core Benchmark ==="
echo "CPU: $(lscpu | awk -F: '/Model name/{gsub(/^ +/,"",$2); print $2; exit}')"
echo "Compiler: $(rustc "$RUST_TOOLCHAIN" --version)"
for arm_name in upstream pr7 scalar avx2 floor; do
    echo "--- Arm ($arm_name) [20 rounds, pinned CPU 0] ---"
    taskset -c 0 "$SCRATCH_ROOT/harness_${arm_name}/target/release/gba_eval_rattle_harness" --bench rust 20
done
echo "--- Arm (rattle-base FFI) [20 rounds, pinned CPU 0] ---"
taskset -c 0 "$SCRATCH_ROOT/harness_floor/target/release/gba_eval_rattle_harness" --bench rattle-base 20
echo "--- Arm (rattle-opt FFI) [20 rounds, pinned CPU 0] ---"
taskset -c 0 "$SCRATCH_ROOT/harness_floor/target/release/gba_eval_rattle_harness" --bench rattle-opt 20

echo "--- Component Profiler (floor), Regime C & Multi-Core (1, 2, 4, 6, 12T) ---"
RC_DIR="$SCRATCH_ROOT/regime_c_pkg"
mkdir -p "$RC_DIR"
cp -r "$RATTLE_OPT_DIR/bench_roofline/Cargo.toml" "$RATTLE_OPT_DIR/bench_roofline/src" "$RC_DIR/"
sed -i "s|path = \"../../harness/lockstep\"|path = \"$SCRATCH_ROOT/tree_floor/harness/lockstep\"|" "$RC_DIR/Cargo.toml"
(cd "$RC_DIR" && CARGO_TARGET_DIR="$SCRATCH_ROOT/rc_target" "$CARGO_BIN" "$RUST_TOOLCHAIN" build --release --bins >/dev/null 2>&1)
taskset -c 0 "$SCRATCH_ROOT/rc_target/release/lockstep_profiler"
taskset -c 0 "$SCRATCH_ROOT/rc_target/release/regime_c_and_mc" --regime-c
"$SCRATCH_ROOT/rc_target/release/regime_c_and_mc" --multicore

echo ""
echo "=== [7/7] Complete Cost, Branch Integrity & Cleanroom Audit ==="
for label in upstream pr7 floor; do
    tree="$SCRATCH_ROOT/tree_${label}"
    mkdir -p "$tree/harness/lockstep/examples"
    cat > "$tree/harness/lockstep/examples/size_probe.rs" <<'EOF'
use lockstep::{audio, video, GBA_PIXELS};
fn main() {
    let a = Box::new([0x0012_3456u32; GBA_PIXELS]);
    let b = Box::new([0x0065_4321u32; GBA_PIXELS]);
    let s = video::ssim_floored(&a, &b) + video::luma_mae(&a, &b) + video::gmsd(&a, &b);
    let pcm = vec![1000i16; 4096];
    let tau = audio::derive_threshold(&pcm, 32768);
    let sc = audio::score_logmel_detailed(&pcm, &pcm, 32768, tau).map_or(0.0, |x| x.mean);
    println!("{s} {sc}");
}
EOF
    (cd "$tree" && "$CARGO_BIN" "$RUST_TOOLCHAIN" build --release --example size_probe >/dev/null 2>&1)
    echo "--- size ($label) ---"
    size "$tree/target/release/examples/size_probe"
done

PR7_ACTUAL_SHA=$(git -C "$REPO_DIR" rev-parse "$PR7_BRANCH")
if [ "$PR7_ACTUAL_SHA" != "$PR7_EXPECTED_SHA" ]; then
    echo "FAIL: $PR7_BRANCH moved from $PR7_EXPECTED_SHA to $PR7_ACTUAL_SHA!"
    exit 1
fi
echo "Branch $PR7_BRANCH untouched ($PR7_ACTUAL_SHA): PASS"

echo "--- Diff stat ($PR7_BRANCH...$FLOOR_BRANCH) ---"
git -C "$REPO_DIR" diff --stat "$PR7_BRANCH...$FLOOR_BRANCH"

if [ -n "$(git -C "$RATTLE_DSP" status --short proofs/)" ]; then
    echo "FAIL: $RATTLE_DSP/proofs has uncommitted changes!"
    exit 1
fi
echo "Cleanroom \$RATTLE_DSP/proofs check: PASS"
echo "=== ALL GBA-EVAL HARDWARE FLOOR CHECKS PASSED ==="
