#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# End-to-end reproducible verification gate for gba-eval (`harness/lockstep`) Rattle optimization.
# Runs:
#   1. Portable Rattle proofs (`dsp_core`, `base`, `opt`, `gba_eval_bridge`, `libgba_eval_rattle.so`),
#      0-axiom audit, `dup_scan.py`, and `objdump -d` (`0 ud2` in kernels, AVX2 `%ymm` presence).
#   2. Rattle planted-bug rejection (4 deliberate bugs across `base` and `opt`).
#   3. Independent Python reference (`independent_ref.py`) vs frozen upstream golden oracle.
#   4. Direct Rust FFI parity (`upstream/main` and `perf/lockstep-audio-video` vs `rattle-base`/`rattle-opt`, 0 ULP).
#   5. Native Rust tests (`cargo test -p lockstep --release`, `clippy -D warnings`), 8 native planted-bug checks,
#      and zero `rattle_opt/` leakage check on `perf/lockstep-audio-video`.
#   6. Pinned CPU-0 (`taskset -c 0`) 4-arm multi-arm benchmark (20 rounds after 3 warmup).
#   7. Complete cost comparison (linked binary `size`, lines changed, clean `$RATTLE_DSP` status).
set -euo pipefail

RATTLE_DSP="${RATTLE_DSP:-/home/offlineartisan/rattle}"
RATTLE_OPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REPO_DIR="$(cd "$RATTLE_OPT_DIR/.." && pwd)"
BUILD_ROOT="$RATTLE_OPT_DIR/build"
DISK_CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"
BACKPORT_BRANCH="${BACKPORT_BRANCH:-perf/lockstep-audio-video}"
UPSTREAM_BASE="${UPSTREAM_BASE:-upstream/main}"
ORACLE_SHA="7fc4e12bcdb27585af301022af9e4e281cb10a9b0ff3ba904339189388469c80"
CARGO_BIN="${CARGO_BIN:-cargo}"
RUST_TOOLCHAIN="${RUST_TOOLCHAIN:-+1.100.1}"

mkdir -p "$BUILD_ROOT" "$DISK_CACHE"

echo "=== [1/7] Portable Rattle proofs + 0-axiom audit + dup_scan + objdump ==="
(
    cd "$RATTLE_OPT_DIR"
    bazel test --nocache_test_results --disk_cache="$DISK_CACHE" \
        @rattle_dsp_proofs//dsp_core:dsp_core_test \
        //base:gba_eval_base_test \
        //opt:gba_eval_opt_test
    bazel build --disk_cache="$DISK_CACHE" //:gba_eval_bridge //:libgba_eval_rattle.so
)
cp -f "$RATTLE_OPT_DIR/bazel-bin/libgba_eval_rattle.so" "$BUILD_ROOT/libgba_eval_rattle.so"
ls -lh "$BUILD_ROOT/libgba_eval_rattle.so"

if grep -rnE 'proved\s*=\s*False|axioms\s*=|\bunproved\b|\badmit\b|\bsorry\b' \
    "$RATTLE_OPT_DIR/BUILD.bazel" "$RATTLE_OPT_DIR/base" "$RATTLE_OPT_DIR/opt" \
    "$RATTLE_OPT_DIR/src" "$RATTLE_OPT_DIR/proofs" "$RATTLE_DSP/proofs/dsp_core"; then
    echo "FAIL: forbidden axiom/unproved token found!"
    exit 1
fi
echo "Zero-axiom audit: PASS"

python3 "$RATTLE_DSP/docs/dsp/tools/dup_scan.py" --min 2 --extra "$RATTLE_OPT_DIR"

KERNEL_UD2=$(objdump -d "$BUILD_ROOT/libgba_eval_rattle.so" \
    | awk '/^[0-9a-f]+ <.*>:/{fn=$0} /\bud2\b/{if (fn !~ /<_overflow>:/ && fn !~ /<_panic>:/) print fn ": " $0}' \
    | wc -l)
YMM_OPS=$(objdump -d "$BUILD_ROOT/libgba_eval_rattle.so" | grep -c '%ymm' || true)
echo "objdump audit: kernel_ud2=$KERNEL_UD2 avx2_ymm_ops=$YMM_OPS"
if [ "$KERNEL_UD2" -ne 0 ]; then
    echo "FAIL: unexpected ud2 in kernel code!"
    exit 1
fi
if [ "$YMM_OPS" -lt 100 ]; then
    echo "FAIL: expected AVX2 ymm instructions in libgba_eval_rattle.so!"
    exit 1
fi

echo "=== [2/7] Rattle planted-bug rejection checks (4 bugs across base & opt) ==="
(
    cd "$RATTLE_OPT_DIR"
    python3 - "$DISK_CACHE" <<'PY'
import subprocess, sys
from pathlib import Path

disk_cache = sys.argv[1]

def check_rejected(rel_path, old, new, target, label):
    p = Path(rel_path)
    orig = p.read_text()
    assert old in orig, f"pattern not found for {label}"
    try:
        p.write_text(orig.replace(old, new, 1))
        res = subprocess.run(
            ["bazel", "test", "--nocache_test_results", f"--disk_cache={disk_cache}", target],
            capture_output=True, text=True
        )
        if res.returncode == 0:
            print(f"FAIL: planted bug '{label}' was NOT rejected!")
            sys.exit(1)
        err = [l for l in (res.stdout + "\n" + res.stderr).splitlines() if l.strip().startswith("error:")]
        print(f"  REJECTED [{label}]: {err[0] if err else 'exit=' + str(res.returncode)}")
    finally:
        p.write_text(orig)

check_rejected("base/src/lib.rt", "{\n    (c5 << 3) | (c5 >> 2)\n}", "{\n    (c5 << 4) | (c5 >> 2)\n}", "//base:gba_eval_base_test", "base:expand5_shift_bug")
check_rejected("opt/src/lib.rt", "let srg = pr + pg;\n    srg + pb", "let srg = pr + pb;\n    srg + pg", "//opt:gba_eval_opt_test", "opt:bt601_luma_swap_bug")
check_rejected("opt/src/lib.rt", "let gx3 = gx2 - p10;", "let gx3 = gx2 + p10;", "//opt:gba_eval_opt_test", "opt:prewitt_sign_bug")
check_rejected("opt/src/lib.rt", "    let im2 = im * im;\n    re2 + im2", "    let im2 = im * im;\n    re2 - im2", "//opt:gba_eval_opt_test", "opt:power_spec_sign_bug")
print("Rattle planted-bug checks: PASS (4/4 rejected)")
PY
)

echo "=== [3/7] Independent Python reference vs frozen upstream golden oracle ==="
python3 "$RATTLE_OPT_DIR/scripts/independent_ref.py" "$RATTLE_OPT_DIR/oracle/upstream_golden.txt"

echo "=== [4/7] Extract upstream & backport trees and run Direct Rust FFI parity (0 ULP) ==="
UPSTREAM_TREE="$BUILD_ROOT/upstream_tree"
BACKPORT_TREE="$BUILD_ROOT/backport_tree"
rm -rf "$UPSTREAM_TREE" "$BACKPORT_TREE"
mkdir -p "$UPSTREAM_TREE" "$BACKPORT_TREE"
git -C "$REPO_DIR" archive "$UPSTREAM_BASE" -- Cargo.toml harness/lockstep | tar -x -C "$UPSTREAM_TREE"
git -C "$REPO_DIR" archive "$BACKPORT_BRANCH" -- Cargo.toml harness/lockstep | tar -x -C "$BACKPORT_TREE"

# Restrict archived workspaces to harness/lockstep for fast standalone builds
for tree in "$UPSTREAM_TREE" "$BACKPORT_TREE"; do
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
done

# Build two FFI harness binaries: one linked against upstream/main lockstep, one against backport lockstep
for arm_name in upstream backport; do
    hdir="$BUILD_ROOT/harness_${arm_name}"
    rm -rf "$hdir" && mkdir -p "$hdir"
    cp -r "$RATTLE_OPT_DIR/rust_harness/Cargo.toml" "$RATTLE_OPT_DIR/rust_harness/build.rs" "$RATTLE_OPT_DIR/rust_harness/src" "$hdir/"
    if [ "$arm_name" = "upstream" ]; then
        lpath="$UPSTREAM_TREE/harness/lockstep"
    else
        lpath="$BACKPORT_TREE/harness/lockstep"
    fi
    sed -i "s|path = \"../../harness/lockstep\"|path = \"$lpath\"|" "$hdir/Cargo.toml"
    sed -i "s|let manifest_dir = PathBuf::from(env!(\"CARGO_MANIFEST_DIR\"));|let _manifest_dir = PathBuf::from(env!(\"CARGO_MANIFEST_DIR\"));|" "$hdir/build.rs"
    sed -i "s|manifest_dir.parent().unwrap().join(\"build\")|PathBuf::from(\"$BUILD_ROOT\")|" "$hdir/build.rs"
    (cd "$hdir" && "$CARGO_BIN" "$RUST_TOOLCHAIN" build --release)
done

echo "--- Parity: upstream-shipped vs oracle & libgba_eval_rattle.so ---"
"$BUILD_ROOT/harness_upstream/target/release/gba_eval_rattle_harness" --verify-oracle "$ORACLE_SHA"
"$BUILD_ROOT/harness_upstream/target/release/gba_eval_rattle_harness" --ffi-parity

echo "--- Parity: native-backport vs oracle & libgba_eval_rattle.so ---"
"$BUILD_ROOT/harness_backport/target/release/gba_eval_rattle_harness" --verify-oracle "$ORACLE_SHA"
"$BUILD_ROOT/harness_backport/target/release/gba_eval_rattle_harness" --ffi-parity

echo "=== [5/7] Native Rust backport tests, clippy, planted bugs & zero-leakage audit ==="
if git -C "$REPO_DIR" diff --name-only "$UPSTREAM_BASE...$BACKPORT_BRANCH" \
    | grep -E '(^|/)rattle_opt/|\.rt$|\.antt$|MODULE\.bazel|BUILD\.bazel'; then
    echo "FAIL: Rattle leakage detected on $BACKPORT_BRANCH!"
    exit 1
fi
echo "Zero rattle_opt leakage on $BACKPORT_BRANCH: PASS"

(
    cd "$BACKPORT_TREE"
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

check_red("harness/lockstep/src/video.rs", "const LUMA_R: [f32; 32] = make_luma_lut(0.299);", "const LUMA_R: [f32; 32] = make_luma_lut(0.300);", "video:luma_lut_coeff")
check_red("harness/lockstep/src/video.rs", "if block_defect >= SSIM_FLOORED_PERCEPTUAL_FLOOR {", "if block_defect > 0.5 {", "video:ssim_floor_gate_hi")
check_red("harness/lockstep/src/video.rs", "if block_defect >= SSIM_FLOORED_PERCEPTUAL_FLOOR {", "if block_defect >= 0.01 {", "video:ssim_floor_gate_lo")
check_red("harness/lockstep/src/video.rs", "let last = GBA_W - 1;\n    out[last] = prewitt_px(\n        prev[last - 1], prev[last], prev[last],", "let last = GBA_W - 1;\n    out[last] = prewitt_px(\n        prev[last - 1], prev[last], 0.0,", "video:gmsd_right_border")
check_red("harness/lockstep/src/video.rs", "((y - 1) % 3, y % 3, y % 3)", "((y - 1) % 3, y % 3, 1)", "video:gmsd_bottom_border")
check_red("harness/lockstep/src/audio.rs", "let len = last_nz - k_start + 1;", "let len = last_nz - k_start;", "audio:sparse_mel_span_len")
check_red("harness/lockstep/src/audio.rs", "let n_left = stereo_i16.len().div_ceil(2);", "let n_left = stereo_i16.len() / 2;", "audio:odd_stereo_div_ceil")
check_red("harness/lockstep/src/lib.rs", "r.audio_diff_threshold = audio::audio_threshold(&ref_spec, &ref_flags) as f32;", "r.audio_diff_threshold = 1.0;", "lib:shared_audio_tau")
print("Native planted-bug checks: PASS (8/8 caught)")
PY
)

echo "=== [6/7] Pinned CPU-0 4-arm multi-arm benchmark (20 rounds after 3 warmup) ==="
echo "CPU: $(lscpu | awk -F: '/Model name/{gsub(/^ +/,"",$2); print $2; exit}')"
echo "Compiler: $(rustc "$RUST_TOOLCHAIN" --version)"
echo "--- Arm 1: upstream-shipped ---"
taskset -c 0 "$BUILD_ROOT/harness_upstream/target/release/gba_eval_rattle_harness" --bench rust 20
echo "--- Arm 2: native-backport ---"
taskset -c 0 "$BUILD_ROOT/harness_backport/target/release/gba_eval_rattle_harness" --bench rust 20
echo "--- Arm 3: rattle-base (FFI) ---"
taskset -c 0 "$BUILD_ROOT/harness_backport/target/release/gba_eval_rattle_harness" --bench rattle-base 20
echo "--- Arm 4: rattle-opt (FFI) ---"
taskset -c 0 "$BUILD_ROOT/harness_backport/target/release/gba_eval_rattle_harness" --bench rattle-opt 20

echo "=== [7/7] Complete cost & cleanroom boundary audit ==="
for label in upstream backport; do
    tree="$BUILD_ROOT/${label}_tree"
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

echo "--- Diff stat ($UPSTREAM_BASE...$BACKPORT_BRANCH) ---"
git -C "$REPO_DIR" diff --stat "$UPSTREAM_BASE...$BACKPORT_BRANCH"

echo "--- Cleanroom check (\$RATTLE_DSP/proofs untouched) ---"
if [ -n "$(git -C "$RATTLE_DSP" status --short proofs/)" ]; then
    echo "FAIL: $RATTLE_DSP/proofs has uncommitted changes!"
    git -C "$RATTLE_DSP" status --short proofs/
    exit 1
fi
echo "Cleanroom \$RATTLE_DSP/proofs check: PASS"
echo "=== ALL GBA-EVAL RATTLE OPT CHECKS PASSED ==="
