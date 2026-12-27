// SPDX-License-Identifier: MIT
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let lib_dir = manifest_dir.parent().unwrap().join("build");
    println!("cargo:rerun-if-changed={}", lib_dir.join("libgba_eval_rattle.so").display());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=gba_eval_rattle");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
}
