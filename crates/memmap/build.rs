use std::{env, process::Command};

fn main() {
    if env::var_os("CARGO_FEATURE_BENCHMARKS").is_none() {
        return;
    }
    assert_eq!(
        env::var("TARGET").unwrap(),
        "x86_64-pc-windows-msvc",
        "This benchmark uses the Windows x64 D3D11 backend"
    );
    for path in [
        "native/build.ps1",
        "native/backend.cpp",
        "native/resident_queue.h",
    ] {
        println!("cargo:rerun-if-changed={path}");
    }
    let output = env::var("OUT_DIR").unwrap();
    let mut build = Command::new("powershell.exe");
    build.args([
        "-NoProfile",
        "-File",
        "native/build.ps1",
        "-OutputDir",
        &output,
    ]);
    let status = build.status().expect("starting the Visual C++ build");
    assert!(status.success(), "Visual C++ backend build failed");
    println!("cargo:rustc-link-search=native={output}");
    println!("cargo:rustc-link-lib=static=memmap_native");
    // Only --mirror needs HIP. Preserve the original D3D11-only entry points.
    println!("cargo:rustc-link-arg-bin=memmap=/DELAYLOAD:amdhip64_7.dll");
    println!("cargo:rustc-link-arg-bin=memmap=delayimp.lib");
    for library in ["dxgi", "d3d11", "d3d12", "d3dcompiler", "avrt"] {
        println!("cargo:rustc-link-lib={library}");
    }
}
