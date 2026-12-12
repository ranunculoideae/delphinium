//! Compiles D3D12 Memory Allocator and the layer's two C functions over it (`d3d12ma/`), for
//! `src/texheap.rs`, and our compute passes (`src/passes/<name>.hlsl`, for `src/rt.rs` and
//! `src/heapfeed.rs`) into `OUT_DIR/passes/<name>.dxil`. Only a Windows target has D3D12.

use std::path::Path;
use std::process::Command;

#[path = "build_dxc.rs"]
mod build_dxc;

fn main() {
    println!("cargo:rerun-if-changed=d3d12ma");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include("d3d12ma")
        .file("d3d12ma/D3D12MemAlloc.cpp")
        .file("d3d12ma/shim.cpp")
        .warnings(false)
        .compile("delphinium_d3d12ma");
    passes();
}

/// Each pass with dxc, at build time: no compiler of the system's is needed at run time (Wine's
/// lacks what they use). Shader model 6.0; validated, which signs the container (native D3D12
/// refuses an unsigned one outside developer mode); reflection and debug parts stripped.
fn passes() {
    println!("cargo:rerun-if-changed=src/passes");
    println!("cargo:rerun-if-env-changed=DXC");
    let out = Path::new(&std::env::var_os("OUT_DIR").expect("OUT_DIR")).join("passes");
    std::fs::create_dir_all(&out).expect("OUT_DIR/passes");
    let dxc = build_dxc::dxc();
    for from in std::fs::read_dir("src/passes").expect("src/passes").flatten().map(|e| e.path()) {
        if from.extension().is_none_or(|e| e != "hlsl") {
            continue;
        }
        let to = out.join(from.file_stem().expect("a name")).with_extension("dxil");
        let run = Command::new(&dxc)
            .args(["-nologo", "-T", "cs_6_0", "-E", "main", "-HV", "2021", "-O3", "-Qstrip_reflect", "-Qstrip_debug"])
            .arg(&from)
            .arg("-Fo")
            .arg(&to)
            .output()
            .unwrap_or_else(|e| panic!("dxc ({}) did not start: {e}; name the compiler in DXC", dxc.display()));
        assert!(run.status.success(), "{}:\n{}", from.display(), String::from_utf8_lossy(&run.stderr));
    }
}
