"""Build the mapper probe against a committed Delphinium or LARP tree and run one case."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
SECTIONS = ("section_raw", "section_reported", "section_producer", "section_locks",
            "section_download_raw", "section_download_reported", "section_download_batched", "committed_raw",
            "committed_producer", "committed_profile", "committed_single", "committed_locks", "committed_lifetime")


def git(source, *args):
    return subprocess.check_output(["git", "-C", source, *args])


def write_if_changed(path, data):
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)


def build(source, mode):
    source = source.resolve()
    revision = git(source, "rev-parse", "HEAD").decode().strip()
    root = WORKSPACE / "target" / "mapper-replay"
    root.mkdir(parents=True, exist_ok=True)
    work = root / revision[:12]
    if not work.exists():
        subprocess.run(["git", "clone", "--quiet", "--local", source, work], check=True)
        git(work, "checkout", "--detach", revision)
    if git(work, "rev-parse", "HEAD").decode().strip() != revision:
        raise RuntimeError("unexpected benchmark checkout")
    gpu = "d3d12x" if (work / "crates/d3d12x").is_dir() else "larp-gpu"
    ident = gpu.replace("-", "_")
    src = work / "crates" / gpu / "src"
    supports_writers = (src / "section_ram.rs").is_file()
    adapters = {
        "lib.rs": "pub mod mapper_benchmark;" + ("\npub mod mapper_section_checks;" if supports_writers else ""),
        "shadow.rs": """
pub(crate) fn benchmark_keep_exact(address: u64, bytes: u64) {
    let shadow = find(address, bytes).unwrap();
    shadow.card.as_ref().unwrap().gpu_writable.store(true, Ordering::Release);
}
""" if b"gpu_writable: AtomicBool" in git(work, "show", f"HEAD:crates/{gpu}/src/shadow.rs")
        else "pub(crate) fn benchmark_keep_exact(_: u64, _: u64) {}",
        "list.rs": """
pub(crate) fn benchmark_copy(list: &crate::host::HostList, dst: u64, src: u64, bytes: u64) -> bool {
    copy_owned(list, dst, src, bytes)
}
pub(crate) fn benchmark_detach(host: crate::host::HostList) -> Detached {
    Detached { host, _uploads: Vec::new(), _state: None }
}
""",
    }
    if b"section: Option<SectionUpload>" in git(work, "show", f"HEAD:crates/{gpu}/src/shadow.rs"):
        adapters["shadow.rs"] += """
pub(crate) fn benchmark_section_imported(address: u64, bytes: u64) -> bool {
    find(address, bytes).is_some_and(|shadow| shadow.card.as_ref().is_some_and(|card| card.section.is_some()))
}
"""
    else:
        adapters["shadow.rs"] += "\npub(crate) fn benchmark_section_imported(_: u64, _: u64) -> bool { false }"
    for name, adapter in adapters.items():
        original = git(work, "show", f"HEAD:crates/{gpu}/src/{name}")
        if name == "shadow.rs":
            token = b"return (source, section.span.offset, Some(lease));"
            original = original.replace(token, b"BENCHMARK_IMPORTED.fetch_add(1, Ordering::Relaxed);\n" + token)
            adapter += "\npub(crate) static BENCHMARK_IMPORTED: AtomicU64 = AtomicU64::new(0);"
            token = b"s.staging.taken(send.arena, number);"
            if original.count(token) != 1:
                raise RuntimeError("unknown object upload retirement path")
            original = original.replace(token, b"""
        if send.copy.uploaded() {
            BENCHMARK_OBJECT_BYTES.fetch_add(send.len, Ordering::Relaxed);
            BENCHMARK_OBJECT_SENDS.fetch_add(1, Ordering::Relaxed);
        }
        """ + token)
            adapter += "\npub(crate) static BENCHMARK_OBJECT_BYTES: AtomicU64 = AtomicU64::new(0);"
            adapter += "\npub(crate) static BENCHMARK_OBJECT_SENDS: AtomicU64 = AtomicU64::new(0);"
        write_if_changed(src / name, original + b"\n" + adapter.encode() + b"\n")
    # Observe bytes whose physical write lease was actually handed to a GPU
    # fence. The isolated probe never changes eligibility or retirement.
    original = git(work, "show", f"HEAD:crates/{gpu}/src/host.rs")
    if b"static DIRECT_UPLOAD_BYTES: AtomicU64" in original and b"section_ram::DIRECT_DOWNLOAD_BYTES" in original:
        write_if_changed(src / "host.rs", original + b"""
pub(crate) fn benchmark_upload_bytes() -> u64 { DIRECT_UPLOAD_BYTES.load(Ordering::Relaxed) }
pub(crate) fn benchmark_direct_bytes() -> u64 { crate::section_ram::DIRECT_DOWNLOAD_BYTES.load(Ordering::Relaxed) }
""")
    else:
        token = b"d.lease.submitted("
        add = b"BENCHMARK_DIRECT_BYTES.fetch_add(d.bytes as u64, std::sync::atomic::Ordering::Relaxed);\n"
        original = original.replace(token, add + token)
        uploads = [s for s in (b"let (source, offset, lease) = shadow.upload_source(staging, ranges);",
                                b"let (source, offset, lease) = shadow.upload_source(ranges);")
                   if s in original]
        if supports_writers and len(uploads) != 1:
            raise RuntimeError("unknown native upload recording path")
        for upload in uploads:
            original = original.replace(upload, upload + b"""
                            if lease.is_some() {
                                BENCHMARK_UPLOAD_BYTES.fetch_add(ranges.iter().map(|&(a,b)| (b-a) as u64).sum(), Ordering::Relaxed);
                            }
    """)
        write_if_changed(src / "host.rs", original + b"""
    static BENCHMARK_UPLOAD_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static BENCHMARK_DIRECT_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    pub(crate) fn benchmark_upload_bytes() -> u64 { BENCHMARK_UPLOAD_BYTES.load(Ordering::Relaxed) }
    pub(crate) fn benchmark_direct_bytes() -> u64 {
        BENCHMARK_DIRECT_BYTES.load(std::sync::atomic::Ordering::Relaxed)
    }
    """)
    if supports_writers:
        write_if_changed(src / "mapper_section_checks.rs", (HERE / "section_checks.rs").read_bytes())
    write_if_changed(src / "mapper_benchmark.rs", (HERE / "mapper.rs").read_bytes())
    (src / "bin").mkdir(exist_ok=True)
    write_if_changed(src / "bin/mapper.rs", f"fn main() {{ {ident}::mapper_benchmark::run(); }}\n".encode())
    package, binary = gpu, "mapper"
    if mode in SECTIONS:
        merged = (work / "crates/loader/src/hle").is_dir()
        package = "loader" if merged else "larp-hle"
        hle_src = "crates/loader/src/hle" if merged else "crates/larp-hle/src"
        binary = "mapper_section"
        if not mode.endswith(("_raw", "_single")) and not supports_writers:
            raise RuntimeError(f"{source.name} at {revision} has no section writer")
        code = (HERE / "section.rs").read_bytes().replace(
            b"#[cfg(reported_section)]", b"" if supports_writers else b"#[cfg(any())]")
        if not merged:
            code = code.replace(b"loader::hle::", b"larp_hle::")
        code = code.replace(b"d3d12x::", ident.encode() + b"::")
        code = code.replace(b"#[cfg(legacy_section)]", b"#[cfg(any())]" if supports_writers else b"")
        managed_free = b'pub extern "system" fn title_virtual_free' in git(work, "show", f"HEAD:{hle_src}/modules/xmem.rs")
        code = code.replace(b"#[cfg(managed_free)]", b"" if managed_free else b"#[cfg(any())]")
        code = code.replace(b"#[cfg(native_free)]", b"#[cfg(any())]" if managed_free else b"")
        directory = work / "crates" / package / "src/bin"
        directory.mkdir(exist_ok=True)
        write_if_changed(directory / "mapper_section.rs", code)
    target = work / "target"
    subprocess.run(["cargo", "build", "--release", "--locked", "-p", package, "--bin", binary,
                    "--target-dir", target], cwd=work, check=True)
    print(f"source={source.name} revision={revision}", file=sys.stderr)
    return target / "release" / (binary + ".exe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=WORKSPACE)
    parser.add_argument("mib", type=int)
    parser.add_argument("mode", choices=["density", "density_exact", "trace", "upload", "download", "lookup", *SECTIONS])
    parser.add_argument("samples", type=int, default=21, nargs="?")
    parser.add_argument("page_step", type=int, default=1, nargs="?")
    args = parser.parse_args()
    binary = build(args.source, args.mode)
    subprocess.run([binary, str(args.mib), args.mode, str(args.samples),
                    str(args.page_step)], check=True)


if __name__ == "__main__":
    main()
