//! Executable built in an isolated runtime checkout so XMem and the real
//! d3d12x implementation live in the same process and share their registry.
use d3d12x::mapper_benchmark::Pattern;
use loader::hle::modules::xmem;
use windows_sys::Win32::System::Memory::{MEM_RELEASE, PAGE_READWRITE};

#[cfg(reported_section)]
const HAS_SECTIONS: bool = true;
#[cfg(legacy_section)]
const HAS_SECTIONS: bool = false;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let mib: usize = args[1].parse().unwrap();
    let samples: usize = args[3].parse().unwrap();
    assert!(matches!(mib, 64 | 256) && samples > 0);
    let n = mib << 20;
    let mode = args[2].as_str();
    if let Some(suffix) = mode.strip_prefix("committed_") {
        let ram = xmem::XMemVirtualAlloc(std::ptr::null_mut(), n, 0x20003000, 0x283, 0x22004);
        assert!(
            !ram.is_null(),
            "standard committed coherent XMem allocation"
        );
        #[cfg(reported_section)]
        if suffix == "lifetime" {
            lifetime(ram, n);
            return;
        }
        run(suffix, ram, n, samples, args[4].parse().unwrap());
        assert_ne!(free(ram, 0, MEM_RELEASE), 0);
        #[cfg(reported_section)]
        if suffix == "locks" {
            let bytes = 128 << 10;
            let small = xmem::XMemVirtualAlloc(std::ptr::null_mut(), bytes, 0x20003000, 0x283, 0x22004);
            assert!(!small.is_null(), "128 KiB committed coherent XMem allocation");
            d3d12x::mapper_section_checks::locks(small as usize, bytes);
            assert_ne!(free(small, 0, MEM_RELEASE), 0);
        }
        return;
    }
    let suffix = mode
        .strip_prefix("section_")
        .expect("section or committed API");
    let mut count = n / 65536;
    let mut ids = vec![0usize; count];
    let protection = PAGE_READWRITE
        | if matches!(suffix, "locks" | "producer" | "single") {
            0x20000
        } else {
            0
        };
    let ram = xmem::XMemVirtualAlloc(std::ptr::null_mut(), n, 0x20402000, 0x21, protection);
    assert!(!ram.is_null(), "physical page reservation failed");
    assert_ne!(
        xmem::XMemAllocatePhysicalPages(0x280, &mut count, ids.as_mut_ptr()),
        0
    );
    assert_eq!(count, ids.len());
    assert_eq!(xmem::XMemMapPhysicalPages(ram, count, ids.as_ptr()), ram);
    run(suffix, ram, n, samples, args[4].parse().unwrap());
    assert_eq!(
        xmem::XMemMapPhysicalPages(ram, count, std::ptr::null()),
        ram
    );
    assert_ne!(xmem::XMemFreePhysicalPages(count, ids.as_ptr()), 0);
    assert_ne!(free(ram, 0, MEM_RELEASE), 0);
}

#[cfg(managed_free)]
use xmem::title_virtual_free as free;
#[cfg(native_free)]
fn free(address: *mut std::ffi::c_void, bytes: usize, kind: u32) -> i32 {
    unsafe { windows_sys::Win32::System::Memory::VirtualFree(address, bytes, kind) }
}

fn run(mode: &str, ram: *mut std::ffi::c_void, n: usize, samples: usize, step: usize) {
    let start = ram as usize;
    match mode {
        "raw" => {
            // No exclusive writer is established. Unreported, ordinary stores.
            d3d12x::mapper_benchmark::section_trace(
                start,
                n,
                samples,
                false,
                false,
                Pattern::Standard,
                |off, src| {
                    let end = off.checked_add(src.len()).expect("guest write wraps");
                    assert!(end <= n);
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.as_ptr(),
                            ram.cast::<u8>().add(off),
                            src.len(),
                        );
                    }
                },
            );
        }
        #[cfg(reported_section)]
        "locks" => d3d12x::mapper_section_checks::locks(start, n),
        #[cfg(reported_section)]
        "producer" => {
            d3d12x::mapper_benchmark::object_trace(start, n, samples, true, Pattern::Standard)
        }
        #[cfg(reported_section)]
        "profile" => d3d12x::mapper_benchmark::object_trace(
            start,
            n,
            samples,
            true,
            Pattern::ProfilePermuted,
        ),
        "single" => d3d12x::mapper_benchmark::object_trace(
            start,
            n,
            samples,
            HAS_SECTIONS,
            Pattern::SingleClose,
        ),
        "download_raw" => {
            d3d12x::mapper_benchmark::section_download(start, n, samples, step, false, 1);
        }
        #[cfg(reported_section)]
        "download_reported" | "download_batched" => {
            // The host-side verifier reads only after the complete guest fence.
            let _writer =
                unsafe { d3d12x::section_ram::writer(start, n) }.expect("eligible XMem writer");
            let pieces = if mode == "download_batched" { 16 } else { 1 };
            d3d12x::mapper_benchmark::section_download(start, n, samples, step, true, pieces);
        }
        #[cfg(reported_section)]
        "reported" => {
            // SAFETY: the single producer owns this allocation and all mappings
            // for this run. Only Writer::write changes the source bytes.
            let writer =
                unsafe { d3d12x::section_ram::writer(start, n) }.expect("eligible XMem writer");
            d3d12x::mapper_benchmark::section_trace(
                start,
                n,
                samples,
                true,
                false,
                Pattern::Standard,
                |off, src| {
                    assert!(writer.write(off, src));
                },
            );
        }
        mode => panic!("unsupported section mode {mode}"),
    }
}

#[cfg(reported_section)]
fn lifetime(ram: *mut std::ffi::c_void, n: usize) {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_DECOMMIT};
    let at = ram as usize;
    let old = d3d12x::section_ram::lookup(at, n).expect("eligible committed reservation");
    // Materialize the real native import, then retain only this old logical
    // span. Guest decommit must be able to retire the runtime's native pin.
    d3d12x::mapper_section_checks::materialize(at, n);
    let offset = 65536;
    let sub = unsafe { ram.byte_add(offset) };
    unsafe {
        *sub.cast::<u8>() = 0x91;
    }
    assert_ne!(
        free(sub, 65536, MEM_DECOMMIT),
        0,
        "decommit pinned native import"
    );
    assert!(
        !old.is_current(at, n),
        "released GPU import retained across partial decommit"
    );
    assert_eq!(
        xmem::XMemVirtualAlloc(sub, 65536, MEM_COMMIT, 0x283, 0x22004),
        sub
    );
    assert_eq!(unsafe { *sub.cast::<u8>() }, 0);
    assert_ne!(free(ram, 0, MEM_RELEASE), 0);
    assert_eq!(
        xmem::XMemVirtualAlloc(ram, n, 0x20003000, 0x283, 0x22004),
        ram
    );
    assert!(
        !old.is_current(at, n),
        "stale old span accepted an unrelated reservation"
    );
    assert_eq!(unsafe { *sub.cast::<u8>() }, 0);
    assert_ne!(free(ram, 0, MEM_RELEASE), 0);
    println!(
        "committed_lifetime decommit=65536 recommitted_zero=true same_va_reuse=true old_span_invalid=true"
    );
}
