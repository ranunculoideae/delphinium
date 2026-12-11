use super::*;
use std::mem::ManuallyDrop;

#[repr(C)]
struct ExternalDesc {
    kind: i32,
    handle: Handle,
    name: Handle,
    size: u64,
    flags: u32,
    reserved: [u32; 16],
}
#[repr(C)]
struct Mapping {
    offset: u64,
    size: u64,
    flags: u32,
    reserved: [u32; 16],
}
#[link(name = "amdhip64_7", kind = "raw-dylib")]
extern "C" {
    fn hipImportExternalMemory(external: *mut Handle, desc: *const ExternalDesc) -> i32;
    fn hipExternalMemoryGetMappedBuffer(
        p: *mut Handle,
        external: Handle,
        desc: *const Mapping,
    ) -> i32;
    fn hipDestroyExternalMemory(external: Handle) -> i32;
    fn hipDeviceGetLuid(luid: *mut c_char, node_mask: *mut u32, device: i32) -> i32;
}

pub fn select_adapter(luid: u64) -> Result<()> {
    let mut count = 0;
    check(
        unsafe { hipGetDeviceCount(&mut count) },
        "hipGetDeviceCount",
    )?;
    for id in 0..count {
        let mut bytes = [0u8; 8];
        let mut mask = 0;
        check(
            unsafe { hipDeviceGetLuid(bytes.as_mut_ptr().cast(), &mut mask, id) },
            "hipDeviceGetLuid",
        )?;
        if u64::from_ne_bytes(bytes) == luid {
            return check(unsafe { hipSetDevice(id) }, "hipSetDevice");
        }
    }
    Err(format!("No HIP adapter matched DXGI LUID {luid:#x}"))
}

struct External(Handle);
impl Drop for External {
    fn drop(&mut self) {
        unsafe { hipDestroyExternalMemory(self.0) };
    }
}

// Drop the mapped device pointer before destroying the external-memory object.
// D3D owns the KMT handle and the host VirtualAlloc until this wrapper is dropped.
pub struct ImportedBuffer {
    pub buffer: Buffer,
    _allocation: External,
}
impl ImportedBuffer {
    /// # Safety
    /// The caller keeps the D3D resource alive and fences both APIs' accesses.
    pub unsafe fn open(handle: *mut c_void, size: usize) -> Result<Self> {
        let mut allocation = ptr::null_mut();
        let desc = ExternalDesc {
            kind: 7,
            handle,
            name: ptr::null_mut(),
            size: size as u64,
            flags: 0,
            reserved: [0; 16],
        };
        check(
            hipImportExternalMemory(&mut allocation, &desc),
            "import shared D3D11 KMT buffer",
        )?;
        let allocation = External(allocation);
        let mut address = ptr::null_mut();
        let mapping = Mapping {
            offset: 0,
            size: size as u64,
            flags: 0,
            reserved: [0; 16],
        };
        check(
            hipExternalMemoryGetMappedBuffer(&mut address, allocation.0, &mapping),
            "map D3D11 buffer",
        )?;
        let gpu = Buffer {
            device_alias: Default::default(),
            p: address,
            len: size,
            kind: Kind::Device,
            pin_ms: 0.,
        };
        Ok(Self {
            buffer: gpu,
            _allocation: allocation,
        })
    }
}
pub struct SharedMirror {
    pub gpu: ImportedBuffer,
    host: ManuallyDrop<Buffer>,
}
impl SharedMirror {
    /// # Safety
    /// The caller owns the shared D3D buffer and page-aligned host allocation
    /// until drop, and fences D3D, HIP and CPU transfers of ownership.
    pub unsafe fn open(handle: *mut c_void, host: *mut c_void, size: usize) -> Result<Self> {
        let gpu = ImportedBuffer::open(handle, size)?;
        let start = Instant::now();
        check(hipHostRegister(host, size, 0), "register D3D host mirror")?;
        let host = ManuallyDrop::new(Buffer {
            device_alias: Default::default(),
            p: host,
            len: size,
            kind: Kind::RegisteredWatch,
            pin_ms: ms(start),
        });
        let mirror = Self { gpu, host };
        mirror.host.alias()?;
        mirror.host.reset_watch()?;
        Ok(mirror)
    }
    pub fn host(&self) -> &Buffer {
        &self.host
    }
}
impl Drop for SharedMirror {
    fn drop(&mut self) {
        unsafe { hipHostUnregister(self.host.p) };
    }
}
