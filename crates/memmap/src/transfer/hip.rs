//! Windows HIP 7 transfer primitives. The clocked profiler runs one stream
//! on one host thread. Callers synchronize before touching in-flight buffers.
use std::{
    ffi::{c_char, c_void, CStr},
    ptr,
    time::Instant,
};

type Handle = *mut c_void;
#[path = "interop.rs"]
pub mod interop;
#[path = "scatter_gpu.rs"]
pub mod scatter_gpu;
pub type Result<T> = std::result::Result<T, String>;
pub const MIB: usize = 1 << 20;

#[link(name = "amdhip64_7", kind = "raw-dylib")]
extern "C" {
    fn hipGetErrorString(error: i32) -> *const c_char;
    fn hipGetDeviceCount(n: *mut i32) -> i32;
    fn hipDeviceGetName(name: *mut c_char, len: i32, device: i32) -> i32;
    fn hipSetDevice(device: i32) -> i32;
    fn hipGetDevice(device: *mut i32) -> i32;
    fn hipDeviceTotalMem(bytes: *mut usize, device: i32) -> i32;
    fn hipMalloc(p: *mut Handle, bytes: usize) -> i32;
    fn hipFree(p: Handle) -> i32;
    fn hipHostMalloc(p: *mut Handle, bytes: usize, flags: u32) -> i32;
    fn hipHostFree(p: Handle) -> i32;
    fn hipHostRegister(p: Handle, bytes: usize, flags: u32) -> i32;
    fn hipHostUnregister(p: Handle) -> i32;
    fn hipHostGetDevicePointer(p: *mut Handle, host: Handle, flags: u32) -> i32;
    fn hipModuleLoad(module: *mut Handle, path: *const c_char) -> i32;
    fn hipModuleUnload(module: Handle) -> i32;
    fn hipModuleGetFunction(function: *mut Handle, module: Handle, name: *const c_char) -> i32;
    fn hipModuleLaunchKernel(
        function: Handle,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        stream: Handle,
        args: *mut Handle,
        extra: *mut Handle,
    ) -> i32;
    fn hipStreamCreateWithFlags(stream: *mut Handle, flags: u32) -> i32;
    fn hipStreamDestroy(stream: Handle) -> i32;
    fn hipStreamSynchronize(stream: Handle) -> i32;
    fn hipStreamWaitEvent(stream: Handle, event: Handle, flags: u32) -> i32;
    fn hipStreamQuery(stream: Handle) -> i32;
    fn hipMemcpyAsync(dst: Handle, src: *const c_void, n: usize, kind: i32, stream: Handle) -> i32;
    fn hipMemcpy2DAsync(
        dst: Handle,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
        kind: i32,
        stream: Handle,
    ) -> i32;
    fn hipEventCreate(e: *mut Handle) -> i32;
    fn hipEventDestroy(e: Handle) -> i32;
    fn hipEventRecord(e: Handle, stream: Handle) -> i32;
    fn hipEventElapsedTime(ms: *mut f32, a: Handle, b: Handle) -> i32;
}

#[link(name = "kernel32")]
extern "system" {
    fn VirtualAlloc(base: Handle, size: usize, flags: u32, protect: u32) -> Handle;
    fn VirtualFree(base: Handle, size: usize, flags: u32) -> i32;
    fn ResetWriteWatch(base: Handle, size: usize) -> u32;
    fn GetWriteWatch(
        flags: u32,
        base: Handle,
        size: usize,
        pages: *mut Handle,
        n: *mut usize,
        granule: *mut u32,
    ) -> u32;
}

fn check(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe { CStr::from_ptr(hipGetErrorString(code)) }.to_string_lossy();
    Err(format!("{op}: {msg} ({code})"))
}

pub fn select_device() -> Result<String> {
    let mut n = 0;
    check(unsafe { hipGetDeviceCount(&mut n) }, "hipGetDeviceCount")?;
    for id in 0..n {
        let mut buf = [0i8; 256];
        check(
            unsafe { hipDeviceGetName(buf.as_mut_ptr(), 256, id) },
            "hipDeviceGetName",
        )?;
        let name = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy();
        if name.contains("Radeon") {
            check(unsafe { hipSetDevice(id) }, "hipSetDevice")?;
            let mut bytes = 0;
            check(
                unsafe { hipDeviceTotalMem(&mut bytes, id) },
                "hipDeviceTotalMem",
            )?;
            eprintln!("VRAM: {} MiB", bytes / MIB);
            if bytes < 256 * MIB {
                return Err("Insufficient VRAM for this profile".into());
            }
            return Ok(name.into_owned());
        }
    }
    Err("No Radeon device exposed by HIP".into())
}

#[derive(Copy, Clone, PartialEq, Eq)]
pub enum Kind {
    Device,
    Pageable,
    WriteWatch,
    Registered,
    RegisteredWatch,
    Pinned,
}
impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Device => "device",
            Self::Pageable => "pageable",
            Self::WriteWatch => "write_watch",
            Self::Registered => "registered",
            Self::RegisteredWatch => "registered_watch",
            Self::Pinned => "hip_pinned",
        }
    }
    pub fn watched(self) -> bool {
        matches!(self, Self::WriteWatch | Self::RegisteredWatch)
    }
    fn registered(self) -> bool {
        matches!(self, Self::Registered | Self::RegisteredWatch)
    }
}

pub struct Buffer {
    device_alias: std::cell::Cell<Handle>,
    p: Handle,
    pub len: usize,
    pub kind: Kind,
    pub pin_ms: f64,
}
impl Buffer {
    pub fn new(kind: Kind, len: usize) -> Result<Self> {
        let mut p = ptr::null_mut();
        let mut pin_ms = 0.0;
        match kind {
            Kind::Device => check(unsafe { hipMalloc(&mut p, len) }, "hipMalloc")?,
            Kind::Pinned => {
                let start = Instant::now();
                check(unsafe { hipHostMalloc(&mut p, len, 0) }, "hipHostMalloc")?;
                pin_ms = ms(start);
            }
            _ => {
                let flags = 0x3000 | if kind.watched() { 0x20_0000 } else { 0 };
                p = unsafe { VirtualAlloc(ptr::null_mut(), len, flags, 4) };
                if p.is_null() {
                    return Err(std::io::Error::last_os_error().to_string());
                }
                unsafe { ptr::write_bytes(p, 0, len) };
                if kind.registered() {
                    let start = Instant::now();
                    if let Err(e) = check(unsafe { hipHostRegister(p, len, 0) }, "hipHostRegister")
                    {
                        unsafe { VirtualFree(p, 0, 0x8000) };
                        return Err(e);
                    }
                    pin_ms = ms(start);
                }
            }
        }
        Ok(Self {
            p,
            len,
            kind,
            pin_ms,
            device_alias: std::cell::Cell::new(ptr::null_mut()),
        })
    }
    fn at(&self, offset: usize, n: usize) -> Handle {
        assert!(offset <= self.len && n <= self.len - offset);
        self.p.wrapping_byte_add(offset)
    }
    pub fn host(&self) -> &[u8] {
        assert!(self.kind != Kind::Device);
        unsafe { std::slice::from_raw_parts(self.p.cast(), self.len) }
    }
    pub fn host_mut(&mut self) -> &mut [u8] {
        assert!(self.kind != Kind::Device);
        unsafe { std::slice::from_raw_parts_mut(self.p.cast(), self.len) }
    }
    pub fn reset_watch(&self) -> Result<()> {
        if self.kind.watched() && unsafe { ResetWriteWatch(self.p, self.len) } != 0 {
            return Err("ResetWriteWatch failed".into());
        }
        Ok(())
    }
    pub fn watched_pages(&self) -> Result<usize> {
        assert!(self.kind.watched());
        let mut found = vec![ptr::null_mut(); self.len.div_ceil(4096)];
        let mut n = found.len();
        let mut granule = 0;
        if unsafe {
            GetWriteWatch(
                0,
                self.p,
                self.len,
                found.as_mut_ptr(),
                &mut n,
                &mut granule,
            )
        } != 0
        {
            return Err("GetWriteWatch failed".into());
        }
        Ok(n)
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            match self.kind {
                Kind::Device => {
                    hipFree(self.p);
                }
                Kind::Pinned => {
                    hipHostFree(self.p);
                }
                _ => {
                    if self.kind.registered() {
                        hipHostUnregister(self.p);
                    }
                    VirtualFree(self.p, 0, 0x8000);
                }
            }
        }
    }
}

pub struct Stream(Handle);

pub struct Publisher {
    module: Handle,
    function: Handle,
}
// A device alias inherits the registration lifetime of its host buffer.
pub struct Alias<'a> {
    base: Handle,
    host: &'a Buffer,
}
impl Buffer {
    pub fn alias(&self) -> Result<Alias<'_>> {
        let mut base = self.device_alias.get();
        if base.is_null() {
            check(
                unsafe { hipHostGetDevicePointer(&mut base, self.p, 0) },
                "hipHostGetDevicePointer",
            )?;
            self.device_alias.set(base);
        }
        Ok(Alias { base, host: self })
    }
}
impl Publisher {
    pub fn load() -> Result<Self> {
        use std::{ffi::CString, path::PathBuf, process::Command};
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let sdk = std::env::var_os("HIP_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Program Files\AMD\ROCm\5.5"));
        let obj = root.join("target").join("memmap-publish.hsaco");
        std::fs::create_dir_all(root.join("target")).map_err(|e| e.to_string())?;
        let result = Command::new(sdk.join("bin/clang++.exe"))
            .args([
                "--target=amdgcn-amd-amdhsa",
                "-mcpu=gfx1100",
                "-nogpulib",
                "-mcode-object-version=5",
                "-fvisibility=default",
                "-nostdlib",
                "-O3",
                "-o",
            ])
            .arg(&obj)
            .arg(root.join("native/publish.cpp"))
            .status()
            .map_err(|e| format!("HIP SDK compiler: {e}"))?;
        if !result.success() {
            return Err("publish kernel compilation failed".into());
        }
        let path = CString::new(obj.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let mut module = ptr::null_mut();
        check(
            unsafe { hipModuleLoad(&mut module, path.as_ptr()) },
            "hipModuleLoad",
        )?;
        let mut p = Self {
            module,
            function: ptr::null_mut(),
        };
        check(
            unsafe { hipModuleGetFunction(&mut p.function, module, c"publish".as_ptr()) },
            "hipModuleGetFunction",
        )?;
        Ok(p)
    }
    pub fn write(
        &self,
        s: &Stream,
        src: (&Buffer, usize),
        dst: (&Buffer, usize),
        alias: &Alias<'_>,
        shape: (usize, usize, usize),
    ) -> Result<()> {
        let (width, pitch, rows) = shape;
        let extent = (rows - 1) * pitch + width;
        let mut input = src.0.at(src.1, width * rows);
        let mut local = dst.0.at(dst.1, extent);
        assert!(dst.1 + extent <= alias.host.len && width % 16 == 0 && pitch % 16 == 0);
        let mut host = alias.base.wrapping_byte_add(dst.1);
        let mut w = (width / 16) as u32;
        let mut stride = (pitch / 16) as u32;
        let mut count = w * rows as u32;
        let mut args = [
            ptr::addr_of_mut!(input).cast(),
            ptr::addr_of_mut!(local).cast(),
            ptr::addr_of_mut!(host).cast(),
            ptr::addr_of_mut!(w).cast(),
            ptr::addr_of_mut!(stride).cast(),
            ptr::addr_of_mut!(count).cast(),
        ];
        check(
            unsafe {
                hipModuleLaunchKernel(
                    self.function,
                    count.div_ceil(256),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    s.0,
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "publish kernel",
        )
    }
}
impl Drop for Publisher {
    fn drop(&mut self) {
        unsafe {
            hipModuleUnload(self.module);
        }
    }
}
impl Stream {
    pub fn poll(&self) -> Result<bool> {
        match unsafe { hipStreamQuery(self.0) } {
            0 => Ok(true),
            600 => Ok(false), // hipErrorNotReady
            status => check(status, "hipStreamQuery").map(|()| true),
        }
    }
    pub fn new() -> Result<Self> {
        let mut s = ptr::null_mut();
        check(
            unsafe { hipStreamCreateWithFlags(&mut s, 1) },
            "hipStreamCreateWithFlags",
        )?;
        Ok(Self(s))
    }
    pub fn wait(&self) -> Result<()> {
        check(
            unsafe { hipStreamSynchronize(self.0) },
            "hipStreamSynchronize",
        )
    }
    fn direction(dst: &Buffer, src: &Buffer) -> i32 {
        match (dst.kind == Kind::Device, src.kind == Kind::Device) {
            (true, false) => 1,
            (false, true) => 2,
            (true, true) => 3,
            _ => 0,
        }
    }
    pub fn copy(&self, dst: &Buffer, d: usize, src: &Buffer, s: usize, n: usize) -> Result<()> {
        check(
            unsafe {
                hipMemcpyAsync(
                    dst.at(d, n),
                    src.at(s, n),
                    n,
                    Self::direction(dst, src),
                    self.0,
                )
            },
            "hipMemcpyAsync",
        )
    }
    pub fn rows(
        &self,
        dst: (&Buffer, usize, usize),
        src: (&Buffer, usize, usize),
        width: usize,
        height: usize,
    ) -> Result<()> {
        let (dst, d, dp) = dst;
        let (src, s, sp) = src;
        assert!(height > 0 && dp >= width && sp >= width);
        check(
            unsafe {
                hipMemcpy2DAsync(
                    dst.at(d, (height - 1) * dp + width),
                    dp,
                    src.at(s, (height - 1) * sp + width),
                    sp,
                    width,
                    height,
                    Self::direction(dst, src),
                    self.0,
                )
            },
            "hipMemcpy2DAsync",
        )
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        unsafe {
            hipStreamSynchronize(self.0);
            hipStreamDestroy(self.0);
        }
    }
}
pub struct Event(Handle);
impl Event {
    pub fn wait_on(&self, stream: &Stream) -> Result<()> {
        check(
            unsafe { hipStreamWaitEvent(stream.0, self.0, 0) },
            "hipStreamWaitEvent",
        )
    }
    pub fn new() -> Result<Self> {
        let mut e = ptr::null_mut();
        check(unsafe { hipEventCreate(&mut e) }, "hipEventCreate")?;
        Ok(Self(e))
    }
    pub fn record(&self, s: &Stream) -> Result<()> {
        check(unsafe { hipEventRecord(self.0, s.0) }, "hipEventRecord")
    }
    pub fn elapsed(&self, end: &Event) -> Result<f64> {
        let mut v = 0.0;
        check(
            unsafe { hipEventElapsedTime(&mut v, self.0, end.0) },
            "hipEventElapsedTime",
        )?;
        Ok(f64::from(v))
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        unsafe {
            hipEventDestroy(self.0);
        }
    }
}
pub fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// Reserve a GPU-sized host address range. Commit and register separated
/// windows so the last transfer also exercises the top of the reservation.
pub fn region_profile() -> Result<()> {
    struct Reserve(Handle);
    impl Drop for Reserve {
        fn drop(&mut self) {
            unsafe {
                VirtualFree(self.0, 0, 0x8000);
            }
        }
    }
    struct Registration(Handle);
    impl Drop for Registration {
        fn drop(&mut self) {
            unsafe {
                hipHostUnregister(self.0);
            }
        }
    }
    let mut id = 0;
    let mut cap = 0;
    check(unsafe { hipGetDevice(&mut id) }, "hipGetDevice")?;
    check(
        unsafe { hipDeviceTotalMem(&mut cap, id) },
        "hipDeviceTotalMem",
    )?;
    cap = cap / MIB * MIB;
    if cap < 1024 * MIB {
        return Err("region probe needs at least 1 GiB logical coverage".into());
    }
    let reserve = Reserve(unsafe { VirtualAlloc(ptr::null_mut(), cap, 0x202000, 4) });
    if reserve.0.is_null() {
        return Err(std::io::Error::last_os_error().to_string());
    }
    let mut pinned = Vec::new();
    let stream = Stream::new()?;
    let device = Buffer::new(Kind::Device, 8192)?;
    println!("reserved_MiB,offset_MiB,registered_MiB,cumulative_registered_MiB,register_ms,cpu_dirty_pages,dma_dirty_pages");
    let mut active = 0;
    for (offset, size) in [
        (0, 8 * MIB),
        (cap / (2 * MIB) * MIB, 64 * MIB),
        (cap - 256 * MIB, 256 * MIB),
    ] {
        let at = reserve.0.wrapping_byte_add(offset);
        if unsafe { VirtualAlloc(at, size, 0x1000, 4) } != at {
            return Err("window commit failed".into());
        }
        unsafe { ptr::write_bytes(at, 0, size) };
        let start = Instant::now();
        check(unsafe { hipHostRegister(at, size, 0) }, "register window")?;
        let registration_ms = ms(start);
        pinned.push(Registration(at));
        let end = at.wrapping_byte_add(size - 4096);
        let reset = || -> Result<()> {
            if unsafe { ResetWriteWatch(at, size) } != 0 {
                return Err("window ResetWriteWatch failed".into());
            }
            Ok(())
        };
        let count = || -> Result<usize> {
            let mut list = vec![ptr::null_mut(); size / 4096];
            let mut n = list.len();
            let mut granule = 0;
            if unsafe { GetWriteWatch(0, at, size, list.as_mut_ptr(), &mut n, &mut granule) } != 0 {
                return Err("window GetWriteWatch failed".into());
            }
            Ok(n)
        };
        reset()?;
        unsafe {
            ptr::write_bytes(at, 0x4a, 4096);
            ptr::write_bytes(end, 0xb3, 4096);
        }
        let cpu = count()?;
        if cpu != 2 {
            return Err("window CPU writes missing".into());
        }
        reset()?;
        for (host, off) in [(at, 0), (end, 4096)] {
            check(
                unsafe { hipMemcpyAsync(device.at(off, 4096), host, 4096, 1, stream.0) },
                "window upload",
            )?;
        }
        for (host, off) in [(end, 0), (at, 4096)] {
            check(
                unsafe { hipMemcpyAsync(host, device.at(off, 4096), 4096, 2, stream.0) },
                "window download",
            )?;
        }
        stream.wait()?;
        for (p, byte) in [(at, 0xb3), (end, 0x4a)] {
            if !unsafe { std::slice::from_raw_parts(p.cast::<u8>(), 4096) }
                .iter()
                .all(|&v| v == byte)
            {
                return Err("window round trip mismatch".into());
            }
        }
        active += size;
        println!(
            "{},{},{},{},{registration_ms:.3},{cpu},{}",
            cap / MIB,
            offset / MIB,
            size / MIB,
            active / MIB,
            count()?
        );
    }
    Ok(())
}
pub fn fill(data: &mut [u8]) {
    let mut x = 0xe81a24c7u32;
    for chunk in data.as_chunks_mut::<4>().0 {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        chunk.copy_from_slice(&x.to_ne_bytes());
    }
}
