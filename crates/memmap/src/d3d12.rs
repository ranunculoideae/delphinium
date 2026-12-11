//! Fenced bulk synchronization for a caller-owned, equal-address allocation.
//! Use this path when the producer's dirty footprint is unknown.
use std::ops::Range;
use std::os::windows::io::{AsRawHandle, BorrowedHandle};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::{
    core::{Error, GUID, Interface, Result},
    Win32::{
        Foundation::{E_INVALIDARG, HANDLE},
        Graphics::Direct3D12::*,
    },
};

mod ordered;

/// An immutable upload snapshot and its destination. A class distinguishes
/// transfers charged to different producers even when their byte ranges touch.
#[derive(Clone, Copy)]
pub struct Upload<'a, C> {
    pub class: C,
    pub to: &'a ID3D12Resource,
    pub from: &'a ID3D12Resource,
    pub at: u64,
    pub offset: u64,
    pub len: u64,
}

impl<C: Copy> Upload<'_, C> {
    fn info(&self) -> ordered::Info<C> {
        (
            self.to.as_raw() as usize,
            self.from.as_raw() as usize,
            self.at,
            self.offset,
            self.len,
            self.class,
        )
    }

    unsafe fn record(&self, list: &ID3D12GraphicsCommandList, bytes: u64) {
        unsafe {
            list.CopyBufferRegion(self.to, self.at, self.from, self.offset, bytes);
        }
    }
}

/// Last-write-wins plan for independently retained upload snapshots. The runs
/// are ordered: the caller must put a COPY_DEST write barrier or a separate
/// queue submission between each pair. Within a run destinations are disjoint.
pub struct UploadBatch<'batch, 'resource, C> {
    copies: &'batch [Upload<'resource, C>],
    order: ordered::Runs,
}

impl<'batch, 'resource, C: Copy + Eq> UploadBatch<'batch, 'resource, C> {
    pub fn new(copies: &'batch [Upload<'resource, C>]) -> Self {
        let order = ordered::prepare(copies.len(), |i| copies[i].info());
        Self { copies, order }
    }

    pub fn runs(&self) -> usize {
        self.order.len()
    }

    /// Record the given run and report each emitted command's class and size.
    ///
    /// # Safety
    /// Buffers must be live, in bounds and compatible with copy access, and
    /// all snapshots must remain immutable until the fence. Distinct
    /// destinations must not alias one another or the source storage.
    pub unsafe fn record_run(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        run: usize,
        mut counted: impl FnMut(C, u64),
    ) {
        let copies = self.copies;
        self.order.emit(
            run,
            |i| copies[i].info(),
            |i, bytes| {
                unsafe {
                    copies[i].record(list, bytes);
                }
                counted(copies[i].class, bytes);
            },
        );
    }
}

/// Record adjacent copies as one DMA command when both buffers and both
/// offsets continue. The caller owns queue ordering and fence retirement.
///
/// # Safety
/// The list must be open, the ranges in bounds and the resources in compatible
/// copy states and held alive through GPU completion.
pub unsafe fn record_copies<'a>(
    list: &ID3D12GraphicsCommandList,
    copies: impl IntoIterator<Item = (&'a ID3D12Resource, u64, &'a ID3D12Resource, u64, u64)>,
) {
    let ranges = copies
        .into_iter()
        .filter(|c| c.4 != 0)
        .map(|(to, at, from, offset, len)| Upload {
            class: (),
            to,
            from,
            at,
            offset,
            len,
        });
    ordered::send(
        ranges,
        |copy| copy.info(),
        |copy, bytes| unsafe { copy.record(list, bytes) },
    );
}

/// A Windows allocation that can be used as the CPU image of a GPU buffer.
pub enum HostMemory<'a> {
    FileMapping(BorrowedHandle<'a>),
    Committed(*const std::ffi::c_void),
}

/// Import host pages once for both directions of DMA. The returned resource
/// retains the imported heap even when command lists clone the resource.
///
/// # Safety
/// The source must back at least `bytes` committed, writable bytes, with the
/// alignment and rounded allocation size required by D3D12. The caller must
/// keep those pages alive until every reference and queued GPU use retires.
pub unsafe fn import_host_buffer(device: &ID3D12Device, source: HostMemory<'_>, bytes: u64) -> Result<ID3D12Resource> {
    unsafe {
        let d: ID3D12Device3 = device.cast()?;
        let heap: ID3D12Heap = match source {
            HostMemory::FileMapping(handle) => d.OpenExistingHeapFromFileMapping(HANDLE(handle.as_raw_handle()))?,
            HostMemory::Committed(address) => d.OpenExistingHeapFromAddress(address)?,
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        device
            .CreatePlacedResource(
                &heap,
                0,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )?;
        let buffer = buffer.ok_or_else(|| Error::from_hresult(windows::Win32::Foundation::E_POINTER))?;
        buffer
            .SetPrivateDataInterface(
                &GUID::from_u128(0x68ffd909_f11f_409d_8414_01735bfba392),
                &heap,
            )?;
        Ok(buffer)
    }
}

pub struct Mirror<'ram> {
    ram: &'ram mut [u8],
    vram: ID3D12Resource,
    host: ID3D12Resource,
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    sequence: u64,
}

impl<'ram> Mirror<'ram> {
    /// Register one existing host allocation and its paired D3D12 buffer.
    ///
    /// # Safety
    /// `ram` must start at a committed, writable VirtualAlloc region suitable
    /// for OpenExistingHeapFromAddress, with enough backing for D3D12 allocation
    /// granularity. The resource must belong to this device.
    /// The caller must finish external work on the pair before each transfer and
    /// leave the buffer in COMMON. No external party may access an in-flight range.
    pub unsafe fn attach(
        device: &ID3D12Device,
        vram: &ID3D12Resource,
        ram: &'ram mut [u8],
    ) -> Result<Self> {
        unsafe {
            let desc = vram.GetDesc();
            if ram.is_empty()
                || desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
                || desc.Width < ram.len() as u64
                || vram.GetGPUVirtualAddress() != ram.as_ptr() as u64
            {
                return Err(Error::new(
                    E_INVALIDARG,
                    "expected a full RAM region at the buffer's GPU address",
                ));
            }
            let host = import_host_buffer(device, HostMemory::Committed(ram.as_ptr().cast()), ram.len() as u64)?;
            let ty = D3D12_COMMAND_LIST_TYPE_COPY;
            let queue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: ty,
                ..Default::default()
            })?;
            let allocator = device.CreateCommandAllocator(ty)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, ty, &allocator, None)?;
            list.Close()?;
            Ok(Self {
                ram,
                vram: vram.clone(),
                host,
                device: device.clone(),
                queue,
                allocator,
                list,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                sequence: 0,
            })
        }
    }
    pub fn cpu(&self) -> &[u8] {
        self.ram
    }
    pub fn cpu_mut(&mut self) -> &mut [u8] {
        self.ram
    }
    pub fn resource(&self) -> &ID3D12Resource {
        &self.vram
    }
    pub fn upload(&mut self, bytes: Range<usize>) -> Result<()> {
        self.transfer(bytes, true)
    }
    pub fn download(&mut self, bytes: Range<usize>) -> Result<()> {
        self.transfer(bytes, false)
    }

    fn transfer(&mut self, bytes: Range<usize>, upload: bool) -> Result<()> {
        if bytes.start > bytes.end || bytes.end > self.ram.len() {
            return Err(Error::new(
                E_INVALIDARG,
                "transfer leaves the mirrored allocation",
            ));
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let offset = bytes.start as u64;
        let (src, dst) = if upload {
            (&self.host, &self.vram)
        } else {
            (&self.vram, &self.host)
        };
        // A copy-queue submission promotes COMMON buffers to the appropriate
        // copy states. Completion decays them to COMMON for the caller's queue.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            record_copies(&self.list, [(dst, offset, src, offset, bytes.len() as u64)]);
            self.list.Close()?;
            let work = self.list.cast::<ID3D12CommandList>()?;
            self.queue.ExecuteCommandLists(&[Some(work)]);
            self.sequence += 1;
            self.queue.Signal(&self.fence, self.sequence)?;
            if self.fence.GetCompletedValue() < self.sequence
                && self
                    .fence
                    .SetEventOnCompletion(self.sequence, HANDLE::default())
                    .is_err()
            {
                // Event registration can fail under memory pressure. Keep the
                // borrow until completed or the device is lost.
                while self.fence.GetCompletedValue() < self.sequence {
                    self.device.GetDeviceRemovedReason()?;
                    std::thread::yield_now();
                }
            }
            self.device.GetDeviceRemovedReason()
        }
    }
}
