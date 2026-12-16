//! Optional COPY queue for large buffer uploads. The ordinary upload queue
//! also runs compute shaders, so it cannot be a D3D12 COPY queue itself.
//! Keep its place in the submission order, including all its existing
//! waits and signals. Only the intervening copy list changes queues.

use super::{CopyClass, CopyRef, fail};
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::*;

pub(super) struct Transfer {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    serial: Mutex<u64>,
}

impl Transfer {
    pub(super) fn configured(device: &ID3D12Device) -> Option<Self> {
        if std::env::var("DELPHINIUM_DMA_UPLOADS").as_deref() != Ok("1") {
            return None;
        }
        match Self::new(device) {
            Ok(queue) => {
                tracing::info!("large buffer uploads enabled on a dedicated COPY queue");
                Some(queue)
            }
            Err(error) => {
                tracing::warn!(%error, "could not create upload COPY queue, keeping compute uploads");
                None
            }
        }
    }

    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        // SAFETY: ordinary queue and fence creation on the host device.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    ..Default::default()
                })?;
            let _ = queue.SetName(windows::core::w!("delphinium_transfer"));
            let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            Ok(Self {
                queue,
                fence,
                serial: Mutex::new(0),
            })
        }
    }

    /// Only staging snapshots into ordinary buffers. Keep the existing
    /// handling of tile mappings, scatter and barriers between overlapping runs.
    pub(super) fn eligible(runs: usize, copies: &[CopyRef<'_>]) -> bool {
        runs == 1
            && copies
                .iter()
                .all(|c| matches!(c.class, CopyClass::Object | CopyClass::Taken))
            && copies.iter().map(|c| c.len).sum::<u64>() >= 1 << 20
    }

    /// The submission lock orders these sends with the other uploads.
    /// A round trip means the upload queue's normal completion fence still
    /// covers the list, allocator, staging buffers and destinations.
    pub(super) fn submit(&self, uploads: &ID3D12CommandQueue, list: &ID3D12CommandList) {
        let mut serial = self.serial.lock().unwrap_or_else(|e| e.into_inner());
        let start = *serial + 1;
        let done = start + 1;
        // SAFETY: the caller submits a closed COPY list and retains all
        // resources until the upload queue passes the return wait. Each
        // signal is ordered after the previous one by a wait on its value.
        let result = unsafe {
            (|| -> windows::core::Result<()> {
                uploads.Signal(&self.fence, start)?;
                self.queue.Wait(&self.fence, start)?;
                self.queue.ExecuteCommandLists(&[Some(list.clone())]);
                self.queue.Signal(&self.fence, done)?;
                uploads.Wait(&self.fence, done)
            })()
        };
        if let Err(e) = result {
            fail(format_args!("ordering the upload COPY queue failed ({e})"));
        }
        *serial = done;
    }
}

#[test]
#[ignore = "requires D3D12 and an isolated host queue"]
fn dma_chain_bytes() {
    use super::host;
    let h = host().unwrap();
    let transfer = Transfer::new(&h.device).unwrap();
    const N: usize = 4 << 20;
    use crate::hostmem::Pool;
    let dst = h.uav_buffer(Pool::Copies, N as u64).unwrap();
    let rb = h.read_back_buffer(Pool::ReadBack, N as u64).unwrap();
    // SAFETY: a fence on the live test device.
    let fence: ID3D12Fence = unsafe { h.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
    let mut want = vec![0u8; N];
    let mut held = Vec::new();
    for step in 0..24usize {
        let (src, ptr) = h.upload_buffer(Pool::Upload, N as u64).unwrap();
        // SAFETY: mapped upload allocation with N bytes reserved for this step.
        let data = unsafe { std::slice::from_raw_parts_mut(ptr, N) };
        for (i, x) in data.iter_mut().enumerate() {
            *x = (i.wrapping_mul(19) + (i >> 14) + step * 41) as u8;
        }
        let len = if step == 0 {
            N
        } else if step % 3 == 0 {
            323
        } else {
            2 * 1024 * 1024 + 17
        };
        let at = if step == 0 {
            0
        } else {
            (step * 135791) % (N - len)
        };
        let offset = if step == 0 {
            0
        } else {
            (step * 43) % (N - len)
        };
        want[at..at + len].copy_from_slice(&data[offset..offset + len]);

        let chunks = if step % 3 == 0 { 1 } else { 17 };
        let batch: Vec<_> = (0..chunks)
            .map(|k| {
                let start = k * len / chunks;
                CopyRef {
                    class: CopyClass::Object,
                    to: &dst,
                    from: &src,
                    offset: (offset + start) as u64,
                    at: (at + start) as u64,
                    len: ((k + 1) * len / chunks - start) as u64,
                }
            })
            .collect();
        assert_eq!(Transfer::eligible(1, &batch), len >= 1 << 20);
        assert!(!Transfer::eligible(2, &batch));
        assert!(h.send_upload_runs(u64::MAX, &batch, Some(&transfer)));
        drop(batch);
        held.push(src);
        if step % 4 != 3 {
            continue;
        }
        let (_lease, list) = h.small_list_of(crate::allocators::COPY).unwrap();
        // SAFETY: the retained uploads and both buffers cover every range. The return wait precedes readback.
        unsafe {
            list.CopyBufferRegion(&rb, 0, &dst, 0, N as u64);
            list.Close().unwrap();
            h.copy_queue
                .ExecuteCommandLists(&[Some(ID3D12CommandList::from(list.clone()))]);
            h.copy_queue.Signal(&fence, step as u64).unwrap();
            fence
                .SetEventOnCompletion(step as u64, Default::default())
                .unwrap();
            let mut data = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut data)).unwrap();
            let got = std::slice::from_raw_parts(data as *const u8, N);
            assert_eq!(got.iter().zip(&want).position(|(x, y)| x != y), None);
            rb.Unmap(0, None);
        }
    }
    assert_eq!(*transfer.serial.lock().unwrap(), 34);
}
