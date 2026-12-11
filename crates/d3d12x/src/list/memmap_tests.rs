use super::{Detached, copy_owned};
use crate::{host, hostmem::Pool, queues, regions, shadow};
use windows_sys::Win32::System::Memory::*;

/// The real guest submission path must retain unmodified bytes across a
/// dense upload, sparse changes, a GPU writeback and the next sparse upload.
#[test]
#[ignore = "requires a D3D12 hardware adapter with a card-resident shadow"]
fn sparse_dense_round_trip() {
    const PAGE: usize = 65536;
    const N: usize = 64 << 20;
    let host = host::host().unwrap();
    unsafe {
        let cpu = VirtualAlloc(
            std::ptr::null(),
            N,
            MEM_COMMIT | MEM_RESERVE | 0x20_0000,
            PAGE_READWRITE,
        );
        let gpu = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS);
        assert!(!cpu.is_null() && !gpu.is_null());
        let guest = cpu as u64;
        let owned = gpu as u64;
        assert!(regions::take(gpu as usize, N));
        shadow::register(cpu as usize, guest, N as u64);
        shadow::register(gpu as usize, owned, N as u64);
        let mirror = shadow::find(guest, N as u64).unwrap();
        let local = shadow::find(owned, N as u64).unwrap();
        assert!(mirror.carded() && local.owned());
        let readback = host.read_back_buffer(Pool::ReadBack, N as u64).unwrap();
        let mut mapped = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut mapped)).unwrap();
        let copy = |dst, src, bytes| {
            let list = host.new_list().unwrap();
            assert!(copy_owned(&list, dst, src, bytes));
            list.close();
            host.execute_late(
                vec![Detached {
                    host: Box::new(list),
                    _uploads: Vec::new(),
                    _state: None,
                }],
                vec![0],
                queues::GRAPHICS,
                [0; 2],
            );
            host::settle_for_fence();
        };
        let mut expected = vec![0u8; N];
        let mut publish = |range: std::ops::Range<usize>, value: u8| {
            cpu.cast::<u8>()
                .add(range.start)
                .write_bytes(value, range.len());
            expected[range].fill(value);
            copy(owned, guest, N as u64);
            let verify = host.new_list().unwrap();
            verify
                .list
                .CopyBufferRegion(&readback, 0, &local.buffer, 0, N as u64);
            verify.close();
            host.execute(&[&verify]);
            assert!(std::slice::from_raw_parts(mapped.cast::<u8>(), N) == expected.as_slice());
        };
        publish(0..PAGE, 0x19);
        publish(0..N, 0x47);
        publish(3 * PAGE + 7..3 * PAGE + 20, 0x93);
        let fragmented_upload = |expected: &mut [u8], value: u8| {
            for page in (0..N / PAGE).filter(|p| p % 64 != 0) {
                cpu.cast::<u8>().add(page * PAGE).write_bytes(value, PAGE);
                expected[page * PAGE..(page + 1) * PAGE].fill(value);
            }
            let bytes = &shadow::CARD_STATS[0];
            let before = bytes.load(std::sync::atomic::Ordering::Relaxed);
            copy(owned, guest, N as u64);
            bytes.load(std::sync::atomic::Ordering::Relaxed) - before
        };
        assert_eq!(fragmented_upload(&mut expected, 0x62), N as u64);
        // Source and destination have different offsets. GPU output must be
        // visible to the CPU after the guest fence, including the partial tile.
        copy(
            guest + 64 * PAGE as u64,
            owned + 3 * PAGE as u64,
            PAGE as u64,
        );
        expected.copy_within(3 * PAGE..4 * PAGE, 64 * PAGE);
        assert!(std::slice::from_raw_parts(cpu.cast::<u8>(), N) == expected.as_slice());
        copy(owned, guest, N as u64);
        // Identical CPU density after GPU ownership must upload exact runs.
        assert_eq!(fragmented_upload(&mut expected, 0x37), (N / 64 * 63) as u64);
        cpu.cast::<u8>().add(N - 1).write(0x52);
        expected[N - 1] = 0x52;
        copy(owned, guest, N as u64);
        let verify = host.new_list().unwrap();
        verify
            .list
            .CopyBufferRegion(&readback, 0, &local.buffer, 0, N as u64);
        verify.close();
        host.execute(&[&verify]);
        assert!(std::slice::from_raw_parts(mapped.cast::<u8>(), N) == expected.as_slice());
        readback.Unmap(0, None);
        shadow::unregister(cpu as usize, guest);
        shadow::unregister(gpu as usize, owned);
        drop((mirror, local));
        assert!(regions::untake(gpu as usize));
        assert_ne!(VirtualFree(cpu, 0, MEM_RELEASE), 0);
        assert_ne!(VirtualFree(gpu, 0, MEM_RELEASE), 0);
    }
}
