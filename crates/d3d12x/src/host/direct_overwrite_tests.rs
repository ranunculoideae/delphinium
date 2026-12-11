use super::*;
use crate::{list, regions, section_ram, shadow};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory::*;

const SIZE: usize = 2 << 20;
const BEGIN: usize = 65_529;
const END: usize = BEGIN + 519;
static SECTION: OnceLock<(Arc<section_ram::Backing>, [usize; 2])> = OnceLock::new();

fn resolve(at: usize, len: usize) -> Option<section_ram::Span> {
    let (back, bases) = SECTION.get()?;
    bases.iter().find_map(|&base| {
        let off = at.checked_sub(base)?;
        (off.checked_add(len)? <= SIZE).then(|| back.span(at, off, len))?
    })
}

#[test]
#[ignore = "requires a discrete D3D12 device and a fresh process for the section resolver"]
fn direct_overwrite_preserves_guards_and_serializes_alias_writer() {
    let h = host().expect("D3D12");
    // SAFETY: private anonymous section and two views owned by this fixture.
    let (cpu, alias) = unsafe {
        let handle = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            SIZE as u32,
            std::ptr::null(),
        );
        assert!(!handle.is_null());
        let a = MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, 0).Value as usize;
        let b = MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, 0).Value as usize;
        assert!(a != 0 && b != 0 && a != b);
        let back = section_ram::Backing::from_handle(handle, SIZE).unwrap();
        CloseHandle(handle);
        assert!(SECTION.set((back, [a, b])).is_ok());
        (a, b)
    };
    section_ram::install_resolver(resolve, |_, _| None);
    let span = resolve(cpu, SIZE).unwrap();
    // SAFETY: all CPU writes go through this writer, using the second alias.
    let writer = unsafe { section_ram::writer(alias, SIZE) }.unwrap();
    assert!(writer.write(0, &vec![0x62; SIZE]));
    let journal = span.subscribe();
    assert_eq!(journal.take(0, SIZE), Some(vec![(0, SIZE)]));
    let local =
        unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    assert_ne!(local, 0);
    assert!(regions::take(local, SIZE));
    for at in [local, cpu] {
        shadow::register(at, at as u64, SIZE as u64);
    }
    let src = shadow::find(local as u64, SIZE as u64).unwrap();
    let dest = shadow::find(cpu as u64, SIZE as u64).unwrap();
    assert!(src.owned() && dest.section_span().is_some());
    let (seed, ptr) = h
        .upload_buffer(crate::hostmem::Pool::Upload, SIZE as u64)
        .unwrap();
    let seed_list = h.new_list().unwrap();
    // SAFETY: both whole buffers have SIZE bytes; both survive this wait.
    unsafe {
        ptr.write_bytes(0xD6, SIZE);
        seed_list
            .list
            .CopyBufferRegion(&src.buffer, 0, &seed, 0, SIZE as u64);
    }
    seed_list.close();
    h.execute(&[&seed_list]);
    let copy = h.new_list().unwrap();
    assert!(list::copy_owned(
        &copy,
        (cpu + BEGIN) as u64,
        (local + 41) as u64,
        (END - BEGIN) as u64
    ));
    copy.close();
    assert!(direct_overwrites(&[&copy], &h.device).is_some());
    // A prior SRV read of identical bytes deduplicates the copy's refresh.
    // That recorded read still requires the original destination contents.
    let earlier_read = h.new_list().unwrap();
    dest.refresh(
        &earlier_read,
        (cpu + BEGIN) as u64,
        (END - BEGIN) as u64);
    assert!(list::copy_owned(
        &earlier_read,
        (cpu + BEGIN) as u64,
        local as u64,
        (END - BEGIN) as u64
    ));
    earlier_read.close();
    assert!(direct_overwrites(&[&earlier_read], &h.device).is_none());
    let gate: ID3D12Fence = unsafe { h.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    unsafe { h.queues[crate::queues::GRAPHICS].Wait(&gate, 1) }.unwrap();
    // Even a failed assertion on the worker must release the native queue.
    struct Open(ID3D12Fence);
    impl Drop for Open {
        fn drop(&mut self) {
            unsafe { self.0.Signal(1) }.unwrap();
        }
    }
    std::thread::scope(|scope| {
        let held = Open(gate);
        scope.spawn(|| {
            let gate = held;
            let limit = Instant::now() + Duration::from_secs(10);
            while span.lease_read(BEGIN, END).is_some() {
                assert!(
                    Instant::now() < limit,
                    "production direct write lease never appeared"
                );
                std::thread::yield_now();
            }
            // These bytes share an OS page with either end of the transfer.
            assert!(writer.write(BEGIN - 1, &[0xA3]));
            assert!(writer.write(END, &[0xB4]));
            let (start, started) = mpsc::channel();
            let (finish, finished) = mpsc::channel();
            std::thread::scope(|s| {
                s.spawn(|| {
                    start.send(()).unwrap();
                    assert!(writer.write(BEGIN + 15, &[0xE5]));
                    finish.send(()).unwrap();
                });
                started.recv().unwrap();
                let blocked = finished.recv_timeout(Duration::from_millis(40)).is_err();
                drop(gate);
                assert!(blocked, "overlapping alias write raced GPU output");
                finished.recv_timeout(Duration::from_secs(10)).unwrap();
            });
        });
        h.execute(&[&copy]);
    });
    let matches =
        |expected: &[u8]| unsafe { std::slice::from_raw_parts(cpu as *const u8, SIZE) == expected };
    let mut expected = vec![0x62; SIZE];
    expected[BEGIN..END].fill(0xD6);
    expected[BEGIN - 1] = 0xA3;
    expected[BEGIN + 15] = 0xE5;
    expected[END] = 0xB4;
    assert!(matches(&expected));
    assert_eq!(journal.take(0, SIZE), Some(vec![(BEGIN - 1, END + 1)]));
    // Replay the same closed commands, including GPU bytes identical to their
    // earlier values. The unconditional overwrite restores the CPU-edited byte.
    h.execute(&[&copy]);
    expected[BEGIN + 15] = 0xD6;
    assert!(matches(&expected));
    assert_eq!(journal.take(0, SIZE), Some(vec![(BEGIN, END)]));

    // Two copies recorded in one list and a third in a second list. The
    // second list uses an independent VRAM shadow of the same physical RAM.
    shadow::register(alias, alias as u64, SIZE as u64);
    let jobs = [
        (120_011, 37, 8000, 0x4A),
        (120_101, 54, 9000, 0x5B),
        (327_665, 73, 10_000, 0x6C),
    ];
    let front = h.new_list().unwrap();
    let tail = h.new_list().unwrap();
    for (i, &(dst, bytes, from, value)) in jobs.iter().enumerate() {
        unsafe {
            ptr.add(from).write_bytes(value, bytes);
        }
        let (cmd, base) = if i < 2 { (&front, cpu) } else { (&tail, alias) };
        assert!(list::copy_owned(
            cmd,
            (base + dst) as u64,
            (local + from) as u64,
            bytes as u64
        ));
        expected[dst..dst + bytes].fill(value);
    }
    h.execute(&[&seed_list]);
    front.close();
    tail.close();
    let batch = [&front, &tail];
    assert_eq!(direct_overwrites(&batch, &h.device).unwrap().len(), 3);
    h.execute(&batch);
    assert!(
        matches(&expected),
        "multi-list direct publication or guards differ"
    );
    let changed: Vec<_> = jobs.iter().map(|&(a, n, _, _)| (a, a + n)).collect();
    assert_eq!(journal.take(0, SIZE), Some(changed));

    // A different virtual address aliases the third byte of front's first
    // output. Refuse the entire batch and release its earlier exact leases.
    let overlap = h.new_list().unwrap();
    assert!(list::copy_owned(
        &overlap,
        (alias + jobs[0].0 + 2) as u64,
        local as u64,
        4
    ));
    overlap.close();
    assert!(direct_overwrites(&[&front, &overlap], &h.device).is_none());
    assert!(span.lease_read(jobs[0].0, jobs[0].0 + 1).is_some());
    assert!(direct_overwrites(&[&front, &earlier_read], &h.device).is_none());
    assert!(direct_overwrites(&[&front, &front], &h.device).is_none());
    assert!(
        !dest.has_private_staging(),
        "managed transfer allocated a third image"
    );
    drop(writer);
    assert!(direct_overwrites(&[&copy], &h.device).is_none());
    // Ordinary raw CPU access now coexists with the legacy GPU byte merge.
    // The GPU changes byte 12, the CPU changes byte 15 after the snapshot;
    // both are in the same 64-byte cache line on the far side of the boundary.
    unsafe { ptr.add(41 + 12).write(0xA7) };
    h.execute(&[&seed_list]);
    let q = crate::queues::GRAPHICS;
    let gate: ID3D12Fence = unsafe { h.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let previous = h.signalled[q].load(Ordering::Acquire);
    unsafe { h.queues[q].Wait(&gate, 1) }.unwrap();
    std::thread::scope(|s| {
        let held = Open(gate);
        s.spawn(|| {
            let gate = held;
            let limit = Instant::now() + Duration::from_secs(10);
            while h.signalled[q].load(Ordering::Acquire) == previous {
                assert!(Instant::now() < limit, "GPU work never submitted");
                std::thread::yield_now();
            }
            unsafe { ((alias + BEGIN + 15) as *mut u8).write_volatile(0x7C) };
            drop(gate);
        });
        h.execute(&[&copy]);
    });
    expected[BEGIN + 12] = 0xA7;
    expected[BEGIN + 15] = 0x7C;
    assert!(matches(&expected), "mixed CPU/GPU publication lost a byte");
    assert!(
        dest.has_private_staging(),
        "the mixed writer needs its own baseline"
    );
    for at in [cpu, alias, local] {
        shadow::unregister(at, at as u64);
    }
    assert!(regions::untake(local));
    unsafe {
        VirtualFree(local as *mut _, 0, MEM_RELEASE);
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: cpu as *mut _,
        });
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: alias as *mut _,
        });
    }
}
