use super::*;

#[test]
#[ignore = "requires D3D12 and a fresh process for the singleton title heap"]
fn published_heap_snapshots_survive_overwrites_and_preserve_gpu_gaps() {
    use crate::{host::host, hostmem::Pool, regions, shadow};
    use windows_sys::Win32::System::Memory::*;

    const SIZE: usize = 2 << 20;
    const GAP: std::ops::Range<usize> = 65_529..65_563;
    let h = host().expect("D3D12");
    let address = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert_ne!(address, 0);
    let ram = unsafe { std::slice::from_raw_parts_mut(address as *mut u8, SIZE) };
    assert!(regions::take(address, SIZE));
    shadow::register(address, address as u64, SIZE as u64);
    let target = shadow::find(address as u64, SIZE as u64).unwrap();
    assert!(target.owned());
    let (seed, ptr) = h.upload_buffer(Pool::Upload, SIZE as u64).unwrap();
    let native = h.new_list().unwrap();
    unsafe {
        ptr.write_bytes(0xd6, SIZE);
        native.list.CopyBufferRegion(&target.buffer, 0, &seed, 0, SIZE as u64);
    }
    native.close();
    h.execute(&[&native]);
    let rb = h.read_back_buffer(Pool::ReadBack, SIZE as u64 + 160).unwrap();
    let verify = |expected: &[u8], prior: Option<&Queued>| {
        let consumer = h.new_list().unwrap();
        unsafe {
            consumer.list.CopyBufferRegion(&rb, 0, &target.buffer, 0, SIZE as u64);
        }
        if let Some(prior) = prior {
            unsafe {
                consumer
                    .list
                    .CopyBufferRegion(&rb, SIZE as u64, &prior.buffer, prior.offset, 160);
            }
        }
        consumer.close();
        h.execute(&[&consumer]);
        let mut data = std::ptr::null_mut();
        unsafe {
            rb.Map(0, None, Some(&mut data)).unwrap();
            let got = std::slice::from_raw_parts(data as *const u8, SIZE);
            let difference = got.iter().zip(expected).position(|(a, b)| a != b);
            if prior.is_some() {
                let old = std::slice::from_raw_parts((data as *const u8).add(SIZE), 160);
                assert!(
                    old.iter().all(|&v| v == 0x11),
                    "new publication mutated a detached staging cut"
                );
            }
            rb.Unmap(0, None);
            assert_eq!(difference, None, "first differing byte in the actual GPU image");
        }
    };

    hooked();
    cards_own(&[(address + GAP.start, address + GAP.end)]);
    for (i, v) in ram.iter_mut().enumerate() {
        *v = (i.wrapping_mul(13) ^ (i >> 12)) as u8;
    }
    let mut expected = ram.to_vec();
    expected[GAP].fill(0xd6);
    assert!(fill(&target));
    assert_eq!(feed().queued.len(), 2, "initial DMA omits the protected gap");
    ram.fill(0xee);
    verify(&expected, None);
    assert!(!queued());

    for (a, b, value) in [(700, 1100, 0x31), (720, 920, 0x42), (830, 1320, 0x53), (740, 890, 0x64)] {
        ram[a..b].fill(value);
        expected[a..b].fill(value);
        written(address + a, b - a, Event::WriteBack);
    }
    ram[GAP.start - 19..GAP.end + 27].fill(0x78);
    expected[GAP.start - 19..GAP.start].fill(0x78);
    expected[GAP.end..GAP.end + 27].fill(0x78);
    written(address + GAP.start - 19, 19 + GAP.len() + 27, Event::WriteBack);
    ram.fill(0x99);
    verify(&expected, None);

    // A newer write to a single page must override an intervening bulk
    // update even when the submitter visits its lane before the bulk lane.
    let updates = [(8192, 92, 0x11), (4095, 16386, 0x22), (8192, 92, 0x33),
                   (12288, 92, 0x44), (12000, 5000, 0x55), (12400, 92, 0x66)];
    for (a, n, value) in updates {
        ram[a..a + n].fill(value);
        written(address + a, n, Event::WriteBack);
        expected[a..a + n].fill(value);
    }
    ram.fill(0x99);
    verify(&expected, None);

    // Another thread's newer bytes stay on top when this thread goes on to the range beside its own.
    ram[4096..4608].fill(0x11);
    written(address + 4096, 256, Event::WriteBack);
    ram[4096..4352].fill(0x22);
    std::thread::scope(|s| { s.spawn(|| written(address + 4096, 256, Event::WriteBack)); });
    written(address + 4352, 256, Event::WriteBack);
    expected[4096..4352].fill(0x22);
    expected[4352..4608].fill(0x11);
    verify(&expected, None);

    // Detach a production batch and defer its copy, then publish again
    // at exactly the same addresses. Both snapshots must stay independent.
    // Submit both versions together at their real next retirement sequence.
    ram[800..960].fill(0x11);
    written(address + 800, 160, Event::WriteBack);
    let sequence = crate::host::started() + 1;
    let (prior, _) = take_for_send(sequence).unwrap();
    assert_eq!(prior.len(), 1);
    ram[800..960].fill(0x22);
    written(address + 800, 160, Event::WriteBack);
    expected[800..960].fill(0x22);
    verify(&expected, Some(&prior[0]));
    assert!(crate::host::finished() >= sequence);

    // Freeze a full batch, then overwrite part of it before the numbered drain.
    for i in 0..128 {
        let a = 32768 + i * 128;
        ram[a..a + 64].fill(i as u8);
        written(address + a, 64, Event::WriteBack);
        expected[a..a + 64].fill(i as u8);
    }
    assert!(queued());
    ram[32784..32816].fill(0xde);
    written(address + 32784, 32, Event::WriteBack);
    expected[32784..32816].fill(0xde);
    ram.fill(0x99);
    verify(&expected, None);

    // Submit while writers are still live. The first batch is deterministic,
    // then later submissions race the remaining announcements.
    const WORKERS: usize = 8;
    const PER_WORKER: usize = 128;
    const BASE: usize = 256 << 10;
    let phase = std::sync::Barrier::new(WORKERS + 1);
    let finished = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for worker in 0..WORKERS {
            let (phase, finished) = (&phase, &finished);
            scope.spawn(move || {
                for record in 0..PER_WORKER {
                    let i = record * WORKERS + worker;
                    let at = address + BASE + i * 128;
                    // Interleaved but disjoint source records, one writer each.
                    unsafe { (at as *mut u8).write_bytes(i as u8, 92) };
                    written(at, 92, Event::WriteBack);
                    unsafe { (at as *mut u8).write_bytes(0xcc, 92) };
                    if record == 0 { phase.wait(); phase.wait(); }
                }
                finished.fetch_add(1, Ordering::Release);
            });
        }
        let submit = || {
            let list = h.new_list().unwrap();
            list.close();
            h.execute(&[&list]);
        };
        phase.wait();
        submit();
        phase.wait();
        while finished.load(Ordering::Acquire) != WORKERS {
            if queued() { submit(); } else { std::thread::yield_now(); }
        }
    });
    for i in 0..WORKERS * PER_WORKER {
        let a = BASE + i * 128;
        expected[a..a + 92].fill(i as u8);
    }
    verify(&expected, None);
    shadow::unregister(address, address as u64);
    assert!(regions::untake(address));
    assert_ne!(unsafe { VirtualFree(address as *mut _, 0, MEM_RELEASE) }, 0);
}

#[test]
#[ignore = "requires D3D12 with debug layer and a fresh process for the singleton title heap"]
fn scatter_debug_layer_multi_queue_repro() {
    use crate::{allocators, host::host, hostmem::Pool, queues, regions, shadow};
    use windows::Win32::Graphics::Direct3D12::{D3D12GetDebugInterface, ID3D12Debug};
    use windows::core::w;
    use windows_sys::Win32::System::Memory::*;

    crate::host::on_failure(|msg| panic!("HOST FAIL: {msg}"));

    unsafe {
        let mut debug: Option<ID3D12Debug> = None;
        D3D12GetDebugInterface(&mut debug).expect("D3D12 debug layer");
        debug.unwrap().EnableDebugLayer();
    }

    const SIZE: usize = 16 << 20;
    let h = host().expect("D3D12");
    let _ = h.log_messages();

    let address = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert_ne!(address, 0);
    let ram = unsafe { std::slice::from_raw_parts_mut(address as *mut u8, SIZE) };
    assert!(regions::take(address, SIZE));
    shadow::register(address, address as u64, SIZE as u64);
    let target = shadow::find(address as u64, SIZE as u64).unwrap();
    assert!(target.owned());

    let scratch = [
        h.uav_buffer(Pool::Copies, 4096).unwrap(),
        h.uav_buffer(Pool::Copies, 4096).unwrap(),
    ];
    let rb = h.read_back_buffer(Pool::ReadBack, SIZE as u64).unwrap();
    unsafe {
        let _ = target.buffer.SetName(w!("fed_heap_target"));
        let _ = scratch[0].SetName(w!("scratch_gfx"));
        let _ = scratch[1].SetName(w!("scratch_compute"));
    }

    hooked();
    ram.fill(0x55);
    let mut expected = ram.to_vec();
    assert!(fill(&target));

    let init = h.new_list().unwrap();
    init.close();
    h.execute(&[&init]);
    if let Some(msg) = h.log_messages() {
        panic!("debug layer messages after init:\n{msg}");
    }

    // 1. Same-queue burst on GRAPHICS (with COMPUTE idle) and on COMPUTE (with
    //    GRAPHICS idle): `record_scatter` runs with leftover copies and GPU
    //    writes to `fed_heap_target` without any cross-queue hazard.
    let mut kept_lists = Vec::new();
    for (phase_idx, queue) in [queues::GRAPHICS, queues::COMPUTE].into_iter().enumerate() {
        let alloc_kind = if queue == queues::COMPUTE { allocators::COMPUTE } else { allocators::DIRECT };
        for sub in 0..16usize {
            let iter = phase_idx * 16 + sub;
            // 48 disjoint 92-byte 4B-aligned writes -> hits record_scatter.
            for j in 0..48usize {
                let off = ((iter * 64 + j) * 256) % (SIZE - (8 << 20) - 4096);
                let val = ((iter + j) & 0xff) as u8;
                ram[off..off + 92].fill(val);
                expected[off..off + 92].fill(val);
                written(address + off, 92, Event::RecordPool);
            }
            // 2 overlapping writes -> goes to copy_queue leftover.
            let ov = 4096 + (iter % 16) * 256;
            ram[ov..ov + 128].fill(0xa1);
            written(address + ov, 128, Event::WriteBack);
            ram[ov + 32..ov + 160].fill(0xb2);
            written(address + ov + 32, 128, Event::WriteBack);
            expected[ov..ov + 32].fill(0xa1);
            expected[ov + 32..ov + 160].fill(0xb2);

            // 1 unaligned write -> goes to copy_queue leftover.
            let un = 128 + (iter % 16) * 64 + 1;
            ram[un..un + 37].fill(0xc3);
            expected[un..un + 37].fill(0xc3);
            written(address + un, 37, Event::WriteBack);

            // Submit a list on `queue` that reads `target.buffer`.
            let list = h.new_list_of(alloc_kind).unwrap();
            unsafe {
                list.list.CopyBufferRegion(&scratch[queue], 0, &target.buffer, 0, 256);
            }
            list.close();
            h.execute_on(&[&list], queue);
            kept_lists.push(list);

            if let Some(msg) = h.log_messages() {
                panic!("debug layer messages at iter {iter} (queue={queue}):\n{msg}");
            }
        }
        // Drain between phases so the other queue is idle.
        let drain = h.new_list().unwrap();
        drain.close();
        h.execute(&[&drain]);
    }

    // 2. Rapidly alternating GRAPHICS and COMPUTE async submissions where the
    //    other queue is still busy reading `target.buffer`: verifies
    //    `other_idle` gating avoids cross-queue `UNORDERED_ACCESS` hazards.
    for sub in 0..32usize {
        let iter = 32 + sub;
        let queue = if sub % 2 == 0 { queues::GRAPHICS } else { queues::COMPUTE };
        let alloc_kind = if queue == queues::COMPUTE { allocators::COMPUTE } else { allocators::DIRECT };

        for j in 0..48usize {
            let off = ((iter * 64 + j) * 256) % (SIZE - (8 << 20) - 4096);
            let val = ((iter + j) & 0xff) as u8;
            ram[off..off + 92].fill(val);
            expected[off..off + 92].fill(val);
            written(address + off, 92, Event::RecordPool);
        }
        let list = h.new_list_of(alloc_kind).unwrap();
        unsafe {
            list.list.CopyBufferRegion(&scratch[queue], 0, &target.buffer, 0, 256);
        }
        list.close();
        h.execute_on(&[&list], queue);
        kept_lists.push(list);

        if let Some(msg) = h.log_messages() {
            panic!("debug layer messages during alternating iter {iter} (queue={queue}):\n{msg}");
        }
    }

    // Drain and verify bytes.
    let consumer = h.new_list().unwrap();
    unsafe {
        consumer.list.CopyBufferRegion(&rb, 0, &target.buffer, 0, SIZE as u64);
    }
    consumer.close();
    h.execute(&[&consumer]);
    drop(kept_lists);
    if let Some(msg) = h.log_messages() {
        panic!("debug layer messages after drain:\n{msg}");
    }

    let mut data = std::ptr::null_mut();
    unsafe {
        rb.Map(0, None, Some(&mut data)).unwrap();
        let got = std::slice::from_raw_parts(data as *const u8, SIZE - (8 << 20));
        let diff = got.iter().zip(&expected[..SIZE - (8 << 20)]).position(|(a, b)| a != b);
        rb.Unmap(0, None);
        assert_eq!(diff, None, "first differing byte after multi-queue scatter");
    }

    shadow::unregister(address, address as u64);
    assert!(regions::untake(address));
    assert_ne!(unsafe { VirtualFree(address as *mut _, 0, MEM_RELEASE) }, 0);
}

#[test]
#[ignore = "requires D3D12 and a fresh process for the singleton title heap"]
fn a_write_never_lands_after_a_later_one_of_another_thread() {
    use crate::{regions, shadow};
    use std::sync::atomic::AtomicUsize;
    use windows_sys::Win32::System::Memory::*;

    const SIZE: usize = 2 << 20;
    const TURNS: usize = 300_000;
    let address = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert!(regions::take(address, SIZE));
    shadow::register(address, address as u64, SIZE as u64);
    hooked();
    assert!(fill(&shadow::find(address as u64, SIZE as u64).unwrap()));
    let _ = take_for_send(u64::MAX);
    // Two threads write the same bytes in turn, others write elsewhere, submissions drain meanwhile.
    let turn = AtomicUsize::new(0);
    let mut last = 0;
    std::thread::scope(|s| {
        for t in 0..8usize {
            let turn = &turn;
            s.spawn(move || loop {
                let i = turn.load(Ordering::Acquire);
                if i >= TURNS {
                    break;
                }
                if matches!(t, 0 | 7) {
                    if i % 2 == t % 2 {
                        unsafe { (address as *mut u64).write_volatile(i as u64 + 1) };
                        written(address, 8, Event::WriteBack);
                        turn.store(i + 1, Ordering::Release);
                    }
                } else {
                    written(address + t * 4096, 64, Event::WriteBack);
                    std::thread::yield_now();
                }
            });
        }
        while turn.load(Ordering::Acquire) < TURNS || queued() {
            for q in take_for_send(u64::MAX).into_iter().flat_map(|(batch, _)| batch).filter(|q| q.at == 0) {
                let mut data = std::ptr::null_mut();
                let value = unsafe {
                    q.buffer.Map(0, None, Some(&mut data)).unwrap();
                    let value = data.cast::<u8>().add(q.offset as usize).cast::<u64>().read_unaligned();
                    q.buffer.Unmap(0, None);
                    value
                };
                if value < last {
                    turn.store(TURNS, Ordering::Release);
                    panic!("write {value} is sent after write {last}");
                }
                last = value;
            }
        }
    });
    assert_eq!(last, TURNS as u64);
}
