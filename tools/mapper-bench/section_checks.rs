//! Integration coverage of the ordinary guest buffer-object producer hooks.
use crate::{host, hostmem::Pool, list, queues, regions, section_ram, shadow, wcheap};
use windows_sys::Win32::System::Memory::*;

pub fn materialize(at: usize, n: usize) {
    let span = section_ram::lookup(at, n).expect("eligible committed reservation");
    // The temporary COM reference never leaves this GPU-crate probe.
    assert!(
        span.gpu(&host::host().unwrap().device).is_some(),
        "actual native import"
    );
}

pub fn locks(addr: usize, n: usize) {
    let h = host::host().unwrap();
    let span = section_ram::lookup(addr, n).expect("real coherent XMem allocation");
    let changes = span.subscribe();
    let resource = crate::mapper_benchmark::create_object(addr, n);
    assert_eq!(
        changes.take(0, n),
        Some(vec![(0, n)]),
        "ordinary creation must establish a producer"
    );

    let va = unsafe { VirtualAlloc(std::ptr::null(), n, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    assert!(va != 0 && regions::take(va, n));
    shadow::register(va, va as u64, n as u64);
    let local = shadow::find(va as u64, n as u64).unwrap();
    let rb = h.read_back_buffer(Pool::ReadBack, n as u64).unwrap();
    let mut mapped = std::ptr::null_mut();
    unsafe {
        rb.Map(0, None, Some(&mut mapped)).unwrap();
    }
    let mut expected = vec![0u8; n];
    for (index, (at, count)) in [(0, n), (0xff11, 519), (0x12007, 1031), (n - 0x1001, 0xffc)]
        .into_iter()
        .enumerate()
    {
        for (i, v) in expected[at..at + count].iter_mut().enumerate() {
            *v = (i.wrapping_mul(31) ^ (i >> 12) ^ (index * 71)) as u8;
        }
        let lock = wcheap::Lock {
            ptr: addr + at,
            size: count,
            mode: 2,
            resource: Some(resource),
        };
        wcheap::locked(lock);
        unsafe {
            std::ptr::copy_nonoverlapping(expected.as_ptr().add(at), lock.ptr as *mut u8, count);
        }
        wcheap::unlocking(lock);
        let dirty = changes
            .take(0, n)
            .expect("matched guest unlock retained its producer");
        assert_eq!(
            dirty,
            vec![(at, at + count)],
            "authenticated lock must report the exact byte window"
        );

        let direct_before = host::benchmark_upload_bytes();
        let all_before = shadow::CARD_STATS[0].load(std::sync::atomic::Ordering::Relaxed);
        let consumer = h.new_list().unwrap();
        assert!(list::benchmark_copy(
            &consumer,
            va as u64,
            addr as u64,
            n as u64
        ));
        consumer.close();
        h.execute_late(
            vec![list::benchmark_detach(consumer)],
            vec![0],
            queues::GRAPHICS,
            [0; 2],
        );
        host::settle_for_fence();
        let direct_bytes = host::benchmark_upload_bytes() - direct_before;
        let all_bytes = shadow::CARD_STATS[0].load(std::sync::atomic::Ordering::Relaxed) - all_before;
        assert_eq!(direct_bytes, count as u64, "exact byte count submitted from native RAM");
        assert_eq!(all_bytes, direct_bytes, "unexpected staging or extra clean bytes in the transfer");
        let verifier = h.new_list().unwrap();
        unsafe {
            verifier
                .list
                .CopyBufferRegion(&rb, 0, &local.buffer, 0, n as u64);
        }
        verifier.close();
        h.execute(&[&verifier]);
        let bytes = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), n) };
        assert!(
            bytes == &expected[..],
            "guest buffer-object upload produced wrong bytes after lock {index}"
        );
        println!("coherent_object_fixture lock={index} reported_bytes={count} direct_bytes={direct_bytes} staged_bytes={} verified_bytes={n}", all_bytes - direct_bytes);
    }
    // A one-byte write made under a whole-buffer lock has no finer evidence.
    let whole = wcheap::Lock {
        ptr: addr,
        size: n,
        mode: 2,
        resource: Some(resource),
    };
    wcheap::locked(whole);
    unsafe {
        *(addr as *mut u8) ^= 0x81;
    }
    wcheap::unlocking(whole);
    assert_eq!(
        changes.take(0, n),
        Some(vec![(0, n)]),
        "a whole lock must publish all bytes"
    );
    // An unseen close cannot attest to when the CPU store occurred.
    wcheap::unlocking(wcheap::Lock {
        ptr: addr + 64,
        size: 8,
        mode: 2,
        resource: Some(resource),
    });
    assert!(
        changes.take(0, n).is_none(),
        "unpaired guest unlock must revoke the producer"
    );
    wcheap::released(addr, 0);
    shadow::unregister(addr, addr as u64);
    unsafe {
        rb.Unmap(0, None);
    }
    shadow::unregister(va, va as u64);
    drop(local);
    assert!(regions::untake(va));
    assert_ne!(unsafe { VirtualFree(va as *mut _, 0, MEM_RELEASE) }, 0);
}
