use crate::{host, hostmem::Pool, list, queues, regions, shadow};
use std::time::Instant;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory4, IDXGIAdapter1};
use windows_sys::Win32::System::Memory::*;

const MEM_WRITE_WATCH: u32 = 0x20_0000;
const PAGE: usize = 65536;
const BASE: u64 = 0x9e3779b97f4a7c15;
const TAGS: [u64; 2] = [0x1515151515151515, 0xeaeaeaeaeaeaeaea];

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Pattern { Standard, SingleClose, ProfilePermuted }

fn word(i: usize, tag: u64) -> u64 { (i as u64).wrapping_mul(BASE) ^ tag }

fn fill(bytes: &mut [u64], tag: u64, every: usize) {
    for (page, chunk) in bytes.chunks_mut(PAGE / 8).enumerate().step_by(every) {
        for (i,p) in chunk.iter_mut().enumerate() { *p = word(page * (PAGE/8) + i, tag); }
    }
}

fn verify(bytes: &[u64], tag: u64, every: usize) {
    for (i,&observed) in bytes.iter().enumerate() {
        let expected = word(i, if (i / (PAGE/8)).is_multiple_of(every) { tag } else { 0 });
        assert_eq!(observed, expected, "mismatch at payload byte {}", i*8);
    }
}

/// Replay section-dirty-list/bench.cpp's producer and full-range consumer.
/// Start the queue clock before recording so both traces include that work.
fn trace(
    addr: u64,
    n: usize,
    mut write: impl FnMut(usize, &[u8]),
    destination: u64,
    local: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    readback: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    samples: usize,
    density: Option<bool>,
    reported: bool,
    pattern: Pattern,
) {
    let host = host::host().unwrap();
    let tiles = n / PAGE;
    let a: Vec<u8> = (0..n).map(|i| (i + 13 * (i / PAGE) + 31 * (i >> 24)) as u8).collect();
    let b: Vec<u8> = a.iter().map(|x| !x).collect();
    let mut second = vec![false; tiles];
    write(0, &a);
    let initial = host.new_list().unwrap();
    assert!(list::benchmark_copy(&initial, destination, addr, n as u64));
    initial.close();
    host.execute(&[&initial]);
    if density == Some(false) {
        // Force exact refreshes only in the scratch adapter. Keep both arms
        // read-only on the GPU so they have identical resources and hash work.
        shadow::benchmark_keep_exact(addr, n as u64);
    }
    let mut mapped = std::ptr::null_mut();
    unsafe { readback.Map(0, None, Some(&mut mapped)).unwrap(); }
    println!("mib,path,stride,frame,written_bytes,write_ms,queue_ms,total_ms,dma_bytes,copy_commands,imported_batches,direct_dma_bytes");
    let regular = [tiles + 1, tiles, tiles + 2, 16, 4, 1, tiles + 3, 0];
    let sweep = [1, 16, 32, 48, 56, 60, 62, 63, 64];
    let single = [tiles, 1];
    let permuted = [tiles + 3];
    let shapes: &[usize] = match pattern {
        Pattern::SingleClose => &single,
        Pattern::ProfilePermuted => &permuted,
        Pattern::Standard if density.is_some() => &sweep,
        Pattern::Standard => &regular,
    };
    for &stride in shapes {
        for index in 0..samples + 3 {
            let step = if stride == 0 {
                if (index / 4) % 2 == 1 { 1 } else { tiles }
            } else { stride };
            let start = Instant::now();
            let mut written = 0;
            if density.is_none() && step == 1 || density.is_some() && stride == 64 {
                let select = index % 2 == 1;
                write(0, if select { &b } else { &a });
                second.fill(select);
                written = n;
            } else {
                let mut flip = |page: usize| {
                    second[page] = !second[page];
                    let range = page * PAGE..(page + 1) * PAGE;
                    let source = if second[page] { &b } else { &a };
                    write(range.start, &source[range]);
                    written += PAGE;
                };
                if density.is_some() {
                    for page in 0..tiles {
                        if ((page + 3 * index) * stride) % 64 < stride { flip(page); }
                    }
                } else if step == tiles + 2 || step == tiles + 3 {
                    let (count, increment) = if step == tiles + 2 { (32, 1) } else { (tiles, 977) };
                    for i in 0..count { flip((index * 73 + i * increment) % tiles); }
                } else if step <= tiles {
                    for page in ((index * 73) % step..tiles).step_by(step) { flip(page); }
                }
            }
            use std::sync::atomic::Ordering::Relaxed;
            let previous_bytes = shadow::CARD_STATS[0].load(Relaxed);
            let previous_commands = shadow::CARD_STATS[1].load(Relaxed);
            let previous_imports = shadow::BENCHMARK_IMPORTED.load(Relaxed);
            let previous_direct = host::benchmark_upload_bytes();
            let previous_object = shadow::BENCHMARK_OBJECT_BYTES.load(Relaxed);
            let previous_object_sends = shadow::BENCHMARK_OBJECT_SENDS.load(Relaxed);
            let after_write = Instant::now();
            let consumer = host.new_list().unwrap();
            assert!(list::benchmark_copy(&consumer, destination, addr, n as u64));
            consumer.close();
            host.execute_late(vec![list::benchmark_detach(consumer)], vec![0], queues::GRAPHICS, [0; 2]);
            host::settle_for_fence();
            let done = Instant::now();
            let dma = shadow::CARD_STATS[0].load(Relaxed) - previous_bytes +
                shadow::BENCHMARK_OBJECT_BYTES.load(Relaxed) - previous_object;
            let commands = shadow::CARD_STATS[1].load(Relaxed) - previous_commands +
                shadow::BENCHMARK_OBJECT_SENDS.load(Relaxed) - previous_object_sends;
            let imported = shadow::BENCHMARK_IMPORTED.load(Relaxed) - previous_imports;
            let direct = host::benchmark_upload_bytes() - previous_direct;
            assert_eq!(imported > 0, reported && dma != 0, "unexpected native upload source");
            assert_eq!(direct, if reported { dma } else { 0 }, "bytes recorded with a live native lease");
            let verify = host.new_list().unwrap();
            unsafe { verify.list.CopyBufferRegion(readback, 0, local, 0, n as u64); }
            verify.close();
            host.execute(&[&verify]);
            let observed = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), n) };
            for (page, chunk) in observed.chunks_exact(PAGE).enumerate() {
                let expected = if second[page] { &b } else { &a };
                assert!(chunk == &expected[page * PAGE..(page + 1) * PAGE], "bad page {page} in frame {index}");
            }
            if index >= 3 {
                println!("{},mapper,{stride},{},{written},{:.4},{:.4},{:.4},{dma},{},{imported},{direct}",
                    n >> 20, index - 3, (after_write - start).as_secs_f64() * 1000.,
                    (done - after_write).as_secs_f64() * 1000., (done - start).as_secs_f64() * 1000.,
                    commands);
            }
        }
    }
    unsafe { readback.Unmap(0, None); }
}

/// Exercise a real XMem mapping supplied by the HLE benchmark entry point.
/// A normal registered card shadow and the regular recording and fence paths
/// service every GPU consumer. The caller owns all CPU writes to this range.
pub fn section_trace(addr: usize, n: usize, samples: usize, reported: bool, object: bool, pattern: Pattern,
                     write: impl FnMut(usize, &[u8])) {
    let h = host::host().expect("D3D12 host");
    assert!(samples > 0 && n.is_multiple_of(PAGE));
    if !object { shadow::register(addr, addr as u64, n as u64); }
    let source = shadow::find(addr as u64, n as u64).expect("source shadow");
    assert!(source.carded() || (pattern == Pattern::SingleClose && source.uploaded()), "expected card shadow or legacy object");
    let imported = shadow::benchmark_section_imported(addr as u64, n as u64);
    eprintln!("xmem=true card_resident=true section_import={imported} scoped_writer={reported} buffer_object={object}");
    assert!(!reported || imported, "the reported benchmark requires a genuine D3D12 section import");
    let destination = unsafe { VirtualAlloc(std::ptr::null(), n, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    assert_ne!(destination, 0);
    assert!(regions::take(destination, n));
    shadow::register(destination, destination as u64, n as u64);
    let local = shadow::find(destination as u64, n as u64).expect("GPU destination shadow");
    assert!(local.owned());
    let readback = h.read_back_buffer(Pool::ReadBack, n as u64).expect("verification readback");
    trace(addr as u64, n, write, destination as u64, &local.buffer, &readback, samples, None, reported, pattern);
    shadow::unregister(destination, destination as u64);
    drop(local);
    assert!(regions::untake(destination));
    assert_ne!(unsafe { VirtualFree(destination as *mut _, 0, MEM_RELEASE) }, 0);
    if !object { shadow::unregister(addr, addr as u64); }
}

pub fn create_object(addr: usize, n: usize) -> crate::wcheap::Resource {
    use crate::wcheap;
    let resource = wcheap::Resource { mem_flags: 4, bind: 1, memory: addr, len: n };
    wcheap::creating(resource.bind, resource.mem_flags, true, false);
    shadow::register(addr, addr as u64, n as u64);
    wcheap::created(resource, false);
    wcheap::create_ended(true);
    assert!(crate::bufobj::in_one(addr, n));
    resource
}

pub fn object_trace(addr: usize, n: usize, samples: usize, reported: bool, pattern: Pattern) {
    use crate::wcheap;
    let resource = create_object(addr, n);
    let tiles = n / PAGE;
    let profiling = pattern == Pattern::ProfilePermuted;
    let mut ordinal = 0;
    let mut observation = Vec::with_capacity(if profiling { samples * tiles / 16 } else { 0 });
    section_trace(addr, n, samples, reported, true, pattern, |at, src| {
        let lock = wcheap::Lock { ptr: addr + at, size: src.len(), mode: 2, resource: Some(resource) };
        let window = || {
            wcheap::locked(lock);
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), lock.ptr as *mut u8, src.len()); }
            wcheap::unlocking(lock);
        };
        if !profiling || src.len() != PAGE { window(); return; }
        let page = ordinal % tiles;
        let frame = ordinal / tiles;
        ordinal += 1;
        if frame < 3 || page % 16 != frame % 16 { window(); return; }
        let a = Instant::now();
        wcheap::locked(lock);
        let b = Instant::now();
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), lock.ptr as *mut u8, src.len()); }
        let c = Instant::now();
        wcheap::unlocking(lock);
        let d = Instant::now();
        observation.push((frame - 3, (b-a).as_nanos(), (c-b).as_nanos(), (d-c).as_nanos()));
    });
    if profiling {
        assert_eq!(observation.len(), samples * tiles / 16);
        eprintln!("frame,lock_ns,store_ns,unlock_ns");
        for (frame, lock, store, unlock) in observation { eprintln!("{frame},{lock},{store},{unlock}"); }
    }
    wcheap::released(addr, 0);
    shadow::unregister(addr, addr as u64);
}

/// Every frame copies an independently seeded VRAM image into the full guest
/// range. Adjacent reference images differ on one of every `every` tiles.
/// Verification starts only after the regular guest fence makes RAM readable.
pub fn section_download(addr: usize, n: usize, samples: usize, every: usize, reported: bool, pieces: usize) {
    assert!(every > 0 && pieces > 0 && n.is_multiple_of(pieces));
    let h = host::host().unwrap();
    let len = n as u64;
    shadow::register(addr, addr as u64, len);
    let dst = shadow::find(addr as u64, len).unwrap();
    assert!(dst.carded());
    let (seed, mapped) = h.upload_buffer(Pool::Upload, len).unwrap();
    let mut sources = Vec::new();
    for tag in TAGS {
        let va = unsafe { VirtualAlloc(std::ptr::null(), n, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert!(va != 0 && regions::take(va, n));
        shadow::register(va, va as u64, len);
        let local = shadow::find(va as u64, len).unwrap();
        assert!(local.owned());
        let words = unsafe { std::slice::from_raw_parts_mut(mapped.cast(), n / 8) };
        fill(words, 0, 1);
        fill(words, tag, every);
        let list = h.new_list().unwrap();
        unsafe { list.list.CopyBufferRegion(&local.buffer, 0, &seed, 0, len); }
        list.close();
        h.execute(&[&list]);
        sources.push((va, local));
    }
    println!("mib,page_step,frame,submit_ms,completion_ms,direct_bytes");
    for index in 0..samples + 3 {
        let list = h.new_list().unwrap();
        let block = n / pieces;
        for offset in (0..n).step_by(block) {
            assert!(list::benchmark_copy(&list, (addr + offset) as u64,
                (sources[index % 2].0 + offset) as u64, block as u64));
        }
        list.close();
        let lists = vec![list::benchmark_detach(list)];
        let previous = host::benchmark_direct_bytes();
        let start = Instant::now();
        h.execute_late(lists, vec![0], queues::GRAPHICS, [0; 2]);
        let submit = start.elapsed();
        host::settle_for_fence();
        let complete = start.elapsed();
        let direct = host::benchmark_direct_bytes() - previous;
        verify(unsafe { std::slice::from_raw_parts(addr as *const u64, n / 8) }, TAGS[index % 2], every);
        assert_eq!(direct, if reported { len } else { 0 }, "direct GPU publication eligibility");
        if index >= 3 {
            println!("{},{every},{},{:.4},{:.4},{direct}", n >> 20, index - 3,
                submit.as_secs_f64() * 1000., complete.as_secs_f64() * 1000.);
        }
    }
    shadow::unregister(addr, addr as u64);
    drop(dst);
    for (va, resource) in sources {
        shadow::unregister(va, va as u64);
        drop(resource);
        assert!(regions::untake(va));
        assert_ne!(unsafe { VirtualFree(va as *mut _, 0, MEM_RELEASE) }, 0);
    }
}

/// One process per shape, so no previous shadow can occupy its VRAM budget.
pub fn run() {
    let argv: Vec<String> = std::env::args().collect();
    assert_eq!(argv.len(),5,"mapper mib upload|download|lookup|trace|density|density_exact samples every_nth_64k_page");
    let mib:usize = argv[1].parse().unwrap();
    let direction = argv[2].as_str();
    let samples:usize = argv[3].parse().unwrap();
    let every:usize = argv[4].parse().unwrap();
    assert!(matches!(direction,"upload"|"download"|"lookup"|"trace"|"density"|"density_exact") && (1..=256).contains(&mib) && every>0 && samples>0);
    let bytes = mib << 20;
    let n = bytes as u64;
    let h = host::host().expect("real delphinium host device");

    let adapter: IDXGIAdapter1 = unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().unwrap();
        factory.EnumAdapterByLuid(h.device.GetAdapterLuid()).unwrap()
    };
    let desc = unsafe { adapter.GetDesc1().unwrap() };
    let name = String::from_utf16_lossy(desc.Description.split(|&c|c==0).next().unwrap());
    assert_eq!(desc.VendorId,0x1002,"expected AMD, got {name}");
    let backing = unsafe { VirtualAlloc(std::ptr::null(), bytes + 2*PAGE,
        MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }.cast::<u8>();
    assert!(!backing.is_null());
    let addr = backing as u64 + PAGE as u64;
    // The application owns both guards and changes pages on an actual write-watched allocation.
    let guards = unsafe { std::slice::from_raw_parts_mut(backing,bytes+2*PAGE) };
    guards[..PAGE].fill(0x35); guards[PAGE+bytes..].fill(0xb9);
    let title = unsafe { std::slice::from_raw_parts_mut(addr as *mut u64,bytes/8) };
    fill(title,0,1);
    let begin = Instant::now();
    shadow::register(addr as usize,addr,n);
    let copy = shadow::find(addr,n).expect("registered full title shadow");
    let placement = if copy.carded() { "card" } else { "host" };
    let init_us = begin.elapsed().as_micros();
    eprintln!("adapter={name} placement={} cold_register_find_us={init_us} card_compare_ready={}",placement,h.card_ready());
    if direction=="lookup" {
        for frame in 0..samples {
            let t=Instant::now();
            for i in 0..65536 {
                let offset=(((i*4051) % (bytes / PAGE))*PAGE + 64) as u64;
                let found=shadow::find(addr+offset,128).unwrap();
                assert_eq!(std::hint::black_box(found.gpu(addr+offset)),copy.gpu(addr)+offset);
            }
            println!("lookup,{mib},{frame},{:.3}",t.elapsed().as_secs_f64()*1e9/65536.);
        }
        return;
    }
    // Supply genuine GPU-owned guest ranges; copy_owned resolves both sides and
    // records CopySource/CopyDest refresh, GPU writes and barriers itself.
    let count = if direction == "download" { 2 } else { 1 };
    let mut local = Vec::new();
    for _ in 0..count {
        let va = unsafe { VirtualAlloc(std::ptr::null(),bytes,MEM_RESERVE,PAGE_NOACCESS) } as usize;
        assert_ne!(va,0);
        assert!(regions::take(va,bytes));
        shadow::register(va,va as u64,n);
        let s=shadow::find(va as u64,n).expect("GPU-owned guest endpoint");
        assert!(s.owned());
        local.push((va as u64,s));
    }
    let readback = h.read_back_buffer(Pool::ReadBack,n).expect("readback for independent verifier");
    if matches!(direction,"trace"|"density"|"density_exact") {
        assert!(copy.carded() && matches!(mib, 64 | 256));
        // The trace runner owns these reservations for its process lifetime.
        let title = unsafe { std::slice::from_raw_parts_mut(title.as_mut_ptr().cast::<u8>(), bytes) };
        trace(addr, bytes, |start, data| title[start..start + data.len()].copy_from_slice(data),
            local[0].0, &local[0].1.buffer, &readback, samples,
            (direction != "trace").then_some(direction == "density"), false, Pattern::Standard);
        assert!(unsafe { std::slice::from_raw_parts(backing, PAGE) }.iter().all(|&v| v == 0x35));
        assert!(unsafe { std::slice::from_raw_parts(backing.add(PAGE + bytes), PAGE) }.iter().all(|&v| v == 0xb9));
        return;
    }
    let (up, mapped) = h.upload_buffer(Pool::Upload,n).expect("producer seed");
    let l=h.new_list().unwrap();
    assert!(list::benchmark_copy(&l,local[0].0,addr,n));
    l.close(); h.execute(&[&l]);
    if direction=="download" {
        for (i,tag) in TAGS.into_iter().enumerate() {
            let upload = unsafe {std::slice::from_raw_parts_mut(mapped.cast::<u64>(),bytes/8)};
            fill(upload,0,1);
            fill(upload,tag,every);
            let l=h.new_list().unwrap();
            unsafe {l.list.CopyBufferRegion(&local[i].1.buffer,0,&up,0,n);}
            l.close(); h.execute(&[&l]);
        }
    }
    let mut rb=std::ptr::null_mut();
    unsafe {readback.Map(0,None,Some(&mut rb)).unwrap();}
    for frame in 0..samples+1 {
        let t = frame % 2;
        let l=h.new_list().unwrap();
        if direction=="upload" {
            assert!(list::benchmark_copy(&l,local[0].0,addr,n));
        } else {
            assert!(list::benchmark_copy(&l,addr,local[t].0,n));
        }
        l.close();
        if direction=="upload" {fill(title,TAGS[t],every);}
        let lists=vec![list::benchmark_detach(l)];
        let order=vec![0];
        let start=Instant::now();
        h.execute_late(lists,order,queues::GRAPHICS,[0;2]);
        let returned=start.elapsed();
        host::settle_for_fence();
        let finished=start.elapsed();
        if direction=="upload" {
            let verify_list=h.new_list().unwrap();
            unsafe { verify_list.list.CopyBufferRegion(&readback,0,&local[0].1.buffer,0,n); }
            verify_list.close(); h.execute(&[&verify_list]);
            verify(unsafe {std::slice::from_raw_parts(rb.cast(),bytes/8)},TAGS[t],every);
        } else { verify(title,TAGS[t],every); }
        let prefix=unsafe{std::slice::from_raw_parts(backing,PAGE)};
        let suffix=unsafe{std::slice::from_raw_parts(backing.add(PAGE+bytes),PAGE)};
        assert!(prefix.iter().all(|b|*b==0x35) && suffix.iter().all(|b|*b==0xb9));
        if frame>0 {
            let changed=bytes.div_ceil(PAGE*every)*PAGE;
            println!("{direction},{mib},{every},{},{changed},{:.3},{:.3},{}",frame-1,returned.as_secs_f64()*1e6,finished.as_secs_f64()*1e6,placement);
        }
    }
    unsafe {readback.Unmap(0,None);}
    shadow::unregister(addr as usize,addr);
    drop(copy);
    for (va,res) in local {
        shadow::unregister(va as usize,va);
        drop(res); assert!(regions::untake(va as usize));
        unsafe { assert_ne!(VirtualFree(va as *mut _,0,MEM_RELEASE),0); }
    }
    unsafe { assert_ne!(VirtualFree(backing.cast(),0,MEM_RELEASE),0); }
}
