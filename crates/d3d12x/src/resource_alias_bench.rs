//! Times the format-alias fallback on an isolated direct queue.
use super::*;
use crate::host::{Host, HostList, host};
use crate::hostmem::Pool;
use std::time::Instant;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R9G9B9E5_SHAREDEXP, DXGI_FORMAT_R32_UINT,
};
use windows::core::Interface;

const SRC: u32 = D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32;
const DST: u32 = D3D12_RESOURCE_STATE_COPY_DEST.0 as u32;
const WARMUP: usize = 5;
const SAMPLES: usize = 41;

// A real resource wrapper with a host-owned texture. HostList emits its
// transitions and returns it to COMMON when a list closes.
fn texture(w: u32, h: u32, format: u32) -> Box<Resource> {
    make_texture(w, h, format, 0)
}

fn make_texture(w: u32, h: u32, format: u32, flags: u32) -> Box<Resource> {
    let desc = ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: w.into(),
        height: h,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags,
    };
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let common = crate::barriers::LAYOUT_COMMON;
    let obj = new_resource(
        desc,
        heap,
        0,
        Backing::Address(std::ptr::null_mut()),
        common,
        std::ptr::null(),
        &[],
    );
    if flags != 0 {
        return obj;
    }
    let (native, _) = host_texture(&desc, common, std::ptr::null(), &[], 0).unwrap();
    assert_eq!(unsafe { native.GetDesc() }.Format.0 as u32, format);
    let _ = obj
        .host
        .made
        .set((std::sync::Arc::new(HostTexture::own(native, 0)), None.into()));
    obj
}

#[test]
#[ignore = "requires a hardware D3D12 device"]
fn lazy_depth_twins() {
    let bytes = || crate::hostmem::now().pools[Pool::Textures as usize][crate::hostmem::Place::Card as usize];
    for format in [39, 44] {
        let obj = make_texture(1024, 1024, format, 6);
        let id = &obj.object;
        let copy = host_copy(id).unwrap();
        assert!(host_side(id).unwrap().1.is_none());
        let before = bytes();
        let first = twin_resource(id).unwrap();
        let after = bytes();
        assert!(after > before);
        eprintln!("format {format} deferred {} bytes", after - before);
        assert_eq!(first, twin_resource(id).unwrap());
        assert_eq!(twin_plane_resource(id).is_some(), format == 44);
        assert_eq!(bytes(), after);
        assert!(std::sync::Arc::ptr_eq(&copy, &host_copy(id).unwrap()));
    }
}

fn transfer(
    list: &HostList,
    tex: &Resource,
    buf: &ID3D12Resource,
    mut fp: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    upload: bool,
) {
    let id = &tex.object;
    crate::list::uses(list, id, if upload { DST } else { SRC });
    let native = host_resource(id).unwrap();
    // SAFETY: the resources own these borrowed COM pointers until the queue
    // fence. Both formats use four bytes per texel with identical footprints.
    unsafe {
        fp.Footprint.Format = native.GetDesc().Format;
        let image = crate::texture::subresource(native, 0);
        let rows = crate::texture::placed(buf, fp);
        let (to, from) = if upload {
            (&image, &rows)
        } else {
            (&rows, &image)
        };
        list.list.CopyTextureRegion(to, 0, 0, 0, from, None);
    }
}

struct Timer {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: u64,
    freq: u64,
    heap: ID3D12QueryHeap,
    result: ID3D12Resource,
}
impl Timer {
    fn new(host: &Host) -> Self {
        // SAFETY: all objects belong to the same device.
        unsafe {
            let queue: ID3D12CommandQueue = host
                .device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let freq = queue.GetTimestampFrequency().unwrap();
            let fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let mut heap = None;
            host.device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        Count: 2,
                        NodeMask: 0,
                    },
                    &mut heap,
                )
                .unwrap();
            Self {
                queue,
                fence,
                value: 0,
                freq,
                heap: heap.unwrap(),
                result: host.read_back_buffer(Pool::Diagnostics, 16).unwrap(),
            }
        }
    }
    fn run(&mut self, lists: &[HostList]) {
        let cmds: Vec<Option<ID3D12CommandList>> =
            lists.iter().map(|l| Some(l.list.cast().unwrap())).collect();
        self.value += 1;
        // SAFETY: lists and resources are live until this synchronous wait returns.
        unsafe {
            self.queue.ExecuteCommandLists(&cmds);
            self.queue.Signal(&self.fence, self.value).unwrap();
            self.fence
                .SetEventOnCompletion(self.value, Default::default())
                .unwrap();
            assert_eq!(self.fence.GetCompletedValue(), self.value, "device removed");
        }
    }
    fn micros(&self) -> f64 {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: run completed both timestamp queries and their resolve.
        unsafe {
            self.result.Map(0, None, Some(&mut ptr)).unwrap();
            let p = ptr.cast::<u64>();
            let ticks = p.add(1).read() - p.read();
            self.result.Unmap(0, Some(&D3D12_RANGE::default()));
            ticks as f64 * 1e6 / self.freq as f64
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Case {
    One,
    SameList,
    SeparateLists,
    SeparateListsBaseline,
    WriteRead,
    WriteOnly,
    EmptyLists,
}

fn pattern(index: usize, seed: usize) -> u32 {
    (index as u32).wrapping_mul(0x85eb_ca6b) ^ [0xad50_3c9f, 0x1657_be36][seed]
}

fn bench(host: &Host, timer: &mut Timer, w: u32, h: u32) {
    let r32 = DXGI_FORMAT_R32_UINT.0 as u32;
    let source = texture(w, h, r32);
    let view = texture(w, h, DXGI_FORMAT_R9G9B9E5_SHAREDEXP.0 as u32);
    // Same shape with the game's UAV flag: ask the production allocator
    // whether the direct packed view is available on this device.
    let (_, casts) = host_texture(
        &ResourceDesc {
            flags: 4,
            ..source.desc
        },
        crate::barriers::LAYOUT_COMMON,
        std::ptr::null(),
        &[],
        0,
    )
    .unwrap();
    println!(
        "native_cast,{w},{h},{}",
        casts.contains(&(DXGI_FORMAT_R9G9B9E5_SHAREDEXP.0 as u32))
    );
    let seeds = [texture(w, h, r32), texture(w, h, r32)];
    let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut bytes = 0;
    // SAFETY: one subresource and storage for one footprint.
    unsafe {
        let desc = host_resource(&source.object).unwrap().GetDesc();
        host.device.GetCopyableFootprints(
            &desc,
            0,
            1,
            0,
            Some(&mut layout),
            None,
            None,
            Some(&mut bytes),
        );
    }
    let stride = layout.Footprint.RowPitch as usize / 4;
    let (upload, ptr) = host.upload_buffer(Pool::Upload, bytes).unwrap();
    let readback = host.read_back_buffer(Pool::ReadBack, bytes).unwrap();
    for (seed, tex) in seeds.iter().enumerate() {
        for y in 0..h as usize {
            for x in 0..w as usize {
                // SAFETY: within the mapped upload footprint.
                unsafe {
                    ptr.cast::<u32>()
                        .add(y * stride + x)
                        .write(pattern(y * w as usize + x, seed))
                };
            }
        }
        let list = host.new_list().unwrap();
        transfer(&list, tex, &upload, layout, true);
        if seed == 0 {
            transfer(&list, &source, &upload, layout, true);
        }
        list.close();
        timer.run(&[list]);
    }
    let mut current = 0;
    let verify = |timer: &mut Timer, tex: &Resource, seed: usize| {
        let list = host.new_list().unwrap();
        transfer(&list, tex, &readback, layout, false);
        list.close();
        timer.run(&[list]);
        let mut at = std::ptr::null_mut();
        // SAFETY: complete fenced readback. Check every texel, excluding row padding.
        unsafe {
            readback.Map(0, None, Some(&mut at)).unwrap();
            for y in 0..h as usize {
                let row = std::slice::from_raw_parts(at.cast::<u32>().add(y * stride), w as usize);
                for (x, &v) in row.iter().enumerate() {
                    assert_eq!(v, pattern(y * w as usize + x, seed), "pixel ({x},{y})");
                }
            }
            readback.Unmap(0, Some(&D3D12_RANGE::default()));
        }
    };
    // Record everything first, then submit in a different order. Poison the
    // destination so that mistakenly skipping the first refresh is observable.
    if w == 512 {
        let read = || {
            let list = host.new_list().unwrap();
            assert!(crate::texture::alias(&list, &view.object, &source.object));
            list.close();
            crate::list::Detached::from_host(list)
        };
        let writer = |dest: &Resource| {
            let list = host.new_list().unwrap();
            transfer(&list, dest, &upload, layout, true); // the upload holds seed 1
            list.close();
            crate::list::Detached::from_host(list)
        };
        let send = |lists, order, expected| {
            let before = crate::formatviews::skipped_alias_copies();
            host.execute_late(lists, order, crate::queues::GRAPHICS, [0; 2]);
            crate::host::settle_for_fence();
            assert_eq!(
                crate::formatviews::skipped_alias_copies() - before,
                expected
            );
        };
        send(vec![writer(&view)], vec![0], 0);
        verify(timer, &view, 1);
        send(vec![read()], vec![0], 0);
        verify(timer, &view, 0);
        send(vec![read(), read(), writer(&view)], vec![2, 1, 0], 1);
        verify(timer, &view, 0);
        send(
            vec![read(), read(), writer(&source), read()],
            vec![0, 2, 3, 1],
            1,
        );
        verify(timer, &view, 1);

        // A repeated recording cannot have a different predicate per occurrence.
        let repeated = read();
        let other = read();
        let runs = [repeated.host(), other.host(), repeated.host()];
        assert_eq!(unsafe { crate::host::coalesce_alias_reads(&runs, 2) }, 0);

        timer.run(std::slice::from_ref(repeated.host()));
        verify(timer, &view, 1);

        // Replay the same recording after a fenced write to its source.
        let reset = host.new_list().unwrap();
        crate::list::uses(&reset, &seeds[0].object, SRC);
        crate::list::uses(&reset, &source.object, DST);
        unsafe {
            reset.list.CopyResource(
                host_resource(&source.object).unwrap(),
                host_resource(&seeds[0].object).unwrap(),
            )
        };
        reset.close();
        timer.run(&[reset]);
        verify(timer, &source, 0);
        timer.run(std::slice::from_ref(repeated.host()));
        verify(timer, &view, 0);

        // A read between a source write and the next alias lookup must not
        // hide the write. Also verify a direct overwrite of the destination.
        let list = host.new_list().unwrap();
        assert!(crate::texture::alias(&list, &view.object, &source.object));
        transfer(&list, &view, &upload, layout, true);
        assert!(crate::texture::alias(&list, &view.object, &source.object));
        list.close();
        timer.run(&[list]);
        verify(timer, &view, 0);
        let list = host.new_list().unwrap();
        assert!(crate::texture::alias(&list, &view.object, &source.object));
        transfer(&list, &source, &upload, layout, true);
        crate::list::uses(&list, &source.object, SRC);
        assert!(crate::texture::alias(&list, &view.object, &source.object));
        list.close();
        timer.run(&[list]);
        current = 1;
        verify(timer, &view, current);
    }
    for case in [
        Case::One,
        Case::SameList,
        Case::SeparateLists,
        Case::SeparateListsBaseline,
        Case::WriteRead,
        Case::WriteOnly,
        Case::EmptyLists,
    ] {
        let n = if matches!(
            case,
            Case::SeparateLists | Case::SeparateListsBaseline | Case::EmptyLists
        ) {
            8
        } else {
            1
        };
        let lists: Vec<_> = (0..n + 2)
            .map(|_| host.new_closed_list_of(crate::allocators::DIRECT).unwrap())
            .collect();
        let mut cpu = Vec::new();
        let mut gpu = Vec::new();
        for sample in 0..WARMUP + SAMPLES {
            for list in &lists {
                list.reset();
            }
            // SAFETY: markers bracket all workload lists including their closing barriers.
            unsafe {
                lists[0]
                    .list
                    .EndQuery(&timer.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0)
            };
            lists[0].close();
            let before = crate::formatviews::alias_copies();
            let started = Instant::now();
            for idx in 0..if matches!(case, Case::One) { 1 } else { 8 } {
                let list = &lists[1 + if n == 1 { 0 } else { idx }];
                if matches!(case, Case::WriteRead | Case::WriteOnly) {
                    current = (sample + idx) % 2;
                    let seed = &seeds[current].object;
                    crate::list::uses(list, seed, SRC);
                    crate::list::uses(list, &source.object, DST);
                    // SAFETY: equal R32 textures transitioned to the copy states.
                    unsafe {
                        list.list.CopyResource(
                            host_resource(&source.object).unwrap(),
                            host_resource(seed).unwrap(),
                        )
                    };
                }
                let read = match case {
                    Case::EmptyLists | Case::WriteOnly => false,
                    _ => true,
                };
                if read {
                    assert!(crate::texture::alias(list, &view.object, &source.object));
                }
            }
            let recorded = started.elapsed().as_secs_f64() * 1e6;
            let count = crate::formatviews::alias_copies() - before;
            let expected = match case {
                Case::SeparateLists | Case::SeparateListsBaseline | Case::WriteRead => 8,
                Case::EmptyLists | Case::WriteOnly => 0,
                _ => 1,
            };
            assert_eq!(count, expected, "{case:?}");
            for list in &lists[1..=n] {
                list.close();
            }
            let end = &lists[n + 1];
            unsafe {
                end.list
                    .EndQuery(&timer.heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                end.list.ResolveQueryData(
                    &timer.heap,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    0,
                    2,
                    &timer.result,
                    0,
                );
            }
            end.close();
            let runs: Vec<_> = lists[1..=n].iter().collect();
            // SAFETY: fresh, closed recordings; run waits until the fence before reset.
            let skipped = if matches!(case, Case::SeparateListsBaseline) {
                0
            } else {
                unsafe { crate::host::coalesce_alias_reads(&runs, runs.len()) }
            };
            assert_eq!(
                skipped,
                if matches!(case, Case::SeparateLists) {
                    7
                } else {
                    0
                }
            );
            timer.run(&lists);
            let elapsed = timer.micros();
            if sample >= WARMUP {
                cpu.push(recorded);
                gpu.push(elapsed);
            }
            if sample >= WARMUP + SAMPLES - 2 {
                let tex = if matches!(case, Case::WriteOnly | Case::EmptyLists) {
                    &source
                } else {
                    &view
                };
                verify(timer, tex, current);
            }
        }
        cpu.sort_by(f64::total_cmp);
        gpu.sort_by(f64::total_cmp);
        let p95 = (SAMPLES * 95).div_ceil(100) - 1;
        println!(
            "alias,{w},{h},{case:?},{SAMPLES},{:.3},{:.3},{:.3},{:.3}",
            cpu[SAMPLES / 2],
            cpu[p95],
            gpu[SAMPLES / 2],
            gpu[p95]
        );
    }
}

#[test]
#[ignore = "requires a hardware D3D12 device; run alone in release mode"]
fn texture_alias_benchmark() {
    let host = host().expect("D3D12 device");
    let mut timer = Timer::new(host);
    println!("prefix,width,height,case,samples,cpu_p50_us,cpu_p95_us,gpu_p50_us,gpu_p95_us");
    for (w, h) in [(512, 512), (1920, 1080), (3840, 2160)] {
        bench(host, &mut timer, w, h);
    }
}
