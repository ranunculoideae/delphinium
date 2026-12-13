//! Run one ignored test per process. DXGI totals include driver allocations,
//! so subtract both live shim allocations and unused space in its heaps.
use super::{Place, Pool};
use crate::host::{self, Host};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

fn sample(h: &Host, stage: &str) {
    std::thread::sleep(std::time::Duration::from_millis(200));
    let [local, shared] = h.video_memory_groups().unwrap();
    let named = super::now().total(Place::Card);
    println!(
        "{stage}: local={} named={} unexplained={} shared={} KiB",
        local[1] / 1024,
        named / 1024,
        (local[1] as i64 - named as i64) / 1024,
        shared[1] / 1024
    );
}

fn start() -> &'static Host {
    let h = host::host().unwrap();
    sample(h, "device");
    let list = h.new_list().unwrap();
    list.close();
    h.execute(&[&list]);
    drop(list);
    sample(h, "submit baseline");
    h
}

#[test]
#[ignore = "isolated D3D12 VRAM benchmark"]
fn lists() {
    let h = start();
    let allocators: Vec<ID3D12CommandAllocator> = (0..64)
        .map(|_| {
            // SAFETY: direct allocators for the direct lists below.
            unsafe { h.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap()
        })
        .collect();
    sample(h, "64 allocators");
    let lists: Vec<_> =
        (0..1000).map(|_| crate::allocators::closed_list(crate::allocators::DIRECT, &h.device).unwrap()).collect();
    sample(h, "1000 closed lists");
    for (i, list) in lists.iter().enumerate() {
        // SAFETY: one open list per live allocator, no outstanding commands.
        unsafe {
            list.Reset(&allocators[i % 64], None).unwrap();
            list.Close().unwrap();
        }
    }
    sample(h, "1000 recorded empty lists");
    drop(lists);
    drop(allocators);
    sample(h, "released");
}

#[test]
#[ignore = "isolated D3D12 VRAM benchmark"]
fn descriptors() {
    let h = start();
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: 2_097_152,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };
    // SAFETY: live descriptor. Same size as the title's large view heap.
    let heap: ID3D12DescriptorHeap = unsafe { h.device.CreateDescriptorHeap(&desc) }.unwrap();
    sample(h, "view heap");
    let list = h.new_list().unwrap();
    // SAFETY: list open, heap held until execution finishes.
    unsafe {
        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
    }
    list.close();
    h.execute(&[&list]);
    sample(h, "bound");
    drop(list);
    drop(heap);
    sample(h, "released");
}

#[test]
#[ignore = "isolated D3D12 VRAM benchmark"]
fn pipelines() {
    let h = start();
    let root =
        host::root_signature_from_params(&h.device, &[host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)]).unwrap();
    let output = h.uav_buffer(Pool::Bind, 65536).unwrap();
    let mut psos = Vec::<ID3D12PipelineState>::new();
    sample(h, "root and output");
    for i in 0..2048 {
        let source =
            format!("RWByteAddressBuffer dst:register(u0); [numthreads(1,1,1)] void main(){{dst.Store({},{});}}", 4 * i, i + 1);
        let code = host::compile(&source, s!("main"), s!("cs_5_1")).unwrap();
        // SAFETY: root and shader bytes outlive creation. The descriptor borrows the root.
        psos.push(
            unsafe {
                h.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
            }
            .unwrap(),
        );
        if [0, 255, 1023, 2047].contains(&i) {
            sample(h, &format!("{} PSOs", i + 1));
        }
    }
    for batch in psos.chunks(128) {
        let list = h.new_list().unwrap();
        // SAFETY: each shader writes its own disjoint dword in a live UAV.
        // All referenced objects live past the synchronous execution.
        unsafe {
            list.list.SetComputeRootSignature(&root);
            list.list.SetComputeRootUnorderedAccessView(0, output.GetGPUVirtualAddress());
            for pso in batch {
                list.list.SetPipelineState(pso);
                list.list.Dispatch(1, 1, 1);
            }
        }
        list.close();
        h.execute(&[&list]);
    }
    sample(h, "dispatched");
    drop(psos);
    sample(h, "PSOs released");
}

#[test]
#[ignore = "isolated D3D12 VRAM benchmark"]
fn upscaler() {
    let h = start();
    let context = crate::fsr::benchmark_context();
    sample(h, "FSR 3440x1440");
    drop(context);
    sample(h, "released");
}

#[test]
#[ignore = "isolated D3D12 VRAM benchmark"]
fn dxr() {
    let h = start();
    let ready = crate::rt::benchmark_ready();
    sample(h, "empty TLAS built");
    drop(ready);
    sample(h, "released");
}

// Recreate a bounded sample from read-only recipes. No cache writers, no draws.
fn recipes(compute: bool) {
    crate::shader_replace::open().unwrap();
    use crate::pipeline::{GraphicsStates, ListedShaders, host::HostPipeline, visit_listed};
    let h = start();
    let dir = std::path::PathBuf::from(std::env::var_os("DELPHINIUM_VRAM_RECIPES").expect("set the pipeline cache folder"));
    let bytes = std::fs::read(dir.join("created-shaders.bin")).unwrap();
    let list = std::fs::read(dir.join("created-pipelines.bin")).unwrap();
    let (mut stored, _) = ListedShaders::new(&bytes);
    let mut states = GraphicsStates::default();
    let mut psos = Vec::new();
    let mut records = Vec::new();
    visit_listed(&list, |record| {
        if record.shaders().iter().any(|s| s.0 == "compute") == compute {
            records.push(record);
        }
    });
    let count = records.len().min(256);
    println!("sampling {count} of {} recipes", records.len());
    for i in 0..count {
        let record = &records[i * records.len() / count];
        let tried = i + 1;
        let Some(shaders) = record.shaders().iter().map(|&(stage, hash)| stored.resolve(stage, hash)).collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let (g, _) = record.graphics_cached(&mut states);
        if let Some(pso) = HostPipeline::new(&shaders, g.as_deref(), false) {
            psos.push(pso);
        }
        if tried == 1 || tried % 64 == 0 {
            sample(h, &format!("{} of {tried} recreated", psos.len()));
        }
    }
    assert!(!psos.is_empty());
    drop(psos);
    sample(h, "released");
}

#[test]
#[ignore = "requires saved pipeline recipes"]
fn graphics_recipes() {
    recipes(false);
}

#[test]
#[ignore = "requires saved pipeline recipes"]
fn compute_recipes() {
    recipes(true);
}

// Hold only one batch at a time. Sweep either side of the suspected 256 KiB boundary.
#[test]
#[ignore = "isolated D3D12 VRAM benchmark"]
fn buffer_granularity() {
    let h = start();
    let usage = || {
        std::thread::sleep(std::time::Duration::from_millis(150));
        let [local, shared] = h.video_memory_groups().unwrap();
        [local[1], super::now().total(Place::Card), shared[1]]
    };
    const COUNT: u64 = 128;
    for kind in ["default", "owned", "mapped", "placed"] {
        for kib in [64, 128, 192, 256, 320, 512] {
            let size = kib * 1024;
            let before = usage();
            let mut heap: Option<ID3D12Heap> = None;
            if kind == "placed" {
                let desc = D3D12_HEAP_DESC {
                    SizeInBytes: size * COUNT,
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                    ..Default::default()
                };
                // SAFETY: live descriptor and output pointer. Heap outlives all its buffers.
                unsafe { h.device.CreateHeap(&desc, &mut heap) }.unwrap();
                super::heap(Pool::Copies, heap.as_ref().unwrap());
            }
            let mut buffers = Vec::new();
            for i in 0..COUNT {
                let b = match kind {
                    "default" => h.uav_buffer(Pool::Copies, size),
                    "owned" => h.owned_title_buffer(size, None),
                    "mapped" => h.card_mapped_buffer_as(Pool::Copies, size, true).map(|(b, _)| b),
                    _ => h.owned_title_buffer(size, Some((heap.as_ref().unwrap(), i * size))),
                };
                if kind == "mapped" && i == 0 && b.is_none() {
                    println!("mapped buffers unavailable");
                    break;
                }
                buffers.push(b.unwrap());
            }
            if buffers.is_empty() {
                break;
            }
            let live = usage();
            drop(buffers);
            drop(heap);
            let after = usage();
            let per = |i: usize| (live[i] as i64 - before[i] as i64) as f64 / (1024 * COUNT) as f64;
            println!(
                "{kind} {kib} KiB: local={} named={} shared={} KiB/buffer, retained={} KiB",
                per(0),
                per(1),
                per(2),
                (after[0] as i64 - before[0] as i64) / 1024
            );
            assert_eq!(live[1] - before[1], size * COUNT);
            assert_eq!(after[1], before[1]);
        }
    }
}

// Exercise the real copy path across a slab boundary, including GPU writes
// and untouched bytes in each fresh range.
#[test]
#[ignore = "isolated D3D12 VRAM benchmark"]
fn copy_slabs() {
    let h = start();
    const N: usize = 512;
    const SIZE: u64 = 64 << 10;
    let before = super::now().total(Place::Card);
    let buffers: Vec<_> = (0..N).map(|_| h.copy_buffer(SIZE).unwrap()).collect();
    assert!(buffers.iter().all(|(_, placement)| placement.is_some()));
    assert_eq!(super::now().total(Place::Card) - before, SIZE * N as u64);
    sample(h, "512 pooled copies");
    let (src, ptr) = h.upload_buffer(Pool::Upload, 4 * N as u64).unwrap();
    let dst = h.read_back_buffer(Pool::ReadBack, 8 * N as u64).unwrap();
    let write = h.new_list().unwrap();
    for (i, (b, _)) in buffers.iter().enumerate() {
        // SAFETY: disjoint words in the mapped upload, all resources live through execute.
        unsafe {
            ptr.cast::<u32>().add(i).write(i as u32 + 1);
            write.list.CopyBufferRegion(b, 0, &src, 4 * i as u64, 4);
        }
    }
    write.close();
    h.execute(&[&write]);
    let read = h.new_list().unwrap();
    for (i, (b, _)) in buffers.iter().enumerate() {
        // SAFETY: each buffer has at least eight bytes, readback ranges are disjoint.
        unsafe { read.list.CopyBufferRegion(&dst, 8 * i as u64, b, 0, 8) };
    }
    read.close();
    h.execute(&[&read]);
    let mut data = std::ptr::null_mut();
    // SAFETY: execution completed. The mapped readback contains N consecutive word pairs.
    unsafe {
        dst.Map(0, None, Some(&mut data)).unwrap();
        for (i, pair) in std::slice::from_raw_parts(data.cast::<[u32; 2]>(), N).iter().enumerate() {
            assert_eq!(*pair, [i as u32 + 1, 0]);
        }
        dst.Unmap(0, None);
    }
    drop(buffers);
    sample(h, "copies dropped");
    assert!(h.copy_buffer(48).unwrap().1.is_some());
    assert!(h.copy_buffer(256 << 10).unwrap().1.is_none());
    assert!(h.copy_buffer((1 << 20) + SIZE).unwrap().1.is_none());
}
