//! D3D12 compute pass that unpacks (and optionally composites) the RT local
//! shadow atlas from `penumbra << 6 | round(sqrt(shadow) * 63)` into linear
//! 8-bit `round(((b & 63) / 63)^2 * 255)` for the Xbox Series X lighting
//! shaders.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8_TYPELESS, DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R32_TYPELESS,
    DXGI_FORMAT_R32_UINT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::core::s;

use crate::host::host;
use crate::object::This;

const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
const UNORDERED_ACCESS: u32 = 0x8;

/// Ring-buffered descriptor sets (7 descriptors per set: 4 SRVs + 3 UAVs).
const SETS: u32 = 32;
const STRIDE_DESCS: u32 = 7;
/// Maximum composite tiles (`262,144` * 8 bytes = 2 MiB; covers up to 4096x4096 atlas).
const MAX_WORK_SLOTS: u32 = 262_144;
const RESOLVE_GROUPS: u32 = 1024;

const UNPACK_HLSL: &str = r#"
cbuffer Push : register(b0) {
    uint width;
    uint height;
    uint _p2;
    uint _p3;
    uint _p4;
    uint _p5;
};
Texture2D<uint> src : register(t0);
RWTexture2D<uint> dst : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= width || gid.y >= height) return;
    uint s = src.Load(int3(gid.xy, 0)) & 63u;
    dst[gid.xy] = (s * s * 510u + 3969u) / 7938u;
}
"#;

const SCAN_HLSL: &str = r#"
cbuffer Push : register(b0) {
    uint tile_w;
    uint tile_h;
    uint max_slots;
    uint prim_slots;
    uint sec_slots;
    uint _p5;
};
Texture2D<uint> u_prim_map : register(t0);
RWTexture2D<uint> u_sec_map : register(u0);
RWByteAddressBuffer counters : register(u1);
RWStructuredBuffer<uint2> work : register(u2);

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= tile_w || gid.y >= tile_h) return;
    uint2 at = gid.xy;

    uint p = u_prim_map.Load(int3(at, 0));
    if (p >= 256u + prim_slots) {
        u_sec_map[at] = 0xffffffffu;
        return;
    }
    uint s = u_sec_map[at];
    if (s >= 256u + sec_slots) s = 255u;

    uint out_value;
    if (p == 0u || s == 0u) {
        out_value = 0u;
    } else if (p < 256u && s < 256u) {
        out_value = min(p, s);
    } else {
        uint wi = 0u;
        counters.InterlockedAdd(0u, 1u, wi);
        if (wi < max_slots) {
            out_value = 256u + wi;
            work[wi] = uint2(p, s);
        } else {
            out_value = min(min(p, s), 255u);
        }
    }
    u_sec_map[at] = out_value;
}
"#;

const RESOLVE_HLSL: &str = r#"
cbuffer Push : register(b0) {
    uint prim_pitch;
    uint sec_pitch;
    uint dst_pitch;
    uint dst_w;
    uint dst_h;
    uint max_slots;
};
Texture2D<uint> u_prim_atlas : register(t0);
Texture2D<uint> u_sec_atlas : register(t1);
StructuredBuffer<uint2> work : register(t2);
ByteAddressBuffer counters : register(t3);
RWTexture2D<uint> u_dst_atlas : register(u0);

uint2 slot_origin(uint slot, uint pitch) {
    uint row = slot / pitch;
    return uint2((slot - row * pitch) * 8u, row * 8u);
}

[numthreads(8, 8, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 grp : SV_GroupID) {
    uint n = min(counters.Load(0u), max_slots);
    uint2 lid = gtid.xy;
    for (uint wi = grp.x; wi < n; wi += 1024u) {
        uint2 item = work[wi];

        uint p_val;
        if (item.x >= 256u) {
            uint raw = u_prim_atlas.Load(int3(slot_origin(item.x - 256u, prim_pitch) + lid, 0)) & 63u;
            p_val = (raw * raw * 510u + 3969u) / 7938u;
        } else {
            p_val = item.x;
        }

        uint s_val;
        if (item.y >= 256u) {
            s_val = u_sec_atlas.Load(int3(slot_origin(item.y - 256u, sec_pitch) + lid, 0));
        } else {
            s_val = item.y;
        }

        uint2 dst = slot_origin(wi, dst_pitch) + lid;
        if (dst.x < dst_w && dst.y < dst_h) {
            u_dst_atlas[dst] = min(p_val, s_val);
        }
    }
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    unpack: ID3D12PipelineState,
    scan: ID3D12PipelineState,
    resolve: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    inc: u32,
    next_set: AtomicU32,
    counters: ID3D12Resource,
    work: ID3D12Resource,
    zero_upload: ID3D12Resource,
}

static PASS: OnceLock<Option<Pass>> = OnceLock::new();

fn compile_cs(name: windows::core::PCSTR, source: &str) -> windows::core::Result<ID3DBlob> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: source and name live through the call.
    let res = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            name,
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = res {
        if let Some(err) = errors {
            // SAFETY: blob owns its bytes.
            let msg = unsafe {
                std::slice::from_raw_parts(err.GetBufferPointer().cast::<u8>(), err.GetBufferSize())
            };
            tracing::warn!("rt_shadow_unpack: shader compile error: {}", String::from_utf8_lossy(msg));
        }
        return Err(e);
    }
    code.ok_or_else(windows::core::Error::empty)
}

fn make_pso(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    blob: &ID3DBlob,
) -> windows::core::Result<ID3D12PipelineState> {
    // SAFETY: blob and root live through CreateComputePipelineState.
    unsafe {
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })
    }
}

fn make_buffer(
    device: &ID3D12Device,
    heap_type: D3D12_HEAP_TYPE,
    size: u64,
    flags: D3D12_RESOURCE_FLAGS,
    initial: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let heap_props = D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: valid device and descriptors.
    unsafe {
        device.CreateCommittedResource(
            &heap_props,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            initial,
            None,
            &mut res,
        )?;
    }
    res.ok_or_else(windows::core::Error::empty)
}

fn init_pass() -> Option<&'static Pass> {
    PASS.get_or_init(|| match make_pass() {
        Ok(p) => Some(p),
        Err(e) => {
            tracing::warn!("rt_shadow_unpack: init failed: {e}");
            None
        }
    })
    .as_ref()
}

fn make_pass() -> windows::core::Result<Pass> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    let srv_range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 4,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let uav_range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        NumDescriptors: 3,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let params = [
        crate::host::root_param_constants(0, 6),
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &srv_range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &uav_range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let root = crate::host::root_signature_from_params(device, &params)?;
    let unpack = make_pso(device, &root, &compile_cs(s!("rt_shadow_unpack"), UNPACK_HLSL)?)?;
    let scan = make_pso(device, &root, &compile_cs(s!("rt_shadow_scan"), SCAN_HLSL)?)?;
    let resolve = make_pso(device, &root, &compile_cs(s!("rt_shadow_resolve"), RESOLVE_HLSL)?)?;

    // SAFETY: valid device.
    let heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: SETS * STRIDE_DESCS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?
    };
    // SAFETY: valid device.
    let inc = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };

    let counters = make_buffer(
        device,
        D3D12_HEAP_TYPE_DEFAULT,
        4,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;
    let work = make_buffer(
        device,
        D3D12_HEAP_TYPE_DEFAULT,
        u64::from(MAX_WORK_SLOTS) * 8,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;
    let zero_upload = make_buffer(
        device,
        D3D12_HEAP_TYPE_UPLOAD,
        4,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    )?;
    // SAFETY: 4-byte upload buffer mapped and zeroed.
    unsafe {
        let mut ptr = std::ptr::null_mut();
        zero_upload.Map(0, None, Some(&mut ptr))?;
        *(ptr as *mut u32) = 0;
        zero_upload.Unmap(0, None);
    }

    Ok(Pass {
        root,
        unpack,
        scan,
        resolve,
        heap,
        inc,
        next_set: AtomicU32::new(0),
        counters,
        work,
        zero_upload,
    })
}

fn uint_format(fmt: DXGI_FORMAT, fallback: DXGI_FORMAT) -> DXGI_FORMAT {
    match fmt {
        DXGI_FORMAT_R8_TYPELESS | DXGI_FORMAT_R8_UINT => DXGI_FORMAT_R8_UINT,
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_UINT => DXGI_FORMAT_R32_UINT,
        _ => fallback,
    }
}

fn cpu_at(heap: &ID3D12DescriptorHeap, inc: u32, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    // SAFETY: valid descriptor heap.
    let base = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base.ptr + (index as usize) * (inc as usize) }
}

fn gpu_at(heap: &ID3D12DescriptorHeap, inc: u32, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    // SAFETY: shader-visible descriptor heap.
    let base = unsafe { heap.GetGPUDescriptorHandleForHeapStart() };
    D3D12_GPU_DESCRIPTOR_HANDLE { ptr: base.ptr + u64::from(index) * u64::from(inc) }
}

fn create_tex2d_srv(
    device: &ID3D12Device,
    res: &ID3D12Resource,
    format: DXGI_FORMAT,
    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    // SAFETY: valid device, resource, and handle.
    unsafe { device.CreateShaderResourceView(res, Some(&desc), dst) };
}

fn create_tex2d_uav(
    device: &ID3D12Device,
    res: &ID3D12Resource,
    format: DXGI_FORMAT,
    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
        },
    };
    // SAFETY: valid device, resource, and handle.
    unsafe { device.CreateUnorderedAccessView(res, None, Some(&desc), dst) };
}

fn transition_barrier(
    res: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

fn uav_barrier(res: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(res) },
            }),
        },
    }
}

/// Records the unpack (or primary+secondary composite) pass into the title's open
/// command list. Returns `0` (nothing), `1` (unpacked), or `2` (composited).
pub fn record(
    list_ptr: usize,
    packed_ptr: usize,
    target_ptr: usize,
    secondary: Option<(usize, usize, usize)>,
) -> u8 {
    let Some(pass) = init_pass() else { return 0 };
    let Some(h) = host() else { return 0 };
    let device = &h.device;

    let list_this = list_ptr as This;
    let packed_this = packed_ptr as This;
    let target_this = target_ptr as This;
    if !crate::resource::is_resource(packed_this) || !crate::resource::is_resource(target_this) {
        return 0;
    }
    let Some(packed_copy) = crate::resource::host_copy(packed_this) else { return 0 };
    let Some(target_copy) = crate::resource::host_copy(target_this) else { return 0 };

    // SAFETY: valid D3D12 textures.
    let packed_desc = unsafe { packed_copy.texture.GetDesc() };
    let target_desc = unsafe { target_copy.texture.GetDesc() };
    let dst_w = target_desc.Width as u32;
    let dst_h = target_desc.Height;
    if dst_w == 0 || dst_h == 0 {
        return 0;
    }

    let sec_copies = secondary.and_then(|(pm, sm, sa)| {
        let pm_this = pm as This;
        let sm_this = sm as This;
        let sa_this = sa as This;
        if !crate::resource::is_resource(pm_this)
            || !crate::resource::is_resource(sm_this)
            || !crate::resource::is_resource(sa_this)
        {
            return None;
        }
        Some((
            (pm_this, crate::resource::host_copy(pm_this)?),
            (sm_this, crate::resource::host_copy(sm_this)?),
            (sa_this, crate::resource::host_copy(sa_this)?),
        ))
    });

    let mut result = 0u8;
    crate::list::with_state(list_this, |host_list, state| {
        let l = &host_list.list;

        if let Some(((pm_this, pm_copy), (sm_this, sm_copy), (sa_this, sa_copy))) = &sec_copies {
            // SAFETY: valid D3D12 textures.
            let pm_desc = unsafe { pm_copy.texture.GetDesc() };
            let sm_desc = unsafe { sm_copy.texture.GetDesc() };
            let sa_desc = unsafe { sa_copy.texture.GetDesc() };
            let tile_w = (pm_desc.Width as u32).min(sm_desc.Width as u32);
            let tile_h = pm_desc.Height.min(sm_desc.Height);
            let prim_pitch = (packed_desc.Width as u32) / 8;
            let prim_slots = prim_pitch * (packed_desc.Height / 8);
            let sec_pitch = (sa_desc.Width as u32) / 8;
            let sec_slots = sec_pitch * (sa_desc.Height / 8);
            let dst_pitch = dst_w / 8;
            let max_slots = (dst_pitch * (dst_h / 8)).min(MAX_WORK_SLOTS);
            if tile_w > 0 && tile_h > 0 && prim_pitch > 0 && sec_pitch > 0 && dst_pitch > 0 && max_slots > 0 {
                crate::list::uses(host_list, *pm_this, NON_PIXEL_SHADER_RESOURCE);
                crate::list::uses(host_list, *sm_this, UNORDERED_ACCESS);
                crate::list::uses(host_list, packed_this, NON_PIXEL_SHADER_RESOURCE);
                crate::list::uses(host_list, *sa_this, NON_PIXEL_SHADER_RESOURCE);
                crate::list::uses(host_list, target_this, UNORDERED_ACCESS);

                let set_scan = (pass.next_set.fetch_add(1, Ordering::Relaxed) % SETS) * STRIDE_DESCS;
                let set_res = (pass.next_set.fetch_add(1, Ordering::Relaxed) % SETS) * STRIDE_DESCS;

                // Scan descriptors: t0=pm, u0=sm, u1=counters(raw), u2=work(structured)
                create_tex2d_srv(
                    device,
                    &pm_copy.texture,
                    uint_format(pm_desc.Format, DXGI_FORMAT_R32_UINT),
                    cpu_at(&pass.heap, pass.inc, set_scan),
                );
                create_tex2d_uav(
                    device,
                    &sm_copy.texture,
                    uint_format(sm_desc.Format, DXGI_FORMAT_R32_UINT),
                    cpu_at(&pass.heap, pass.inc, set_scan + 4),
                );
                let raw_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 0,
                            NumElements: 1,
                            StructureByteStride: 0,
                            CounterOffsetInBytes: 0,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        },
                    },
                };
                let work_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_UNKNOWN,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 0,
                            NumElements: MAX_WORK_SLOTS,
                            StructureByteStride: 8,
                            CounterOffsetInBytes: 0,
                            Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                        },
                    },
                };
                // SAFETY: valid device, buffers, and handles.
                unsafe {
                    device.CreateUnorderedAccessView(
                        &pass.counters,
                        None,
                        Some(&raw_uav),
                        cpu_at(&pass.heap, pass.inc, set_scan + 5),
                    );
                    device.CreateUnorderedAccessView(
                        &pass.work,
                        None,
                        Some(&work_uav),
                        cpu_at(&pass.heap, pass.inc, set_scan + 6),
                    );
                }

                // Resolve descriptors: t0=packed, t1=sec_atlas, t2=work, t3=counters, u0=target
                create_tex2d_srv(
                    device,
                    &packed_copy.texture,
                    uint_format(packed_desc.Format, DXGI_FORMAT_R8_UINT),
                    cpu_at(&pass.heap, pass.inc, set_res),
                );
                create_tex2d_srv(
                    device,
                    &sa_copy.texture,
                    uint_format(sa_desc.Format, DXGI_FORMAT_R8_UINT),
                    cpu_at(&pass.heap, pass.inc, set_res + 1),
                );
                let work_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_UNKNOWN,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: 0,
                            NumElements: MAX_WORK_SLOTS,
                            StructureByteStride: 8,
                            Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                        },
                    },
                };
                let raw_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: 0,
                            NumElements: 1,
                            StructureByteStride: 0,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        },
                    },
                };
                // SAFETY: valid device, buffers, and handles.
                unsafe {
                    device.CreateShaderResourceView(
                        &pass.work,
                        Some(&work_srv),
                        cpu_at(&pass.heap, pass.inc, set_res + 2),
                    );
                    device.CreateShaderResourceView(
                        &pass.counters,
                        Some(&raw_srv),
                        cpu_at(&pass.heap, pass.inc, set_res + 3),
                    );
                }
                create_tex2d_uav(
                    device,
                    &target_copy.texture,
                    uint_format(target_desc.Format, DXGI_FORMAT_R8_UINT),
                    cpu_at(&pass.heap, pass.inc, set_res + 4),
                );

                // SAFETY: recording into open command list with valid resources/barriers.
                unsafe {
                    // Zero counters buffer.
                    let b_copy = [transition_barrier(
                        &pass.counters,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )];
                    l.ResourceBarrier(&b_copy);
                    l.CopyBufferRegion(&pass.counters, 0, &pass.zero_upload, 0, 4);
                    let b_uav = [transition_barrier(
                        &pass.counters,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )];
                    l.ResourceBarrier(&b_uav);

                    l.SetDescriptorHeaps(&[Some(pass.heap.clone())]);
                    l.SetComputeRootSignature(&pass.root);

                    // Pass 1: scan
                    let scan_pc = [tile_w, tile_h, max_slots, prim_slots, sec_slots, 0u32];
                    l.SetPipelineState(&pass.scan);
                    l.SetComputeRoot32BitConstants(0, 6, scan_pc.as_ptr().cast(), 0);
                    l.SetComputeRootDescriptorTable(1, gpu_at(&pass.heap, pass.inc, set_scan));
                    l.SetComputeRootDescriptorTable(2, gpu_at(&pass.heap, pass.inc, set_scan + 4));
                    l.Dispatch(tile_w.div_ceil(16), tile_h.div_ceil(16), 1);

                    // Barrier between scan and resolve.
                    let b_mid = [
                        transition_barrier(
                            &pass.counters,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        ),
                        transition_barrier(
                            &pass.work,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        ),
                        uav_barrier(&sm_copy.texture),
                    ];
                    l.ResourceBarrier(&b_mid);

                    // Pass 2: resolve
                    let res_pc = [prim_pitch, sec_pitch, dst_pitch, dst_w, dst_h, max_slots];
                    l.SetPipelineState(&pass.resolve);
                    l.SetComputeRoot32BitConstants(0, 6, res_pc.as_ptr().cast(), 0);
                    l.SetComputeRootDescriptorTable(1, gpu_at(&pass.heap, pass.inc, set_res));
                    l.SetComputeRootDescriptorTable(2, gpu_at(&pass.heap, pass.inc, set_res + 4));
                    l.Dispatch(RESOLVE_GROUPS, 1, 1);

                    // Restore scratch buffers to UAV + barrier on dst atlas.
                    let b_end = [
                        transition_barrier(
                            &pass.counters,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        ),
                        transition_barrier(
                            &pass.work,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        ),
                        uav_barrier(&target_copy.texture),
                    ];
                    l.ResourceBarrier(&b_end);
                }

                crate::resource::note_host_written(*sm_this);
                crate::resource::note_host_written(target_this);
                state.invalidate_host_compute();
                result = 2;
                return;
            }
        }

        // Primary-only unpack path.
        let w = (packed_desc.Width as u32).min(dst_w);
        let h = packed_desc.Height.min(dst_h);
        if w == 0 || h == 0 {
            return;
        }
        crate::list::uses(host_list, packed_this, NON_PIXEL_SHADER_RESOURCE);
        crate::list::uses(host_list, target_this, UNORDERED_ACCESS);

        let set = (pass.next_set.fetch_add(1, Ordering::Relaxed) % SETS) * STRIDE_DESCS;
        create_tex2d_srv(
            device,
            &packed_copy.texture,
            uint_format(packed_desc.Format, DXGI_FORMAT_R8_UINT),
            cpu_at(&pass.heap, pass.inc, set),
        );
        create_tex2d_uav(
            device,
            &target_copy.texture,
            uint_format(target_desc.Format, DXGI_FORMAT_R8_UINT),
            cpu_at(&pass.heap, pass.inc, set + 4),
        );

        let pc = [w, h, 0u32, 0u32, 0u32, 0u32];
        // SAFETY: recording into open command list.
        unsafe {
            l.SetDescriptorHeaps(&[Some(pass.heap.clone())]);
            l.SetComputeRootSignature(&pass.root);
            l.SetPipelineState(&pass.unpack);
            l.SetComputeRoot32BitConstants(0, 6, pc.as_ptr().cast(), 0);
            l.SetComputeRootDescriptorTable(1, gpu_at(&pass.heap, pass.inc, set));
            l.SetComputeRootDescriptorTable(2, gpu_at(&pass.heap, pass.inc, set + 4));
            l.Dispatch(w.div_ceil(16), h.div_ceil(16), 1);
            let b_end = [uav_barrier(&target_copy.texture)];
            l.ResourceBarrier(&b_end);
        }

        crate::resource::note_host_written(target_this);
        state.invalidate_host_compute();
        result = 1;
    });

    result
}
