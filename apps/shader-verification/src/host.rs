//! The scene as host structures, for the host shader's ray queries: a bottom level a
//! mesh, a geometry each with its triangles as they are and opaque as it is, and a top
//! level of the scene's instances; and beside them what a replacement that declares
//! `positions` reads (`shaders/replace/README.md`, "The hit triangle's positions"): the
//! pool of the bottom levels' copies of their triangles, the top level's instance array
//! and the counters.

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_UNKNOWN,
};
use windows::core::Interface;

use shader_diff::diff::host::{execute, upload};
use shaders::emit::host::{buffer, transition};
use shaders::emit::sites::{SLOT_RT_COUNTS, is_rtas_slot};
use shaders::emit::{SLOT_FAULTS, SLOT_MEMORY};

use crate::scene::Scene;

/// The host structures of a scene on one device, and the buffers a replacement reads
/// beside them, each in the state a dispatch takes it in.
pub struct Structures {
    /// The top level, which every structure view of a program is bound.
    pub top: ID3D12Resource,
    /// `u254`: each bottom level's copy of its triangles.
    pub pool: ID3D12Resource,
    /// `u<248 + k>`: by InstanceIndex, the pool offset of the instance's bottom level's copy.
    pub instances: ID3D12Resource,
    /// `u252`, which a replacement adds to from byte 34000.
    pub counters: ID3D12Resource,
    /// What the top level reads.
    _held: Vec<ID3D12Resource>,
}

/// `u254`, the pool (`shaders/replace/README.md`; `d3d12x`'s `rt::SLOT_POOL`).
const SLOT_POOL: u8 = 254;

impl Structures {
    /// Writes at `at` the descriptor of the root view of `slot` and `kind` (0 CBV, 1 SRV,
    /// 2 UAV) that is one of these, or of title memory, which a replacement keeps in its
    /// interface and reads nothing of (none: reads give 0); whether it did.
    pub fn bind(
        &self,
        device: &ID3D12Device,
        slot: u8,
        kind: u8,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> bool {
        let raw = |r: Option<&ID3D12Resource>| D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    // SAFETY: a live buffer's description.
                    NumElements: r.map_or(1, |r| (unsafe { r.GetDesc() }.Width / 4) as u32),
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        let mut view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        let uav = match (kind, slot) {
            (2, SLOT_POOL) => Some(&self.pool),
            (2, SLOT_RT_COUNTS) => Some(&self.counters),
            (2, s) if is_rtas_slot(s) => Some(&self.instances),
            (2, SLOT_FAULTS) => None,
            (1, s) if is_rtas_slot(s) => {
                view.Format = DXGI_FORMAT_UNKNOWN;
                view.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
                // SAFETY: the address of a live structure.
                let location = unsafe { self.top.GetGPUVirtualAddress() };
                view.Anonymous.RaytracingAccelerationStructure =
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: location };
                // SAFETY: a valid description; the descriptor goes where the caller says.
                unsafe { device.CreateShaderResourceView(None, Some(&view), at) };
                return true;
            }
            (1, SLOT_MEMORY) => {
                // SAFETY: as above.
                unsafe { device.CreateShaderResourceView(None, Some(&view), at) };
                return true;
            }
            _ => return false,
        };
        // SAFETY: as above.
        unsafe { device.CreateUnorderedAccessView(uav, None, Some(&raw(uav)), at) };
        true
    }
}

fn err(e: windows::core::Error) -> String {
    e.message().to_string()
}

fn bytes_of<T>(values: &[T]) -> &[u8] {
    // SAFETY: plain data, read as the bytes it is.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

/// The structure `inputs` describe, built on `list` with scratch `held` keeps.
fn structure(
    device: &ID3D12Device5,
    list: &ID3D12GraphicsCommandList4,
    inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    held: &mut Vec<ID3D12Resource>,
) -> Result<ID3D12Resource, String> {
    let mut sizes = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: the inputs point at live descriptions; every resource outlives the list's run.
    unsafe {
        device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut sizes);
        let base: ID3D12Device = device.cast().map_err(err)?;
        let at = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
        let made = buffer(
            &base,
            sizes.ResultDataMaxSizeInBytes,
            D3D12_HEAP_TYPE_DEFAULT,
            at,
        );
        let scratch = sizes.ScratchDataSizeInBytes.max(256);
        let scratch = buffer(
            &base,
            scratch,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: made.GetGPUVirtualAddress(),
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
        };
        list.BuildRaytracingAccelerationStructure(&desc, None);
        // (the top level reads the bottom levels built before it)
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::transmute_copy(&made),
                }),
            },
            ..Default::default()
        };
        list.ResourceBarrier(&[barrier]);
        held.push(scratch);
        Ok(made)
    }
}

/// [`Structures`] of `scene` on `device`, or why the device has none.
pub fn build(device: &ID3D12Device, scene: &Scene) -> Result<Structures, String> {
    let device5: ID3D12Device5 = device.cast().map_err(err)?;
    // The triangles, a mesh after another, and the pool: each mesh's copy, as the bottom
    // level's triangles in its space.
    let (mut vertices, mut pool, mut copies) = (Vec::<f32>::new(), Vec::<u32>::new(), Vec::new());
    for mesh in &scene.meshes {
        copies.push(4 * pool.len() as u32);
        pool.push(mesh.len() as u32);
        let mut first = 0;
        for g in mesh {
            pool.push(first);
            first += g.triangles.len() as u32;
        }
        pool.push(first);
        for t in mesh.iter().flat_map(|g| &g.triangles) {
            let floats = t.iter().flatten().copied();
            vertices.extend(floats.clone());
            pool.extend(floats.map(f32::to_bits));
        }
    }
    let instances: Vec<u32> = scene.instances.iter().map(|i| copies[i.mesh]).collect();
    let vertices = upload(device, bytes_of(&vertices))?;
    let mut held = vec![vertices.clone()];
    // SAFETY: D3D12 calls on live objects with valid descriptions; every resource outlives
    // the list's run, waited for below.
    unsafe {
        let direct = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: direct,
                ..Default::default()
            })
            .map_err(err)?;
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(direct).map_err(err)?;
        let list: ID3D12GraphicsCommandList4 = device
            .CreateCommandList(0, direct, &alloc, None)
            .map_err(err)?;
        // The pool and the instance array, read as root views of unordered access.
        let mut read = |words: &[u32]| -> Result<ID3D12Resource, String> {
            let from = upload(device, bytes_of(words))?;
            let to = buffer(
                device,
                from.GetDesc().Width,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            list.CopyResource(&to, &from);
            let state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            list.ResourceBarrier(&[transition(&to, D3D12_RESOURCE_STATE_COPY_DEST, state)]);
            held.push(from);
            Ok(to)
        };
        let (pool, instance_array) = (read(&pool)?, read(&instances)?);
        let counters = read(&[0; 34000 / 4 + 16])?;
        let mut bottoms = Vec::new();
        let mut at = vertices.GetGPUVirtualAddress();
        for mesh in &scene.meshes {
            let geometries: Vec<_> = mesh
                .iter()
                .map(|g| {
                    let triangles = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        IndexFormat: DXGI_FORMAT_UNKNOWN,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        VertexCount: 3 * g.triangles.len() as u32,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: at,
                            StrideInBytes: 12,
                        },
                        ..Default::default()
                    };
                    at += 36 * g.triangles.len() as u64;
                    D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                        Flags: if g.opaque {
                            D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE
                        } else {
                            D3D12_RAYTRACING_GEOMETRY_FLAG_NONE
                        },
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            Triangles: triangles,
                        },
                    }
                })
                .collect();
            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                NumDescs: geometries.len() as u32,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: geometries.as_ptr(),
                },
                ..Default::default()
            };
            bottoms.push(structure(&device5, &list, inputs, &mut held)?);
        }
        let descs: Vec<_> = scene
            .instances
            .iter()
            .map(|i| D3D12_RAYTRACING_INSTANCE_DESC {
                Transform: std::array::from_fn(|k| i.transform[k / 4][k % 4]),
                _bitfield1: i.id | u32::from(i.mask) << 24,
                _bitfield2: i.contribution | u32::from(i.flags) << 24,
                AccelerationStructure: bottoms[i.mesh].GetGPUVirtualAddress(),
            })
            .collect();
        let descs = upload(device, bytes_of(&descs))?;
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            NumDescs: scene.instances.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: descs.GetGPUVirtualAddress(),
            },
            ..Default::default()
        };
        let top = structure(&device5, &list, inputs, &mut held)?;
        held.extend(bottoms);
        held.push(descs);
        execute(device, &queue, &list.cast().map_err(err)?)?;
        Ok(Structures {
            top,
            pool,
            instances: instance_array,
            counters,
            _held: held,
        })
    }
}
