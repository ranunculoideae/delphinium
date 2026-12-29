//! Host D3D12 checks for emitted shaders: pipeline creation.

use std::ffi::CString;

use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::{Interface, PCSTR};

use super::HostShader;
use super::container::SigElement;
use crate::dxbc::{Container, FourCC};

pub struct Host {
    pub device: ID3D12Device,
}

/// Serialises GPU/WARP shader tests across modules (concurrent WARP devices
/// can crash the test process).
#[cfg(any(test, feature = "testing"))]
pub static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// What the stage declares that a pipeline must match.
fn sig(dxil: &[u8], fourcc: FourCC) -> Result<Vec<SigElement>, String> {
    let c = Container::parse(dxil).map_err(|e| e.to_string())?;
    match c.part(fourcc) {
        Some(p) => {
            let mut elements = super::signature(p.data).map_err(|e| e.to_string())?;
            if fourcc == FourCC::OSG1 {
                // signature() validates the table but leaves usage for
                // the emitter. Read the emitted never-written mask here.
                let base = crate::dxbc::u32_at(p.data, 4).map_err(|e| e.to_string())? as usize;
                for (i, e) in elements.iter_mut().enumerate() {
                    e.usage = (!p.data[base + i * 32 + 25] & e.mask()) >> e.col;
                }
            }
            Ok(elements)
        }
        None => Ok(Vec::new()),
    }
}

fn format(e: &SigElement) -> DXGI_FORMAT {
    let i = usize::from(e.cols.clamp(1, 4)) - 1;
    match e.comp {
        9 => [
            DXGI_FORMAT_R32_FLOAT,
            DXGI_FORMAT_R32G32_FLOAT,
            DXGI_FORMAT_R32G32B32_FLOAT,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        ][i],
        4 => [
            DXGI_FORMAT_R32_SINT,
            DXGI_FORMAT_R32G32_SINT,
            DXGI_FORMAT_R32G32B32_SINT,
            DXGI_FORMAT_R32G32B32A32_SINT,
        ][i],
        _ => [
            DXGI_FORMAT_R32_UINT,
            DXGI_FORMAT_R32G32_UINT,
            DXGI_FORMAT_R32G32B32_UINT,
            DXGI_FORMAT_R32G32B32A32_UINT,
        ][i],
    }
}

fn target_format(e: &SigElement) -> DXGI_FORMAT {
    match e.comp {
        9 => DXGI_FORMAT_R32G32B32A32_FLOAT,
        4 => DXGI_FORMAT_R32G32B32A32_SINT,
        _ => DXGI_FORMAT_R32G32B32A32_UINT,
    }
}

fn err(e: windows::core::Error) -> String {
    e.message().to_string()
}

impl Host {
    /// Use the default hardware adapter for native pipeline validation.
    pub fn new() -> Result<Self, String> {
        // SAFETY: plain D3D12/DXGI calls with valid out pointers.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
            // A machine without a graphics card gives the software
            // adapter as its default device: that is no hardware
            // device, and is refused as where there is none.
            if let Some(made) = &device {
                let factory: IDXGIFactory4 =
                    CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
                if let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                    && let Ok(desc) = adapter.GetDesc1()
                    && (desc.Flags & 2 != 0 || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
                {
                    return Err("the default device is the software adapter".to_owned());
                }
            }
            let device = device.ok_or("no device")?;
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_SHADER_MODEL,
                    (&raw mut sm).cast(),
                    size_of_val(&sm) as u32,
                )
                .map_err(err)?;
            if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                return Err(format!(
                    "the device supports SM {:#x} only",
                    sm.HighestShaderModel.0
                ));
            }
            Ok(Host { device })
        }
    }

    /// Use the same translation settings as the runtime for this adapter.
    pub fn is_nvidia_wine(&self) -> bool {
        if !super::lower::under_wine() {
            return false;
        }
        // SAFETY: DXGI returns the description of the adapter that owns this live device.
        unsafe {
            CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter1>(self.device.GetAdapterLuid()))
                .and_then(|adapter| adapter.GetDesc1())
                .is_ok_and(|desc| desc.VendorId == 0x10de)
        }
    }

    /// Whether a 2D `SampleGrad` exchanges dv/dx and du/dy: measured, on a
    /// 16 by 32 image whose texels hold their level. A step of 1/16 in v
    /// across x is two texels (level 1); taken as a step in u, one (level 0).
    /// A device that cannot be asked is taken not to.
    pub fn transposes_gradients(&self) -> bool {
        self.sampled_level([0.0, 0.0625], [0.0; 2]).is_ok_and(|level| level == 0.0)
    }

    /// The level `SampleGrad` takes with these gradients, read by the shader
    /// from a buffer so that no compiler folds them.
    fn sampled_level(&self, dx: [f32; 2], dy: [f32; 2]) -> Result<f32, String> {
        const LEVELS: u32 = 2;
        const LEVEL_BYTES: u32 = 32 * 256; // 32 rows at the copy pitch.
        const INPUT: u32 = LEVELS * LEVEL_BYTES;
        let d = &self.device;
        // SAFETY: valid descriptions and out pointers, resources that live to
        // the fence's signal, and maps within their buffers.
        unsafe {
            let upload = buffer(d, u64::from(INPUT) + 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let output = buffer(d, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let read = buffer(d, 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let mut at = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut at)).map_err(err)?;
            let floats = std::slice::from_raw_parts_mut(at.cast::<f32>(), INPUT as usize / 4 + 4);
            for (i, x) in floats.iter_mut().enumerate() {
                *x = (i / (LEVEL_BYTES as usize / 4)) as f32;
            }
            floats[INPUT as usize / 4..].copy_from_slice(&[dx[0], dx[1], dy[0], dy[1]]);
            upload.Unmap(0, None);

            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 16,
                Height: 32,
                DepthOrArraySize: 1,
                MipLevels: LEVELS as u16,
                Format: DXGI_FORMAT_R32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut texture: Option<ID3D12Resource> = None;
            d.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut texture).map_err(err)?;
            let texture = texture.ok_or("no texture")?;

            let heap = |kind, count| {
                d.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: count,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(err)
            };
            let views = heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 3)?;
            let samplers = heap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 1)?;
            let step = d.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let slot = |i| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: views.GetCPUDescriptorHandleForHeapStart().ptr + i * step };
            d.CreateShaderResourceView(&texture, None, slot(0));
            d.CreateShaderResourceView(&upload, Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV { FirstElement: u64::from(INPUT / 4), NumElements: 4, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
                },
            }), slot(1));
            d.CreateUnorderedAccessView(&output, None, Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV { NumElements: 4, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                },
            }), slot(2));
            let address = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            d.CreateSampler(&D3D12_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_POINT_MIP_LINEAR,
                AddressU: address,
                AddressV: address,
                AddressW: address,
                MaxLOD: f32::MAX,
                ..Default::default()
            }, samplers.GetCPUDescriptorHandleForHeapStart());

            let (root, pipeline) = self.compute_pipeline(&sampled_level_cs())?;
            let kind = D3D12_COMMAND_LIST_TYPE_COMPUTE;
            let queue: ID3D12CommandQueue = d.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() }).map_err(err)?;
            let allocator: ID3D12CommandAllocator = d.CreateCommandAllocator(kind).map_err(err)?;
            let list: ID3D12GraphicsCommandList = d.CreateCommandList(0, kind, &allocator, &pipeline).map_err(err)?;
            for level in 0..LEVELS {
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    // SAFETY: a borrowed pointer the location never releases.
                    pResource: std::mem::transmute_copy(&texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: level },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    // SAFETY: as above.
                    pResource: std::mem::transmute_copy(&upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: u64::from(level * LEVEL_BYTES),
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32_FLOAT, Width: 16 >> level, Height: 32 >> level, Depth: 1, RowPitch: 256 },
                        },
                    },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            }
            list.ResourceBarrier(&[transition(&texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
            list.SetDescriptorHeaps(&[Some(views.clone()), Some(samplers.clone())]);
            list.SetComputeRootSignature(&root);
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[transition(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&read, 0, &output, 0, 4);
            list.Close().map_err(err)?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(err)?)]);
            let fence: ID3D12Fence = d.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(err)?;
            queue.Signal(&fence, 1).map_err(err)?;
            // Without an event the call returns when the fence is signalled.
            fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).map_err(err)?;
            let mut at = std::ptr::null_mut();
            read.Map(0, None, Some(&mut at)).map_err(err)?;
            let level = *at.cast::<f32>();
            read.Unmap(0, None);
            Ok(level)
        }
    }

    /// Whether stream output captures SV_ClipDistance and SV_CullDistance: not on
    /// vkd3d-proton (a device that answers its `ID3D12DeviceExt`), whose dxil-spirv gives
    /// the clip and cull builtins no transform feedback offset
    /// (`emit_stage_output_variables`), so those dwords stay as they were.
    pub fn streams_distances(&self) -> bool {
        const ID3D12_DEVICE_EXT: windows::core::GUID = windows::core::GUID::from_u128(0x11ea7a1a_0f6a_49bf_b612_3e30f8e201dd);
        let mut ext = std::ptr::null_mut();
        // SAFETY: a plain query; what it hands out is released at once.
        unsafe {
            if self.device.query(&ID3D12_DEVICE_EXT, &mut ext).is_err() {
                return true;
            }
            drop(windows::core::IUnknown::from_raw(ext));
        }
        false
    }

    /// The fewest and most lanes of the device's waves
    /// (`WaveLaneCountMin`, `WaveLaneCountMax`).
    pub fn wave_lanes(&self) -> Option<(u32, u32)> {
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        // SAFETY: a plain query into a structure of the size given.
        unsafe { self.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32) }
            .ok()
            .map(|()| (o1.WaveLaneCountMin, o1.WaveLaneCountMax))
    }

    /// Why the device was removed (hung, faulted, reset), if it was.
    pub fn removed(&self) -> Option<String> {
        // SAFETY: a plain call on a live device.
        unsafe { self.device.GetDeviceRemovedReason() }.err().map(err)
    }

    /// Turns the driver's own shader caches off (`on` false) or on again,
    /// so that pipeline creation is timed as a first compile
    /// (`ID3D12Device9::ShaderCacheControl`): whether it could. Windows
    /// allows it only in Developer Mode.
    pub fn driver_cache(&self, on: bool) -> bool {
        let kinds = D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CACHE_FOR_DRIVER
            | D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_DRIVER_MANAGED;
        let control = if on {
            D3D12_SHADER_CACHE_CONTROL_FLAG_ENABLE
        } else {
            D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE
        };
        // SAFETY: a plain call on a live device.
        self.device
            .cast::<ID3D12Device9>()
            .is_ok_and(|d| unsafe { d.ShaderCacheControl(kinds, control) }.is_ok())
    }

    /// The root signature translated shaders expect: user data per stage
    /// at `b0`, immediate samplers per stage at `s<n>`, heaps directly
    /// indexed.
    pub fn root_signature(
        &self,
        vs: &HostShader,
        ps: &HostShader,
    ) -> Result<ID3D12RootSignature, String> {
        self.root_signature_for(&[
            (vs, D3D12_SHADER_VISIBILITY_VERTEX),
            (ps, D3D12_SHADER_VISIBILITY_PIXEL),
        ])
    }

    /// The root signature for these stages: user data of stage k is root
    /// parameter k, root views follow.
    pub fn root_signature_for(
        &self,
        stages: &[(&HostShader, D3D12_SHADER_VISIBILITY)],
    ) -> Result<ID3D12RootSignature, String> {
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = stages
            .iter()
            .map(|&(s, vis)| D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: super::USER_DATA_SPACE,
                        Num32BitValues: s.user_data_dwords().max(1),
                    },
                },
                ShaderVisibility: vis,
            })
            .collect();
        // By slot, then kind: 0 CBV, 1 SRV, 2 UAV.
        let mut views: Vec<(u8, u8)> = stages
            .iter()
            .flat_map(|(s, _)| {
                let cbvs = s.root_cbvs.iter().map(|&r| (r, 0));
                let srvs = s.root_srvs.iter().map(|&r| (r, 1));
                cbvs.chain(srvs).chain(s.root_uavs.iter().map(|&r| (r, 2)))
            })
            .collect();
        views.sort_unstable();
        views.dedup();
        for (slot, kind) in views {
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: match kind {
                    1 => D3D12_ROOT_PARAMETER_TYPE_SRV,
                    2 => D3D12_ROOT_PARAMETER_TYPE_UAV,
                    _ => D3D12_ROOT_PARAMETER_TYPE_CBV,
                },
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: u32::from(slot),
                        RegisterSpace: super::ROOT_CBV_SPACE,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
        }
        let mut samplers = Vec::new();
        for &(s, vis) in stages {
            for (n, d) in s.static_samplers.iter().enumerate() {
                let [u, v, w] = d.address.map(|a| D3D12_TEXTURE_ADDRESS_MODE(a as i32));
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(d.filter as i32),
                    AddressU: u,
                    AddressV: v,
                    AddressW: w,
                    MipLODBias: d.mip_lod_bias,
                    MaxAnisotropy: d.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(d.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(d.border as i32),
                    MinLOD: d.min_lod,
                    MaxLOD: d.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: super::SAMPLER_SPACE,
                    ShaderVisibility: vis,
                });
            }
        }
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: params.len() as u32,
                    pParameters: params.as_ptr(),
                    NumStaticSamplers: samplers.len() as u32,
                    pStaticSamplers: samplers.as_ptr(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
                        | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                },
            },
        };
        // SAFETY: the description points at live arrays.
        unsafe {
            let mut blob = None;
            let mut error = None;
            D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error))
                .map_err(err)?;
            let blob: ID3DBlob = blob.ok_or("no root signature blob")?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes).map_err(err)?;
            Ok(root)
        }
    }

    /// A compute pipeline; user data is root parameter 0.
    pub fn compute_pipeline(
        &self,
        cs: &HostShader,
    ) -> Result<(ID3D12RootSignature, ID3D12PipelineState), String> {
        let root = self.root_signature_for(&[(cs, D3D12_SHADER_VISIBILITY_ALL)])?;
        let pso = self.compute_pipeline_with(&root, &cs.dxil)?;
        Ok((root, pso))
    }

    pub fn compute_pipeline_with(
        &self,
        root: &ID3D12RootSignature,
        cs: &[u8],
    ) -> Result<ID3D12PipelineState, String> {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the descriptor never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(root) },
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: cs.as_ptr().cast(),
                BytecodeLength: cs.len(),
            },
            ..Default::default()
        };
        // SAFETY: the description points at live data.
        unsafe { self.device.CreateComputePipelineState(&desc) }.map_err(|e| self.explained(e))
    }

    /// The error with the debug layer's messages since the last call, if
    /// a process has enabled the D3D12 debug layer.
    fn explained(&self, e: windows::core::Error) -> String {
        let mut text = err(e);
        let Ok(queue) = self.device.cast::<ID3D12InfoQueue>() else {
            return text;
        };
        // SAFETY: each message is read into a buffer of the size the queue
        // asks for, aligned for the message header.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut len = 0usize;
                let _ = queue.GetMessage(i, None, &mut len);
                let mut buffer = vec![0u64; len.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut len).is_ok() {
                    let m = &*message;
                    let bytes = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength.saturating_sub(1));
                    text.push_str(" | ");
                    text.push_str(&String::from_utf8_lossy(bytes));
                }
            }
            queue.ClearStoredMessages();
        }
        text
    }

    /// A graphics pipeline from a vertex and a pixel shader, with float or
    /// integer 32-bit targets as the pixel shader writes them.
    pub fn pipeline(
        &self,
        vs: &HostShader,
        ps: &HostShader,
    ) -> Result<(ID3D12RootSignature, ID3D12PipelineState), String> {
        let root = self.root_signature(vs, ps)?;
        let pso = self.pipeline_with(&root, &vs.dxil, None, Some(&ps.dxil))?;
        Ok((root, pso))
    }

    /// [`Self::pipeline`] with a geometry shader (its user data root
    /// parameter 1, the pixel stage's 2).
    pub fn geometry_pipeline(
        &self,
        vs: &HostShader,
        gs: &HostShader,
        ps: &HostShader,
    ) -> Result<(ID3D12RootSignature, ID3D12PipelineState), String> {
        let root = self.root_signature_for(&[
            (vs, D3D12_SHADER_VISIBILITY_VERTEX),
            (gs, D3D12_SHADER_VISIBILITY_GEOMETRY),
            (ps, D3D12_SHADER_VISIBILITY_PIXEL),
        ])?;
        let pso = self.pipeline_with(&root, &vs.dxil, Some(&gs.dxil), Some(&ps.dxil))?;
        Ok((root, pso))
    }

    /// A graphics pipeline with the given root signature; vertex inputs
    /// packed in register order. Without a pixel shader nothing is
    /// rasterized: the last stage's outputs go to stream output, in
    /// signature order, four bytes a channel.
    pub fn pipeline_with(
        &self,
        root: &ID3D12RootSignature,
        vs: &[u8],
        gs: Option<&[u8]>,
        ps: Option<&[u8]>,
    ) -> Result<ID3D12PipelineState, String> {
        self.pipeline_streaming(root, vs, gs, ps, None)
    }

    /// [`Self::pipeline_with`], the stream output only the `elements` given
    /// (of the last stage's output signature), in that order.
    pub fn pipeline_streaming(
        &self,
        root: &ID3D12RootSignature,
        vs: &[u8],
        gs: Option<&[u8]>,
        ps: Option<&[u8]>,
        elements: Option<&[usize]>,
    ) -> Result<ID3D12PipelineState, String> {
        let inputs = sig(vs, FourCC::ISG1)?;
        let names: Vec<CString> = inputs
            .iter()
            .map(|e| CString::new(e.name.clone()).unwrap())
            .collect();
        let layout: Vec<D3D12_INPUT_ELEMENT_DESC> = inputs
            .iter()
            .zip(&names)
            .filter(|(e, _)| e.kind == 0)
            .map(|(e, n)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(n.as_ptr().cast()),
                SemanticIndex: e.index,
                Format: format(e),
                InputSlot: 0,
                AlignedByteOffset: D3D12_APPEND_ALIGNED_ELEMENT,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            })
            .collect();
        let outputs = ps.map_or(Ok(Vec::new()), |ps| sig(ps, FourCC::OSG1))?;
        let streamed = if ps.is_none() { sig(gs.unwrap_or(vs), FourCC::OSG1)? } else { Vec::new() };
        let streamed_names: Vec<CString> = streamed.iter().map(|e| CString::new(e.name.clone()).unwrap()).collect();
        let all: Vec<usize> = (0..streamed.len()).collect();
        // An entry an element, every column of it: vkd3d-proton streams an element whole at
        // its first entry's offset (`dxil_output_remap`), so another form misplaces dwords there.
        let entries: Vec<D3D12_SO_DECLARATION_ENTRY> = elements
            .unwrap_or(&all)
            .iter()
            .map(|&k| D3D12_SO_DECLARATION_ENTRY {
                Stream: 0,
                SemanticName: PCSTR(streamed_names[k].as_ptr().cast()),
                SemanticIndex: streamed[k].index,
                StartComponent: 0,
                ComponentCount: streamed[k].cols,
                OutputSlot: 0,
            })
            .collect();
        let stride = [4 * entries.iter().map(|e| u32::from(e.ComponentCount)).sum::<u32>()];
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the descriptor never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(root) },
            VS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: vs.as_ptr().cast(),
                BytecodeLength: vs.len(),
            },
            GS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: gs.map_or(std::ptr::null(), |g| g.as_ptr().cast()),
                BytecodeLength: gs.map_or(0, <[u8]>::len),
            },
            PS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: ps.map_or(std::ptr::null(), |p| p.as_ptr().cast()),
                BytecodeLength: ps.map_or(0, <[u8]>::len),
            },
            StreamOutput: D3D12_STREAM_OUTPUT_DESC {
                pSODeclaration: entries.as_ptr(),
                NumEntries: entries.len() as u32,
                pBufferStrides: stride.as_ptr(),
                NumStrides: u32::from(ps.is_none()),
                RasterizedStream: if ps.is_none() { D3D12_SO_NO_RASTERIZED_STREAM } else { 0 },
            },
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: layout.as_ptr(),
                NumElements: layout.len() as u32,
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        // A four-channel target can have an RGB-only shader. Preserve
        // the clear value of every unwritten component in test draws.
        desc.BlendState.IndependentBlendEnable = true.into();
        for o in outputs.iter().filter(|o| o.kind == 16) {
            let n = o.row.unwrap_or(0) as usize;
            desc.BlendState.RenderTarget[n].RenderTargetWriteMask |= o.usage << o.col;
            desc.RTVFormats[n] = target_format(o);
            desc.NumRenderTargets = desc.NumRenderTargets.max(n as u32 + 1);
        }
        // Depth is written (always) where the pixel shader writes it, and
        // where it has no target: then the depth says which pixels it kept.
        if outputs.iter().any(|o| matches!(o.kind, 17..=19)) || ps.is_some() && !outputs.iter().any(|o| o.kind == 16) {
            desc.DSVFormat = DXGI_FORMAT_D32_FLOAT;
            desc.DepthStencilState.DepthEnable = true.into();
            desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        }
        if outputs.iter().any(|o| o.kind == 20) {
            desc.DSVFormat = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
            desc.DepthStencilState.StencilEnable = true.into();
        }
        // SAFETY: the description points at live data.
        unsafe { self.device.CreateGraphicsPipelineState(&desc) }.map_err(|e| self.explained(e))
    }

    /// A mesh pipeline from a mesh and a pixel shader (user data of the mesh
    /// stage is root parameter 0, the pixel stage's 1).
    pub fn mesh_pipeline(
        &self,
        ms: &HostShader,
        ps: &HostShader,
    ) -> Result<(ID3D12RootSignature, ID3D12PipelineState), String> {
        let root = self.root_signature_for(&[
            (ms, D3D12_SHADER_VISIBILITY_MESH),
            (ps, D3D12_SHADER_VISIBILITY_PIXEL),
        ])?;
        let pso = self.mesh_pipeline_with(&root, &ms.dxil, &ps.dxil)?;
        Ok((root, pso))
    }

    /// A mesh pipeline with the given root signature: the pipeline-state
    /// stream form, with the targets [`Host::pipeline_with`] would use.
    pub fn mesh_pipeline_with(
        &self,
        root: &ID3D12RootSignature,
        ms: &[u8],
        ps: &[u8],
    ) -> Result<ID3D12PipelineState, String> {
        /// A stream subobject: its type, then its description, pointer-aligned.
        #[repr(C, align(8))]
        struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);
        #[repr(C)]
        struct Stream {
            root: Sub<*mut std::ffi::c_void>,
            ms: Sub<D3D12_SHADER_BYTECODE>,
            ps: Sub<D3D12_SHADER_BYTECODE>,
            blend: Sub<D3D12_BLEND_DESC>,
            mask: Sub<u32>,
            raster: Sub<D3D12_RASTERIZER_DESC>,
            depth: Sub<D3D12_DEPTH_STENCIL_DESC>,
            targets: Sub<D3D12_RT_FORMAT_ARRAY>,
            dsv: Sub<DXGI_FORMAT>,
            samples: Sub<DXGI_SAMPLE_DESC>,
        }
        let outputs = sig(ps, FourCC::OSG1)?;
        let mut blend = D3D12_BLEND_DESC::default();
        for rt in &mut blend.RenderTarget {
            rt.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        }
        let mut targets = D3D12_RT_FORMAT_ARRAY::default();
        for o in outputs.iter().filter(|o| o.kind == 16) {
            let n = o.row.unwrap_or(0) as usize;
            targets.RTFormats[n] = target_format(o);
            targets.NumRenderTargets = targets.NumRenderTargets.max(n as u32 + 1);
        }
        let mut depth = D3D12_DEPTH_STENCIL_DESC::default();
        let mut dsv = DXGI_FORMAT_UNKNOWN;
        if outputs.iter().any(|o| matches!(o.kind, 17..=19)) {
            dsv = DXGI_FORMAT_D32_FLOAT;
            depth.DepthEnable = true.into();
            depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            depth.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        }
        if outputs.iter().any(|o| o.kind == 20) {
            dsv = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
            depth.StencilEnable = true.into();
        }
        let code = |b: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: b.as_ptr().cast(),
            BytecodeLength: b.len(),
        };
        let mut stream = Stream {
            root: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
                root.as_raw(),
            ),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, code(ms)),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, code(ps)),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, blend),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, u32::MAX),
            raster: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
                D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
            ),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, depth),
            targets: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                targets,
            ),
            dsv: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                dsv,
            ),
            samples: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
                DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
            ),
        };
        let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
            SizeInBytes: size_of::<Stream>(),
            pPipelineStateSubobjectStream: (&raw mut stream).cast(),
        };
        let device: ID3D12Device2 = self.device.cast().map_err(err)?;
        // SAFETY: the stream points at live data and outlives the call.
        unsafe { device.CreatePipelineState(&desc) }.map_err(|e| self.explained(e))
    }
}

/// A vertex shader that passes the dwords of its inputs through to
/// `outputs` unchanged: input `ITEM` n, four 32-bit integers, holds output
/// row n, so a vertex buffer of four dwords a row feeds it.
pub fn pass_vs(outputs: Vec<SigElement>) -> HostShader {
    stub(false, outputs, true)
}

/// A vertex shader that feeds `ps`'s inputs (zeros) and a position.
pub fn stub_vs(ps: &HostShader) -> Result<HostShader, String> {
    let inputs = sig(&ps.dxil, FourCC::ISG1)?;
    let mut outputs: Vec<SigElement> = inputs
        .into_iter()
        .filter(|e| matches!(e.kind, 0 | 3 | 6 | 7))
        .collect();
    if !outputs.iter().any(|e| e.kind == 3) {
        let row = outputs
            .iter()
            .filter_map(|e| e.row)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0);
        outputs.push(SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        });
    }
    Ok(stub(false, outputs, false))
}

/// A pixel shader that reads nothing and writes target 0.
pub fn stub_ps() -> HostShader {
    let target = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    };
    stub(true, vec![target], false)
}

/// A [`HostShader`] of `dxil` that binds nothing of its own.
pub fn stub_shader(dxil: Vec<u8>) -> HostShader {
    HostShader {
        stage: crate::native::HwStage::Vs,
        dxil,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        constant_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        slot_views: Vec::new(),
    }
}

/// [`Host::sampled_level`]'s: the texture at view heap index 0 sampled at its
/// middle with the four floats of the raw view at 1, its red to the raw view at 2.
fn sampled_level_cs() -> HostShader {
    use super::bitcode::{Attr, Cast, Term};
    let mut s = super::shader::Shader::new(false);
    s.threads = Some([1, 1, 1]);
    s.flags |= super::shader::flags::RAW_BUFFERS;
    let b = s.entry;
    let (i32t, void, res_ret) = (s.t.i32, s.t.void, s.t.res_ret);
    let (zero, one, two) = (s.m.i32(0), s.m.i32(1), s.m.i32(2));
    let texture = s.heap_handle(b, zero, false, false, (2, 0x409));
    let sampler = s.heap_handle(b, zero, true, false, (14, 0));
    let input = s.heap_handle(b, one, false, false, (11, 0));
    let output = s.heap_handle(b, two, false, false, (11 | 0x1000, 0));
    let (iu, fu, half, align) = (s.m.undef(i32t), s.m.undef(s.t.f32), s.m.f32(0.5f32.to_bits()), s.m.i32(4));
    let ret = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
    let all = s.m.i8(0xF);
    let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[input, zero, iu, all, align]);
    let g: Vec<_> = (0..4)
        .map(|c| {
            let x = s.m.extract(b, r, c);
            s.m.cast(b, Cast::Bitcast, x, s.t.f32)
        })
        .collect();
    let args = [texture, sampler, half, half, fu, fu, iu, iu, iu, g[0], g[1], fu, g[2], g[3], fu, fu];
    let r = s.op(b, "sampleGrad.f32", Attr::ReadOnly, res_ret, 63, &args);
    let x = s.m.extract(b, r, 0);
    let x = s.m.cast(b, Cast::Bitcast, x, i32t);
    let red = s.m.i8(1);
    s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[output, zero, iu, x, iu, iu, iu, red, align]);
    s.m.terminate(b, Term::Ret);
    HostShader { stage: crate::native::HwStage::Cs, ..stub_shader(s.finish()) }
}

/// A shader whose outputs are zeros, or with `pass` the inputs of their rows.
fn stub(pixel: bool, outputs: Vec<SigElement>, pass: bool) -> HostShader {
    use super::bitcode::{Attr, Cast, Term};
    let mut s = super::shader::Shader::new(pixel);
    let b = s.entry;
    if pass {
        let rows = outputs.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0);
        s.inputs = (0..rows)
            .map(|row| SigElement {
                name: "ITEM".into(),
                index: row,
                kind: 0,
                comp: 5,
                interp: 0,
                row: Some(row),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            })
            .collect();
    }
    for (id, e) in outputs.iter().enumerate() {
        for col in 0..e.cols {
            let (suffix, mut x) = if e.comp == 9 {
                (".f32", s.m.f32(0))
            } else {
                (".i32", s.m.i32(0))
            };
            if let Some(row) = e.row.filter(|_| pass) {
                let undef = s.m.undef(s.t.i32);
                let args = [s.m.i32(row), s.m.i32(0), s.m.i8(e.col + col), undef];
                x = s.op(b, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &args);
                if e.comp == 9 {
                    x = s.m.cast(b, Cast::Bitcast, x, s.t.f32);
                }
            }
            let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col), x];
            s.op(
                b,
                &format!("storeOutput{suffix}"),
                Attr::NoUnwind,
                s.t.void,
                5,
                &args,
            );
        }
    }
    s.outputs = outputs
        .into_iter()
        .map(|mut e| {
            e.usage = (1 << e.cols) - 1;
            e
        })
        .collect();
    s.m.terminate(b, Term::Ret);
    let stage = if pixel { crate::native::HwStage::Ps } else { crate::native::HwStage::Vs };
    HostShader { stage, ..stub_shader(s.finish()) }
}

/// The hardware adapter, or with `warp` the software one, if it runs SM 6.6.
pub fn adapter(warp: bool) -> Result<Host, String> {
    let err = |e: windows::core::Error| e.message().to_string();
    // SAFETY: plain D3D12/DXGI calls with valid out pointers.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
        let mut device: Option<ID3D12Device> = None;
        if warp {
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().map_err(err)?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
        } else {
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
            if let Some(made) = &device
                && let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                && let Ok(desc) = adapter.GetDesc1()
                && (desc.Flags & 2 != 0 || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
            {
                return Err("the default device is the software adapter".to_owned());
            }
        }
        let device = device.ok_or("no device")?;
        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
        device
            .CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut sm).cast(), size_of_val(&sm) as u32)
            .map_err(err)?;
        if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
            return Err(format!("SM {:#x} only", sm.HighestShaderModel.0));
        }
        Ok(Host { device })
    }
}

pub fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        },
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: valid descriptions and out pointer.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }
        .expect("CreateCommittedResource");
    r.expect("a buffer")
}

pub fn transition(r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer the barrier never releases.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: from,
                StateAfter: to,
            }),
        },
    }
}

#[cfg(test)]
mod tests {
    /// The probe reads the level the gradients ask for, and tells the two orders apart.
    #[test]
    fn a_level_is_read_for_each_gradient_order() {
        let _lock = super::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for warp in [true, false] {
            let Ok(host) = super::adapter(warp) else { continue };
            let level = |dx, dy| host.sampled_level(dx, dy).unwrap();
            let step = 0.0625;
            // One texel in u across x, one across y: level 0 in either order.
            assert_eq!(level([step, 0.0], [0.0; 2]), 0.0);
            // Two texels in v across y: level 1 in either order.
            assert_eq!(level([0.0; 2], [0.0, step]), 1.0);
            let (dv_dx, du_dy) = (level([0.0, step], [0.0; 2]), level([0.0; 2], [step, 0.0]));
            println!("warp={warp} dv/dx level {dv_dx}, du/dy level {du_dy}, transposed {}", host.transposes_gradients());
            assert_eq!((dv_dx, du_dy), if host.transposes_gradients() { (0.0, 1.0) } else { (1.0, 0.0) });
        }
    }
}
