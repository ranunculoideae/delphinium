//! Geometry drawn on the host GPU: synthetic console vertex and mesh programs (GFX10
//! words) translated as [`super::emit`] does, drawn with a small pixel shader of ours into
//! an 8x8 target on the hardware adapter and on WARP, the pixels read back and the
//! primitives the pipeline-statistics query counts.
//!
//! The target is `R32G32B32A32` (float, or unsigned for an integer input), cleared to
//! zeros; NDC (-1, 1) is the top left pixel's corner.

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::container::{self, SigElement};
use super::host::Host;
use super::test_gpu::{buffer, device, transition};
use super::{HostShader, validator};
use crate::dxbc::Container;
use crate::native::{HwStage, MeshIo, NativeProgram, StageIo, Usage, VsOutput};
use crate::{io, ir, resource, structure};

const SIZE: u32 = 8;
const S_ENDPGM: u32 = 0xBF81_0000;
const M0: u32 = 124;

/// VOP1 `op vdst, src0` (`src0` 255: the literal that follows).
const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP2 `op vdst, src0, vsrc1`.
const fn vop2(op: u32, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    op << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// `v_mov_b32 vdst, value` (a literal).
pub(crate) fn mov(vdst: u8, value: u32) -> [u32; 2] {
    [vop1(0x001, vdst, 255), value]
}

/// `vdst = values[n]` in lane (vertex) n, n in `v0`; lanes past the list keep the first.
pub(crate) fn per_lane(vdst: u8, values: &[u32]) -> Vec<u32> {
    let mut words = mov(vdst, values[0]).to_vec();
    for (k, &value) in values.iter().enumerate().skip(1) {
        // v_cmp_ne_u32 vcc_lo, k, v0; v_cndmask_b32 vdst, value, vdst (vcc: keep vdst)
        words.push(0x7C00_0000 | 0xC5 << 17 | (128 + k as u32));
        words.extend([vop2(0x01, vdst, 255, vdst), value]);
    }
    words
}

/// `exp <target> v[srcs] [done]` with the channels of `en` (`compr`: two 16-bit values a
/// register, channels 0-1 in `srcs[0]`, 2-3 in `srcs[1]`).
pub(crate) fn exp(target: u8, en: u8, compr: bool, done: bool, srcs: [u8; 4]) -> [u32; 2] {
    [
        0xF800_0000 | u32::from(en) | u32::from(target) << 4 | u32::from(compr) << 10 | u32::from(done) << 11,
        u32::from_le_bytes(srcs),
    ]
}

/// `s_mov_b32 m0, value` (a literal), `s_sendmsg gs_alloc_req`: vertices | primitives << 12.
pub(crate) fn alloc(vertices: u32, primitives: u32) -> [u32; 3] {
    [0xBE80_0000 | M0 << 16 | 0x03 << 8 | 255, vertices | primitives << 12, 0xBF90_0009]
}

/// `v_mbcnt_lo_u32_b32 v0, -1, 0`: the lane's number (one wave of 32).
const LANE_IN_V0: [u32; 2] = [0xD765_0000, 193 | 128 << 9];

/// A position at NDC `(x, y)`, z 0.5, w 1 (`f32` bits).
pub(crate) fn xy(x: f32, y: f32) -> [u32; 4] {
    [x.to_bits(), y.to_bits(), 0.5f32.to_bits(), 1f32.to_bits()]
}

/// The triangle that covers the whole target.
pub(crate) const FULL: [(f32, f32); 3] = [(-1.0, -1.0), (3.0, -1.0), (-1.0, 3.0)];

/// Writes position `corners[n]` (z 0.5, w 1) of lane n into `v[at..at+4]`.
pub(crate) fn positions(at: u8, corners: &[(f32, f32)]) -> Vec<u32> {
    let p: Vec<[u32; 4]> = corners.iter().map(|&(x, y)| xy(x, y)).collect();
    let mut words = Vec::new();
    for c in 0..4 {
        words.extend(per_lane(at + c, &p.iter().map(|p| p[c as usize]).collect::<Vec<_>>()));
    }
    words
}

/// A signature element: `kind` as [`SigElement::kind`], `comp` 9 float or 5 unsigned.
pub(crate) fn element(name: &str, index: u32, kind: u8, comp: u8, row: u32, col: u8, cols: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index,
        kind,
        comp,
        interp: 0,
        row: Some(row),
        col,
        cols,
        usage: 0,
        half: false,
    }
}

pub fn position(row: u32) -> SigElement {
    element("SV_Position", 0, 3, 9, row, 0, 4)
}

pub fn generic(index: u32, row: u32, cols: u8) -> SigElement {
    element("TEXCOORD", index, 0, 9, row, 0, cols)
}

/// A parameter export entry of the stage data (`param` bit 7: per primitive).
pub(crate) fn param(row: u8, param: u8) -> VsOutput {
    VsOutput { usage: Usage::Generic, row, param, fp16: false, pack2: false, row2: row }
}

fn validated(dxil: &[u8], what: &str) {
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = dxil.to_vec();
        v.validate(&mut copy).unwrap_or_else(|e| panic!("DXIL validation failed ({what}): {e}"));
    }
}

/// `native`'s program, with the console container's `parts`, translated as `emit` does and
/// validated where `dxil.dll` is.
pub(crate) fn translate(native: &NativeProgram, parts: &[(&[u8; 4], &[u8])]) -> Result<HostShader, crate::ShaderError> {
    let bytes = container::build(parts);
    let c = Container::parse(&bytes)?;
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, native)?;
    let shader = super::emit(&c, native, &p, &st, &io, &res)?;
    validated(&shader.dxil, "translated");
    Ok(shader)
}

fn words(body: &[u32]) -> Vec<u8> {
    body.iter().chain(&[S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect()
}

/// A console vertex program of `body` (vertex id in `v0`) whose outputs are `osg1`, its
/// parameter exports `params`.
pub(crate) fn vertex(body: &[u32], osg1: &[SigElement], params: Vec<VsOutput>) -> Result<HostShader, crate::ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Vs,
        wave64: false,
        vgprs: 32,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Vs { inputs: Vec::new(), outputs: params },
        code: words(body),
    };
    let osg1 = container::signature(osg1, false);
    translate(&native, &[(b"OSG1", &osg1)])
}

/// A console mesh program: one wave of 32 lanes, the lane's number in `v0`, then `body`.
/// `numthreads`: the HLSL group its `PSV0` declares.
pub(crate) fn mesh(
    body: &[u32],
    io: MeshIo,
    osg1: &[SigElement],
    psg1: &[SigElement],
    numthreads: [u32; 3],
) -> Result<HostShader, crate::ShaderError> {
    let mut code = LANE_IN_V0.to_vec();
    code.extend_from_slice(body);
    let mesh = super::shader::Mesh { max_vertices: io.max_vertices, max_primitives: io.max_primitives, topology: io.topology };
    let psv = container::psv(&container::Psv {
        stage: 13,
        flag: true,
        inputs: &[],
        outputs: osg1,
        prims: psg1,
        mesh: Some((mesh, 0)),
        geometry: None,
        bindings: &[],
        threads: numthreads,
        wave_size: None,
    });
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: false,
        vgprs: 32,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ms(io),
        code: words(&code),
    };
    let (osg1, psg1) = (container::signature(osg1, false), container::signature(psg1, false));
    translate(&native, &[(b"OSG1", &osg1), (b"PSG1", &psg1), (b"PSV0", &psv)])
}

/// A console geometry program whose inputs are `isg1` (the vertex stage's outputs) and
/// outputs `osg1`: triangles in, strips out, as its `PSV0` declares.
pub fn geometry(native: &NativeProgram, isg1: &[SigElement], osg1: &[SigElement]) -> Result<HostShader, crate::ShaderError> {
    let psv = container::psv(&container::Psv {
        stage: 2,
        flag: true,
        inputs: isg1,
        outputs: osg1,
        prims: &[],
        mesh: None,
        geometry: Some(3),
        bindings: &[],
        threads: [0; 3],
        wave_size: None,
    });
    let (isg1, osg1) = (container::signature(isg1, false), container::signature(osg1, false));
    translate(native, &[(b"ISG1", &isg1), (b"OSG1", &osg1), (b"PSV0", &psv)])
}

/// [`MeshIo`] of triangles, without per-vertex clip settings or group memory.
pub(crate) fn mesh_io(outputs: Vec<VsOutput>, threads: u32, max_vertices: u32, max_primitives: u32) -> MeshIo {
    MeshIo { outputs, clip_cntl: 0, threads, max_vertices, max_primitives, topology: 2, lds_bytes: 0 }
}

/// `exp prim` of the triangle `(a, b, c)` with `bits` (edge flags, bit 31 culls) in lane 0.
pub(crate) fn primitive(at: u8, a: u32, b: u32, c: u32, bits: u32) -> Vec<u32> {
    let mut w = mov(at, a | b << 10 | c << 20 | bits).to_vec();
    w.extend(exp(20, 1, false, true, [at, 0, 0, 0]));
    w
}

/// A pixel shader whose inputs are `inputs` (the previous stage's outputs, as declared
/// there), writing element `read`'s channels to target 0 (and 1 to those it lacks), or
/// ones without `read`. The target is unsigned for an integer element.
pub(crate) fn pixel(mut inputs: Vec<SigElement>, read: Option<usize>) -> HostShader {
    use super::bitcode::{Attr, Term};
    for e in &mut inputs {
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            (_, 9) => 2,
            _ => 1,
        };
        e.usage = 0;
    }
    let int = read.is_some_and(|r| inputs[r].comp != 9);
    let mut s = super::shader::Shader::new(true);
    let b = s.entry;
    let mut values = Vec::new();
    for col in 0..4u8 {
        let v = match read {
            Some(r) if col < inputs[r].cols => {
                inputs[r].usage |= 1 << col;
                let (name, ty) = if int { ("loadInput.i32", s.t.i32) } else { ("loadInput.f32", s.t.f32) };
                let args = [s.m.i32(r as u32), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
                s.op(b, name, Attr::ReadNone, ty, 4, &args)
            }
            _ if int => s.m.i32(1),
            _ => s.m.f32(1f32.to_bits()),
        };
        values.push(v);
    }
    for (col, v) in values.into_iter().enumerate() {
        let name = if int { "storeOutput.i32" } else { "storeOutput.f32" };
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col as u8), v];
        s.op(b, name, Attr::NoUnwind, s.t.void, 5, &args);
    }
    s.inputs = inputs;
    let mut target = element("SV_Target", 0, 16, if int { 5 } else { 9 }, 0, 0, 4);
    target.usage = 0xF;
    s.outputs = vec![target];
    s.m.terminate(b, Term::Ret);
    let dxil = s.finish();
    validated(&dxil, "pixel");
    HostShader {
        stage: HwStage::Ps,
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

/// What a draw drew: the target's pixels (row by row, four dwords each) and the pipeline
/// statistics.
#[derive(Debug, Clone)]
pub(crate) struct Drawn {
    pub pixels: Vec<[u32; 4]>,
    /// Primitives the rasterizer stage took (`CInvocations`) and passed on to be drawn
    /// (`CPrimitives`).
    pub c_invocations: u64,
    pub c_primitives: u64,
    /// Mesh: the primitives the mesh stage output, where the device counts them.
    pub ms_primitives: Option<u64>,
}

impl Drawn {
    pub fn at(&self, x: u32, y: u32) -> [u32; 4] {
        self.pixels[(y * SIZE + x) as usize]
    }

    /// The pixels not cleared: any channel non-zero.
    pub fn covered(&self) -> usize {
        self.pixels.iter().filter(|p| p.iter().any(|&c| c != 0)).count()
    }

    pub fn at_f32(&self, x: u32, y: u32) -> [f32; 4] {
        self.at(x, y).map(f32::from_bits)
    }
}

/// The geometry stages of a draw.
pub(crate) enum Geometry<'a> {
    /// `vertices` of a triangle list through `vs`, and `gs` behind it if given.
    Vertices { vs: &'a HostShader, gs: Option<&'a [u8]>, vertices: u32 },
    /// `groups` mesh groups (`DispatchMesh(groups, 1, 1)`).
    Mesh { ms: &'a HostShader, groups: u32 },
}

fn err(e: windows::core::Error) -> String {
    e.message().to_string()
}

fn code(b: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr().cast(), BytecodeLength: b.len() }
}

/// Draws `geometry` with `ps` on `host`.
pub(crate) fn draw(host: &Host, geometry: &Geometry, ps: &HostShader) -> Result<Drawn, String> {
    let device = &host.device;
    let int = {
        let c = Container::parse(&ps.dxil).map_err(|e| e.to_string())?;
        let osg1 = super::signature(c.part(crate::dxbc::FourCC::OSG1).ok_or("no OSG1")?.data).map_err(|e| e.to_string())?;
        osg1[0].comp != 9
    };
    let format = if int { DXGI_FORMAT_R32G32B32A32_UINT } else { DXGI_FORMAT_R32G32B32A32_FLOAT };
    // SAFETY: D3D12 calls on live objects with valid descriptions; everything the list
    // uses outlives its execution (waited for below).
    unsafe {
        let (root, pso, stages) = match *geometry {
            Geometry::Vertices { vs, gs, .. } => {
                let root = host.root_signature_for(&[(vs, D3D12_SHADER_VISIBILITY_VERTEX), (ps, D3D12_SHADER_VISIBILITY_PIXEL)])?;
                let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    VS: code(&vs.dxil),
                    GS: gs.map(code).unwrap_or_default(),
                    PS: code(&ps.dxil),
                    SampleMask: u32::MAX,
                    RasterizerState: D3D12_RASTERIZER_DESC {
                        FillMode: D3D12_FILL_MODE_SOLID,
                        CullMode: D3D12_CULL_MODE_NONE,
                        DepthClipEnable: true.into(),
                        ..Default::default()
                    },
                    PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                    NumRenderTargets: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                };
                desc.RTVFormats[0] = format;
                desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
                let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc).map_err(err)?;
                (root, pso, [vs, ps])
            }
            Geometry::Mesh { ms, .. } => {
                let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
                device
                    .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, (&raw mut options).cast(), size_of_val(&options) as u32)
                    .map_err(err)?;
                if options.MeshShaderTier.0 < D3D12_MESH_SHADER_TIER_1.0 {
                    return Err("no mesh shaders".into());
                }
                let (root, pso) = host.mesh_pipeline(ms, ps)?;
                (root, pso, [ms, ps])
            }
        };
        let mut options9 = D3D12_FEATURE_DATA_D3D12_OPTIONS9::default();
        let mesh_stats = matches!(geometry, Geometry::Mesh { .. })
            && device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, (&raw mut options9).cast(), size_of_val(&options9) as u32)
                .is_ok()
            && options9.MeshShaderPipelineStatsSupported.as_bool();
        let (heap_type, query_type, stat_bytes) = if mesh_stats {
            (D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 14 * 8)
        } else {
            (D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 11 * 8)
        };
        let queries: ID3D12QueryHeap = {
            let mut q: Option<ID3D12QueryHeap> = None;
            device
                .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: heap_type, Count: 1, NodeMask: 0 }, &mut q)
                .map_err(err)?;
            q.ok_or("no query heap")?
        };
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .map_err(err)?;
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(err)?;
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(err)?;
        let target: ID3D12Resource = {
            let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(SIZE),
                Height: SIZE,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut r)
                .map_err(err)?;
            r.ok_or("no target")?
        };
        let rtvs: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .map_err(err)?;
        let rtv = rtvs.GetCPUDescriptorHandleForHeapStart();
        device.CreateRenderTargetView(&target, None, rtv);
        const PITCH: u32 = 256;
        let back = buffer(device, u64::from(PITCH * SIZE) + 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        let stats = buffer(device, 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&pso);
        for (k, s) in stages.iter().enumerate() {
            let zeros = vec![0u32; s.user_data_dwords().max(1) as usize];
            list.SetGraphicsRoot32BitConstants(k as u32, zeros.len() as u32, zeros.as_ptr().cast(), 0);
        }
        list.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: SIZE as f32,
            Height: SIZE as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: SIZE as i32, bottom: SIZE as i32 }]);
        list.ClearRenderTargetView(rtv, &[0.0f32; 4], None);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.BeginQuery(&queries, query_type, 0);
        match *geometry {
            Geometry::Vertices { vertices, .. } => {
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.DrawInstanced(vertices, 1, 0, 0);
            }
            Geometry::Mesh { groups, .. } => {
                let list6: ID3D12GraphicsCommandList6 = list.cast().map_err(err)?;
                list6.DispatchMesh(groups, 1, 1);
            }
        }
        list.EndQuery(&queries, query_type, 0);
        list.ResolveQueryData(&queries, query_type, 0, 1, &stats, 0);
        list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&back),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: SIZE, Height: SIZE, Depth: 1, RowPitch: PITCH },
                },
            },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&target),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        list.Close().map_err(err)?;
        queue.ExecuteCommandLists(&[Some(list.cast().map_err(err)?)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(err)?;
        queue.Signal(&fence, 1).map_err(err)?;
        let start = std::time::Instant::now();
        while fence.GetCompletedValue() < 1 {
            if let Err(e) = device.GetDeviceRemovedReason() {
                return Err(format!("device removed: {e}"));
            }
            if start.elapsed().as_secs() > 60 {
                return Err("the draw did not complete".to_owned());
            }
            std::thread::yield_now();
        }
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).map_err(err)?;
        let mut pixels = Vec::new();
        for y in 0..SIZE {
            let row = p.cast::<u8>().add((y * PITCH) as usize).cast::<[u32; 4]>();
            pixels.extend_from_slice(std::slice::from_raw_parts(row, SIZE as usize));
        }
        back.Unmap(0, None);
        stats.Map(0, None, Some(&mut p)).map_err(err)?;
        let counts = std::slice::from_raw_parts(p.cast::<u64>(), stat_bytes / 8).to_vec();
        stats.Unmap(0, None);
        Ok(Drawn {
            pixels,
            c_invocations: counts[5],
            c_primitives: counts[6],
            ms_primitives: mesh_stats.then(|| counts[13]),
        })
    }
}

/// [`draw`] on the hardware adapter and on WARP (those there are, with mesh shaders for a
/// mesh draw): `(backend, drawn)` of each.
pub(crate) fn draw_all(geometry: &Geometry, ps: &HostShader) -> Vec<(&'static str, Drawn)> {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    // WARP first: a draw that would hang shows there before it reaches the hardware.
    for (label, warp) in [("warp", true), ("hardware", false)] {
        let host = match device(warp) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("no SM 6.6 {label} device ({e}); skipped");
                continue;
            }
        };
        match draw(&host, geometry, ps) {
            Ok(d) => out.push((label, d)),
            Err(e) if e == "no mesh shaders" => eprintln!("{label}: no mesh shaders; skipped"),
            Err(e) => panic!("{label}: {e}"),
        }
    }
    assert!(!out.is_empty(), "no device drew");
    out
}

/// The harness itself: a console vertex program's full-screen triangle with a float
/// parameter (a different value at each vertex, interpolated) covers every pixel, one
/// primitive drawn; the pixel at the first vertex's corner reads nearly its value.
#[test]
fn a_vertex_programs_triangle_covers_the_target_and_interpolates_its_parameter() {
    let mut body = positions(1, &FULL);
    body.extend(per_lane(5, &[0f32.to_bits(), 8f32.to_bits(), 16f32.to_bits()]));
    body.extend(exp(12, 0xF, false, true, [1, 2, 3, 4]));
    body.extend(exp(32, 0x1, false, false, [5, 0, 0, 0]));
    let osg1 = [position(0), generic(0, 1, 1)];
    let vs = vertex(&body, &osg1, vec![param(1, 0)]).expect("translate");
    let ps = pixel(osg1.to_vec(), Some(1));
    for (label, d) in draw_all(&Geometry::Vertices { vs: &vs, gs: None, vertices: 3 }, &ps) {
        assert_eq!(d.covered(), 64, "{label}: {:?}", d.pixels);
        assert!(d.c_primitives >= 1, "{label}");
        // Pixel (0, 7) centre: NDC (-0.875, -0.875), barycentrics of vertex 1 and 2 are
        // 0.03125 each: 8 * 0.03125 + 16 * 0.03125 = 0.75.
        let v = d.at_f32(0, 7)[0];
        assert!((v - 0.75).abs() < 1e-3, "{label}: {v}");
    }
}

/// Two parameters of one semantic name (`TEXCOORD0`, `TEXCOORD1`) validate, and the pixel
/// shader reads the second one's interpolated values.
#[test]
fn parameters_sharing_a_semantic_name_validate_and_interpolate() {
    let mut body = positions(1, &FULL);
    body.extend(per_lane(5, &[0f32.to_bits(), 8f32.to_bits(), 16f32.to_bits()]));
    body.extend(per_lane(6, &[0f32.to_bits(), 32f32.to_bits(), 64f32.to_bits()]));
    body.extend(exp(12, 0xF, false, true, [1, 2, 3, 4]));
    body.extend(exp(32, 0x1, false, false, [5, 0, 0, 0]));
    body.extend(exp(33, 0x1, false, false, [6, 0, 0, 0]));
    let osg1 = [position(0), generic(0, 1, 1), generic(1, 2, 1)];
    let vs = vertex(&body, &osg1, vec![param(1, 0), param(2, 1)]).expect("translate");
    let ps = pixel(osg1.to_vec(), Some(2));
    for (label, d) in draw_all(&Geometry::Vertices { vs: &vs, gs: None, vertices: 3 }, &ps) {
        assert_eq!(d.covered(), 64, "{label}: {:?}", d.pixels);
        // Pixel (0, 7): 32 * 0.03125 + 64 * 0.03125 = 3.
        let v = d.at_f32(0, 7)[0];
        assert!((v - 3.0).abs() < 1e-3, "{label}: {v}");
    }
}

/// A parameter row whose elements a pixel program reads in two interpolation modes, which
/// DXIL cannot give a row: the row stays the console's in both stages, so they link (the
/// draw makes their pipeline), whatever modes the vertex program's outputs took. A float
/// interpolated beside an integer is read per vertex and weighed with the barycentrics; an
/// integer or a float read flat is the provoking vertex's, the row's unread float taking
/// that mode.
#[test]
fn a_parameter_row_of_two_interpolation_modes_links_and_reads_both() {
    // Vertex values 2, 8, 16 in x; 7 in w, an integer or a float.
    let vertex_of = |w_comp| {
        let mut body = positions(1, &FULL);
        body.extend(per_lane(5, &[2f32.to_bits(), 8f32.to_bits(), 16f32.to_bits()]));
        body.extend(mov(6, 0));
        body.extend(mov(7, 0));
        body.extend(mov(8, 7));
        body.extend(exp(12, 0xF, false, true, [1, 2, 3, 4]));
        body.extend(exp(32, 0xF, false, false, [5, 6, 7, 8]));
        let osg1 = [position(0), generic(0, 1, 3), element("TEXCOORD", 1, 0, w_comp, 1, 3, 1)];
        (vertex(&body, &osg1, vec![param(1, 0)]).expect("translate"), osg1)
    };
    // s_mov_b32 m0, s0 (the prim mask), then v2 from attribute 0, then exp mrt0 v2 x4 done vm.
    let pixel_of = |osg1: &[SigElement], read: [u32; 2], comp| {
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ps {
                inputs: vec![crate::native::PsInput {
                    usage: Usage::Generic,
                    row: 1,
                    mask: 0xF,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 1,
                }],
                // PERSP_CENTER: i and j in v0 and v1.
                input_addr: 2,
                db_shader_control: 0,
                patches: Vec::new(),
            },
            code: words(&[0xBEFC_0300, read[0], read[1], 0xF800_180F, 0x0202_0202]),
        };
        let target = [element("SV_Target", 0, 16, comp, 0, 0, 4)];
        let (isg1, osg1) = (container::signature(osg1, true), container::signature(&target, false));
        translate(&native, &[(b"ISG1", &isg1), (b"OSG1", &osg1)]).expect("translate")
    };
    let draw = |vs: &HostShader, ps: &HostShader| draw_all(&Geometry::Vertices { vs, gs: None, vertices: 3 }, ps);
    let (vs, osg1) = vertex_of(5);
    // v_interp_p1_f32 v2, v0, attr0.x; v_interp_p2_f32 v2, v1, attr0.x
    for (label, d) in draw(&vs, &pixel_of(&osg1, [0xC808_0000, 0xC809_0001], 9)) {
        // Pixel (0, 7): 2 + 6 * 0.03125 + 14 * 0.03125 = 2.625.
        let v = d.at_f32(0, 7)[0];
        assert!((v - 2.625).abs() < 1e-3, "{label}: {v}");
    }
    // v_interp_mov_f32 v2, p0, attr0.w (twice)
    for (label, d) in draw(&vs, &pixel_of(&osg1, [0xC80A_0302, 0xC80A_0302], 5)) {
        assert_eq!(d.at(0, 7)[0], 7, "{label}: {d:?}");
    }
    // v_interp_mov_f32 v2, p0, attr0.x (twice): w, a float the vertex program interpolates
    // as x, is unread here.
    let (vs, osg1) = vertex_of(9);
    for (label, d) in draw(&vs, &pixel_of(&osg1, [0xC80A_0002, 0xC80A_0002], 9)) {
        assert_eq!(d.at_f32(0, 7)[0], 2.0, "{label}");
    }
}

/// A parameter row whose second element takes column 0: the signature parts list the row's
/// elements in element order as the validator does, and both stages validate and link.
#[test]
fn a_row_of_elements_out_of_column_order_validates_and_links() {
    let mut body = positions(1, &FULL);
    body.extend(mov(5, 2f32.to_bits()));
    body.extend(per_lane(6, &[0f32.to_bits(), 8f32.to_bits(), 16f32.to_bits()]));
    body.extend(mov(7, 0));
    body.extend(mov(8, 0));
    body.extend(exp(12, 0xF, false, true, [1, 2, 3, 4]));
    body.extend(exp(32, 0xF, false, false, [5, 6, 7, 8]));
    let osg1 = [position(0), element("TEXCOORD", 0, 0, 9, 1, 1, 3), element("TEXCOORD", 1, 0, 9, 1, 0, 1)];
    let vs = vertex(&body, &osg1, vec![param(1, 0)]).expect("translate");
    let interpolated = pixel(osg1.to_vec(), Some(1));
    for (label, d) in draw_all(&Geometry::Vertices { vs: &vs, gs: None, vertices: 3 }, &interpolated) {
        // Pixel (0, 7): 8 * 0.03125 + 16 * 0.03125 = 0.75.
        let v = d.at_f32(0, 7)[0];
        assert!((v - 0.75).abs() < 1e-3, "{label}: {v}");
    }
    let constant = pixel(osg1.to_vec(), Some(2));
    for (label, d) in draw_all(&Geometry::Vertices { vs: &vs, gs: None, vertices: 3 }, &constant) {
        assert_eq!(d.at_f32(0, 7)[0], 2.0, "{label}: {d:?}");
    }
}

/// A row the stage data names twice, a float beside an integer: the console exports the
/// float in the first entry's parameter and the integer in the later one's, each padding
/// the other's columns, and the row takes each element from its own export.
#[test]
fn a_row_named_twice_takes_its_integer_from_the_later_export() {
    let mut body = positions(1, &FULL);
    body.extend(mov(5, 2f32.to_bits()));
    body.extend(mov(6, 3f32.to_bits()));
    body.extend(mov(7, 0));
    body.extend(mov(8, 7f32.to_bits()));
    body.extend(mov(9, 9f32.to_bits()));
    body.extend(exp(12, 0xF, false, true, [1, 2, 3, 4]));
    body.extend(exp(32, 0xF, false, false, [5, 6, 7, 7]));
    body.extend(exp(33, 0xF, false, false, [7, 7, 8, 9]));
    let osg1 = [position(0), element("TEXCOORD", 0, 0, 9, 1, 0, 2), element("NORMAL", 0, 0, 5, 1, 2, 2)];
    let vs = vertex(&body, &osg1, vec![param(1, 0), param(1, 1)]).expect("translate");
    // v_interp_mov_f32 v2..v5, p0, attr0.xyzw
    let ps = console_pixel(&osg1, &[1], &(0..4).map(|c| vintrp(2, 2 + c, 0, c, 2)).collect::<Vec<_>>());
    for (label, d) in draw_all(&Geometry::Vertices { vs: &vs, gs: None, vertices: 3 }, &ps) {
        assert_eq!(d.at_f32(0, 7), [2.0, 3.0, 7.0, 9.0], "{label}");
    }
}

/// A root raw buffer no code reads any more (the code that did was removed) is still
/// declared, so the module's flags still declare raw buffers, as the validator wants.
#[test]
fn a_declared_root_view_nothing_reads_keeps_the_raw_buffer_flag() {
    use super::bitcode::Term;
    let mut s = super::shader::Shader::new(true);
    let b = s.entry;
    s.root_srv_handle(0);
    s.m.terminate(b, Term::Ret);
    validated(&s.finish(), "an unread root view");
}

/// A mesh primitive whose corner edge flags (bits 9, 19, 29 of `exp prim`) are set is the
/// triangle of its three indices: it rasterizes (the indices are 9 bits wide: the corner
/// mask, `CORNER_INDEX_MASK`).
#[test]
fn a_mesh_primitive_with_edge_flags_rasterizes() {
    let mut body = alloc(3, 1).to_vec();
    body.extend(positions(1, &FULL));
    body.extend(exp(12, 0xF, false, false, [1, 2, 3, 4]));
    body.extend(primitive(6, 0, 1, 2, 1 << 9 | 1 << 19 | 1 << 29));
    let osg1 = [position(0)];
    let ms = mesh(&body, mesh_io(Vec::new(), 32, 3, 1), &osg1, &[], [32, 1, 1]).expect("translate");
    let ps = pixel(osg1.to_vec(), None);
    for (label, d) in draw_all(&Geometry::Mesh { ms: &ms, groups: 1 }, &ps) {
        assert_eq!(d.covered(), 64, "{label}: {:?}", d.pixels);
        assert!(d.c_invocations >= 1 && d.c_primitives >= 1, "{label}: {d:?}");
        assert!(d.ms_primitives.is_none_or(|n| n >= 1), "{label}: {d:?}");
    }
}

/// SOP2 `s_lshr_b32 sdst, ssrc0, k` (`k` an inline constant 0..=64).
fn s_lshr_b32(sdst: u8, ssrc0: u8, k: u8) -> u32 {
    0x8000_0000 | 0x20 << 23 | u32::from(sdst) << 16 | (128 + u32::from(k)) << 8 | u32::from(ssrc0)
}

/// The group's number from the mesh group input (`v5` of the first lane, the group times
/// the group's stride) for a stride of `1 << log2`, as a float added to `v1` (x): group n
/// draws its triangle n units right.
fn shift_by_group(log2: u8) -> Vec<u32> {
    vec![
        vop1(0x002, 10, 256 + 5), // v_readfirstlane_b32 s10, v5
        s_lshr_b32(10, 10, log2),
        vop1(0x006, 9, 10),         // v_cvt_f32_u32 v9, s10
        vop2(0x03, 1, 256 + 9, 1), // v_add_f32 v1, v9, v1
    ]
}

/// A mesh group whose HLSL group is 4x8x1 (`PSV0` `NumThreads`: 32 threads, as many as its
/// lanes) has its id multiplied by 32 (the threads, more than its 3 vertices and 1
/// primitive): of two groups, the second draws its triangle a unit right of the first's.
#[test]
fn a_mesh_groups_stride_is_its_whole_hlsl_group() {
    let mut body = alloc(3, 1).to_vec();
    body.extend(positions(1, &[(-1.0, -1.0), (-1.0, 3.0), (0.0, -1.0)]));
    body.extend(shift_by_group(5));
    body.extend(exp(12, 0xF, false, false, [1, 2, 3, 4]));
    body.extend(primitive(6, 0, 1, 2, 0));
    let osg1 = [position(0)];
    let ms = mesh(&body, mesh_io(Vec::new(), 32, 3, 1), &osg1, &[], [4, 8, 1]).expect("translate");
    let ps = pixel(osg1.to_vec(), None);
    for (label, d) in draw_all(&Geometry::Mesh { ms: &ms, groups: 2 }, &ps) {
        // Row 4: the first triangle covers x 1, the second x 5.
        assert_ne!(d.at(1, 4), [0; 4], "{label}: the first group's triangle");
        assert_ne!(d.at(5, 4), [0; 4], "{label}: the second group's triangle");
    }
}

/// `PA_CL_VS_OUT_CNTL`: `VS_OUT_MISC_VEC_ENA`, `VS_OUT_CCDIST0_VEC_ENA`, `_CCDIST1_`
/// (Mesa `sid.h`; `ac_nir_export_position` numbers the position exports so: pos0, the misc
/// vector, then the clip and cull distances four a vector).
const MISC_VEC: u32 = 1 << 21;
const CCDIST0: u32 = 1 << 22;
const CCDIST1: u32 = 1 << 23;
const USE_POINT_SIZE: u32 = 1 << 16;

/// A mesh triangle inside the target with the misc vector in `pos1` (point size 8.0 in x)
/// and its clip distances from `pos2` on (`distances` of them, all `value` but the last,
/// `last`): the misc vector is no distance, and the last distance clips.
fn clipped_mesh(distances: u8, value: f32, last: f32) -> Drawn {
    let mut body = alloc(3, 1).to_vec();
    body.extend(positions(1, &[(-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5)]));
    body.extend(exp(12, 0xF, false, false, [1, 2, 3, 4]));
    body.extend(mov(5, 8f32.to_bits()));
    body.extend(exp(13, 0x1, false, false, [5, 0, 0, 0]));
    for r in 0..8 {
        let v = if r + 1 == distances { last } else { value };
        body.extend(mov(10 + r, v.to_bits()));
    }
    let vectors = distances.div_ceil(4);
    for k in 0..vectors {
        let en = (1u8 << (distances - 4 * k).min(4)) - 1;
        body.extend(exp(14 + k, en, false, false, [10 + 4 * k, 11 + 4 * k, 12 + 4 * k, 13 + 4 * k]));
    }
    body.extend(primitive(6, 0, 1, 2, 0));
    let mut osg1 = vec![position(0)];
    for k in 0..vectors {
        let cols = (distances - 4 * k).min(4);
        osg1.push(element("SV_ClipDistance", u32::from(k), 6, 9, 1 + u32::from(k), 0, cols));
    }
    let mut io = mesh_io(Vec::new(), 32, 3, 1);
    io.clip_cntl = MISC_VEC | USE_POINT_SIZE | CCDIST0 | if vectors > 1 { CCDIST1 } else { 0 } | ((1 << distances) - 1);
    let ms = mesh(&body, io, &osg1, &[], [32, 1, 1]).expect("translate");
    let ps = pixel(osg1.clone(), None);
    let mut drawn = draw_all(&Geometry::Mesh { ms: &ms, groups: 1 }, &ps);
    let (label, first) = drawn.remove(0);
    for (other, d) in drawn {
        assert_eq!(d.pixels, first.pixels, "{other} drew other pixels than {label}");
    }
    first
}

/// With the misc vector on (`PA_CL_VS_OUT_CNTL`), `pos1` holds it and the clip distances
/// start at `pos2`: a triangle whose one distance in `pos2` is negative is clipped whole,
/// with a positive one drawn; with five distances the fifth is `pos3.x`.
#[test]
fn clip_distances_follow_the_misc_vector() {
    let drawn = clipped_mesh(1, 1.0, 1.0);
    assert!(drawn.covered() > 0, "{drawn:?}");
    let clipped = clipped_mesh(1, 1.0, -1.0);
    assert_eq!(clipped.covered(), 0, "{clipped:?}");
    let drawn = clipped_mesh(5, 1.0, 1.0);
    assert!(drawn.covered() > 0, "{drawn:?}");
    let clipped = clipped_mesh(5, 1.0, -1.0);
    assert_eq!(clipped.covered(), 0, "{clipped:?}");
}

/// A vertex triangle inside the target with one clip distance `value`, in `pos2` after a
/// misc vector (point size 8.0) in `pos1` with `misc`, else in `pos1`.
fn clipped_vertices(misc: bool, value: f32) -> Drawn {
    let mut body = positions(1, &[(-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5)]);
    body.extend(exp(12, 0xF, false, false, [1, 2, 3, 4]));
    body.extend(mov(5, 8f32.to_bits()));
    body.extend(mov(6, value.to_bits()));
    if misc {
        body.extend(exp(13, 0x1, false, false, [5, 0, 0, 0]));
    }
    body.extend(exp(13 + u8::from(misc), 0x1, false, true, [6, 0, 0, 0]));
    let osg1 = [position(0), element("SV_ClipDistance", 0, 6, 9, 1, 0, 1)];
    let vs = vertex(&body, &osg1, Vec::new()).expect("translate");
    let ps = pixel(osg1.to_vec(), None);
    let mut drawn = draw_all(&Geometry::Vertices { vs: &vs, gs: None, vertices: 3 }, &ps);
    drawn.remove(0).1
}

/// [`clip_distances_follow_the_misc_vector`] for a vertex program, whose stage data has no
/// `PA_CL_VS_OUT_CNTL`: a position vector more than its distances fill is the misc vector.
#[test]
fn a_vertex_programs_clip_distances_follow_its_misc_vector() {
    for misc in [false, true] {
        let drawn = clipped_vertices(misc, 1.0);
        assert!(drawn.covered() > 0, "misc {misc}: {drawn:?}");
        let clipped = clipped_vertices(misc, -1.0);
        assert_eq!(clipped.covered(), 0, "misc {misc}: {clipped:?}");
    }
}

/// A position export of x, y and z alone (`exp pos0` with channels 0x7) translates to valid
/// DXIL and draws with w 1.0, the channel the export leaves to the hardware's default.
#[test]
fn a_position_without_w_draws_with_w_one() {
    let mut body = positions(1, &FULL);
    body.extend(mov(4, 0x7FC0_0000)); // a NaN w the export leaves out
    body.extend(exp(12, 0x7, false, true, [1, 2, 3, 4]));
    let osg1 = [position(0)];
    let vs = vertex(&body, &osg1, Vec::new()).expect("translate");
    let ps = pixel(osg1.to_vec(), Some(0));
    for (label, d) in draw_all(&Geometry::Vertices { vs: &vs, gs: None, vertices: 3 }, &ps) {
        assert_eq!(d.covered(), 64, "{label}: {d:?}");
        // The pixel shader's SV_Position.w is 1 / w.
        assert_eq!(d.at_f32(3, 3)[3], 1.0, "{label}");
    }
}

/// `exp ... compr`: two f16 values a register, channels 0-1 in the first, 2-3 in the second.
/// A compressed position and parameter export of a vertex program store those halves as
/// their 32-bit floats: the full-screen triangle and its parameter, interpolated.
#[test]
fn compressed_position_and_parameter_exports_store_their_halves() {
    let f16 = |x: f32| -> u32 {
        match x {
            -1.0 => 0xBC00,
            0.5 => 0x3800,
            1.0 => 0x3C00,
            3.0 => 0x4200,
            8.0 => 0x4800,
            16.0 => 0x4C00,
            0.0 => 0,
            _ => unreachable!(),
        }
    };
    let pair = |a: f32, b: f32| f16(a) | f16(b) << 16;
    let mut body = per_lane(1, &FULL.map(|(x, y)| pair(x, y)));
    body.extend(mov(2, pair(0.5, 1.0)));
    body.extend(per_lane(5, &[pair(0.0, 1.0), pair(8.0, 1.0), pair(16.0, 1.0)]));
    body.extend(exp(12, 0xF, true, true, [1, 2, 0, 0]));
    body.extend(exp(32, 0x3, true, false, [5, 0, 0, 0]));
    let osg1 = [position(0), generic(0, 1, 2)];
    let vs = vertex(&body, &osg1, vec![param(1, 0)]).expect("translate");
    let ps = pixel(osg1.to_vec(), Some(1));
    for (label, d) in draw_all(&Geometry::Vertices { vs: &vs, gs: None, vertices: 3 }, &ps) {
        assert_eq!(d.covered(), 64, "{label}: {d:?}");
        let [v, one, ..] = d.at_f32(0, 7);
        assert!((v - 0.75).abs() < 1e-3 && one == 1.0, "{label}: {v} {one}");
    }
}

/// A mesh program that exports `SV_PrimitiveID` per primitive (a parameter with bit 7 for
/// the `PSG1` row of the id) gives the pixel shader that id: two triangles, the left one
/// 7, the right one 9.
#[test]
fn a_primitive_id_the_mesh_program_exports_reaches_the_pixels() {
    let mut body = alloc(4, 2).to_vec();
    body.extend(positions(1, &[(-1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (1.0, -1.0)]));
    body.extend(exp(12, 0xF, false, false, [1, 2, 3, 4]));
    // Lane 0: (0, 1, 3) the lower left half, lane 1: (1, 2, 3) the upper right.
    body.extend(per_lane(6, &[3 << 20 | 1 << 10, 3 << 20 | 2 << 10 | 1]));
    body.extend(exp(20, 1, false, false, [6, 0, 0, 0]));
    body.extend(per_lane(7, &[7, 9]));
    body.extend(exp(32, 1, false, true, [7, 0, 0, 0]));
    let osg1 = [position(0)];
    let psg1 = [element("SV_PrimitiveID", 0, 10, 5, 1, 0, 1)];
    let ms = mesh(&body, mesh_io(vec![param(1, 0x80)], 32, 4, 2), &osg1, &psg1, [32, 1, 1]).expect("translate");
    let ps = pixel(vec![position(0), psg1[0].clone()], Some(1));
    for (label, d) in draw_all(&Geometry::Mesh { ms: &ms, groups: 1 }, &ps) {
        assert_eq!(d.at(0, 7)[0], 7, "{label}: {d:?}");
        assert_eq!(d.at(7, 0)[0], 9, "{label}: {d:?}");
    }
}

/// A mesh program's packed 16-bit parameters name their second rows in the stage data:
/// parameter 0 packs rows 1 and 5, parameter 1 rows 2 and 4 (each row one f16 channel, the
/// second row from the next whole dword: `packed_layout`), so row 5 is dword 1 of
/// parameter 0.
#[test]
fn packed_mesh_parameters_take_the_second_rows_they_name() {
    let mut body = alloc(3, 1).to_vec();
    body.extend(positions(1, &FULL));
    body.extend(exp(12, 0xF, false, false, [1, 2, 3, 4]));
    body.extend(mov(7, 0x3C00)); // 1.0
    body.extend(mov(8, 0x4500)); // 5.0
    body.extend(mov(9, 0x4000)); // 2.0
    body.extend(mov(10, 0x4400)); // 4.0
    body.extend(exp(32, 0x3, false, false, [7, 8, 0, 0]));
    body.extend(exp(33, 0x3, false, false, [9, 10, 0, 0]));
    body.extend(primitive(6, 0, 1, 2, 0));
    let mut osg1 = vec![position(0)];
    // (Names of their own: two elements of one name fail the validator's PSV0 check.)
    for row in [1, 2, 4, 5] {
        osg1.push(element(&format!("ROW{row}_"), 0, 0, 9, row, 0, 1));
    }
    let packed = |row, param, row2| VsOutput { fp16: true, pack2: true, row2, ..super::render_tests::param(row, param) };
    let io = mesh_io(vec![packed(1, 0, 5), packed(2, 1, 4)], 32, 3, 1);
    // The console's rows are 16-bit floats (component type 6).
    let mut sig = container::signature(&osg1, false);
    for k in 1..osg1.len() {
        sig[8 + 32 * k + 16] = 6;
    }
    let mut code = LANE_IN_V0.to_vec();
    code.extend(&body);
    let mesh_state = super::shader::Mesh { max_vertices: 3, max_primitives: 1, topology: 2 };
    let psv = container::psv(&container::Psv {
        stage: 13,
        flag: true,
        inputs: &[],
        outputs: &osg1,
        prims: &[],
        mesh: Some((mesh_state, 0)),
        geometry: None,
        bindings: &[],
        threads: [32, 1, 1],
        wave_size: None,
    });
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: false,
        vgprs: 32,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ms(io),
        code: words(&code),
    };
    let psg1 = container::signature(&[], false);
    let ms = translate(&native, &[(b"OSG1", &sig), (b"PSG1", &psg1), (b"PSV0", &psv)]).expect("translate");
    for (row, want) in [(1, 1.0), (2, 2.0), (3, 4.0), (4, 5.0)] {
        let ps = pixel(osg1.clone(), Some(row));
        for (label, d) in draw_all(&Geometry::Mesh { ms: &ms, groups: 1 }, &ps) {
            assert_eq!(d.at_f32(3, 3)[0], want, "{label}: register {:?}", osg1[row].row);
        }
    }
}

/// A legacy geometry program behind a vertex program: the strip it emits is drawn (its
/// triangle with x negated: the top right corner, not the top left the vertex program
/// put it in), with the parameter its copy shader moves out of the ring.
#[test]
fn a_geometry_programs_strip_is_drawn_with_its_copy_shaders_outputs() {
    let mut body = positions(1, &[(-1.0, 1.0), (-1.0, -1.0), (0.0, 1.0)]);
    body.extend(per_lane(5, &[0.25f32.to_bits(); 3]));
    body.extend(exp(12, 0xF, false, true, [1, 2, 3, 4]));
    body.extend(exp(32, 0x1, false, false, [5, 0, 0, 0]));
    let vs_out = [position(0), generic(0, 1, 1)];
    let vs = vertex(&body, &vs_out, vec![param(1, 0)]).expect("translate");
    let gs_out = [position(0), generic(0, 1, 4)];
    let gs = geometry(&crate::geometry::tests::mirror_gs(), &vs_out, &gs_out).expect("translate");
    let ps = pixel(gs_out.to_vec(), Some(1));
    for (label, d) in draw_all(&Geometry::Vertices { vs: &vs, gs: Some(&gs.dxil), vertices: 3 }, &ps) {
        assert_eq!(d.at_f32(7, 0), [0.25, 0.0, 0.0, 1.0], "{label}");
        assert_eq!(d.at(0, 0), [0; 4], "{label}");
        assert_eq!(d.c_primitives, 1, "{label}");
    }
}

/// VINTRP `v_interp_p1_f32` (`op` 0: `vsrc` holds i), `_p2_` (1: j, added) or `_mov_`
/// (2: `vsrc` 2 takes P0, the provoking vertex's) of `attr.chan` into `vdst`.
const fn vintrp(op: u32, vdst: u8, attr: u8, chan: u8, vsrc: u8) -> u32 {
    0xC800_0000 | (vdst as u32) << 18 | op << 16 | (attr as u32) << 10 | (chan as u32) << 8 | vsrc as u32
}

/// A console pixel program whose inputs are `isg1`, attribute n in register `rows[n]`, i
/// and j in `v0` and `v1`: `body`, then `v2..=v5` to target 0.
fn console_pixel(isg1: &[SigElement], rows: &[u8], body: &[u32]) -> HostShader {
    let input = |(attr, &row): (usize, &u8)| crate::native::PsInput {
        usage: Usage::Generic,
        row,
        mask: 0xF,
        attr: attr as u8,
        flat: false,
        fp16: false,
        pack2: false,
        row2: row,
    };
    // s_mov_b32 m0, s0 (the prim mask); exp mrt0 v2, v3, v4, v5 done vm.
    let mut code = vec![0xBEFC_0300];
    code.extend_from_slice(body);
    code.extend([0xF800_180F, u32::from_le_bytes([2, 3, 4, 5])]);
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ps {
            inputs: rows.iter().enumerate().map(input).collect(),
            input_addr: 2,
            db_shader_control: 0,
            patches: Vec::new(),
        },
        code: words(&code),
    };
    let target = [element("SV_Target", 0, 16, 9, 0, 0, 4)];
    let (isg1, osg1) = (container::signature(isg1, true), container::signature(&target, false));
    translate(&native, &[(b"ISG1", &isg1), (b"OSG1", &osg1)]).expect("translate")
}

/// A first-lane read of a value every lane makes alike (a constant moved into a VGPR) is the
/// lane's own value, with no wave operation; one of an interpolated value or of the lane's
/// number reads its half's first lane (two lane reads: the host wave's first, the upper half's).
/// So is one of a lane read, alike only in the lane's half of a host wave of 64 (its console
/// wave): its own value, the half's, and only the lane read asks a lane.
#[test]
fn a_first_lane_read_of_a_value_alike_in_every_lane_reads_no_other_lane() {
    let isg1 = [position(0), element("TEXCOORD", 0, 0, 9, 1, 0, 4)];
    let reads = |made: &[u32]| {
        let mut body = vec![
            vop1(0x001, 6, 242),   // v_mov_b32 v6, 1.0
            vintrp(2, 7, 0, 0, 2), // v_interp_mov_f32 v7, p0, attr0.x
        ];
        body.extend(made);
        body.push(vop1(0x002, 1, 256 + 6)); // v_readfirstlane_b32 s1, v6
        body.extend((2..6).map(|v| vop1(0x001, v, 1))); // v_mov_b32 v2..v5, s1
        let ps = console_pixel(&isg1, &[1], &body);
        super::census::census(&ps.dxil).expect("a census").lane_reads
    };
    let interpolated = [vop1(0x001, 6, 256 + 7)]; // v_mov_b32 v6, v7
    let lane = [0xD765_0006, 0x0001_00C1]; // v_mbcnt_lo_u32_b32 v6, -1, 0
    let lane_read = [
        0xBE83_137E,       // s_ff1_i32_b32 s3, exec_lo
        0xD760_0002,       // v_readlane_b32 s2, v7, s3
        0x0000_0707,
        vop1(0x001, 6, 2), // v_mov_b32 v6, s2
    ];
    assert_eq!([&[][..], &interpolated, &lane, &lane_read].map(reads), [0, 2, 2, 1]);
}

/// The signature of [`wide_mesh`]: the position, then sixteen parameters of four
/// components in registers 1 to 16, floats but the first's (unsigned): 68 components a
/// vertex.
fn wide_outputs() -> Vec<SigElement> {
    let parameter = |row| element("TEXCOORD", row, 0, if row == 1 { 5 } else { 9 }, row, 0, 4);
    std::iter::once(position(0)).chain((1..=16).map(parameter)).collect()
}

/// A console mesh program of 128 lanes and as many vertices whose triangle covers the
/// target, with the outputs of [`wide_outputs`]: 34,816 bytes of outputs, past the host's
/// 32,768. Component c of register r holds `8 r + c` in every vertex, but x of register
/// 5: 2, 8 and 16 in vertices 0, 1 and 2.
fn wide_mesh() -> Result<HostShader, crate::ShaderError> {
    let mut body = alloc(3, 1).to_vec();
    body.extend(positions(1, &FULL));
    body.extend(exp(12, 0xF, false, false, [1, 2, 3, 4]));
    for row in 1..=16u8 {
        for c in 0..4 {
            body.extend(mov(5 + c, f32::from(8 * row + c).to_bits()));
        }
        if row == 5 {
            body.extend(per_lane(5, &[2f32, 8.0, 16.0].map(f32::to_bits)));
        }
        body.extend(exp(31 + row, 0xF, false, false, [5, 6, 7, 8]));
    }
    body.extend(primitive(9, 0, 1, 2, 0));
    let params = (1..=16).map(|row| param(row, row - 1)).collect();
    mesh(&body, mesh_io(params, 128, 128, 1), &wide_outputs(), &[], [128, 1, 1])
}

/// What [`super::kept`] gives for [`wide_mesh`]'s console container and `reads`.
fn wide_kept(reads: u128) -> u128 {
    super::kept(&container::build(&[(b"OSG1", &container::signature(&wide_outputs(), false))]), reads)
}

/// A mesh program whose outputs are past the host's cap, in a pipeline with a pixel
/// program that declares them all and reads four components of three: translated for
/// each other ([`super::feeding`]), the mesh program outputs its position and the read
/// components (the span of them in a register read with a gap), the pixel program
/// declares the same, both validate, their pipeline is made and the values arrive
/// unchanged.
#[test]
fn a_mesh_program_past_the_output_cap_outputs_what_its_pixel_program_reads() {
    let all = wide_outputs();
    // x: register 5's x interpolated; y: register 3's y; z, w: register 12's x and z.
    let body = [
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vintrp(2, 3, 1, 1, 2),
        vintrp(2, 4, 2, 0, 2),
        vintrp(2, 5, 2, 2, 2),
    ];
    let pixel_of = || console_pixel(&all, &[5, 3, 12], &body);
    let reads = super::pixel_reads(&pixel_of().dxil);
    assert_eq!(reads, 1 << 20 | 2 << 12 | 5 << 48, "{reads:#x}");
    let kept = wide_kept(reads);
    assert_eq!(kept, 1 << 20 | 2 << 12 | 7 << 48, "{kept:#x}");
    let ms = super::feeding(Some(kept), wide_mesh).expect("translate");
    let ps = super::feeding(Some(reads), pixel_of);
    assert_eq!(super::kept(&ms.dxil, u128::MAX), kept, "the mesh program's outputs");
    for (label, d) in draw_all(&Geometry::Mesh { ms: &ms, groups: 1 }, &ps) {
        assert_eq!(d.covered(), 64, "{label}: {:?}", d.pixels);
        // Pixel (0, 7), as for a vertex program's triangle: 2 + 6 * 0.03125 + 14 * 0.03125.
        let [x, y, z, w] = d.at_f32(0, 7);
        assert!((x - 2.625).abs() < 1e-3, "{label}: {x}");
        assert_eq!([y, z, w], [25.0, 96.0, 98.0], "{label}");
    }
}

/// Two pixel programs that read different outputs of one mesh program past the cap get
/// translations of it that differ, each drawing its own pixel program's values, and
/// neither makes a pipeline with the other's pixel program; without a pixel program's
/// reads the mesh program outputs its position alone, and draws.
#[test]
fn a_mesh_program_past_the_output_cap_is_translated_for_each_set_of_reads() {
    let all = wide_outputs();
    let pixel_of = |row: u8| {
        let body = [vintrp(2, 2, 0, 3, 2), mov(3, 0)[0], mov(3, 0)[1], mov(4, 0)[0], mov(4, 0)[1], mov(5, 0)[0], mov(5, 0)[1]];
        let ps = console_pixel(&all, &[row], &body);
        let reads = super::pixel_reads(&ps.dxil);
        assert_eq!(reads, 8 << (4 * row), "{reads:#x}");
        (super::feeding(Some(reads), || console_pixel(&all, &[row], &body)), wide_kept(reads))
    };
    let ((ps7, kept7), (ps16, kept16)) = (pixel_of(7), pixel_of(16));
    let ms7 = super::feeding(Some(kept7), wide_mesh).expect("translate");
    let ms16 = super::feeding(Some(kept16), wide_mesh).expect("translate");
    assert!(ms7.dxil != ms16.dxil, "one translation for both sets of reads");
    for (ms, ps, want) in [(&ms7, &ps7, 59.0), (&ms16, &ps16, 131.0)] {
        for (label, d) in draw_all(&Geometry::Mesh { ms, groups: 1 }, ps) {
            assert_eq!(d.at_f32(3, 3)[0], want, "{label}");
        }
    }
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let warp = device(true).expect("WARP");
    assert!(draw(&warp, &Geometry::Mesh { ms: &ms7, groups: 1 }, &ps16).is_err(), "register 16 is not output");
    drop(_one);
    let plain = wide_mesh().expect("translate");
    assert_eq!(super::kept(&plain.dxil, u128::MAX), 0);
    assert_eq!(plain.dxil, super::feeding(Some(0), wide_mesh).expect("translate").dxil);
    for (label, d) in draw_all(&Geometry::Mesh { ms: &plain, groups: 1 }, &pixel(vec![position(0)], None)) {
        assert_eq!(d.covered(), 64, "{label}");
    }
}

/// A mesh program whose outputs are past the cap even with only what its pixel program
/// reads is refused; one within the cap translates the same whatever is read of it.
#[test]
fn only_a_mesh_program_past_the_output_cap_is_translated_for_its_pixel_program() {
    let Err(e) = super::feeding(Some(wide_kept(u128::MAX)), wide_mesh) else { panic!("translated") };
    assert!(e.to_string().contains("mesh outputs past the host's 32 KiB"), "{e}");
    let narrow = || {
        let mut body = alloc(3, 1).to_vec();
        body.extend(positions(1, &FULL));
        body.extend(exp(12, 0xF, false, false, [1, 2, 3, 4]));
        body.extend(exp(32, 0xF, false, false, [1, 2, 3, 4]));
        body.extend(primitive(6, 0, 1, 2, 0));
        mesh(&body, mesh_io(vec![param(1, 0)], 128, 128, 1), &[position(0), generic(0, 1, 4)], &[], [128, 1, 1]).expect("translate")
    };
    assert_eq!(super::kept(&narrow().dxil, u128::MAX), 0xF0);
    assert_eq!(narrow().dxil, super::feeding(Some(0x10), narrow).dxil);
}
