//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`shaders::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::sync::atomic::AtomicU8;
use std::sync::{Arc, LazyLock, Mutex, OnceLock, RwLock};

use shaders::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::{Shader, Translated};
use crate::host::host;

#[cfg(test)]
#[path = "host_tests.rs"]
mod tests;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
}

// SAFETY: `inputs`'s `SemanticName` pointers reference the `CString` heap buffers owned by
// `names`; after construction the state is only read.
unsafe impl Send for GraphicsState {}
// SAFETY: as above.
unsafe impl Sync for GraphicsState {}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    if !(0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
    }
    for i in 0..count {
        if integer_format(targets.RTFormats[i]) {
            host.RenderTarget[i].BlendEnable = false.into();
        }
    }
    host
}

impl GraphicsState {

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers). Whether it took anything from it.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) -> bool {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return false;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => return false,
            }
        }
        true
    }

    /// Installs input layout elements directly from owned semantic names and
    /// `[semantic_index, format, input_slot, aligned_byte_offset, input_slot_class, instance_data_step_rate]`
    /// records (matching `read(12, ...)` without an intermediate copy).
    pub(crate) fn set_input_layout(
        &mut self,
        names: Vec<CString>,
        fields: impl IntoIterator<Item = [u32; 6]>,
    ) {
        self.names = names;
        self.inputs = self
            .names
            .iter()
            .zip(fields)
            .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: f[0],
                Format: DXGI_FORMAT(crate::resource::pc_format(f[1]) as i32),
                InputSlot: f[2],
                AlignedByteOffset: f[3],
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
                InstanceDataStepRate: f[5],
            })
            .collect();
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// its blob on disk and of the key a title pipeline has across runs.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                } else {
                    e.AlignedByteOffset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                // Saturating: a catalog record can name an offset near
                // u32::MAX, which wrapped (or panicked in debug) here.
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

fn intern_name(name: String) -> &'static str {
    static INTERNED: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);
    let mut g = INTERNED.lock().unwrap_or_else(|e| e.into_inner());
    let set = g.get_or_insert_with(HashSet::new);
    if let Some(&s) = set.get(name.as_str()) { return s; }
    let s: &'static str = Box::leak(name.into_boxed_str());
    set.insert(s);
    s
}

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    /// What a bind reads of the stage's program ([`Plan`]).
    pub(crate) plan: Plan,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Precompiled root-SRV binding plan (classifies ordinary vs special slots once).
    pub(crate) root_srv_ops: Box<[RootSrvOp]>,
    /// Root UAVs: one-view tables.
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// The program walks structures by the sites table
    /// (`shaders::emit::sites::listed`) and binds no host structure
    /// view: what `crate::rt::walks_bound` is told of at each bind.
    pub(crate) walks_listed: bool,
    /// Its replacement picks structures from the view heap
    /// (`crate::shader_replace::heap_structures`): each bind keeps what the
    /// heap's structure slots show (`crate::rt::heap_structures`).
    pub(crate) heap_structures: bool,
    /// The stage runs its program's quad mask variant (`Shader::quad_translated`).
    pub(crate) quad: bool,
    pub(crate) walks_program: Option<u16>,
    pub(crate) warned: AtomicU8,
    pub(crate) shader: Arc<Shader>,
}

/// What a bind of a stage reads of its program alone, laid out once when
/// the host pipeline is made (`crate::draw`'s `bind` and `table_lists`).
pub(crate) struct Plan {
    /// It reads its view tables through lists (`t<SLOT_TABLES>`).
    pub(crate) lists: bool,
    /// It reads title memory by address (`t<SLOT_MEMORY>`); it traces a
    /// host structure (a structure view's root SRV).
    pub(crate) memory: bool,
    pub(crate) structures: bool,
    /// The root SRV slots whose raw view's early bytes the shader adds
    /// (`USER_VIEW_BIAS`), one bit per slot.
    pub(crate) biased: [u64; 4],
    /// The user-data entry that holds structure view k's title address:
    /// (root parameter, dword).
    pub(crate) structure_user: [Option<(u8, u32)>; shaders::emit::sites::RTAS_VIEWS as usize],
    /// The table entry whose constants root SRV `SLOT_CONSTANT_VIEWS + k` views:
    /// (root parameter, dword, bytes read) (`HostShader::constant_views`).
    pub(crate) constant_views: Vec<(u8, u32, u32)>,
    /// The used-resource entries read through tables.
    pub(crate) table_used: Vec<shaders::UsedResource>,
    /// The tables whose user-data dword the stage reads or whose entries it
    /// names, by root parameter in order.
    pub(crate) tables: Vec<TablePlan>,
    /// Cached from `Translated` so `State::bind` never touches `Shader::translated()`'s `OnceLock`.
    pub(crate) stores: bool,
    pub(crate) stores_by_address: bool,
    pub(crate) has_half_views: bool,
    /// Precompiled evaluation plan for `user_data` (coalesced constant runs,
    /// paired view-slot/at lookups, and paired address halves).
    pub(crate) user_ops: Box<[UserOp]>,
    /// Whether any op in `user_ops` looks up a table placement in `scratch.starts`.
    pub(crate) needs_placements: bool,
}

/// One precompiled root-SRV binding operation for a [`Stage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RootSrvOp {
    Ordinary { slot: u8, param: u32, biased: bool },
    Memory { param: u32 },
    Tables { param: u32 },
    Strides { param: u32 },
    Shifts { param: u32 },
    Rtas { k: u32, param: u32 },
    ConstantView { table: u8, dword: u32, end: u32, param: u32 },
}

/// One precompiled operation for packing a stage's root-constant user-data block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UserOp {
    /// Copy `len` consecutive constant dwords from root `slot` starting at `src` into `values[dst..dst+len]`.
    ConstantRun { slot: u8, src: u32, dst: u8, len: u8 },
    /// Write table offset for `slot` into `values[dst]`.
    TableOffset { slot: u8, dst: u8 },
    /// Write one `USER_VIEW_SLOT` / `USER_VIEW_HOST_SLOT` / `USER_VIEW_AT` word.
    ListedWord { slot: u8, entry: u32, dst: u8, kind: u32 },
    /// Write two listed words for the same `(slot, entry)` with one placement lookup.
    ListedPair { slot: u8, entry: u32, dst_a: u8, kind_a: u32, dst_b: u8, kind_b: u32 },
    /// Write `USER_VIEW_BIAS` for `slot` into `values[dst]`.
    ViewBias { slot: u8, dst: u8 },
    /// Write low and high 32-bit halves of `USER_VIEW_ADDRESS` with one `descriptor::view` lookup.
    ViewAddressPair { slot: u8, dword: u32, dst_lo: u8, dst_hi: u8 },
    /// Write `USER_QUAD_MASK` into `values[dst]`.
    QuadMask { dst: u8 },
    /// Write `USER_MEMORY_BASE` into `values[dst]`.
    MemoryBase { dst: u8 },
    /// Fallback for rare/unpaired user-data entries.
    Generic(shaders::emit::UserData),
}

fn compile_user_ops(raw: &[shaders::emit::UserData]) -> (Box<[UserOp]>, bool) {
    use shaders::RootType;
    use shaders::emit::{
        USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_AT,
        USER_VIEW_BIAS, USER_VIEW_HOST_SLOT, USER_VIEW_SLOT, sites,
    };
    let is_listed = |k: u32| k == USER_VIEW_SLOT || k == USER_VIEW_HOST_SLOT || k == USER_VIEW_AT;
    let is_zero_other = |k: u32| {
        k == USER_GROUP_BASE || k.wrapping_sub(sites::USER_RTAS) < u32::from(sites::RTAS_VIEWS)
    };
    let mut ops = Vec::with_capacity(raw.len());
    let mut needs_placements = false;
    let mut written_mask = 0u64;
    let mut i = 0usize;
    while i < raw.len() {
        let u = raw[i];
        let dst = u.index as u8;
        match u.root {
            RootType::Constants => {
                let mut len = 1u8;
                while i + usize::from(len) < raw.len() && len < u8::MAX {
                    let next = raw[i + usize::from(len)];
                    if next.root == RootType::Constants
                        && next.slot == u.slot
                        && next.dword == u.dword.wrapping_add(u32::from(len))
                        && next.index == u.index + u32::from(len)
                    {
                        len += 1;
                    } else {
                        break;
                    }
                }
                for k in 0..len {
                    let idx = dst.wrapping_add(k);
                    if idx < 64 {
                        written_mask |= 1u64 << idx;
                    }
                }
                ops.push(UserOp::ConstantRun { slot: u.slot, src: u.dword, dst, len });
                i += usize::from(len);
                continue;
            }
            RootType::Table => {
                needs_placements = true;
                if dst < 64 {
                    written_mask |= 1u64 << dst;
                }
                ops.push(UserOp::TableOffset { slot: u.slot, dst });
            }
            RootType::Other(USER_VIEW_BIAS) => {
                if dst < 64 {
                    written_mask |= 1u64 << dst;
                }
                ops.push(UserOp::ViewBias { slot: u.slot, dst });
            }
            RootType::Other(USER_QUAD_MASK) => {
                if dst < 64 {
                    written_mask |= 1u64 << dst;
                }
                ops.push(UserOp::QuadMask { dst });
            }
            RootType::Other(USER_MEMORY_BASE) => {
                if dst < 64 {
                    written_mask |= 1u64 << dst;
                }
                ops.push(UserOp::MemoryBase { dst });
            }
            RootType::Other(k) if is_zero_other(k) => {
                // `values` is zero-initialized; skip if this dst has not been written yet.
                if dst < 64 && (written_mask & (1u64 << dst)) != 0 {
                    ops.push(UserOp::Generic(u));
                }
            }
            RootType::Other(k) if is_listed(k) => {
                needs_placements = true;
                let entry = u.dword / 8;
                if i + 1 < raw.len()
                    && let RootType::Other(k2) = raw[i + 1].root
                    && is_listed(k2)
                    && raw[i + 1].slot == u.slot
                    && raw[i + 1].dword / 8 == entry
                    && raw[i + 1].index != u.index
                {
                    let dst_b = raw[i + 1].index as u8;
                    if dst < 64 {
                        written_mask |= 1u64 << dst;
                    }
                    if dst_b < 64 {
                        written_mask |= 1u64 << dst_b;
                    }
                    ops.push(UserOp::ListedPair {
                        slot: u.slot,
                        entry,
                        dst_a: dst,
                        kind_a: k,
                        dst_b,
                        kind_b: k2,
                    });
                    i += 2;
                    continue;
                }
                if dst < 64 {
                    written_mask |= 1u64 << dst;
                }
                ops.push(UserOp::ListedWord { slot: u.slot, entry, dst, kind: k });
            }
            RootType::Other(USER_VIEW_ADDRESS) => {
                if i + 1 < raw.len()
                    && raw[i + 1].root == RootType::Other(USER_VIEW_ADDRESS + 1)
                    && raw[i + 1].slot == u.slot
                    && raw[i + 1].dword == u.dword
                    && raw[i + 1].index != u.index
                {
                    let dst_hi = raw[i + 1].index as u8;
                    if dst < 64 {
                        written_mask |= 1u64 << dst;
                    }
                    if dst_hi < 64 {
                        written_mask |= 1u64 << dst_hi;
                    }
                    ops.push(UserOp::ViewAddressPair {
                        slot: u.slot,
                        dword: u.dword,
                        dst_lo: dst,
                        dst_hi,
                    });
                    i += 2;
                    continue;
                }
                if dst < 64 {
                    written_mask |= 1u64 << dst;
                }
                ops.push(UserOp::Generic(u));
            }
            _ => {
                if dst < 64 {
                    written_mask |= 1u64 << dst;
                }
                ops.push(UserOp::Generic(u));
            }
        }
        i += 1;
    }
    (ops.into_boxed_slice(), needs_placements)
}

/// One table of a [`Plan`].
pub(crate) struct TablePlan {
    pub(crate) slot: u8,
    /// Its used-resource entries.
    pub(crate) used: Vec<shaders::UsedResource>,
    /// The kind the stage names entry k as (its first used-resource entry
    /// there), for k up to the highest entry it names.
    pub(crate) named: Vec<Option<shaders::ResourceType>>,
    /// The entries it names, a bit each (entry k: bit k % 64 of word
    /// k / 64): what a bind tests a list's owed entries against.
    pub(crate) named_bits: Vec<u64>,
    /// The views it picks by a root constant (`root_indexed_views`).
    pub(crate) indexed: Vec<shaders::resource::RootIndexedView>,
    /// The entries the shader moves halves through (`half_views`), in order,
    /// each once; and their dwords as the shader gives them.
    pub(crate) halves: Vec<u32>,
    pub(crate) half_dwords: Vec<u32>,
    /// The entries whose dword the shader takes as a view's slot alone
    /// (`slot_views`), as bits (entry k is bit k % 64 of word k / 64);
    /// `every_slot`: every entry of the table. At the others a buffer
    /// view's bytes may be named by their place.
    pub(crate) slot_bits: Vec<u64>,
    pub(crate) every_slot: bool,
    /// True when the table has no root-indexed picks or half-view twins, so an
    /// unchanged standing `Built` with `owed == 0` can be placed directly.
    pub(crate) simple_stand: bool,
}

impl Plan {
    fn of(t: &Translated) -> Plan {
        use shaders::RootType;
        use shaders::emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites};
        let host = &t.host;
        let mut biased = [0u64; 4];
        for u in host.user_data.iter().filter(|u| u.root == RootType::Other(USER_VIEW_BIAS)) {
            biased[usize::from(u.slot / 64)] |= 1 << (u.slot % 64);
        }
        let mut structure_user = [None; sites::RTAS_VIEWS as usize];
        for (k, user) in structure_user.iter_mut().enumerate() {
            *user = host
                .user_data
                .iter()
                .find(|u| u.root == RootType::Other(sites::USER_RTAS + k as u32))
                .map(|u| (u.slot, u.dword));
        }
        let table_used: Vec<_> = t.used.iter().filter(|u| u.root == RootType::Table).copied().collect();
        let mut slots: Vec<u8> = host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(table_used.iter().map(|u| u.slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let tables = slots
            .into_iter()
            .map(|slot| {
                let used: Vec<_> = table_used.iter().filter(|u| u.slot == slot).copied().collect();
                let mut named = Vec::new();
                for u in &used {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(u.kind);
                }
                let mut named_bits = vec![0u64; named.len().div_ceil(64)];
                for (k, _) in named.iter().enumerate().filter(|(_, kind)| kind.is_some()) {
                    named_bits[k / 64] |= 1 << (k % 64);
                }
                let half_dwords: Vec<u32> = host.half_views.iter().filter(|h| h.0 == slot).map(|h| h.1).collect();
                let mut halves: Vec<u32> = half_dwords.iter().map(|d| d / 8).collect();
                halves.sort_unstable();
                halves.dedup();
                let indexed: Vec<_> = host.root_indexed_views.iter().filter(|v| v.table_slot == slot).copied().collect();
                let simple_stand = indexed.is_empty() && half_dwords.is_empty() && halves.is_empty();
                TablePlan {
                    slot,
                    used,
                    named,
                    named_bits,
                    indexed,
                    halves,
                    half_dwords,
                    slot_bits: {
                        let mut bits = Vec::new();
                        for v in host.slot_views.iter().filter(|v| v.0 == slot && v.1 != shaders::emit::EVERY_ENTRY) {
                            let at = v.1 as usize / 64;
                            if bits.len() <= at {
                                bits.resize(at + 1, 0u64);
                            }
                            bits[at] |= 1 << (v.1 % 64);
                        }
                        bits
                    },
                    every_slot: host.slot_views.contains(&(slot, shaders::emit::EVERY_ENTRY)),
                    simple_stand,
                }
            })
            .collect();
        let (user_ops, needs_placements) = compile_user_ops(&host.user_data);
        Plan {
            lists: host.root_srvs.contains(&SLOT_TABLES),
            memory: host.root_srvs.contains(&SLOT_MEMORY),
            structures: host.root_srvs.iter().any(|&s| sites::is_rtas_slot(s)),
            biased,
            structure_user,
            constant_views: host.constant_views.clone(),
            table_used,
            tables,
            stores: t.stores,
            stores_by_address: t.stores_by_address,
            has_half_views: !host.half_views.is_empty(),
            user_ops,
            needs_placements,
        }
    }

    /// Whether the shader adds the early bytes of root SRV `slot`'s raw view.
    pub(crate) fn biased(&self, slot: u8) -> bool {
        self.biased[usize::from(slot / 64)] & 1 << (slot % 64) != 0
    }
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        if self.quad { self.shader.quad_translated() } else { self.shader.translated() }
            .expect("host pipelines are made from translated shaders")
    }
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// Precomputed `(root_param, dword_index)` for `shaders::emit::USER_GROUP_BASE`
    /// on compute pipelines (avoids scanning `user_data` on every dispatch).
    pub(crate) group_base: Option<(u32, u32)>,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`shaders::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// Its shaders, interned once per unique pipeline for slow-submission reports.
    pub(crate) name: &'static str,
    /// Its programs' work counts, with the profiler on (`crate::host::work`).
    pub(crate) work: std::sync::OnceLock<&'static crate::host::work::Entry>,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[allow(dead_code)]
    pub(crate) state: String,
    /// The title's sample count and sample mask for it (1 and all enabled for
    /// compute): what the quad sample mask is compared with
    /// (`crate::draw::State::quad_class`).
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    /// A quad mask variant (`super::quad_pipeline`) of a title pipeline with
    /// no pixel stage, which it was given (`super::quad_mask_stage`).
    pub(crate) quad_stage: bool,
}

/// How [`with_rect_fallback`] ended.
#[derive(Debug)]
enum Fallback<T> {
    /// Made, with the rectangle geometry stage if the `bool`.
    Made(T, bool),
    /// Its blob is on disk: not made now (`super::blobs::unless_on_disk`),
    /// and not refused.
    PassedOver,
    /// The host refused it.
    Refused(windows::core::Error),
}

/// A graphics pipeline by `make(with_gs)`: with the rectangle geometry
/// stage if `gs`, once more without it (after `retrying`) if the host
/// refused that. A creation `passed_over` says was passed over, the first
/// or the one without the geometry stage, is neither tried again nor
/// refused.
fn with_rect_fallback<T>(
    gs: bool,
    mut make: impl FnMut(bool) -> windows::core::Result<T>,
    passed_over: impl Fn() -> bool,
    retrying: impl FnOnce(),
) -> Fallback<T> {
    let made = make(gs);
    if made.is_err() && passed_over() {
        return Fallback::PassedOver;
    }
    let (made, gs) = match made {
        Err(_) if gs => {
            retrying();
            (make(false), false)
        }
        made => (made, gs),
    };
    match made {
        Ok(pso) => Fallback::Made(pso, gs),
        Err(_) if passed_over() => Fallback::PassedOver,
        Err(e) => Fallback::Refused(e),
    }
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "host pipeline: none for this pipeline, {reason}");
    }
    None
}

/// The stages of a host pipeline for `shaders` (drawing `rectangles`), each with its root
/// parameters' visibility and whether it runs its program's quad mask variant (`quad`, with
/// `quad_stage` the variant's pixel stage where the pipeline has none): the vertex or mesh
/// stage first, then the pixel stage, a geometry stage last. Else why there is none.
/// Whether the host gives root view `slot` of `kind` as a one-view table: the title's root
/// UAVs, a view of the buffer's host copy whose size bounds the shader's writes, and our table
/// lists (`SLOT_TABLES`), which the view of the scratch chunk bounds. Everything else is a root
/// descriptor: the title's root SRVs and constant views, at their bytes in the host copy
/// (`crate::draw`), and ours (the tables of strides and of raw view shifts, the directory of
/// title memory by address and its fault notes, ray tracing's).
fn tabled(kind: D3D12_ROOT_PARAMETER_TYPE, slot: u8) -> bool {
    if kind == D3D12_ROOT_PARAMETER_TYPE_UAV {
        !(slot == shaders::emit::SLOT_FAULTS
            || slot == shaders::emit::sites::SLOT_RT_COUNTS
            || crate::rt::is_positions_slot(slot))
    } else {
        kind == D3D12_ROOT_PARAMETER_TYPE_SRV && slot == shaders::emit::SLOT_TABLES
    }
}

/// The dwords of the root signature a stage with interface `t` takes alone: its user data, one
/// per one-view table ([`tabled`]) and two per root descriptor. D3D12 refuses a root signature
/// past 64 for the whole pipeline.
pub(crate) fn root_dwords(t: &shaders::emit::HostShader) -> u32 {
    use D3D12_ROOT_PARAMETER_TYPE_CBV as CBV;
    let views = |slots: &[u8], kind| slots.iter().map(|&s| if tabled(kind, s) { 1 } else { 2 }).sum::<u32>();
    t.user_data_dwords()
        + views(&t.root_cbvs, CBV)
        + views(&t.root_srvs, D3D12_ROOT_PARAMETER_TYPE_SRV)
        + views(&t.root_uavs, D3D12_ROOT_PARAMETER_TYPE_UAV)
}

fn stages<'s>(
    shaders: &'s [Arc<Shader>],
    rectangles: bool,
    quad: bool,
    quad_stage: Option<&'s Arc<Shader>>,
) -> Result<Vec<(&'s Arc<Shader>, D3D12_SHADER_VISIBILITY, bool)>, &'static str> {
    let find = |stage| shaders.iter().find(|s| s.stage == stage);
    if let [cs] = shaders
        && cs.stage == "compute"
    {
        if quad {
            return Err("a quad mask variant of a compute pipeline");
        }
        return Ok(vec![(cs, D3D12_SHADER_VISIBILITY_ALL, false)]);
    }
    if shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh" | "geometry")) {
        return Err("only vertex, mesh, geometry, pixel and compute stages are translated");
    }
    let (mesh, geometry) = (find("mesh"), find("geometry"));
    if geometry.is_some() && (mesh.is_some() || rectangles) {
        return Err("a geometry stage with a mesh shader or rectangles");
    }
    let mut stages = vec![match (mesh, find("vertex")) {
        (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH, false),
        (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX, false),
        (None, None) => return Err("no vertex or mesh shader"),
    }];
    stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, quad)));
    stages.extend(quad_stage.map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, false)));
    stages.extend(geometry.map(|gs| (gs, D3D12_SHADER_VISIBILITY_GEOMETRY, false)));
    Ok(stages)
}

impl HostPipeline {
    fn base(pso: ID3D12PipelineState, root: ID3D12RootSignature, stages: Vec<Stage>, name: &'static str) -> Self {
        Self {
            compute: false, group_base: None, mesh: false, pso, root, stages, name,
            work: Default::default(), slots: 0, inputs: Vec::new(), rects: false,
            state: String::new(), samples: 1, sample_mask: u32::MAX, quad_stage: false,
        }
    }

    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader. With `quad`, the quad mask
    /// variant of the graphics one (`super::quad_pipeline`).
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> Option<HostPipeline> {
        let pso_name = intern_name(format!("{shaders:?}"));
        super::blobs::label(pso_name.to_owned());
        let linked = super::linked(shaders, quad);
        let shaders = &linked[..];
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let (mesh, geometry) = (find("mesh"), find("geometry"));
        // The variant's pixel stage where the pipeline has none.
        let quad_stage = match (quad, find("pixel"), mesh.or(find("vertex"))) {
            (true, None, Some(first)) => Some(super::quad_mask_stage(first)?),
            _ => None,
        };
        let rectangles = g.is_some_and(|g| g.topology.0 == RECTANGLES);
        let stages = match stages(shaders, rectangles, quad, quad_stage.as_ref()) {
            Ok(stages) => stages,
            Err(reason) => return refuse(reason, shaders),
        };
        let compute = (stages[0].1 == D3D12_SHADER_VISIBILITY_ALL).then_some(stages[0].0);
        if mesh.is_some() && !host()?.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        fn translation(s: &Shader, quad: bool) -> Option<&Translated> {
            if quad { s.quad_translated() } else { s.translated() }
        }
        for &(s, _, quad) in &stages {
            translation(s, quad)?;
        }
        let host = host()?;

        // The root signature the translated shaders' bindings define.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        // The ranges table parameters point at, alive until the root
        // signature is made.
        let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
        let mut samplers = Vec::new();
        let mut bound = Vec::new();
        // Where the driver keeps the static samplers (`super::samplers`).
        let mut places = Vec::new();
        for &(shader, visibility, quad) in &stages {
            let translated = translation(shader, quad)?;
            let t = &translated.host;
            let hash_u64 = u64::from_str_radix(&shader.hash, 16).ok();
            let mut stage = Stage {
                plan: Plan::of(translated),
                user_data: None,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_srv_ops: Box::new([]),
                root_uavs: Vec::new(),
                walks_listed: !t.root_srvs.iter().any(|&s| shaders::emit::sites::is_rtas_slot(s))
                    && hash_u64.is_some_and(shaders::emit::sites::listed),
                heap_structures: crate::shader_replace::heap_structures(&shader.hash),
                quad,
                walks_program: hash_u64.and_then(shaders::emit::sites::program).map(|k| k as u16),
                warned: AtomicU8::new(0),
                shader: shader.clone(),
            };
            let dwords = t.user_data_dwords();
            if dwords > 0 {
                stage.user_data = Some((params.len() as u32, dwords));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: USER_DATA_SPACE,
                            Num32BitValues: dwords,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            for (slots, kind, out) in [
                (
                    &t.root_cbvs,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    &mut stage.root_cbvs,
                ),
                (
                    &t.root_srvs,
                    D3D12_ROOT_PARAMETER_TYPE_SRV,
                    &mut stage.root_srvs,
                ),
                (
                    &t.root_uavs,
                    D3D12_ROOT_PARAMETER_TYPE_UAV,
                    &mut stage.root_uavs,
                ),
            ] {
                for &slot in slots {
                    let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                    if tabled(kind, slot) {
                        ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                            RangeType: if uav {
                                D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                            } else {
                                D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                            },
                            NumDescriptors: 1,
                            BaseShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                            OffsetInDescriptorsFromTableStart: 0,
                        }));
                        let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                        out.push((slot, params.len() as u32));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                    NumDescriptorRanges: 1,
                                    pDescriptorRanges: range,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                        continue;
                    }
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            stage.root_srv_ops = stage
                .root_srvs
                .iter()
                .filter_map(|&(slot, param)| {
                    if slot < shaders::emit::SLOT_CONSTANT_VIEWS {
                        Some(RootSrvOp::Ordinary { slot, param, biased: stage.plan.biased(slot) })
                    } else {
                        match slot {
                            shaders::emit::SLOT_MEMORY => Some(RootSrvOp::Memory { param }),
                            shaders::emit::SLOT_TABLES => Some(RootSrvOp::Tables { param }),
                            shaders::emit::SLOT_STRIDES => Some(RootSrvOp::Strides { param }),
                            shaders::emit::SLOT_SHIFTS => Some(RootSrvOp::Shifts { param }),
                            s if shaders::emit::sites::is_rtas_slot(s) => {
                                Some(RootSrvOp::Rtas { k: u32::from(s - shaders::emit::sites::SLOT_RTAS), param })
                            }
                            s => s
                                .checked_sub(shaders::emit::SLOT_CONSTANT_VIEWS)
                                .and_then(|k| stage.plan.constant_views.get(usize::from(k)))
                                .map(|&(table, dword, end)| RootSrvOp::ConstantView { table, dword, end, param }),
                        }
                    }
                })
                .collect();
            places.extend(super::samplers::places(&host.device, &t.static_samplers));
            for (n, s) in t.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(s.filter as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: s.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }
            bound.push(stage);
        }
        let (root, root_bytes) = match root_signature(&host.device, &params, &samplers, compute.is_some()) {
            Ok(root) => root,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                return None;
            }
        };
        // Only names the cached blobs from here on.
        let root_blob_owned;
        let root_blob: &[u8] = if places.is_empty() {
            &root_bytes
        } else {
            let mut v = Vec::with_capacity(root_bytes.len() + places.len());
            v.extend_from_slice(&root_bytes);
            v.extend_from_slice(&places);
            root_blob_owned = v;
            &root_blob_owned
        };
        let stage_dxil: Vec<Option<Arc<[u8]>>> = stages.iter().map(|&(s, _, quad)| s.dxil(quad)).collect();
        let code = |i: usize| {
            stage_dxil.get(i).and_then(|d| d.as_deref()).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |b| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: b.as_ptr().cast(),
                    BytecodeLength: b.len(),
                },
            )
        };
        // The same code as bytes for the pipeline's name on disk, borrowed
        // (a stage's DXIL runs to hundreds of kilobytes).
        let dxil = |i: usize| stage_dxil.get(i).and_then(|d| d.as_deref()).unwrap_or(&[]);
        // The pixel stage (if any) follows the first; a geometry stage comes last.
        let ps = stages.iter().position(|s| s.1 == D3D12_SHADER_VISIBILITY_PIXEL).unwrap_or(usize::MAX);
        let gs = if geometry.is_some() { stages.len() - 1 } else { usize::MAX };
        if compute.is_some() {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::blobs::name("compute", root_blob, &[dxil(0)], "");
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let made = super::blobs::pipeline(
                &name,
                "compute",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    host.device.CreateComputePipelineState(&*with_cached(&desc, cached, |d, c| d.CachedPSO = c))
                },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::trace!(?shaders, "host pipeline: made");
            crate::host::name(&pso, || pso_name.to_owned());
            let group_base = bound.first().and_then(|stage| {
                let (param, _) = stage.user_data?;
                let base = shaders::RootType::Other(shaders::emit::USER_GROUP_BASE);
                let word = stage.translated().host.user_data.iter().find(|u| u.root == base)?;
                Some((param, word.index))
            });
            return Some(HostPipeline { compute: true, group_base, ..Self::base(pso, root, bound, pso_name) });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "depth bounds test: a pipeline enables it and the host GPU does not support it, its draws pass \
                         at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        // The variant's sample mask: all enabled, the quad mask in its place.
        let sample_mask = if quad { u32::MAX } else { g.sample_mask };
        let mut state = g.describe();
        if quad {
            state.push_str(" quad mask");
        }
        if mesh.is_some() {
            // "triangles": the stream names its topology (`mesh_pipeline`).
            let name = super::blobs::name("mesh triangles", root_blob, &[dxil(0), dxil(1)], &state);
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let pso = match mesh_pipeline(&host.device, &root, code(0), code(1), g, sample_mask, depth_bounds, &name) {
                Ok(pso) => pso,
                // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
                Err(_) if super::blobs::passed_over() => return None,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::trace!(?shaders, "host mesh pipeline: made");
            crate::host::name(&pso, || pso_name.to_owned());
            return Some(HostPipeline {
                mesh: true,
                samples: g.samples.Count.max(1),
                sample_mask: g.sample_mask,
                quad_stage: quad_stage.is_some(),
                ..Self::base(pso, root, bound, pso_name)
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES {
            let vs = stage_dxil.first().and_then(|d| d.as_deref())?;
            let ps_dxil = stage_dxil.get(ps).and_then(|d| d.as_deref());
            match shaders::emit::rect_list_gs(vs, ps_dxil) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "rectangle geometry stage: not made, the draws fall back"),
            }
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(ps),
            GS: rect_gs.as_ref().map_or(code(gs), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        // A pipeline with the geometry stage has a name of its own on
        // disk; the others keep theirs.
        let name = |rect_gs: Option<&Vec<u8>>| match rect_gs {
            Some(r) => super::blobs::name("graphics rectangles", root_blob, &[dxil(0), dxil(ps), &r[..]], &state),
            None if geometry.is_some() => {
                super::blobs::name("graphics geometry", root_blob, &[dxil(0), dxil(ps), dxil(gs)], &state)
            }
            None => super::blobs::name("graphics", root_blob, &[dxil(0), dxil(ps)], &state),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
            }
            super::blobs::pipeline(
                name,
                "graphics",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    host.device.CreateGraphicsPipelineState(&*with_cached(desc, cached, |d, c| d.CachedPSO = c))
                },
            )
        };
        // Before the host compiles it: a crash in the driver's compiler
        // leaves this line without the "made" line after it.
        tracing::trace!(?shaders, "host pipeline: creating");
        let made = with_rect_fallback(
            rect_gs.is_some(),
            |with_gs| {
                if !with_gs {
                    desc.GS = D3D12_SHADER_BYTECODE::default();
                }
                make(&desc, &name(rect_gs.as_ref().filter(|_| with_gs)))
            },
            super::blobs::passed_over,
            || {
                tracing::warn!(?shaders, "host pipeline: refused with the rectangle geometry stage, made again without it");
                host.log_messages();
            },
        );
        let pso = match made {
            Fallback::Made(pso, with_gs) => {
                if !with_gs {
                    rect_gs = None;
                }
                pso
            }
            // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
            Fallback::PassedOver => return None,
            Fallback::Refused(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                host.log_messages();
                return None;
            }
        };
        tracing::trace!(?shaders, "host pipeline: made");
        crate::host::name(&pso, || pso_name.to_owned());
        tracing::trace!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host pipeline: graphics state"
        );
        Some(HostPipeline {
            slots: g.slots(),
            inputs: g.elements(),
            rects: rect_gs.is_some(),
            samples: g.samples.Count.max(1),
            sample_mask: g.sample_mask,
            quad_stage: quad_stage.is_some(),
            state: {
                let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                    format!(
                        "fail {} depth-fail {} pass {} func {}",
                        f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                    )
                };
                let bounds = if depth_bounds { " bounds true" } else { "" };
                format!(
                    "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                    d.DepthEnable.as_bool(),
                    d.DepthWriteMask.0,
                    d.DepthFunc.0,
                    d.StencilEnable.as_bool(),
                    d.StencilReadMask,
                    d.StencilWriteMask,
                    face(&d.FrontFace),
                    face(&d.BackFace),
                    r.CullMode.0,
                    r.FrontCounterClockwise.as_bool(),
                    b.BlendEnable.as_bool(),
                    b.SrcBlend.0,
                    b.DestBlend.0,
                    b.BlendOp.0,
                    b.RenderTargetWriteMask
                )
            },
            ..Self::base(pso, root, bound, pso_name)
        })
    }
}

/// The host's cached pipeline in `cached` (none: an empty one), as a
/// description or a stream gives it at creation (`pipeline::blobs`).
fn cached_pso(cached: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    cached.map_or(D3D12_CACHED_PIPELINE_STATE::default(), |bytes| D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: bytes.as_ptr().cast(),
        CachedBlobSizeInBytes: bytes.len(),
    })
}

/// A copy of `desc` with `cached` set in it by `set` (`pipeline::blobs`).
/// Bit for bit, and never dropped: the description's root signature is a
/// borrowed pointer that neither copy releases.
fn with_cached<D>(
    desc: &D,
    cached: Option<&[u8]>,
    set: impl FnOnce(&mut D, D3D12_CACHED_PIPELINE_STATE),
) -> std::mem::ManuallyDrop<D> {
    // SAFETY: a plain description; the copy is never dropped (above).
    let mut copy = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(desc) });
    set(&mut copy, cached_pso(cached));
    copy
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
    kind: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    /// The stream with a cached pipeline after its subobjects
    /// (`pipeline::blobs`).
    #[repr(C)]
    struct Cached<S> {
        stream: std::mem::ManuallyDrop<S>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let cast;
    let device = match device2(device) {
        Some(device) => device,
        None => {
            cast = device.cast::<ID3D12Device2>()?;
            &cast
        }
    };
    super::blobs::pipeline(
        name,
        kind,
        |cached| match cached {
            // SAFETY: the stream holds whole subobjects pointing at live data.
            None => unsafe { device.CreatePipelineState(&desc) },
            Some(_) => {
                let mut with = Cached {
                    // SAFETY: subobjects of plain data and borrowed
                    // pointers, copied bit for bit and never dropped.
                    stream: std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*stream) }),
                    cached: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cached_pso(cached)),
                };
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    SizeInBytes: size_of::<Cached<S>>(),
                    pPipelineStateSubobjectStream: std::ptr::from_mut(&mut with).cast(),
                };
                // SAFETY: as above; the cached blob outlives the call.
                unsafe { device.CreatePipelineState(&desc) }
            }
        },
    )
}

/// The host device's `ID3D12Device2`, asked of it once rather than at each
/// stream pipeline (mesh pipelines and those with the depth bounds test).
/// Shared between threads: D3D12 devices are free-threaded (as `make`'s
/// `Pending` relies on), and the binding marks the interface `Send + Sync`.
struct Device2(ID3D12Device2);

/// The `ID3D12Device2` of `device` if it is the device the first stream
/// pipeline was made on and has one; `None` for any other (a test's second
/// device), whose caller asks it afresh. The kept interface holds a
/// reference on that device, so its address is never reused by another.
fn device2(device: &ID3D12Device) -> Option<&'static ID3D12Device2> {
    use windows::core::Interface;
    static DEVICE2: OnceLock<(usize, Option<Device2>)> = OnceLock::new();
    let raw = device.as_raw() as usize;
    let (saved, device2) = DEVICE2.get_or_init(|| (raw, device.cast::<ID3D12Device2>().ok().map(Device2)));
    if *saved == raw { device2.as_ref().map(|d| &d.0) } else { None }
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name, "graphics")
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name, "graphics")
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader but the debug layer wants to agree with the shader (1323).
/// The translation makes triangle mesh shaders only (`mesh_prologue`
/// refuses others).
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    sample_mask: u32,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let build = |depth: Sub<_>| {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    };
    if depth_bounds {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    } else {
        build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth))
    }
}

/// Encodes `(params, samplers, compute)` losslessly into `out` so identical
/// root-signature descriptions hit the cache before calling
/// `D3D12SerializeVersionedRootSignature`.
fn encode_root_key(
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
    out: &mut Vec<u32>,
) {
    out.clear();
    out.push(u32::from(compute));
    out.push(params.len() as u32);
    out.push(samplers.len() as u32);
    for p in params {
        out.push(p.ParameterType.0 as u32);
        out.push(p.ShaderVisibility.0 as u32);
        // SAFETY: `p.ParameterType` selects the active union field of `p.Anonymous`.
        unsafe {
            match p.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                    let t = p.Anonymous.DescriptorTable;
                    out.push(t.NumDescriptorRanges);
                    if t.NumDescriptorRanges > 0 && !t.pDescriptorRanges.is_null() {
                        let ranges = std::slice::from_raw_parts(
                            t.pDescriptorRanges,
                            t.NumDescriptorRanges as usize,
                        );
                        for r in ranges {
                            out.push(r.RangeType.0 as u32);
                            out.push(r.NumDescriptors);
                            out.push(r.BaseShaderRegister);
                            out.push(r.RegisterSpace);
                            out.push(r.Flags.0 as u32);
                            out.push(r.OffsetInDescriptorsFromTableStart);
                        }
                    }
                }
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                    let c = p.Anonymous.Constants;
                    out.push(c.ShaderRegister);
                    out.push(c.RegisterSpace);
                    out.push(c.Num32BitValues);
                }
                _ => {
                    let d = p.Anonymous.Descriptor;
                    out.push(d.ShaderRegister);
                    out.push(d.RegisterSpace);
                    out.push(d.Flags.0 as u32);
                }
            }
        }
    }
    for s in samplers {
        out.push(s.Filter.0 as u32);
        out.push(s.AddressU.0 as u32);
        out.push(s.AddressV.0 as u32);
        out.push(s.AddressW.0 as u32);
        out.push(s.MipLODBias.to_bits());
        out.push(s.MaxAnisotropy);
        out.push(s.ComparisonFunc.0 as u32);
        out.push(s.BorderColor.0 as u32);
        out.push(s.MinLOD.to_bits());
        out.push(s.MaxLOD.to_bits());
        out.push(s.ShaderRegister);
        out.push(s.RegisterSpace);
        out.push(s.ShaderVisibility.0 as u32);
    }
}

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<(ID3D12RootSignature, Arc<[u8]>)> {
    use windows::core::Interface;
    type RootsByDesc = HashMap<usize, HashMap<Vec<u32>, (SharedRoot, Arc<[u8]>)>>;
    static ROOT_BY_DESC: LazyLock<RwLock<RootsByDesc>> = LazyLock::new(Default::default);
    thread_local! {
        static KEY_SCRATCH: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let raw = device.as_raw() as usize;
    let key = KEY_SCRATCH.with(|scratch| {
        let mut key = scratch.borrow_mut();
        encode_root_key(params, samplers, compute, &mut key);
        if let Some((root, bytes)) = ROOT_BY_DESC
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&raw)
            .and_then(|roots| roots.get(key.as_slice()))
        {
            return Ok((root.0.clone(), Arc::clone(bytes)));
        }
        Err(key.clone())
    });
    let key = match key {
        Ok(hit) => return Ok(hit),
        Err(key) => key,
    };
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    let (root, bytes) = unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("host root signature: not serialized: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        (cached_root(device, bytes)?, Arc::<[u8]>::from(bytes))
    };
    let mut roots = ROOT_BY_DESC.write().unwrap_or_else(|e| e.into_inner());
    let (kept_root, kept_bytes) = roots
        .entry(raw)
        .or_default()
        .entry(key)
        .or_insert_with(|| (SharedRoot(root), bytes));
    Ok((kept_root.0.clone(), Arc::clone(kept_bytes)))
}

/// A root signature shared by every host pipeline whose serialized root
/// signature is the same. Made once, never changed after, and only read:
/// D3D12 root signatures are free-threaded immutable objects (as `make`'s
/// `Pending` relies on), and the binding marks the interface `Send + Sync`.
struct SharedRoot(ID3D12RootSignature);

/// The root signature `device` makes of the serialized `bytes`, made once
/// per device and bytes: many title pipelines translate to the same few
/// root signatures, and the host makes each anew otherwise. A failure is
/// not kept. Keyed by the device's address as well, so a second device (a
/// test's) never gets the first one's; the host itself makes one device for
/// the run (`crate::host::host`).
///
/// Keying by the raw address is sound although the map holds no reference
/// to the device itself: every root signature kept under an address is a
/// child of that device, and a D3D12 device child holds a reference on the
/// device that made it (`ID3D12DeviceChild::GetDevice` hands it back). The
/// entries are never removed, so a device with an entry here stays alive
/// for the process, and its address can never be freed and reused by
/// another device that would then be served the first one's root signatures.
fn cached_root(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    use windows::core::Interface;
    type Roots = HashMap<usize, HashMap<Vec<u8>, SharedRoot>>;
    static ROOTS: LazyLock<RwLock<Roots>> = LazyLock::new(Default::default);
    let raw = device.as_raw() as usize;
    if let Some(root) = ROOTS.read().unwrap_or_else(|e| e.into_inner()).get(&raw).and_then(|roots| roots.get(bytes)) {
        return Ok(root.0.clone());
    }
    // Made outside the lock: the driver may take a while.
    // SAFETY: `bytes` is a whole serialized root signature.
    let made: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, bytes)? };
    let mut roots = ROOTS.write().unwrap_or_else(|e| e.into_inner());
    // Another thread may have made the same one meanwhile: every caller
    // takes the one kept first.
    let kept = roots.entry(raw).or_default().entry(bytes.to_vec()).or_insert(SharedRoot(made));
    Ok(kept.0.clone())
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn borrowed_code_names_blobs_as_copied_code_did() {
        let vs: Vec<u8> = (0..4096u32).map(|i| (i * 31 % 251) as u8).collect();
        let ps: Vec<u8> = (0..777u32).map(|i| (i * 7 % 13) as u8).collect();
        // The copies the names were made of before: a stage's bytes out of
        // its description, none for an absent stage.
        let copied = |code: Option<&[u8]>| -> Vec<u8> {
            let desc = code.map_or(D3D12_SHADER_BYTECODE::default(), |c| D3D12_SHADER_BYTECODE {
                pShaderBytecode: c.as_ptr().cast(),
                BytecodeLength: c.len(),
            });
            if desc.pShaderBytecode.is_null() {
                return Vec::new();
            }
            // SAFETY: points at `code`, alive here.
            unsafe { std::slice::from_raw_parts(desc.pShaderBytecode.cast::<u8>(), desc.BytecodeLength) }.to_vec()
        };
        let root = [9u8, 8, 7];
        let gs = [5u8; 33];
        for (kind, code, state) in [
            ("compute", vec![Some(&vs[..])], ""),
            ("graphics", vec![Some(&vs[..]), Some(&ps[..])], "state"),
            ("graphics", vec![Some(&vs[..]), None], "state"),
            ("mesh triangles", vec![Some(&ps[..]), Some(&vs[..])], "mesh state"),
        ] {
            let borrowed: Vec<&[u8]> = code.iter().map(|c| c.unwrap_or(&[])).collect();
            let copies: Vec<Vec<u8>> = code.iter().map(|&c| copied(c)).collect();
            let copies: Vec<&[u8]> = copies.iter().map(|c| &c[..]).collect();
            assert_eq!(
                super::super::blobs::name(kind, &root, &borrowed, state),
                super::super::blobs::name(kind, &root, &copies, state),
                "{kind}"
            );
            let mut with_gs = borrowed.clone();
            with_gs.push(&gs);
            let mut copies_gs = copies.clone();
            copies_gs.push(&gs);
            assert_eq!(
                super::super::blobs::name(kind, &root, &with_gs, state),
                super::super::blobs::name(kind, &root, &copies_gs, state),
            );
        }
    }

    /// A serialized root signature with `constants` root constants.
    fn serialized_root(constants: u32) -> Vec<u8> {
        let param = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: constants },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumParameters: 1, pParameters: &param, ..Default::default() },
            },
        };
        let mut blob: Option<ID3DBlob> = None;
        // SAFETY: the description points at `param`, alive here.
        unsafe {
            D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).expect("serialized");
            let blob = blob.expect("blob");
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec()
        }
    }

    #[test]
    #[ignore = "requires a D3D12 hardware adapter and WARP"]
    fn root_signatures_and_device2_are_kept_per_device() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        use windows::core::Interface;
        let device = |adapter: Option<&windows::core::IUnknown>| {
            let mut device: Option<ID3D12Device> = None;
            // SAFETY: a plain device creation.
            unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut device) }.expect("device");
            device.expect("device")
        };
        let hardware = device(None);
        // SAFETY: plain DXGI calls.
        let warp: IDXGIAdapter = unsafe { CreateDXGIFactory1::<IDXGIFactory4>().expect("factory").EnumWarpAdapter() }
            .expect("WARP");
        let warp = device(Some(&warp.cast().expect("IUnknown")));
        // vkd3d-proton (delphinium under Wine) hands back the hardware device for
        // the WARP adapter, so there is no second device to compare with.
        let two_devices = hardware.as_raw() != warp.as_raw();
        if !two_devices {
            eprintln!("WARP gave the hardware device itself; the cross-device checks are skipped");
        }

        let (four, eight) = (serialized_root(4), serialized_root(8));
        let a = cached_root(&hardware, &four).expect("made");
        let b = cached_root(&hardware, &four).expect("kept");
        assert_eq!(a.as_raw(), b.as_raw(), "one root signature per device and bytes");
        assert_ne!(a.as_raw(), cached_root(&hardware, &eight).expect("made").as_raw());
        if two_devices {
            let w = cached_root(&warp, &four).expect("made on WARP");
            assert_ne!(a.as_raw(), w.as_raw(), "another device makes its own");
            assert_eq!(
                w.as_raw(),
                cached_root(&warp, &four).expect("kept").as_raw()
            );
        }
        assert!(cached_root(&hardware, b"not a root signature").is_err());
        assert!(cached_root(&hardware, b"not a root signature").is_err(), "a failure is not kept");

        let first = device2(&hardware).expect("ID3D12Device2");
        assert!(std::ptr::eq(first, device2(&hardware).expect("kept")));
        if two_devices {
            assert!(device2(&warp).is_none(), "another device asks afresh");
        }
    }
}

#[cfg(test)]
mod stage_tests {
    use super::*;

    #[test]
    fn a_geometry_stage_comes_last_behind_a_vertex_stage_only() {
        let shader = |stage| super::super::shader(stage, stage.as_bytes());
        let (vs, gs, ps, ms) = (shader("vertex"), shader("geometry"), shader("pixel"), shader("mesh"));
        let visibilities = |shaders: &[Arc<Shader>], rectangles| {
            stages(shaders, rectangles, false, None).map(|s| s.iter().map(|&(_, v, _)| v).collect::<Vec<_>>())
        };
        let (v, g, p) = (D3D12_SHADER_VISIBILITY_VERTEX, D3D12_SHADER_VISIBILITY_GEOMETRY, D3D12_SHADER_VISIBILITY_PIXEL);
        assert_eq!(visibilities(&[vs.clone(), gs.clone(), ps.clone()], false), Ok(vec![v, p, g]));
        assert_eq!(visibilities(&[vs.clone(), gs.clone()], false), Ok(vec![v, g]));
        assert!(visibilities(&[vs, gs.clone(), ps.clone()], true).is_err(), "rectangles");
        assert!(visibilities(&[ms, gs, ps], false).is_err(), "a mesh shader");
    }

    #[test]
    fn compile_user_ops_coalesces_constants_pairs_listed_and_addresses_and_preserves_overlaps() {
        use shaders::RootType;
        use shaders::emit::{
            USER_GROUP_BASE, USER_VIEW_ADDRESS, USER_VIEW_AT, USER_VIEW_HOST_SLOT, UserData,
        };
        let raw = [
            // 3 consecutive constants from slot 2, dword 4 -> dst 0..3
            UserData { index: 0, slot: 2, root: RootType::Constants, dword: 4 },
            UserData { index: 1, slot: 2, root: RootType::Constants, dword: 5 },
            UserData { index: 2, slot: 2, root: RootType::Constants, dword: 6 },
            // Paired HOST_SLOT + AT for same (slot 3, entry 2) -> dst 3, 4
            UserData { index: 3, slot: 3, root: RootType::Other(USER_VIEW_HOST_SLOT), dword: 16 },
            UserData { index: 4, slot: 3, root: RootType::Other(USER_VIEW_AT), dword: 16 },
            // Paired lo + hi USER_VIEW_ADDRESS for (slot 5, dword 8) -> dst 5, 6
            UserData { index: 5, slot: 5, root: RootType::Other(USER_VIEW_ADDRESS), dword: 8 },
            UserData { index: 6, slot: 5, root: RootType::Other(USER_VIEW_ADDRESS + 1), dword: 8 },
            // Known zero on unwritten dst 7 -> elided
            UserData { index: 7, slot: 0, root: RootType::Other(USER_GROUP_BASE), dword: 0 },
            // Known zero overwriting previously written dst 1 -> preserved as Generic
            UserData { index: 1, slot: 0, root: RootType::Other(USER_GROUP_BASE), dword: 0 },
        ];
        let (ops, needs_placements) = compile_user_ops(&raw);
        assert!(needs_placements);
        assert_eq!(
            &*ops,
            &[
                UserOp::ConstantRun { slot: 2, src: 4, dst: 0, len: 3 },
                UserOp::ListedPair {
                    slot: 3,
                    entry: 2,
                    dst_a: 3,
                    kind_a: USER_VIEW_HOST_SLOT,
                    dst_b: 4,
                    kind_b: USER_VIEW_AT,
                },
                UserOp::ViewAddressPair { slot: 5, dword: 8, dst_lo: 5, dst_hi: 6 },
                UserOp::Generic(UserData { index: 1, slot: 0, root: RootType::Other(USER_GROUP_BASE), dword: 0 }),
            ]
        );
    }
}
