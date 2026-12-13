//! Differential testing of the translation of a compute program: one
//! random but consistent world (root constants, buffers and images,
//! descriptor tables of their views, samplers), expressed both ways, run
//! both ways, every buffer and image compared.
//!
//! A legacy geometry program ([`shaders::geometry`]) is judged the same way,
//! its world drawing triangles ([`Draw`]): the reference runs its GS wave
//! and copy shader ([`crate::geometry::reference`]), the host draws the
//! translation behind a vertex shader that passes the ES items through, and
//! the vertices both emit are compared as stream output writes them, a
//! buffer of the world.
//!
//! A vertex program is judged by what it exports ([`vertex_draw`]): the
//! reference runs it as waves of the world's vertices ([`run_vertex`]: the
//! vertex id in v0, the instance id in v3, each attribute where the fetch
//! shader loads it), the host draws them with the translation alone, and the
//! channels the console program exports are compared as stream output
//! writes them. Bit for bit, but where a result hangs on how the
//! instructions the console only approximates round
//! ([`interp::approximate`]): those dwords within the tolerance.
//!
//! * The console's way ([`console`]): the buffers in GPU memory at virtual
//!   addresses, the tables holding hardware buffer descriptors
//!   ([`interp::encode_buffer_descriptor`]) and image descriptors (T#s of
//!   the whole image, its texels at their base as [`interp::ImageLayout`]
//!   lays them out) 32 bytes apart, the sampler heap S#s 16 bytes apart at
//!   [`SAMPLER_HEAP_ADDRESS`], and the user
//!   SGPRs as the console's D3D12 loads the root arguments
//!   ([`NativeProgram::layout`]: a table as the 32-bit address of its
//!   first descriptor, a root view as its 64-bit address, constants as
//!   themselves; past the program's user SGPRs, the spilled user-data
//!   table at `s[0:1]`). Run by the reference interpreter.
//! * The host's way ([`host::run`]): the same buffers and views bound for the
//!   [`HostShader`] as `d3d12x` binds a translation: the root signature of
//!   `pipeline/host.rs` (user data, then the root views in CBV, SRV, UAV
//!   order; root UAVs and the table lists `t<SLOT_TABLES>` as one-view
//!   tables), each table read through its list of host view slots, every
//!   untyped view (raw, structured, a table's constants) a raw view, typed
//!   views in their format (the unsigned twin at a half view), images as
//!   textures of the T#'s format viewed whole, the tables of strides and
//!   shifts by slot, and a sampler heap whose every sampler is valid: the
//!   world's S#s as the translation decodes an immediate one, comparison
//!   samplers where their function is a test (as `d3d12x` makes the
//!   title's). An image's shape ([`ImageUse`]) is what the program's
//!   instructions take: their dimension, a float or unsigned format as the
//!   translation's handles read it, the channels a gather picks.
//!
//! Where it is simpler than `d3d12x`: each view has a buffer of its own that
//! begins on 256 bytes (so no view begins early: every shift and view bias is
//! 0), a table's constants are a raw view of their own (never
//! [`shaders::emit::CONSTANTS_IN_HEAP`]) and no entry is named by its bytes' place
//! ([`shaders::emit::BYTES_IN_HEAP`]).
//!
//! The host must never run what could hang its GPU, so:
//!
//! * The reference runs first: a seed's world goes to the host only if the
//!   reference finished it (no fault, nothing it does not model, within its
//!   budget). A reference that faults read or wrote outside the world, which
//!   the host would do through views that do not bound it.
//! * Every index the translation can form into the host's view heap names a
//!   valid descriptor: each table holds every entry its root parameter's
//!   ranges and the program's loads reach (a null descriptor where the world
//!   puts no view), every heap slot holds a view or a null descriptor, the
//!   tables of strides and shifts are as long as the indices into them are
//!   clamped to ([`shaders::emit::SLOT_STRIDES_COUNT`]), and a program whose heap
//!   index or table entry comes from data the world does not set is skipped
//!   ("a heap index from data"). Under view limits
//!   ([`shaders::emit::set_view_heap_limit`], [`shaders::emit::set_view_title_limit`]) the
//!   heap ends at the limit, as `d3d12x`'s does.
//! * Unlike `d3d12x`, the title's root SRVs and CBVs are bound through
//!   one-view tables, as root UAVs are, so their views bound them: a read
//!   past a root view's buffer gives 0 instead of what lies after it (a
//!   root view has no size; the vertex reads of programs that fetch their
//!   own vertices index it by numbers from data).
//!
//! What a world cannot express yet makes the program skipped, with the
//! reason ([`shape`]): MSAA images, an image read as three dimensions or
//! filtered and read as integers, samplers from a table, descriptors picked
//! from a table by a computed offset, or from either heap by an index that
//! is not a root constant or a dword of a table's view
//! (those the world sets to where it put the view, [`Pick`]; of a view the
//! code reads an index from at an offset it computes, the same field of
//! every record where the offset shows their size, or the one dword where
//! the dwords the world sets that it is worked out from show it as 0
//! ([`Class::Index`]), else every dword, so the views picked by those
//! dwords must be of one kind), descriptors that
//! differ between lanes, title memory by address, ray tracing. A view a
//! program reads both typed and untyped is of one kind in each world
//! ([`Shape::untyped`]).

use shaders::gfx10::Fields;
use crate::interp::{self, BufferDescriptor};
use shaders::native::{HwStage, NativeProgram, ResourceType, RootType, StageIo};
use shaders::resource::{self, Source};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, mpsc};

use shaders::emit::HostShader;

/// How a view's bytes are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Byte addressed.
    Raw,
    /// Elements of this many bytes.
    Structured(u32),
    /// Elements of this buffer format (`BUF_FMT_*`).
    Typed(u8),
    /// A table's constant view, read by scalar buffer loads.
    Constants,
    /// An image view.
    Image(ImageUse),
    /// A sampler; `compare`: one the program samples with comparison (PCF),
    /// which the host's must be a comparison sampler for.
    Sampler { compare: bool },
}

/// How a program reads or writes an image view, which says what image the
/// world gives it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageUse {
    /// The instructions' `DIM`: 0 1D, 1 2D, 2 3D, 3 cube, 4 1D array, 5 2D array.
    pub dim: u8,
    /// Read or written as floats (filtered, gathered, stored, loaded so)
    /// and as integers (the loads the translation reads so,
    /// [`shaders::emit::integer_image_loads`], and atomics): through the
    /// translation's float and integer handles. Integers need a view of an
    /// unsigned format, which the float reads of an image read both ways
    /// read too (both handles take one slot, which holds the layer's one
    /// view of the console's format): of 32-bit channels, which either
    /// handle reads as the bits the console's reads return.
    pub floats: bool,
    pub integers: bool,
    /// Filtered (`image_sample*`): what it reads only within the filtering
    /// tolerance ([`Shape::tolerance`]).
    pub filtered: bool,
    /// Sampled with comparison: a format PCF takes.
    pub compare: bool,
    /// Its texels changed by atomics: a format of one channel, the only
    /// one the host's take.
    pub atomic: bool,
    /// The fewest channels its format may have: past the one a gather takes.
    pub channels: u8,
    /// Another `DIM` it is read as: each world's image is of one of the
    /// two, and a run that reads it as the other is not judged (the
    /// reference refuses a `DIM` not its T#'s type).
    pub other: Option<u8>,
}

impl ImageUse {
    /// The use of an image by instruction `name` of `DIM` `dim` and `DMASK`
    /// `dmask` (`integer`: a load the translation reads as integers).
    fn of(name: &str, dim: u8, dmask: u8, integer: bool) -> Result<ImageUse, String> {
        match dim {
            6 | 7 => return Err("an MSAA image".to_owned()),
            _ => {}
        }
        let integers = integer || name.starts_with("image_atomic");
        let sized = name == "image_get_resinfo" || name == "image_get_lod";
        Ok(ImageUse {
            dim,
            floats: !integers && !sized,
            integers,
            filtered: name.starts_with("image_sample"),
            compare: name.starts_with("image_sample_c"),
            atomic: name.starts_with("image_atomic"),
            // A gather: past the channel it takes; a load: the last it returns (a component the
            // format lacks is 1 by DST_SEL, which the reference cannot say out of the image).
            channels: if name.starts_with("image_gather") {
                dmask.trailing_zeros() as u8 + 1
            } else if name.starts_with("image_load") {
                (8 - dmask.leading_zeros() as u8).max(1)
            } else {
                1
            },
            other: None,
        })
    }

    /// Both uses of one view, or why one view cannot serve them.
    fn and(self, b: ImageUse) -> Result<ImageUse, String> {
        let mut dims: Vec<u8> = [self.dim, b.dim].into_iter().chain(self.other).chain(b.other).collect();
        dims.sort_unstable();
        dims.dedup();
        let u = ImageUse {
            dim: dims[0],
            other: dims.get(1).copied(),
            floats: self.floats || b.floats,
            integers: self.integers || b.integers,
            filtered: self.filtered || b.filtered,
            compare: self.compare || b.compare,
            atomic: self.atomic || b.atomic,
            channels: self.channels.max(b.channels),
        };
        if dims.len() > 2 {
            Err(format!("an image read as three dimensions {dims:?}"))
        } else if u.filtered && u.integers {
            Err("an image filtered and read as integers".to_owned())
        } else {
            Ok(u)
        }
    }
}

/// The dword the world sets to the index of a view the program picks from
/// the view heap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Pick {
    /// A root constant: root parameter, dword.
    Constant { slot: u8, dword: u32 },
    /// A dword of the constant view at a table entry, by its byte offset.
    Table { slot: u8, entry: u32, byte: u32 },
    /// The same dword (by its byte offset in a record) of every record of
    /// the structured view at a table entry, which each lane reads and the
    /// wave takes one lane's at a time (`v_readfirstlane_b32`); the index
    /// as a float if `float`.
    Field { slot: u8, entry: u32, byte: u32, float: bool },
    /// The dword at `byte` of every `stride` bytes of the view at a table
    /// entry (every dword where `stride` is 4), where the program reads it
    /// at an offset it computes, a multiple of `stride` past `byte` as far
    /// as the code shows; the index as a float if `float`.
    Every { slot: u8, entry: u32, float: bool, stride: u32, byte: u32 },
}

/// Where a descriptor the program reads lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Place {
    /// An entry of a table: its root parameter, its descriptor index (byte
    /// offset / 32).
    Table { slot: u8, entry: u32 },
    /// In the view heap, `offset` descriptors past the index `pick` holds.
    Heap { pick: Pick, offset: u32 },
    /// The sampler heap's descriptor this many (byte offset / 16) past the
    /// index a pick holds, or with none past 0: a place the code fixes.
    Sampler(Option<Pick>, u32),
}

impl Place {
    /// The dword holding the index this place is past, in either heap.
    fn pick(self) -> Option<Pick> {
        match self {
            Place::Heap { pick, .. } | Place::Sampler(Some(pick), _) => Some(pick),
            Place::Table { .. } | Place::Sampler(None, _) => None,
        }
    }
}

/// A descriptor the program reads, and how.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    pub place: Place,
    pub kind: Kind,
    /// An unordered access view.
    pub uav: bool,
}

/// What a program's world must hold: its descriptors and root views, and
/// what the dwords it reads at fixed places are for.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Shape {
    pub entries: Vec<Entry>,
    /// Root views (root parameter, kind).
    pub root_views: Vec<(u8, ResourceType)>,
    pub words: Vec<(Word, Class)>,
    /// Bit fields the program takes of words at constant places (word, lowest
    /// bit, bits, the class of the field's own uses): a world sets each one's
    /// bits by its class, as one value of the word's class cannot suit them
    /// all (a pixel's x and y in one record, say).
    pub fields: Vec<(Word, u8, u8, Class)>,
    /// Each table's entries (root parameter, count): as far as its ranges in
    /// the root layout and the program's loads from it reach.
    pub reach: Vec<(u8, u32)>,
    /// Structured views the program also reads with scalar buffer loads:
    /// the most bytes those reach in any world (`u32::MAX` where an offset
    /// they take is not bounded, [`Shape::words`]). The view gets as many
    /// records as that, as fit, so such reads are in range.
    pub scalar_reach: Vec<(Place, u32)>,
    /// A geometry program's draw, or a vertex program's ([`vertex_draw`]).
    pub draw: Option<Draw>,
    /// The typed views the program also reads untyped, and how (it picks
    /// the way by data: an index buffer or a list, say).
    /// A view has one way on the host, so a world makes each typed, or with
    /// an even seed untyped, and the reference refuses a world whose view
    /// the program read the other way ([`Noted::misread`]).
    pub untyped: Vec<(Place, Kind)>,
    /// Dwords a heap index is taken from besides its pick's, by a select or a phi (the
    /// dword's pick, the index's): each holds the index the index's pick does, so that
    /// whichever the program takes names the same view.
    pub same: Vec<(Pick, Pick)>,
}

/// What a geometry program's world draws: [`TRIANGLES`] triangles of
/// vertices whose ES items (the program's inputs, a row of four dwords
/// each) a buffer holds, and the vertices they emit as stream output writes
/// them, the program's outputs in signature order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Draw {
    /// The dwords of an ES item, and the row of the position in it.
    pub item_dwords: u32,
    pub position_row: u32,
    /// Each dword of an emitted vertex: the export target (the copy
    /// shader's, a vertex program's own) and channel it holds, and how.
    pub stream: Vec<(u8, u8, Part)>,
    /// The most vertices an invocation emits.
    pub max_vertices: u32,
    /// A vertex program's draw ([`vertex_draw`]): [`VERTICES`] vertices,
    /// [`INSTANCES`] times.
    pub vertex: Option<VertexDraw>,
    /// A pixel program's draw ([`pixel_draw`]): a triangle over each pixel
    /// of a target [`SIDE`] pixels square.
    pub pixel: Option<PixelDraw>,
    /// A mesh program's ([`mesh_draw`]): the world's groups, their vertices
    /// and primitives captured.
    pub mesh: Option<MeshDraw>,
}

/// How a streamed dword reads the export channel it comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    /// Its 32 bits.
    Whole,
    /// The 16-bit float in its low half, as a 32-bit float (the host
    /// declares a 16-bit output 32-bit).
    Low,
    /// The one in its high half.
    High,
}

impl Part {
    fn of(self, x: u32) -> u32 {
        let half = |h: u32| (interp::f16_to_f64(h as u16) as f32).to_bits();
        match self {
            Part::Whole => x,
            Part::Low => half(x),
            Part::High => half(x >> 16),
        }
    }
}

/// What only a vertex program's draw has.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VertexDraw {
    /// Each dword of a vertex's item (the attributes of the input
    /// signature, packed in its order): the VGPR the fetch shader loads it
    /// into, if the program has one for it, and whether it is a float.
    pub attributes: Vec<(Option<u8>, bool)>,
    /// Each stream dword's element of the output signature and column of
    /// its register: the host's stream output declaration.
    pub streamed: Vec<(usize, u8)>,
    /// The SGPR pair of the address the program calls the fetch shader at
    /// (`s_swappc_b64`), if it calls it: the attributes are loaded then.
    /// Without a call they are there from the start.
    pub fetch: Option<u8>,
}

/// What only a pixel program's draw has.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PixelDraw {
    /// Each dword of a vertex's item (the rows of the vertex shader that
    /// feeds the translation's inputs, [`fed`]): whether it is a float, and
    /// one that is not negative (a clip or cull distance).
    pub item: Vec<(bool, bool)>,
    /// Each attribute (`v_interp`'s `attr`) of 32-bit values the stage data
    /// lists, and the row of the item that holds it.
    pub attributes: Vec<(u8, u32)>,
    /// Each attribute of 16-bit values, and the dword of the item that holds
    /// each half of it as a float (half h is in dword h / 2, the high half
    /// when odd), as the translation reads it
    /// ([`shaders::emit::input_half`]); none, 0, where no float element of
    /// the item holds it (padding, which a program reads only whole).
    pub halves: Vec<(u8, [Option<u32>; 8])>,
    /// The VGPRs the hardware loads ([`shaders::io::ps_vgprs`]).
    pub loaded: Vec<(u8, shaders::io::Input)>,
    /// Each render target the translation writes and whether it holds
    /// floats (else integers): 32 bits a channel on the host.
    pub targets: Vec<(u8, bool)>,
    /// Whether the translation writes depth, or has no render target: then
    /// a pixel's last dword of the stream is its depth on the host (what
    /// the translation wrote, clamped to the viewport's 0 to 1, else its
    /// triangle's; 0 where the pixel was not kept), as channel 0 of export
    /// target 8.
    pub depth: bool,
}

impl PixelDraw {
    /// What a dword of target `target` holds at a pixel not kept: what the target is cleared
    /// to ([`CLEARED`], as a float or an integer), the depth 0.
    pub fn cleared(&self, target: u8) -> u32 {
        match self.targets.iter().find(|t| t.0 == target) {
            Some((_, true)) => CLEARED.to_bits(),
            Some(_) => CLEARED as u32,
            None => 0,
        }
    }
}

/// What only a mesh program's draw has. Its capture buffer holds, for each
/// group of the world, a slot for each of its lanes: slot n vertex n's outputs (the
/// translation's output signature, four dwords an element, from its first
/// column), primitive n's three vertex indices and a dword 0 (in slots 0 and 1
/// the vertex and the primitive count), then
/// primitive n's outputs (the primitive signature, likewise). A primitive
/// the program culls has the indices 0, 0, 0, as the translation culls it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MeshDraw {
    /// Each dword of a slot's vertex outputs, and of its primitive outputs:
    /// the export channel the console program writes it with, if any.
    pub vertex: Vec<Option<(u8, u8, Part)>>,
    pub primitive: Vec<Option<(u8, u8, Part)>>,
    /// The lanes of a group, in waves of the program's size.
    pub threads: u32,
    /// What v5 holds: the group id times this ([`shaders::io::Input::MeshGroup`]).
    pub stride: u32,
    pub lds_bytes: u32,
}

impl MeshDraw {
    /// The dwords of a slot.
    pub fn slot(&self) -> usize {
        self.vertex.len() + 4 + self.primitive.len()
    }
}

/// The view heap slot of the first group's capture of a mesh program
/// ([`crate::capture`]), the others after it: past every slot a translation's
/// index reaches (past the heap's end under view limits).
pub fn capture_slot() -> u32 {
    match shaders::emit::view_heap_limit() {
        0 => 1 << 12,
        limit => limit + 1,
    }
}

/// The side of a pixel program's render targets, in pixels.
pub const SIDE: u32 = 8;

/// What a channel of a pixel nothing writes holds, as the float a target is
/// cleared to (an integer target takes its value).
pub const CLEARED: f32 = 123456.0;

/// The vertices a vertex program's world draws, and how many times.
pub const VERTICES: u32 = 48;
pub const INSTANCES: u32 = 2;

/// The triangles a geometry program's world draws: one facing each way
/// along each axis, then two facing any way.
pub const TRIANGLES: u32 = 8;

impl Shape {
    /// How close the host's dwords must come to the reference's: within
    /// 2^-7 where the program filters an image (`interp::sample`: the
    /// hardware's weights are fixed point, about 2^-8 of the spread of the
    /// texels blended, which [`image`] keeps within 0..1, or -1..1 for
    /// snorm), else [`Tolerance::default`].
    pub fn tolerance(&self) -> Tolerance {
        let filters = self.entries.iter().any(|e| matches!(e.kind, Kind::Image(u) if u.filtered));
        if filters { Tolerance { relative: 1.0 / 128.0, absolute: 1.0 / 128.0, ..Tolerance::default() } } else { Tolerance::default() }
    }
}

/// A dword the program reads at a place its code fixes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Word {
    /// A root constant: root parameter, dword.
    Constant { slot: u8, dword: u32 },
    /// A dword of the view at `place`, by byte offset (scalar buffer loads).
    View { place: Place, byte: u32 },
    /// A dword of a root view, by byte offset (scalar loads).
    Root { slot: u8, byte: u32 },
    /// The same dword of every record of the structured view at `place`,
    /// by byte offset in a record (vector loads by record index).
    Field { place: Place, byte: u32 },
    /// The dword at `byte` of every `stride` bytes of the view at a table
    /// entry, which the program reads at offsets it computes.
    Every { slot: u8, entry: u32, stride: u32, byte: u32 },
    /// Every texel of the image of integers at `place` (what its loads
    /// return): a tile's number, a list's length or an entry of it.
    Texel { place: Place },
}

/// What a [`Word`] feeds, which says what value is plausible there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Class {
    /// Float arithmetic.
    Float,
    /// A conversion from float to an integer: a whole number, as a float.
    Whole,
    /// A comparison or a conversion to float: a count, an id.
    Count,
    /// An image's integer coordinate (a tile's origin): 0 or 1, so that a
    /// group's texels lie in the world's small images.
    Coordinate,
    /// A comparison with the pass count of a loop that walks a ray-tracing
    /// structure: the walk's cap, as the title sets it, 0xFFFF.
    Cap,
    /// A memory address or offset.
    Offset,
    /// What decides the offset a heap index is read at: 0, so that the
    /// world knows the dword the index lies in.
    Index,
}

/// The typed buffer format a program reads or writes with `channels`
/// channels of 32 bits, or of 16 with `d16` (`integer`: the unsigned one).
fn typed_format(channels: u8, d16: bool, integer: bool) -> u8 {
    match (channels, d16, integer) {
        (1, false, _) => 22,
        (2, false, _) => 64,
        (_, false, _) => 77,
        (1, true, false) => 13,
        (2, true, false) => 29,
        (_, true, false) => 71,
        (1, true, true) => 11,
        (2, true, true) => 27,
        (_, true, true) => 69,
    }
}

/// Bytes per element and channels of the typed formats [`typed_format`] gives.
pub fn format_bytes(format: u8) -> u32 {
    match format {
        13 | 11 => 2,
        22 | 29 | 27 => 4,
        64 | 71 | 69 => 8,
        _ => 16,
    }
}

fn format_channels(format: u8) -> u8 {
    match format {
        13 | 11 | 22 => 1,
        29 | 27 | 64 => 2,
        _ => 4,
    }
}

/// Whether user data of kind `k` names a structure view (`shaders::emit::sites::USER_RTAS`),
/// which the shader does not read.
fn is_rtas_view(k: u32) -> bool {
    use shaders::emit::sites::{RTAS_VIEWS, USER_RTAS};
    (USER_RTAS..USER_RTAS + u32::from(RTAS_VIEWS)).contains(&k)
}

/// The wave size the translation `dxil` requires (`PSV0`'s wave lane
/// counts), if it requires one.
pub fn wave_size(dxil: &[u8]) -> Option<u32> {
    let c = shaders::Container::parse(dxil).ok()?;
    let psv = c.part(shaders::FourCC::PSV0)?.data;
    let n = u32::from_le_bytes(psv.get(20..24)?.try_into().ok()?);
    (n != 0).then_some(n)
}

/// What `native` (translated as `shader`) reads and writes through, or why a
/// world cannot express it.
///
/// Title memory read by address only where `shader` traces host structures
/// (a replacement, or a translation of a walk): the caller's world holds the
/// title's structures (the reference faults on any other address), and binds
/// the host's and what `shader` declares of title memory (a replacement keeps
/// the translation's interface), [`host::run_bound`].
pub fn shape(native: &NativeProgram, shader: &HostShader) -> Result<Shape, String> {
    use shaders::emit::{SLOT_FAULTS, SLOT_MEMORY, USER_GROUP_BASE, USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_AT, USER_VIEW_BIAS, USER_VIEW_HOST_SLOT, USER_VIEW_SLOT};
    if !matches!(native.stage, HwStage::Cs | HwStage::Gs | HwStage::Vs | HwStage::Ps | HwStage::Ms) {
        return Err(format!("a {:?} program, not a compute, geometry, vertex, pixel or mesh program", native.stage));
    }
    let traced = shader.root_srvs.iter().any(|&s| shaders::emit::sites::is_rtas_slot(s));
    if !traced && (shader.root_srvs.contains(&SLOT_MEMORY) || shader.root_uavs.contains(&SLOT_FAULTS)) {
        return Err("title memory by address".to_owned());
    }
    if !shader.root_indexed_views.is_empty() {
        return Err("a view picked from a table by a root constant".to_owned());
    }
    for u in &shader.user_data {
        if let RootType::Other(k) = u.root
            && ![USER_VIEW_BIAS, USER_GROUP_BASE, USER_VIEW_ADDRESS, USER_VIEW_ADDRESS + 1, USER_VIEW_SLOT, USER_VIEW_HOST_SLOT, USER_VIEW_AT].contains(&k)
            && !is_rtas_view(k)
            && !(traced && k == USER_MEMORY_BASE)
        {
            return Err(format!("a host user-data value of kind {k:#x}"));
        }
    }
    let p = shaders::spill::build(native).map_err(|e| format!("does not build: {e}"))?;
    let st = shaders::structure::structure(&p).map_err(|e| format!("does not structure: {e}"))?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))
        .map_err(|e| format!("resources not tracked: {e}"))?;
    if !traced && res.scalar.iter().any(|s| s.1.param == resource::MEMORY) {
        return Err("title memory by address".to_owned());
    }
    // The dwords the world sets at fixed places (in the views the picks
    // made without them show), and the fields of records it reads at
    // offsets it computes.
    let mut words: Vec<_> = word_sources(&p, &res, native, &[]).into_iter().map(|(_, v)| (v, None, std::cell::Cell::new(false))).collect();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let Some((slot, entry)) = inst.name().starts_with("s_buffer_load_dword").then(|| loaded_view(&res, native, (b, i))).flatten() else {
                continue;
            };
            for (k, &(_, v)) in inst.writes.iter().enumerate() {
                if let Some((stride @ 1.., byte)) = loaded_dwords(&p, &[], inst, k as u32) {
                    words.push((v, Some(Word::Every { slot, entry, stride, byte }), std::cell::Cell::new(false)));
                }
            }
        }
    }
    let mut shape = Shape::default();
    const MIXED: &str = "a view read both typed and untyped";
    let add = |shape: &mut Shape, e: Entry| -> Result<(), String> {
        match shape.entries.iter_mut().find(|x| x.place == e.place) {
            Some(x) => {
                x.uav |= e.uav;
                let merged = |a: Kind, b: Kind| -> Result<Kind, String> {
                    Ok(match (a, b) {
                        (Kind::Image(a), Kind::Image(b)) => Kind::Image(a.and(b)?),
                        (Kind::Sampler { compare: a }, Kind::Sampler { compare: b }) if a == b => Kind::Sampler { compare: a },
                        (Kind::Sampler { .. }, Kind::Sampler { .. }) => return Err("a sampler used with and without comparison".to_owned()),
                        (Kind::Image(_) | Kind::Sampler { .. }, _) | (_, Kind::Image(_) | Kind::Sampler { .. }) => {
                            return Err("a view read as an image and as a buffer".to_owned());
                        }
                        (Kind::Typed(a), Kind::Typed(b)) => Kind::Typed(if format_channels(b) > format_channels(a) { b } else { a }),
                        (Kind::Typed(_), _) | (_, Kind::Typed(_)) => return Err(MIXED.to_owned()),
                        (Kind::Structured(a), Kind::Structured(b)) => Kind::Structured(a.max(b)),
                        (Kind::Structured(a), _) | (_, Kind::Structured(a)) => Kind::Structured(a),
                        (k, _) => k,
                    })
                };
                // (every index a view's data holds is the one)
                let every = matches!(e.place.pick(), Some(Pick::Every { .. }));
                match merged(x.kind, e.kind) {
                    Ok(kind) => x.kind = kind,
                    // A view read both ways: typed, and the other way in `untyped`.
                    Err(why) if why == MIXED && !every => {
                        let (typed, other) = if matches!(e.kind, Kind::Typed(_)) { (e.kind, x.kind) } else { (x.kind, e.kind) };
                        x.kind = typed;
                        match shape.untyped.iter_mut().find(|u| u.0 == e.place) {
                            Some(u) => u.1 = merged(u.1, other)?,
                            None => shape.untyped.push((e.place, other)),
                        }
                    }
                    Err(why) if every => return Err(format!("views picked by one view's data that differ: {why}")),
                    Err(why) => return Err(why),
                }
            }
            None => shape.entries.push(e),
        }
        Ok(())
    };
    // The used-resource entry of a table's dword.
    let used_at = |slot: u8, dword: u32| {
        native.used.iter().find(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dword)
    };
    let untyped = |slot: u8, dword: u32| match used_at(slot, dword) {
        Some(u) if u.kind == ResourceType::Cbv => Kind::Constants,
        Some(u) if u.stride > 1 => Kind::Structured(u.stride),
        _ => Kind::Raw,
    };
    let integer_loads = shaders::emit::integer_image_loads(&p);
    for d in &res.descriptors {
        let inst = &p.blocks[d.site.0].insts[d.site.1];
        let name = inst.name();
        let typed = name.starts_with("buffer_load_format") || name.starts_with("buffer_store_format");
        let writes = name.contains("store") || name.contains("atomic");
        // An image's or a sampler's kind, which its instruction says.
        let made = match inst.fields {
            _ if d.role == resource::Role::Sampler => Some(Kind::Sampler { compare: name.starts_with("image_sample_c") }),
            Fields::Image { dim, dmask, .. } => Some(Kind::Image(ImageUse::of(name, dim, dmask, integer_loads.contains(&d.site))?)),
            _ => None,
        };
        for leaf in d.source.leaves() {
            match leaf {
                Source::Loaded { load, first } => {
                    let Some(a) = res.scalar.iter().find(|s| s.0 == *load).map(|s| s.1) else {
                        return Err("a descriptor from an untraced load".to_owned());
                    };
                    let Some(rp) = native.layout.get(a.param) else {
                        return Err("a descriptor from the program's code".to_owned());
                    };
                    // From a heap: a sampler at an index the code fixes or a world sets, a
                    // view at one a world sets (an index a byte offset over 16, over 32).
                    let sampler = matches!(made, Some(Kind::Sampler { .. }));
                    let size: u32 = match (rp.root, sampler) {
                        (RootType::SamplerHeap, true) => 16,
                        (RootType::ResourceHeap, false) => 32,
                        (root, true) => return Err(format!("a sampler picked from {root:?}")),
                        _ => 0,
                    };
                    if size != 0 {
                        let what = if sampler { "sampler" } else { "view" };
                        let picks = match a.dynamic {
                            None if sampler => Vec::new(),
                            v => v.and_then(|v| heap_picks(&p, &res, native, &words, v, size.ilog2()))
                                .ok_or_else(|| format!("a {what} picked from the heap by an index the world does not set"))?,
                        };
                        for &q in picks.iter().skip(1) {
                            if !shape.same.contains(&(q, picks[0])) {
                                shape.same.push((q, picks[0]));
                            }
                        }
                        let byte = a.offset + 4 * u32::from(*first);
                        if byte % size != 0 {
                            return Err(format!("a heap {what} off a descriptor's start"));
                        }
                        let place = match picks.first() {
                            Some(&pick) if !sampler => Place::Heap { pick, offset: byte / size },
                            pick => Place::Sampler(pick.copied(), byte / size),
                        };
                        let kind = if let Some(kind) = made {
                            kind
                        } else if typed {
                            let suffix = name.rsplit('_').next().unwrap_or("x");
                            Kind::Typed(typed_format(suffix.len().clamp(1, 4) as u8, name.contains("_d16"), false))
                        } else if matches!(inst.fields, Fields::Buffer { idxen: true, .. }) {
                            Kind::Structured(HEAP_STRIDE)
                        } else if matches!(inst.fields, Fields::Smem { .. }) {
                            Kind::Constants
                        } else {
                            Kind::Raw
                        };
                        add(&mut shape, Entry { place, kind, uav: writes })?;
                        continue;
                    }
                    if rp.root != RootType::Table {
                        return Err(format!("a descriptor picked from {:?}", rp.root));
                    }
                    if a.dynamic.is_some() {
                        return Err("a descriptor picked from a table at run time".to_owned());
                    }
                    let dword = a.offset / 4 + u32::from(*first);
                    if dword % 8 != 0 {
                        return Err("a descriptor off a table entry's start".to_owned());
                    }
                    let kind = if let Some(kind) = made {
                        kind
                    } else if typed {
                        let suffix = name.rsplit('_').next().unwrap_or("x");
                        let half = shader.half_views.contains(&(rp.slot, dword));
                        Kind::Typed(typed_format(suffix.len().clamp(1, 4) as u8, name.contains("_d16"), half))
                    } else {
                        untyped(rp.slot, dword)
                    };
                    let uav = writes || used_at(rp.slot, dword).is_some_and(|u| u.kind == ResourceType::Uav);
                    add(&mut shape, Entry { place: Place::Table { slot: rp.slot, entry: dword / 8 }, kind, uav })?;
                }
                Source::Built { .. } | Source::Constant(_) if matches!(made, Some(Kind::Image(_))) => {
                    return Err("an image's descriptor from the code".to_owned());
                }
                Source::Built { address, .. } => {
                    let Some(rp) = native.layout.get(address.param) else {
                        return Err("a descriptor built around the program's code".to_owned());
                    };
                    if rp.root != RootType::Descriptor {
                        return Err(format!("a descriptor built around a {:?} parameter", rp.root));
                    }
                }
                Source::Constant(_) => {}
                other => return Err(format!("a descriptor of {}", source_name(other))),
            }
        }
    }
    // What the used-resource list names besides: read as numbers, say.
    for u in native.used.iter().filter(|u| u.root == RootType::Table) {
        match u.kind {
            ResourceType::Sampler => return Err("a sampler table".to_owned()),
            ResourceType::Srv | ResourceType::Uav | ResourceType::Cbv if u.table_offset_dwords % 8 == 0 => {
                let place = Place::Table { slot: u.slot, entry: u.table_offset_dwords / 8 };
                if !shape.entries.iter().any(|e| e.place == place) {
                    let kind = untyped(u.slot, u.table_offset_dwords);
                    add(&mut shape, Entry { place, kind, uav: u.kind == ResourceType::Uav })?;
                }
            }
            _ => return Err(format!("a used resource of kind {:?}", u.kind)),
        }
    }
    for rp in native.layout.iter().filter(|r| r.root == RootType::Descriptor) {
        let kind = native
            .used
            .iter()
            .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data)
            .map_or(ResourceType::Srv, |u| u.kind);
        if !shape.root_views.iter().any(|v| v.0 == rp.slot) {
            shape.root_views.push((rp.slot, kind));
        }
    }
    // Every field a pick names is in a structured view, every other dword in
    // a buffer's.
    for pick in shape.entries.iter().filter_map(|e| e.place.pick()).chain(shape.same.iter().map(|s| s.0)) {
        let (slot, entry, holds): (_, _, fn(&Kind) -> bool) = match pick {
            Pick::Field { slot, entry, .. } => (slot, entry, |k| matches!(k, Kind::Structured(_))),
            Pick::Table { slot, entry, .. } | Pick::Every { slot, entry, .. } => (slot, entry, |k| !matches!(k, Kind::Image(_) | Kind::Sampler { .. })),
            Pick::Constant { .. } => continue,
        };
        if !shape.entries.iter().any(|x| x.place == Place::Table { slot, entry } && holds(&x.kind)) {
            return Err("a heap index from a view that is no table's constants or records".to_owned());
        }
    }
    // Every other load from a table or the heap (a descriptor read as
    // numbers, say): at a place the world sets, else the host's index is
    // whatever the data makes it.
    for &(_, a) in &res.scalar {
        let from_data = match native.layout.get(a.param).map(|r| r.root) {
            Some(RootType::Table) => a.dynamic.is_some(),
            Some(RootType::ResourceHeap) => a.dynamic.and_then(|v| heap_pick(&p, &res, native, &words, v)).is_none(),
            _ => false,
        };
        if from_data {
            return Err("a heap index from data".to_owned());
        }
    }
    shape.entries.sort_by_key(|e| e.place);
    shape.reach = reach(&p, &res, native, &shape.entries);
    // (the record size of a table's structured view)
    let records = |slot, entry| {
        shape.entries.iter().find_map(|x| match x.kind {
            Kind::Structured(stride) if x.place == Place::Table { slot, entry } => Some(stride),
            _ => None,
        })
    };
    let mut sources = word_sources(&p, &res, native, &words);
    // (and each dword a scalar load reads of a view at an offset it computes, a multiple of a
    // stride past a place: that dword of every stride, of a structured view's every record
    // where the stride is a multiple of the record size, as caf96a3229145fa6's loop count and
    // 0743686596b14ec9's table base; but a heap index, which the world sets)
    let picks: Vec<Word> = shape.entries.iter().filter_map(|e| match e.place.pick()? {
        Pick::Every { slot, entry, stride, byte, .. } => Some(Word::Every { slot, entry, stride, byte }),
        _ => None,
    }).collect();
    sources.extend(words.iter().filter_map(|w| match w.1? {
        word @ Word::Every { slot, entry, stride, byte } if !picks.contains(&word) => match records(slot, entry) {
            Some(size) => (stride % size == 0).then_some((Word::Field { place: Place::Table { slot, entry }, byte: byte % size }, w.0)),
            None => Some((word, w.0)),
        },
        _ => None,
    }));
    shape.words = classes(&p, &sources, false);
    shape.fields = fields(&p, &sources);
    // (the words an index's offset was worked out with, as 0)
    let fixed = sources.iter().filter(|s| words.iter().any(|w| w.0 == s.1 && w.2.get())).map(|s| s.0);
    // (and those a read of the program's constant table is indexed by: past
    // the table the console reads whatever follows the code)
    let tables = res.scalar.iter().filter(|s| s.1.param == resource::CODE).filter_map(|s| s.1.dynamic);
    let indexed = tables.flat_map(|v| made_of(&p, v)).filter_map(|v| sources.iter().find(|s| s.1 == v).map(|s| s.0));
    for word in fixed.chain(words.iter().filter(|w| w.2.get()).filter_map(|w| w.1)).chain(indexed.collect::<Vec<_>>()) {
        match shape.words.iter_mut().find(|w| w.0 == word) {
            // (but a walk's cap, as the title sets it: what a walk finds, an
            // index's source, is decided by the compare with its cap, and at
            // a cap of 0 the walk ends before it tests a node)
            Some(w) if w.1 == Class::Cap => {}
            Some(w) => w.1 = Class::Index,
            None => shape.words.push((word, Class::Index)),
        }
    }
    // Each pick's index, and each word an index's offset is worked out
    // with, in dwords of its own: the dword at `byte` of every `stride`
    // bytes of a table's view (stride 0: the one dword).
    let picks = shape.entries.iter().filter_map(|e| {
        let pick = e.place.pick()?;
        Some((
            Some(pick),
            match pick {
                Pick::Table { slot, entry, byte } => (slot, entry, 0, byte),
                Pick::Field { slot, entry, byte, .. } => (slot, entry, records(slot, entry)?, byte),
                Pick::Every { slot, entry, stride, byte, .. } => (slot, entry, stride, byte),
                Pick::Constant { .. } => return None,
            },
        ))
    });
    let pins = shape.words.iter().filter_map(|&(word, class)| match (word, class) {
        (Word::View { place: Place::Table { slot, entry }, byte }, Class::Index) => Some((None, (slot, entry, 0, byte))),
        (Word::Field { place: Place::Table { slot, entry }, byte }, Class::Index) => Some((None, (slot, entry, records(slot, entry)?, byte))),
        (Word::Every { slot, entry, stride, byte }, Class::Index) => Some((None, (slot, entry, stride, byte))),
        _ => None,
    });
    // Picks in one another's dwords hold one index (as a number, or as a float): each joins
    // the least of them; but a word an index's offset is worked out with, which is 0.
    let dwords: Vec<_> = picks.chain(pins).collect();
    let float = |q: Pick| matches!(q, Pick::Field { float: true, .. } | Pick::Every { float: true, .. });
    let mut joins: Vec<(Pick, Pick)> = Vec::new();
    let root = |joins: &[(Pick, Pick)], mut q: Pick| {
        while let Some(j) = joins.iter().find(|j| j.0 == q) {
            q = j.1;
        }
        q
    };
    for (i, &(a, (s, e, m, x))) in dwords.iter().enumerate() {
        for &(b, (t, f, n, y)) in &dwords[i + 1..] {
            if a != b && (s, e) == (t, f) && x.abs_diff(y) % gcd(m, n).max(1) == 0 && (gcd(m, n) != 0 || x == y) {
                match (a, b) {
                    (Some(a), Some(b)) if float(a) == float(b) => {
                        let (a, b) = (root(&joins, a), root(&joins, b));
                        if a != b {
                            joins.push((a.max(b), a.min(b)));
                        }
                    }
                    _ => return Err("views picked by indices in the same dwords of a view, or in those an index's offset is worked out from".to_owned()),
                }
            }
        }
    }
    shape.scalar_reach = scalar_reach(&p, &res, native, &shape, &sources, &words);
    for &(q, _) in &joins {
        shape.join(q, root(&joins, q), &add)?;
    }
    shape.draw = draw(native, shader)?;
    Ok(shape)
}

impl Shape {
    /// Pick `q` holding the index `to` does ([`Shape::same`]): its views and samplers
    /// past that index, merged by `add` with those already there.
    fn join(&mut self, q: Pick, to: Pick, add: impl Fn(&mut Shape, Entry) -> Result<(), String>) -> Result<(), String> {
        let moved = |place: Place| match place {
            Place::Heap { pick, offset } if pick == q => Place::Heap { pick: to, offset },
            Place::Sampler(Some(pick), offset) if pick == q => Place::Sampler(Some(to), offset),
            place => place,
        };
        let word = |w: &mut Word| match w {
            Word::View { place, .. } | Word::Texel { place } => *place = moved(*place),
            _ => {}
        };
        self.words.iter_mut().for_each(|w| word(&mut w.0));
        self.fields.iter_mut().for_each(|f| word(&mut f.0));
        self.untyped.iter_mut().for_each(|u| u.0 = moved(u.0));
        self.scalar_reach.iter_mut().for_each(|r| r.0 = moved(r.0));
        // (the most a moved view's scalar loads reach first)
        self.scalar_reach.sort_by_key(|r| (r.0, std::cmp::Reverse(r.1)));
        for e in std::mem::take(&mut self.entries) {
            add(self, Entry { place: moved(e.place), ..e })?;
        }
        self.entries.sort_by_key(|e| e.place);
        self.same.iter_mut().filter(|s| s.1 == q).for_each(|s| s.1 = to);
        self.same.push((q, to));
        Ok(())
    }
}

/// [`Shape::draw`] of `native` translated as `shader`: `None` but for a
/// geometry program.
fn draw(native: &NativeProgram, shader: &HostShader) -> Result<Option<Draw>, String> {
    let Some(gs) = shaders::geometry::io(native) else {
        return Ok(None);
    };
    let StageIo::Vs { outputs: params, .. } = &gs.copy.io else {
        return Err("a copy shader that is no vertex program".to_owned());
    };
    let (inputs, outputs) = (signature(&shader.dxil, shaders::FourCC::ISG1)?, signature(&shader.dxil, shaders::FourCC::OSG1)?);
    let exports = shaders::geometry::copy_exports(gs).map_err(|e| e.to_string())?;
    let mut stream = Vec::new();
    for e in &outputs {
        let target = exports
            .iter()
            .map(|x| x.target)
            .find(|&t| match shaders::io::target_of(t, HwStage::Vs, params) {
                Ok(shaders::io::Target::Position(0)) => e.kind == 3,
                Ok(shaders::io::Target::Param { row, .. }) => e.kind != 3 && e.row == Some(u32::from(row)),
                _ => false,
            })
            .ok_or_else(|| format!("no export of output {}{}", e.name, e.index))?;
        stream.extend((e.col..e.col + e.cols).map(|ch| (target, ch, Part::Whole)));
    }
    Ok(Some(Draw {
        item_dwords: 4 * inputs.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(1),
        position_row: inputs.iter().find(|e| e.kind == 3).and_then(|e| e.row).ok_or("no position input")?,
        stream,
        max_vertices: gs.max_vertices,
        ..Draw::default()
    }))
}

/// [`Shape::draw`] of the vertex program `native` of the console container
/// `container`, translated as `shader`: a vertex's item holds the
/// attributes of the translation's input signature, and the stream every
/// channel of its output signature that the console program exports.
///
/// Which export channel an output channel is, is read as the translation
/// reads it: the position is `pos0`; a register of parameter outputs the
/// `param` export the stage data names for its row, 16-bit rows as halves
/// ([`shaders::emit::half_outputs`], [`shaders::emit::packed_half`]); the
/// clip and cull distances, in semantic order, the position vectors after
/// `pos0`, four each (Mesa `ac_nir_export_position`), where the program
/// exports just as many (with more, one of them is the vector of point
/// size and the like, and the stage data does not say which).
pub fn vertex_draw(container: &[u8], native: &NativeProgram, shader: &HostShader) -> Result<Draw, String> {
    let StageIo::Vs { inputs: loads, outputs: params } = &native.io else {
        return Err("a vertex program without its stage data".to_owned());
    };
    let (inputs, outputs) = (signature(&shader.dxil, shaders::FourCC::ISG1)?, signature(&shader.dxil, shaders::FourCC::OSG1)?);
    let console = signature(container, shaders::FourCC::OSG1)?;
    let mut attributes = Vec::new();
    for e in &inputs {
        match e.kind {
            0 => {}
            1 | 2 => continue,
            k => return Err(format!("a vertex input of kind {k}")),
        }
        for ch in e.col..e.col + e.cols {
            let load = loads.iter().find(|i| e.row == Some(u32::from(i.row)) && i.mask >> ch & 1 != 0);
            attributes.push((load.map(|i| i.vgpr + ch), e.comp == 9));
        }
    }
    // The channels the program exports, and its call of the fetch shader.
    let mut exported = Vec::new();
    let mut calls = Vec::new();
    for i in shaders::gfx10::decode(&native.patched_code()).map_err(|e| e.to_string())? {
        match i.fields(native.wave64) {
            Fields::Exp { target, src, .. } => {
                exported.extend((0..4u8).filter(|&ch| src[usize::from(ch)].is_some()).map(|ch| (target, ch)));
            }
            Fields::Sop { src, .. } if i.name() == Some("s_swappc_b64") => calls.push(src.first().copied()),
            _ => {}
        }
    }
    let fetch = match calls[..] {
        [] => None,
        [Some(shaders::gfx10::Operand::Scalar { code, .. })] => Some(code),
        _ => return Err("calls other than the one of the fetch shader".to_owned()),
    };
    let params: Vec<_> = params.iter().map(|o| (o.row, o.row, o.param)).collect();
    let (columns, distances) = exported_columns(native, &console, &outputs, &params, &exported, 13)?;
    let mut past: Vec<u8> = exported.iter().map(|e| e.0).filter(|t| (13..=16).contains(t)).collect();
    past.sort_unstable();
    past.dedup();
    if distances > 0 && past != (13..13 + distances.div_ceil(4) as u8).collect::<Vec<_>>() {
        return Err("position exports after pos0 that are not just the clip and cull distances".to_owned());
    }
    let mut stream = Vec::new();
    let mut streamed = Vec::new();
    for (k, (e, columns)) in outputs.iter().zip(columns).enumerate() {
        for (col, source) in (e.col..).zip(columns) {
            if let Some(source) = source {
                stream.push(source);
                streamed.push((k, col));
            }
        }
    }
    if stream.is_empty() {
        return Err("a vertex program that exports nothing its signature declares".to_owned());
    }
    Ok(Draw { stream, vertex: Some(VertexDraw { attributes, streamed, fetch }), ..Draw::default() })
}

/// [`Shape::draw`] of the mesh program `native` of the console container
/// `container`, translated as `shader`: [`MeshDraw`], each output channel
/// the export channel the translation reads it from, as [`vertex_draw`]
/// does a vertex program's; a register the stage data names by a zeroed
/// entry (the 2020 compiler's, usage 0) is the one of the output signature
/// no other entry names; the clip and cull distances follow `pos1`'s misc
/// vector where `PA_CL_VS_OUT_CNTL` enables it; a per-primitive output
/// (`param` bit 7) is the primitive signature's register.
pub fn mesh_draw(container: &[u8], native: &NativeProgram, shader: &HostShader) -> Result<Draw, String> {
    let StageIo::Ms(ms) = &native.io else {
        return Err("a mesh program without its stage data".to_owned());
    };
    if ms.topology != 2 {
        return Err("a mesh program not drawing triangles".to_owned());
    }
    let (outputs, prims) = (signature(&shader.dxil, shaders::FourCC::OSG1)?, signature(&shader.dxil, shaders::FourCC::PSG1)?);
    let console = signature(container, shaders::FourCC::OSG1)?;
    let exported = exported(native)?;
    let named = |r: u8| ms.outputs.iter().any(|o| o.param & 0x80 == 0 && o.usage != shaders::native::Usage::Other(0) && o.row == r);
    let free: Vec<u8> = outputs.iter().filter(|e| e.kind == 0).filter_map(|e| u8::try_from(e.row?).ok()).filter(|&r| !named(r)).collect();
    let rows = |primitive: bool| -> Vec<(u8, u8, u8)> {
        let ours = ms.outputs.iter().filter(|o| (o.param & 0x80 != 0) == primitive);
        ours.filter_map(|o| match (o.usage, &free[..]) {
                (shaders::native::Usage::Other(0), [r]) if !primitive => Some((*r, o.row, o.param)),
                (shaders::native::Usage::Other(0), _) if !primitive => None,
                _ => Some((o.row, o.row, o.param)),
            })
            .collect()
    };
    let first = 13 + (ms.clip_cntl >> 21 & 1) as u8;
    let dwords = |elements: &[shaders::emit::SigElement], primitive: bool| -> Result<Vec<Option<(u8, u8, Part)>>, String> {
        let (columns, _) = exported_columns(native, &console, elements, &rows(primitive), &exported, first)?;
        Ok(columns.into_iter().flat_map(|c| c.into_iter().chain([None; 4]).take(4)).collect())
    };
    let mesh = MeshDraw {
        vertex: dwords(&outputs, false)?,
        primitive: dwords(&prims, true)?,
        threads: ms.threads,
        stride: mesh_stride(container, ms)?,
        lds_bytes: ms.lds_bytes,
    };
    if !exported.iter().any(|e| e.0 == 20) {
        return Err("a mesh program that exports no primitive".to_owned());
    }
    Ok(Draw { mesh: Some(mesh), ..Draw::default() })
}

/// What a mesh program's group id arrives multiplied by, as the translation takes it
/// (`emit`): max(threads, vertices, primitives), the threads the product of `PSV0`'s
/// NumThreadsX, Y and Z (from runtime info version 2 on; before, the group's lanes).
fn mesh_stride(container: &[u8], ms: &shaders::native::MeshIo) -> Result<u32, String> {
    let c = shaders::Container::parse(container).map_err(|e| e.to_string())?;
    let word = |d: &[u8], at: usize| d.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().expect("4")));
    let threads = c
        .part(shaders::FourCC::PSV0)
        .map(|p| p.data)
        .filter(|d| word(d, 0).is_some_and(|n| n >= 48))
        .and_then(|d| (0..3).try_fold(1u32, |n, k| n.checked_mul(word(d, 4 + 36 + 4 * k)?)));
    Ok(threads.map_or(ms.threads, |t| t.max(ms.max_vertices).max(ms.max_primitives)))
}

/// Signature `part` of container `bytes` (none without it).
pub(crate) fn signature(bytes: &[u8], part: shaders::FourCC) -> Result<Vec<shaders::emit::SigElement>, String> {
    let c = shaders::Container::parse(bytes).map_err(|e| e.to_string())?;
    c.part(part).map_or(Ok(Vec::new()), |p| shaders::emit::signature(p.data)).map_err(|e| e.to_string())
}

/// The channels program `native` exports: (target, channel).
fn exported(native: &NativeProgram) -> Result<Vec<(u8, u8)>, String> {
    let mut exported = Vec::new();
    for i in shaders::gfx10::decode(&native.patched_code()).map_err(|e| e.to_string())? {
        if let Fields::Exp { target, src, .. } = i.fields(native.wave64) {
            exported.extend((0..4u8).filter(|&ch| src[usize::from(ch)].is_some()).map(|ch| (target, ch)));
        }
    }
    Ok(exported)
}

/// Which export channel each column of each of `elements` (a signature of the translation)
/// is, as the translation reads it ([`vertex_draw`]), None where the program does not export
/// it: `params` the parameter registers, each the signature's row, the console's and its
/// `param`; the clip and cull distances from position vector `first` on. With the count of
/// the distances.
fn exported_columns(
    native: &NativeProgram,
    console: &[shaders::emit::SigElement],
    elements: &[shaders::emit::SigElement],
    params: &[(u8, u8, u8)],
    exported: &[(u8, u8)],
    first: u8,
) -> Result<(Vec<Vec<Option<(u8, u8, Part)>>>, usize), String> {
    let halves = shaders::emit::half_outputs(&native.io, console);
    let packs: Vec<(u8, Option<u8>)> = halves.iter().filter(|(_, h)| h.0).map(|(&r, h)| (r, h.1)).collect();
    let mut sources = Vec::new();
    for &(row, at, param) in params {
        let target = 32 + (param & 0x7F);
        for ch in 0..4u8 {
            let Some(&(pack2, _)) = halves.get(&at).filter(|_| param & 0x80 == 0) else {
                sources.push(((row, ch), (target, ch, Part::Whole)));
                continue;
            };
            for (high, part) in [(false, Part::Low), (true, Part::High)] {
                let at = if pack2 { shaders::emit::packed_half(console, &packs, at, 2 * ch + u8::from(high)) } else { (!high).then_some((at, ch)) };
                sources.extend(at.map(|at| (at, (target, ch, part))));
            }
        }
    }
    // The clip and cull distances, in the order the position vectors hold them.
    let mut distances: Vec<_> = elements.iter().filter(|e| matches!(e.kind, 6 | 7)).collect();
    distances.sort_by_key(|e| (e.kind, e.index));
    let distances: Vec<(u8, u32, u8)> = distances.iter().flat_map(|e| (e.col..e.col + e.cols).map(|col| (e.kind, e.index, col))).collect();
    let columns = elements
        .iter()
        .map(|e| {
            (e.col..e.col + e.cols)
                .map(|col| {
                    let source = match e.kind {
                        3 => Some((12, col, Part::Whole)),
                        6 | 7 => {
                            let n = distances.iter().position(|&d| d == (e.kind, e.index, col)).expect("listed") as u8;
                            Some((first + n / 4, n % 4, Part::Whole))
                        }
                        0 | 10 => {
                            // A row two entries name: its integer elements the later one's export.
                            let mut of = sources.iter().filter(|s| e.row == Some(u32::from(s.0.0)) && s.0.1 == col);
                            if matches!(e.comp, 8..=10) { of.next() } else { of.last() }.map(|s| s.1)
                        }
                        kind => return Err(format!("an output of kind {kind}")),
                    };
                    Ok(source.filter(|s| exported.contains(&(s.0, s.1))))
                })
                .collect()
        })
        .collect::<Result<_, String>>()?;
    Ok((columns, distances.len()))
}

/// [`Shape::reach`] of a program with `entries`.
/// The outputs of the vertex shader that feeds a pixel translation with
/// inputs `isg` ([`shaders::emit::host::pass_vs`]): the inputs a vertex
/// stage gives (parameters, the position, clip and cull distances), and a
/// position in a row of its own if the translation reads none.
pub fn fed(isg: Vec<shaders::emit::SigElement>) -> Vec<shaders::emit::SigElement> {
    let mut outputs: Vec<_> = isg.into_iter().filter(|e| matches!(e.kind, 0 | 3 | 6 | 7) && e.row.is_some()).collect();
    if !outputs.iter().any(|e| e.kind == 3) {
        let row = outputs.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0);
        outputs.push(shaders::emit::SigElement {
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
    outputs
}

/// [`Shape::draw`] of the pixel program `native`, translated as `shader`:
/// over each pixel of [`SIDE`] by [`SIDE`] a triangle of its own, whose
/// three vertices hold the same item but for where they lie, so every
/// attribute is the same across it (which is all the reference
/// interpolates, [`interp::Start::attributes`]), at depth z with w 1. The
/// stream is the channels of the 32-bit render targets the translation
/// writes, pixel by pixel.
///
/// What such a world does not exercise: an attribute that varies over a
/// primitive (so derivatives of anything but the pixel's position, and a
/// level of detail above the base level that follows from them), w other
/// than 1, more than one sample, and a pixel covered more than once.
pub fn pixel_draw(container: &[u8], native: &NativeProgram, shader: &HostShader) -> Result<Draw, String> {
    let StageIo::Ps { inputs, input_addr, .. } = &native.io else {
        return Err("a pixel program without its stage data".to_owned());
    };
    let (fed, outputs) = (fed(signature(&shader.dxil, shaders::FourCC::ISG1)?), signature(&shader.dxil, shaders::FourCC::OSG1)?);
    let console = signature(container, shaders::FourCC::ISG1)?;
    let rows = fed.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(1);
    let mut item = vec![(false, false); 4 * rows as usize];
    for e in &fed {
        for col in e.col..e.col + e.cols {
            item[4 * e.row.expect("fed") as usize + usize::from(col)] = (e.comp == 9, matches!(e.kind, 6 | 7));
        }
    }
    let (mut stream, mut targets) = (Vec::new(), Vec::new());
    // Depth, or depth no less or no greater than the primitive's; and of a
    // translation without a target the primitive's own, which the pixels
    // it keeps get.
    let depth = outputs.iter().any(|e| matches!(e.kind, 17..=19)) || !outputs.iter().any(|e| e.kind == 16);
    for e in outputs.iter().filter(|e| !matches!(e.kind, 17..=19)) {
        // DXIL component types: 4 and 5 are 32-bit integers, 9 a 32-bit float.
        if e.kind != 16 || !matches!(e.comp, 4 | 5 | 9) {
            return Err(format!("an output the draw does not capture: {}{}", e.name, e.index));
        }
        let target = e.row.ok_or("a render target without a register")? as u8;
        targets.push((target, e.comp == 9));
        stream.extend((e.col..e.col + e.cols).map(|ch| (target, ch, Part::Whole)));
    }
    stream.extend(depth.then_some((8, 0, Part::Whole)));
    let halves = inputs
        .iter()
        .filter(|i| i.fp16)
        .map(|i| {
            let dword = |h| shaders::emit::input_half(&native.io, &console, i.row, h).map(|(r, c)| 4 * u32::from(r) + u32::from(c));
            (i.attr, std::array::from_fn(|h| dword(h as u8).filter(|&k| item.get(k as usize).is_some_and(|e| e.0))))
        })
        .collect();
    Ok(Draw {
        item_dwords: 4 * rows,
        position_row: fed.iter().find(|e| e.kind == 3).and_then(|e| e.row).expect("fed a position"),
        stream,
        pixel: Some(PixelDraw {
            item,
            attributes: inputs.iter().filter(|i| !i.fp16).map(|i| (i.attr, u32::from(i.row))).filter(|a| a.1 < rows).collect(),
            halves,
            loaded: shaders::io::ps_vgprs(*input_addr),
            targets,
            depth,
        }),
        ..Draw::default()
    })
}

fn reach(p: &shaders::ir::Program, res: &resource::Resources, native: &NativeProgram, entries: &[Entry]) -> Vec<(u8, u32)> {
    let mut out: Vec<(u8, u32)> = Vec::new();
    let mut add = |slot: u8, entry: u32| match out.iter_mut().find(|r| r.0 == slot) {
        Some(r) => r.1 = r.1.max(entry + 1),
        None => out.push((slot, entry + 1)),
    };
    for rp in native.layout.iter().filter(|r| r.root == RootType::Table) {
        add(rp.slot, rp.table_offset_dwords / 8);
    }
    for u in native.used.iter().filter(|u| u.root == RootType::Table) {
        add(u.slot, u.table_offset_dwords / 8);
    }
    for e in entries {
        if let Place::Table { slot, entry } = e.place {
            add(slot, entry);
        }
    }
    for &(site, a) in &res.scalar {
        let Some(rp) = native.layout.get(a.param).filter(|r| r.root == RootType::Table && a.dynamic.is_none()) else {
            continue;
        };
        let dwords = match p.blocks[site.0].insts[site.1].fields {
            Fields::Smem { data: Some(shaders::gfx10::Operand::Scalar { dwords, .. }), .. } => u32::from(dwords.max(1)),
            _ => 1,
        };
        add(rp.slot, a.offset.saturating_add(4 * dwords - 1) / 32);
    }
    out.sort_unstable();
    out
}

/// The most a world's dword of class `class` may be ([`world`]), if bounded.
fn class_most(class: Class) -> Option<u64> {
    match class {
        Class::Offset => Some(16 * 15),
        Class::Count => Some(64),
        Class::Coordinate => Some(1),
        Class::Cap => Some(0xFFFF),
        Class::Index => Some(0),
        Class::Float | Class::Whole => None,
    }
}

/// The most the scalar value `v` may be in any world: made of constants and
/// of dwords the world sets at fixed places (`sources`, each a value of its
/// class, `words`) by moves and integer arithmetic. `None`: not bounded so.
fn most(p: &shaders::ir::Program, sources: &[(Word, shaders::ir::Value)], words: &[(Word, Class)], v: shaders::ir::Value, depth: u32) -> Option<u64> {
    use shaders::gfx10::{NULL, Operand};
    use shaders::ir::Reg;
    if depth > 16 {
        return None;
    }
    if let Some(&(word, _)) = sources.iter().find(|s| s.1 == v) {
        return words.iter().find(|w| w.0 == word).and_then(|w| class_most(w.1));
    }
    let (inst, _) = def(p, v)?;
    let Fields::Sop { src, imm, .. } = &inst.fields else {
        return None;
    };
    let operand = |k: usize| -> Option<u64> {
        match *src.get(k)? {
            Operand::Const(c @ 128..=192) => Some(u64::from(c - 128)),
            Operand::Literal(x) => Some(u64::from(x)),
            Operand::Scalar { code: NULL, .. } => Some(0),
            Operand::Scalar { code, .. } => most(p, sources, words, inst.read(Reg::S(code))?, depth + 1),
            _ => None,
        }
    };
    let k = || imm.map(|i| i as i16).filter(|&i| i >= 0).map(|i| i as u64);
    let n = |k: usize| match src.get(k) {
        Some(Operand::Const(c @ 128..=159)) => Some(u32::from(c - 128)),
        Some(Operand::Literal(x)) => Some(x & 31),
        _ => None,
    };
    let r = match inst.name() {
        "s_mov_b32" => operand(0)?,
        "s_add_i32" | "s_add_u32" => operand(0)? + operand(1)?,
        "s_mul_i32" => operand(0)? * operand(1)?,
        "s_mulk_i32" => operand(0)? * k()?,
        "s_addk_i32" => operand(0)? + k()?,
        "s_lshl_b32" => operand(0)? << n(1)?,
        "s_lshr_b32" => operand(0)?,
        "s_and_b32" => match (operand(0), operand(1)) {
            (Some(a), Some(b)) => a.min(b),
            (a, b) => a.or(b)?,
        },
        "s_or_b32" => operand(0)? + operand(1)?,
        "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
            let shift = u32::from(inst.name().as_bytes()[6] - b'0');
            (operand(0)? << shift) + operand(1)?
        }
        _ => return None,
    };
    (r < 1 << 32).then_some(r)
}

/// [`Shape::scalar_reach`].
fn scalar_reach(
    p: &shaders::ir::Program,
    res: &resource::Resources,
    native: &NativeProgram,
    shape: &Shape,
    sources: &[(Word, shaders::ir::Value)],
    words: &Words,
) -> Vec<(Place, u32)> {
    use shaders::gfx10::{NULL, Operand};
    use shaders::ir::Reg;
    let mut out: Vec<(Place, Option<u32>)> = Vec::new();
    let whole: Vec<(Word, Class)> = shape.words.iter().filter(|w| matches!(w.1, Class::Index | Class::Cap) || !shape.fields.iter().any(|f| f.0 == w.0)).copied().collect();
    for d in &res.descriptors {
        let inst = &p.blocks[d.site.0].insts[d.site.1];
        let Fields::Smem { data: Some(Operand::Scalar { dwords, .. }), offset, soffset, .. } = &inst.fields else {
            continue;
        };
        if !inst.name().starts_with("s_buffer_load_dword") {
            continue;
        }
        let Source::Loaded { load, first: 0 } = d.source else {
            continue;
        };
        let Some(a) = res.scalar.iter().find(|s| s.0 == load).map(|s| s.1) else {
            continue;
        };
        let place = match native.layout.get(a.param).map(|r| (r.root, r.slot)) {
            Some((RootType::Table, slot)) if a.dynamic.is_none() && a.offset % 32 == 0 => Place::Table { slot, entry: a.offset / 32 },
            Some((RootType::ResourceHeap, _)) if a.offset % 32 == 0 => {
                match a.dynamic.and_then(|v| heap_pick(p, res, native, words, v)) {
                    Some(pick) => Place::Heap { pick, offset: a.offset / 32 },
                    None => continue,
                }
            }
            _ => continue,
        };
        if !shape.entries.iter().any(|e| e.place == place && matches!(e.kind, Kind::Structured(_))) {
            continue;
        }
        let soff = match *soffset {
            Operand::Scalar { code: NULL, .. } => Some(0),
            Operand::Const(c @ 128..=192) => Some(u64::from(c - 128)),
            Operand::Literal(x) => Some(u64::from(x)),
            // (a word set by fields is not bounded by its class, but an index or a cap, which a world sets whole)
            Operand::Scalar { code, .. } => inst.read(Reg::S(code)).and_then(|v| most(p, sources, &whole, v, 0)),
            _ => None,
        };
        let end = soff
            .filter(|_| *offset >= 0)
            .map(|s| s + *offset as u64 + 4 * u64::from(*dwords))
            .and_then(|e| u32::try_from(e).ok());
        match out.iter_mut().find(|o| o.0 == place) {
            Some(o) => o.1 = o.1.zip(end).map(|(a, b)| a.max(b)),
            None => out.push((place, end)),
        }
    }
    out.into_iter().map(|(place, end)| (place, end.unwrap_or(u32::MAX))).collect()
}

/// The registers an operand names.
fn regs(op: &shaders::gfx10::Operand) -> Vec<shaders::ir::Reg> {
    use shaders::gfx10::Operand;
    use shaders::ir::Reg;
    match *op {
        Operand::Scalar { code, dwords } => (0..dwords).map(|k| Reg::S(code.wrapping_add(k))).collect(),
        Operand::Vector { reg, dwords } => (0..dwords).map(|k| Reg::V(reg.wrapping_add(k))).collect(),
        _ => Vec::new(),
    }
}

/// The bits (lowest, how many) of what `inst` reads in `reg` that it takes
/// as a field: shifted right by a constant, masked with a constant run of
/// low bits, or extracted at constant places.
fn field_of(inst: &shaders::ir::Inst, reg: shaders::ir::Reg) -> Option<(u32, u32)> {
    use shaders::gfx10::Operand;
    let src = match &inst.fields {
        Fields::Valu(v) => &v.src,
        Fields::Sop { src, .. } => src,
        _ => return None,
    };
    let reads = |k: usize| src.get(k).is_some_and(|o| regs(o).contains(&reg));
    let constant = |k: usize| match src.get(k) {
        Some(&Operand::Const(c @ 128..=192)) => Some(u32::from(c) - 128),
        Some(&Operand::Literal(x)) => Some(x),
        _ => None,
    };
    let low = |k: usize| constant(k).filter(|&m| m != u32::MAX && m & m.wrapping_add(1) == 0).map(|m| (0, m.count_ones()));
    let field = match inst.name() {
        "v_lshrrev_b32" if reads(1) => constant(0).map(|n| (n % 32, 32 - n % 32)),
        "s_lshr_b32" if reads(0) => constant(1).map(|n| (n % 32, 32 - n % 32)),
        "v_and_b32" | "s_and_b32" => low(1).filter(|_| reads(0)).or(low(0).filter(|_| reads(1))),
        "v_bfe_u32" if reads(0) => Some((constant(1)? % 32, constant(2)? % 32)),
        "s_bfe_u32" if reads(0) => constant(1).map(|c| (c % 32, c >> 16 & 0x7F)),
        _ => None,
    };
    field.filter(|&(lo, n)| n > 0 && lo + n <= 32 && n < 32)
}

/// Each bit field the program takes of a word of `sources` ([`field_of`]),
/// and the class of the field's own uses ([`classes`] of the field's value)
/// with that of the uses that read the word whole, which take every field.
fn fields(p: &shaders::ir::Program, sources: &[(Word, shaders::ir::Value)]) -> Vec<(Word, u8, u8, Class)> {
    let mut out: Vec<(Word, u8, u8, Class)> = Vec::new();
    let mut whole = Vec::new();
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        for &(reg, v) in &inst.reads {
            // (not a texel's: a world sets an image's channels whole)
            let Some(&(word, _)) = sources.iter().find(|s| s.1 == v && !matches!(s.0, Word::Texel { .. })) else {
                continue;
            };
            let goes: Vec<_> = inst.writes.iter().filter(|w| w.0 != shaders::ir::Reg::Scc).map(|w| (word, w.1)).collect();
            let Some((lo, n)) = field_of(inst, reg) else {
                whole.push((word, inst, reg, goes));
                continue;
            };
            for (_, class) in classes(p, &goes, true) {
                match out.iter_mut().find(|f| (f.0, f.1, f.2) == (word, lo as u8, n as u8)) {
                    Some(f) => f.3 = join(Some(f.3), Some(class), true).unwrap_or(class),
                    None => out.push((word, lo as u8, n as u8, class)),
                }
            }
        }
    }
    // (as 0873f80dd84a3c5c's pixel, x | y << 16 an image's coordinate as it is and x, taken alone, compared)
    for (word, inst, reg, goes) in whole {
        for f in out.iter_mut().filter(|f| f.0 == word) {
            let class = use_class(inst, reg).unwrap_or_else(|| classes(p, &goes, true).pop().map(|c| c.1));
            f.3 = join(Some(f.3), class, true).unwrap_or(f.3);
        }
    }
    out
}

/// The class of the use of `reg` by `inst`, or `None` where the value goes
/// on into what `inst` writes.
fn use_class(inst: &shaders::ir::Inst, reg: shaders::ir::Reg) -> Option<Option<Class>> {
    let within = |ops: &[Option<&shaders::gfx10::Operand>]| ops.iter().flatten().any(|o| regs(o).contains(&reg));
    let address = |hit: bool| Some(hit.then_some(Class::Offset));
    match &inst.fields {
        Fields::Buffer { addr, soffset, .. } => return address(within(&[Some(addr), Some(soffset)])),
        Fields::Smem { base, soffset, .. } => return address(within(&[Some(base), Some(soffset)])),
        Fields::Flat { addr, saddr, .. } => return address(within(&[addr.as_ref(), saddr.as_ref()])),
        Fields::Ds { addr, .. } => return address(within(&[addr.as_ref()])),
        Fields::Image { addr, sampler: None, .. } => return Some(within(&addr.iter().map(Some).collect::<Vec<_>>()).then_some(Class::Coordinate)),
        Fields::Image { .. } | Fields::Exp { .. } => return Some(None),
        _ => {}
    }
    let n = inst.name();
    let float = ["_f32", "_f16", "_f64", "legacy"].iter().any(|s| n.contains(s));
    if n.starts_with("v_cvt_f32_u32") || n.starts_with("v_cvt_f32_i32") || n.starts_with("v_cvt_f32_ubyte") {
        Some(Some(Class::Count))
    } else if n.starts_with("v_cvt_u32_f32") || n.starts_with("v_cvt_i32_f32") {
        Some(Some(Class::Whole))
    } else if n.contains("cmp") {
        Some(Some(if float { Class::Float } else { Class::Count }))
    } else if float {
        Some(Some(Class::Float))
    } else {
        None
    }
}

/// The dwords `p` reads at fixed places, and the values it reads them as.
fn word_sources(p: &shaders::ir::Program, res: &resource::Resources, native: &NativeProgram, words: &Words) -> Vec<(Word, shaders::ir::Value)> {
    use shaders::gfx10::{NULL, Operand};
    use shaders::ir::Value;
    let mut sources: Vec<(Word, Value)> = Vec::new();
    let integer_loads = shaders::emit::integer_image_loads(p);
    for &(v, param, dword) in &res.params {
        if let Some(rp) = native.layout.get(param)
            && rp.root == RootType::Constants
        {
            sources.push((Word::Constant { slot: rp.slot, dword }, v));
        }
    }
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            // A record's dwords, by record index (a typed view's: of channels of 32 bits).
            if let Fields::Buffer { offen: false, idxen: true, soffset: Operand::Scalar { code: NULL, .. } | Operand::Const(128), offset, .. } = inst.fields
                && (inst.name().starts_with("buffer_load_dword") || inst.name().starts_with("buffer_load_format_") && !inst.name().contains("_d16"))
                && let Some(d) = res.descriptors.iter().find(|d| d.site == (b, i))
                && let Source::Loaded { load, first: 0 } = d.source
                && let Some(a) = res.scalar.iter().find(|s| s.0 == load).map(|s| s.1)
                && let Some(rp) = native.layout.get(a.param)
                && rp.root == RootType::Table
                && a.dynamic.is_none()
                && a.offset % 32 == 0
            {
                let place = Place::Table { slot: rp.slot, entry: a.offset / 32 };
                for (k, &(_, v)) in inst.writes.iter().enumerate() {
                    sources.push((Word::Field { place, byte: u32::from(offset) + 4 * k as u32 }, v));
                }
                continue;
            }
            // An image of integers' texels.
            if inst.name().starts_with("image_load")
                && integer_loads.contains(&(b, i))
                && let Some(d) = res.descriptors.iter().find(|d| d.site == (b, i) && d.role != resource::Role::Sampler)
                && let Source::Loaded { load, first: 0 } = d.source
                && let Some(a) = res.scalar.iter().find(|s| s.0 == load).map(|s| s.1)
                && a.offset % 32 == 0
            {
                let place = match native.layout.get(a.param).map(|r| (r.root, r.slot)) {
                    Some((RootType::Table, slot)) if a.dynamic.is_none() => Some(Place::Table { slot, entry: a.offset / 32 }),
                    Some((RootType::ResourceHeap, _)) => a.dynamic.and_then(|v| heap_pick(p, res, native, words, v)).map(|pick| Place::Heap { pick, offset: a.offset / 32 }),
                    _ => None,
                };
                if let Some(place) = place {
                    sources.extend(inst.writes.iter().map(|&(_, v)| (Word::Texel { place }, v)));
                }
                continue;
            }
            let Fields::Smem { offset, soffset, .. } = &inst.fields else {
                continue;
            };
            let fixed = matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128)) && *offset >= 0;
            if !fixed {
                continue;
            }
            let name = inst.name();
            let place = if name.starts_with("s_buffer_load_dword") {
                let Some(d) = res.descriptors.iter().find(|d| d.site == (b, i)) else {
                    continue;
                };
                let load = match &d.source {
                    Source::Loaded { load, first: 0 } => *load,
                    // A V# built around a root view's address: that view's dwords.
                    Source::Built { address: a, .. } => match native.layout.get(a.param) {
                        Some(rp) if rp.root == RootType::Descriptor && a.dynamic.is_none() => {
                            sources.extend(inst.writes.iter().enumerate().map(|(k, &(_, v))| {
                                (Word::Root { slot: rp.slot, byte: a.offset.wrapping_add(*offset as u32 + 4 * k as u32) }, v)
                            }));
                            continue;
                        }
                        _ => continue,
                    },
                    _ => continue,
                };
                let Some(a) = res.scalar.iter().find(|s| s.0 == load).map(|s| s.1) else {
                    continue;
                };
                match native.layout.get(a.param).map(|r| (r.root, r.slot)) {
                    Some((RootType::Table, slot)) if a.dynamic.is_none() && a.offset % 32 == 0 => {
                        Some(Place::Table { slot, entry: a.offset / 32 })
                    }
                    Some((RootType::ResourceHeap, _)) if a.offset % 32 == 0 => {
                        a.dynamic.and_then(|v| heap_pick(p, res, native, words, v)).map(|pick| Place::Heap { pick, offset: a.offset / 32 })
                    }
                    _ => None,
                }
                .map(|place| (Some(place), 0))
            } else if name.starts_with("s_load_dword") {
                let Some(a) = res.scalar.iter().find(|s| s.0 == (b, i)).map(|s| s.1) else {
                    continue;
                };
                match native.layout.get(a.param) {
                    Some(rp) if rp.root == RootType::Descriptor && a.dynamic.is_none() => Some((None, rp.slot)),
                    _ => None,
                }
            } else {
                None
            };
            let Some((place, slot)) = place else {
                continue;
            };
            for (k, &(_, v)) in inst.writes.iter().enumerate() {
                let byte = *offset as u32 + 4 * k as u32;
                sources.push((
                    match place {
                        Some(place) => Word::View { place, byte },
                        None => Word::Root { slot, byte },
                    },
                    v,
                ));
            }
        }
    }
    sources
}

/// What each dword `p` reads at a fixed place (`sources`) feeds (the most
/// telling of its uses, followed through integer arithmetic and moves).
/// The higher of two classes; in a bit field ([`fields`]) an image's
/// coordinate over an address term: a field that is both is almost always x
/// or y feeding pitch * y + x, which small values suit both ways.
fn join(a: Option<Class>, b: Option<Class>, field: bool) -> Option<Class> {
    match (a, b) {
        (Some(Class::Coordinate), Some(Class::Offset)) | (Some(Class::Offset), Some(Class::Coordinate)) if field => Some(Class::Coordinate),
        _ => a.max(b),
    }
}

fn classes(p: &shaders::ir::Program, sources: &[(Word, shaders::ir::Value)], field: bool) -> Vec<(Word, Class)> {
    use shaders::ir::{Reg, Value};
    use std::collections::HashMap;
    let mut uses: HashMap<Value, Vec<(&shaders::ir::Inst, Reg)>> = HashMap::new();
    let mut phi_uses: HashMap<Value, Vec<Value>> = HashMap::new();
    for block in &p.blocks {
        for phi in &block.phis {
            for &a in &phi.args {
                phi_uses.entry(a).or_default().push(phi.value);
            }
        }
        for inst in &block.insts {
            for &(reg, v) in &inst.reads {
                uses.entry(v).or_default().push((inst, reg));
            }
        }
    }
    // Whether a value counts a walk's passes ([`walk_count`]), worked out once each.
    let walks = std::cell::RefCell::new(HashMap::new());
    let walking = |o| *walks.borrow_mut().entry(o).or_insert_with(|| walk_count(p, o));
    let mut out = std::collections::BTreeMap::new();
    for &(word, v) in sources {
        let mut seen = std::collections::HashSet::from([v]);
        let mut todo = vec![v];
        let mut class = None;
        while let Some(x) = todo.pop() {
            if seen.len() > 256 {
                break;
            }
            let mut next = |y: Value| {
                if seen.insert(y) {
                    todo.push(y);
                }
            };
            for &y in phi_uses.get(&x).into_iter().flatten() {
                next(y);
            }
            for &(inst, reg) in uses.get(&x).into_iter().flatten() {
                match use_class(inst, reg) {
                    Some(Some(Class::Count)) if inst.reads.iter().any(|&(_, o)| o != x && walking(o)) => class = join(class, Some(Class::Cap), field),
                    Some(c) => class = join(class, c, field),
                    None => inst.writes.iter().filter(|w| w.0 != Reg::Scc).for_each(|w| next(w.1)),
                }
            }
        }
        if let Some(c) = class {
            out.entry(word).and_modify(|o| *o = join(Some(*o), Some(c), field).unwrap_or(c)).or_insert(c);
        }
    }
    out.into_iter().collect()
}

/// Bytes per element of a structured view picked from the heap: its stride
/// is the world's (the console's descriptor and the host's table of strides
/// say it alike), as large as an element's offsets may reach.
const HEAP_STRIDE: u32 = 256;

/// Whether `v` counts the passes of a loop that walks a ray-tracing structure:
/// a phi of the loop's first block that the loop adds to, or that sum, with a
/// node test in the loop (the blocks that reach the one the sum comes back
/// from without passing the first, the entry not among them).
fn walk_count(p: &shaders::ir::Program, v: shaders::ir::Value) -> bool {
    let sum = |x| def(p, x).map(|d| d.0).filter(|i| i.name().contains("_add_"));
    let phi = |x| p.blocks.iter().enumerate().find_map(|(b, block)| Some((b, block.phis.iter().find(|f| f.value == x)?)));
    let counts = [Some(v), sum(v).and_then(|i| i.reads.iter().map(|r| r.1).find(|&r| phi(r).is_some()))];
    counts.into_iter().flatten().any(|c| {
        let Some((head, f)) = phi(c) else { return false };
        f.args.iter().zip(&p.blocks[head].preds).any(|(&a, &from)| {
            let (mut body, mut todo) = (vec![head, from], vec![from]);
            while let Some(b) = todo.pop() {
                for &q in p.blocks[b].preds.iter().filter(|_| b != head) {
                    if !body.contains(&q) {
                        body.push(q);
                        todo.push(q);
                    }
                }
            }
            sum(a).is_some_and(|i| i.reads.iter().any(|r| r.1 == c))
                && !body.contains(&0)
                && body.iter().any(|&b| p.blocks[b].insts.iter().any(|i| i.name().starts_with("image_bvh")))
        })
    })
}

/// The instruction that writes `v`, and where.
fn def(p: &shaders::ir::Program, v: shaders::ir::Value) -> Option<(&shaders::ir::Inst, resource::Site)> {
    p.blocks.iter().enumerate().find_map(|(b, block)| {
        block.insts.iter().enumerate().find_map(|(i, inst)| inst.writes.iter().any(|w| w.1 == v).then_some((inst, (b, i))))
    })
}

/// The dword the world sets that view heap index `v` (a byte offset: a
/// descriptor index times 32) comes from: a root constant or a table's
/// constants at a fixed offset, shifted left by 5, or a field of records
/// ([`lane_picks`]). Through phis, whose other values are those of lanes
/// that do not reach the load (written under other exec masks): the values
/// that make an index make the same. Where they or a select take it from
/// dwords at fixed places, the first ([`heap_picks`]).
fn heap_pick(p: &shaders::ir::Program, res: &resource::Resources, native: &NativeProgram, words: &Words, v: shaders::ir::Value) -> Option<Pick> {
    heap_picks(p, res, native, words, v, 5).map(|picks| picks[0])
}

/// The picks of [`heap_pick`] of an index shifted left by `shift` (a heap
/// of descriptors of 2^`shift` bytes): one, or, where phis or a select of scalars
/// ([`scalars`]) take the index from more than one, those, each a dword at
/// a fixed place ([`Shape::same`]).
fn heap_picks(p: &shaders::ir::Program, res: &resource::Resources, native: &NativeProgram, words: &Words, v: shaders::ir::Value, shift: u32) -> Option<Vec<Pick>> {
    let mut picks: Vec<Pick> = leaves(p, v)?.into_iter().filter_map(|l| leaf_pick(p, res, native, words, l, shift)).flatten().collect();
    picks.sort_unstable();
    picks.dedup();
    let fixed = picks.iter().all(|q| matches!(q, Pick::Constant { .. } | Pick::Table { .. }));
    (picks.len() == 1 || picks.len() > 1 && fixed).then_some(picks)
}

/// [`heap_picks`] of a value no phi makes.
fn leaf_pick(p: &shaders::ir::Program, res: &resource::Resources, native: &NativeProgram, words: &Words, v: shaders::ir::Value, shift: u32) -> Option<Vec<Pick>> {
    use shaders::gfx10::Operand;
    use shaders::ir::Reg;
    let (inst, _) = def(p, v)?;
    if matches!(inst.name(), "v_readfirstlane_b32" | "v_lshlrev_b32") {
        return lane_picks(p, res, native, words, inst, shift);
    }
    let Fields::Sop { src, .. } = &inst.fields else {
        return None;
    };
    let by = match src.get(1) {
        Some(&Operand::Const(c)) => u32::from(c).wrapping_sub(128),
        Some(&Operand::Literal(x)) => x,
        _ => return None,
    };
    if inst.name() != "s_lshl_b32" || by != shift {
        return None;
    }
    let Some(&Operand::Scalar { code, .. }) = src.first() else {
        return None;
    };
    scalar_picks(p, res, native, words, inst.read(Reg::S(code))?)
}

/// The picks of a heap index shifted from scalar `x` ([`leaf_pick`]).
fn scalar_picks(p: &shaders::ir::Program, res: &resource::Resources, native: &NativeProgram, words: &Words, mut x: shaders::ir::Value) -> Option<Vec<Pick>> {
    use shaders::gfx10::Operand;
    use shaders::ir::Reg;
    loop {
        if let Some(&(_, param, dword)) = res.params.iter().find(|q| q.0 == x) {
            let rp = native.layout.get(param)?;
            return (rp.root == RootType::Constants).then_some(vec![Pick::Constant { slot: rp.slot, dword }]);
        }
        // (through phis, as [`heap_picks`]: the values of those that make an index)
        let all = leaves(p, x)?;
        if all != [x] {
            let picks: Vec<Pick> = all.into_iter().filter_map(|l| scalar_picks(p, res, native, words, l)).flatten().collect();
            return (!picks.is_empty()).then_some(picks);
        }
        let (inst, site) = def(p, x)?;
        // (a mask that keeps every index the world makes)
        let keeps = |o: &Operand| match *o {
            Operand::Literal(m) => m >= 0xFFFF,
            Operand::Scalar { code, .. } => inst.read(Reg::S(code)).and_then(|m| def(p, m)).is_some_and(|(m, _)| {
                matches!((&m.fields, m.name()), (Fields::Sop { src, .. }, "s_mov_b32") if matches!(src.first(), Some(&Operand::Literal(m)) if m >= 0xFFFF))
            }),
            _ => false,
        };
        match (&inst.fields, inst.name()) {
            (Fields::Sop { src, .. }, "s_mov_b32" | "s_mov_b64") => {
                let Some(&Operand::Scalar { code, .. }) = src.first() else {
                    return None;
                };
                x = inst.read(Reg::S(code + inst.writes.iter().position(|w| w.1 == x)? as u8))?;
            }
            (_, "v_readfirstlane_b32") => {
                let mut picks = Vec::new();
                for s in scalars(p, inst, 0..1)? {
                    picks.extend(scalar_picks(p, res, native, words, s)?);
                }
                return Some(picks);
            }
            (Fields::Sop { src, .. }, "s_and_b32") => {
                let (Some(a), Some(b)) = (src.first(), src.get(1)) else {
                    return None;
                };
                let kept = if keeps(b) { a } else if keeps(a) { b } else { return None };
                let &Operand::Scalar { code, .. } = kept else {
                    return None;
                };
                x = inst.read(Reg::S(code))?;
            }
            (Fields::Smem { .. }, name) if name.starts_with("s_buffer_load_dword") => {
                let (slot, entry) = loaded_view(res, native, site)?;
                return Some(vec![match loaded_dwords(p, words, inst, inst.writes.iter().position(|w| w.1 == x)? as u32) {
                    Some((0, byte)) => Pick::Table { slot, entry, byte },
                    Some((stride, byte)) => Pick::Every { slot, entry, float: false, stride, byte },
                    None => Pick::Every { slot, entry, float: false, stride: 4, byte: 0 },
                }]);
            }
            _ => return None,
        }
    }
}

/// The scalars operands `src` of `first` (`v_readfirstlane_b32`'s, say) take one of: those a VGPR is
/// moved or selected from (`v_mov_b32`, `v_cndmask_b32`), through phis.
fn scalars(p: &shaders::ir::Program, first: &shaders::ir::Inst, src: std::ops::Range<usize>) -> Option<Vec<shaders::ir::Value>> {
    use shaders::gfx10::Operand;
    use shaders::ir::Reg;
    let (mut out, mut todo) = (Vec::new(), vec![(first, src)]);
    while let Some((inst, n)) = todo.pop() {
        let Fields::Valu(va) = &inst.fields else {
            return None;
        };
        if va.abs != 0 || va.neg != 0 || va.sdwa.is_some() || va.dpp.is_some() || out.len() + todo.len() > 16 {
            return None;
        }
        for op in va.src.get(n)? {
            match *op {
                Operand::Scalar { code, .. } => out.push(inst.read(Reg::S(code))?),
                Operand::Vector { reg, .. } => {
                    for v in leaves(p, inst.read(Reg::V(reg))?)? {
                        let (inst, _) = def(p, v)?;
                        todo.push((inst, match inst.name() {
                            "v_mov_b32" => 0..1,
                            "v_cndmask_b32" => 0..2,
                            _ => return None,
                        }));
                    }
                }
                _ => return None,
            }
        }
    }
    Some(out)
}

/// The view at a table entry (slot, entry) the scalar buffer load at
/// `site` reads.
fn loaded_view(res: &resource::Resources, native: &NativeProgram, site: (usize, usize)) -> Option<(u8, u32)> {
    let d = res.descriptors.iter().find(|d| d.site == site)?;
    let Source::Loaded { load, first: 0 } = d.source else {
        return None;
    };
    let a = res.scalar.iter().find(|s| s.0 == load)?.1;
    let rp = native.layout.get(a.param)?;
    (rp.root == RootType::Table && a.dynamic.is_none() && a.offset % 32 == 0).then_some((rp.slot, a.offset / 32))
}

/// Where dword `k` of scalar buffer load `inst` lies in its view: the
/// dword at `byte` of every `stride` bytes (stride 0: the one dword), as
/// far as its offset's arithmetic shows; else as far as it does with
/// `words` as 0 (marked so); `None` where neither does.
fn loaded_dwords(p: &shaders::ir::Program, words: &Words, inst: &shaders::ir::Inst, k: u32) -> Option<(u32, u32)> {
    use shaders::gfx10::{NULL, Operand};
    use shaders::ir::Reg;
    let Fields::Smem { offset, soffset, .. } = &inst.fields else {
        return None;
    };
    let at = |words: &Words| {
        let (stride, c) = match *soffset {
            Operand::Scalar { code: NULL, .. } | Operand::Const(128) if *offset >= 0 => (0, 0),
            Operand::Scalar { code, .. } => inst.read(Reg::S(code)).map_or((1, 0), |v| record(p, words, v, 0)),
            _ => (1, 0),
        };
        let byte = c.wrapping_add(*offset as u32).wrapping_add(4 * k);
        match stride {
            0 => Some((0, byte)),
            _ if stride % 4 == 0 && byte % 4 == 0 => Some((stride, byte % stride)),
            _ => None,
        }
    };
    at(&[]).or_else(|| at(words))
}

/// The values no phi makes that `v` is one of, through phis (`None`: too
/// many to follow).
fn leaves(p: &shaders::ir::Program, v: shaders::ir::Value) -> Option<Vec<shaders::ir::Value>> {
    let (mut seen, mut todo, mut out) = (vec![v], vec![v], Vec::new());
    while let Some(x) = todo.pop() {
        match p.blocks.iter().flat_map(|b| &b.phis).find(|f| f.value == x) {
            Some(phi) => {
                for &a in &phi.args {
                    if !seen.contains(&a) {
                        seen.push(a);
                        todo.push(a);
                    }
                }
            }
            None => out.push(x),
        }
        if seen.len() > 64 {
            return None;
        }
    }
    Some(out)
}

/// The values `v` is worked out from, through any instruction (but its
/// EXEC: which lanes run) and phi.
fn made_of(p: &shaders::ir::Program, v: shaders::ir::Value) -> Vec<shaders::ir::Value> {
    use shaders::ir::{EXEC, Reg};
    let lanes = |r: &Reg| matches!(*r, Reg::S(c) if c & !1 == EXEC);
    let mut seen = vec![v];
    let mut at = 0;
    while let Some(&x) = seen.get(at).filter(|_| seen.len() <= 256) {
        at += 1;
        let phi = p.blocks.iter().flat_map(|b| &b.phis).find(|f| f.value == x).map(|f| f.args.clone());
        let read = def(p, x).map(|(inst, _)| inst.reads.iter().filter(|r| !lanes(&r.0)).map(|r| r.1).collect());
        for y in phi.or(read).unwrap_or_default() {
            if !seen.contains(&y) {
                seen.push(y);
            }
        }
    }
    seen
}

/// Values of dwords the world sets at fixed places, and (with their place)
/// of fields of records the program reads at offsets it computes, each
/// marked where an index's offset is worked out with it (as 0:
/// [`Class::Index`]).
type Words = [(shaders::ir::Value, Option<Word>, std::cell::Cell<bool>)];

/// `(stride, c)` where scalar `v` is some multiple of `stride` plus `c`
/// as far as its arithmetic shows, `words` taken as 0 (stride 0: `v` is
/// `c`; 1: nothing known).
fn record(p: &shaders::ir::Program, words: &Words, v: shaders::ir::Value, depth: u32) -> (u32, u32) {
    use shaders::gfx10::{NULL, Operand};
    use shaders::ir::Reg;
    if let Some(w) = words.iter().find(|w| w.0 == v) {
        w.2.set(true);
        return (0, 0);
    }
    let Some((inst, _)) = def(p, v).filter(|_| depth < 16) else {
        return (1, 0);
    };
    // A lane's copy of a scalar: that scalar.
    if let (Fields::Valu(va), "v_readlane_b32" | "v_readfirstlane_b32") = (&inst.fields, inst.name())
        && let Some(&Operand::Vector { reg, .. }) = va.src.first()
        && let Some((m, _)) = inst.read(Reg::V(reg)).and_then(|x| merged(p, x)).and_then(|x| def(p, x))
        && let (Fields::Valu(mv), "v_mov_b32") = (&m.fields, m.name())
        && let Some(&Operand::Scalar { code, .. }) = mv.src.first()
    {
        return m.read(Reg::S(code)).map_or((1, 0), |x| record(p, words, x, depth + 1));
    }
    let Fields::Sop { src, imm, .. } = &inst.fields else {
        return (1, 0);
    };
    let operand = |k: usize| match src.get(k) {
        Some(&Operand::Const(c @ 128..=192)) => (0, u32::from(c - 128)),
        Some(&Operand::Literal(x)) => (0, x),
        Some(&Operand::Scalar { code: NULL, .. }) => (0, 0),
        Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)).map_or((1, 0), |x| record(p, words, x, depth + 1)),
        _ => (1, 0),
    };
    let k = || (0, imm.unwrap_or(0) as i16 as u32);
    let add = |(s, a): (u32, u32), (t, b): (u32, u32)| (gcd(s, t), a.wrapping_add(b));
    let mul = |(s, a): (u32, u32), (t, b): (u32, u32)| match (s, t) {
        (0, _) => (t.wrapping_mul(a), b.wrapping_mul(a)),
        (_, 0) => (s.wrapping_mul(b), a.wrapping_mul(b)),
        _ => (1, 0),
    };
    let shl = |x: (u32, u32), n: u32| mul(x, (0, 1 << (n & 31)));
    match inst.name() {
        "s_mov_b32" => operand(0),
        "s_movk_i32" => k(),
        "s_add_i32" | "s_add_u32" => add(operand(0), operand(1)),
        "s_addk_i32" => add(operand(0), k()),
        "s_mul_i32" => mul(operand(0), operand(1)),
        "s_mulk_i32" => mul(operand(0), k()),
        "s_lshl_b32" => match operand(1) {
            (0, n) => shl(operand(0), n),
            _ => (1, 0),
        },
        name @ ("s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32") => {
            add(shl(operand(0), u32::from(name.as_bytes()[6] - b'0')), operand(1))
        }
        // (bits below an offset's alignment: added, as 0743686596b14ec9's `s41 | 4`)
        "s_or_b32" => match (operand(0), operand(1)) {
            ((0, a), (0, b)) => (0, a | b),
            ((s, a), (0, b)) | ((0, b), (s, a)) if u64::from(b) < 1 << (s | a).trailing_zeros() => (s, a | b),
            _ => (1, 0),
        },
        name => match (operand(0), operand(1)) {
            ((0, a), (0, b)) => match name {
                "s_lshr_b32" => (0, a >> (b & 31)),
                "s_and_b32" => (0, a & b),
                "s_xor_b32" => (0, a ^ b),
                "s_sub_i32" | "s_sub_u32" => (0, a.wrapping_sub(b)),
                "s_bfe_u32" => (0, (a >> (b & 31)) & ((1u64 << (b >> 16 & 0x7F).min(32)) - 1) as u32),
                _ => (1, 0),
            },
            _ => (1, 0),
        },
    }
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The one value `v` is, through phis that merge only it (and each other).
fn merged(p: &shaders::ir::Program, v: shaders::ir::Value) -> Option<shaders::ir::Value> {
    match leaves(p, v)?[..] {
        [one] => Some(one),
        _ => None,
    }
}

/// The picks of the heap index `index` makes (or the lane's that
/// `v_readfirstlane_b32` `index` takes), shifted left by `shift`: [`Pick::Field`] of a lane's
/// dword of a record, as a number or a float (`v_cvt_u32_f32`), masked or not; or those of
/// the scalars the lanes choose among ([`scalars`]), each a dword the world sets alike.
fn lane_picks(p: &shaders::ir::Program, res: &resource::Resources, native: &NativeProgram, words: &Words, index: &shaders::ir::Inst, shift: u32) -> Option<Vec<Pick>> {
    use shaders::gfx10::{NULL, Operand};
    use shaders::ir::{Reg, Value};
    // The value an operand reads, and the one it is through phis that merge only it.
    let operand = |inst: &shaders::ir::Inst, k: usize| -> Option<Value> {
        let Fields::Valu(va) = &inst.fields else {
            return None;
        };
        let Some(&Operand::Vector { reg, .. }) = va.src.get(k) else {
            return None;
        };
        inst.read(Reg::V(reg))
    };
    let read = |inst: &shaders::ir::Inst, k: usize| merged(p, operand(inst, k)?);
    let constant = |inst: &shaders::ir::Inst, k: usize| match &inst.fields {
        Fields::Valu(va) => match va.src.get(k) {
            Some(&Operand::Const(c @ 128..=192)) => Some(u32::from(c - 128)),
            Some(&Operand::Literal(x)) => Some(x),
            _ => None,
        },
        _ => None,
    };
    let shifted = if index.name() == "v_readfirstlane_b32" { def(p, read(index, 0)?)?.0 } else { index };
    if shifted.name() != "v_lshlrev_b32" || constant(shifted, 0) != Some(shift) {
        return None;
    }
    // A lane's record dword, the value shifted is; through phis, as [`heap_pick`], whose
    // other values are those of lanes that do not reach the load.
    let field = |mut v: Value| -> Option<Pick> {
        let mut float = false;
        loop {
            let (inst, site) = def(p, v)?;
            match inst.name() {
                "v_mov_b32" => v = read(inst, 0)?,
                "v_cvt_u32_f32" if !float => {
                    float = true;
                    v = read(inst, 0)?;
                }
                // (a mask that keeps every index the world makes)
                "v_and_b32" if constant(inst, 0).is_some_and(|m| m >= 0xFFFF) => v = read(inst, 1)?,
                name if name.starts_with("buffer_load_dword") => {
                    let Fields::Buffer { offen, soffset, offset, .. } = inst.fields else {
                        return None;
                    };
                    let fixed = !offen && matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128));
                    let k = inst.writes.iter().position(|w| w.1 == v)? as u32;
                    let d = res.descriptors.iter().find(|d| d.site == site)?;
                    let Source::Loaded { load, first: 0 } = d.source else {
                        return None;
                    };
                    let a = res.scalar.iter().find(|s| s.0 == load)?.1;
                    let rp = native.layout.get(a.param)?;
                    if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
                        return None;
                    }
                    let (slot, entry) = (rp.slot, a.offset / 32);
                    return Some(if fixed {
                        Pick::Field { slot, entry, byte: u32::from(offset) + 4 * k, float }
                    } else {
                        Pick::Every { slot, entry, float, stride: 4, byte: 0 }
                    });
                }
                _ => return None,
            }
        }
    };
    let mut picks = leaves(p, operand(shifted, 1)?)?.into_iter().filter_map(field);
    if let Some(pick) = picks.next() {
        return picks.all(|q| q == pick).then_some(vec![pick]);
    }
    let chosen = scalars(p, shifted, 1..2)?.into_iter().map(|s| scalar_picks(p, res, native, words, s));
    chosen.collect::<Option<Vec<_>>>().map(|picks| picks.concat())
}

fn source_name(s: &Source) -> &'static str {
    match s {
        Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => "each lane's own",
        _ => "an unknown source",
    }
}

/// A seed with this bit makes a world of special values: a quarter of its
/// floats ([`SPECIALS`]) in place of well-scaled ones.
pub const SPECIAL: u64 = 1 << 32;

/// A seed with this bit makes a world whose sampled images hold one texel
/// a level, sampled without a border: what a sample gives then hangs on
/// the level it picks alone, not on how a level is filtered.
pub const LEVELS: u64 = 1 << 33;

/// The floats a world of a [`SPECIAL`] seed holds: infinities, NaNs (quiet,
/// signalling, all ones), zeros of both signs, denormals, the largest and
/// smallest magnitudes, and integers past a float's exact ones.
const SPECIALS: [u32; 16] = [
    0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0x7F80_0001, 0xFFFF_FFFF, 0x0000_0000, 0x8000_0000, 0x0000_0001,
    0x807F_FFFF, 0x0080_0000, 0x7F7F_FFFF, 0xFF7F_FFFF, 0x7149_F2CA, 0x0DA2_4260, 0x4B80_0001, 0xCB80_0000,
];

/// A deterministic generator (SplitMix64), and whether its floats are
/// sometimes special ([`SPECIAL`]).
#[derive(Debug, Clone)]
pub struct Rng(u64, bool);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15, seed & SPECIAL != 0)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Below `n` (> 0).
    pub fn below(&mut self, n: u32) -> u32 {
        (((self.next_u64() >> 32) * u64::from(n)) >> 32) as u32
    }

    fn float(&mut self, lo: f32, hi: f32) -> u32 {
        if self.1 && self.below(4) == 0 {
            return SPECIALS[self.below(SPECIALS.len() as u32) as usize];
        }
        self.finite(lo, hi)
    }

    /// A float from `lo` to `hi`, never special.
    fn finite(&mut self, lo: f32, hi: f32) -> u32 {
        let t = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        (lo + (hi - lo) * t).to_bits()
    }

    /// A plausible dword of data: a well-scaled float, a small integer or
    /// index (below `indices`), four small bytes, or two halves.
    pub fn dword(&mut self, indices: u32) -> u32 {
        match self.below(100) {
            0..35 => self.float(-2.0, 2.0),
            35..50 => self.float(0.0, 1.0),
            50..65 => self.below(16),
            65..80 => self.below(indices.max(1)),
            80..90 => u32::from_le_bytes([0; 4].map(|_: u8| self.below(indices.clamp(1, 64)) as u8)),
            _ => {
                let h = |r: &mut Rng| u32::from(half(f32::from_bits(r.float(-2.0, 2.0))));
                h(self) | h(self) << 16
            }
        }
    }
}

/// The half nearest `f` (truncated mantissa: any half will do; an
/// infinity or a NaN stays one).
fn half(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = (b >> 16 & 0x8000) as u16;
    if !f.is_finite() {
        return sign | 0x7C00 | u16::from(f.is_nan()) << 9 | (b >> 13 & 0x1FF) as u16;
    }
    let exp = (b >> 23 & 0xFF) as i32 - 127 + 15;
    if exp <= 0 {
        return sign;
    }
    sign | (exp.min(30) as u16) << 10 | (b >> 13 & 0x3FF) as u16
}

/// One buffer of the world, or one image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Buffer {
    /// Its console virtual address (on 256 bytes); an image's T# base.
    pub address: u64,
    /// An image's: its levels one after another, each as
    /// [`interp::ImageLayout`] lays it out. Shared by the world's copies and the reference's
    /// memory until one writes it ([`Arc::make_mut`]).
    pub bytes: Arc<Vec<u8>>,
    /// What it is, for reports.
    pub label: String,
    /// An image's T#, its view's: the whole image, which the console reads
    /// texels of at their place in `bytes` ([`Noted::texel`]).
    pub image: Option<interp::ImageDescriptor>,
}

/// A view of a whole buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct View {
    pub buffer: usize,
    pub kind: Kind,
    pub uav: bool,
}

/// A descriptor table: its console address and its entries' views.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Table {
    pub slot: u8,
    pub address: u64,
    pub entries: Vec<Option<usize>>,
}

/// Everything a dispatch reads, both ways.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct World {
    pub seed: u64,
    pub groups: [u32; 3],
    pub buffers: Vec<Buffer>,
    pub views: Vec<View>,
    pub tables: Vec<Table>,
    /// The view heap's views by index: the views the program picks from it.
    pub heap: Vec<Option<usize>>,
    /// Root views: root parameter, kind, buffer.
    pub roots: Vec<(u8, ResourceType, usize)>,
    /// Root constants: root parameter, its dwords.
    pub constants: Vec<(u8, Vec<u32>)>,
    /// What a geometry program's world draws ([`Draw`]).
    pub drawn: Option<Drawn>,
    /// The sampler heap's samplers: index, S#.
    pub samplers: Vec<(u32, interp::SamplerDescriptor)>,
}

/// The buffers of a geometry or vertex program's draw: its vertices' (an
/// item of `stride` bytes each, three a triangle) and the stream output's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Drawn {
    pub vertices: usize,
    pub stride: u32,
    pub stream: usize,
    /// How many times the vertices are drawn.
    pub instances: u32,
}

/// Where the world lies in console memory.
pub const HEAP_ADDRESS: u64 = 0x1000_0000;
pub const SAMPLER_HEAP_ADDRESS: u64 = 0x1800_0000;
pub const SPILL_ADDRESS: u64 = 0x2000_0000;
pub const BUFFER_ADDRESS: u64 = 0x1_0000_0000;
/// Bytes between buffers.
const BUFFER_SPACING: u64 = 1 << 24;
/// Bytes of the view heap, and between the tables after it.
const HEAP_BYTES: u64 = 0x10_0000;

/// Elements of a view the world makes (and the indices it writes, below it).
pub const ELEMENTS: u32 = 256;

/// The world of `seed` for `native` of shape `shape`.
pub fn world(native: &NativeProgram, shape: &Shape, seed: u64) -> World {
    let mut rng = Rng::new(seed);
    let mut w = World {
        seed,
        groups: [2, 1, 1],
        buffers: Vec::new(),
        views: Vec::new(),
        tables: Vec::new(),
        heap: Vec::new(),
        roots: Vec::new(),
        constants: Vec::new(),
        drawn: None,
        samplers: Vec::new(),
    };
    let new_buffer = |w: &mut World, rng: &mut Rng, bytes: usize, label: String| {
        let address = BUFFER_ADDRESS + w.buffers.len() as u64 * BUFFER_SPACING;
        let mut words = Vec::with_capacity(bytes + 3);
        (0..bytes.div_ceil(4)).for_each(|_| words.extend(rng.dword(ELEMENTS).to_le_bytes()));
        words.truncate(bytes);
        w.buffers.push(Buffer { address, bytes: words.into(), label, image: None });
        w.buffers.len() - 1
    };
    for rp in &native.layout {
        if rp.root == RootType::Constants && !w.constants.iter().any(|c| c.0 == rp.slot) {
            let values = (0..rp.sgprs)
                .map(|_| match rng.below(4) {
                    0 | 1 => rng.below(32),
                    2 => rng.float(0.25, 4.0),
                    _ => rng.below(ELEMENTS),
                })
                .collect();
            w.constants.push((rp.slot, values));
        }
    }
    let new_view = |w: &mut World, rng: &mut Rng, e: &Entry, label: String| {
        let other = shape.untyped.iter().find(|u| u.0 == e.place && seed % 2 == 0);
        let e = &Entry { kind: other.map_or(e.kind, |u| u.1), ..*e };
        let what = if e.uav { "u" } else { "t" };
        if let Kind::Image(u) = e.kind {
            let address = BUFFER_ADDRESS + w.buffers.len() as u64 * BUFFER_SPACING;
            let (d, mut bytes) = image(rng, u, e.uav, address);
            if seed & LEVELS != 0 && u.filtered {
                level_constant(&d, &mut bytes);
            }
            let label = format!("{label} ({what} {}{} format {} {}x{}x{}, {} levels)", ["1D", "2D", "3D", "cube", "1D", "2D"][usize::from(d.ty - 8)],
                if d.ty >= 12 { " array" } else { "" }, d.format, d.width, d.height, u32::from(d.depth) + 1, d.max_mip + 1);
            w.buffers.push(Buffer { address, bytes: bytes.into(), label, image: Some(d) });
            w.views.push(View { buffer: w.buffers.len() - 1, kind: e.kind, uav: e.uav });
            return w.views.len() - 1;
        }
        let bytes = match e.kind {
            Kind::Raw => 16 << 10,
            Kind::Structured(stride) => {
                // As many records as its scalar loads reach bytes, as fit.
                let reach = shape.scalar_reach.iter().find(|r| r.0 == e.place).map_or(0, |r| r.1);
                (stride * reach.min((BUFFER_SPACING / u64::from(stride)) as u32).max(ELEMENTS)) as usize
            }
            Kind::Typed(format) => (format_bytes(format) * ELEMENTS) as usize,
            Kind::Constants | Kind::Image(_) | Kind::Sampler { .. } => 8 << 10,
        };
        let b = new_buffer(w, rng, bytes.min(BUFFER_SPACING as usize), format!("{label} ({what} {:?})", e.kind));
        w.views.push(View { buffer: b, kind: e.kind, uav: e.uav });
        w.views.len() - 1
    };
    let mut slots: Vec<u8> = shape
        .entries
        .iter()
        .filter_map(|e| match e.place {
            Place::Table { slot, .. } => Some(slot),
            Place::Heap { .. } | Place::Sampler(..) => None,
        })
        .collect();
    slots.extend(native.layout.iter().filter(|r| r.root == RootType::Table).map(|r| r.slot));
    slots.sort_unstable();
    slots.dedup();
    for (t, &slot) in slots.iter().enumerate() {
        // Every entry the table's ranges and the program's loads reach: a
        // null descriptor where no view is.
        let reach = shape.reach.iter().find(|r| r.0 == slot).map_or(0, |r| r.1);
        let mut entries = vec![None; reach as usize];
        for e in &shape.entries {
            let Place::Table { slot: s, entry } = e.place else {
                continue;
            };
            if s == slot {
                let v = new_view(&mut w, &mut rng, e, format!("table {slot} entry {entry}"));
                if entries.len() <= entry as usize {
                    entries.resize(entry as usize + 1, None);
                }
                entries[entry as usize] = Some(v);
            }
        }
        // Tables lie past the view heap's first MiB.
        w.tables.push(Table { slot, address: HEAP_ADDRESS + (t as u64 + 1) * HEAP_BYTES, entries });
    }
    // The views and samplers picked from the heaps: each pick's at an index of
    // its own in both (and the descriptors past it), a sampler's past the
    // samplers the code fixes, the index in the dword it names.
    let mut picks: Vec<Pick> = shape.entries.iter().filter_map(|e| e.place.pick()).collect();
    picks.sort_unstable();
    picks.dedup();
    // (an index read from a view past its end is 0: no view there)
    if picks.iter().chain(shape.same.iter().map(|s| &s.0)).any(|p| matches!(p, Pick::Field { .. } | Pick::Every { .. })) {
        w.heap.push(None);
    }
    let fixed = shape.entries.iter().filter_map(|e| match e.place {
        Place::Sampler(None, index) => Some(index + 1),
        _ => None,
    });
    let mut samplers_end = fixed.max().unwrap_or(0);
    let mut bases = Vec::new();
    for pick in picks {
        let samples = shape.entries.iter().any(|e| matches!(e.place, Place::Sampler(Some(p), _) if p == pick));
        let base = if samples { samplers_end.max(w.heap.len() as u32) } else { w.heap.len() as u32 };
        bases.push((pick, base));
        for e in &shape.entries {
            match e.place {
                Place::Heap { pick: p, offset } if p == pick => {
                    let v = new_view(&mut w, &mut rng, e, format!("heap {}", base + offset));
                    if w.heap.len() <= (base + offset) as usize {
                        w.heap.resize((base + offset) as usize + 1, None);
                    }
                    w.heap[(base + offset) as usize] = Some(v);
                }
                Place::Sampler(Some(p), offset) if p == pick => samplers_end = samplers_end.max(base + offset + 1),
                _ => {}
            }
        }
    }
    for &(slot, kind) in &shape.root_views {
        let b = new_buffer(&mut w, &mut rng, 16 << 10, format!("root {kind:?} {slot}"));
        w.roots.push((slot, kind, b));
    }
    for e in &shape.entries {
        if let (Place::Sampler(pick, offset), Kind::Sampler { compare }) = (e.place, e.kind) {
            let index = offset + pick.and_then(|q| bases.iter().find(|b| b.0 == q)).map_or(0, |b| b.1);
            let mut s = sampler(&mut rng, compare);
            for clamp in [&mut s.clamp_x, &mut s.clamp_y, &mut s.clamp_z].into_iter().filter(|c| seed & LEVELS != 0 && **c == 6) {
                // The last texel's, the level's, in place of the border's.
                *clamp = 2;
            }
            w.samplers.push((index, s));
        }
    }
    // Each dword at a fixed place a value of its use (each record's its
    // own); then each dword of a view the program reads an index from at
    // offsets it computes that index; then each other pick's index (in
    // places none of those cover, [`shape`]).
    let draw = |rng: &mut Rng, class| match class {
        Class::Offset => 16 * rng.below(16),
        Class::Index => 0,
        // (0 in a quarter: a kind or a flag of 0 is the common path)
        Class::Count => Some(rng.below(256)).filter(|&k| k >= 64).map_or(0, |k| 1 + k % 64),
        Class::Coordinate => rng.below(2),
        // (with a count's draw, so that the other dwords stay as they were)
        Class::Cap => (rng.below(256), CAP).1,
        Class::Whole => ((16 * rng.below(16)) as f32).to_bits(),
        Class::Float if rng.below(2) == 0 => rng.float(0.0, 1.0),
        Class::Float => rng.float(-2.0, 2.0),
    };
    for &(word, class) in &shape.words {
        // (each field's bits a value of its own class, but in an index or a cap)
        let fields: Vec<_> = shape.fields.iter().filter(|f| f.0 == word && !matches!(class, Class::Index | Class::Cap)).collect();
        let mut value = || {
            fields.iter().fold(draw(&mut rng, class), |v, f| {
                let mask = (u32::MAX >> (32 - f.2)) << f.1;
                v & !mask | draw(&mut rng, f.3) << f.1 & mask
            })
        };
        match word {
            Word::Field { place, byte } => fill(&mut w, place, byte, value),
            // (but where it addresses memory: elsewhere the image's own, 0 among them, as a
            // tile's kind or a material's)
            Word::Texel { .. } if !matches!(class, Class::Coordinate | Class::Offset | Class::Cap) => {}
            Word::Texel { place } => texels(&mut w, &bases, place, value),
            _ => set(&mut w, &bases, word, value()),
        }
    }
    let same = shape.same.iter().filter_map(|&(q, pick)| Some((q, bases.iter().find(|b| b.0 == pick)?.1)));
    let all: Vec<(Pick, u32)> = bases.iter().copied().chain(same).collect();
    for &(pick, base) in &all {
        if let Pick::Every { slot, entry, float, stride, byte } = pick {
            set(&mut w, &bases, Word::Every { slot, entry, stride, byte }, if float { (base as f32).to_bits() } else { base });
        }
    }
    for (pick, base) in all {
        let word = match pick {
            Pick::Constant { slot, dword } => Word::Constant { slot, dword },
            Pick::Table { slot, entry, byte } => Word::View { place: Place::Table { slot, entry }, byte },
            Pick::Field { slot, entry, byte, float } => {
                let index = if float { (base as f32).to_bits() } else { base };
                fill(&mut w, Place::Table { slot, entry }, byte, || index);
                continue;
            }
            Pick::Every { .. } => continue,
        };
        set(&mut w, &bases, word, base);
    }
    if let Some(m) = shape.draw.as_ref().and_then(|d| d.mesh.as_ref()) {
        // The capture, of zeros (the host's culled primitive): the stream and the vertices both.
        let bytes = vec![0u8; 4 * m.slot() * (w.groups[0] * m.threads) as usize];
        let address = BUFFER_ADDRESS + w.buffers.len() as u64 * BUFFER_SPACING;
        w.buffers.push(Buffer { address, bytes: Arc::new(bytes), label: "mesh capture".to_owned(), image: None });
        let n = w.buffers.len() - 1;
        w.drawn = Some(Drawn { vertices: n, stride: 4 * m.slot() as u32, stream: n, instances: 1 });
    } else if let Some(d) = &shape.draw {
        let at = |w: &World| BUFFER_ADDRESS + w.buffers.len() as u64 * BUFFER_SPACING;
        // The items, how often they are drawn and the vertices that come
        // out (a strip of the most vertices is the most triangles).
        let (items, instances, out) = match (&d.vertex, &d.pixel) {
            (Some(v), _) => (attributes(&mut rng, v), INSTANCES, VERTICES * INSTANCES),
            (_, Some(p)) => (pixels(&mut rng, d, p), 1, SIDE * SIDE),
            _ => (triangles(&mut rng, d), 1, TRIANGLES * 3 * d.max_vertices.saturating_sub(2).max(1)),
        };
        let stride = 4 * items[0].len() as u32;
        let bytes = items.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        w.buffers.push(Buffer { address: at(&w), bytes: Arc::new(bytes), label: "vertices".to_owned(), image: None });
        // A pixel program's targets as cleared, so that a pixel it keeps is written whatever
        // it exports (zeros too) and one it drops is not; other stream output from zeros.
        let cleared: Vec<u32> = d.stream.iter().map(|s| d.pixel.as_ref().map_or(0, |p| p.cleared(s.0))).collect();
        let bytes = (0..out).flat_map(|_| cleared.iter().flat_map(|c| c.to_le_bytes())).collect();
        w.buffers.push(Buffer { address: at(&w), bytes: Arc::new(bytes), label: "stream output".to_owned(), image: None });
        let n = w.buffers.len();
        w.drawn = Some(Drawn { vertices: n - 2, stride, stream: n - 1, instances });
    }
    w
}

/// The items of the [`VERTICES`] vertices of a vertex program's world: each
/// float attribute dword a float from -2 to 2 or from 0 to 1, each integer
/// one an index; one dword of nothing where the program has no attribute.
fn attributes(rng: &mut Rng, v: &VertexDraw) -> Vec<Vec<u32>> {
    let item = |rng: &mut Rng| -> Vec<u32> {
        let dword = |&(_, float): &(Option<u8>, bool)| match (float, rng.below(2)) {
            (true, 0) => rng.float(-2.0, 2.0),
            (true, _) => rng.float(0.0, 1.0),
            (false, _) => rng.below(ELEMENTS),
        };
        if v.attributes.is_empty() { vec![0] } else { v.attributes.iter().map(dword).collect() }
    };
    (0..VERTICES).map(|_| item(rng)).collect()
}

/// The items of the vertices of a pixel program's world, three a pixel,
/// row by row from the top left: each float dword a float from -2 to 2 or
/// from 0 to 1 (a clip or cull distance from 0 to 1), never special (the
/// reference interpolates no infinity or NaN: what the host makes of one is
/// its rasterizer's, not the translation's), and one that holds a half of
/// a 16-bit input a normal 16-bit float below 2 in size (what a console
/// vertex program's 16-bit output holds); each other one an
/// index, the same in a pixel's three; their positions a triangle around
/// the pixel's centre that reaches no other centre, clockwise (the host's
/// front), or where the program reads whether its pixel faces the front,
/// either way, at a depth from 0 to 1 with w 1.
fn pixels(rng: &mut Rng, d: &Draw, p: &PixelDraw) -> Vec<Vec<u32>> {
    let halves: Vec<u32> = p.halves.iter().flat_map(|h| h.1.iter().flatten().copied()).collect();
    let facing = p.loaded.iter().any(|l| l.1 == shaders::io::Input::FrontFace);
    let mut items = Vec::new();
    for at in 0..SIDE * SIDE {
        let item: Vec<u32> = (0..)
            .zip(&p.item)
            .map(|(k, &(float, positive))| match (float, positive || rng.below(2) == 1) {
                (true, plus) if halves.contains(&k) => {
                    let h = 0x400 + rng.below(0x3C00) | if plus { 0 } else { 0x8000 };
                    (interp::f16_to_f64(h as u16) as f32).to_bits()
                }
                (true, false) => rng.finite(-2.0, 2.0),
                (true, true) => rng.finite(0.0, 1.0),
                (false, _) => rng.below(ELEMENTS),
            })
            .collect();
        let r = rng.next_u64();
        let z = (r >> 40) as f32 / (1u64 << 24) as f32;
        let (x, y) = ((at % SIDE) as f32 + 0.5, (at / SIDE) as f32 + 0.5);
        // (the way it faces by a bit the depth does not take)
        let back = facing && r & 1 == 1;
        for (dx, dy) in [(-0.4, -0.4), if back { (0.0, 0.4) } else { (0.4, -0.4) }, if back { (0.4, -0.4) } else { (0.0, 0.4) }] {
            let mut item = item.clone();
            let ndc = [(x + dx) * 2.0 / SIDE as f32 - 1.0, 1.0 - (y + dy) * 2.0 / SIDE as f32, z, 1.0];
            item[4 * d.position_row as usize..][..4].copy_from_slice(&ndc.map(f32::to_bits));
            items.push(item);
        }
    }
    items
}

/// The ES items of the vertices of [`TRIANGLES`] triangles: the first
/// six each with a normal dominant along an axis, positive then negative,
/// for x, y and z; the others any. A position from -3 to 3 (w 1), every
/// other dword a float from -2 to 2.
fn triangles(rng: &mut Rng, d: &Draw) -> Vec<Vec<u32>> {
    let mut f = |lo: f32, hi: f32| f32::from_bits(rng.float(lo, hi));
    let mut corners = Vec::new();
    for t in 0..TRIANGLES as usize {
        let c = [f(-1.0, 1.0), f(-1.0, 1.0), f(-1.0, 1.0)];
        let mut p = [c; 3];
        if t < 6 {
            // Along two other axes u, v (u x v = the axis), a little off the plane.
            let (axis, u, v) = (t / 2, (t / 2 + 1) % 3, (t / 2 + 2) % 3);
            p[1][u] += f(1.0, 2.0);
            p[2][v] += f(1.0, 2.0);
            p[1][axis] += f(-0.1, 0.1);
            p[2][axis] += f(-0.1, 0.1);
            if t % 2 == 1 {
                p.swap(1, 2);
            }
        } else {
            for q in &mut p {
                *q = [f(-3.0, 3.0), f(-3.0, 3.0), f(-3.0, 3.0)];
            }
        }
        corners.extend(p);
    }
    corners
        .into_iter()
        .map(|[x, y, z]| {
            let mut item: Vec<u32> = (0..d.item_dwords).map(|_| f(-2.0, 2.0).to_bits()).collect();
            let at = 4 * d.position_row as usize;
            item[at..at + 4].copy_from_slice(&[x, y, z, 1.0].map(f32::to_bits));
            item
        })
        .collect()
}

/// What a channel of an image format holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Channel {
    Float,
    Unorm,
    Snorm,
    Uint,
}

/// The formats of the images worlds make: the T# `FORMAT` (`IMG_FMT_*`, as
/// the buffer formats), the host view's `DXGI_FORMAT`, channels, bytes a
/// channel, what a channel holds.
const IMAGE_FORMATS: [(u16, u32, u8, u8, Channel); 20] = [
    (22, 41, 1, 4, Channel::Float),
    (64, 16, 2, 4, Channel::Float),
    (77, 2, 4, 4, Channel::Float),
    (13, 54, 1, 2, Channel::Float),
    (29, 34, 2, 2, Channel::Float),
    (71, 10, 4, 2, Channel::Float),
    (1, 61, 1, 1, Channel::Unorm),
    (14, 49, 2, 1, Channel::Unorm),
    (56, 28, 4, 1, Channel::Unorm),
    (7, 56, 1, 2, Channel::Unorm),
    (65, 11, 4, 2, Channel::Unorm),
    (57, 31, 4, 1, Channel::Snorm),
    (20, 42, 1, 4, Channel::Uint),
    (62, 17, 2, 4, Channel::Uint),
    (75, 3, 4, 4, Channel::Uint),
    (11, 57, 1, 2, Channel::Uint),
    (27, 36, 2, 2, Channel::Uint),
    (69, 12, 4, 2, Channel::Uint),
    (5, 62, 1, 1, Channel::Uint),
    (60, 30, 4, 1, Channel::Uint),
];

/// The image of a view used as `u` (`uav`: an unordered view) at `address`:
/// its T# and its texels. Its format is one of [`IMAGE_FORMATS`] that the
/// translation's handles read as they take it (an unsigned one for integer
/// reads, of 32-bit channels where floats are read too, else a float or
/// normalized one) with the channels a gather takes;
/// PCF's of 32-bit float or 16-bit unorm channels, as the host compares in;
/// an unordered view's of one or four 32-bit channels, which every host
/// loads typed from and whose texels compare as dwords (one, of 32 bits, for atomics). Its size, slices
/// and (but an unordered view's, of one level) levels are the seed's.
fn image(rng: &mut Rng, u: ImageUse, uav: bool, address: u64) -> (interp::ImageDescriptor, Vec<u8>) {
    let u = ImageUse { dim: match u.other { Some(other) if rng.below(2) == 1 => other, _ => u.dim }, ..u };
    let fits = |&&(code, _, channels, bytes, channel): &&(u16, u32, u8, u8, Channel)| {
        (channel == Channel::Uint) == u.integers
            && (!(u.floats && u.integers) || bytes == 4)
            // An image atomics change is of one 32-bit channel; a load of more reads the rest by its DST_SEL (0, w 1).
            && (channels >= u.channels || u.atomic)
            && (!uav || bytes == 4 && channels != 2)
            && (!u.compare || matches!(code, 7 | 22))
            && (!u.atomic || channels == 1 && bytes == 4)
    };
    let formats: Vec<_> = IMAGE_FORMATS.iter().filter(fits).collect();
    let &(format, _, channels, bytes, channel) = formats[rng.below(formats.len() as u32) as usize];
    let mut side = |least: u32, most: u32| least + rng.below(most - least + 1);
    let (width, height, depth) = match u.dim {
        0 => (side(4, 64), 1, 1),
        1 => (side(4, 40), side(4, 40), 1),
        2 => (side(2, 16), side(2, 16), side(2, 16)),
        3 => {
            let s = side(4, 32);
            (s, s, 6)
        }
        4 => (side(4, 64), 1, side(1, 4)),
        _ => (side(4, 32), side(4, 32), side(1, 4)),
    };
    let largest = width.max(height).max(if u.dim == 2 { depth } else { 1 });
    let levels = if uav { 1 } else { 1 + rng.below(32 - largest.leading_zeros()) };
    let d = interp::ImageDescriptor {
        base: address,
        format,
        width,
        height,
        dst_sel: [[4, 0, 0, 1], [4, 5, 0, 1], [4, 5, 6, 7], [4, 5, 6, 7]][usize::from(channels - 1)],
        last_level: (levels - 1) as u8,
        ty: 8 + u.dim,
        depth: if matches!(u.dim, 2..=5) { (depth - 1) as u16 } else { 0 },
        // A 3D unordered view is of z (Table 45's UAV mode).
        array_pitch: u8::from(u.dim == 2 && uav),
        max_mip: (levels - 1) as u8,
        ..interp::ImageDescriptor::default()
    };
    let layout = interp::ImageLayout::of(&d).expect("a world's image format");
    let total: usize = (0..levels).map(|m| layout.level_bytes(m)).sum();
    let mut texels = Vec::with_capacity(total);
    while texels.len() < total {
        // Filtered texels in [0, 1], so filtering's error is small (`Shape::tolerance`).
        let x = match channel {
            Channel::Float if u.filtered || rng.below(2) == 0 => rng.float(0.0, 1.0),
            Channel::Float => rng.float(-2.0, 2.0),
            Channel::Unorm | Channel::Snorm => rng.next_u64() as u32,
            Channel::Uint => rng.below(ELEMENTS),
        };
        let x = if channel == Channel::Float && bytes == 2 { u32::from(half(f32::from_bits(x))) } else { x };
        texels.extend_from_slice(&x.to_le_bytes()[..usize::from(bytes)]);
    }
    if u.dim == 3 {
        cube_edges(&d, &mut texels);
    }
    (d, texels)
}

/// Every face's edge texels at each level of cube `d` (`bytes`) its first texel's: filtering
/// past a face's edge then reads the same whether it crosses into the next face, as the
/// console's and the host's seamless filtering do, or clamps to the face, as the reference does.
fn cube_edges(d: &interp::ImageDescriptor, bytes: &mut [u8]) {
    let layout = interp::ImageLayout::of(d).expect("a world's image format");
    let (mut at, e) = (0, layout.element as usize);
    for m in 0..=u32::from(d.max_mip) {
        let (n, texel) = ((d.width >> m).max(1), bytes[at..at + e].to_vec());
        for (x, y, face) in (0..n * n * 6).map(|i| (i % n, i / n % n, i / n / n)) {
            if x.min(y) == 0 || x.max(y) == n - 1 {
                let t = at + layout.texel_offset(m, [x, y, face]).expect("a texel of the cube");
                bytes[t..t + e].copy_from_slice(&texel);
            }
        }
        at += layout.level_bytes(m);
    }
}

/// Each level of image `d` (`bytes`) its first texel throughout ([`LEVELS`]).
fn level_constant(d: &interp::ImageDescriptor, bytes: &mut [u8]) {
    let layout = interp::ImageLayout::of(d).expect("a world's image format");
    let (mut at, e) = (0, layout.element as usize);
    for m in 0..=u32::from(d.max_mip) {
        let (level, texel) = (layout.level_bytes(m), bytes[at..at + e].to_vec());
        bytes[at..at + level].chunks_mut(e).for_each(|t| t.copy_from_slice(&texel));
        at += level;
    }
}

/// A sampler of the world: point or bilinear filtering, any mip filter and
/// level range from 0, the address modes the reference models (a white
/// border; none with `compare`, where it refuses border texels) and, with
/// `compare`, a comparison function that is a test (which makes the host's
/// a comparison sampler, as `d3d12x`'s).
fn sampler(rng: &mut Rng, compare: bool) -> interp::SamplerDescriptor {
    let filter = rng.below(2) as u8;
    let modes: &[u8] = if compare { &[0, 1, 2, 3] } else { &[0, 1, 2, 3, 6] };
    let mut mode = || modes[rng.below(modes.len() as u32) as usize];
    let (clamp_x, clamp_y, clamp_z) = (mode(), mode(), mode());
    interp::SamplerDescriptor {
        clamp_x,
        clamp_y,
        clamp_z,
        depth_compare_func: if compare { 1 + rng.below(6) as u8 } else { 0 },
        max_lod: [0, 0x100, 0x280, 0xFFF][rng.below(4) as usize],
        xy_mag_filter: filter,
        xy_min_filter: filter,
        mip_filter: rng.below(3) as u8,
        border_color_type: 2,
        ..interp::SamplerDescriptor::default()
    }
}

/// Sets `word` of `w` to `value` (`bases`: the heap index of each pick's views).
/// Sets dword `byte` of every record of the structured view at table place
/// `place` (or typed view of channels of 32 bits) to a `value()` of its own.
fn fill(w: &mut World, place: Place, byte: u32, mut value: impl FnMut() -> u32) {
    let Place::Table { slot, entry } = place else {
        return;
    };
    let Some(view) = w.tables.iter().find(|t| t.slot == slot).and_then(|t| *t.entries.get(entry as usize)?).map(|v| w.views[v]) else {
        return;
    };
    let stride = match view.kind {
        Kind::Structured(stride) => stride,
        Kind::Typed(f @ (22 | 64 | 77)) => format_bytes(f),
        _ => return,
    };
    let bytes = Arc::make_mut(&mut w.buffers[view.buffer].bytes);
    for at in (byte as usize..bytes.len().saturating_sub(3)).step_by(stride as usize) {
        bytes[at..at + 4].copy_from_slice(&value().to_le_bytes());
    }
}

/// A walk's cap as the title sets it ([`Class::Cap`]).
pub const CAP: u32 = 0xFFFF;

/// Sets each walk cap of `shape` in `w` as the title sets it, but one in a view the program
/// picks from the heap.
pub fn pin_caps(shape: &Shape, w: &mut World) {
    for &(word, _) in shape.words.iter().filter(|w| w.1 == Class::Cap) {
        set(w, &[], word, CAP);
    }
}

/// Each channel of each texel of the image of integers at `place` `value()`,
/// as many bits as the format's channels hold (but a cube's, whose edges
/// match, [`cube_edges`]).
fn texels(w: &mut World, bases: &[(Pick, u32)], place: Place, mut value: impl FnMut() -> u32) {
    let view = match place {
        Place::Table { slot, entry } => w.tables.iter().find(|t| t.slot == slot).and_then(|t| *t.entries.get(entry as usize)?),
        Place::Heap { pick, offset } => bases.iter().find(|b| b.0 == pick).and_then(|b| *w.heap.get((b.1 + offset) as usize)?),
        Place::Sampler(..) => None,
    };
    let Some(b) = view.map(|v| w.views[v].buffer) else {
        return;
    };
    let Some(d) = w.buffers[b].image.filter(|d| d.ty != 11) else {
        return;
    };
    let Some(&(_, _, _, bytes, Channel::Uint)) = IMAGE_FORMATS.iter().find(|f| f.0 == d.format) else {
        return;
    };
    for c in Arc::make_mut(&mut w.buffers[b].bytes).chunks_exact_mut(usize::from(bytes)) {
        c.copy_from_slice(&value().to_le_bytes()[..usize::from(bytes)]);
    }
}

fn set(w: &mut World, bases: &[(Pick, u32)], word: Word, value: u32) {
    let buffer = match word {
        Word::Constant { slot, dword } => {
            if let Some(d) = w.constants.iter_mut().find(|c| c.0 == slot).and_then(|c| c.1.get_mut(dword as usize)) {
                *d = value;
            }
            return;
        }
        Word::View { place: Place::Table { slot, entry }, .. } => {
            w.tables.iter().find(|t| t.slot == slot).and_then(|t| *t.entries.get(entry as usize)?).map(|v| w.views[v].buffer)
        }
        Word::View { place: Place::Heap { pick, offset }, .. } => bases
            .iter()
            .find(|b| b.0 == pick)
            .and_then(|b| *w.heap.get((b.1 + offset) as usize)?)
            .map(|v| w.views[v].buffer),
        Word::View { place: Place::Sampler(..), .. } => None,
        Word::Root { slot, .. } => w.roots.iter().find(|r| r.0 == slot).map(|r| r.2),
        Word::Field { place, byte } => return fill(w, place, byte, || value),
        Word::Texel { place } => return texels(w, bases, place, || value),
        Word::Every { slot, entry, stride, byte } => {
            let view = w.tables.iter().find(|t| t.slot == slot).and_then(|t| *t.entries.get(entry as usize)?);
            let bytes = view.map_or(&mut [][..], |v| &mut Arc::make_mut(&mut w.buffers[w.views[v].buffer].bytes)[..]);
            for d in bytes.chunks_exact_mut(4).skip((byte / 4) as usize).step_by((stride / 4) as usize) {
                d.copy_from_slice(&value.to_le_bytes());
            }
            return;
        }
    };
    let byte = match word {
        Word::View { byte, .. } | Word::Root { byte, .. } => byte as usize,
        Word::Constant { .. } | Word::Field { .. } | Word::Every { .. } | Word::Texel { .. } => return,
    };
    if let Some(d) = buffer.and_then(|b| Arc::make_mut(&mut w.buffers[b].bytes).get_mut(byte..byte + 4)) {
        d.copy_from_slice(&value.to_le_bytes());
    }
}

/// The hardware descriptor of `view` in `w`: an image's T#, a buffer's V#
/// (and four dwords of 0).
pub fn descriptor(w: &World, view: &View) -> [u32; 8] {
    let b = &w.buffers[view.buffer];
    if let Some(d) = &b.image {
        return interp::encode_image_descriptor(d);
    }
    let len = b.bytes.len() as u32;
    let (stride, num_records, format, oob_select, dst_sel) = match view.kind {
        // The strides an access by index meets on the host: a raw view's
        // 1 (`d3d12x`'s table of strides), a constant view's 16 (the
        // translation's for a CBV). The range check AMD's D3D12 driver (PAL)
        // gives a view: the byte offset for a raw one (OOB_SELECT 3), the
        // index alone for one of elements (1), as the host's view checks them.
        Kind::Raw | Kind::Image(_) | Kind::Sampler { .. } => (1, len, 22, 3, [4, 5, 6, 7]),
        Kind::Constants => (16, len, 22, 3, [4, 5, 6, 7]),
        Kind::Structured(s) => (s, len / s, 22, 1, [4, 5, 6, 7]),
        Kind::Typed(f) => {
            let sel = match format_channels(f) {
                1 => [4, 0, 0, 1],
                2 => [4, 5, 0, 1],
                _ => [4, 5, 6, 7],
            };
            (format_bytes(f), len / format_bytes(f), f, 1, sel)
        }
    };
    let v = interp::encode_buffer_descriptor(&BufferDescriptor {
        base: b.address,
        stride,
        num_records,
        dst_sel,
        format,
        oob_select,
        ..BufferDescriptor::default()
    });
    [v[0], v[1], v[2], v[3], 0, 0, 0, 0]
}

/// The world as console memory and the user SGPRs the console loads.
pub fn console(native: &NativeProgram, w: &World) -> Result<(interp::Ranges, Vec<u32>), String> {
    let registers = match &native.io {
        StageIo::Cs(cs) => u32::from(cs.user_sgprs()),
        // Another stage's user data: by user-data index ([`HwStage::user_sgpr`]).
        _ => native.layout.iter().map(|r| u32::from(r.user_data) + u32::from(r.sgprs)).max().unwrap_or(0),
    };
    let spilled = shaders::spill::is_spilled(native);
    let mut mem = interp::Ranges::default();
    for b in &w.buffers {
        mem.share(b.address, b.bytes.clone());
    }
    let tables = w.tables.iter().map(|t| (t.address, &t.entries));
    for (address, entries) in std::iter::once((HEAP_ADDRESS, &w.heap)).chain(tables) {
        let mut bytes = vec![0u8; entries.len().max(1) * 32];
        for (k, v) in entries.iter().enumerate() {
            if let Some(v) = v {
                for (i, word) in descriptor(w, &w.views[*v]).iter().enumerate() {
                    bytes[k * 32 + i * 4..k * 32 + i * 4 + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        mem.map(address, bytes);
    }
    if let Some(last) = w.samplers.iter().map(|s| s.0).max() {
        let mut bytes = vec![0u8; (last as usize + 1) * 16];
        for (index, s) in &w.samplers {
            let words = interp::encode_sampler_descriptor(s);
            bytes[*index as usize * 16..][..16].copy_from_slice(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        }
        mem.map(SAMPLER_HEAP_ADDRESS, bytes);
    }
    let mut sgprs = vec![0u32; registers as usize];
    let mut table = Vec::new();
    for rp in &native.layout {
        let values: Vec<u32> = match rp.root {
            RootType::Constants => w.constants.iter().find(|c| c.0 == rp.slot).map(|c| c.1.clone()).unwrap_or_default(),
            RootType::Table => match w.tables.iter().find(|t| t.slot == rp.slot) {
                Some(t) => vec![t.address as u32],
                None => vec![0],
            },
            RootType::Descriptor => {
                let address = w.roots.iter().find(|r| r.0 == rp.slot).map_or(0, |r| w.buffers[r.2].address);
                vec![address as u32, (address >> 32) as u32]
            }
            RootType::ResourceHeap => vec![HEAP_ADDRESS as u32],
            RootType::SamplerHeap => vec![SAMPLER_HEAP_ADDRESS as u32],
            _ => Vec::new(),
        };
        for (k, &v) in values.iter().take(rp.sgprs as usize).enumerate() {
            let index = u32::from(rp.user_data) + k as u32;
            if index < registers {
                sgprs[index as usize] = v;
            } else if spilled && index >= 16 {
                let at = (index - 16) as usize;
                if table.len() <= at {
                    table.resize(at + 1, 0);
                }
                table[at] = v;
            } else {
                return Err(format!("user data {index} past the {registers} user SGPRs"));
            }
        }
    }
    if spilled {
        sgprs[0] = SPILL_ADDRESS as u32;
        sgprs[1] = (SPILL_ADDRESS >> 32) as u32;
        mem.map(SPILL_ADDRESS, table.iter().flat_map(|v| v.to_le_bytes()).collect());
    }
    Ok((mem, sgprs))
}

/// What the reference left: each buffer's bytes, and the dwords whose value
/// depends on the order the groups, waves or lanes ran in, on LDS no lane wrote, on
/// a 16-bit result's high half ([`interp::Memory::zeroed`]) or on what a turned-off
/// lane's registers hold, in a quad's derivatives or read by a DPP
/// ([`interp::Memory::alone`]) (`(buffer, dword)`), which the host need not match.
#[derive(Debug, Clone, PartialEq)]
pub struct Console {
    pub buffers: Vec<Arc<Vec<u8>>>,
    pub raced: Vec<(usize, usize)>,
    /// Where the reference says ([`run_console`], [`run_vertex`]): the dwords that hang on
    /// how the instructions the console only approximates round, the only
    /// ones the host may differ in within the tolerance (the others bit for
    /// bit). `None`: any dword may.
    pub approximate: Option<Vec<(usize, usize)>>,
    /// The buffers of the runs with those instructions' results nudged that
    /// found [`Console::approximate`]: there the host may give any run's
    /// dword as well, as one whose approximation rounds another way than the
    /// reference's moves a dword past a step (a card's reciprocal of 6 a
    /// unit low makes `u32(4 * (3 * rcp(6)))` 1, a loop's bound).
    pub nudged: Vec<Vec<Arc<Vec<u8>>>>,
    /// The buffers with every fused multiply-add taken unfused
    /// ([`interp::Memory::unfused`]): not the console's, but what a host that
    /// does not fuse the translation's `FMad` is to give
    /// ([`Verdict::Unfused`]).
    ///
    /// No run models the other liberty the AMD compiler takes there. Where
    /// several products of one factor feed multiply-adds by one other,
    /// `(s_i × v) × r + a_i`, it makes `v × r` once and then `s_i × (v × r)`.
    /// A unit can go either way, and such dwords stay `differs`
    /// (`bc1eb831` weatherParticle `CS_Update`, 0x2f90 and 0x278). It ignores
    /// a precise product: one without fast-math flags or with `!dx.precise`,
    /// and with the multiply-add precise too. Only `DisableMathRefactoring`
    /// stops it, and that unfuses every `FMad` (332 of the program's fused
    /// instructions, its ISA 11% longer).
    pub unfused: Option<Vec<Arc<Vec<u8>>>>,
    /// The buffers with the legacy products the translation tests neither
    /// factor of for zero taken as plain ones where their factors are finite
    /// ([`interp::Memory::plain`]): what a host gives ([`Verdict::LegacyProducts`]);
    /// and the first such product where a zero met an infinity or a NaN, whose
    /// console's 0 that run keeps ([`interp::met`]).
    pub plain: Option<Vec<Arc<Vec<u8>>>>,
    pub met: Option<u32>,
    /// The buffers with the narrowings to f16 the translation makes with the
    /// host's conversion taken toward zero ([`interp::Memory::narrowed`]), and
    /// with those of f16 values a step further ([`interp::Memory::stepped`]):
    /// what the host gives there ([`Verdict::Narrowed`]).
    pub narrowed: Vec<Vec<Arc<Vec<u8>>>>,
    /// The buffers with each NaN of two NaN sources the last one's ([`interp::Memory::picked`]),
    /// if the run made such a NaN: what a host whose compiler orders the operands otherwise
    /// gives ([`Verdict::NanPick`]).
    pub picked: Option<Vec<Arc<Vec<u8>>>>,
    /// Where the reference looks harder: the dwords that hang on the products
    /// a host's compiler may regroup ([`interp::regroupable`]), found by runs
    /// with those a unit up and down: within a few units of the reference's
    /// there ([`Verdict::Regrouped`]).
    pub regrouped: Vec<(usize, usize)>,
    /// The dwords (not `raced`) the order the groups and their waves run in
    /// decides through what atomics hand out (an append's slot), found by
    /// running them in another order ([`run_console`]): compared as each
    /// buffer's multiset ([`Verdict::AppendOrder`]).
    pub appended: Vec<(usize, usize)>,
    /// What of the program the first run took ([`took`]).
    pub took: Took,
    /// Each lane's ray-tracing node tests ([`run_console`]): the node's
    /// address and the ray ([`interp::Memory::ray`]).
    pub rays: Vec<(u64, interp::bvh::Ray)>,
}

impl From<Vec<Vec<u8>>> for Console {
    fn from(buffers: Vec<Vec<u8>>) -> Self {
        Console { buffers: buffers.into_iter().map(Arc::new).collect(), raced: Vec::new(), approximate: None, nudged: Vec::new(), unfused: None, plain: None, met: None, narrowed: Vec::new(), picked: None, regrouped: Vec::new(), appended: Vec::new(), took: Took::default(), rays: Vec::new() }
    }
}

/// Runs `native` on the reference interpreter in world `w`. The interpreter
/// runs the groups one after another, and a group's waves one after another
/// (but at barriers), the host in any order and at once, so a dword holds
/// whichever of the stores to it came last, or what a group made of another's, where:
///
/// * two groups store different values to it, or a group stores what it made
///   of what another stored (or does not store it then): found by running each
///   group alone on the world as it was, as groups run at once may each find it
///   (but an append's slots, [`Console::appended`]);
/// * lanes store different values to it (plain stores; atomics are not
///   counted: a counter's last value does not depend on the order), or a lane
///   that loaded from such a dword, or from one a lane of another wave stored with no
///   barrier between, in this order or the next, stores to it ([`Noted::tainted`]);
/// * the groups and their waves last to first store a different value to it
///   ([`interp::Order::Reversed`]), as a group's waves that read what an
///   earlier one stores with no barrier between (`068c90ba`
///   CS_ComputeStickyLips) find it or not.
///
/// Those dwords are `raced`, and so are those that LDS a lane reads before
/// any writes it decides (not said: the hardware's holds what an earlier
/// group left), found by running again with other bytes there
/// ([`LDS_FILLS`]). A program
/// with atomics that hand out what they found ([`hands_out`]) runs them
/// rotated instead ([`interp::Order::Rotated`]), every place moved (the
/// middle of an odd number reversed keeps its slots): the dwords that differ
/// then are [`Console::appended`], but in a buffer where they then hold
/// other values, not the same in another order: which of the list show hangs
/// on the order too (`f41a9e99` RiverSimPacket's list of an LDS counter's
/// slots, of which an image's bounds keep six), so those are raced.
///
/// A program with instructions the console only approximates
/// ([`interp::approximate`]) or image reads (which it may convert or filter
/// approximately: [`interp::Memory::nudge`]) runs again with each of their
/// results a unit in the last place up, and down: the dwords that differ then are
/// [`Console::approximate`], where the host may give those runs' too
/// ([`Console::nudged`]). One with fused multiply-adds runs again with
/// them unfused ([`Console::unfused`]), one with legacy products with them
/// plain ([`Console::plain`]), one that narrows to f16 with them toward zero
/// ([`Console::narrowed`]).
pub fn run_console(native: &NativeProgram, w: &World) -> Result<Console, String> {
    console_nudged(native, w, false)
}

/// [`run_console`], with `wide` its [`Console::approximate`] also by
/// [`nudged_dwords`]' nudges of the sites' own.
fn console_nudged(native: &NativeProgram, w: &World, wide: bool) -> Result<Console, String> {
    let run = |groups, how| run_groups(native, w, groups, how).map(|r| (r.0, r.1));
    let (buffers, contended, took, rays, stored) = run_groups(native, w, w.groups, How::default())?;
    let mut raced = contended_dwords(w, &contended);
    let dword = |bytes: &[u8], i: usize| bytes.get(i * 4..i * 4 + 4).map(|d| u32::from_le_bytes(d.try_into().expect("4")));
    if matches!(&native.io, StageIo::Cs(io) if io.lds_bytes() > 0) {
        let filled = LDS_FILLS.map(|lds| run(w.groups, How { lds, ..How::default() }).map(|r| r.0)).into_iter().collect::<Result<Vec<_>, _>>()?;
        raced.extend(lds_decided(w, &buffers, &filled));
    }
    raced.extend(halves(native, &buffers, &took, |how| run(w.groups, how).map(|r| r.0))?);
    let has = |of: &dyn Fn(&str) -> bool| shaders::gfx10::decode(&native.patched_code()).is_ok_and(|i| i.iter().any(|i| i.name().is_some_and(of)));
    let hands = has(&hands_out);
    let order = if hands { interp::Order::Rotated } else { interp::Order::Reversed };
    let (reordered, recontended, _, _, by) = run_groups(native, w, w.groups, How { order, ..How::default() })?;
    raced.extend(contended_dwords(w, &recontended));
    raced.sort_unstable();
    raced.dedup();
    let mut moved = disagreements(&buffers, std::slice::from_ref(&reordered));
    if hands {
        // (and those another lane stored last then: a slot the rotation fills with the value
        // it held, as in firevbuffer CS_CompactScalarizedClassification's (ba340dd7) list
        // compacted in place, whose waves' same lanes often hold one value, is moved still)
        let other: std::collections::BTreeSet<u64> = stored.iter().filter(|&(a, l)| by.get(a) != Some(l)).map(|(&a, _)| a).collect();
        moved.extend(contended_dwords(w, &other));
        moved.sort_unstable();
        moved.dedup();
    }
    moved.retain(|d| raced.binary_search(d).is_err());
    let values = |b: &[u8], k: usize| {
        let mut v: Vec<_> = moved.iter().filter(|d| d.0 == k).map(|&(_, i)| dword(b, i)).collect();
        v.sort_unstable();
        v
    };
    let (appended, shown): (Vec<_>, Vec<_>) = moved.iter().copied().partition(|&(k, _)| hands && values(&buffers[k], k) == values(&reordered[k], k));
    raced.extend(shown);
    // A dword two groups alone store differently (a group that stores back what it read
    // too: 068c90ba's, where another stores between), or that the run leaves other than
    // the last of them to store it does (as it was, if none does).
    let groups = u64::from(w.groups.iter().product::<u32>());
    if groups >= 2 {
        let alone: Vec<_> = (0..groups).map(|g| run_groups(native, w, w.groups, How { only: Some(g), ..How::default() }).map(|r| (r.0, r.4))).collect::<Result<_, _>>()?;
        let stores = |b: &Buffer| alone.iter().any(|a| a.1.range(b.address..b.address + b.bytes.len() as u64).next().is_some());
        for (k, b) in w.buffers.iter().enumerate().filter(|&(k, b)| buffers[k] != b.bytes || stores(b)) {
            for i in 0..b.bytes.len() / 4 {
                let was = dword(&b.bytes, i);
                let at = b.address + 4 * i as u64;
                let stored: Vec<_> = alone.iter().filter(|a| a.1.contains_key(&at)).map(|a| dword(&a.0[k], i)).collect();
                let apart = stored.last().cloned().unwrap_or(was);
                if (stored.windows(2).any(|p| p[0] != p[1]) || dword(&buffers[k], i) != apart) && appended.binary_search(&(k, i)).is_err() {
                    raced.push((k, i));
                }
            }
        }
    }
    raced.sort_unstable();
    raced.dedup();
    Ok(Console { appended, rays, ..sided(native, buffers, raced, took, wide, |how| run(w.groups, how).map(|r| r.0))? })
}

/// The console's run `buffers` with its side runs, `run` one as its `How` says: those
/// nudged, unfused, plain, narrowed and regrouped (`raced` the dwords not compared, `wide`
/// as [`console_nudged`]'s).
fn sided(
    native: &NativeProgram,
    buffers: Vec<Arc<Vec<u8>>>,
    raced: Vec<(usize, usize)>,
    took: Took,
    wide: bool,
    mut run: impl FnMut(How) -> Result<Vec<Arc<Vec<u8>>>, String>,
) -> Result<Console, String> {
    let has = |of: fn(&str) -> &str| shaders::gfx10::decode(&native.patched_code()).is_ok_and(|i| i.iter().any(|i| i.name().is_some_and(|n| of(n) != n)));
    let (approximate, nudged) = nudged_dwords(native, &buffers, wide, &mut run)?;
    let mut other = |of: fn(&str) -> &str, how| -> Result<_, String> { Ok(if has(of) { Some(run(how)?).filter(|u| *u != buffers) } else { None }) };
    let unfused = other(interp::unfused, How { unfused: true, ..How::default() })?;
    interp::met();
    let plain = other(interp::plain, How { plain: true, ..How::default() })?;
    let met = interp::met();
    let narrowed = narrowed_run(native, &buffers, &mut run)?;
    let regrouped = regrouped(native, &buffers, wide, &mut run)?;
    let picked = if took.picks { Some(run(How { picked: true, ..How::default() })?).filter(|p| *p != buffers) } else { None };
    let side = |run| shared(&buffers, run);
    let (nudged, unfused, plain, narrowed, picked) = (nudged.into_iter().map(side).collect(), unfused.map(side), plain.map(side), narrowed.into_iter().map(side).collect(), picked.map(side));
    Ok(Console { buffers, raced, approximate: Some(approximate), nudged, unfused, plain, met, narrowed, picked, regrouped, appended: Vec::new(), took, rays: Vec::new() })
}

/// A side run's buffers, those it leaves as the first run's `buffers` sharing their bytes.
fn shared(buffers: &[Arc<Vec<u8>>], run: Vec<Arc<Vec<u8>>>) -> Vec<Arc<Vec<u8>>> {
    run.into_iter().zip(buffers).map(|(r, b)| if r == *b { Arc::clone(b) } else { r }).collect()
}

/// [`Console::narrowed`]: `native`'s buffers, as `run` gives them, with its
/// narrowings toward zero, then also with those of f16 values a step further,
/// or with the approximate results a unit up and down ([`interp::Memory::nudge`]:
/// smh_pose CS_UpdatePosePosition's half of a lerp whose factor a reciprocal makes, a
/// step down on the RX 7900 XTX), and those again with the fused multiply-adds unfused
/// (the host narrows whether its compiler fuses or not: `a75e6cb0`
/// VfxVBuffer_AlphaClip's f32 a hair under the console's exact f16, a step under it
/// toward zero), each where it is not `buffers` or one before; none if it narrows
/// nothing ([`interp::narrows`]).
fn narrowed_run<B: PartialEq>(
    native: &NativeProgram,
    buffers: &[B],
    mut run: impl FnMut(How) -> Result<Vec<B>, String>,
) -> Result<Vec<Vec<B>>, String> {
    let insts = shaders::gfx10::decode(&native.patched_code());
    let any = |f: &dyn Fn(&str) -> bool| insts.as_ref().is_ok_and(|i| i.iter().any(|i| i.name().is_some_and(f)));
    let (fuses, sites) = (any(&|n| interp::unfused(n) != n), any(&interp::nudged_site));
    let nudges = [(true, 0), (false, 1), (false, -1)].into_iter().take(1 + 2 * usize::from(sites));
    let mut runs: Vec<Vec<B>> = Vec::new();
    for unfused in [false, true].into_iter().take(1 + usize::from(fuses)).filter(|_| interp::narrows(native)) {
        for (stepped, nudge) in std::iter::once((false, 0)).chain(nudges.clone()) {
            let n = run(How { narrowed: true, stepped, nudge, unfused, ..How::default() })?;
            if n != buffers && runs.iter().all(|r| *r != n) {
                runs.push(n);
            }
        }
    }
    Ok(runs)
}

/// [`Console::regrouped`]: where `wide`, the dwords of `buffers` (as `run` gives them)
/// that runs with `native`'s regroupable products a unit up and down move.
fn regrouped<B: std::borrow::Borrow<Vec<u8>> + PartialEq>(native: &NativeProgram, buffers: &[B], wide: bool, mut run: impl FnMut(How) -> Result<Vec<B>, String>) -> Result<Vec<(usize, usize)>, String> {
    if !wide || interp::regroupable(native).is_empty() {
        return Ok(Vec::new());
    }
    Ok(disagreements(buffers, &[run(How { regroup: 1, ..How::default() })?, run(How { regroup: -1, ..How::default() })?]))
}

/// The dwords of `buffers` that hang on what the console's registers hold where no host's
/// need match them: the high half of a 16-bit result an SDWA writes as a dword
/// ([`interp::halved`]), and the older values a lane turned off holds where an implicit
/// derivative of its quad or a DPP takes them ([`interp::Memory::alone`], as `took` saw):
/// those that differ when `run` with the half zeroed, or with the reading lane's own
/// values in place of the lane's.
fn halves<B: std::borrow::Borrow<Vec<u8>> + PartialEq>(native: &NativeProgram, buffers: &[B], took: &Took, mut run: impl FnMut(How) -> Result<Vec<B>, String>) -> Result<Vec<(usize, usize)>, String> {
    let halved = shaders::gfx10::decode(&native.patched_code()).is_ok_and(|i| i.iter().any(|i| interp::halved(i, native.wave64)));
    let mut runs = Vec::new();
    for how in [halved.then_some(How { zeroed: true, ..How::default() }), took.alone.then_some(How { alone: true, ..How::default() })].into_iter().flatten() {
        runs.push(run(how)?);
    }
    Ok(disagreements(buffers, &runs))
}

/// Whether instruction `name` is an atomic that may hand out what it found
/// (a counter's slot): a buffer, global or image one, or an LDS one that
/// returns.
fn hands_out(name: &str) -> bool {
    name.contains("_atomic_") || name.starts_with("ds_") && (name.contains("_rtn") || matches!(name, "ds_append" | "ds_consume"))
}

/// The dwords of `buffers`, what `native` left, that differ when `run`
/// runs it again with what the instructions [`interp::Memory::nudge`]
/// moves give a unit up, and down ([`Console::approximate`]). With `wide`
/// also in directions of each site's own, by each bit of its rank, and
/// alike, a sine's argument moved rather than its result
/// ([`interp::Memory::nudge_flip`]): two sites whose nudges cancel (two
/// reciprocal square roots, one in each term of a difference), or a sine
/// whose result's last place a sum takes away, show there; and by each bit,
/// the sites with it set alone, and those with it clear
/// ([`interp::Memory::nudge_only`]); and, for a
/// program with fused multiply-adds, those runs again with them unfused (a
/// host that does not fuse rounds the products the nudges move first).
/// And the nudged runs' buffers ([`Console::nudged`]).
fn nudged_dwords<B: std::borrow::Borrow<Vec<u8>> + PartialEq>(native: &NativeProgram, buffers: &[B], wide: bool, mut run: impl FnMut(How) -> Result<Vec<B>, String>) -> Result<(Vec<(usize, usize)>, Vec<Vec<B>>), String> {
    let sites = shaders::gfx10::decode(&native.patched_code()).map_or(0, |i| i.iter().filter(|i| i.name().is_some_and(interp::nudged_site)).count() as u32);
    if sites == 0 {
        return Ok(Default::default());
    }
    let bits = u32::BITS - (sites - 1).leading_zeros();
    let flips: Vec<_> = std::iter::once(None).chain(wide.then(|| std::iter::once(0).chain((0..bits).map(|b| 1 << b)).map(Some)).into_iter().flatten()).collect();
    let fuses = wide && shaders::gfx10::decode(&native.patched_code()).is_ok_and(|i| i.iter().any(|i| i.name().is_some_and(|n| interp::unfused(n) != n)));
    let (mut found, mut nudged) = (Vec::new(), Vec::new());
    for unfused in [false, true].into_iter().take(1 + usize::from(fuses)) {
        let first = if unfused { Some(run(How { unfused, ..How::default() })?) } else { None };
        let mut runs = Vec::new();
        for (flip, moved) in flips.iter().map(|&f| (f, None)).chain(flips.iter().skip(2).flat_map(|&f| [(f, Some(true)), (f, Some(false))])) {
            for nudge in [1, -1] {
                runs.push(run(How { nudge, flip, moved, unfused, ..How::default() })?);
            }
        }
        found.extend(disagreements(first.as_deref().unwrap_or(buffers), &runs));
        nudged.extend(runs);
    }
    found.sort_unstable();
    found.dedup();
    Ok((found, nudged))
}

/// The bytes LDS starts filled with in the runs that find what LDS no lane wrote decides,
/// of either sign and as floats above and below 1: a title's clamp hides some
/// (`7f61193d` CS_BeginUpdate's `max(0, min(old, x))` of an LDS counter only group 0 sets
/// hides 0x41's; `780546be` CS_TemporalResolveWater's texels of LDS its lanes out of the
/// image skip writing show only with 0x3f's 0.75).
const LDS_FILLS: [u8; 3] = [0x41, 0xbf, 0x3f];

/// The dwords LDS no lane wrote decides: those the runs with it `filled` ([`LDS_FILLS`])
/// leave other than `buffers`, and every dword of a buffer they store to other places in
/// than `buffers` does (stored in one, as the world had it in another): a store whose place
/// those bytes decide may land anywhere in it with the hardware's (`caf53ff2`
/// AddWaterSurfaceDelta's count of slots, from LDS a lane reads past what its group wrote).
fn lds_decided(w: &World, buffers: &[Arc<Vec<u8>>], filled: &[Vec<Arc<Vec<u8>>>]) -> Vec<(usize, usize)> {
    let kept = |b: &[u8], was: &[u8]| b.chunks(4).zip(was.chunks(4)).map(|(x, y)| x == y).collect::<Vec<_>>();
    let moved = w.buffers.iter().enumerate().filter(|&(k, b)| filled.iter().any(|f| kept(&f[k], &b.bytes) != kept(&buffers[k], &b.bytes)));
    let moved = moved.flat_map(|(k, b)| (0..b.bytes.len() / 4).map(move |i| (k, i)));
    disagreements(buffers, filled).into_iter().chain(moved).collect()
}

/// How [`run_groups`] runs ([`interp::Memory`]): each byte of a group's LDS
/// as it starts, the nudge of approximate results and its directions,
/// multiply-adds unfused, legacy products plain, narrowings toward zero,
/// regroupable products nudged, groups and waves in another order.
#[derive(Debug, Clone, Copy, Default)]
struct How {
    lds: u8,
    nudge: i32,
    flip: Option<u32>,
    moved: Option<bool>,
    unfused: bool,
    plain: bool,
    narrowed: bool,
    stepped: bool,
    picked: bool,
    regroup: i32,
    order: interp::Order,
    only: Option<u64>,
    zeroed: bool,
    alone: bool,
}

thread_local! {
    /// The wave instructions a reference run on this thread may take ([`interp::Memory::budget`]):
    /// a fuzz's copies fewer ([`crate::fuzz`]).
    pub static STEPS: std::cell::Cell<u64> = const { std::cell::Cell::new(interp::STEP_BUDGET) };
}

/// The hasher of the reference's bookkeeping, whose keys (code offsets, addresses) no
/// adversary picks: FxHash's rotate, xor and multiply, far cheaper than SipHash, the
/// product turned so that its high bits pick the bucket.
#[derive(Debug, Default, Clone, Copy)]
pub struct Fx(u64);

impl std::hash::Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }

    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|&b| self.write_u64(u64::from(b)));
    }

    fn write_u32(&mut self, x: u32) {
        self.write_u64(u64::from(x));
    }

    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x517C_C1B7_2722_0A95);
    }

    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }
}

/// Sets and maps hashed by [`Fx`].
pub type FxSet<T> = std::collections::HashSet<T, std::hash::BuildHasherDefault<Fx>>;
pub type FxMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<Fx>>;

/// Console memory that notes the dwords lanes store different values to
/// ([`interp::Memory::storing`]), with the world's images' texels where
/// their bytes lie.
struct Noted {
    mem: interp::Ranges,
    /// Each image's layout, by its address.
    images: FxMap<u64, interp::ImageLayout>,
    lane: Option<u64>,
    /// By dword address: each byte's last storing lane (`u64::MAX`: none)
    /// and the value it stored, and the [`interp::Memory::phase`] of the last store.
    last: FxMap<u64, ([u64; 4], [u8; 4], (u64, u32))>,
    phase: (u64, u32),
    /// The addresses of the dwords where a lane stored a byte another lane
    /// had stored another value to, or that a lane stored after it loaded one of those
    /// or one a lane of another wave stored with no barrier between ([`Noted::tainted`]).
    contended: std::collections::BTreeSet<u64>,
    /// The lane loading ([`interp::Memory::loading`]), and the lanes that loaded from a dword
    /// of `contended`, which may have found another lane's value: what they store then
    /// hangs on which (9c253aee CS_DefragHeap_PostDefrag moves heap dwords to addresses made
    /// of what it rereads there, where an unaligned store and an aligned one met), or from one
    /// a lane of another wave stored, of another group or of the same past no barrier since:
    /// what they find then hangs on when the waves run, on the console too (da1656ad smh_pose
    /// CS_UpdatePosePosition's records, which its first wave's stores cross in a world).
    loading: Option<u64>,
    tainted: FxSet<u64>,
    /// The base address of an access ([`interp::Memory::based`]), and where the descriptors of
    /// the world's views and samplers start.
    base: Option<u64>,
    made: FxSet<u64>,
    how: How,
    /// [`interp::Memory::typed`], and by buffer of the world how it was
    /// read or written: bit 0 untyped, bit 1 typed.
    typed: bool,
    ways: FxMap<u64, u8>,
    rays: Vec<(u64, interp::bvh::Ray)>,
    took: Took,
    /// The dwords it read ([`Took::read`]), a bit each in 256-byte blocks, and the block last
    /// read, still to add.
    reads: FxMap<u64, u64>,
    block: (u64, u64),
    /// The last read's buffer (its address over [`BUFFER_SPACING`]) and way, which
    /// [`Noted::way`] and [`Took::buffers`] already have.
    seen: Option<(u64, bool)>,
    /// Whether the instruction running wrote within a buffer of the world.
    wrote: bool,
}

/// What of a program a run took ([`interp::Memory::step`]): the instructions it ran with a
/// lane on, each step from one instruction to the next, and the instructions that wrote
/// within a buffer or image of the world, by byte offset in the code; the dwords it read, by
/// address, and the buffers it read in (the heap and tables one), by address over
/// [`BUFFER_SPACING`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Took {
    pub ran: FxSet<u32>,
    pub steps: FxSet<(u32, u32)>,
    pub stored: FxSet<u32>,
    pub read: std::collections::BTreeSet<u64>,
    /// Those of a descriptor the world made, read through an address in the heap, table or
    /// sampler heap that holds it.
    pub made: std::collections::BTreeSet<u64>,
    pub buffers: FxSet<u64>,
    /// The operands of each compare ([`interp::Memory::compared`]), in the first lane on the
    /// first time it ran, and each way a compare came out in a first lane on.
    pub compared: std::collections::BTreeMap<u32, (u32, u32)>,
    pub turned: std::collections::BTreeSet<(u32, bool)>,
    /// How many instructions its waves ran.
    pub length: u64,
    /// Whether an implicit derivative or a DPP took the older values of a lane turned off
    /// ([`interp::Memory::alone`]).
    pub alone: bool,
    /// Whether a NaN result had two NaN sources ([`interp::picks`]).
    pub picks: bool,
}

impl Took {
    /// Adds the instructions, steps, ways compares came out and buffers `t` took.
    pub fn add(&mut self, t: &Took) {
        self.ran.extend(&t.ran);
        self.steps.extend(&t.steps);
        self.stored.extend(&t.stored);
        self.buffers.extend(&t.buffers);
        self.turned.extend(&t.turned);
    }

    /// How many instructions, steps, ways compares came out, stores that wrote and buffers
    /// `t` took that this did not.
    pub fn new_in(&self, t: &Took) -> usize {
        let new = t.ran.difference(&self.ran).count() + t.steps.difference(&self.steps).count();
        let new = new + t.turned.difference(&self.turned).count();
        new + t.stored.difference(&self.stored).count() + t.buffers.difference(&self.buffers).count()
    }

    /// Whether `t` read only dwords of the view heap, the tables after it and the sampler
    /// heap that this read (an index past the heap's views picks a table's), or of descriptors
    /// the world made through the address of the one that holds them ([`Took::made`]).
    pub fn heap_within(&self, t: &Took) -> bool {
        t.read.range(HEAP_ADDRESS..SPILL_ADDRESS).all(|a| self.read.contains(a) || t.made.contains(a))
    }
}

impl Noted {
    fn new(mem: interp::Ranges, w: &World) -> Self {
        let images = w.buffers.iter().filter_map(|b| Some((b.address, interp::ImageLayout::of(b.image.as_ref()?).ok()?))).collect();
        let views = |at: u64, views: &[Option<usize>]| (at..).step_by(32).zip(views).filter_map(|(a, v)| v.map(|_| a)).collect::<Vec<_>>();
        let tables = w.tables.iter().flat_map(|t| views(t.address, &t.entries));
        let made = views(HEAP_ADDRESS, &w.heap).into_iter().chain(tables).chain(w.samplers.iter().map(|s| SAMPLER_HEAP_ADDRESS + 16 * u64::from(s.0))).collect();
        Noted { mem, images, lane: None, last: Default::default(), phase: (0, 0), contended: Default::default(), loading: None, tainted: FxSet::default(), base: None, made, how: How::default(), typed: false, ways: Default::default(), rays: Vec::new(), took: Took::default(), reads: FxMap::default(), block: (0, 0), seen: None, wrote: false }
    }

    /// What the run took, the dwords it read with it.
    fn taken(&mut self) -> Took {
        let (k, bits) = std::mem::take(&mut self.block);
        *self.reads.entry(k).or_default() |= bits;
        let dwords = |(k, mut bits): (u64, u64)| std::iter::from_fn(move || (bits != 0).then(|| (256 * k + 4 * u64::from(bits.trailing_zeros()), bits &= bits - 1).0));
        Took { read: self.reads.drain().flat_map(dwords).collect(), picks: interp::picks(), ..std::mem::take(&mut self.took) }
    }

    /// An access through a buffer's address that lands in another buffer faults, as one past
    /// its end does: a scalar offset, which the console's range check leaves out, takes it
    /// there, where the host reads 0 (f4964435 CS_DefragHeap_DefragPrepass's world 1010, a
    /// constant of 16 MiB on).
    fn within(&self, addr: u64, len: usize, write: bool) -> Result<(), interp::Fault> {
        match self.base {
            Some(b) if b >= BUFFER_ADDRESS && b / BUFFER_SPACING != addr / BUFFER_SPACING => Err(interp::Fault { addr, len, write }),
            _ => Ok(()),
        }
    }

    fn way(&mut self, addr: u64) {
        if let Some(at) = addr.checked_sub(BUFFER_ADDRESS) {
            *self.ways.entry(at / BUFFER_SPACING).or_default() |= 1 << u8::from(self.typed);
        }
    }

    /// Whether the program read each view of `w` as the world made it: a
    /// typed view by typed accesses alone, another by none. The host's view
    /// is of one kind, where the console's descriptor is read either way;
    /// one of elements of one dword (R32, or a stride of 4) is read either
    /// way alike, on the host too.
    fn misread(&self, w: &World) -> Result<(), String> {
        for v in w.views.iter().filter(|v| !matches!(v.kind, Kind::Typed(22) | Kind::Structured(4))) {
            let typed = matches!(v.kind, Kind::Typed(_));
            if self.ways.get(&(v.buffer as u64)).is_some_and(|&ways| ways >> u8::from(!typed) & 1 != 0) {
                let (is, read) = if typed { ("typed", "untyped") } else { ("untyped", "typed") };
                return Err(format!("the {is} view of this world at {} read {read}", w.buffers[v.buffer].label));
            }
        }
        Ok(())
    }
}

impl interp::Memory for Noted {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), interp::Fault> {
        self.within(addr, out.len(), false)?;
        if self.seen != Some((addr / BUFFER_SPACING, self.typed)) {
            self.way(addr);
            self.took.buffers.insert(addr / BUFFER_SPACING);
            self.seen = Some((addr / BUFFER_SPACING, self.typed));
        }
        for a in (addr & !3..addr + out.len() as u64).step_by(4) {
            if a / 256 != self.block.0 {
                let (k, bits) = std::mem::replace(&mut self.block, (a / 256, 0));
                *self.reads.entry(k).or_default() |= bits;
            }
            self.block.1 |= 1 << (a / 4 % 64);
        }
        if let Some(lane) = self.loading {
            let raced = |a: u64| {
                self.last.get(&a).is_some_and(|&(lanes, _, (g, b))| {
                    lanes.iter().any(|&l| l != u64::MAX && l / 64 != lane / 64) && (g != self.phase.0 || b == self.phase.1)
                })
            };
            if self.contended.range(addr & !3..addr + out.len() as u64).next().is_some() || (addr & !3..addr + out.len() as u64).step_by(4).any(raced) {
                self.tainted.insert(lane);
            }
        }
        // A descriptor's start, and the heap, table or sampler heap an address lies in.
        let start = addr & if addr < SAMPLER_HEAP_ADDRESS { !31 } else { !15 };
        let within = |a: u64| a.wrapping_sub(HEAP_ADDRESS) / HEAP_BYTES;
        if (HEAP_ADDRESS..SPILL_ADDRESS).contains(&addr) && self.base.is_some_and(|b| within(b) == within(addr)) && self.made.contains(&start) {
            self.took.made.insert(addr & !3);
        }
        self.mem.read(addr, out)
    }

    fn based(&mut self, base: Option<u64>) {
        self.base = base;
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), interp::Fault> {
        self.within(addr, data.len(), true)?;
        self.way(addr);
        self.wrote |= addr >= BUFFER_ADDRESS;
        self.mem.write(addr, data)?;
        if let Some(lane) = self.lane {
            // A dword's bytes at a time.
            let (mut at, mut rest) = (addr, data);
            while !rest.is_empty() {
                let (lanes, values, phase) = self.last.entry(at & !3).or_insert(([u64::MAX; 4], [0; 4], self.phase));
                *phase = self.phase;
                let n = rest.len().min(4 - (at & 3) as usize);
                for (i, &byte) in ((at & 3) as usize..).zip(&rest[..n]) {
                    if lanes[i] != u64::MAX && lanes[i] != lane && values[i] != byte || self.tainted.contains(&lane) {
                        self.contended.insert(at & !3);
                    }
                    (lanes[i], values[i]) = (lane, byte);
                }
                (at, rest) = (at + n as u64, &rest[n..]);
            }
        }
        Ok(())
    }

    fn storing(&mut self, lane: Option<u64>) {
        self.lane = lane;
    }

    fn loading(&mut self, lane: Option<u64>) {
        self.loading = lane;
    }

    fn phase(&mut self, group: u64, barriers: u32) {
        self.phase = (group, barriers);
    }

    fn typed(&mut self, typed: bool) {
        self.typed = typed;
    }

    fn ray(&mut self, node: u64, ray: &interp::bvh::Ray) {
        self.rays.push((node, *ray));
    }

    fn step(&mut self, from: u32, to: u32, on: bool) {
        if on {
            self.took.ran.insert(from);
        }
        self.took.length += 1;
        if std::mem::take(&mut self.wrote) {
            self.took.stored.insert(from);
        }
        self.took.steps.insert((from, to));
    }

    fn compared(&mut self, at: u32, a: u32, b: u32, so: bool) {
        self.took.compared.entry(at).or_insert((a, b));
        self.took.turned.insert((at, so));
    }

    fn lds_fill(&self) -> u8 {
        self.how.lds
    }

    fn budget(&self) -> u64 {
        STEPS.with(std::cell::Cell::get)
    }

    fn nudge(&self) -> i32 {
        self.how.nudge
    }

    fn nudge_flip(&self) -> Option<u32> {
        self.how.flip
    }

    fn nudge_only(&self) -> Option<bool> {
        self.how.moved
    }

    fn unfused(&self) -> bool {
        self.how.unfused
    }

    fn narrowed(&self) -> bool {
        self.how.narrowed
    }

    fn stepped(&self) -> bool {
        self.how.stepped
    }

    fn regroup(&self) -> i32 {
        self.how.regroup
    }

    fn picked(&self) -> bool {
        self.how.picked
    }

    fn order(&self) -> interp::Order {
        self.how.order
    }

    fn only(&self) -> Option<u64> {
        self.how.only
    }

    fn plain(&self) -> bool {
        self.how.plain
    }

    fn zeroed(&self) -> bool {
        self.how.zeroed
    }

    fn alone(&mut self) -> bool {
        self.took.alone = true;
        self.how.alone
    }

    fn sample(&mut self, s: &interp::Sample) -> Option<Result<Vec<[f32; 4]>, String>> {
        crate::oracle::sample(s, self.mem.bytes(s.image.base).unwrap_or_default())
    }

    fn texel(&mut self, base: u64, mip: u32, x: u32, y: u32, z: u32, out: &mut [u8]) -> Result<(), interp::Fault> {
        let at = self.texel_address(base, mip, [x, y, z], out.len()).ok_or(interp::Fault { addr: base, len: out.len(), write: false })?;
        self.read(at, out)
    }

    fn store_texel(&mut self, base: u64, mip: u32, x: u32, y: u32, z: u32, data: &[u8]) -> Result<(), interp::Fault> {
        let at = self.texel_address(base, mip, [x, y, z], data.len()).ok_or(interp::Fault { addr: base, len: data.len(), write: true })?;
        self.write(at, data)
    }
}

impl Noted {
    /// Where texel `at` of level `mip` of the image at `base` lies, if
    /// there is one of `len` bytes.
    fn texel_address(&self, base: u64, mip: u32, at: [u32; 3], len: usize) -> Option<u64> {
        let l = self.images.get(&base).filter(|l| l.element as usize == len)?;
        let level: usize = (0..mip).map(|m| l.level_bytes(m)).sum();
        Some(base + (level + l.texel_offset(mip, at)?) as u64)
    }
}

/// The dwords of world `w`'s buffers at `contended`'s addresses ([`Noted::contended`]).
fn contended_dwords(w: &World, contended: &std::collections::BTreeSet<u64>) -> Vec<(usize, usize)> {
    let at = |(k, b): (usize, &Buffer)| contended.range(b.address..b.address + b.bytes.len() as u64).map(|&a| (k, ((a - b.address) / 4) as usize)).collect::<Vec<_>>();
    w.buffers.iter().enumerate().flat_map(at).collect()
}

/// What [`run_groups`] leaves.
type Ran = (Vec<Arc<Vec<u8>>>, std::collections::BTreeSet<u64>, Took, Vec<(u64, interp::bvh::Ray)>, std::collections::BTreeMap<u64, [u64; 4]>);

/// Runs `native` on the reference interpreter in world `w`, `groups` of
/// them in the interpreter's order: each buffer's bytes afterwards, the
/// addresses of the dwords lanes stored different values to, the node
/// tests' rays, and the addresses of the dwords lanes stored to with each byte's last lane.
fn run_groups(native: &NativeProgram, w: &World, groups: [u32; 3], how: How) -> Result<Ran, String> {
    let mut mem = run_noted(native, w, groups, how)?;
    let buffers = w.buffers.iter().map(|b| mem.mem.take(b.address).unwrap_or_default()).collect();
    let took = mem.taken();
    Ok((buffers, mem.contended, took, mem.rays, mem.last.into_iter().map(|(a, (lanes, ..))| (a, lanes)).collect()))
}

/// [`run_groups`]' run: the memory as it leaves it.
fn run_noted(native: &NativeProgram, w: &World, groups: [u32; 3], how: How) -> Result<Noted, String> {
    let (mem, user_sgprs) = console(native, w)?;
    let mut mem = Noted { how, ..Noted::new(mem, w) };
    let d = interp::Dispatch { program: native, user_sgprs, groups };
    interp::run_compute(&d, &mut mem).map_err(interp_error)?;
    mem.misread(w)?;
    Ok(mem)
}

/// What of `native`, of shape `shape`, its run in world `w` takes on the reference: a
/// compute program's one run, a draw's first ([`Console::took`]).
pub fn took(native: &NativeProgram, shape: &Shape, w: &World) -> Result<Took, String> {
    match shape.draw {
        None => run_noted(native, w, w.groups, How::default()).map(|mut m| m.taken()),
        Some(_) => reference(native, shape, w, false).map(|c| c.took),
    }
}

/// How [`interp_error`] says [`interp::Error::Cut`]: a world [`Verdict::LoopCut`] counts.
const CUT: &str = "console went back to the loop at ";

/// What the reference interpreter's error says in a verdict.
fn interp_error(e: interp::Error) -> String {
    match e {
        interp::Error::Unsupported { offset, what } => format!("interpreter unsupported: {what} at {offset:#x}"),
        interp::Error::Fault { offset, fault } => format!("console fault at {offset:#x}: {fault:?}"),
        interp::Error::Budget { looping: None } => "console ran past its step budget".to_owned(),
        interp::Error::Budget { looping: Some(at) } => {
            format!("console ran past its step budget in a loop at {at:#x} that came back to a state it was in (a walk that revisits a node): one that does not end")
        }
        e @ interp::Error::Cut { .. } => format!("console {e}"),
    }
}

/// [`run_console`] of a geometry program drawing world `w`'s triangles
/// ([`Draw`]): one GS wave of a lane each, then the copy shader; the
/// vertices of the triangles of their strips in the stream output buffer.
pub fn run_geometry(native: &NativeProgram, d: &Draw, w: &World) -> Result<Console, String> {
    let (mem, user) = console(native, w)?;
    let mut mem = Noted::new(mem, w);
    let drawn = w.drawn.ok_or("a world that draws nothing")?;
    let word = |b: &[u8]| u32::from_le_bytes(b.try_into().expect("4"));
    let items: Vec<Vec<u32>> =
        w.buffers[drawn.vertices].bytes.chunks(drawn.stride as usize).map(|i| i.chunks(4).map(word).collect()).collect();
    let prims: Vec<[usize; 3]> = (0..items.len() / 3).map(|t| [3 * t, 3 * t + 1, 3 * t + 2]).collect();
    let user: Vec<(u8, u32)> = user.iter().enumerate().map(|(k, &v)| (k as u8, v)).collect();
    let lanes = crate::geometry::reference(native, &items, &prims, &user, &mut mem).map_err(interp_error)?;
    let mut out = Vec::new();
    for vertex in lanes.iter().flatten().flatten() {
        for &(target, ch, part) in &d.stream {
            let x = vertex.iter().find(|e| e.0 == target).and_then(|e| e.1[usize::from(ch)]);
            out.extend(part.of(x.ok_or("a stream output channel the copy shader does not export")?).to_le_bytes());
        }
    }
    let mut buffers: Vec<Vec<u8>> = w.buffers.iter().map(|b| mem.mem.take(b.address).map(Arc::unwrap_or_clone).unwrap_or_default()).collect();
    let stream = &mut buffers[drawn.stream];
    stream.get_mut(..out.len()).ok_or("more stream output than its buffer takes")?.copy_from_slice(&out);
    Ok(Console { took: mem.taken(), ..buffers.into() })
}

/// What the registers nothing loads hold in the second run of [`run_vertex`].
const REST: u32 = 0x5A5A_5A5A;

/// Where a vertex program's fetch shader lies: outside the program and the world.
const FETCH_ADDRESS: u64 = 0x7FE0_0000_0000;

/// [`run_console`] of a vertex program drawing world `w`'s vertices
/// ([`VertexDraw`]), as the console runs it: waves of a lane each vertex,
/// instance after instance, with the vertex id in v0, the instance id in v3
/// and user data dword k in its SGPR; every lane on at the start. The fetch
/// shader is the runtime's code, not the program's: it is taken to load
/// each attribute channel into its VGPR and to change nothing else, when the
/// program calls it ([`VertexDraw::fetch`]; the attributes are there from
/// the start of a program that does not). What each vertex exports is in
/// the stream output buffer, in the stream's order.
///
/// The program runs four times. With the registers nothing loads holding
/// [`REST`] in place of 0: a result that differs depends on one of them,
/// which is not modelled. And with each result of the instructions the
/// console only approximates ([`interp::approximate`]) a unit in the last
/// place up, and down: the dwords that differ then are
/// [`Console::approximate`].
pub fn run_vertex(native: &NativeProgram, d: &Draw, w: &World) -> Result<Console, String> {
    vertex_nudged(native, d, w, false)
}

/// [`run_vertex`], with `wide` as [`console_nudged`]'s.
fn vertex_nudged(native: &NativeProgram, d: &Draw, w: &World, wide: bool) -> Result<Console, String> {
    let (memory, user) = console(native, w)?;
    let (Some(drawn), Some(v)) = (w.drawn, &d.vertex) else {
        return Err("a world that draws no vertices".to_owned());
    };
    let word = |b: &[u8]| u32::from_le_bytes(b.try_into().expect("4"));
    let items: Vec<Vec<u32>> =
        w.buffers[drawn.vertices].bytes.chunks(drawn.stride as usize).map(|i| i.chunks(4).map(word).collect()).collect();
    let ids: Vec<u32> = (0..items.len() as u32).collect();
    let lanes = if native.wave64 { 64 } else { 32 };
    // Each buffer afterwards, and where each stream channel was exported.
    let run = |rest: u32, how: How| -> Result<(Vec<Arc<Vec<u8>>>, Vec<u32>, Took, Vec<(usize, usize)>), String> {
        let mut mem = Noted { how, ..Noted::new(memory.clone(), w) };
        let (mut out, mut offsets) = (Vec::new(), Vec::new());
        for instance in 0..drawn.instances {
            for (n, wave) in ids.chunks(lanes).enumerate() {
                let first_lane = 64 * (u64::from(instance) * ids.len().div_ceil(lanes) as u64 + n as u64);
                let mut vgprs = vec![(0, wave.to_vec()), (3, vec![instance; wave.len()])];
                let mut loaded = Vec::new();
                for (k, &(vgpr, _)) in v.attributes.iter().enumerate() {
                    loaded.extend(vgpr.map(|r| (r, wave.iter().map(|&id| items[id as usize][k]).collect())));
                }
                let mut sgprs: Vec<(u8, u32)> = user.iter().enumerate().map(|(k, &x)| (native.stage.user_sgpr(k as u8), x)).collect();
                let routine = v.fetch.map(|s| {
                    sgprs.extend([(s, FETCH_ADDRESS as u32), (s + 1, (FETCH_ADDRESS >> 32) as u32)]);
                    (FETCH_ADDRESS, std::mem::take(&mut loaded))
                });
                vgprs.extend(loaded);
                let start = interp::Start { sgprs, vgprs, exec: u64::MAX >> (64 - wave.len()), rest, routine, first_lane, ..Default::default() };
                let ran = interp::run_wave(native, &start, &mut [], &mut mem).map_err(interp_error)?;
                for lane in 0..wave.len() {
                    for &(target, ch, part) in &d.stream {
                        let channel = |e: &interp::Exported| {
                            let lane = e.lanes.iter().find(|l| l.0 == lane).filter(|_| e.target == target)?;
                            Some((e.offset, lane.1[usize::from(ch)]?))
                        };
                        let mut exports = ran.exports.iter().filter_map(channel);
                        let Some((offset, x)) = exports.next() else {
                            return Err(format!("interpreter unsupported: a vertex that does not export target {target} channel {ch}"));
                        };
                        if exports.next().is_some() {
                            return Err(format!("interpreter unsupported: a second export of target {target} by a vertex at {offset:#x}"));
                        }
                        out.extend(part.of(x).to_le_bytes());
                        offsets.push(offset);
                    }
                }
            }
        }
        mem.misread(w)?;
        let mut buffers: Vec<_> = w.buffers.iter().map(|b| mem.mem.take(b.address).unwrap_or_default()).collect();
        let stream = Arc::make_mut(&mut buffers[drawn.stream]);
        stream.get_mut(..out.len()).ok_or("more stream output than its buffer takes")?.copy_from_slice(&out);
        Ok((buffers, offsets, mem.taken(), contended_dwords(w, &mem.contended)))
    };
    let (buffers, offsets, took, mut raced) = run(0, How::default())?;
    if let Some(&(buffer, dword)) = disagreements(&buffers, &[run(REST, How::default())?.0]).first() {
        let at = if buffer == drawn.stream { offsets[dword] } else { 0 };
        return Err(format!("interpreter unsupported: a result that depends on a register nothing loads at {at:#x}"));
    }
    raced.extend(halves(native, &buffers, &took, |how| run(0, how).map(|r| r.0))?);
    raced.sort_unstable();
    raced.dedup();
    sided(native, buffers, raced, took, wide, |how| run(0, how).map(|r| r.0))
}

/// `s_sendmsg` GS_ALLOC_REQ: a mesh program's output counts, M0 the vertices | the
/// primitives << 12.
const GS_ALLOC_REQ: u16 = 9;

/// [`run_console`] of a mesh program ([`MeshDraw`]), as the console runs it:
/// the world's groups one after another, each as waves of the program's
/// size sharing the group's LDS, with user data dword k in its SGPR, the
/// wave's index in the group in s3 bits 24-27 and the group id times
/// [`MeshDraw::stride`] in v5, every lane of the group on. The counts are
/// those of the one GS_ALLOC_REQ the group sends. Lane n's exports are vertex
/// n's (the last export of a channel) and primitive n's: of a vertex below
/// the count, the channels it exports; of a primitive below the count, the
/// indices it exports (0, 0, 0 if it culls it, with bit 31) and the channels
/// of its outputs if it is drawn; and the counts, after the indices of slots 0
/// and 1. The rest of the capture, the vertices and primitives past the counts
/// and a primitive with an index past the vertex count among them, is not the
/// console's to say.
///
/// The program runs as [`run_vertex`] does, the registers nothing loads
/// (s3's other bits among them) [`REST`] in the second run; and once more
/// with other bytes in LDS as a group starts: what differs then reads LDS
/// no lane wrote.
pub fn run_mesh(native: &NativeProgram, d: &Draw, w: &World) -> Result<Console, String> {
    mesh_nudged(native, d, w, false)
}

/// [`run_mesh`], with `wide` as [`console_nudged`]'s.
fn mesh_nudged(native: &NativeProgram, d: &Draw, w: &World, wide: bool) -> Result<Console, String> {
    let (memory, user) = console(native, w)?;
    let (Some(drawn), Some(m)) = (w.drawn, &d.mesh) else {
        return Err("a world that draws no mesh".to_owned());
    };
    let lanes = if native.wave64 { 64 } else { 32 };
    let slot = m.slot();
    // Each buffer afterwards, the capture's dwords not compared, and the
    // offset of the export of each capture dword.
    let run = |rest: u32, how: How| -> Result<(Vec<Arc<Vec<u8>>>, Vec<(usize, usize)>, FxMap<usize, u32>, Took), String> {
        let mut mem = Noted { how, ..Noted::new(memory.clone(), w) };
        let mut out = vec![0u32; (w.groups[0] * m.threads) as usize * slot];
        let (mut unsaid, mut offsets) = (Vec::new(), FxMap::default());
        for g in 0..w.groups[0] {
            let waves = m.threads.div_ceil(lanes);
            let starts: Vec<interp::Start> = (0..waves)
                .map(|k| {
                    let on = (m.threads - k * lanes).min(lanes);
                    let mut sgprs: Vec<(u8, u32)> = user.iter().enumerate().map(|(i, &x)| (native.stage.user_sgpr(i as u8), x)).collect();
                    sgprs.push((3, k << 24 | rest & !(0xF << 24)));
                    let vgprs = vec![(5, vec![g * m.stride; lanes as usize])];
                    let first_lane = 64 * u64::from(g * waves + k);
                    interp::Start { sgprs, vgprs, exec: u64::MAX >> (64 - on), rest, first_lane, ..Default::default() }
                })
                .collect();
            let mut lds = vec![interp::Memory::lds_fill(&mem); m.lds_bytes as usize];
            let ran = interp::run_group(native, &starts, &mut lds, &mut mem).map_err(interp_error)?;
            // The counts.
            let sent: Vec<u32> = ran.iter().flat_map(|r| &r.sent).filter(|s| s.imm & 0xF == GS_ALLOC_REQ).map(|s| s.m0).collect();
            let &[m0] = &sent[..] else {
                return Err(format!("interpreter unsupported: a mesh group that sends {} output counts", sent.len()));
            };
            let (vertices, primitives) = (m0 & 0xFFF, m0 >> 12 & 0xFFF);
            // Each lane's last export of each target's channels, and where.
            let mut exports: FxMap<(u32, u8), [Option<(u32, u32)>; 4]> = FxMap::default();
            for (k, r) in ran.iter().enumerate() {
                for e in &r.exports {
                    for (lane, values) in &e.lanes {
                        let x = exports.entry((k as u32 * lanes + *lane as u32, e.target)).or_default();
                        for (c, v) in values.iter().enumerate() {
                            if let Some(v) = v {
                                x[c] = Some((*v, e.offset));
                            }
                        }
                    }
                }
            }
            let channel = |n: u32, s: Option<(u8, u8, Part)>| {
                let (target, ch, part) = s?;
                exports.get(&(n, target)).and_then(|x| x[usize::from(ch)]).map(|(v, at)| (part.of(v), at))
            };
            for n in 0..m.threads {
                let base = (g * m.threads + n) as usize * slot;
                let mut put = |at: usize, x: Option<(u32, u32)>| match x {
                    Some((v, offset)) => {
                        out[base + at] = v;
                        offsets.insert(base + at, offset);
                    }
                    None => unsaid.push((drawn.stream, base + at)),
                };
                for (i, &s) in m.vertex.iter().enumerate() {
                    put(i, channel(n, s).filter(|_| n < vertices));
                }
                let prim = channel(n, Some((20, 0, Part::Whole)));
                let corners = prim.map(|(x, at)| (if x >> 31 != 0 { [0; 3] } else { [0, 10, 20].map(|b| x >> b & 0x1FF) }, at));
                let drawn_prim = match corners {
                    Some((c, _)) if n >= primitives || c.iter().any(|&i| i >= vertices) => None,
                    c => c,
                };
                for i in 0..3 {
                    put(m.vertex.len() + i, drawn_prim.map(|(c, at)| (c[i], at)));
                }
                if n < 2 {
                    put(m.vertex.len() + 3, Some(([vertices, primitives][n as usize], 0)));
                }
                let culled = n >= primitives || prim.is_some_and(|p| p.0 >> 31 != 0);
                for (i, &s) in m.primitive.iter().enumerate() {
                    put(m.vertex.len() + 4 + i, channel(n, s).filter(|_| drawn_prim.is_some() && !culled));
                }
            }
        }
        mem.misread(w)?;
        let mut buffers: Vec<_> = w.buffers.iter().map(|b| mem.mem.take(b.address).unwrap_or_default()).collect();
        let bytes: Vec<u8> = out.iter().flat_map(|x| x.to_le_bytes()).collect();
        Arc::make_mut(&mut buffers[drawn.stream]).get_mut(..bytes.len()).ok_or("more capture than its buffer takes")?.copy_from_slice(&bytes);
        Ok((buffers, unsaid, offsets, mem.taken()))
    };
    let (buffers, mut raced, offsets, took) = run(0, How::default())?;
    if let Some(&(buffer, dword)) = disagreements(&buffers, &[run(REST, How::default())?.0]).first() {
        let at = if buffer == drawn.stream { offsets.get(&dword).copied().unwrap_or(0) } else { 0 };
        return Err(format!("interpreter unsupported: a result that depends on a register nothing loads at {at:#x}"));
    }
    if m.lds_bytes > 0 {
        raced.extend(lds_decided(w, &buffers, &LDS_FILLS.map(|lds| run(0, How { lds, ..How::default() }).map(|r| r.0)).into_iter().collect::<Result<Vec<_>, _>>()?));
    }
    raced.extend(halves(native, &buffers, &took, |how| run(0, how).map(|r| r.0))?);
    raced.sort_unstable();
    raced.dedup();
    sided(native, buffers, raced, took, wide, |how| run(0, how).map(|r| r.0))
}

/// Set for `shader-diff --probe`'s runs: a pixel the reference does not keep is not
/// compared ([`run_pixel`]), as a probe's export may run where the console's EXEC is not
/// the host's lanes (in a branch the host's other lanes go round to the export); with a
/// pixel (`--probe-pixel`), only that one, bit for bit.
pub static PROBING: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();

/// [`run_console`] of a pixel program drawing world `w`'s triangles
/// ([`PixelDraw`]), as the console runs it: in waves of quads, a quad of
/// four lanes for each triangle (lane k of a quad the pixel in its column k
/// & 1 and row k >> 1 of the two by two block the triangle's pixel lies
/// in), of which only the lane of the triangle's pixel is in EXEC at the
/// start: the program widens EXEC to whole quads where it needs the
/// others (`s_wqm`). Every lane of a quad has the triangle's attributes,
/// the pixel centre of its own place in x and y, the triangle's depth in z
/// and 1 in w, and user data dword k in its SGPR; the barycentric weights
/// are any, the same in every lane.
///
/// A pixel is kept if its lane is in EXEC at the export that carries the
/// valid mask; a kept pixel holds what its lane exported to each target, a
/// pixel not kept what the targets were cleared to ([`CLEARED`]). The
/// result is in the stream output buffer, pixel by pixel in the stream's
/// order.
///
/// The program runs as [`run_vertex`] does, and once more with other
/// barycentric weights, of the other sign: a result that differs then
/// depends on them (or on the sign of a zero attribute, which hangs on
/// theirs), which the world does not define.
pub fn run_pixel(native: &NativeProgram, d: &Draw, w: &World) -> Result<Console, String> {
    pixel_nudged(native, d, w, false)
}

/// [`run_pixel`], with `wide` as [`console_nudged`]'s.
fn pixel_nudged(native: &NativeProgram, d: &Draw, w: &World, wide: bool) -> Result<Console, String> {
    use shaders::io::Input;
    let (memory, user) = console(native, w)?;
    let (Some(drawn), Some(p)) = (w.drawn, &d.pixel) else {
        return Err("a world that draws no pixels".to_owned());
    };
    let word = |b: &[u8]| u32::from_le_bytes(b.try_into().expect("4"));
    // A pixel's item: its triangle's first vertex's.
    let items: Vec<Vec<u32>> =
        w.buffers[drawn.vertices].bytes.chunks(drawn.stride as usize).step_by(3).map(|i| i.chunks(4).map(word).collect()).collect();
    // Each 16-bit attribute's dwords at each pixel: two halves each, of floats that are 16-bit values.
    let mut packed = Vec::new();
    for (attr, of) in &p.halves {
        let mut rows = Vec::new();
        for item in &items {
            let mut row = [0u32; 4];
            for (h, k) in of.iter().enumerate().filter_map(|(h, k)| Some((h, (*k)? as usize))) {
                let x = f64::from(f32::from_bits(item[k]));
                let b = interp::f16_from_f64(x);
                if interp::f16_to_f64(b) != x {
                    return Err(format!("interpreter unsupported: a 16-bit input's {x}, not a 16-bit value"));
                }
                row[h / 2] |= u32::from(b) << (16 * (h % 2));
            }
            rows.push(row);
        }
        packed.push((*attr, rows));
    }
    // Whether each pixel's triangle faces the front: clockwise on the target, its area in
    // clip space (y up) negative.
    let corners: Vec<&[u8]> = w.buffers[drawn.vertices].bytes.chunks(drawn.stride as usize).collect();
    let fronts: Vec<bool> = corners
        .chunks(3)
        .map(|t| {
            let at = |k: usize, c: usize| f32::from_le_bytes(t[k][4 * (4 * d.position_row as usize + c)..][..4].try_into().expect("4"));
            (at(1, 0) - at(0, 0)) * (at(2, 1) - at(0, 1)) < (at(1, 1) - at(0, 1)) * (at(2, 0) - at(0, 0))
        })
        .collect();
    let ids: Vec<u32> = (0..items.len() as u32).collect();
    let quads = if native.wave64 { 16 } else { 8 };
    let place = |id: u32| (id % SIDE, id / SIDE);
    let cleared = |target: u8| p.cleared(target);
    let run = |rest: u32, how: How, weights: [f32; 2]| -> Result<(Vec<Arc<Vec<u8>>>, Vec<u32>, Took, Vec<(usize, usize)>), String> {
        let mut mem = Noted { how, ..Noted::new(memory.clone(), w) };
        let (mut out, mut offsets, mut unkept) = (Vec::new(), Vec::new(), Vec::new());
        for (n, wave) in ids.chunks(quads).enumerate() {
            // What a lane of each quad holds, lane by lane.
            let lanes = |f: &dyn Fn(u32, u32) -> u32| -> Vec<u32> { wave.iter().flat_map(|&id| (0..4).map(move |k| f(id, k))).collect() };
            let mut vgprs = Vec::new();
            for &(r, input) in &p.loaded {
                let item = |id: u32, c: usize| items[id as usize][4 * d.position_row as usize + c];
                vgprs.push((r, match input {
                    Input::Barycentric { index: index @ 0..=1, .. } => lanes(&|_, _| weights[usize::from(index)].to_bits()),
                    Input::Position(0) => lanes(&|id, k| (((place(id).0 & !1) + (k & 1)) as f32 + 0.5).to_bits()),
                    Input::Position(1) => lanes(&|id, k| (((place(id).1 & !1) + (k >> 1)) as f32 + 0.5).to_bits()),
                    Input::Position(2) => lanes(&|id, _| item(id, 2)),
                    Input::Position(3) => lanes(&|_, _| 1f32.to_bits()),
                    // Facing the front: a float above 0, as the console tests it (not 0 as an
                    // integer, or above 0 as a float), whose bits the world does not say, other in
                    // the second run; the back 0.
                    Input::FrontFace => lanes(&|id, _| if fronts[id as usize] { 0x3F80_0000 | rest >> 9 } else { 0 }),
                    _ => continue,
                }));
            }
            let mut attributes = vec![Vec::new(); p.attributes.iter().map(|a| a.0).chain(p.halves.iter().map(|h| h.0)).map(|a| usize::from(a) + 1).max().unwrap_or(0)];
            for &(attr, row) in &p.attributes {
                let row = |id: &u32| -> [u32; 4] { items[*id as usize][4 * row as usize..][..4].try_into().expect("a row") };
                attributes[usize::from(attr)] = wave.iter().flat_map(|id| [row(id); 4]).collect();
            }
            for (attr, rows) in &packed {
                attributes[usize::from(*attr)] = wave.iter().flat_map(|&id| [rows[id as usize]; 4]).collect();
            }
            let lane = |q: usize, id: u32| 4 * q + ((place(id).0 & 1) + 2 * (place(id).1 & 1)) as usize;
            let exec = wave.iter().enumerate().fold(0u64, |e, (q, &id)| e | 1 << lane(q, id));
            let sgprs = user.iter().enumerate().map(|(k, &x)| (native.stage.user_sgpr(k as u8), x)).collect();
            let start = interp::Start { sgprs, vgprs, exec, rest, attributes, first_lane: 64 * n as u64, ..Default::default() };
            let ran = interp::run_wave(native, &start, &mut [], &mut mem).map_err(interp_error)?;
            let masks: Vec<_> = ran.exports.iter().filter(|e| e.vm).collect();
            let [last] = masks[..] else {
                return Err(format!("interpreter unsupported: a wave that exports the valid mask {} times", masks.len()));
            };
            for (q, &id) in wave.iter().enumerate() {
                let lane = lane(q, id);
                // A probe's pixel is kept where its lane exports target 0 (on at the probe).
                let kept = match PROBING.get() {
                    Some(_) => ran.exports.iter().any(|e| e.target == 0 && e.lanes.iter().any(|l| l.0 == lane)),
                    None => last.lanes.iter().any(|l| l.0 == lane),
                };
                for &(target, ch, _) in &d.stream {
                    let channel = |e: &interp::Exported| {
                        let lane = e.lanes.iter().find(|l| l.0 == lane).filter(|_| e.target == target)?;
                        Some((e.offset, lane.1[usize::from(ch)]?))
                    };
                    let mut exports = ran.exports.iter().filter_map(channel);
                    if PROBING.get().is_some_and(|only| !kept || only.is_some_and(|p| p != id)) {
                        unkept.push((drawn.stream, out.len() / 4));
                    }
                    let (offset, x) = match (kept, exports.next()) {
                        (false, _) => (last.offset, cleared(target)),
                        (true, Some((offset, z))) if target == 8 => match f32::from_bits(z) {
                            z if z.is_nan() => return Err(format!("interpreter unsupported: a depth of NaN at {offset:#x}")),
                            z => (offset, if z > 0.0 { z.min(1.0).to_bits() } else { 0 }),
                        },
                        (true, Some(e)) => e,
                        // The triangle's own depth, where the program writes none.
                        (true, None) if target == 8 => (last.offset, items[id as usize][4 * d.position_row as usize + 2]),
                        (true, None) => {
                            return Err(format!("interpreter unsupported: a pixel kept at {:#x} that does not export target {target} channel {ch}", last.offset));
                        }
                    };
                    if kept && exports.next().is_some() {
                        return Err(format!("interpreter unsupported: a second export of target {target} by a pixel at {offset:#x}"));
                    }
                    out.extend(x.to_le_bytes());
                    offsets.push(offset);
                }
            }
        }
        mem.misread(w)?;
        let mut buffers: Vec<_> = w.buffers.iter().map(|b| mem.mem.take(b.address).unwrap_or_default()).collect();
        let stream = Arc::make_mut(&mut buffers[drawn.stream]);
        stream.get_mut(..out.len()).ok_or("more pixels than the stream's buffer takes")?.copy_from_slice(&out);
        unkept.extend(contended_dwords(w, &mem.contended));
        Ok((buffers, offsets, mem.taken(), unkept))
    };
    const WEIGHTS: [[f32; 2]; 2] = [[0.25, 0.5], [-0.75, -0.125]];
    let (buffers, offsets, took, mut raced) = run(0, How::default(), WEIGHTS[0])?;
    let hangs = |other: Vec<Arc<Vec<u8>>>, on: &str| match disagreements(&buffers, &[other]).first() {
        Some(&(buffer, dword)) => {
            let at = if buffer == drawn.stream { offsets[dword] } else { 0 };
            Err(format!("interpreter unsupported: a result that depends on {on} at {at:#x}"))
        }
        None => Ok(()),
    };
    hangs(run(REST, How::default(), WEIGHTS[0])?.0, "a register nothing loads")?;
    hangs(run(0, How::default(), WEIGHTS[1])?.0, "the barycentric weights")?;
    raced.extend(halves(native, &buffers, &took, |how| run(0, how, WEIGHTS[0]).map(|r| r.0))?);
    raced.sort_unstable();
    raced.dedup();
    if let Some(Some(_)) = PROBING.get() {
        raced.extend(buffers.iter().enumerate().filter(|&(k, _)| k != drawn.stream).flat_map(|(k, b)| (0..b.len() / 4).map(move |i| (k, i))));
        raced.sort_unstable();
    }
    let c = sided(native, buffers, raced, took, wide, |how| run(0, how, WEIGHTS[0]).map(|r| r.0))?;
    // A probe's pixel bit for bit: its value at the probe, not what the program makes of it.
    Ok(match PROBING.get() {
        Some(Some(_)) => Console { approximate: Some(Vec::new()), nudged: Vec::new(), unfused: None, plain: None, met: None, narrowed: Vec::new(), picked: None, regrouped: Vec::new(), ..c },
        _ => c,
    })
}

/// How close two dwords must be.
#[derive(Debug, Clone, Copy)]
pub struct Tolerance {
    /// Units in the last place two floats may differ by.
    pub ulps: u32,
    /// Or relative difference.
    pub relative: f32,
    /// Or absolute difference, both near zero.
    pub absolute: f32,
}

impl Default for Tolerance {
    fn default() -> Self {
        Tolerance { ulps: 16, relative: 1e-5, absolute: 1e-6 }
    }
}

/// Whether `a` and `b` are the same dword: bit for bit, or as floats within
/// `tol` (both normal floats, or one of them zero; any two NaNs, also as
/// 16-bit halves: no instruction sets which NaN it makes on both), but not
/// where they differ only in the signs of zeros ([`zero_signs`]). Small
/// integers are denormals as floats and compare exactly; integers from 2^23
/// up within `tol.ulps` of each other pass as floats.
pub fn same(a: u32, b: u32, tol: Tolerance) -> bool {
    if a == b {
        return true;
    }
    if zero_signs(a, b) {
        return false;
    }
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    if x.is_nan() && y.is_nan() {
        return true;
    }
    let half_nan = |h: u32| h & 0x7c00 == 0x7c00 && h & 0x3ff != 0;
    if (0..2).all(|k| {
        let (p, q) = (a >> (16 * k) & 0xffff, b >> (16 * k) & 0xffff);
        p == q || half_nan(p) && half_nan(q)
    }) {
        return true;
    }
    let floaty = |f: f32| f == 0.0 || f.is_normal();
    if !floaty(x) || !floaty(y) {
        return false;
    }
    if x == y {
        return true;
    }
    if x.signum() == y.signum() && x != 0.0 && y != 0.0 && (a as i32).abs_diff(b as i32) <= tol.ulps {
        return true;
    }
    let d = (x - y).abs();
    d <= tol.absolute.max(tol.relative * x.abs().max(y.abs()))
}

/// Whether the values `host` (sorted) are those of `console` (sorted, each with its place) in
/// some order: the same where they can be, the others each matched to one `near` it.
fn matched(host: &[u32], console: &[(u32, usize)], near: impl Fn(u32, (u32, usize)) -> bool) -> bool {
    let (mut h, mut rest) = (host.iter().peekable(), Vec::new());
    let mut left = Vec::new();
    for &y in console {
        while h.next_if(|&&x| x < y.0).map(|&x| rest.push(x)).is_some() {}
        if h.next_if(|&&x| x == y.0).is_none() {
            left.push(y);
        }
    }
    rest.extend(h);
    // the others: a matching of `rest` into `left` (augmenting paths; there are few)
    let mut taken: Vec<Option<usize>> = vec![None; left.len()];
    fn place(x: usize, rest: &[u32], left: &[(u32, usize)], near: &dyn Fn(u32, (u32, usize)) -> bool, taken: &mut [Option<usize>], seen: &mut [bool]) -> bool {
        (0..left.len()).any(|j| {
            if seen[j] || !near(rest[x], left[j]) {
                return false;
            }
            seen[j] = true;
            if taken[j].is_none_or(|o| place(o, rest, left, near, taken, seen)) {
                taken[j] = Some(x);
                return true;
            }
            false
        })
    }
    rest.len() == left.len() && left.len() <= 256 && (0..rest.len()).all(|x| place(x, &rest, &left, &near, &mut taken, &mut vec![false; left.len()]))
}

/// Whether `a` and `b` differ, and only in the signs of zeros: of a 32-bit
/// float, or of either 16-bit half (zero in both).
pub fn zero_signs(a: u32, b: u32) -> bool {
    a != b
        && (0..2).all(|k| {
            let (p, q) = (a >> (16 * k) & 0xffff, b >> (16 * k) & 0xffff);
            p == q || p ^ q == 0x8000 && p & 0x7fff == 0
        })
}

/// A dword the two ways disagree on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mismatch {
    pub buffer: usize,
    pub dword: usize,
    pub console: u32,
    pub host: u32,
}

/// Every dword of `console` and `host` (each buffer's bytes) that differ,
/// but those in `noisy` (buffer, dword: where host runs disagree among
/// themselves).
pub fn compare(console: &[Arc<Vec<u8>>], host: &[Arc<Vec<u8>>], noisy: &[(usize, usize)], tol: Tolerance) -> Vec<Mismatch> {
    compare_by(console, host, noisy, |_, a, b| same(a, b, tol))
}

/// Whether `a` and `b` are the same bit for bit, or both NaNs.
pub fn identical(a: u32, b: u32) -> bool {
    a == b || f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan()
}

/// [`compare`] by `same((buffer, dword), console's, host's)`.
fn compare_by(console: &[Arc<Vec<u8>>], host: &[Arc<Vec<u8>>], noisy: &[(usize, usize)], same: impl Fn((usize, usize), u32, u32) -> bool) -> Vec<Mismatch> {
    let mut out = Vec::new();
    for (buffer, (c, h)) in console.iter().zip(host).enumerate() {
        let words = |b: &[u8], i: usize| b.get(i * 4..i * 4 + 4).map_or(0, |w| u32::from_le_bytes(w.try_into().expect("4")));
        for dword in 0..c.len().max(h.len()).div_ceil(4) {
            let (a, b) = (words(c, dword), words(h, dword));
            if !same((buffer, dword), a, b) && !noisy.contains(&(buffer, dword)) {
                out.push(Mismatch { buffer, dword, console: a, host: b });
            }
        }
    }
    out
}

/// The dwords where runs (each a run's buffers, owned or shared) disagree bit for bit with the `first`.
pub fn disagreements<B: std::borrow::Borrow<Vec<u8>> + PartialEq>(first: &[B], rest: &[Vec<B>]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (buffer, bytes) in first.iter().enumerate() {
        if rest.iter().all(|r| r.get(buffer) == Some(bytes)) {
            continue;
        }
        for dword in 0..bytes.borrow().len() / 4 {
            let at = dword * 4..dword * 4 + 4;
            if rest.iter().any(|r| r.get(buffer).and_then(|b| b.borrow().get(at.clone())) != bytes.borrow().get(at.clone())) {
                out.push((buffer, dword));
            }
        }
    }
    out
}

/// Where the host's view heap holds what a world binds ([`heap_layout`]).
/// Every slot holds a view or a null descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeapLayout {
    /// Each view's slot, by its index in [`World::views`]: a view picked
    /// from the heap at its index there (the host heap keeps the title's
    /// order), the others past those.
    pub view_slots: Vec<u32>,
    /// The null slot that ends the title's slots (what an index the program
    /// computes into the heap is clamped to under view limits); a table
    /// entry with no view names it. The slot past it is the heap view's
    /// ([`shaders::emit::heap_view_slot`]), null here.
    pub null: u32,
    /// The slot of the raw view of the lists (`t<SLOT_TABLES>`).
    pub lists: u32,
    /// The slot of the first root view's one-view table; the others follow.
    pub roots: u32,
    /// Slots in all; the last one is null.
    pub size: u32,
    /// Each table's list of slots, one after another ([`Self::starts`]),
    /// after a few words of the null slot and before one.
    pub words: Vec<u32>,
    /// Where each table's list begins in [`Self::words`], by its index in
    /// [`World::tables`].
    pub starts: Vec<u32>,
}

/// [`HeapLayout`] of world `w` with `root_tables` one-view tables, under the
/// view limits translations are made with now ([`shaders::emit::view_heap_limit`],
/// [`shaders::emit::view_title_limit`]: the heap ends at the first, the title's
/// slots at the second), or as small as it can be without them.
pub fn heap_layout(w: &World, root_tables: u32) -> Result<HeapLayout, String> {
    let title = (w.heap.len() + w.views.len()) as u32;
    let mut view_slots: Vec<u32> = (0..w.views.len() as u32).map(|v| w.heap.len() as u32 + v).collect();
    for (i, v) in w.heap.iter().enumerate() {
        if let Some(v) = v {
            view_slots[*v] = i as u32;
        }
    }
    let null = match shaders::emit::view_title_limit() {
        0 => title,
        limit if title <= limit => limit,
        limit => return Err(format!("{title} views past the host's {limit} title slots")),
    };
    let (lists, roots) = (null + 2, null + 3);
    let size = match shaders::emit::view_heap_limit() {
        0 => roots + root_tables + 1,
        limit if roots + root_tables <= limit => limit + 1,
        limit => return Err(format!("{} slots past the host's view heap of {}", roots + root_tables, limit + 1)),
    };
    // The lists after a few words of the null slot, more or fewer by the world: a program that
    // reads a table's dword its interface leaves 0 finds no table's list there.
    let mut words = vec![null; 1 + (w.seed % 7) as usize];
    let mut starts = Vec::new();
    for t in &w.tables {
        starts.push(words.len() as u32);
        words.extend(t.entries.iter().map(|e| e.map_or(null, |v| view_slots[v])));
    }
    words.push(null);
    Ok(HeapLayout { view_slots, null, lists, roots, size, words, starts })
}

/// What a differential run found for one program, over the seeds whose
/// world the reference ran (a seed it refuses or faults in is dropped,
/// `dropped` of them, and never goes to the host).
#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    /// Every buffer the same, and both ways wrote something: `written`
    /// dwords the host changed (`console` the reference), `approximate`
    /// within the float tolerance only, `noisy` where host runs disagreed
    /// and `raced` where the order of the groups or lanes, LDS read before
    /// written, a 16-bit result's high half or a turned-off lane in a quad's
    /// derivatives decides ([`run_console`]), neither of those compared.
    Equal { seeds: usize, dropped: usize, approximate: usize, noisy: usize, raced: usize, written: usize, console: usize },
    /// Every buffer the same but for the signs of zeros ([`zero_signs`]), in
    /// `total` dwords: the first seed with any, its first few, and the
    /// world's buffer labels.
    ZeroSigns { seed: u64, mismatches: Vec<Mismatch>, total: usize, labels: Vec<String> },
    /// Every buffer the same where compared, but host runs disagree on
    /// `total` dwords the reference's result is said for (not `raced`):
    /// the first seed with any, its first few (the first host run's), and
    /// the world's buffer labels.
    HostNondeterministic { seed: u64, mismatches: Vec<Mismatch>, total: usize, labels: Vec<String> },
    /// Every buffer the same, but neither way wrote anything: no verdict on
    /// the translation (the worlds did not reach its stores).
    NoCoverage { seeds: usize, dropped: usize },
    /// The first seed that differs: its mismatches (the first few), how many
    /// in all, and the world's buffer labels.
    /// And every world that differs, the most dwords first: its seed and how many.
    Differs { seed: u64, mismatches: Vec<Mismatch>, total: usize, labels: Vec<String>, worlds: Vec<(u64, usize)> },
    /// Not the console's results in `dwords` dwords, which are the
    /// reference's with its fused multiply-adds taken unfused
    /// ([`Console::unfused`]) by the same comparison, as every other dword
    /// is the console's. The translation leaves the fusing to the host
    /// (`FMad`), which did not fuse what those hang on.
    Unfused { seeds: usize, dropped: usize, dwords: usize, written: usize },
    /// Not the console's results in `dwords` dwords, which are the
    /// reference's with the translation's plain products so
    /// ([`Console::plain`]), as every other dword is the console's or
    /// [`Verdict::Unfused`]'s: 0 times an infinity or a NaN from data, a NaN
    /// where the translation tests neither factor for zero.
    LegacyProducts { seeds: usize, dropped: usize, dwords: usize, written: usize },
    /// Not the console's results in `dwords` dwords, which are the
    /// reference's with the narrowings to f16 taken toward zero
    /// ([`Console::narrowed`]), as every other dword is the console's or
    /// another of these: the translation narrows with the host's conversion,
    /// which truncates where the console rounds to nearest even.
    Narrowed { seeds: usize, dropped: usize, dwords: usize, written: usize },
    /// Not the console's results in `dwords` dwords, which are the reference's with each NaN
    /// of two NaN sources the last one's ([`Console::picked`]), as every other dword is the
    /// console's or another of these: the console's is the first's, a host's its compiler's
    /// order of the operands (the RX 7900 XTX's `v_sub_f32` of smh_sim CS_InitSimBuffer).
    /// Named before those but [`Verdict::Regrouped`], as the other liberty of a host's
    /// compiler.
    NanPick { seeds: usize, dropped: usize, dwords: usize, written: usize },
    /// Not the console's results in `dwords` dwords, which hang on products a
    /// host's compiler may regroup ([`Console::regrouped`]) and are within
    /// [`REGROUPED`] of the console's, as every other dword is the console's
    /// or another of these: named before those, as the only one a tolerance
    /// allows.
    Regrouped { seeds: usize, dropped: usize, dwords: usize, written: usize },
    /// Neither the console's results nor its results with the multiply-adds unfused in
    /// `dwords` dwords where those two differ beyond the tolerance, as every other dword is
    /// the console's or another of these: which of them the host's compiler fuses decides
    /// such a dword (`FMad`), so it is not compared. Named before the others, as the one
    /// that judges least.
    FusionSensitive { seeds: usize, dropped: usize, dwords: usize, written: usize },
    /// No world differs but `cut` (of `seeds` and `dropped` besides), in which the console
    /// passes a loop as often as the translation lets a lane or more
    /// ([`interp::Error::Cut`]), the first one's seed and loop: the host leaves it there.
    LoopCut { seeds: usize, dropped: usize, cut: usize, seed: u64, what: String },
    /// Every buffer the same, but `dwords` dwords the console's in another
    /// order: those the order the groups and waves run in decides through
    /// what atomics hand out ([`Console::appended`]: an append's slots),
    /// each buffer's the same multiset as the reference's.
    AppendOrder { seeds: usize, dropped: usize, dwords: usize, written: usize },
    /// What a world cannot express.
    Skipped(String),
    /// The reference refused every seed (what it does not model); the host
    /// ran none.
    Unsupported { what: String },
    /// The reference faulted or ran out of steps in every seed (the first
    /// seed's reason), or the program could not be judged; the host ran
    /// none.
    Failed(String),
    /// A host run failed: the pipeline, the device, the dispatch.
    HostFailed(String),
}

impl Verdict {
    /// The verdict's kind and what it found, in a line: `equal` (bit for
    /// bit), `equal-within-approximations` (but dwords that hang on how the
    /// console's approximate instructions round, within the tolerance),
    /// `equal-but-zero-signs`, `no-coverage`, `unfused`, `legacy-products`,
    /// `narrowed`, `nan-pick`, `regrouped`, `fusion-sensitive`, `equal-but-append-order`, `differs`, `loop-cut`, `host-nondeterministic`,
    /// `skipped`, `unsupported`, `failed` or `host-failed`.
    pub fn said(&self) -> (&'static str, String) {
        match self {
            Self::Equal { seeds, dropped, approximate, noisy, raced, written, console } => (
                if *approximate == 0 { "equal" } else { "equal-within-approximations" },
                format!(
                    "{seeds} seeds, {dropped} dropped; the console wrote {console} dwords, the host {written}; {approximate} \
                     within the float tolerance only, {noisy} differently between host runs, {raced} decided by the order of \
                     the groups or lanes, by LDS read before written, by a 16-bit result's high half or by a lane \
                     turned off in a quad's derivatives"
                ),
            ),
            Self::ZeroSigns { seed, mismatches, total, labels } => (
                "equal-but-zero-signs",
                format!("{total} dwords differ only in the signs of zeros, first in seed {seed}: {}", mismatch_text(mismatches, labels)),
            ),
            Self::HostNondeterministic { seed, mismatches, total, labels } => (
                "host-nondeterministic",
                format!(
                    "{total} dwords differ between host runs where the console's are said, first in seed {seed} (the first run's): {}",
                    mismatch_text(mismatches, labels)
                ),
            ),
            Self::NoCoverage { seeds, dropped } => {
                ("no-coverage", format!("{seeds} seeds, {dropped} dropped: neither way wrote a dword"))
            }
            Self::Differs { seed, mismatches, total, labels, worlds } => {
                let most: Vec<String> = worlds.iter().take(5).map(|(seed, n)| format!("{seed} ({n})")).collect();
                let text = mismatch_text(mismatches, labels);
                ("differs", format!("seed {seed}, {total} dwords: {text}; {} worlds differ, the most dwords in {}", worlds.len(), most.join(", ")))
            }
            Self::Unfused { seeds, dropped, dwords, written } => (
                "unfused",
                format!(
                    "{seeds} seeds, {dropped} dropped; of the {written} dwords the host wrote {dwords} are not the console's \
                     but its results with the fused multiply-adds unfused, the others the console's"
                ),
            ),
            Self::LegacyProducts { seeds, dropped, dwords, written } => (
                "legacy-products",
                format!(
                    "{seeds} seeds, {dropped} dropped; of the {written} dwords the host wrote {dwords} are not the console's \
                     but its results with the legacy products plain (0 times an infinity or a NaN a NaN), the others the console's"
                ),
            ),
            Self::Narrowed { seeds, dropped, dwords, written } => (
                "narrowed",
                format!(
                    "{seeds} seeds, {dropped} dropped; of the {written} dwords the host wrote {dwords} are not the console's \
                     but its results with the narrowings to f16 toward zero, the others the console's"
                ),
            ),
            Self::NanPick { seeds, dropped, dwords, written } => (
                "nan-pick",
                format!(
                    "{seeds} seeds, {dropped} dropped; of the {written} dwords the host wrote {dwords} are not the console's \
                     but its results with the last NaN of two NaN operands taken, the others the console's"
                ),
            ),
            Self::FusionSensitive { seeds, dropped, dwords, written } => (
                "fusion-sensitive",
                format!(
                    "{seeds} seeds, {dropped} dropped; of the {written} dwords the host wrote {dwords} are neither the console's \
                     nor its results with the multiply-adds unfused, where those two differ: which the host fuses decides \
                     them; the others the console's"
                ),
            ),
            Self::Regrouped { seeds, dropped, dwords, written } => (
                "regrouped",
                format!(
                    "{seeds} seeds, {dropped} dropped; of the {written} dwords the host wrote {dwords} are not the console's \
                     but within a few units of them where a host's compiler may regroup products, the others the console's"
                ),
            ),
            Self::AppendOrder { seeds, dropped, dwords, written } => (
                "equal-but-append-order",
                format!(
                    "{seeds} seeds, {dropped} dropped; of the {written} dwords the host wrote {dwords} are the console's in \
                     another order, the slots atomics handed out (each buffer's the same multiset), the others the console's"
                ),
            ),
            Self::LoopCut { seeds, dropped, cut, seed, what } => {
                ("loop-cut", format!("{cut} worlds the translation cuts short ({seeds} others alike, {dropped} dropped), first seed {seed}: {what}"))
            }
            Self::Skipped(why) => ("skipped", why.clone()),
            Self::Unsupported { what } => ("unsupported", what.clone()),
            Self::Failed(why) => ("failed", why.clone()),
            Self::HostFailed(why) => ("host-failed", why.clone()),
        }
    }
}

/// How close a dword that hangs on products a host's compiler may regroup
/// ([`Console::regrouped`]) must be to the reference's: a regrouped product
/// is a unit off, a chain of them a few.
pub const REGROUPED: Tolerance = Tolerance { ulps: 4, relative: 0.0, absolute: 0.0 };

/// A differing seed's first mismatches.
fn mismatch_text(mismatches: &[Mismatch], labels: &[String]) -> String {
    mismatches
        .iter()
        .map(|m| {
            let label = labels.get(m.buffer).map_or("?", String::as_str);
            format!(
                "{label} dword {}: console {:#010x} ({}) host {:#010x} ({})",
                m.dword,
                m.console,
                f32::from_bits(m.console),
                m.host,
                f32::from_bits(m.host)
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Kept of a differing seed's mismatches.
const FIRST_MISMATCHES: usize = 8;

/// Each seed's world and what the reference made of it.
pub type Referenced = Vec<(World, Result<Console, String>)>;

/// The worlds of `seeds` (`make`), each run on the reference ([`parallel`]: the
/// reference is the slow part, a world can take it minutes).
pub fn reference_runs(seeds: &[u64], make: impl Fn(u64) -> World + Sync, reference: impl Fn(&World) -> Result<Console, String> + Sync) -> Referenced {
    parallel(seeds.len(), |k| {
        let w = make(seeds[k]);
        let r = reference(&w);
        (w, r)
    })
}

/// `f` of each of `0..n`, in order, on 8 threads (a reference run holds its world's
/// memory and what it writes until it ends): the process's, started once, as mimalloc
/// keeps what a thread freed until it is gone, and threads of every call grew the process
/// past 4 GB in a hundred programs. On those threads, `f` itself (a call within).
pub fn parallel<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    type Job = (&'static (dyn Fn() + Sync), mpsc::Sender<std::thread::Result<()>>);
    static WORKERS: OnceLock<Vec<mpsc::Sender<Job>>> = OnceLock::new();
    thread_local!(static WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
    let (next, out) = (std::sync::atomic::AtomicUsize::new(0), Mutex::new(Vec::with_capacity(n)));
    let work = || loop {
        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if k >= n {
            break;
        }
        let r = f(k);
        out.lock().unwrap_or_else(PoisonError::into_inner).push((k, r));
    };
    if WORKER.get() {
        work();
    } else {
        let workers = WORKERS.get_or_init(|| {
            let worker = |jobs: mpsc::Receiver<Job>| {
                WORKER.set(true);
                for (job, done) in jobs {
                    STEPS.set(interp::STEP_BUDGET);
                    let _ = done.send(std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)));
                }
            };
            let start = |_| {
                let (tx, rx) = mpsc::channel();
                std::thread::spawn(move || worker(rx));
                tx
            };
            (0..8).map(start).collect()
        });
        let (done, finished) = mpsc::channel();
        // SAFETY: `work` outlives the workers' use of it: each says when it is done, and this
        // waits for all of them.
        let job: &'static (dyn Fn() + Sync) = unsafe { std::mem::transmute::<&(dyn Fn() + Sync), _>(&work) };
        workers[..n.min(8)].iter().for_each(|w| w.send((job, done.clone())).expect("a worker"));
        let ends: Vec<_> = finished.iter().take(n.min(8)).collect();
        ends.into_iter().for_each(|e| e.unwrap_or_else(|e| std::panic::resume_unwind(e)));
    }
    let mut out = out.into_inner().unwrap_or_else(PoisonError::into_inner);
    out.sort_by_key(|r| r.0);
    out.into_iter().map(|r| r.1).collect()
}

/// Whether the reference finished any of `runs`: only those go to the host.
pub fn any_clean(runs: &Referenced) -> bool {
    runs.iter().any(|r| r.1.is_ok())
}

/// The verdict of comparing, for `seeds`, the reference's buffers
/// (`reference(world)`) with the host's (`host(world)`, one result per host
/// device, which must agree where the reference is compared). The host
/// runs only the worlds the reference finished.
pub fn judge(
    seeds: &[u64],
    make: impl Fn(u64) -> World + Sync,
    reference: impl Fn(&World) -> Result<Console, String> + Sync,
    host: impl Fn(&World) -> Result<Vec<Vec<Vec<u8>>>, String>,
    tol: Tolerance,
) -> Verdict {
    judge_runs(&reference_runs(seeds, make, reference), host, |_| Default::default(), tol)
}

/// [`judge`] of worlds the reference has run. Where dwords would differ,
/// `widen(world)` names more that hang on approximations, with its nudged
/// runs, and those that hang on regroupable products (a reference that looks
/// harder, at a cost only programs that differ bear: [`Prepared::widened`]).
pub fn judge_runs(
    runs: &Referenced,
    host: impl Fn(&World) -> Result<Vec<Vec<Vec<u8>>>, String>,
    widen: impl Fn(&World) -> (Vec<(usize, usize)>, Vec<Vec<Arc<Vec<u8>>>>, Vec<(usize, usize)>),
    tol: Tolerance,
) -> Verdict {
    let exact = Tolerance { ulps: 0, relative: 0.0, absolute: 0.0 };
    let cut: Vec<_> = runs.iter().filter_map(|(w, r)| Some((w.seed, r.as_ref().err().filter(|e| e.starts_with(CUT))?))).collect();
    let loop_cut = |seeds: usize| {
        let &(seed, what) = cut.first()?;
        Some(Verdict::LoopCut { seeds, dropped: runs.len() - seeds - cut.len(), cut: cut.len(), seed, what: what["console ".len()..].to_owned() })
    };
    if !any_clean(runs) {
        if let Some(v) = loop_cut(0) {
            return v;
        }
        let first = |unsupported: bool| {
            runs.iter().find_map(|(w, r)| match r {
                Err(e) if e.starts_with("interpreter unsupported") == unsupported => Some((w.seed, e.clone())),
                _ => None,
            })
        };
        return match (first(true), first(false)) {
            (Some((_, what)), _) => Verdict::Unsupported { what },
            (None, Some((seed, e))) => Verdict::Failed(format!("seed {seed}: {e} (every seed)")),
            (None, None) => Verdict::Failed("no seed".to_owned()),
        };
    }
    let (mut approximate, mut noisy, mut raced, mut written, mut console_written, mut clean) = (0, 0, 0, 0, 0, 0);
    let (mut unfused, mut plain, mut narrowed, mut regrouped, mut fusing, mut picked) = (0, 0, 0, 0, 0, 0);
    let (mut signs, mut first_signs, mut unsteady, mut first_unsteady, mut appends) = (0, None, 0, None, 0);
    let (mut differs, mut worlds) = (None, Vec::new());
    for (w, c) in runs.iter().filter_map(|(w, r)| r.as_ref().ok().map(|c| (w, c))) {
        let runs = match host(w) {
            Ok(runs) if !runs.is_empty() => runs.into_iter().map(|r| r.into_iter().map(Arc::new).collect::<Vec<_>>()).collect::<Vec<_>>(),
            Ok(_) => return Verdict::HostFailed("no host device".to_owned()),
            Err(e) => return Verdict::HostFailed(format!("seed {}: {e}", w.seed)),
        };
        let mut quiet = disagreements(&runs[0], &runs[1..]);
        noisy += quiet.len();
        let word = |b: &[Arc<Vec<u8>>], k: usize, i: usize| b[k].get(i * 4..i * 4 + 4).map_or(0, |x| u32::from_le_bytes(x.try_into().expect("4")));
        if let Some(Some(pixel)) = PROBING.get() {
            // The probed pixel's channels, the reference's and the host's.
            let at = |b: &[Arc<Vec<u8>>]| (0..b.len()).flat_map(|k| (0..b[k].len() / 4).map(move |i| (k, i))).filter(|d| c.raced.binary_search(d).is_err()).take(4).map(|(k, i)| format!("{:#010x}", word(b, k, i))).collect::<Vec<_>>().join(" ");
            eprintln!("seed {} pixel {pixel}: console {} host {}", w.seed, at(&c.buffers), at(&runs[0]));
        }
        // The dwords the order of appends decides: each buffer's the same
        // multiset in every host run as the reference's (value by value, or another
        // run's: nudged, narrowed, unfused, plain or picked; within the tolerance
        // where the reference approximates one of them: GpuParticleUpdate
        // CS_DrawBatch's records of samples and halves), else compared one by one.
        let multiset = |b: &[Arc<Vec<u8>>], k: usize| {
            let mut v: Vec<u32> = c.appended.iter().filter(|d| d.0 == k).map(|&(_, i)| word(b, k, i)).collect();
            v.sort_unstable();
            v
        };
        let loose = |k: usize| c.approximate.as_ref().is_none_or(|a| c.appended.iter().any(|d| d.0 == k && a.binary_search(d).is_ok()));
        let alike = |r: &[Arc<Vec<u8>>], k: usize| {
            let mut console: Vec<(u32, usize)> = c.appended.iter().filter(|d| d.0 == k).map(|&(_, i)| (word(&c.buffers, k, i), i)).collect();
            console.sort_unstable();
            let others = c.nudged.iter().chain(&c.narrowed).chain(&c.unfused).chain(&c.plain).chain(&c.picked);
            let near = |x: u32, (y, i): (u32, usize)| std::iter::once(y).chain(others.clone().map(|n| word(n, k, i))).any(|v| v == x || loose(k) && same(v, x, tol));
            matched(&multiset(r, k), &console, near)
        };
        let reordered = runs.iter().all(|r| (0..c.buffers.len()).all(|k| alike(r, k)));
        let reordered: &[(usize, usize)] = if reordered { &c.appended } else { &[] };
        appends += reordered.iter().filter(|&&(k, i)| word(&runs[0], k, i) != word(&c.buffers, k, i)).count();
        let said: Vec<Mismatch> = quiet
            .iter()
            .filter(|d| c.raced.binary_search(d).is_err() && reordered.binary_search(d).is_err())
            .map(|&(buffer, dword)| Mismatch { buffer, dword, console: word(&c.buffers, buffer, dword), host: word(&runs[0], buffer, dword) })
            .collect();
        unsteady += said.len();
        if first_unsteady.is_none() && !said.is_empty() {
            first_unsteady = Some((w.seed, said.into_iter().take(FIRST_MISMATCHES).collect(), w.buffers.iter().map(|b| b.label.clone()).collect()));
        }
        raced += c.raced.iter().filter(|d| !quiet.contains(d)).count();
        quiet.extend(c.raced.iter().chain(reordered).copied());
        let initial: Vec<_> = w.buffers.iter().map(|b| Arc::clone(&b.bytes)).collect();
        written += compare(&initial, &runs[0], &[], exact).len();
        console_written += compare(&initial, &c.buffers, &[], exact).len();
        clean += 1;
        // Within the tolerance where the reference lets a dword be (of its
        // own, or of a nudged run's), else bit for bit; and where that leaves
        // any, again with those `widen` names and its nudged runs'.
        let (mut wide, mut widened): ((Vec<_>, Vec<Vec<Arc<Vec<u8>>>>, Vec<_>), bool) = Default::default();
        let (found, others) = loop {
            let loose = |at: &(usize, usize)| c.approximate.as_ref().is_none_or(|a| a.binary_search(at).is_ok()) || wide.0.binary_search(at).is_ok();
            let nudged = |(k, i): (usize, usize), b: u32| c.nudged.iter().chain(&wide.1).any(|n| same(word(n, k, i), b, tol));
            // Or a float between the reference's and its nudged runs' (a sine a host gives between
            // the reference's and 2^-22 off: [`interp::Memory::nudge`]).
            let between = |(k, i): (usize, usize), a: u32, b: u32| {
                let all = || std::iter::once(a).chain(c.nudged.iter().chain(&wide.1).map(|n| word(n, k, i))).map(f32::from_bits);
                let (lo, hi) = all().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), x| (lo.min(x), hi.max(x)));
                all().chain([f32::from_bits(b)]).all(f32::is_normal) && (lo..=hi).contains(&f32::from_bits(b))
            };
            let judged = |console: &[Arc<Vec<u8>>]| compare_by(console, &runs[0], &quiet, |at, a, b| if loose(&at) { same(a, b, tol) || nudged(at, b) || between(at, a, b) } else { identical(a, b) });
            let mut found = judged(&c.buffers);
            // But a dword that is the reference's with the multiply-adds
            // unfused: a host fuses what it will (a card's vertex shader
            // what does not go to the position), so each dword is either's.
            // Likewise a dword that is the reference's with the legacy
            // products plain, or with the narrowings toward zero (or those of
            // f16 values a step further: a host may narrow a multiply-add's
            // unrounded result, as 58b1400a40af4738's card).
            // A dword the narrowings move takes any NaN in a half where that run has one.
            // And a dword that is the reference's with the last NaN of two taken.
            let mut others = [0; 6];
            let sides = c.unfused.iter().map(|u| (0, u)).chain(c.plain.iter().map(|u| (1, u))).chain(c.narrowed.iter().map(|u| (2, u))).chain(c.picked.iter().map(|u| (5, u)));
            for (k, u) in sides {
                if !found.is_empty() {
                    let moved = |m: &Mismatch| k == 2 && m.console != word(&c.buffers, m.buffer, m.dword) && same(m.console, m.host, exact);
                    let neither: std::collections::HashSet<_> = judged(u).iter().filter(|m| !moved(m)).map(|m| (m.buffer, m.dword)).collect();
                    let before = found.len();
                    found.retain(|m| neither.contains(&(m.buffer, m.dword)));
                    others[k] += before - found.len();
                }
            }
            // And a dword that hangs on products a host's compiler may regroup:
            // within a few units of the reference's.
            let before = found.len();
            let regroups = |at| c.regrouped.binary_search(&at).is_ok() || wide.2.binary_search(&at).is_ok();
            found.retain(|m| !regroups((m.buffer, m.dword)) || !same(m.console, m.host, REGROUPED));
            others[3] = before - found.len();
            // And a dword the unfused run puts elsewhere beyond the tolerance: one that hangs
            // on which multiply-adds the host fuses, not compared (but for a zero's sign).
            let before = found.len();
            if let Some(u) = &c.unfused {
                found.retain(|m| zero_signs(m.console, m.host) || same(m.console, word(u, m.buffer, m.dword), tol));
            }
            others[4] = before - found.len();
            if !widened && found.iter().any(|m| !zero_signs(m.console, m.host)) {
                (wide, widened) = (widen(w), true);
                continue;
            }
            break (found, others);
        };
        let other = others.iter().sum::<usize>();
        unfused += others[0];
        plain += others[1];
        narrowed += others[2];
        regrouped += others[3];
        fusing += others[4];
        picked += others[5];
        let (signed, mismatches): (Vec<_>, Vec<_>) = found.into_iter().partition(|m| zero_signs(m.console, m.host));
        if !mismatches.is_empty() {
            worlds.push((w.seed, mismatches.len()));
            if differs.is_none() {
                let mut labels: Vec<String> = w.buffers.iter().map(|b| b.label.clone()).collect();
                if let Some(at) = c.met {
                    labels[mismatches[0].buffer] += &format!(" (a legacy product the translation takes plain met a zero and an infinity or a NaN at {at:#x})");
                }
                differs = Some((w.seed, mismatches.into_iter().take(FIRST_MISMATCHES).collect(), labels));
            }
            continue;
        }
        // Of the dwords that are not the console's bit for bit ([`same`]
        // with no tolerance still takes two 16-bit NaNs for one).
        approximate += compare_by(&c.buffers, &runs[0], &quiet, |_, a, b| identical(a, b)).len() - signed.len() - other;
        signs += signed.len();
        if first_signs.is_none() && !signed.is_empty() {
            first_signs = Some((w.seed, signed.into_iter().take(FIRST_MISMATCHES).collect(), w.buffers.iter().map(|b| b.label.clone()).collect()));
        }
    }
    let dropped = runs.len() - clean;
    if let Some((seed, mismatches, labels)) = differs {
        let total = worlds[0].1;
        worlds.sort_by_key(|w| std::cmp::Reverse(w.1));
        return Verdict::Differs { seed, mismatches, total, labels, worlds };
    }
    if let Some(v) = loop_cut(clean) {
        return v;
    }
    if written == 0 && console_written == 0 {
        Verdict::NoCoverage { seeds: clean, dropped }
    } else if let Some((seed, mismatches, labels)) = first_unsteady {
        Verdict::HostNondeterministic { seed, mismatches, total: unsteady, labels }
    } else if let Some((seed, mismatches, labels)) = first_signs {
        Verdict::ZeroSigns { seed, mismatches, total: signs, labels }
    } else if fusing != 0 {
        Verdict::FusionSensitive { seeds: clean, dropped, dwords: fusing, written }
    } else if regrouped != 0 {
        Verdict::Regrouped { seeds: clean, dropped, dwords: regrouped, written }
    } else if picked != 0 {
        Verdict::NanPick { seeds: clean, dropped, dwords: picked, written }
    } else if unfused != 0 {
        Verdict::Unfused { seeds: clean, dropped, dwords: unfused, written }
    } else if plain != 0 {
        Verdict::LegacyProducts { seeds: clean, dropped, dwords: plain, written }
    } else if narrowed != 0 {
        Verdict::Narrowed { seeds: clean, dropped, dwords: narrowed, written }
    } else if appends != 0 {
        Verdict::AppendOrder { seeds: clean, dropped, dwords: appends, written }
    } else {
        Verdict::Equal { seeds: clean, dropped, approximate, noisy, raced, written, console: console_written }
    }
}

/// A console program translated and its world shaped, its draw included:
/// what a run on a host takes, without the reference.
pub struct Shaped {
    pub native: NativeProgram,
    pub shader: HostShader,
    pub shape: Shape,
}

/// The program of the console container `container` and its translation.
pub fn translated(container: &[u8]) -> Result<(NativeProgram, HostShader), String> {
    let native = shaders::Container::parse(container).and_then(|c| shaders::emit::translated_program(&c)).map_err(|e| format!("no program: {e}"))?;
    let shader = shaders::emit::translate(container).map_err(|e| format!("does not translate: {e}"))?;
    Ok((native, shader))
}

/// [`Shaped`] of the console container `container`, or why there is none
/// (a translation that traces host structures: a world here holds none).
pub fn shaped(container: &[u8]) -> Result<Shaped, String> {
    let (native, shader) = translated(container)?;
    if shader.root_srvs.iter().any(|&s| shaders::emit::sites::is_rtas_slot(s)) {
        return Err("a host ray-tracing structure".to_owned());
    }
    let mut shape = shape(&native, &shader)?;
    match native.stage {
        HwStage::Vs => shape.draw = Some(vertex_draw(container, &native, &shader)?),
        HwStage::Ps => shape.draw = Some(pixel_draw(container, &native, &shader)?),
        HwStage::Ms => shape.draw = Some(mesh_draw(container, &native, &shader)?),
        _ => {}
    }
    Ok(Shaped { native, shader, shape })
}

/// A console compute, geometry or vertex program ready for the host: translated,
/// its world shaped, each seed's world run on the reference.
pub struct Prepared {
    pub native: NativeProgram,
    pub shader: HostShader,
    pub shape: Shape,
    pub runs: Referenced,
}

/// [`Prepared`] of the console container `container` for `seeds`, or the
/// verdict without the host: what a world cannot express, or what the
/// reference did with every seed when it finished none.
pub fn prepare(container: &[u8], seeds: &[u64]) -> Result<Prepared, Verdict> {
    let Shaped { native, shader, shape } = shaped(container).map_err(Verdict::Skipped)?;
    let runs = reference_runs(seeds, |seed| world(&native, &shape, seed), |w| reference(&native, &shape, w, false));
    if !any_clean(&runs) {
        return Err(judge_runs(&runs, |_| Err("not run".to_owned()), |_| Default::default(), shape.tolerance()));
    }
    Ok(Prepared { native, shader, shape, runs })
}

/// What the reference makes of world `w` of `native`, by the kind of
/// program `shape` says; with `wide` as [`console_nudged`]'s.
pub fn reference(native: &NativeProgram, shape: &Shape, w: &World, wide: bool) -> Result<Console, String> {
    match &shape.draw {
        Some(d) if d.vertex.is_some() => vertex_nudged(native, d, w, wide),
        Some(d) if d.pixel.is_some() => pixel_nudged(native, d, w, wide),
        Some(d) if d.mesh.is_some() => mesh_nudged(native, d, w, wide),
        Some(d) => run_geometry(native, d, w),
        None => console_nudged(native, w, wide),
    }
}

impl Prepared {
    /// The dwords of world `w` that hang on approximations by nudges of
    /// each site's own as well ([`nudged_dwords`]), those runs, and the
    /// dwords that hang on regroupable products ([`Console::regrouped`]): a
    /// [`judge_runs`] `widen`.
    pub fn widened(&self, w: &World) -> (Vec<(usize, usize)>, Vec<Vec<Arc<Vec<u8>>>>, Vec<(usize, usize)>) {
        reference(&self.native, &self.shape, w, true).ok().map(|c| (c.approximate.unwrap_or_default(), c.nudged, c.regrouped)).unwrap_or_default()
    }
}

#[cfg(windows)]
impl Prepared {
    /// The verdict of the translation on `hosts` (each must agree with the
    /// others where compared).
    pub fn verdict(&self, hosts: &[shaders::emit::host::Host]) -> Verdict {
        let pipelines: Vec<_> = hosts.iter().map(|h| host::pipeline(h, &self.shader, self.shape.draw.as_ref())).collect();
        let run = |w: &World| {
            hosts.iter().zip(&pipelines).map(|(h, p)| host::run_with(h, &self.shader, p.as_ref().map_err(Clone::clone)?, w)).collect()
        };
        judge_runs(&self.runs, run, |w| self.widened(w), self.shape.tolerance())
    }
}

/// [`judge`] of a console compute or geometry container: translated, its
/// world shaped, the interpreter against the translation on `hosts`.
#[cfg(windows)]
pub fn diff(container: &[u8], seeds: &[u64], hosts: &[shaders::emit::host::Host]) -> Verdict {
    match prepare(container, seeds) {
        Ok(p) => p.verdict(hosts),
        Err(v) => v,
    }
}

#[cfg(windows)]
pub mod host {
    //! The world bound for a translation on the host GPU, as `d3d12x` binds it.

    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::Interface;

    use shaders::emit::host::{Host, buffer, transition};
    use shaders::emit::{
        HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_CONSTANT_VIEWS, SLOT_SHIFTS, SLOT_STRIDES, SLOT_STRIDES_COUNT, SLOT_TABLES, USER_DATA_SPACE, USER_GROUP_BASE,
        USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_AT, USER_VIEW_BIAS, USER_VIEW_HOST_SLOT, USER_VIEW_SLOT, VIEW_INTEGER,
    };
    use super::*;

    fn dxgi(format: u8) -> DXGI_FORMAT {
        match format {
            22 => DXGI_FORMAT_R32_FLOAT,
            64 => DXGI_FORMAT_R32G32_FLOAT,
            13 => DXGI_FORMAT_R16_FLOAT,
            29 => DXGI_FORMAT_R16G16_FLOAT,
            71 => DXGI_FORMAT_R16G16B16A16_FLOAT,
            11 => DXGI_FORMAT_R16_UINT,
            27 => DXGI_FORMAT_R16G16_UINT,
            69 => DXGI_FORMAT_R16G16B16A16_UINT,
            _ => DXGI_FORMAT_R32G32B32A32_FLOAT,
        }
    }

    /// The host's dword for the table of strides (`SLOT_STRIDES`) of `view`.
    fn stride_word(view: &View) -> u32 {
        match view.kind {
            Kind::Image(_) | Kind::Sampler { .. } => 0,
            Kind::Raw | Kind::Constants => 1,
            Kind::Structured(s) => s,
            Kind::Typed(f) => format_bytes(f) | if matches!(f, 11 | 27 | 69) { VIEW_INTEGER } else { 0 },
        }
    }

    /// Root parameter of each root view the shader declares: (slot, kind 0
    /// CBV 1 SRV 2 UAV, parameter, one-view table) in `d3d12x`'s order. Root
    /// UAVs and the lists are one-view tables there too; the title's root
    /// SRVs and CBVs are here as well, so that a view bounds them (the
    /// module notes), and only the tables of strides and shifts stay root
    /// SRVs (indices into them are clamped to their length).
    fn layout(shader: &HostShader) -> Vec<(u8, u8, u32, bool)> {
        let mut out = Vec::new();
        let mut next = u32::from(shader.user_data_dwords() > 0);
        for (slots, kind) in [(&shader.root_cbvs, 0u8), (&shader.root_srvs, 1), (&shader.root_uavs, 2)] {
            for &slot in slots {
                let tabled = kind != 1 || (slot != SLOT_STRIDES && slot != SLOT_SHIFTS);
                out.push((slot, kind, next, tabled));
                next += 1;
            }
        }
        out
    }

    fn root_signature(host: &Host, shader: &HostShader) -> Result<ID3D12RootSignature, String> {
        let dwords = shader.user_data_dwords();
        let mut params = Vec::new();
        if dwords > 0 {
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: USER_DATA_SPACE, Num32BitValues: dwords },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
        }
        let views = layout(shader);
        let ranges: Vec<D3D12_DESCRIPTOR_RANGE1> = views
            .iter()
            .map(|&(slot, kind, _, _)| D3D12_DESCRIPTOR_RANGE1 {
                RangeType: [D3D12_DESCRIPTOR_RANGE_TYPE_CBV, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_DESCRIPTOR_RANGE_TYPE_UAV]
                    [usize::from(kind)],
                NumDescriptors: 1,
                BaseShaderRegister: u32::from(slot),
                RegisterSpace: ROOT_CBV_SPACE,
                Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                OffsetInDescriptorsFromTableStart: 0,
            })
            .collect();
        for (k, &(slot, kind, _, tabled)) in views.iter().enumerate() {
            params.push(if tabled {
                D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 { NumDescriptorRanges: 1, pDescriptorRanges: &ranges[k] },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                }
            } else {
                D3D12_ROOT_PARAMETER1 {
                    ParameterType: [D3D12_ROOT_PARAMETER_TYPE_CBV, D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV]
                        [usize::from(kind)],
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                }
            });
        }
        let samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = shader
            .static_samplers
            .iter()
            .enumerate()
            .map(|(n, s)| D3D12_STATIC_SAMPLER_DESC {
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
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            })
            .collect();
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: params.len() as u32,
                    pParameters: params.as_ptr(),
                    NumStaticSamplers: samplers.len() as u32,
                    pStaticSamplers: samplers.as_ptr(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
                        | D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
                        | D3D12_ROOT_SIGNATURE_FLAG_ALLOW_STREAM_OUTPUT,
                },
            },
        };
        let err = |e: windows::core::Error| e.message().to_string();
        // SAFETY: the description points at live arrays.
        unsafe {
            let mut blob = None;
            let mut error = None;
            D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)).map_err(err)?;
            let blob: ID3DBlob = blob.ok_or("no root signature blob")?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            host.device.CreateRootSignature(0, bytes).map_err(err)
        }
    }

    /// The user-data dwords of `shader` in world `w`, with each table's list
    /// at word `lists[k]` of the lists' buffer `words` (`w.tables[k]`).
    pub fn user_data(shader: &HostShader, w: &World, words: &[u32], lists: &[u32]) -> Result<Vec<u32>, String> {
        let mut values = vec![0u32; shader.user_data_dwords() as usize];
        for u in &shader.user_data {
            let table = || w.tables.iter().position(|t| t.slot == u.slot);
            values[u.index as usize] = match u.root {
                RootType::Constants => w.constants.iter().find(|c| c.0 == u.slot).and_then(|c| c.1.get(u.dword as usize)).copied().unwrap_or(0),
                // The list's byte offset times 8.
                RootType::Table => table().map_or(0, |k| lists[k] * 32),
                RootType::Descriptor => {
                    let address = w.roots.iter().find(|r| r.0 == u.slot).map_or(0, |r| w.buffers[r.2].address);
                    (address >> (32 * u.dword.min(1))) as u32
                }
                RootType::ResourceHeap | RootType::SamplerHeap => 0,
                // (title memory's base: a shader that traces host structures, [`shape`])
                RootType::Other(k) if k == USER_VIEW_BIAS || k == USER_GROUP_BASE || k == USER_MEMORY_BASE || is_rtas_view(k) => 0,
                // The entry's word in the table's list, as a read of the list finds it.
                RootType::Other(USER_VIEW_SLOT | USER_VIEW_HOST_SLOT) => {
                    table().and_then(|k| words.get((lists[k] + u.dword / 8) as usize)).copied().unwrap_or(0)
                }
                // (no entry here names bytes in the heap view)
                RootType::Other(USER_VIEW_AT) => 0,
                RootType::Other(k) if k == USER_VIEW_ADDRESS || k == USER_VIEW_ADDRESS + 1 => {
                    let view = table().and_then(|t| *w.tables[t].entries.get(u.dword as usize / 8)?);
                    let address = view.map_or(0, |v| w.buffers[w.views[v].buffer].address);
                    if k == USER_VIEW_ADDRESS { address as u32 } else { (address >> 32) as u32 }
                }
                other => return Err(format!("user data of {other:?}")),
            };
        }
        Ok(values)
    }

    fn err(e: windows::core::Error) -> String {
        e.message().to_string()
    }

    /// Runs `list`, closed here, on `queue` and waits for it, at most 60 s.
    pub fn execute(device: &ID3D12Device, queue: &ID3D12CommandQueue, list: &ID3D12GraphicsCommandList) -> Result<(), String> {
        // SAFETY: D3D12 calls on live objects.
        unsafe {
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
                    return Err("the commands did not complete".to_owned());
                }
                std::thread::yield_now();
            }
        }
        Ok(())
    }

    /// An upload buffer holding `bytes`.
    pub fn upload(device: &ID3D12Device, bytes: &[u8]) -> Result<ID3D12Resource, String> {
        let b = buffer(device, (bytes.len() as u64).max(256), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        // SAFETY: a mapped upload buffer of at least `bytes.len()` bytes.
        unsafe {
            let mut p = std::ptr::null_mut();
            b.Map(0, None, Some(&mut p)).map_err(err)?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len());
            b.Unmap(0, None);
        }
        Ok(b)
    }

    fn raw_desc(words: u32) -> (D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC) {
        (
            D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: words, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
                },
            },
            D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: words, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                },
            },
        )
    }

    /// The description of the host's texture of image `d` (`uav`: one an
    /// unordered view writes): the whole resource, in the format the
    /// world's T# has ([`IMAGE_FORMATS`]).
    fn texture(d: &interp::ImageDescriptor, uav: bool) -> D3D12_RESOURCE_DESC {
        let l = interp::ImageLayout::of(d).expect("a world's image");
        D3D12_RESOURCE_DESC {
            Dimension: match d.ty {
                8 | 12 => D3D12_RESOURCE_DIMENSION_TEXTURE1D,
                10 => D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                _ => D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            },
            Width: u64::from(l.width),
            Height: l.height,
            DepthOrArraySize: l.depth as u16,
            MipLevels: u16::from(d.max_mip) + 1,
            Format: DXGI_FORMAT(IMAGE_FORMATS.iter().find(|f| f.0 == d.format).map_or(0, |f| f.1 as i32)),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        }
    }

    /// The views of the whole of texture `t` (of an image of `TYPE` `ty`):
    /// its every level and slice, as the T# views it.
    fn texture_views(t: &D3D12_RESOURCE_DESC, ty: u8) -> (D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC) {
        let (levels, slices) = (u32::from(t.MipLevels), u32::from(t.DepthOrArraySize));
        let mut srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: t.Format,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            ..Default::default()
        };
        let mut uav = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: t.Format, ..Default::default() };
        match ty {
            8 => {
                (srv.ViewDimension, uav.ViewDimension) = (D3D12_SRV_DIMENSION_TEXTURE1D, D3D12_UAV_DIMENSION_TEXTURE1D);
                srv.Anonymous.Texture1D = D3D12_TEX1D_SRV { MipLevels: levels, ..Default::default() };
            }
            9 => {
                (srv.ViewDimension, uav.ViewDimension) = (D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_UAV_DIMENSION_TEXTURE2D);
                srv.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: levels, ..Default::default() };
            }
            10 => {
                (srv.ViewDimension, uav.ViewDimension) = (D3D12_SRV_DIMENSION_TEXTURE3D, D3D12_UAV_DIMENSION_TEXTURE3D);
                srv.Anonymous.Texture3D = D3D12_TEX3D_SRV { MipLevels: levels, ..Default::default() };
                uav.Anonymous.Texture3D = D3D12_TEX3D_UAV { WSize: slices, ..Default::default() };
            }
            11 => {
                (srv.ViewDimension, uav.ViewDimension) = (D3D12_SRV_DIMENSION_TEXTURECUBE, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
                srv.Anonymous.TextureCube = D3D12_TEXCUBE_SRV { MipLevels: levels, ..Default::default() };
                uav.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { ArraySize: slices, ..Default::default() };
            }
            12 => {
                (srv.ViewDimension, uav.ViewDimension) = (D3D12_SRV_DIMENSION_TEXTURE1DARRAY, D3D12_UAV_DIMENSION_TEXTURE1DARRAY);
                srv.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_SRV { MipLevels: levels, ArraySize: slices, ..Default::default() };
                uav.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV { ArraySize: slices, ..Default::default() };
            }
            _ => {
                (srv.ViewDimension, uav.ViewDimension) = (D3D12_SRV_DIMENSION_TEXTURE2DARRAY, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
                srv.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MipLevels: levels, ArraySize: slices, ..Default::default() };
                uav.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { ArraySize: slices, ..Default::default() };
            }
        }
        (srv, uav)
    }

    /// Each row of image `d` where the world holds it (its levels one
    /// after another, as [`interp::ImageLayout`] lays each out) and where
    /// it lies in a copy of its texture whose subresources lie at
    /// `prints`: (byte there, byte in the copy, bytes).
    fn rows(d: &interp::ImageDescriptor, prints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT]) -> Vec<(usize, usize, usize)> {
        let l = interp::ImageLayout::of(d).expect("a world's image");
        let levels = u32::from(d.max_mip) + 1;
        let mut out = Vec::new();
        for (sub, p) in prints.iter().enumerate() {
            // Subresource `mip + slice * levels`; a 3D one is every z of its level.
            let (mip, slice) = (sub as u32 % levels, sub as u32 / levels);
            let (w, h, _) = l.level(mip);
            let level: usize = (0..mip).map(|m| l.level_bytes(m)).sum();
            for z in 0..p.Footprint.Depth {
                for y in 0..h {
                    let at = level + l.texel_offset(mip, [0, y, slice + z]).expect("a texel of the level");
                    out.push((at, p.Offset as usize + ((z * h + y) * p.Footprint.RowPitch) as usize, (w * l.element) as usize));
                }
            }
        }
        out
    }

    /// The host's sampler of S# `s`: as the translation decodes an
    /// immediate one ([`shaders::emit::StaticSampler::from_words`]), and a
    /// comparison sampler where its function is a test, as `d3d12x` makes
    /// the title's.
    fn sampler_desc(s: &interp::SamplerDescriptor) -> D3D12_SAMPLER_DESC {
        let d = shaders::emit::StaticSampler::from_words(interp::encode_sampler_descriptor(s));
        let compares = (1..=6).contains(&s.depth_compare_func);
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((d.filter | if compares { 0x80 } else { 0 }) as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(d.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(d.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(d.address[2] as i32),
            MipLODBias: d.mip_lod_bias,
            MaxAnisotropy: d.max_anisotropy,
            ComparisonFunc: D3D12_COMPARISON_FUNC(d.comparison as i32),
            BorderColor: [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 4]][d.border as usize],
            MinLOD: d.min_lod,
            MaxLOD: d.max_lod,
        }
    }

    /// Samplers in the host's sampler heap: as many as an index the
    /// translation forms reaches (`Shader::heap_handle` clamps them).
    const SAMPLER_SLOTS: u32 = 2048;

    /// The root signature and pipeline of `shader` on a host.
    pub struct Pipeline {
        root: ID3D12RootSignature,
        pso: ID3D12PipelineState,
    }

    /// [`Pipeline`] of `shader` on `host`: a geometry program's behind a
    /// vertex shader that passes the vertex buffer's ES items through, its
    /// vertices written out by stream output; a vertex program's alone, the
    /// channels of its `draw` written out by stream output.
    pub fn pipeline(host: &Host, shader: &HostShader, draw: Option<&Draw>) -> Result<Pipeline, String> {
        let root = root_signature(host, shader)?;
        let pso = match shader.stage {
            HwStage::Gs => {
                let vs = shaders::emit::host::pass_vs(signature(&shader.dxil, shaders::FourCC::ISG1)?);
                host.pipeline_with(&root, &vs.dxil, Some(&shader.dxil), None)?
            }
            // Its targets as [`targets`] has them.
            HwStage::Ps => {
                let vs = shaders::emit::host::pass_vs(fed(signature(&shader.dxil, shaders::FourCC::ISG1)?));
                host.pipeline_with(&root, &vs.dxil, None, Some(&shader.dxil))?
            }
            HwStage::Vs => {
                let streamed = draw.and_then(|d| d.vertex.as_ref()).map(|v| &v.streamed[..]);
                host.pipeline_streaming(&root, &shader.dxil, None, None, Some(streamed.ok_or("a vertex program without its draw")?))?
            }
            // Its outputs stored to the capture ([`crate::capture`]), behind a pixel shader that
            // draws nothing (none of its primitives is drawn).
            HwStage::Ms => {
                let captured = crate::capture::capture(&shader.dxil, capture_slot())?;
                host.mesh_pipeline_with(&root, &captured, &shaders::emit::host::stub_ps().dxil)?
            }
            _ => host.compute_pipeline_with(&root, &shader.dxil)?,
        };
        Ok(Pipeline { root, pso })
    }

    /// The render targets a pixel translation writes, in its signature's
    /// order ([`pixel_draw`]'s stream): the target, its format (32 bits a
    /// channel, as [`Host::pipeline_with`] makes the pipeline's), and its
    /// columns; and whether its depth is captured ([`PixelDraw::depth`]).
    fn targets(shader: &HostShader) -> Result<(Vec<(u32, DXGI_FORMAT, std::ops::Range<u8>)>, bool), String> {
        if shader.stage != HwStage::Ps {
            return Ok((Vec::new(), false));
        }
        let format = |comp| match comp {
            9 => DXGI_FORMAT_R32G32B32A32_FLOAT,
            4 => DXGI_FORMAT_R32G32B32A32_SINT,
            _ => DXGI_FORMAT_R32G32B32A32_UINT,
        };
        let outputs = signature(&shader.dxil, shaders::FourCC::OSG1)?;
        let targets = outputs.iter().filter(|o| o.kind == 16).map(|o| (o.row.unwrap_or(0), format(o.comp), o.col..o.col + o.cols)).collect();
        Ok((targets, outputs.iter().any(|o| matches!(o.kind, 17..=19)) || !outputs.iter().any(|o| o.kind == 16)))
    }

    /// Runs `shader` (no vertex program) on `host` in world `w`: each
    /// buffer's bytes afterwards.
    pub fn run(host: &Host, shader: &HostShader, w: &World) -> Result<Vec<Vec<u8>>, String> {
        run_with(host, shader, &pipeline(host, shader, None)?, w)
    }

    /// [`run`] with the pipeline made.
    pub fn run_with(host: &Host, shader: &HostShader, pipeline: &Pipeline, w: &World) -> Result<Vec<Vec<u8>>, String> {
        run_bound(host, shader, pipeline, w, &|_, _, _| false)
    }

    /// [`run_with`], each root view the world has none at bound by `bind`
    /// (its slot, 0 for a CBV, 1 an SRV, 2 a UAV, and where its descriptor
    /// goes), if it does so: a host structure, say.
    pub fn run_bound(
        host: &Host,
        shader: &HostShader,
        pipeline: &Pipeline,
        w: &World,
        bind: &dyn Fn(u8, u8, D3D12_CPU_DESCRIPTOR_HANDLE) -> bool,
    ) -> Result<Vec<Vec<u8>>, String> {
        let device = &host.device;
        let Pipeline { root, pso } = pipeline;
        let views = layout(shader);
        // Which buffers are written: those of unordered views and root UAVs.
        let mut written = vec![false; w.buffers.len()];
        for v in w.views.iter().filter(|v| v.uav) {
            written[v.buffer] = true;
        }
        for r in w.roots.iter().filter(|r| r.1 == ResourceType::Uav) {
            written[r.2] = true;
        }
        let heap_layout = heap_layout(w, views.len() as u32)?;
        let HeapLayout { view_slots: ref host_slot, lists: lists_slot, roots: roots_slot, size: heap_slots, ref words, ref starts, .. } = heap_layout;
        let user = user_data(shader, w, words, starts)?;
        // A mesh program's capture: a group's slots at capture_slot() + the group.
        let mesh = w.drawn.filter(|_| shader.stage == HwStage::Ms);
        let heap_slots = if mesh.is_some() { heap_slots.max(capture_slot() + w.groups[0]) } else { heap_slots };
        // Each buffer's state while the program runs (a texture's no constants).
        let pixel = if shader.stage == HwStage::Ps { D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE } else { D3D12_RESOURCE_STATE_COMMON };
        let state = |k: usize| {
            if mesh.is_some_and(|d| d.stream == k) {
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS
            } else if w.drawn.is_some_and(|d| d.stream == k) {
                D3D12_RESOURCE_STATE_STREAM_OUT
            } else if written[k] {
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS
            } else if w.buffers[k].image.is_some() {
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | pixel
            } else {
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | pixel
            }
        };
        let (targets, depth) = targets(shader)?;
        // SAFETY: D3D12 calls on live objects with valid descriptions; every
        // resource outlives the list's execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(err)?;
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(err)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(err)?;
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: heap_slots,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(err)?;
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            let cpu = |slot: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + (slot * step) as usize };
            let gpu = |slot: u32| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: heap.GetGPUDescriptorHandleForHeapStart().ptr + u64::from(slot * step) };
            // Every slot null to begin with: no index the shader can form
            // names a descriptor of nothing.
            let (null, _) = raw_desc(1);
            for slot in 0..heap_slots {
                device.CreateShaderResourceView(None, Some(&null), cpu(slot));
            }
            // Every sampler index valid: the world's samplers at theirs, a
            // plain one at the others.
            let sampler_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: SAMPLER_SLOTS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(err)?;
            let sampler_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
            for index in 0..SAMPLER_SLOTS {
                let s = w.samplers.iter().find(|s| s.0 == index).map_or_else(interp::SamplerDescriptor::default, |s| s.1);
                let at = sampler_heap.GetCPUDescriptorHandleForHeapStart().ptr + (index * sampler_step) as usize;
                device.CreateSampler(&sampler_desc(&s), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at });
            }
            let mut keep: Vec<ID3D12Resource> = Vec::new();
            // The world's buffers and images, filled from one upload buffer:
            // an image's subresources at `prints` there.
            let mut offsets = Vec::new();
            let mut prints = Vec::new();
            let mut all = Vec::new();
            for (k, b) in w.buffers.iter().enumerate() {
                let at = all.len() as u64;
                offsets.push(at);
                let Some(d) = &b.image else {
                    prints.push(Vec::new());
                    all.extend_from_slice(&b.bytes);
                    all.resize(all.len().next_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as usize), 0);
                    continue;
                };
                let desc = texture(d, written[k]);
                let n = u32::from(desc.MipLevels) * if d.ty == 10 { 1 } else { u32::from(desc.DepthOrArraySize) };
                let mut p = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n as usize];
                let mut total = 0;
                device.GetCopyableFootprints(&desc, 0, n, at, Some(p.as_mut_ptr()), None, None, Some(&mut total));
                all.resize((at + total) as usize, 0);
                for (from, to, len) in rows(d, &p) {
                    all[to..to + len].copy_from_slice(&b.bytes[from..from + len]);
                }
                all.resize(all.len().next_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as usize), 0);
                prints.push(p);
            }
            let staging = upload(device, &all)?;
            // A copy between subresource `sub` of `texture` and `prints` of `buffer`.
            let copy = |texture: &ID3D12Resource, buffer: &ID3D12Resource, sub: usize, prints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT]| {
                (
                    D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub as u32 },
                    },
                    D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(buffer),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: prints[sub] },
                    },
                )
            };
            let mut barriers = Vec::new();
            let resources: Vec<ID3D12Resource> = w
                .buffers
                .iter()
                .enumerate()
                .map(|(k, b)| {
                    let r = if let Some(d) = &b.image {
                        let mut r: Option<ID3D12Resource> = None;
                        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                        let desc = texture(d, written[k]);
                        device
                            .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r)
                            .map_err(err)?;
                        let r = r.ok_or("no texture")?;
                        for sub in 0..prints[k].len() {
                            let (texture, placed) = copy(&r, &staging, sub, &prints[k]);
                            list.CopyTextureRegion(&texture, 0, 0, 0, &placed, None);
                        }
                        r
                    } else {
                        let r = buffer(device, (b.bytes.len() as u64).next_multiple_of(256), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
                        list.CopyBufferRegion(&r, 0, &staging, offsets[k], b.bytes.len() as u64);
                        r
                    };
                    barriers.push(transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, state(k)));
                    Ok(r)
                })
                .collect::<Result<_, String>>()?;
            // A pixel program's render targets, each at its slot (nothing at
            // the others), and its depth: each with where its rows are read
            // back to after the buffers, its state, and the bytes of a
            // texel that are the stream's.
            let slots = targets.iter().map(|t| t.0 + 1).max().unwrap_or(0);
            let handles = |ty: D3D12_DESCRIPTOR_HEAP_TYPE, n: u32| -> Result<ID3D12DescriptorHeap, String> {
                let desc = D3D12_DESCRIPTOR_HEAP_DESC { Type: ty, NumDescriptors: n, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 };
                device.CreateDescriptorHeap(&desc).map_err(err)
            };
            let (rtvs, dsvs) = (handles(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, slots.max(1))?, handles(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1)?);
            let rtv_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
            let rtv = |slot: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtvs.GetCPUDescriptorHandleForHeapStart().ptr + (slot * rtv_step) as usize };
            let dsv = dsvs.GetCPUDescriptorHandleForHeapStart();
            for slot in 0..slots {
                let none = D3D12_RENDER_TARGET_VIEW_DESC {
                    Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                };
                device.CreateRenderTargetView(None, Some(&none), rtv(slot));
            }
            let targets_at = all.len().next_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as usize);
            let mut back_bytes = targets_at;
            let mut textures: Vec<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_STATES, usize, std::ops::Range<usize>)> = Vec::new();
            let mut texture = |format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES, texel: usize, stream: std::ops::Range<usize>| {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(SIDE),
                    Height: SIDE,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: flags,
                    ..Default::default()
                };
                let mut r: Option<ID3D12Resource> = None;
                let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r).map_err(err)?;
                let r = r.ok_or("no render target")?;
                let mut print = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                let mut total = 0;
                device.GetCopyableFootprints(&desc, 0, 1, back_bytes as u64, Some(&mut print), None, None, Some(&mut total));
                back_bytes = (back_bytes + total as usize).next_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as usize);
                textures.push((r.clone(), print, state, texel, stream));
                Ok::<_, String>(r)
            };
            for (slot, format, cols) in &targets {
                let r = texture(*format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, 16, 4 * usize::from(cols.start)..4 * usize::from(cols.end))?;
                device.CreateRenderTargetView(&r, None, rtv(*slot));
            }
            if depth {
                let r = texture(DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE, 4, 0..4)?;
                device.CreateDepthStencilView(&r, None, dsv);
            }
            // Where stream output keeps how much it wrote.
            let filled = buffer(device, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            barriers.push(transition(&filled, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_STREAM_OUT));
            list.ResourceBarrier(&barriers);
            drop(barriers);
            // Each view at its slot: untyped ones raw, typed ones in their
            // format, images whole.
            for (k, v) in w.views.iter().enumerate() {
                let r = &resources[v.buffer];
                let len = w.buffers[v.buffer].bytes.len() as u32;
                let (mut srv, mut uav) = raw_desc(len / 4);
                if let Some(d) = &w.buffers[v.buffer].image {
                    (srv, uav) = texture_views(&r.GetDesc(), d.ty);
                } else if let Kind::Typed(f) = v.kind {
                    let n = len / format_bytes(f);
                    srv.Format = dxgi(f);
                    srv.Anonymous.Buffer = D3D12_BUFFER_SRV { FirstElement: 0, NumElements: n, ..Default::default() };
                    uav.Format = dxgi(f);
                    uav.Anonymous.Buffer = D3D12_BUFFER_UAV { FirstElement: 0, NumElements: n, ..Default::default() };
                }
                if v.uav {
                    device.CreateUnorderedAccessView(r, None, Some(&uav), cpu(host_slot[k]));
                } else {
                    device.CreateShaderResourceView(r, Some(&srv), cpu(host_slot[k]));
                }
            }
            if let Some(d) = mesh {
                let (_, mut uav) = raw_desc(0);
                let slots = w.buffers[d.stream].bytes.len() as u32 / d.stride / w.groups[0];
                uav.Format = DXGI_FORMAT_UNKNOWN;
                for g in 0..w.groups[0] {
                    uav.Anonymous.Buffer = D3D12_BUFFER_UAV { FirstElement: u64::from(g * slots), NumElements: slots, StructureByteStride: d.stride, ..Default::default() };
                    device.CreateUnorderedAccessView(&resources[d.stream], None, Some(&uav), cpu(capture_slot() + g));
                }
            }
            // The lists, a raw view.
            let lists_buffer = upload(device, &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
            let (lists_view, _) = raw_desc(words.len() as u32);
            device.CreateShaderResourceView(&lists_buffer, Some(&lists_view), cpu(lists_slot));
            keep.push(lists_buffer);
            // The tables of strides and shifts by host slot, as long as
            // indices into them are clamped to (`d3d12x`'s are).
            let mut strides = vec![0u32; SLOT_STRIDES_COUNT as usize];
            for (k, v) in w.views.iter().enumerate() {
                strides[host_slot[k] as usize] = stride_word(v);
            }
            let as_bytes = |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
            let strides = upload(device, &as_bytes(&strides))?;
            let shifts = upload(device, &vec![0; SLOT_STRIDES_COUNT as usize * 4])?;
            list.SetDescriptorHeaps(&[Some(heap.clone()), Some(sampler_heap.clone())]);
            list.SetPipelineState(pso);
            // The root arguments of a compute or a graphics pipeline.
            let graphics = w.drawn.is_some();
            if graphics {
                list.SetGraphicsRootSignature(root);
            } else {
                list.SetComputeRootSignature(root);
            }
            let root_view = |param, va| {
                if graphics {
                    list.SetGraphicsRootShaderResourceView(param, va);
                } else {
                    list.SetComputeRootShaderResourceView(param, va);
                }
            };
            let root_table = |param, at| {
                if graphics {
                    list.SetGraphicsRootDescriptorTable(param, gpu(at));
                } else {
                    list.SetComputeRootDescriptorTable(param, gpu(at));
                }
            };
            if !user.is_empty() && graphics {
                list.SetGraphicsRoot32BitConstants(0, user.len() as u32, user.as_ptr().cast(), 0);
            } else if !user.is_empty() {
                list.SetComputeRoot32BitConstants(0, user.len() as u32, user.as_ptr().cast(), 0);
            }
            for (k, &(slot, kind, param, tabled)) in views.iter().enumerate() {
                if !tabled {
                    root_view(param, if slot == SLOT_STRIDES { strides.GetGPUVirtualAddress() } else { shifts.GetGPUVirtualAddress() });
                    continue;
                }
                if kind == 1 && slot == SLOT_TABLES {
                    root_table(param, lists_slot);
                    continue;
                }
                let at = roots_slot + k as u32;
                // A table entry's constants, through a root view of their own
                // (`HostShader::constant_views`): a view of the entry's buffer.
                if let Some(&(t, dword, _)) = slot.checked_sub(SLOT_CONSTANT_VIEWS).and_then(|c| shader.constant_views.get(usize::from(c)))
                    && kind == 1
                {
                    let table = w.tables.iter().find(|x| x.slot == t);
                    let b = table.and_then(|x| *x.entries.get(dword as usize / 8)?).map(|v| w.views[v].buffer);
                    let (srv, _) = raw_desc(b.map_or(1, |b| w.buffers[b].bytes.len() as u32 / 4));
                    device.CreateShaderResourceView(b.map(|b| &resources[b]), Some(&srv), cpu(at));
                    root_table(param, at);
                    continue;
                }
                // A title root view: a view of its buffer, which bounds it.
                let (r, len) = match w.roots.iter().find(|r| r.0 == slot) {
                    Some(t) => (&resources[t.2], w.buffers[t.2].bytes.len() as u32),
                    None if bind(slot, kind, cpu(at)) => {
                        root_table(param, at);
                        continue;
                    }
                    None => return Err(format!("root view {slot}: none in the world")),
                };
                match kind {
                    0 => {
                        let size = (r.GetDesc().Width as u32).min(D3D12_REQ_CONSTANT_BUFFER_ELEMENT_COUNT * 16);
                        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC { BufferLocation: r.GetGPUVirtualAddress(), SizeInBytes: size };
                        device.CreateConstantBufferView(Some(&desc), cpu(at));
                    }
                    1 => {
                        let (srv, _) = raw_desc(len / 4);
                        device.CreateShaderResourceView(r, Some(&srv), cpu(at));
                    }
                    _ => {
                        let (_, uav) = raw_desc(len / 4);
                        device.CreateUnorderedAccessView(r, None, Some(&uav), cpu(at));
                    }
                }
                root_table(param, at);
            }
            keep.extend([strides, shifts]);
            match w.drawn {
                Some(_) if mesh.is_some() => {
                    let list6: ID3D12GraphicsCommandList6 = list.cast().map_err(err)?;
                    list6.DispatchMesh(w.groups[0], 1, 1);
                }
                // The triangles' vertices one after another, each triangle a primitive.
                Some(d) => {
                    let (vertices, stream) = (&resources[d.vertices], &resources[d.stream]);
                    let size = |k: usize| w.buffers[k].bytes.len() as u32;
                    list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    list.IASetVertexBuffers(
                        0,
                        Some(&[D3D12_VERTEX_BUFFER_VIEW {
                            BufferLocation: vertices.GetGPUVirtualAddress(),
                            SizeInBytes: size(d.vertices),
                            StrideInBytes: d.stride,
                        }]),
                    );
                    if shader.stage != HwStage::Ps {
                        list.SOSetTargets(
                            0,
                            Some(&[D3D12_STREAM_OUTPUT_BUFFER_VIEW {
                                BufferLocation: stream.GetGPUVirtualAddress(),
                                SizeInBytes: u64::from(size(d.stream)),
                                BufferFilledSizeLocation: filled.GetGPUVirtualAddress(),
                            }]),
                        );
                    } else {
                        // A pixel program's triangles, onto its targets cleared.
                        list.RSSetViewports(&[D3D12_VIEWPORT {
                            TopLeftX: 0.0,
                            TopLeftY: 0.0,
                            Width: SIDE as f32,
                            Height: SIDE as f32,
                            MinDepth: 0.0,
                            MaxDepth: 1.0,
                        }]);
                        list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: SIDE as i32, bottom: SIDE as i32 }]);
                        for (slot, ..) in &targets {
                            list.ClearRenderTargetView(rtv(*slot), &[CLEARED; 4], None);
                        }
                        if depth {
                            list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.0, 0, None);
                        }
                        list.OMSetRenderTargets(slots, Some(&rtv(0)), true, depth.then_some(&raw const dsv));
                    }
                    list.DrawInstanced(size(d.vertices) / d.stride, d.instances, 0, 0);
                }
                None => list.Dispatch(w.groups[0], w.groups[1], w.groups[2]),
            }
            keep.push(filled);
            let back = buffer(device, (back_bytes as u64).max(256), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            for (r, print, state, ..) in &textures {
                list.ResourceBarrier(&[transition(r, *state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                let (texture, placed) = copy(r, &back, 0, std::slice::from_ref(print));
                list.CopyTextureRegion(&placed, 0, 0, 0, &texture, None);
            }
            for (k, r) in resources.iter().enumerate() {
                list.ResourceBarrier(&[transition(r, state(k), D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                if w.buffers[k].image.is_some() {
                    for sub in 0..prints[k].len() {
                        let (texture, placed) = copy(r, &back, sub, &prints[k]);
                        list.CopyTextureRegion(&placed, 0, 0, 0, &texture, None);
                    }
                } else {
                    list.CopyBufferRegion(&back, offsets[k], r, 0, w.buffers[k].bytes.len() as u64);
                }
            }
            execute(device, &queue, &list)?;
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(err)?;
            let bytes = std::slice::from_raw_parts(p.cast::<u8>(), back_bytes);
            let mut out: Vec<Vec<u8>> = w
                .buffers
                .iter()
                .enumerate()
                .map(|(k, b)| match &b.image {
                    Some(d) => {
                        let mut texels = vec![0; b.bytes.len()];
                        for (to, from, len) in rows(d, &prints[k]) {
                            texels[to..to + len].copy_from_slice(&bytes[from..from + len]);
                        }
                        texels
                    }
                    None => bytes[offsets[k] as usize..][..b.bytes.len()].to_vec(),
                })
                .collect();
            // The targets' channels (and the depth) in the stream's place, pixel by pixel.
            if let (Some(d), false) = (w.drawn, textures.is_empty()) {
                out[d.stream].clear();
                for at in 0..(SIDE * SIDE) as usize {
                    for (_, print, _, texel, stream) in &textures {
                        let texel = print.Offset as usize + at / SIDE as usize * print.Footprint.RowPitch as usize + at % SIDE as usize * texel;
                        out[d.stream].extend_from_slice(&bytes[texel + stream.start..texel + stream.end]);
                    }
                }
            }
            back.Unmap(0, None);
            drop((keep, textures));
            Ok(out)
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use shaders::emit::buffer_tests::gpu::{
        S_ENDPGM, buffer_store_dword, mtbuf_at, mubuf, s_load_dwordx4, s_load_dwordx4_at, s_mov_b32, sgpr, vgpr, vop1, vop2, vop3,
    };
    use super::*;
    use shaders::native::{ComputeIo, RootParam, UsedResource};

    const S_WAITCNT_LGKM0: u32 = 0xBF8C_C07F;
    const S_WAITCNT_VM0: u32 = 0xBF8C_3F70;
    const V_ADD_NC_U32: u8 = 0x25;
    /// The inline constant 1.
    const ONE: u16 = 129;

    /// A run's buffers as a host gives them, each its own.
    fn owned(buffers: &[Arc<Vec<u8>>]) -> Vec<Vec<u8>> {
        buffers.iter().map(|b| b.to_vec()).collect()
    }

    /// [`parallel`] keeps the order of its items and runs 8 at once, on threads of the process.
    #[test]
    fn parallel_runs_eight_at_once_in_order() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        let (now, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let out = parallel(40, |k| {
            most.fetch_max(now.fetch_add(1, SeqCst) + 1, SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(20));
            now.fetch_sub(1, SeqCst);
            k * 2
        });
        assert_eq!((out, most.load(SeqCst)), ((0..40).map(|k| k * 2).collect(), 8));
        // The same threads each call (their heaps kept), a call within on its caller's.
        let threads = || parallel(40, |_| std::thread::current().id()).into_iter().collect::<std::collections::HashSet<_>>();
        assert_eq!(threads(), threads());
        assert_eq!(parallel(8, |k| parallel(2, |j| k + j)), (0..8).map(|k| vec![k, k + 1]).collect::<Vec<_>>());
    }

    /// One thread a group: constants 0 and 1 plus dword 4 of the raw view at
    /// table entry 1, and with `plus_one` 1 more, stored to dword 0 of the
    /// raw view at entry 0.
    fn sum_program(plus_one: bool) -> NativeProgram {
        sum_program_with(plus_one, false)
    }

    /// [`sum_program`], with `heap` the view it loads from picked from the
    /// view heap (address in `s6`) at the index in constant 2.
    fn sum_program_with(plus_one: bool, heap: bool) -> NativeProgram {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend(s_load_dwordx4(8, 4));
        if heap {
            words.push(s_mov_b32(7, 0x80));
            // s_lshl_b32 s16, s2, 5
            words.push(0x8000_0000 | 0x1E << 23 | 16 << 16 | 133 << 8 | 2);
            words.extend(s_load_dwordx4_at(12, 6, 16));
        } else {
            let mut second = s_load_dwordx4(12, 4);
            second[1] |= 32;
            words.extend(second);
        }
        words.push(S_WAITCNT_LGKM0);
        words.push(vop1(0x001, 1, sgpr(0)));
        words.push(vop1(0x001, 2, sgpr(1)));
        words.extend(mubuf(0x0C, 3, 0, 12, false, 16));
        words.push(S_WAITCNT_VM0);
        words.push(vop2(V_ADD_NC_U32, 0, vgpr(1), 2));
        words.push(vop2(V_ADD_NC_U32, 0, vgpr(0), 3));
        if plus_one {
            words.push(vop2(V_ADD_NC_U32, 0, ONE, 0));
        }
        words.extend(buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);
        let table = |offset: u32, kind| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: offset,
            lower_bound: offset / 8,
            stride: 1,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let mut native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
            ],
            used: vec![table(0, ResourceType::Uav), table(8, ResourceType::Srv)],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [1, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        if heap {
            native.used.pop();
            native.layout.push(RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 6,
                slot: 2,
            });
            native.io = StageIo::Cs(ComputeIo { rsrc2: 8 << 1, threads: [1, 1, 1] });
        }
        native
    }

    fn translated(native: &NativeProgram) -> HostShader {
        let c = shaders::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        translated_in(&c, native)
    }

    /// `native` of console container `c`, translated.
    pub(crate) fn translated_in(c: &shaders::dxbc::Container, native: &NativeProgram) -> HostShader {
        let p = shaders::spill::build(native).expect("build");
        let st = shaders::structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let io = shaders::io::raise(&p, native).expect("io");
        shaders::emit::emit(c, native, &p, &st, &io, &res).expect("emit")
    }

    /// What [`sum_program`] leaves in world `w`, worked out by hand.
    fn by_hand(w: &World, plus_one: bool) -> Vec<Vec<u8>> {
        let mut out: Vec<Vec<u8>> = w.buffers.iter().map(|b| b.bytes.to_vec()).collect();
        let t = &w.tables[0];
        let picked = w.heap.first().copied().flatten();
        let (uav, srv) = (w.views[t.entries[0].unwrap()].buffer, w.views[picked.or_else(|| t.entries.get(1).copied().flatten()).unwrap()].buffer);
        let c = &w.constants[0].1;
        let loaded = u32::from_le_bytes(out[srv][16..20].try_into().unwrap());
        let sum = c[0].wrapping_add(c[1]).wrapping_add(loaded).wrapping_add(u32::from(plus_one));
        out[uav][..4].copy_from_slice(&sum.to_le_bytes());
        out
    }

    #[test]
    fn worlds_of_special_seeds_hold_infinities_and_nans_and_the_others_none() {
        let native = sum_program(false);
        let shape = shape(&native, &translated(&native)).expect("shape");
        let specials = |seed| {
            let w = world(&native, &shape, seed);
            let floats = w.buffers.iter().flat_map(|b| b.bytes.chunks_exact(4)).map(|d| f32::from_le_bytes(d.try_into().unwrap()));
            floats.filter(|x| !x.is_finite()).count()
        };
        assert_eq!((1..=4).map(specials).sum::<usize>(), 0);
        assert!((1..=4).all(|seed| specials(SPECIAL | seed) > 0));
        assert_eq!([half(f32::INFINITY), half(f32::NEG_INFINITY), half(f32::NAN) & 0x7E00], [0x7C00, 0xFC00, 0x7E00]);
    }

    #[test]
    fn the_world_of_a_program_holds_its_table_entries_as_hardware_descriptors() {
        let native = sum_program(false);
        let shader = translated(&native);
        let shape = shape(&native, &shader).expect("shape");
        assert_eq!(
            shape.entries,
            [
                Entry { place: Place::Table { slot: 1, entry: 0 }, kind: Kind::Raw, uav: true },
                Entry { place: Place::Table { slot: 1, entry: 1 }, kind: Kind::Raw, uav: false },
            ]
        );
        let w = world(&native, &shape, 7);
        assert_eq!(w, world(&native, &shape, 7), "a seed makes one world");
        assert_ne!(w, world(&native, &shape, 8));
        let (mem, sgprs) = console(&native, &w).expect("console");
        let t = &w.tables[0];
        assert_eq!(sgprs[..4], w.constants[0].1[..]);
        assert_eq!(u64::from(sgprs[4]), t.address);
        assert!(t.address < 1 << 32, "the code takes a table's high half as 0");
        let table = mem.bytes(t.address).expect("the table");
        for (k, view) in t.entries.iter().enumerate() {
            let view = &w.views[view.unwrap()];
            let b = &w.buffers[view.buffer];
            let words: [u32; 4] = std::array::from_fn(|i| u32::from_le_bytes(table[k * 32 + i * 4..][..4].try_into().unwrap()));
            let d = interp::decode_buffer_descriptor(words);
            assert_eq!(d.base, b.address);
            assert_eq!((d.stride, d.num_records, d.format), (1, b.bytes.len() as u32, 22));
            assert_eq!(d.dst_sel, [4, 5, 6, 7]);
            assert_eq!(interp::encode_buffer_descriptor(&d), words);
            assert_eq!(mem.bytes(b.address), Some(&b.bytes[..]));
        }
    }

    #[test]
    fn a_view_picked_from_the_heap_by_a_root_constant_lies_at_the_index_the_world_sets() {
        let native = sum_program_with(false, true);
        let shader = translated(&native);
        let shape = shape(&native, &shader).expect("shape");
        let pick = Pick::Constant { slot: 0, dword: 2 };
        assert!(shape.entries.contains(&Entry { place: Place::Heap { pick, offset: 0 }, kind: Kind::Raw, uav: false }));
        let w = world(&native, &shape, 3);
        assert_eq!(w.constants[0].1[2], 0, "the index of the pick's view");
        let (mem, sgprs) = console(&native, &w).expect("console");
        assert_eq!(u64::from(sgprs[6]), HEAP_ADDRESS);
        let heap = mem.bytes(HEAP_ADDRESS).expect("the heap");
        let words: [u32; 4] = std::array::from_fn(|i| u32::from_le_bytes(heap[i * 4..][..4].try_into().unwrap()));
        assert_eq!(interp::decode_buffer_descriptor(words).base, w.buffers[w.views[w.heap[0].unwrap()].buffer].address);
    }

    #[test]
    fn structured_and_typed_views_encode_their_elements() {
        let mut w = world(&sum_program(false), &Shape::default(), 1);
        w.buffers.push(Buffer { address: BUFFER_ADDRESS, bytes: vec![0; 48 * 4].into(), label: String::new(), image: None });
        let d = |kind| {
            let words = descriptor(&w, &View { buffer: 0, kind, uav: false });
            assert_eq!(words[4..], [0; 4]);
            interp::decode_buffer_descriptor(words[..4].try_into().unwrap())
        };
        let s = d(Kind::Structured(48));
        assert_eq!((s.stride, s.num_records, s.base), (48, 4, BUFFER_ADDRESS));
        let t = d(Kind::Typed(22));
        assert_eq!((t.stride, t.num_records, t.format, t.dst_sel), (4, 48, 22, [4, 0, 0, 1]));
        let t = d(Kind::Typed(71));
        assert_eq!((t.stride, t.num_records, t.format, t.dst_sel), (8, 24, 71, [4, 5, 6, 7]));
    }

    #[test]
    fn floats_compare_within_the_tolerance_and_integers_exactly() {
        let tol = Tolerance::default();
        let f = f32::to_bits;
        assert!(same(5, 5, tol));
        assert!(!same(5, 6, tol), "small integers are exact");
        assert!(same(f(1.0), f(1.0) + 3, tol));
        assert!(same(0x8486_ffd5, 0x8486_ffd3, tol), "tiny normals by their ulps");
        assert!(same(f(1000.0), f(1000.001), tol));
        assert!(!same(f(1.0), f(1.001), tol));
        assert!(same(f(f32::NAN), 0x7FC0_0001, tol));
        assert!(same(0x3cc0_7e00, 0x3cc0_fe00, tol), "16-bit NaNs");
        assert!(!same(0x3cc0_7e00, 0x3cc1_7e00, tol));
        assert!(!same(0x7e00, 0x7c00, tol), "a NaN is no infinity");
        assert!(!same(f(0.0), f(-0.0), tol), "a zero's sign is told apart");
        assert!(same(f(0.0), f(1e-7), tol));
        assert!(!same(f(1.0), f(-1.0), tol));
    }

    #[test]
    fn a_compute_reference_says_which_dwords_hang_on_approximations_and_what_unfused_multiply_adds_give() {
        // v3 = 1 / s0, v4 = s0 * s0 + s1 (fused), v2 = s1: stored to dwords 0, 1 and 2.
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1(0x001, 1, sgpr(0)), vop1(0x001, 2, sgpr(1)), vop1(0x02A, 3, vgpr(1))]);
        code.extend(vop3(0x14B, 4, vgpr(1), vgpr(1), vgpr(2)));
        code.push(S_WAITCNT_LGKM0);
        code.extend([buffer_store_dword(3, 8, 0), buffer_store_dword(4, 8, 4), buffer_store_dword(2, 8, 8)].concat());
        let (x, y) = (1.0 + 3.0 * f32::EPSILON, -1.0f32);
        let reference = |code: &[u32]| {
            let native = table_program(code, &[(0, ResourceType::Uav, 1)], &[0]);
            let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
            w.constants[0].1[..2].copy_from_slice(&[x.to_bits(), y.to_bits()]);
            let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
            (run_console(&native, &w).expect("reference"), uav)
        };
        let (c, uav) = reference(&code);
        let dword = |b: &[Arc<Vec<u8>>], i: usize| u32::from_le_bytes(b[uav][4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!(c.approximate, Some(vec![(uav, 0)]));
        assert_eq!((dword(&c.buffers, 0), dword(&c.buffers, 1), dword(&c.buffers, 2)), ((1.0 / x).to_bits(), x.mul_add(x, y).to_bits(), y.to_bits()));
        assert_eq!(dword(&c.unfused.expect("unfused"), 1), (x * x + y).to_bits());
        // Without either: every dword bit for bit, and no unfused run.
        code[4] = vop1(0x001, 3, vgpr(1));
        code[5..7].copy_from_slice(&vop3(0x108, 4, vgpr(1), vgpr(1), 0));
        let (c, _) = reference(&code);
        assert_eq!((c.approximate, c.unfused), (Some(Vec::new()), None));
    }

    #[test]
    fn a_narrowing_the_host_takes_toward_zero_is_narrowed_and_any_other_difference_still_differs() {
        // v3 = s0 narrowed to f16, v2 = s1: stored to dwords 0 and 1. s0 is
        // 1 and three quarters of a half's unit: to nearest even the half
        // above, toward zero 1.
        use crate::interp::tests::{v, vop1};
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1("v_mov_b32", 1, 0), vop1("v_mov_b32", 2, 1), vop1("v_cvt_f16_f32", 3, v(1))]);
        code.push(S_WAITCNT_LGKM0);
        code.extend([buffer_store_dword(3, 8, 0), buffer_store_dword(2, 8, 4)].concat());
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        w.constants[0].1[..2].copy_from_slice(&[(1.0f32 + 0.75 / 1024.0).to_bits(), 2f32.to_bits()]);
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        let narrowed = c.narrowed.first().cloned().expect("a narrowed run");
        let half = |b: &[Arc<Vec<u8>>]| u16::from_le_bytes(b[uav][..2].try_into().unwrap());
        assert_eq!((half(&c.buffers), half(&narrowed)), (0x3C01, 0x3C00));
        let runs = vec![(w, Ok(c))];
        let host = |b: Vec<Vec<u8>>| judge_runs(&runs, move |_| Ok(vec![b.clone()]), |_| Default::default(), Tolerance::default());
        assert!(matches!(host(owned(&narrowed)), Verdict::Narrowed { dwords: 1, written: 2, .. }));
        // The same host with dword 1 not the console's: that still differs.
        let mut other = owned(&narrowed);
        other[uav][4..8].copy_from_slice(&3f32.to_le_bytes());
        assert!(matches!(host(other), Verdict::Differs { total: 1, .. }));
    }

    /// A narrowing toward zero of a value an approximate result a unit off moved is narrowed:
    /// smh_pose CS_UpdatePosePosition's halves of a lerp whose factor `v_rcp_iflag_f32` makes
    /// come a step under the reference's narrowed ones on the RX 7900 XTX. v3 = fma(rcp(s0),
    /// s1, -1) narrowed, to dword 0's high half: to nearest even and toward zero 0x193A, the
    /// reciprocal a unit down and toward zero 0x1939.
    #[test]
    fn a_narrowing_of_an_approximate_result_a_unit_off_is_narrowed() {
        use crate::interp::tests::{v, vop1, vop2, vop3};
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.push(vop1("v_rcp_f32", 1, 0));
        code.extend(vop3("v_fma_f32", 2, [v(1), 1, 243]));
        code.extend([vop1("v_cvt_f16_f32", 3, v(2)), vop2("v_lshlrev_b32", 3, 144, 3), S_WAITCNT_LGKM0]);
        code.extend(buffer_store_dword(3, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        w.constants[0].1[..2].copy_from_slice(&[0x3FD9_999A, 0x3FDA_27C5]);
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        let dword = |b: &[Arc<Vec<u8>>]| u32::from_le_bytes(b[uav][..4].try_into().unwrap());
        assert_eq!(dword(&c.buffers), 0x193A_0000);
        let mut host = owned(&c.buffers);
        host[uav][..4].copy_from_slice(&0x1939_0000u32.to_le_bytes());
        let runs = vec![(w, Ok(c))];
        let v = judge_runs(&runs, move |_| Ok(vec![host.clone()]), |_| Default::default(), Tolerance::default());
        assert!(matches!(v, Verdict::Narrowed { dwords: 1, .. }), "{v:?}");
    }

    #[test]
    fn a_narrowing_of_an_f16_value_a_step_toward_zero_is_narrowed_and_of_any_other_value_differs() {
        // v3 = s0 narrowed to f16 to dword 0, v4 = s1's to dword 1. s0 is the
        // f16 0x3B82 exactly, as 58b1400a40af4738's sum, which its card narrows
        // from the multiply-add's unrounded result just below; s1 is 1 and a
        // quarter of a half's unit, 0x3C00 either way.
        use crate::interp::tests::{v, vop1};
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1("v_mov_b32", 1, 0), vop1("v_mov_b32", 2, 1), vop1("v_cvt_f16_f32", 3, v(1)), vop1("v_cvt_f16_f32", 4, v(2))]);
        code.push(S_WAITCNT_LGKM0);
        code.extend([buffer_store_dword(3, 8, 0), buffer_store_dword(4, 8, 4)].concat());
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        w.constants[0].1[..2].copy_from_slice(&[0x3F70_4000, (1.0f32 + 0.25 / 1024.0).to_bits()]);
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        assert_eq!(c.buffers[uav][..8], [0x82, 0x3B, 0, 0, 0x00, 0x3C, 0, 0]);
        let runs = vec![(w, Ok(c))];
        let host = |d0: u32, d1: u32| {
            let mut b = owned(&runs[0].1.as_ref().unwrap().buffers);
            b[uav][..8].copy_from_slice(&[d0.to_le_bytes(), d1.to_le_bytes()].concat());
            judge_runs(&runs, move |_| Ok(vec![b.clone()]), |_| Default::default(), Tolerance::default())
        };
        assert!(matches!(host(0x3B81, 0x3C00), Verdict::Narrowed { dwords: 1, .. }), "{:?}", host(0x3B81, 0x3C00));
        assert!(matches!(host(0x3B80, 0x3C00), Verdict::Differs { total: 1, .. }), "two steps");
        assert!(matches!(host(0x3B82, 0x3BFF), Verdict::Differs { total: 1, .. }), "a step from no f16 value");
    }

    #[test]
    fn a_narrowing_of_an_unfused_multiply_add_is_narrowed() {
        // As in a75e6cb0 VfxVBuffer_AlphaClip: fma(s0, s1, s2) × s3 narrowed to f16, to
        // dword 0. Fused that is 0x3FFD6001, a unit over the f16 0x3FEB, which it is to
        // nearest, toward zero and a step under it; unfused 0x3FFD5FFF, a unit under it,
        // to nearest that f16 too and toward zero the one below: the host's, which
        // neither the narrowed runs nor the unfused one gives alone.
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1(0x001, 1, sgpr(0)), vop1(0x001, 2, sgpr(1)), vop1(0x001, 3, sgpr(2))]);
        code.extend(vop3(0x14B, 4, vgpr(1), vgpr(2), vgpr(3)));
        code.extend([vop2(0x08, 5, sgpr(3), 4), vop1(0x00A, 6, vgpr(5)), S_WAITCNT_LGKM0]);
        code.extend(buffer_store_dword(6, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        w.constants[0].1[..4].copy_from_slice(&[0x3FAD_8BF0, 0x3FA8_1A8F, 0xBF47_03D5, 0x3FFC_8F53]);
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        let half = |b: &[Arc<Vec<u8>>]| u16::from_le_bytes(b[uav][..2].try_into().unwrap());
        assert_eq!((half(&c.buffers), c.unfused.as_deref().map(half)), (0x3FEB, None));
        let runs = vec![(w, Ok(c))];
        let mut host = owned(&runs[0].1.as_ref().unwrap().buffers);
        host[uav][..2].copy_from_slice(&0x3FEAu16.to_le_bytes());
        let v = judge_runs(&runs, move |_| Ok(vec![host.clone()]), |_| Default::default(), Tolerance::default());
        assert!(matches!(v, Verdict::Narrowed { dwords: 1, .. }), "{v:?}");
    }

    #[test]
    fn a_narrowing_of_an_unfused_mixed_multiply_add_is_narrowed() {
        // As in 648ca4f5 CrackEdgeFire: v_fma_mix_f32(s0, s1, s2), then v_fma_mixlo_f16 of
        // that × s3 to dword 0's low half. The translation's mixed multiply-adds are `FMad`s a
        // host may unfuse as the others: the host's 0x3FEA, the unfused f32 toward zero.
        use crate::interp::tests::{k, v, vop3p};
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1(0x001, 1, sgpr(0)), vop1(0x001, 2, sgpr(1)), vop1(0x001, 3, sgpr(2)), vop1(0x001, 6, 128)]);
        code.extend(vop3p("v_fma_mix_f32", 4, [v(1), v(2), v(3)], 0, 0, [0, 0]));
        code.extend(vop3p("v_fma_mixlo_f16", 6, [v(4), 3, k(0)], 0, 0, [0, 0]));
        code.push(S_WAITCNT_LGKM0);
        code.extend(buffer_store_dword(6, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        w.constants[0].1[..4].copy_from_slice(&[0x3FAD_8BF0, 0x3FA8_1A8F, 0xBF47_03D5, 0x3FFC_8F53]);
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        let half = |b: &[Arc<Vec<u8>>]| u16::from_le_bytes(b[uav][..2].try_into().unwrap());
        assert_eq!((half(&c.buffers), c.unfused.as_deref().map(half)), (0x3FEB, None));
        let runs = vec![(w, Ok(c))];
        let mut host = owned(&runs[0].1.as_ref().unwrap().buffers);
        host[uav][..2].copy_from_slice(&0x3FEAu16.to_le_bytes());
        let v = judge_runs(&runs, move |_| Ok(vec![host.clone()]), |_| Default::default(), Tolerance::default());
        assert!(matches!(v, Verdict::Narrowed { dwords: 1, .. }), "{v:?}");
    }

    #[test]
    fn a_half_a_narrowing_makes_a_nan_takes_any_nan_and_no_other_half_does() {
        // As in 103169cc GatherCube: v_cvt_f16_f32 of a NaN, the console's
        // with its sign, a card's not, to dword 0; dword 1 an f16 NaN's bits
        // no narrowing makes.
        use crate::interp::tests::{v, vop1};
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1("v_mov_b32", 1, 0), vop1("v_mov_b32", 2, 1), vop1("v_cvt_f16_f32", 3, v(1)), S_WAITCNT_LGKM0]);
        code.extend([buffer_store_dword(3, 8, 0), buffer_store_dword(2, 8, 4)].concat());
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        w.constants[0].1[..2].copy_from_slice(&[0xFFC0_0000, 0xFE00]);
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        assert_eq!(c.buffers[uav][..8], [0x00, 0xFE, 0, 0, 0x00, 0xFE, 0, 0]);
        let runs = vec![(w, Ok(c))];
        let host = |d0: u32, d1: u32| {
            let mut b = owned(&runs[0].1.as_ref().unwrap().buffers);
            b[uav][..8].copy_from_slice(&[d0.to_le_bytes(), d1.to_le_bytes()].concat());
            judge_runs(&runs, move |_| Ok(vec![b.clone()]), |_| Default::default(), Tolerance::default())
        };
        for nan in [0x7E00, 0x7FFF] {
            assert!(matches!(host(nan, 0xFE00), Verdict::Narrowed { dwords: 1, .. }), "{:?}", host(nan, 0xFE00));
        }
        assert!(matches!(host(0x7C00, 0xFE00), Verdict::Differs { total: 1, .. }), "an infinity is no NaN");
        assert!(matches!(host(0xFE00, 0x7E00), Verdict::Differs { total: 1, .. }), "dword 1 no narrowing's");
    }

    /// NaN operands as the RX 7900 XTX takes them, with IEEE mode off as D3D runs programs: a
    /// signalling NaN through arithmetic as it is (5a8a378f CS_SqrtOperation's `v_sqrt_f16` of
    /// 0xFC7E), of the other type converted, quieted only by a narrowing, and `v_sub_f32` adding
    /// its subtrahend negated, a NaN's sign too (smh_sim CS_InitSimBuffer's halves of 0xFEF4); a
    /// maximum takes the other operand. The card's results are the reference's to the bit.
    #[test]
    fn nan_operands_give_the_cards_nans() {
        use crate::interp::tests::{k, v, vop1, vop2, vop3, vop3p};
        // v1..v4 = s0..s3; the results v10..v19 to dwords 0 to 9.
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend((0..4).map(|i| vop1("v_mov_b32", i + 1, i)).chain((10..20).map(|r| vop1("v_mov_b32", r, k(0)))));
        code.extend([vop1("v_cvt_f32_f16", 10, v(1)), vop1("v_sqrt_f16", 11, v(1)), vop2("v_add_f16", 12, v(1), 3)]);
        code.extend(vop3p("v_pk_mul_f16", 13, [v(1), v(3), 0], 0, 3, [0, 0]));
        code.extend(vop3p("v_fma_mix_f32", 14, [v(3), v(4), v(4)], 2, 6, [0, 0]));
        code.extend([vop2("v_sub_f32", 15, v(3), 2), vop1("v_cvt_f16_f32", 16, v(2))]);
        code.extend(vop3p("v_fma_mixlo_f16", 17, [v(2), v(3), k(0)], 0, 0, [0, 0]));
        code.extend(vop3p("v_fma_mixlo_f16", 18, [v(1), v(3), k(0)], 0, 3, [0, 0]));
        code.extend(vop3("v_max_f32", 19, [v(2), v(3), 0]));
        code.push(S_WAITCNT_LGKM0);
        code.extend((0..10).flat_map(|i| buffer_store_dword(10 + i, 8, 4 * i as u16)));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        // Two signalling f16 NaNs, a signalling f32 NaN, two f16 1.0s (an f32 near 0.0078), and an
        // f16 -1.95 over a signalling NaN.
        w.constants[0].1[..4].copy_from_slice(&[0x7CF4_FC7E, 0x7F9E_8000, 0x3C00_3C00, 0xBFCE_7CF4]);
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let dwords = |b: &[u8]| b[..40].chunks(4).map(|d| u32::from_le_bytes(d.try_into().unwrap())).collect::<Vec<_>>();
        let want = [0xFF8F_C000, 0xFC7E, 0xFC7E, 0x7CF4_FC7E, 0x7F9E_8000, 0xFF9E_8000, 0x7EF4, 0x7EF4, 0xFE7E, 0x3C00_3C00];
        assert_eq!(dwords(&run_console(&native, &w).expect("reference").buffers[uav]), want);
        #[cfg(windows)]
        if let Ok(card) = shaders::emit::host::adapter(false) {
            let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(dwords(&host::run(&card, &translated(&native), &w).expect("card")[uav]), want, "the card");
        }
    }

    #[test]
    fn a_nan_of_two_nan_operands_may_be_either_and_of_one_only_its_own() {
        // As in smh_sim CS_InitSimBuffer: v5 = v1 - v2 of two NaNs, the console's v1, the
        // card's -v2 where its driver reorders it, narrowed to dword 0; v6 = 1 - v2 to dword 1.
        use crate::interp::tests::{k, v, vop1, vop2, vop3p};
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend((0..3).map(|i| vop1("v_mov_b32", i + 1, i)).chain([vop2("v_sub_f32", 5, v(1), 2), vop2("v_sub_f32", 6, v(3), 2)]));
        code.extend((7..9).map(|r| vop1("v_mov_b32", r, k(0))));
        code.extend([vop3p("v_fma_mixlo_f16", 7, [v(5), v(3), k(0)], 0, 0, [0, 0]), vop3p("v_fma_mixlo_f16", 8, [v(6), v(3), k(0)], 0, 0, [0, 0])].concat());
        code.push(S_WAITCNT_LGKM0);
        code.extend([buffer_store_dword(7, 8, 0), buffer_store_dword(8, 8, 4)].concat());
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        w.constants[0].1[..3].copy_from_slice(&[0x7FAA_8000, 0x7FAA_8000, 1.0f32.to_bits()]);
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        assert_eq!(c.buffers[uav][..8], [0x54, 0x7F, 0, 0, 0x54, 0xFF, 0, 0]);
        let runs = vec![(w, Ok(c))];
        let host = |d0: u32, d1: u32| {
            let mut b = owned(&runs[0].1.as_ref().unwrap().buffers);
            b[uav][..8].copy_from_slice(&[d0.to_le_bytes(), d1.to_le_bytes()].concat());
            judge_runs(&runs, move |_| Ok(vec![b.clone()]), |_| Default::default(), Tolerance::default())
        };
        assert!(matches!(host(0xFF54, 0xFF54), Verdict::NanPick { dwords: 1, .. }), "{:?}", host(0xFF54, 0xFF54));
        assert!(matches!(host(0x7F54, 0x7F54), Verdict::Differs { total: 1, .. }), "one NaN operand");
    }

    #[test]
    fn dwords_a_uniform_nudge_cancels_or_loses_are_found_by_nudges_of_each_sites_own_where_they_would_differ() {
        // As in CSComputeRope, v5 = rsq(s0) - rsq(s0): both nudged alike
        // cancel. As in CSComputeCable, v7 = s2 + sin(s1) near a whole
        // turn: the sum takes the sine's last places away.
        use crate::interp::tests::{v, vop1, vop2};
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1("v_mov_b32", 1, 0), vop1("v_mov_b32", 2, 1), vop1("v_rsq_f32", 3, v(1)), vop1("v_rsq_f32", 4, v(1))]);
        code.extend([vop2("v_sub_f32", 5, v(3), 4), vop1("v_sin_f32", 6, v(2)), vop2("v_add_f32", 7, 2, 6)]);
        code.push(S_WAITCNT_LGKM0);
        code.extend([buffer_store_dword(5, 8, 0), buffer_store_dword(7, 8, 4)].concat());
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let shader = translated(&native);
        let shape = shape(&native, &shader).expect("shape");
        let mut w = world(&native, &shape, 1);
        w.constants[0].1[..3].copy_from_slice(&[2.0, 1.0 - 2f32.powi(-10), -8.0].map(f32::to_bits));
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        assert_eq!(c.approximate, Some(Vec::new()), "neither by a nudge of every site alike");
        let prepared = Prepared { native, shader, shape, runs: vec![(w, Ok(c))] };
        assert_eq!(prepared.widened(&prepared.runs[0].0).0, [(uav, 0), (uav, 1)]);
        // A host whose square roots and sine round otherwise: within the
        // tolerance there, where the reference looks harder.
        let host = |_: &World| {
            let mut b = owned(&prepared.runs[0].1.as_ref().unwrap().buffers);
            let sum = u32::from_le_bytes(b[uav][4..8].try_into().unwrap());
            b[uav][..8].copy_from_slice(&[0x3380_0000u32.to_le_bytes(), (sum + 3).to_le_bytes()].concat());
            Ok(vec![b])
        };
        let v = judge_runs(&prepared.runs, host, |_| Default::default(), Tolerance::default());
        assert!(matches!(v, Verdict::Differs { total: 2, .. }), "{v:?}");
        let v = judge_runs(&prepared.runs, host, |w| prepared.widened(w), Tolerance::default());
        assert!(matches!(v, Verdict::Equal { approximate: 2, .. }), "{v:?}");
    }

    #[test]
    fn wide_nudges_unfuse_the_multiply_adds_too_and_leave_exact_results_alone() {
        // v4 = rsq(s0) * s1 + s2 fused, as in ptfx_VS_aba1527f: no nudge of
        // the root moves it, but a host that does not fuse rounds the
        // product first, where a root a unit lower moves the sum. v5 =
        // rcp(s3): 16's is exact, as the hardware's, so no nudge moves it
        // (which would hide the root's in a sum of both).
        use crate::interp::tests::{v, vop1};
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1("v_mov_b32", 1, 0), vop1("v_rsq_f32", 3, v(1)), vop1("v_rcp_f32", 5, 3)]);
        code.extend(vop3(0x14B, 4, vgpr(3), sgpr(1), sgpr(2)));
        code.push(S_WAITCNT_LGKM0);
        code.extend([buffer_store_dword(4, 8, 0), buffer_store_dword(5, 8, 4)].concat());
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let shader = translated(&native);
        let shape = shape(&native, &shader).expect("shape");
        let mut w = world(&native, &shape, 1);
        w.constants[0].1[..4].copy_from_slice(&[5f32, 3.75, 4.0, 16.0].map(f32::to_bits));
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        let dword = |b: &[Arc<Vec<u8>>], i: usize| u32::from_le_bytes(b[uav][4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!((dword(&c.buffers, 0), dword(&c.buffers, 1)), (0x40B5_AA67, 0.0625f32.to_bits()));
        assert_eq!(c.approximate, Some(Vec::new()));
        let prepared = Prepared { native, shader, shape, runs: vec![(w, Ok(c))] };
        assert_eq!(prepared.widened(&prepared.runs[0].0).0, [(uav, 0)]);
        // That host: within the tolerance there, where the reference looks harder.
        let host = |_: &World| {
            let mut b = owned(&prepared.runs[0].1.as_ref().unwrap().buffers);
            b[uav][..4].copy_from_slice(&0x40B5_AA66u32.to_le_bytes());
            Ok(vec![b])
        };
        let v = judge_runs(&prepared.runs, host, |_| Default::default(), Tolerance::default());
        assert!(matches!(v, Verdict::Differs { total: 1, .. }), "{v:?}");
        let v = judge_runs(&prepared.runs, host, |w| prepared.widened(w), Tolerance::default());
        assert!(matches!(v, Verdict::Equal { approximate: 1, .. }), "{v:?}");
    }

    #[test]
    fn a_dword_of_a_sine_within_the_hardwares_error_is_within_approximations() {
        // As in 6e750a37 vs_stars: fract(sin(s0) × s1), a hash of a sine, to dword 0. The
        // host's sine is within 2^-22 of the exact one, eight units at 0.31; a host's three
        // units up moves the hash far past the tolerance, but between the runs nudged 2^-22
        // either way; nine units up is past them.
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1(0x001, 1, sgpr(0)), vop1(0x035, 3, vgpr(1)), vop2(0x08, 4, sgpr(1), 3), vop1(0x020, 5, vgpr(4)), S_WAITCNT_LGKM0]);
        code.extend(buffer_store_dword(5, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        w.constants[0].1[..2].copy_from_slice(&[0.05f32, 43758.55].map(f32::to_bits));
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        let sine = (f64::from(0.05f32) * std::f64::consts::TAU).sin() as f32;
        let hash = |up: i32| {
            let x = f32::from_bits(sine.to_bits().wrapping_add_signed(up)) * 43758.55;
            (x - x.floor()).to_bits()
        };
        assert_eq!(u32::from_le_bytes(c.buffers[uav][..4].try_into().unwrap()), hash(0));
        assert!(hash(-8) < hash(3) && hash(3) < hash(8) && hash(8) < hash(9), "no wrap");
        let runs = vec![(w, Ok(c))];
        let host = |up: i32| {
            let mut b = owned(&runs[0].1.as_ref().unwrap().buffers);
            b[uav][..4].copy_from_slice(&hash(up).to_le_bytes());
            judge_runs(&runs, move |_| Ok(vec![b.clone()]), |_| Default::default(), Tolerance::default())
        };
        assert!(!same(hash(0), hash(3), Tolerance::default()));
        assert!(matches!(host(3), Verdict::Equal { approximate: 1, .. }), "{:?}", host(3));
        assert!(matches!(host(9), Verdict::Differs { total: 1, .. }), "{:?}", host(9));
    }

    #[test]
    fn a_dword_may_be_a_wide_nudged_runs_where_the_reference_looks_harder() {
        // As in 0a7786db (a 3D image's dword a thousand units off, among the
        // values runs that nudge each site its own way give):
        // v6 = (rsq(s0) - rsq(s0)) * s1, where nudges alike cancel and roots a
        // unit apart are far past the tolerance.
        use crate::interp::tests::{v, vop1, vop2};
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1("v_mov_b32", 1, 0), vop1("v_rsq_f32", 3, v(1)), vop1("v_rsq_f32", 4, v(1))]);
        code.extend([vop2("v_sub_f32", 5, v(3), 4), vop2("v_mul_f32", 6, 1, 5), S_WAITCNT_LGKM0]);
        code.extend(buffer_store_dword(6, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let shader = translated(&native);
        let shape = shape(&native, &shader).expect("shape");
        let mut w = world(&native, &shape, 1);
        w.constants[0].1[..2].copy_from_slice(&[2f32.to_bits(), 2f32.powi(20).to_bits()]);
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        assert_eq!(c.approximate, Some(Vec::new()));
        let prepared = Prepared { native, shader, shape, runs: vec![(w, Ok(c))] };
        let (wide, nudged, _) = prepared.widened(&prepared.runs[0].0);
        assert_eq!(wide, [(uav, 0)]);
        assert!(nudged.iter().any(|n| n[uav][..4] == 0.125f32.to_le_bytes()));
        let host = |_: &World| {
            let mut b = owned(&prepared.runs[0].1.as_ref().unwrap().buffers);
            b[uav][..4].copy_from_slice(&0.125f32.to_le_bytes());
            Ok(vec![b])
        };
        let v = judge_runs(&prepared.runs, host, |w| prepared.widened(w), Tolerance::default());
        assert!(matches!(v, Verdict::Equal { approximate: 1, .. }), "{v:?}");
    }

    #[test]
    fn a_dword_of_products_a_host_may_regroup_is_regrouped_within_a_few_units() {
        // As in a1f08b8b PS_BrightPass: s2 × (s1 × x) and s2 × (s1 × y), which
        // a card takes as (s2 × s1) × x and (s2 × s1) × y, a unit off.
        use crate::interp::tests::{v, vop1, vop2};
        let program = |both: bool| {
            let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
            code.extend([vop1("v_mov_b32", 1, 0), vop2("v_mul_f32", 2, 1, 1), vop2("v_mul_f32", 3, 2, 2)]);
            code.extend([vop1("v_mov_b32", 4, 3), vop2("v_mul_f32", 5, 1, 4), if both { vop2("v_mul_f32", 6, 2, 5) } else { vop1("v_mov_b32", 6, v(5)) }, S_WAITCNT_LGKM0]);
            code.extend(buffer_store_dword(3, 8, 0));
            code.extend(buffer_store_dword(6, 8, 4));
            table_program(&code, &[(0, ResourceType::Uav, 1)], &[0])
        };
        // a chain that shares no factor with another is the console's
        assert_eq!(crate::interp::regroupable(&program(false)), [] as [usize; 0]);
        let native = program(true);
        assert_eq!(crate::interp::regroupable(&native), [20, 32]);
        let shader = translated(&native);
        let shape = shape(&native, &shader).expect("shape");
        let mut w = world(&native, &shape, 1);
        w.constants[0].1[..4].copy_from_slice(&[0.7f32, 1.3, 1.9, 1.1].map(f32::to_bits));
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        assert_eq!(c.regrouped, []);
        let prepared = Prepared { native, shader, shape, runs: vec![(w, Ok(c))] };
        assert_eq!(prepared.widened(&prepared.runs[0].0).2, [(uav, 0), (uav, 1)]);
        let host = |up: u32| {
            let mut b = owned(&prepared.runs[0].1.as_ref().unwrap().buffers);
            let x = u32::from_le_bytes(b[uav][..4].try_into().unwrap());
            b[uav][..4].copy_from_slice(&(x + up).to_le_bytes());
            Ok(vec![b])
        };
        let v = judge_runs(&prepared.runs, |_| host(1), |w| prepared.widened(w), Tolerance::default());
        assert!(matches!(v, Verdict::Regrouped { dwords: 1, .. }), "{v:?}");
        let v = judge_runs(&prepared.runs, |_| host(5), |w| prepared.widened(w), Tolerance::default());
        assert!(matches!(v, Verdict::Differs { total: 1, .. }), "{v:?}");
    }

    #[test]
    fn a_dword_the_unfused_run_puts_beyond_the_tolerance_is_fusion_sensitive() {
        // As in 0a7786db CS_BakeACESWithGamutCompressLUT: s2 × fma(s0, s1, -(s0 × s1)), the
        // product's rounding error (0 unfused) scaled up, and s0 × s1 itself.
        use crate::interp::tests::{v, vop1, vop2};
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1("v_mov_b32", 2, 1), vop2("v_mul_f32", 1, 0, 2), vop2("v_sub_f32", 3, 128, 1), vop2("v_fmac_f32", 3, 0, 2)]);
        code.extend([vop2("v_mul_f32", 4, 2, 3), S_WAITCNT_LGKM0]);
        code.extend(buffer_store_dword(4, 8, 0));
        code.extend(buffer_store_dword(1, 8, 4));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        w.constants[0].1[..3].copy_from_slice(&[1.1f32, 1.3, 2f32.powi(30)].map(f32::to_bits));
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        let dword = |b: &[u8], i: usize| f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        assert_ne!(dword(&c.buffers[uav], 0), 0.0);
        assert_eq!(c.unfused.as_ref().map(|u| dword(&u[uav], 0)), Some(0.0));
        let runs = vec![(w, Ok(c))];
        // The host's dword 0, and dword 1 a unit up or not.
        let host = |x: f32, up: u32| {
            let mut b = owned(&runs[0].1.as_ref().unwrap().buffers);
            b[uav][..4].copy_from_slice(&x.to_le_bytes());
            let p = u32::from_le_bytes(b[uav][4..8].try_into().unwrap()) + up;
            b[uav][4..8].copy_from_slice(&p.to_le_bytes());
            judge_runs(&runs, move |_| Ok(vec![b.clone()]), |_| Default::default(), Tolerance::default())
        };
        assert!(matches!(host(0.0, 0), Verdict::Unfused { dwords: 1, .. }), "{:?}", host(0.0, 0));
        assert!(matches!(host(3.0, 0), Verdict::FusionSensitive { dwords: 1, .. }), "{:?}", host(3.0, 0));
        // Every other dword is still judged.
        assert!(matches!(host(3.0, 1), Verdict::Differs { total: 1, .. }), "{:?}", host(3.0, 1));
    }

    #[test]
    fn an_exact_approximate_result_is_not_nudged() {
        // As in 103169cc CS_GatherCubeFar: s2 × ((1 - 2^s0) + (1 - 2^s1)), s0
        // tiny (2^s0 1 - 2^-24, a card's 1, a unit up) and s1 0 or tiny
        // (2^s1 1, or just under 1 + 2^-24, rounded to 1, seed 3: 1 on a card too): the
        // card's 0 is a run's with the first nudged up only.
        use crate::interp::tests::{v, vop1, vop2};
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1("v_exp_f32", 1, 0), vop1("v_exp_f32", 2, 1), vop2("v_sub_f32", 1, 242, 1), vop2("v_sub_f32", 2, 242, 2)]);
        code.extend([vop2("v_add_f32", 3, v(1), 2), vop2("v_mul_f32", 4, 2, 3), S_WAITCNT_LGKM0]);
        code.extend(buffer_store_dword(4, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        for s1 in [0.0, 8e-8] {
            let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
            w.constants[0].1[..3].copy_from_slice(&[-7e-8f32, s1, 2f32.powi(30)].map(f32::to_bits));
            let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
            let c = run_console(&native, &w).expect("reference");
            assert_eq!(c.buffers[uav][..4], 64f32.to_le_bytes());
            let runs = vec![(w, Ok(c))];
            let mut b = owned(&runs[0].1.as_ref().unwrap().buffers);
            b[uav][..4].copy_from_slice(&0f32.to_le_bytes());
            let v = judge_runs(&runs, move |_| Ok(vec![b.clone()]), |_| Default::default(), Tolerance::default());
            assert!(matches!(v, Verdict::Equal { approximate: 1, .. }), "s1 {s1}: {v:?}");
        }
    }

    #[test]
    fn a_dword_a_nudge_moves_past_a_step_may_be_the_nudged_runs() {
        // As in depth_pyramid's CS_InitDepthPyramidWithCpuOcclusion4x3
        // (142dd782): a loop's first texel u32(4 * (3 * rcp(6))), 2 with
        // the reciprocal rounded to nearest, 1 with a card's, a unit low.
        use crate::interp::tests::{v, vop1, vop2};
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1("v_rcp_f32", 1, 0), vop2("v_mul_f32", 2, 1, 1), vop2("v_mul_f32", 3, 2, 2), vop1("v_cvt_u32_f32", 4, v(3))]);
        code.push(S_WAITCNT_LGKM0);
        code.extend(buffer_store_dword(4, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        w.constants[0].1[..3].copy_from_slice(&[6f32, 3.0, 4.0].map(f32::to_bits));
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        assert_eq!((c.buffers[uav][..4].to_vec(), c.approximate.clone()), (2u32.to_le_bytes().to_vec(), Some(vec![(uav, 0)])));
        // A nudged run's buffer that is the first run's shares its bytes.
        assert!(c.nudged.iter().flatten().zip(c.buffers.iter().cycle()).all(|(n, b)| n != b || Arc::ptr_eq(n, b)));
        assert!(c.nudged.iter().any(|n| Arc::ptr_eq(&n[uav], &c.buffers[uav])), "{} nudged runs", c.nudged.len());
        let runs = vec![(w, Ok(c))];
        let host = |x: u32| {
            let mut b = owned(&runs[0].1.as_ref().unwrap().buffers);
            b[uav][..4].copy_from_slice(&x.to_le_bytes());
            judge_runs(&runs, move |_| Ok(vec![b.clone()]), |_| Default::default(), Tolerance::default())
        };
        assert!(matches!(host(1), Verdict::Equal { approximate: 1, .. }), "{:?}", host(1));
        assert!(matches!(host(3), Verdict::Differs { total: 1, .. }), "{:?}", host(3));
    }

    #[test]
    fn a_dword_one_sites_nudge_alone_moves_past_a_step_may_be_the_nudged_runs() {
        // As in 58ec3b27 PS_TiledWeathering (an octahedral normal's u32(2047.5 x + 2047.5),
        // 1343 exactly where a card's reciprocal square root of 0.99999988 is 1, a unit
        // below the reference's): v6 = u32(64 + 2^20 (rcp(s0) - s2) + 2^50 (rcp(s1) - s3)^2),
        // s2 and s3 the reference's reciprocals. A unit down at the first site alone, 63;
        // a unit either way at both, 64 or 65.
        use crate::interp::tests::{v, vop1, vop2, LIT};
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1("v_rcp_f32", 1, 0), vop1("v_rcp_f32", 2, 1), vop2("v_subrev_f32", 3, 2, 1), vop2("v_subrev_f32", 4, 3, 2)]);
        code.extend([vop2("v_mul_f32", 4, v(4), 4), vop1("v_mov_b32", 5, LIT), 64f32.to_bits()]);
        code.extend([vop2("v_fmac_f32", 5, LIT, 3), 2f32.powi(20).to_bits(), vop2("v_fmac_f32", 5, LIT, 4), 2f32.powi(50).to_bits()]);
        code.extend([vop1("v_cvt_u32_f32", 6, v(5)), S_WAITCNT_LGKM0]);
        code.extend(buffer_store_dword(6, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let shader = translated(&native);
        let shape = shape(&native, &shader).expect("shape");
        let mut w = world(&native, &shape, 1);
        let third = (1.0 / 3.0f64) as f32;
        w.constants[0].1[..4].copy_from_slice(&[3.0, 3.0, third, third].map(f32::to_bits));
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        assert_eq!(c.buffers[uav][..4], 64u32.to_le_bytes());
        let prepared = Prepared { native, shader, shape, runs: vec![(w, Ok(c))] };
        let host = |_: &World| {
            let mut b = owned(&prepared.runs[0].1.as_ref().unwrap().buffers);
            b[uav][..4].copy_from_slice(&63u32.to_le_bytes());
            Ok(vec![b])
        };
        let v = judge_runs(&prepared.runs, host, |w| prepared.widened(w), Tolerance::default());
        assert!(matches!(v, Verdict::Equal { approximate: 1, .. }), "{v:?}");
    }

    /// Each group appends its x id to a list through the slot an atomic
    /// add on the counter at dword 0 hands it (dword 1 on).
    fn append_program() -> NativeProgram {
        let mut add = mubuf(0x32, 0, 0, 8, false, 0);
        add[0] |= 1 << 14; // glc: returns what it found
        let mut store = mubuf(0x1C, 7, 1, 8, false, 4);
        store[0] |= 1 << 12; // offen
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([S_WAITCNT_LGKM0, vop1(0x001, 0, ONE)]);
        code.extend(add);
        // v1 = (v0 & 7) << 2
        code.extend([S_WAITCNT_VM0, vop2(0x1B, 1, 135, 0), vop2(0x1A, 1, 130, 1)]);
        code.extend(store);
        let mut native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 7, threads: [1, 1, 1] });
        native.code.splice(0..0, vop1(0x001, 7, sgpr(5)).to_le_bytes());
        native
    }

    #[test]
    fn the_plain_run_takes_plain_the_products_the_translation_does() {
        // As in 0a5d4f90: products of 0 and a NaN in one dword, of a square root's and of a
        // product (1 times the root, plain: 1 is a finite number away from zero). The
        // translation tests the zeros of both, a factor it shows finite: the plain run is the
        // console's.
        use crate::interp::tests::{v, vop1, vop2};
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1("v_sqrt_f32", 1, 243), vop2("v_mul_legacy_f32", 2, 128, 1), vop2("v_mul_legacy_f32", 3, 242, 1)]);
        code.extend([vop2("v_mul_legacy_f32", 4, 128, 3), vop2("v_cvt_pkrtz_f16_f32", 5, v(2), 4), S_WAITCNT_LGKM0]);
        code.extend(buffer_store_dword(5, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        let at = |b: &[Arc<Vec<u8>>]| u32::from_le_bytes(b[uav][..4].try_into().unwrap());
        // So no plain product meets a zero and a NaN, and the host's NaN differs, as no product.
        assert_eq!((at(&c.buffers), c.plain.as_deref().map(at), c.met), (0, None, None));
        let runs = vec![(w, Ok(c))];
        let mut host = owned(&runs[0].1.as_ref().unwrap().buffers);
        host[uav][..4].copy_from_slice(&0xFE00_0000u32.to_le_bytes());
        let v = judge_runs(&runs, move |_| Ok(vec![host.clone()]), |_| Default::default(), Tolerance::default());
        assert!(matches!(&v, Verdict::Differs { labels, .. } if !labels[uav].contains("legacy product")), "{v:?}");
    }

    /// A world whose loop the translation cuts short (the reference's [`interp::Error::Cut`])
    /// makes the verdict loop-cut, its loop and passes said, where no other world differs
    /// (or none is left), and leaves it to another world that differs.
    #[test]
    fn a_world_whose_loop_the_translation_cuts_is_loop_cut_unless_another_differs() {
        let native = append_program();
        let w = world(&native, &shape(&native, &translated(&native)).unwrap(), 1);
        let c = run_console(&native, &w).unwrap();
        let cut = (World { seed: 2, ..w.clone() }, Err(interp_error(interp::Error::Cut { offset: 0x40, limit: 128, passes: 300 })));
        let judged = |runs: &Referenced, host: Vec<Vec<u8>>| judge_runs(runs, move |_| Ok(vec![host.clone()]), |_| Default::default(), Tolerance::default());
        let mut off = owned(&c.buffers);
        let (k, i) = c.appended[0];
        off[k][4 * i..4 * i + 4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        let both = vec![(w.clone(), Ok(c.clone())), cut.clone()];
        let v = judged(&both, owned(&c.buffers));
        assert!(matches!(&v, Verdict::LoopCut { seeds: 1, dropped: 0, cut: 1, seed: 2, what } if what.contains("0x40 300 times")), "{v:?}");
        assert!(matches!(judged(&vec![cut], off.clone()), Verdict::LoopCut { seeds: 0, cut: 1, .. }));
        assert!(matches!(judged(&both, off), Verdict::Differs { seed: 1, .. }));
    }

    /// Appended slots holding values the reference approximates (a sample's, or an index made
    /// of one, as GpuParticleUpdate CS_DrawBatch's records), or one another run makes (a half
    /// narrowed): a host's in another order, a unit off or that run's, is the console's multiset.
    #[test]
    fn appended_values_the_console_approximates_match_as_a_multiset_within_the_tolerance() {
        let native = append_program();
        let mut w = world(&native, &shape(&native, &translated(&native)).unwrap(), 1);
        w.groups = [3, 1, 1];
        let uav = w.views[0].buffer;
        let c = run_console(&native, &w).unwrap();
        let slots = c.appended.clone();
        assert_eq!(slots.len(), 3);
        let put = |b: &[Arc<Vec<u8>>], values: [u32; 3]| {
            let mut b = owned(b);
            for (&(_, i), x) in slots.iter().zip(values) {
                b[uav][i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
            }
            b
        };
        let one = 1f32.to_bits();
        // floats a unit off; an index a nudged run makes 13 where the console's is 10; of
        // values the reference does not approximate, a half the narrowed run makes 0x3603
        let cases = [
            ([one, 2f32.to_bits(), 3f32.to_bits()], None, None, [3f32.to_bits(), one + 1, 2f32.to_bits()]),
            ([10, 12, 50], Some([13, 12, 50]), None, [50, 13, 12]),
            ([0x3604, 12, 50], None, Some([0x3603, 12, 50]), [50, 0x3603, 12]),
        ];
        for (console, nudged, narrowed, host) in cases {
            let mut c = c.clone();
            let run = |b: Option<[u32; 3]>| b.map(|n| put(&c.buffers, n).into_iter().map(Arc::new).collect()).into_iter().collect();
            (c.nudged, c.narrowed) = (run(nudged), run(narrowed));
            c.buffers = put(&c.buffers, console).into_iter().map(Arc::new).collect();
            c.approximate = Some(if narrowed.is_some() { Vec::new() } else { slots.clone() });
            let host = put(&c.buffers, host);
            let runs = vec![(w.clone(), Ok(c))];
            let v = judge_runs(&runs, move |_| Ok(vec![host.clone()]), |_| Default::default(), Tolerance::default());
            assert!(matches!(v, Verdict::AppendOrder { dwords: 3, .. }), "{console:x?}: {v:?}");
        }
    }

    /// [`the_plain_run_takes_plain_the_products_the_translation_does`]'s product taken plain
    /// clamped (TL_PS 42ad1e50's at 0xdd0): the host's saturate makes 0 × NaN the console's 0,
    /// so no product met one.
    #[test]
    fn a_clamped_plain_product_of_a_zero_and_a_nan_meets_nothing() {
        use crate::interp::tests::{v, vop1, vop2, vop3};
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1("v_sqrt_f32", 1, 243), vop2("v_mul_legacy_f32", 3, 242, 1)]);
        let [mul, operands] = vop3("v_mul_legacy_f32", 4, [128, v(3), 0]);
        code.extend([mul | 1 << 15, operands, S_WAITCNT_LGKM0]);
        code.extend(buffer_store_dword(4, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        let c = run_console(&native, &w).expect("reference");
        assert_eq!(c.met, None);
    }

    #[test]
    fn a_slot_the_rotated_order_fills_alike_is_still_an_appended_one() {
        // Groups 0, 1, 2 append 0, 0, 1 (their x id halved): rotated, the first slot holds 0
        // again; reversed, 1.
        let mut native = append_program();
        native.code.splice(4..4, vop2(0x16, 7, ONE, 7).to_le_bytes());
        let mut w = world(&native, &shape(&native, &translated(&native)).unwrap(), 1);
        w.groups = [3, 1, 1];
        let uav = w.views[0].buffer;
        let c = run_console(&native, &w).unwrap();
        let count = u32::from_le_bytes(w.buffers[uav].bytes[..4].try_into().unwrap());
        let mut slots: Vec<_> = (0..3).map(|g| (uav, 1 + (count.wrapping_add(g) & 7) as usize)).collect();
        slots.sort_unstable();
        assert_eq!(c.appended, slots);
    }

    #[test]
    fn what_atomics_hand_out_in_the_order_groups_run_is_compared_as_a_multiset() {
        let native = append_program();
        let shader = translated(&native);
        let shape = shape(&native, &shader).unwrap();
        let mut w = world(&native, &shape, 1);
        w.groups = [3, 1, 1];
        let uav = w.views[0].buffer;
        let c = run_console(&native, &w).unwrap();
        let count = u32::from_le_bytes(w.buffers[uav].bytes[..4].try_into().unwrap());
        let mut slots: Vec<_> = (0..3).map(|g| (uav, 1 + (count.wrapping_add(g) & 7) as usize)).collect();
        slots.sort_unstable();
        assert_eq!(c.appended, slots, "every slot another group's when they run in another order");
        let prepared = Prepared { native, shader, shape, runs: vec![(w, Ok(c))] };
        let console = owned(&prepared.runs[0].1.as_ref().unwrap().buffers);
        let with = |ids: [u32; 3]| {
            let mut b = console.clone();
            for (&(_, i), id) in slots.iter().zip(ids) {
                b[uav][i * 4..i * 4 + 4].copy_from_slice(&id.to_le_bytes());
            }
            b
        };
        let id = |i: usize| u32::from_le_bytes(console[uav][i * 4..i * 4 + 4].try_into().unwrap());
        let [x, y, z] = [0, 1, 2].map(|k| id(slots[k].1));
        let judged = |runs: Vec<Vec<Vec<u8>>>| judge_runs(&prepared.runs, |_| Ok(runs.clone()), |_| Default::default(), Tolerance::default());
        let v = judged(vec![with([z, x, y])]);
        assert!(matches!(v, Verdict::AppendOrder { dwords: 3, .. }), "{v:?}");
        // Host runs that append in orders of their own: not nondeterministic.
        let v = judged(vec![console.clone(), with([y, z, x])]);
        assert!(matches!(v, Verdict::Equal { noisy: 3, .. }), "{v:?}");
        // But a slot no group's.
        let v = judged(vec![with([z, x, x])]);
        assert!(matches!(v, Verdict::Differs { .. }), "{v:?}");
    }

    #[test]
    fn slots_that_hold_other_values_when_the_groups_run_in_another_order_are_raced() {
        // Nine groups append to a list of eight places: the ninth overwrites
        // the first's, so which ids the list shows hangs on the order, as an
        // image's bounds keep part of f41a9e99's.
        let native = append_program();
        let mut w = world(&native, &shape(&native, &translated(&native)).unwrap(), 1);
        w.groups = [9, 1, 1];
        let uav = w.views[0].buffer;
        let c = run_console(&native, &w).unwrap();
        let places: Vec<_> = (1..9).map(|i| (uav, i)).collect();
        assert_eq!((c.appended.len(), places.iter().all(|d| c.raced.contains(d))), (0, true), "{:?}", c.raced);
    }

    #[cfg(windows)]
    #[test]
    fn appended_lists_run_on_warp_then_the_card_are_the_references_in_some_order() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let native = append_program();
        let shader = translated(&native);
        let shape = shape(&native, &shader).unwrap();
        let runs = reference_runs(&[1, 2, 3], |seed| world(&native, &shape, seed), |w| run_console(&native, w));
        for warp in [true, false] {
            let Ok(h) = shaders::emit::host::adapter(warp) else { continue };
            let v = judge_runs(&runs, |w| host::run(&h, &shader, w).map(|b| vec![b]), |_| Default::default(), Tolerance::default());
            assert!(matches!(v, Verdict::Equal { .. } | Verdict::AppendOrder { .. }), "warp {warp}: {v:?}");
        }
    }

    #[test]
    fn the_verdict_names_the_first_mismatch_and_host_runs_that_disagree() {
        let native = sum_program(false);
        let shape = shape(&native, &translated(&native)).unwrap();
        let make = |seed| world(&native, &shape, seed);
        let host = |w: &World| Ok(vec![by_hand(w, false), by_hand(w, false)]);
        let v = judge(&[1, 2], make, |w| Ok(by_hand(w, false).into()), host, Tolerance::default());
        assert_eq!(v, Verdict::Equal { seeds: 2, dropped: 0, approximate: 0, noisy: 0, raced: 0, written: 2, console: 2 });
        let v = judge(&[1, 2], make, |w| Ok(by_hand(w, true).into()), host, Tolerance::default());
        let Verdict::Differs { seed: 1, mismatches, total: 1, .. } = v else { panic!("{v:?}") };
        let uav = make(1).views[0].buffer;
        assert_eq!((mismatches[0].buffer, mismatches[0].dword), (uav, 0));
        assert_eq!(mismatches[0].console, mismatches[0].host.wrapping_add(1));
        // Host runs that disagree there: not compared; a verdict of its own
        // but where the reference's result is not said either.
        let split = |w: &World| Ok(vec![by_hand(w, false), by_hand(w, true)]);
        let v = judge(&[1], make, |w| Ok(by_hand(w, true).into()), split, Tolerance::default());
        let Verdict::HostNondeterministic { seed: 1, mismatches, total: 1, .. } = v else { panic!("{v:?}") };
        assert_eq!((mismatches[0].buffer, mismatches[0].dword), (uav, 0));
        let raced = |w: &World| Ok(Console { raced: vec![(uav, 0)], ..by_hand(w, true).into() });
        let v = judge(&[1], make, raced, split, Tolerance::default());
        assert_eq!(v, Verdict::Equal { seeds: 1, dropped: 0, approximate: 0, noisy: 1, raced: 0, written: 1, console: 1 });
    }

    #[test]
    fn dwords_that_differ_only_in_the_signs_of_zeros_have_a_verdict_of_their_own() {
        for (a, b) in [(0x8000_0000, 0), (0x8000, 0), (0x8000_8000, 0), (0x3c00_8000, 0x3c00_0000), (0x8000_0000, 0x0000_8000)] {
            assert!(zero_signs(a, b) && zero_signs(b, a), "{a:#x} {b:#x}");
        }
        for (a, b) in [(0, 0), (0x8001_0000, 0x0001_0000), (0x8000_0000, 1), (0x8001, 1), (0x0000_8000, 0x0000_8001), (0x7fff_ffff, 0xffff_ffff)] {
            assert!(!zero_signs(a, b), "{a:#x} {b:#x}");
        }
        let native = sum_program(false);
        let shape = shape(&native, &translated(&native)).unwrap();
        let make = |seed| world(&native, &shape, seed);
        let uav = make(1).views[0].buffer;
        // The sum a zero, of either sign or with either half's flipped.
        let zero = |w: &World, sign: u32| {
            let mut out = by_hand(w, false);
            out[uav][..4].copy_from_slice(&sign.to_le_bytes());
            out
        };
        let host = |w: &World| Ok(vec![zero(w, if w.seed == 1 { 0x8000_0000 } else { 0x8000_8000 })]);
        let v = judge(&[1, 2], make, |w| Ok(zero(w, 0).into()), host, Tolerance::default());
        let Verdict::ZeroSigns { seed: 1, mismatches, total: 2, .. } = v else { panic!("{v:?}") };
        assert_eq!(mismatches, [Mismatch { buffer: uav, dword: 0, console: 0, host: 0x8000_0000 }]);
        // Another bit than a zero's sign: differs, in a dword of its own or in
        // one with a zero of the other sign.
        for host in [0x8000_8001, 0x0000_0001] {
            let v = judge(&[1], make, |w| Ok(zero(w, 0).into()), |w: &World| Ok(vec![zero(w, host)]), Tolerance::default());
            assert!(matches!(v, Verdict::Differs { total: 1, .. }), "{host:#x}: {v:?}");
        }
        let other = |w: &World| {
            let mut out = zero(w, 0x8000_0000);
            out[uav][7] ^= 0x40;
            Ok(vec![out])
        };
        let v = judge(&[1], make, |w| Ok(zero(w, 0).into()), other, Tolerance::default());
        let Verdict::Differs { mismatches, total: 1, .. } = v else { panic!("{v:?}") };
        assert_eq!(mismatches[0].dword, 1);
    }

    #[test]
    fn what_lds_no_lane_wrote_decides_is_not_compared() {
        use crate::interp::tests::ds;
        // The LDS dword at 4, never written, stored at 0; the one at 0 after
        // it is written, at 4.
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([vop1(0x001, 1, 132), vop1(0x001, 3, 255), 0x1234]);
        code.extend(ds("ds_read_b32", 2, 1, 0, 0, 0, 0));
        code.extend(ds("ds_write_b32", 0, 0, 3, 0, 0, 0));
        code.extend(ds("ds_read_b32", 4, 0, 0, 0, 0, 0));
        code.push(S_WAITCNT_LGKM0);
        code.extend(buffer_store_dword(2, 8, 0));
        code.extend(buffer_store_dword(4, 8, 4));
        let mut native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 15, threads: [1, 1, 1] });
        let shape = shape(&native, &translated(&native)).expect("shape");
        let w = world(&native, &shape, 1);
        let c = run_console(&native, &w).expect("console");
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        assert_eq!(c.buffers[uav][4..8], 0x1234u32.to_le_bytes());
        assert_eq!(c.raced, [(uav, 0)]);
    }

    #[test]
    fn a_place_lds_no_lane_wrote_decides_leaves_its_buffer_not_compared() {
        use crate::interp::tests::ds;
        // 7 stored at the dword the LDS dword at 4, never written, names (its bits 2-5):
        // with the hardware's bytes there, any dword of the buffer.
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.push(vop1(0x001, 1, 132));
        code.extend(ds("ds_read_b32", 2, 1, 0, 0, 0, 0));
        code.push(S_WAITCNT_LGKM0);
        code.extend([vop2(0x1B, 3, 255, 2), 0x3C, vop1(0x001, 4, 135)]);
        let mut store = mubuf(0x1C, 4, 3, 8, false, 0);
        store[0] |= 1 << 12;
        code.extend(store);
        let mut native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 15, threads: [1, 1, 1] });
        let shape = shape(&native, &translated(&native)).expect("shape");
        let w = world(&native, &shape, 1);
        let c = run_console(&native, &w).expect("console");
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let all: Vec<_> = (0..w.buffers[uav].bytes.len() / 4).map(|i| (uav, i)).collect();
        assert_eq!(c.raced, all);
    }

    #[test]
    fn what_lds_no_lane_wrote_decides_through_a_clamp_is_not_compared() {
        use crate::interp::tests::ds;
        // The LDS dword at 4, never written, its min with 0 stored at 0: a
        // positive fill keeps the 0.
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.push(vop1(0x001, 1, 132));
        code.extend(ds("ds_read_b32", 2, 1, 0, 0, 0, 0));
        code.push(S_WAITCNT_LGKM0);
        code.push(vop2(0x11, 2, 128, 2));
        code.extend(buffer_store_dword(2, 8, 0));
        let mut native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 15, threads: [1, 1, 1] });
        let shape = shape(&native, &translated(&native)).expect("shape");
        let w = world(&native, &shape, 1);
        let c = run_console(&native, &w).expect("console");
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        assert_eq!(c.raced, [(uav, 0)]);
    }

    #[test]
    fn what_a_lane_reads_of_a_byte_two_lanes_stored_is_not_compared() {
        // Lanes 0 and 1 store 1 and 2 to dword 1, then read it back and store it at dword 3:
        // which lane's store is last is not said, so dword 3 is raced along with dword 1.
        use crate::interp::tests::vop2;
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([S_WAITCNT_LGKM0, vop2("v_add_nc_u32", 2, 129, 0)]);
        code.extend(buffer_store_dword(2, 8, 4));
        code.extend(mubuf(BUFFER_LOAD_DWORD, 3, 0, 8, false, 4));
        code.push(S_WAITCNT_VM0);
        code.extend(buffer_store_dword(3, 8, 12));
        let mut native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [2, 1, 1] });
        let w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("console");
        assert_eq!(c.buffers[uav][12..16], 2u32.to_le_bytes());
        assert_eq!(c.raced, [(uav, 1), (uav, 3)]);
    }

    #[test]
    fn what_lds_no_lane_wrote_decides_through_a_range_is_not_compared() {
        use crate::interp::tests::ds;
        // The LDS dword at 4, never written, clamped to [0.5, 1], doubled and its
        // fraction stored at 0: 0 for a fill of 0, of 12 or of -1.5, not of 0.75.
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.push(vop1(0x001, 1, 132));
        code.extend(ds("ds_read_b32", 2, 1, 0, 0, 0, 0));
        code.push(S_WAITCNT_LGKM0);
        code.extend([vop2(0x10, 2, 240, 2), vop2(0x0F, 2, 242, 2), vop2(0x08, 2, 244, 2), vop1(0x020, 2, 258)]);
        code.extend(buffer_store_dword(2, 8, 0));
        let mut native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 15, threads: [1, 1, 1] });
        let shape = shape(&native, &translated(&native)).expect("shape");
        let w = world(&native, &shape, 1);
        let c = run_console(&native, &w).expect("console");
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        assert_eq!(c.raced, [(uav, 0)]);
    }

    #[test]
    fn seeds_the_reference_faults_in_are_dropped_and_no_write_is_no_coverage() {
        let native = sum_program(false);
        let shape = shape(&native, &translated(&native)).unwrap();
        let make = |seed| world(&native, &shape, seed);
        let host = |w: &World| Ok(vec![by_hand(w, false)]);
        let faults_in_1 = |w: &World| if w.seed == 1 { Err("console fault".to_owned()) } else { Ok(by_hand(w, false).into()) };
        let v = judge(&[1, 2], make, faults_in_1, host, Tolerance::default());
        assert_eq!(v, Verdict::Equal { seeds: 1, dropped: 1, approximate: 0, noisy: 0, raced: 0, written: 1, console: 1 });
        // The host runs no world the reference did not finish.
        let ran = std::cell::RefCell::new(Vec::new());
        let noting = |w: &World| {
            ran.borrow_mut().push(w.seed);
            Ok(vec![by_hand(w, false)])
        };
        judge(&[1, 2], make, faults_in_1, noting, Tolerance::default());
        assert_eq!(*ran.borrow(), [2]);
        let v = judge(&[1], make, faults_in_1, noting, Tolerance::default());
        assert_eq!(v, Verdict::Failed("seed 1: console fault (every seed)".to_owned()));
        assert_eq!(*ran.borrow(), [2]);
        let v = judge(&[1], make, |w| Ok(by_hand(w, false).into()), |_| Err("lost".to_owned()), Tolerance::default());
        assert_eq!(v, Verdict::HostFailed("seed 1: lost".to_owned()));
        let untouched = |w: &World| Ok(w.buffers.iter().map(|b| b.bytes.to_vec()).collect::<Vec<_>>());
        let v = judge(&[1], make, |w| untouched(w).map(Into::into), |w: &World| Ok(vec![untouched(w)?]), Tolerance::default());
        assert_eq!(v, Verdict::NoCoverage { seeds: 1, dropped: 0 });
    }

    #[test]
    fn a_constant_an_image_is_stored_at_is_a_coordinate() {
        use crate::interp::tests::{k, vop2};
        // v_add_nc_u32 v1, s0, v1: the store's x the root constant's more.
        let mut native = image_program("image_store");
        let mut words: Vec<u32> = native.code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        let at = words.iter().position(|&w| w == vop2("v_lshrrev_b32", 2, k(2), 0)).expect("the coordinates") + 1;
        words.insert(at, vop2("v_add_nc_u32", 1, 0, 1));
        native.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let shape = shape(&native, &translated(&native)).unwrap();
        assert!(shape.words.contains(&(Word::Constant { slot: 0, dword: 0 }, Class::Coordinate)), "{:?}", shape.words);
    }

    /// A root constant a read of the program's constant table (after its
    /// code) is indexed by is 0 in every world: past the table the console
    /// reads whatever follows the code (as Gather_Classified's index).
    #[test]
    fn a_word_a_code_table_is_indexed_by_is_0() {
        use crate::interp::tests::sop1;
        let native = sum_program(false);
        let mut words: Vec<u32> = native.code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        let store = buffer_store_dword(0, 8, 0);
        let at = words.windows(2).position(|w| w == store).expect("the store");
        // s[16:17] = pc + (the table) + 4 s2; s20 = the dword there; v0 += s20.
        let mut read = vec![sop1("s_getpc_b64", 16, 0), sop2(0x00, 16, 16, 255), 0, sop2(0x04, 17, 17, 128)];
        read.extend([sop1("s_mov_b32", 6, 2), sop2(0x22, 7, 6, 128 + 31), sop2(0x1F, 6, 6, 128 + 2)]);
        read.extend([sop2(0x00, 16, 6, 16), sop2(0x04, 17, 7, 17)]);
        read.extend(smem(S_LOAD_DWORD, 20, 16, 0, SGPR_NULL));
        read.extend([S_WAITCNT_LGKM0, vop2(V_ADD_NC_U32, 0, sgpr(20), 0)]);
        words.splice(at..at, read);
        let pc = 4 * (at + 1) as u32;
        words[at + 2] = 4 * words.len() as u32 - pc;
        words.extend([7, 8, 9, 10]);
        let native = NativeProgram { code: words.iter().flat_map(|w| w.to_le_bytes()).collect(), ..native };
        let shape = shape(&native, &translated(&native)).unwrap();
        assert!(shape.words.contains(&(Word::Constant { slot: 0, dword: 2 }, Class::Index)), "{:?}", shape.words);
        for seed in 1..=4 {
            run_console(&native, &world(&native, &shape, seed)).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        }
    }

    /// A walk's cap that a read of the constant table is indexed by, through
    /// what the walk ended with, is the title's in every world, not an
    /// index's 0: at a cap of 0 the console's walk ends before it tests a
    /// node (as 381ef16494cc782d's).
    #[test]
    fn a_walk_cap_an_index_is_worked_out_from_is_the_titles() {
        use crate::interp::tests::{k, op, sop1, vop1 as mov};
        use shaders::gfx10::Encoding::{Mimg, Sop2, Sopc, Sopp, Vopc};
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend(smem(S_LOAD_DWORDX4, 12, 4, 32, SGPR_NULL));
        code.push(S_WAITCNT_LGKM0);
        // v1 = 0; the ray v[10:21] all 1.0.
        code.push(mov("v_mov_b32", 1, k(0)));
        code.extend((10..22).map(|r| mov("v_mov_b32", r, 242)));
        // image_bvh64_intersect_ray v[22:25], v[10:21], s[12:15]; v1 += 1;
        // again while s2 > v1.
        let o = op(Mimg, "image_bvh64_intersect_ray");
        code.extend([0xF000_0000 | 1 << 15 | 0xF << 8 | (o & 0x7F) << 18 | o >> 7 & 1, 10 | 22 << 8 | 3 << 16]);
        code.extend([S_WAITCNT_VM0, vop2(V_ADD_NC_U32, 1, ONE, 1), 0x7C00_0000 | op(Vopc, "v_cmp_gt_u32") << 17 | 1 << 9 | 2]);
        code.push(0xBF80_0000 | op(Sopp, "s_cbranch_vccnz") << 16 | (-6i32 as u32 & 0xFFFF));
        // s6 = 1 where the last pass met the cap; s20 = the table's dword
        // there (as a_word_a_code_table_is_indexed_by_is_0); v0 = v1 + s20.
        code.push(0xBF00_0000 | op(Sopc, "s_cmp_eq_u32") << 16 | 128 << 8 | 106);
        code.push(0x8000_0000 | op(Sop2, "s_cselect_b32") << 23 | 6 << 16 | 128 << 8 | 129);
        let at = code.len() + 1;
        code.extend([sop1("s_getpc_b64", 16, 0), sop2(0x00, 16, 16, 255), 0, sop2(0x04, 17, 17, 128)]);
        code.extend([sop2(0x22, 7, 6, 128 + 31), sop2(0x1F, 6, 6, 128 + 2), sop2(0x00, 16, 6, 16), sop2(0x04, 17, 7, 17)]);
        code.extend(smem(S_LOAD_DWORD, 20, 16, 0, SGPR_NULL));
        code.extend([S_WAITCNT_LGKM0, vop2(V_ADD_NC_U32, 0, sgpr(20), 1)]);
        code.extend(buffer_store_dword(0, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1), (8, ResourceType::Srv, 1)], &[0]);
        let mut words: Vec<u32> = native.code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        words[at + 2] = 4 * (words.len() - at - 1) as u32;
        words.extend([7, 8, 9, 10]);
        let native = NativeProgram { code: words.iter().flat_map(|w| w.to_le_bytes()).collect(), vgprs: 32, ..native };
        let shape = shape(&native, &translated(&native)).unwrap();
        assert!(shape.words.contains(&(Word::Constant { slot: 0, dword: 2 }, Class::Cap)), "{:?}", shape.words);
        for seed in 1..=4 {
            assert_eq!(world(&native, &shape, seed).constants.iter().find(|c| c.0 == 0).map(|c| c.1[2]), Some(CAP), "seed {seed}");
        }
    }

    /// Each bit field of a word is set by its own uses' class: an element's
    /// high half compared (a count, 0 in a quarter of draws), its low half a
    /// record's index, where the word's one class (an offset's 16 k) leaves the
    /// high half 0 (as 08e50a381bf0a55d's pixels, x and y in one element).
    #[test]
    fn a_words_bit_fields_are_each_set_by_their_own_uses() {
        use crate::interp::tests::{LIT, k, vop2 as v2, vopc};
        let mut code: Vec<u32> = s_load_dwordx4(8, 4).to_vec();
        let mut second = s_load_dwordx4(12, 4);
        second[1] |= 32;
        code.extend(second);
        code.push(S_WAITCNT_LGKM0);
        // v1 = element v0 of the typed view at entry 0; vcc = 5 > v1 >> 16; v4 = record v1 & 0xFFFF of the view at entry 1.
        code.extend(mubuf(0x00, 1, 0, 8, true, 0));
        code.push(S_WAITCNT_VM0);
        code.extend([v2("v_lshrrev_b32", 2, k(16), 1), vopc("v_cmp_gt_u32", k(5), 2), v2("v_and_b32", 3, LIT, 1), 0xFFFF]);
        code.extend(mubuf(BUFFER_LOAD_DWORD, 4, 3, 12, true, 0));
        code.push(S_WAITCNT_VM0);
        let native = table_program(&code, &[(0, ResourceType::Srv, 4), (8, ResourceType::Srv, 4)], &[0]);
        let shape = shape(&native, &translated(&native)).unwrap();
        let word = Word::Field { place: Place::Table { slot: 1, entry: 0 }, byte: 0 };
        assert!(shape.fields.contains(&(word, 16, 16, Class::Count)), "{:?}", shape.fields);
        for seed in 1..=4 {
            let w = world(&native, &shape, seed);
            let view = w.views[w.tables[0].entries[0].expect("view")];
            let elements = w.buffers[view.buffer].bytes.chunks(4).map(|e| u32::from_le_bytes(e.try_into().unwrap()));
            let counts: Vec<u32> = elements.clone().map(|e| e >> 16).collect();
            assert!(elements.clone().all(|e| e >> 16 <= 64 && e & 0xFFFF < 256), "seed {seed}: {:x?}", elements.collect::<Vec<_>>());
            assert!(counts.contains(&0) && counts.iter().any(|&c| c != 0), "seed {seed}: {counts:?}");
        }
    }

    /// A bit field that is both an image's coordinate and an address term is
    /// set as a coordinate (x feeding pitch * y + x), where an address's 16 k
    /// lies past the world's small images.
    #[test]
    fn a_field_both_an_images_coordinate_and_an_address_term_is_a_coordinate() {
        use crate::interp::tests::{LIT, k, op, vop1 as v1, vop2 as v2};
        let mut code = smem(S_LOAD_DWORDX8, 8, 4, 32, SGPR_NULL).to_vec();
        code.extend(smem(S_LOAD_DWORDX4, 16, 4, 0, SGPR_NULL));
        code.extend(smem(S_LOAD_DWORDX4, 20, 4, 64, SGPR_NULL));
        code.push(S_WAITCNT_LGKM0);
        // v1 = element v0 of the typed view at entry 2; the texel at (v1 & 0xFFFF, 0) of the image at entry 1 stored
        // at byte (v1 & 0xFFFF) * 16 of the raw view at entry 0.
        code.extend(mubuf(0x00, 1, 0, 20, true, 0));
        code.push(S_WAITCNT_VM0);
        code.extend([v2("v_and_b32", 2, LIT, 1), 0xFFFF, v1("v_mov_b32", 3, k(0))]);
        let o = op(shaders::gfx10::Encoding::Mimg, "image_load");
        code.extend([0xF000_0000 | o >> 7 & 1 | (o & 0x7F) << 18 | 0xF << 8 | 1 << 3 | 1 << 12, 2 | 4 << 8 | 2 << 16]);
        let mut store = mubuf(0x1F, 4, 8, 16, false, 0);
        store[0] |= 1 << 12;
        code.extend([S_WAITCNT_VM0, v2("v_lshlrev_b32", 8, k(4), 2), store[0], store[1]]);
        let mut native = table_program(&code, &[(0, ResourceType::Uav, 1), (8, ResourceType::Srv, 1), (16, ResourceType::Srv, 4)], &[0]);
        native.vgprs = 16;
        let shape = shape(&native, &translated(&native)).unwrap();
        let word = Word::Field { place: Place::Table { slot: 1, entry: 2 }, byte: 0 };
        assert!(shape.fields.contains(&(word, 0, 16, Class::Coordinate)), "{:?}", shape.fields);
        for seed in 1..=4 {
            let w = world(&native, &shape, seed);
            let view = w.views[w.tables[0].entries[2].expect("view")];
            let elements: Vec<u32> = w.buffers[view.buffer].bytes.chunks(4).map(|e| u32::from_le_bytes(e.try_into().unwrap())).collect();
            assert!(elements.iter().all(|e| e & 0xFFFF < 2), "seed {seed}: {elements:x?}");
        }
    }

    /// A word read whole gives that use's class to each of its fields: an
    /// element an image's coordinate as it is, its low half alone compared (a
    /// count's up to 64 past the world's small images).
    #[test]
    fn a_use_of_the_whole_word_takes_each_of_its_fields() {
        use crate::interp::tests::{LIT, k, op, vop1 as v1, vop2 as v2, vopc};
        let mut code = smem(S_LOAD_DWORDX8, 8, 4, 32, SGPR_NULL).to_vec();
        code.extend(smem(S_LOAD_DWORDX4, 16, 4, 0, SGPR_NULL));
        code.extend(smem(S_LOAD_DWORDX4, 20, 4, 64, SGPR_NULL));
        code.push(S_WAITCNT_LGKM0);
        // v2 = element v0 of the typed view at entry 2; vcc = 5 > v2 & 0xFFFF; the texel at (v2, 0) of the image at
        // entry 1 stored at byte 0 of the raw view at entry 0.
        code.extend(mubuf(0x00, 2, 0, 20, true, 0));
        code.push(S_WAITCNT_VM0);
        code.extend([v2("v_and_b32", 4, LIT, 2), 0xFFFF, vopc("v_cmp_gt_u32", k(5), 4), v1("v_mov_b32", 3, k(0))]);
        let o = op(shaders::gfx10::Encoding::Mimg, "image_load");
        code.extend([0xF000_0000 | o >> 7 & 1 | (o & 0x7F) << 18 | 0xF << 8 | 1 << 3 | 1 << 12, 2 | 4 << 8 | 2 << 16]);
        let mut store = mubuf(0x1F, 4, 8, 16, false, 0);
        store[0] |= 1 << 12;
        code.extend([S_WAITCNT_VM0, v1("v_mov_b32", 8, k(0)), store[0], store[1]]);
        let mut native = table_program(&code, &[(0, ResourceType::Uav, 1), (8, ResourceType::Srv, 1), (16, ResourceType::Srv, 4)], &[0]);
        native.vgprs = 16;
        let shape = shape(&native, &translated(&native)).unwrap();
        let word = Word::Field { place: Place::Table { slot: 1, entry: 2 }, byte: 0 };
        assert!(shape.fields.contains(&(word, 0, 16, Class::Coordinate)), "{:?}", shape.fields);
        for seed in 1..=4 {
            let w = world(&native, &shape, seed);
            let view = w.views[w.tables[0].entries[2].expect("view")];
            let elements: Vec<u32> = w.buffers[view.buffer].bytes.chunks(4).map(|e| u32::from_le_bytes(e.try_into().unwrap())).collect();
            assert!(elements.iter().all(|e| e & 0xFFFF < 2), "seed {seed}: {elements:x?}");
        }
    }

    /// A fuzz copy whose index picks past the heap's views reads a table's descriptor, which
    /// the world made for a view of its own: it is not within what the world it copies read.
    #[test]
    fn a_read_of_a_table_the_copied_world_did_not_read_is_not_within_its_descriptors() {
        let read = |at: &[u64]| Took { read: at.iter().copied().collect(), ..Took::default() };
        let (heap, table) = (HEAP_ADDRESS, HEAP_ADDRESS + 2 * HEAP_BYTES + 32);
        assert!(read(&[heap, table]).heap_within(&read(&[table])));
        assert!(!read(&[heap]).heap_within(&read(&[heap, table])));
        assert!(!read(&[heap]).heap_within(&read(&[SAMPLER_HEAP_ADDRESS])));
        assert!(read(&[heap]).heap_within(&read(&[heap, BUFFER_ADDRESS])));
    }

    /// A load that a scalar offset takes past its buffer into the next faults on the reference,
    /// as one past its end does (the console's range check leaves the offset out, and the host
    /// reads 0 there): f4964435 CS_DefragHeap_DefragPrepass's world 1010 read the next buffer.
    #[test]
    fn a_load_a_scalar_offset_takes_into_another_buffer_faults() {
        let mut load = mubuf(0x0C, 0, 0, 8, false, 0);
        load[1] &= 0x00FF_FFFF;
        let mut code = Vec::from(s_load_dwordx4(8, 4));
        code.push(S_WAITCNT_LGKM0);
        code.extend(load);
        code.push(S_WAITCNT_VM0);
        code.extend(buffer_store_dword(0, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let next = w.buffers[uav].address + BUFFER_SPACING;
        if !w.buffers.iter().any(|b| b.address == next) {
            w.buffers.push(Buffer { address: next, bytes: vec![0; 64].into(), label: String::new(), image: None });
        }
        for (offset, faults) in [(0, false), (BUFFER_SPACING as u32, true)] {
            w.constants[0].1[0] = offset;
            assert_eq!(run_console(&native, &w).is_err(), faults, "an offset of {offset:#x}");
        }
    }

    /// A copy may read a descriptor the world made that the world it copies did not, through
    /// the address of its table (06cf47db CS_Emit_Static_Sphere's emitting reads table entries
    /// the branch of the world it copies did not), not as an index past the heap's views.
    #[test]
    fn a_copy_reads_a_descriptor_the_world_made_through_the_address_of_its_table() {
        let run = |heap: bool, w: &dyn Fn(&mut World)| {
            let native = sum_program_with(false, heap);
            let shape = shape(&native, &translated(&native)).expect("shape");
            let mut world = world(&native, &shape, 1);
            w(&mut world);
            let t = took(&native, &shape, &world).expect("took");
            (t, world.tables[0].address)
        };
        let (t, table) = run(false, &|_| {});
        assert!(t.read.contains(&(table + 32)) && Took::default().heap_within(&t));
        let (t, table) = run(true, &|w| {
            let view = w.tables[0].entries[0];
            w.tables[0].entries.push(view);
            w.constants[0].1[2] = (HEAP_BYTES / 32 + 1) as u32;
        });
        assert!(t.read.contains(&(table + 32)) && !Took::default().heap_within(&t));
    }

    #[test]
    fn a_heap_index_constant_is_an_offset() {
        let native = sum_program_with(false, true);
        let shape = shape(&native, &translated(&native)).unwrap();
        assert!(shape.words.contains(&(Word::Constant { slot: 0, dword: 2 }, Class::Offset)), "{:?}", shape.words);
    }

    /// `v_cmp_gt_i32 vcc, 0, v[r]; s_cbranch_vccz` over `v_mov_b32 v[dst], 7`: a branch to
    /// 7 where a lane's v[r] is negative, which an integer the worlds make (an index) is not.
    fn where_negative(r: u32, dst: u32) -> [u32; 3] {
        use crate::interp::tests::{op, vop1};
        use shaders::gfx10::Encoding;
        let cmp = 0x7C00_0000 | op(Encoding::Vopc, "v_cmp_gt_i32") << 17 | r << 9 | 128;
        [cmp, 0xBF80_0000 | op(Encoding::Sopp, "s_cbranch_vccz") << 16 | 1, vop1("v_mov_b32", dst, 135)]
    }

    /// The byte offset of instruction `word` in `native`'s code.
    fn offset_of(native: &NativeProgram, word: u32) -> u32 {
        (0..native.code.len()).step_by(4).find(|&at| native.code[at..at + 4] == word.to_le_bytes()).expect("the instruction") as u32
    }

    /// A program that stores each thread's id to its view, or 7 (`planted`: 8) where its root
    /// constant s0 is negative: a branch the worlds of the seeds, whose s0 is a count, do not
    /// take; and the offset of the move to 7.
    fn negative_program(planted: bool) -> (NativeProgram, u32) {
        use crate::interp::tests::{op, vop1};
        use shaders::gfx10::Encoding;
        let mov = vop1("v_mov_b32", 0, if planted { 136 } else { 135 });
        let mut code: Vec<u32> = s_load_dwordx4(8, 4).to_vec();
        code.extend([S_WAITCNT_LGKM0, 0xBF00_0000 | op(Encoding::Sopc, "s_cmp_lt_i32") << 16 | 0x80 << 8]);
        code.extend([0xBF80_0000 | op(Encoding::Sopp, "s_cbranch_scc0") << 16 | 1, mov]);
        code.extend(buffer_store_dword(0, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let at = offset_of(&native, mov);
        (native, at)
    }

    #[test]
    fn the_fuzz_takes_a_branch_the_worlds_of_the_seeds_do_not_in_each_stage() {
        // Whether the seeds' worlds take the instruction at `rare`, and the fuzz's.
        let reached = |native: &NativeProgram, shape: &Shape, rare: u32| {
            let seeds: Vec<World> = (1..=4).map(|seed| world(native, shape, seed)).collect();
            let takes = |worlds: &[World]| worlds.iter().any(|w| took(native, shape, w).is_ok_and(|t| t.ran.contains(&rare)));
            (takes(&seeds), takes(&crate::fuzz::fuzzed(native, shape, seeds.clone(), &|_| Vec::new()).worlds))
        };
        // A compute program's root constant, a vertex program's integer attribute, a pixel program's.
        let (native, rare) = negative_program(false);
        assert_eq!(reached(&native, &shape(&native, &translated(&native)).unwrap(), rare), (false, true));
        let program = vertex_program(Vertex::Negative);
        let rare = offset_of(&program.1, where_negative(6, 14)[2]);
        assert_eq!(reached(&program.1, &vertex_shape(&program), rare), (false, true));
        let program = pixel_program(Pixel::Negative);
        let rare = offset_of(&program.0, where_negative(6, 7)[2]);
        assert_eq!(reached(&program.0, &pixel_shape(&program), rare), (false, true));
    }

    /// The fuzz stops at its budget of wave instructions, not at a time: one the first copies
    /// spend stops it after them, and the same seeds make the same worlds each time.
    #[test]
    fn the_fuzz_stops_at_its_budget_of_wave_instructions_and_makes_the_same_worlds_each_time() {
        let (native, _) = negative_program(false);
        let shape = shape(&native, &translated(&native)).unwrap();
        let seeds: Vec<World> = (1..=4).map(|seed| world(&native, &shape, seed)).collect();
        let fuzz = |steps| {
            crate::fuzz::STEPS.with(|s| s.set(steps));
            let f = crate::fuzz::fuzzed(&native, &shape, seeds.clone(), &|_| Vec::new());
            assert!(!f.cut);
            f
        };
        let (a, b, one) = (fuzz(u64::MAX), fuzz(u64::MAX), fuzz(1));
        assert!(a.worlds.len() > seeds.len() && a.worlds == b.worlds && a.copies == b.copies, "{} {}", a.copies, b.copies);
        assert_eq!(one.copies, crate::fuzz::BATCH);
    }

    /// Whether the fuzz of `native`'s worlds steered by the compares at the bytes `by` takes
    /// runs the instruction at `rare`.
    fn steered_to(native: &NativeProgram, rare: u32, by: &(dyn Fn(u32) -> bool + Sync)) -> bool {
        let shape = shape(native, &translated(native)).unwrap();
        let seeds: Vec<World> = (1..=4).map(|seed| world(native, &shape, seed)).collect();
        let worlds = crate::fuzz::steered(native, &shape, seeds, &|_| Default::default(), by).worlds;
        worlds.iter().any(|w| took(native, &shape, w).is_ok_and(|t| t.ran.contains(&rare)))
    }

    #[test]
    fn the_fuzz_steered_by_compares_takes_a_branch_on_a_constant_of_one_value() {
        use crate::interp::tests::{op, vop1};
        use shaders::gfx10::Encoding;
        // Where root constant s0 is 12345 (s_cmp_eq_u32 s0, 12345), 7 for 0.
        let mov = vop1("v_mov_b32", 0, 135);
        let mut code: Vec<u32> = s_load_dwordx4(8, 4).to_vec();
        code.extend([S_WAITCNT_LGKM0, 0xBF00_0000 | op(Encoding::Sopc, "s_cmp_eq_u32") << 16 | 0xFF << 8, 12345]);
        code.extend([0xBF80_0000 | op(Encoding::Sopp, "s_cbranch_scc0") << 16 | 1, mov]);
        code.extend(buffer_store_dword(0, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let rare = offset_of(&native, mov);
        assert_eq!((steered_to(&native, rare, &|_| false), steered_to(&native, rare, &|_| true)), (false, true));
    }

    #[test]
    fn the_fuzz_steered_by_a_loads_bounds_takes_a_branch_on_a_texel_at_a_packed_coordinate() {
        use crate::interp::tests::{LIT, k, op, vop1, vop2};
        use shaders::gfx10::Encoding;
        // `image_program`'s load at x = (s0 + 0x1A0 << 16) >> 16, in the image (at most 40
        // wide) for a high half of 0xFE60 on, which no dword the fuzz draws has (none a float
        // past 8 in size) nor gets by one byte or half moved by one, and where the texel is not
        // 0 (v_cmp_ne_u32 vcc, 0, v4), v5 = 7.
        let mut native = image_program("image_load");
        let mut words: Vec<u32> = native.code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        let x = words.iter().position(|&w| w == vop2("v_and_b32", 1, k(3), 0)).unwrap();
        words.splice(x..=x, [vop1("v_mov_b32", 1, 0), vop2("v_add_nc_u32", 1, LIT, 1), 0x01A0_0000, vop2("v_lshrrev_b32", 1, k(16), 1)]);
        let (mov, wait) = (vop1("v_mov_b32", 5, 135), words.iter().position(|&w| w == S_WAITCNT_VM0).unwrap());
        let cmp = 0x7C00_0000 | op(Encoding::Vopc, "v_cmp_ne_u32") << 17 | 4 << 9 | 128;
        words.splice(wait + 1..wait + 1, [cmp, 0xBF80_0000 | op(Encoding::Sopp, "s_cbranch_vccz") << 16 | 1, mov]);
        let load = 4 * words.iter().position(|&w| w >> 26 == 0x3C).unwrap() as u32;
        native.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let rare = offset_of(&native, mov);
        assert_eq!((steered_to(&native, rare, &|at| at != load), steered_to(&native, rare, &|_| true)), (false, true));
    }

    #[test]
    fn the_fuzz_keeps_a_world_that_turns_one_of_two_compares_a_branch_takes_together() {
        use crate::interp::tests::{op, vop1};
        use shaders::gfx10::Encoding;
        // 7 where s0 is 12345 and s1 54321, both compared before the branch (s_cmp_eq_u32,
        // s_cselect_b32 s16/s17, s_and_b32): one compare turned alone runs nothing new.
        let sop2 = |name: &str, d: u32, a: u32, b: u32| 0x8000_0000 | op(Encoding::Sop2, name) << 23 | d << 16 | b << 8 | a;
        let eq = |s: u32, x: u32| [0xBF00_0000 | op(Encoding::Sopc, "s_cmp_eq_u32") << 16 | 0xFF << 8 | s, x, sop2("s_cselect_b32", 16 + s, 129, 128)];
        let mov = vop1("v_mov_b32", 0, 135);
        let mut code: Vec<u32> = s_load_dwordx4(8, 4).to_vec();
        code.push(S_WAITCNT_LGKM0);
        code.extend(eq(0, 12345));
        code.extend(eq(1, 54321));
        code.extend([sop2("s_and_b32", 16, 16, 17), 0xBF80_0000 | op(Encoding::Sopp, "s_cbranch_scc0") << 16 | 1, mov]);
        code.extend(buffer_store_dword(0, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        assert!(steered_to(&native, offset_of(&native, mov), &|_| true));
    }

    #[test]
    fn the_fuzz_steered_by_compares_takes_a_branch_on_two_bytes_of_a_constant() {
        use crate::interp::tests::{op, vop1};
        use shaders::gfx10::Encoding;
        // 7 where byte 1 of root constant s0 is 0x5A and byte 3 0xA5 (s_bfe_u32 s16/s17, then
        // as in the test before): no dword or half of s0 is either, so cmplog moves the byte.
        let sop2 = |name: &str, d: u32, a: u32, b: u32| 0x8000_0000 | op(Encoding::Sop2, name) << 23 | d << 16 | b << 8 | a;
        let byte = |d: u32, at: u32| [sop2("s_bfe_u32", d, 0, 0xFF), 8 << 16 | at];
        let eq = |s: u32, x: u32| [0xBF00_0000 | op(Encoding::Sopc, "s_cmp_eq_u32") << 16 | 0xFF << 8 | s, x, sop2("s_cselect_b32", s, 129, 128)];
        let mov = vop1("v_mov_b32", 0, 135);
        let mut code: Vec<u32> = s_load_dwordx4(8, 4).to_vec();
        code.push(S_WAITCNT_LGKM0);
        code.extend(byte(16, 8).into_iter().chain(byte(17, 24)).chain(eq(16, 0x5A)).chain(eq(17, 0xA5)));
        code.extend([sop2("s_and_b32", 16, 16, 17), 0xBF80_0000 | op(Encoding::Sopp, "s_cbranch_scc0") << 16 | 1, mov]);
        code.extend(buffer_store_dword(0, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        assert!(steered_to(&native, offset_of(&native, mov), &|_| true));
    }

    /// A reference run on a thread with a budget of steps ([`STEPS`], a fuzz's copy) stops
    /// past it; one with the reference's budget runs on.
    #[test]
    fn a_run_past_its_threads_budget_of_steps_stops() {
        use crate::interp::tests::op;
        use shaders::gfx10::Encoding;
        // s1 = 2000, then s1 -= 1 until 0 (3 steps a time round), then the store.
        let sop2 = |name: &str, d: u32, a: u32, b: u32| 0x8000_0000 | op(Encoding::Sop2, name) << 23 | d << 16 | b << 8 | a;
        let mut code: Vec<u32> = s_load_dwordx4(8, 4).to_vec();
        code.extend([S_WAITCNT_LGKM0, 0xB000_0000 | op(Encoding::Sopk, "s_movk_i32") << 23 | 1 << 16 | 2000]);
        code.extend([sop2("s_sub_u32", 1, 1, 129), 0xBF00_0000 | op(Encoding::Sopc, "s_cmp_lg_u32") << 16 | 128 << 8 | 1]);
        code.push(0xBF80_0000 | op(Encoding::Sopp, "s_cbranch_scc1") << 16 | 0xFFFD);
        code.extend(buffer_store_dword(0, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let shape = shape(&native, &translated(&native)).unwrap();
        let w = world(&native, &shape, 1);
        let runs = [interp::STEP_BUDGET, 1000].map(|steps| {
            STEPS.with(|s| s.set(steps));
            took(&native, &shape, &w).map(|t| t.length)
        });
        STEPS.with(|s| s.set(interp::STEP_BUDGET));
        assert!(matches!(runs, [Ok(6000..), Err(_)]), "{runs:?}");
    }

    #[cfg(windows)]
    #[test]
    fn a_hand_container_that_differs_behind_a_branch_only_the_fuzz_takes_is_caught_with_it() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let warp = [shaders::emit::host::adapter(true).expect("WARP")];
        let ((native, _), (planted, _)) = (negative_program(false), negative_program(true));
        // The translation's interface with the planted program's code, as `--hand` runs one.
        let mut shader = translated(&native);
        shader.dxil = translated(&planted).dxil;
        let shape = shape(&native, &shader).unwrap();
        let verdict = |worlds: Vec<World>| {
            let all: Vec<u64> = (0..worlds.len() as u64).collect();
            let runs = reference_runs(&all, |k| worlds[k as usize].clone(), |w| run_console(&native, w));
            Prepared { native: native.clone(), shader: shader.clone(), shape: shape.clone(), runs }.verdict(&warp)
        };
        let seeds: Vec<World> = (1..=4).map(|seed| world(&native, &shape, seed)).collect();
        let v = verdict(seeds.clone());
        assert!(matches!(v, Verdict::Equal { .. }), "{v:?}");
        let v = verdict(crate::fuzz::fuzzed(&native, &shape, seeds, &|_| Vec::new()).worlds);
        assert!(matches!(v, Verdict::Differs { .. }), "{v:?}");
    }

    #[test]
    fn an_image_read_as_two_dimensions_is_of_one_of_them_in_each_world() {
        let [flat, array, cube] = [1, 5, 3].map(|dim| ImageUse::of("image_load", dim, 1, false).unwrap());
        let both = flat.and(array).unwrap();
        assert_eq!(both, array.and(flat).unwrap());
        let types: std::collections::BTreeSet<u8> = (1..=16).map(|seed| image(&mut Rng::new(seed), both, false, BUFFER_ADDRESS).0.ty).collect();
        assert_eq!(types, [9, 13].into());
        assert_eq!(both.and(cube).unwrap_err(), "an image read as three dimensions [1, 3, 5]");
    }

    #[test]
    fn an_image_read_as_floats_and_as_integers_is_of_32_bit_unsigned_channels() {
        let load = ImageUse::of("image_load", 1, 1, true).unwrap();
        let both = ImageUse::of("image_gather4_lz", 1, 1, false).unwrap().and(load).unwrap();
        for seed in 1..=8 {
            let format = image(&mut Rng::new(seed), both, false, BUFFER_ADDRESS).0.format;
            assert!(IMAGE_FORMATS.iter().any(|f| f.0 == format && f.3 == 4 && f.4 == Channel::Uint), "{format}");
        }
        let sample = ImageUse::of("image_sample_lz", 1, 1, false).unwrap();
        assert_eq!(sample.and(load).unwrap_err(), "an image filtered and read as integers");
    }

    #[test]
    fn an_image_changed_by_atomics_and_loaded_as_two_channels_is_of_one_32_bit_channel() {
        let atomic = ImageUse::of("image_atomic_add", 1, 1, true).unwrap();
        let both = atomic.and(ImageUse::of("image_load", 1, 3, true).unwrap()).unwrap();
        for seed in 1..=8 {
            let d = image(&mut Rng::new(seed), both, true, BUFFER_ADDRESS).0;
            assert_eq!((d.format, d.dst_sel), (20, [4, 0, 0, 1]));
        }
    }

    #[test]
    fn a_run_takes_the_way_of_a_branch_its_constant_picks() {
        // s_cmp_eq_u32 s0, 0 at 16; s_cbranch_scc1 at 20 over the s_nop at 24 to the store at 28.
        let mut code: Vec<u32> = s_load_dwordx4(8, 4).to_vec();
        code.extend([S_WAITCNT_LGKM0, 0xBF06_8000, 0xBF85_0001, 0xBF80_0000]);
        code.extend(buffer_store_dword(0, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let shape = shape(&native, &translated(&native)).expect("shape");
        let way = |constant| {
            let mut w = world(&native, &shape, 1);
            w.constants.iter_mut().find(|c| c.0 == 0).expect("constants").1[0] = constant;
            took(&native, &shape, &w).expect("console")
        };
        let (over, through) = (way(0), way(1));
        assert!(over.steps.contains(&(20, 28)) && !over.ran.contains(&24), "{over:?}");
        assert!(through.steps.contains(&(20, 24)) && through.ran.contains(&24), "{through:?}");
        // New through: the s_nop, the steps to it and from it, and the compare's other way.
        let mut both = Took::default();
        both.add(&over);
        assert_eq!((both.new_in(&over), both.new_in(&through)), (0, 4));
    }

    #[test]
    fn a_dword_two_groups_write_differently_is_raced() {
        let native = sum_program(false);
        let shape = shape(&native, &translated(&native)).unwrap();
        let w = world(&native, &shape, 1);
        assert_eq!(w.groups, [2, 1, 1]);
        let uav = w.views[0].buffer;
        // Every group stores the same sum: no race.
        assert_eq!(run_console(&native, &w).unwrap().raced, []);
        // Plus the group's x id (s5, after the five user SGPRs): the last
        // group's sum stays on the console, either on the host.
        let mut by_group = native.clone();
        by_group.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 7, threads: [1, 1, 1] });
        let mut words: Vec<u32> = native.code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let store = words.len() - 1 - buffer_store_dword(0, 8, 0).len();
        words.insert(store, vop2(V_ADD_NC_U32, 0, vgpr(7), 0));
        words.insert(0, vop1(0x001, 7, sgpr(5)));
        by_group.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = run_console(&by_group, &w).unwrap();
        assert_eq!(c.raced, [(uav, 0)]);
        let alone = run_console(&native, &w).unwrap().buffers;
        assert_eq!(c.buffers[uav][..4], (u32::from_le_bytes(alone[uav][..4].try_into().unwrap()) + 1).to_le_bytes());
    }

    #[test]
    fn a_dword_a_group_stores_by_what_another_stored_is_raced() {
        // Each group: x = dword 0; dword 0 = x + 1; 7 to dword 1 + (x & 1). One after the
        // other, the second stores its 7 where the first does not; at once, each finding x,
        // neither does.
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.push(S_WAITCNT_LGKM0);
        code.extend(mubuf(BUFFER_LOAD_DWORD, 1, 0, 8, false, 0));
        code.push(S_WAITCNT_VM0);
        code.push(vop2(V_ADD_NC_U32, 2, ONE, 1));
        code.extend(buffer_store_dword(2, 8, 0));
        // v_and_b32 v3, 1, v1; v_lshlrev_b32 v3, 2, v3; v_mov_b32 v4, 7; buffer_store_dword
        // v4, v3, s[8:11], 0 offen offset:4.
        code.extend([vop2(0x1B, 3, ONE, 1), vop2(0x1A, 3, 130, 3), vop1(0x001, 4, 135)]);
        let mut store = mubuf(0x1C, 4, 3, 8, false, 4);
        store[0] |= 1 << 12;
        code.extend(store);
        let native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        let shape = shape(&native, &translated(&native)).unwrap();
        let w = world(&native, &shape, 1);
        assert_eq!(w.groups, [2, 1, 1]);
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let x = u32::from_le_bytes(w.buffers[uav].bytes[..4].try_into().unwrap()) as usize;
        let c = run_console(&native, &w).unwrap();
        assert_eq!(c.buffers[uav][4 + 4 * ((x + 1) & 1)..][..4], 7u32.to_le_bytes());
        assert_eq!(c.raced, [(uav, 0), (uav, 1 + ((x + 1) & 1))]);
    }

    #[test]
    fn a_dword_a_group_stores_back_as_it_read_it_where_another_stores_is_raced() {
        // As in 068c90ba CS_ComputeStickyLips: group 0 stores 5 to dword 0, group 1 stores
        // back what it read there. One after the other both store 5; at once, group 1 may
        // read what was there and store it after the 5.
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.push(S_WAITCNT_LGKM0);
        code.extend(mubuf(BUFFER_LOAD_DWORD, 1, 0, 8, false, 0));
        // s_cmp_lg_u32 s20, 0; s_cbranch_scc1 1; v_mov_b32 v1, 5
        code.extend([S_WAITCNT_VM0, 0xBF07_8014, 0xBF85_0001, vop1(0x001, 1, 133)]);
        code.extend(buffer_store_dword(1, 8, 0));
        let mut native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        // The group's x id (s5, after the five user SGPRs) to s20, before s5 is set.
        native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 7, threads: [1, 1, 1] });
        native.code.splice(0..0, 0xBE94_0305u32.to_le_bytes());
        let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        w.groups = [2, 1, 1];
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        assert_ne!(w.buffers[uav].bytes[..4], 5u32.to_le_bytes());
        let c = run_console(&native, &w).expect("reference");
        assert_eq!(c.buffers[uav][..4], 5u32.to_le_bytes());
        assert_eq!(c.raced, [(uav, 0)]);
    }

    /// One group of `waves` waves of 32: each lane stores dword 0 to dword 1
    /// + its id, then wave `writer` 5 to dword 0 (wave w ≠ `writer` to dword
    /// 128 · (w ^ `writer`)). One after the other, the waves after `writer`
    /// find the 5; at once, what was there. Its `raced` and its UAV's bytes.
    fn wave_race(waves: u32, writer: u32) -> (Vec<(usize, usize)>, Vec<u8>, usize) {
        use crate::interp::tests::{vop1, vop2};
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.push(S_WAITCNT_LGKM0);
        code.extend(mubuf(BUFFER_LOAD_DWORD, 1, 0, 8, false, 0));
        code.extend([S_WAITCNT_VM0, vop2("v_lshlrev_b32", 3, 130, 0), vop2("v_lshrrev_b32", 4, 133, 0), vop2("v_xor_b32", 4, 128 + writer, 4)]);
        code.extend([vop2("v_lshlrev_b32", 4, 137, 4), vop1("v_mov_b32", 5, 133)]);
        for (data, at, offset) in [(1, 3, 4), (5, 4, 0)] {
            let mut store = mubuf(0x1C, data, at, 8, false, offset);
            store[0] |= 1 << 12; // offen
            code.extend(store);
        }
        let mut native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32 * waves, 1, 1] });
        let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        w.groups = [1, 1, 1];
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        assert_ne!(w.buffers[uav].bytes[..4], 5u32.to_le_bytes());
        let c = run_console(&native, &w).expect("reference");
        (c.raced, c.buffers[uav].to_vec(), uav)
    }

    #[test]
    fn a_dword_a_wave_stores_by_what_its_groups_first_stored_is_raced() {
        // As in 068c90ba CS_ComputeStickyLips.
        // (and its 5 at dword 128: a lane that found another wave's store stores what it will)
        let (raced, bytes, uav) = wave_race(2, 0);
        assert_eq!(bytes[33 * 4..34 * 4], 5u32.to_le_bytes());
        assert_eq!(raced, (33..65).chain([128]).map(|i| (uav, i)).collect::<Vec<_>>());
    }

    #[test]
    fn a_dword_a_wave_stores_by_what_any_earlier_one_stored_is_raced() {
        // Wave 1 of 3 the writer: wave 2 finds its 5 one after the other, and
        // wave 0 does last to first; rotated (1, 2, 0), wave 2 still does.
        let (raced, bytes, uav) = wave_race(3, 1);
        assert_eq!(bytes[65 * 4..66 * 4], 5u32.to_le_bytes());
        assert_eq!(raced, (1..33).chain(65..97).chain([128, 384]).map(|i| (uav, i)).collect::<Vec<_>>());
    }

    #[test]
    fn a_dword_a_wave_stores_by_what_another_stored_with_no_barrier_between_is_raced() {
        // Each lane of two waves of 32 stores the sum of dwords 0 and 1 at dword 2 + its id,
        // then stores them back swapped. In either order the second wave finds both swapped,
        // the same sum, but at once it may find one swapped and not the other: as in da1656ad
        // smh_pose CS_UpdatePosePosition, whose second wave reads records that its first's
        // stores cross in a world.
        use crate::interp::tests::vop2;
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.push(S_WAITCNT_LGKM0);
        code.extend(mubuf(BUFFER_LOAD_DWORD, 1, 0, 8, false, 0));
        code.extend(mubuf(BUFFER_LOAD_DWORD, 2, 0, 8, false, 4));
        code.extend([S_WAITCNT_VM0, vop2("v_lshlrev_b32", 3, 130, 0), vop2("v_add_nc_u32", 4, 256 + 1, 2)]);
        let mut sum = mubuf(0x1C, 4, 3, 8, false, 8);
        sum[0] |= 1 << 12; // offen
        code.extend(sum);
        code.extend(buffer_store_dword(2, 8, 0));
        code.extend(buffer_store_dword(1, 8, 4));
        let mut native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [64, 1, 1] });
        let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        w.groups = [1, 1, 1];
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        assert_ne!(c.buffers[uav][..4], c.buffers[uav][4..8]);
        assert_eq!(c.raced, (0..66).map(|i| (uav, i)).collect::<Vec<_>>());
    }

    #[test]
    fn a_dword_a_wave_stores_by_what_another_stored_before_a_barrier_is_not_raced() {
        // Each lane of two waves of 32 stores its id at dword 1 + it, then past a barrier
        // the other wave's lane's at dword 65 + its own.
        use crate::interp::tests::{sopp, vop2, LIT};
        let mut code = Vec::from(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend([S_WAITCNT_LGKM0, vop2("v_lshlrev_b32", 3, 130, 0), vop2("v_xor_b32", 4, LIT, 3), 128]);
        let offen = |mut m: [u32; 2]| {
            m[0] |= 1 << 12;
            m
        };
        code.extend(offen(mubuf(0x1C, 0, 3, 8, false, 4)));
        code.extend([S_WAITCNT_VM0, sopp("s_barrier", 0)]);
        code.extend(offen(mubuf(BUFFER_LOAD_DWORD, 1, 4, 8, false, 4)));
        code.push(S_WAITCNT_VM0);
        code.extend(offen(mubuf(0x1C, 1, 3, 8, false, 260)));
        let mut native = table_program(&code, &[(0, ResourceType::Uav, 1)], &[0]);
        native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [64, 1, 1] });
        let mut w = world(&native, &shape(&native, &translated(&native)).expect("shape"), 1);
        w.groups = [1, 1, 1];
        let uav = w.views[w.tables[0].entries[0].unwrap()].buffer;
        let c = run_console(&native, &w).expect("reference");
        assert_eq!(c.buffers[uav][65 * 4..66 * 4], 32u32.to_le_bytes());
        assert_eq!(c.raced, []);
    }

    #[test]
    fn an_interpreter_that_cannot_run_the_program_is_no_verdict() {
        let native = sum_program(false);
        let shape = shape(&native, &translated(&native)).unwrap();
        let host = |w: &World| Ok(vec![by_hand(w, false)]);
        // The same program behind an `s_sendmsg`, which the interpreter does not model.
        let mut refused = native.clone();
        refused.code.splice(0..0, 0xBF90_0001u32.to_le_bytes());
        let v = judge(&[1], |s| world(&native, &shape, s), |w| run_console(&refused, w), host, Tolerance::default());
        let Verdict::Unsupported { what } = v else { panic!("{v:?}") };
        assert!(what.starts_with("interpreter unsupported"), "{what}");
        let v = judge(&[1], |s| world(&native, &shape, s), |w| run_console(&refused, w), |_| panic!("ran on the host"), Tolerance::default());
        assert!(matches!(v, Verdict::Unsupported { .. }), "{v:?}");
    }

    #[test]
    fn sampler_tables_and_title_memory_are_skipped() {
        let mut native = sum_program(false);
        native.used.push(UsedResource { kind: ResourceType::Sampler, ..native.used[0] });
        let shader = translated(&sum_program(false));
        assert_eq!(shape(&native, &shader), Err("a sampler table".to_owned()));
        let mut memory = shader.clone();
        memory.root_srvs.push(shaders::emit::SLOT_MEMORY);
        assert_eq!(shape(&sum_program(false), &memory), Err("title memory by address".to_owned()));
    }

    /// SMEM `op s[data..], s[base:base+1], offset` with `soffset` (an SGPR,
    /// or 125 for none): `s_load_dword*` 0x00..0x04, `s_buffer_load_dword*`
    /// 0x08..0x0C.
    fn smem(op: u32, data: u8, base: u8, offset: u32, soffset: u8) -> [u32; 2] {
        [0x3D << 26 | op << 18 | u32::from(data) << 6 | u32::from(base >> 1), u32::from(soffset) << 25 | offset & 0x1F_FFFF]
    }

    /// SOP2 `op sdst, src0, src1` (operand codes).
    fn sop2(op: u32, sdst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | op << 23 | u32::from(sdst) << 16 | u32::from(src1) << 8 | u32::from(src0)
    }

    const S_MUL_I32: u32 = 0x26;
    const S_BUFFER_LOAD_DWORD: u32 = 0x08;
    const S_LOAD_DWORD: u32 = 0x00;
    const S_LOAD_DWORDX4: u32 = 0x02;
    const S_LOAD_DWORDX8: u32 = 0x03;
    /// SGPR `null`, as an SMEM `soffset`: none.
    const SGPR_NULL: u8 = 125;
    /// MUBUF `buffer_store_format_xyzw`.
    const BUFFER_STORE_FORMAT_XYZW: u8 = 0x07;
    /// MUBUF `buffer_load_dword`.
    const BUFFER_LOAD_DWORD: u8 = 0x0C;

    /// Sixteen threads, a 4x4 grid (x = id & 3, y = id >> 2), of `op` on
    /// the 2D image at table entry 1: `image_load` loads the texel there,
    /// `image_sample_lz` samples level 0 (`image_sample`: the level of its
    /// quad's derivatives) at coordinates of its own in 0..1
    /// with the sampler at index 1 of the sampler heap (user data `s6`),
    /// each storing the four components to the raw view at entry 0, 16
    /// bytes a thread; `image_store` stores id times 2, 2.5, 3, 3.5 there.
    fn image_program(op: &str) -> NativeProgram {
        use crate::interp::tests::{LIT, k, op as opcode, v, vop1, vop2};
        let mut code = vec![s_mov_b32(7, 0x80)];
        code.extend(smem(S_LOAD_DWORDX8, 8, 4, 32, SGPR_NULL));
        code.extend(smem(S_LOAD_DWORDX4, 16, 4, 0, SGPR_NULL));
        let sample = op.starts_with("image_sample");
        if sample {
            code.extend(smem(S_LOAD_DWORDX4, 20, 6, 16, SGPR_NULL));
        }
        code.push(S_WAITCNT_LGKM0);
        if sample {
            // u = id * 0.0617 + 0.013, v = id * 0.0431 + 0.27.
            for (r, a, b) in [(1, 0.0617f32, 0.013f32), (2, 0.0431, 0.27)] {
                code.extend([vop1("v_cvt_f32_u32", r, v(0)), vop2("v_mul_f32", r, LIT, r), a.to_bits(), vop2("v_add_f32", r, LIT, r), b.to_bits()]);
            }
        } else {
            code.extend([vop2("v_and_b32", 1, k(3), 0), vop2("v_lshrrev_b32", 2, k(2), 0)]);
        }
        if op == "image_store" {
            for r in 4..8 {
                code.extend([vop1("v_cvt_f32_u32", r, v(0)), vop2("v_mul_f32", r, LIT, r), (r as f32 / 2.0).to_bits()]);
            }
        }
        // `op v[4:7], v[1:2], s[8:15], s[20:23]` dmask 0xF, 2D (unnormalized
        // but for sampling).
        let o = opcode(shaders::gfx10::Encoding::Mimg, op);
        let unrm = u32::from(!sample) << 12;
        code.extend([0xF000_0000 | o >> 7 & 1 | (o & 0x7F) << 18 | 0xF << 8 | 1 << 3 | unrm, 1 | 4 << 8 | 2 << 16 | 5 << 21]);
        let image = if op == "image_store" {
            ResourceType::Uav
        } else {
            // buffer_store_dwordx4 v[4:7], v3, s[16:19], 0 offen
            let mut store = mubuf(0x1F, 4, 3, 16, false, 0);
            store[0] |= 1 << 12;
            code.extend([S_WAITCNT_VM0, vop2("v_lshlrev_b32", 3, k(4), 0), store[0], store[1]]);
            ResourceType::Srv
        };
        let mut native = table_program(&code, &[(0, ResourceType::Uav, 1), (8, image, 1)], &[0]);
        native.layout.push(RootParam { root: RootType::SamplerHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 });
        native.io = StageIo::Cs(ComputeIo { rsrc2: 7 << 1, threads: [16, 1, 1] });
        native
    }

    #[test]
    fn dwords_from_image_reads_the_hardware_converts_or_filters_approximately_compare_within_the_tolerance() {
        // Seed 3's image is 8_8_8_8_SNORM; the others' formats convert exactly.
        for (op, seed, any) in [("image_load", 3, true), ("image_load", 1, false), ("image_sample_lz", 1, true), ("image_store", 1, false)] {
            let native = image_program(op);
            let shape = shape(&native, &translated(&native)).unwrap();
            let w = world(&native, &shape, seed);
            let approximate = run_console(&native, &w).unwrap().approximate.unwrap();
            assert_eq!(!approximate.is_empty(), any, "{op} seed {seed}: {approximate:?} {:?}", w.buffers[1].label);
        }
        // A sample rounded to 1/256 (v_mul_f32 v4, 256.0, v4; v_add_f32 v4,
        // 0.5, v4; v_cvt_u32_f32 v4, v4) hangs on the filter's weights too,
        // which an ulp's nudge seldom shows.
        use crate::interp::tests::{LIT, v, vop1, vop2};
        let mut native = image_program("image_sample_lz");
        let mut words: Vec<u32> = native.code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        let at = words.iter().position(|&w| w == S_WAITCNT_VM0).expect("the sample's wait") + 1;
        words.splice(at..at, [vop2("v_mul_f32", 4, LIT, 4), 256f32.to_bits(), vop2("v_add_f32", 4, 240, 4), vop1("v_cvt_u32_f32", 4, v(4))]);
        native.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let w = world(&native, &shape(&native, &translated(&native)).unwrap(), 1);
        let approximate = run_console(&native, &w).unwrap().approximate.unwrap();
        assert!(approximate.iter().filter(|&&(_, dword)| dword % 4 == 0).count() >= 8, "most lanes' rounded samples: {approximate:?}");
    }

    /// An image of integers whose texels the program loads more texels of
    /// it at (a tile's or a list's own coordinates): its texels are 0 or 1 in
    /// every world, so the second loads are inside it too.
    #[test]
    fn the_texels_of_an_image_its_loads_are_addressed_by_are_coordinates() {
        let mut native = image_program("image_load");
        let mut words: Vec<u32> = native.code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        // v8 = v4 + 1, v9 = v5 + 1 (integers, as the translation reads them), then image_load
        // v[4:7], v[8:9], s[8:15] after the first (at v[1:2]).
        use crate::interp::tests::{k, vop2};
        let at = words.iter().position(|&w| w == 1 | 4 << 8 | 2 << 16 | 5 << 21).expect("the load") + 1;
        let add = |d, s| vop2("v_add_nc_u32", d, k(1), s);
        words.splice(at..at, [S_WAITCNT_VM0, add(8, 4), add(9, 5), words[at - 2], 8 | 4 << 8 | 2 << 16 | 5 << 21]);
        native.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let shape = shape(&native, &translated(&native)).unwrap();
        let place = Place::Table { slot: 1, entry: 1 };
        assert!(shape.words.contains(&(Word::Texel { place }, Class::Coordinate)), "{:?}", shape.words);
        for seed in 1..=4 {
            let w = world(&native, &shape, seed);
            let image = &w.buffers[w.views[w.tables[0].entries[1].unwrap()].buffer];
            let bytes = IMAGE_FORMATS.iter().find(|f| f.0 == image.image.unwrap().format).expect("its format").3;
            assert!(image.bytes.chunks_exact(usize::from(bytes)).all(|t| t.iter().skip(1).all(|&b| b == 0) && t[0] < 2), "seed {seed}: {}", image.label);
            run_console(&native, &w).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        }
    }

    /// A texel the program reads through a bit field sets no field of it: a
    /// world sets an image's channels whole.
    #[test]
    fn a_texel_read_through_a_bit_field_sets_no_field() {
        let mut native = image_program("image_load");
        let mut words: Vec<u32> = native.code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        // v8 = v4 & 0xFFFF, v9 = v5 & 0xFFFF, then image_load v[4:7], v[8:9], s[8:15] after the first.
        use crate::interp::tests::{LIT, vop2};
        let at = words.iter().position(|&w| w == 1 | 4 << 8 | 2 << 16 | 5 << 21).expect("the load") + 1;
        let low = [vop2("v_and_b32", 8, LIT, 4), 0xFFFF, vop2("v_and_b32", 9, LIT, 5), 0xFFFF];
        words.splice(at..at, [[S_WAITCNT_VM0].as_slice(), &low, &[words[at - 2], 8 | 4 << 8 | 2 << 16 | 5 << 21]].concat());
        native.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let shape = shape(&native, &translated(&native)).unwrap();
        assert!(shape.words.contains(&(Word::Texel { place: Place::Table { slot: 1, entry: 1 } }, Class::Coordinate)), "{:?}", shape.words);
        assert!(!shape.fields.iter().any(|f| matches!(f.0, Word::Texel { .. })), "{:?}", shape.fields);
    }

    #[test]
    fn the_world_of_an_image_program_holds_its_image_and_sampler_where_the_program_reads_them() {
        // (Under the lock no test has set the process's sampler, which `run_console` would ask
        // and the plain run below would not.)
        #[cfg(windows)]
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for op in ["image_load", "image_sample_lz", "image_store"] {
            let native = image_program(op);
            let shape = shape(&native, &translated(&native)).unwrap();
            let (sample, store) = (op == "image_sample_lz", op == "image_store");
            // (a load of dmask 0xF returns four channels)
            let channels = if op == "image_load" { 4 } else { 1 };
            let image = ImageUse { dim: 1, floats: true, integers: false, filtered: sample, compare: false, atomic: false, channels, other: None };
            let mut want = vec![
                Entry { place: Place::Table { slot: 1, entry: 0 }, kind: Kind::Raw, uav: true },
                Entry { place: Place::Table { slot: 1, entry: 1 }, kind: Kind::Image(image), uav: store },
            ];
            if sample {
                want.push(Entry { place: Place::Sampler(None, 1), kind: Kind::Sampler { compare: false }, uav: false });
            }
            assert_eq!(shape.entries, want, "{op}");
            assert_eq!(shape.tolerance().absolute > Tolerance::default().absolute, sample, "filtering is compared within a tolerance");
            let mut clean = 0;
            for seed in 1..=8 {
                let w = world(&native, &shape, seed);
                let image = w.views[w.tables[0].entries[1].unwrap()].buffer;
                let b = &w.buffers[image];
                let d = b.image.unwrap();
                assert_eq!((d.base, d.ty), (b.address, 9));
                let layout = interp::ImageLayout::of(&d).unwrap();
                assert_eq!(b.bytes.len(), (0..=u32::from(d.max_mip)).map(|m| layout.level_bytes(m)).sum::<usize>());
                assert_eq!(w.samplers.iter().map(|s| s.0).collect::<Vec<_>>(), if sample { vec![1] } else { vec![] });
                let (mut mem, user_sgprs) = console(&native, &w).unwrap();
                let table = mem.bytes(w.tables[0].address).unwrap();
                assert_eq!(table[32..64], interp::encode_image_descriptor(&d).iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()[..]);
                let Ok(c) = run_console(&native, &w) else { continue };
                clean += 1;
                // What the reference makes of the image in its own image memory.
                let mut at = 0;
                let mips = (0..=u32::from(d.max_mip)).map(|m| {
                    at += layout.level_bytes(m);
                    b.bytes[at - layout.level_bytes(m)..at].to_vec()
                });
                mem.map_image(d.base, layout, mips.collect());
                interp::run_compute(&interp::Dispatch { program: &native, user_sgprs, groups: w.groups }, &mut mem).unwrap();
                let (out, bytes) = if store {
                    (image, mem.image_bytes(d.base, 0).unwrap())
                } else {
                    let out = w.views[w.tables[0].entries[0].unwrap()].buffer;
                    (out, mem.bytes(w.buffers[out].address).unwrap())
                };
                assert_eq!(c.buffers[out][..bytes.len()], *bytes, "{op}, seed {seed}");
                assert_ne!(*c.buffers[out], *w.buffers[out].bytes, "{op}, seed {seed}: the threads stored");
            }
            assert!(clean > 0, "{op}: the reference ran no world");
        }
    }

    /// [`image_program`] `image_sample_lz` with its sampler picked from the
    /// sampler heap by the index in constant 2 (`s_lshl_b32 s24, s2, 4`); or
    /// `chosen`, in constant 2 or 3 as each lane's VCC bit chooses, that
    /// one lane's taken (`v_lshlrev_b32 v6, 4, v6`, `v_readfirstlane_b32
    /// s24, v6`); or `merged`, in constant 2, or 3 where 3 is not 0, as a
    /// branch leaves s24. With `twice` a second sampler past it, which a
    /// second sample adds in.
    fn picked_sampler_program(how: &str, twice: bool) -> NativeProgram {
        use crate::interp::tests::{k, sop1, sopc, sopp, v, vop1, vop2, vopc};
        let mut native = image_program("image_sample_lz");
        let mut words: Vec<u32> = native.code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        let fixed = smem(S_LOAD_DWORDX4, 20, 6, 16, SGPR_NULL);
        let at = words.windows(2).position(|w| w == fixed).expect("the sampler's load");
        let mut picked = match how {
            "chosen" => {
                let select = [vop1("v_mov_b32", 6, 3), vop2("v_cndmask_b32", 6, 2, 6), vop2("v_lshlrev_b32", 6, k(4), 6)];
                [&[vopc("v_cmp_eq_u32", k(0), 0)][..], &select, &[vop1("v_readfirstlane_b32", 24, v(6))]].concat()
            }
            "merged" => {
                let branch = [sop1("s_mov_b32", 24, 2), sopc("s_cmp_eq_u32", 3, k(0)), sopp("s_cbranch_scc1", 1), sop1("s_mov_b32", 24, 3)];
                [&branch[..], &[sop2(0x1E, 24, 24, 128 + 4)]].concat()
            }
            _ => vec![sop2(0x1E, 24, 2, 128 + 4)],
        };
        picked.extend(smem(S_LOAD_DWORDX4, 20, 6, 0, 24));
        if twice {
            picked.extend(smem(S_LOAD_DWORDX4, 24, 6, 16, 24));
        }
        words.splice(at..at + 2, picked);
        if twice {
            // A second sample to v[8:11] through s[24:27], v4 += v8.
            native.vgprs = 16;
            let sample = words.iter().position(|&w| w == 1 | 4 << 8 | 2 << 16 | 5 << 21).expect("the sample");
            let mut again = [words[sample - 1], words[sample] & !0xFFFF | 8 << 8 | 1];
            again[1] = again[1] & !(0x1F << 21) | 6 << 21;
            words.splice(sample + 1..sample + 1, [again[0], again[1], S_WAITCNT_VM0, vop2("v_add_f32", 4, v(8), 4)]);
        }
        native.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        native
    }

    /// A sampler picked from the sampler heap at run time lies where the world
    /// puts it, at the index the world sets, past the samplers the code fixes.
    #[test]
    fn a_sampler_picked_from_the_heap_lies_at_the_index_the_world_sets() {
        for (how, twice) in [("shifted", false), ("shifted", true), ("chosen", false), ("merged", false)] {
            let native = picked_sampler_program(how, twice);
            let shape = shape(&native, &translated(&native)).unwrap();
            let pick = Pick::Constant { slot: 0, dword: 2 };
            let samplers: Vec<_> = shape.entries.iter().filter(|e| matches!(e.kind, Kind::Sampler { .. })).map(|e| e.place).collect();
            assert_eq!(samplers, if twice { vec![Place::Sampler(Some(pick), 0), Place::Sampler(Some(pick), 1)] } else { vec![Place::Sampler(Some(pick), 0)] });
            let chosen = how != "shifted";
            assert_eq!(shape.same, if chosen { vec![(Pick::Constant { slot: 0, dword: 3 }, pick)] } else { vec![] }, "{how}");
            let mut clean = 0;
            for seed in 1..=8 {
                let w = world(&native, &shape, seed);
                let index = w.constants[0].1[2];
                assert!(!chosen || w.constants[0].1[3] == index, "{how}, seed {seed}: both constants the index");
                let mut at: Vec<u32> = w.samplers.iter().map(|s| s.0).collect();
                at.sort_unstable();
                assert_eq!(at, (index..index + 1 + u32::from(twice)).collect::<Vec<_>>(), "{how}, seed {seed}");
                clean += usize::from(run_console(&native, &w).is_ok());
            }
            assert!(clean > 0, "{how}: the reference ran no world");
        }
    }

    #[test]
    fn a_texel_lanes_store_different_values_to_is_raced() {
        use crate::interp::tests::{k, vop2};
        let native = image_program("image_store");
        let shape = shape(&native, &translated(&native)).unwrap();
        // Every thread at (0, 0).
        let mut collide = native.clone();
        for (from, to) in [(vop2("v_and_b32", 1, k(3), 0), vop2("v_and_b32", 1, k(0), 0)), (vop2("v_lshrrev_b32", 2, k(2), 0), vop2("v_lshrrev_b32", 2, k(4), 0))] {
            let at = collide.code.windows(4).position(|w| w == from.to_le_bytes()).unwrap();
            collide.code[at..at + 4].copy_from_slice(&to.to_le_bytes());
        }
        let w = world(&native, &shape, 1);
        let image = w.views[w.tables[0].entries[1].unwrap()].buffer;
        assert_eq!(run_console(&native, &w).unwrap().raced, [], "every texel stored once a group, the same in both");
        let raced = run_console(&collide, &w).unwrap().raced;
        assert!(!raced.is_empty() && raced.iter().all(|&(b, dword)| b == image && dword < 4), "{raced:?}");
    }

    /// `image_program`s on WARP: the same as the reference, and a planted
    /// difference in an image stored to is found.
    #[cfg(windows)]
    /// A load by index and offset through a view of elements (a structured view of 4 bytes, as
    /// PAL's of stride over 1): the index checked against its records alone, not the offset
    /// against the stride, on the reference as on WARP and the card, an offset past the
    /// element, an index past the records and both in range alike.
    #[test]
    fn a_load_by_index_and_offset_is_checked_by_index_alone_on_the_reference_and_the_hosts() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let hosts: Vec<_> = [true, false].into_iter().filter_map(|warp| shaders::emit::host::adapter(warp).ok()).collect();
        for (index, offset) in [(1u32, 0u32), (1, 8), (0, 1000), (300, 0), (300, 8)] {
            let mut code: Vec<u32> = s_load_dwordx4(8, 4).to_vec();
            let [a, b] = s_load_dwordx4(12, 4);
            code.extend([a, b | 32, S_WAITCNT_LGKM0]);
            code.extend([interp::tests::vop1("v_mov_b32", 1, 255), index, interp::tests::vop1("v_mov_b32", 2, 255), offset]);
            let [a, b] = mubuf(0x0C, 5, 1, 8, true, 0);
            code.extend([a | 1 << 12, b, S_WAITCNT_VM0]);
            code.extend(buffer_store_dword(5, 12, 0));
            let native = table_program(&code, &[(0, ResourceType::Srv, 4), (8, ResourceType::Uav, 4)], &[0]);
            let shader = translated(&native);
            let shape = shape(&native, &shader).unwrap();
            let runs = reference_runs(&[1, 2], |seed| world(&native, &shape, seed), |w| run_console(&native, w));
            let (w, c) = (&runs[0].0, runs[0].1.as_ref().expect("the reference"));
            let at = (4 * index + offset) as usize;
            let read = w.buffers[0].bytes.get(at..at + 4).filter(|_| index < 256).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
            assert_eq!(c.buffers[1][..4], read.to_le_bytes(), "index {index}, offset {offset}");
            let p = Prepared { native: native.clone(), shader, shape, runs };
            for h in &hosts {
                let v = p.verdict(std::slice::from_ref(h));
                assert!(matches!(v, Verdict::Equal { .. } | Verdict::NoCoverage { .. }), "index {index}, offset {offset}: {v:?}");
            }
        }
    }

    #[test]
    fn image_programs_on_the_host_match_the_reference_and_a_planted_store_differs() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let warp = [shaders::emit::host::adapter(true).expect("WARP")];
        let prepared = |native: &NativeProgram, shader: HostShader| {
            let shape = shape(native, &shader).unwrap();
            let seeds: Vec<u64> = (1..=6).collect();
            let runs = reference_runs(&seeds, |seed| world(native, &shape, seed), |w| run_console(native, w));
            Prepared { native: native.clone(), shader, shape, runs }
        };
        for op in ["image_load", "image_sample_lz", "image_store", "shifted", "twice", "chosen", "merged"] {
            let native = match op {
                "twice" => picked_sampler_program("shifted", true),
                "shifted" | "chosen" | "merged" => picked_sampler_program(op, false),
                _ => image_program(op),
            };
            let v = prepared(&native, translated(&native)).verdict(&warp);
            assert!(matches!(v, Verdict::Equal { written: 1.., .. }), "{op}: {v:?}");
        }
        // Thread 1 stores 2.25 in place of 2 to x.
        let native = image_program("image_store");
        let mut planted = native.clone();
        let two = 2.0f32.to_bits().to_le_bytes();
        let at = planted.code.windows(4).position(|w| w == two).unwrap();
        planted.code[at..at + 4].copy_from_slice(&2.25f32.to_bits().to_le_bytes());
        let v = prepared(&native, translated(&planted)).verdict(&warp);
        let Verdict::Differs { mismatches, labels, .. } = v else { panic!("{v:?}") };
        let m = &mismatches[0];
        assert!(labels[m.buffer].contains("u 2D"), "{labels:?}");
        assert_eq!((f32::from_bits(m.console), f32::from_bits(m.host)), (2.0, 2.25));
    }

    /// A pixel program that samples with implicit derivatives
    /// (`image_sample`, in whole quads: `s_wqm_b32`) the 2D image at table
    /// entry 1 with the sampler at index 1 of the sampler heap (user data
    /// `s6`) at u = x y / 32, v = y y / 64 (x, y the pixel's centre), and
    /// writes the four channels to target 0. Across x a quad's u changes by
    /// its top row's y / 32, which its bottom row's pixels do not have.
    /// `image_sample_b` with a bias of x - 2.5 in `v4`, the coordinates after it.
    fn sampling_program(op: &str) -> (NativeProgram, HostShader) {
        use shaders::emit::container::{self, SigElement};
        use shaders::gfx10::Encoding;
        use crate::interp::tests::{LIT, op as opcode, v, vop2};
        let sop1 = |name: &str, sdst: u32, src: u32| 0xBE80_0000 | sdst << 16 | opcode(Encoding::Sop1, name) << 8 | src;
        let mut code = vec![s_mov_b32(7, 0x80)];
        code.extend(smem(S_LOAD_DWORDX8, 8, 4, 32, SGPR_NULL));
        code.extend(smem(S_LOAD_DWORDX4, 20, 6, 16, SGPR_NULL));
        // s_mov_b32 s30, exec_lo; s_wqm_b32 exec_lo, exec_lo.
        code.extend([sop1("s_mov_b32", 30, 126), sop1("s_wqm_b32", 126, 126), S_WAITCNT_LGKM0]);
        let c = 4 + u32::from(op == "image_sample_b");
        code.extend([vop2("v_add_f32", 4, LIT, 2), (-2.5f32).to_bits()]);
        code.extend([vop2("v_mul_f32", c, v(2), 3), vop2("v_mul_f32", c, LIT, c), (1.0f32 / 32.0).to_bits()]);
        code.extend([vop2("v_mul_f32", c + 1, v(3), 3), vop2("v_mul_f32", c + 1, LIT, c + 1), (1.0f32 / 64.0).to_bits()]);
        // image_sample v[8:11], v[4:5], s[8:15], s[20:23] dmask 0xF 2D (a level, dmask 0x3,
        // then v10 and v11 0).
        let (o, dmask) = (opcode(Encoding::Mimg, op), if op == "image_get_lod" { 0x3 } else { 0xF });
        code.extend([0xF000_0000 | o >> 7 & 1 | (o & 0x7F) << 18 | dmask << 8 | 1 << 3, 4 | 8 << 8 | 2 << 16 | 5 << 21]);
        if dmask == 0x3 {
            code.extend([crate::interp::tests::vop1("v_mov_b32", 10, 128), crate::interp::tests::vop1("v_mov_b32", 11, 128)]);
        }
        // s_mov_b32 exec_lo, s30; exp mrt0 v8, v9, v10, v11 done vm.
        code.extend([S_WAITCNT_VM0, sop1("s_mov_b32", 126, 30)]);
        let [e0, e1] = exp(0, 0xF, true, [8, 9, 10, 11]);
        code.extend([e0 | 1 << 12, e1]);
        let mut native = table_program(&code, &[(8, ResourceType::Srv, 1)], &[0]);
        native.layout.push(RootParam { root: RootType::SamplerHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 });
        native.stage = HwStage::Ps;
        native.vgprs = 16;
        // Perspective-centre i and j, then the pixel's x and y.
        native.io = StageIo::Ps { inputs: Vec::new(), input_addr: 0x302, db_shader_control: 0, patches: Vec::new() };
        let element = |name: &str, kind| SigElement { name: name.into(), index: 0, kind, comp: 9, interp: 0, row: Some(0), col: 0, cols: 4, usage: 0, half: false };
        let isg1 = container::signature(&[element("SV_Position", 3)], true);
        let osg1 = container::signature(&[element("SV_Target", 16)], false);
        let bytes = container::build(&[(b"ISG1", &isg1), (b"OSG1", &osg1)]);
        let shader = translated_in(&shaders::Container::parse(&bytes).expect("container"), &native);
        (native, shader)
    }

    /// Samples with implicit derivatives on the reference are the host's
    /// ([`crate::oracle`]), on WARP and then the card: a pixel program's
    /// (its translation's samples the host's own, of its quads) and a
    /// compute program's (its translation's by the gradients of its quads'
    /// lanes) are the reference's to the bit, none of them approximate; a
    /// pixel program's biased (its derivatives scaled), within the filtering
    /// tolerance; a pixel program's level of detail (`image_get_lod`) to the bit.
    #[cfg(windows)]
    #[test]
    fn implicit_samples_through_the_hosts_sampler_are_the_translations_to_the_bit() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The process's sampler taken away, under the lock, however the test ends.
        struct Unset;
        impl Drop for Unset {
            fn drop(&mut self) {
                crate::oracle::set(None);
            }
        }
        let _unset = Unset;
        let hosts: Vec<_> = [true, false].into_iter().filter_map(|warp| Some((warp, shaders::emit::host::adapter(warp).ok()?))).collect();
        assert!(!hosts.is_empty(), "no SM 6.6 device");
        let pixels = sampling_program("image_sample");
        let drawn = pixel_shape(&pixels);
        let d = drawn.draw.as_ref().unwrap();
        let biased = sampling_program("image_sample_b");
        let tilted = pixel_shape(&biased);
        let levels = sampling_program("image_get_lod");
        let leveled = pixel_shape(&levels);
        let compute = image_program("image_sample");
        let seeds: Vec<u64> = (1..=6).chain([1 | LEVELS, 2 | LEVELS]).collect();
        for (warp, h) in &hosts {
            crate::oracle::set(Some(crate::oracle::on(*warp)));
            let on = |w: &World| Ok(vec![host::run_with(h, &pixels.1, &host::pipeline(h, &pixels.1, Some(d))?, w)?]);
            let v = judge(&seeds, |seed| world(&pixels.0, &drawn, seed), |w| run_pixel(&pixels.0, d, w), on, Tolerance::default());
            let all = seeds.len() * (SIDE * SIDE * 4) as usize;
            assert!(crate::oracle::asked() > 0);
            assert!(matches!(v, Verdict::Equal { dropped: 0, approximate: 0, console, .. } if console > all / 2), "pixels: {v:?}");
            let on = |w: &World| Ok(vec![host::run_with(h, &biased.1, &host::pipeline(h, &biased.1, Some(d))?, w)?]);
            let v = judge(&seeds, |seed| world(&biased.0, &tilted, seed), |w| run_pixel(&biased.0, d, w), on, tilted.tolerance());
            assert!(matches!(v, Verdict::Equal { dropped: 0, console, .. } if console > all / 2), "biased: {v:?}");
            let on = |w: &World| Ok(vec![host::run_with(h, &levels.1, &host::pipeline(h, &levels.1, Some(d))?, w)?]);
            let v = judge(&seeds, |seed| world(&levels.0, &leveled, seed), |w| run_pixel(&levels.0, d, w), on, Tolerance::default());
            assert!(matches!(v, Verdict::Equal { dropped: 0, approximate: 0, console, .. } if console > all / 2), "levels: {v:?}");
            // A compute program's samples at level 0 likewise.
            let level0 = image_program("image_sample_lz");
            let lz = shape(&level0, &translated(&level0)).unwrap();
            let runs = reference_runs(&seeds, |seed| world(&level0, &lz, seed), |w| run_console(&level0, w));
            let v = Prepared { native: level0.clone(), shader: translated(&level0), shape: lz, runs }.verdict(std::slice::from_ref(h));
            assert!(matches!(v, Verdict::Equal { dropped: 0, approximate: 0, written: 1.., .. }), "level 0: {v:?}");
            // The compute translation reads its quads' lanes in waves of 32,
            // which WARP does not run.
            if !h.wave_lanes().is_some_and(|(lo, hi)| lo <= 32 && 32 <= hi) {
                continue;
            }
            let shape = shape(&compute, &translated(&compute)).unwrap();
            let runs = reference_runs(&seeds, |seed| world(&compute, &shape, seed), |w| run_console(&compute, w));
            let v = Prepared { native: compute.clone(), shader: translated(&compute), shape, runs }.verdict(std::slice::from_ref(h));
            assert!(matches!(v, Verdict::Equal { dropped: 0, approximate: 0, written: 1.., .. }), "compute: {v:?}");
        }
    }

    /// An `image_program` sampling with implicit derivatives with thread 0 turned off
    /// (`v_cmpx_ne_u32 exec, 0, v0`) before its coordinates: what threads 1 to 3 store
    /// hangs on the coordinates thread 0 started with, which their quad's derivatives
    /// take, and is left unjudged. With every thread on, or thread 0 turned off after its
    /// coordinates (as the console's compiler leaves whole-quad mode before a sample),
    /// nothing is.
    #[cfg(windows)]
    #[test]
    fn what_hangs_on_older_coordinates_of_a_lane_turned_off_in_a_quads_derivatives_is_unjudged() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::oracle::set(Some(crate::oracle::on(true)));
        let native = image_program("image_sample");
        let words: Vec<u32> = native.code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        let off = |at: usize| {
            let mut words = words.clone();
            words.insert(at, 0x7C00_0000 | crate::interp::tests::op(shaders::gfx10::Encoding::Vopc, "v_cmpx_ne_u32") << 17 | 128);
            NativeProgram { code: words.iter().flat_map(|w| w.to_le_bytes()).collect(), ..native.clone() }
        };
        let before = off(words.iter().position(|&w| w == S_WAITCNT_LGKM0).unwrap() + 1);
        let after = off(words.iter().position(|&w| w >> 26 == 0x3C).expect("the sample"));
        let shape = shape(&native, &translated(&native)).unwrap();
        let mut any = false;
        for seed in (1..=4).map(|s| s | LEVELS) {
            let w = world(&native, &shape, seed);
            let out = w.views[w.tables[0].entries[0].unwrap()].buffer;
            for p in [&native, &after] {
                assert_eq!(run_console(p, &w).unwrap().raced, [], "seed {seed:#x}");
            }
            let raced = run_console(&before, &w).unwrap().raced;
            assert!(raced.iter().all(|&(b, dword)| b == out && (4..16).contains(&dword)), "seed {seed:#x}: {raced:?}");
            any |= !raced.is_empty();
        }
        crate::oracle::set(None);
        assert!(any);
    }

    /// An `image_program` sampling with implicit derivatives behind two lane branches
    /// (`v_cmpx_*` then `s_cbranch_execz` to the end): threads 12 to 15 leave before the
    /// coordinates, thread 1 after them, before the sample. The derivatives of threads 0, 2
    /// and 3 take thread 1's coordinates, which it holds from where they were made: a card of
    /// 32-lane waves gives the reference's to the bit, none left unjudged.
    #[cfg(windows)]
    #[test]
    fn a_quads_lane_branched_off_after_its_coordinates_gives_them_to_its_derivatives() {
        use crate::interp::tests::op;
        use shaders::gfx10::Encoding;
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(h) = shaders::emit::host::adapter(false).ok().filter(|h| h.wave_lanes().is_some_and(|(lo, hi)| lo <= 32 && 32 <= hi)) else {
            return;
        };
        let native = image_program("image_sample");
        let mut words: Vec<u32> = native.code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        // v_cmpx_<cmp> exec, k, v0; s_cbranch_execz to s_endpgm (fixed below).
        let off = |cmp: &str, k: u32| [0x7C00_0000 | op(Encoding::Vopc, cmp) << 17 | (128 + k), 0xBF80_0000 | op(Encoding::Sopp, "s_cbranch_execz") << 16];
        let sample = words.iter().position(|&w| w >> 26 == 0x3C).expect("the sample");
        words.splice(sample..sample, off("v_cmpx_ne_u32", 1));
        let coordinates = words.iter().position(|&w| w == S_WAITCNT_LGKM0).unwrap() + 1;
        words.splice(coordinates..coordinates, off("v_cmpx_gt_u32", 12));
        let end = words.len() - 1;
        for i in 0..end {
            if words[i] == 0xBF80_0000 | op(Encoding::Sopp, "s_cbranch_execz") << 16 {
                words[i] |= (end - i - 1) as u32;
            }
        }
        let native = NativeProgram { code: words.iter().flat_map(|w| w.to_le_bytes()).collect(), ..native };
        // The process's sampler the card's, taken away however the test ends.
        struct Unset;
        impl Drop for Unset {
            fn drop(&mut self) {
                crate::oracle::set(None);
            }
        }
        let _unset = Unset;
        crate::oracle::set(Some(crate::oracle::on(false)));
        let shape = shape(&native, &translated(&native)).unwrap();
        let seeds: Vec<u64> = (1..=4).map(|s| s | LEVELS).collect();
        let runs = reference_runs(&seeds, |seed| world(&native, &shape, seed), |w| run_console(&native, w));
        let v = Prepared { native: native.clone(), shader: translated(&native), shape, runs }.verdict(std::slice::from_ref(&h));
        assert!(matches!(v, Verdict::Equal { dropped: 0, approximate: 0, raced: 0, written: 1.., .. }), "{v:?}");
    }

    /// A [`LEVELS`] world's sampled images hold one texel a level, and its
    /// samplers clamp to the edge in place of a border.
    #[test]
    fn a_levels_world_samples_one_texel_a_level_without_a_border() {
        let native = image_program("image_sample");
        let shape = shape(&native, &translated(&native)).unwrap();
        for seed in 1..=8 {
            let w = world(&native, &shape, seed | LEVELS);
            let b = &w.buffers[w.views[w.tables[0].entries[1].unwrap()].buffer];
            let d = b.image.unwrap();
            let (layout, mut at) = (interp::ImageLayout::of(&d).unwrap(), 0);
            for m in 0..=u32::from(d.max_mip) {
                let level = &b.bytes[at..at + layout.level_bytes(m)];
                assert!(level.chunks(layout.element as usize).all(|t| *t == level[..t.len()]), "seed {seed} level {m}");
                at += level.len();
            }
            assert!(w.samplers.iter().all(|(_, s)| ![s.clamp_x, s.clamp_y, s.clamp_z].contains(&6)), "seed {seed}");
        }
    }

    /// A one-thread program of table entries (root parameter 1, user data
    /// `s4`; constants in `s0..s3`), `used` the table's used resources by
    /// dword, with `code` after `s_mov_b32 s5, 0`.
    fn table_program(code: &[u32], used: &[(u32, ResourceType, u32)], ranges: &[u32]) -> NativeProgram {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(code);
        words.push(S_ENDPGM);
        let mut layout = vec![RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 }];
        for &dword in ranges {
            layout.push(RootParam { root: RootType::Table, table_offset_dwords: dword, sgprs: 1, base_register: dword, user_data: 4, slot: 1 });
        }
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout,
            used: used
                .iter()
                .map(|&(dword, kind, stride)| UsedResource {
                    kind,
                    root: RootType::Table,
                    table_offset_dwords: dword,
                    lower_bound: dword / 8,
                    stride,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                })
                .collect(),
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [1, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    /// Like the cable vertex programs (`MSTS_VS_PNTri`, whose run hung the
    /// card): a typed UAV at entry 235 of a table whose ranges reach entry
    /// 260, and a read through a descriptor built around a root SRV (no
    /// record limit) at an offset from data.
    fn cable_like() -> NativeProgram {
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0x1D60, 125));
        code.push(s_mov_b32(16, 6));
        code.push(s_mov_b32(17, 7));
        // s_mov_b32 s18, -1; s_mov_b32 s19, 0x11014fac
        code.push(s_mov_b32(18, 193));
        code.extend([s_mov_b32(19, 255), 0x1101_4FAC]);
        code.push(S_WAITCNT_LGKM0);
        // buffer_load_dword v4, v0, s[16:19], 0 offen: the thread's dword
        let mut load = mubuf(BUFFER_LOAD_DWORD, 4, 0, 16, false, 0);
        load[0] |= 1 << 12;
        code.extend(load);
        code.push(S_WAITCNT_VM0);
        for k in 0..4 {
            code.push(vop1(0x001, k, vgpr(4)));
        }
        code.extend(mubuf(BUFFER_STORE_FORMAT_XYZW, 0, 0, 8, false, 0));
        let mut native = table_program(&code, &[(1880, ResourceType::Uav, 4)], &[0, 8, 1880, 2080]);
        native.layout.push(RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 1, user_data: 6, slot: 2 });
        native.used.push(UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 1,
            stride: 1,
            dwords: 4,
            user_data: 6,
            slot: 2,
        });
        native.io = StageIo::Cs(ComputeIo { rsrc2: 8 << 1, threads: [1, 1, 1] });
        native
    }

    #[test]
    fn the_world_of_a_cable_like_program_fills_every_entry_its_table_reaches() {
        let native = cable_like();
        let shader = translated(&native);
        let shape = shape(&native, &shader).expect("shape");
        assert!(shape.entries.contains(&Entry { place: Place::Table { slot: 1, entry: 235 }, kind: Kind::Typed(77), uav: true }), "{shape:?}");
        assert_eq!(shape.reach, [(1, 261)]);
        let w = world(&native, &shape, 1);
        let t = w.tables.iter().position(|t| t.slot == 1).expect("the table");
        assert_eq!(w.tables[t].entries.len(), 261);
        let v = w.tables[t].entries[235].expect("entry 235 holds a view");
        assert_eq!((w.views[v].kind, w.views[v].uav), (Kind::Typed(77), true));
        let roots = (shader.root_cbvs.len() + shader.root_srvs.len() + shader.root_uavs.len()) as u32;
        let h = heap_layout(&w, roots).expect("layout");
        let list = &h.words[h.starts[t] as usize..][..261];
        for (k, &word) in list.iter().enumerate() {
            let want = if k == 235 { h.view_slots[v] } else { h.null };
            assert_eq!(word, want, "entry {k}");
        }
        assert!(h.words.iter().all(|&s| s < h.size - 1) && h.roots + roots < h.size);
        // The console's table holds the typed view's descriptor there.
        let (mem, _) = console(&native, &w).expect("console");
        let table = mem.bytes(w.tables[t].address).expect("table");
        assert_eq!(table.len(), 261 * 32);
        let d: [u32; 4] = std::array::from_fn(|i| u32::from_le_bytes(table[235 * 32 + i * 4..][..4].try_into().unwrap()));
        assert_eq!(interp::decode_buffer_descriptor(d).format, 77);
        assert!(run_console(&native, &w).is_ok());
    }

    /// A dword read through a V# built around a root view's address and
    /// added to an address is an offset, so the worlds' reads stay in what
    /// they map (as the octahedral wind programs find their vertex streams).
    #[test]
    fn a_word_read_through_a_descriptor_built_around_a_root_view_is_an_offset() {
        use crate::interp::tests::vop2;
        let mut native = cable_like();
        let mut words: Vec<u32> = native.code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        // s_buffer_load_dword s20, s[16:19], 0; s_lshr_b32 s20, s20, 7;
        // v_add_nc_u32 v0, s20, v0: before the read through s[16:19] at v0.
        let at = words.iter().position(|&w| w == S_WAITCNT_LGKM0).expect("the wait") + 1;
        let [l0, l1] = smem(S_BUFFER_LOAD_DWORD, 20, 16, 0, SGPR_NULL);
        let header = [l0, l1, S_WAITCNT_LGKM0, sop2(0x20, 20, 20, 128 + 7), vop2("v_add_nc_u32", 0, 20, 0)];
        words.splice(at..at, header);
        native.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let shape = shape(&native, &translated(&native)).unwrap();
        assert!(shape.words.contains(&(Word::Root { slot: 2, byte: 0 }, Class::Offset)), "{:?}", shape.words);
        for seed in 1..=4 {
            run_console(&native, &world(&native, &shape, seed)).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        }
    }

    #[test]
    fn a_list_read_through_a_table_dword_of_0_finds_none_of_the_tables_views() {
        let native = cable_like();
        let shape = shape(&native, &translated(&native)).expect("shape");
        for seed in 0..8 {
            let w = world(&native, &shape, seed);
            let h = heap_layout(&w, 0).expect("layout");
            for (t, table) in w.tables.iter().enumerate() {
                assert_ne!(h.starts[t], 0, "seed {seed}");
                // Read so, entry k of the table is word k of the lists.
                for (k, v) in table.entries.iter().enumerate().filter_map(|(k, v)| Some((k, (*v)?))) {
                    assert_ne!(h.words[k], h.view_slots[v], "seed {seed} entry {k}");
                }
            }
        }
    }

    #[test]
    fn a_constant_view_read_by_index_is_read_at_16_bytes_an_index_as_the_host_reads_it() {
        // v2 = the constants' dword at index 3 (`buffer_load_dword idxen`),
        // stored to the raw view.
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend(smem(S_LOAD_DWORDX4, 12, 4, 32, SGPR_NULL));
        code.push(S_WAITCNT_LGKM0);
        code.push(vop1(0x001, 1, 131));
        code.extend(mubuf(BUFFER_LOAD_DWORD, 2, 1, 12, true, 0));
        code.push(S_WAITCNT_VM0);
        code.extend(buffer_store_dword(2, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1), (8, ResourceType::Cbv, 0)], &[0, 8]);
        let shape = shape(&native, &translated(&native)).expect("shape");
        let w = world(&native, &shape, 1);
        let [uav, constants] = [0, 1].map(|k| w.views[w.tables[0].entries[k].unwrap()].buffer);
        let console = run_console(&native, &w).expect("console");
        assert_eq!(console.buffers[uav][..4], w.buffers[constants].bytes[48..52]);
        // The constants, read and not written, are the world's own bytes.
        assert!(Arc::ptr_eq(&console.buffers[constants], &w.buffers[constants].bytes));
    }

    #[test]
    fn a_table_entry_from_data_is_skipped() {
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, 125));
        code.extend(smem(S_LOAD_DWORDX4, 12, 4, 32, 125));
        code.push(S_WAITCNT_LGKM0);
        code.extend(smem(S_BUFFER_LOAD_DWORD, 2, 12, 0, 125));
        code.push(S_WAITCNT_LGKM0);
        code.extend(smem(S_LOAD_DWORD, 3, 4, 0, 2));
        code.push(S_WAITCNT_LGKM0);
        code.push(vop1(0x001, 0, sgpr(3)));
        code.extend(buffer_store_dword(0, 8, 0));
        let native = table_program(&code, &[(0, ResourceType::Uav, 1), (8, ResourceType::Cbv, 0)], &[0, 8]);
        assert_eq!(shape(&native, &translated(&sum_program(false))), Err("a heap index from data".to_owned()));
    }

    /// An element of a typed view of channels of 32 bits that the program
    /// reads by index is a dword of every record the world sets by its class,
    /// as a structured view's (Gather_Classified's tile, else past every image).
    #[test]
    fn an_element_of_a_typed_view_read_by_index_is_set_by_its_class_in_every_element() {
        let mut code: Vec<u32> = s_load_dwordx4(8, 4).to_vec();
        let mut second = s_load_dwordx4(12, 4);
        second[1] |= 32;
        code.extend(second);
        code.push(S_WAITCNT_LGKM0);
        // v1 = element v0 of the typed view at entry 0; v2 = record v1 of the view at entry 1.
        code.extend(mubuf(0x00, 1, 0, 8, true, 0));
        code.push(S_WAITCNT_VM0);
        code.extend(mubuf(BUFFER_LOAD_DWORD, 2, 1, 12, true, 0));
        code.push(S_WAITCNT_VM0);
        let native = table_program(&code, &[(0, ResourceType::Srv, 4), (8, ResourceType::Srv, 4)], &[0]);
        let shape = shape(&native, &translated(&native)).unwrap();
        let place = Place::Table { slot: 1, entry: 0 };
        // (an offset, as the address of a read)
        assert!(shape.words.iter().any(|w| w.0 == Word::Field { place, byte: 0 } && matches!(w.1, Class::Offset | Class::Index)), "{:?}", shape.words);
        for seed in 1..=4 {
            let w = world(&native, &shape, seed);
            let view = w.views[w.tables[0].entries[0].expect("view")];
            assert_eq!(view.kind, Kind::Typed(22));
            let elements = w.buffers[view.buffer].bytes.chunks(4).map(|e| u32::from_le_bytes(e.try_into().unwrap()));
            assert!(elements.clone().all(|e| e % 16 == 0 && e < 256), "seed {seed}: {:?}", elements.collect::<Vec<_>>());
        }
    }

    #[test]
    fn a_view_picked_from_the_heap_by_a_field_of_every_record_lies_at_the_index_the_world_sets() {
        picked_by_a_field(&[]);
    }

    #[test]
    fn a_view_picked_by_a_field_through_a_phi_with_other_lanes_values_lies_at_the_index_the_world_sets() {
        // v1 = 7 where a lane's v1 is negative: a phi of the field and 7.
        picked_by_a_field(&where_negative(1, 1));
    }

    /// v1 = dword 2 of the thread's record (table entry 0), then `between`, << 5; the wave
    /// takes lane 0's (`v_readfirstlane_b32 s16, v1`) and stores to the heap view there.
    fn picked_by_a_field(between: &[u32]) {
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, 125));
        code.push(s_mov_b32(7, 0x80));
        code.push(S_WAITCNT_LGKM0);
        code.extend(mubuf(BUFFER_LOAD_DWORD, 1, 0, 8, true, 8));
        code.push(S_WAITCNT_VM0);
        code.extend(between);
        code.push(vop2(0x1A, 1, 133, 1));
        code.push(vop1(0x002, 16, vgpr(1)));
        code.extend(s_load_dwordx4_at(12, 6, 16));
        code.push(S_WAITCNT_LGKM0);
        code.extend([vop1(0x001, 2, 255), 0x1234_5678]);
        code.extend(buffer_store_dword(2, 12, 0));
        let mut native = table_program(&code, &[(0, ResourceType::Srv, 16)], &[0]);
        native.layout.push(RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 });
        native.io = StageIo::Cs(ComputeIo { rsrc2: 8 << 1, threads: [1, 1, 1] });
        let shape = shape(&native, &translated(&native)).expect("shape");
        let pick = Pick::Field { slot: 1, entry: 0, byte: 8, float: false };
        assert!(shape.entries.contains(&Entry { place: Place::Heap { pick, offset: 0 }, kind: Kind::Raw, uav: true }), "{shape:?}");
        let w = world(&native, &shape, 1);
        let index = w.heap.iter().position(Option::is_some).expect("the pick's view") as u32;
        let records = &w.buffers[w.views[w.tables[0].entries[0].unwrap()].buffer].bytes;
        assert!(records.chunks(16).all(|r| r[8..12] == index.to_le_bytes()), "every record names the view");
        let console = run_console(&native, &w).expect("console");
        let stored = &console.buffers[w.views[w.heap[index as usize].unwrap()].buffer];
        assert_eq!(stored[..4], 0x1234_5678u32.to_le_bytes());
    }

    #[test]
    fn a_view_picked_from_the_heap_by_an_index_read_at_a_computed_offset_lies_at_the_index_every_dword_holds() {
        // s17 = the constants' dword at byte s3 (the first lane's v0) &
        // 0xFFFF; stores to the heap view at s17.
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.push(s_mov_b32(7, 0x80));
        code.push(vop1(0x002, 3, vgpr(0)));
        code.push(S_WAITCNT_LGKM0);
        code.extend(smem(S_BUFFER_LOAD_DWORD, 17, 8, 0, 3));
        code.push(S_WAITCNT_LGKM0);
        code.extend([sop2(0x0E, 17, 17, 255), 0xFFFF, sop2(0x1E, 16, 17, 133)]);
        code.extend(s_load_dwordx4_at(12, 6, 16));
        code.push(S_WAITCNT_LGKM0);
        code.extend([vop1(0x001, 2, 255), 0x1234_5678]);
        code.extend(buffer_store_dword(2, 12, 0));
        let mut native = table_program(&code, &[(0, ResourceType::Cbv, 1)], &[0]);
        native.layout.push(RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 });
        native.io = StageIo::Cs(ComputeIo { rsrc2: 7 << 1, threads: [1, 1, 1] });
        let shape = shape(&native, &translated(&native)).expect("shape");
        let pick = Pick::Every { slot: 1, entry: 0, float: false, stride: 4, byte: 0 };
        assert!(shape.entries.contains(&Entry { place: Place::Heap { pick, offset: 0 }, kind: Kind::Raw, uav: true }), "{shape:?}");
        for seed in 1..=4 {
            let w = world(&native, &shape, seed);
            let index = w.heap.iter().position(Option::is_some).expect("the pick's view") as u32;
            let constants = &w.buffers[w.views[w.tables[0].entries[0].unwrap()].buffer].bytes;
            assert!(constants.chunks(4).all(|d| d == index.to_le_bytes()), "every dword names the view");
            let console = run_console(&native, &w).expect("console");
            let stored = &console.buffers[w.views[w.heap[index as usize].unwrap()].buffer];
            assert_eq!(stored[..4], 0x1234_5678u32.to_le_bytes());
        }
    }

    #[test]
    fn views_picked_by_two_fields_of_records_read_at_a_computed_offset_lie_at_indices_of_their_own() {
        // s[20:21] = dwords 2 and 3 of record s3 & 63 (48 bytes) of the
        // constants (s3 a root constant); a raw store through the heap view
        // at s20, a typed one (4 channels) through the view at s21.
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.push(s_mov_b32(7, 0x80));
        code.push(S_WAITCNT_LGKM0);
        code.extend([sop2(0x0E, 3, 3, 128 + 63), sop2(S_MUL_I32, 18, 3, 128 + 48)]);
        code.extend(smem(S_BUFFER_LOAD_DWORD + 1, 20, 8, 8, 18));
        code.push(S_WAITCNT_LGKM0);
        code.extend([sop2(0x1E, 20, 20, 133), sop2(0x1E, 21, 21, 133)]);
        code.extend(s_load_dwordx4_at(12, 6, 20));
        code.extend(s_load_dwordx4_at(24, 6, 21));
        code.push(S_WAITCNT_LGKM0);
        code.extend([vop1(0x001, 2, 255), 0x1234_5678]);
        code.extend(buffer_store_dword(2, 12, 0));
        code.extend(mubuf(BUFFER_STORE_FORMAT_XYZW, 2, 0, 24, true, 0));
        let mut native = table_program(&code, &[(0, ResourceType::Cbv, 1)], &[0]);
        native.layout.push(RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 });
        native.io = StageIo::Cs(ComputeIo { rsrc2: 7 << 1, threads: [1, 1, 1] });
        let shader = translated(&native);
        let shape = shape(&native, &shader).expect("shape");
        let field = |byte| Pick::Every { slot: 1, entry: 0, float: false, stride: 48, byte };
        let kind = |byte| shape.entries.iter().find(|e| e.place == Place::Heap { pick: field(byte), offset: 0 }).map(|e| e.kind);
        assert!(matches!((kind(8), kind(12)), (Some(Kind::Raw), Some(Kind::Typed(_)))), "{shape:?}");
        for seed in 1..=4 {
            let w = world(&native, &shape, seed);
            let constants = &w.buffers[w.views[w.tables[0].entries[0].unwrap()].buffer].bytes;
            let dword = |at: usize| u32::from_le_bytes(constants[at..at + 4].try_into().unwrap());
            let (raw, typed) = (dword(8), dword(12));
            assert!((0..constants.len() / 48).all(|r| (dword(r * 48 + 8), dword(r * 48 + 12)) == (raw, typed)), "every record names the views");
            assert!(raw != 0 && typed != 0 && raw != typed, "{raw} {typed}");
            let console = run_console(&native, &w).expect("console");
            let stored = |index: u32| &console.buffers[w.views[w.heap[index as usize].unwrap()].buffer];
            assert_eq!(stored(raw)[..4], 0x1234_5678u32.to_le_bytes());
            assert_ne!(stored(typed)[..], w.buffers[w.views[w.heap[typed as usize].unwrap()].buffer].bytes[..]);
        }
        #[cfg(windows)]
        {
            let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let warp = [shaders::emit::host::adapter(true).expect("WARP")];
            let seeds: Vec<u64> = (1..=4).collect();
            let runs = reference_runs(&seeds, |seed| world(&native, &shape, seed), |w| run_console(&native, w));
            let v = Prepared { native: native.clone(), shader, shape, runs }.verdict(&warp);
            assert!(matches!(v, Verdict::Equal { written: 2.., .. }), "{v:?}");
        }
    }

    #[test]
    fn views_picked_by_indices_at_an_offset_worked_out_from_a_dword_the_world_sets_lie_where_that_dword_as_0_puts_them() {
        // s16 = (the constants' dword at byte 4 >> 3) & 60; s[20:21] = the
        // constants' dwords at s16 + 8; a raw store through the heap view
        // at s20, a typed one (4 channels) through the view at s21.
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.push(s_mov_b32(7, 0x80));
        code.push(S_WAITCNT_LGKM0);
        code.extend(smem(S_BUFFER_LOAD_DWORD, 30, 8, 4, SGPR_NULL));
        code.push(S_WAITCNT_LGKM0);
        code.extend([sop2(0x20, 16, 30, 128 + 3), sop2(0x0E, 16, 16, 128 + 60)]);
        code.extend(smem(S_BUFFER_LOAD_DWORD + 1, 20, 8, 8, 16));
        code.push(S_WAITCNT_LGKM0);
        code.extend([sop2(0x1E, 20, 20, 133), sop2(0x1E, 21, 21, 133)]);
        code.extend(s_load_dwordx4_at(12, 6, 20));
        code.extend(s_load_dwordx4_at(24, 6, 21));
        code.push(S_WAITCNT_LGKM0);
        code.extend([vop1(0x001, 2, 255), 0x1234_5678]);
        code.extend(buffer_store_dword(2, 12, 0));
        code.extend(mubuf(BUFFER_STORE_FORMAT_XYZW, 2, 0, 24, true, 0));
        let mut native = table_program(&code, &[(0, ResourceType::Cbv, 1)], &[0]);
        native.layout.push(RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 });
        native.io = StageIo::Cs(ComputeIo { rsrc2: 7 << 1, threads: [1, 1, 1] });
        let shader = translated(&native);
        let shape = shape(&native, &shader).expect("shape");
        let kind = |byte| shape.entries.iter().find(|e| e.place == Place::Heap { pick: Pick::Table { slot: 1, entry: 0, byte }, offset: 0 }).map(|e| e.kind);
        assert!(matches!((kind(8), kind(12)), (Some(Kind::Raw), Some(Kind::Typed(_)))), "{shape:?}");
        assert!(shape.words.contains(&(Word::View { place: Place::Table { slot: 1, entry: 0 }, byte: 4 }, Class::Index)), "{:?}", shape.words);
        for seed in 1..=4 {
            let w = world(&native, &shape, seed);
            let constants = &w.buffers[w.views[w.tables[0].entries[0].unwrap()].buffer].bytes;
            let dword = |at: usize| u32::from_le_bytes(constants[at..at + 4].try_into().unwrap());
            let (raw, typed) = (dword(8), dword(12));
            assert!(dword(4) == 0 && raw != typed, "{} {raw} {typed}", dword(4));
            let console = run_console(&native, &w).expect("console");
            let stored = |index: u32| &console.buffers[w.views[w.heap[index as usize].unwrap()].buffer];
            assert_eq!(stored(raw)[..4], 0x1234_5678u32.to_le_bytes());
            assert_ne!(stored(typed)[..], w.buffers[w.views[w.heap[typed as usize].unwrap()].buffer].bytes[..]);
        }
        #[cfg(windows)]
        {
            let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let warp = [shaders::emit::host::adapter(true).expect("WARP")];
            let seeds: Vec<u64> = (1..=4).collect();
            let runs = reference_runs(&seeds, |seed| world(&native, &shape, seed), |w| run_console(&native, w));
            let v = Prepared { native: native.clone(), shader, shape, runs }.verdict(&warp);
            assert!(matches!(v, Verdict::Equal { written: 2.., .. }), "{v:?}");
        }
    }

    #[test]
    fn a_view_picked_at_an_offset_a_field_of_records_gives_is_picked_by_that_dword_and_the_field_is_0() {
        // s20 = dword 2 of record s3 (the first lane's v0; 48 bytes) of the
        // structured view; s22 = a lane's copy of it; a store through the
        // heap view at the constants' dword at s22 + 4.
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend(smem(S_LOAD_DWORDX4, 32, 4, 32, SGPR_NULL));
        code.push(s_mov_b32(7, 0x80));
        code.push(vop1(0x002, 3, vgpr(0)));
        code.push(S_WAITCNT_LGKM0);
        code.push(sop2(S_MUL_I32, 18, 3, 128 + 48));
        code.extend(smem(S_BUFFER_LOAD_DWORD, 20, 32, 8, 18));
        code.push(S_WAITCNT_LGKM0);
        code.extend([vop1(0x001, 1, sgpr(20)), vop1(0x002, 22, vgpr(1))]);
        code.extend(smem(S_BUFFER_LOAD_DWORD, 24, 8, 4, 22));
        code.push(S_WAITCNT_LGKM0);
        code.push(sop2(0x1E, 24, 24, 133));
        code.extend(s_load_dwordx4_at(12, 6, 24));
        code.push(S_WAITCNT_LGKM0);
        code.extend(buffer_store_dword(2, 12, 0));
        let mut native = table_program(&code, &[(0, ResourceType::Cbv, 1), (8, ResourceType::Srv, 48)], &[0]);
        native.layout.push(RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 });
        native.io = StageIo::Cs(ComputeIo { rsrc2: 7 << 1, threads: [1, 1, 1] });
        let shape = shape(&native, &translated(&native)).expect("shape");
        let pick = Pick::Table { slot: 1, entry: 0, byte: 4 };
        assert!(shape.entries.iter().any(|e| e.place == Place::Heap { pick, offset: 0 }), "{shape:?}");
        assert!(shape.words.contains(&(Word::Every { slot: 1, entry: 1, stride: 48, byte: 8 }, Class::Index)), "{shape:?}");
        for seed in 1..=4 {
            let w = world(&native, &shape, seed);
            let records = &w.buffers[w.views[w.tables[0].entries[1].unwrap()].buffer].bytes;
            assert!(records.chunks_exact(48).all(|r| r[8..12] == [0; 4]), "seed {seed}");
            assert!(run_console(&native, &w).is_ok(), "seed {seed}");
        }
    }

    #[test]
    fn a_dword_read_at_a_record_offset_the_code_computes_is_that_dword_of_every_record() {
        // s20 = dword 2 of record s3 (a root constant; 48 bytes) of the structured view, read at
        // s3 * 48 + 8; scc = s20 != 0 (as caf96a3229145fa6's loop count).
        use crate::interp::tests::op;
        let mut code = smem(S_LOAD_DWORDX4, 32, 4, 32, SGPR_NULL).to_vec();
        code.push(S_WAITCNT_LGKM0);
        code.extend([sop2(S_MUL_I32, 18, 3, 128 + 48), sop2(0x02, 18, 18, 128 + 8)]);
        code.extend(smem(S_BUFFER_LOAD_DWORD, 20, 32, 0, 18));
        code.push(S_WAITCNT_LGKM0);
        code.push(0xBF00_0000 | op(shaders::gfx10::Encoding::Sopc, "s_cmp_lg_u32") << 16 | 128 << 8 | 20);
        let native = table_program(&code, &[(8, ResourceType::Srv, 48)], &[0]);
        let shape = shape(&native, &translated(&native)).expect("shape");
        let word = Word::Field { place: Place::Table { slot: 1, entry: 1 }, byte: 8 };
        assert!(shape.words.contains(&(word, Class::Count)), "{:?}", shape.words);
        for seed in 1..=4 {
            let w = world(&native, &shape, seed);
            let records = &w.buffers[w.views[w.tables[0].entries[1].unwrap()].buffer].bytes;
            assert!(records.chunks_exact(48).all(|r| u32::from_le_bytes(r[8..12].try_into().unwrap()) <= 64), "seed {seed}");
        }
    }

    #[test]
    fn a_dword_read_at_a_strided_offset_of_a_raw_view_is_that_dword_of_every_stride() {
        // s20 = the dword at (s3 * 48) | s19 (s3 a root constant, s19 = 8 by `s_movk_i32`) of the
        // raw view; scc = s20 != 0 (as 0743686596b14ec9's table base, at a record offset | 4).
        use crate::interp::tests::op;
        use shaders::gfx10::Encoding;
        let mut code = smem(S_LOAD_DWORDX4, 32, 4, 32, SGPR_NULL).to_vec();
        code.push(S_WAITCNT_LGKM0);
        code.extend([sop2(S_MUL_I32, 18, 3, 128 + 48), 0xB000_0000 | op(Encoding::Sopk, "s_movk_i32") << 23 | 19 << 16 | 8]);
        code.push(sop2(op(Encoding::Sop2, "s_or_b32"), 18, 18, 19));
        code.extend(smem(S_BUFFER_LOAD_DWORD, 20, 32, 0, 18));
        code.push(S_WAITCNT_LGKM0);
        code.push(0xBF00_0000 | op(Encoding::Sopc, "s_cmp_lg_u32") << 16 | 128 << 8 | 20);
        let native = table_program(&code, &[(8, ResourceType::Srv, 0)], &[0]);
        let shape = shape(&native, &translated(&native)).expect("shape");
        let word = Word::Every { slot: 1, entry: 1, stride: 48, byte: 8 };
        assert!(shape.words.contains(&(word, Class::Count)), "{:?}", shape.words);
        for seed in 1..=4 {
            let w = world(&native, &shape, seed);
            let bytes = &w.buffers[w.views[w.tables[0].entries[1].unwrap()].buffer].bytes;
            assert!(bytes.chunks_exact(48).all(|r| u32::from_le_bytes(r[8..12].try_into().unwrap()) <= 64), "seed {seed}");
        }
    }

    #[test]
    fn a_heap_index_read_from_records_at_an_offset_the_code_computes_is_no_field() {
        // s20 = dword 2 of record s3 & 63 (s3 a root constant; 48 bytes) of the structured
        // view; a store through the heap view at s20, the index the world sets in each record.
        let mut code = smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL).to_vec();
        code.push(s_mov_b32(7, 0x80));
        code.push(S_WAITCNT_LGKM0);
        code.extend([sop2(0x0E, 3, 3, 128 + 63), sop2(S_MUL_I32, 18, 3, 128 + 48)]);
        code.extend(smem(S_BUFFER_LOAD_DWORD, 20, 8, 8, 18));
        code.push(S_WAITCNT_LGKM0);
        code.push(sop2(0x1E, 20, 20, 133));
        code.extend(s_load_dwordx4_at(12, 6, 20));
        code.push(S_WAITCNT_LGKM0);
        code.extend([vop1(0x001, 2, 255), 0x1234_5678]);
        code.extend(buffer_store_dword(2, 12, 0));
        let mut native = table_program(&code, &[(0, ResourceType::Srv, 48)], &[0]);
        native.layout.push(RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 });
        native.io = StageIo::Cs(ComputeIo { rsrc2: 7 << 1, threads: [1, 1, 1] });
        let shape = shape(&native, &translated(&native)).expect("shape");
        let pick = Pick::Every { slot: 1, entry: 0, float: false, stride: 48, byte: 8 };
        assert!(shape.entries.iter().any(|e| e.place == Place::Heap { pick, offset: 0 }), "{shape:?}");
        assert!(!shape.words.iter().any(|w| matches!(w.0, Word::Field { .. })), "{:?}", shape.words);
    }

    /// A heap index a select takes from one of two dwords of the constants,
    /// as the shadow mask programs' `v_readfirstlane_b32` of a `v_cndmask_b32`
    /// of two scalars: the world sets both to the index, so the store goes
    /// through the heap's view whichever the program takes.
    #[test]
    fn a_view_picked_by_a_select_of_two_dwords_is_picked_by_both() {
        use crate::interp::tests::{k, v, vop1, vop2, vopc};
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.push(s_mov_b32(7, 0x80));
        code.push(S_WAITCNT_LGKM0);
        code.extend(smem(S_BUFFER_LOAD_DWORD, 20, 8, 8, SGPR_NULL));
        code.extend(smem(S_BUFFER_LOAD_DWORD, 21, 8, 12, SGPR_NULL));
        code.push(S_WAITCNT_LGKM0);
        // v1 = s21; v2 = v0 == 0 ? v1 : s20; s24 = v2's first lane << 5.
        code.extend([vop1("v_mov_b32", 1, 21), vopc("v_cmp_eq_u32", k(0), 0), vop2("v_cndmask_b32", 2, 20, 1), vop1("v_readfirstlane_b32", 24, v(2))]);
        code.push(sop2(0x1E, 24, 24, 133));
        code.extend(s_load_dwordx4_at(12, 6, 24));
        code.push(S_WAITCNT_LGKM0);
        code.extend(buffer_store_dword(2, 12, 0));
        let mut native = table_program(&code, &[(0, ResourceType::Cbv, 1)], &[0]);
        native.layout.push(RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 });
        native.io = StageIo::Cs(ComputeIo { rsrc2: 7 << 1, threads: [1, 1, 1] });
        let shader = translated(&native);
        let shape = shape(&native, &shader).expect("shape");
        let (first, second) = (Pick::Table { slot: 1, entry: 0, byte: 8 }, Pick::Table { slot: 1, entry: 0, byte: 12 });
        assert!(shape.entries.iter().any(|e| e.place == Place::Heap { pick: first, offset: 0 }), "{shape:?}");
        assert_eq!(shape.same, [(second, first)]);
        for seed in 1..=4 {
            let w = world(&native, &shape, seed);
            let constants = &w.buffers[w.views[w.tables[0].entries[0].unwrap()].buffer].bytes;
            assert_eq!(constants[8..12], constants[12..16], "seed {seed}");
            assert!(run_console(&native, &w).is_ok(), "seed {seed}");
        }
        #[cfg(windows)]
        {
            let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let warp = [shaders::emit::host::adapter(true).expect("WARP")];
            let seeds: Vec<u64> = (1..=4).collect();
            let runs = reference_runs(&seeds, |seed| world(&native, &shape, seed), |w| run_console(&native, w));
            let v = Prepared { native: native.clone(), shader, shape, runs }.verdict(&warp);
            assert!(matches!(v, Verdict::Equal { written: 1.., .. }), "{v:?}");
        }
    }

    #[test]
    fn a_view_picked_at_an_offset_worked_out_from_a_dword_another_index_fills_is_skipped() {
        // s16 = (the constants' dword at byte 4 >> 3) & 60; a store through
        // the heap view at the second constants' dword at s16 + 8, and one
        // through the view at the first constants' dword at s3 (the first
        // lane's v0), so every dword of those, byte 4's too, holds an index.
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.extend(smem(S_LOAD_DWORDX4, 32, 4, 32, SGPR_NULL));
        code.push(s_mov_b32(7, 0x80));
        code.push(vop1(0x002, 3, vgpr(0)));
        code.push(S_WAITCNT_LGKM0);
        code.extend(smem(S_BUFFER_LOAD_DWORD, 30, 8, 4, SGPR_NULL));
        code.extend(smem(S_BUFFER_LOAD_DWORD, 21, 8, 0, 3));
        code.push(S_WAITCNT_LGKM0);
        code.extend([sop2(0x20, 16, 30, 128 + 3), sop2(0x0E, 16, 16, 128 + 60)]);
        code.extend(smem(S_BUFFER_LOAD_DWORD, 20, 32, 8, 16));
        code.push(S_WAITCNT_LGKM0);
        code.extend([sop2(0x1E, 20, 20, 133), sop2(0x1E, 21, 21, 133)]);
        code.extend(s_load_dwordx4_at(12, 6, 20));
        code.extend(s_load_dwordx4_at(24, 6, 21));
        code.push(S_WAITCNT_LGKM0);
        code.extend(buffer_store_dword(2, 12, 0));
        code.extend(buffer_store_dword(2, 24, 0));
        let mut native = table_program(&code, &[(0, ResourceType::Cbv, 1), (8, ResourceType::Cbv, 1)], &[0]);
        native.layout.push(RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 });
        native.io = StageIo::Cs(ComputeIo { rsrc2: 7 << 1, threads: [1, 1, 1] });
        assert_eq!(
            shape(&native, &translated(&native)),
            Err("views picked by indices in the same dwords of a view, or in those an index's offset is worked out from".to_owned())
        );
    }

    #[test]
    fn a_view_picked_by_an_index_at_an_offset_the_code_fixes_in_a_register_is_picked_by_that_dword() {
        // s18 = 40; s20 = the constants' (or a raw view's) dword at byte
        // s18 + 8; a store through the heap view at s20.
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.push(s_mov_b32(7, 0x80));
        code.push(s_mov_b32(18, 128 + 40));
        code.push(S_WAITCNT_LGKM0);
        code.extend(smem(S_BUFFER_LOAD_DWORD, 20, 8, 8, 18));
        code.push(S_WAITCNT_LGKM0);
        code.push(sop2(0x1E, 20, 20, 133));
        code.extend(s_load_dwordx4_at(12, 6, 20));
        code.push(S_WAITCNT_LGKM0);
        code.extend(buffer_store_dword(2, 12, 0));
        for (kind, view) in [(ResourceType::Cbv, Kind::Constants), (ResourceType::Srv, Kind::Raw)] {
            let mut native = table_program(&code, &[(0, kind, 1)], &[0]);
            native.layout.push(RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 });
            native.io = StageIo::Cs(ComputeIo { rsrc2: 7 << 1, threads: [1, 1, 1] });
            let shape = shape(&native, &translated(&native)).expect("shape");
            let pick = Pick::Table { slot: 1, entry: 0, byte: 48 };
            assert!(shape.entries.iter().any(|e| e.place == Place::Table { slot: 1, entry: 0 } && e.kind == view), "{shape:?}");
            assert!(shape.entries.iter().any(|e| e.place == Place::Heap { pick, offset: 0 }), "{shape:?}");
        }
    }

    /// Picks in one another's dwords hold one index: their views lie at it, one view.
    #[test]
    fn views_picked_by_a_field_of_records_and_a_fixed_index_dword_in_it_lie_at_one_index() {
        // s20 = dword 2 of record s3 & 63 (48 bytes) of the constants, s21 = their
        // dword 14 (byte 56: dword 2 of record 1); stores through the heap
        // views at both.
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL));
        code.push(s_mov_b32(7, 0x80));
        code.push(S_WAITCNT_LGKM0);
        code.extend([sop2(0x0E, 3, 3, 128 + 63), sop2(S_MUL_I32, 18, 3, 128 + 48)]);
        code.extend(smem(S_BUFFER_LOAD_DWORD, 20, 8, 8, 18));
        code.extend(smem(S_BUFFER_LOAD_DWORD, 21, 8, 56, SGPR_NULL));
        code.push(S_WAITCNT_LGKM0);
        code.extend([sop2(0x1E, 20, 20, 133), sop2(0x1E, 21, 21, 133)]);
        code.extend(s_load_dwordx4_at(12, 6, 20));
        code.extend(s_load_dwordx4_at(24, 6, 21));
        code.push(S_WAITCNT_LGKM0);
        code.extend(buffer_store_dword(2, 12, 0));
        code.extend(buffer_store_dword(2, 24, 0));
        let mut native = table_program(&code, &[(0, ResourceType::Cbv, 1)], &[0]);
        native.layout.push(RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 });
        native.io = StageIo::Cs(ComputeIo { rsrc2: 7 << 1, threads: [1, 1, 1] });
        let shader = translated(&native);
        let shape = shape(&native, &shader).expect("shape");
        let (every, fixed) = (Pick::Every { slot: 1, entry: 0, float: false, stride: 48, byte: 8 }, Pick::Table { slot: 1, entry: 0, byte: 56 });
        assert_eq!(shape.same, [(every, fixed)]);
        let picked: Vec<_> = shape.entries.iter().filter_map(|e| Some((e.place.pick()?, e.kind))).collect();
        assert_eq!(picked, [(fixed, Kind::Raw)]);
        for seed in 1..=4 {
            let w = world(&native, &shape, seed);
            let constants = &w.buffers[w.views[w.tables[0].entries[0].unwrap()].buffer].bytes;
            assert!(constants.chunks_exact(48).all(|r| r[8..12] == constants[56..60]), "seed {seed}");
            assert!(run_console(&native, &w).is_ok(), "seed {seed}");
        }
        #[cfg(windows)]
        {
            let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let warp = [shaders::emit::host::adapter(true).expect("WARP")];
            let seeds: Vec<u64> = (1..=4).collect();
            let runs = reference_runs(&seeds, |seed| world(&native, &shape, seed), |w| run_console(&native, w));
            let v = Prepared { native: native.clone(), shader, shape, runs }.verdict(&warp);
            assert!(matches!(v, Verdict::Equal { written: 1.., .. }), "{v:?}");
        }
    }

    #[test]
    fn a_strided_view_read_by_scalar_loads_has_records_for_every_byte_they_reach() {
        // s2 = constants dword 0; s20 = the structured view's dword at s2 * 48.
        let mut code = Vec::new();
        code.extend(smem(S_LOAD_DWORDX4, 8, 4, 0, 125));
        code.extend(smem(S_LOAD_DWORDX4, 12, 4, 32, 125));
        code.extend(smem(S_LOAD_DWORDX4, 16, 4, 64, 125));
        code.push(S_WAITCNT_LGKM0);
        code.extend(smem(S_BUFFER_LOAD_DWORD, 2, 12, 0, 125));
        code.push(S_WAITCNT_LGKM0);
        code.push(sop2(S_MUL_I32, 3, 2, 128 + 48));
        code.extend(smem(S_BUFFER_LOAD_DWORD, 20, 16, 0, 3));
        code.push(S_WAITCNT_LGKM0);
        code.push(vop1(0x001, 0, sgpr(20)));
        code.extend(buffer_store_dword(0, 8, 0));
        let used = [(0, ResourceType::Uav, 1), (8, ResourceType::Cbv, 0), (16, ResourceType::Srv, 48)];
        let native = table_program(&code, &used, &[0, 8, 16]);
        let shape = shape(&native, &translated(&native)).expect("shape");
        let place = Place::Table { slot: 1, entry: 2 };
        assert!(shape.entries.contains(&Entry { place, kind: Kind::Structured(48), uav: false }), "{shape:?}");
        assert_eq!(shape.scalar_reach, [(place, 240 * 48 + 4)]);
        for seed in 1..=8 {
            let w = world(&native, &shape, seed);
            let v = w.tables[0].entries[2].unwrap();
            let d = interp::decode_buffer_descriptor(descriptor(&w, &w.views[v])[..4].try_into().unwrap());
            assert_eq!((d.stride, d.num_records), (48, 240 * 48 + 4));
            assert!(run_console(&native, &w).is_ok(), "seed {seed}");
        }
    }

    /// A dword an index's offset is worked out with (an index, 0), read
    /// through a bit field, bounds the scalar loads it is the offset of as
    /// the world sets it, whole.
    #[test]
    fn an_index_with_a_bit_field_bounds_the_scalar_loads_it_offsets() {
        // s16 = (the constants' dword at byte 4, s30, >> 3) & 60; s20 = the constants' dword at s16 + 8; a store
        // through the heap view at s20 of the structured view's dword at byte s30.
        let mut code = smem(S_LOAD_DWORDX4, 8, 4, 0, SGPR_NULL).to_vec();
        code.extend(smem(S_LOAD_DWORDX4, 24, 4, 32, SGPR_NULL));
        code.push(s_mov_b32(7, 0x80));
        code.push(S_WAITCNT_LGKM0);
        code.extend(smem(S_BUFFER_LOAD_DWORD, 30, 8, 4, SGPR_NULL));
        code.push(S_WAITCNT_LGKM0);
        code.extend([sop2(0x20, 16, 30, 128 + 3), sop2(0x0E, 16, 16, 128 + 60)]);
        code.extend(smem(S_BUFFER_LOAD_DWORD, 20, 8, 8, 16));
        code.extend(smem(S_BUFFER_LOAD_DWORD, 28, 24, 0, 30));
        code.push(S_WAITCNT_LGKM0);
        code.push(sop2(0x1E, 20, 20, 133));
        code.extend(s_load_dwordx4_at(12, 6, 20));
        code.push(S_WAITCNT_LGKM0);
        code.push(vop1(0x001, 2, sgpr(28)));
        code.extend(buffer_store_dword(2, 12, 0));
        let mut native = table_program(&code, &[(0, ResourceType::Cbv, 1), (8, ResourceType::Srv, 48)], &[0, 8]);
        native.layout.push(RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 });
        native.io = StageIo::Cs(ComputeIo { rsrc2: 7 << 1, threads: [1, 1, 1] });
        let shape = shape(&native, &translated(&native)).expect("shape");
        let word = Word::View { place: Place::Table { slot: 1, entry: 0 }, byte: 4 };
        assert!(shape.words.contains(&(word, Class::Index)) && shape.fields.iter().any(|f| f.0 == word), "{shape:?}");
        assert_eq!(shape.scalar_reach, [(Place::Table { slot: 1, entry: 1 }, 4)]);
    }

    #[test]
    fn a_dword_lanes_store_different_values_to_is_raced() {
        // Two threads; each stores the sum plus `plus` times its thread id.
        let two = |plus: bool| {
            let mut native = sum_program(false);
            native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [2, 1, 1] });
            let mut words: Vec<u32> = native.code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            if plus {
                let store = words.len() - 1 - buffer_store_dword(0, 8, 0).len();
                words.insert(store, vop2(V_ADD_NC_U32, 0, vgpr(7), 0));
                words.insert(0, vop1(0x001, 7, vgpr(0)));
            }
            native.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            native
        };
        let native = two(false);
        let shape = shape(&native, &translated(&native)).unwrap();
        let w = world(&native, &shape, 1);
        let uav = w.views[0].buffer;
        assert_eq!(run_console(&native, &w).unwrap().raced, [], "every lane stores the same");
        assert_eq!(run_console(&two(true), &w).unwrap().raced, [(uav, 0)]);
    }

    #[test]
    fn a_dword_that_hangs_on_a_16_bit_results_high_half_is_raced() {
        let native = sum_program(false);
        let shape = shape(&native, &translated(&native)).unwrap();
        let w = world(&native, &shape, 1);
        // v0 = 0x3C00_3C00, then v_add_f16_sdwa v0, v0, v0 dst_sel:DWORD src0_sel:WORD_0
        // src1_sel:WORD_0 (0x4000 low), before the store.
        use crate::interp::tests::{LIT, vop1, vop2};
        let mut words: Vec<u32> = native.code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let store = words.len() - 1 - buffer_store_dword(0, 8, 0).len();
        words.splice(store..store, [vop1("v_mov_b32", 0, LIT), 0x3C00_3C00, vop2("v_add_f16", 0, 0xF9, 0), 6 << 8 | 4 << 16 | 4 << 24]);
        let halved = NativeProgram { code: words.iter().flat_map(|w| w.to_le_bytes()).collect(), ..native.clone() };
        assert_eq!(run_console(&native, &w).unwrap().raced, []);
        assert_eq!(run_console(&halved, &w).unwrap().raced, [(w.views[0].buffer, 0)]);
    }

    /// Two threads; thread 1 turned off, thread 0 adds what thread 1's register holds,
    /// read by a DPP (`v_mov_b32_dpp v6, v7 quad_perm:[1,1,1,1]`), to the sum it stores:
    /// with `fi:1` the dword hangs on a lane that is off and is left unjudged; with `fi:0`
    /// (`bound_ctrl`) it reads 0 and is judged.
    #[test]
    fn a_dword_that_hangs_on_a_dpp_read_of_a_lane_turned_off_is_raced() {
        use crate::interp::tests::op;
        let read = |fi: bool| {
            let mut native = sum_program(false);
            native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [2, 1, 1] });
            let mut words: Vec<u32> = native.code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let store = words.len() - 1 - buffer_store_dword(0, 8, 0).len();
            let off = 0x7C00_0000 | op(shaders::gfx10::Encoding::Vopc, "v_cmpx_ne_u32") << 17 | 7 << 9 | 129;
            let dpp = 7 | 0x55 << 8 | u32::from(fi) << 18 | 1 << 19 | 0xFF << 24;
            words.splice(store..store, [off, crate::interp::tests::vop1("v_mov_b32", 6, 0xFA), dpp, vop2(V_ADD_NC_U32, 0, vgpr(6), 0)]);
            words.insert(0, vop1(0x001, 7, vgpr(0)));
            NativeProgram { code: words.iter().flat_map(|w| w.to_le_bytes()).collect(), ..native }
        };
        let shape = shape(&read(true), &translated(&read(true))).unwrap();
        let w = world(&read(true), &shape, 1);
        assert_eq!(run_console(&read(false), &w).unwrap().raced, []);
        assert_eq!(run_console(&read(true), &w).unwrap().raced, [(w.views[0].buffer, 0)]);
    }

    #[cfg(windows)]
    #[test]
    fn host_runs_match_the_program_worked_out_by_hand_and_catch_a_planted_difference() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let hosts: Vec<_> = [false, true].into_iter().filter_map(|warp| shaders::emit::host::adapter(warp).ok()).collect();
        assert!(!hosts.is_empty(), "no SM 6.6 device");
        for heap in [false, true] {
            let native = sum_program_with(false, heap);
            let shader = translated(&native);
            let planted = translated(&sum_program_with(true, heap));
            let shape = shape(&native, &shader).unwrap();
            let make = |seed| world(&native, &shape, seed);
            let hosts = &hosts;
            fn on<'a>(hosts: &'a [shaders::emit::host::Host], s: &'a HostShader) -> impl Fn(&World) -> Result<Vec<Vec<Vec<u8>>>, String> + 'a {
                move |w| hosts.iter().map(|h| host::run(h, s, w)).collect()
            }
            let seeds = [1, 2, 3];
            let v = judge(&seeds, make, |w| Ok(by_hand(w, false).into()), on(hosts, &shader), Tolerance::default());
            assert_eq!(v, Verdict::Equal { seeds: 3, dropped: 0, approximate: 0, noisy: 0, raced: 0, written: 3, console: 3 });
            // The planted program against the right one.
            let reference = |w: &World| host::run(&hosts[0], &shader, w).map(Into::into);
            let v = judge(&seeds, make, reference, on(hosts, &planted), Tolerance::default());
            let Verdict::Differs { seed: 1, mismatches, total: 1, .. } = v else { panic!("{v:?}") };
            assert_eq!((mismatches[0].buffer, mismatches[0].dword), (make(1).views[0].buffer, 0));
            assert_eq!(mismatches[0].host, mismatches[0].console.wrapping_add(1));
        }
    }
    /// A geometry program's world drawn on WARP, then the card: the vertices
    /// it emits (each triangle with x negated) are the reference's, and a
    /// program that does not negate x differs from it there.
    #[cfg(windows)]
    #[test]
    fn a_geometry_programs_emitted_vertices_are_the_references_and_a_planted_difference_shows() {
        use shaders::emit::render_tests::{generic, geometry, position};
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let hosts: Vec<_> = [true, false].into_iter().filter_map(|warp| shaders::emit::host::adapter(warp).ok()).collect();
        assert!(!hosts.is_empty(), "no SM 6.6 device");
        let mirror = shaders::geometry::tests::mirror_gs();
        // The same program, each `v_xor_b32` of the sign bit of x one of 0.
        let mut same = mirror.clone();
        let xor = [0x3A28_28FFu32, 0x8000_0000].map(u32::to_le_bytes).concat();
        let xors: Vec<usize> = (0..same.code.len()).step_by(4).filter(|&at| same.code[at..].starts_with(&xor)).collect();
        assert_eq!(xors.len(), 3, "one each vertex");
        for at in xors {
            same.code[at + 4..at + 8].fill(0);
        }
        let translated = |p: &NativeProgram| geometry(p, &[position(0), generic(0, 1, 1)], &[position(0), generic(0, 1, 4)]).expect("translate");
        let (shader, planted) = (translated(&mirror), translated(&same));
        let shape = shape(&mirror, &shader).unwrap();
        let d = shape.draw.clone().expect("a draw");
        assert_eq!(d.stream, [(12, 0), (12, 1), (12, 2), (12, 3), (32, 0), (32, 1), (32, 2), (32, 3)].map(|(t, ch)| (t, ch, Part::Whole)));
        let make = |seed| world(&mirror, &shape, seed);
        let reference = |w: &World| run_geometry(&mirror, &d, w);
        let on = |s: &HostShader| {
            let hosts = &hosts;
            let s = s.clone();
            move |w: &World| hosts.iter().map(|h| host::run(h, &s, w)).collect::<Result<Vec<_>, _>>()
        };
        let v = judge(&[1, 2], make, reference, on(&shader), Tolerance::default());
        // Of a vertex's eight dwords the two zeros of its parameter change nothing.
        let written = (2 * TRIANGLES * 3 * 6) as usize;
        assert_eq!(v, Verdict::Equal { seeds: 2, dropped: 0, approximate: 0, noisy: 0, raced: 0, written, console: written });
        let v = judge(&[1], make, reference, on(&planted), Tolerance::default());
        let Verdict::Differs { mismatches, total, .. } = v else { panic!("{v:?}") };
        assert_eq!(total, (TRIANGLES * 3) as usize, "each vertex's x");
        assert_eq!(mismatches[0].host, mismatches[0].console ^ 0x8000_0000);
    }

    /// `exp <target> v[srcs]` with the channels of `en`.
    pub(crate) fn exp(target: u8, en: u8, done: bool, srcs: [u8; 4]) -> [u32; 2] {
        [0xF800_0000 | u32::from(en) | u32::from(target) << 4 | u32::from(done) << 11, u32::from_le_bytes(srcs)]
    }

    /// What [`vertex_program`] is made with: `v_add_f32` in place of the
    /// `v_mul_f32` of parameter 0's x, or `v_fmac_f32` onto a.x there, its
    /// w a register nothing loads, or no call of the fetch shader.
    #[derive(Clone, Copy, PartialEq)]
    pub(crate) enum Vertex {
        Right,
        Planted,
        Negative,
        Fused,
        Unloaded,
        NoCall,
    }

    /// A mesh program of 128 threads in waves of 64 (its console container of signatures,
    /// the program, its translation), with two root constants (s8, s9), that sends the
    /// counts `vertices` and `primitives` from wave 0 and whose thread n exports
    ///
    /// * the position (n, s8, 0.5, 1);
    /// * parameter 0, register 1: (n * s8, 1 / n);
    /// * parameter 1, register 2, an integer: n + s9 + the group input (v5's first lane);
    /// * per primitive, parameter 2, primitive register 0, an integer: n + 7;
    /// * the primitive (n, n + 1, n + 2), culled where n & 3 is 3, from the
    ///   lanes below `primitives` (as compilers guard it), or with `unguarded` every lane.
    pub(crate) fn mesh_program(vertices: u32, primitives: u32, unguarded: bool) -> (Vec<u8>, NativeProgram, HostShader) {
        use crate::interp::tests::{LIT, k, sop1, sop2, sopc, sopp, v, vop1, vop2, vop3, vopc};
        use shaders::emit::container::{self, SigElement};
        use shaders::native::{MeshIo, Usage, VsOutput};
        let mut words = vec![vop1("v_readfirstlane_b32", 6, v(5))];
        words.extend(vop3("v_mbcnt_lo_u32_b32", 0, [193, 128, 0]));
        words.extend(vop3("v_mbcnt_hi_u32_b32", 0, [193, v(0), 0]));
        words.extend([sop2("s_bfe_u32", 4, 3, LIT), 4 << 16 | 24, sop2("s_lshl_b32", 5, 4, k(6)), vop2("v_add_nc_u32", 0, 5, 0)]);
        words.extend([sopc("s_cmp_eq_u32", 4, k(0)), sopp("s_cbranch_scc0", 3), sop1("s_mov_b32", 124, LIT), vertices | primitives << 12, sopp("s_sendmsg", 9)]);
        words.extend([vop1("v_cvt_f32_u32", 1, v(0)), vop1("v_mov_b32", 2, 8), vop1("v_mov_b32", 3, 240), vop1("v_mov_b32", 4, 242)]);
        words.extend(exp(12, 0xF, false, [1, 2, 3, 4]));
        words.extend([vop2("v_mul_f32", 15, v(1), 2), vop1("v_rcp_f32", 16, v(1)), vop2("v_add_nc_u32", 7, 9, 0), vop2("v_add_nc_u32", 7, 6, 7)]);
        words.extend(exp(32, 0x3, false, [15, 16, 0, 0]));
        words.extend(exp(33, 0x1, false, [7, 0, 0, 0]));
        words.push(vop2("v_add_nc_u32", 14, k(7), 0));
        words.extend(exp(34, 0x1, false, [14, 0, 0, 0]));
        words.extend([vop2("v_add_nc_u32", 8, k(1), 0), vop2("v_add_nc_u32", 9, k(2), 0), vop2("v_lshlrev_b32", 8, k(10), 8), vop2("v_lshlrev_b32", 9, k(20), 9)]);
        words.extend([vop2("v_or_b32", 10, v(8), 0), vop2("v_or_b32", 10, v(9), 10)]);
        words.extend([vop2("v_and_b32", 11, k(3), 0), vopc("v_cmp_eq_u32", k(3), 11), vop1("v_mov_b32", 13, LIT), 0x8000_0000]);
        words.extend([vop2("v_cndmask_b32", 12, k(0), 13), vop2("v_or_b32", 10, v(12), 10)]);
        if !unguarded {
            words.extend([vopc("v_cmp_gt_u32", LIT, 0), primitives, sop1("s_and_saveexec_b64", 20, 106)]);
        }
        words.extend(exp(20, 0x1, true, [10, 0, 0, 0]));
        words.push(S_ENDPGM);
        let element = |name: &str, kind, comp, row, cols| SigElement { name: name.into(), index: 0, kind, comp, interp: 0, row: Some(row), col: 0, cols, usage: 0, half: false };
        let osg1 = container::signature(&[element("SV_Position", 3, 9, 0, 4), element("P", 0, 9, 1, 2), element("N", 0, 5, 2, 1)], false);
        let psg1 = container::signature(&[element("Q", 0, 5, 0, 1)], false);
        let bytes = container::build(&[(b"OSG1", &osg1), (b"PSG1", &psg1)]);
        let output = |row, param| VsOutput { usage: Usage::Generic, row, param, fp16: false, pack2: false, row2: row };
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: true,
            vgprs: 32,
            layout: vec![RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }],
            used: Vec::new(),
            io: StageIo::Ms(MeshIo { outputs: vec![output(1, 0), output(2, 1), output(0, 0x82)], clip_cntl: 0, threads: 128, max_vertices: 128, max_primitives: 128, topology: 2, lds_bytes: 0 }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let shader = translated_in(&shaders::Container::parse(&bytes).expect("container"), &native);
        (bytes, native, shader)
    }

    /// [`mesh_program`]'s shape with its draw.
    fn mesh_shape(program: &(Vec<u8>, NativeProgram, HostShader)) -> Shape {
        let (bytes, native, shader) = program;
        let mut shape = shape(native, shader).unwrap();
        shape.draw = Some(mesh_draw(bytes, native, shader).unwrap());
        shape
    }

    #[test]
    fn a_mesh_programs_draw_captures_the_channels_it_exports() {
        let program = mesh_program(128, 128, false);
        let m = mesh_shape(&program).draw.unwrap().mesh.unwrap();
        let whole = |t, ch| Some((t, ch, Part::Whole));
        assert_eq!(m.vertex, [whole(12, 0), whole(12, 1), whole(12, 2), whole(12, 3), whole(32, 0), whole(32, 1), None, None, whole(33, 0), None, None, None]);
        assert_eq!(m.primitive, [whole(34, 0), None, None, None]);
        assert_eq!((m.threads, m.stride, m.slot()), (128, 128, 20));
    }

    /// What [`mesh_program`] leaves in the capture of world `w`: each slot's dwords, `None`
    /// where the console's is not said.
    fn mesh_by_hand(w: &World, vertices: u32, primitives: u32) -> Vec<Option<u32>> {
        let c = &w.constants[0].1;
        // f32 denormals flushed, as the console's float arithmetic does.
        let ftz = |x: f32| if x.is_subnormal() { f32::from_bits(x.to_bits() & 0x8000_0000) } else { x };
        let mut out = Vec::new();
        for g in 0..w.groups[0] {
            for n in 0..128u32 {
                let x = n as f32;
                let vertex = [x.to_bits(), c[0], 0.5f32.to_bits(), 1f32.to_bits(), ftz(x * ftz(f32::from_bits(c[0]))).to_bits(), (1.0 / x).to_bits()];
                let id = n.wrapping_add(c[1]).wrapping_add(128 * g);
                let said = n < vertices;
                out.extend(vertex.into_iter().chain([0, 0, id, 0, 0, 0]).enumerate().map(|(i, d)| (said && matches!(i, 0..=5 | 8)).then_some(d)));
                let culled = n & 3 == 3;
                let corners = match () {
                    _ if n >= primitives => None,
                    _ if culled => Some([0; 3]),
                    _ if n + 2 >= vertices => None,
                    _ => Some([n, n + 1, n + 2]),
                };
                out.extend((0..3).map(|i| corners.map(|c| c[i])));
                out.push(Some([vertices, primitives].get(n as usize).copied().unwrap_or(0)));
                out.push((n < primitives && !culled && corners.is_some()).then_some(n + 7));
                out.extend([None; 3]);
            }
        }
        out
    }

    /// The reference's capture of [`mesh_program`]: each lane's vertex and primitive and the
    /// counts, the dwords it does not say not compared (raced), what lanes past the counts
    /// export among them.
    #[test]
    fn a_mesh_programs_reference_captures_each_lanes_vertex_and_primitive() {
        for (vertices, primitives, unguarded) in [(128, 128, false), (100, 90, false), (100, 90, true)] {
            let program = mesh_program(vertices, primitives, unguarded);
            let shape = mesh_shape(&program);
            let w = world(&program.1, &shape, 1);
            let c = run_mesh(&program.1, shape.draw.as_ref().unwrap(), &w).unwrap_or_else(|e| panic!("{e}"));
            let stream = w.drawn.unwrap().stream;
            let got: Vec<Option<u32>> = c.buffers[stream]
                .chunks(4)
                .enumerate()
                .map(|(i, d)| c.raced.binary_search(&(stream, i)).is_err().then(|| u32::from_le_bytes(d.try_into().unwrap())))
                .collect();
            let want = mesh_by_hand(&w, vertices, primitives);
            // (but the reciprocal, which the console approximates)
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(a.is_some(), b.is_some(), "{vertices} {primitives}: dword {i} said");
                if i % 20 != 5 {
                    assert_eq!(a, b, "{vertices} {primitives}: dword {i}");
                }
            }
        }
    }

    /// The capture's slots on WARP and the card, against the reference's: the outputs
    /// stored by the rewritten translation as the reference lays them out, and the counts
    /// it draws, those the program sends (lanes past them exporting or not).
    #[cfg(windows)]
    #[test]
    fn a_mesh_programs_translation_matches_the_reference() {
        for (vertices, primitives, unguarded) in [(128, 128, false), (100, 90, false), (100, 90, true)] {
            let program = mesh_program(vertices, primitives, unguarded);
            let shape = mesh_shape(&program);
            let (_, native, shader) = program;
            let runs = reference_runs(&[1, 2], |seed| world(&native, &shape, seed), |w| reference(&native, &shape, w, false));
            let p = Prepared { native, shader, shape, runs };
            // WARP first, the card only once it agrees.
            for host in [true, false].into_iter().filter_map(|warp| shaders::emit::host::adapter(warp).ok()) {
                let v = p.verdict(&[host]);
                assert!(matches!(v, Verdict::Equal { .. }), "{vertices} {primitives} {unguarded}: {v:?}");
            }
        }
    }

    /// The outputs of a vertex of [`vertex_program`], in stream order.
    const VERTEX_DWORDS: usize = 12;

    /// A vertex program (its console container of signatures, the program,
    /// its translation) with attributes a (two floats, v4 and v5) and b (an
    /// integer, v6), which the fetch shader it calls at `s[4:5]` loads, and
    /// two root constants (s8 a float, s9 an integer), which exports
    ///
    /// * the position (s8 + a.x, the vertex id, the instance id, 1);
    /// * parameter 0, register 1: (a.y * a.y, 1 / a.y, s9 + b, (1 / a.y) * a.x);
    /// * parameter 1, register 2, 16-bit: 1.5 in the low half of its dword
    ///   (the high half another number);
    /// * parameter 2, registers 3 and 4, 16-bit and packed: (0.5, the vertex
    ///   id) in the halves of its first dword and the instance id in the low
    ///   half of its second (the high half whatever v18 held).
    pub(crate) fn vertex_program(variant: Vertex) -> (Vec<u8>, NativeProgram, HostShader) {
        use shaders::emit::container::{self, SigElement};
        use crate::interp::tests::{sop1, v, vop1, vop2};
        use shaders::native::{Usage, VsInput, VsOutput};
        let x = if variant == Vertex::Planted { "v_add_f32" } else { "v_mul_f32" };
        let mut words = if variant == Vertex::NoCall { Vec::new() } else { vec![sop1("s_swappc_b64", 4, 4)] };
        words.extend([vop2("v_add_f32", 8, 8, 4), vop1("v_cvt_f32_u32", 9, v(0)), vop1("v_cvt_f32_u32", 10, v(3)), vop1("v_mov_b32", 11, 242)]);
        words.extend(exp(12, 0xF, true, [8, 9, 10, 11]));
        if variant == Vertex::Fused {
            words.extend([vop1("v_mov_b32", 12, v(4)), vop2("v_fmac_f32", 12, v(5), 5)]);
        } else {
            words.push(vop2(x, 12, v(5), 5));
        }
        words.extend([vop1("v_rcp_f32", 13, v(5)), vop2("v_add_nc_u32", 14, 9, 6), vop2("v_mul_f32", 15, v(13), 4)]);
        if variant == Vertex::Negative {
            words.extend(where_negative(6, 14));
        }
        words.extend(exp(32, 0xF, false, [12, 13, 14, if variant == Vertex::Unloaded { 20 } else { 15 }]));
        words.extend([vop1("v_mov_b32", 16, 255), 0x7777_3E00]);
        words.extend(exp(33, 0x1, false, [16, 0, 0, 0]));
        // v17 = f16(id) << 16 | f16(0.5); v18's low half = f16(instance).
        words.extend([vop1("v_cvt_f16_f32", 17, v(9)), vop2("v_lshlrev_b32", 17, 144, 17), vop2("v_or_b32", 17, 255, 17), 0x3800]);
        words.push(vop1("v_cvt_f16_f32", 18, v(10)));
        words.extend(exp(34, 0x3, false, [17, 18, 0, 0]));
        words.push(S_ENDPGM);
        let element = |name: &str, kind, comp, row, cols| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp: 0,
            row: Some(row),
            col: 0,
            cols,
            usage: 0,
            half: false,
        };
        let isg1 = container::signature(&[element("A", 0, 9, 0, 2), element("B", 0, 5, 1, 1)], true);
        // Parameter 0's register holds two elements, the second from column 2.
        let s = SigElement { col: 2, ..element("S", 0, 9, 1, 2) };
        let outputs = [element("SV_Position", 3, 9, 0, 4), element("P", 0, 9, 1, 2), s, element("H", 0, 9, 2, 1), element("Q", 0, 9, 3, 2), element("R", 0, 9, 4, 1)];
        let mut osg1 = container::signature(&outputs, false);
        // Registers 2 to 4 are 16-bit floats on the console (component type 6).
        for k in 3..6 {
            osg1[8 + 32 * k + 16] = 6;
        }
        let bytes = container::build(&[(b"ISG1", &isg1), (b"OSG1", &osg1)]);
        let output = |row, param, fp16, pack2| VsOutput { usage: Usage::Generic, row, param, fp16, pack2, row2: row };
        let native = NativeProgram {
            stage: HwStage::Vs,
            wave64: true,
            vgprs: 32,
            layout: vec![RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 8, slot: 0 }],
            used: Vec::new(),
            io: StageIo::Vs {
                inputs: vec![
                    VsInput { usage: Usage::Generic, row: 0, mask: 0b11, vgpr: 4 },
                    VsInput { usage: Usage::Generic, row: 1, mask: 0b1, vgpr: 6 },
                ],
                outputs: vec![output(1, 0, false, false), output(2, 1, true, false), output(3, 2, true, true)],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let shader = translated_in(&shaders::Container::parse(&bytes).expect("container"), &native);
        (bytes, native, shader)
    }

    /// The shape of [`vertex_program`] with its draw.
    fn vertex_shape(program: &(Vec<u8>, NativeProgram, HostShader)) -> Shape {
        let (bytes, native, shader) = program;
        let mut shape = shape(native, shader).unwrap();
        shape.draw = Some(vertex_draw(bytes, native, shader).unwrap());
        shape
    }

    /// What [`vertex_program`] exports in world `w`, worked out by hand:
    /// the stream output buffer.
    fn vertices_by_hand(w: &World) -> Vec<u8> {
        let drawn = w.drawn.unwrap();
        let c = &w.constants[0].1;
        let f = f32::from_bits;
        let mut out = Vec::new();
        for instance in 0..drawn.instances {
            for (n, item) in w.buffers[drawn.vertices].bytes.chunks(12).enumerate() {
                let [x, y, b] = [0, 4, 8].map(|at| u32::from_le_bytes(item[at..at + 4].try_into().unwrap()));
                let (x, y, id, instance) = (f(x), f(y), n as f32, instance as f32);
                let position = [f(c[0]) + x, id, instance, 1.0];
                let p = [(y * y).to_bits(), (1.0 / y).to_bits(), c[1].wrapping_add(b), (1.0 / y * x).to_bits()];
                out.extend(position.map(f32::to_bits).into_iter().chain(p).chain([1.5, 0.5, id, instance].map(f32::to_bits)));
            }
        }
        out.into_iter().flat_map(u32::to_le_bytes).collect()
    }

    #[test]
    fn a_vertex_programs_draw_streams_the_channels_it_exports_from_where_the_stage_data_puts_them() {
        let (bytes, native, shader) = vertex_program(Vertex::Right);
        let d = vertex_draw(&bytes, &native, &shader).unwrap();
        let v = d.vertex.clone().unwrap();
        assert_eq!(v.attributes, [(Some(4), true), (Some(5), true), (Some(6), false)]);
        assert_eq!(v.fetch, Some(4));
        let (bytes, native, shader) = vertex_program(Vertex::NoCall);
        assert_eq!(vertex_draw(&bytes, &native, &shader).unwrap().vertex.unwrap().fetch, None);
        let (bytes, native, shader) = vertex_program(Vertex::Right);
        let whole = |t, ch| (t, ch, Part::Whole);
        let mut stream = vec![whole(12, 0), whole(12, 1), whole(12, 2), whole(12, 3), whole(32, 0), whole(32, 1), whole(32, 2), whole(32, 3)];
        // Register 2 from the low half of parameter 1; registers 3 (two
        // columns) and 4 from the halves of parameter 2's dwords.
        stream.extend([(33, 0, Part::Low), (34, 0, Part::Low), (34, 0, Part::High), (34, 1, Part::Low)]);
        assert_eq!(d.stream, stream);
        assert_eq!(d.stream.len(), VERTEX_DWORDS);
        assert_eq!(v.streamed, [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (2, 2), (2, 3), (3, 0), (4, 0), (4, 1), (5, 0)]);
        // A channel the program does not export is not streamed: parameter 0 without its z.
        let mut narrow = native.clone();
        let at = (0..narrow.code.len()).step_by(4).find(|&at| narrow.code[at..at + 4] == exp(32, 0xF, false, [0; 4])[0].to_le_bytes()).unwrap();
        narrow.code[at] &= !0x4;
        let d = vertex_draw(&bytes, &narrow, &shader).unwrap();
        assert!(!d.stream.contains(&whole(32, 2)) && d.stream.len() == VERTEX_DWORDS - 1);
        assert!(!d.vertex.unwrap().streamed.contains(&(2, 2)));
        // The halves as 32-bit floats.
        assert_eq!([Part::Whole, Part::Low, Part::High].map(|p| p.of(0xC000_3E00)), [0xC000_3E00, 1.5f32.to_bits(), (-2f32).to_bits()]);
    }

    /// A row the stage data names twice, a float beside an integer: the float's channels are
    /// streamed from the first entry's parameter, the integer's from the later one's.
    #[test]
    fn a_row_named_twice_streams_its_integer_from_the_later_parameter() {
        use shaders::emit::container::{self, SigElement};
        use shaders::native::{Usage, VsOutput};
        let mut words = exp(12, 0xF, true, [0; 4]).to_vec();
        words.extend(exp(32, 0xF, false, [0; 4]));
        words.extend(exp(33, 0xF, false, [0; 4]));
        words.push(S_ENDPGM);
        let element = |name: &str, kind, comp, row, col, cols| SigElement { name: name.into(), index: 0, kind, comp, interp: 0, row: Some(row), col, cols, usage: 0, half: false };
        let osg1 = container::signature(&[element("SV_Position", 3, 9, 0, 0, 4), element("T", 0, 9, 1, 0, 2), element("N", 0, 5, 1, 2, 2)], false);
        let bytes = container::build(&[(b"OSG1", &osg1)]);
        let output = |param| VsOutput { usage: Usage::Generic, row: 1, param, fp16: false, pack2: false, row2: 1 };
        let native = NativeProgram {
            stage: HwStage::Vs,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Vs { inputs: Vec::new(), outputs: vec![output(0), output(1)] },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let shader = translated_in(&shaders::Container::parse(&bytes).expect("container"), &native);
        let whole = |t, ch| (t, ch, Part::Whole);
        let stream = [whole(12, 0), whole(12, 1), whole(12, 2), whole(12, 3), whole(32, 0), whole(32, 1), whole(33, 2), whole(33, 3)];
        assert_eq!(vertex_draw(&bytes, &native, &shader).unwrap().stream, stream);
    }

    #[test]
    fn the_vertex_reference_exports_what_the_program_computes_and_marks_what_hangs_on_the_reciprocal() {
        // (The attributes loaded at the call of the fetch shader, or there from the start.)
        for (variant, seed) in [(Vertex::Right, 1), (Vertex::Right, 2), (Vertex::NoCall, 1)] {
            let program = vertex_program(variant);
            let shape = vertex_shape(&program);
            let d = shape.draw.as_ref().unwrap();
            let w = world(&program.1, &shape, seed);
            let drawn = w.drawn.unwrap();
            assert_eq!((w.buffers[drawn.vertices].bytes.len(), drawn.stride, drawn.instances), (12 * VERTICES as usize, 12, INSTANCES));
            let c = run_vertex(&program.1, d, &w).unwrap();
            assert_eq!(*c.buffers[drawn.stream], vertices_by_hand(&w), "seed {seed}");
            assert_eq!(c.buffers[drawn.stream].len(), (VERTICES * INSTANCES) as usize * VERTEX_DWORDS * 4);
            // Only the reciprocal (dword 5 of a vertex) and its product (7)
            // move with the reciprocal's last place; every reciprocal does.
            let approximate = c.approximate.unwrap();
            assert!(approximate.iter().all(|&(b, at)| b == drawn.stream && matches!(at % VERTEX_DWORDS, 5 | 7)), "{approximate:?}");
            assert_eq!(approximate.iter().filter(|a| a.1 % VERTEX_DWORDS == 5).count(), (VERTICES * INSTANCES) as usize);
            assert_eq!(c.unfused, None);
        }
        // A fused multiply-add (parameter 0's x: a.y * a.y + a.x), and
        // beside the console's result the one of a host that does not fuse.
        let program = vertex_program(Vertex::Fused);
        let shape = vertex_shape(&program);
        let w = world(&program.1, &shape, 1);
        let drawn = w.drawn.unwrap();
        let by_hand = |fused: bool| {
            let mut out = vertices_by_hand(&w);
            let items: Vec<[f32; 2]> = w.buffers[drawn.vertices].bytes.chunks(12).map(|i| [0, 4].map(|at| f32::from_le_bytes(i[at..at + 4].try_into().unwrap()))).collect();
            for (vertex, [x, y]) in items.iter().cycle().take(items.len() * INSTANCES as usize).enumerate() {
                let r = if fused { y.mul_add(*y, *x) } else { y * y + x };
                out[(vertex * VERTEX_DWORDS + 4) * 4..][..4].copy_from_slice(&r.to_le_bytes());
            }
            out
        };
        let c = run_vertex(&program.1, shape.draw.as_ref().unwrap(), &w).unwrap();
        assert_eq!(*c.buffers[drawn.stream], by_hand(true));
        assert_eq!(*c.unfused.unwrap()[drawn.stream], by_hand(false));
        assert_ne!(by_hand(true), by_hand(false));
    }

    /// A vertex program that reads the view at entry 0 of its table (user
    /// data `s10`) typed (`buffer_load_format_x`) where its constant `s9` is
    /// not 0 and untyped (`buffer_load_dword`) where it is, either way the
    /// element its vertex id counts, which it exports as the position's x.
    fn two_way_program() -> (Vec<u8>, NativeProgram, HostShader) {
        use shaders::emit::container::{self, SigElement};
        use shaders::gfx10::Encoding;
        use interp::tests::op;
        let mut words = vec![s_mov_b32(11, 0x80)];
        words.extend(s_load_dwordx4(12, 10));
        words.push(S_WAITCNT_LGKM0);
        // s_cmp_eq_u32 s9, 0; s_cbranch_scc1 over the typed load and its branch.
        words.push(0xBF00_0000 | op(Encoding::Sopc, "s_cmp_eq_u32") << 16 | 0x80 << 8 | 9);
        words.push(0xBF80_0000 | op(Encoding::Sopp, "s_cbranch_scc1") << 16 | 3);
        words.extend(mubuf(0x00, 1, 0, 12, true, 0));
        words.push(0xBF80_0000 | op(Encoding::Sopp, "s_branch") << 16 | 2);
        words.extend(mubuf(0x0C, 1, 0, 12, true, 0));
        words.push(S_WAITCNT_VM0);
        words.push(interp::tests::vop1("v_mov_b32", 3, 242));
        words.extend(exp(12, 0xF, true, [1, 1, 1, 3]));
        words.push(S_ENDPGM);
        let position = SigElement { name: "SV_Position".into(), index: 0, kind: 3, comp: 9, interp: 0, row: Some(0), col: 0, cols: 4, usage: 0, half: false };
        let bytes = container::build(&[(b"ISG1", &container::signature(&[], true)), (b"OSG1", &container::signature(&[position], false))]);
        let native = NativeProgram {
            stage: HwStage::Vs,
            wave64: true,
            vgprs: 8,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 8, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 10, slot: 1 },
            ],
            used: vec![UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 4, dwords: 4, user_data: 10, slot: 1 }],
            io: StageIo::Vs { inputs: Vec::new(), outputs: Vec::new() },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let shader = translated_in(&shaders::Container::parse(&bytes).expect("container"), &native);
        (bytes, native, shader)
    }

    #[test]
    fn a_view_a_program_reads_both_ways_is_of_one_kind_in_a_world_and_a_read_the_other_way_is_refused_unless_of_dwords() {
        let program = two_way_program();
        let shape = vertex_shape(&program);
        let place = Place::Table { slot: 1, entry: 0 };
        assert_eq!(shape.untyped, [(place, Kind::Structured(4))]);
        assert_eq!(shape.entries.iter().find(|e| e.place == place).expect("entry").kind, Kind::Typed(22));
        let d = shape.draw.as_ref().unwrap();
        for seed in [1, 2, 3, 4] {
            // The view: typed in the worlds of odd seeds; of dwords either way, read either way.
            let typed = seed % 2 == 1;
            for reads_typed in [true, false] {
                let mut w = world(&program.1, &shape, seed);
                let view = w.views[w.tables[0].entries[0].expect("view")];
                assert_eq!(view.kind, if typed { Kind::Typed(22) } else { Kind::Structured(4) }, "seed {seed}");
                w.constants[0].1[1] = u32::from(reads_typed);
                // Each vertex's x: the element its id counts.
                let r = run_vertex(&program.1, d, &w).unwrap();
                let (stream, elements) = (&r.buffers[w.drawn.unwrap().stream], &w.buffers[view.buffer].bytes);
                for n in 0..VERTICES as usize {
                    assert_eq!(stream[16 * n..][..4], *elements.get(4 * n..4 * n + 4).unwrap_or(&[0; 4]), "seed {seed}, vertex {n}");
                }
            }
        }
        // A compute program's too, whose run here reads it both ways in every world: of one
        // channel, read in each; of four, refused in the typed one (of 16 bytes an element).
        for (load, seed, refused) in [(0x00, 1, false), (0x00, 2, false), (0x03, 1, true)] {
            let mut code: Vec<u32> = s_load_dwordx4(8, 4).to_vec();
            code.push(S_WAITCNT_LGKM0);
            code.extend(mubuf(load, 1, 0, 8, true, 0));
            code.extend(mubuf(0x0C, 5, 0, 8, true, 0));
            code.push(S_WAITCNT_VM0);
            let native = table_program(&code, &[(0, ResourceType::Srv, 4)], &[0]);
            let shape = super::shape(&native, &translated(&native)).unwrap();
            assert_eq!(shape.untyped, [(place, Kind::Structured(4))]);
            let w = world(&native, &shape, seed);
            let label = &w.buffers[w.views[w.tables[0].entries[0].expect("view")].buffer].label;
            let expected = refused.then(|| format!("the typed view of this world at {label} read untyped"));
            assert_eq!(run_console(&native, &w).err(), expected, "load {load:#x}, seed {seed}");
        }
        // A raw view read by a `tbuffer` load (its format the instruction's, which the host's
        // translation converts from raw bytes), and untyped: never typed.
        let mut code: Vec<u32> = s_load_dwordx4(8, 4).to_vec();
        code.push(S_WAITCNT_LGKM0);
        code.extend(mtbuf_at(0, 1, 0, 8, 22, false, 0));
        code.extend(mubuf(0x0C, 5, 0, 8, false, 4));
        code.push(S_WAITCNT_VM0);
        let native = table_program(&code, &[(0, ResourceType::Srv, 0)], &[0]);
        let shape = super::shape(&native, &translated(&native)).unwrap();
        assert!(shape.untyped.is_empty() && shape.entries.iter().all(|e| e.kind == Kind::Raw), "{shape:?}");
        assert_eq!(run_console(&native, &world(&native, &shape, 1)).err(), None);
    }

    #[test]
    fn a_vertex_export_of_a_register_nothing_loads_is_unsupported_at_the_export() {
        let program = vertex_program(Vertex::Unloaded);
        let shape = vertex_shape(&program);
        let w = world(&program.1, &shape, 1);
        let e = run_vertex(&program.1, shape.draw.as_ref().unwrap(), &w).unwrap_err();
        // The export of parameter 0: after the call, four instructions, pos0 (two words) and four more.
        assert_eq!(e, "interpreter unsupported: a result that depends on a register nothing loads at 0x2c");
        let v = judge(&[1, 2], |seed| world(&program.1, &shape, seed), |w| run_vertex(&program.1, shape.draw.as_ref().unwrap(), w), |_| panic!("no host run"), Tolerance::default());
        assert_eq!(v, Verdict::Unsupported { what: e });
    }

    /// A reference that says which dwords are approximate ([`run_vertex`])
    /// gives the tolerance to those alone: a host off by a unit in the last
    /// place there is equal, anywhere else it differs, as does a zero of the
    /// other sign; any two NaNs are the same.
    #[test]
    fn only_the_dwords_the_reference_marks_approximate_compare_within_the_tolerance() {
        let f = |x: f32| x.to_bits();
        let bytes = |words: &[u32]| vec![words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()];
        let shared_bytes = |words: &[u32]| bytes(words).into_iter().map(Arc::new).collect::<Vec<_>>();
        let w = World {
            seed: 1,
            groups: [1, 1, 1],
            buffers: vec![Buffer { address: BUFFER_ADDRESS, bytes: vec![0; 16].into(), label: "stream output".to_owned(), image: None }],
            views: Vec::new(),
            tables: Vec::new(),
            heap: Vec::new(),
            roots: Vec::new(),
            constants: Vec::new(),
            samplers: Vec::new(),
            drawn: None,
        };
        let console = [f(1.0), f(3.0), f(0.0), f(f32::NAN)];
        let reference = |_: &World| Ok(Console { approximate: Some(vec![(0, 1)]), ..bytes(&console).into() });
        let verdict = |host: [u32; 4]| judge(&[1], |_| w.clone(), reference, |_| Ok(vec![bytes(&host)]), Tolerance::default());
        let equal = |approximate| Verdict::Equal { seeds: 1, dropped: 0, approximate, noisy: 0, raced: 0, written: 3, console: 3 };
        assert_eq!(verdict(console), equal(0));
        assert_eq!(verdict([f(1.0), f(3.0) + 1, f(0.0), 0x7FC0_0001]), equal(1));
        for (at, host) in [(0, f(1.0) + 1), (2, f(-0.0))] {
            let mut differing = console;
            differing[at] = host;
            // (A zero of the other sign is its own verdict.)
            let ((Verdict::Differs { mismatches, total: 1, .. }, 0) | (Verdict::ZeroSigns { mismatches, total: 1, .. }, 2)) = (verdict(differing), at) else {
                panic!("dword {at}")
            };
            assert_eq!(mismatches, [Mismatch { buffer: 0, dword: at, console: console[at], host }]);
        }
        // The host of the other model the reference gives is neither equal
        // nor unexplained, where each dword is that model's or the console's.
        let other = [f(1.0) + 1, f(3.0), f(5.0), f(f32::NAN)];
        let two = |_: &World| Ok(Console { unfused: Some(shared_bytes(&other)), ..reference(&w).unwrap() });
        let verdict = |host: [u32; 4]| judge(&[1], |_| w.clone(), two, |_| Ok(vec![bytes(&host)]), Tolerance::default());
        assert_eq!(verdict(console), equal(0));
        assert_eq!(verdict(other), Verdict::Unfused { seeds: 1, dropped: 0, dwords: 2, written: 4 });
        assert_eq!(verdict([other[0], console[1], console[2], console[3]]), Verdict::Unfused { seeds: 1, dropped: 0, dwords: 1, written: 3 });
        // (Neither's in dword 0, where the two are a unit apart; in dword 2, where they are
        // further, which the host fuses decides.)
        let host = [f(1.0) + 2, f(3.0), f(0.0), f(f32::NAN)];
        let Verdict::Differs { mismatches, total: 1, .. } = verdict(host) else { panic!("{host:x?}") };
        assert_eq!(mismatches, [Mismatch { buffer: 0, dword: 0, console: console[0], host: host[0] }]);
        assert_eq!(verdict([f(1.0) + 1, f(3.0), f(4.0), f(f32::NAN)]), Verdict::FusionSensitive { seeds: 1, dropped: 0, dwords: 1, written: 4 });
        // (A zero of the other sign is not lost beside an unfused dword.)
        assert!(matches!(verdict([f(1.0) + 1, f(3.0), f(-0.0), f(f32::NAN)]), Verdict::ZeroSigns { total: 1, .. }));
        // (Floats a unit apart whose low halves are both 16-bit NaNs are two dwords, not one.)
        let (fused, unfused) = ([0x3F80_7C01, f(3.0), f(0.0), f(f32::NAN)], [0x3F80_7C02, f(3.0), f(0.0), f(f32::NAN)]);
        let halves = |_: &World| Ok(Console { buffers: shared_bytes(&fused), unfused: Some(shared_bytes(&unfused)), ..reference(&w).unwrap() });
        let v = judge(&[1], |_| w.clone(), halves, |_| Ok(vec![bytes(&unfused)]), Tolerance::default());
        assert_eq!(v, Verdict::Unfused { seeds: 1, dropped: 0, dwords: 1, written: 3 });
        // A host whose legacy products are plain ones in dword 2 (0 times
        // an infinity), and fused nothing: its own verdict.
        let three = |_: &World| Ok(Console { plain: Some(shared_bytes(&[f(1.0), f(3.0), f(f32::NAN), f(f32::NAN)])), ..two(&w).unwrap() });
        let verdict = |host: [u32; 4]| judge(&[1], |_| w.clone(), three, |_| Ok(vec![bytes(&host)]), Tolerance::default());
        assert_eq!(verdict([f(1.0), f(3.0), 0x7FC0_0000, f(f32::NAN)]), Verdict::LegacyProducts { seeds: 1, dropped: 0, dwords: 1, written: 4 });
        assert_eq!(verdict(other), Verdict::Unfused { seeds: 1, dropped: 0, dwords: 2, written: 4 });
        // Without the reference's word every dword has the tolerance.
        let unmarked = |_: &World| Ok(Console::from(bytes(&console)));
        let v = judge(&[1], |_| w.clone(), unmarked, |_| Ok(vec![bytes(&[f(1.0) + 1, f(3.0), f(0.0), f(f32::NAN)])]), Tolerance::default());
        assert_eq!(v, equal(1));
    }

    /// A vertex program's world drawn on WARP, then the card: what each
    /// vertex exports is the reference's, and a translation of the program
    /// with another instruction differs from it in that channel of every
    /// vertex.
    #[cfg(windows)]
    #[test]
    fn a_vertex_programs_exports_are_the_references_and_a_planted_difference_shows() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let hosts: Vec<_> = [true, false].into_iter().filter_map(|warp| shaders::emit::host::adapter(warp).ok()).collect();
        assert!(!hosts.is_empty(), "no SM 6.6 device");
        let program = vertex_program(Vertex::Right);
        let planted = vertex_program(Vertex::Planted).2;
        let shape = vertex_shape(&program);
        let d = shape.draw.as_ref().unwrap();
        let make = |seed| world(&program.1, &shape, seed);
        let reference = |w: &World| run_vertex(&program.1, d, w);
        // Each device against the reference on its own: they round the reciprocal differently.
        for h in &hosts {
            let on = |s: &HostShader| {
                let s = s.clone();
                move |w: &World| Ok(vec![host::run_with(h, &s, &host::pipeline(h, &s, Some(d))?, w)?])
            };
            let v = judge(&[1, 2], make, reference, on(&program.2), Tolerance::default());
            let Verdict::Equal { seeds: 2, dropped: 0, approximate, noisy: 0, raced: 0, written, console } = v else { panic!("{v:?}") };
            // Of a vertex's twelve dwords only an id of 0 leaves a zero, and
            // only the reciprocal and its product may be a little off.
            let vertices = 2 * (VERTICES * INSTANCES) as usize;
            assert!(written == console && written > vertices * (VERTEX_DWORDS - 3), "{written} {console}");
            assert!(approximate <= 2 * vertices, "{approximate}");
            let v = judge(&[1], make, reference, on(&planted), Tolerance::default());
            let Verdict::Differs { mismatches, total, .. } = v else { panic!("{v:?}") };
            assert_eq!(total, (VERTICES * INSTANCES) as usize, "each vertex's parameter 0 x");
            assert_eq!(mismatches[0].dword, 4);
        }
    }

    /// What [`pixel_program`] is made with: `v_add_f32` in place of the
    /// `v_mul_f32` of target 0's w, its z the barycentric weight i, a
    /// register nothing loads, the y of the wave's first lane in EXEC
    /// (`v_readfirstlane_b32`; translated as `Right`), or its z where the
    /// pixel faces the front (v4 not 0) and 1 / a.y where not.
    #[derive(Clone, Copy, PartialEq)]
    pub(crate) enum Pixel {
        Right,
        Planted,
        Negative,
        Weight,
        Unloaded,
        First,
        Front,
    }

    /// A pixel program (the program, its translation) of attributes a (two
    /// floats, interpolated) and b (an integer, the provoking vertex's), the
    /// pixel's x and y (v2, v3; i and j in v0, v1) and a root constant (s8, a
    /// float), which drops the pixels whose a.x is negative and writes
    /// target 0 of the others: (a.x * a.y + s8, fused; 1 / a.y; x + b;
    /// y * a.x).
    pub(crate) fn pixel_program(variant: Pixel) -> (NativeProgram, HostShader) {
        use shaders::emit::container::{self, SigElement};
        use shaders::gfx10::Encoding;
        use crate::interp::tests::{op, v, vop1, vop2};
        use shaders::native::{PsInput, Usage};
        let interp = |name: &str, dst: u32, attr: u32, chan: u32, src: u32| 0xC800_0000 | dst << 18 | op(Encoding::Vintrp, name) << 16 | attr << 10 | chan << 8 | src;
        let both = |dst: u32, chan: u32| [interp("v_interp_p1_f32", dst, 0, chan, 0), interp("v_interp_p2_f32", dst, 0, chan, 1)];
        let mut words = vec![0xBEFC_0300]; // s_mov_b32 m0, s0
        if variant == Pixel::Front {
            // v_cmp_ne_u32 vcc, 0, v4
            words.push(0x7C00_0000 | op(Encoding::Vopc, "v_cmp_ne_u32") << 17 | 4 << 9 | 128);
        }
        words.extend(both(4, 0));
        words.extend(both(5, 1));
        words.extend([interp("v_interp_mov_f32", 6, 1, 0, 2), vop1("v_cvt_f32_u32", 7, v(6))]);
        if variant == Pixel::Negative {
            words.extend(where_negative(6, 7));
        }
        words.extend([vop1("v_mov_b32", 8, 8), vop2("v_fmac_f32", 8, v(4), 5), vop1("v_rcp_f32", 9, v(5))]);
        words.push(match variant {
            Pixel::Weight => vop1("v_mov_b32", 10, v(0)),
            Pixel::Unloaded => vop1("v_mov_b32", 10, v(20)),
            Pixel::First => vop1("v_readfirstlane_b32", 1, v(3)),
            _ => vop2("v_add_f32", 10, v(2), 7),
        });
        if variant == Pixel::First {
            words.push(vop1("v_mov_b32", 10, 1));
        }
        if variant == Pixel::Front {
            words.push(vop2("v_cndmask_b32", 10, v(9), 10));
        }
        words.push(vop2(if variant == Pixel::Planted { "v_add_f32" } else { "v_mul_f32" }, 11, v(3), 4));
        // v_cmp_gt_f32 vcc, 0, v4; s_andn2_b32 exec_lo, exec_lo, vcc_lo.
        words.push(0x7C00_0000 | op(Encoding::Vopc, "v_cmp_gt_f32") << 17 | 4 << 9 | 128);
        words.push(0x8000_0000 | op(Encoding::Sop2, "s_andn2_b32") << 23 | 126 << 16 | 106 << 8 | 126);
        let [e0, e1] = exp(0, 0xF, true, [8, 9, 10, 11]);
        words.extend([e0 | 1 << 12, e1, S_ENDPGM]);
        let element = |name: &str, kind, comp, row, cols| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp: 0,
            row: Some(row),
            col: 0,
            cols,
            usage: 0,
            half: false,
        };
        let mut inputs = vec![element("A", 0, 9, 0, 2), element("B", 0, 5, 1, 1), element("SV_Position", 3, 9, 2, 4)];
        inputs.extend((variant == Pixel::Front).then(|| element("SV_IsFrontFace", 13, 1, 3, 1)));
        let isg1 = container::signature(&inputs, true);
        let osg1 = container::signature(&[element("SV_Target", 16, 9, 0, 4)], false);
        let bytes = container::build(&[(b"ISG1", &isg1), (b"OSG1", &osg1)]);
        let input = |attr, row, flat| PsInput { usage: Usage::Generic, row, mask: 0xF, attr, flat, fp16: false, pack2: false, row2: row };
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 32,
            layout: vec![RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 8, slot: 0 }],
            used: Vec::new(),
            // Perspective-centre i and j, then the pixel's x and y (and whether it faces the front).
            io: StageIo::Ps { inputs: vec![input(0, 0, false), input(1, 1, true)], input_addr: 0x302 | u32::from(variant == Pixel::Front) << 12, db_shader_control: 0, patches: Vec::new() },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let shader = if variant == Pixel::First { pixel_program(Pixel::Right).1 } else { translated_in(&shaders::Container::parse(&bytes).expect("container"), &native) };
        (native, shader)
    }

    /// A pixel program (the program, its translation) without a render
    /// target: it drops the pixels whose attribute a.x is negative and
    /// exports nothing (`exp null`), or with `depth` a.x - 0.5 as its depth.
    fn bare_program(depth: bool) -> (NativeProgram, HostShader) {
        use shaders::emit::container::{self, SigElement};
        use shaders::gfx10::Encoding;
        use crate::interp::tests::op;
        use shaders::native::{PsInput, Usage};
        let interp = |name: &str, src: u32| 0xC800_0000 | 4 << 18 | op(Encoding::Vintrp, name) << 16 | src;
        // s_mov_b32 m0, s0; a.x in v4; v_cmp_gt_f32 vcc, 0, v4; s_andn2_b32 exec_lo, exec_lo, vcc_lo; exp null.
        let mut words = vec![0xBEFC_0300, interp("v_interp_p1_f32", 0), interp("v_interp_p2_f32", 1)];
        words.push(0x7C00_0000 | op(Encoding::Vopc, "v_cmp_gt_f32") << 17 | 4 << 9 | 128);
        words.push(0x8000_0000 | op(Encoding::Sop2, "s_andn2_b32") << 23 | 126 << 16 | 106 << 8 | 126);
        // v_add_f32 v5, -0.5, v4; exp mrtz v5.
        words.extend(depth.then_some(crate::interp::tests::vop2("v_add_f32", 5, 241, 4)));
        let [e0, e1] = if depth { exp(8, 1, true, [5, 0, 0, 0]) } else { exp(9, 0, true, [0; 4]) };
        words.extend([e0 | 1 << 12, e1, S_ENDPGM]);
        let element = |name: &str, kind, row, cols| SigElement { name: name.into(), index: 0, kind, comp: 9, interp: 0, row: Some(row), col: 0, cols, usage: 0, half: false };
        let isg1 = container::signature(&[element("A", 0, 0, 2), element("SV_Position", 3, 1, 4)], true);
        let outputs: Vec<_> = depth.then(|| SigElement { row: None, ..element("SV_Depth", 17, 0, 1) }).into_iter().collect();
        let bytes = container::build(&[(b"ISG1", &isg1), (b"OSG1", &container::signature(&outputs, false))]);
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 32,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ps {
                inputs: vec![PsInput { usage: Usage::Generic, row: 0, mask: 0xF, attr: 0, flat: false, fp16: false, pack2: false, row2: 0 }],
                input_addr: 0x302,
                db_shader_control: 0,
                patches: Vec::new(),
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let shader = translated_in(&shaders::Container::parse(&bytes).expect("container"), &native);
        (native, shader)
    }

    /// A pixel program of a 16-bit input that packs two rows (A, xy, and
    /// B, xyz, the 16-bit row no input names), and one that does not (C, x,
    /// a value a dword): it exports A.y and B.z (`v_interp_p1ll_f16`,
    /// `v_interp_p2_f16`), each the low half of a dword whose high half is
    /// its first's (the program, its translation, its shape).
    fn halves_program() -> (NativeProgram, HostShader, Shape) {
        use shaders::emit::container::{self, SigElement};
        use shaders::gfx10::Encoding;
        use crate::interp::tests::{op, v};
        use shaders::native::{PsInput, Usage};
        let vop3 = |name: &str, dst: u32, s: [u32; 3]| [0xD400_0000 | op(Encoding::Vop3, name) << 16 | dst, s[0] | s[1] << 9 | s[2] << 18];
        // v2 = A.y (attribute 0, channel 0, high), v3 = B.z (channel 2, low), each its p1ll then its p2.
        let mut words = vec![0xBEFC_0300]; // s_mov_b32 m0, s0
        for (dst, attr) in [(2, 0x100), (3, 0x80)] {
            words.extend(vop3("v_interp_p1ll_f16", dst, [attr, v(0), 0]));
            words.extend(vop3("v_interp_p2_f16", dst, [attr, v(1), v(dst)]));
        }
        let [e0, e1] = exp(0, 0xF, true, [2, 3, 2, 3]);
        words.extend([e0 | 1 << 12, e1, S_ENDPGM]);
        let element = |name: &str, kind, row, cols| SigElement { name: name.into(), index: 0, kind, comp: 9, interp: 0, row: Some(row), col: 0, cols, usage: 0, half: false };
        let mut isg1 = container::signature(&[element("A", 0, 0, 2), element("B", 0, 1, 3), element("C", 0, 2, 1), element("SV_Position", 3, 3, 4)], true);
        // A, B and C 16-bit floats, as the console's signature declares them.
        for k in 0..3 {
            isg1[8 + 32 * k + 16] = 6;
        }
        let bytes = container::build(&[(b"ISG1", &isg1), (b"OSG1", &container::signature(&[element("SV_Target", 16, 0, 4)], false))]);
        let input = |attr, pack2| PsInput { usage: Usage::Generic, row: 2 * attr, mask: 0xF, attr, flat: false, fp16: true, pack2, row2: 2 * attr };
        let io = StageIo::Ps { inputs: vec![input(0, true), input(1, false)], input_addr: 0x302, db_shader_control: 0, patches: Vec::new() };
        let code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram { stage: HwStage::Ps, wave64: false, vgprs: 32, layout: Vec::new(), used: Vec::new(), io, code };
        let shader = translated_in(&shaders::Container::parse(&bytes).expect("container"), &native);
        let mut shape = shape(&native, &shader).unwrap();
        shape.draw = Some(pixel_draw(&bytes, &native, &shader).unwrap());
        (native, shader, shape)
    }

    /// A 16-bit input's halves come from the dwords of the item the
    /// translation reads them from, which hold 16-bit values (but those no
    /// float element holds): the reference gives each pixel those of its
    /// own triangle.
    #[test]
    fn a_16_bit_inputs_halves_are_the_items_16_bit_values_the_translation_reads() {
        let (native, _, shape) = halves_program();
        let d = shape.draw.as_ref().unwrap();
        let c = [Some(8), None, None, None, None, None, None, None];
        assert_eq!(d.pixel.as_ref().unwrap().halves, [(0, [Some(0), Some(1), Some(4), Some(5), Some(6), None, None, None]), (1, c)]);
        for seed in [1, 2, SPECIAL | 1] {
            let w = world(&native, &shape, seed);
            let drawn = w.drawn.unwrap();
            let by_hand: Vec<u8> = w.buffers[drawn.vertices]
                .bytes
                .chunks(drawn.stride as usize)
                .step_by(3)
                .flat_map(|item| {
                    let x = |k: usize| f32::from_le_bytes(item[4 * k..4 * k + 4].try_into().unwrap());
                    let half = |k| (x(k).to_bits() & 0xFFFF_0000 | u32::from(interp::f16_from_f64(x(k).into()))).to_le_bytes();
                    [half(1), half(6), half(1), half(6)].concat()
                })
                .collect();
            let c = run_pixel(&native, d, &w).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
            assert_eq!(*c.buffers[drawn.stream], by_hand, "seed {seed}");
        }
    }

    /// [`halves_program`] on WARP, then the card, is the reference's.
    #[cfg(windows)]
    #[test]
    fn a_16_bit_inputs_halves_on_a_host_are_the_references() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let hosts: Vec<_> = [true, false].into_iter().filter_map(|warp| shaders::emit::host::adapter(warp).ok()).collect();
        assert!(!hosts.is_empty(), "no SM 6.6 device");
        let (native, shader, shape) = halves_program();
        let d = shape.draw.as_ref().unwrap();
        for h in &hosts {
            let on = |w: &World| Ok(vec![host::run_with(h, &shader, &host::pipeline(h, &shader, Some(d))?, w)?]);
            let v = judge(&[1, 2], |seed| world(&native, &shape, seed), |w| run_pixel(&native, d, w), on, Tolerance::default());
            assert!(matches!(v, Verdict::Equal { seeds: 2, dropped: 0, .. }), "{v:?}");
        }
    }

    /// The shape of [`pixel_program`] with its draw.
    fn pixel_shape(program: &(NativeProgram, HostShader)) -> Shape {
        let mut shape = shape(&program.0, &program.1).unwrap();
        shape.draw = Some(pixel_draw(&program.1.dxil, &program.0, &program.1).unwrap());
        shape
    }

    /// What [`pixel_program`] leaves in target 0 in world `w`, worked out
    /// by hand (its multiply-add fused or not), and how many pixels it kept.
    fn pixels_by_hand(w: &World, fused: bool) -> (Vec<u8>, usize) {
        let drawn = w.drawn.unwrap();
        let s8 = f32::from_bits(w.constants[0].1[0]);
        let (mut out, mut kept) = (Vec::new(), 0);
        for (at, item) in w.buffers[drawn.vertices].bytes.chunks(drawn.stride as usize).step_by(3).enumerate() {
            let dword = |k: usize| u32::from_le_bytes(item[4 * k..4 * k + 4].try_into().unwrap());
            let (ax, ay, b) = (f32::from_bits(dword(0)), f32::from_bits(dword(1)), dword(4));
            let (x, y) = ((at as u32 % SIDE) as f32 + 0.5, (at as u32 / SIDE) as f32 + 0.5);
            let texel = if ax < 0.0 {
                [CLEARED; 4]
            } else {
                kept += 1;
                [if fused { ax.mul_add(ay, s8) } else { ax * ay + s8 }, 1.0 / ay, x + b as f32, y * ax]
            };
            out.extend(texel.iter().flat_map(|c| c.to_bits().to_le_bytes()));
        }
        (out, kept)
    }

    /// A pixel program's draw holds the rows that feed the translation's
    /// inputs, its attributes and loaded
    /// registers as the stage data has them, and streams its target; the
    /// world draws a triangle for each pixel that holds the pixel's centre
    /// and no other, the same item at its corners.
    #[test]
    fn a_pixel_programs_draw_is_a_triangle_a_pixel_whose_corners_hold_one_item() {
        use shaders::io::{Barycentric, Input};
        let program = pixel_program(Pixel::Right);
        let shape = pixel_shape(&program);
        let d = shape.draw.as_ref().unwrap();
        assert_eq!((d.item_dwords, d.position_row), (12, 2));
        assert_eq!(d.stream, [(0, 0, Part::Whole), (0, 1, Part::Whole), (0, 2, Part::Whole), (0, 3, Part::Whole)]);
        let p = d.pixel.as_ref().unwrap();
        let (float, index) = ((true, false), (false, false));
        assert_eq!(p.item, [float, float, index, index, index, index, index, index, float, float, float, float]);
        assert_eq!(p.attributes, [(0, 0), (1, 1)]);
        let weight = |index| Input::Barycentric { kind: Barycentric::PerspectiveCenter, index };
        assert_eq!(p.loaded, [(0, weight(0)), (1, weight(1)), (2, Input::Position(0)), (3, Input::Position(1))]);
        assert_eq!(p.targets, [(0, true)]);
        let w = world(&program.0, &shape, 3);
        let drawn = w.drawn.unwrap();
        assert_eq!((drawn.stride, drawn.instances, w.buffers[drawn.stream].bytes.len()), (48, 1, (SIDE * SIDE * 16) as usize));
        let items: Vec<Vec<u32>> =
            w.buffers[drawn.vertices].bytes.chunks(48).map(|i| i.chunks(4).map(|d| u32::from_le_bytes(d.try_into().unwrap())).collect()).collect();
        assert_eq!(items.len(), (3 * SIDE * SIDE) as usize);
        let mut values = std::collections::HashSet::new();
        for (at, corners) in items.chunks(3).enumerate() {
            assert!(corners.iter().all(|c| c[..8] == corners[0][..8]), "pixel {at}");
            assert!(corners[0][2..8].iter().all(|&i| i < ELEMENTS) && (-2.0..=2.0).contains(&f32::from_bits(corners[0][0])));
            values.insert(corners[0][0]);
            // In pixels, y down.
            let xy: Vec<[f32; 2]> = corners.iter().map(|c| [(f32::from_bits(c[8]) + 1.0) * SIDE as f32 / 2.0, (1.0 - f32::from_bits(c[9])) * SIDE as f32 / 2.0]).collect();
            assert!(corners.iter().all(|c| c[10] == corners[0][10] && (0.0..1.0).contains(&f32::from_bits(c[10])) && c[11] == 1f32.to_bits()));
            let edge = |a: [f32; 2], b: [f32; 2], p: [f32; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
            // Clockwise on the screen: every centre inside is to the right of each edge.
            let inside = |p: [f32; 2]| (0..3).all(|k| edge(xy[k], xy[(k + 1) % 3], p) > 0.0);
            for other in 0..SIDE * SIDE {
                let centre = [(other % SIDE) as f32 + 0.5, (other / SIDE) as f32 + 0.5];
                assert_eq!(inside(centre), other as usize == at, "pixel {at}, centre {other}");
            }
        }
        assert!(values.len() > 60, "each pixel its own values");
        // A special seed's items too are finite, which the reference interpolates.
        for seed in 1..=4 {
            let w = world(&program.0, &shape, SPECIAL | seed);
            let items = &w.buffers[w.drawn.unwrap().vertices].bytes;
            assert!(items.chunks(4).all(|d| f32::from_le_bytes(d.try_into().unwrap()).is_finite()), "seed {seed}");
            run_pixel(&program.0, d, &w).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        }
        assert!(p.halves.is_empty() && !p.depth);
        assert_eq!(pixel_draw(&[], &vertex_program(Vertex::Right).1, &program.1).unwrap_err(), "a pixel program without its stage data");
        // A translation that reads no position is fed one in a row of its own.
        let c = shaders::Container::parse(&program.1.dxil).unwrap();
        let mut isg = shaders::emit::signature(c.part(shaders::FourCC::ISG1).unwrap().data).unwrap();
        assert_eq!(fed(isg.clone()).iter().map(|e| (e.kind, e.row, e.cols)).collect::<Vec<_>>(), [(0, Some(0), 2), (0, Some(1), 1), (3, Some(2), 4)]);
        isg.retain(|e| e.kind != 3);
        assert_eq!(fed(isg).iter().map(|e| (e.kind, e.row, e.cols)).collect::<Vec<_>>(), [(0, Some(0), 2), (0, Some(1), 1), (3, Some(2), 4)]);
    }

    /// The reference keeps the pixels the valid mask keeps, each with what
    /// its own lane exported from its own triangle's attributes and its
    /// own place, and leaves the others cleared; it marks what hangs on
    /// the reciprocal, and gives the unfused sums.
    #[test]
    fn the_pixel_reference_writes_each_kept_pixel_its_lanes_exports_and_leaves_the_others_cleared() {
        let program = pixel_program(Pixel::Right);
        let shape = pixel_shape(&program);
        let d = shape.draw.as_ref().unwrap();
        let (mut all, mut cleared, mut differ) = (0, 0, 0);
        for seed in 1..=4 {
            let w = world(&program.0, &shape, seed);
            let stream = w.drawn.unwrap().stream;
            let c = run_pixel(&program.0, d, &w).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
            let (fused, kept) = pixels_by_hand(&w, true);
            assert_eq!(*c.buffers[stream], fused, "seed {seed}");
            all += (SIDE * SIDE) as usize;
            cleared += (SIDE * SIDE) as usize - kept;
            // Only the reciprocal (y) hangs on an approximate instruction.
            let approximate = c.approximate.unwrap();
            assert!(approximate.len() > kept / 2 && approximate.iter().all(|&(b, at)| b == stream && at % 4 == 1), "{approximate:?}");
            let unfused = pixels_by_hand(&w, false).0;
            differ += usize::from(unfused != fused);
            assert_eq!(c.unfused.map(|u| u[stream].to_vec()), (unfused != fused).then_some(unfused));
        }
        assert!(cleared > all / 8 && cleared < all / 2 && differ > 0, "{cleared} of {all} cleared, {differ} unfused");
        // A wave (a row of eight quads here) starts with only its triangles'
        // own pixels in EXEC: its first lane is the row's first pixel's.
        let first = pixel_program(Pixel::First);
        let w = world(&first.0, &shape, 1);
        let mut by_hand = pixels_by_hand(&w, true).0;
        for (at, texel) in by_hand.chunks_mut(16).enumerate().filter(|(_, t)| t[..4] != CLEARED.to_bits().to_le_bytes()) {
            texel[8..12].copy_from_slice(&((at as u32 / SIDE) as f32 + 0.5).to_bits().to_le_bytes());
        }
        assert_eq!(*run_pixel(&first.0, d, &w).unwrap().buffers[w.drawn.unwrap().stream], by_hand);
    }

    /// A pixel world's targets start cleared: the pixels a program keeps are written, whatever
    /// it exports (zeros too), and those it drops are not.
    #[test]
    fn a_pixel_worlds_targets_start_cleared_so_that_only_the_pixels_kept_are_written() {
        use crate::interp::tests::vop1;
        let program = pixel_program(Pixel::Right);
        let shape = pixel_shape(&program);
        let mut zeros = program.0.clone();
        let mut words: Vec<u32> = zeros.code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let exp = words.iter().position(|&w| w >> 26 == 0x3E).expect("the export");
        words.splice(exp..exp, (8..12).map(|r| vop1("v_mov_b32", r, 128)));
        zeros.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        for native in [&program.0, &zeros] {
            let w = world(native, &shape, 1);
            let stream = w.drawn.unwrap().stream;
            let c = run_pixel(native, shape.draw.as_ref().unwrap(), &w).unwrap();
            let written = w.buffers[stream].bytes.chunks(16).zip(c.buffers[stream].chunks(16)).filter(|(a, b)| a != b).count();
            assert_eq!(written, pixels_by_hand(&w, true).1);
        }
    }

    /// Whether each pixel's triangle in `w` is clockwise on the target.
    fn clockwise(w: &World, d: &Draw) -> Vec<bool> {
        let drawn = w.drawn.unwrap();
        let corners: Vec<&[u8]> = w.buffers[drawn.vertices].bytes.chunks(drawn.stride as usize).collect();
        let at = |v: &[u8], c: usize| f32::from_le_bytes(v[4 * (4 * d.position_row as usize + c)..][..4].try_into().unwrap());
        // (on the target, y down)
        corners.chunks(3).map(|t| (at(t[1], 0) - at(t[0], 0)) * (at(t[0], 1) - at(t[2], 1)) > (at(t[0], 1) - at(t[1], 1)) * (at(t[2], 0) - at(t[0], 0))).collect()
    }

    /// A pixel faces the front, or where the program reads whether it does either way: what
    /// hangs on which is the reference's (z what [`Pixel::Right`] makes it at the front, 1 / a.y
    /// at the back), but what hangs on the bits of the front's, which the world does not say,
    /// is not. A world of a program that does not read it has only the front.
    #[test]
    fn a_pixel_faces_either_way_and_the_fronts_bits_are_unsaid() {
        use crate::interp::tests::{v, vop1, vop2};
        let right = pixel_program(Pixel::Right);
        let rights = pixel_shape(&right);
        let mut program = pixel_program(Pixel::Front);
        let shape = pixel_shape(&program);
        let d = shape.draw.as_ref().unwrap();
        let mut back = 0;
        for seed in 1..=2 {
            assert!(clockwise(&world(&right.0, &rights, seed), d).iter().all(|&c| c));
            let w = world(&program.0, &shape, seed);
            let c = run_pixel(&program.0, d, &w).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
            let mut by_hand = pixels_by_hand(&w, true).0;
            for (p, front) in clockwise(&w, d).into_iter().enumerate() {
                if !front && by_hand[16 * p..][..4] != CLEARED.to_bits().to_le_bytes() {
                    back += 1;
                    by_hand.copy_within(16 * p + 4..16 * p + 8, 16 * p + 8);
                }
            }
            assert_eq!(*c.buffers[w.drawn.unwrap().stream], by_hand, "seed {seed}");
        }
        assert!(back > 8, "{back} kept pixels at the back");
        // z the bits of v4 (in place of v_cmp_ne_u32 vcc, 0, v4).
        let mut words: Vec<u32> = program.0.code.chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        words[1] = vop1("v_mov_b32", 20, v(4));
        let last = words.iter().rposition(|&w| w == vop2("v_cndmask_b32", 10, v(9), 10)).unwrap();
        words[last] = vop1("v_mov_b32", 10, v(20));
        program.0.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let w = world(&program.0, &shape, 1);
        let e = run_pixel(&program.0, d, &w).unwrap_err();
        assert!(e.starts_with("interpreter unsupported: a result that depends on a register nothing loads"), "{e}");
    }

    /// [`Pixel::Front`] on WARP, then the card, is the reference's.
    #[cfg(windows)]
    #[test]
    fn a_pixel_facing_the_front_on_a_host_is_the_references() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let hosts: Vec<_> = [true, false].into_iter().filter_map(|warp| shaders::emit::host::adapter(warp).ok()).collect();
        assert!(!hosts.is_empty(), "no SM 6.6 device");
        let program = pixel_program(Pixel::Front);
        let shape = pixel_shape(&program);
        let d = shape.draw.as_ref().unwrap();
        for h in &hosts {
            let on = |w: &World| Ok(vec![host::run_with(h, &program.1, &host::pipeline(h, &program.1, Some(d))?, w)?]);
            match judge(&[1, 2], |seed| world(&program.0, &shape, seed), |w| run_pixel(&program.0, d, w), on, Tolerance::default()) {
                Verdict::Equal { seeds: 2, dropped: 0, .. } | Verdict::Unfused { seeds: 2, dropped: 0, .. } => {}
                v => panic!("{v:?}"),
            }
        }
    }

    /// A result that hangs on the barycentric weights, which the world
    /// does not define, or on a register nothing loads is unsupported, at
    /// the export.
    #[test]
    fn a_pixel_export_of_a_weight_or_of_a_register_nothing_loads_is_unsupported() {
        for (variant, what) in [(Pixel::Weight, "the barycentric weights"), (Pixel::Unloaded, "a register nothing loads")] {
            let program = pixel_program(variant);
            let shape = pixel_shape(&program);
            let w = world(&program.0, &shape, 1);
            let e = run_pixel(&program.0, shape.draw.as_ref().unwrap(), &w).unwrap_err();
            assert_eq!(e, format!("interpreter unsupported: a result that depends on {what} at 0x38"));
        }
    }

    /// A pixel program's world drawn on WARP, then the card: what each
    /// pixel of the target holds is the reference's, the pixels it drops
    /// left as cleared, and a translation of the program with another
    /// instruction differs from it in that channel of every pixel kept.
    #[cfg(windows)]
    #[test]
    fn a_pixel_programs_target_is_the_references_and_a_planted_difference_shows() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let hosts: Vec<_> = [true, false].into_iter().filter_map(|warp| shaders::emit::host::adapter(warp).ok()).collect();
        assert!(!hosts.is_empty(), "no SM 6.6 device");
        let program = pixel_program(Pixel::Right);
        let planted = pixel_program(Pixel::Planted).1;
        let shape = pixel_shape(&program);
        let d = shape.draw.as_ref().unwrap();
        let make = |seed| world(&program.0, &shape, seed);
        let reference = |w: &World| run_pixel(&program.0, d, w);
        for h in &hosts {
            let on = |s: &HostShader| {
                let s = s.clone();
                move |w: &World| Ok(vec![host::run_with(h, &s, &host::pipeline(h, &s, Some(d))?, w)?])
            };
            // Every dword of a pixel kept is written, of one dropped left as
            // cleared; a host may not fuse the multiply-add of x.
            let all = 4 * (1..=2).map(|seed| pixels_by_hand(&make(seed), true).1).sum::<usize>();
            match judge(&[1, 2], make, reference, on(&program.1), Tolerance::default()) {
                Verdict::Equal { seeds: 2, dropped: 0, noisy: 0, raced: 0, written, console, .. } => assert_eq!((written, console), (all, all)),
                Verdict::Unfused { seeds: 2, dropped: 0, dwords, written } => assert!(written == all && dwords <= all / 4, "{dwords} {written}"),
                v => panic!("{v:?}"),
            }
            let v = judge(&[1], make, reference, on(&planted), Tolerance::default());
            let Verdict::Differs { mismatches, total, .. } = v else { panic!("{v:?}") };
            assert_eq!(total, pixels_by_hand(&make(1), true).1, "each kept pixel's w");
            assert!(mismatches.iter().all(|m| m.dword % 4 == 3), "{mismatches:?}");
        }
    }

    /// The depth a pixel of [`bare_program`] leaves, worked out by hand: of
    /// a pixel kept, its triangle's, or with `depth` a.x - 0.5 clamped to 0
    /// to 1; 0 at each it drops.
    fn depths_by_hand(w: &World, d: &Draw, depth: bool) -> Vec<u8> {
        let drawn = w.drawn.unwrap();
        let items = w.buffers[drawn.vertices].bytes.chunks(drawn.stride as usize).step_by(3);
        items
            .flat_map(|item| {
                let dword = |k: usize| u32::from_le_bytes(item[4 * k..4 * k + 4].try_into().unwrap());
                let a = f32::from_bits(dword(0));
                let z = if a < 0.0 { 0 } else if depth { (a - 0.5).clamp(0.0, 1.0).to_bits() } else { dword(4 * d.position_row as usize + 2) };
                z.to_le_bytes()
            })
            .collect()
    }

    /// A pixel program without a render target is drawn for its depth
    /// A pixel program that stores its pixel's y to element x + 8 (y & 1) of
    /// the view at entry 0 of its table (user data `s10`), and exports it: a
    /// row of pixels is a wave, each pixel at the lane of its own place in it,
    /// so an element takes the y of every other row, each time from the same
    /// lane. Which row's a host leaves there is any: the reference marks the
    /// element raced, as it does where lanes of one wave store different
    /// values.
    #[test]
    fn a_dword_pixels_of_different_waves_store_different_values_to_is_raced() {
        use shaders::emit::container::{self, SigElement};
        use crate::interp::tests::{v, vop1, vop2};
        let mut words = vec![s_mov_b32(11, 0x80)];
        words.extend(s_load_dwordx4(12, 10));
        words.push(S_WAITCNT_LGKM0);
        words.extend([vop1("v_cvt_u32_f32", 12, v(2)), vop1("v_cvt_u32_f32", 13, v(3)), vop2("v_and_b32", 13, 129, 13), vop2("v_lshlrev_b32", 13, 131, 13)]);
        words.push(vop2("v_add_nc_u32", 12, v(12), 13));
        words.extend(mubuf(0x1C, 3, 12, 12, true, 0));
        let [e0, e1] = exp(0, 0xF, true, [3, 3, 3, 3]);
        words.extend([e0 | 1 << 12, e1, S_ENDPGM]);
        let element = |name: &str, kind, row| SigElement { name: name.into(), index: 0, kind, comp: 9, interp: 0, row: Some(row), col: 0, cols: 4, usage: 0, half: false };
        let isg1 = container::signature(&[element("SV_Position", 3, 0)], true);
        let bytes = container::build(&[(b"ISG1", &isg1), (b"OSG1", &container::signature(&[element("SV_Target", 16, 0)], false))]);
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 16,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 8, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 10, slot: 1 },
            ],
            used: vec![UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 4, dwords: 4, user_data: 10, slot: 1 }],
            io: StageIo::Ps { inputs: Vec::new(), input_addr: 0x302, db_shader_control: 0, patches: Vec::new() },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let shader = translated_in(&shaders::Container::parse(&bytes).expect("container"), &native);
        let mut shape = shape(&native, &shader).unwrap();
        shape.draw = Some(pixel_draw(&bytes, &native, &shader).unwrap());
        let mut all = 0;
        for seed in [1, 2, 3, 4] {
            let w = world(&native, &shape, seed);
            let view = w.views[w.tables[0].entries[0].expect("view")];
            let c = run_pixel(&native, shape.draw.as_ref().unwrap(), &w).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
            // The elements within the view, of 16, each raced; nothing else is.
            let raced: Vec<_> = c.raced.iter().filter(|r| r.0 == view.buffer).collect();
            assert_eq!(raced.len(), c.raced.len(), "seed {seed}: {:?}", c.raced);
            assert!(raced.len() <= 16, "seed {seed}: {raced:?}");
            all += raced.len();
        }
        assert!(all > 0);
    }

    /// alone, a dword a pixel: the reference gives its triangle's where the
    /// program keeps the pixel, or what the program wrote clamped to 0 to 1.
    #[test]
    fn a_pixel_program_without_a_target_is_drawn_for_its_depth() {
        for depth in [false, true] {
            let program = bare_program(depth);
            let shape = pixel_shape(&program);
            let d = shape.draw.as_ref().unwrap();
            let p = d.pixel.as_ref().unwrap();
            assert_eq!(d.stream, [(8, 0, Part::Whole)]);
            assert!(p.depth && p.targets.is_empty(), "{p:?}");
            let mut clamped = [0; 2];
            for seed in 1..=4 {
                let w = world(&program.0, &shape, seed);
                let by_hand = depths_by_hand(&w, d, depth);
                let kept = by_hand.chunks(4).filter(|z| *z != [0; 4]).count();
                assert!(kept > 0 && kept < (SIDE * SIDE) as usize, "{kept}");
                let drawn = w.drawn.unwrap();
                assert_eq!(*run_pixel(&program.0, d, &w).unwrap().buffers[drawn.stream], by_hand, "seed {seed}");
                for a in w.buffers[drawn.vertices].bytes.chunks(drawn.stride as usize).step_by(3).map(|i| f32::from_le_bytes(i[..4].try_into().unwrap())) {
                    clamped[0] += usize::from((0.0..0.5).contains(&a));
                    clamped[1] += usize::from(a > 1.5);
                }
            }
            assert!(!depth || clamped.iter().all(|&n| n > 0), "{clamped:?}");
        }
    }

    /// [`bare_program`]'s worlds drawn on WARP, then the card: the depth
    /// captured is the reference's.
    #[cfg(windows)]
    #[test]
    fn a_pixel_programs_depth_on_a_host_is_the_references() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let hosts: Vec<_> = [true, false].into_iter().filter_map(|warp| shaders::emit::host::adapter(warp).ok()).collect();
        assert!(!hosts.is_empty(), "no SM 6.6 device");
        for depth in [false, true] {
            let program = bare_program(depth);
            let shape = pixel_shape(&program);
            let d = shape.draw.as_ref().unwrap();
            for h in &hosts {
                let on = |w: &World| Ok(vec![host::run_with(h, &program.1, &host::pipeline(h, &program.1, Some(d))?, w)?]);
                let v = judge(&[1, 2], |seed| world(&program.0, &shape, seed), |w| run_pixel(&program.0, d, w), on, Tolerance::default());
                assert!(matches!(v, Verdict::Equal { seeds: 2, dropped: 0, .. }), "depth {depth}: {v:?}");
            }
        }
    }
}
