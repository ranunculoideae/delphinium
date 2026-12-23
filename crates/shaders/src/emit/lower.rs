//! IR to DXIL, one machine instruction at a time (decision 0003).
//!
//! Every register dword is an `i32` (SCC an `i1`); float operations bitcast
//! their operands. Lane masks exist only as the per-lane booleans of
//! structurisation; branches and guards are built from them. A value the
//! emitter cannot express is `Missing` with a reason, and only fails the
//! program when something with an effect (an export, a branch) needs it.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::UserData;
use super::bitcode::{Attr, Bin, Cast, FxHashMap, FxHashSet, Rmw, Term, V, pred};
use super::container::SigElement;
use super::shader::{Shader, flags};
use crate::ShaderError;
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::io::{Barycentric, Export, Input, Interp, Io, Target};
use crate::ir::{EXEC, Exit, Inst, M0, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, ResourceType, RootType, StageIo, Usage, UsedResource};
use crate::resource::{Address, CODE, MEMORY, RING_TABLE, Resources, Role, Site, Source};
use crate::structure::{Atom, Bool, LaneExit, Reordered, Structured};

/// The ray-tracing node test (`image_bvh_intersect_ray`), a child module so
/// it shares the emitter's state.
#[path = "intersect.rs"]
pub(super) mod intersect;
/// Host ray queries in place of structure walks (`emit::sites`), a child module likewise.
#[path = "rayquery.rs"]
mod rayquery;
/// Typed buffer accesses that move 16-bit halves, a child module likewise.
#[path = "halves.rs"]
mod halves;
/// `v_perm_b32` and `v_movrels_b32` lowering, a child module likewise.
#[path = "lower/perm.rs"]
mod perm;
/// Legacy geometry programs, a child module likewise.
#[path = "lower/geometry.rs"]
mod geometry;

type Why = &'static str;

/// The table entries (root parameter, dword) that a program loads views from at fixed places,
/// those it may read from user data ([`Lower::user_slot`]).
fn demand(x: &Parts) -> FxHashSet<(u8, u32)> {
    let scalar: HashMap<Site, Address> = x.res.scalar.iter().copied().collect();
    let views = x.res.descriptors.iter().filter(|d| d.role != Role::Sampler);
    let leaves = views.flat_map(|d| d.source.leaves());
    leaves
        .filter_map(|leaf| {
            let Source::Loaded { load, first } = leaf else { return None };
            let a = scalar.get(load)?;
            let p = x.native.layout.get(a.param)?;
            let fixed = p.root == RootType::Table && a.dynamic.is_none() && !x.res.waterfall.loads.contains(load);
            fixed.then(|| (p.slot, (a.offset / 4 + u32::from(*first)) / 8 * 8))
        })
        .collect()
}

/// The user-data dwords past which a stage takes no more slot words ([`Lower::user_slot`]):
/// a vertex or pixel stage shares the 64 root dwords with the other stage and both
/// stages' root views; a compute stage with its root views alone.
const SLOT_WORDS_END: [u32; 2] = [20, 40];
/// Placeholder rows of the slot words until they are placed (no user-data row is so far).
const SLOT_ROWS: u32 = 0x7ead_0000;

/// How an interpolation evaluates an input channel.
#[derive(Debug, Clone, Copy)]
enum Eval {
    /// Loaded with this DXIL interpolation mode (1: constant, P0).
    Mode(u8),
    /// From the vertex values of a constant element: P0 when `p0`, plus
    /// i (P1 - P0), plus j (P2 - P0), weights as floats.
    Weights {
        p0: bool,
        i: Option<V>,
        j: Option<V>,
    },
}

#[derive(Debug, Clone, Copy)]
enum Val {
    I32(V),
    Bit(V),
    Missing(Why),
}

pub(crate) struct Lowered {
    pub dxil: Vec<u8>,
    #[cfg(test)]
    pub(super) typed_buffer_accesses: Vec<(String, [i64; 2], Option<i64>)>,
    /// Bit n: immediate sampler n is used for comparisons.
    pub cmp_samplers: u64,
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
    pub root_uavs: Vec<u8>,
    /// See [`super::HostShader::half_views`].
    pub half_views: Vec<(u8, u32)>,
    /// See [`super::HostShader::constant_views`].
    pub constant_views: Vec<(u8, u32, u32)>,
    /// See [`super::HostShader::half_accesses`].
    pub half_accesses: u32,
    /// See [`super::HostShader::slot_views`].
    pub slot_views: Vec<(u8, u32)>,
    /// See [`super::HostShader::lds_meetings`].
    pub lds_meetings: [u32; 2],
    pub user_data: Vec<UserData>,
    pub samplers: Vec<[u32; 4]>,
    /// The wave size the shader requires of the host, if any.
    pub wave_size: Option<u32>,
}

pub(crate) struct Parts<'a> {
    pub native: &'a NativeProgram,
    pub p: &'a Program,
    pub st: &'a Structured,
    pub io: &'a Io,
    pub res: &'a Resources,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    pub prims: Vec<SigElement>,
    /// Mesh: what the group id arrives multiplied by.
    pub mesh_stride: u32,
}

enum Stop {
    /// A phi whose incoming value has no DXIL form was read: redo with it missing.
    Retry(Value, Why),
    /// Joins read with an incoming value already missing, all those found in one filling of
    /// the joins ([`Lower::fill_phis`]): redo with each of them missing.
    RetryAll(Vec<(Value, Why)>),
    /// Branches a stripped form left out (by block) with a meeting of the group behind
    /// them: redo with the whole group asked there whether a lane is left ([`Lower::gone`]);
    /// and those behind which lanes may not leave loops on their own ([`Lower::exit`]);
    /// and those of the first where each console wave can answer for itself
    /// ([`Lower::gone`]).
    Ask(Vec<usize>, Vec<usize>, Vec<usize>),
    Fail(ShaderError),
}

pub(crate) fn lower(parts: &Parts) -> Result<Lowered, ShaderError> {
    let fixed = Fixed::new(parts);
    let mut bad = HashMap::new();
    let (mut ask, mut together, mut wavewise) = (HashSet::new(), HashSet::new(), HashSet::new());
    loop {
        // The kills are counted for the attempt that stands, not for each one tried.
        LIVE_QUADS.set([0; 2]);
        match Lower::new(parts, &fixed, &bad, &ask, &together, &wavewise).run() {
            Ok(l) => return Ok(l),
            Err(Stop::Retry(v, why)) => {
                if bad.insert(v, why).is_some() {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "a phi that does not settle",
                    });
                }
            }
            Err(Stop::RetryAll(all)) => {
                for (v, why) in all {
                    if bad.insert(v, why).is_some() {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "a phi that does not settle",
                        });
                    }
                }
            }
            Err(Stop::Ask(sites, held, own)) => {
                let before = ask.len() + together.len() + wavewise.len();
                ask.extend(sites);
                together.extend(held);
                wavewise.extend(own);
                if ask.len() + together.len() + wavewise.len() == before {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "branches left out that do not settle",
                    });
                }
            }
            Err(Stop::Fail(e)) => return Err(e),
        }
    }
}

/// Where a mesh program's output counts are set as its allocation request
/// sends them, `None` if it sends none (it outputs nothing): (the block that
/// sets them, the request's block, the request). DXIL takes the counts once,
/// from every thread, before any output is written: at the request, in a
/// first block, or at the end of the block before the request's (the title's
/// programs send them from lane 0, behind a branch whose block every lane
/// runs), out of every loop, and before every export.
fn mesh_counts_at(p: &Program, idom: &[usize], alloc: &[usize]) -> Result<Option<(usize, usize, usize)>, Why> {
    const NO: Why = "a mesh program's output counts sent where no one call before its outputs takes them";
    let a = match *alloc {
        [] => return Ok(None),
        [a] => a,
        _ => return Err(NO),
    };
    let k = p.blocks[a].insts.iter().position(is_alloc).ok_or(NO)?;
    let (at, before) = match p.blocks[a].preds[..] {
        [] => (a, &p.blocks[a].insts[..k]),
        [at] => (at, &p.blocks[at].insts[..]),
        _ => return Err(NO),
    };
    let exports = |insts: &[Inst]| insts.iter().any(|i| matches!(i.fields, Fields::Exp { .. }));
    let after = p.blocks.iter().enumerate().all(|(b, blk)| b == at || !exports(&blk.insts) || crate::ir::dominates(idom, at, b));
    let looped = crate::ir::loops(&p.blocks).iter().any(|l| l.1[at]);
    (after && !looped && !exports(before)).then_some(Some((at, a, k))).ok_or(NO)
}

/// An allocation request of a mesh or NGG stage's outputs.
fn is_alloc(i: &Inst) -> bool {
    i.name() == "s_sendmsg" && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
}

/// `s_sendmsg` id of a mesh or NGG stage's output allocation request.
const GS_ALLOC_REQ: u16 = 9;

/// The f16 bits of inline float constant `c` (240..=248: 0.5, -0.5, 1.0,
/// -1.0, 2.0, -2.0, 4.0, -4.0, 1/(2 pi)).
fn inline_f16(c: u8) -> u32 {
    [
        0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
    ][usize::from(c - 240)]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Numeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// A GFX10 buffer format (the unified format of typed buffer loads): the
/// channel widths from the lowest bits up, and how the channels convert.
/// Formats are numbered in families (`8`, `16`, `8_8`, ...: AMD names
/// list channels from the highest bits), each with its numeric formats in
/// the order unorm, snorm, uscaled, sscaled, uint, sint, float.
fn buffer_format(format: u8) -> Option<(&'static [u32], Numeric)> {
    use Numeric::*;
    const NORM: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const ALL: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WIDE: &[Numeric] = &[Uint, Sint, Float];
    // Numbers and order from LLVM's `UfmtGFX10` (`SIDefines.h`); the GFX10
    // buffer formats have no 5_9_9_9. Channel order from Mesa
    // (`ac_formats.c`): R11G11B10_FLOAT is 10_11_11, and 10_10_10_2 has
    // its 2-bit channel in the lowest bits.
    const FAMILIES: [(&[u32], &[Numeric]); 14] = [
        (&[8], NORM),
        (&[16], ALL),
        (&[8, 8], NORM),
        (&[32], WIDE),
        (&[16, 16], ALL),
        (&[11, 11, 10], ALL),     // 10_11_11
        (&[10, 11, 11], ALL),     // 11_11_10
        (&[2, 10, 10, 10], NORM), // 10_10_10_2
        (&[10, 10, 10, 2], NORM), // 2_10_10_10
        (&[8, 8, 8, 8], NORM),
        (&[32, 32], WIDE),
        (&[16, 16, 16, 16], ALL),
        (&[32, 32, 32], WIDE),
        (&[32, 32, 32, 32], WIDE),
    ];
    let mut n = usize::from(format.checked_sub(1)?);
    for (bits, numerics) in FAMILIES {
        if n < numerics.len() {
            return Some((bits, numerics[n]));
        }
        n -= numerics.len();
    }
    None
}

/// How far a float channel of `width` bits (16, or the unsigned 11- and
/// 10-bit floats of the packed formats) shifts up to be a half:
/// the small floats are a half's exponent (5 bits, biased 15) and the top
/// of its mantissa, without the sign, so `legacyF16ToF32` widens them
/// exactly, denormals, infinities and NaNs included.
fn half_shift(width: u32) -> u32 {
    debug_assert!(matches!(width, 10 | 11 | 16), "{width}-bit float");
    if width == 16 { 0 } else { 15 - width }
}

/// Who reads each value of a program, and which descriptors each load's dwords make; built once
/// per lowering for [`Lower::read_as_numbers`], which asks it at every descriptor load. Walking
/// the whole program there instead (every phi until nothing changes, then every descriptor and
/// every instruction) made the question grow with the square of the program's size: over half of
/// all translation time.
pub(super) struct Readers {
    /// The phis a value is an argument of.
    pub(super) phis: FxHashMap<Value, Vec<Value>>,
    /// The instructions that read a value.
    pub(super) insts: FxHashMap<Value, Vec<Site>>,
    /// The descriptors built from what a load loads.
    taken: FxHashMap<Site, FxHashSet<Site>>,
    /// Per scalar load, the resource descriptors with a leaf made of its dwords: (descriptor,
    /// first dword of its first such leaf), in descriptor order ([`Lower::descriptor_data`]).
    pub(super) loaded_uses: FxHashMap<Site, Vec<(Site, u8)>>,
    /// The scalar loads whose dwords make a leaf of a sampler's descriptor.
    pub(super) sampler_loads: FxHashSet<Site>,
}

impl Readers {
    fn of(p: &Program, res: &Resources) -> Self {
        let mut r = Self::from_program(p);
        for d in &res.descriptors {
            let mut mine: Vec<Site> = Vec::new();
            for leaf in d.source.leaves() {
                if let Source::Loaded { load, .. } | Source::Fetched { load, .. } = leaf {
                    r.taken.entry(*load).or_default().insert(d.site);
                }
                if let Source::Loaded { load, first } = *leaf {
                    match d.role {
                        Role::Resource if !mine.contains(&load) => {
                            mine.push(load);
                            r.loaded_uses.entry(load).or_default().push((d.site, first));
                        }
                        Role::Sampler => {
                            r.sampler_loads.insert(load);
                        }
                        _ => {}
                    }
                }
            }
        }
        r
    }

    /// Who reads each value (no descriptors: `taken`, `loaded_uses`, `sampler_loads` empty).
    pub(super) fn from_program(p: &Program) -> Self {
        let mut r = Readers {
            phis: FxHashMap::default(),
            insts: FxHashMap::default(),
            taken: FxHashMap::default(),
            loaded_uses: FxHashMap::default(),
            sampler_loads: FxHashSet::default(),
        };
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                for &a in &phi.args {
                    r.phis.entry(a).or_default().push(phi.value);
                }
            }
            for (i, at) in block.insts.iter().enumerate() {
                for &(_, v) in &at.reads {
                    r.insts.entry(v).or_default().push((b, i));
                }
            }
        }
        r
    }
}

/// What [`Lower::new`] takes from the program alone: the same for every attempt of [`lower`],
/// which differ only in what the attempts before found (`bad`, `ask`, `together`, `wavewise`),
/// so made once and borrowed by each (each field is the [`Lower`] field of its name). A program
/// that needs many attempts spent a large part of its lowering building these again for each.
struct Fixed<'a> {
    phi_at: FxHashMap<Value, (usize, usize)>,
    readers: Readers,
    params: HashMap<Value, (usize, u32)>,
    descriptors: HashMap<(Site, bool), &'a Source>,
    scalar: HashMap<Site, Address>,
    exports: HashMap<Site, &'a Export>,
    interps: HashMap<Site, &'a Interp>,
    def_block: FxHashMap<Value, usize>,
    round16: Vec<Option<u8>>,
    /// [`all_lane_blocks`], made at the first attempt that needs it ([`Fixed::whole_blocks`]):
    /// a program with no descriptor join and no left-out branch never pays for it.
    whole_blocks: std::cell::OnceCell<Option<Vec<bool>>>,
    every: Option<Vec<bool>>,
    left: Vec<crate::ir::Left>,
    half_outputs: HashMap<u8, (bool, Option<u8>)>,
    writes_uavs: bool,
    /// Per-block: true if any UAV store/atomic in a predecessor (or loop back-edge) can reach the entry of block `b`.
    uav_write_reaches: Vec<bool>,
}

fn is_uav_write(i: &crate::ir::Inst) -> bool {
    matches!(i.fields, Fields::Image { .. } | Fields::Buffer { .. })
        && (i.name().contains("store") || i.name().contains("atomic"))
}

fn uav_write_reaches_blocks(p: &Program) -> Vec<bool> {
    let n = p.blocks.len();
    let mut reaches = vec![false; n];
    let mut stack = Vec::new();
    for block in &p.blocks {
        if block.insts.iter().any(is_uav_write) {
            for succ in block.exit.successors() {
                if !reaches[succ] {
                    reaches[succ] = true;
                    stack.push(succ);
                }
            }
        }
    }
    while let Some(b) = stack.pop() {
        for succ in p.blocks[b].exit.successors() {
            if !reaches[succ] {
                reaches[succ] = true;
                stack.push(succ);
            }
        }
    }
    reaches
}

impl<'a> Fixed<'a> {
    fn new(x: &'a Parts<'a>) -> Self {
        let p = x.p;
        let mut phi_at = FxHashMap::default();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, phi) in block.phis.iter().enumerate() {
                phi_at.insert(phi.value, (b, i));
            }
        }
        let whole_blocks = std::cell::OnceCell::new();
        let left = crate::ir::left(p);
        Fixed {
            phi_at,
            readers: Readers::of(p, x.res),
            params: x.res.params.iter().map(|&(v, p, d)| (v, (p, d))).collect(),
            descriptors: x
                .res
                .descriptors
                .iter()
                .map(|d| ((d.site, d.role == Role::Sampler), &d.source))
                .collect(),
            scalar: x.res.scalar.iter().copied().collect(),
            exports: x.io.exports.iter().map(|e| (e.site, e)).collect(),
            interps: {
                let mut m: HashMap<Site, &Interp> =
                    x.io.interps.iter().map(|(s, i)| (*s, i)).collect();
                // A first half whose result is also read as data (an f16 second half keeps
                // the other half of its dst, PS_DeferredTextured): evaluated as the pair it
                // starts. Approximate for those other bits (P0 + i P10 on the console); a
                // first half only the second half reads is gone before lowering.
                for (_, i) in &x.io.interps {
                    if let Interp::Interpolated { first, .. } = i {
                        for s in first {
                            m.entry(*s).or_insert(i);
                        }
                    }
                }
                m
            },
            def_block: p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, block)| {
                    block
                        .insts
                        .iter()
                        .flat_map(move |i| i.writes.iter().map(move |w| (w.1, b)))
                        .chain(block.phis.iter().map(move |phi| (phi.value, b)))
                })
                .collect(),
            round16: round16(p),
            every: if left.is_empty() {
                None
            } else {
                whole_blocks.get_or_init(|| all_lane_blocks(x.st)).clone()
            },
            whole_blocks,
            left: if crate::ir::gone_on() { left } else { Vec::new() },
            half_outputs: half_outputs(&x.native.io, &x.outputs),
            writes_uavs: p.blocks.iter().flat_map(|b| &b.insts).any(is_uav_write),
            uav_write_reaches: uav_write_reaches_blocks(p),
        }
    }

    /// [`all_lane_blocks`] of `st` (the program's structure), made once for every attempt.
    fn whole_blocks(&self, st: &Structured) -> Option<&[bool]> {
        self.whole_blocks.get_or_init(|| all_lane_blocks(st)).as_deref()
    }
}

/// Conditions [`Lower::live_edges`] keeps on its way back from a join (the last ones).
const MAX_KNOWN: usize = 4;

/// The sets of conditions [`Lower::live_edges`] has walked back from each join with, each
/// sorted and without repeats (`None` past its end).
struct Walked<C> {
    sets: FxHashSet<(Value, [Option<C>; MAX_KNOWN])>,
}

impl<C> Default for Walked<C> {
    fn default() -> Self {
        Walked { sets: HashSet::default() }
    }
}

impl<C: Copy + Ord + std::hash::Hash> Walked<C> {
    /// Whether a walk back from join `v` knowing `known` (at most [`MAX_KNOWN`] conditions,
    /// as a set) is new, which it records: not when every condition of a set walked from `v`
    /// before is among them (these lanes are some of those).
    fn first(&mut self, v: Value, known: &[C]) -> bool {
        debug_assert!(known.len() <= MAX_KNOWN);
        let mut set = [None; MAX_KNOWN];
        let mut n = 0;
        for &c in known {
            if !set[..n].contains(&Some(c)) {
                set[n] = Some(c);
                n += 1;
            }
        }
        set[..n].sort_unstable();
        // (each subset of `set`, in its order: how a set walked before is kept; the whole
        // set first, as a walk that comes again is the likeliest)
        let seen = (0u32..1 << n).rev().any(|pick| {
            let mut sub = [None; MAX_KNOWN];
            let mut m = 0;
            for (j, &c) in set[..n].iter().enumerate() {
                if pick >> j & 1 != 0 {
                    sub[m] = c;
                    m += 1;
                }
            }
            self.sets.contains(&(v, sub))
        });
        if !seen {
            self.sets.insert((v, set));
        }
        !seen
    }
}

pub(super) fn computed_with_readers(p: &Program, readers: &Readers, v: Value, depth: u32) -> bool {
    let Some(sites) = readers.insts.get(&v) else {
        return false;
    };
    let mut prev = None;
    for &(b, idx) in sites {
        if prev == Some((b, idx)) {
            continue;
        }
        prev = Some((b, idx));
        let i = &p.blocks[b].insts[idx];
        let name = i.name();
        let moves = matches!(
            name,
            "s_mov_b32"
                | "s_mov_b64"
                | "v_mov_b32"
                | "v_readfirstlane_b32"
                | "v_readlane_b32"
                | "v_writelane_b32"
                | "v_cndmask_b32"
        );
        let hit = match &i.fields {
            Fields::Sop { .. } | Fields::Valu(_) if moves => {
                depth > 0 && i.writes.iter().any(|w| computed_with_readers(p, readers, w.1, depth - 1))
            }
            Fields::Sop { .. } | Fields::Valu(_) => {
                !(name.starts_with("v_cmp") || name.starts_with("s_cmp"))
            }
            _ => false,
        };
        if hit {
            return true;
        }
    }
    false
}

/// The console patches consecutive color exports even for sparse
/// SV_Target rows. DecorationBlend_0010 has MRT0 and MRT1 for rows
/// 0 and 2. Use the rank of each row only for a complete dense patch
/// table. An explicit sparse export still names its row directly.
fn color_element(outputs: &[SigElement], io: &StageIo, mrt: u8) -> Option<usize> {
    let colors = || outputs.iter().enumerate().filter(|(_, o)| o.kind == 16);
    if let StageIo::Ps { patches, .. } = io
        && patches.len() == colors().count()
        && patches.iter().enumerate().all(|(i, p)| usize::from(p.mrt) == i)
    {
        return colors()
            .find(|(_, o)| colors().filter(|(_, e)| e.row < o.row).count() == usize::from(mrt))
            .map(|(i, _)| i);
    }
    outputs.iter().position(|o| o.kind == 16 && o.row == Some(u32::from(mrt)))
}

struct Lower<'a> {
    s: Shader,
    x: &'a Parts<'a>,
    bad: &'a HashMap<Value, Why>,
    lane_fail: HashMap<Value, Why>,
    /// [`legacy_tests`].
    legacy: FxHashMap<usize, u8>,
    packed_uv: Option<[usize; 2]>,
    deferred_roots: Option<[usize; 6]>,
    pose_terms: Option<[usize; 6]>,
    dissolve_cos: Option<usize>,
    velocity_reciprocal: Option<usize>,
    bin_readback: Option<((usize, usize), V)>,
    seed_inputs: Vec<usize>,
    noise_sines: Vec<usize>,
    tangent_rotation: Option<[usize; 2]>,
    normal_frame: Option<[usize; 4]>,
    vals: FxHashMap<Value, Val>,
    floats: FxHashMap<Value, V>,
    /// DXIL block per IR block (unreachable: none).
    block: Vec<Option<usize>>,
    cur: usize,
    /// The code of lane booleans by DXIL block, by node of [`Self::reordered`] (`true`)
    /// or of the structurisation's table ([`Self::lowered`]).
    bools: HashMap<(usize, bool, Bool), V>,
    /// The lane booleans as they are lowered ([`Self::boolean`]).
    reordered: Reordered,
    lane_bits: FxHashMap<Value, V>,
    /// IR phi location by value.
    phi_at: &'a FxHashMap<Value, (usize, usize)>,
    /// Who reads each value, for [`Self::read_as_numbers`].
    readers: &'a Readers,
    /// Descriptor dwords with no host value (addresses, formats, all of a constant
    /// buffer's): no program reads them as numbers ([`Self::dead`]).
    stale: HashSet<Value>,
    mask_phis: HashMap<Value, V>,
    pending_masks: Vec<(V, usize, usize)>,
    data_phis: Vec<(V, usize, usize)>,
    read_phis: FxHashSet<Value>,
    params: &'a HashMap<Value, (usize, u32)>,
    user_data: Option<V>,
    user_reads: BTreeMap<u32, UserData>,
    /// The table entries read from user data ([`Lower::user_slot`]): (root parameter, dword),
    /// the dword plus 1 for an entry's offset ([`Lower::view_at`]), plus 2 for the list's word.
    slot_words: Vec<(u8, u32)>,
    /// The host's slots read from user data ([`Lower::user_slot`]): their layout parameter
    /// and dword.
    user_words: FxHashMap<V, (usize, u32)>,
    /// The list's words read from user data ([`Lower::user_slot`]): the host bounds each to
    /// its view heap on the CPU (`d3d12x::draw::bounded`) where its top bit
    /// ([`super::shader::CONSTANTS_IN_HEAP`]) is clear.
    listed_words: FxHashSet<V>,
    /// The table entries the program loads views from at fixed places ([`demand`]).
    demand: Option<FxHashSet<(u8, u32)>>,
    /// Lowering the index of a raw view control flow, SCC or the lanes choose: its entries
    /// are read from the lists ([`Lower::in_heap`] takes the choice of their words).
    choosing: bool,
    /// Lowering the index of a raw view ([`Lower::raw_index`]).
    raw: bool,
    /// See [`super::HostShader::constant_views`] ([`Self::constant_view`]).
    constant_views: Vec<(u8, u32, u32)>,
    /// Table places the code moves halves through
    /// ([`super::HostShader::half_views`]), as lowered so far, and the
    /// accesses lowered so.
    half_views: std::collections::BTreeSet<(u8, u32)>,
    half_accesses: u32,
    /// Table entries (root parameter, entry) whose word the code takes as
    /// a view's slot alone, as lowered so far: a handle that does not take
    /// a list's word either way ([`Self::listed`]) was made of it; every
    /// entry of a table ([`super::EVERY_ENTRY`]) where one was made at a
    /// place the code does not fix. ([`super::HostShader::slot_views`].)
    slot_entries: std::collections::BTreeSet<(u8, u32)>,
    /// [`Self::places_read_as_halves`], found before the code is lowered.
    halves_only: std::collections::BTreeSet<(u8, u32)>,
    samplers: Vec<[u32; 4]>,
    descriptors: &'a HashMap<(Site, bool), &'a Source>,
    scalar: &'a HashMap<Site, Address>,
    exports: &'a HashMap<Site, &'a Export>,
    interps: &'a HashMap<Site, &'a Interp>,
    handles: HashMap<(usize, Site, u8, bool, (u32, u32)), V>,
    /// The DXIL block each scalar load was lowered in ([`Self::home`]).
    homes: FxHashMap<Site, usize>,
    /// The console blocks' immediate dominators ([`crate::ir::idoms`]).
    idom: Vec<usize>,
    /// Element strides read from the host's table by heap slot
    /// ([`super::shader::SLOT_STRIDES`]), by block and descriptor load.
    strides: HashMap<(usize, Site, u8), V>,
    /// View shifts read from the host's table by heap slot
    /// ([`super::shader::SLOT_SHIFTS`]), by block and descriptor load.
    shifts: HashMap<(usize, Site, u8), V>,
    /// The handle and first byte of a table's constant view
    /// ([`Self::table_constants`]), by block and descriptor load.
    constants: HashMap<(usize, Site, u8), (V, V)>,
    /// Per IR block: a `done` export is behind every lane entering it.
    exported: Vec<bool>,
    /// Reverse-postorder index per IR block.
    rpo: Vec<usize>,
    /// DXIL block each IR block ends in (guarded stores split blocks).
    tail: Vec<Option<usize>>,
    /// The program writes UAVs: barriers fence them too when a UAV write can reach them.
    writes_uavs: bool,
    uav_write_reaches: &'a [bool],
    /// src0 of the current instruction as DPP fetched it.
    src0: Option<V>,
    /// Compute code that reads other lanes: thread ids follow the host
    /// lanes, so lane n is console lane n.
    console_lanes: bool,
    /// Mesh: the thread index in the group (made in the entry block).
    flat: Option<V>,
    /// Mesh: IR blocks whose `s_barrier` is left out.
    no_barrier: HashSet<usize>,
    /// Mesh: where the output counts are set ([`mesh_counts_at`]).
    counts_at: Result<Option<(usize, usize, usize)>, Why>,
    /// A geometry program's copy shader ([`crate::geometry::copy_exports`]).
    copy: Vec<crate::geometry::CopyExport>,
    /// A group barrier before every LDS access (a console wave run as two host waves), but where
    /// `lds_left` leaves it out.
    split_lds: bool,
    /// With `split_lds`, LDS accesses in lane branches: per IR block whether every lane runs
    /// it, and where the host waves meet at its start and before its exit ([`lds_meetings`]).
    lds_meet: Option<(Vec<bool>, Vec<Meetings>)>,
    /// With `split_lds`: the meetings left out where no LDS write can lie since the halves last
    /// met ([`lds_left_out`]).
    lds_left: LdsLeft,
    /// With `split_lds`: the LDS meetings made and those left out, for the log.
    lds_counts: [u32; 2],
    /// A console wave64 program run as two host waves of 32 that exchange through LDS: the first
    /// of two exchange dwords, whether the group has no upper half (32 threads or fewer), and per
    /// IR block whether every lane runs it (exchanges need both halves there).
    exchange: Option<(u32, bool, Vec<bool>)>,
    /// With `exchange`: nothing is exchanged, each host wave acts as a wave
    /// of its own ([`with_local_waves`]).
    local: bool,
    /// The instruction being lowered may read a lane mask as a number under
    /// `local` (a bit count, a first set bit, `v_mbcnt`).
    local_ok: bool,
    /// With `local`: every mask read and lane read is taken per host wave
    /// ([`with_local_waves_any`]).
    local_any: bool,
    /// With `exchange`: VGPR values every lane holds alike ([`lane_uniform`]); a first-lane
    /// read of one needs nothing from the other host wave.
    uniform: HashSet<Value>,
    /// Per IR block whether every lane runs it ([`all_lane_blocks`]); None with an indirect
    /// exit. Made lazily on the first descriptor join, so programs without descriptor phis
    /// pay no post-dominator cost, and once for every attempt ([`Fixed::whole_blocks`]).
    whole_blocks: &'a std::cell::OnceCell<Option<Vec<bool>>>,
    /// Memoized [`Self::joined_alike`] results by `Source` pointer so shared DAG nodes are O(1).
    joined_alike_memo: std::cell::RefCell<HashMap<*const Source, bool>>,
    /// Set by [`Self::split_join`] when at least one widenable descriptor join was recorded via
    /// [`need`], and by a lane read where lanes left; checked after lowering all blocks (before
    /// `self.s.finish()`) so every such site in the program is collected in a single pass.
    split_join_needed: std::cell::Cell<bool>,
    /// With `exchange` and `by_hash::ALIKE`, or without `exchange`: what every lane of the
    /// console wave holds alike and where the wave stands together ([`super::alike`]),
    /// instead of `uniform`.
    alike: Option<super::alike::Alike>,
    /// With `exchange` and [`lane_batch_slots`]: LDS dwords for the lane reads of one block
    /// (the first, and how many per console wave), and the reads already fetched with an
    /// earlier one of their block, by IR block and machine offset ([`Self::lane_reads`]).
    batch_slots: Option<(u32, u32)>,
    lane_batch: HashMap<(usize, usize), V>,
    /// With `exchange`: the wave ORs that only steer a loop over each lane's own bits, which
    /// a host wave takes over its own lanes wherever they stand ([`super::own_bits`]).
    own_bits: super::own_bits::OwnBits,
    /// The console lane (0..63) of this thread, made in the entry block.
    clane: Option<V>,
    /// The first exchange dword of this thread's console wave ([`Self::exchange_pair`]).
    pair: Option<V>,
    /// DXIL blocks with dedicated exchange slots, checked before closing the tile loop.
    cascade: Option<CascadeLoop>,
    /// A console wave64 program in host waves of 32: the LDS dword counting the console threads
    /// handed to host waves (`wave_base`), and the base made in the entry block.
    halves: Option<u32>,
    wave_base: Option<V>,
    /// See [`Self::half`].
    half: Option<V>,
    /// Vertex and mesh outputs holding 16-bit values: row, whether two per
    /// dword, and the row packed after it.
    half_outputs: &'a HashMap<u8, (bool, Option<u8>)>,
    /// How lane masks become data.
    mask_data: MaskData,
    /// The instruction being lowered may read lane masks as data.
    mask_ok: bool,
    /// Ballots of masks read as data, by low dword: (low, high).
    ballots: HashMap<Value, (V, V)>,
    /// Masks whose ballot is being built: a mask whose lane bit needs its
    /// own value as a number (an opaque mask keyed by a dword it shares
    /// with another) would otherwise recurse until the stack overflows.
    balloting: HashSet<Value>,
    /// Block writing each value.
    def_block: &'a FxHashMap<Value, usize>,
    /// IR block being lowered.
    cur_ir: usize,
    /// The console instruction being lowered: its block and index there.
    cur_site: (usize, usize),
    /// [`with_console_branches`]: the VGPR values made of scalars ([`scalar_made`]), the number
    /// each was made as (the same in every lane of the console wave), and the joins of such
    /// numbers still to fill (the phi, the IR block and its phi).
    made_of: Made,
    made: HashMap<Value, V>,
    made_phis: Vec<(V, usize, usize)>,
    /// An instruction is being evaluated for every lane, whatever EXEC ([`Self::make`]).
    unguarded: bool,
    /// Index of the instruction being lowered in its IR block.
    cur_inst: usize,
    /// With `exchange` and [`with_made`]: the values made of scalars alone and the first-lane
    /// reads they serve ([`super::made`]).
    scalars: super::made::Made,
    /// For the values of `scalars`: what the scalars make, computed by every thread whether or
    /// not its lane is in EXEC (the instruction's result before its guard picks between it
    /// and the register's old value).
    free: HashMap<Value, V>,
    /// The instruction being lowered is one of `scalars`: its VGPR operands are read as what
    /// the scalars make ([`Self::get`]).
    free_on: bool,
    /// The joins of `free` values, filled like the other joins: (phi, IR block, phi index).
    free_phis: Vec<(V, usize, usize)>,
    /// Lane masks (low dwords) written by a compare of `scalars.compares` lowered that way:
    /// `lane_bits` holds the compare's answer for them in every thread.
    free_bits: HashSet<Value>,
    /// Whole-wave sections by block and start index.
    sections: HashMap<usize, HashMap<usize, super::wave::Section>>,
    /// Values written in a section that code outside it reads.
    section_out: HashSet<Value>,
    /// The program's constant table (the code from the first byte read
    /// through `s_getpc_b64` on): global, first byte, dwords.
    code_table: Option<(V, u32, u32)>,
    /// Backward branch target and watchdog limit for a recognized pixel loop.
    pixel_loop: Option<(usize, u32)>,
    /// Loop headers' iteration counters (see [`LOOP_LIMIT`]): the phi by
    /// IR block, and its incoming (value, DXIL block) pairs.
    counters: HashMap<usize, (V, Vec<(V, usize)>)>,
    /// The block a loop stopped by [`LOOP_LIMIT`] leaves the program from.
    abort: Option<usize>,
    /// The lanes of the host wave (two words; in a pixel program, the quad's positions) that
    /// reached each block below a branch whose region reads across lanes ([`Self::note_presence`]).
    presence: FxHashMap<usize, [V; 2]>,
    /// [`lane_regions`] that read across lanes.
    reading: std::cell::OnceCell<Vec<(usize, Vec<bool>)>>,
    /// IR blocks in which the lowering put a group barrier.
    meets: Vec<usize>,
    /// The branches a stripped form left out ([`crate::ir::left`]): where the console's
    /// wave leaves (or skips a region) when it has no lane left, and every lane goes on
    /// here. See [`Self::gone`].
    left: &'a [crate::ir::Left],
    /// Per IR block: the innermost of `left` whose region holds it.
    inner: Vec<Option<usize>>,
    /// Per IR block: the way a wave with no lane left takes at its branch
    /// ([`crate::ir::ways`]).
    ways: Vec<Option<crate::ir::Way>>,
    /// Per branch of `left` asked so far: [`Gone`].
    gone: HashMap<usize, Gone>,
    /// The branches of `left` (by block) where the whole thread group answers together.
    ask: &'a HashSet<usize>,
    /// The branches of `left` (by block) behind which a lane leaves loops only with its
    /// wave ([`Self::exit`]).
    together: &'a HashSet<usize>,
    /// The branches of `ask` where each console wave of the group answers for itself
    /// ([`Self::gone`]).
    wavewise: &'a HashSet<usize>,
    /// The first of the LDS dwords the host waves of a group answer through, one each.
    gone_slot: Option<u32>,
    /// This thread's dword of those (made in the entry block).
    gone_own: Option<V>,
    /// Per IR block: every lane runs it ([`all_lane_blocks`]); with `left` only.
    every: &'a Option<Vec<bool>>,
    /// Each [`Atom::QuadLive`] as its kill's branch takes it ([`Self::quad_live`]), and
    /// those taken as true there.
    quad_live: HashMap<Value, V>,
    quad_live_on: HashSet<Value>,
    /// [`quad_blocks`], made at the first kill.
    quad_whole: Option<Option<Vec<bool>>>,
    /// A pixel lane's position in its quad, once asked ([`Self::quad_position`]).
    quad_pos: Option<V>,
    /// [`all_lane_blocks`], made at a compute program's first sample with derivatives
    /// ([`Self::quad_lanes`]).
    quad_every: Option<Option<Vec<bool>>>,
    /// Lazily check the output layout for f16 transcendental operations.
    half_rows: std::cell::OnceCell<bool>,
    half_blend: std::cell::OnceCell<HalfBlend>,
    /// Last block's source lane and presence bit for each masked gradient input.
    quad_sources: Option<(usize, [(V, V); 3])>,
    /// Loads being lowered behind `gone`: see [`Span`].
    span: Option<Span>,
    /// A guard and "the wave is not gone" together, by DXIL block and guard.
    live_guards: HashMap<(usize, V), V>,
    /// The round mode of 16-bit float results (MODE bits 3:2) each IR block starts with, and
    /// the one in force at the instruction being lowered ([`round16`]).
    round16: &'a [Option<u8>],
    /// Packed tile maximum and minimum, in ds_read2 result order.
    water_extrema: [Option<V>; 2],
    mode16: Option<u8>,
    /// The queries of the sites with a candidate body, by site ordinal
    /// ([`rayquery::OpenQuery`]).
    ray_queries: HashMap<u32, rayquery::OpenQuery>,
}

/// The round mode of 16-bit float results (MODE bits 3:2: 0 nearest even, 3 toward zero)
/// after `inst`, from `mode` before it (`None`: not known). The title writes that field
/// alone, with a constant (`s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2)`, 0 or 3).
fn round16_after(inst: &Inst, mode: Option<u8>) -> Option<u8> {
    match (inst.name(), &inst.fields) {
        ("s_round_mode", Fields::Sopp { imm }) => Some((imm >> 2 & 3) as u8),
        (
            "s_setreg_imm32_b32" | "s_setreg_b32",
            Fields::Sop {
                src, imm: Some(h), ..
            },
        ) => {
            let (id, off, size) = (h & 0x3F, h >> 6 & 0x1F, (h >> 11 & 0x1F) + 1);
            // (register 1 is MODE; a write that misses bits 3:2 leaves them)
            if id != 1 || off >= 4 || off + size <= 2 {
                return mode;
            }
            match src.first() {
                Some(&Operand::Literal(x)) if off <= 2 && off + size >= 4 => {
                    Some((x >> (2 - off) & 3) as u8)
                }
                _ => None,
            }
        }
        _ => mode,
    }
}

// Normalized half blends can feed a coverage decision. Truncating D16
// inputs before weighting them biases the sum downward. When the program
// explicitly restores nearest rounding, preserve the intermediate weights too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HalfBlend {
    Default,
    Samples,
    SamplesAndWeights,
}

fn half_blend<'a>(ops: impl Iterator<Item = (&'a str, bool)>, nvidia: bool) -> HalfBlend {
    let (mut reciprocal, mut mixed, mut mask, mut nearest) = (false, false, false, false);
    for (name, sets_nearest) in ops {
        nearest |= sets_nearest;
        match name {
            "v_rcp_f16" => reciprocal = true,
            "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => mixed = true,
            "v_cmpx_gt_f16" | "v_cmpx_lt_f16" => mask = true,
            _ => {}
        }
    }
    if !reciprocal || !mixed || !mask {
        HalfBlend::Default
    } else if nearest {
        HalfBlend::SamplesAndWeights
    } else if nvidia {
        HalfBlend::Samples
    } else {
        HalfBlend::Default
    }
}

#[test]
fn normalized_half_blends_only_round_explicit_weights() {
    let ops = [("v_rcp_f16", false), ("v_cmpx_gt_f16", false), ("v_fma_mixlo_f16", false)];
    assert_eq!(half_blend(ops.into_iter(), true), HalfBlend::Samples);
    assert_eq!(half_blend(ops.into_iter(), false), HalfBlend::Default);
    for skip in 0..3 {
        let partial = ops.into_iter().filter(|op| *op != ops[skip]);
        assert_eq!(half_blend(partial, true), HalfBlend::Default);
    }
    let reset = [("s_setreg_imm32_b32", true)];
    assert_eq!(half_blend(reset.into_iter().chain(ops), false), HalfBlend::SamplesAndWeights);
}

/// The round mode of 16-bit float results each block starts with: nearest even at the
/// program's start, then as the MODE writes on the way set it; `None` where paths that set
/// it differently join (or a write is not a constant). (The start: every program record of
/// the title holds 0xC0 at +0x44, read as its FLOAT_MODE: every rounding to nearest even.)
fn round16(p: &Program) -> Vec<Option<u8>> {
    // None: not reached yet; Some(m): the mode (m None: not known).
    let mut entry: Vec<Option<Option<u8>>> = vec![None; p.blocks.len()];
    entry[0] = Some(Some(0));
    let order = crate::ir::reverse_postorder(&p.blocks);
    loop {
        let mut changed = false;
        for &b in &order {
            let Some(mut m) = entry[b] else { continue };
            for inst in &p.blocks[b].insts {
                m = round16_after(inst, m);
            }
            for s in p.blocks[b].exit.successors() {
                let new = match entry[s] {
                    None => Some(m),
                    Some(old) if old == m => continue,
                    Some(_) => Some(None),
                };
                if entry[s] != new {
                    entry[s] = new;
                    changed = true;
                }
            }
        }
        if !changed {
            return entry.into_iter().map(Option::flatten).collect();
        }
    }
}

/// What a thread knows behind a branch a stripped form left out ([`Lower::gone`]).
#[derive(Debug, Clone, Copy)]
struct Gone {
    /// No lane of the wave (the host wave, or every wave of the group) was left in EXEC
    /// at the branch, and that some was.
    gone: V,
    live: V,
    /// This lane was not in EXEC at the branch (or at one around it), and that it was.
    leaves: V,
    stays: V,
    /// The branch is an early-out and a gone wave ended there, as on the console: behind
    /// it the wave is never gone, and nothing needs keeping from it.
    ended: bool,
}

/// A run of memory loads in a region a stripped form's branch would have skipped
/// ([`Lower::gone`]): lowered into a block of their own that a wave with no lane left
/// does not enter.
struct Span {
    /// The block that branches around the loads, and where both ways join.
    head: usize,
    join: usize,
    /// What the loads wrote, with what a wave that did not run them holds instead: the
    /// register's old value for a VGPR (its lanes keep it), zero for a scalar.
    written: Vec<(Value, V)>,
}

/// Iterations after which a loop is left (per entry into it): pixel, vertex/mesh and compute
/// programs (`Lower::count_iteration`). The console runs a loop as long as its data says;
/// data the host has not mirrored yet (a null view reads zeros) can make that four billion
/// iterations, which hangs the host GPU until the driver resets it. A lane that reaches the
/// limit leaves the program as killed (a pixel discards). A compute loop of up to 65,536
/// passes runs in full (`CS_ReduceSumTechnique`'s loop over a count it reads, 2,031,619 in a
/// fuzzed world, some 31,700 passes a lane, was cut at 4,096).
// shortcut: a genuine pixel or vertex loop of more iterations than this is cut short too.
pub const LOOP_LIMIT: [u32; 3] = [1 << 7, 1 << 8, 1 << 16];

/// The bits of a corner's vertex index in a GFX10 primitive export: each corner has ten
/// bits, a 9-bit index (bits 0-8, 10-18, 20-28) and above it the corner's edge flag
/// (bits 9, 19, 29), which is no part of the index.
const CORNER_INDEX_MASK: u32 = 0x1FF;

/// Lane masks read as numbers (`s_bcnt1`, `s_ff1`, `v_mbcnt`, scalar
/// compares, bit tests) are ballots of the lanes' booleans, taken where the
/// mask is written: structurisation's `active` masks hold only lanes that
/// reach that block, so the ballot misses none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskData {
    /// Compute: host lane n is console lane n (the program declares the
    /// console's wave size), so ballots are the console's masks bit for bit
    /// and any use is exact.
    Console,
    /// Pixel and vertex programs: ballots over the host's wave, whatever its
    /// size. Only uses that mean the same on any wave are allowed: counts,
    /// the first lane, the count below a lane, equality (the HLSL wave
    /// operations the console compiler expands). Lanes taken out of a mask
    /// are host lanes (`s_ff1`, then `v_readlane` at a computed lane). The
    /// lane's own number (`v_mbcnt` of all lanes) stays in the console's wave:
    /// a wave32 program counts 0 to 31, and the host may run it in waves of 64
    /// (RADV does with pixel programs, and neither a pixel nor a vertex
    /// program can declare its wave size), which are then two of its waves.
    Host,
    /// Mesh programs: their lanes and waves (LDS per console wave) are the
    /// console's but no host wave size can be declared.
    None,
}

/// What a value holding a lane mask read as a number stops with.
pub(super) const LANE_MASK: Why = "a lane mask read as data";
/// A mask with lanes outside EXEC where it is written, read as a number where the lanes that
/// run that block are not all of the wave.
pub(super) const MASK_ELSEWHERE: Why = "a lane mask holding lanes elsewhere read as data";

/// Instructions that read a lane mask (not EXEC implicitly, not a lane's
/// bit) as a number.
/// Per IR block: every lane of the wave that started the program runs it – no per-lane branch
/// separates it from the entry (it lies in no lane branch's region: the blocks reachable from
/// the branch that do not post-dominate it). None with an indirect exit (not followed).
pub(super) fn all_lane_blocks(st: &Structured) -> Option<Vec<bool>> {
    let n = st.exits.len();
    let mut all = vec![true; n];
    for (_, region) in lane_regions(st)? {
        for b in (0..n).filter(|&b| region[b]) {
            all[b] = false;
        }
    }
    Some(all)
}

/// RTX PRO 6000 under Wine can exchange dv/dx and du/dy on 2D
/// SampleGrad. Rectangular mip chains make the difference observable.
/// Split waves need the exchange even in loops. For native wave32 the
/// observed workaround only holds for coordinates made together in a
/// block without a join. Keep the ordinary order after reconvergence.
fn transpose_quad_gradients(split_wave: bool, local_coords: bool, predecessors: usize) -> bool {
    split_wave || (local_coords && predecessors <= 1)
}

#[test]
fn quad_gradient_order_depends_on_where_the_coordinates_were_made() {
    assert!(transpose_quad_gradients(false, true, 1));
    assert!(!transpose_quad_gradients(false, true, 2));
    assert!(!transpose_quad_gradients(false, false, 1));
    assert!(transpose_quad_gradients(true, false, 2));
}

/// A sample followed by a compare that narrows EXEC and skips the next
/// block on an empty mask. Coordinates computed in that fallthrough block
/// can lack neighbors even when the first sample had a complete quad.
fn masked_followup(p: &Program, here: usize) -> bool {
    let &[pred] = p.blocks[here].preds.as_slice() else { return false; };
    let block = &p.blocks[pred];
    if !matches!(block.exit, crate::ir::Exit::Branch { not_taken, .. } if not_taken == here) {
        return false;
    }
    let [before @ .., cmp, branch] = block.insts.as_slice() else { return false; };
    branch.name() == "s_cbranch_execz" && cmp.name().starts_with("v_cmpx_")
        && before.iter().any(|i| i.name() == "image_sample")
}

#[test]
fn only_guard_the_masked_followup_to_an_implicit_sample() {
    let check = |prefix: &[u32]| {
        let code = prefix.iter().copied().chain([0xbf880002, 0xf0800708, 0x01440504, 0xbf810000])
            .flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        let p = crate::ir::build(&code, true, 64).unwrap();
        let here = p.blocks.iter().position(|b| b.offset == (prefix.len() + 1) * 4).unwrap();
        masked_followup(&p, here)
    };
    assert!(check(&[0xf0800708, 0x01440504, 0x7da41480]));
    assert!(!check(&[0x7da41480]));
    assert!(!check(&[0xf0800708, 0x01440504, 0xbf800000]));
}

/// Where the reads of a quad's lanes for an implicit derivative in block `here` take a
/// value made in block `made` (None: a program input, there on entry), `every` the blocks
/// every lane runs ([`all_lane_blocks`]) and `rpo` the blocks' reverse postorder numbers:
/// `here` if every lane runs it, else `made`, by the lanes that made it (a lane outside EXEC
/// here holds the value from there, as on the console, unless what it ran since wrote that
/// register; one outside EXEC there too holds an older value, which the reference leaves
/// unjudged). But where a loop holds `made` and not `here`, whose lanes may each have left
/// it at another iteration, `made` only if every lane runs it.
/// shortcut: else `here`, a lane that is not there as the host gives it.
pub(super) fn quad_block(blocks: &[crate::ir::Block], rpo: &[usize], every: Option<&[bool]>, here: usize, made: Option<usize>) -> Option<usize> {
    let runs = |b: usize| every.is_some_and(|e| e.get(b).copied().unwrap_or(false));
    let left = |d: usize| {
        (0..blocks.len()).any(|h| {
            // Avoid allocating a block mask for every non-header on each coordinate.
            let back = |q: usize| rpo[q] != usize::MAX && rpo[h] <= rpo[q];
            if !blocks[h].preds.iter().copied().any(back) { return false; }
            let inside = crate::ir::natural_loop(blocks, h, back);
            inside[d] && !inside[here]
        })
    };
    match made {
        _ if runs(here) => Some(here),
        Some(d) if d != here && !runs(d) && left(d) => Some(here),
        made => made,
    }
}

/// Every per-lane branch (by its block) with its region: the blocks reachable from it that do
/// not post-dominate it, which only some lanes run. Not the branches the wave takes together
/// ([`Structured::wide`]), nor those on scalar conditions. None with an indirect exit.
pub(super) fn lane_regions(st: &Structured) -> Option<Vec<(usize, Vec<bool>)>> {
    branch_regions(st, false)
}

/// [`lane_regions`]; with `every`, of every branch (a wave-wide or uniform one too).
pub(super) fn branch_regions(st: &Structured, every: bool) -> Option<Vec<(usize, Vec<bool>)>> {
    let n = st.exits.len();
    let mut succ: Vec<([usize; 2], u8)> = vec![([0, 0], 0); n];
    let mut branches: Vec<usize> = Vec::new();
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b] = ([t, 0], 1),
            LaneExit::Branch { taken, not_taken, when } => {
                succ[b] = ([taken, not_taken], 2);
                if every
                    || !(st.wide.contains(&b)
                        || st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_))))
                {
                    branches.push(b);
                }
            }
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    if branches.is_empty() {
        return Some(Vec::new());
    }
    // post-dominators (flat bitset: n * words u64s, zero allocations inside fixed-point loop)
    let words = n.div_ceil(64);
    let mut pdom = vec![u64::MAX; n * words];
    for b in 0..n {
        if succ[b].1 == 0 {
            let row = &mut pdom[b * words..(b + 1) * words];
            row.fill(0);
            row[b / 64] = 1u64 << (b % 64);
        }
    }
    let mut scratch = vec![0u64; words];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let (ts, cnt) = succ[b];
            if cnt == 0 {
                continue;
            }
            let t0 = ts[0] * words;
            scratch.copy_from_slice(&pdom[t0..t0 + words]);
            if cnt == 2 {
                let t1 = ts[1] * words;
                for w in 0..words {
                    scratch[w] &= pdom[t1 + w];
                }
            }
            scratch[b / 64] |= 1u64 << (b % 64);
            let row = &mut pdom[b * words..(b + 1) * words];
            if row != scratch.as_slice() {
                row.copy_from_slice(&scratch);
                changed = true;
            }
        }
    }
    let own = CONSOLE_BRANCHES.get();
    let mut regions = Vec::with_capacity(branches.len());
    let mut stack: Vec<usize> = Vec::new();
    for d in branches {
        let e = st.exits[d];
        // blocks reachable from the lane branch that do not post-dominate it
        let mut seen = vec![false; n];
        stack.clear();
        let (ds, dcnt) = succ[d];
        stack.extend_from_slice(&ds[..dcnt as usize]);
        let d_row = d * words;
        while let Some(b) = stack.pop() {
            if seen[b] || !(own && b == d) && (pdom[d_row + b / 64] >> (b % 64)) & 1 == 1 {
                continue;
            }
            seen[b] = true;
            let (bs, bcnt) = succ[b];
            stack.extend_from_slice(&bs[..bcnt as usize]);
        }
        // [`with_console_branches`]: a branch that is reached again that way closes a loop the
        // lanes go around on their own, so after the first round its own block holds only the
        // lanes still going around. What else is not whole depends on the side the console's
        // wave takes as soon as one lane asks for it ([`Structured::wave_any`]), carrying the
        // other lanes along masked. If that side stays in the loop (a loop each lane leaves on
        // its own), the lanes that left wait where the loop ends and the wave arrives there
        // whole, once. If it is the side that leaves the loop (lanes that step out and come
        // back: a `continue` with work, a `break` that may yet return), the console runs that
        // side's blocks once per round with every lane, but here only the lanes that asked
        // come, each in its own round: those blocks, as far as they lead back to the
        // branch, are not whole either.
        if own && seen[d] {
            seen[d] = true;
            let reach = |from: usize, inside: Option<&[bool]>, back: bool| {
                let mut r = vec![false; n];
                let mut stack = vec![from];
                while let Some(b) = stack.pop() {
                    if std::mem::replace(&mut r[b], true) || inside.is_some_and(|i| !i[b]) {
                        continue;
                    }
                    if back {
                        stack.extend((0..n).filter(|&q| {
                            let (qs, qcnt) = succ[q];
                            qs[..qcnt as usize].contains(&b)
                        }));
                    } else {
                        let (bs, bcnt) = succ[b];
                        stack.extend_from_slice(&bs[..bcnt as usize]);
                    }
                }
                r
            };
            let LaneExit::Branch { taken, not_taken, .. } = e else { unreachable!() };
            let sides = match st.wave_any.get(d).copied().flatten() {
                Some(true) => vec![taken],
                Some(false) => vec![not_taken],
                None => vec![taken, not_taken],
            };
            let before = reach(d, None, true);
            for side in sides {
                if seen[side] && reach(side, Some(&seen), false)[d] {
                    continue; // the wave's side is the loop itself
                }
                let after = reach(side, None, false);
                for b in 0..n {
                    seen[b] |= after[b] && before[b];
                }
            }
        }
        regions.push((d, seen));
    }
    Some(regions)
}

/// Per IR block: it ends in a per-lane branch that is reached again from itself by way of
/// blocks only some lanes run ([`lane_regions`]), and the lanes it lets go come together again
/// with those that stay (the branch has a post-dominator) – the test of a loop each lane
/// leaves on its own. Every lane runs such a block once ([`all_lane_blocks`] counts it in),
/// but a further round holds only the lanes still going around: the threads of a group pass
/// through it a different number of times, and all of them run on behind the loop. None with
/// an indirect exit.
pub(super) fn own_loop_tests(st: &Structured) -> Option<Vec<bool>> {
    let n = st.exits.len();
    let succ = |b: usize| -> Vec<usize> {
        match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End | LaneExit::Indirect => Vec::new(),
        }
    };
    let mut tests = vec![false; n];
    for (d, region) in lane_regions(st)? {
        // what the branch leads to: its region, and the blocks the region ends at
        let next: Vec<usize> = (0..n).filter(|&b| b == d || region[b]).flat_map(succ).collect();
        let again = region[d] || next.contains(&d);
        let rejoin = next.iter().any(|&b| b != d && !region[b]);
        tests[d] = again && rejoin;
    }
    Some(tests)
}

/// Per IR block: the lanes of a quad are in it together, all of them or none, so quad reads
/// there see the whole quad. No per-lane branch whose lanes can differ within a quad
/// separates the block from the entry: branches on uniform conditions, those the wave takes
/// together, and those whose condition is made of whole-quad answers ([`Atom::QuadLive`])
/// do not. A kill's way out ([`Atom::QuadLive`]) is not followed: a
/// quad takes it whole, or no lane does ([`Lower::quad_live`]), so it does not keep the
/// lanes of another branch from meeting again. None with an indirect exit.
pub(super) fn quad_blocks(st: &Structured) -> Option<Vec<bool>> {
    let n = st.exits.len();
    let by_quad = |d: usize, when: Bool| {
        st.wide.contains(&d)
            || st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_) | Atom::QuadLive(_)))
    };
    let kill = |when: Bool| st.bools.support(when).iter().any(|a| matches!(a, Atom::QuadLive(_)));
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b].push(t),
            // (the way out of a kill: the side the lanes of a quad without a live lane take)
            LaneExit::Branch { when, taken, not_taken } if by_quad(b, when) && kill(when) => {
                let leaves = |t: usize| matches!(st.exits[t], LaneExit::End);
                match (leaves(taken), leaves(not_taken)) {
                    (true, false) => succ[b].push(not_taken),
                    (false, true) => succ[b].push(taken),
                    _ => succ[b].extend([taken, not_taken]),
                }
            }
            LaneExit::Branch { taken, not_taken, .. } => succ[b].extend([taken, not_taken]),
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    // post-dominators (bitsets; a virtual exit after every End)
    let words = n.div_ceil(64);
    let full = vec![u64::MAX; words];
    let mut pdom: Vec<Vec<u64>> = (0..n)
        .map(|b| {
            let mut v = if succ[b].is_empty() { vec![0; words] } else { full.clone() };
            v[b / 64] |= 1 << (b % 64);
            v
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev().filter(|&b| !succ[b].is_empty()) {
            let mut v = full.clone();
            for &t in &succ[b] {
                for w in 0..words {
                    v[w] &= pdom[t][w];
                }
            }
            v[b / 64] |= 1 << (b % 64);
            if v != pdom[b] {
                pdom[b] = v;
                changed = true;
            }
        }
    }
    let mut whole = vec![true; n];
    for (d, e) in st.exits.iter().enumerate() {
        let LaneExit::Branch { when, .. } = *e else { continue };
        if by_quad(d, when) {
            continue;
        }
        // the blocks reachable from the branch that do not post-dominate it
        let mut seen = vec![false; n];
        let mut stack = succ[d].clone();
        while let Some(b) = stack.pop() {
            if seen[b] || pdom[d][b / 64] >> (b % 64) & 1 == 1 {
                continue;
            }
            seen[b] = true;
            stack.extend(succ[b].iter().copied());
        }
        for b in (0..n).filter(|&b| seen[b]) {
            whole[b] = false;
        }
    }
    Some(whole)
}

/// Scalars (SGPR values that are not lane masks, and SCC) written where only some lanes run
/// (in the region of a per-lane branch) and read where the others run too: (code offset of
/// the block that writes, of the block that reads). A thread that was not in the region
/// holds another value there than one that was, where the console has one value for the
/// wave; a wave-wide branch, a scalar branch or an exchange that depends on such a value
/// would not be the same in every thread. None with an indirect exit.
pub(super) fn scalar_escapes(p: &Program, st: &Structured) -> Option<Vec<(usize, usize)>> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let scalar = |r: Reg, v: Value| match r {
        Reg::S(c) => c != EXEC && c != EXEC + 1 && !is_mask(v),
        Reg::Scc => !st.scc_some.contains_key(&v),
        _ => false,
    };
    let mut def: HashMap<Value, usize> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            if scalar(phi.reg, phi.value) {
                def.insert(phi.value, b);
            }
        }
        for inst in &block.insts {
            for &(r, w) in &inst.writes {
                if scalar(r, w) {
                    def.insert(w, b);
                }
            }
        }
    }
    let mut out = Vec::new();
    for (_, region) in lane_regions(st)? {
        let inside = |b: usize| region.get(b).copied().unwrap_or(false);
        for (b, block) in p.blocks.iter().enumerate() {
            if inside(b) {
                continue;
            }
            for phi in &block.phis {
                // (a join outside the region takes what the region's edges bring)
                for &q in &block.preds {
                    if inside(q) && scalar(phi.reg, phi.value) {
                        out.push((p.blocks[q].offset, p.blocks[b].offset));
                    }
                }
            }
            for inst in &block.insts {
                for &(_, v) in &inst.reads {
                    if let Some(&d) = def.get(&v)
                        && inside(d)
                    {
                        out.push((p.blocks[d].offset, p.blocks[b].offset));
                    }
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    Some(out)
}

/// The per-lane branches (by block) whose regions hold a block of `needs` (blocks where two
/// host waves must meet, [`take_needs`]): the ones to take wave-wide
/// ([`crate::structure::structure_wide`]) so that every lane runs those blocks. None if one
/// of them is a branch whose wave-wide meaning is not known ([`Structured::wave_any`]).
pub(super) fn branches_around(st: &Structured, needs: &[usize]) -> Option<Vec<usize>> {
    let tests = own_loop_tests(st).unwrap_or_default();
    let test = |b: usize| lane_loop(st, b) || tests.get(b).copied().unwrap_or(false);
    let around: Vec<_> = branch_regions(st, true)?
        .into_iter()
        .filter(|(d, r)| {
            !st.wide.contains(d) && needs.iter().any(|&b| r.get(b).copied().unwrap_or(false) || b == *d && test(b))
        })
        .collect();
    let mut out = Vec::new();
    let mut outer = Vec::new();
    for (d, r) in &around {
        if let LaneExit::Branch { when, .. } = st.exits[*d]
            && !st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_)))
        {
            st.wave_any.get(*d).copied().flatten()?;
            out.push(*d);
            outer.push(r);
        }
    }
    for (d, _) in &around {
        if st.wave_any.get(*d).copied().flatten().is_some()
            && !out.contains(d)
            && outer.iter().any(|r| r.get(*d).copied().unwrap_or(false))
        {
            out.push(*d);
        }
    }
    Some(out)
}

/// Whether block `b` is a loop of its own that each lane leaves on its own: a per-lane branch
/// back to itself. Its block is not in its region ([`lane_regions`]), but after the first
/// round it holds only the lanes still going around.
fn lane_loop(st: &Structured, b: usize) -> bool {
    matches!(st.exits.get(b), Some(&LaneExit::Branch { taken, not_taken, when }) if (taken == b || not_taken == b)
        && !st.wide.contains(&b)
        && !st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_))))
}

/// [`branches_around`] for the program being emitted: with `by_hash::ALIKE`, the branches
/// at which lanes may part are those [`super::alike`] finds.
pub(super) fn branches_around_of(
    p: &Program,
    st: &Structured,
    res: &crate::resource::Resources,
    needs: &[usize],
) -> Option<Vec<usize>> {
    if super::by_hash::current_lowering().alike {
        return super::alike::find(p, st, &res.waterfall.reads)?.branches_around(p, st, needs);
    }
    branches_around(st, needs)
}

/// Whether a refusal is of code that needs every lane of the wave where it stands (two host
/// waves meeting there), which the other forms of the program may give it.
pub(super) fn needs_every_lane(what: &str) -> bool {
    what.ends_with("where not every lane runs") || what == MASK_ELSEWHERE
}

thread_local! {
    /// [`with_split_joins`].
    static SPLIT_JOINS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with a descriptor joined where lanes that took a per-lane branch meet again made
/// each lane's own, a non-uniform handle ([`Lower::split_join`]), not asked of the retry that
/// takes the branch wave-wide: the form after that retry failed. The setting before is back
/// when `f` returns or unwinds (a compile worker that catches a panic goes on with it).
pub(super) fn with_split_joins<T>(f: impl FnOnce() -> T) -> T {
    crate::scoped(&SPLIT_JOINS, true, f)
}

/// The blocks where the last lowering on this thread wanted every lane and did not have it
/// (its "... where not every lane runs" refusals), which it forgets.
pub(super) fn take_needs() -> Vec<usize> {
    NEEDS.take()
}

thread_local! {
    /// [`take_live_quads`].
    static LIVE_QUADS: std::cell::Cell<[u32; 2]> = const { std::cell::Cell::new([0; 2]) };
}

/// The kills of the lowerings on this thread since the last call whose branch a lane takes
/// by its quad ([`Lower::quad_live`]): those whose quads with no live lane leave there, and
/// those whose lanes all go on (the kill sits where a quad's lanes may be apart).
pub(super) fn take_live_quads() -> [u32; 2] {
    LIVE_QUADS.take()
}

fn need(block: usize) {
    NEEDS.with_borrow_mut(|n| {
        if !n.contains(&block) {
            n.push(block);
        }
    });
}

/// The legacy products (`v_mul_legacy_f32`, `v_fma_legacy_f32`, `v_fmac_legacy_f32`: a
/// zero factor makes the product +0 whatever the other is, an infinity or a NaN too) of `p`,
/// by code offset, with the factors the lowering tests for zero (bit k: source k), exact
/// for whatever the program reads ([`Lower::legacy_mul`]):
///
/// - none where the product is the plain one: of a source by itself (the legacy rule's +0
///   is the square's), a clamped product (DX10 clamp: the NaN of `0 × ∞` to the rule's 0;
///   not a multiply-add's, as its addend stays), a factor that is a finite number away
///   from zero ([`src_range`]; a zero factor is then the other's, whose product is the
///   plain one but for a zero's sign), or two finite factors;
/// - the finite factor where one is: the other's zero gives a zero product, an infinity
///   or a NaN of the other meets only a zero of it;
/// - both else (`min(|a|, |b|) == 0`, one compare).
fn legacy_tests(p: &Program, st: Option<&Structured>) -> FxHashMap<usize, u8> {
    let made_by: FxHashMap<Value, (&Inst, bool)> = p.blocks.iter().enumerate().flat_map(|(b, blk)| {
        blk.insts.iter().enumerate().flat_map(move |(i, inst)| inst.writes.iter().map(move |w| (w.1, (inst, st.is_none_or(|st| st.guards[b][i].is_some())))))
    }).collect();
    let tests = |inst: &Inst| {
        let Fields::Valu(v) = &inst.fields else { return 3 };
        let modifiers = |i: usize| (v.abs >> i & 1, v.neg >> i & 1);
        let same = v.src.get(1).is_some() && v.src[0] == v.src[1] && v.dpp.is_none() && Lower::sdwa_src(inst, 0) == Lower::sdwa_src(inst, 1) && modifiers(0) == modifiers(1);
        let range = |k: usize| src_range(&made_by, inst, k, 12).filter(|r| r.0.is_finite() && r.1.is_finite());
        let away = |k: usize| range(k).is_some_and(|(lo, hi)| lo > 1e-30 || hi < -1e-30);
        if same || v.clamp && inst.name() == "v_mul_legacy_f32" || away(0) || away(1) {
            return 0;
        }
        match (range(0).is_some(), range(1).is_some()) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        }
    };
    let legacy = |i: &&Inst| matches!(i.name(), "v_mul_legacy_f32" | "v_fma_legacy_f32" | "v_fmac_legacy_f32");
    p.blocks.iter().flat_map(|b| &b.insts).filter(legacy).map(|i| (i.machine.offset, tests(i))).collect()
}

/// The least and greatest value source `k` of `m` can be for every bit pattern the program
/// reads ([`value_range`]), with its modifiers.
fn src_range(made_by: &FxHashMap<Value, (&Inst, bool)>, m: &Inst, k: usize, depth: u8) -> Option<(f64, f64)> {
    let Fields::Valu(f) = &m.fields else { return None };
    if f.dpp.is_some() || f.sdwa.is_some() {
        return None;
    }
    let (lo, hi) = match *f.src.get(k)? {
        // (not a denormal, which a host may flush: the console's zero test takes it as 0)
        Operand::Const(128) => (0.0, 0.0),
        Operand::Const(c @ 240..=248) => {
            let k = [0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0, 0.159_154_94][usize::from(c - 240)];
            (k, k)
        }
        Operand::Literal(l) => Some(f32::from_bits(l)).filter(|v| *v == 0.0 || v.is_normal()).map(|v| (f64::from(v), f64::from(v)))?,
        Operand::Vector { reg, .. } => value_range(made_by, m.read(Reg::V(reg))?, depth)?,
        _ => return None,
    };
    let (lo, hi) = if f.abs >> k & 1 != 0 { (if lo <= 0.0 && hi >= 0.0 { 0.0 } else { lo.abs().min(hi.abs()) }, lo.abs().max(hi.abs())) } else { (lo, hi) };
    Some(if f.neg >> k & 1 != 0 { (-hi, -lo) } else { (lo, hi) })
}

/// The least and greatest value `x` can be for every bit pattern the program reads, never
/// a NaN (an end may be infinite): made of constants, conversions of integers and clamps
/// (NaN to 0 on the console and in the host's saturate), by sums, products, minimums and
/// maximums (the other operand against a NaN on both; with anything, the operand bounds
/// one side), reciprocals and roots of ranges above zero. A write under a guard keeps the
/// register's old value where EXEC is off. None where that is not shown within `depth`
/// instructions.
fn value_range(made_by: &FxHashMap<Value, (&Inst, bool)>, x: Value, depth: u8) -> Option<(f64, f64)> {
    const BIG: f64 = 1e37;
    let &(m, guarded) = made_by.get(&x)?;
    let Fields::Valu(f) = &m.fields else { return None };
    if depth == 0 {
        return None;
    }
    let name = m.name();
    let op = |k: usize| src_range(made_by, m, k, depth - 1);
    // (a zero against an infinity, or infinities of both signs, may make a NaN)
    let mul = |(a, b): (f64, f64), (c, d): (f64, f64)| {
        let zero_inf = |lo: f64, hi: f64, l: f64, h: f64| lo <= 0.0 && hi >= 0.0 && (l.is_infinite() || h.is_infinite());
        if zero_inf(a, b, c, d) || zero_inf(c, d, a, b) {
            return None;
        }
        let p = [a * c, a * d, b * c, b * d];
        Some((p.iter().copied().fold(f64::INFINITY, f64::min), p.iter().copied().fold(f64::NEG_INFINITY, f64::max)))
    };
    let add = |(a, b): (f64, f64), (c, d): (f64, f64)| {
        (!(b == f64::INFINITY && c == f64::NEG_INFINITY || a == f64::NEG_INFINITY && d == f64::INFINITY)).then_some((a + c, b + d))
    };
    let neg = |(a, b): (f64, f64)| (-b, -a);
    // the destination's old value: a multiply-add's addend, and what a lane outside EXEC keeps
    let old = || match f.dst {
        Some(Operand::Vector { reg, .. }) => value_range(made_by, m.read(Reg::V(reg))?, depth - 1),
        _ => None,
    };
    let (lo, hi) = if f.clamp && name.ends_with("_f32") && !name.starts_with("v_cvt_") {
        // a clamp keeps any float result, a NaN too, within 0 and 1
        (0.0, 1.0)
    } else {
        let (lo, hi) = match name {
            "v_mov_b32" => op(0)?,
            "v_add_f32" => add(op(0)?, op(1)?)?,
            "v_sub_f32" => add(op(0)?, neg(op(1)?))?,
            "v_subrev_f32" => add(op(1)?, neg(op(0)?))?,
            "v_mul_f32" | "v_mul_legacy_f32" => mul(op(0)?, op(1)?)?,
            "v_fma_f32" | "v_mad_f32" => add(mul(op(0)?, op(1)?)?, op(2)?)?,
            "v_fmac_f32" | "v_mac_f32" => add(mul(op(0)?, op(1)?)?, old()?)?,
            // a NaN gives the other operand; one of anything bounds the result on one side
            "v_max_f32" => match (op(0), op(1)) {
                (Some(a), Some(b)) => (a.0.max(b.0), a.1.max(b.1)),
                (Some(a), None) | (None, Some(a)) => (a.0, f64::INFINITY),
                _ => return None,
            },
            "v_min_f32" => match (op(0), op(1)) {
                (Some(a), Some(b)) => (a.0.min(b.0), a.1.min(b.1)),
                (Some(a), None) | (None, Some(a)) => (f64::NEG_INFINITY, a.1),
                _ => return None,
            },
            "v_rcp_f32" => op(0).filter(|r| r.0 > 0.0).map(|(a, b)| (1.0 / b, 1.0 / a))?,
            "v_rsq_f32" => op(0).filter(|r| r.0 > 0.0).map(|(a, b)| (1.0 / b.sqrt(), 1.0 / a.sqrt()))?,
            "v_sqrt_f32" => op(0).filter(|r| r.0 >= 0.0).map(|(a, b)| (a.sqrt(), b.sqrt()))?,
            "v_cvt_f32_u32" => (0.0, 4_294_967_296.0),
            "v_cvt_f32_i32" => (-2_147_483_648.0, 2_147_483_648.0),
            "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => (0.0, 255.0),
            _ => return None,
        };
        let k = [1.0, 2.0, 4.0, 0.5][usize::from(f.omod & 3)];
        (lo * k, hi * k)
    };
    let (lo, hi) = if guarded { old().map(|(a, b)| (lo.min(a), hi.max(b)))? } else { (lo, hi) };
    // past what a float holds (rounding aside): an infinity
    let edge = |v: f64| if v.abs() > BIG { v.signum() * f64::INFINITY } else { v };
    Some((edge(lo), edge(hi)))
}

/// The code offsets of `p`'s legacy products that the translation takes plain
/// ([`legacy_tests`]).
pub(super) fn plain_products(p: &Program) -> Vec<usize> {
    let mut at: Vec<_> = legacy_tests(p, crate::structure::structure(p).ok().as_ref()).into_iter().filter(|e| e.1 == 0).map(|e| e.0).collect();
    at.sort_unstable();
    at
}

/// VGPR values that are the same in every lane holding them (`all` is [`all_lane_blocks`]):
/// written by an instruction every arriving lane runs (no guard), lane by lane, from scalars,
/// constants and such values; or loaded from an address made of them. The compiler keeps
/// wave-uniform data in VGPRs and fetches it with `v_readfirstlane`.
/// shortcut: a value joined by a phi counts only where every predecessor is a block all lanes
/// run (no lane branch can have split the arriving lanes); loop-carried values never do.
pub(super) fn lane_uniform(p: &Program, st: &Structured, all: &[bool]) -> HashSet<Value> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let mut same: HashSet<Value> = HashSet::new();
    for b in crate::ir::reverse_postorder(&p.blocks) {
        let block = &p.blocks[b];
        let whole = block.preds.iter().all(|&q| all.get(q).copied().unwrap_or(false));
        for phi in &block.phis {
            if matches!(phi.reg, Reg::V(_)) && whole && phi.args.iter().all(|a| same.contains(a)) {
                same.insert(phi.value);
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            let ops: Vec<Operand> = match &inst.fields {
                Fields::Valu(v)
                    if v.dpp.is_none()
                        && v.sdwa.is_none()
                        && !name.starts_with("v_mbcnt")
                        && !name.starts_with("v_cmpx")
                        && !name.contains("lane") =>
                {
                    v.src.clone()
                }
                _ => continue,
            };
            if st.guards[b][i].is_some() {
                continue; // lanes outside EXEC keep another value
            }
            let alike = ops.iter().all(|op| match *op {
                Operand::Vector { reg, .. } => {
                    // every dword of the operand the instruction reads from that register on
                    let read: Vec<Value> =
                        inst.reads.iter().filter(|r| matches!(r.0, Reg::V(x) if x >= reg)).map(|r| r.1).collect();
                    !read.is_empty() && read.iter().all(|x| same.contains(x))
                }
                // a scalar is one value; a lane mask is not, unless a compare of such values made it
                Operand::Scalar { code, .. } if code != NULL => {
                    inst.read(Reg::S(code)).is_none_or(|x| !is_mask(x) || same.contains(&x))
                }
                _ => true,
            });
            if alike {
                same.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
            }
        }
    }
    same
}

/// VGPR values made of scalars ([`scalar_made`]).
#[derive(Default)]
struct Made {
    /// The instructions and VGPR joins that make such a value.
    makes: HashSet<Value>,
    /// The instructions among them, by site: evaluated once more in every lane, whatever EXEC.
    evals: HashSet<(usize, usize)>,
    /// `v_readfirstlane_b32` sites that read one where the lanes in EXEC hold it.
    reads: HashSet<(usize, usize)>,
}

/// The compiler computes with scalars in VGPRs (a float operation has no scalar form) and
/// takes the result back with `v_readfirstlane_b32`: every lane in EXEC holds the same number,
/// a function of scalars. Two host waves need not exchange such a read (two or four group
/// barriers): each lane computes the number itself, with the operation's operands replaced by
/// the numbers they were made as, whether it is in EXEC or not (a lane outside EXEC keeps
/// its register, which the value proper still says).
///
/// A value is made of scalars when a plain operation (or a buffer load at such an address)
/// writes it from constants, scalars the whole console wave shares, and such values; or a
/// join brings such values over edges the wave takes together (`all`: the blocks every lane
/// runs). An operand, and the read at the end, must stand where the lanes in EXEC all hold
/// the made number: the write was not masked (every lane that passed it has it), or it was
/// masked by an EXEC that holds every lane of the EXEC here and that no block between the
/// two can have changed (`covers`).
/// `shared` are the scalars that are not the wave's: a waterfall loop's first-lane reads and
/// what a loop over a wave OR's own bits keeps per host wave, with all that derives from them.
// shortcut: with no lane in EXEC the console's first-lane read gives lane 0's register, which
// such a lane does not hold as made; the made number is given all the same. The compiler reads
// a first lane only for values it uses under that EXEC.
fn scalar_made(p: &Program, st: &Structured, all: &[bool], per_lane: &[Value]) -> Made {
    const PLAIN: &[&str] = &[
        "v_mov_b32", "v_add_f32", "v_sub_f32", "v_subrev_f32", "v_mul_f32", "v_mul_legacy_f32",
        "v_rcp_f32", "v_rcp_iflag_f32", "v_rsq_f32", "v_sqrt_f32", "v_max_f32", "v_min_f32",
        "v_fma_f32", "v_mad_f32", "v_fma_legacy_f32", "v_cvt_f32_u32", "v_cvt_f32_i32",
        "v_cvt_u32_f32", "v_cvt_i32_f32", "v_add_nc_u32", "v_sub_nc_u32", "v_subrev_nc_u32",
        "v_mul_lo_u32", "v_mul_hi_u32", "v_lshlrev_b32", "v_lshrrev_b32", "v_ashrrev_i32",
        "v_and_b32", "v_or_b32", "v_xor_b32", "v_not_b32", "v_lshl_add_u32", "v_add3_u32",
        "v_min_u32", "v_max_u32", "v_floor_f32", "v_trunc_f32", "v_rndne_f32", "v_ceil_f32",
        "v_cvt_f32_f16", "v_cvt_f32_ubyte0", "v_cvt_f32_ubyte1", "v_cvt_f32_ubyte2",
        "v_cvt_f32_ubyte3", "v_fma_mix_f32",
    ];
    let n = p.blocks.len();
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    // scalars that derive from a per-lane or per-host-wave scalar (through scalars: what a
    // VGPR or a lane mask gives back to a scalar is a first lane, a lane or a ballot)
    let scalar = |r: Reg| matches!(r, Reg::Scc) || matches!(r, Reg::S(c) if c != EXEC && c != EXEC + 1);
    let mut tainted: HashSet<Value> = per_lane.iter().copied().collect();
    let mut def: HashMap<Value, usize> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        def.extend(block.phis.iter().map(|phi| (phi.value, b)));
        def.extend(block.insts.iter().flat_map(|i| i.writes.iter().map(move |w| (w.1, b))));
    }
    let mut changed = !tainted.is_empty();
    while changed {
        changed = false;
        for block in &p.blocks {
            for phi in &block.phis {
                if scalar(phi.reg) && phi.args.iter().any(|a| tainted.contains(a)) {
                    changed |= tainted.insert(phi.value);
                }
            }
            for inst in &block.insts {
                if inst.reads.iter().any(|r| scalar(r.0) && tainted.contains(&r.1)) {
                    for w in inst.writes.iter().filter(|w| scalar(w.0)) {
                        changed |= tainted.insert(w.1);
                    }
                }
            }
        }
    }
    // The blocks that can run after block `from` before one of `walls` runs again (the walls
    // themselves where reached).
    let onward = |from: usize, walls: &[(usize, usize)]| -> Vec<bool> {
        let mut seen = vec![false; n];
        let mut stack = p.blocks[from].exit.successors().to_vec();
        while let Some(x) = stack.pop() {
            if !std::mem::replace(&mut seen[x], true) && !walls.iter().any(|w| w.0 == x) {
                stack.extend(p.blocks[x].exit.successors());
            }
        }
        seen
    };
    // Whether the lanes in EXEC at `at` were in EXEC at each of `sites` (the writes a made
    // value comes from; a lane that holds the value passed the one that wrote it last).
    let bools = std::cell::RefCell::new(st.bools.clone());
    let covers = |sites: &[(usize, usize)], at: (usize, usize)| -> bool {
        let here = st.guards[at.0][at.1];
        sites.iter().all(|&(b, i)| {
            let there = st.guards[b][i];
            let Some(g) = there else {
                return true; // no lane passed that write outside EXEC
            };
            // EXEC here is that EXEC or a part of it (as functions of the lanes' mask bits;
            // what holds in every lane that enters this block counts for the lanes here)
            if there != here
                && !here.is_some_and(|h| bools.borrow_mut().implies(h, g))
                && !bools.borrow_mut().implies(st.reach[at.0], g)
            {
                return false;
            }
            if b == at.0 && i < at.1 {
                return true;
            }
            // That function names the same lanes as it did at the write, unless a value it
            // reads was written anew on the way from that write to here. A way that passes
            // another of the writes does not count: the value is then that one's.
            let after = onward(b, sites);
            st.bools.support(g).iter().all(|a| {
                a.values().all(|v| {
                    def.get(&v).is_none_or(|&d| {
                        !after[d] || !(d == at.0 || !sites.iter().any(|w| w.0 == d) && onward(d, sites)[at.0])
                    })
                })
            })
        })
    };
    let sections: Vec<_> = (0..n).map(|b| super::wave::sections(p, b)).collect();
    let mut sites: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
    let mut out = Made::default();
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::V(_))
                    || sites.contains_key(&phi.value)
                    || !block.preds.iter().all(|&q| all.get(q).copied().unwrap_or(false))
                    || !phi.args.iter().all(|a| sites.contains_key(a))
                {
                    continue;
                }
                let mut from: Vec<(usize, usize)> = phi.args.iter().flat_map(|a| sites[a].clone()).collect();
                from.sort_unstable();
                from.dedup();
                sites.insert(phi.value, from);
                out.makes.insert(phi.value);
                changed = true;
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let name = inst.name();
                if sections[b].iter().any(|(s, sec)| i > *s && i < sec.end) {
                    continue;
                }
                let made_at = |reg: u8, sites: &HashMap<Value, Vec<(usize, usize)>>, covers: &dyn Fn(&[(usize, usize)], (usize, usize)) -> bool| {
                    inst.read(Reg::V(reg)).is_some_and(|y| sites.get(&y).is_some_and(|s| covers(s, (b, i))))
                };
                if name == "v_readfirstlane_b32" {
                    if let Fields::Valu(v) = &inst.fields
                        && let Some(&Operand::Vector { reg, .. }) = v.src.first()
                        && made_at(reg, &sites, &covers)
                    {
                        changed |= out.reads.insert((b, i));
                    }
                    continue;
                }
                if out.evals.contains(&(b, i)) {
                    continue;
                }
                // (scalars: the wave's own, and no lane mask but EXEC)
                if inst.reads.iter().any(|&(r, x)| scalar(r) && (tainted.contains(&x) || is_mask(x)))
                    || inst.writes.iter().any(|w| !matches!(w.0, Reg::V(_)))
                    || inst.writes.is_empty()
                {
                    continue;
                }
                let ok = match &inst.fields {
                    Fields::Valu(v) => {
                        PLAIN.contains(&name)
                            && v.dpp.is_none()
                            && v.sdwa.is_none()
                            && inst.writes.len() == 1
                            && matches!(v.dst, Some(Operand::Vector { dwords: 1, .. }))
                            && v.src.iter().all(|op| match *op {
                                Operand::Vector { reg, dwords } => dwords == 1 && made_at(reg, &sites, &covers),
                                Operand::Scalar { .. } | Operand::Const(_) | Operand::Literal(_) => true,
                                _ => false,
                            })
                    }
                    Fields::Buffer { addr, soffset, offen, idxen, lds, tfe, .. } => {
                        name.starts_with("buffer_load_")
                            && !lds
                            && !tfe
                            && matches!(soffset, Operand::Scalar { .. } | Operand::Const(_))
                            && match *addr {
                                Operand::Vector { reg, dwords } if *offen || *idxen => {
                                    (0..dwords).all(|k| made_at(reg + k, &sites, &covers))
                                }
                                _ => true,
                            }
                    }
                    Fields::Image { addr, .. } => {
                        matches!(name, "image_load" | "image_load_mip")
                            && addr.iter().all(|op| match *op {
                                Operand::Vector { reg, dwords } => (0..dwords).all(|k| made_at(reg + k, &sites, &covers)),
                                _ => false,
                            })
                    }
                    _ => false,
                };
                if ok {
                    for w in &inst.writes {
                        sites.insert(w.1, vec![(b, i)]);
                        out.makes.insert(w.1);
                    }
                    out.evals.insert((b, i));
                    changed = true;
                }
            }
        }
    }
    out
}

/// What a register value holds, for [`wave_local`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wave {
    /// Nothing that depends on how the threads are divided into waves.
    Plain,
    /// The number of the wave's first lane in a mask (`s_ff1`).
    First,
    /// A reduction over the wave's lanes: a count, a sum, a minimum...
    Total(super::wave::Op),
    /// A count or sum over the lanes below this one.
    Prefix,
    /// Derived from what a first-lane atomic returned: the slots the wave reserved.
    Base,
    /// A mix the idiom does not make.
    Mixed,
}

/// Whether a console wave64 program may run with each host wave as a wave of its own
/// ([`with_local_waves`]): its wave-wide values are used only as the allocation idiom uses
/// them, which does not care how the threads are divided into waves. A first-lane number only
/// picks the first lane; a count or sum only goes into that lane's atomic on a shared counter;
/// a prefix only goes onto the base that atomic returned; the first lane does nothing else.
/// Anything else done with them takes one wave to be the whole thread group (a tile's result,
/// say) and is refused, with the offset and what was found.
/// Lane masks read as numbers by other instructions and lane reads outside whole-wave sections
/// are stopped by the lowering itself.
// shortcut: `v_readfirstlane` of a value that differs between lanes is taken as it is (this
// host wave's first lane), and a guarded write of a plain value over a wave-dependent one is
// the only mix of old and new lanes that is looked at.
pub(super) fn wave_local(p: &Program, st: &Structured) -> Result<(), (usize, &'static str)> {
    use super::wave::{Op, Shape};
    const FIRST: Why = "a wave's first-lane number used as data";
    const TOTAL: Why = "a count or sum over the wave used as data";
    const PREFIX: Why = "a count or sum over the lanes below used without a reserved base";
    const MIXED: Why = "a value that depends on the wave on some paths only";
    const EFFECT: Why = "a write by the wave's first lane other than its reservation";
    // by hash ([`super::by_hash::OWN_BARRIERS`]): the reservation may be on a counter in LDS
    let lds_counter = super::by_hash::current_lowering().own_barriers.is_some();
    fn of(kind: &HashMap<Value, Wave>, v: Option<Value>) -> Wave {
        v.and_then(|v| kind.get(&v).copied()).unwrap_or(Wave::Plain)
    }
    fn put(kind: &mut HashMap<Value, Wave>, v: Value, k: Wave) {
        if k == Wave::Plain {
            kind.remove(&v);
        } else {
            kind.insert(v, k);
        }
    }
    let wild = |k: Wave| !matches!(k, Wave::Plain | Wave::Base);
    let why = |k: Wave| match k {
        Wave::First => FIRST,
        Wave::Total(_) => TOTAL,
        Wave::Prefix => PREFIX,
        _ => MIXED,
    };
    // a mask (by its low dword) under which only a wave's first lane runs
    let first_mask = |firsts: &HashSet<Value>, m: Option<Value>| {
        m.and_then(|m| st.masks.get(&m)).is_some_and(|&b| {
            st.bools
                .support(b)
                .iter()
                .any(|a| matches!(a, Atom::Lane(v) if firsts.contains(v)))
        })
    };
    // One instruction outside a section: the kind of what it writes, and whether it is a
    // first lane's reservation.
    let step = |inst: &Inst, kind: &HashMap<Value, Wave>, firsts: &mut HashSet<Value>| -> Result<(Wave, bool), Why> {
        let name = inst.name();
        let val = |op: &Operand| match *op {
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
            Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
            _ => None,
        };
        let ops: Vec<Operand> = match &inst.fields {
            Fields::Valu(v) => v.src.clone(),
            Fields::Sop { dst, src, .. } => {
                let mut o = src.clone();
                if matches!(name, "s_addk_i32" | "s_mulk_i32") {
                    o.extend(dst.iter().copied());
                }
                o
            }
            Fields::Buffer { data, .. } if name.contains("_atomic_") || name.contains("_store_") => {
                data.iter().copied().collect()
            }
            Fields::Ds { data, .. } if name == "ds_add_rtn_u32" && lds_counter => data.clone(),
            _ => Vec::new(),
        };
        let kinds: Vec<Wave> = ops.iter().map(|o| of(kind, val(o))).collect();
        // Everything else it reads (addresses, descriptors, SCC, the high dwords of wide
        // operands) must not depend on the wave. Not EXEC, and not the old value of a VGPR it
        // writes, which only the lanes outside EXEC keep.
        let named: Vec<Value> = ops.iter().filter_map(&val).collect();
        for &(r, v) in &inst.reads {
            let kept = matches!(r, Reg::V(_)) && inst.writes.iter().any(|w| w.0 == r);
            if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || kept || named.contains(&v) {
                continue;
            }
            let k = of(kind, Some(v));
            if wild(k) {
                return Err(why(k));
            }
        }
        let w = kinds.iter().copied().find(|&k| wild(k)).unwrap_or(Wave::Mixed);
        let sum = |k: Wave| k == Wave::Total(Op::AddU);
        let is_mask = |o: &Operand| {
            val(o).is_some_and(|v| st.masks.contains_key(&v) || st.highs.contains_key(&v))
        };
        let mut reserved = false;
        let out = match (name, &kinds[..]) {
            ("s_ff1_i32_b64" | "s_ff1_i32_b32", _) if ops.first().is_some_and(is_mask) => Wave::First,
            ("s_bcnt1_i32_b64" | "s_bcnt1_i32_b32", _) if ops.first().is_some_and(is_mask) => {
                Wave::Total(Op::AddU)
            }
            // bits of a mask below the lane; with -1 for the mask, the lane's number
            ("v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32", [_, b]) => {
                match (matches!(ops[0], Operand::Scalar { .. }), *b) {
                    (_, Wave::Prefix) | (true, Wave::Plain | Wave::Base) => Wave::Prefix,
                    (false, Wave::Plain | Wave::Base) => Wave::Plain,
                    (_, k) => return Err(why(k)),
                }
            }
            // nothing wave-dependent goes in; what derives from a reserved base stays marked
            _ if !kinds.iter().any(|&k| wild(k)) => {
                let derives = matches!(inst.fields, Fields::Valu(_) | Fields::Sop { .. });
                if derives && kinds.contains(&Wave::Base) { Wave::Base } else { Wave::Plain }
            }
            ("v_mov_b32" | "s_mov_b32", [k]) => *k,
            ("v_cmp_eq_i32" | "v_cmp_eq_u32" | "v_cmpx_eq_i32" | "v_cmpx_eq_u32", [a, b]) => {
                // the lane whose own number is the first lane's
                let lane = match (*a, *b) {
                    (Wave::First, k) if !wild(k) => &ops[1],
                    (k, Wave::First) if !wild(k) => &ops[0],
                    _ => return Err(why(w)),
                };
                if !matches!(lane, Operand::Vector { .. }) {
                    return Err(FIRST);
                }
                let mask = match &inst.fields {
                    _ if name.starts_with("v_cmpx") => inst.write(Reg::S(EXEC)),
                    Fields::Valu(v) => match v.dst {
                        Some(Operand::Scalar { code, .. }) => inst.write(Reg::S(code)),
                        _ => None,
                    },
                    _ => None,
                };
                firsts.extend(mask);
                Wave::Plain
            }
            ("v_add_nc_u32" | "s_add_i32", [a, b]) => match (*a, *b) {
                (Wave::Prefix, Wave::Base) | (Wave::Base, Wave::Prefix) => Wave::Base,
                (Wave::Prefix, Wave::Plain | Wave::Prefix) | (Wave::Plain, Wave::Prefix) => Wave::Prefix,
                (x, y) if sum(x) && sum(y) => x,
                _ => return Err(why(w)),
            },
            ("v_sub_nc_u32" | "s_sub_i32", [a, b]) => match (*a, *b) {
                (Wave::Base, Wave::Prefix) => Wave::Base,
                (Wave::Prefix, Wave::Plain) => Wave::Prefix,
                (Wave::Plain, y) if sum(y) && matches!(ops[0], Operand::Const(128)) => y,
                _ => return Err(why(w)),
            },
            ("s_mul_i32" | "v_mul_lo_u32" | "v_mul_u32_u24", [a, b]) => match (*a, *b) {
                (x, Wave::Plain) | (Wave::Plain, x) if sum(x) || x == Wave::Prefix => x,
                _ => return Err(why(w)),
            },
            ("s_lshl_b32", [x, Wave::Plain]) | ("v_lshlrev_b32", [Wave::Plain, x])
                if sum(*x) || *x == Wave::Prefix =>
            {
                *x
            }
            ("v_lshl_add_u32", [Wave::Prefix, Wave::Plain, c]) if !wild(*c) => {
                if *c == Wave::Base { Wave::Base } else { Wave::Prefix }
            }
            // The multiply and the add above in one instruction: a prefix times a plain size,
            // onto the reserved base or not. The compiler makes it where every lane takes the
            // same number of slots (the first lane reserves count * size, each lane takes
            // base + prefix * size; CS_ScanMip0-3 at 0x6b4 / 0x61c).
            ("v_mad_u32_u24", [Wave::Prefix, Wave::Plain, c] | [Wave::Plain, Wave::Prefix, c]) if !wild(*c) => {
                if *c == Wave::Base { Wave::Base } else { Wave::Prefix }
            }
            // the same on a counter in the group's LDS, which every wave of the group shares
            ("ds_add_rtn_u32", [Wave::Total(Op::AddU)]) if lds_counter => {
                if !first_mask(firsts, inst.read(Reg::S(EXEC))) {
                    return Err(TOTAL);
                }
                reserved = true;
                Wave::Base
            }
            // the reservation: the first lane adds its wave's total to a shared counter
            (_, [Wave::Total(op)]) if name.contains("_atomic_") => {
                let want = match op {
                    Op::AddU => "buffer_atomic_add",
                    Op::MinU => "buffer_atomic_umin",
                    Op::MaxU => "buffer_atomic_umax",
                    Op::MinI => "buffer_atomic_smin",
                    Op::MaxI => "buffer_atomic_smax",
                    Op::Or => "buffer_atomic_or",
                    Op::And => "buffer_atomic_and",
                    Op::Xor => "buffer_atomic_xor",
                    _ => "",
                };
                if name != want || !first_mask(firsts, inst.read(Reg::S(EXEC))) {
                    return Err(TOTAL);
                }
                reserved = true;
                Wave::Base
            }
            _ => return Err(why(w)),
        };
        Ok((out, reserved))
    };
    let sections: Vec<_> = (0..p.blocks.len()).map(|b| super::wave::sections(p, b)).collect();
    let order = crate::ir::reverse_postorder(&p.blocks);
    let pass = |kind: &mut HashMap<Value, Wave>, firsts: &mut HashSet<Value>, check: bool| -> Result<(), (usize, Why)> {
        // Values a guarded write made plain in its own lanes only, with the block and the
        // guard: the lanes outside the guard keep a wave-dependent old value.
        let mut own: HashMap<Value, (usize, Bool)> = HashMap::new();
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                let mut k = Wave::Plain;
                for (n, &a) in phi.args.iter().enumerate() {
                    let x = of(kind, Some(a));
                    k = match (k, x) {
                        _ if n == 0 => x,
                        (k, x) if k == x => k,
                        (Wave::Plain, m @ (Wave::Base | Wave::Prefix))
                        | (m @ (Wave::Base | Wave::Prefix), Wave::Plain) => m,
                        _ => Wave::Mixed,
                    };
                }
                put(kind, phi.value, k);
            }
            for (i, inst) in block.insts.iter().enumerate() {
                // inside a whole-wave section: what the simulation found each value to be
                if let Some((_, sec)) = sections[b].iter().find(|(s, sec)| i > **s && i < sec.end) {
                    for &(_, w) in &inst.writes {
                        let k = match sec.shapes.get(&w) {
                            None => Wave::Mixed,
                            Some(&Shape::K(_)) => Wave::Plain,
                            Some(&Shape::Value(v)) => of(kind, Some(v)),
                            Some(&Shape::Masked(src, _, _)) => of(kind, Some(src)),
                            Some(&Shape::Active(op, src, mask, _)) => match of(kind, Some(src)) {
                                Wave::Plain | Wave::Base => Wave::Total(op),
                                // the first lane's own sum of a total is that total
                                Wave::Total(o) if o == op && first_mask(firsts, Some(mask)) => Wave::Total(op),
                                _ => Wave::Mixed,
                            },
                            Some(&Shape::Prefix(Op::AddU, src, mask, _, _)) => match of(kind, Some(src)) {
                                Wave::Plain | Wave::Base => Wave::Prefix,
                                Wave::Total(Op::AddU) if first_mask(firsts, Some(mask)) => Wave::Prefix,
                                _ => Wave::Mixed,
                            },
                            Some(_) => Wave::Mixed,
                        };
                        put(kind, w, k);
                    }
                    continue;
                }
                let name = inst.name();
                if name.starts_with("s_cbranch") {
                    continue; // with the block's exit, below
                }
                // An instruction under the same guard in the same block reads such a value only
                // in the lanes that hold the plain one (a guard is a function of register
                // values, which one run of a block does not change): plain to it.
                let held: Vec<Value> = match st.guards[b][i] {
                    Some(g) => inst
                        .reads
                        .iter()
                        .map(|r| r.1)
                        .filter(|v| {
                            own.get(v) == Some(&(b, g)) && kind.get(v) == Some(&Wave::Mixed)
                        })
                        .collect(),
                    None => Vec::new(),
                };
                for v in &held {
                    kind.remove(v);
                }
                let stepped = step(inst, kind, firsts);
                for &v in &held {
                    kind.insert(v, Wave::Mixed);
                }
                let (k, reserved) = match stepped {
                    Ok(r) => r,
                    Err(why) if check => return Err((inst.machine.offset, why)),
                    Err(_) => (Wave::Mixed, false),
                };
                // the same test as `Lower::inst`'s `effect`
                let effect = matches!(inst.fields, Fields::Exp { .. })
                    || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_")
                    || name.contains("store")
                    || name.contains("atomic")
                    || matches!(inst.fields, Fields::Ds { .. })
                        && !(name.starts_with("ds_read")
                            || name.starts_with("ds_swizzle")
                            || name.contains("permute"));
                if check && effect && !reserved && first_mask(firsts, inst.read(Reg::S(EXEC))) {
                    return Err((inst.machine.offset, EFFECT));
                }
                let guard = st.guards[b][i];
                for &(r, w) in &inst.writes {
                    let mut kw = match r {
                        // "some lane is counted" keeps the count's kind; any other SCC is one bit of data
                        Reg::Scc if !name.starts_with("s_bcnt1") => {
                            if wild(k) { Wave::Mixed } else { Wave::Plain }
                        }
                        _ => k,
                    };
                    // A guarded write leaves the old value in the lanes outside EXEC: mixed,
                    // but plain to what reads it under the same guard (`own`). The compiler
                    // reuses a register that held a prefix for the record the lanes store
                    // (CS_TemporalResolve2_Opaque_FrameStatistics at 0x2098: v4, the count
                    // below from 0x2060, becomes a copy of the record under the guard of the
                    // store at 0x20a4).
                    if let Some(g) = guard
                        && matches!(r, Reg::V(_))
                        && kw == Wave::Plain
                    {
                        let old = inst.read(r);
                        let was = of(kind, old);
                        if matches!(was, Wave::First | Wave::Total(_) | Wave::Prefix)
                            || was == Wave::Mixed && old.is_some_and(|o| own.contains_key(&o))
                        {
                            kw = Wave::Mixed;
                            own.insert(w, (b, g));
                        }
                    }
                    put(kind, w, kw);
                }
            }
            // a branch on "some lane is counted": fine where the structure made it the lane's
            // own bit (the mask is EXEC under a scalar condition)
            if check
                && let Some(last) = block.insts.last()
                && last.name().starts_with("s_cbranch_scc")
                && let Some(scc) = last.read(Reg::Scc)
                && wild(of(kind, Some(scc)))
            {
                let own = matches!(st.exits[b], LaneExit::Branch { when, .. }
                    if !st.bools.support(when).iter().any(|a| matches!(a, Atom::Uniform(v) if *v == scc)));
                if !own {
                    return Err((last.machine.offset, TOTAL));
                }
            }
        }
        Ok(())
    };
    let mut kind: HashMap<Value, Wave> = HashMap::new();
    let mut firsts: HashSet<Value> = HashSet::new();
    // to a fixpoint (values carried around loops), then once more to say what is wrong
    let mut settled = false;
    for _ in 0..16 {
        let before = (kind.clone(), firsts.len());
        pass(&mut kind, &mut firsts, false)?;
        if (&before.0, before.1) == (&kind, firsts.len()) {
            settled = true;
            break;
        }
    }
    if !settled {
        return Err((0, MIXED));
    }
    pass(&mut kind, &mut firsts, true)
}

/// The mode of a group barrier the translation adds (host waves meeting):
/// a wait for the group with a shared-memory fence.
const MEETING_MODE: u32 = 1 | 8;

/// LDS accesses of a console wave run as two host waves, where some sit in blocks that only
/// some lanes run (`all` is [`all_lane_blocks`]): per IR block, whether the host waves meet (a
/// group barrier) at its start and before its exit. `None` if barriers cannot keep the
/// console's order.
///
/// The console runs the wave's lanes in step, so an LDS write is seen by every later read. Two
/// host waves keep that order if they meet between any two accesses of which one writes. A
/// barrier must be run by every thread, so it cannot stand in a lane branch's region; but
/// every way into and out of such a region passes a block all lanes run, and the waves meet
/// there: before the exit of an all-lane block into a region with LDS accesses, and at the
/// start of an all-lane block entered from one. Accesses in all-lane blocks get their own
/// barrier as before. What that cannot order is a write and a read inside one region (blocks
/// joined without an all-lane block between them): refused.
/// shortcut: two writes in one region are taken not to hit the same dword from both halves.
///
/// `lane`: the lanes' numbers in a thread group that is one console wave ([`half_lane`]). A
/// region that only lanes of one half of the console wave enter (lanes 0..31, or 32..63: one
/// host wave) may then read and write: that host wave runs its lanes in step, as the console
/// runs the wave, and the other half is not there. Only for a region of one block that an
/// all-lane block's branch skips to the block the region ends in (`if (lane < 16) { ... }`):
/// the lanes in it run the same instructions in the same order, and the other half goes
/// straight from the meeting before the region to the meeting after it.
fn lds_meetings(
    p: &crate::ir::Program,
    st: &Structured,
    all: &[bool],
    lane: Option<Value>,
) -> Option<Vec<Meetings>> {
    let n = st.exits.len();
    let succ = |b: usize| -> Vec<usize> {
        match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End | LaneExit::Indirect => Vec::new(),
        }
    };
    // regions: blocks not every lane runs, joined by the edges between them
    let mut region: Vec<usize> = (0..n).collect();
    fn find(region: &mut [usize], mut b: usize) -> usize {
        while region[b] != b {
            region[b] = region[region[b]];
            b = region[b];
        }
        b
    }
    for b in 0..n {
        for t in succ(b) {
            if !all[b] && !all[t] {
                let (x, y) = (find(&mut region, b), find(&mut region, t));
                region[x] = y;
            }
        }
    }
    // per region: LDS reads, LDS writes
    let mut reads = vec![false; n];
    let mut writes = vec![false; n];
    for (b, block) in p.blocks.iter().enumerate().take(n) {
        if all[b] {
            continue;
        }
        let r = find(&mut region, b);
        for i in &block.insts {
            let name = i.name();
            if !matches!(i.fields, Fields::Ds { .. }) || name.starts_with("ds_swizzle") || name.contains("permute") {
                continue;
            }
            if name.starts_with("ds_read") {
                // Do not fuse multiple reduction steps into one meeting.
                // Even within a host wave a later read may depend on a
                // neighbor's write. Multi-block mixed regions fail below
                // regardless of the order in which we visit their blocks.
                if writes[r] {
                    return None;
                }
                reads[r] = true;
            } else {
                writes[r] = true;
            }
        }
    }
    let mut halves = None;
    let mut memo: HashMap<(Bool, Atom), bool> = HashMap::new();
    for r in (0..n).filter(|&r| reads[r] && writes[r]) {
        // the region's one block, between a branch of an all-lane block and that branch's
        // other way
        let blocks: Vec<usize> = (0..n).filter(|&b| !all[b] && find(&mut region, b) == r).collect();
        let one_half = match (&blocks[..], lane) {
            (&[b], Some(v)) => {
                let skipped = match (&p.blocks[b].preds[..], st.exits[b]) {
                    (&[d], LaneExit::Jump(j)) => all[d] && all[j] && succ(d).contains(&j),
                    _ => false,
                };
                let only = |atoms: &[Atom], memo: &mut HashMap<(Bool, Atom), bool>| {
                    atoms.iter().any(|&a| holds_only_with(st, st.reach[b], a, memo))
                };
                if !skipped {
                    return None;
                }
                // Scan the comparisons only when a mixed read/write region needs proof.
                let (lower, upper) = halves.get_or_insert_with(|| half_atoms(p, v));
                only(lower, &mut memo) || only(upper, &mut memo)
            }
            _ => false,
        };
        if !one_half {
            return None;
        }
    }
    let mut meet = vec![Meetings::default(); n];
    for b in 0..n {
        for t in succ(b) {
            if all[b] && !all[t] {
                let r = find(&mut region, t);
                meet[b].exit |= reads[r] || writes[r];
                meet[b].exit_writes |= writes[r];
            } else if !all[b] && all[t] {
                let r = find(&mut region, b);
                meet[t].start |= reads[r] || writes[r];
            }
        }
    }
    Some(meet)
}

/// [`lds_meetings`] for one IR block that every lane runs.
#[derive(Clone, Copy, Default)]
struct Meetings {
    /// The host waves meet at its start: it is entered from a region with LDS accesses.
    start: bool,
    /// They meet before its exit: it enters a region with LDS accesses.
    exit: bool,
    /// One of the regions it enters writes LDS.
    exit_writes: bool,
}

/// The LDS meetings of a split program ([`Lower::split_lds`]) that are left out
/// ([`lds_left_out`]).
#[derive(Default)]
struct LdsLeft {
    /// LDS reads in blocks every lane runs, by (IR block, instruction).
    reads: HashSet<(usize, usize)>,
    /// Per IR block: the meetings of [`lds_meetings`] at its start and before its exit.
    start: Vec<bool>,
    exit: Vec<bool>,
}

/// Which part of a guarded LDS read needs a safe value outside EXEC.
/// All arguments are in bytes. A wrapped sum cannot prove a bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LdsMask {
    Base,
    Index,
}

fn lds_read_mask(max_base: u32, offset: u32, limit: u32) -> Option<LdsMask> {
    if max_base.saturating_add(offset) < limit {
        None
    } else if offset < limit {
        Some(LdsMask::Base)
    } else {
        Some(LdsMask::Index)
    }
}

#[test]
fn inactive_lds_reads_check_each_offset_before_sharing_a_masked_base() {
    // The two words of a read2 can fall on opposite sides of the bound.
    assert_eq!(lds_read_mask(60, 0, 64), None);
    assert_eq!(lds_read_mask(60, 4, 64), Some(LdsMask::Base));
    assert_eq!(lds_read_mask(u32::MAX, 4, 64), Some(LdsMask::Base));
    // Here even a zero base cannot bring the offset inside the array.
    assert_eq!(lds_read_mask(0, 64, 64), Some(LdsMask::Index));
}

/// What an instruction is to the order of LDS accesses ([`lds_left_out`]).
#[derive(PartialEq)]
enum LdsUse {
    Read,
    Write,
    /// The program's own `s_barrier`.
    Barrier,
    None,
}

fn lds_use(inst: &Inst) -> LdsUse {
    let name = inst.name();
    match &inst.fields {
        Fields::Ds { .. } if name.starts_with("ds_swizzle") || name.contains("permute") => LdsUse::None,
        // (as `lds_meetings` and `Lower::inst` tell them)
        Fields::Ds { .. } if name.starts_with("ds_read") => LdsUse::Read,
        Fields::Ds { .. } => LdsUse::Write,
        // (a load into LDS, which the lowering refuses: taken to write all the same)
        Fields::Buffer { lds: true, .. } | Fields::Flat { lds: true, .. } => LdsUse::Write,
        Fields::Sopp { .. } if name == "s_barrier" => LdsUse::Barrier,
        _ => LdsUse::None,
    }
}

/// The LDS meetings of a split program left out:
/// a meeting not before a write, where no LDS write lies after the last meeting kept on any way
/// from the program's entry. The two host waves met there, or since the entry neither wrote; no
/// write lies between that meeting and the next one kept either (a write's own meeting, and the
/// one before a region that writes, always stay), so leaving it out joins two stretches between
/// meetings that hold only reads, which need no order between the halves.
///
/// `all`: the blocks every lane runs, where each LDS access gets its meeting (with `meet` `None`,
/// every block, which then holds all the accesses). `meet`: [`lds_meetings`]. The program's
/// `s_barrier` in such a block counts as a meeting kept; the barriers the lowering adds for its
/// own dwords (`group_sync`) do not count.
fn lds_left_out(p: &Program, st: &Structured, all: &[bool], meet: Option<&[Meetings]>) -> LdsLeft {
    let n = p.blocks.len().min(st.exits.len()).min(all.len());
    let none = Meetings::default();
    let meet_at = |b: usize| meet.map_or(none, |m| m.get(b).copied().unwrap_or(none));
    // each access in such a block gets its own meeting ([`Lower::inst`], `lds_barrier`)
    let own = |b: usize| meet.is_none() || all[b];
    // the instructions of a whole-wave section past its first, which `Lower::inst` does not
    // lower (no meeting is made for them)
    let inside: Vec<HashSet<usize>> = (0..n)
        .map(|b| {
            super::wave::sections(p, b).iter().flat_map(|(&start, sec)| start + 1..sec.end).collect()
        })
        .collect();
    let succ = |b: usize| -> Vec<usize> {
        match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End | LaneExit::Indirect => Vec::new(),
        }
    };
    // Through block `b` entered with `dirty` (a write may lie after the last meeting kept): the
    // state at its exit; with `left`, the meetings left out on the way are noted.
    let walk = |b: usize, mut dirty: bool, mut left: Option<&mut LdsLeft>| -> bool {
        let m = meet_at(b);
        if m.start {
            if !dirty && let Some(l) = left.as_deref_mut() {
                l.start[b] = true;
            }
            dirty = false;
        }
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            let lowered = !inside[b].contains(&i);
            match lds_use(inst) {
                LdsUse::Write => dirty = true,
                LdsUse::Read if lowered && own(b) => {
                    if !dirty && let Some(l) = left.as_deref_mut() {
                        l.reads.insert((b, i));
                    }
                    dirty = false;
                }
                LdsUse::Barrier if lowered && all[b] => dirty = false,
                _ => {}
            }
        }
        if m.exit {
            if !dirty && !m.exit_writes && let Some(l) = left.as_deref_mut() {
                l.exit[b] = true;
            }
            dirty = false;
        }
        dirty
    };
    // to the fixpoint: a block's entry is dirty if the exit of a block before it is
    let mut dirty_in = vec![false; n];
    loop {
        let mut changed = false;
        for b in 0..n {
            if !walk(b, dirty_in[b], None) {
                continue;
            }
            for t in succ(b) {
                if t < n && !dirty_in[t] {
                    dirty_in[t] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut left = LdsLeft { reads: HashSet::new(), start: vec![false; n], exit: vec![false; n] };
    for b in 0..n {
        walk(b, dirty_in[b], Some(&mut left));
    }
    left
}

/// The value of the lanes' numbers (0..63) in a console wave64 compute program whose thread
/// group is one console wave in a row (64 x 1 x 1: the thread id's x on entry, `v0`).
fn half_lane(p: &Program, native: &crate::native::NativeProgram) -> Option<Value> {
    let StageIo::Cs(cs) = &native.io else { return None };
    if !native.wave64 || cs.threads != [64, 1, 1] {
        return None;
    }
    p.inputs.iter().find(|i| i.0 == Reg::V(0)).map(|i| i.1)
}

/// The compares of the lane number `lane` (0..63) with a constant that only lanes of the lower
/// half of the console wave pass (0..31), and those only lanes of the upper half pass, as the
/// atoms of their results.
fn half_atoms(p: &Program, lane: Value) -> (Vec<Atom>, Vec<Atom>) {
    let (mut lower, mut upper) = (Vec::new(), Vec::new());
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        let Fields::Valu(v) = &inst.fields else { continue };
        let name = inst.name();
        let Some(rest) = name.strip_prefix("v_cmpx_").or_else(|| name.strip_prefix("v_cmp_")) else { continue };
        let Some(test) = rest.strip_suffix("_u32").or_else(|| rest.strip_suffix("_i32")) else { continue };
        if v.dpp.is_some() || v.sdwa.is_some() || v.neg != 0 || v.abs != 0 || v.opsel != 0 {
            continue;
        }
        let k = |o: &Operand| match *o {
            Operand::Const(c) => crate::resource::inline(c).filter(|&k| k < 64),
            Operand::Literal(x) if x < 64 => Some(x),
            _ => None,
        };
        let is_lane = |o: &Operand| matches!(*o, Operand::Vector { reg, .. } if inst.read(Reg::V(reg)) == Some(lane));
        // (the lane's number on the left of the test)
        let (test, k) = match &v.src[..] {
            [a, b] if is_lane(b) => match (k(a), test) {
                (Some(k), "gt") => ("lt", k),
                (Some(k), "lt") => ("gt", k),
                (Some(k), "ge") => ("le", k),
                (Some(k), "le") => ("ge", k),
                (Some(k), "eq") => ("eq", k),
                _ => continue,
            },
            [a, b] if is_lane(a) => match k(b) {
                Some(k) => (test, k),
                None => continue,
            },
            _ => continue,
        };
        let low = match test {
            "lt" if k <= 32 => true,
            "le" if k <= 31 => true,
            "eq" => k <= 31,
            "gt" if k >= 31 => false,
            "ge" if k >= 32 => false,
            _ => continue,
        };
        let atoms = inst.writes.iter().filter(|w| matches!(w.0, Reg::S(_))).map(|w| Atom::Lane(w.1));
        if low { lower.extend(atoms) } else { upper.extend(atoms) }
    }
    (lower, upper)
}

#[test]
fn half_wave_lds_requires_a_compare_that_excludes_the_other_half() {
    // v_cmpx_gt_u32 K, v0 followed by s_endpgm.
    let check = |k: u32| {
        let code = [0x7da80080 + k, 0xbf810000].into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        let p = crate::ir::build(&code, true, 64).unwrap();
        let lane = p.inputs.iter().find(|i| i.0 == Reg::V(0)).unwrap().1;
        let (lower, upper) = half_atoms(&p, lane);
        assert!(upper.is_empty());
        !lower.is_empty()
    };
    assert!(check(16));
    assert!(check(32));
    assert!(!check(33));
}

/// Whether `b` holds only in lanes where `a` does.
fn holds_only_with(st: &Structured, b: Bool, a: Atom, memo: &mut HashMap<(Bool, Atom), bool>) -> bool {
    if b == Bool::FALSE {
        return true;
    }
    if let Some(&r) = memo.get(&(b, a)) {
        return r;
    }
    let r = match st.bools.node(b) {
        None => false,
        Some((x, lo, _)) if x == a => lo == Bool::FALSE,
        Some((_, lo, hi)) => holds_only_with(st, lo, a, memo) && holds_only_with(st, hi, a, memo),
    };
    memo.insert((b, a), r);
    r
}

/// Masks held as numbers or constant lane sets in guards or lane branches: the lane tests its
/// own bit by its console lane.
fn lane_constant_masks(st: &Structured) -> bool {
    let whens = st.exits.iter().filter_map(|e| match *e {
        LaneExit::Branch { when, .. } => Some(when),
        _ => None,
    });
    let mut work: Vec<Bool> = st.guards.iter().flatten().flatten().copied().chain(whens).collect();
    // Through lane-mask joins too: an edge that brings a number or a constant lane set needs
    // the lane's own bit of it.
    // shortcut: masks only selects read (`v_cndmask_b32`, carries in) are not followed; such
    // a program still stops with "a constant lane mask" or "an opaque lane mask".
    let (mut seen, mut joins) = (HashSet::new(), HashSet::new());
    while let Some(g) = work.pop() {
        if !seen.insert(g) {
            continue;
        }
        for a in st.bools.support(g) {
            match a {
                Atom::Opaque(..) | Atom::Constant(_) => return true,
                Atom::Phi(id) if joins.insert(id) => {
                    if let Some(edges) = st.phi_masks.get(&id) {
                        work.extend(edges.iter().copied());
                    }
                }
                _ => {}
            }
        }
    }
    false
}

// Wine/vkd3d-proton preserves fused FMad and RNE half conversion in
// the star and feedback tests. Native Windows AMD can split FMad and
// truncate to half toward zero for the same DXIL.
pub(super) fn under_wine() -> bool {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        static WINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *WINE.get_or_init(|| {
            // SAFETY: ntdll stays loaded for the lifetime of the process.
            // Both names are terminated and the export is never called.
            unsafe {
                let dll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
                !dll.is_null() && GetProcAddress(dll, c"wine_get_version".as_ptr().cast()).is_some()
            }
        })
    }
    #[cfg(not(windows))]
    false
}

/// The widest wave the host GPU runs (0: not known – no host-specific forms); see
/// [`set_host_max_wave`].
static HOST_MAX_WAVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`host_uses_wave32`] as if the host's widest wave were 32
    /// lanes (`Some(true)`) or 64 (`Some(false)`), whatever [`set_host_max_wave`] said.
    pub(super) static TEST_HOST_WAVE32: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The host GPU's `WaveLaneCountMax`: 32 lets console wave64 compute programs whose cross-lane
/// code stays inside 32-lane halves run in waves of 32 instead of being refused.
pub fn set_host_max_wave(lanes: u32) {
    HOST_MAX_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// See [`take_needs`].
    static NEEDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    /// See [`with_console_branches`].
    static CONSOLE_BRANCHES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_local_waves`].
    static LOCAL_WAVES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_unordered_turns`]; with `.1`, [`take_turns_apart`].
    static UNORDERED_TURNS: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
    /// See [`with_local_waves_any`].
    static LOCAL_ANY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_made`].
    static MADE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with console wave64 programs on 32-lane hosts lowered with their first-lane
/// reads of values made of scalars alone given as what the scalars make ([`super::made`]):
/// no wave operation and no exchange between the two host waves for those. Exact; asked for
/// per program (`super::by_hash`), so that every other program's translation stays as it is.
pub(super) fn with_made<R>(f: impl FnOnce() -> R) -> R {
    crate::scoped(&MADE, true, f)
}

/// Whether [`with_made`] holds on this thread.
pub(super) fn made_on() -> bool {
    MADE.get()
}

/// Runs `f` with the lowering of a program taken as the console runs it
/// ([`super::by_hash::Rule::ConsoleBranches`]): a console wave as two host waves that exchange,
/// with the rules that keep the exchanges (two group barriers each) to the values that do
/// depend on the other half. Those rules are only on here, so every other program is lowered
/// as before.
pub(super) fn with_console_branches<R>(f: impl FnOnce() -> R) -> R {
    crate::scoped(&CONSOLE_BRANCHES, true, f)
}

/// As [`with_local_waves`], with every other use of a lane mask as a number
/// and every lane read and write taken per host wave too: the program runs
/// as it would on a console of 32-lane waves, lanes numbered 0..31 or
/// 32..63 by half. Right for code that only relies on what HLSL's wave
/// operations promise; a program that takes one wave to be its whole
/// thread group gets per-half results. The last resort for programs that
/// do not translate otherwise.
pub(super) fn with_local_waves_any<R>(f: impl FnOnce() -> R) -> R {
    crate::scoped(&LOCAL_ANY, true, || with_local_waves(f))
}

/// Runs `f` with console wave64 programs on 32-lane hosts lowered with each
/// host wave as a wave of its own ("local"): no exchange between the two
/// halves of a console wave, so no barriers and no need for every lane to
/// reach the code. What HLSL's wave operations promise holds for any
/// division of the threads into waves, and the idiom the title's compute
/// programs use them for does not care which wave a thread is in: count or
/// sum over the wave, the first lane reserves that many slots with an atomic
/// add, every lane takes the base (`WaveReadLaneFirst`) plus its prefix.
/// Each lane still gets a slot of its own; only the order differs.
/// Only that idiom's operations are lowered this way: a lane mask read as
/// a number by anything but a bit count, a first-set-bit or `v_mbcnt`, and
/// lane reads and writes outside whole-wave sections, stop the translation.
/// shortcut: where a count or sum goes is not checked. A program that uses
/// a wave-wide result as data for the whole console wave (a tile's maximum,
/// say, with one wave per thread group) gets its half's result. It is used
/// only for programs that do not translate otherwise.
pub(super) fn with_local_waves<R>(f: impl FnOnce() -> R) -> R {
    crate::scoped(&LOCAL_WAVES, true, f)
}

/// Runs `f` with the halves of a split console wave taking its returning LDS atomics
/// unordered, as before they took them in turn ([`Lower::ds`]): for a program whose atomic
/// lies where no form brings both halves each time (in a loop each lane leaves on its own,
/// in a group of several console waves, which [`super::widen`] refuses), which would
/// otherwise stay at 64 lanes, a pipeline a host of 32-lane waves refuses.
/// known remaining case: there the low half's base may come after the high half's
/// (CS_SortRayTiles, a1bf269d5b19f025).
pub(super) fn with_unordered_turns<R>(f: impl FnOnce() -> R) -> R {
    crate::scoped(&UNORDERED_TURNS, (true, false), f)
}

/// Whether a lowering on this thread since the last call kept a split console wave at 64
/// lanes for a returning LDS atomic not every lane runs once (see [`with_unordered_turns`]).
pub(super) fn take_turns_apart() -> bool {
    let (unordered, apart) = UNORDERED_TURNS.get();
    UNORDERED_TURNS.set((unordered, false));
    apart
}

/// The refusal of a descriptor load that no instruction uses.
pub(super) const ONLY_DATA: &str = "a descriptor read only as data";

thread_local! {
    /// See [`with_measured_descriptors`].
    static MEASURED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with eight-dword descriptor loads no instruction uses taken for 2D images
/// whose size the program reads (Trexies/VIwork c62ce6f6, 5b18c7ed: the title's
/// PS_PuddleDetect programs). Only for programs refused otherwise: a refused load is
/// harmless where nothing needs its dwords, and those programs must keep translating as
/// they did.
pub(super) fn with_measured_descriptors<R>(f: impl FnOnce() -> R) -> R {
    crate::scoped(&MEASURED, true, f)
}

thread_local! {
    /// See [`with_lane_pairs`].
    static LANE_PAIRS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_quad_mask`].
    static QUAD_MASK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with pixel programs lowered as their quad mask variant
/// ([`super::translate_quad_masked`]): the program begins by killing the pixel
/// whose bit of the [`super::shader::USER_QUAD_MASK`] dword is clear, reads
/// `SV_Position` for it (declared if the program does not), and is not
/// depth-tested before it runs (a killed pixel must not write depth or
/// stencil). Every other translation is as before.
pub(super) fn with_quad_mask<R>(f: impl FnOnce() -> R) -> R {
    crate::scoped(&QUAD_MASK, true, f)
}

thread_local! {
    /// See [`with_link`].
    static LINK: std::cell::Cell<Option<u128>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with programs lowered for a mesh pipeline whose stages exchange only what its
/// pixel program reads ([`super::feeding`], [`Lower::link`]): `link`'s nibble r holds the
/// components read of register r.
pub(super) fn with_link<R>(link: Option<u128>, f: impl FnOnce() -> R) -> R {
    crate::scoped(&LINK, link, f)
}

/// Runs `f` with console wave64 compute programs lowered as for a host of 64-lane waves and
/// then rewritten so that every host thread carries console lanes `n` and `n + 32`
/// ([`super::shader::Shader::pair_lanes`]): a host wave of 32 then is a whole console wave.
/// For the program as the console runs it (every branch on a lane mask taken by the wave,
/// [`crate::structure::structure_wide`]); other programs are refused by the rewrite.
pub(super) fn with_lane_pairs<R>(f: impl FnOnce() -> R) -> R {
    crate::scoped(&LANE_PAIRS, true, f)
}

/// A panic inside any of the mode wrappers above (caught, as a compile worker does, which then
/// goes on translating on the same thread) leaves the mode as it found it.
#[cfg(test)]
#[test]
fn a_panic_inside_a_mode_wrapper_restores_the_mode_before() {
    let modes = || {
        [
            ("made", MADE.get()),
            ("console branches", CONSOLE_BRANCHES.get()),
            ("local any", LOCAL_ANY.get()),
            ("local waves", LOCAL_WAVES.get()),
            ("measured", MEASURED.get()),
            ("quad mask", QUAD_MASK.get()),
            ("lane pairs", LANE_PAIRS.get()),
            ("split joins", SPLIT_JOINS.get()),
            ("link", LINK.get().is_some()),
        ]
    };
    let wrappers: [(&str, fn()); 9] = [
        ("with_link", || with_link(Some(0), || panic!("a lowering that panics"))),
        ("with_made", || with_made(|| panic!("a lowering that panics"))),
        ("with_console_branches", || with_console_branches(|| panic!("a lowering that panics"))),
        ("with_local_waves_any", || with_local_waves_any(|| panic!("a lowering that panics"))),
        ("with_local_waves", || with_local_waves(|| panic!("a lowering that panics"))),
        ("with_measured_descriptors", || with_measured_descriptors(|| panic!("a lowering that panics"))),
        ("with_quad_mask", || with_quad_mask(|| panic!("a lowering that panics"))),
        ("with_lane_pairs", || with_lane_pairs(|| panic!("a lowering that panics"))),
        ("with_split_joins", || with_split_joins(|| panic!("a lowering that panics"))),
    ];
    let before = modes();
    for (name, wrapper) in wrappers {
        assert!(std::panic::catch_unwind(wrapper).is_err(), "{name}");
        assert_eq!(modes(), before, "{name}");
    }
}

/// Whether an instruction of this name samples with implicit derivatives, which the console
/// takes from the lanes of a quad (in a compute program: [`Lower::quad_lanes`]).
fn implicit_derivatives(name: &str) -> bool {
    matches!(name, "image_sample" | "image_sample_o" | "image_sample_cl" | "image_sample_b" | "image_sample_b_cl")
}

/// Whether a `ds_swizzle_b32` of this offset reads within each quad: its 2-bit selectors, or
/// and/or/xor masks that keep a lane's quad bits (2..4) and change only the two below.
fn quad_swizzle(offset: u32) -> bool {
    offset & 0x8000 != 0 || offset & 0x1C == 0x1C && offset & 0x380 == 0 && offset >> 10 & 0x1F < 4
}

/// The instructions of `p` (a program of `stage`) that read other lanes as the console's
/// lanes, by kind: a pixel program's reads within its quads (`ds_swizzle` and DPP quad
/// permutations: [`Lower::quad_read`]); a compute program's samples with implicit derivatives
/// ([`Lower::quad_lanes`]); its `ds_bpermute_b32` in a wave of 64 (each half on its own).
pub(super) fn lane_reads(p: &Program, stage: HwStage, wave64: bool) -> [usize; 3] {
    let mut n = [0; 3];
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        let name = inst.name();
        match (stage, &inst.fields) {
            (HwStage::Ps, Fields::Ds { offset0, offset1, .. }) if name == "ds_swizzle_b32" => {
                n[0] += usize::from(quad_swizzle(u32::from(*offset0) | u32::from(*offset1) << 8));
            }
            (HwStage::Ps, Fields::Valu(v)) => {
                n[0] += usize::from(matches!(v.dpp, Some(Dpp::Row { ctrl: 0..=0xFF, .. })));
            }
            (HwStage::Cs, _) if implicit_derivatives(name) => n[1] += 1,
            (HwStage::Cs, _) if wave64 && name == "ds_bpermute_b32" => n[2] += 1,
            _ => {}
        }
    }
    n
}

// Leave space for the wave counter within the 32 KiB group limit.
const MAX_BATCH_SLOTS: u32 = 32;

/// Reserve scratch only for long runs of broadcasts from one fixed lane.
/// Eight reads can save fourteen group barriers. Short or alternating
/// reads keep the shared exchange pair. Lower::lane_reads checks the
/// actual SSA operands before combining reads.
fn lane_batch_slots(p: &Program) -> Option<u32> {
    let mut most = 0;
    let mut batch = false;
    for block in &p.blocks {
        let mut previous = None;
        let mut run = 0;
        let mut reads = 0;
        for inst in &block.insts {
            if inst.name() != "v_readlane_b32" {
                continue;
            }
            reads += 1;
            let lane = match &inst.fields {
                Fields::Valu(v) => v.src.get(1).filter(|op| matches!(op, Operand::Const(128..=191))),
                _ => None,
            };
            run = if lane == previous { run + 1 } else { 1 };
            previous = lane;
            batch |= lane.is_some() && run >= 8;
        }
        most = most.max(reads);
    }
    // A larger batch can reuse these slots after the second barrier.
    batch.then_some(most.min(MAX_BATCH_SLOTS))
}

/// Whether lowering uses the forms for an adapter limited to 32 lanes.
pub fn host_uses_wave32() -> bool {
    // (lane pairs: lowered for waves of 64, which the pairing then makes of the host's)
    if LANE_PAIRS.get() {
        return false;
    }
    if super::by_hash::current_lowering().water_wave32 {
        return true;
    }
    #[cfg(test)]
    if let Some(wave32) = TEST_HOST_WAVE32.get() {
        return wave32;
    }
    HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed) == 32
}

pub(super) fn reads_mask_as_data(st: &Structured, i: &Inst) -> bool {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let ops: Vec<&Operand> = match &i.fields {
        // A mask operation (its result a mask) is no data use.
        Fields::Sop { .. }
            if i.writes
                .iter()
                .any(|&(r, w)| matches!(r, Reg::S(_)) && is_mask(w)) =>
        {
            return false;
        }
        Fields::Sop { src, .. } => src.iter().collect(),
        Fields::Valu(v)
            if !matches!(i.name(), "v_cndmask_b32") && !i.name().contains("_co_ci_") =>
        {
            v.src.iter().collect()
        }
        _ => return false,
    };
    ops.into_iter().any(|op| match *op {
        Operand::Scalar { code, .. } if code != NULL => i.read(Reg::S(code)).is_some_and(is_mask),
        _ => false,
    })
}

/// The parameters packing 16-bit rows two per dword and where each lays
/// its elements out: (first row, [(dword, register, column, columns)]).
///
/// The console gives every 16-bit element whole dwords. A parameter leads
/// with the first element of its first row, then the first element of its
/// second row. An element that shares a register behind another one (the
/// signature packs a short element into the free columns of an earlier
/// register) is NOT in that row's halves: it follows in the first
/// parameter, in row order, that has whole dwords left.
/// The title's packed pedestrian shaders show both cases: TEXCOORD7 (register 1,
/// columns 2-3, behind the two columns of TEXCOORD0) is exported in dword 3
/// of parameter 0, after TEXCOORD1's two dwords; TEXCOORD6 (register 4,
/// column 3, behind the three columns of TEXCOORD4) in dword 3 of
/// parameter 3, after TEXCOORD5 and TEXCOORD7, while the high half of
/// TEXCOORD4's second dword stays zero.
type PackedLayout = Vec<(u8, Vec<(u8, u8, u8, u8)>)>;

fn packed_layout(elements: &[SigElement], packs: &[(u8, Option<u8>)]) -> PackedLayout {
    let of_row = |r: u8| {
        let mut of: Vec<&SigElement> = elements
            .iter()
            .filter(|e| e.row == Some(u32::from(r)))
            .collect();
        of.sort_by_key(|e| e.col);
        of
    };
    let mut packs = packs.to_vec();
    packs.sort_unstable();
    packs.dedup_by_key(|p| p.0);
    // Per parameter: its first row, the dwords used, the elements.
    let mut layout: Vec<(u8, u8, Vec<(u8, u8, u8, u8)>)> = Vec::new();
    let mut behind = Vec::new();
    for &(a, b) in &packs {
        let mut placed = Vec::new();
        let mut at = 0u8;
        if !of_row(a).is_empty() {
            for r in [Some(a), b].into_iter().flatten() {
                let of = of_row(r);
                let Some((lead, more)) = of.split_first() else {
                    continue;
                };
                placed.push((at, r, lead.col, lead.cols));
                at += lead.cols.div_ceil(2);
                behind.extend(more.iter().map(|e| (r, e.col, e.cols)));
            }
        }
        layout.push((a, at, placed));
    }
    behind.sort_unstable();
    for (r, col, cols) in behind {
        let need = cols.div_ceil(2);
        if let Some(p) = layout.iter_mut().find(|p| p.1 + need <= 4) {
            p.2.push((p.1, r, col, cols));
            p.1 += need;
        }
    }
    layout.into_iter().map(|(a, _, of)| (a, of)).collect()
}

/// Where half `h` (dword h / 2, the high half when odd) of the parameter
/// whose first 16-bit row is `a` comes from: a register and column of
/// `elements`, none for padding ([`packed_layout`]; `packs` lists every
/// parameter packing two 16-bit rows per dword).
pub fn packed_half(
    elements: &[SigElement],
    packs: &[(u8, Option<u8>)],
    a: u8,
    h: u8,
) -> Option<(u8, u8)> {
    let layout = packed_layout(elements, packs);
    let (_, of) = layout.iter().find(|p| p.0 == a)?;
    of.iter().find_map(|&(dword, row, col, cols)| {
        let k = h.checked_sub(2 * dword)?;
        (k < cols).then_some((row, col + k))
    })
}

/// Where half `h` (dword h / 2, the high half when odd) of the parameter of
/// a pixel program's 16-bit input at register `row` comes from, as the
/// translation reads it: a register and column of `inputs` (its input
/// signature), one value in the low half of each dword or two per dword
/// ([`packed_half`]); none for padding or an input of 32-bit values.
pub fn input_half(io: &StageIo, inputs: &[SigElement], row: u8, h: u8) -> Option<(u8, u8)> {
    let StageIo::Ps { inputs: entries, .. } = io else {
        return None;
    };
    let entry = entries.iter().find(|i| i.row == row && i.fp16)?;
    if entry.pack2 {
        packed_half(inputs, &input_packs(io, inputs), row, h)
    } else {
        h.is_multiple_of(2).then_some((row, h / 2))
    }
}

/// The pixel inputs packing two 16-bit rows per dword, as (first row,
/// second row) ([`packed_layout`]).
fn input_packs(io: &StageIo, inputs: &[SigElement]) -> Vec<(u8, Option<u8>)> {
    let StageIo::Ps {
        inputs: entries, ..
    } = io
    else {
        return Vec::new();
    };
    let partners = half_input_partners(io, inputs);
    entries
        .iter()
        .filter(|i| i.fp16 && i.pack2)
        .map(|i| {
            let b = if i.row2 != i.row {
                Some(i.row2)
            } else {
                partners.get(&i.row).copied()
            };
            (i.row, b)
        })
        .collect()
}

/// Vertex or mesh outputs of 16-bit values (see [`Lower::half_outputs`]):
/// a packed row's partner is the second row its entry names (a mesh
/// program's `row2`), else the next 16-bit row of the signature that no
/// output entry names, taken in row order.
pub fn half_outputs(io: &StageIo, outputs: &[SigElement]) -> HashMap<u8, (bool, Option<u8>)> {
    let entries = match io {
        StageIo::Vs { outputs, .. } => outputs,
        StageIo::Ms(ms) => &ms.outputs,
        _ => return HashMap::new(),
    };
    let per_vertex = || entries.iter().filter(|o| o.param & 0x80 == 0);
    let named = |o: &&crate::native::VsOutput| o.fp16 && o.pack2 && o.row2 != o.row;
    let mut free: Vec<u8> = outputs
        .iter()
        .filter(|e| e.half && e.kind == 0)
        .filter_map(|e| u8::try_from(e.row?).ok())
        .filter(|&r| !per_vertex().any(|o| o.row == r || named(&o) && o.row2 == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut halves: Vec<_> = per_vertex().filter(|o| o.fp16).collect();
    halves.sort_by_key(|o| o.row);
    halves
        .into_iter()
        .map(|o| {
            if named(&o) {
                return (o.row, (true, Some(o.row2)));
            }
            let b = o
                .pack2
                .then(|| free.iter().position(|&r| r > o.row))
                .flatten();
            (o.row, (o.pack2, b.map(|i| free.remove(i))))
        })
        .collect()
}

/// Pixel inputs packing two 16-bit rows per dword whose second row the
/// metadata leaves out (`row2` = `row`): as for outputs
/// ([`half_outputs`]), the next 16-bit row of the signature that no input
/// entry names, taken in row order (rows the metadata does give are taken
/// first).
fn half_input_partners(io: &StageIo, inputs: &[SigElement]) -> HashMap<u8, u8> {
    let StageIo::Ps {
        inputs: entries, ..
    } = io
    else {
        return HashMap::new();
    };
    let packed = || entries.iter().filter(|i| i.fp16 && i.pack2);
    let mut free: Vec<u8> = inputs
        .iter()
        .filter(|e| e.half && e.kind == 0)
        .filter_map(|e| u8::try_from(e.row?).ok())
        .filter(|&r| !entries.iter().any(|i| i.row == r))
        .filter(|&r| !packed().any(|i| i.row2 != i.row && i.row2 == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut missing: Vec<_> = packed().filter(|i| i.row2 == i.row).collect();
    missing.sort_by_key(|i| i.row);
    let mut partners = HashMap::new();
    for i in missing {
        if let Some(k) = free.iter().position(|&r| r > i.row) {
            partners.insert(i.row, free.remove(k));
        }
    }
    partners
}

fn unsupported(offset: usize, what: Why) -> Stop {
    Stop::Fail(ShaderError::Unsupported { offset, what })
}

/// Whether the console runs a pixel program's depth and stencil tests
/// before the program (`DB_SHADER_CONTROL` bit 12, DEPTH_BEFORE_SHADER:
/// what HLSL's `[earlydepthstencil]` sets), and the host can be told the
/// same (ShaderFlags ForceEarlyDepthStencil): not for a program that
/// exports depth, a stencil value or a coverage mask (bits 0 to 2 and 8,
/// or such an output), which the host cannot test before it has run.
/// Without it the host tests after the program, and what the program
/// stores through unordered views is stored for pixels the test rejects.
pub fn early_depth(io: &StageIo, outputs: &[SigElement]) -> bool {
    const DEPTH_BEFORE_SHADER: u32 = 1 << 12;
    // Z_EXPORT_ENABLE, STENCIL_TEST_VAL_EXPORT_ENABLE,
    // STENCIL_OP_VAL_EXPORT_ENABLE, MASK_EXPORT_ENABLE.
    const EXPORTS: u32 = 0b111 | 1 << 8;
    let StageIo::Ps { db_shader_control, .. } = io else {
        return false;
    };
    // Coverage, depth, depth less-equal, depth greater-equal, stencil ref.
    db_shader_control & DEPTH_BEFORE_SHADER != 0
        && db_shader_control & EXPORTS == 0
        && !outputs.iter().any(|o| matches!(o.kind, 14 | 17 | 18 | 19 | 20))
}

impl<'a> Lower<'a> {
    fn new(
        x: &'a Parts<'a>,
        fixed: &'a Fixed<'a>,
        bad: &'a HashMap<Value, Why>,
        ask: &'a HashSet<usize>,
        together: &'a HashSet<usize>,
        wavewise: &'a HashSet<usize>,
    ) -> Self {
        let p = x.p;
        let mut s = Shader::new(x.native.stage == HwStage::Ps);
        // Only the reduced group used by the cascade trial gets a loop.
        // The normal lane-pair fallback still sees the original 8×16 group.
        let cascade = super::by_hash::current_lowering().serial_cascade.filter(|_| {
            matches!(x.native.io, StageIo::Cs(cs) if cs.threads == [8, 8, 1])
        }).map(|tile| {
            let preheader = s.entry;
            s.entry = s.m.new_block();
            s.m.terminate(preheader, Term::Br(s.entry));
            (s.m.phi(s.entry, s.t.i32), tile.exchanges)
        });
        s.inputs = x.inputs.clone();
        s.outputs = x.outputs.clone();
        let quad_mask = s.pixel && QUAD_MASK.get();
        if quad_mask && !s.inputs.iter().any(|e| e.kind == 3) {
            // (in a row of its own after the program's)
            let row = s.inputs.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0);
            s.inputs.push(SigElement {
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
        if !quad_mask && early_depth(&x.native.io, &x.outputs) {
            s.flags |= flags::EARLY_DEPTH;
        }
        s.ordered_views = super::by_hash::current_lowering().ordered_views;
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        let mut console_lanes = false;
        // LDS accesses get a group barrier each (a console wave split in two host waves)
        let mut split_lds = false;
        // with `split_lds`, LDS accesses in lane branches: the blocks every lane runs, and
        // where the host waves meet around those branches (`lds_meetings`)
        let mut lds_meet: Option<(Vec<bool>, Vec<Meetings>)> = None;
        // with `split_lds`, the meetings left out (`lds_left_out`)
        let mut lds_left = LdsLeft::default();
        // a console wave64 program in two host waves of 32 (`exchange`)
        let mut exchange: Option<(u32, bool, Vec<bool>)> = None;
        // a console wave64 program in host waves of 32: the LDS dword of `wave_base`'s counter
        let mut halves: Option<u32> = None;
        // by hash: the blocks every lane runs are those the whole console wave reaches together
        let mut alike: Option<super::alike::Alike> = None;
        let mut batch_slots: Option<(u32, u32)> = None;
        let mut gone_slot: Option<u32> = None;
        if let StageIo::Cs(cs) = x.native.io {
            s.threads = Some(cs.threads);
            s.lds_dwords = super::by_hash::lds_bytes(&x.native.code, &cs) / 4;
            // by hash: the LDS the program's own arrays take, short of what the console allocates
            let own_barriers = super::by_hash::current_lowering().own_barriers;
            if let Some(own) = own_barriers {
                s.lds_dwords = s.lds_dwords.min(own);
            }
            // each host wave on its own, with no barrier but the console's ([`super::by_hash::OWN_BARRIERS`])
            let own_barriers = own_barriers.is_some() && LOCAL_WAVES.get();
            // Code reading other lanes needs the console's wave size and
            // lane order; so do lane masks read as numbers, and LDS shared
            // within one wave, where the console compiler leaves out barriers.
            console_lanes = insts().any(|i| {
                let n = i.name();
                implicit_derivatives(n)
                    || n.starts_with("ds_swizzle")
                    || n.contains("permute")
                    || n.starts_with("v_mbcnt")
                    || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                    || matches!(&i.fields, Fields::Valu(v) if v.dpp.is_some())
                    || reads_mask_as_data(x.st, i)
            }) || lane_constant_masks(x.st)
                // (a branch the wave takes together asks the wave)
                || !x.st.wide.is_empty();
            let mut wave = if x.native.wave64 { 64 } else { 32 };
            let group = cs.threads.iter().product::<u32>();
            let one_wave = group <= wave;
            // A host whose waves are at most 32 lanes (NVIDIA) refuses `WaveSize(64)`. A console
            // wave64 program whose cross-lane code stays inside 32-lane halves – DPP rows,
            // `ds_swizzle`, `v_permlane16` / `v_permlanex16`, which the ISA confines there – runs
            // exactly in waves of 32: the thread relabelling makes each host wave one half of a
            // console wave (lanes 32k..32k+31); so does `ds_bpermute`, which permutes within
            // each half of a wave of 64. Not when it crosses halves (`v_mbcnt`,
            // `v_readlane`, `v_writelane`, `ds_permute`, masks as numbers or lane-constant
            // masks), nor when LDS may be shared within the console wave without barriers (a
            // group over 32 threads with LDS): those still need 64-lane waves.
            if wave == 64 && host_uses_wave32() && (console_lanes || one_wave && s.lds_dwords > 0) {
                let crosses = insts().any(|i| {
                    let n = i.name();
                    n.starts_with("v_mbcnt")
                        || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                        || n.starts_with("ds_permute")
                        || reads_mask_as_data(x.st, i)
                }) || lane_constant_masks(x.st)
                    || !x.st.wide.is_empty();
                if !crosses && (s.lds_dwords == 0 || group <= 32) {
                    wave = 32;
                } else {
                    // (Groups of several console waves too: each console wave is two host
                    // waves, which exchange through their own pair of dwords.)
                    // LDS the console shares within its one wave without barriers: split into
                    // two waves of 32, a group barrier before every LDS access keeps their order
                    // – where every thread of the group gets there (no lane branch around it,
                    // no guard), else a barrier would hang the group
                    let lds = |i: &Inst| {
                        matches!(i.fields, Fields::Ds { .. })
                            && !(i.name().starts_with("ds_swizzle") || i.name().contains("permute"))
                    };
                    if super::by_hash::current_lowering().alike {
                        alike = super::alike::find(p, x.st, &x.res.waterfall.reads);
                    }
                    let every = match &alike {
                        Some(a) => Some(a.all.clone()),
                        None => fixed.whole_blocks(x.st).map(<[bool]>::to_vec),
                    };
                    if let Some(all) = every {
                        let within = |blocks: &[bool]| {
                            p.blocks.iter().enumerate().all(|(b, blk)| {
                                blk.insts.iter().all(|inst| {
                                    !lds(inst) || blocks.get(b).copied().unwrap_or(false)
                                })
                            })
                        };
                        let split = s.lds_dwords > 0 && group > 32;
                        let mut lds_ok = !split || within(&all);
                        // A barrier is passed by every thread of the group, each time: not so
                        // in the test of a loop each lane leaves on its own, which the lanes
                        // pass a different number of times ([`own_loop_tests`]) – a thread
                        // that left early would wait at the barrier behind the loop while the
                        // others wait at this one, and from there on the group's barriers are
                        // no longer the same ones for all (CS_SortRayTiles, a1bf269d5b19f025:
                        // its four loops over a thread's share of the tile list, `ds_add_u32`
                        // and `ds_add_rtn_u32` in them; on an RTX 5090 tiles drop out of the
                        // list whenever the host waves of the group go around a different
                        // number of times). For the accesses' barriers such a block counts
                        // with those only some lanes run: the waves meet before the loop and
                        // behind it ([`lds_meetings`]), as the console has no barrier in the
                        // loop either. Where that cannot keep the order (a read and a write
                        // in the loop) the accesses keep their barriers as before.
                        let tests = own_loop_tests(x.st).unwrap_or_default();
                        let once: Vec<bool> = all
                            .iter()
                            .enumerate()
                            .map(|(b, &a)| a && !tests.get(b).copied().unwrap_or(false))
                            .collect();
                        // An atomic that returns is taken in turn by the halves, which must both
                        // be there each time ([`Lower::ds`]): where not every lane runs it once,
                        // the branches around it are taken wave-wide, or, where no form can, the
                        // halves take it unordered as before ([`with_unordered_turns`]).
                        let apart: Vec<usize> = (0..p.blocks.len())
                            .filter(|&b| !once.get(b).copied().unwrap_or(false))
                            .filter(|&b| p.blocks[b].insts.iter().any(|i| lds(i) && i.name().contains("_rtn")))
                            .collect();
                        if split && !own_barriers && !apart.is_empty() && !UNORDERED_TURNS.get().0 {
                            UNORDERED_TURNS.set((false, true));
                            lds_ok = false;
                            apart.into_iter().for_each(need);
                        } else if split && !own_barriers && !within(&once) {
                            let lane = half_lane(p, x.native);
                            if let Some(meet) = lds_meetings(p, x.st, &once, lane) {
                                lds_meet = Some((once, meet));
                                lds_ok = true;
                            } else if !lds_ok
                                && let Some(meet) = lds_meetings(p, x.st, &all, lane)
                            {
                                lds_meet = Some((all.clone(), meet));
                                lds_ok = true;
                            }
                        }
                        if !lds_ok && !own_barriers {
                            // (the blocks whose LDS accesses not every lane runs: with the
                            // branches around them taken wave-wide they get their barriers)
                            for (b, blk) in p.blocks.iter().enumerate() {
                                if !all.get(b).copied().unwrap_or(false) && blk.insts.iter().any(lds) {
                                    need(b);
                                }
                            }
                        }
                        if lds_ok || own_barriers {
                            wave = 32;
                            split_lds = s.lds_dwords > 0 && group > 32 && !own_barriers;
                            if split_lds {
                                // (over the blocks the accesses' meetings were placed by: with
                                // `lds_meet`, its own, which leave out the tests of loops each
                                // lane leaves on its own)
                                let (blocks, meet) = match &lds_meet {
                                    Some((blocks, meet)) => (&blocks[..], Some(&meet[..])),
                                    None => (&all[..], None),
                                };
                                lds_left = lds_left_out(p, x.st, blocks, meet);
                            }
                            if crosses {
                                // lanes 32..63 are the other host wave: masks, lane reads and lane
                                // numbers go through two exchange dwords past the program's LDS
                                // (none for host waves on their own, which exchange nothing)
                                exchange = Some((s.lds_dwords, group <= 32, all));
                                if !own_barriers {
                                    s.lds_dwords += 2 * group.div_ceil(64);
                                }
                                if group == 64 && s.lds_dwords + MAX_BATCH_SLOTS < 8192
                                    && let Some(most) = lane_batch_slots(p)
                                {
                                    batch_slots = Some((s.lds_dwords, most));
                                    s.lds_dwords += most;
                                }
                            }
                        }
                    }
                }
            }
            if wave == 32 && x.native.wave64 {
                // Two full waves vote for their halves. Other groups need a counter in wave_base.
                halves = Some(s.lds_dwords);
                s.lds_dwords += u32::from(group != 64);
            }
            // a stripped form: one dword per host wave of a group, for the waves to say
            // together whether a lane is left at a branch the form left out (`gone`)
            if group > 32 && !fixed.left.is_empty() {
                gone_slot = Some(s.lds_dwords);
                s.lds_dwords += group.div_ceil(32);
            }
            if console_lanes || one_wave && s.lds_dwords > 0 {
                s.wave_size = Some(wave);
            }
        }
        let (order, index) = crate::ir::rpo_with_index(&p.blocks);
        let idom = crate::ir::idoms(&p.blocks, &order, &index);
        let mut no_barrier = HashSet::new();
        let mut counts_at = Ok(None);
        if let StageIo::Ms(ms) = &x.native.io {
            s.prims = x.prims.clone();
            s.threads = Some([ms.threads, 1, 1]);
            s.lds_dwords = ms.lds_bytes.div_ceil(4);
            s.mesh = Some(super::shader::Mesh {
                max_vertices: ms.max_vertices,
                max_primitives: ms.max_primitives,
                topology: ms.topology,
            });
            // Barriers order the lanes' LDS accesses; the console's
            // allocation request needs them too, but the host does not. One
            // lane sends that request, and what it dominates (the path for
            // counts out of range) runs in that lane alone, so its barrier
            // would hang the host.
            let alloc: Vec<usize> = (0..p.blocks.len()).filter(|&b| p.blocks[b].insts.iter().any(is_alloc)).collect();
            for &b in &order {
                if ms.lds_bytes == 0 || alloc.iter().any(|&a| crate::ir::dominates(&idom, a, b)) {
                    no_barrier.insert(b);
                }
            }
            counts_at = mesh_counts_at(p, &idom, &alloc);
        }
        if let StageIo::Gs(gs) = &x.native.io {
            // One console GS lane an invocation (`geometry`): lane 0 of a wave of one, its
            // LDS its own, with no other lane to wait for at a barrier.
            let rows = s.inputs.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0);
            s.lds_dwords = crate::geometry::Layout::new(gs, rows, 3).dwords();
            s.geometry = Some(super::shader::Geometry { max_vertices: gs.max_vertices });
            console_lanes = true;
            no_barrier.extend(0..p.blocks.len());
        }
        let own_bits: super::own_bits::OwnBits = match &exchange {
            Some((_, false, _)) if !LOCAL_WAVES.get() => {
                super::own_bits::find(p, x.st)
            }
            _ => Default::default(),
        };
        let made_of = match &exchange {
            Some((_, false, all)) if CONSOLE_BRANCHES.get() && !LOCAL_WAVES.get() => {
                let mut per_lane = x.res.waterfall.reads.clone();
                per_lane.extend(own_bits.totals.iter().chain(&own_bits.alike).copied());
                scalar_made(p, x.st, all, &per_lane)
            }
            _ => Made::default(),
        };
        // a console wave in two host waves that exchange: the first-lane reads that need no
        // exchange ([`with_made`])
        let scalars = match &exchange {
            Some((_, false, all)) if !LOCAL_WAVES.get() && MADE.get() => super::made::find(p, x.st, all),
            _ => Default::default(),
        };
        let cascade = cascade.map(|(band, slots)| {
            let first_slot = s.lds_dwords;
            s.lds_dwords += slots * 2;
            let mut repeated = vec![false; p.blocks.len()];
            for (_, body) in crate::ir::loops(&p.blocks) {
                for (inside, member) in repeated.iter_mut().zip(body) {
                    *inside |= member;
                }
            }
            CascadeLoop { band, slots, first_slot, repeated, isolated: Vec::new() }
        });
        Lower {
            s,
            x,
            bad,
            lane_fail: HashMap::new(),
            legacy: legacy_tests(p, Some(x.st)),
            packed_uv: if super::by_hash::current_lowering().packed_uv {
                super::feedback::packed_uv(p)
            } else { None },
            normal_frame: if super::by_hash::current_lowering().normal_frame {
                super::feedback::normal_frame(p)
            } else { None },
            bin_readback: None,
            velocity_reciprocal: if matches!(x.native.io, StageIo::Cs(cs) if cs.lds_bytes() > 0) {
                super::feedback::velocity_reciprocal(p)
            } else { None },
            seed_inputs: super::by_hash::current_lowering().water_seed
                .map(|axes| super::feedback::seed_inputs(p, axes)).unwrap_or_default(),
            noise_sines: if x.native.stage == HwStage::Ps {
                super::feedback::noise_sines(p, &x.native.code)
            } else { Vec::new() },
            dissolve_cos: if x.native.stage == HwStage::Ps {
                super::feedback::dissolve_cos(p, &x.native.code)
            } else { None },
            tangent_rotation: if super::by_hash::current_lowering().tangent_rotation {
                super::feedback::tangent_rotation(p)
            } else { None },
            pose_terms: if super::by_hash::current_lowering().pose_terms {
                super::feedback::pose_terms(p)
            } else { None },
            deferred_roots: match &x.native.io {
                StageIo::Ps { patches, .. } if super::by_hash::current_lowering().deferred_roots =>
                    patches.iter().find_map(|patch| super::feedback::deferred_roots(p, patch)),
                _ => None,
            },
            vals: FxHashMap::default(),
            floats: FxHashMap::default(),
            block: vec![None; p.blocks.len()],
            cur: 0,
            bools: HashMap::new(),
            reordered: Reordered::new(&x.st.bools),
            lane_bits: FxHashMap::default(),
            phi_at: &fixed.phi_at,
            readers: &fixed.readers,
            mask_phis: HashMap::new(),
            pending_masks: Vec::new(),
            data_phis: Vec::new(),
            read_phis: FxHashSet::default(),
            stale: HashSet::new(),
            params: &fixed.params,
            user_data: None,
            user_reads: BTreeMap::new(),
            slot_words: Vec::new(),
            user_words: FxHashMap::default(),
            listed_words: FxHashSet::default(),
            demand: None,
            choosing: false,
            raw: false,
            constant_views: Vec::new(),
            half_views: Default::default(),
            half_accesses: 0,
            slot_entries: Default::default(),
            halves_only: Default::default(),
            samplers: Vec::new(),
            descriptors: &fixed.descriptors,
            scalar: &fixed.scalar,
            exports: &fixed.exports,
            interps: &fixed.interps,
            handles: HashMap::new(),
            homes: FxHashMap::default(),
            idom,
            strides: HashMap::new(),
            shifts: HashMap::new(),
            constants: HashMap::new(),
            exported: vec![false; p.blocks.len()],
            rpo: vec![usize::MAX; p.blocks.len()],
            tail: vec![None; p.blocks.len()],
            writes_uavs: fixed.writes_uavs,
            uav_write_reaches: &fixed.uav_write_reaches,
            src0: None,
            console_lanes,
            split_lds,
            lds_meet,
            lds_left,
            lds_counts: [0; 2],
            local: exchange.is_some() && LOCAL_WAVES.get(),
            local_ok: false,
            local_any: LOCAL_ANY.get(),
            uniform: match &exchange {
                Some((_, false, all)) if !LOCAL_WAVES.get() => lane_uniform(p, x.st, all),
                _ => HashSet::new(),
            },
            whole_blocks: &fixed.whole_blocks,
            joined_alike_memo: std::cell::RefCell::new(HashMap::new()),
            split_join_needed: std::cell::Cell::new(false),
            // (one host wave per console wave: only first-lane reads ask it; not where the
            // program writes memory, which a load at one address may then see in some lanes)
            alike: match &exchange {
                Some((_, false, _)) if !LOCAL_WAVES.get() => alike,
                None if !fixed.writes_uavs => super::alike::find(p, x.st, &x.res.waterfall.reads),
                _ => None,
            },
            batch_slots: if LOCAL_WAVES.get() { None } else { batch_slots },
            lane_batch: HashMap::new(),
            own_bits,
            exchange,
            clane: None,
            pair: None,
            cascade,
            halves,
            wave_base: None,
            half: None,
            flat: None,
            no_barrier,
            counts_at,
            copy: Vec::new(),
            half_outputs: &fixed.half_outputs,
            mask_data: match x.native.stage {
                HwStage::Cs => MaskData::Console,
                HwStage::Ps | HwStage::Vs => MaskData::Host,
                _ => MaskData::None,
            },
            mask_ok: false,
            ballots: HashMap::new(),
            balloting: HashSet::new(),
            def_block: &fixed.def_block,
            cur_ir: 0,
            cur_site: (0, 0),
            made_of,
            made: HashMap::new(),
            made_phis: Vec::new(),
            unguarded: false,
            cur_inst: 0,
            scalars,
            free: HashMap::new(),
            free_on: false,
            free_phis: Vec::new(),
            free_bits: HashSet::new(),
            sections: HashMap::new(),
            section_out: HashSet::new(),
            code_table: None,
            pixel_loop: None,
            counters: HashMap::new(),
            abort: None,
            presence: FxHashMap::default(),
            reading: std::cell::OnceCell::new(),
            meets: Vec::new(),
            every: &fixed.every,
            quad_live: HashMap::new(),
            quad_live_on: HashSet::new(),
            quad_whole: None,
            quad_pos: None,
            quad_every: None,
            half_rows: Default::default(),
            half_blend: Default::default(),
            quad_sources: None,
            left: &fixed.left,
            inner: vec![None; p.blocks.len()],
            ways: Vec::new(),
            gone: HashMap::new(),
            ask,
            together,
            wavewise,
            gone_slot,
            gone_own: None,
            span: None,
            live_guards: HashMap::new(),
            round16: &fixed.round16,
            water_extrema: [None; 2],
            mode16: Some(0),
            ray_queries: HashMap::new(),
        }
    }

    /// The dword of the program's code at byte `byte` (a constant table
    /// the compiler appends to the code), as an internal constant array.
    // shortcut: an index outside the table reads its last dword (the
    // console would read whatever memory follows the code).
    fn code_dword(&mut self, byte: V) -> Result<V, Why> {
        let (g, base, len) = match self.code_table {
            Some(t) => t,
            None => {
                let first = self
                    .x
                    .res
                    .scalar
                    .iter()
                    .map(|s| s.1)
                    .chain(self.x.res.descriptors.iter().flat_map(|d| {
                        d.source.leaves().into_iter().filter_map(|l| match l {
                            Source::Built { address, .. } => Some(*address),
                            _ => None,
                        })
                    }))
                    .filter(|a| a.param == CODE)
                    .map(|a| a.offset & !3)
                    .min()
                    .ok_or("a code table")?;
                // The table is what the compiler appends after the last
                // instruction. An address whose constant part lies lower
                // (the `s_getpc_b64` base with the table's offset in its
                // computed term) took the instructions in as well: 4432
                // and 4592 dwords for 77a7af30c430cd16 and d9978c76c746d809,
                // that now keep 165 and 158. The host keeps the array per
                // thread in local memory (NVIDIA: 17744 and 18384 bytes), and
                // that times the card's resident threads passes 2^32 bytes.
                let code_end = self
                    .x
                    .p
                    .blocks
                    .iter()
                    .flat_map(|b| b.insts.iter())
                    .map(|i| i.machine.offset + 4 * i.machine.words.len())
                    .max()
                    .unwrap_or(0) as u32;
                // (No bytes after the instructions: keep the old table.)
                let first = if (code_end as usize) < self.x.native.code.len() {
                    first.max(code_end & !3)
                } else {
                    first
                };
                let code = &self.x.native.code;
                let words: Vec<u32> = code
                    .get(first as usize..)
                    .ok_or("a code table past the code")?
                    .chunks(4)
                    .map(|c| {
                        let mut w = [0u8; 4];
                        w[..c.len()].copy_from_slice(c);
                        u32::from_le_bytes(w)
                    })
                    .collect();
                if words.is_empty() {
                    return Err("a code table past the code");
                }
                let elems: Vec<V> = words.iter().map(|&w| self.s.m.i32(w)).collect();
                let arr = self.s.m.array(words.len() as u32, self.s.t.i32);
                let init = self.s.m.aggregate(arr, &elems);
                let g = self.s.m.constant_global("code", init);
                let t = (g, first, words.len() as u32);
                self.code_table = Some(t);
                t
            }
        };
        let c = self.cur;
        let k = self.s.m.i32(base);
        let rel = self.s.m.bin(c, Bin::Sub, byte, k);
        let two = self.s.m.i32(2);
        let index = self.s.m.bin(c, Bin::LShr, rel, two);
        let last = self.s.m.i32(len - 1);
        let over = self.s.m.cmp(c, pred::IUGT, index, last);
        let index = self.s.m.select(c, over, last, index);
        let at = self.s.m.element(c, g, index);
        Ok(self.s.m.load(c, at))
    }

    /// A global memory load (`global_load_*`): from the program's constant
    /// table, or from a root SRV at the address the title sets.
    fn flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Flat { dst, .. } = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        if self.scalar.get(&(b, i)).is_some_and(|a| a.param == MEMORY) {
            return self.memory_flat(inst, b, i);
        }
        let rest = name
            .strip_prefix("global_load_")
            .ok_or("a global memory write")?;
        let (n, sub) = match rest {
            "dword" => (1, None),
            "dwordx2" => (2, None),
            "dwordx3" => (3, None),
            "dwordx4" => (4, None),
            "ubyte" => (1, Some((8, false))),
            "sbyte" => (1, Some((8, true))),
            "ushort" => (1, Some((16, false))),
            "sshort" => (1, Some((16, true))),
            _ => return Err(name),
        };
        let a = *self
            .scalar
            .get(&(b, i))
            .ok_or("an untracked global address")?;
        let guard = self.guard(b, i)?;
        let Some(Operand::Vector { reg, .. }) = *dst else {
            return Err("a global load result");
        };
        let c = self.cur;
        let mut off = self.s.m.i32(a.offset);
        if let Some(d) = a.dynamic {
            let d = self.i32_of(d)?;
            off = self.s.m.bin(c, Bin::Add, off, d);
        }
        let h = if a.param == CODE {
            None
        } else {
            let src = Source::Built {
                address: a,
                bits: 0,
                words: [0, 0],
            };
            if let Some(bias) = self.root_bias(a.param) {
                off = self.s.m.bin(c, Bin::Add, off, bias);
            }
            Some(self.handle((b, i), &src, false, (11, 0))?)
        };
        if let (Some(h), None) = (h, sub) {
            for (k, x) in self.raw_load_dwords(h, off, n, None).into_iter().enumerate() {
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        let dword = |l: &mut Self, byte: V| -> Result<V, Why> {
            match h {
                None => l.code_dword(byte),
                Some(h) => Ok(l.raw_load_dword(h, byte)),
            }
        };
        for k in 0..n {
            let x = match sub {
                None => {
                    let four = self.s.m.i32(4 * k);
                    let at = self.s.m.bin(c, Bin::Add, off, four);
                    dword(self, at)?
                }
                Some((width, signed)) => {
                    // shortcut: the field is taken not to cross a dword.
                    let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
                    let at = self.s.m.bin(c, Bin::And, off, not3);
                    let w = dword(self, at)?;
                    let byte = self.s.m.bin(c, Bin::And, off, three);
                    let sh = self.s.m.bin(c, Bin::Shl, byte, three);
                    let x = self.s.m.bin(c, Bin::LShr, w, sh);
                    let left = self.s.m.i32(32 - width);
                    let x = self.s.m.bin(c, Bin::Shl, x, left);
                    self.s
                        .m
                        .bin(c, if signed { Bin::AShr } else { Bin::LShr }, x, left)
                }
            };
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
        Ok(())
    }

    /// Finds the whole-wave sections and the values they leave.
    fn find_sections(&mut self) {
        let p = self.x.p;
        let mut inside: HashMap<Value, (usize, usize, usize)> = HashMap::new();
        for b in 0..p.blocks.len() {
            let found = super::wave::sections(p, b);
            for (&start, sec) in &found {
                for i in start + 1..sec.end {
                    for &(_, w) in &p.blocks[b].insts[i].writes {
                        inside.insert(w, (b, start, sec.end));
                    }
                }
            }
            if !found.is_empty() {
                self.sections.insert(b, found);
            }
        }
        if inside.is_empty() {
            return;
        }
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                self.section_out
                    .extend(phi.args.iter().filter(|a| inside.contains_key(a)));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, r) in &inst.reads {
                    if let Some(&(sb, start, end)) = inside.get(&r)
                        && !(sb == b && i > start && i < end)
                    {
                        self.section_out.insert(r);
                    }
                }
            }
        }
    }

    /// An instruction inside a whole-wave section: the values that leave
    /// the section are made from what the simulation found them to be.
    fn section_inst(&mut self, b: usize, i: usize, start: usize) {
        const UNKNOWN: Why = "a whole-wave section step the simulation does not follow";
        let inst = &self.x.p.blocks[b].insts[i];
        for &(_, w) in &inst.writes {
            let val = if self.section_out.contains(&w) {
                let shape = self.sections[&b][&start].shapes.get(&w).copied();
                let own = self.own_bits.totals.contains(&w);
                match shape.ok_or(UNKNOWN).and_then(|sh| self.shape(sh, own)) {
                    Ok(x) => Val::I32(x),
                    Err(why) => Val::Missing(why),
                }
            } else {
                Val::Missing(UNKNOWN)
            };
            self.vals.insert(w, val);
        }
    }

    /// A value a whole-wave section leaves, as DXIL wave operations over the
    /// host's active lanes: the console's result with console lanes; on
    /// another wave size, what the HLSL wave operation the console compiler
    /// expanded gives on that wave.
    ///
    /// `own`: a wave OR that only steers a loop over each lane's own bits
    /// ([`super::own_bits`]); where two host waves cannot exchange their halves' ORs it is
    /// this host wave's.
    fn shape(&mut self, shape: super::wave::Shape, own: bool) -> Result<V, Why> {
        use super::wave::{Op, Shape};
        let (op, src, mask, ident, prefix) = match shape {
            Shape::K(k) => return Ok(self.s.m.i32(k)),
            Shape::Value(v) => return self.i32_of(v),
            Shape::Active(op, src, mask, ident) => (op, src, mask, ident, None),
            Shape::ActiveF64(lo, hi, mask, high) => {
                return self.active_f64_sum(lo, hi, mask, high);
            }
            Shape::Masked(src, mask, ident) => {
                let c = self.cur;
                let &m = self
                    .x
                    .st
                    .masks
                    .get(&mask)
                    .ok_or("a wave reduction's untracked mask")?;
                let on = self.boolean(m, c)?;
                let x = self.i32_of(src)?;
                let id = self.s.m.i32(ident);
                return Ok(self.s.m.select(c, on, x, id));
            }
            Shape::Prefix(op, src, mask, ident, inclusive) => {
                (op, src, mask, ident, Some(inclusive))
            }
        };
        // Mesh: no host wave size can be declared, so a reduction is over this host wave
        // only. A minimum or maximum is taken that way: the compiler's "next distinct
        // value" loop (the wave's minimum, then the lanes that hold it) serves every
        // lane however the lanes are divided into waves. A sum, a bit reduction or a
        // prefix would be of part of a console wave: still refused.
        if self.mask_data == MaskData::None
            && (prefix.is_some()
                || !matches!(
                    op,
                    Op::MinU | Op::MaxU | Op::MinI | Op::MaxI | Op::MinF | Op::MaxF
                ))
        {
            return Err("a wave reduction in a mesh shader");
        }
        let c = self.cur;
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let on = self.boolean(m, c)?;
        let mut x = self.i32_of(src)?;
        let id = self.s.m.i32(ident);
        // A NaN loses to a number in the console's v_min/v_max_f32 but not, maybe, in the host's
        // wave minimum or maximum (SPIR-V's FMin and FMax leave it undefined): a NaN lane takes
        // the identity too, and the result is a NaN only where every lane of the console's wave
        // (of this host wave's half, where two halves' results are joined) runs and is one
        // (`nans`): a lane that does not holds the identity.
        let mut nans = None;
        if matches!(op, Op::MinF | Op::MaxF) {
            let (abs, inf) = (self.s.m.i32(0x7FFF_FFFF), self.s.m.i32(0x7F80_0000));
            let abs = self.s.m.bin(c, Bin::And, x, abs);
            let nan = self.s.m.cmp(c, pred::IUGT, abs, inf);
            let on_nan = self.s.m.bin(c, Bin::And, on, nan);
            let (lo, hi) = self.ballot(c, on_nan);
            let ones = self.s.m.i32(u32::MAX);
            let mut all = self.s.m.cmp(c, pred::EQ, lo, ones);
            let joined = self.exchange.as_ref().is_some_and(|e| !e.1) && !self.local;
            if self.x.native.wave64 && !joined {
                let hi = self.s.m.cmp(c, pred::EQ, hi, ones);
                all = self.s.m.bin(c, Bin::And, all, hi);
            }
            nans = Some((all, x));
            x = self.s.m.select(c, nan, id, x);
        }
        let x = self.s.m.select(c, on, x, id);
        self.s.flags |= flags::WAVE_OPS;
        if op == Op::AddH {
            return match prefix {
                Some(_) => Err("a wave prefix of an operation other than a sum"),
                None => self.half_sum(x),
            };
        }
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let ty = if float { f32t } else { i32t };
        let sfx = if float { "f32" } else { "i32" };
        // (with `half`, one reduction of each half's lanes, the other's holding the identity)
        let up = self.upper(c);
        let arg = if float { self.as_float(x) } else { x };
        let parts = match up {
            Some(up) => vec![self.s.m.select(c, up, id, x), self.s.m.select(c, up, x, id)],
            None => vec![x],
        };
        let mut rs = Vec::new();
        for x in parts {
            let arg = if float { self.as_float(x) } else { x };
            rs.push(match (op, prefix) {
                (Op::AddU | Op::AddF, Some(inclusive)) => {
                    let (k0, k1) = (self.s.m.i8(0), self.s.m.i8(1));
                    let r = self.s.op(
                        c,
                        &format!("wavePrefixOp.{sfx}"),
                        Attr::NoUnwind,
                        ty,
                        121,
                        &[arg, k0, k1],
                    );
                    if inclusive {
                        self.s.m.bin(c, Bin::Add, r, arg)
                    } else {
                        r
                    }
                }
                (_, Some(_)) => return Err("a wave prefix of an operation other than a sum"),
                (Op::Or | Op::And | Op::Xor, None) => {
                    let k = self.s.m.i8(match op {
                        Op::And => 0,
                        Op::Or => 1,
                        _ => 2,
                    });
                    self.s
                        .op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[arg, k])
                }
                (_, None) => {
                    let (code, unsigned) = match op {
                        Op::AddU => (0, 1),
                        Op::AddF => (0, 0),
                        Op::MinU => (2, 1),
                        Op::MaxU => (3, 1),
                        Op::MinI | Op::MinF => (2, 0),
                        _ => (3, 0),
                    };
                    let (k, u) = (self.s.m.i8(code), self.s.m.i8(unsigned));
                    let r = self.s.op(
                        c,
                        &format!("waveActiveOp.{sfx}"),
                        Attr::NoUnwind,
                        ty,
                        119,
                        &[arg, k, u],
                    );
                    match nans {
                        Some((all, nan)) => {
                            let nan = self.as_float(nan);
                            self.s.m.select(c, all, nan, r)
                        }
                        None => r,
                    }
                }
            });
        }
        let r = match (up, &rs[..]) {
            (Some(up), &[lo, hi]) => self.s.m.select(c, up, hi, lo),
            _ => rs[0],
        };
        // two host waves of 32 hold the console's 64 lanes: their results combine
        let r = if self.local || self.exchange.as_ref().is_some_and(|e| e.1) {
            // this host wave's own result (and prefix): each wave on its own, or a group of
            // 32 threads or fewer, which one host wave holds whole (combining with the 0 a
            // missing half "gives" broke AND, MIN and signed MAX)
            r
        } else if own && prefix.is_none() && op == Op::Or && !self.all_lanes(self.cur_ir) {
            // each thread walks the bits of this value and works only at its own, which the
            // host wave's OR holds: the same run as with the console wave's OR
            r
        } else if self.exchange.is_some() {
            if !self.all_lanes(self.cur_ir) {
                need(self.cur_ir);
                return Err("a wave reduction where not every lane runs");
            }
            let bits = |l: &mut Self, v: V| if float { l.as_int(v) } else { v };
            let back = |l: &mut Self, v: V| if float { l.as_float(v) } else { v };
            match prefix {
                Some(_) => {
                    // the upper half adds the lower half's total to its prefix
                    let (k0, ku) = (self.s.m.i8(0), self.s.m.i8(u8::from(!float)));
                    let total = self.s.op(c, &format!("waveActiveOp.{sfx}"), Attr::NoUnwind, ty, 119, &[arg, k0, ku]);
                    let tb = bits(self, total);
                    let c = self.cur;
                    let (lo, _) = self.exchange_halves(c, tb);
                    let lo = back(self, lo);
                    let cl = self.console_lane();
                    let k32 = self.s.m.i32(32);
                    let upper = self.s.m.cmp(c, pred::IUGE, cl, k32);
                    let zero = if float { self.s.m.f32(0) } else { self.s.m.i32(0) };
                    let add = self.s.m.select(c, upper, lo, zero);
                    self.s.m.bin(c, Bin::Add, r, add)
                }
                None => {
                    let rb = bits(self, r);
                    let c = self.cur;
                    let (lo, hi) = self.exchange_halves(c, rb);
                    let (lo, hi) = (back(self, lo), back(self, hi));
                    match op {
                        Op::AddU | Op::AddF => self.s.m.bin(c, Bin::Add, lo, hi),
                        Op::Or => self.s.m.bin(c, Bin::Or, lo, hi),
                        Op::And => self.s.m.bin(c, Bin::And, lo, hi),
                        Op::Xor => self.s.m.bin(c, Bin::Xor, lo, hi),
                        _ => {
                            // FMax 35, FMin 36, IMax 37, IMin 38, UMax 39, UMin 40
                            let code = match op {
                                Op::MaxF => 35,
                                Op::MinF => 36,
                                Op::MinU => 40,
                                Op::MaxU => 39,
                                Op::MinI => 38,
                                _ => 37,
                            };
                            self.s.op(c, &format!("binary.{sfx}"), Attr::ReadNone, ty, code, &[lo, hi])
                        }
                    }
                }
            }
        } else {
            r
        };
        Ok(if float { self.as_int(r) } else { r })
    }

    /// `WaveActiveSum` of 64-bit floats (`f64(lo, hi)` in active lanes, `+0.0` elsewhere),
    /// returning the low (`!high`) or high (`high`) 32-bit word.
    fn active_f64_sum(
        &mut self,
        lo: Value,
        hi: Value,
        mask: Value,
        high: bool,
    ) -> Result<V, Why> {
        if self.mask_data == MaskData::None {
            return Err("a wave reduction in a mesh shader");
        }
        let c = self.cur;
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let on = self.boolean(m, c)?;
        let lo = self.i32_of(lo)?;
        let hi = self.i32_of(hi)?;
        let z = self.s.m.i32(0);
        let lo = self.s.m.select(c, on, lo, z);
        let hi = self.s.m.select(c, on, hi, z);
        self.s.flags |= flags::WAVE_OPS | flags::DOUBLES;
        let f64t = self.s.m.double();
        let i32t = self.s.t.i32;
        let split_ty = self
            .s
            .m
            .named_struct("dx.types.splitdouble", vec![i32t, i32t]);
        let arg = self
            .s
            .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo, hi]);
        let (k0, k0b) = (self.s.m.i8(0), self.s.m.i8(0));
        // With `upper` (console wave32 inside host wave64), sum each 32-lane
        // half separately with +0.0 in the other half, matching `shape()`.
        let sum = match self.upper(c) {
            Some(up) => {
                let zf = self
                    .s
                    .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[z, z]);
                let lo_arg = self.s.m.select(c, up, zf, arg);
                let hi_arg = self.s.m.select(c, up, arg, zf);
                let lo_sum = self
                    .s
                    .op(c, "waveActiveOp.f64", Attr::NoUnwind, f64t, 119, &[lo_arg, k0, k0b]);
                let hi_sum = self
                    .s
                    .op(c, "waveActiveOp.f64", Attr::NoUnwind, f64t, 119, &[hi_arg, k0, k0b]);
                self.s.m.select(c, up, hi_sum, lo_sum)
            }
            None => self
                .s
                .op(c, "waveActiveOp.f64", Attr::NoUnwind, f64t, 119, &[arg, k0, k0b]),
        };
        let split = self
            .s
            .op(c, "splitDouble.f64", Attr::ReadNone, split_ty, 102, &[sum]);
        let mut r_lo = self.s.m.extract(c, split, 0);
        let mut r_hi = self.s.m.extract(c, split, 1);
        if !self.local && self.exchange.as_ref().is_some_and(|e| !e.1) {
            if !self.all_lanes(self.cur_ir) {
                need(self.cur_ir);
                return Err("a wave reduction where not every lane runs");
            }
            let (lo0, lo1) = self.exchange_halves(self.cur, r_lo);
            let (hi0, hi1) = self.exchange_halves(self.cur, r_hi);
            let c = self.cur;
            let d0 = self
                .s
                .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo0, hi0]);
            let d1 = self
                .s
                .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo1, hi1]);
            let total = self.s.m.bin(c, Bin::Add, d0, d1);
            let split = self
                .s
                .op(c, "splitDouble.f64", Attr::ReadNone, split_ty, 102, &[total]);
            r_lo = self.s.m.extract(c, split, 0);
            r_hi = self.s.m.extract(c, split, 1);
        }
        Ok(if high { r_hi } else { r_lo })
    }

    /// The sum of two 16-bit floats (the low halves of `a` and `b`) as the console's
    /// `v_add_f16` gives it: rounded to 16 bits as MODE says there ([`Self::half_value`],
    /// [`Self::f16_narrow`]).
    fn add_halves(&mut self, a: V, b: V) -> V {
        let c = self.cur;
        let native = self.mode16 != Some(3);
        let low = self.s.m.i32(0xFFFF);
        let wide = |l: &mut Self, x: V| {
            let h = l.s.m.bin(c, Bin::And, x, low);
            l.half_value(h, native)
        };
        let (fa, fb) = (wide(self, a), wide(self, b));
        let f = self.s.m.bin(c, Bin::Add, fa, fb);
        self.f16_narrow(f)
    }

    /// `WaveActiveSum` of 16-bit floats (`x`: each lane's term in its low half, +0 in the
    /// lanes outside the mask), bit for bit as the console adds it: every addition rounds to
    /// 16 bits, so the order counts, and the compiler's is the balanced tree over the lanes
    /// in their order (lanes 2k and 2k+1, then pairs, ... then the wave's two halves;
    /// [`super::wave::buddies`]). Within each half, each lane adds the partial sum of
    /// the lane whose number differs in one bit. For the last addition, a single host
    /// wave broadcasts both sums and two host waves exchange them through group memory.
    /// The high half of the result is lane 0's,
    /// which no `v_add_f16` writes.
    ///
    /// Where not every lane of a host wave of 64 runs, a lane that is not here is outside the
    /// mask on the console, its term +0: a partner's partial sum, the same in each lane of its
    /// group, is read from the first of them here ([`Self::read_group`]), and is +0 (a sum of
    /// +0 terms) with none here. Refused where not every lane of two host waves of 32 runs
    /// (the exchange needs both), in a thread group that does not fill its waves, and for
    /// each half-wave on its own (half a sum is no sum).
    fn half_sum(&mut self, x: V) -> Result<V, Why> {
        const WHERE: Why = "a wave sum of 16-bit floats where not every lane runs";
        let threads = self.s.threads.ok_or("a wave sum of 16-bit floats outside compute")?;
        if threads.iter().product::<u32>() % 64 != 0 {
            return Err("a wave sum of 16-bit floats in a wave that is not full");
        }
        if self.local {
            return Err("a wave sum of 16-bit floats in a half-wave");
        }
        // two host waves of 32 that exchange, or one host wave of 64 lanes
        let halves = match (&self.exchange, self.s.wave_size) {
            (Some((_, false, _)), _) => true,
            (None, Some(64)) if self.x.p.wave64 => false,
            _ => return Err("a wave sum of 16-bit floats on these waves"),
        };
        let every = if halves {
            self.all_lanes(self.cur_ir)
        } else {
            all_lane_blocks(self.x.st).is_some_and(|all| all.get(self.cur_ir).copied().unwrap_or(false))
        };
        if !every && halves {
            need(self.cur_ir);
            return Err(WHERE);
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let lane = self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        // where not every lane runs, the lanes here (a ballot's two words)
        let here = (!every).then(|| {
            let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
            let all = self.s.m.bool(true);
            let r = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[all]);
            (self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1))
        });
        let mut sum = x;
        for step in 0..5 {
            let bit = self.s.m.i32(1 << step);
            let partner = self.s.m.bin(c, Bin::Xor, lane, bit);
            let theirs = self.read_group(sum, partner, 1 << step, here, lane);
            sum = self.add_halves(sum, theirs);
        }
        let (high, low, zero) = (self.s.m.i32(0xFFFF_0000), self.s.m.i32(0xFFFF), self.s.m.i32(0));
        // Each populated half now holds one sum. Broadcast its first
        // active lane once to the entire wave. If the upper half is empty,
        // read a valid lower lane and discard the result.
        let first = if let Some((lo, hi)) = here {
            let lower = self.s.m.cmp(c, pred::NE, lo, zero);
            let upper = self.s.m.cmp(c, pred::NE, hi, zero);
            let bottom = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[sum]);
            let bottom = self.s.m.select(c, lower, bottom, zero);
            let word = self.s.m.select(c, upper, hi, lo);
            let at = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[word]);
            let mid = self.s.m.i32(32);
            let base = self.s.m.select(c, upper, mid, zero);
            let at = self.s.m.bin(c, Bin::Add, at, base);
            let top = self.read_lane(sum, at);
            let top = self.s.m.select(c, upper, top, zero);
            sum = self.add_halves(bottom, top);
            // The first active lane supplies lane zero's high half only
            // if lane zero itself is active.
            let one = self.s.m.i32(1);
            let bit = self.s.m.bin(c, Bin::And, lo, one);
            let present = self.s.m.cmp(c, pred::NE, bit, zero);
            let first = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x]);
            self.s.m.select(c, present, first, zero)
        } else {
            if !halves {
                let mid = self.s.m.i32(32);
                let bottom = self.read_lane(sum, zero);
                let top = self.read_lane(sum, mid);
                sum = self.add_halves(bottom, top);
            }
            self.read_lane(x, zero)
        };
        let first = self.s.m.bin(c, Bin::And, first, high);
        let sum = self.s.m.bin(c, Bin::And, sum, low);
        let mine = self.s.m.bin(c, Bin::Or, first, sum);
        if !halves {
            return Ok(mine);
        }
        let (lo, hi) = self.exchange_halves(c, mine);
        let c = self.cur;
        let total = self.add_halves(lo, hi);
        let total = self.s.m.bin(c, Bin::And, total, low);
        let first = self.s.m.bin(c, Bin::And, lo, high);
        Ok(self.s.m.bin(c, Bin::Or, first, total))
    }

    /// `x` of lane `at`; with `here` (the lanes of the host wave that run here, a ballot's two
    /// words), `x` of the first lane here among the `size` lanes from `at` down to a multiple
    /// of `size` (a power of two up to 32), and 0 where none of them is here.
    fn read_group(&mut self, x: V, at: V, size: u32, here: Option<(V, V)>, me: V) -> V {
        let Some((lo, hi)) = here else {
            return self.read_lane(x, at);
        };
        let c = self.cur;
        let (align, ones) = (self.s.m.i32(!(size - 1)), self.s.m.i32(u32::MAX >> (32 - size)));
        let (k31, k32, zero) = (self.s.m.i32(31), self.s.m.i32(32), self.s.m.i32(0));
        let base = self.s.m.bin(c, Bin::And, at, align);
        let upper = self.s.m.cmp(c, pred::IUGE, base, k32);
        let word = self.s.m.select(c, upper, hi, lo);
        let shift = self.s.m.bin(c, Bin::And, base, k31);
        let bits = self.s.m.bin(c, Bin::LShr, word, shift);
        let bits = self.s.m.bin(c, Bin::And, bits, ones);
        let any = self.s.m.cmp(c, pred::NE, bits, zero);
        // FirstbitLo (dx.op 32): the lowest set bit
        let first = self.s.op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 32, &[bits]);
        let first = self.s.m.bin(c, Bin::Add, base, first);
        // none here: this lane (one that is here) is read, and the read is not used
        let first = self.s.m.select(c, any, first, me);
        let r = self.read_lane(x, first);
        self.s.m.select(c, any, r, zero)
    }

    /// All returns converge at the same group barrier. It protects the
    /// preceding iteration's shared reads, including the wave counter.
    fn close_cascade_loop(&mut self) -> Result<(), Stop> {
        let s = &mut self.s;
        let Some(tile) = &self.cascade else { return Ok(()) };
        let band = tile.band;
        // Check the emitted CFG, before adding the outer back edge. If any
        // exchange can execute twice in one iteration, use the paired path.
        for &site in &tile.isolated {
            let mut pending = vec![site];
            let mut seen = HashSet::new();
            while let Some(b) = pending.pop() {
                if !seen.insert(b) {
                    continue;
                }
                match s.m.term(b) {
                    Some(Term::Br(x)) => pending.push(x),
                    Some(Term::CondBr(_, x, y)) => pending.extend([x, y]),
                    Some(Term::Ret) => (),
                    None => return Err(unsupported(0, "unfinished cascade block")),
                }
                if pending.contains(&site) {
                    return Err(unsupported(0, "a repeated exchange slot within one cascade iteration"));
                }
            }
        }
        let latch = s.m.new_block();
        let done = s.m.new_block();
        for j in s.entry..latch {
            if matches!(s.m.term(j), Some(Term::Ret)) {
                s.m.terminate(j, Term::Br(latch));
            }
        }
        let sync = s.m.i32(MEETING_MODE);
        s.op(latch, "barrier", Attr::NoDuplicate, s.t.void, 80, &[sync]);
        let zero = s.m.i32(0);
        let half = s.m.i32(8);
        s.m.set_phi(band, vec![(zero, 0), (half, latch)]);
        let again = s.m.cmp(latch, pred::EQ, band, zero);
        s.m.terminate(latch, Term::CondBr(again, s.entry, done));
        s.m.terminate(done, Term::Ret);
        Ok(())
    }

    fn run(mut self) -> Result<Lowered, Stop> {
        #[cfg(test)]
        super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        let p = self.x.p;
        self.halves_only = self.places_read_as_halves();
        let order = crate::ir::reverse_postorder(&p.blocks);
        for (n, &b) in order.iter().enumerate() {
            self.rpo[b] = n;
        }
        for (n, &b) in order.iter().enumerate() {
            self.block[b] = Some(if n == 0 {
                self.s.entry
            } else {
                self.s.m.new_block()
            });
        }
        // Count iterations unless the loop has a proven trip bound
        // (`super::counted`), including scalar counts guarded against
        // zero and clamped before the loop.
        let mut counted = None;
        for &b in &order {
            let back = |q: usize| self.block[q].is_some() && self.rpo[b] <= self.rpo[q];
            let header = p.blocks[b].preds.iter().any(|&q| back(q))
                && counted.get_or_insert_with(|| super::counted::Counted::new(p)).passes(b, back).is_none();
            if header {
                let blk = self.block[b].expect("reachable");
                let phi = self.s.m.phi(blk, self.s.t.i32);
                self.counters.insert(b, (phi, Vec::new()));
            }
        }
        if self.s.pixel && !self.counters.is_empty() {
            self.pixel_loop = super::extended_pixel_loop(&self.x.native.code);
        }
        if !self.left.is_empty() {
            // the innermost region around each block is that of the branch lowered last
            // (every region lies behind its branch, `ir::unfit`)
            for (k, site) in self.left.iter().enumerate() {
                for b in (0..p.blocks.len()).filter(|&b| site.region[b]) {
                    let later = |o: usize| self.rpo[self.left[o].block] < self.rpo[site.block];
                    if self.rpo[site.block] != usize::MAX && self.inner[b].is_none_or(later) {
                        self.inner[b] = Some(k);
                    }
                }
            }
            self.ways = crate::ir::ways(p);
        }
        self.cur = self.s.entry;
        self.find_sections();
        self.inputs()?;
        if self.s.pixel && QUAD_MASK.get() {
            let position = self.s.inputs.iter().position(|e| e.kind == 3).expect("declared in `Lower::new`");
            let mask = self.host_word(RootType::Other(super::shader::USER_QUAD_MASK), 0, 0);
            let entry = self.s.entry;
            self.s.kill_by_quad_mask(entry, position, mask);
        }
        if self.s.geometry.is_some() {
            self.geometry_prologue().map_err(|w| unsupported(0, w))?;
        }
        if let Some(mesh) = self.s.mesh {
            self.mesh_prologue(mesh).map_err(|w| unsupported(0, w))?;
        }
        for &b in &order {
            self.cur = self.block[b].expect("reachable");
            self.cur_ir = b;
            let preds: Vec<usize> = p.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(|&q| self.block[q].is_some())
                .collect();
            self.exported[b] = !preds.is_empty() && preds.iter().all(|&q| self.exported_out(q));
            for (i, phi) in p.blocks[b].phis.iter().enumerate() {
                let val = match phi.reg {
                    Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Missing("a lane mask"),
                    _ if self.bad.contains_key(&phi.value) => Val::Missing(self.bad[&phi.value]),
                    Reg::Scc => {
                        let v = self.s.m.phi(self.cur, self.s.t.i1);
                        self.data_phis.push((v, b, i));
                        Val::Bit(v)
                    }
                    _ => {
                        let v = self.s.m.phi(self.cur, self.s.t.i32);
                        self.data_phis.push((v, b, i));
                        Val::I32(v)
                    }
                };
                if self.made_of.makes.contains(&phi.value) {
                    // a join of values made of scalars: the join of their numbers
                    let m = self.s.m.phi(self.cur, self.s.t.i32);
                    self.made_phis.push((m, b, i));
                    self.made.insert(phi.value, m);
                }
                self.vals.insert(phi.value, val);
                // a join of values made of scalars: what the scalars made, joined alike
                if self.scalars.needed.contains(&phi.value) && !self.bad.contains_key(&phi.value) {
                    let v = self.s.m.phi(self.cur, self.s.t.i32);
                    self.free_phis.push((v, b, i));
                    self.free.insert(phi.value, v);
                }
            }
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].start) {
                let left = self.lds_left.start.get(b).copied().unwrap_or(false);
                self.lds_counts[usize::from(left)] += 1;
                if !left {
                    self.lds_meeting();
                }
            }
            let mut i = 0;
            self.mode16 = self.round16[b];
            while i < p.blocks[b].insts.len() {
                self.inst(b, i)?;
                self.mode16 = round16_after(&p.blocks[b].insts[i], self.mode16);
                if let Some(end) = self.sections.get(&b).and_then(|s| s.get(&i)).map(|s| s.end) {
                    self.close_span();
                    for j in i + 1..end {
                        self.section_inst(b, j, i);
                        self.mode16 = round16_after(&p.blocks[b].insts[j], self.mode16);
                    }
                    i = end;
                    continue;
                }
                i += 1;
            }
            self.close_span();
            self.mask_ok = self.mask_data == MaskData::Console;
            if let Ok(Some((at, alloc, k))) = self.counts_at
                && at == b
                && at != alloc
            {
                let m0 = self.hoisted_m0(alloc, k).map_err(|w| unsupported(0, w))?;
                self.mesh_counts(m0);
            }
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].exit) {
                let left = self.lds_left.exit.get(b).copied().unwrap_or(false);
                self.lds_counts[usize::from(left)] += 1;
                if !left {
                    self.lds_meeting();
                }
            }
            self.tail[b] = Some(self.cur);
            self.exit(b)?;
        }
        if self.split_join_needed.get() {
            return Err(unsupported(0, LANE_MASK));
        }
        self.fill_phis()?;
        self.settle_left()?;
        // A join made after the joins were filled would go out with no edge, which the host's
        // converter faults on: the program is refused instead.
        if !(self.pending_masks.is_empty()
            && self.made_phis.is_empty()
            && self.data_phis.is_empty()
            && self.free_phis.is_empty())
        {
            return Err(unsupported(0, "a join made after the joins were filled"));
        }
        if LANE_PAIRS.get() {
            self.s.pair_lanes(MEETING_MODE).map_err(|w| unsupported(0, w))?;
        }
        self.place_slot_words();
        let user_data = self.user_reads.values().copied().collect();
        self.s.samplers = self.samplers.len() as u32;
        let root_cbvs = self.s.root_cbvs.iter().map(|r| r.0).collect();
        let mut root_srvs: Vec<u8> = self.s.root_srvs.iter().map(|r| r.0).collect();
        // The host copies the slot words from the lists it makes for a stage that declares them.
        if !self.slot_words.is_empty() && !root_srvs.contains(&super::shader::SLOT_TABLES) {
            root_srvs.push(super::shader::SLOT_TABLES);
        }
        let root_uavs = self.s.root_uavs.iter().map(|r| r.0).collect();
        let cmp_samplers = self.s.cmp_samplers;
        let wave_size = self.s.wave_size;
        #[cfg(test)]
        let typed_buffer_accesses = self.s.m.typed_buffer_accesses()
            .map(|(name, props, mask)| (name.to_owned(), props, mask))
            .collect();
        self.link().map_err(|w| unsupported(0, w))?;
        self.close_cascade_loop()?;
        let dxil = {
            self.s.finish()
        };
        Ok(Lowered {
            #[cfg(test)]
            typed_buffer_accesses,
            wave_size,
            cmp_samplers,
            root_cbvs,
            root_srvs,
            root_uavs,
            half_views: std::mem::take(&mut self.half_views).into_iter().collect(),
            constant_views: std::mem::take(&mut self.constant_views),
            half_accesses: self.half_accesses,
            lds_meetings: self.lds_counts,
            slot_views: std::mem::take(&mut self.slot_entries).into_iter().collect(),
            dxil,
            user_data,
            samplers: self.samplers,
        })
    }

    fn exported_out(&self, b: usize) -> bool {
        self.exported[b] || self.has_done_export(b)
    }

    fn has_done_export(&self, b: usize) -> bool {
        (0..self.x.p.blocks[b].insts.len())
            .any(|i| self.exports.get(&(b, i)).is_some_and(|e| e.done))
    }

    /// Values of the program's input registers.
    fn inputs(&mut self) -> Result<(), Stop> {
        let io_inputs: HashMap<Value, Input> = self.x.io.inputs.iter().copied().collect();
        for &(reg, v) in &self.x.p.inputs {
            let val = match reg {
                Reg::S(_) if self.params.contains_key(&v) => continue, // loaded on first use
                // Most programs only interpolate with them: loaded on first
                // use as a value (`get`).
                Reg::V(_) if matches!(io_inputs.get(&v), Some(Input::Barycentric { .. })) => {
                    continue;
                }
                Reg::S(n) => match io_inputs.get(&v) {
                    Some(&input) => self.input(input),
                    // Above the SGPRs the hardware initializes, a register
                    // holds what the last wave left, so no program depends
                    // on it: a read the paths only seem to allow (a branch
                    // past the write, taken only with one past the read)
                    // reads zero, as VGPRs do.
                    None if n <= 105 && self.x.io.initialized_sgprs.is_some_and(|k| n >= k) => {
                        Val::I32(self.s.m.i32(0))
                    }
                    // A scalar parked in a VGPR lane (`ir::unspill`), read where the
                    // paths only seem to allow it before any save: the lane of a VGPR
                    // nobody wrote, and VGPRs nobody set read as zero.
                    None if n >= crate::ir::PARKED => Val::I32(self.s.m.i32(0)),
                    None => Val::Missing("a hardware SGPR input"),
                },
                Reg::Scc => Val::Missing("SCC on entry"),
                Reg::V(_) => match io_inputs.get(&v) {
                    Some(&input) => self.input(input),
                    // Registers no one set read as zero (the validator
                    // refuses reads of undef).
                    None => Val::I32(self.s.m.i32(0)),
                },
            };
            self.vals.insert(v, val);
        }
        Ok(())
    }

    fn input(&mut self, input: Input) -> Val {
        let (kind, col) = match input {
            Input::VertexId => (1, 0),
            Input::InstanceId => (2, 0),
            Input::Position(c) => (3, c),
            Input::Attribute { row, channel } => {
                return match self.find_input(row, channel) {
                    Some((id, col)) => self.load_input(id, col),
                    None => Val::Missing("a vertex input the signature lacks"),
                };
            }
            Input::Barycentric { kind, index } => return self.barycentric(kind, index),
            Input::PrimitiveId if self.s.geometry.is_some() => {
                let i32t = self.s.t.i32;
                return Val::I32(self.s.op(self.s.entry, "primitiveID.i32", Attr::ReadNone, i32t, 108, &[]));
            }
            Input::PrimitiveId => return Val::Missing("the primitive id"),
            Input::VertexOffsets(k) => {
                // Vertex 2k at bits 0-15, 2k + 1 at 16-31.
                let item = self.geometry_layout().item_dwords;
                let at = |n: u32| if n < 3 { n * item } else { 0 };
                let k = u32::from(k);
                return Val::I32(self.s.m.i32(at(2 * k) | at(2 * k + 1) << 16));
            }
            Input::RingOffset => return Val::I32(self.s.m.i32(0)),
            // The three ES lanes of the vertices and the one GS lane, wave 0.
            Input::MergedWaveInfo if self.s.geometry.is_some() => return Val::I32(self.s.m.i32(3 | 1 << 8)),
            // The console code tests it against 0 (`v_cmp_ne_u32`), as the
            // host's value can be.
            Input::FrontFace => (13, 0),
            Input::ThreadIdInGroup(c) => return self.thread_id(c),
            Input::GroupId(c) => {
                let id = self.compute_id("groupId.i32", 94, c);
                if !self.one_dimensional() {
                    return id;
                }
                let Val::I32(id) = id else { unreachable!() };
                let base = self.host_word(RootType::Other(super::shader::USER_GROUP_BASE), 0, 0);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Add, id, base));
            }
            Input::GroupInfo => return Val::Missing("the thread-group info SGPR"),
            Input::MeshGroup => {
                let Val::I32(g) = self.compute_id("groupId.i32", 94, 0) else {
                    unreachable!()
                };
                let n = self.s.m.i32(self.x.mesh_stride);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Mul, g, n));
            }
            Input::MergedWaveInfo => {
                // shortcut: only the wave index (bits 24-27) is set; the
                // console's other bits (lane counts) are read by no program.
                let f = self.mesh_thread();
                let shift = self.s.m.i32(self.wave().trailing_zeros());
                let w = self.s.m.bin(self.s.entry, Bin::LShr, f, shift);
                let k24 = self.s.m.i32(24);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Shl, w, k24));
            }
            _ => return Val::Missing("a pixel system input"),
        };
        let free = self
            .s
            .inputs
            .iter()
            .filter_map(|e| e.row)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0);
        let id = match self.s.inputs.iter().position(|e| e.kind == kind) {
            Some(id) => {
                if kind != 3 {
                    self.s.inputs[id].row.get_or_insert(free);
                }
                id
            }
            None if kind >= 3 => return Val::Missing("a pixel system input the signature lacks"),
            None => {
                // The console signature leaves out vertex and instance ids; PC
                // gives them a row after the others.
                let row = self
                    .s
                    .inputs
                    .iter()
                    .filter_map(|e| e.row)
                    .map(|r| r + 1)
                    .max()
                    .unwrap_or(0);
                self.s.inputs.push(SigElement {
                    name: ["", "SV_VertexID", "SV_InstanceID"][kind as usize].into(),
                    index: 0,
                    kind,
                    comp: 5,
                    interp: 0,
                    row: Some(row),
                    col: 0,
                    cols: 1,
                    usage: 0,
                    half: false,
                });
                self.s.inputs.len() - 1
            }
        };
        self.load_input(id, col)
    }

    /// A component of a compute thread or group id, read in the entry block.
    /// Whether the program is a compute program that reads its group's
    /// number in x alone, with room for a dword of the host's among its user data
    /// (the host's root signature holds 64 dwords, views included).
    fn one_dimensional(&self) -> bool {
        const MOST: u32 = 20;
        let reads = |c| self.x.io.inputs.iter().any(|i| i.1 == Input::GroupId(c));
        let words = self.x.native.layout.iter().map(|e| u32::from(e.user_data) + e.sgprs).max().unwrap_or(0);
        matches!(self.x.native.io, StageIo::Cs(_)) && reads(0) && !reads(1) && !reads(2) && words <= MOST && !crate::spill::is_spilled(self.x.native)
    }

    fn compute_id(&mut self, name: &str, opcode: u32, c: u8) -> Val {
        let (entry, c) = (self.s.entry, self.s.m.i32(u32::from(c)));
        Val::I32(
            self.s
                .op(entry, name, Attr::ReadNone, self.s.t.i32, opcode, &[c]),
        )
    }

    fn find_input(&self, row: u8, channel: u8) -> Option<(usize, u8)> {
        self.s.inputs.iter().enumerate().find_map(|(id, e)| {
            let r = e.row?;
            // `then`, not `then_some`: the channel is only past `col` when
            // the condition holds.
            (r == u32::from(row) && channel >= e.col && channel < e.col + e.cols)
                .then(|| (id, channel - e.col))
        })
    }

    fn load_input(&mut self, id: usize, col: u8) -> Val {
        if self.s.inputs[id].half {
            // shortcut: 16-bit vertex inputs (the fetch routine's) are not
            // unpacked; pixel inputs are (`interp`).
            return Val::Missing("a 16-bit input");
        }
        self.load_any_input(id, col)
    }

    /// An input element's channel as declared (16-bit ones as 32-bit floats).
    fn load_any_input(&mut self, id: usize, col: u8) -> Val {
        let e = &mut self.s.inputs[id];
        e.usage |= 1 << col;
        let (int, bit) = (e.comp != 9, e.comp == 1);
        let ty = if bit {
            self.s.t.i1
        } else if int {
            self.s.t.i32
        } else {
            self.s.t.f32
        };
        let suffix = if bit {
            ".i1"
        } else if int {
            ".i32"
        } else {
            ".f32"
        };
        let entry = self.s.entry;
        let args = [
            self.s.m.i32(id as u32),
            self.s.m.i32(0),
            self.s.m.i8(col),
            self.s.m.undef(self.s.t.i32),
        ];
        let v = self.s.op(
            entry,
            &format!("loadInput{suffix}"),
            Attr::ReadNone,
            ty,
            4,
            &args,
        );
        if bit {
            let z = self.s.m.cast(entry, Cast::ZExt, v, self.s.t.i32);
            Val::I32(z)
        } else if int {
            Val::I32(v)
        } else {
            Val::I32(self.s.m.cast(entry, Cast::Bitcast, v, self.s.t.i32))
        }
    }

    /// The DXIL form of an IR value.
    fn get(&mut self, v: Value) -> Result<Val, Why> {
        if self.phi_at.contains_key(&v) {
            self.read_phis.insert(v);
        }
        // an operand of an instruction that makes a value of scalars: what the scalars made
        // of it, which is the register's value in every lane that runs the instruction
        if self.free_on
            && let Some(&f) = self.free.get(&v)
        {
            return Ok(Val::I32(f));
        }
        let is_mask = self.x.st.masks.contains_key(&v) || self.x.st.highs.contains_key(&v);
        match self.vals.get(&v) {
            Some(&Val::Missing(_)) | None if self.mask_ok && is_mask => {
                return self.mask_dword(v).map(Val::I32);
            }
            Some(&Val::Missing(w)) => return Err(w),
            Some(&val) => return Ok(val),
            None => {}
        }
        if let Some(&(param, dword)) = self.params.get(&v) {
            let val = self.user(param, dword);
            self.vals.insert(v, val);
            return Ok(val);
        }
        if let Some(loaded) = self.lazy_barycentric(v) {
            loaded?;
            return Ok(self.vals[&v]);
        }
        Err("a value defined after its use")
    }

    /// Loads `v` if it is a barycentric input VGPR not loaded yet (see
    /// `inputs`): `None` if it is not one.
    fn lazy_barycentric(&mut self, v: Value) -> Option<Result<(), Why>> {
        let (kind, index) = self.x.io.inputs.iter().find_map(|&(w, i)| match i {
            Input::Barycentric { kind, index } if w == v => Some((kind, index)),
            _ => None,
        })?;
        let val = self.barycentric(kind, index);
        self.vals.insert(v, val);
        Some(match val {
            Val::Missing(w) => Err(w),
            _ => Ok(()),
        })
    }

    /// Barycentric `index` (0 i, 1 j) of `kind` as a value: a channel of
    /// `SV_Barycentrics` declared with the same interpolation mode.
    ///
    /// GFX10 interpolates P0 + i (P1 - P0) + j (P2 - P0), so i and j are
    /// the weights of vertices 1 and 2. The host's weights (x, y, z) are
    /// those of vertices 0, 1 and 2, vertex 0 being the provoking vertex,
    /// which is the console's P0 (`v_interp_mov` P0 is lowered to a flat
    /// input): i is y and j is z.
    /// shortcut: triangles only; on lines and points the console's i and j
    /// are not checked against the host's weights.
    fn barycentric(&mut self, kind: Barycentric, index: u8) -> Val {
        let Some(mode) = interp_mode(kind) else {
            return Val::Missing("pull-model barycentrics");
        };
        if index > 1 {
            return Val::Missing("pull-model barycentrics");
        }
        // One element per interpolation mode (the console's own, if its
        // signature declares one): DXIL allows two.
        let bary = |e: &SigElement| e.kind == 28;
        let id = match self
            .s
            .inputs
            .iter()
            .position(|e| bary(e) && (e.interp == mode || e.usage == 0))
        {
            Some(id) => id,
            None => {
                let index = self.s.inputs.iter().filter(|e| bary(e)).count() as u32;
                if index >= 2 {
                    return Val::Missing("barycentrics of a third interpolation mode");
                }
                // A system value the validator wants unpacked (packing
                // location -1), like other non-packed system values.
                self.s.inputs.push(SigElement {
                    name: "SV_Barycentrics".into(),
                    index,
                    kind: 28,
                    comp: 9,
                    interp: mode,
                    row: None,
                    col: 0,
                    cols: 3,
                    usage: 0,
                    half: false,
                });
                self.s.inputs.len() - 1
            }
        };
        let e = &mut self.s.inputs[id];
        if e.col != 0 || e.cols < 3 {
            return Val::Missing("a console barycentrics element without i and j");
        }
        e.row = None;
        e.interp = mode;
        self.s.flags |= flags::BARYCENTRICS;
        self.load_any_input(id, index + 1)
    }

    fn i32_of(&mut self, v: Value) -> Result<V, Why> {
        match self.get(v)? {
            Val::I32(x) => Ok(x),
            Val::Bit(x) => Ok(self.s.m.cast(self.cur, Cast::ZExt, x, self.s.t.i32)),
            Val::Missing(w) => Err(w),
        }
    }

    /// A user-data dword: a root parameter's value.
    fn user(&mut self, param: usize, dword: u32) -> Val {
        let rp = self.x.native.layout[param];
        match rp.root {
            RootType::ResourceHeap | RootType::SamplerHeap => return Val::I32(self.s.m.i32(0)),
            RootType::Constants | RootType::Table => {}
            _ => return Val::Missing("a root descriptor"),
        }
        let index = u32::from(rp.user_data) + dword - self.user_first();
        self.user_reads.insert(
            index,
            UserData {
                index,
                slot: rp.slot,
                root: rp.root,
                dword,
            },
        );
        Val::I32(self.user_at(index))
    }

    /// The user-data index that is dword 0 of the host's user data: 0, or
    /// 16 for a program with a spilled user-data table, whose parameters
    /// all sit at 16 and above. (The host's root signature has 64 dwords:
    /// a builder stage with constants up to index 45, eight root views,
    /// their biases and the memory directory would not fit with 16 dwords
    /// nothing reads in front.)
    fn user_first(&self) -> u32 {
        if crate::spill::is_spilled(self.x.native) {
            16
        } else {
            0
        }
    }

    /// A user-data dword no register of the console's holds: one the host
    /// computes when it binds (`root` says what, an `Other` code of
    /// `shader.rs`), placed after the layout's own dwords.
    fn host_word(&mut self, root: RootType, slot: u8, dword: u32) -> V {
        let known = self
            .user_reads
            .values()
            .find(|u| u.root == root && u.slot == slot && u.dword == dword)
            .map(|u| u.index);
        let index = match known {
            Some(index) => index,
            None => {
                let mut index = self.layout_words();
                while self.user_reads.contains_key(&index) {
                    index += 1;
                }
                self.user_reads.insert(
                    index,
                    UserData {
                        index,
                        slot,
                        root,
                        dword,
                    },
                );
                index
            }
        };
        self.user_at(index)
    }

    /// User-data dword `index`, loaded in the entry block.
    fn user_at(&mut self, index: u32) -> V {
        self.s.user_data = self.s.user_data.max(index + 1);
        let row = self.s.m.i32(index / 4);
        self.user_load(row, index % 4)
    }

    /// Column `col` of user-data row `row`, read in the entry block.
    fn user_load(&mut self, row: V, col: u32) -> V {
        let h = match self.user_data {
            Some(h) => h,
            None => {
                let h = self.s.user_data_handle();
                self.user_data = Some(h);
                h
            }
        };
        let entry = self.s.entry;
        let r = self.s.op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            self.s.t.cbuf_ret,
            59,
            &[h, row],
        );
        self.s.m.extract(entry, r, col)
    }

    /// The user-data dwords of the layout's parameters, from [`Self::user_first`].
    fn layout_words(&self) -> u32 {
        let layout = self.x.native.layout.iter().map(|e| u32::from(e.user_data) + e.sgprs);
        layout.max().unwrap_or(0).saturating_sub(self.user_first())
    }

    /// The word of the entry at dword `dword` of the view table of layout parameter `param`,
    /// from user data, for the entries loaded first while the layout's dwords and these stay
    /// below [`SLOT_WORDS_END`]; none past them (read from the list). The host's slot for
    /// it ([`super::shader::USER_VIEW_HOST_SLOT`]), with the byte of its bytes there for a raw
    /// view ([`Self::raw`], [`Self::view_at`]); of a raw view with room for one word alone,
    /// the list's word ([`super::shader::USER_VIEW_SLOT`], [`Self::in_heap`]).
    fn user_slot(&mut self, param: usize, dword: u32) -> Option<V> {
        let dword = dword / 8 * 8;
        let slot = self.x.native.layout.get(param)?.slot;
        let room = self.slot_words_end().saturating_sub(self.words_taken()) as usize;
        let x = self.x;
        let (words, demand) = (&self.slot_words, self.demand.get_or_insert_with(|| demand(x)));
        let new = |k| usize::from(!words.contains(&(slot, dword + k)));
        // (an offset word takes no room another entry's word would take)
        let unmet = demand.iter().filter(|&&(s, d)| (s, d) != (slot, dword) && !words.contains(&(s, d)) && !words.contains(&(s, d + 2)));
        if self.raw && new(0) + new(1) + unmet.count() > room {
            let word = self.user_word(param, dword + 2)?;
            self.listed_words.insert(word);
            return Some(word);
        }
        let word = self.user_word(param, dword)?;
        if self.raw {
            self.user_word(param, dword + 1)?;
        }
        self.s.in_heap.insert(word);
        self.user_words.insert(word, (param, dword));
        Some(word)
    }

    /// Of the slot `word` of [`Self::user_slot`] for a raw view, the byte at which the
    /// entry's bytes begin in the heap view where it is that view's, else 0
    /// ([`super::shader::USER_VIEW_AT`]).
    fn view_at(&mut self, word: V) -> Option<V> {
        let (param, dword) = *self.user_words.get(&word)?;
        let at = self.user_word(param, dword + 1);
        debug_assert!(at.is_some(), "a raw view's slot word without its offset word");
        at
    }

    /// The root dwords the layout's user data, the slot words and the root views of constants
    /// ([`Self::constant_view`], two each) take so far.
    fn words_taken(&self) -> u32 {
        self.layout_words() + self.slot_words.len() as u32 + 2 * self.constant_views.len() as u32
    }

    /// The user-data dwords past which the stage takes no more slot words ([`SLOT_WORDS_END`]).
    fn slot_words_end(&self) -> u32 {
        SLOT_WORDS_END[usize::from(self.s.threads.is_some() && self.s.mesh.is_none())]
    }

    /// [`Self::heap_index`] of a raw view's entry ([`Self::raw`]).
    fn raw_index(&mut self, load: Site, first: u8) -> Result<V, Why> {
        let was = std::mem::replace(&mut self.raw, true);
        let index = self.heap_index(load, first, false);
        self.raw = was;
        index
    }

    /// User-data word `dword` (see [`Self::slot_words`]) of the view table of layout parameter
    /// `param`. Word k is column k % 4 of a row placed when the program is lowered
    /// ([`Self::place_slot_words`]), until then a placeholder.
    fn user_word(&mut self, param: usize, dword: u32) -> Option<V> {
        let key = (self.x.native.layout.get(param)?.slot, dword);
        let k = match self.slot_words.iter().position(|w| *w == key) {
            Some(k) => k,
            None if self.words_taken() < self.slot_words_end() => {
                self.slot_words.push(key);
                self.slot_words.len() - 1
            }
            None => return None,
        };
        let row = self.s.m.i32(SLOT_ROWS + k as u32 / 4);
        Some(self.user_load(row, k as u32 % 4))
    }

    /// The root view of the constants of the fixed table entry loaded at `load` (its
    /// descriptor's dword `first` on), bound by the host at their first byte, so that a
    /// load keeps its immediate offset, the load reading below byte `end` of them; none for
    /// an entry the program picks, or past the budget of [`Self::user_slot`] (a root view
    /// takes two root dwords).
    fn constant_view(&mut self, load: Site, first: u8, end: u32) -> Option<V> {
        let a = *self.scalar.get(&load)?;
        let p = self.x.native.layout.get(a.param)?;
        if p.root != RootType::Table || a.dynamic.is_some() || self.x.res.waterfall.loads.contains(&load) {
            return None;
        }
        // (the driver makes a root view's descriptor of its address in some scalar steps: that
        // pays where it spares the adds of more than one load)
        let source = Source::Loaded { load, first };
        let loads = self.x.res.descriptors.iter().filter(|d| d.source == source);
        if loads.filter(|d| self.x.p.blocks[d.site.0].insts[d.site.1].name().starts_with("s_buffer_load")).count() < 2 {
            return None;
        }
        let key = (p.slot, (a.offset / 4 + u32::from(first)) / 8 * 8);
        let k = match self.constant_views.iter().position(|w| (w.0, w.1) == key) {
            Some(k) => {
                self.constant_views[k].2 = self.constant_views[k].2.max(end);
                k
            }
            None if self.constant_views.len() < usize::from(super::shader::CONSTANT_VIEWS)
                && self.words_taken() + 2 < self.slot_words_end() =>
            {
                self.constant_views.push((key.0, key.1, end));
                self.constant_views.len() - 1
            }
            None => return None,
        };
        Some(self.s.root_srv_handle(super::shader::SLOT_CONSTANT_VIEWS + k as u8))
    }

    /// Places the slot words ([`Self::user_slot`]) after every other user-data dword, from
    /// a multiple of 4: other dwords keep the places a replacement written for them reads.
    fn place_slot_words(&mut self) {
        if self.slot_words.is_empty() {
            return;
        }
        let last = self.user_reads.keys().next_back().map_or(0, |&i| i + 1);
        let base = self.layout_words().max(last).max(self.s.user_data).next_multiple_of(4);
        for (k, &(slot, dword)) in self.slot_words.iter().enumerate() {
            let index = base + k as u32;
            use super::shader::{USER_VIEW_AT, USER_VIEW_HOST_SLOT, USER_VIEW_SLOT};
            let kind = [USER_VIEW_HOST_SLOT, USER_VIEW_AT, USER_VIEW_SLOT][dword as usize % 8];
            let (root, dword) = (RootType::Other(kind), dword / 8 * 8);
            self.user_reads.insert(index, UserData { index, slot, root, dword });
        }
        for row in 0..(self.slot_words.len() as u32).div_ceil(4) {
            let (placeholder, placed) = (self.s.m.i32(SLOT_ROWS + row), self.s.m.i32(base / 4 + row));
            self.s.m.replace_const(placeholder, placed);
        }
        self.s.user_data = base + self.slot_words.len() as u32;
    }

    /// Whether some instruction computes with `v` (scalar or vector
    /// arithmetic), rather than only naming it in a descriptor operand,
    /// moving it (at most `depth` moves are followed) or comparing it: a
    /// waterfall loop keeps a descriptor's dwords per lane, reads the first
    /// lane's back and compares the lanes' with them.
    fn computed_with(&self, v: Value, depth: u32) -> bool {
        computed_with_readers(self.x.p, self.readers, v, depth)
    }

    /// The title address (low dword, bits from 32 up) of the buffer view
    /// whose descriptor the scalar load at `site` reads from the start of
    /// a table entry, as the host tells it when it binds (`shader.rs`
    /// `USER_VIEW_ADDRESS`); none for anything else. (The console's
    /// descriptor holds more in the second dword, the stride from bit 16
    /// up; code that takes the address masks those away.)
    fn view_address(&mut self, site: Site) -> Option<(V, V)> {
        use super::shader::USER_VIEW_ADDRESS;
        let a = self.scalar.get(&site).copied()?;
        let rp = *self.x.native.layout.get(a.param)?;
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return None;
        }
        let dword = a.offset / 4;
        let used = self
            .x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)?;
        if used.dwords != 4 || !matches!(used.kind, ResourceType::Srv | ResourceType::Uav) {
            return None;
        }
        let lo = self.host_word(RootType::Other(USER_VIEW_ADDRESS), rp.slot, dword);
        let hi = self.host_word(RootType::Other(USER_VIEW_ADDRESS + 1), rp.slot, dword);
        Some((lo, hi))
    }

    /// A structured SRV loaded only for its record count. Require an exact
    /// table entry and no consumers of the address or format words.
    fn counted_view(&self, site: Site, inst: &Inst, code: u8, count: u32) -> Option<&'a UsedResource> {
        if count != 4 {
            return None;
        }
        let live = |k| inst.write(Reg::S(code + k)).is_some_and(|v| {
            self.readers.insts.contains_key(&v) || self.readers.phis.contains_key(&v)
        });
        if !live(2) || live(0) || live(1) || live(3) {
            return None;
        }
        let a = self.scalar.get(&site)?;
        if a.dynamic.is_some() || a.offset % 4 != 0 {
            return None;
        }
        let src = Source::Loaded {
            load: site,
            first: 0,
        };
        self.used_kind(&src).filter(|u| {
            u.kind == ResourceType::Srv
                && u.dwords == 4
                && u.stride > 0
                && u.table_offset_dwords == a.offset / 4
        })
    }

    /// `lo`, `hi` plus the instruction's byte offset `off`, with the carry.
    fn address_plus(&mut self, lo: V, hi: V, off: i32) -> (V, V) {
        if off == 0 {
            return (lo, hi);
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let k = self.s.m.i32(off as u32);
        let sum = self.s.m.bin(c, Bin::Add, lo, k);
        // Up: a carry when the sum wrapped below `lo`. Down: a borrow when
        // it wrapped above.
        let wrapped = self
            .s
            .m
            .cmp(c, if off > 0 { pred::IULT } else { pred::IUGT }, sum, lo);
        let one = self.s.m.cast(c, Cast::ZExt, wrapped, i32t);
        let hi = self.s.m.bin(c, if off > 0 { Bin::Add } else { Bin::Sub }, hi, one);
        (sum, hi)
    }

    const MEMORY_PAGE_BYTES: u32 = 1 << 16;

    /// Title memory at the 40-bit address `lo`, `hi` (`shader.rs`
    /// `SLOT_MEMORY`): the handle of the raw view of the host copy holding
    /// it and the byte in that view. A page without a copy reads zeros
    /// (and drops writes) through the null view at the first slot, and its
    /// number is left for the host, for lanes that run (`guard`). Ends in a
    /// block of its own (`self.cur`), after the note.
    fn memory(&mut self, lo: V, hi: V, guard: Option<V>) -> (V, V) {
        use super::shader::{MEMORY_FAULTS, MEMORY_PAGES, SLOT_FAULTS, SLOT_MEMORY, USER_MEMORY_BASE};
        let c = self.cur;
        let i32t = self.s.t.i32;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k16, k8) = (k(self, 16), k(self, 0xFF));
        let low = self.s.m.bin(c, Bin::LShr, lo, k16);
        let high = self.s.m.bin(c, Bin::And, hi, k8);
        let high = self.s.m.bin(c, Bin::Shl, high, k16);
        let page = self.s.m.bin(c, Bin::Or, low, high);
        // Inside the directory whatever the address (lanes that do not run
        // compute one too); its last entry is never filled.
        let last = k(self, MEMORY_PAGES - 1);
        let page = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[page, last]);
        let k3 = k(self, 3);
        let at = self.s.m.bin(c, Bin::Shl, page, k3);
        let directory = self.s.root_srv_handle(SLOT_MEMORY);
        let (iu, align) = (self.s.m.undef(i32t), k(self, 4));
        let entry = self.raw_load(directory, at, 2);
        let (copy, start) = (self.s.m.extract(c, entry, 0), self.s.m.extract(c, entry, 1));
        // A page without a copy: its number, at a place by the number, for
        // lanes that run. Only those store: the faults are in the PC's
        // memory, and a store by every access (to the sink, dword 0, which
        // the host never reads) was a write over the bus for each node a
        // walk read. What the host reads (dwords 1 on) is the same.
        let zero = k(self, 0);
        let mut missing = self.s.m.cmp(c, pred::EQ, copy, zero);
        if let Some(g) = guard {
            missing = self.s.m.bin(c, Bin::And, missing, g);
        }
        let void = self.s.t.void;
        let mask = self.s.m.i8(1);
        let at = self.begin_guarded(Some(missing));
        // Compute the fault-ring slot (including the non-power-of-two URem)
        // only on the cold missing-page path, not on every global access.
        let fc = self.cur;
        let places = k(self, MEMORY_FAULTS - 1);
        let place = self.s.m.bin(fc, Bin::URem, page, places);
        let one = k(self, 1);
        let place = self.s.m.bin(fc, Bin::Add, place, one);
        let k2 = k(self, 2);
        let place = self.s.m.bin(fc, Bin::Shl, place, k2);
        let faults = self.s.root_uav_handle(SLOT_FAULTS);
        self.s.op(
            fc,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[faults, place, iu, page, iu, iu, iu, mask, align],
        );
        self.end_guarded(at, &[]);
        // Callers go on in the block after the store (`self.cur`).
        let c = self.cur;
        let base = self.host_word(RootType::Other(USER_MEMORY_BASE), 0, 0);
        let slot = self.s.m.bin(c, Bin::Add, base, copy);
        let h = self.s.heap_handle(c, slot, false, true, (11 | 0x1000, 0));
        let k64k = k(self, Self::MEMORY_PAGE_BYTES - 1);
        let within = self.s.m.bin(c, Bin::And, lo, k64k);
        let byte = self.s.m.bin(c, Bin::Add, start, within);
        (h, byte)
    }

    /// Accesses a group of one to five aligned dwords. DXIL needs a
    /// constant component mask, so give each possible split its own pair
    /// of RAW operations. Only the crossing path looks up a second page.
    fn memory_group(
        &mut self,
        lo: V,
        hi: V,
        guard: Option<V>,
        count: u8,
        mut access: impl FnMut(&mut Self, V, V, std::ops::Range<u8>) -> Vec<V>,
    ) -> Vec<V> {
        let (handle, byte) = self.memory(lo, hi, guard);
        if count == 1 {
            return access(self, handle, byte, 0..count);
        }

        let c = self.cur;
        let page_mask = self.s.m.i32(Self::MEMORY_PAGE_BYTES - 1);
        let within = self.s.m.bin(c, Bin::And, lo, page_mask);
        let fast = self.s.m.new_block();
        let split = self.s.m.new_block();
        let join = self.s.m.new_block();
        let last_start = self.s.m.i32(Self::MEMORY_PAGE_BYTES - 4 * u32::from(count));
        let fits = self.s.m.cmp(c, pred::IULE, within, last_start);
        self.s.m.terminate(c, Term::CondBr(fits, fast, split));

        self.cur = fast;
        let words = access(self, handle, byte, 0..count);
        let mut paths = vec![(self.cur, words)];
        self.s.m.terminate(self.cur, Term::Br(join));

        self.cur = split;
        // The last dword is on the second page. Keep the high word from
        // the full addition and clear the offset to address its start.
        let (last_lo, next_hi) = self.address_plus(lo, hi, 4 * i32::from(count - 1));
        let page_start = self.s.m.i32(!(Self::MEMORY_PAGE_BYTES - 1));
        let next_lo = self.s.m.bin(self.cur, Bin::And, last_lo, page_start);
        let (next_handle, next_byte) = self.memory(next_lo, next_hi, guard);

        for first in (1..count).rev() {
            let next_case = if first > 1 {
                let c = self.cur;
                let last_start = self.s.m.i32(Self::MEMORY_PAGE_BYTES - 4 * u32::from(first));
                let fits = self.s.m.cmp(c, pred::IULE, within, last_start);
                let here = self.s.m.new_block();
                let next_case = self.s.m.new_block();
                self.s.m.terminate(c, Term::CondBr(fits, here, next_case));
                self.cur = here;
                Some(next_case)
            } else {
                None
            };
            let mut words = access(self, handle, byte, 0..first);
            words.extend(access(self, next_handle, next_byte, first..count));
            paths.push((self.cur, words));
            self.s.m.terminate(self.cur, Term::Br(join));
            if let Some(next_case) = next_case {
                self.cur = next_case;
            }
        }

        self.cur = join;
        (0..paths[0].1.len())
            .map(|k| {
                let result = self.s.m.phi(join, self.s.t.i32);
                self.s.m.set_phi(
                    result,
                    paths.iter().map(|(block, words)| (words[k], *block)).collect(),
                );
                result
            })
            .collect()
    }

    fn memory_load(&mut self, lo: V, hi: V, guard: Option<V>, count: u8) -> Vec<V> {
        self.memory_group(lo, hi, guard, count, |l, handle, byte, words| {
            l.raw_load_dwords(handle, byte, u32::from(words.end - words.start), None)
        })
    }

    /// `global_load_*`, `global_store_*` and `global_atomic_*` on title
    /// memory by address (`resource::MEMORY`): the address is the VGPR
    /// pair, each lane its own.
    fn memory_flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            offset,
            lds,
            cache,
        } = &inst.fields
        else {
            unreachable!()
        };
        if *lds || !matches!(saddr, None | Some(Operand::Scalar { code: NULL, .. })) {
            return Err("a global address with a scalar base");
        }
        let Some(Operand::Vector { reg: areg, .. }) = *addr else {
            return Err("a global address not in VGPRs");
        };
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::V(areg + k)).ok_or("a global address")?;
            l.i32_of(v)
        };
        let (lo, hi) = (word(self, 0)?, word(self, 1)?);
        let (lo, hi) = self.address_plus(lo, hi, i32::from(*offset));
        let guard = self.guard(b, i)?;
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let iu = self.s.m.undef(i32t);
        let align = self.s.m.i32(4);
        let name = inst.name();
        let count = |rest: &str| match rest {
            "dword" => Ok(1u8),
            "dwordx2" => Ok(2),
            "dwordx3" => Ok(3),
            "dwordx4" => Ok(4),
            _ => Err(name),
        };
        if let Some(rest) = name.strip_prefix("global_load_") {
            let n = count(rest)?;
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err("a global load result");
            };
            let words = self.unaligned_words(lo, u32::from(n), |l, lo, n| l.memory_load(lo, hi, guard, n as u8));
            for (k, x) in (0..n).zip(words) {
                self.write(inst, Reg::V(reg + k), x, guard);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("global_store_") {
            let n = count(rest)?;
            let d = data.as_ref().ok_or("global store data")?;
            let vals = self.vgprs(inst, d, n)?;
            let at = self.begin_guarded(guard);
            self.memory_group(lo, hi, None, n, |l, handle, byte, words| {
                let mask = l.s.m.i8((1u8 << (words.end - words.start)) - 1);
                let mut args = vec![handle, byte, iu];
                args.extend(&vals[usize::from(words.start)..usize::from(words.end)]);
                args.resize(3 + 4, iu);
                args.extend([mask, align]);
                l.s.op(l.cur, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
                Vec::new()
            });
            self.end_guarded(at, &[]);
            return Ok(());
        }
        let Some(op) = name.strip_prefix("global_atomic_") else {
            return Err(name);
        };
        let d = data.as_ref().ok_or("global atomic data")?;
        let v = self.vgprs(inst, d, 1)?[0];
        // With `glc` the value from before comes back, in the result
        // register the instruction names.
        let back = match (*dst, cache.glc) {
            (Some(Operand::Vector { reg, .. }), true) => Some(reg),
            _ => None,
        };
        let old = match back.and_then(|reg| inst.read(Reg::V(reg))) {
            Some(x) => self.i32_of(x)?,
            None => self.s.m.i32(0),
        };
        let (h, byte) = self.memory(lo, hi, guard);
        let c = self.cur;
        // DXIL's atomic operations: add 0, and 1, or 2, xor 3, signed
        // minimum 4 and maximum 5, unsigned 6 and 7, exchange 8.
        let simple = match op {
            "add" => Some((0, v)),
            "sub" => {
                let zero = self.s.m.i32(0);
                Some((0, self.s.m.bin(c, Bin::Sub, zero, v)))
            }
            "and" => Some((1, v)),
            "or" => Some((2, v)),
            "xor" => Some((3, v)),
            "smin" => Some((4, v)),
            "smax" => Some((5, v)),
            "umin" => Some((6, v)),
            "umax" => Some((7, v)),
            "swap" => Some((8, v)),
            "fmin" | "fmax" => None,
            _ => return Err(name),
        };
        let at = self.begin_guarded(guard);
        let was = match simple {
            Some((code, x)) => {
                let code = self.s.m.i32(code);
                self.s.op(
                    self.cur,
                    "atomicBinOp.i32",
                    Attr::NoUnwind,
                    i32t,
                    78,
                    &[h, code, byte, iu, iu, x],
                )
            }
            None => {
                // A float minimum or maximum has no atomic operation on
                // the host: the dword is exchanged for the smaller (larger)
                // of itself and the value until no other thread got in
                // between. Each failed pass means another one's succeeded;
                // the limit only keeps a broken card from hanging.
                let head = self.cur;
                let first = self.raw_load_dword(h, byte);
                let (pass, done) = (self.s.m.new_block(), self.s.m.new_block());
                self.s.m.terminate(head, Term::Br(pass));
                self.cur = pass;
                let seen = self.s.m.phi(pass, i32t);
                let n = self.s.m.phi(pass, i32t);
                let (f32t, fv) = (self.s.t.f32, self.as_float(v));
                let fseen = self.as_float(seen);
                // `dx.op.binary`: FMax 35, FMin 36.
                let pick = if op == "fmin" { 36 } else { 35 };
                let wanted = self
                    .s
                    .op(pass, "binary.f32", Attr::ReadNone, f32t, pick, &[fseen, fv]);
                let wanted = self.as_int(wanted);
                let found = self.s.op(
                    pass,
                    "atomicCompareExchange.i32",
                    Attr::NoUnwind,
                    i32t,
                    79,
                    &[h, byte, iu, iu, seen, wanted],
                );
                let one = self.s.m.i32(1);
                let n1 = self.s.m.bin(pass, Bin::Add, n, one);
                let lost = self.s.m.cmp(pass, pred::NE, found, seen);
                let limit = self.s.m.i32(1 << 16);
                let more = self.s.m.cmp(pass, pred::IULT, n1, limit);
                let again = self.s.m.bin(pass, Bin::And, lost, more);
                self.s.m.terminate(pass, Term::CondBr(again, pass, done));
                let zero = self.s.m.i32(0);
                self.s.m.set_phi(seen, vec![(first, head), (found, pass)]);
                self.s.m.set_phi(n, vec![(zero, head), (n1, pass)]);
                self.cur = done;
                found
            }
        };
        let was = self.end_guarded(at, &[(was, old)])[0];
        if let Some(reg) = back {
            self.write(inst, Reg::V(reg), was, None);
        }
        Ok(())
    }

    /// `s_load_dword*` from title memory by address (`resource::MEMORY`):
    /// the SGPR pair plus the instruction's offsets.
    fn memory_smem(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            base: Operand::Scalar { code: base, .. },
            offset,
            soffset,
            ..
        } = inst.fields
        else {
            return Err("a scalar load from memory");
        };
        let count = match inst.name().strip_prefix("s_load_dword") {
            Some("") => 1u8,
            Some("x2") => 2,
            Some("x4") => 4,
            Some("x8") => 8,
            Some("x16") => 16,
            _ => return Err("a scalar memory access by address"),
        };
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::S(base + k)).ok_or("an address not in SGPRs")?;
            l.i32_of(v)
        };
        let (mut lo, mut hi) = (word(self, 0)?, word(self, 1)?);
        let c = self.cur;
        let i32t = self.s.t.i32;
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            // An offset register counts up from the address.
            let so = self.operand(inst, &soffset)?;
            let sum = self.s.m.bin(c, Bin::Add, lo, so);
            let carry = self.s.m.cmp(c, pred::IULT, sum, lo);
            let carry = self.s.m.cast(c, Cast::ZExt, carry, i32t);
            hi = self.s.m.bin(c, Bin::Add, hi, carry);
            lo = sum;
        }
        for first in (0..count).step_by(4) {
            let n = (count - first).min(4);
            let (lo, hi) = self.address_plus(lo, hi, offset + 4 * i32::from(first));
            let words = self.memory_load(lo, hi, None, n);
            for (k, x) in (0..n).zip(words) {
                self.write(inst, Reg::S(code + first + k), x, None);
            }
        }
        Ok(())
    }

    /// A dword of a lane mask as a number: the ballot of the lanes' bits,
    /// taken in the block that writes the mask (see [`MaskData`]).
    fn mask_dword(&mut self, v: Value) -> Result<V, Why> {
        let (lo, high) = match self.x.st.highs.get(&v) {
            Some(&lo) => (lo, true),
            None => (v, false),
        };
        let &m = self.x.st.masks.get(&lo).ok_or(LANE_MASK)?;
        // A mask that holds lanes outside EXEC where it is written (the complement of one,
        // say) is the ballot of the lanes that are there: all of them, where two exchanging
        // host waves know every lane runs that block.
        let made = self.def_block.get(&lo).copied();
        let whole = self.exchange.is_some() && !self.local && made.is_none_or(|b| self.all_lanes(b));
        if !self.x.st.active.contains(&lo) && !whole {
            if self.exchange.is_some() && !self.local {
                need(made.unwrap_or(0));
            }
            return Err(MASK_ELSEWHERE);
        }
        let (x, y) = match self.ballots.get(&lo) {
            Some(&xy) => xy,
            None => {
                let at = match self.def_block.get(&lo) {
                    // Program inputs (EXEC on entry).
                    None => self.s.entry,
                    Some(&b) if b == self.cur_ir => self.cur,
                    Some(&b) => self.tail[b].ok_or("a lane mask written after its use")?,
                };
                if !self.balloting.insert(lo) {
                    return Err("a lane mask whose lanes depend on its own value");
                }
                let bit = self.boolean(m, at);
                self.balloting.remove(&lo);
                let mut xy = self.ballot(at, bit?);
                if self.exchange.is_some() {
                    // a host wave's ballot is its half's 32 bits: the halves exchange them
                    let b = self.def_block.get(&lo).copied();
                    if self.local {
                        if !self.local_ok && !self.local_any {
                            return Err("a lane mask read as data in a half-wave");
                        }
                    } else if !self.exchange.as_ref().is_some_and(|e| e.1) && !b.is_none_or(|b| self.all_lanes(b)) {
                        // (a group of 32 or fewer has no other half to exchange with)
                        need(b.unwrap_or(0));
                        return Err("a lane mask exchanged where not every lane runs");
                    }
                    xy = self.exchange_halves(at, xy.0);
                }
                self.ballots.insert(lo, xy);
                xy
            }
        };
        Ok(if high { y } else { x })
    }

    // ---- operands ----

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Result<V, Why> {
        match *op {
            Operand::Scalar { code: NULL, .. } => Ok(self.s.m.i32(0)),
            Operand::Scalar { code, .. } => {
                let v = inst.read(Reg::S(code)).ok_or("an unread operand")?;
                self.i32_of(v)
            }
            Operand::Vector { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread operand")?;
                self.i32_of(v)
            }
            Operand::Const(c) => crate::resource::inline(c)
                .map(|x| self.s.m.i32(x))
                .ok_or("a special operand (vccz, execz, scc, lds_direct)"),
            Operand::Literal(x) => Ok(self.s.m.i32(x)),
            Operand::Attr { .. } => Err("an attribute operand"),
        }
    }

    /// An operand read as f16 data: GFX10 puts an inline f16 constant in
    /// the low half of the operand (upstream PR #637, checked there against
    /// the instruction encodings; the half-and-half reading taken from PR
    /// #458 gave the high half the constant too).
    fn f16_operand(&mut self, inst: &Inst, op: &Operand) -> Result<V, Why> {
        match *op {
            Operand::Const(c @ 240..=248) => Ok(self.s.m.i32(inline_f16(c))),
            _ => self.operand(inst, op),
        }
    }

    fn as_float(&mut self, x: V) -> V {
        self.s.m.cast(self.cur, Cast::Bitcast, x, self.s.t.f32)
    }

    fn as_int(&mut self, f: V) -> V {
        self.s.m.cast(self.cur, Cast::Bitcast, f, self.s.t.i32)
    }

    /// The SDWA operand selection of source `k`: a byte or word of the
    /// dword, zero- or sign-extended (none: the whole dword).
    fn sdwa_src(inst: &Inst, k: usize) -> Option<(u8, bool)> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let s = v.sdwa?;
        let sel = *s.src_sel.get(k)?;
        let sext = s.sext >> k & 1 != 0;
        (sel < 6).then_some((sel, sext))
    }

    /// Bits `sel` (0-3 a byte, 4-5 a word) of `x`, extended.
    fn select_bits(&mut self, x: V, sel: u8, sext: bool) -> V {
        let c = self.cur;
        let (width, at) = if sel < 4 {
            (8, 8 * sel)
        } else {
            (16, 16 * (sel - 4))
        };
        let left = self.s.m.i32(u32::from(32 - width - at));
        let t = self.s.m.bin(c, Bin::Shl, x, left);
        let right = self.s.m.i32(32 - u32::from(width));
        let op = if sext { Bin::AShr } else { Bin::LShr };
        self.s.m.bin(c, op, t, right)
    }

    /// A float source with its abs/neg modifiers.
    fn fsrc(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let selected = Self::sdwa_src(inst, k);
        let mut f = match op {
            _ if selected.is_some() => {
                let (sel, sext) = selected.expect("checked");
                let x = self.operand(inst, &op)?;
                let x = self.select_bits(x, sel, sext);
                self.as_float(x)
            }
            _ if k == 0 && self.src0.is_some() => {
                let x = self.src0.expect("checked");
                self.as_float(x)
            }
            Operand::Vector { reg, .. } | Operand::Scalar { code: reg, .. }
                if !matches!(op, Operand::Scalar { code: NULL, .. }) =>
            {
                let r = if matches!(op, Operand::Vector { .. }) {
                    Reg::V(reg)
                } else {
                    Reg::S(reg)
                };
                let val = inst.read(r).ok_or("an unread operand")?;
                match self.floats.get(&val) {
                    Some(&f) => f,
                    None => {
                        let x = self.i32_of(val)?;
                        self.as_float(x)
                    }
                }
            }
            _ => {
                let x = self.operand(inst, &op)?;
                self.as_float(x)
            }
        };
        if v.abs >> k & 1 != 0 {
            f = self.unary(6, f);
        }
        if v.neg >> k & 1 != 0 {
            let z = self.s.m.f32(0x8000_0000);
            f = self.s.m.bin(self.cur, Bin::Sub, z, f);
        }
        Ok(f)
    }

    fn src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 {
            return Err("integer operand modifiers");
        }
        match self.src0 {
            Some(x) if k == 0 => Ok(x),
            _ => {
                let x = self.operand(inst, &op)?;
                Ok(match Self::sdwa_src(inst, k) {
                    Some((sel, sext)) => self.select_bits(x, sel, sext),
                    None => x,
                })
            }
        }
    }

    fn unary(&mut self, op: u32, f: V) -> V {
        let ty = self.s.m.type_of(f);
        let name = if ty == self.s.t.f32 { "unary.f32" } else { "unary.f16" };
        self.s.op(self.cur, name, Attr::ReadNone, ty, op, &[f])
    }

    fn ibinary(&mut self, op: u32, a: V, b: V) -> V {
        self.s.op(
            self.cur,
            "binary.i32",
            Attr::ReadNone,
            self.s.t.i32,
            op,
            &[a, b],
        )
    }

    fn binary(&mut self, op: u32, a: V, b: V) -> V {
        let ty = self.s.m.type_of(a);
        let name = if ty == self.s.t.f32 { "binary.f32" } else { "binary.f16" };
        self.s.op(self.cur, name, Attr::ReadNone, ty, op, &[a, b])
    }

    /// The hardware's maximum (`max`) or minimum of two floats, as DXIL's FMax/FMin: the
    /// other operand against a NaN. Of a +0 and a -0 the hardware gives the greater or
    /// lesser (RDNA2 ISA, `v_max_f32`), as an AMD host does with its own instruction; DXIL
    /// lets a host give either zero there, and WARP gives the second.
    fn max_min(&mut self, max: bool, a: V, b: V) -> V {
        self.binary(if max { 35 } else { 36 }, a, b)
    }

    // Native AMD can split DXIL FMad even with dx.precise. Keep the
    // product and sum wide until the guest instruction rounds to f32.
    // Widen the guest FMAs through the final projection. Even one ULP
    // in clip position can change which pixels the star covers.
    fn guest_mad(&mut self, offset: usize, a: V, b: V, c: V) -> V {
        let rules = super::by_hash::current_lowering();
        // PreSkinSimGuides and PreSkinSimNodes form two XYZ vectors from the weighted matrices.
        // Native Windows can split the middle term of each dot product.
        // Keep it fused before the final subtraction amplifies the difference.
        if self.pose_terms.is_some_and(|sites| sites.contains(&offset)) {
            return self.wide_mad(a, b, c);
        }
        // Mixed fusion in the vertex decode and transforms shifts clip
        // position and the previous frame projection. Only two variants also need a row
        // of the previous frame matrix for the software rasterizer.
        if rules.mesh_projection.contains(&offset) {
            return self.wide_mad(a, b, c);
        }
        // All three initial coordinates feed the mirror projection. Leaving
        // 0x274 split changed both projected components on input 44.
        if rules.mirror_frame && matches!(offset,
            0x274 | 0x280 | 0x288 | 0x754 | 0x758 | 0x764 | 0x768 | 0x7a8 | 0x7ac | 0x7d0..=0x7ec) {
            return self.wide_mad(a, b, c);
        }
        // A one-ULP coordinate change before WaterSim hashes the
        // particle position can change the integer seed at byte 32.
        let position = self.seed_inputs.contains(&offset);
        // A split rotation changes particle lengths at byte 48.
        // The tree velocity shader packs the resulting tangent frame.
        if ((rules.star_hash && offset <= 0x2e0) || position || rules.dynamic_particle || rules.skin_roots) && !under_wine()
        {
            return self.wide_mad(a, b, c);
        }
        self.fmad(a, b, c)
    }

    fn wide_mad(&mut self, a: V, b: V, c: V) -> V {
        self.s.flags |= flags::DOUBLES;
        let double = self.s.m.double();
        let [x, y, z] = [a, b, c].map(|v| self.s.m.cast(self.cur, Cast::FpExt, v, double));
        // The product of two f32 operands fits exactly in f64. Fma
        // preserves the rounded sum for skin, star, mirror and mesh transforms
        // while saving one double operation per guest multiply-add.
        let rules = super::by_hash::current_lowering();
        let r = if (rules.skin_roots || rules.star_hash || rules.mirror_frame || self.pose_terms.is_some() || !rules.mesh_projection.is_empty()) && !under_wine() {
            self.s.op(self.cur, "tertiary.f64", Attr::ReadNone, double, 47, &[x, y, z])
        } else {
            let p = self.s.m.bin(self.cur, Bin::Mul, x, y);
            self.s.m.bin(self.cur, Bin::Add, p, z)
        };
        self.s.m.cast(self.cur, Cast::FpTrunc, r, self.s.t.f32)
    }

    // One Newton step for either 1/a or 1/sqrt(a). Use the native
    // estimate when the residual is undefined, e.g. zero or infinity.
    fn wide_inverse(&mut self, a: V, r: V, sqrt: bool) -> V {
        let c = self.cur;
        self.s.flags |= flags::DOUBLES;
        let double = self.s.m.double();
        let one = self.s.m.f64(1.0f64.to_bits());
        let [a, x] = [a, r].map(|v| self.s.m.cast(c, Cast::FpExt, v, double));
        let result = if matches!(super::by_hash::current_lowering().transform_scale, Some(super::by_hash::TransformScale::Octa { .. })) {
            // Fuse the Newton residual and update on the tile projection.
            // Both estimates can affect which texture the next stage reads.
            let zero = self.s.m.f64(0);
            let neg_a = self.s.m.bin(c, Bin::Sub, zero, a);
            let factor = if sqrt { self.s.m.bin(c, Bin::Mul, neg_a, x) } else { neg_a };
            let error = self.s.op(c, "tertiary.f64", Attr::ReadNone, double, 47, &[factor, x, one]);
            let scale = if sqrt {
                let half = self.s.m.f64(0.5f64.to_bits());
                self.s.m.bin(c, Bin::Mul, half, x)
            } else { x };
            self.s.op(c, "tertiary.f64", Attr::ReadNone, double, 47, &[scale, error, x])
        } else {
            let ax = self.s.m.bin(c, Bin::Mul, a, x);
            let product = if sqrt { self.s.m.bin(c, Bin::Mul, ax, x) } else { ax };
            let mut error = self.s.m.bin(c, Bin::Sub, one, product);
            if sqrt {
                let half = self.s.m.f64(0.5f64.to_bits());
                error = self.s.m.bin(c, Bin::Mul, half, error);
            }
            let delta = self.s.m.bin(c, Bin::Mul, x, error);
            self.s.m.bin(c, Bin::Add, x, delta)
        };
        let result = self.s.m.cast(c, Cast::FpTrunc, result, self.s.t.f32);
        let valid = self.s.m.cmp(c, pred::OEQ, result, result);
        self.s.m.select(c, valid, result, r)
    }

    // WaterSim hashes positions after subtracting two powers. Keep the
    // console's separate f32 rounding of log2 and exp2 at each power.
    // Approximate base + linear*x + x*x*P(x) by Horner evaluation.
    // P interpolates the remainder after removing the constant and linear
    // terms and dividing by x^2, at Chebyshev roots on the intervals below.
    // Extend the final terms to double. Histogram bin centers need
    // two extra terms to preserve the last bit of the exposure scale.
    // The packed probe index is also sensitive to one float step.
    fn water_curve(&mut self, x: V, base: V, log: bool) -> V {
        let c = self.cur;
        let (linear, coeff): (f64, &[f64]) = if log {
            // log2(1 + x), 1/sqrt(2) <= 1 + x <= sqrt(2).
            (std::f64::consts::LOG2_E, &[
                -0.7213475205087729, 0.48089835109370777, -0.3606737269392153,
                0.2885381588778663, -0.24045144082450523, 0.2061490718604866,
                -0.18031147154377578, 0.15910622911671907, -0.14334822170465625,
                0.1431713146354548, -0.14097219618184637, 0.07780640492766791,
            ])
        } else {
            // exp2(x), -0.5 <= x <= 0.5.
            (std::f64::consts::LN_2, &[
                0.24022650695910067, 0.05550410883909695, 0.00961812911970721,
                0.0013333502386072558, 0.0001540349175134078, 1.529732378559499e-05,
                1.3246388123531818e-06,
            ])
        };
        let rules = super::by_hash::current_lowering();
        // On wave32 Wine, compensate the linear term in f32. Extending
        // it to double here increased block compression time by half.
        let probe_log = log && rules.probe_endpoints.is_some() && under_wine() && host_uses_wave32();
        let high = if rules.histogram_luminance || (rules.probe_endpoints.is_some() && !probe_log) {
            3
        } else if rules.water_seed.is_some() && !log {
            // A one-ULP exp2 error can change the quantized position hash.
            // Keep the quadratic term wide as well as the linear term.
            2
        } else { 1 };
        let (leading, rest) = coeff.split_at(high);
        let (last, terms) = rest.split_last().unwrap();
        let mut p = self.s.m.f32((*last as f32).to_bits());
        for &k in terms.iter().rev() {
            let v = self.s.m.f32((k as f32).to_bits());
            p = self.fmad(x, p, v);
        }
        if probe_log || (rules.srgb_round_trip.is_some() && !rules.wet_decal && !rules.dust_skin)
            || (log && (rules.deferred_srgb.is_some() || rules.color_logs.is_some() || rules.aces_transform.is_some()))
        {
            // Split the linear coefficient so its rounding error
            // stays in the tail for both log2 and exp2.
            let k = self.s.m.f32((leading[0] as f32).to_bits());
            p = self.fmad(x, p, k);
            let low = self.s.m.f32(((linear - linear as f32 as f64) as f32).to_bits());
            let high = self.s.m.f32((linear as f32).to_bits());
            let head = self.fmad(x, high, base);
            let rem = self.s.m.bin(c, Bin::Sub, base, head);
            let err = self.fmad(x, high, rem);
            // Keeping only the rounded quadratic coefficient biases the
            // log of darker material colors upward. Fold its residual
            // into the linear correction before evaluating the tail.
            let low = if log && rules.color_logs.is_some() {
                let residual = leading[0] - leading[0] as f32 as f64;
                let correction = self.s.m.f32((residual as f32).to_bits());
                self.fmad(x, correction, low)
            } else { low };
            let tail = self.fmad(x, p, low);
            let tail = self.fmad(x, tail, err);
            return self.s.m.bin(c, Bin::Add, head, tail);
        }
        self.s.flags |= flags::DOUBLES;
        let double = self.s.m.double();
        let x = self.s.m.cast(c, Cast::FpExt, x, double);
        let base = self.s.m.cast(c, Cast::FpExt, base, double);
        let mut p = self.s.m.cast(c, Cast::FpExt, p, double);
        for k in leading.iter().rev().copied().chain([linear]) {
            let v = self.s.m.f64(k.to_bits());
            let t = self.s.m.bin(c, Bin::Mul, x, p);
            p = self.s.m.bin(c, Bin::Add, t, v);
        }
        let t = self.s.m.bin(c, Bin::Mul, x, p);
        let y = self.s.m.bin(c, Bin::Add, t, base);
        self.s.m.cast(c, Cast::FpTrunc, y, self.s.t.f32)
    }

    // Fold sine and cosine to sin(2*pi*x) for |x| <= 1/4. The first omitted Taylor term
    // is below 5e-14. Round only after evaluating the polynomial.
    fn sine_in_turns(&mut self, x: V, cosine: bool) -> V {
        // (-1)^i * (2*pi)^(2i+1) / (2i+1)!
        const COEFF: [f64; 9] = [
            std::f64::consts::TAU,
            -41.341702240399755,
            81.60524927607504,
            -76.70585975306136,
            42.058693944897634,
            -15.094642576822984,
            3.8199525848482803,
            -0.7181223017785001,
            0.10422916220813978,
        ];
        let c = self.cur;
        self.s.flags |= flags::DOUBLES;
        let double = self.s.m.double();
        let x = self.s.m.cast(c, Cast::FpExt, x, double);
        let x = if cosine {
            // Subtract before rounding so small fractions of a turn survive.
            let quarter = self.s.m.f64(0.25f64.to_bits());
            self.s.m.bin(c, Bin::Sub, quarter, x)
        } else { x };
        let z = self.s.m.bin(c, Bin::Mul, x, x);
        let mut p = self.s.m.f64(COEFF[8].to_bits());
        for k in COEFF[..8].iter().rev() {
            let product = self.s.m.bin(c, Bin::Mul, p, z);
            let k = self.s.m.f64(k.to_bits());
            p = self.s.m.bin(c, Bin::Add, product, k);
        }
        let y = self.s.m.bin(c, Bin::Mul, p, x);
        self.s.m.cast(c, Cast::FpTrunc, y, self.s.t.f32)
    }

    fn fmad(&mut self, a: V, b: V, c: V) -> V {
        let ty = self.s.m.type_of(a);
        let name = if ty == self.s.t.f32 { "tertiary.f32" } else { "tertiary.f16" };
        self.s.op(self.cur, name, Attr::ReadNone, ty, 46, &[a, b, c])
    }

    // A half4 tensor row can feed another pass. Truncating intermediate
    // roots twice can lose two half ULPs. Half exponentials also show a
    // systematic downward bias in sigmoid activations. Keep ordinary RTZ conversions
    // elsewhere, including when the console explicitly requests them.
    fn round_half_rows(&self) -> bool {
        self.mode16 == Some(0) && *self.half_rows.get_or_init(|| {
            self.x.native.stage == HwStage::Cs && host_uses_wave32() && under_wine()
                && crate::native::half_row_math(self.x.p.blocks.iter().flat_map(|b| &b.insts).map(Inst::name))
        })
    }

    /// Whether `inst` is computed in the host's own 16-bit floats: min/max/med3,
    /// rounding ops, sums, products, fused multiply-adds, and transcendentals
    /// (`rcp`, `rsq`, `sqrt`, `exp`, `log`) of halves (packed ones too), which the
    /// AMD driver compiles to the console's native f16 instructions. Operations that
    /// round skip native f16 when MODE rounds toward zero or `omod != 0`; min/max/med3
    /// and explicit rounding ops do not depend on `mode16`. `sin_f16`, `cos_f16`, and
    /// `fract_f16` stay in f32.
    fn native16(&self, inst: &Inst) -> bool {
        let Fields::Valu(v) = &inst.fields else {
            return false;
        };
        if v.omod != 0 {
            return false;
        }
        let op = inst.name().trim_start_matches("v_").trim_start_matches("pk_");
        if matches!(op, "sqrt_f16" | "rcp_f16" | "exp_f16") && self.round_half_rows() {
            return false;
        }
        let exact = matches!(
            op,
            "min_f16"
                | "max_f16"
                | "min3_f16"
                | "max3_f16"
                | "med3_f16"
                | "floor_f16"
                | "ceil_f16"
                | "trunc_f16"
                | "rndne_f16"
        );
        let rounded = matches!(
            op,
            "add_f16"
                | "sub_f16"
                | "subrev_f16"
                | "mul_f16"
                | "fma_f16"
                | "fmac_f16"
                | "rcp_f16"
                | "rsq_f16"
                | "sqrt_f16"
                | "exp_f16"
                | "log_f16"
        );
        exact || (rounded && self.mode16 != Some(3))
    }

    /// The 16-bit float in the low bits of `h` (the rest 0) as a value to compute with: a
    /// `half` of the host's (`native`) or, exactly, an f32.
    fn half_value(&mut self, h: V, native: bool) -> V {
        let c = self.cur;
        if !native {
            return self.s.op(c, "legacyF16ToF32", Attr::ReadNone, self.s.t.f32, 131, &[h]);
        }
        let (i16t, half) = (self.s.m.int(16), self.s.m.half());
        let h = self.s.m.cast(c, Cast::Trunc, h, i16t);
        self.s.m.cast(c, Cast::Bitcast, h, half)
    }

    /// `f` narrowed to an f16 in the low bits: a `half` the host computed
    /// ([`Self::native16`]) is rounded already, an f32 goes toward zero by the host's own
    /// conversion ([`Self::f16_bits`]) whichever way MODE rounds. The console rounds to
    /// nearest even there; the host's conversion truncates, and nearest even made on the
    /// bits took about thirteen AMD instructions a site to its one: a result may be one
    /// unit in the last place of the half nearer zero than the console's.
    fn f16_narrow(&mut self, f: V) -> V {
        if self.s.m.type_of(f) != self.s.t.f32 {
            let i16t = self.s.m.int(16);
            let h = self.s.m.cast(self.cur, Cast::Bitcast, f, i16t);
            return self.s.m.cast(self.cur, Cast::ZExt, h, self.s.t.i32);
        }
        self.f16_bits(f)
    }

    /// Make truncation visible when the driver folds a half round trip into
    /// the next operation. Keep ten fraction bits before narrowing to half.
    fn truncate_half_mantissa(&mut self, f: V) -> V {
        let bits = self.as_int(f);
        let keep = self.s.m.i32(0xffff_e000);
        let bits = self.s.m.bin(self.cur, Bin::And, bits, keep);
        self.as_float(bits)
    }

    /// `f` as an f16 in the low bits, toward zero: DXIL `legacyF32ToF16` (an overflow is
    /// the largest half, `0x7BFF`).
    fn f16_bits(&mut self, f: V) -> V {
        // On NVIDIA under Wine vertex and mesh arithmetic can keep the entire
        // f32 mantissa through a narrow/widen pair. Make RTZ explicit
        // for all finite inputs. The native conversion can round
        // finite overflow to infinity. Saturate the magnitude before
        // restoring the sign, leaving infinities and NaNs
        // to the native conversion.
        if !(under_wine() && host_uses_wave32()
            && matches!(&self.x.native.io, StageIo::Vs { .. } | StageIo::Ms(_)))
        {
            return self.s.op(self.cur, "legacyF32ToF16", Attr::ReadNone, self.s.t.i32, 130, &[f]);
        }
        let x = self.as_int(f);
        let c = self.cur;
        let sign = self.s.m.i32(0x8000);
        let mag = self.s.m.i32(0x7fff_ffff);
        let a = self.s.m.bin(c, Bin::And, x, mag);
        let h = self.s.m.i32(16);
        let bits = self.s.m.bin(c, Bin::LShr, x, h);
        let sign = self.s.m.bin(c, Bin::And, bits, sign);
        let normal = self.s.m.i32(0x3880_0000);
        let small = self.s.m.cmp(c, pred::IULT, a, normal);
        // Drop 13 mantissa bits and change the exponent bias from 127 to 15.
        let h = self.s.m.i32(13);
        let bits = self.s.m.bin(c, Bin::LShr, a, h);
        let bias = self.s.m.i32(0x1_c000);
        let exp = self.s.m.bin(c, Bin::Sub, bits, bias);
        let max = self.s.m.i32(0x7bff);
        let half = self.s.op(c, "binary.i32", Attr::ReadNone, self.s.t.i32, 40, &[exp, max]);
        // Half subnormals are integer multiples of 2^-24. Shift
        // the 24-bit significand by 126 minus the biased exponent.
        // At 24 bits the result is zero, including for f32 subnormals.
        let frac = self.s.m.i32(0x007f_ffff);
        let hidden = self.s.m.i32(0x0080_0000);
        let mant = self.s.m.bin(c, Bin::And, a, frac);
        let mant = self.s.m.bin(c, Bin::Or, mant, hidden);
        let n = self.s.m.i32(23);
        let exponent = self.s.m.bin(c, Bin::LShr, a, n);
        let offset = self.s.m.i32(126);
        let shift = self.s.m.bin(c, Bin::Sub, offset, exponent);
        let width = self.s.m.i32(24);
        let shift = self.s.op(c, "binary.i32", Attr::ReadNone, self.s.t.i32, 40, &[shift, width]);
        let tiny = self.s.m.bin(c, Bin::LShr, mant, shift);
        let half = self.s.m.select(c, small, tiny, half);
        let packed = self.s.m.bin(c, Bin::Or, sign, half);
        let native = self.s.op(c, "legacyF32ToF16", Attr::ReadNone, self.s.t.i32, 130, &[f]);
        let inf = self.s.m.i32(0x7f80_0000);
        let special = self.s.m.cmp(c, pred::IUGE, a, inf);
        self.s.m.select(c, special, native, packed)
    }

    fn pixel_half_blend(&self) -> HalfBlend {
        if self.x.native.stage != HwStage::Ps {
            return HalfBlend::Default;
        }
        *self.half_blend.get_or_init(|| {
            let rules = super::by_hash::current_lowering();
            if rules.octa_pixel_rtz || rules.octa_tint_green.is_some() {
                return HalfBlend::Default;
            }
            let insts = self.x.p.blocks.iter().flat_map(|b| &b.insts);
            half_blend(insts.map(|i| (i.name(), round16_after(i, None) == Some(0))), super::nvidia_wine())
        })
    }

    // The two results packed at byte 100 in CS_UpdateProjDecalTrails
    // feed the next update. Truncation loses a half ULP or more on
    // successive additions. Leave the unrelated pair at byte 172 alone.
    fn narrow_at(&mut self, f: V, offset: usize) -> V {
        // OctaTint needs consistent truncation for the mixed multiply-adds
        // and conversions as well as the implicit texture samples.
        if self.s.m.type_of(f) == self.s.t.f32 && super::by_hash::current_lowering().octa_tint_green.is_some() {
            let f = self.truncate_half_mantissa(f);
            return self.f16_bits(f);
        }
        if self.mode16 == Some(0) && self.s.m.type_of(f) == self.s.t.f32 {
            let rules = super::by_hash::current_lowering();
            // The alpha transmission blur accumulates a downward error
            // when its color and weight inputs are truncated each pass.
            // Refiltering 56-byte irradiance records propagates truncation
            // across coefficients. Keep the console rounding for this pack.
            if rules.alpha_blur || rules.probe_filter_rne {
                if !under_wine() {
                    return self.f16_nearest(f);
                }
                let half = self.s.m.half();
                let rounded = self.s.m.cast(self.cur, Cast::FpTrunc, f, half);
                return self.f16_narrow(rounded);
            }
            // In Octa SLOD the accumulated blend feeds a dithered discard.
            // Truncating intermediate weights can drop a covered pixel.
            if self.pixel_half_blend() == HalfBlend::SamplesAndWeights {
                return self.round_normal_half(f);
            }
            if rules.decal_trail_rne && matches!(offset, 9592 | 9600) {
                return self.f16_nearest(f);
            }
        }
        self.f16_narrow(f)
    }

    // For normal half values, bias the f32 mantissa by just under half
    // a step, plus one bit when the retained half mantissa is odd.
    // The final RTZ conversion can still truncate subnormal half values.
    fn round_normal_half(&mut self, f: V) -> V {
        let c = self.cur;
        let x = self.as_int(f);
        let shift = self.s.m.i32(13);
        let one = self.s.m.i32(1);
        let lsb = self.bfe(x, shift, one, false);
        let bias = self.s.m.i32(0xfff);
        let up = self.s.m.bin(c, Bin::Add, x, bias);
        let up = self.s.m.bin(c, Bin::Add, up, lsb);
        let mask = self.s.m.i32(0xffff_e000);
        let rounded = self.s.m.bin(c, Bin::And, up, mask);
        let rounded = self.as_float(rounded);
        self.f16_bits(rounded)
    }

    // Round normal halves with a tie correction from the retained low bit.
    // For subnormals, adding 0.5 rounds to multiples of 2^-24.
    fn f16_nearest(&mut self, f: V) -> V {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let x = self.as_int(f);
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k1, k13) = (k(self, 1), k(self, 13));
        let lsb = self.bfe(x, k13, k1, false);
        let half = self.s.m.f32(0x3F00_0000);
        let half_i = k(self, 0x3F00_0000);
        let rebase_half = k(self, 0xC800_0FFF); // 0xFFF - 0x3800_0000
        let min_normal = k(self, 0x3880_0000);
        let m = k(self, 0x7FFF_FFFF);
        let a = self.s.m.bin(c, Bin::And, x, m);
        let magnitude = self.as_float(a);
        // Normal halves: exponent rebased + mantissa rounded to nearest even; past max -> inf.
        let up = self.s.m.bin(c, Bin::Add, a, rebase_half);
        let up = self.s.m.bin(c, Bin::Add, up, lsb);
        let normal = self.s.m.bin(c, Bin::LShr, up, k13);
        let inf = k(self, 0x7C00);
        let normal = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[normal, inf]);
        let sum = self.s.m.bin(c, Bin::Add, magnitude, half);
        let sum = self.as_int(sum);
        let den = self.s.m.bin(c, Bin::Sub, sum, half_i);
        let small = self.s.m.cmp(c, pred::IULT, a, min_normal);
        let r = self.s.m.select(c, small, den, normal);
        let infinity = k(self, 0x7F80_0000);
        let is_nan = self.s.m.cmp(c, pred::IUGT, a, infinity);
        let qnan = k(self, 0x7E00);
        let width = k(self, 10);
        let payload = self.bfe(a, k13, width, false);
        let payload = self.s.m.bin(c, Bin::Or, payload, qnan);
        let r = self.s.m.select(c, is_nan, payload, r);
        // Insert the 15-bit magnitude into bits [14:0] of (x >> 16), keeping sign in bit 15
        // and zeros in bits [31:16].
        let k16 = k(self, 16);
        let hi = self.s.m.bin(c, Bin::LShr, x, k16);
        let (k15, k0) = (k(self, 15), k(self, 0));
        self.s.op(c, "quaternary.i32", Attr::ReadNone, i32t, 53, &[k15, k0, r, hi])
    }

    /// Native DXIL bitfield extract (`IBfe` = 51, `UBfe` = 52):
    /// `(a >> off[4:0]) & ((1 << width[4:0]) - 1)`, sign-extended from the field's
    /// top bit when `signed` (from bit 31 if `off + width >= 32`; 0 if `width == 0`).
    /// DXIL `tertiary.i32` argument order is `(width, offset, value)`.
    fn bfe(&mut self, a: V, off: V, width: V, signed: bool) -> V {
        let op = if signed { 51 } else { 52 };
        self.s.op(
            self.cur,
            "tertiary.i32",
            Attr::ReadNone,
            self.s.t.i32,
            op,
            &[width, off, a],
        )
    }

    /// Whether an f32 value is NaN, tested in integer arithmetic so host
    /// drivers (such as NVIDIA) do not fold `fcmp uno` away under fast-math.
    fn is_nan_f32(&mut self, f: V) -> V {
        let c = self.cur;
        let bits = self.as_int(f);
        let mask = self.s.m.i32(0x7FFF_FFFF);
        let abs = self.s.m.bin(c, Bin::And, bits, mask);
        let inf = self.s.m.i32(0x7F80_0000);
        self.s.m.cmp(c, pred::IUGT, abs, inf)
    }

    /// Whether an f32 value is ordered (not NaN), tested in integer arithmetic
    /// so host drivers do not fold `fcmp ord` away under fast-math.
    pub(super) fn is_ordered_f32(&mut self, f: V) -> V {
        let c = self.cur;
        let bits = self.as_int(f);
        let mask = self.s.m.i32(0x7FFF_FFFF);
        let abs = self.s.m.bin(c, Bin::And, bits, mask);
        let inf = self.s.m.i32(0x7F80_0000);
        self.s.m.cmp(c, pred::IULE, abs, inf)
    }

    /// Direct bit-range test for `v_cmp_class_f32`/`f16` when `src1` is a constant mask
    /// (bits 0..=9: sNaN, qNaN, -inf, -norm, -denorm, -0, +0, +denorm, +norm, +inf).
    fn cmp_class_const(&mut self, x: V, mask: u32, f16: bool) -> Option<V> {
        let c = self.cur;
        let (abs_mask, exp_mask, min_norm) = if f16 {
            (0x7FFF, 0x7C00, 0x0400)
        } else {
            (0x7FFF_FFFF, 0x7F80_0000, 0x0080_0000)
        };
        let sign_bit = abs_mask + 1;
        match mask {
            0x000 => return Some(self.s.m.bool(false)),
            0x3FF => return Some(self.s.m.bool(true)),
            0x040 | 0x020 | 0x200 | 0x004 => {
                let target = match mask {
                    0x040 => 0,
                    0x020 => sign_bit,
                    0x200 => exp_mask,
                    _ => sign_bit | exp_mask,
                };
                let k = self.s.m.i32(target);
                return Some(self.s.m.cmp(c, pred::EQ, x, k));
            }
            0x203 | 0x007 => {
                let abs_m = self.s.m.i32(abs_mask);
                let abs = self.s.m.bin(c, Bin::And, x, abs_m);
                let exp = self.s.m.i32(exp_mask);
                let nan = self.s.m.cmp(c, pred::IUGT, abs, exp);
                let inf = self
                    .s
                    .m
                    .i32(if mask == 0x203 { exp_mask } else { sign_bit | exp_mask });
                let is_inf = self.s.m.cmp(c, pred::EQ, x, inf);
                return Some(self.s.m.bin(c, Bin::Or, nan, is_inf));
            }
            _ => {}
        }
        // Symmetric contiguous ranges on `abs = x & abs_mask` (and their 10-bit complements).
        let (base, inv) = match mask {
            0x003 | 0x204 | 0x207 | 0x060 | 0x0F0 | 0x108 | 0x090 | 0x198 | 0x30C | 0x39C => {
                (mask, false)
            }
            _ => match mask ^ 0x3FF {
                b @ (0x003 | 0x204 | 0x207 | 0x060 | 0x0F0 | 0x108 | 0x090 | 0x198 | 0x30C
                | 0x39C) => (b, true),
                _ => return None,
            },
        };
        let (sub, p, bound) = match base {
            0x003 => (0, if inv { pred::IULE } else { pred::IUGT }, exp_mask),
            0x204 => (0, if inv { pred::NE } else { pred::EQ }, exp_mask),
            0x207 => (0, if inv { pred::IULT } else { pred::IUGE }, exp_mask),
            0x060 => (0, if inv { pred::NE } else { pred::EQ }, 0),
            0x0F0 => (0, if inv { pred::IUGE } else { pred::IULT }, min_norm),
            0x108 => (min_norm, if inv { pred::IUGE } else { pred::IULT }, exp_mask - min_norm),
            0x090 => (1, if inv { pred::IUGE } else { pred::IULT }, min_norm - 1),
            0x198 => (1, if inv { pred::IUGE } else { pred::IULT }, exp_mask - 1),
            0x30C => (min_norm, if inv { pred::IUGT } else { pred::IULE }, exp_mask - min_norm),
            _ => (1, if inv { pred::IUGT } else { pred::IULE }, exp_mask - 1),
        };
        let abs_m = self.s.m.i32(abs_mask);
        let mut lhs = self.s.m.bin(c, Bin::And, x, abs_m);
        if sub != 0 {
            let ksub = self.s.m.i32(sub);
            lhs = self.s.m.bin(c, Bin::Sub, lhs, ksub);
        }
        let rhs = self.s.m.i32(bound);
        Some(self.s.m.cmp(c, p, lhs, rhs))
    }

    /// The median of three, as the least of their pairwise maxima: with a NaN among them
    /// that is the minimum of the others, as the hardware gives (the host's maximum and
    /// minimum skip a NaN). Of a value and two constant bounds it is the clamp
    /// `min(max(x, lo), hi)`, which a NaN `x` leaves at `lo`, the lesser, alike.
    fn med3(&mut self, a: V, b: V, third: V) -> V {
        let bound = |v| self.s.m.f32_bits(v).map(f32::from_bits).filter(|k| !k.is_nan());
        let clamp = match [a, b, third].map(bound) {
            [None, Some(p), Some(q)] => Some((a, p, q)),
            [Some(p), None, Some(q)] => Some((b, p, q)),
            [Some(p), Some(q), None] => Some((third, p, q)),
            _ => None,
        };
        if let Some((x, p, q)) = clamp {
            let (lo, hi) = (self.s.m.f32(p.min(q).to_bits()), self.s.m.f32(p.max(q).to_bits()));
            let least = self.max_min(true, x, lo);
            return self.max_min(false, least, hi);
        }
        let ab = self.binary(35, a, b);
        let a3 = self.binary(35, a, third);
        let b3 = self.binary(35, b, third);
        let least = self.binary(36, ab, a3);
        self.binary(36, least, b3)
    }

    /// `a - floor(a)`, which on the hardware never reaches 1.0: where it
    /// would round to it (a tiny negative `a`), the result is `below_one`,
    /// the largest value under 1.0 in the operation's width. Hosts differ
    /// here (some give 1.0). Comparing against a `threshold` distinct from
    /// `below_one` prevents drivers (observed on NVIDIA) from folding
    /// `r > k ? k : r` into `minNum` (`FMNMX`) and swallowing NaN.
    fn fract(&mut self, a: V, threshold: f32, below_one: f32) -> V {
        let c = self.cur;
        let r = self.unary(22, a);
        let limit = self.s.m.f32(threshold.to_bits());
        let k = self.s.m.f32(below_one.to_bits());
        let over = self.s.m.cmp(c, pred::OGE, r, limit);
        self.s.m.select(c, over, k, r)
    }

    /// The dissolve takes fract(127507 * cos(turns)). The round trip
    /// through radians before v_cos can move that fraction across zero.
    /// Work in turns and reduce to sin(2pi*x) for |x| <= 1/4.
    fn dissolve_cosine(&mut self, turns: V) -> V {
        let c = self.cur;
        let quarter = self.s.m.f32(0.25f32.to_bits());
        let whole = self.unary(26, turns);
        let part = self.s.m.bin(c, Bin::Sub, turns, whole);
        let t = self.unary(6, part);
        if super::by_hash::current_lowering().dynamic_particle {
            return self.sine_in_turns(t, true);
        }
        let x = self.s.m.bin(c, Bin::Sub, quarter, t);
        let dx = self.s.m.bin(c, Bin::Sub, quarter, x);
        let dx = self.s.m.bin(c, Bin::Sub, dx, t);
        self.quarter_sine(x, dx)
    }

    fn quarter_sine(&mut self, x: V, dx: V) -> V {
        let c = self.cur;
        let zero = self.s.m.f32(0);
        let z = self.s.m.bin(c, Bin::Mul, x, x);
        let nz = self.s.m.bin(c, Bin::Sub, zero, z);
        let dz = self.fmad(x, x, nz);

        // Coefficients of x, x^3, ..., x^17. Split them at translation
        // time. The shader only uses f32 operations.
        let tau = std::f64::consts::TAU;
        let mut coeff = [tau; 9];
        for i in 1..coeff.len() {
            coeff[i] = coeff[i - 1] * (-tau * tau) / ((2 * i) * (2 * i + 1)) as f64;
        }
        let high = |a: f64| (a as f32).to_bits();
        let low = |a: f64| ((a - a as f32 as f64) as f32).to_bits();
        // sin(2pi*x) = x * (tau + z * P(z)). Use compensated Horner
        // steps in the two leading terms of P. The slope of z * P
        // carries the rounding error of z into the final correction.
        let mut p = self.s.m.f32(high(coeff[8]));
        let mut error = self.s.m.f32(low(coeff[3]));
        let mut slope = zero;
        for i in (1..8).rev() {
            let k = self.s.m.f32(high(coeff[i]));
            let next = self.fmad(z, p, k);
            if i <= 2 {
                let delta = self.s.m.bin(c, Bin::Sub, k, next);
                let residual = self.fmad(z, p, delta);
                let tail = self.s.m.f32(low(coeff[i]));
                let residual = self.s.m.bin(c, Bin::Add, residual, tail);
                error = self.fmad(z, error, residual);
                slope = self.fmad(z, if i == 2 { p } else { slope }, next);
            }
            p = next;
        }
        let product = |l: &mut Self, a: V, b: V| {
            let value = l.s.m.bin(c, Bin::Mul, a, b);
            let neg = l.s.m.bin(c, Bin::Sub, zero, value);
            (value, l.fmad(a, b, neg))
        };
        let leading = self.s.m.f32(high(tau));
        let tail = self.s.m.f32(low(tau));
        let (m, dm) = product(self, z, p);
        let (base, db) = product(self, x, leading);
        let sum = self.fmad(x, m, base);
        let delta = self.s.m.bin(c, Bin::Sub, base, sum);
        let residual = self.fmad(x, m, delta);
        let residual = self.s.m.bin(c, Bin::Add, residual, db);
        let tail = self.s.m.bin(c, Bin::Add, tail, dm);
        let tail = self.fmad(dz, slope, tail);
        let tail = self.fmad(z, error, tail);
        let correction = self.fmad(x, tail, residual);
        // Account for rounding in 1/4 - t using the derivative in turns.
        let twice = self.s.m.bin(c, Bin::Add, z, z);
        let scale = self.s.m.bin(c, Bin::Add, leading, m);
        let derivative = self.fmad(twice, slope, scale);
        let correction = self.fmad(dx, derivative, correction);
        self.s.m.bin(c, Bin::Add, sum, correction)
    }

    // The packed 10-bit angle is already in turns. Sending it through
    // radians again moves both tangent vectors before the dot products
    // in parameter 12. Fold to [0, 1/8] so sin and cos share the reduction.
    fn lit_turns(&mut self, part: V, cosine: bool) -> V {
        let c = self.cur;
        let zero = self.s.m.f32(0);
        let quarter = self.s.m.f32(0.25f32.to_bits());
        let half = self.s.m.f32(0.5f32.to_bits());
        let size = self.unary(6, part);
        let other = self.s.m.bin(c, Bin::Sub, half, size);
        let folded = self.max_min(false, size, other);
        let complement = self.s.m.bin(c, Bin::Sub, quarter, folded);
        let x = self.max_min(false, folded, complement);
        let square = self.s.m.bin(c, Bin::Mul, x, x);
        let swap = self.s.m.cmp(c, pred::OGT, folded, complement);

        // Cubics in x² for (sin(t*x)/x - t)/x² and (cos(t*x) - 1)/x²,
        // t = 2π. Interpolate at the Chebyshev nodes on [0, 1/64],
        // compensating the linear coefficients for f32 rounding of the
        // constants. Keep the low part of t until the final multiply-add.
        let tau = std::f32::consts::TAU;
        let low = (std::f64::consts::TAU - f64::from(tau)) as f32;
        let mut p = self.s.m.f32(41.589542f32.to_bits());
        for term in [-76.70129f32, 81.60512, -41.3417, low] {
            let k = self.s.m.f32(term.to_bits());
            p = self.fmad(p, square, k);
        }
        let correction = self.s.m.bin(c, Bin::Mul, p, x);
        let high = self.s.m.f32(tau.to_bits());
        let sin = self.fmad(x, high, correction);
        let mut cos = self.s.m.f32(59.424107f32.to_bits());
        for term in [-85.44882f32, 64.93931, -19.739208, 1.0] {
            let k = self.s.m.f32(term.to_bits());
            cos = self.fmad(cos, square, k);
        }
        let (value, negative) = if cosine {
            (self.s.m.select(c, swap, sin, cos), self.s.m.cmp(c, pred::OGT, size, quarter))
        } else {
            (self.s.m.select(c, swap, cos, sin), self.s.m.cmp(c, pred::OLT, part, zero))
        };
        let neg = self.s.m.bin(c, Bin::Sub, zero, value);
        self.s.m.select(c, negative, neg, value)
    }

    /// Sine, or cosine, of an angle in turns, as the hardware takes it. The
    /// whole turns are taken off first (`x - round_even(x)`, exact, within
    /// half a turn), so a large angle keeps its fraction; scaling to radians
    /// first rounds it away. A zero passes unreduced (the sine of -0 is -0).
    /// The radians are the turns divided by the f32 nearest 1/(2π), the
    /// constant the AMD compiler multiplies a sine's radians by before its
    /// `v_sin_f32` (of turns): in a compute shader it folds the two away and
    /// the hardware takes the console's turns. Multiplied by 2π instead, they
    /// round twice and come back a unit off for 1 in 6, a few units of the
    /// sine; a vertex shader's compiler still does that to the quotient.
    /// The sine of a half turn and the cosine of a quarter turn are exactly
    /// +0 on the hardware, where another host's function of the rounded
    /// angle gives about 1e-7. Infinities and NaN give NaN.
    fn trig_turns(&mut self, x: V, cosine: bool, offset: usize) -> V {
        let c = self.cur;
        let zero = self.s.m.f32(0);
        let whole = self.unary(26, x);
        let part = self.s.m.bin(c, Bin::Sub, x, whole);
        let is_zero = self.s.m.cmp(c, pred::OEQ, x, zero);
        let part = self.s.m.select(c, is_zero, x, part);
        let rules = super::by_hash::current_lowering();
        if rules.footage_hue.is_some() || self.tangent_rotation.is_some_and(|pair| pair.contains(&offset))
            || matches!(rules.transform_scale, Some(super::by_hash::TransformScale::Lit { .. })) {
            return self.lit_turns(part, cosine);
        }
        let k = self.s.m.f32(((1.0 / std::f64::consts::TAU) as f32).to_bits());
        let angle = self.s.m.bin(c, Bin::SDiv, part, k);
        let r = self.unary(if cosine { 12 } else { 13 }, angle);
        let at = if cosine { 0.25f32 } else { 0.5 };
        let at = self.s.m.f32(at.to_bits());
        let size = self.unary(6, part);
        let r = if super::by_hash::current_lowering().vfx_rotation {
            // Near zero the native cosine is systematically low on RADV.
            // Evaluate the Taylor series directly in turns up to pi/32.
            // The first omitted terms are below 3e-12 (cos) and 2e-11 (sin).
            let t = std::f64::consts::TAU;
            let terms = if cosine {
                [-t.powi(6) / 720., t.powi(4) / 24., -t.powi(2) / 2.]
            } else {
                [t.powi(5) / 120., -t.powi(3) / 6., t]
            };
            let [a, b, d] = terms.map(|v| self.s.m.f32((v as f32).to_bits()));
            let square = self.s.m.bin(c, Bin::Mul, part, part);
            let p = self.fmad(a, square, b);
            let p = self.fmad(p, square, d);
            let small = if cosine {
                let one = self.s.m.f32(1f32.to_bits());
                self.fmad(p, square, one)
            } else {
                self.s.m.bin(c, Bin::Mul, p, part)
            };
            let limit = self.s.m.f32((1f32 / 64.).to_bits());
            let near = self.s.m.cmp(c, pred::OLE, size, limit);
            self.s.m.select(c, near, small, r)
        } else {
            r
        };
        let exact = self.s.m.cmp(c, pred::OEQ, size, at);
        self.s.m.select(c, exact, zero, r)
    }

    /// The byte of element `element` of a buffer whose elements are `stride` bytes apart,
    /// for an access the host makes raw: `element × stride`, but at most 2^31 - 1. An
    /// element whose byte is past that is past the view on the console (its record count
    /// bounds the index) and on the host (whose views hold at most 2^27 dwords), and the
    /// product must not wrap at 32 bits back into the host's view: the title's counter of
    /// 4-byte elements at index 2^31 was its element 0, one added there that the console
    /// never added. A constant stride bounds the element (`UMin`); a run-time one, the
    /// 64-bit product. Neither where the element's known bits and the stride's already
    /// keep the byte there. A stride of 1 is the element itself.
    fn element_byte(&mut self, element: V, stride: V) -> V {
        const LAST: u64 = 0x7FFF_FFFF;
        let c = self.cur;
        let k = self.s.m.int_k(stride).map(|(_, k)| k);
        let times = |l: &mut Self, e: V| if k == Some(1) { e } else { l.s.m.bin(c, Bin::Mul, e, stride) };
        let most = |l: &Self, v: V| !l.s.m.known_zero_bits(v, 6) & u64::from(u32::MAX);
        if most(self, element) * most(self, stride) <= LAST {
            return times(self, element);
        }
        let i32t = self.s.t.i32;
        if let Some(k) = k {
            let last = self.s.m.i32((LAST / k) as u32);
            let element = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[element, last]);
            return times(self, element);
        }
        let i64t = self.s.m.int(64);
        let [e, s] = [element, stride].map(|v| self.s.m.cast(c, Cast::ZExt, v, i64t));
        let at = self.s.m.bin(c, Bin::Mul, e, s);
        let last = self.s.m.int_const(i64t, LAST as i64);
        let at = self.s.op(c, "binary.i64", Attr::ReadNone, i64t, 40, &[at, last]);
        self.s.flags |= flags::INT64;
        self.s.m.cast(c, Cast::Trunc, at, i32t)
    }

    /// The high dword of a 32 × 32-bit product.
    fn mul_hi(&mut self, a: V, b: V, signed: bool) -> V {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let ext = if signed { Cast::SExt } else { Cast::ZExt };
        let a = self.s.m.cast(c, ext, a, i64t);
        let b = self.s.m.cast(c, ext, b, i64t);
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        let k32 = self.s.m.int_const(i64t, 32);
        let hi = self.s.m.bin(c, Bin::LShr, m, k32);
        self.s.flags |= flags::INT64;
        self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32)
    }

    /// `0 × anything = 0`, as in D3D9: the product of sources 0 and 1 of `inst`, `a`
    /// and `b` as [`Self::fsrc`] reads them.
    ///
    /// A source multiplied by itself is the plain product, which gives the same bits for
    /// every value: the legacy rule gives +0 where `x == 0` holds (±0, and a denormal
    /// where the host's compare flushes it), and there `x × x` is +0 too (a denormal's
    /// square is below half the least denormal, so +0 to nearest whether the host
    /// flushes or not); everywhere else the legacy product is the plain one.
    fn legacy_mul(&mut self, inst: &Inst, a: V, b: V) -> V {
        let c = self.cur;
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        let Some((z, zero)) = self.zero_factor(inst, a, b) else {
            return m;
        };
        self.s.m.select(c, z, zero, m)
    }

    /// Whether a factor of `inst` that [`legacy_tests`] names is zero, and +0. Usually
    /// one comparison, `min(|a|, |b|) == 0` (the minimum of a NaN and a zero is the zero).
    /// None where the product is the plain one.
    fn zero_factor(&mut self, inst: &Inst, a: V, b: V) -> Option<(V, V)> {
        let lowering = super::by_hash::current_lowering();
        let tests = self.legacy.get(&inst.machine.offset).copied().unwrap_or(3);
        let least = match tests {
            0 => return None,
            1 => a,
            2 => b,
            _ if lowering.material_resolve || lowering.mesh_depth || lowering.caustics || lowering.skinning => {
                // Let channels sharing a factor reuse its zero test.
                let zero = self.s.m.f32(0);
                let za = self.s.m.cmp(self.cur, pred::OEQ, a, zero);
                let zb = self.s.m.cmp(self.cur, pred::OEQ, b, zero);
                return Some((self.s.m.bin(self.cur, Bin::Or, za, zb), zero));
            }
            _ => {
                let (a, b) = (self.unary(6, a), self.unary(6, b));
                self.max_min(false, a, b)
            }
        };
        let zero = self.s.m.f32(0);
        Some((self.s.m.cmp(self.cur, pred::OEQ, least, zero), zero))
    }

    /// `a * b + c` fused, with the legacy rule that a zero factor makes the product +0
    /// whatever the other is (Inf or NaN): GFX10.3's `v_fma_legacy_f32` and
    /// `v_fmac_legacy_f32`.
    fn legacy_fma(&mut self, inst: &Inst, a: V, b: V, c: V) -> V {
        let at = self.cur;
        let f = self.fmad(a, b, c);
        let Some((z, zero)) = self.zero_factor(inst, a, b) else {
            return f;
        };
        let plain = self.s.m.bin(at, Bin::Add, zero, c);
        self.s.m.select(at, z, plain, f)
    }

    // ---- lane booleans ----

    /// The code of lane boolean `b` in DXIL block `at`, made from its form in
    /// [`Reordered`] (where a nested guard is its parent's and one atom more), or as
    /// the structurisation has it once that table is full.
    fn boolean(&mut self, b: Bool, at: usize) -> Result<V, Why> {
        let st = self.x.st;
        match self.reordered.import(&st.bools, b) {
            Some(r) => self.lowered(r, true, at),
            None => self.lowered(b, false, at),
        }
    }

    /// The code of `b`, a node of [`Self::reordered`] (`reordered`) or of the
    /// structurisation's table, node by node: a node's code is made once per block.
    fn lowered(&mut self, b: Bool, reordered: bool, at: usize) -> Result<V, Why> {
        if b == Bool::TRUE || b == Bool::FALSE {
            return Ok(self.s.m.bool(b == Bool::TRUE));
        }
        if let Some(&v) = self.bools.get(&(at, reordered, b)) {
            return Ok(v);
        }
        let node = if reordered {
            self.reordered.node(b)
        } else {
            self.x.st.bools.node(b)
        };
        let (atom, lo, hi) = node.expect("not a constant");
        let a = self.atom(atom, at)?;
        let m = &mut self.s.m;
        let v = match (lo, hi) {
            (Bool::FALSE, Bool::TRUE) => a,
            (Bool::TRUE, Bool::FALSE) => {
                let t = m.bool(true);
                m.bin(at, Bin::Xor, a, t)
            }
            (Bool::FALSE, h) => {
                let h = self.lowered(h, reordered, at)?;
                self.s.m.bin(at, Bin::And, a, h)
            }
            (l, Bool::TRUE) => {
                let l = self.lowered(l, reordered, at)?;
                self.s.m.bin(at, Bin::Or, a, l)
            }
            (l, h) => {
                let l = self.lowered(l, reordered, at)?;
                let h = self.lowered(h, reordered, at)?;
                self.s.m.select(at, a, h, l)
            }
        };
        self.bools.insert((at, reordered, b), v);
        Ok(v)
    }

    fn atom(&mut self, atom: Atom, at: usize) -> Result<V, Why> {
        match atom {
            Atom::Lane(v) => self.lane_bits.get(&v).copied().ok_or_else(|| {
                self.lane_fail
                    .get(&v)
                    .copied()
                    .unwrap_or("a lane mask from a carry")
            }),
            Atom::Uniform(v) => match self.get(v)? {
                Val::Bit(x) => Ok(x),
                Val::I32(x) => {
                    let z = self.s.m.i32(0);
                    Ok(self.s.m.cmp(at, pred::NE, x, z))
                }
                Val::Missing(w) => Err(w),
            },
            Atom::Phi(id) => {
                if let Some(&v) = self.mask_phis.get(&id) {
                    return Ok(v);
                }
                let &(b, i) = self
                    .phi_at
                    .get(&id)
                    .ok_or("a lane-mask join without a phi")?;
                let blk = self.block[b].ok_or("an unreachable join")?;
                let v = self.s.m.phi(blk, self.s.t.i1);
                self.mask_phis.insert(id, v);
                self.pending_masks.push((v, b, i));
                Ok(v)
            }
            Atom::QuadLive(v) => self.quad_live(v),
            Atom::NotHelper => {
                let t = self.s.m.bool(true);
                let i1 = self.s.t.i1;
                let helper = self.s.op(at, "isHelperLane.i1", Attr::ReadOnly, i1, 221, &[]);
                Ok(self.s.m.bin(at, Bin::Xor, helper, t))
            }
            // With console lanes, a mask held as a number is the console's:
            // the lane tests its own bit, lanes 32-63 in the high dword the
            // use reads. A dword with no number refuses the program.
            Atom::Opaque(lo, hi) if self.console_lanes => {
                let word = |l: &mut Self, v: Value| match l.get(v)? {
                    Val::I32(x) => Ok(x),
                    _ => Err("an opaque lane mask"),
                };
                let lo = word(self, lo)?;
                let hi = if self.x.native.wave64 { Some(word(self, hi)?) } else { None };
                Ok(self.lane_bit(at, lo, hi))
            }
            Atom::Constant(k) if self.console_lanes => {
                let lo = self.s.m.i32(k as u32);
                let hi = self.s.m.i32((k >> 32) as u32);
                Ok(self.lane_bit(at, lo, Some(hi)))
            }
            Atom::Opaque(..) => Err("an opaque lane mask"),
            Atom::Constant(_) => Err("a constant lane mask"),
        }
    }

    /// A console wave64 program in host waves of 32: the first console thread of this host wave
    /// (0, 32, 64, ...). A GPU need not give a host wave consecutive thread indices (NVIDIA's
    /// 8 x 8 groups). Unless a vote assigns the halves, each wave takes the next 32
    /// from an LDS counter. Every thread
    /// zeroes it, the group meets, each wave's first lane adds 32 and the wave takes what it
    /// found. A group of over 32 threads, not a multiple of 32, ends in a wave of fewer lanes,
    /// which takes the last 32 and adds nothing: taking 0 before a full wave (as the 2070 and
    /// WARP did for a group of 40), it left the full wave's lanes from 8 up as console threads
    /// 40 and past, which are threads 0 to 23 again (`thread_id`), and threads 24 to 31 none.
    /// Branch-free, in the entry block, which every thread runs.
    fn wave_base(&mut self) -> Option<V> {
        let slot = self.halves?;
        if let Some(v) = self.wave_base {
            return Some(v);
        }
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let group: u32 = self.s.threads.expect("compute").iter().product();
        // Two full host waves can assign both halves without a shared counter.
        // Exactly one contains group thread zero, regardless of lane layout.
        if group == 64 {
            let flat = self.s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            let zero = self.s.m.i32(0);
            let k32 = self.s.m.i32(32);
            let first = self.s.m.cmp(e, pred::EQ, flat, zero);
            let low = self.s.op(e, "waveAnyTrue", Attr::NoUnwind, self.s.t.i1, 113, &[first]);
            let base = self.s.m.select(e, low, zero, k32);
            self.s.flags |= flags::WAVE_OPS;
            self.wave_base = Some(base);
            return Some(base);
        }
        let lds = self.s.lds();
        let k = self.s.m.i32(slot);
        let ptr = self.s.m.element(e, lds, k);
        let zero = self.s.m.i32(0);
        self.s.m.store(e, ptr, zero);
        self.group_sync(e);
        let lane = self.s.op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let first = self.s.m.cmp(e, pred::EQ, lane, zero);
        let k32 = self.s.m.i32(32);
        // (a full wave's ballot: every bit)
        let full = (group > 32 && group % 32 != 0).then(|| {
            let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
            let all = self.s.m.bool(true);
            let r = self.s.op(e, "waveActiveBallot", Attr::NoUnwind, four, 116, &[all]);
            let (bits, ones) = (self.s.m.extract(e, r, 0), self.s.m.i32(u32::MAX));
            self.s.m.cmp(e, pred::EQ, bits, ones)
        });
        let adds = full.map_or(first, |f| self.s.m.bin(e, Bin::And, first, f));
        let add = self.s.m.select(e, adds, k32, zero);
        let ptr = self.s.m.element(e, lds, k);
        let old = self.s.m.atomic(e, Rmw::Add, ptr, add);
        let mut base = self.s.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[old]);
        if let Some(f) = full {
            let last = self.s.m.i32(group & !31);
            base = self.s.m.select(e, f, base, last);
        }
        self.s.flags |= flags::WAVE_OPS;
        self.wave_base = Some(base);
        Some(base)
    }

    /// The console thread index of this thread in the group: `wave_base` plus the host lane
    /// (host waves of 32), else the flat index.
    fn console_thread(&mut self) -> V {
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let Some(base) = self.wave_base() else {
            return self.s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        };
        let lane = self.s.op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        self.s.m.bin(e, Bin::Add, base, lane)
    }

    /// This thread's console lane (0..63): its relabelled thread index (`thread_id`), whose host
    /// wave holds a 32-aligned run of console lanes. Without `exchange`: the host lane.
    fn console_lane(&mut self) -> V {
        if self.exchange.is_none() {
            return self.lane_index();
        }
        if let Some(v) = self.clane {
            return v;
        }
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let f = self.console_thread();
        let _ = i32t;
        let k63 = self.s.m.i32(63);
        let cl = self.s.m.bin(e, Bin::And, f, k63);
        self.s.flags |= flags::WAVE_OPS;
        self.clane = Some(cl);
        cl
    }

    /// A group barrier with an LDS fence in `block`.
    fn group_sync(&mut self, block: usize) {
        self.meets.push(self.ir_block(block));
        let mode = self.s.m.i32(MEETING_MODE);
        let void = self.s.t.void;
        self.s.op(block, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// The IR block whose lowering made DXIL block `block`: the block being lowered, or an
    /// earlier one whose last DXIL block it is (a mask exchanged where it was written).
    fn ir_block(&self, block: usize) -> usize {
        if block == self.cur {
            return self.cur_ir;
        }
        (0..self.tail.len())
            .find(|&b| self.tail[b] == Some(block) || self.block[b] == Some(block))
            .unwrap_or(self.cur_ir)
    }

    /// `exchange`: each host wave gives `mine` (the same in all its lanes) for its half; both get
    /// (lower half's, upper half's). A group with no upper half gets 0 for it.
    fn exchange_halves(&mut self, at: usize, mine: V) -> (V, V) {
        let Some((slot, small, _)) = self.exchange.as_ref().map(|(a, b, _)| (*a, *b, ())) else {
            let z = self.s.m.i32(0);
            return (mine, z);
        };
        if small {
            let z = self.s.m.i32(0);
            return (mine, z);
        }
        if self.local {
            // each host wave on its own: its half holds `mine`, the other nothing
            let cl = self.console_lane();
            let (k32, z) = (self.s.m.i32(32), self.s.m.i32(0));
            let upper = self.s.m.cmp(at, pred::IUGE, cl, k32);
            let lo = self.s.m.select(at, upper, z, mine);
            let hi = self.s.m.select(at, upper, mine, z);
            return (lo, hi);
        }
        // the pair of dwords of this thread's console wave: its half's, then both
        // Each single-use site gets its own pair of words. Sites inside
        // loops or beyond the reservation keep both original barriers.
        let isolated = self.cascade.as_ref().is_some_and(|tile| {
            tile.isolated.len() < tile.slots as usize && !tile.repeated[self.ir_block(at)]
        });
        let pair = if isolated {
            let tile = self.cascade.as_mut().unwrap();
            let k = tile.first_slot + 2 * tile.isolated.len() as u32;
            tile.isolated.push(at);
            self.s.m.i32(k)
        } else {
            self.exchange_pair(slot)
        };
        let cl = self.console_lane();
        let five = self.s.m.i32(5);
        let half = self.s.m.bin(at, Bin::LShr, cl, five);
        let index = self.s.m.bin(at, Bin::Add, pair, half);
        let lds = self.s.lds();
        let ptr = self.s.m.element(at, lds, index);
        self.s.m.store(at, ptr, mine);
        self.group_sync(at);
        let one = self.s.m.i32(1);
        let k1 = self.s.m.bin(at, Bin::Add, pair, one);
        let p0 = self.s.m.element(at, lds, pair);
        let p1 = self.s.m.element(at, lds, k1);
        let lo = self.s.m.load(at, p0);
        let hi = self.s.m.load(at, p1);
        // the slots are written again only after every thread read them
        if !isolated {
            self.group_sync(at);
        }
        (lo, hi)
    }

    /// The first of the two exchange dwords of this thread's console wave (made in the entry
    /// block): a group of several console waves has a pair for each.
    fn exchange_pair(&mut self, slot: u32) -> V {
        if let Some(v) = self.pair {
            return v;
        }
        let e = self.s.entry;
        let thread = self.console_thread();
        let six = self.s.m.i32(6);
        let wave = self.s.m.bin(e, Bin::LShr, thread, six);
        let one = self.s.m.i32(1);
        let twice = self.s.m.bin(e, Bin::Shl, wave, one);
        let base = self.s.m.i32(slot);
        let v = self.s.m.bin(e, Bin::Add, base, twice);
        self.pair = Some(v);
        v
    }

    /// The console's decision of the branch closing IR block `b`, which the wave takes
    /// together ([`Structured::wide`]): `when` is the lane's own bit, and the branch is taken
    /// when some lane's `when` holds (`execnz`, `vccnz`, SCC of a mask operation set) or
    /// when every lane's does (`execz`, `vccz`, that SCC clear), [`Structured::wave_any`].
    /// Each host wave asks its lanes and the halves exchange the answers, so both go the
    /// same way and can meet again inside the branch.
    /// SCC of a mask operation as data ([`Structured::scc_some`]): whether some lane of the
    /// console wave has its bit of the result, asked where the operation stands. The lanes
    /// that are elsewhere have no bit (the result is ANDed with EXEC or is EXEC), so with
    /// the console's waves the host wave's answer is the console's; two host waves of 32
    /// exchange theirs, which needs every lane there.
    fn scc_some(&mut self, scc: Value) -> Result<V, Why> {
        let &m = self.x.st.scc_some.get(&scc).ok_or(LANE_MASK)?;
        // (not for a console wave cut into host waves that do not exchange)
        if !self.console_lanes || self.local || self.exchange.is_none() && self.halves.is_some() {
            return Err(LANE_MASK);
        }
        let made = self.def_block.get(&scc).copied();
        let at = match made {
            None => self.s.entry,
            Some(b) if b == self.cur_ir => self.cur,
            Some(b) => self.tail[b].ok_or("a lane mask written after its use")?,
        };
        let bit = self.boolean(m, at)?;
        let i32t = self.s.t.i32;
        let some = self.wave_any(at, bit, true);
        if !self.exchange.as_ref().is_some_and(|e| !e.1) {
            return Ok(some);
        }
        if !made.is_none_or(|b| self.all_lanes(b)) {
            need(made.unwrap_or(0));
            return Err("a lane mask exchanged where not every lane runs");
        }
        let some = self.s.m.cast(at, Cast::ZExt, some, i32t);
        let (lo, hi) = self.exchange_halves(at, some);
        let both = self.s.m.bin(at, Bin::Or, lo, hi);
        let z = self.s.m.i32(0);
        Ok(self.s.m.cmp(at, pred::NE, both, z))
    }

    fn wave_wide(&mut self, b: usize, when: Bool) -> Result<V, Why> {
        const WHY: Why = "a wave-wide branch where not every lane runs";
        let any = self.x.st.wave_any.get(b).copied().flatten().ok_or("a wave-wide branch on a scalar condition")?;
        let console = self.console_lanes && self.mask_data == MaskData::Console;
        if self.exchange.is_none() && self.halves.is_none() && (console || self.s.pixel) {
            // The host's waves are the console's: the wave's own answer. The lanes that are
            // elsewhere have no bit set, as on the console, so "some lane" needs no one but
            // the lanes here, and "every lane's bit is clear" is true of the others anyway.
            // (A pixel program's host wave answers for the console's, whose quads it holds
            // some of: the nearest the host has.)
            let c = self.cur;
            let mine = self.boolean(when, c)?;
            return Ok(self.wave_any(c, mine, any));
        }
        if self.local || !self.exchange.as_ref().is_some_and(|e| !e.1) {
            return Err(WHY);
        }
        if !self.all_lanes(b) {
            need(b);
            return Err(WHY);
        }
        let c = self.cur;
        let mine = self.boolean(when, c)?;
        // what the halves exchange is "some lane speaks against" either way (for `any`:
        // some lane's `when` holds; else: some lane's does not), so a half with no lane says
        // nothing
        let set = if any {
            mine
        } else {
            let t = self.s.m.bool(true);
            self.s.m.bin(c, Bin::Xor, mine, t)
        };
        let (i1t, i32t) = (self.s.t.i1, self.s.t.i32);
        let some = self.s.op(c, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[set]);
        self.s.flags |= flags::WAVE_OPS;
        let some = self.s.m.cast(c, Cast::ZExt, some, i32t);
        let (lo, hi) = self.exchange_halves(c, some);
        let c = self.cur;
        let both = self.s.m.bin(c, Bin::Or, lo, hi);
        let z = self.s.m.i32(0);
        Ok(self.s.m.cmp(c, if any { pred::NE } else { pred::EQ }, both, z))
    }

    /// Whether every lane runs IR block `b` (always true without `exchange`).
    fn all_lanes(&self, b: usize) -> bool {
        self.exchange.as_ref().is_none_or(|(_, _, all)| all.get(b).copied().unwrap_or(false))
    }

    /// This lane's bit of the mask `lo`, `hi` (wave64), by its console lane: with a console
    /// wave cut into host waves of 32 (`halves`), a host wave's lanes are 32 of the console's
    /// (`console_thread`), not 0..31.
    fn lane_bit(&mut self, at: usize, lo: V, hi: Option<V>) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let lane = if self.exchange.is_some() {
            self.console_lane()
        } else if self.halves.is_some() {
            let f = self.console_thread();
            let k63 = self.s.m.i32(63);
            self.s.m.bin(self.s.entry, Bin::And, f, k63)
        } else if self.s.geometry.is_some() {
            self.lane_index()
        } else {
            self.s.op(at, "waveGetLaneIndex", Attr::ReadOnly, self.s.t.i32, 111, &[])
        };
        let (k31, k32, one, z) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(1),
            self.s.m.i32(0),
        );
        let word = match hi {
            Some(hi) => {
                let low = self.s.m.cmp(at, pred::IULT, lane, k32);
                self.s.m.select(at, low, lo, hi)
            }
            None => lo,
        };
        let sh = self.s.m.bin(at, Bin::And, lane, k31);
        let t = self.s.m.bin(at, Bin::LShr, word, sh);
        let t = self.s.m.bin(at, Bin::And, t, one);
        self.s.m.cmp(at, pred::NE, t, z)
    }

    fn guard(&mut self, b: usize, i: usize) -> Result<Option<V>, Why> {
        if self.unguarded {
            return Ok(None);
        }
        let g = match self.x.st.guards[b][i] {
            None => None,
            Some(g) => Some(self.boolean(g, self.cur)?),
        };
        // Behind a branch a stripped form left out, a lane that was not in EXEC there
        // writes and stores nothing, whatever the guard says: no instruction of the region
        // runs such a lane on the console (`settle_left`), and here it may have come by a
        // way (`ir::ways`, the scalars of a wave that skipped its loads) that the guard's
        // path conditions do not describe.
        let Some(Gone { stays, .. }) = self.gone(b)? else {
            return Ok(g);
        };
        let Some(g) = g else { return Ok(Some(stays)) };
        if let Some(&both) = self.live_guards.get(&(self.cur, g)) {
            return Ok(Some(both));
        }
        let both = self.s.m.bin(self.cur, Bin::And, g, stays);
        self.live_guards.insert((self.cur, g), both);
        Ok(Some(both))
    }

    /// Whether this thread's wave is gone in IR block `b`, and its lane ([`Gone`]): `None`
    /// where no branch left out by a stripped form lies before `b` ([`crate::ir::left`]).
    ///
    /// The console's wave takes such a branch when none of its lanes is left in EXEC and
    /// then runs nothing of the region behind it. Here every lane goes on, so that the
    /// group's barriers in the region are reached by all of its threads; and what the
    /// console does not run must not happen. At an early-out a gone wave ends where every
    /// lane of its host wave stands at the branch together ([`Gone::ended`]). Else it walks
    /// the region inert: its memory loads are skipped ([`Span`]), its writes and stores
    /// are held off lane by lane ([`Self::guard`]), and its loops are left at their next
    /// test ([`Self::exit`]). The wave's scalars are then not the console's (the loads give
    /// zero), which nothing sees: no instruction of the region runs a lane that was not in
    /// EXEC at the branch, and none after it reads a scalar the region wrote
    /// ([`Self::settle_left`], `ir::without_skips`).
    ///
    /// Who answers "no lane is left":
    /// - the host wave, by a ballot of its lanes, where the region holds no meeting of the
    ///   group. Nothing the wave does or leaves undone there reaches another wave, and its
    ///   own lanes are all masked, so it may go its own way through the region whether or
    ///   not the other half of its console wave has lanes.
    /// - where the region holds a meeting (an exchange between the halves of a console
    ///   wave, a barrier before an LDS access, the title's own barrier), each host wave puts
    ///   its ballot in its dword of group memory, the group meets, and every thread reads
    ///   back; the group meets again before the dwords are written anew. In a group of one
    ///   console wave that answer is the console's own test. In a group of several, each
    ///   console wave reads its own two dwords where it ends at the branch (the threads that
    ///   have not ended meet without it, as on the console) or where every meeting of the
    ///   region lies on every way through it and in none of its loops (an inert wave meets
    ///   as often as a live one); elsewhere every thread reads all of them, and a console
    ///   wave with no lane left walks the region as before while another wave of its group
    ///   has one: that case is not exact.
    ///
    /// A branch nested in the region of another is gone where its own answer says so or
    /// the outer one's did.
    fn gone(&mut self, b: usize) -> Result<Option<Gone>, Why> {
        let Some(k) = self.inner.get(b).copied().flatten() else {
            return Ok(None);
        };
        self.gone_site(k)
    }

    /// [`Self::gone`] behind branch `k` of `left`.
    fn gone_site(&mut self, k: usize) -> Result<Option<Gone>, Why> {
        if let Some(&r) = self.gone.get(&k) {
            return Ok(Some(r));
        }
        let site = self.left[k].block;
        let around = self.gone(site)?;
        let at = self.tail[site].ok_or("a branch left out that is lowered after its region")?;
        let &left = self.x.st.left.get(&site).ok_or("a branch left out without its lane mask")?;
        let mut leaves = self.boolean(left, at)?;
        if let Some(around) = around {
            leaves = self.s.m.bin(at, Bin::Or, leaves, around.leaves);
        }
        let t = self.s.m.bool(true);
        let stays = self.s.m.bin(at, Bin::Xor, leaves, t);
        let mut some = self.wave_any(at, stays, true);
        // At an early-out a gone wave ends, as the console's does, and walks nothing of the
        // region. Every lane of the host wave must be at the branch together for its answer
        // to speak for all of them. (A branch whose block closes a loop keeps its iteration
        // test: no end there.)
        let whole = self.every.as_ref().is_some_and(|e| e[site]);
        let ends = self.left[k].ends
            && whole
            && !self.s.pixel
            && matches!(self.s.m.term(at), Some(Term::Br(_)));
        if self.ask.contains(&site)
            && let Some(slot) = self.gone_slot
        {
            if !whole {
                need(site);
                return Err("a branch left out before a meeting where not every lane runs");
            }
            let group = self.s.threads.map_or(0, |t| t.iter().product::<u32>());
            // Each console wave answers for itself (its two host waves' dwords) where its
            // going differs from the group's in nothing another wave meets: it ends there,
            // or the region's meetings are on every way through it ([`Self::settle_left`]).
            // Else every host wave of the group answers together.
            let console = group > 64 && group.is_multiple_of(64) && (ends || self.wavewise.contains(&site));
            let own = match self.gone_own {
                Some(v) => v,
                None => {
                    // (host waves of 32 hold threads 32k..32k+31 of the group, `wave_base`)
                    let e = self.s.entry;
                    let thread = self.console_thread();
                    let five = self.s.m.i32(5);
                    let wave = self.s.m.bin(e, Bin::LShr, thread, five);
                    let base = self.s.m.i32(slot);
                    let v = self.s.m.bin(e, Bin::Add, base, wave);
                    self.gone_own = Some(v);
                    v
                }
            };
            let i32t = self.s.t.i32;
            let lds = self.s.lds();
            let mine = self.s.m.cast(at, Cast::ZExt, some, i32t);
            let ptr = self.s.m.element(at, lds, own);
            self.s.m.store(at, ptr, mine);
            self.group_sync(at);
            let mut all = self.s.m.i32(0);
            if console {
                // (the console wave's host waves are 2c and 2c + 1)
                let base = self.s.m.i32(slot);
                let wave = self.s.m.bin(at, Bin::Sub, own, base);
                let one = self.s.m.i32(1);
                let other = self.s.m.bin(at, Bin::Xor, wave, one);
                let other = self.s.m.bin(at, Bin::Add, base, other);
                for k in [own, other] {
                    let ptr = self.s.m.element(at, lds, k);
                    let x = self.s.m.load(at, ptr);
                    all = self.s.m.bin(at, Bin::Or, all, x);
                }
            } else {
                for w in 0..group.div_ceil(32) {
                    let k = self.s.m.i32(slot + w);
                    let ptr = self.s.m.element(at, lds, k);
                    let x = self.s.m.load(at, ptr);
                    all = self.s.m.bin(at, Bin::Or, all, x);
                }
            }
            // the dwords are written again only after every thread read them
            self.group_sync(at);
            let z = self.s.m.i32(0);
            some = self.s.m.cmp(at, pred::NE, all, z);
        }
        let mut gone = self.s.m.bin(at, Bin::Xor, some, t);
        // A wave gone at a branch around this one is gone here, whoever answered there.
        if let Some(around) = around
            && !around.ended
        {
            gone = self.s.m.bin(at, Bin::Or, gone, around.gone);
        }
        let live = self.s.m.bin(at, Bin::Xor, gone, t);
        // The end: it misses no meeting where the host wave answered (its region holds
        // none, and an early-out's region runs to the end of the program), where the group
        // did (every thread of the group ends) or where a console wave did (the threads of
        // the group that have not ended meet without it, as on the console).
        if ends && let Some(Term::Br(next)) = self.s.m.term(at) {
            let end = self.s.m.new_block();
            self.s.m.terminate(end, Term::Ret);
            self.s.m.terminate(at, Term::CondBr(gone, end, next));
            let f = self.s.m.bool(false);
            let r = Gone { gone: f, live: t, leaves, stays, ended: true };
            self.gone.insert(k, r);
            return Ok(Some(r));
        }
        let r = Gone { gone, live, leaves, stays, ended: false };
        self.gone.insert(k, r);
        Ok(Some(r))
    }

    /// Opens a [`Span`] at the current block unless one is open: `live` is "the wave is
    /// not gone".
    fn open_span(&mut self, live: V) {
        if self.span.is_some() {
            return;
        }
        let (then, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(self.cur, Term::CondBr(live, then, join));
        self.span = Some(Span { head: self.cur, join, written: Vec::new() });
        self.cur = then;
    }

    /// Ends the open [`Span`], if any: what its loads wrote is, from here on, what they
    /// loaded or what a wave that skipped them holds.
    fn close_span(&mut self) {
        let Some(span) = self.span.take() else { return };
        let tail = self.cur;
        self.s.m.terminate(tail, Term::Br(span.join));
        self.cur = span.join;
        for (v, other) in span.written {
            let inside = match self.vals.get(&v) {
                Some(&Val::I32(x)) | Some(&Val::Bit(x)) => x,
                _ => continue,
            };
            let ty = self.s.m.type_of(inside);
            let phi = self.s.m.phi(span.join, ty);
            self.s.m.set_phi(phi, vec![(inside, tail), (other, span.head)]);
            let val = match self.vals[&v] {
                Val::Bit(_) => Val::Bit(phi),
                _ => Val::I32(phi),
            };
            self.vals.insert(v, val);
            // (a float made of it inside the span is not there on the other way)
            self.floats.remove(&v);
        }
    }

    /// One memory load behind [`Self::gone`], lowered by `lower` inside the open [`Span`].
    fn spanned(
        &mut self,
        inst: &Inst,
        live: V,
        lower: impl FnOnce(&mut Self) -> Result<(), Why>,
    ) -> Result<(), Why> {
        self.open_span(live);
        // What a wave that skips the load holds in each register it writes.
        let mut others = Vec::new();
        for &(reg, new) in &inst.writes {
            let old = match reg {
                Reg::V(_) => inst.read(reg),
                _ => None,
            };
            let span = self.span.as_ref().expect("open");
            let kept = old.and_then(|old| {
                span.written.iter().find(|w| w.0 == old).map(|w| w.1).or(match self.vals.get(&old) {
                    Some(&Val::I32(x)) => Some(x),
                    _ => None,
                })
            });
            others.push((new, reg, kept));
        }
        let meets = self.meets.len();
        let r = lower(self);
        if self.meets.len() != meets {
            return Err("a meeting inside a load that a wave with no lane left skips");
        }
        for (new, reg, kept) in others {
            let other = match (self.vals.get(&new), reg) {
                (Some(Val::Bit(_)), _) => self.s.m.bool(false),
                (Some(Val::I32(_)), _) => kept.unwrap_or_else(|| self.s.m.i32(0)),
                _ => continue,
            };
            if let Some(span) = self.span.as_mut() {
                span.written.push((new, other));
            }
        }
        r
    }

    /// After lowering: the branches left out by a stripped form whose answer the lowering
    /// used and took from the host wave alone, though the region behind them holds a
    /// meeting of the group ([`Self::gone`]). They are lowered again with the group's
    /// answer; a branch whose region the argument of `gone` does not cover stops the form.
    fn settle_left(&mut self) -> Result<(), Stop> {
        if self.left.is_empty() {
            return Ok(());
        }
        let p = self.x.p;
        let offset = |b: usize| p.blocks[b].insts.last().map_or(p.blocks[b].offset, |i| i.machine.offset);
        for site in self.left {
            // No lane wakes in the region that was not in EXEC at the branch (what a
            // whole-wave section does to every lane is not seen outside it), and the
            // region hands on no such lane.
            let woken = self.x.st.revived.iter().any(|&(x, i)| {
                site.region[x]
                    && !self.sections.get(&x).is_some_and(|s| s.iter().any(|(start, sec)| i >= *start && i < sec.end))
            });
            if woken || self.x.st.leaks.contains(&site.block) {
                return Err(unsupported(offset(site.block), "a branch left out whose region wakes lanes it had masked"));
            }
        }
        let mut more: Vec<usize> = Vec::new();
        loop {
            let before = more.len();
            for (k, site) in self.left.iter().enumerate() {
                if !self.gone.contains_key(&k) || self.ask.contains(&site.block) || more.contains(&site.block) {
                    continue;
                }
                // (a branch that will ask the group meets it where it stands)
                let meets = self.meets.iter().chain(&more).any(|&m| site.region[m]);
                if meets {
                    more.push(site.block);
                }
            }
            if more.len() == before {
                break;
            }
        }
        // Lanes left loops on their own behind a branch whose region holds a meeting they
        // might then miss, or reach more than once: again, with the wave.
        let held: Vec<usize> = (0..self.left.len())
            .filter(|&k| self.gone.contains_key(&k) && self.alone(k) && !self.steady(k, &more))
            .map(|k| self.left[k].block)
            .collect();
        if !more.is_empty() || !held.is_empty() {
            return Err(Stop::Ask(more, held, Vec::new()));
        }
        // Branches that ask the group where each console wave may answer for itself: every
        // meeting of the region (its own included) lies on every way through it and in
        // none of its loops, so a console wave gone there, walking the region inert by the
        // ways of its own registers, meets the group as often as one that is not.
        let group = self.s.threads.map_or(0, |t| t.iter().product::<u32>());
        let own: Vec<usize> = (0..self.left.len())
            .filter(|&k| {
                let site = self.left[k].block;
                group > 64
                    && group.is_multiple_of(64)
                    && self.gone.contains_key(&k)
                    && self.ask.contains(&site)
                    && !self.wavewise.contains(&site)
                    && self.steady(k, &[])
            })
            .map(|k| self.left[k].block)
            .collect();
        if own.is_empty() { Ok(()) } else { Err(Stop::Ask(Vec::new(), Vec::new(), own)) }
    }

    /// Whether a lane that was out of EXEC at branch `k` of `left` takes the ways out of
    /// the region's loops on its own ([`Self::exit`]), rather than with its wave when the
    /// wave is gone: where the program has no cross-lane code (no ballot or lane read
    /// could count the lane in by a mask evaluated on the way it took) and every meeting
    /// in the region is passed exactly once whatever the way ([`Self::steady`]).
    fn alone(&self, k: usize) -> bool {
        !self.console_lanes && !self.together.contains(&self.left[k].block)
    }

    /// Whether every meeting in the region of branch `k` of `left` (those the lowering made,
    /// and those the branches of `more` will make where they stand) lies on every way
    /// through the region and in none of its loops.
    fn steady(&self, k: usize, more: &[usize]) -> bool {
        let p = self.x.p;
        let n = p.blocks.len();
        let site = &self.left[k];
        let Exit::Jump(first) = p.blocks[site.block].exit else {
            return false;
        };
        let meets: Vec<usize> = self.meets.iter().chain(more).copied().filter(|&m| site.region[m]).collect();
        meets.iter().all(|&m| {
            // in a loop of the region: the meeting's block reaches itself
            let mut seen = vec![false; n];
            let mut stack = p.blocks[m].exit.successors().to_vec();
            while let Some(x) = stack.pop() {
                if x == m {
                    return false;
                }
                if seen[x] || !site.region[x] {
                    continue;
                }
                seen[x] = true;
                stack.extend(p.blocks[x].exit.successors());
            }
            // missed by some way: the region's end is reached without the block
            let mut seen = vec![false; n];
            let mut stack = vec![first];
            while let Some(x) = stack.pop() {
                if x == m || seen[x] {
                    continue;
                }
                if !site.region[x] || p.blocks[x].exit.successors().is_empty() {
                    return false;
                }
                seen[x] = true;
                stack.extend(p.blocks[x].exit.successors());
            }
            true
        })
    }

    // ---- results ----

    fn set(&mut self, v: Option<Value>, val: Val) {
        if let Some(v) = v {
            self.vals.insert(v, val);
        }
    }

    /// Writes VGPR `reg` (or the SGPR of a lane read), under `guard`.
    fn write(&mut self, inst: &Inst, reg: Reg, x: V, guard: Option<V>) {
        let x = match (Self::sdwa_dst(inst), reg) {
            (Some((sel, unused)), Reg::V(_)) => self.place_bits(inst, reg, x, sel, unused),
            _ => x,
        };
        self.write_placed(inst, reg, x, guard);
    }

    /// [`Self::write`] of a dword already placed (SDWA applied).
    fn write_placed(&mut self, inst: &Inst, reg: Reg, x: V, guard: Option<V>) {
        let Some(new) = inst.write(reg) else { return };
        // (the register's old value is the register's, not what the scalars made)
        let free = std::mem::replace(&mut self.free_on, false);
        if free && matches!(reg, Reg::V(_)) {
            self.free.insert(new, x);
        }
        let x = match (guard, reg) {
            (Some(g), Reg::V(_)) => {
                let old = self.kept(inst, reg, false);
                self.s.m.select(self.cur, g, x, old)
            }
            _ => x,
        };
        self.free_on = free;
        self.vals.insert(new, Val::I32(x));
    }

    /// What the lanes outside a guard keep in VGPR `reg`, as `inst` reads it: its value as
    /// an i32, or as an f32 (`float`); zero where it has no DXIL form (the validator
    /// refuses reads of undef).
    fn kept(&mut self, inst: &Inst, reg: Reg, float: bool) -> V {
        let o = inst.read(reg);
        let read = o.is_some_and(|o| self.read_phis.contains(&o));
        let old = match o.map(|o| if float { self.float_of(o) } else { self.i32_of(o) }) {
            Some(Ok(o)) => o,
            _ if float => self.s.m.f32(0),
            _ => self.s.m.i32(0),
        };
        // What lanes outside the guard keep is zero where it has no DXIL form, so keeping
        // a join does not make it read: an edge that brings it no value gives those lanes
        // zero either way ([`Self::live_edges`]).
        if let Some(o) = o.filter(|_| !read) {
            self.read_phis.remove(&o);
        }
        old
    }

    /// The SDWA destination selection: a byte or word, and what the other
    /// bits get (0 zeros, 1 the sign above the field, 2 the old bits).
    fn sdwa_dst(inst: &Inst) -> Option<(u8, u8)> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let s = v.sdwa?;
        (s.dst_sel < 6).then_some((s.dst_sel, s.dst_unused))
    }

    /// The low byte or word of `x` placed at `sel` in VGPR `reg`.
    fn place_bits(&mut self, inst: &Inst, reg: Reg, x: V, sel: u8, unused: u8) -> V {
        let c = self.cur;
        let (width, at) = if sel < 4 {
            (8u32, 8 * u32::from(sel))
        } else {
            (16, 16 * u32::from(sel - 4))
        };
        let left = self.s.m.i32(32 - width);
        let t = self.s.m.bin(c, Bin::Shl, x, left);
        let right = self.s.m.i32(32 - width - at);
        if unused == 1 {
            // Bits below the field shift in as zeros.
            return self.s.m.bin(c, Bin::AShr, t, right);
        }
        let field = self.s.m.bin(c, Bin::LShr, t, right);
        if unused != 2 {
            return field;
        }
        let old = match inst.read(reg).map(|o| self.i32_of(o)) {
            Some(Ok(o)) => o,
            _ => self.s.m.i32(0),
        };
        let keep = self.s.m.i32(!((((1u64 << width) - 1) as u32) << at));
        let old = self.s.m.bin(c, Bin::And, old, keep);
        self.s.m.bin(c, Bin::Or, old, field)
    }

    fn write_f(&mut self, inst: &Inst, f: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let mut f = f;
        match v.omod {
            0 => {}
            k => {
                let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(k)];
                let c = self.s.m.f32(factor.to_bits());
                f = self.s.m.bin(self.cur, Bin::Mul, f, c);
            }
        }
        if v.clamp {
            f = self.unary(7, f);
        }
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a float result outside a VGPR");
        };
        let reg = Reg::V(reg);
        match (guard, Self::sdwa_dst(inst), inst.write(reg)) {
            // The register's new value as a float too, which its float reads take as it is.
            (None, None, Some(new)) => {
                let x = self.as_int(f);
                self.write(inst, reg, x, None);
                self.floats.insert(new, f);
            }
            // Under a guard, the pick between the result and the old value is made on
            // floats, and the next float read takes it without a cast back. The bits are
            // the same as those of a pick between i32s: a bitcast is one-to-one on 32
            // bits and a select moves bits without looking at them. Its i32 form goes
            // when nothing reads it (`opt::DEAD`).
            (Some(g), None, Some(new)) => {
                // (the register's old value is the register's, not what the scalars made)
                let free = std::mem::replace(&mut self.free_on, false);
                if free {
                    let x = self.as_int(f);
                    self.free.insert(new, x);
                }
                let old = self.kept(inst, reg, true);
                let picked = self.s.m.select(self.cur, g, f, old);
                let x = self.as_int(picked);
                self.free_on = free;
                self.vals.insert(new, Val::I32(x));
                self.floats.insert(new, picked);
            }
            _ => {
                let x = self.as_int(f);
                self.write(inst, reg, x, guard);
            }
        }
        Ok(())
    }

    fn write_i(&mut self, inst: &Inst, x: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.clamp || v.omod != 0 {
            return Err("integer output modifiers");
        }
        match v.dst {
            Some(Operand::Vector { reg, .. }) => self.write(inst, Reg::V(reg), x, guard),
            Some(Operand::Scalar { code, .. }) => self.write(inst, Reg::S(code), x, None),
            _ => return Err("a result without a register"),
        }
        Ok(())
    }

    /// Starts code only the lanes where `guard` holds run (a store under a
    /// lane guard): returns where it started and the join block.
    fn begin_guarded(&mut self, guard: Option<V>) -> Option<(usize, usize)> {
        let g = guard?;
        let (then, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(self.cur, Term::CondBr(g, then, join));
        let head = self.cur;
        self.cur = then;
        Some((head, join))
    }

    /// Ends guarded code; each (value inside, value outside) becomes a phi.
    fn end_guarded(&mut self, at: Option<(usize, usize)>, values: &[(V, V)]) -> Vec<V> {
        let Some((head, join)) = at else {
            return values.iter().map(|v| v.0).collect();
        };
        let then = self.cur;
        self.s.m.terminate(then, Term::Br(join));
        self.cur = join;
        values
            .iter()
            .map(|&(inside, outside)| {
                let ty = self.s.m.type_of(inside);
                let phi = self.s.m.phi(join, ty);
                self.s.m.set_phi(phi, vec![(inside, then), (outside, head)]);
                phi
            })
            .collect()
    }

    /// Code that depends on the lane layout: wave operations, and in compute
    /// the console's wave size (lanes are thread ids in group order there).
    /// Pixel lanes match only within a quad.
    fn cross_lane(&mut self, quad: bool) -> Result<(), Why> {
        if self.s.mesh.is_some() {
            // shortcut: no wave size for mesh shaders in SM 6.6, so host
            // lanes cannot follow the console's; emulate through group-shared
            // memory if mesh programs turn out to need these.
            return Err("a cross-lane operation in a mesh shader");
        }
        if self.s.threads.is_none() && !(quad && self.s.pixel) {
            return Err("a cross-lane operation outside compute");
        }
        debug_assert!(self.s.threads.is_none() || self.console_lanes);
        self.s.flags |= flags::WAVE_OPS;
        Ok(())
    }

    /// Component `c` of the thread id in the group, from the console thread index
    /// (`console_thread`; the group is declared as one row, `Shader::host_threads`).
    fn thread_id(&mut self, c: u8) -> Val {
        let [x, y, _] = self.s.threads.expect("compute");
        let f = self.console_thread();
        let e = self.s.entry;
        let (xk, yk, xy) = (self.s.m.i32(x), self.s.m.i32(y), self.s.m.i32(x * y));
        Val::I32(match c {
            0 => self.s.m.bin(e, Bin::URem, f, xk),
            1 => {
                let t = self.s.m.bin(e, Bin::UDiv, f, xk);
                let y = self.s.m.bin(e, Bin::URem, t, yk);
                if let Some(tile) = &self.cascade { self.s.m.bin(e, Bin::Add, y, tile.band) } else { y }
            }
            _ => self.s.m.bin(e, Bin::UDiv, f, xy),
        })
    }

    /// M0 as the allocation request at instruction `k` of block `alloc` sends it, made at the
    /// end of the block before it ([`mesh_counts_at`]): the scalar instructions of `alloc` it is
    /// made of, lowered there (then forgotten, for `alloc` to lower them again).
    fn hoisted_m0(&mut self, alloc: usize, k: usize) -> Result<V, Why> {
        let x = self.x;
        let insts = &x.p.blocks[alloc].insts;
        let m0 = insts[k].read(Reg::S(M0)).ok_or("an allocation request without M0")?;
        let mut need = vec![m0];
        let mut chain = Vec::new();
        for inst in insts[..k].iter().rev() {
            if inst.writes.iter().any(|w| need.contains(&w.1)) {
                chain.push(inst);
                need.extend(inst.reads.iter().map(|r| r.1));
            }
        }
        let made: Vec<Value> = chain.iter().flat_map(|i| i.writes.iter().map(|w| w.1)).collect();
        let ok = chain.iter().rev().all(|inst| matches!(inst.fields, Fields::Sop { .. }) && self.sop(inst).is_ok());
        let m0 = if ok { self.i32_of(m0) } else { Err("mesh output counts made of more than scalar arithmetic") };
        for v in made {
            self.vals.remove(&v);
            self.floats.remove(&v);
        }
        m0
    }

    /// Mesh: sets the output counts `m0` asks for (vertices | primitives << 12), no more than
    /// declared.
    fn mesh_counts(&mut self, m0: V) {
        let mesh = self.s.mesh.expect("mesh");
        let (e, void, i32t) = (self.cur, self.s.t.void, self.s.t.i32);
        let (mask, twelve) = (self.s.m.i32(0xFFF), self.s.m.i32(12));
        let high = self.s.m.bin(e, Bin::LShr, m0, twelve);
        let counts = [(m0, mesh.max_vertices), (high, mesh.max_primitives)].map(|(x, max)| {
            let (x, max) = (self.s.m.bin(e, Bin::And, x, mask), self.s.m.i32(max));
            self.s.op(e, "binary.i32", Attr::ReadNone, i32t, 40, &[x, max])
        });
        self.s.op(e, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &counts);
    }

    /// Mesh: the limits, and the counts of a program that sends none (it outputs nothing);
    /// others' at their request ([`mesh_counts_at`]).
    fn mesh_prologue(&mut self, mut mesh: super::shader::Mesh) -> Result<(), Why> {
        let threads = self.s.threads.expect("mesh")[0];
        if mesh.topology != 2 {
            return Err("a mesh shader not drawing triangles");
        }
        if threads > 128 || mesh.max_vertices > 256 || mesh.max_primitives > 256 {
            return Err("a mesh shader beyond the host's limits");
        }
        // D3D12 caps the outputs of the declared maxima at 32 KiB. Lane n
        // writes only vertex n and primitive n, so maxima past the lanes are
        // never reached: they come down to the lane count when the outputs
        // do not fit. Outputs past the cap even so keep only what the
        // pipeline's pixel program reads, once the code is lowered (`link`).
        if self.s.mesh_outputs_over() {
            mesh.max_vertices = mesh.max_vertices.min(threads);
            mesh.max_primitives = mesh.max_primitives.min(threads);
            self.s.mesh = Some(mesh);
        }
        if self.counts_at?.is_none() {
            let none = self.s.m.i32(0);
            self.mesh_counts(none);
        }
        Ok(())
    }

    /// The program's side of a mesh pipeline whose stages exchange only what its pixel
    /// program reads ([`with_link`]). The console's cap on a mesh program's outputs is
    /// above the host's, and the host takes a pixel program only with every input it
    /// declares output before it, read or not, with the same components. So a mesh program
    /// whose outputs are past the cap keeps its system values and, of its other outputs,
    /// the components the pixel program reads (those of the link; none without one), and
    /// is refused if that is past the cap too; the pixel program of such a pipeline
    /// declares only the components it reads.
    fn link(&mut self) -> Result<(), Why> {
        let (s, link) = (&mut self.s, LINK.get());
        if s.pixel && link.is_some() {
            let inputs = std::mem::take(&mut s.inputs);
            s.inputs = s.kept(inputs, &[4, 137], |e| e.usage << e.col);
        }
        if s.mesh_outputs_over() {
            let read = |e: &SigElement| e.row.and_then(|r| link.unwrap_or(0).checked_shr(r.saturating_mul(4))).unwrap_or(0) as u8;
            let (outputs, prims) = (std::mem::take(&mut s.outputs), std::mem::take(&mut s.prims));
            s.outputs = s.kept(outputs, &[171], read);
            s.prims = s.kept(prims, &[172], read);
            if s.mesh_outputs_over() {
                return Err("mesh outputs past the host's 32 KiB even with only what the pixel program reads");
            }
        }
        Ok(())
    }

    /// Mesh: the thread's index in the group, which is its vertex and
    /// primitive index.
    fn mesh_thread(&mut self) -> V {
        if let Some(f) = self.flat {
            return f;
        }
        let e = self.s.entry;
        let f = self.s.op(
            e,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            self.s.t.i32,
            96,
            &[],
        );
        self.flat = Some(f);
        f
    }

    /// The console wave size.
    fn wave(&self) -> u32 {
        if self.x.native.wave64 { 64 } else { 32 }
    }

    fn lane_index(&mut self) -> V {
        if self.s.geometry.is_some() {
            return self.s.m.i32(0);
        }
        if self.s.mesh.is_some() {
            // The console's lane: mesh code reads no other lanes, so host
            // waves need not match the console's.
            let f = self.mesh_thread();
            let m = self.s.m.i32(self.wave() - 1);
            return self.s.m.bin(self.s.entry, Bin::And, f, m);
        }
        let lane = self.s.op(self.cur, "waveGetLaneIndex", Attr::ReadOnly, self.s.t.i32, 111, &[]);
        if self.half().is_none() {
            return lane;
        }
        let k31 = self.s.m.i32(31);
        self.s.m.bin(self.cur, Bin::And, lane, k31)
    }

    /// In a console wave32 program whose host waves the driver sizes (all but compute, which
    /// declares its size): the half of a host wave this lane is in, `lane & 32`, made in the
    /// entry block. A host wave of 64 (AMD's pixel waves) holds two console waves, one in
    /// each half, and what a lane reads across lanes keeps to its own: its lane number is
    /// 0 to 31 ([`Self::lane_index`]), it reads lanes of its half ([`Self::read_lane`]),
    /// its lane masks are its half's word of a ballot ([`Self::ballot`]), and so are its
    /// wave's answers ([`Self::wave_any`]), reductions and first lane ([`Self::first_lane`]).
    /// A host wave of 32 has one half.
    fn half(&mut self) -> Option<V> {
        if !self.halved() {
            return None;
        }
        if self.half.is_none() {
            let e = self.s.entry;
            let lane = self.s.op(e, "waveGetLaneIndex", Attr::ReadOnly, self.s.t.i32, 111, &[]);
            let k32 = self.s.m.i32(32);
            self.half = Some(self.s.m.bin(e, Bin::And, lane, k32));
        }
        self.half
    }

    /// Whether a host wave may hold two console waves ([`Self::half`]).
    fn halved(&self) -> bool {
        let sized = self.x.native.wave64 || self.s.wave_size.is_some() || self.exchange.is_some() || self.halves.is_some();
        !(sized || self.s.geometry.is_some() || self.s.mesh.is_some() || LANE_PAIRS.get())
    }

    /// Whether this lane is in the upper half of its host wave ([`Self::half`]).
    fn upper(&mut self, at: usize) -> Option<V> {
        let h = self.half()?;
        let z = self.s.m.i32(0);
        Some(self.s.m.cmp(at, pred::NE, h, z))
    }

    /// The two words of a ballot of `bit` at `at`: with [`Self::half`], this lane's half's
    /// word, and no lanes above it.
    fn ballot(&mut self, at: usize, bit: V) -> (V, V) {
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let r = self.s.op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
        self.s.flags |= flags::WAVE_OPS;
        let (x, y) = (self.s.m.extract(at, r, 0), self.s.m.extract(at, r, 1));
        match self.upper(at) {
            Some(up) => (self.s.m.select(at, up, y, x), self.s.m.i32(0)),
            None => (x, y),
        }
    }

    /// Whether `bit` holds in some lane of this lane's wave (`any`), or in every lane: with
    /// [`Self::half`], of its half.
    fn wave_any(&mut self, at: usize, bit: V, any: bool) -> V {
        self.s.flags |= flags::WAVE_OPS;
        if self.half().is_none() {
            let (name, code) = if any { ("waveAnyTrue", 113) } else { ("waveAllTrue", 114) };
            return self.s.op(at, name, Attr::NoUnwind, self.s.t.i1, code, &[bit]);
        }
        let set = if any {
            bit
        } else {
            let t = self.s.m.bool(true);
            self.s.m.bin(at, Bin::Xor, bit, t)
        };
        let (word, _) = self.ballot(at, set);
        let z = self.s.m.i32(0);
        self.s.m.cmp(at, if any { pred::NE } else { pred::EQ }, word, z)
    }

    /// At per-lane branch `b`, taken where `cond` holds, whose one way leads into a region that
    /// reads across lanes and is entered from `b` alone: the lanes going in, by a quad exchange
    /// (pixel) or a ballot of `cond` while the lanes at `b` are still there, for the reads in
    /// it ([`Self::gate`]). Elsewhere the host's read stands.
    fn note_presence(&mut self, b: usize, cond: V, taken: usize, not_taken: usize) {
        let (p, st) = (self.x.p, self.x.st);
        let reading = self.reading.get_or_init(|| {
            let reads = |i: &crate::ir::Inst| {
                matches!(i.name(), "ds_swizzle_b32" | "ds_bpermute_b32" | "v_permlane16_b32" | "v_permlanex16_b32")
                    || matches!(&i.fields, Fields::Valu(v) if v.dpp.is_some())
            };
            let mut r = lane_regions(st).unwrap_or_default();
            r.retain(|(_, r)| (0..r.len()).any(|k| r[k] && p.blocks[k].insts.iter().any(reads)));
            r
        });
        let Some((_, region)) = reading.iter().find(|r| r.0 == b) else { return };
        let region = region.clone();
        if self.s.pixel && !region[b] && super::by_hash::current_lowering().fire_swizzle {
            if let LaneExit::Branch { when, .. } = st.exits[b]
                && st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_) | Atom::QuadLive(_)))
            {
                return;
            }
            // A later discard may prevent the join from post-dominating the branch.
            // Track each single-entry arm only up to the join.
            for first in [taken, not_taken] {
                if !region[first] || p.blocks[first].preds.as_slice() != [b] { continue; }
                let arm: Vec<_> = region.iter().enumerate()
                    .map(|(q, &inside)| inside && crate::ir::dominates(&self.idom, first, q)).collect();
                if arm.iter().enumerate().any(|(q, &inside)| {
                    inside && p.blocks[q].insts.iter().any(|i| i.name() == "ds_swizzle_b32")
                }) {
                    self.record_presence(b, cond, taken, not_taken, &arm);
                }
            }
            return;
        }
        self.record_presence(b, cond, taken, not_taken, &region);
    }

    fn record_presence(&mut self, b: usize, cond: V, taken: usize, not_taken: usize, region: &[bool]) {
        let p = self.x.p;
        self.presence.retain(|k, _| !region[*k]);
        let outer = self.presence.get(&b).copied();
        // A discard can retire entire quads. The surviving quads still
        // need a presence mask for a later divergent swizzle, even
        // though the wave as a whole is no longer present.
        let whole = self.s.pixel && self.quad_whole.get_or_insert_with(|| quad_blocks(self.x.st))
            .as_ref().is_some_and(|w| w.get(b) == Some(&true));
        let (first, way) = match (region[taken], region[not_taken]) {
            (true, false) => (taken, cond),
            (false, true) => (not_taken, {
                let t = self.s.m.bool(true);
                self.s.m.bin(self.cur, Bin::Xor, cond, t)
            }),
            _ => return,
        };
        let apart = (0..region.len())
            .any(|q| region[q] && p.blocks[q].preds.iter().any(|&f| !region[f] && (f, q) != (b, first)));
        if apart || self.s.pixel && !whole && outer.is_none() || self.exchange.is_some() || self.s.mesh.is_some() {
            return;
        }
        let c = self.cur;
        let lanes = if self.s.pixel {
            // (a lane that left at a branch above is read as 0 by that branch's record)
            let (one, z) = (self.s.m.i32(1), self.s.m.i32(0));
            let bit = self.s.m.select(c, way, one, z);
            // In a nested branch a quad read can return arbitrary bits
            // from an absent source. Keep those bits out of other lanes'
            // positions before applying the outer presence mask.
            let read = |l: &mut Self, q| {
                let x = l.quad_read(bit, [q; 4]);
                if outer.is_some() { l.s.m.bin(c, Bin::And, x, one) } else { x }
            };
            let mut bits = read(self, 0);
            for q in 1..4 {
                let at = read(self, q);
                let sh = self.s.m.i32(q);
                let at = self.s.m.bin(c, Bin::Shl, at, sh);
                bits = self.s.m.bin(c, Bin::Or, bits, at);
            }
            [outer.map_or(bits, |[o, _]| self.s.m.bin(c, Bin::And, o, bits)); 2]
        } else {
            // (the ballot counts only the lanes there)
            let four = self.s.m.named_struct("dx.types.fouri32", vec![self.s.t.i32; 4]);
            let r = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[way]);
            [self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1)]
        };
        self.presence.extend((0..region.len()).filter(|&q| region[q]).map(|q| (q, lanes)));
    }

    /// `r`, read across lanes from host lane `src` (in a pixel program, quad position `src & 3`,
    /// if `quad`), where `on` (None: always) says the read writes: with the read of a lane that
    /// left by a branch above ([`Self::note_presence`]) giving 0 where `zero`, else not written.
    fn gate(&mut self, r: V, on: Option<V>, src: Option<V>, quad: bool, zero: bool) -> (V, Option<V>) {
        let Some(&[lo, hi]) = self.presence.get(&self.cur_ir) else {
            // (no record where a lane may have left: the branch is taken by the whole wave, as
            // for a lane read at a computed lane)
            if matches!(self.x.native.io, StageIo::Cs(_))
                && !SPLIT_JOINS.get()
                && (self.whole_blocks().is_some_and(|w| !w[self.cur_ir]) || lane_loop(self.x.st, self.cur_ir))
            {
                need(self.cur_ir);
                self.split_join_needed.set(true);
            }
            return (r, on);
        };
        let Some(src) = src.filter(|_| quad || !self.s.pixel) else { return (r, on) };
        let (c, one, z) = (self.cur, self.s.m.i32(1), self.s.m.i32(0));
        let m = self.s.m.i32(if self.s.pixel { 3 } else { 31 });
        let word = if self.s.pixel {
            lo
        } else {
            let high = self.s.m.cmp(c, pred::IUGT, src, m);
            self.s.m.select(c, high, hi, lo)
        };
        let at = self.s.m.bin(c, Bin::And, src, m);
        let bits = self.s.m.bin(c, Bin::LShr, word, at);
        let bit = self.s.m.bin(c, Bin::And, bits, one);
        let here = self.s.m.cmp(c, pred::NE, bit, z);
        if zero {
            return (self.s.m.select(c, here, r, z), on);
        }
        (r, Some(on.map_or(here, |on| self.s.m.bin(c, Bin::And, on, here))))
    }

    /// The quad position each lane reads by `pattern`, a 2-bit selector per position.
    fn quad_at(&mut self, pattern: u32) -> V {
        if pattern == (pattern & 3) * 0x55 {
            return self.s.m.i32(pattern & 3);
        }
        let c = self.cur;
        let pattern = self.s.m.i32(pattern);
        let (lane, three, one) = (self.lane_index(), self.s.m.i32(3), self.s.m.i32(1));
        let pos = self.s.m.bin(c, Bin::And, lane, three);
        let sh = self.s.m.bin(c, Bin::Shl, pos, one);
        let at = self.s.m.bin(c, Bin::LShr, pattern, sh);
        self.s.m.bin(c, Bin::And, at, three)
    }

    /// `x` as a cross-lane read takes it from each lane: 0 in a lane outside EXEC, here its
    /// guard (as `ds_swizzle`, the permutes, and DPP and `v_permlane*` without fetch-inactive
    /// and with bound control read such a lane). The guard is each lane's own EXEC bit, so
    /// this is right where every lane of the wave is at the instruction; a lane that left
    /// through a branch is [`Self::gate`]'s.
    fn off_lanes_zero(&mut self, x: V, guard: Option<V>) -> V {
        let Some(g) = guard else { return x };
        let z = self.s.m.i32(0);
        self.s.m.select(self.cur, g, x, z)
    }

    /// Of a cross-lane read through `read`, whether the lane it reads is in EXEC (its guard),
    /// for one that leaves the reading lane unwritten there (DPP and `v_permlane*` without
    /// fetch-inactive or bound control); `None` with no guard.
    fn source_on(&mut self, guard: Option<V>, read: impl FnOnce(&mut Self, V) -> V) -> Option<V> {
        let g = guard?;
        let (one, z) = (self.s.m.i32(1), self.s.m.i32(0));
        let bit = self.s.m.select(self.cur, g, one, z);
        let at = read(self, bit);
        Some(self.s.m.cmp(self.cur, pred::NE, at, z))
    }

    /// `x` of lane `src` (in this lane's quad) through quad reads, whose
    /// lane must be a constant.
    fn quad_pick(&mut self, x: V, src: V) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let c = self.cur;
        let three = self.s.m.i32(3);
        let q = self.s.m.bin(c, Bin::And, src, three);
        let mut r = x;
        for n in 0..4 {
            let kn = self.s.m.i32(n);
            let read = self.s.op(
                c,
                "quadReadLaneAt.i32",
                Attr::NoUnwind,
                self.s.t.i32,
                122,
                &[x, kn],
            );
            let is = self.s.m.cmp(c, pred::EQ, q, kn);
            r = self.s.m.select(c, is, read, r);
        }
        r
    }

    /// A pixel program's read of `x` across its quad: the lane at quad position `p` takes `x`
    /// of quad position `pick[p]`, the same pattern in every quad. On the console a cross-lane
    /// read takes its source lane's value whether or not that lane is a helper lane; the
    /// host's quad operations read helper lanes as any other, where a wave read of a helper
    /// lane (`WaveReadLaneAt`) has no defined value. A pattern that is one lane for the
    /// whole quad is a quad read of that lane; one that is a fixed exchange (across x,
    /// across y, the diagonal) is that quad operation; any other takes, by this lane's
    /// position, its own value or that of one such exchange.
    fn quad_read(&mut self, x: V, pick: [u32; 4]) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let c = self.cur;
        let i32t = self.s.t.i32;
        if pick.iter().all(|&q| q == pick[0]) {
            let k = self.s.m.i32(pick[0]);
            return self.s.op(c, "quadReadLaneAt.i32", Attr::NoUnwind, i32t, 122, &[x, k]);
        }
        // the exchange each position reads through: 0 its own lane, 1 across x, 2 across y,
        // 3 the diagonal
        let by: [u32; 4] = std::array::from_fn(|p| pick[p] ^ p as u32);
        // Only the top-left pixel stores EarlyComposite's quad average.
        // Native AMD lost the neighbors with chained quad exchanges.
        // Lane 0 needs the row sums from lanes 0 and 2, which in turn
        // need the samples from lanes 1 and 3 respectively.
        if super::by_hash::current_lowering().composite_quad {
            if by == [2; 4] {
                let pos = self.quad_position();
                let delta = self.s.m.i32(2);
                let src = self.s.m.bin(c, Bin::Xor, pos, delta);
                return self.quad_pick(x, src);
            }
            if by == [1; 4] {
                let lane = self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
                let bottom = self.quad_read(lane, [2; 4]);
                let is_bottom = self.s.m.cmp(c, pred::EQ, lane, bottom);
                let right = self.quad_read(x, [1; 4]);
                let diagonal = self.quad_read(x, [3; 4]);
                return self.s.m.select(c, is_bottom, diagonal, right);
            }
        }
        let mut across = [None; 4];
        across[0] = Some(x);
        for &d in &by {
            if across[d as usize].is_none() {
                let op = self.s.m.i8(d as u8 - 1);
                across[d as usize] = Some(self.s.op(c, "quadOp.i32", Attr::NoUnwind, i32t, 123, &[x, op]));
            }
        }
        let read = |d: u32| across[d as usize].expect("made above");
        if by.iter().all(|&d| d == by[0]) {
            return read(by[0]);
        }
        let pos = self.quad_position();
        let mut r = read(by[0]);
        for p in 1..4u32 {
            if by[p as usize] != by[0] {
                let kp = self.s.m.i32(p);
                let is = self.s.m.cmp(c, pred::EQ, pos, kp);
                r = self.s.m.select(c, is, read(by[p as usize]), r);
            }
        }
        r
    }

    /// `x`, the value of the VGPR value `v`, in lanes 0, 1 and 2 of this lane's quad (lanes
    /// 4k..4k+3: a program with such samples keeps the console's lanes, [`implicit_derivatives`]),
    /// for a compute program's sample with derivatives.
    ///
    /// The console's sampler takes them from the registers of the quad's lanes, those outside
    /// EXEC there included, which hold what they last wrote; a host lane that is not at the
    /// read has no value to give. So the lanes are read in the block [`quad_block`] picks.
    fn quad_lanes(&mut self, v: Value, x: V, masked: bool) -> [V; 3] {
        self.s.flags |= flags::WAVE_OPS;
        let every = self.quad_every.get_or_insert_with(|| all_lane_blocks(self.x.st));
        // (a program input: there on entry)
        let made = self.def_block.get(&v).copied();
        let mut at = match quad_block(&self.x.p.blocks, &self.rpo, every.as_deref(), self.cur_ir, made) {
            Some(d) if d != self.cur_ir => self.tail[d].unwrap_or(self.cur),
            Some(_) => self.cur,
            None => self.s.entry,
        };
        let i32t = self.s.t.i32;
        // read earlier: the value as made there (`x` may be made here of it)
        let x = if at == self.cur {
            x
        } else {
            match self.vals.get(&v) {
                Some(&Val::I32(y)) => y,
                Some(&Val::Bit(b)) => self.s.m.cast(at, Cast::ZExt, b, i32t),
                _ => {
                    at = self.cur;
                    x
                }
            }
        };
        if masked {
            // A masked-out neighbor never supplied its sample coordinates.
            // Substitute the reference's zero for missing coordinates instead
            // of consuming an undefined WaveReadLaneAt result. Taps
            // in the same DXIL block share the ballot and source indices.
            let sources = match self.quad_sources {
                Some((block, sources)) if block == at => sources,
                _ => {
                    let lane = self.s.op(at, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
                    let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                    let all = self.s.m.bool(true);
                    let bits = self.s.op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[all]);
                    let lo = self.s.m.extract(at, bits, 0);
                    let hi = self.s.m.extract(at, bits, 1);
                    let width = self.s.m.i32(32);
                    let low = self.s.m.cmp(at, pred::IULT, lane, width);
                    let word = self.s.m.select(at, low, lo, hi);
                    let mask = self.s.m.i32(28);
                    let shift = self.s.m.bin(at, Bin::And, lane, mask);
                    let live = self.s.m.bin(at, Bin::LShr, word, shift);
                    let align = self.s.m.i32(!3);
                    let first = self.s.m.bin(at, Bin::And, lane, align);
                    let sources = [0, 1, 2].map(|k| {
                        let bit = self.s.m.i32(1 << k);
                        let bit = self.s.m.bin(at, Bin::And, live, bit);
                        let zero = self.s.m.i32(0);
                        let present = self.s.m.cmp(at, pred::NE, bit, zero);
                        let offset = self.s.m.i32(k);
                        let src = self.s.m.bin(at, Bin::Or, first, offset);
                        (src, present)
                    });
                    self.quad_sources = Some((at, sources));
                    sources
                }
            };
            return sources.map(|(src, present)| {
                let read = self.s.op(at, "waveReadLaneAt.i32", Attr::NoUnwind, i32t, 117, &[x, src]);
                let zero = self.s.m.i32(0);
                self.s.m.select(at, present, read, zero)
            });
        }
        let lane = self.s.op(at, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let not3 = self.s.m.i32(!3);
        let first = self.s.m.bin(at, Bin::And, lane, not3);
        let mut r = [x; 3];
        for (k, slot) in r.iter_mut().enumerate() {
            let src = if k == 0 {
                first
            } else {
                let kk = self.s.m.i32(k as u32);
                self.s.m.bin(at, Bin::Or, first, kk)
            };
            *slot = self.s.op(at, "waveReadLaneAt.i32", Attr::NoUnwind, i32t, 117, &[x, src]);
        }
        r
    }

    /// This pixel lane's position in its quad (0 top left, 1 top right, 2 bottom left, 3
    /// bottom right): the quad lane whose lane index is this lane's, asked at the program's
    /// entry, where every lane of the quad is.
    fn quad_position(&mut self) -> V {
        if let Some(p) = self.quad_pos {
            return p;
        }
        let e = self.s.entry;
        let i32t = self.s.t.i32;
        let lane = self.s.op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let mut pos = self.s.m.i32(0);
        for n in 1..4 {
            let kn = self.s.m.i32(n);
            let theirs = self.s.op(e, "quadReadLaneAt.i32", Attr::NoUnwind, i32t, 122, &[lane, kn]);
            let is = self.s.m.cmp(e, pred::EQ, theirs, lane);
            pos = self.s.m.select(e, is, kn, pos);
        }
        self.quad_pos = Some(pos);
        pos
    }

    /// [`Atom::QuadLive`] of the live mask `v`: whether some lane of this lane's quad is
    /// live, the lane's condition for going on past the kill that wrote `v`.
    ///
    /// Taken at the kill's branch, in the block that writes `v`, where the lanes of a quad
    /// are there together ([`quad_blocks`]): this lane's live bit, asked of the four lanes
    /// of the quad. A host helper lane counts as not live (the console's live mask starts
    /// as EXEC before whole-quad mode, without its helpers). The lanes of a quad with a
    /// live lane go on, as in the console's whole-quad mode; those of the other quads leave
    /// there, as they are out of the console's EXEC from there on.
    ///
    /// Everywhere else it is true: a lane past the kill's branch has gone on there, so it
    /// holds, and other lanes do not ask (it stands in what the lanes past it know). Where
    /// a quad's lanes may be apart at the kill (in a per-lane branch), a lane cannot ask
    /// the others: there every lane goes on, the killed ones until the export, which
    /// discards them (approximate: the lanes of a quad without a live lane run on where the
    /// console's are out of EXEC).
    fn quad_live(&mut self, v: Value) -> Result<V, Why> {
        if let Some(&q) = self.quad_live.get(&v) {
            return Ok(q);
        }
        let t = self.s.m.bool(true);
        let at = self.def_block.get(&v).copied();
        if !self.s.pixel || at != Some(self.cur_ir) {
            return Ok(t);
        }
        let whole = self.quad_whole.get_or_insert_with(|| quad_blocks(self.x.st));
        let live = self.x.st.masks.get(&v).copied();
        let (true, Some(live)) = (whole.as_ref().is_some_and(|w| w[self.cur_ir]), live) else {
            if self.quad_live_on.insert(v) {
                LIVE_QUADS.with(|n| n.set([n.get()[0], n.get()[1] + 1]));
            }
            return Ok(t);
        };
        let c = self.cur;
        let own = self.boolean(live, c)?;
        self.s.flags |= flags::WAVE_OPS;
        let helper = self.s.op(c, "isHelperLane.i1", Attr::ReadOnly, self.s.t.i1, 221, &[]);
        let not_helper = self.s.m.bin(c, Bin::Xor, helper, t);
        let own = self.s.m.bin(c, Bin::And, own, not_helper);
        let own = self.s.m.cast(c, Cast::ZExt, own, self.s.t.i32);
        // the quad's lanes: this one's and across x, then that and across y
        let mut any = own;
        for d in 0..2 {
            let op = self.s.m.i8(d);
            let other = self.s.op(c, "quadOp.i32", Attr::NoUnwind, self.s.t.i32, 123, &[any, op]);
            any = self.s.m.bin(c, Bin::Or, any, other);
        }
        let z = self.s.m.i32(0);
        let q = self.s.m.cmp(c, pred::NE, any, z);
        LIVE_QUADS.with(|n| n.set([n.get()[0] + 1, n.get()[1]]));
        self.quad_live.insert(v, q);
        Ok(q)
    }

    /// [from larp/main 9d5ce7a8] `v_readfirstlane_b32`'s result `first` of `own` in a pixel
    /// shader: a helper lane takes its own value instead.
    ///
    /// On the console, whole-quad mode puts helper lanes in EXEC, so a waterfall loop (read the
    /// first lane's value, run the lanes with that value, take them out of EXEC) serves helper
    /// lanes too. On the host, wave operations leave helper lanes out: once only helper lanes
    /// are left in such a loop, `WaveReadLaneFirst` reads no lane, no lane matches, and the loop
    /// runs to [`LOOP_LIMIT`] in every such lane: draws of 0.3 to 1.3 s each, then DEVICE_HUNG.
    /// With its own value a helper lane matches in the first pass and leaves; what a helper lane
    /// computes only feeds derivatives, and its stores are dropped.
    fn helper_reads_own(&mut self, own: V, first: V) -> V {
        if !self.s.pixel {
            return first;
        }
        let c = self.cur;
        let helper = self.s.op(c, "isHelperLane.i1", Attr::ReadOnly, self.s.t.i1, 221, &[]);
        self.s.m.select(c, helper, own, first)
    }

    /// `x` in the first lane of this lane's console wave where `guard` holds, and whether it
    /// has such a lane: the console reads the first lane of EXEC, and a lane that got here
    /// with EXEC clear (a guard, not a branch) is not one. With none, `x` of the wave's first
    /// lane here. With [`Self::half`] each half reads its own: what a console wave reads once
    /// for itself (the bits a loop over a wave OR has left, a light's index) is not the other
    /// wave's.
    fn first_lane(&mut self, x: V, guard: Option<V>) -> (V, V) {
        let c = self.cur;
        let i32t = self.s.t.i32;
        self.s.flags |= flags::WAVE_OPS;
        let up = self.upper(c);
        // (a guarded read in halves takes each half's first lane from the ballot)
        let first = (guard.is_none() || up.is_none()).then(|| self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x]));
        if let (Some(first), None, None) = (first, guard, up) {
            return (first, self.s.m.bool(true));
        }
        let g = guard.unwrap_or_else(|| self.s.m.bool(true));
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let r = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[g]);
        let (lo, hi) = (self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1));
        let (z, k32) = (self.s.m.i32(0), self.s.m.i32(32));
        // FirstbitLo (dx.op 32): the lowest set bit
        let fhi = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[hi]);
        let fhi = self.s.m.bin(c, Bin::Add, fhi, k32);
        // each half's first lane, read at a lane the whole host wave agrees on (a lane that
        // differs between lanes costs a loop); a half with none reads lane 31 (FirstbitLo of 0
        // is -1), and the read is not used. Unguarded, the lower half's is the host wave's.
        let hi_first = up.map(|_| self.s.op(c, "waveReadLaneAt.i32", Attr::NoUnwind, i32t, 117, &[x, fhi]));
        if let (Some(up), Some(hi_first), Some(first)) = (up, hi_first, first) {
            return (self.s.m.select(c, up, hi_first, first), self.s.m.bool(true));
        }
        let flo = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[lo]);
        let in_lo = self.s.m.cmp(c, pred::NE, lo, z);
        let in_hi = self.s.m.cmp(c, pred::NE, hi, z);
        if let (Some(up), Some(hi_first)) = (up, hi_first) {
            let k31 = self.s.m.i32(31);
            let at = self.s.m.bin(c, Bin::And, flo, k31);
            let lo_first = self.s.op(c, "waveReadLaneAt.i32", Attr::NoUnwind, i32t, 117, &[x, at]);
            return (self.s.m.select(c, up, hi_first, lo_first), self.s.m.select(c, up, in_hi, in_lo));
        }
        let any = self.s.m.bin(c, Bin::Or, in_lo, in_hi);
        let lane = self.s.m.select(c, in_lo, flo, fhi);
        // no lane in EXEC: read this lane (one that is here); the read is not used
        // (lane pairs: lane 0, which is here as every lane is, so that the lane read is one
        // value for the wave)
        let me = if LANE_PAIRS.get() { z } else { self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]) };
        let lane = self.s.m.select(c, any, lane, me);
        // (a host lane: not `read_lane`'s console lane)
        let at = self.s.op(c, "waveReadLaneAt.i32", Attr::NoUnwind, i32t, 117, &[x, lane]);
        (self.s.m.select(c, any, at, first.expect("whole host waves read it")), any)
    }

    /// Whether the descriptor `load` reads may differ between the halves of a host wave
    /// ([`Self::half`]): its address is made from what a wave operation gave (a lane's value,
    /// the first lane's, a lane mask read as a number), which each half has of its own. Its
    /// handle is then non-uniform, as a waterfall loop's is.
    fn per_half(&self, load: Site) -> bool {
        if !self.halved() || self.scalar.get(&load).is_none_or(|a| a.dynamic.is_none()) {
            return false;
        }
        let p = self.x.p;
        // (the scalars the load reads: `dynamic` is what the lanes held where a first lane
        // gave it)
        let mut stack: Vec<Value> = p.blocks[load.0].insts[load.1].reads.iter().map(|r| r.1).collect();
        let mut seen = HashSet::new();
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let Some(&(b, i)) = self.phi_at.get(&v) {
                stack.extend(&p.blocks[b].phis[i].args);
                continue;
            }
            let writer = |&b: &usize| p.blocks[b].insts.iter().find(|q| q.writes.iter().any(|w| w.1 == v));
            let Some(inst) = self.def_block.get(&v).and_then(writer) else {
                continue; // a program input
            };
            // a vector instruction's scalar (a lane read, a compare's mask), or EXEC's
            if inst.name().starts_with("v_") || inst.read(Reg::S(EXEC)).is_some() {
                return true;
            }
            stack.extend(inst.reads.iter().map(|r| r.1));
        }
        false
    }

    /// `x` of console lane `lane` ([`Self::half`]: of this lane's half).
    fn read_lane(&mut self, x: V, lane: V) -> V {
        let lane = match self.half() {
            Some(h) => self.s.m.bin(self.cur, Bin::Or, lane, h),
            None => lane,
        };
        self.s.op(self.cur, "waveReadLaneAt.i32", Attr::NoUnwind, self.s.t.i32, 117, &[x, lane])
    }

    /// The lane read `inst` (`x` of console lane `lane`) of a console
    /// wave run as two host waves, in a block every lane runs. As one read alone: the lane
    /// that holds the value stores it to LDS, the group meets, every lane loads it, and the
    /// group meets again before the dword is written anew. The reads that follow it in the
    /// block, of the same lane and of values that already stand (SSA: the same then as where
    /// the read is), are fetched with it, each through a dword of its own, between the same
    /// two barriers; they take their value from here when their turn comes.
    fn lane_reads(&mut self, inst: &Inst, x: V, lane: V) -> V {
        let b = self.cur_ir;
        if let Some(&r) = self.lane_batch.get(&(b, inst.machine.offset)) {
            return r;
        }
        let (first, per) = self.batch_slots.expect("checked by the caller");
        let insts = &self.x.p.blocks[b].insts;
        let at = insts.iter().position(|q| std::ptr::eq(q, inst)).unwrap_or(insts.len());
        let mut batch: Vec<(usize, V)> = vec![(inst.machine.offset, x)];
        let src0 = self.src0.take();
        for (j, q) in insts.iter().enumerate().skip(at + 1) {
            if batch.len() as u32 == per {
                break;
            }
            let in_section = self.sections.get(&b).is_some_and(|m| m.iter().any(|(&s, sec)| j >= s && j <= sec.end));
            if q.name() != "v_readlane_b32" || in_section {
                continue;
            }
            // (a value written between here and the read does not stand yet)
            if let (Ok(xq), Ok(lq)) = (self.src(q, 0), self.src(q, 1))
                && lq == lane
            {
                batch.push((q.machine.offset, xq));
            }
        }
        self.src0 = src0;
        // this console wave's dwords
        let e = self.s.entry;
        let thread = self.console_thread();
        let six = self.s.m.i32(6);
        let wave = self.s.m.bin(e, Bin::LShr, thread, six);
        let n = self.s.m.i32(per);
        let skip = self.s.m.bin(e, Bin::Mul, wave, n);
        let k0 = self.s.m.i32(first);
        let base = self.s.m.bin(e, Bin::Add, k0, skip);
        let cl = self.console_lane();
        let is = self.s.m.cmp(self.cur, pred::EQ, cl, lane);
        let lds = self.s.lds();
        let guarded = self.begin_guarded(Some(is));
        for (k, &(_, v)) in batch.iter().enumerate() {
            let kk = self.s.m.i32(k as u32);
            let index = self.s.m.bin(self.cur, Bin::Add, base, kk);
            let ptr = self.s.m.element(self.cur, lds, index);
            self.s.m.store(self.cur, ptr, v);
        }
        self.end_guarded(guarded, &[]);
        let c = self.cur;
        self.group_sync(c);
        let mut mine = x;
        for (k, &(offset, _)) in batch.iter().enumerate() {
            let kk = self.s.m.i32(k as u32);
            let index = self.s.m.bin(c, Bin::Add, base, kk);
            let ptr = self.s.m.element(c, lds, index);
            let r = self.s.m.load(c, ptr);
            self.lane_batch.insert((b, offset), r);
            if k == 0 {
                mine = r;
            }
        }
        // the dwords are written again only after every thread read them
        self.group_sync(c);
        mine
    }

    /// The float value of a register value.
    fn float_of(&mut self, v: Value) -> Result<V, Why> {
        if let Some(&f) = self.floats.get(&v) {
            return Ok(f);
        }
        let x = self.i32_of(v)?;
        Ok(self.as_float(x))
    }

    /// The values of VGPRs `reg..reg + n` as `inst` reads them.
    fn vgprs(&mut self, inst: &Inst, op: &Operand, n: u8) -> Result<Vec<V>, Why> {
        let Operand::Vector { reg, .. } = *op else {
            return Err("a vector operand");
        };
        (0..n)
            .map(|k| {
                let v = inst.read(Reg::V(reg + k)).ok_or("an unread operand")?;
                self.i32_of(v)
            })
            .collect()
    }

    /// Port of Darner `first_thread_init` (`water_shading:CS_TransmissionVolumetrics_Tiled`,
    /// Issue #24): ensures thread (0,0) of a compute group always initializes constant LDS
    /// setup writes even when its own pixel left early (e.g. next to boat hulls / horizon),
    /// preventing uninitialized PC shared memory from creating dark mosaic slabs on water.
    fn first_thread_init(
        &mut self,
        b: usize,
        i: usize,
        addr: Option<&Operand>,
        data: &[Operand],
        elements: &[(u32, u32)],
    ) -> Option<(V, Vec<(u32, u32)>)> {
        let StageIo::Cs(cs) = self.x.native.io else { return None };
        let p = self.x.p;
        let insts = &p.blocks[b].insts;
        let j = (0..i).rev().find(|&j| insts[j].write(Reg::S(EXEC)).is_some())?;
        let Fields::Valu(cmp) = &insts[j].fields else { return None };
        if insts[j].name() != "v_cmpx_eq_u32" {
            return None;
        }
        let place = match cmp.src.as_slice() {
            [Operand::Const(128), Operand::Vector { reg, .. }] | [Operand::Vector { reg, .. }, Operand::Const(128)] => {
                insts[j].read(Reg::V(*reg))?
            }
            _ => return None,
        };
        let input = |v: Value| {
            p.inputs.iter().find(|i| i.1 == v).and_then(|i| match i.0 {
                Reg::V(c @ 0..=2) => u8::try_from(c).ok(),
                _ => None,
            })
        };
        let mut parts: Vec<u8> = Vec::new();
        let mut open = vec![place];
        while let Some(v) = open.pop() {
            if let Some(c) = input(v) {
                parts.push(c);
                continue;
            }
            let made = p.blocks.iter().flat_map(|blk| &blk.insts).find(|k| k.writes.iter().any(|w| w.1 == v))?;
            let Fields::Valu(or) = &made.fields else { return None };
            if made.name() != "v_or_b32" || or.sdwa.is_some() || or.dpp.is_some() {
                return None;
            }
            for op in &or.src {
                let Operand::Vector { reg, .. } = op else { return None };
                open.push(made.read(Reg::V(*reg))?);
            }
            if parts.len() + open.len() > 3 {
                return None;
            }
        }
        if (0..3u8).any(|c| cs.threads[usize::from(c)] > 1 && !parts.contains(&c)) {
            return None;
        }
        let constant = |op: &Operand| -> Option<u32> {
            let Operand::Vector { reg, .. } = *op else { return None };
            let k = (j + 1..i).rev().find(|&k| insts[k].write(Reg::V(reg)).is_some())?;
            let Fields::Valu(mov) = &insts[k].fields else { return None };
            if insts[k].name() != "v_mov_b32" || mov.sdwa.is_some() || mov.dpp.is_some() {
                return None;
            }
            match mov.src.as_slice() {
                [Operand::Const(c)] => crate::resource::inline(*c),
                [Operand::Literal(x)] => Some(*x),
                _ => None,
            }
        };
        let at = constant(addr?)?;
        let mut out = Vec::new();
        for (e, &(off, w)) in elements.iter().enumerate() {
            if w != 1 {
                return None;
            }
            let bytes = at.checked_add(off)?;
            if bytes % 4 != 0 || bytes / 4 >= super::by_hash::lds_bytes(&self.x.native.code, &cs) / 4 {
                return None;
            }
            out.push((bytes, constant(data.get(e)?)?));
        }
        let flat = self.console_thread();
        let (c, zero) = (self.cur, self.s.m.i32(0));
        Some((self.s.m.cmp(c, pred::EQ, flat, zero), out))
    }

    /// LDS (thread-group shared memory) and `ds_swizzle`.
    fn ds(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            gds,
        } = &inst.fields
        else {
            unreachable!()
        };
        if *gds {
            return Err("GDS");
        }
        let name = inst.name();
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
        let dst_reg = match dst {
            Some(Operand::Vector { reg, .. }) => Some(*reg),
            _ => None,
        };
        // This tile fits one native wave. Reduce the packed depth and pixel
        // coordinates before EXEC changes at 0x468. Inactive lanes must
        // contribute the original LDS initializers, even if lane 0 exited.
        if super::by_hash::current_lowering().water_extrema && self.s.wave_size == Some(64)
            && !LANE_PAIRS.get() && self.exchange.is_none()
        {
            match (inst.machine.offset, name) {
                (0x244, "ds_write2_b32") => return Ok(()),
                (0x41c, "ds_min_u32") | (0x454, "ds_max_u32") => {
                    let min = name == "ds_min_u32";
                    let mut x = self.vgprs(inst, data.first().ok_or("tile extrema")?, 1)?[0];
                    if let Some(g) = guard {
                        let neutral = self.s.m.i32(if min { u32::MAX } else { 0 });
                        x = self.s.m.select(c, g, x, neutral);
                    }
                    let k = self.s.m.i8(if min { 2 } else { 3 });
                    let unsigned = self.s.m.i8(1);
                    self.water_extrema[min as usize] = Some(self.s.op(c, "waveActiveOp.i32", Attr::NoUnwind, self.s.t.i32, 119, &[x, k, unsigned]));
                    return Ok(());
                }
                (0x4e4, "ds_read2_b32") => {
                    let reg = dst_reg.ok_or("tile extrema read")?;
                    for (i, x) in self.water_extrema.into_iter().enumerate() {
                        self.write(inst, Reg::V(reg + i as u8), x.ok_or("tile reduction missing")?, guard);
                    }
                    return Ok(());
                }
                _ => {}
            }
        }
        if name == "ds_swizzle_b32" {
            // Bit 15 set: each lane of a quad picks a lane of it; else lanes
            // of each group of 32 combine their index with and/or/xor masks.
            let quad = quad_swizzle(offset);
            // Mesh: host quads are threads 4n..4n+3 of a 1D group, as the
            // console's, so quad-local swizzles read through quad operations.
            let mesh_quad = self.s.mesh.is_some() && quad;
            if !mesh_quad {
                self.cross_lane(quad)?;
            }
            // The source sits in the address field.
            let x = self.vgprs(inst, addr.as_ref().ok_or("a swizzle source")?, 1)?[0];
            // A source lane outside EXEC gives 0 ([`Self::off_lanes_zero`]).
            let x = self.off_lanes_zero(x, guard);
            if self.s.pixel && quad {
                // the quad position each position reads: the 2-bit selectors, or the
                // and/or/xor masks on the two low bits (the others keep the quad)
                let pick: [u32; 4] = std::array::from_fn(|p| {
                    let p = p as u32;
                    if offset & 0x8000 != 0 {
                        offset >> (2 * p) & 3
                    } else {
                        let (and, or, xor) = (offset & 3, offset >> 5 & 3, offset >> 10 & 3);
                        ((p & and) | or) ^ xor
                    }
                });
                let r = self.quad_read(x, pick);
                let pattern = (0..4).map(|q| pick[q] << (2 * q)).sum();
                let at = self.presence.contains_key(&self.cur_ir).then(|| self.quad_at(pattern));
                let (r, _) = self.gate(r, None, at, true, true);
                let reg = dst_reg.ok_or("a swizzle result")?;
                self.write(inst, Reg::V(reg), r, guard);
                return Ok(());
            }
            let lane = self.lane_index();
            let k = |l: &mut Self, v: u32| l.s.m.i32(v);
            let src = if offset & 0x8000 != 0 {
                let pick = self.quad_at(offset & 0xFF);
                let not3 = k(self, !3);
                let base = self.s.m.bin(c, Bin::And, lane, not3);
                self.s.m.bin(c, Bin::Or, base, pick)
            } else {
                let and = k(self, offset & 0x1F | !0x1F);
                let or = k(self, offset >> 5 & 0x1F);
                let xor = k(self, offset >> 10 & 0x1F);
                let t = self.s.m.bin(c, Bin::And, lane, and);
                let t = self.s.m.bin(c, Bin::Or, t, or);
                self.s.m.bin(c, Bin::Xor, t, xor)
            };
            let r = if mesh_quad {
                self.quad_pick(x, src)
            } else {
                self.read_lane(x, src)
            };
            let (r, _) = self.gate(r, None, Some(src), quad, true);
            let reg = dst_reg.ok_or("a swizzle result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if name == "ds_bpermute_b32" {
            // Backward permute: no LDS is touched. Each lane takes the data
            // register of the lane its address names, (address + offset) / 4
            // within its 32-lane half (a wave of 64 permutes as two waves of
            // 32: lane (own lane & 32) | (index & 31)); a source lane outside
            // EXEC gives 0. (the title's checkerboard shadow-mask generators
            // read their neighbours' samples with it; without them every
            // shadowed light was multiplied by an empty mask.)
            // shortcut: a source lane that is not at this instruction on the
            // host (it left through a branch, not a guard) is read as the
            // host gives it; the console reads 0.
            self.cross_lane(false)?;
            let at = self.vgprs(inst, addr.as_ref().ok_or("a permute address")?, 1)?[0];
            let x = self.vgprs(inst, data.first().ok_or("a permute source")?, 1)?[0];
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, at, o);
            let two = self.s.m.i32(2);
            let src = self.s.m.bin(c, Bin::LShr, at, two);
            let k31 = self.s.m.i32(31);
            let mut src = self.s.m.bin(c, Bin::And, src, k31);
            if self.wave() == 64 {
                // the half this lane is in: on host waves of 64 lanes the host lane's bit 5;
                // on host waves of 32 each host wave is one half, whose lanes are 0..31
                let lane = self.lane_index();
                let k32 = self.s.m.i32(32);
                let half = self.s.m.bin(c, Bin::And, lane, k32);
                src = self.s.m.bin(c, Bin::Or, src, half);
            }
            let x = self.off_lanes_zero(x, guard);
            let r = self.read_lane(x, src);
            let (r, _) = self.gate(r, None, Some(src), false, true);
            let reg = dst_reg.ok_or("a permute result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if self.s.lds_dwords == 0 {
            return Err("LDS the program does not allocate");
        }
        let a = self.vgprs(inst, addr.as_ref().ok_or("an LDS address")?, 1)?[0];
        // Loads execute even for lanes outside EXEC. Their old address
        // can be unrelated data (e.g. texel bits), though the destination
        // discards the result. Bound the byte address once for all words.
        let idle = guard.filter(|_| name.starts_with("ds_read"))
            .map(|g| (g, !(self.s.m.known_zero_bits(a, 6) as u32)));
        let mut guarded_base = None;
        let mut a_dw = [None; 2];
        let mut dword = |l: &mut Self, bytes: u32| -> V {
            let c = l.cur;
            let limit = l.s.lds_dwords * 4;
            // A single masked base keeps read2 and wide loads contiguous.
            // If the offset alone exceeds LDS, mask the final index instead.
            let check = idle.and_then(|(g, max)| lds_read_mask(max, bytes, limit).map(|mask| (g, mask)));
            let addr = match check {
                Some((g, LdsMask::Base)) => *guarded_base.get_or_insert_with(|| {
                    let zero = l.s.m.i32(0);
                    l.s.m.select(c, g, a, zero)
                }),
                _ => a,
            };
            let mut index = if bytes & 3 == 0 {
                let base = *a_dw[usize::from(addr != a)].get_or_insert_with(|| {
                    let two = l.s.m.i32(2);
                    l.s.m.bin(c, Bin::LShr, addr, two)
                });
                if bytes == 0 {
                    base
                } else {
                    let o = l.s.m.i32(bytes >> 2);
                    l.s.m.bin(c, Bin::Add, base, o)
                }
            } else {
                let o = l.s.m.i32(bytes);
                let at = l.s.m.bin(c, Bin::Add, addr, o);
                let two = l.s.m.i32(2);
                l.s.m.bin(c, Bin::LShr, at, two)
            };
            if let Some((g, LdsMask::Index)) = check {
                let z = l.s.m.i32(0);
                index = l.s.m.select(c, g, index, z);
            }
            let lds = l.s.lds();
            l.s.m.element(c, lds, index)
        };
        let width = |n: &str| match n.rsplit('_').next() {
            Some("b64") => 2,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        // (byte offset, dwords) per element; read2/write2 scale their two
        // offsets by the element size (×64 for st64).
        let pair = |n: &str| -> Vec<(u32, u32)> {
            let w = width(n);
            let scale = 4 * w * if n.contains("st64") { 64 } else { 1 };
            vec![
                (u32::from(*offset0) * scale, w),
                (u32::from(*offset1) * scale, w),
            ]
        };
        // Bytes and halves: the dword holding them, and their bit position
        // in it (naturally aligned, so they never straddle dwords).
        // `_d16` reads fill a register's low half (`_d16_hi` its high half)
        // and keep the other; `_d16_hi` writes take the data's high half.
        let base = name.trim_end_matches("_hi").trim_end_matches("_d16");
        let sub = match base {
            "ds_read_u8" | "ds_read_i8" | "ds_write_b8" => Some(8u32),
            "ds_read_u16" | "ds_read_i16" | "ds_write_b16" => Some(16),
            _ => None,
        };
        let sub = sub.filter(|_| {
            base == name
                || name.ends_with("_d16") && base.starts_with("ds_read")
                || name.ends_with("_d16_hi")
        });
        if let Some(bits) = sub {
            let p = dword(self, offset);
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, a, o);
            let three = self.s.m.i32(3);
            let byte = self.s.m.bin(c, Bin::And, at, three);
            let sh = self.s.m.bin(c, Bin::Shl, byte, three);
            let mask = self.s.m.i32((1u32 << bits) - 1);
            if name.starts_with("ds_read") {
                let reg = dst_reg.ok_or("an LDS read result")?;
                let w = self.s.m.load(c, p);
                let x = self.s.m.bin(c, Bin::LShr, w, sh);
                let x = if base.contains("_i") {
                    let k = self.s.m.i32(32 - bits);
                    let x = self.s.m.bin(c, Bin::Shl, x, k);
                    self.s.m.bin(c, Bin::AShr, x, k)
                } else {
                    self.s.m.bin(c, Bin::And, x, mask)
                };
                let x = if base == name {
                    x
                } else {
                    let old = match inst.read(Reg::V(reg)) {
                        Some(v) => self.i32_of(v)?,
                        None => self.s.m.i32(0),
                    };
                    let half = self.s.m.i32(0xFFFF);
                    let x = self.s.m.bin(c, Bin::And, x, half);
                    let (x, keep) = if name.ends_with("_hi") {
                        let k16 = self.s.m.i32(16);
                        (self.s.m.bin(c, Bin::Shl, x, k16), half)
                    } else {
                        (x, self.s.m.i32(0xFFFF_0000))
                    };
                    let old = self.s.m.bin(c, Bin::And, old, keep);
                    self.s.m.bin(c, Bin::Or, old, x)
                };
                self.write(inst, Reg::V(reg), x, guard);
            } else {
                // Clear, then set: two atomics, so lanes writing other
                // bytes of the dword keep theirs.
                let mut x = self.vgprs(inst, data.first().ok_or("an LDS write")?, 1)?[0];
                if name != base {
                    // The data's high half.
                    let k16 = self.s.m.i32(16);
                    x = self.s.m.bin(c, Bin::LShr, x, k16);
                }
                let x = self.s.m.bin(c, Bin::And, x, mask);
                let x = self.s.m.bin(c, Bin::Shl, x, sh);
                let m = self.s.m.bin(c, Bin::Shl, mask, sh);
                let ones = self.s.m.i32(u32::MAX);
                let keep = self.s.m.bin(c, Bin::Xor, m, ones);
                use super::bitcode::Rmw;
                let at = self.begin_guarded(guard);
                self.s.m.atomic(self.cur, Rmw::And, p, keep);
                self.s.m.atomic(self.cur, Rmw::Or, p, x);
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_read") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS read of bytes or halves");
            };
            let reg = dst_reg.ok_or("an LDS read result")?;
            let mut n = 0;
            for (off, w) in elements {
                for k in 0..w {
                    let p = dword(self, off + 4 * k);
                    let x = self.s.m.load(self.cur, p);
                    self.write(inst, Reg::V(reg + n), x, guard);
                    n += 1;
                }
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_write") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS write of bytes or halves");
            };
            if let Some((first, constants)) = self.first_thread_init(b, i, addr.as_ref(), data, &elements) {
                let at = self.begin_guarded(Some(first));
                for (bytes, x) in constants {
                    let (index, x) = (self.s.m.i32(bytes / 4), self.s.m.i32(x));
                    let lds = self.s.lds();
                    let ptr = self.s.m.element(self.cur, lds, index);
                    self.s.m.store(self.cur, ptr, x);
                }
                self.end_guarded(at, &[]);
                return Ok(());
            }
            let mut stores = Vec::new();
            for (e, (off, w)) in elements.into_iter().enumerate() {
                let vals = self.vgprs(inst, data.get(e).ok_or("an LDS write")?, w as u8)?;
                for (k, x) in vals.into_iter().enumerate() {
                    stores.push((off + 4 * k as u32, x));
                }
            }
            let at = self.begin_guarded(guard);
            for (off, x) in stores {
                let p = dword(self, off);
                self.s.m.store(self.cur, p, x);
            }
            self.end_guarded(at, &[]);
            return Ok(());
        }
        // Atomics: the old value returns with `_rtn`.
        let op = name
            .strip_prefix("ds_")
            .map(|n| n.replace("_rtn", ""))
            .ok_or("an LDS operation")?;
        use super::bitcode::Rmw;
        let rmw = match op.as_str() {
            "add_u32" => Some(Rmw::Add),
            "sub_u32" => Some(Rmw::Sub),
            "and_b32" => Some(Rmw::And),
            "or_b32" => Some(Rmw::Or),
            "xor_b32" => Some(Rmw::Xor),
            "min_i32" => Some(Rmw::Min),
            "max_i32" => Some(Rmw::Max),
            "min_u32" => Some(Rmw::UMin),
            "max_u32" => Some(Rmw::UMax),
            "wrxchg_b32" => Some(Rmw::Xchg),
            "cmpst_b32" | "max_f32" | "min_f32" => None,
            _ => return Err("an LDS operation"),
        };
        let v0 = self.vgprs(inst, data.first().ok_or("an LDS atomic")?, 1)?[0];
        // No lane can change shared memory by ORing in zero. Keep the
        // returning form, which still has to read the previous value.
        if name == "ds_or_b32" && dst_reg.is_none() && self.s.m.int_value(v0) == Some(0) {
            return Ok(());
        }
        let v1 = match data.get(1) {
            Some(d) => Some(self.vgprs(inst, d, 1)?[0]),
            None => None,
        };
        let old_reg = dst_reg.and_then(|r| inst.read(Reg::V(r)).map(|v| (r, v)));
        let outside = match old_reg {
            Some((_, v)) => self.i32_of(v).unwrap_or(self.s.m.i32(0)),
            None => self.s.m.i32(0),
        };
        let p = dword(self, offset);
        // A split console wave ([`Self::split_lds`]) takes an atomic that returns in turn: the
        // console runs lanes 0..31 before 32..63, so the low half's host wave goes first, and the
        // halves meet between (at the access's own meeting both are there, `inst`'s barrier).
        let turns = name.contains("_rtn") && self.split_lds && !UNORDERED_TURNS.get().0 && self.lds_meet.as_ref().is_none_or(|(all, _)| all[b]);
        let halves = if turns {
            let (t, k32, zero) = (self.console_thread(), self.s.m.i32(32), self.s.m.i32(0));
            let high = self.s.m.bin(self.cur, Bin::And, t, k32);
            [pred::EQ, pred::NE].map(|eq| Some(self.s.m.cmp(self.cur, eq, high, zero))).to_vec()
        } else {
            vec![None]
        };
        let mut r = outside;
        for (k, half) in halves.into_iter().enumerate() {
            if k > 0 {
                self.group_sync(self.cur);
            }
            let g = match (guard, half) {
                (Some(g), Some(h)) => Some(self.s.m.bin(self.cur, Bin::And, g, h)),
                (g, h) => g.or(h),
            };
            let at = self.begin_guarded(g);
            let x = match (op.as_str(), rmw) {
                ("max_f32", _) => self.lds_float_min_max(p, v0, true),
                ("min_f32", _) => self.lds_float_min_max(p, v0, false),
                (_, Some(Rmw::Add)) if super::by_hash::current_lowering().exchanged_adds => self.lds_exchanged_add(p, v0),
                (_, Some(op)) => self.s.m.atomic(self.cur, op, p, v0),
                // Compare with data0, store data1.
                (_, None) => self.s.m.cmpxchg(self.cur, p, v0, v1.ok_or("an LDS compare")?),
            };
            r = self.end_guarded(at, &[(x, r)])[0];
        }
        if let Some(reg) = dst_reg {
            self.write(inst, Reg::V(reg), r, None);
        }
        Ok(())
    }

    /// `ds_add_u32` on the LDS dword at `p` with `data`, as a compare-exchange
    /// loop (`by_hash::EXCHANGED_ADDS`): the dword's value is read, and the sum
    /// is stored if the dword still holds it, else the loop goes round with
    /// what it holds. The value the sum was made from returns, as an atomic
    /// add's old value does.
    fn lds_exchanged_add(&mut self, p: V, data: V) -> V {
        let pre = self.cur;
        let init = self.s.m.load(pre, p);
        let (lp, exit) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(pre, Term::Br(lp));
        let i32t = self.s.t.i32;
        let old = self.s.m.phi(lp, i32t);
        let new = self.s.m.bin(lp, Bin::Add, old, data);
        let prev = self.s.m.cmpxchg(lp, p, old, new);
        let done = self.s.m.cmp(lp, pred::EQ, prev, old);
        self.s.m.set_phi(old, vec![(init, pre), (prev, lp)]);
        self.s.m.terminate(lp, Term::CondBr(done, exit, lp));
        self.cur = exit;
        old
    }

    /// `ds_max_f32` (`max`) or `ds_min_f32` on the LDS dword at `p` with
    /// the float bits `data`; the old bits return.
    ///
    /// DXIL has no float atomics on group-shared memory, so this is a
    /// compare-exchange loop around [`Lower::lds_float_pick`], which gives
    /// what RDNA2 writes (measured on gfx1036, reported on the pull
    /// request): an sNaN, data first, then memory, is written quieted;
    /// otherwise a NaN loses to a number (two quiet NaNs give the data);
    /// numbers compare as floats with -0 below +0.
    // shortcut: f32 denormals compare as kept; with the console's MODE
    // flushing them they would order as ±0 first (MODE is not modelled).
    fn lds_float_min_max(&mut self, p: V, data: V, max: bool) -> V {
        let pre = self.cur;
        let init = self.s.m.load(pre, p);
        let (lp, do_cas, exit) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(pre, Term::Br(lp));
        let i32t = self.s.t.i32;
        let old = self.s.m.phi(lp, i32t);
        self.cur = lp;
        let new = self.lds_float_pick(old, data, max);
        // Skip the atomic RMW when this lane's value does not change the extremum.
        let same = self.s.m.cmp(lp, pred::EQ, new, old);
        self.s.m.terminate(lp, Term::CondBr(same, exit, do_cas));
        let prev = self.s.m.cmpxchg(do_cas, p, old, new);
        let done = self.s.m.cmp(do_cas, pred::EQ, prev, old);
        self.s.m.set_phi(old, vec![(init, pre), (prev, do_cas)]);
        self.s.m.terminate(do_cas, Term::CondBr(done, exit, lp));
        self.cur = exit;
        old
    }

    /// What `ds_max_f32` (`max`) or `ds_min_f32` writes over the dword
    /// `mem` with `data` (float bits; see [`Lower::lds_float_min_max`]).
    fn lds_float_pick(&mut self, mem: V, data: V, max: bool) -> V {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (abs_mask, inf, quiet, zero) = (
            k(self, 0x7FFF_FFFF),
            k(self, 0x7F80_0000),
            k(self, 0x40_0000),
            k(self, 0),
        );
        let nan = |l: &mut Self, x: V| {
            let m = l.s.m.bin(c, Bin::And, x, abs_mask);
            l.s.m.cmp(c, pred::IUGT, m, inf)
        };
        let snan = |l: &mut Self, x: V| {
            let n = nan(l, x);
            let q = l.s.m.bin(c, Bin::And, x, quiet);
            let sig = l.s.m.cmp(c, pred::EQ, q, zero);
            l.s.m.bin(c, Bin::And, n, sig)
        };
        // A total order of the numbers as signed integers, -0 below +0:
        // negative floats' magnitude bits reversed.
        let key = |l: &mut Self, x: V| {
            let k31 = l.s.m.i32(31);
            let sign = l.s.m.bin(c, Bin::AShr, x, k31);
            let flip = l.s.m.bin(c, Bin::And, sign, abs_mask);
            l.s.m.bin(c, Bin::Xor, x, flip)
        };
        let (dk, mk) = (key(self, data), key(self, mem));
        let take = self
            .s
            .m
            .cmp(c, if max { pred::SGT } else { pred::SLT }, dk, mk);
        let r = self.s.m.select(c, take, data, mem);
        let (dn, mn) = (nan(self, data), nan(self, mem));
        // One NaN: the number; two quiet NaNs: the data.
        let r = self.s.m.select(c, mn, data, r);
        let both = self.s.m.bin(c, Bin::And, dn, mn);
        let only_data = {
            let t = self.s.m.bool(true);
            let not_both = self.s.m.bin(c, Bin::Xor, both, t);
            self.s.m.bin(c, Bin::And, dn, not_both)
        };
        let r = self.s.m.select(c, only_data, mem, r);
        // Signalling NaNs win, quieted: the data's first.
        let qm = self.s.m.bin(c, Bin::Or, mem, quiet);
        let sm = snan(self, mem);
        let r = self.s.m.select(c, sm, qm, r);
        let qd = self.s.m.bin(c, Bin::Or, data, quiet);
        let sd = snan(self, data);
        self.s.m.select(c, sd, qd, r)
    }

    // ---- instructions ----
    // ---- instructions ----

    fn inst(&mut self, b: usize, i: usize) -> Result<(), Stop> {
        let inst: &'a Inst = &self.x.p.blocks[b].insts[i];
        let offset = inst.machine.offset;
        self.cur_inst = i;
        let name = inst.name();
        self.cur_site = (b, i);
        self.local_ok = name.starts_with("s_bcnt1_i32_")
            || name.starts_with("s_ff1_i32_")
            || name.starts_with("v_mbcnt_");
        self.mask_ok = match self.mask_data {
            MaskData::Console => true,
            MaskData::Host => {
                name.starts_with("s_bcnt1_i32_")
                    || name.starts_with("s_ff1_i32_")
                    || name.starts_with("v_mbcnt_")
                    || matches!(
                        name,
                        "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_u64" | "s_cmp_lg_u64"
                    )
            }
            // Mesh: only "do all lanes hold the first lane's value?" (`uniform_test`), which
            // each host wave answers for itself.
            MaskData::None => self.uniform_test(inst),
        };
        let effect = matches!(inst.fields, Fields::Exp { .. })
            || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_")
            || name.contains("store")
            || name.contains("atomic")
            || name == "s_barrier"
            || matches!(inst.fields, Fields::Ds { .. })
                && !(name.starts_with("ds_read")
                    || name.starts_with("ds_swizzle")
                    || name.contains("permute"));
        // Memory loads behind a branch a stripped form left out: skipped by a wave with no
        // lane left (`gone`), runs of them together. Stores and atomics are held off by
        // their guard; lane shuffles through the LDS instructions touch no memory.
        let load = !self.left.is_empty()
            && !effect
            && match &inst.fields {
                Fields::Smem { .. } | Fields::Buffer { .. } | Fields::Image { .. } => true,
                Fields::Flat { .. } => name.starts_with("global_load_"),
                Fields::Ds { .. } => name.starts_with("ds_read"),
                _ => false,
            };
        let live = if load {
            self.gone(b).map_err(|why| unsupported(offset, why))?.filter(|g| !g.ended).map(|g| g.live)
        } else {
            None
        };
        let mut lds_barrier = self.split_lds
            && matches!(inst.fields, Fields::Ds { .. })
            && !(name.starts_with("ds_swizzle") || name.contains("permute"))
            && self.lds_meet.as_ref().is_none_or(|(all, _)| all[b]);
        if lds_barrier {
            // (not before a read where no write lies since they met, `lds_left_out`)
            let left = self.lds_left.reads.contains(&(b, i));
            self.lds_counts[usize::from(left)] += 1;
            lds_barrier = !left;
        }
        if live.is_none() || lds_barrier {
            self.close_span();
        }
        if lds_barrier {
            // the two host waves of a console wave meet before each LDS access: what the other
            // half wrote is visible, and what it still reads is not overwritten
            self.meets.push(b);
            let mode = self.s.m.i32(MEETING_MODE);
            let void = self.s.t.void;
            self.s.op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
        }
        if let Some(live) = live {
            let r = match &inst.fields {
                Fields::Image { .. } if name.starts_with("image_bvh") => {
                    self.spanned(inst, live, |l| l.bvh(inst, b, i)).map_err(|why| unsupported(offset, why))?;
                    return Ok(());
                }
                Fields::Smem { .. } => self.spanned(inst, live, |l| l.smem(inst, (b, i))),
                Fields::Image { .. } => self.spanned(inst, live, |l| l.image(inst, b, i)),
                Fields::Buffer { .. } => self.spanned(inst, live, |l| l.buffer(inst, b, i)),
                Fields::Ds { .. } => self.spanned(inst, live, |l| l.ds(inst, b, i)),
                _ => self.spanned(inst, live, |l| l.flat(inst, b, i)),
            };
            if let Err(why) = r {
                for &(_, v) in &inst.writes {
                    self.vals.insert(v, Val::Missing(why));
                    self.floats.remove(&v);
                }
            }
            return Ok(());
        }
        if let Some(s) = super::sites::Synthetic::of(&inst.machine) {
            return self.synthetic(inst, b, i, s).map_err(|why| unsupported(offset, why));
        }
        let r = match &inst.fields {
            _ if self.made_of.evals.contains(&(b, i)) => self.make(inst, b, i),
            Fields::Sop { .. } => self.sop(inst),
            Fields::Sopp { .. } if name == "s_barrier" && self.no_barrier.contains(&b) => Ok(()),
            Fields::Sopp { .. } if name == "s_barrier" => {
                // Thread-group sync with a shared-memory fence, and a UAV
                // fence only when a UAV store/atomic can reach this barrier
                // (omitting the global L2 flush on LDS-only reduction barriers
                // that precede final UAV output writes).
                let needs_uav_fence = self.writes_uavs
                    && (self.uav_write_reaches[b]
                        || self.x.p.blocks[b].insts[..i].iter().any(is_uav_write));
                let mode = if needs_uav_fence { 1 | 2 | 8 } else { 1 | 8 };
                self.meets.push(b);
                let mode = self.s.m.i32(mode);
                let void = self.s.t.void;
                self.s
                    .op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
                Ok(())
            }
            Fields::Sopp { imm } if name == "s_sendmsg" && self.s.geometry.is_some() => {
                return self.geometry_message(b, i, *imm).map_err(|why| unsupported(offset, why));
            }
            Fields::Sopp { .. } if self.counts_at == Ok(Some((b, b, i))) => {
                let m0 = self.i32_of(inst.read(Reg::S(M0)).ok_or(unsupported(offset, "an allocation request without M0"))?);
                self.mesh_counts(m0.map_err(|w| unsupported(offset, w))?);
                Ok(())
            }
            Fields::Sopp { .. } => Ok(()),
            Fields::Smem { .. } => self.smem(inst, (b, i)),
            Fields::Valu(_) if name.starts_with("v_interp_") => self.interp(inst, (b, i)),
            Fields::Valu(_) => self.valu(inst, b, i),
            Fields::Vintrp { .. } => self.interp(inst, (b, i)),
            // The ray and node test. A failure is a refusal at once: an
            // instruction without a side effect otherwise only stops the
            // program where its results are needed, and two trace programs
            // came out without their test that way.
            Fields::Image { .. } if name.starts_with("image_bvh") => {
                return self
                    .bvh(inst, b, i)
                    .map_err(|why| unsupported(offset, why));
            }
            Fields::Image { .. } => self.image(inst, b, i),
            Fields::Buffer { .. } => self.buffer(inst, b, i),
            Fields::Exp { .. } => self.export(b, i),
            Fields::Ds { .. } => self.ds(inst, b, i),
            Fields::Flat { .. } if name.starts_with("global_") => self.flat(inst, b, i),
            Fields::Flat { .. } => Err("flat memory"),
        };
        match r {
            Ok(()) => Ok(()),
            Err(why) if effect => Err(unsupported(offset, why)),
            Err(why) => {
                for &(_, v) in &inst.writes {
                    self.vals.insert(v, Val::Missing(why));
                    self.floats.remove(&v);
                }
                Ok(())
            }
        }
    }

    /// An instruction that makes a value of scalars ([`scalar_made`]): evaluated in every
    /// lane, whatever EXEC, on the numbers its VGPR operands were made as. The result is the
    /// same in every lane of the console wave (`made`); the register takes it in the lanes in
    /// EXEC, which hold exactly those operands, and keeps its value in the others.
    fn make(&mut self, inst: &'a Inst, b: usize, i: usize) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let operands: Vec<u8> = match &inst.fields {
            Fields::Valu(v) => v
                .src
                .iter()
                .filter_map(|op| match *op {
                    Operand::Vector { reg, .. } => Some(reg),
                    _ => None,
                })
                .collect(),
            Fields::Buffer { addr: Operand::Vector { reg, dwords }, offen, idxen, .. } if *offen || *idxen => {
                (*reg..*reg + *dwords).collect()
            }
            Fields::Image { addr, .. } => addr
                .iter()
                .flat_map(|op| match *op {
                    Operand::Vector { reg, dwords } => reg..reg + dwords,
                    _ => 0..0,
                })
                .collect(),
            _ => Vec::new(),
        };
        let mut own = Vec::new();
        for reg in operands {
            if let Some(y) = inst.read(Reg::V(reg))
                && let Some(&m) = self.made.get(&y)
                && !own.iter().any(|o: &(Value, Option<Val>, Option<V>)| o.0 == y)
            {
                own.push((y, self.vals.insert(y, Val::I32(m)), self.floats.remove(&y)));
            }
        }
        self.unguarded = true;
        let r = match &inst.fields {
            Fields::Valu(_) => self.valu(inst, b, i),
            Fields::Image { .. } => self.image(inst, b, i),
            _ => self.buffer(inst, b, i),
        };
        self.unguarded = false;
        for (y, val, float) in own {
            match val {
                Some(val) => self.vals.insert(y, val),
                None => self.vals.remove(&y),
            };
            match float {
                Some(float) => self.floats.insert(y, float),
                None => self.floats.remove(&y),
            };
        }
        r?;
        for &(reg, w) in &inst.writes {
            let Some(&Val::I32(x)) = self.vals.get(&w) else {
                return Err("a value made of scalars without a number");
            };
            self.made.insert(w, x);
            if let Some(g) = guard {
                let o = inst.read(reg);
                let read = o.is_some_and(|o| self.read_phis.contains(&o));
                let old = match o.map(|o| self.i32_of(o)) {
                    Some(Ok(o)) => o,
                    _ => self.s.m.i32(0),
                };
                // (keeping a join does not make it read, as in `write_placed`)
                if let Some(o) = o.filter(|_| !read) {
                    self.read_phis.remove(&o);
                }
                let v = self.s.m.select(self.cur, g, x, old);
                self.vals.insert(w, Val::I32(v));
                self.floats.remove(&w);
            }
        }
        Ok(())
    }

    /// The two host waves of a console wave meet (a group barrier with a shared-memory
    /// fence): LDS writes before are seen by reads after.
    fn lds_meeting(&mut self) {
        self.meets.push(self.cur_ir);
        let mode = self.s.m.i32(MEETING_MODE);
        let void = self.s.t.void;
        self.s.op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// Whether `v` is a register no program reads as a number: a descriptor dword without
    /// a host value ([`Self::stale`]), a lane mask's dword (outside compute, where a ballot
    /// gives the mask as data), or a join of only such values. Compiled code joins numbers
    /// with numbers: where one of these meets numbers at a join, the register is dead on
    /// that path (a variable set in one arm of a branch, its use behind a flag kept in a
    /// VGPR).
    fn dead(&self, v: Value, seen: &mut Vec<Value>) -> bool {
        if self.stale.contains(&v) {
            return true;
        }
        let st = self.x.st;
        if self.mask_data != MaskData::Console
            && (st.masks.contains_key(&v) || st.highs.contains_key(&v))
        {
            return true;
        }
        let Some(&(b, i)) = self.phi_at.get(&v) else {
            return false;
        };
        if seen.contains(&v) {
            return true;
        }
        seen.push(v);
        self.x.p.blocks[b].phis[i]
            .args
            .iter()
            .all(|&a| self.dead(a, seen))
    }

    /// `s_bcnt1_i32_b*` of the lanes that differ from the first lane's value:
    /// `v_readfirstlane_b32 s, v`, `v_cmp_eq_u32 m, s, v`, `s_xor_b* d, m, exec`. The
    /// compiler tests a value for being the same in the whole wave this way, to take a
    /// scalar path; both paths give each lane the same result, so the lanes of a host
    /// wave may ask it of their own first lane, whatever the wave's size.
    fn uniform_test(&self, inst: &Inst) -> bool {
        let p = self.x.p;
        let writer = |v: Value| -> Option<&'a Inst> {
            let b = *self.def_block.get(&v)?;
            p.blocks[b]
                .insts
                .iter()
                .find(|i| i.writes.iter().any(|w| w.1 == v))
        };
        let scalar = |i: &Inst, op: &Operand| match *op {
            Operand::Scalar { code, .. } if code != NULL && code != EXEC => i.read(Reg::S(code)),
            _ => None,
        };
        if !inst.name().starts_with("s_bcnt1_i32_") {
            return false;
        }
        let Fields::Sop { src, .. } = &inst.fields else {
            return false;
        };
        let Some(xor) = src.first().and_then(|o| scalar(inst, o)).and_then(writer) else {
            return false;
        };
        let Fields::Sop { src, .. } = &xor.fields else {
            return false;
        };
        if !matches!(xor.name(), "s_xor_b64" | "s_xor_b32")
            || !src
                .iter()
                .any(|o| matches!(o, Operand::Scalar { code: EXEC, .. }))
        {
            return false;
        }
        let Some(cmp) = src.iter().find_map(|o| scalar(xor, o)).and_then(writer) else {
            return false;
        };
        let Fields::Valu(f) = &cmp.fields else {
            return false;
        };
        if !matches!(cmp.name(), "v_cmp_eq_u32" | "v_cmp_eq_i32") || f.sdwa.is_some() || f.dpp.is_some() {
            return false;
        }
        let lanes = f.src.iter().find_map(|o| match *o {
            Operand::Vector { reg, .. } => cmp.read(Reg::V(reg)),
            _ => None,
        });
        let first = f.src.iter().find_map(|o| scalar(cmp, o)).and_then(writer);
        lanes.is_some()
            && first.is_some_and(|fl| {
                fl.name() == "v_readfirstlane_b32"
                    && matches!(&fl.fields, Fields::Valu(g)
                        if matches!(g.src.first(), Some(&Operand::Vector { reg, .. })
                            if fl.read(Reg::V(reg)) == lanes))
            })
    }

    fn is_mask(&self, v: Option<Value>) -> bool {
        v.is_some_and(|v| self.x.st.masks.contains_key(&v))
    }

    fn sop(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Sop { dst, src, imm } = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        let scc = inst.write(Reg::Scc);
        let dst_code = match dst {
            Some(Operand::Scalar { code, .. }) => Some(*code),
            _ => None,
        };
        let lo = dst_code.and_then(|c| inst.write(Reg::S(c)));
        // A geometry program's EXEC written as a number (its GS lanes) is read as one
        // (`Atom::Opaque`).
        let numeric = self.s.geometry.is_some() && lo.is_some() && lo == inst.write(Reg::S(EXEC));
        if !numeric && (inst.write(Reg::S(EXEC)).is_some() || self.is_mask(lo)) {
            return Err(LANE_MASK);
        }
        if matches!(
            name,
            "s_setreg_imm32_b32" | "s_setreg_b32" | "s_swappc_b64" | "s_version"
        ) || name.starts_with("s_waitcnt")
        {
            // shortcut: of the float MODE register only the round mode of 16-bit results
            // is followed ([`round16`]); s_swappc_b64 is the vertex fetch call, whose
            // results arrive as inputs.
            return Err("a register the emitter does not model");
        }
        if name == "s_getpc_b64" {
            // The address of the next instruction is no number the host has: tables in
            // the code are read by their tracked address. As a number the counter is
            // that instruction's offset in the code, so an address paths join before
            // one load is the byte in the code, whichever table each path took
            // (resource tracking gives such a join as the computed term, with no base).
            let z = self.s.m.i32(0);
            let at = self.s.m.i32(inst.machine.offset as u32 + 4);
            let hi = dst_code.and_then(|c| inst.write(Reg::S(c + 1)));
            self.set(lo, Val::I32(at));
            self.set(hi, Val::I32(z));
            return Ok(());
        }
        let c = self.cur;
        let src32 = |l: &mut Self, k: usize| -> Result<V, Why> {
            // SOPK arithmetic reads its destination as the first source.
            if k == 0 && matches!(name, "s_addk_i32" | "s_mulk_i32") {
                let d = dst.as_ref().ok_or("a missing operand")?;
                return l.operand(inst, d);
            }
            let op = src.get(k).ok_or("a missing operand")?;
            l.operand(inst, op)
        };
        let sext16 = |l: &mut Self| l.s.m.i32(i32::from(imm.unwrap_or(0) as i16) as u32);
        // Dword `h` of 64-bit source `k` (inline constants sign-extend).
        let half = |l: &mut Self, k: usize, h: u8| -> Result<V, Why> {
            match src.get(k) {
                Some(&Operand::Scalar { code, .. }) if code != NULL => {
                    let v = inst.read(Reg::S(code + h)).ok_or("an unread operand")?;
                    l.i32_of(v)
                }
                Some(op) if h == 0 => l.operand(inst, op),
                Some(Operand::Const(k)) => {
                    let x = crate::resource::inline(*k).ok_or("a special operand")?;
                    Ok(l.s.m.i32(if (x as i32) < 0 { u32::MAX } else { 0 }))
                }
                _ => Ok(l.s.m.i32(0)),
            }
        };
        if let Some(op) = name.strip_prefix("s_bitcmp") {
            // SCC is whether bit src1 (mod 32, or mod 64 for the 64-bit form)
            // of src0 is clear (bitcmp0) or set (bitcmp1).
            let (bit, k31) = (src32(self, 1)?, self.s.m.i32(31));
            let idx = self.s.m.bin(c, Bin::And, bit, k31);
            let word = if op.ends_with("_b64") {
                let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                let k32 = self.s.m.i32(32);
                let upper = self.s.m.bin(c, Bin::And, bit, k32);
                let z = self.s.m.i32(0);
                let upper = self.s.m.cmp(c, pred::NE, upper, z);
                self.s.m.select(c, upper, b, a)
            } else {
                src32(self, 0)?
            };
            let shifted = self.s.m.bin(c, Bin::LShr, word, idx);
            let one = self.s.m.i32(1);
            let tested = self.s.m.bin(c, Bin::And, shifted, one);
            let want = self.s.m.i32(u32::from(op.starts_with('1')));
            let r = self.s.m.cmp(c, pred::EQ, tested, want);
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        if let Some(op) = name.strip_prefix("s_cmp_").filter(|o| o.ends_with("_u64")) {
            // eq and lg only: both dwords.
            let mut r = None;
            for h in 0..2 {
                let (a, b) = (half(self, 0, h)?, half(self, 1, h)?);
                let e = self.s.m.cmp(c, pred::EQ, a, b);
                r = Some(match r {
                    Some(x) => self.s.m.bin(c, Bin::And, x, e),
                    None => e,
                });
            }
            let mut r = r.expect("two dwords");
            if op.starts_with("lg") {
                let t = self.s.m.bool(true);
                r = self.s.m.bin(c, Bin::Xor, r, t);
            }
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        if let Some(op) = name.strip_prefix("s_cmp_").or(name.strip_prefix("s_cmpk_")) {
            let (a, b) = if name.starts_with("s_cmpk_") {
                let b = if op.ends_with("_i32") {
                    sext16(self)
                } else {
                    self.s.m.i32(u32::from(imm.unwrap_or(0)))
                };
                (src32(self, 0)?, b)
            } else {
                if op.ends_with("64") {
                    return Err("a 64-bit scalar compare");
                }
                (src32(self, 0)?, src32(self, 1)?)
            };
            let signed = op.ends_with("_i32");
            let p = match &op[..2] {
                "eq" => pred::EQ,
                "lg" => pred::NE,
                "gt" if signed => pred::SGT,
                "ge" if signed => pred::SGE,
                "lt" if signed => pred::SLT,
                "le" if signed => pred::SLE,
                "gt" => pred::IUGT,
                "ge" => pred::IUGE,
                "lt" => pred::IULT,
                "le" => pred::IULE,
                _ => return Err("a scalar compare"),
            };
            let r = self.s.m.cmp(c, p, a, b);
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        let wide = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
        if wide {
            let hi = dst_code.and_then(|c| inst.write(Reg::S(c + 1)));
            let nonzero = |l: &mut Self, a: V, b: V| {
                let o = l.s.m.bin(c, Bin::Or, a, b);
                let z = l.s.m.i32(0);
                l.s.m.cmp(c, pred::NE, o, z)
            };
            return match name {
                "s_bcnt0_i32_b64" | "s_bcnt1_i32_b64" => {
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let i32t = self.s.t.i32;
                    let na = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[a]);
                    let nb = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[b]);
                    let ones = self.s.m.bin(c, Bin::Add, na, nb);
                    let r = if name == "s_bcnt0_i32_b64" {
                        let width = self.s.m.i32(64);
                        self.s.m.bin(c, Bin::Sub, width, ones)
                    } else {
                        ones
                    };
                    self.set(lo, Val::I32(r));
                    let z = self.s.m.i32(0);
                    let s = self.s.m.cmp(c, pred::NE, r, z);
                    self.set(scc, Val::Bit(s));
                    Ok(())
                }
                "s_ff1_i32_b64" => {
                    // The lowest set bit; -1 for none (as DXIL's first bit low).
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let i32t = self.s.t.i32;
                    let fa = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[a]);
                    let fb = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[b]);
                    let (z, k32) = (self.s.m.i32(0), self.s.m.i32(32));
                    let fb32 = self.s.m.bin(c, Bin::Add, fb, k32);
                    let none = self.s.m.cmp(c, pred::EQ, b, z);
                    let fb = self.s.m.select(c, none, fb, fb32);
                    let low = self.s.m.cmp(c, pred::NE, a, z);
                    let r = self.s.m.select(c, low, fa, fb);
                    self.set(lo, Val::I32(r));
                    Ok(())
                }
                "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64"
                | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" | "s_not_b64" => {
                    let ones = self.s.m.i32(u32::MAX);
                    let mut r = Vec::new();
                    for h in 0..2u8 {
                        let a = half(self, 0, h)?;
                        let x = if name == "s_not_b64" {
                            self.s.m.bin(c, Bin::Xor, a, ones)
                        } else {
                            let mut b = half(self, 1, h)?;
                            if name.contains("n2") {
                                b = self.s.m.bin(c, Bin::Xor, b, ones);
                            }
                            let op = match &name[2..5] {
                                "and" | "nan" => Bin::And,
                                "or_" | "orn" | "nor" => Bin::Or,
                                _ => Bin::Xor,
                            };
                            let x = self.s.m.bin(c, op, a, b);
                            if matches!(name, "s_nand_b64" | "s_nor_b64" | "s_xnor_b64") {
                                self.s.m.bin(c, Bin::Xor, x, ones)
                            } else {
                                x
                            }
                        };
                        r.push(x);
                    }
                    self.set(lo, Val::I32(r[0]));
                    self.set(hi, Val::I32(r[1]));
                    let s = nonzero(self, r[0], r[1]);
                    self.set(scc, Val::Bit(s));
                    Ok(())
                }
                "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let n = src32(self, 1)?;
                    let i64t = self.s.m.int(64);
                    self.s.flags |= flags::INT64;
                    let a = self.s.m.cast(c, Cast::ZExt, a, i64t);
                    let b = self.s.m.cast(c, Cast::ZExt, b, i64t);
                    let k32 = self.s.m.int_const(i64t, 32);
                    let b = self.s.m.bin(c, Bin::Shl, b, k32);
                    let x = self.s.m.bin(c, Bin::Or, a, b);
                    let k63 = self.s.m.i32(63);
                    let n = self.s.m.bin(c, Bin::And, n, k63);
                    let n = self.s.m.cast(c, Cast::ZExt, n, i64t);
                    let op = match name {
                        "s_lshl_b64" => Bin::Shl,
                        "s_lshr_b64" => Bin::LShr,
                        _ => Bin::AShr,
                    };
                    let r = self.s.m.bin(c, op, x, n);
                    let rl = self.s.m.cast(c, Cast::Trunc, r, self.s.t.i32);
                    let rh = self.s.m.bin(c, Bin::LShr, r, k32);
                    let rh = self.s.m.cast(c, Cast::Trunc, rh, self.s.t.i32);
                    self.set(lo, Val::I32(rl));
                    self.set(hi, Val::I32(rh));
                    let s = nonzero(self, rl, rh);
                    self.set(scc, Val::Bit(s));
                    Ok(())
                }
                "s_bfm_b64" => {
                    // ((1 << a) - 1) << b, of the low six bits of each.
                    let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                    let i64t = self.s.m.int(64);
                    self.s.flags |= flags::INT64;
                    let k63 = self.s.m.i32(63);
                    let a = self.s.m.bin(c, Bin::And, a, k63);
                    let a = self.s.m.cast(c, Cast::ZExt, a, i64t);
                    let b = self.s.m.bin(c, Bin::And, b, k63);
                    let b = self.s.m.cast(c, Cast::ZExt, b, i64t);
                    let one = self.s.m.int_const(i64t, 1);
                    let m = self.s.m.bin(c, Bin::Shl, one, a);
                    let m = self.s.m.bin(c, Bin::Sub, m, one);
                    let r = self.s.m.bin(c, Bin::Shl, m, b);
                    let k32 = self.s.m.int_const(i64t, 32);
                    let rl = self.s.m.cast(c, Cast::Trunc, r, self.s.t.i32);
                    let rh = self.s.m.bin(c, Bin::LShr, r, k32);
                    let rh = self.s.m.cast(c, Cast::Trunc, rh, self.s.t.i32);
                    self.set(lo, Val::I32(rl));
                    self.set(hi, Val::I32(rh));
                    Ok(())
                }
                "s_mov_b64" => {
                    // Each half by itself: two numbers that travel as a pair (two scalars
                    // parked in neighbouring VGPR lanes, say) need not both have a value.
                    for (h, v) in [(0, lo), (1, hi)] {
                        let val = match half(self, 0, h) {
                            Ok(a) => Val::I32(a),
                            Err(why) => Val::Missing(why),
                        };
                        self.set(v, val);
                    }
                    Ok(())
                }
                "s_cselect_b64" => {
                    let cond = self.scc_in(inst)?;
                    for (h, v) in [(0, lo), (1, hi)] {
                        let (a, b) = (half(self, 0, h)?, half(self, 1, h)?);
                        let r = self.s.m.select(c, cond, a, b);
                        self.set(v, Val::I32(r));
                    }
                    Ok(())
                }
                _ => Err(name),
            };
        }
        let m = &mut self.s.m;
        let _ = m;
        let (r, carry): (V, Option<V>) = match name {
            "s_mov_b32" => (src32(self, 0)?, None),
            "s_movk_i32" => (sext16(self), None),
            "s_cselect_b32" => {
                let cond = self.scc_in(inst)?;
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                (self.s.m.select(c, cond, a, b), None)
            }
            "s_sext_i32_i8" | "s_sext_i32_i16" => {
                let a = src32(self, 0)?;
                let sel = if name == "s_sext_i32_i8" { 0 } else { 4 };
                (self.select_bits(a, sel, true), None)
            }
            "s_brev_b32" => {
                let a = src32(self, 0)?;
                let r = self
                    .s
                    .op(c, "unary.i32", Attr::ReadNone, self.s.t.i32, 30, &[a]);
                (r, None)
            }
            "s_not_b32" => {
                let a = src32(self, 0)?;
                let ones = self.s.m.i32(u32::MAX);
                (self.s.m.bin(c, Bin::Xor, a, ones), None)
            }
            "s_add_u32" | "s_add_i32" | "s_addk_i32" => {
                let a = src32(self, 0)?;
                let b = if name == "s_addk_i32" {
                    sext16(self)
                } else {
                    src32(self, 1)?
                };
                let r = self.s.m.bin(c, Bin::Add, a, b);
                let carry = if name == "s_add_u32" {
                    Some(self.s.m.cmp(c, pred::IULT, r, a))
                } else {
                    None
                };
                (r, carry)
            }
            "s_sub_u32" | "s_sub_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let r = self.s.m.bin(c, Bin::Sub, a, b);
                let carry = (name == "s_sub_u32").then(|| self.s.m.cmp(c, pred::IULT, a, b));
                (r, carry)
            }
            "s_addc_u32" | "s_subb_u32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let cin = self.scc_in(inst)?;
                let (r, carry) = self.add_sub_carry(c, name == "s_addc_u32", a, b, Some(cin));
                (r, Some(carry))
            }
            "s_mul_i32" | "s_mulk_i32" => {
                let a = src32(self, 0)?;
                let b = if name == "s_mulk_i32" {
                    sext16(self)
                } else {
                    src32(self, 1)?
                };
                (self.s.m.bin(c, Bin::Mul, a, b), None)
            }
            "s_mul_hi_u32" | "s_mul_hi_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                (self.mul_hi(a, b, name.ends_with("i32")), None)
            }
            "s_flbit_i32_b32" | "s_flbit_i32" => {
                // The first bit from the top (differing from the sign for
                // the signed form), -1 for none: DXIL's first-bit-high.
                let a = src32(self, 0)?;
                let op = if name == "s_flbit_i32_b32" { 33 } else { 34 };
                let r = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, op, &[a]);
                (r, None)
            }
            "s_bcnt0_i32_b32" => {
                let a = src32(self, 0)?;
                let ones = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 31, &[a]);
                let width = self.s.m.i32(32);
                (self.s.m.bin(c, Bin::Sub, width, ones), None)
            }
            "s_ff1_i32_b32" | "s_bcnt1_i32_b32" => {
                // First set bit (-1 for zero, as DXIL's), or the bit count.
                let a = src32(self, 0)?;
                let op = if name == "s_ff1_i32_b32" { 32 } else { 31 };
                let r = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, op, &[a]);
                (r, None)
            }
            "s_bfe_u32" | "s_bfe_i32" => {
                // src1: offset in bits 0-4, width in bits 16-22.
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let signed = name == "s_bfe_i32";
                let shift = if signed { Bin::AShr } else { Bin::LShr };
                let r = if let Some((_, k)) = self.s.m.int_k(b) {
                    let (off, width) = (k as u32 & 31, (k as u32 >> 16) & 0x7F);
                    if width >= 32 {
                        let off = self.s.m.i32(off);
                        self.s.m.bin(c, shift, a, off)
                    } else {
                        let (off, w) = (self.s.m.i32(off), self.s.m.i32(width));
                        self.bfe(a, off, w, signed)
                    }
                } else {
                    let (k16, k31, k32, k127) = (
                        self.s.m.i32(16),
                        self.s.m.i32(31),
                        self.s.m.i32(32),
                        self.s.m.i32(0x7F),
                    );
                    let w = self.s.m.bin(c, Bin::LShr, b, k16);
                    let w = self.s.m.bin(c, Bin::And, w, k127);
                    let r = self.bfe(a, b, w, signed);
                    let full = self.s.m.cmp(c, pred::IUGE, w, k32);
                    let off = self.s.m.bin(c, Bin::And, b, k31);
                    let shifted = self.s.m.bin(c, shift, a, off);
                    self.s.m.select(c, full, shifted, r)
                };
                (r, None)
            }
            "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32"
            | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" => {
                let (a, mut b) = (src32(self, 0)?, src32(self, 1)?);
                let ones = self.s.m.i32(u32::MAX);
                if name.contains("n2") {
                    b = self.s.m.bin(c, Bin::Xor, b, ones);
                }
                let op = match &name[2..5] {
                    "and" | "nan" => Bin::And,
                    "or_" | "orn" | "nor" => Bin::Or,
                    _ => Bin::Xor,
                };
                let mut r = self.s.m.bin(c, op, a, b);
                if matches!(name, "s_nand_b32" | "s_nor_b32" | "s_xnor_b32") {
                    r = self.s.m.bin(c, Bin::Xor, r, ones);
                }
                (r, None)
            }
            "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let k31 = self.s.m.i32(31);
                let b = self.s.m.bin(c, Bin::And, b, k31);
                let op = match name {
                    "s_lshl_b32" => Bin::Shl,
                    "s_lshr_b32" => Bin::LShr,
                    _ => Bin::AShr,
                };
                (self.s.m.bin(c, op, a, b), None)
            }
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let shift = u32::from(name.as_bytes()[6] - b'0');
                let k = self.s.m.i32(shift);
                let t = self.s.m.bin(c, Bin::Shl, a, k);
                let r = self.s.m.bin(c, Bin::Add, t, b);
                // SCC is the 32-bit unsigned carry-out of `(a << shift) + b`:
                // either non-zero bits were shifted out of `a`, or `t + b` wrapped.
                let hi_shift = self.s.m.i32(32 - shift);
                let hi = self.s.m.bin(c, Bin::LShr, a, hi_shift);
                let z = self.s.m.i32(0);
                let shift_ov = self.s.m.cmp(c, pred::NE, hi, z);
                let add_ov = self.s.m.cmp(c, pred::IULT, r, t);
                let carry = self.s.m.bin(c, Bin::Or, shift_ov, add_ov);
                (r, Some(carry))
            }
            "s_min_u32" | "s_max_u32" | "s_min_i32" | "s_max_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let (op, p) = match name {
                    "s_min_u32" => (40, pred::IULT),
                    "s_max_u32" => (39, pred::IUGT),
                    "s_min_i32" => (38, pred::SLT),
                    _ => (37, pred::SGT),
                };
                let r = self.ibinary(op, a, b);
                // SCC is 1 iff src0 won the comparison (`src0 < src1` or `src0 > src1`).
                let t = scc.map(|_| self.s.m.cmp(c, p, a, b));
                (r, t)
            }
            "s_abs_i32" => {
                let a = src32(self, 0)?;
                let z = self.s.m.i32(0);
                let neg = self.s.m.cmp(c, pred::SLT, a, z);
                let n = self.s.m.bin(c, Bin::Sub, z, a);
                (self.s.m.select(c, neg, n, a), None)
            }
            "s_bitset0_b32" | "s_bitset1_b32" => {
                // Sets (clears) bit src[4:0] of the destination it reads.
                let old = self.operand(inst, dst.as_ref().ok_or("a missing operand")?)?;
                let a = src32(self, 0)?;
                let (k31, one) = (self.s.m.i32(31), self.s.m.i32(1));
                let a = self.s.m.bin(c, Bin::And, a, k31);
                let bit = self.s.m.bin(c, Bin::Shl, one, a);
                if name == "s_bitset1_b32" {
                    (self.s.m.bin(c, Bin::Or, old, bit), None)
                } else {
                    let ones = self.s.m.i32(u32::MAX);
                    let nb = self.s.m.bin(c, Bin::Xor, bit, ones);
                    (self.s.m.bin(c, Bin::And, old, nb), None)
                }
            }
            "s_bfm_b32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let k31 = self.s.m.i32(31);
                let one = self.s.m.i32(1);
                let a = self.s.m.bin(c, Bin::And, a, k31);
                let b = self.s.m.bin(c, Bin::And, b, k31);
                let m = self.s.m.bin(c, Bin::Shl, one, a);
                let m = self.s.m.bin(c, Bin::Sub, m, one);
                (self.s.m.bin(c, Bin::Shl, m, b), None)
            }
            _ => return Err(name),
        };
        self.set(lo, Val::I32(r));
        if let Some(scc) = scc {
            let val = match carry {
                Some(k) => Val::Bit(k),
                None if matches!(
                    name,
                    "s_mov_b32"
                        | "s_movk_i32"
                        | "s_cselect_b32"
                        | "s_brev_b32"
                        | "s_mul_i32"
                        | "s_mulk_i32"
                ) =>
                {
                    return Ok(());
                }
                None if name.starts_with("s_add") || name.starts_with("s_sub") => {
                    Val::Missing("the carry of a scalar operation")
                }
                None => {
                    let z = self.s.m.i32(0);
                    Val::Bit(self.s.m.cmp(c, pred::NE, r, z))
                }
            };
            self.vals.insert(scc, val);
        }
        Ok(())
    }

    /// `a + b (+ cin)` or `a - b (- cin)` with the carry (borrow) out, as the
    /// scalar and vector add-with-carry instructions set it.
    fn add_sub_carry(&mut self, c: usize, add: bool, a: V, b: V, cin: Option<V>) -> (V, V) {
        let op = if add { Bin::Add } else { Bin::Sub };
        let mut r = self.s.m.bin(c, op, a, b);
        // Without a carry in: a + b wraps below a; a - b borrows when a < b.
        let mut carry = if add {
            self.s.m.cmp(c, pred::IULT, r, a)
        } else {
            self.s.m.cmp(c, pred::IULT, a, b)
        };
        if let Some(cin) = cin {
            let one = self.s.m.cast(c, Cast::ZExt, cin, self.s.t.i32);
            let t = r;
            r = self.s.m.bin(c, op, t, one);
            // The carry in carries on when the partial result is all ones
            // (add) or zero (sub).
            let edge = self.s.m.i32(if add { u32::MAX } else { 0 });
            let at_edge = self.s.m.cmp(c, pred::EQ, t, edge);
            let more = self.s.m.bin(c, Bin::And, cin, at_edge);
            carry = self.s.m.bin(c, Bin::Or, carry, more);
        }
        (r, carry)
    }

    fn scc_in(&mut self, inst: &Inst) -> Result<V, Why> {
        let v = inst.read(Reg::Scc).ok_or("an unread SCC")?;
        match self.get(v)? {
            Val::Bit(x) => Ok(x),
            _ => Err("SCC without a value"),
        }
    }

    fn smem(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        let Fields::Smem {
            data,
            offset,
            soffset,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        // (inside an open span the block runs only for a wave that is not gone, so it is no
        // home for what is read after the span: there the load's value is the span's phi)
        if self.span.is_none() {
            self.homes.insert(site, self.cur);
        }
        if let Some(a) = self.scalar.get(&site).copied().filter(|a| a.param == CODE) {
            return self.code_smem(inst, a);
        }
        if self.scalar.get(&site).is_some_and(|a| a.param == MEMORY) {
            return self.memory_smem(inst);
        }
        if let Some(a) = self.scalar.get(&site).filter(|a| a.param == RING_TABLE) {
            // The ring's place in the geometry program's own LDS.
            return match (name, data) {
                ("s_load_dword", Some(Operand::Scalar { code, .. }))
                    if a.offset == crate::geometry::TABLE_RING && self.s.geometry.is_some() =>
                {
                    let ring = self.s.m.i32(self.geometry_layout().ring);
                    self.write(inst, Reg::S(*code), ring, None);
                    Ok(())
                }
                _ => Err("a read of the runtime's ring table"),
            };
        }
        let Some(rest) = name.strip_prefix("s_buffer_load_dword") else {
            return self.descriptor_data(inst, site);
        };
        let count = match rest {
            "" => 1,
            "x2" => 2,
            "x4" => 4,
            "x8" => 8,
            "x16" => 16,
            _ => return Err("a scalar buffer load"),
        };
        let Some(Operand::Scalar { code, .. }) = *data else {
            return Err("a scalar buffer load");
        };
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked descriptor")?;
        let kind = self.used_kind(src);
        let c = self.cur;
        let (base, extra) = self.built_offset(src)?;
        let offset = &((*offset as u32).wrapping_add(base) as i32);
        let mut addr = self.s.m.i32(*offset as u32);
        if let Some(x) = extra {
            addr = self.s.m.bin(c, Bin::Add, addr, x);
        }
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(inst, soffset)?;
            addr = self.s.m.bin(c, Bin::Add, addr, so);
        }
        if matches!(src, Source::Built { address, .. } if address.param == CODE) {
            // A descriptor built around a table in the code.
            for k in 0..count {
                let off = self.s.m.i32(4 * k);
                let a = self.s.m.bin(c, Bin::Add, addr, off);
                let x = self.code_dword(a)?;
                self.write(inst, Reg::S(code + k as u8), x, None);
            }
            return Ok(());
        }
        // A buffer the program picks from the view heap by an index it
        // computes (`ResourceHeap`) has no used-resource entry, and the
        // heap holds a buffer view there, not a constant buffer: read as
        // raw bytes, as a table's SRV is below. Read as a constant buffer
        // (the host's validation: "Descriptor Type in Heap: SRV, Register
        // Type: CBV", heap index 17) the loads gave nothing:
        // the title's meshlet culling (BatchCullMeshlets,
        // BatchCullPreSkinnedMeshlets, BatchCullBatchCSMeshlets) reads its
        // batch records, mesh headers and instance transforms this way, so
        // it passed no meshlet and every indirect mesh draw ran empty.
        // The host's table of strides by heap slot tells a buffer view
        // (not 0) from anything else, which is still read as a constant
        // buffer; only the load that fits the slot runs.
        let picked = match kind {
            None => self.slot_stride(src)?,
            Some(_) => None,
        };
        if let Some(stride) = picked {
            let zero = self.s.m.i32(0);
            let is_buffer = self.s.m.cmp(self.cur, pred::NE, stride, zero);
            let at = self.begin_guarded(Some(is_buffer));
            let h = self.handle(site, src, false, (11, 0))?;
            // The bytes the host's raw view begins early by (`view_shift`).
            let shift = self.view_shift(src)?;
            let raw: Vec<_> = self
                .raw_load_dwords(h, addr, count, shift)
                .into_iter()
                .map(|x| (x, zero))
                .collect();
            let raw = self.end_guarded(at, &raw);
            let other = self.s.m.cmp(self.cur, pred::EQ, stride, zero);
            let at = self.begin_guarded(Some(other));
            let h = self.handle(site, src, false, (13, 0x1_0000))?;
            let cbuf = self.cbuffer_dwords(h, addr, count);
            let both: Vec<_> = cbuf.into_iter().zip(raw).collect();
            let both = self.end_guarded(at, &both);
            for (k, x) in both.into_iter().enumerate() {
                self.write(inst, Reg::S(code + k as u8), x, None);
            }
            return Ok(());
        }
        if matches!(kind, Some(u) if u.kind == ResourceType::Srv) {
            let h = self.handle(site, src, false, (11, 0))?;
            // The bytes the host's raw view begins early by (`view_shift`).
            let shift = self.view_shift(src)?;
            for (k, x) in self.raw_load_dwords(h, addr, count, shift).into_iter().enumerate() {
                self.write(inst, Reg::S(code + k as u8), x, None);
            }
            return Ok(());
        }
        let constant = match addr {
            V::Const(_)
                if matches!(soffset, Operand::Scalar { code: NULL, .. }) && extra.is_none() =>
            {
                Some(*offset as u32)
            }
            _ => None,
        };
        // A table's constant view: its bytes where they lie
        // ([`Self::table_constants`]).
        // (an immediate offset within 64 KiB: the end of the last row read)
        let end = constant.and_then(|base| base.checked_add(4 * count)).filter(|&e| e <= 1 << 16).map(|e| e.next_multiple_of(16));
        if let Some((h, at)) = self.table_constants(src, end)? {
            if let Some(base) = constant {
                let mut rows: HashMap<u32, V> = HashMap::new();
                for k in 0..count {
                    let byte = base + 4 * k;
                    let row = *rows
                        .entry(byte >> 4)
                        .or_insert_with(|| self.constants_row(h, at, byte >> 4));
                    let x = self.s.m.extract(c, row, (byte >> 2) & 3);
                    self.write(inst, Reg::S(code + k as u8), x, None);
                }
            } else {
                for (k, x) in self.constants_dwords(h, at, addr, count).into_iter().enumerate() {
                    self.write(inst, Reg::S(code + k as u8), x, None);
                }
            }
            return Ok(());
        }
        let h = self.handle(site, src, false, (13, 0x1_0000))?;
        if let Some(base) = constant {
            let mut rows: HashMap<u32, V> = HashMap::new();
            for k in 0..count {
                let byte = base + 4 * k;
                let row = match rows.get(&(byte >> 4)) {
                    Some(&r) => r,
                    None => {
                        let ri = self.s.m.i32(byte >> 4);
                        let r = self.s.op(
                            c,
                            "cbufferLoadLegacy.i32",
                            Attr::ReadOnly,
                            self.s.t.cbuf_ret,
                            59,
                            &[h, ri],
                        );
                        rows.insert(byte >> 4, r);
                        r
                    }
                };
                let x = self.s.m.extract(c, row, (byte >> 2) & 3);
                self.write(inst, Reg::S(code + k as u8), x, None);
            }
        } else {
            for (k, x) in self.cbuffer_dwords(h, addr, count).into_iter().enumerate() {
                self.write(inst, Reg::S(code + k as u8), x, None);
            }
        }
        Ok(())
    }

    /// A descriptor load (`s_load_dword*` from a table or heap) whose dwords
    /// the code also reads as numbers: the console compiler computes sizes
    /// from descriptor bits (an image's width, height, depth, levels; a
    /// buffer's record count) instead of querying them. Those fields are
    /// rebuilt from the host view's dimensions in the GFX10 layout (image
    /// dword 1 bits 30-31 and dword 2 bits 0-13 width - 1, dword 2 bits
    /// 14-29 height - 1, dword 3 identity swizzle, last level at 16, type at
    /// 28, dword 4 depth or layers - 1; buffer dword 2 the record count).
    // shortcut: the base level reads 0 (the host view starts at its own
    // level 0, so sizes the code shifts by it come out right) and the other
    // dwords (addresses, formats, tiling) have no host value: reading them
    // stops the program.
    fn descriptor_data(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        const OTHER: Why = "a descriptor's address or format read as data";
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            ..
        } = inst.fields
        else {
            return Err("a scalar memory read as data");
        };
        let count = match inst.name().strip_prefix("s_load_dword") {
            Some("") => 1u32,
            Some("x2") => 2,
            Some("x4") => 4,
            Some("x8") => 8,
            Some("x16") => 16,
            _ => return Err("a scalar memory read as data"),
        };
        // How the program uses the descriptor tells the view's kind: an image or buffer
        // instruction before a scalar buffer load, which reads any buffer.
        let x = self.x;
        let loaded_uses = &self.readers.loaded_uses;
        let uses = |of: Site| loaded_uses.get(&of).into_iter().flatten().copied();
        let by_scalar_load = |u: &(Site, u8)| {
            matches!(x.p.blocks[u.0.0].insts[u.0.1].fields, Fields::Smem { .. })
        };
        let use_of = |of: Site| uses(of).find(|u| !by_scalar_load(u)).or_else(|| uses(of).next());
        // The console compiler loads a descriptor again wherever it needs it, and for a
        // size it reads the dwords of a load that nothing uses as a descriptor (a texture
        // picked from the heap by an index held per lane: one load for its width, one for
        // its base level, one for each read of the image). Another load of as many dwords
        // from the same address reads the same descriptor, so what uses that one tells
        // this one's kind. The handle is still made from this load's own operands, which
        // hold here.
        let address = self.scalar.get(&site).copied();
        let twin = || {
            let a = address?;
            let same = |s: Site| x.p.blocks[s.0].insts[s.1].name() == inst.name();
            x.res
                .scalar
                .iter()
                .filter(|(s, b)| *s != site && *b == a && same(*s))
                .find_map(|(s, _)| use_of(*s))
        };
        let use_at = use_of(site).or_else(twin);
        let (first, src, props, image, uav, used) = if let Some((at, first)) = use_at {
            let src = Source::Loaded { load: site, first };
            let used = self.used_kind(&src);
            let ui: &Inst = &self.x.p.blocks[at.0].insts[at.1];
            let un = ui.name();
            let uav = un.contains("store")
                || un.contains("atomic")
                || used.is_some_and(|u| u.kind == ResourceType::Uav);
            let u = if uav { 0x1000 } else { 0 };
            let (props, image) = match &ui.fields {
                // A ray-tracing structure in a buffer of the host: read raw.
                Fields::Image { .. } if un.starts_with("image_bvh") => ((11, 0), None),
                Fields::Image { dim, .. } => {
                    let kind = match dim {
                        0 => 1,
                        1 => 2,
                        2 => 4,
                        4 => 6,
                        5 => 7,
                        _ => return Err("an image dimension (cube or MSAA)"),
                    };
                    ((kind | u, 0x409), Some(kind))
                }
                Fields::Buffer { .. } => {
                    // Raw for every untyped access, as the use's handle is
                    // (`buffer`): the size below is the raw view's bytes
                    // over the entry's stride.
                    let props = if un.starts_with("buffer_load_format")
                        || un.starts_with("buffer_store_format")
                    {
                        // Unsigned integers where the use moves halves, as
                        // the use's handle is (`buffer`).
                        let halves = self.half_place(&src, ui).is_some();
                        (10 | u, if halves { 0x405 } else { 0x409 })
                    } else {
                        (11 | u, 0)
                    };
                    if used.is_some_and(|u| u.kind == ResourceType::Cbv) {
                        self.stale.extend(inst.writes.iter().map(|w| w.1));
                        return Err("a constant buffer's descriptor read as data");
                    }
                    (props, None)
                }
                // Read by scalar buffer loads alone: the raw view `smem` reads it through.
                Fields::Smem { .. } if used.is_some_and(|u| u.kind == ResourceType::Srv) => {
                    ((11, 0), None)
                }
                // A constant buffer: nothing of its descriptor is a number.
                Fields::Smem { .. } => {
                    self.stale.extend(inst.writes.iter().map(|w| w.1));
                    return Err("a constant buffer's descriptor read as data");
                }
                _ => return Err("a scalar memory read as data"),
            };
            (first, src, props, image, uav, used)
        } else if let Some(used) = self.counted_view(site, inst, code, count) {
            // A buffer view the program only counts. A raw view of
            // it, as a used one is read, whose size in bytes over the entry's stride is the
            // record count below. A null view has none, as the console's has none.
            let src = Source::Loaded {
                load: site,
                first: 0,
            };
            (0, src, (11, 0), None, false, Some(used))
        } else {
            // A descriptor kept per lane in VGPRs (`Resources::lane_copied`): the code only
            // copies its dwords and compares them, lane against first lane, and every load
            // that reaches those lanes reads one address. Each dword stands in as its place
            // in the table, so the lanes compare equal as they do on the console.
            if self.x.res.lane_copied.contains(&site)
                && let Some(a) = self.scalar.get(&site).copied()
            {
                for k in 0..count {
                    let x = self.s.m.i32(a.offset / 4 + k);
                    self.write(inst, Reg::S(code + k as u8), x, None);
                }
                return Ok(());
            }
            // A sampler's descriptor: no program reads its dwords as numbers, so where one
            // meets numbers at a join the register is dead on that path (`dead`), as a
            // descriptor's address or format is.
            let sampler = self.readers.sampler_loads.contains(&site);
            if sampler {
                self.stale.extend(inst.writes.iter().map(|w| w.1));
                return Err("a sampler's descriptor read as data");
            }
            // A buffer view the code only takes the address of, to walk
            // the memory behind it (a ray-tracing structure): the address
            // from the host, the other dwords have no value.
            if count <= 4
                && let Some((lo, hi)) = self.view_address(site)
            {
                for k in 0..count {
                    let reg = Reg::S(code + k as u8);
                    match k {
                        0 => self.write(inst, reg, lo, None),
                        1 => self.write(inst, reg, hi, None),
                        _ => {
                            if let Some(v) = inst.write(reg) {
                                self.vals.insert(v, Val::Missing(OTHER));
                                self.stale.insert(v);
                            }
                        }
                    }
                }
                return Ok(());
            }
            // An image the program only measures (it reads the size bits of a descriptor
            // nothing samples): eight dwords are an image descriptor, taken here as 2D. Only
            // for programs refused otherwise ([`with_measured_descriptors`]).
            // shortcut: a 3D or array image would report depth or layers 1.
            let src = Source::Loaded {
                load: site,
                first: 0,
            };
            let used = self.used_kind(&src);
            if !MEASURED.get() || count != 8 || used.is_some_and(|u| u.kind != ResourceType::Srv)
            {
                return Err(ONLY_DATA);
            }
            (0, src, (2, 0x409), Some(2), false, used)
        };
        // Every descriptor load comes through here, and most only hand the
        // descriptor to the instructions that read through it. Nothing is
        // asked of the view then: no handle of it, no measure, and its
        // entry stays what those instructions make of it.
        if !self.read_as_numbers(site, inst) {
            for w in &inst.writes {
                self.vals.insert(w.1, Val::Missing(OTHER));
                self.stale.insert(w.1);
            }
            return Ok(());
        }
        // Measured: the entry is a view of the host's with a size.
        self.note_slot(&src);
        let h = self.size_view_handle(site, first, &src, props, image.is_none())?;
        let c = self.cur;
        let i32t = self.s.t.i32;
        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let mip = if image.is_some() && !uav {
            self.s.m.i32(0)
        } else {
            self.s.m.undef(i32t)
        };
        let d = self
            .s
            .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
        let field = |l: &mut Self, k: u32| l.s.m.extract(c, d, k);
        let words: Vec<(u32, V)> = match image {
            Some(kind) => {
                let one = self.s.m.i32(1);
                let w = field(self, 0);
                let (height, depth) = match kind {
                    1 => (one, one),
                    2 => (field(self, 1), one),
                    6 => (one, field(self, 1)),
                    _ => (field(self, 1), field(self, 2)),
                };
                let levels = if uav { one } else { field(self, 3) };
                let less = |l: &mut Self, x: V| l.s.m.bin(c, Bin::Sub, x, one);
                let (w, height, depth, levels) = (
                    less(self, w),
                    less(self, height),
                    less(self, depth),
                    less(self, levels),
                );
                let k = |l: &mut Self, v: u32| l.s.m.i32(v);
                let (k30, k2, k14, k16, mask) = (
                    k(self, 30),
                    k(self, 2),
                    k(self, 14),
                    k(self, 16),
                    k(self, 0x3FFF),
                );
                let d1 = self.s.m.bin(c, Bin::Shl, w, k30);
                let hi = self.s.m.bin(c, Bin::LShr, w, k2);
                let hi = self.s.m.bin(c, Bin::And, hi, mask);
                let ht = self.s.m.bin(c, Bin::Shl, height, k14);
                let d2 = self.s.m.bin(c, Bin::Or, hi, ht);
                let ty = [0, 8, 9, 0, 10, 0, 12, 13][kind as usize];
                let base = k(self, 0xFAC | ty << 28);
                let last = self.s.m.bin(c, Bin::Shl, levels, k16);
                let d3 = self.s.m.bin(c, Bin::Or, base, last);
                vec![(1, d1), (2, d2), (3, d3), (4, depth)]
            }
            None => {
                // A raw view counts bytes; the descriptor's record count is in elements.
                let mut n = field(self, 0);
                // Not the bytes the host's raw view begins early by
                // (`view_shift`; a null view counts none).
                if props.0 & 0xFF == 11
                    && let Some(shift) = self.view_shift(&src)?
                {
                    let i32t = self.s.t.i32;
                    let most = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 39, &[n, shift]);
                    n = self.s.m.bin(c, Bin::Sub, most, shift);
                }
                let stride = used.map_or(0, |u| u.stride);
                let n = if props.0 & 0xFF == 11 && stride > 1 {
                    let k = self.s.m.i32(stride);
                    self.s.m.bin(c, Bin::UDiv, n, k)
                } else {
                    n
                };
                let mut words = vec![(2, n)];
                // Its address too, where the code computes with it and the
                // host can tell it.
                let computed = (0..2u8).any(|k| {
                    inst.write(Reg::S(code + first + k))
                        .is_some_and(|v| self.computed_with(v, 6))
                });
                if first == 0
                    && computed
                    && let Some((lo, hi)) = self.view_address(site)
                {
                    words.extend([(0, lo), (1, hi)]);
                }
                words
            }
        };
        for k in 0..count {
            let rel = k.wrapping_sub(u32::from(first));
            match words.iter().find(|w| w.0 == rel) {
                Some(&(_, x)) => self.write(inst, Reg::S(code + k as u8), x, None),
                None => {
                    if let Some(v) = inst.write(Reg::S(code + k as u8)) {
                        self.vals.insert(v, Val::Missing(OTHER));
                        self.stale.insert(v);
                    }
                }
            }
        }
        Ok(())
    }

    /// `s_load_dword*` from the program's constant table.
    fn code_smem(&mut self, inst: &Inst, a: Address) -> Result<(), Why> {
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            ..
        } = inst.fields
        else {
            return Err("a scalar load");
        };
        let count = match inst.name().strip_prefix("s_load_dword") {
            Some("") => 1u32,
            Some("x2") => 2,
            Some("x4") => 4,
            Some("x8") => 8,
            Some("x16") => 16,
            _ => return Err("a scalar load from the code"),
        };
        let c = self.cur;
        let mut addr = self.s.m.i32(a.offset);
        if let Some(value) = a.dynamic {
            let mut d = self.i32_of(value)?;
            // A term held per lane reached the address through
            // `v_readfirstlane_b32`: the first lane's.
            let per_lane = self.def_block.get(&value).is_some_and(|&b| {
                let writes = |i: &Inst| i.writes.iter().any(|w| w.1 == value && matches!(w.0, Reg::V(_)));
                self.x.p.blocks[b].insts.iter().any(writes)
            });
            if per_lane {
                self.s.flags |= flags::WAVE_OPS;
                let i32t = self.s.t.i32;
                d = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d]);
            }
            addr = self.s.m.bin(c, Bin::Add, addr, d);
        }
        for k in 0..count {
            let off = self.s.m.i32(4 * k);
            let at = self.s.m.bin(c, Bin::Add, addr, off);
            let x = self.code_dword(at)?;
            self.write(inst, Reg::S(code + k as u8), x, None);
        }
        Ok(())
    }

    /// `count` consecutive dwords at a computed byte address of a constant
    /// buffer. When `addr & 15` is statically known and 4-byte aligned, loads
    /// each 16-byte row once and extracts lanes directly without dynamic
    /// component selects.
    fn cbuffer_dwords(&mut self, h: V, addr: V, count: u32) -> Vec<V> {
        if let Some(rem) = self.s.m.known_mod16(addr, 8)
            && rem & 3 == 0
        {
            let c = self.cur;
            let comp0 = rem >> 2;
            let four = self.s.m.i32(4);
            let row0 = self.s.m.bin(c, Bin::LShr, addr, four);
            let mut rows: HashMap<u32, V> = HashMap::new();
            let mut out = Vec::with_capacity(count as usize);
            for k in 0..count {
                let row_delta = (comp0 + k) >> 2;
                let comp = (comp0 + k) & 3;
                let row = *rows.entry(row_delta).or_insert_with(|| {
                    let ri = if row_delta == 0 {
                        row0
                    } else {
                        let d = self.s.m.i32(row_delta);
                        self.s.m.bin(c, Bin::Add, row0, d)
                    };
                    self.s.op(
                        c,
                        "cbufferLoadLegacy.i32",
                        Attr::ReadOnly,
                        self.s.t.cbuf_ret,
                        59,
                        &[h, ri],
                    )
                });
                out.push(self.s.m.extract(c, row, comp));
            }
            return out;
        }
        let mut out = Vec::with_capacity(count as usize);
        for k in 0..count {
            let a = if k == 0 {
                addr
            } else {
                let off = self.s.m.i32(4 * k);
                self.s.m.bin(self.cur, Bin::Add, addr, off)
            };
            out.push(self.cbuffer_dword(h, a));
        }
        out
    }

    /// The dword at a computed byte address of a constant buffer.
    fn cbuffer_dword(&mut self, h: V, a: V) -> V {
        let c = self.cur;
        let four = self.s.m.i32(4);
        let ri = self.s.m.bin(c, Bin::LShr, a, four);
        let r = self.s.op(
            c,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            self.s.t.cbuf_ret,
            59,
            &[h, ri],
        );
        let two = self.s.m.i32(2);
        let three = self.s.m.i32(3);
        let comp = self.s.m.bin(c, Bin::LShr, a, two);
        let comp = self.s.m.bin(c, Bin::And, comp, three);
        let mut x = self.s.m.extract(c, r, 0);
        for j in 1..4 {
            let e = self.s.m.extract(c, r, j);
            let jc = self.s.m.i32(j);
            let is = self.s.m.cmp(c, pred::EQ, comp, jc);
            x = self.s.m.select(c, is, e, x);
        }
        x
    }

    /// `channels` channels of the element at byte `off` of raw buffer `h`,
    /// converted from the GFX10 buffer format `format` as the hardware's
    /// typed loads do. A `tbuffer` load's channel selects are the identity
    /// whatever the descriptor's, X000, XY00, XYZ0 or XYZW by the format's
    /// channels (RDNA ISA 8.1.4, Table 31): channels past the format's read
    /// 0, W too. With `d16` each channel is 16 bits in the low half (8.1.4,
    /// "D16 Instructions"): a half float, rounded to nearest even, or an
    /// integer's low 16 bits.
    // shortcut: elements of 4 bytes or more are taken as dword-aligned.
    fn format_load(&mut self, h: V, off: V, format: u8, channels: u32, d16: bool) -> Result<Vec<V>, Why> {
        let (bits, numeric) = buffer_format(format).ok_or("a buffer format")?;
        let c = self.cur;
        let total: u32 = bits.iter().sum();
        let load = |l: &mut Self, at: V, n: u32| -> Vec<V> {
            let r = l.raw_load(h, at, n);
            (0..n).map(|k| l.s.m.extract(c, r, k)).collect()
        };
        let words = if total < 32 {
            // A byte or half inside the dword that holds it.
            let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
            let at = self.s.m.bin(c, Bin::And, off, not3);
            let w = load(self, at, 1)[0];
            let byte = self.s.m.bin(c, Bin::And, off, three);
            let sh = self.s.m.bin(c, Bin::Shl, byte, three);
            vec![self.s.m.bin(c, Bin::LShr, w, sh)]
        } else {
            load(self, off, total / 32)
        };
        let float = |l: &mut Self, f: V| l.as_int(f);
        let mut out = Vec::new();
        let mut at = 0;
        for &w in bits.iter().take(channels as usize) {
            let word = words[(at / 32) as usize];
            let field = if w == 32 {
                word
            } else {
                let sh = self.s.m.i32(at % 32);
                let t = self.s.m.bin(c, Bin::LShr, word, sh);
                let m = self.s.m.i32((1 << w) - 1);
                self.s.m.bin(c, Bin::And, t, m)
            };
            at += w;
            // Sign-extended from the field's top bit.
            let signed = |l: &mut Self| {
                if w == 32 {
                    return field;
                }
                let k = l.s.m.i32(32 - w);
                let t = l.s.m.bin(c, Bin::Shl, field, k);
                l.s.m.bin(c, Bin::AShr, t, k)
            };
            let f32t = self.s.t.f32;
            // A normalized code gives the float nearest its quotient, the ends
            // exactly 1.0 and -1.0, as the console's buffer unit converts it
            // ([`Self::norm_quotient`]): the host's division is not exact (AMD
            // gave some codes one ulp off), and titles truncate `x * (2^n - 1)`
            // back to the code (a material index in a vertex colour's alpha).
            // (VIctory da82e444, by cool_fox 9a6c829d6.) No buffer format has
            // a normalized channel of more than 16 bits.
            let x = match numeric {
                Numeric::Unorm => self.norm_quotient(field, w, Cast::UiToFp),
                Numeric::Snorm => {
                    // The signed code's quotient; the lowest code's, below
                    // -1.0, is -1.0.
                    let s = signed(self);
                    let q = self.norm_quotient(s, w - 1, Cast::SiToFp);
                    let q = self.as_float(q);
                    let minus_one = self.s.m.f32((-1.0f32).to_bits());
                    let q = self.max_min(true, q, minus_one);
                    float(self, q)
                }
                Numeric::Uscaled => {
                    let f = self.s.m.cast(c, Cast::UiToFp, field, f32t);
                    float(self, f)
                }
                Numeric::Sscaled => {
                    let s = signed(self);
                    let f = self.s.m.cast(c, Cast::SiToFp, s, f32t);
                    float(self, f)
                }
                Numeric::Uint => field,
                Numeric::Sint => signed(self),
                Numeric::Float if w == 32 => field,
                Numeric::Float => {
                    let h = match half_shift(w) {
                        0 => field,
                        k => {
                            let sh = self.s.m.i32(k);
                            self.s.m.bin(c, Bin::Shl, field, sh)
                        }
                    };
                    if d16 {
                        out.push(h);
                        continue;
                    }
                    let f = self
                        .s
                        .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
                    float(self, f)
                }
            };
            let x = match numeric {
                _ if !d16 => x,
                Numeric::Uint | Numeric::Sint => {
                    let low = self.s.m.i32(0xFFFF);
                    self.s.m.bin(c, Bin::And, x, low)
                }
                _ => {
                    // The format decoder returns VGPR bits. LegacyF32ToF16
                    // needs a float operand even for a raw 32_FLOAT field.
                    let f = self.as_float(x);
                    self.f16_bits(f)
                }
            };
            out.push(x);
        }
        let zero = self.s.m.i32(0);
        out.resize(out.len().max(channels as usize), zero);
        out.truncate(channels as usize);
        Ok(out)
    }

    /// The bits of the float nearest to `a / d`, `d = 2^w - 1`, for codes
    /// `|a| <= d` (converted by `cast`) and `w <= 16`: what the console's
    /// buffer unit gives for a normalized code. Splitting `1 / d = hi + lo`
    /// where `hi` keeps only 8 significant bits makes `a * hi` exact in f32
    /// (`16 + 8 = 24` bits), so `fmad(a, hi, a * lo)` (whether fused on
    /// hardware or unfused on WARP) rounds to the exact nearest f32 for every
    /// code of every width `2..=16`, `d / d` to 1.0, and a negative code to
    /// its magnitude's negated
    /// (`buffer_tests::normalized_quotients_are_nearest_for_every_code`).
    fn norm_quotient(&mut self, a: V, w: u32, cast: Cast) -> V {
        let c = self.cur;
        let recip = 1.0f64 / ((1u32 << w) - 1) as f64;
        let hi = f32::from_bits((recip as f32).to_bits() & 0xFFFF_0000);
        let lo = (recip - f64::from(hi)) as f32;
        let f = self.s.m.cast(c, cast, a, self.s.t.f32);
        let (hi, lo) = (self.s.m.f32(hi.to_bits()), self.s.m.f32(lo.to_bits()));
        let t = self.s.m.bin(c, Bin::Mul, f, lo);
        let r = self.fmad(f, hi, t);
        self.as_int(r)
    }

    /// The byte offset a buffer descriptor built around a root descriptor adds
    /// (constant and computed parts); none for other descriptors.
    fn built_offset(&mut self, src: &Source) -> Result<(u32, Option<V>), Why> {
        match src {
            Source::Built { address, .. } => {
                let mut x = match address.dynamic {
                    Some(v) => Some(self.i32_of(v)?),
                    None => None,
                };
                if let Some(bias) = self.root_bias(address.param) {
                    x = Some(match x {
                        Some(d) => self.s.m.bin(self.cur, Bin::Add, d, bias),
                        None => bias,
                    });
                }
                Ok((address.offset, x))
            }
            _ => Ok((0, None)),
        }
    }

    /// For a root view the host binds as a raw view that may begin before
    /// the title's address (`shader.rs` `USER_VIEW_BIAS`): the bytes to add
    /// to offsets through it. Every root UAV, and the root SRVs of programs
    /// with a spilled user-data table (the others keep the views they
    /// have).
    fn root_bias(&mut self, param: usize) -> Option<V> {
        use super::shader::USER_VIEW_BIAS;
        let rp = *self.x.native.layout.get(param)?;
        if rp.root != RootType::Descriptor {
            return None;
        }
        let kind = self
            .x
            .native
            .used
            .iter()
            .find(|u| u.user_data == rp.user_data)
            .map(|u| u.kind);
        let biased = match kind {
            Some(ResourceType::Uav) => true,
            Some(ResourceType::Srv) => crate::spill::is_spilled(self.x.native),
            _ => false,
        };
        biased.then(|| self.host_word(RootType::Other(USER_VIEW_BIAS), rp.slot, 0))
    }

    /// The used-resource entry a descriptor loaded from a table falls in.
    fn used_kind(&self, src: &Source) -> Option<&'a UsedResource> {
        if let Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } =
            src
        {
            return self.used_kind(args.first()?);
        }
        if let Source::LanePhi { args, .. } = src {
            return args.iter().flatten().find_map(|a| self.used_kind(a));
        }
        if let Source::Built { address, .. } = src {
            let rp = self.x.native.layout.get(address.param)?;
            return self
                .x
                .native
                .used
                .iter()
                .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data);
        }
        let (Source::Loaded { load, first } | Source::Fetched { load, first }) = src else {
            return None;
        };
        let a = self.scalar.get(load)?;
        let rp = self.x.native.layout.get(a.param)?;
        if rp.root != RootType::Table {
            return None;
        }
        let dword = (a.offset / 4) + u32::from(*first);
        self.x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)
    }

    /// AMD `amdxc64` (RX 9060 XT / 9070 / 9070 XT) crash fix (port of DexNom/VIctory PR 62 / Darner amd.rs):
    /// `amdxc64` dereferences a null pointer (`0xC0000005` / `exit -1073741819`) during shader
    /// compilation when a buffer's `getDimensions` size query shares a uniform heap handle with
    /// the buffer's loads. Giving the size query its own non-uniform handle prevents merging.
    fn size_view_handle(
        &mut self,
        site: Site,
        first: u8,
        src: &Source,
        props: (u32, u32),
        buffer: bool,
    ) -> Result<V, Why> {
        if !buffer || self.x.res.waterfall.loads.contains(&site) {
            return self.handle(site, src, false, props);
        }
        let index = if props == (11, 0) { self.raw_index(site, first)? } else { self.heap_index(site, first, false)? };
        let index = self.listed(src, index, false, props);
        Ok(self.s.heap_handle(self.cur, index, false, true, props))
    }

    /// The block the scalar load at `load` was lowered in, where its block is one every
    /// path to the current one takes, and else the current block. What is made of a
    /// loaded descriptor alone (its heap slot, its handle, the host's words for it) is
    /// made once at that block's end ([`Self::within`]) for every block reached through
    /// it. (A descriptor read past a path that skips its load, the register then stale,
    /// is not: the stage's lists hold it either way.)
    fn home(&self, load: Site) -> usize {
        let through = crate::ir::dominates(&self.idom, load.0, self.cur_ir);
        self.homes.get(&load).copied().filter(|_| through).unwrap_or(self.cur)
    }

    /// Runs `f` with `block` as the current one.
    fn within<T>(&mut self, block: usize, f: impl FnOnce(&mut Self) -> T) -> T {
        let here = std::mem::replace(&mut self.cur, block);
        let r = f(self);
        debug_assert_eq!(self.cur, block, "a block begun inside another's");
        self.cur = here;
        r
    }

    /// A handle for the descriptor `src` read at `site`.
    fn handle(
        &mut self,
        site: Site,
        src: &Source,
        sampler: bool,
        props: (u32, u32),
    ) -> Result<V, Why> {
        match src {
            Source::Loaded { load, first } => {
                // A waterfall loop's load at the first lane's offset reads
                // each lane's own entry (see `resource::Waterfall`), where it is used.
                let per_lane = self.x.res.waterfall.loads.contains(load) || self.per_half(*load);
                let block = if per_lane { self.cur } else { self.home(*load) };
                self.within(block, |l| {
                    let key = (l.cur, *load, *first, sampler, props);
                    if let Some(&h) = l.handles.get(&key) {
                        return Ok(h);
                    }
                    let index = if sampler || props != (11, 0) {
                        l.heap_index(*load, *first, sampler)?
                    } else {
                        l.raw_index(*load, *first)?
                    };
                    let index = l.listed(src, index, sampler, props);
                    let h = l.s.heap_handle(l.cur, index, sampler, per_lane, props);
                    l.handles.insert(key, h);
                    Ok(h)
                })
            }
            Source::Constant(words) if sampler => {
                let words: [u32; 4] = words
                    .get(..4)
                    .and_then(|w| w.try_into().ok())
                    .ok_or("a sampler constant")?;
                // Keyed by the words and the comparison: one sampler used with
                // and without comparison is two static samplers, each of the
                // kind its operations need (#250).
                let cmp = props.0 & 0x8000 != 0;
                let cmps = self.s.cmp_samplers;
                let found = (0..self.samplers.len())
                    .position(|n| self.samplers[n] == words && (cmps >> n & 1 != 0) == cmp);
                let n = match found {
                    Some(n) => n,
                    None => {
                        let n = self.samplers.len();
                        if n >= 64 {
                            return Err("more than 64 immediate samplers");
                        }
                        self.samplers.push(words);
                        if cmp {
                            self.s.cmp_samplers |= 1 << n;
                        }
                        n
                    }
                };
                Ok(self.s.sampler_handle(self.cur, n as u32))
            }
            Source::Constant(_) => Err("a constant resource descriptor"),
            Source::Built { address, .. } => {
                let rp = *self
                    .x
                    .native
                    .layout
                    .get(address.param)
                    .ok_or("a descriptor built around a table in the code")?;
                let kind = self
                    .x
                    .native
                    .used
                    .iter()
                    .find(|u| u.user_data == rp.user_data)
                    .map(|u| u.kind);
                match (rp.root, kind, props.0) {
                    (RootType::Descriptor, Some(ResourceType::Cbv) | None, 13) => {
                        Ok(self.s.root_cbv_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 11) => {
                        Ok(self.s.root_srv_handle(rp.slot))
                    }
                    // A root UAV: a raw buffer whether the access reads
                    // (11) or writes (11 with the UAV bit). Indexed
                    // accesses reach here as raw ones at index times the
                    // entry's stride (`buffer`).
                    (RootType::Descriptor, Some(ResourceType::Uav), 11 | 0x100b) => {
                        Ok(self.s.root_uav_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 0x100b) => {
                        Err("a write through a root SRV")
                    }
                    _ => Err("a typed root view"),
                }
            }
            Source::Phi { block, args } => {
                let _ = site;
                let per_lane = self.split_join(src)?;
                let raw = !sampler && props == (11, 0);
                let phi = self.chosen(raw, |l| l.descriptor_phi(*block, args, sampler, 8))?;
                let phi = self.listed(src, phi, sampler, props);
                Ok(self.s.heap_handle(self.cur, phi, sampler, per_lane, props))
            }
            Source::Select { scc, args } => {
                let per_lane = self.split_join(src)?;
                let raw = !sampler && props == (11, 0);
                let index = self.chosen(raw, |l| l.select_index(*scc, args, sampler))?;
                let index = self.listed(src, index, sampler, props);
                Ok(self.s.heap_handle(self.cur, index, sampler, per_lane, props))
            }
            Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
                // A descriptor each lane has its own of (a waterfall loop
                // reads it from the first active lane): each lane's heap
                // index, non-uniform.
                let raw = !sampler && props == (11, 0);
                let index = self.chosen(raw, |l| l.lane_heap_index(src, sampler))?;
                let index = self.listed(src, index, sampler, props);
                Ok(self.s.heap_handle(self.cur, index, sampler, true, props))
            }
        }
    }

    /// For a handle made from the scalar descriptor `src`: whether it can differ between lanes
    /// ([`Self::joined_alike`]). Where it can, the console still holds one descriptor for the
    /// wave: the per-lane branches whose lanes meet again at its joins run their regions for
    /// the whole wave there. In a compute program [`super::widen`] can make them so: the
    /// lowering names the joins' predecessors in such regions and stops with [`LANE_MASK`],
    /// the retry takes those branches wave-wide, and the joins are then alike. That is done
    /// only in a thread group of one console wave, where that wave is one host wave and the
    /// program is lowered in its plain form. Elsewhere (another stage; a group of several
    /// console waves; a wave64 program on a host of 32-lane waves, whose
    /// retries are the forms of [`super::emit_forms`] for such programs; lane pairs or each
    /// host wave on its own; a program with an indirect exit, whose per-lane regions are not
    /// known), or where the retry failed ([`with_split_joins`]), each lane keeps its own
    /// descriptor and the handle is non-uniform (`NonUniformResourceIndex`).
    fn whole_blocks(&self) -> Option<&[bool]> {
        self.whole_blocks.get_or_init(|| all_lane_blocks(self.x.st)).as_deref()
    }

    fn split_join(&self, src: &Source) -> Result<bool, Why> {
        if self.joined_alike(src) {
            return Ok(false);
        }
        // (a group of one console wave: in a group of several the waves would decide the
        // branch each on its own, and a group barrier in its region would wait for waves that
        // never enter it, as [`super::widen`] says)
        let wave = if self.x.native.wave64 { 64 } else { 32 };
        let whole = self.whole_blocks();
        let widenable = matches!(self.x.native.io, StageIo::Cs(cs) if cs.threads.iter().product::<u32>() <= wave)
            && !(self.x.native.wave64 && host_uses_wave32())
            && !LANE_PAIRS.get()
            && !LOCAL_WAVES.get()
            && whole.is_some();
        if !widenable || SPLIT_JOINS.get() {
            return Ok(true);
        }
        let mut preds = Vec::new();
        let mut visited: HashSet<*const Source> = HashSet::new();
        fn split_preds_dag(
            p: &Program,
            whole: Option<&[bool]>,
            src: &Source,
            visited: &mut HashSet<*const Source>,
            out: &mut Vec<usize>,
        ) {
            if !visited.insert(src as *const Source) {
                return;
            }
            match src {
                Source::Phi { block, args } => {
                    for &q in &p.blocks[*block].preds {
                        if !whole.is_some_and(|w| w.get(q).copied().unwrap_or(false)) {
                            out.push(q);
                        }
                    }
                    args.iter().for_each(|a| split_preds_dag(p, whole, a, visited, out));
                }
                Source::Select { args, .. } => args.iter().for_each(|a| split_preds_dag(p, whole, a, visited, out)),
                _ => {}
            }
        }
        split_preds_dag(self.x.p, whole, src, &mut visited, &mut preds);
        preds.into_iter().for_each(need);
        self.split_join_needed.set(true);
        Ok(true)
    }

    /// Whether every lane that reaches a use of the scalar descriptor `src`
    /// holds the same one. The console keeps it in SGPRs, one for the wave,
    /// but a branch on a lane mask (`s_cbranch_execz`, `vccz`) is the lane's
    /// own branch here ([`crate::structure`]), so a descriptor joined where
    /// such a branch's lanes meet again is the one each lane's own path
    /// brought: that join counts only where every predecessor is a block all
    /// lanes run (as for [`lane_uniform`]). The choice of a select is SCC,
    /// the same in every lane. A handle made from a descriptor that is not
    /// alike is marked non-uniform (`NonUniformResourceIndex`).
    fn joined_alike(&self, src: &Source) -> bool {
        let key = src as *const Source;
        if let Some(&cached) = self.joined_alike_memo.borrow().get(&key) {
            return cached;
        }
        // (loads of one fixed address on every way in: one descriptor, whichever way a lane came)
        let read = |s: &Source| match s {
            Source::Loaded { load, first } => {
                self.scalar.get(load).filter(|a| a.dynamic.is_none()).map(|a| (a.param, a.offset, *first))
            }
            _ => None,
        };
        let leaves = src.leaves();
        let one = leaves.first().and_then(|l| read(l)).is_some_and(|a| leaves.iter().all(|l| read(l) == Some(a)));
        let ans = one || match src {
            Source::Phi { block, args } => {
                let wb = self.whole_blocks();
                let whole = |q: &usize| wb.is_some_and(|w| w.get(*q).copied().unwrap_or(false));
                self.x.p.blocks[*block].preds.iter().all(whole) && args.iter().all(|a| self.joined_alike(a))
            }
            Source::Select { args, .. } => args.iter().all(|a| self.joined_alike(a)),
            Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => false,
            Source::Loaded { .. } | Source::Built { .. } | Source::Constant(_) => true,
        };
        self.joined_alike_memo.borrow_mut().insert(key, ans);
        ans
    }

    /// The heap slot of the view handle with `props` that `index`, the
    /// word of `src`, makes, in the current block. A raw handle of a shader
    /// view read through a table's list takes the word either way
    /// ([`Self::in_heap`]): the heap view's slot where the word names bytes
    /// in it, and the view's shift ([`Self::view_shift`]) is then their
    /// offset. Every other handle takes the word as a slot, and what `src`
    /// may name of a table is noted for the host
    /// ([`super::HostShader::slot_views`]).
    fn listed(&mut self, src: &Source, index: V, sampler: bool, props: (u32, u32)) -> V {
        if sampler {
            return index;
        }
        if props != (11, 0) {
            self.note_slot(src);
            return index;
        }
        if self.through_tables(src, false) { self.in_heap(index).0 } else { index }
    }

    /// Whether the dwords the descriptor load `inst` at `site` writes are
    /// read as numbers: as an operand of an instruction that does not take
    /// them as its descriptor (the uses of [`crate::resource::Descriptor`]),
    /// directly or through phis. A copy or a spill of them counts: what
    /// reads the copy is not followed.
    fn read_as_numbers(&self, site: Site, inst: &Inst) -> bool {
        let p = self.x.p;
        let r = &self.readers;
        // What the load writes, and every phi that merges one of those (the least set closed
        // under that).
        let mut values: HashSet<Value> = inst.writes.iter().map(|w| w.1).collect();
        let mut work: Vec<Value> = values.iter().copied().collect();
        while let Some(v) = work.pop() {
            for &phi in r.phis.get(&v).into_iter().flatten() {
                if values.insert(phi) {
                    work.push(phi);
                }
            }
        }
        let none = FxHashSet::default();
        let takes = r.taken.get(&site).unwrap_or(&none);
        values.iter().flat_map(|v| r.insts.get(v).into_iter().flatten()).any(|&(b, i)| {
            let at = &p.blocks[b].insts[i];
            !takes.contains(&(b, i)) && {
                let operands = crate::ir::operand_reads(p, at);
                at.reads.iter().any(|r| values.contains(&r.1) && operands.contains(&r.0))
            }
        })
    }

    /// The word of what `src` names is taken as a view's slot alone (a
    /// handle that is no raw shader view's, a measure of the view). For
    /// [`super::HostShader::slot_views`]: the table entry the code loads
    /// from a fixed place; every entry of the table where the place is not
    /// fixed (an offset the code computes, a lane's own entry).
    fn note_slot(&mut self, src: &Source) {
        for leaf in src.leaves() {
            let (Source::Loaded { load, first } | Source::Fetched { load, first }) = leaf else {
                continue;
            };
            let Some(a) = self.scalar.get(load) else {
                continue;
            };
            let Some(rp) = self.x.native.layout.get(a.param) else {
                continue;
            };
            if rp.root != RootType::Table {
                continue;
            }
            let fixed = matches!(leaf, Source::Loaded { .. })
                && a.dynamic.is_none()
                && !self.x.res.waterfall.loads.contains(load);
            let entry = if fixed { (a.offset / 4 + u32::from(*first)) / 8 } else { super::EVERY_ENTRY };
            self.slot_entries.insert((rp.slot, entry));
        }
    }

    /// The raw view a table entry's word `entry` names, in the current block: the heap slot
    /// to read the entry's bytes through, the byte at which they begin there, and whether
    /// that byte holds (else they begin at the view's start). A word from user data
    /// ([`Self::user_slot`]) is the slot the host took the list's word to, and its offset
    /// word ([`Self::view_at`]) the byte, 0 for a view's own. A list's word says by its top bit
    /// whether the bytes lie in the heap view ([`super::shader::CONSTANTS_IN_HEAP`],
    /// [`super::shader::BYTES_IN_HEAP`]): the low 28 bits are then their offset in units of
    /// 16 bytes, and the slot the heap view's.
    fn in_heap(&mut self, entry: V) -> (V, V, Option<V>) {
        if self.user_words.contains_key(&entry)
            && let Some(at) = self.view_at(entry)
        {
            return (entry, at, None);
        }
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let top = self.s.m.i32(31);
        let flag = self.s.m.bin(c, Bin::LShr, entry, top);
        let in_heap = self.s.m.cmp(c, pred::NE, flag, zero);
        let heap_view = self.s.m.i32(super::shader::heap_view_slot());
        let slot = self.s.m.select(c, in_heap, heap_view, entry);
        if self.listed_words.contains(&entry) {
            self.s.in_heap.insert(slot);
        }
        // (The shift drops the flag: offsets are below 2^32 bytes.)
        let four = self.s.m.i32(4);
        let offset = self.s.m.bin(c, Bin::Shl, entry, four);
        (slot, offset, Some(in_heap))
    }

    /// Whether a descriptor `src` picks from is loaded through a root
    /// parameter of type `Table` (`all`: every one of them).
    fn through_tables(&self, src: &Source, all: bool) -> bool {
        let mut leaves = Vec::new();
        fn walk<'s>(src: &'s Source, leaves: &mut Vec<&'s Source>) {
            match src {
                Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } => {
                    args.iter().for_each(|a| walk(a, leaves));
                }
                Source::LanePhi { args, .. } => args.iter().flatten().for_each(|a| walk(a, leaves)),
                _ => leaves.push(src),
            }
        }
        walk(src, &mut leaves);
        let tabled = |leaf: &&Source| match leaf {
            Source::Loaded { load, .. } | Source::Fetched { load, .. } => self
                .scalar
                .get(load)
                .and_then(|a| self.x.native.layout.get(a.param))
                .is_some_and(|p| p.root == RootType::Table),
            _ => false,
        };
        if all {
            !leaves.is_empty() && leaves.iter().all(tabled)
        } else {
            leaves.iter().any(tabled)
        }
    }

    /// The constants of the constant view `src` names in a descriptor
    /// table, in the current block: the handle of a raw buffer view that
    /// holds them and the byte in it at which they begin (a multiple of
    /// 16). None for a constant view that is not a table's (a root view, a
    /// descriptor the program picks from the view heap by an index it
    /// computes): those are constant buffer views of the host.
    ///
    /// The console code reads constants with scalar loads from the address
    /// in the view's descriptor; here the dword the stage's lists hold for
    /// a table's constant view ([`super::shader::SLOT_TABLES`]) says where
    /// its bytes lie. With the top bit set
    /// ([`super::shader::CONSTANTS_IN_HEAP`]) they are in title memory the
    /// card reads in place: the low 28 bits are their offset, in units of 16
    /// bytes, in the raw view of that memory at view-heap slot
    /// [`super::shader::heap_view_slot`]. Otherwise the dword is the heap
    /// slot of a raw view that begins at the constants.
    ///
    /// With `immediate` (a scalar load at a constant offset, below that byte) a fixed entry's
    /// constants are read through a root view of their own ([`Self::constant_view`]), at
    /// offset 0: a root view has no bounds, so the host gives it the bytes up to there.
    fn table_constants(&mut self, src: &Source, immediate: Option<u32>) -> Result<Option<(V, V)>, Why> {
        if !self.through_tables(src, false) {
            return Ok(None);
        }
        if !self.through_tables(src, true) {
            return Err("a constant view chosen between a table's and another descriptor");
        }
        let (entry, per_lane) = match src {
            Source::Loaded { load, first } => {
                if let Some(end) = immediate
                    && let Some(h) = self.constant_view(*load, *first, end)
                {
                    return Ok(Some((h, self.s.m.i32(0))));
                }
                let key = (self.cur, *load, *first);
                if let Some(&found) = self.constants.get(&key) {
                    return Ok(Some(found));
                }
                let entry = self.raw_index(*load, *first)?;
                // A waterfall loop's load at the first lane's offset reads
                // each lane's own entry (see `resource::Waterfall`).
                (entry, self.x.res.waterfall.loads.contains(load) || self.per_half(*load))
            }
            Source::Phi { block, args } => {
                let per_lane = self.split_join(src)?;
                (self.chosen(true, |l| l.descriptor_phi(*block, args, false, 8))?, per_lane)
            }
            Source::Select { scc, args } => {
                let per_lane = self.split_join(src)?;
                (self.chosen(true, |l| l.select_index(*scc, args, false))?, per_lane)
            }
            Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
                (self.chosen(true, |l| l.lane_heap_index(src, false))?, true)
            }
            Source::Built { .. } | Source::Constant(_) => return Ok(None),
        };
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let (slot, at, in_heap) = self.in_heap(entry);
        let at = in_heap.map_or(at, |in_heap| self.s.m.select(c, in_heap, at, zero));
        let h = self.s.heap_handle(c, slot, false, per_lane, (11, 0));
        if let Source::Loaded { load, first } = src {
            self.constants.insert((c, *load, *first), (h, at));
        }
        Ok(Some((h, at)))
    }

    /// `dx.op.rawBufferLoad.i32` of `count` (1..=4) dwords at byte `byte`
    /// (4-byte aligned), returning `dx.types.ResRet.i32`.
    fn raw_load(&mut self, h: V, byte: V, count: u32) -> V {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let ret = self.s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let (iu, mask, align) = (
            self.s.m.undef(i32t),
            self.s.m.i8((1u8 << count) - 1),
            self.s.m.i32(4),
        );
        self.s
            .op(c, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[h, byte, iu, mask, align])
    }

    /// Whether byte `byte` is known to be a dword's start.
    fn aligned(&self, byte: V) -> bool {
        self.s.m.known_zero_bits(byte, 8) & 3 == 3
    }

    /// `count` dwords at byte `byte` whatever its alignment, as the console reads them
    /// (`SH_MEM_CONFIG`'s unaligned mode), where the host's loads (`load`: `n` dwords at a
    /// dword's start) take the byte down to a dword's start: where `byte` is not known to be
    /// one ([`Self::aligned`]), the `count + 1` dwords that hold them, each two joined.
    // shortcut: a dword that runs past the view's end keeps its bytes before the end, where
    // the console reads it as 0 whole.
    fn unaligned_words(&mut self, byte: V, count: u32, load: impl FnOnce(&mut Self, V, u32) -> Vec<V>) -> Vec<V> {
        if self.aligned(byte) {
            return load(self, byte, count);
        }
        let c = self.cur;
        let (three, not3, one, k31) = (self.s.m.i32(3), self.s.m.i32(!3), self.s.m.i32(1), self.s.m.i32(31));
        let at = self.s.m.bin(c, Bin::And, byte, not3);
        let within = self.s.m.bin(c, Bin::And, byte, three);
        let shift = self.s.m.bin(c, Bin::Shl, within, three);
        let up = self.s.m.bin(c, Bin::Sub, k31, shift);
        let words = load(self, at, count + 1);
        let c = self.cur;
        let mut out = Vec::new();
        for k in 0..count as usize {
            let low = self.s.m.bin(c, Bin::LShr, words[k], shift);
            // (the next dword's bytes, shifted twice so that none stay at a dword's start)
            let high = self.s.m.bin(c, Bin::Shl, words[k + 1], one);
            let high = self.s.m.bin(c, Bin::Shl, high, up);
            out.push(self.s.m.bin(c, Bin::Or, low, high));
        }
        out
    }

    /// Single `i32` dword from raw buffer `h` at 4-byte aligned `byte`.
    fn raw_load_dword(&mut self, h: V, byte: V) -> V {
        let r = self.raw_load(h, byte, 1);
        self.s.m.extract(self.cur, r, 0)
    }

    /// Loads `count` consecutive `i32` dwords from raw buffer `h` starting at
    /// `base` (shifted by `shift` if `Some`), vectorized in chunks of up to 4.
    fn raw_load_dwords(&mut self, h: V, base: V, count: u32, shift: Option<V>) -> Vec<V> {
        let mut out = Vec::with_capacity(count as usize);
        let c = self.cur;
        let mut k = 0;
        while k < count {
            let n = (count - k).min(4);
            let a = if k == 0 {
                base
            } else {
                let off = self.s.m.i32(4 * k);
                self.s.m.bin(c, Bin::Add, base, off)
            };
            let a = match shift {
                Some(s) => self.shifted(a, s),
                None => a,
            };
            let r = self.raw_load(h, a, n);
            for j in 0..n {
                out.push(self.s.m.extract(c, r, j));
            }
            k += n;
        }
        out
    }

    /// The 16 bytes of row `row` of the constants at byte `at` of raw
    /// buffer `h` ([`Self::table_constants`]), as `dx.types.ResRet.i32`.
    fn constants_row(&mut self, h: V, at: V, row: u32) -> V {
        let k = self.s.m.i32(row << 4);
        let byte = self.s.m.bin(self.cur, Bin::Add, at, k);
        self.raw_load(h, byte, 4)
    }

    /// `count` consecutive dwords at computed byte `a` (taken down to a dword's
    /// start, as a constant buffer's rows are read) of the constants at byte `at`
    /// of raw buffer `h` ([`Self::table_constants`]).
    fn constants_dwords(&mut self, h: V, at: V, a: V, count: u32) -> Vec<V> {
        let c = self.cur;
        let whole = self.s.m.i32(!3);
        let a = self.s.m.bin(c, Bin::And, a, whole);
        let byte = self.s.m.bin(c, Bin::Add, at, a);
        self.raw_load_dwords(h, byte, count, None)
    }

    /// `f`, with [`Self::choosing`] set for a raw view's index (`raw`).
    fn chosen<T>(&mut self, raw: bool, f: impl FnOnce(&mut Self) -> T) -> T {
        let was = self.choosing;
        self.choosing |= raw;
        let out = f(self);
        self.choosing = was;
        out
    }

    /// The heap index of a descriptor chosen by SCC (uniform) between two
    /// loaded ones, in the current block.
    fn select_index(&mut self, scc: Value, args: &[Source], sampler: bool) -> Result<V, Why> {
        let [
            Source::Loaded { load: a, first: fa },
            Source::Loaded { load: b, first: fb },
        ] = args[..]
        else {
            return Err("a descriptor chosen by a condition");
        };
        let cond = match self.get(scc)? {
            Val::Bit(x) => x,
            _ => return Err("SCC without a value"),
        };
        let set = self.heap_index(a, fa, sampler)?;
        let clear = self.heap_index(b, fb, sampler)?;
        Ok(self.s.m.select(self.cur, cond, set, clear))
    }

    /// The heap index a descriptor phi picks. Each predecessor computes its
    /// heap index at its end and the join picks one with a phi; a
    /// predecessor whose descriptor is itself chosen by control flow (a
    /// phi of an earlier join, which dominates it) gives that join's phi,
    /// at most `depth` joins deep.
    fn descriptor_phi(
        &mut self,
        block: usize,
        args: &[Source],
        sampler: bool,
        depth: u32,
    ) -> Result<V, Why> {
        const WHY: Why = "a descriptor chosen by control flow";
        let p = self.x.p;
        let mut incoming = Vec::new();
        for (&q, arg) in p.blocks[block].preds.iter().zip(args) {
            if self.block[q].is_none() {
                continue;
            }
            let at = self.tail[q].ok_or(WHY)?;
            let index = match arg {
                Source::Loaded { load, first } => {
                    let here = std::mem::replace(&mut self.cur, at);
                    let index = self.heap_index(*load, *first, sampler);
                    self.cur = here;
                    index?
                }
                Source::Phi { block: inner, args: inner_args } if depth > 0 => {
                    self.descriptor_phi(*inner, inner_args, sampler, depth - 1)?
                }
                _ => return Err(WHY),
            };
            incoming.push((index, at));
        }
        let join = self.block[block].ok_or(WHY)?;
        let phi = self.s.m.phi(join, self.s.t.i32);
        self.s.m.set_phi(phi, incoming);
        Ok(phi)
    }

    /// For a sampler `src` that control flow picks
    /// from immediate samplers (a phi whose every edge gives one), a handle for each sampler it
    /// can be, in the current block, and the number among them of the one the lanes came by: a
    /// phi at the join of each edge's number, its incoming values placed as in
    /// [`Self::descriptor_phi`]. `None` for any other sampler.
    fn chosen_samplers(
        &mut self,
        site: Site,
        src: &Source,
        props: (u32, u32),
    ) -> Result<Option<(Vec<V>, V)>, Why> {
        const WHY: Why = "a descriptor chosen by control flow";
        let Source::Phi { block, args } = src else {
            return Ok(None);
        };
        // DXIL cannot merge sampler handles. Merge their indices when every
        // incoming edge supplies a complete static sampler descriptor.
        if !args.iter().all(|a| matches!(a, Source::Constant(w) if w.len() >= 4)) {
            return Ok(None);
        }
        let p = self.x.p;
        let mut kinds: Vec<&Source> = Vec::new();
        let mut handles = Vec::new();
        let mut incoming = Vec::new();
        for (&q, arg) in p.blocks[*block].preds.iter().zip(args) {
            if self.block[q].is_none() {
                continue;
            }
            let at = self.tail[q].ok_or(WHY)?;
            let n = match kinds.iter().position(|k| *k == arg) {
                Some(n) => n,
                None => {
                    handles.push(self.handle(site, arg, true, props)?);
                    kinds.push(arg);
                    kinds.len() - 1
                }
            };
            incoming.push((self.s.m.i32(n as u32), at));
        }
        if handles.is_empty() {
            return Err(WHY);
        }
        let join = self.block[*block].ok_or(WHY)?;
        let phi = self.s.m.phi(join, self.s.t.i32);
        self.s.m.set_phi(phi, incoming);
        Ok(Some((handles, phi)))
    }

    /// The bytes per element of the buffer view `src` names, if the program
    /// picks it from the view heap at an index it computes (root type
    /// `ResourceHeap`): read from the host's table by heap slot in the
    /// current block, without the bits that say more of the view
    /// ([`super::shader::VIEW_STRIDE_BITS`]).
    fn slot_stride(&mut self, src: &Source) -> Result<Option<V>, Why> {
        let word = self.slot_word(src)?;
        Ok(word.map(|word| {
            let bits = self.s.m.i32(super::shader::VIEW_STRIDE_BITS);
            self.s.m.bin(self.cur, Bin::And, word, bits)
        }))
    }

    /// Whether the typed buffer view `src` names is one of an integer format,
    /// and whether a signed one ([`super::shader::VIEW_INTEGER`]), as
    /// [`Self::slot_stride`] reads the host's table (`None`: a view the
    /// program does not pick from the heap).
    fn integer_view(&mut self, src: &Source) -> Result<Option<(V, V)>, Why> {
        let Some(word) = self.slot_word(src)? else {
            return Ok(None);
        };
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let [int, signed] = [super::shader::VIEW_INTEGER, super::shader::VIEW_SIGNED].map(|bit| {
            let bit = self.s.m.i32(bit);
            let x = self.s.m.bin(c, Bin::And, word, bit);
            self.s.m.cmp(c, pred::NE, x, zero)
        });
        Ok(Some((int, signed)))
    }

    /// The host's dword for the buffer view `src` names, if the program
    /// picks it from the view heap: its stride and kind
    /// ([`super::shader::SLOT_STRIDES`]), in the current block.
    fn slot_word(&mut self, src: &Source) -> Result<Option<V>, Why> {
        let Source::Loaded { load, first } = src else {
            return Ok(None);
        };
        let heap = self
            .scalar
            .get(load)
            .and_then(|a| self.x.native.layout.get(a.param))
            .is_some_and(|p| p.root == RootType::ResourceHeap);
        if !heap {
            return Ok(None);
        }
        let block = self.home(*load);
        self.within(block, |l| {
            let key = (l.cur, *load, *first);
            if let Some(&v) = l.strides.get(&key) {
                return Ok(Some(v));
            }
            let slot = l.heap_index(*load, *first, false)?;
            let v = l.slot_entry(super::shader::SLOT_STRIDES, slot);
            l.strides.insert(key, v);
            Ok(Some(v))
        })
    }

    /// The bytes by which the raw view of the buffer descriptor `src` begins
    /// before the console's view (`shader.rs` `SLOT_SHIFTS`), for a
    /// descriptor from a table or the view heap: read from the host's table
    /// by the heap slot the handle is made from, in the current block. None
    /// for root views (their bias is [`Self::root_bias`]) and constant
    /// descriptors.
    fn view_shift(&mut self, src: &Source) -> Result<Option<V>, Why> {
        let index = match src {
            Source::Built { .. } | Source::Constant(_) => return Ok(None),
            Source::Loaded { load, first } => {
                let block = self.home(*load);
                return self.within(block, |l| {
                    let key = (l.cur, *load, *first);
                    if let Some(&v) = l.shifts.get(&key) {
                        return Ok(Some(v));
                    }
                    let index = l.raw_index(*load, *first)?;
                    let v = l.listed_shift(src, index);
                    l.shifts.insert(key, v);
                    Ok(Some(v))
                });
            }
            Source::Phi { block, args } => self.chosen(true, |l| l.descriptor_phi(*block, args, false, 8))?,
            Source::Select { scc, args } => self.chosen(true, |l| l.select_index(*scc, args, false))?,
            Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
                self.chosen(true, |l| l.lane_heap_index(src, false))?
            }
        };
        Ok(Some(self.listed_shift(src, index)))
    }

    /// [`Self::view_shift`] of `index`, the word of `src`: of a view read
    /// through a table's list, the offset of its bytes in the heap view
    /// where the word names them there ([`Self::in_heap`]), as the raw
    /// handle of [`Self::listed`] is then the heap view's.
    fn listed_shift(&mut self, src: &Source, index: V) -> V {
        if !self.through_tables(src, false) {
            return self.slot_entry(super::shader::SLOT_SHIFTS, index);
        }
        // (read at the slot the handle takes: the heap view's, whose shift is 0, where the
        // offset is taken instead)
        let (slot, at, in_heap) = self.in_heap(index);
        let shift = self.slot_entry(super::shader::SLOT_SHIFTS, slot);
        match in_heap {
            Some(in_heap) => self.s.m.select(self.cur, in_heap, at, shift),
            None => self.s.m.bin(self.cur, Bin::Add, at, shift),
        }
    }

    /// The dword at heap slot `index` of one of the host's tables by slot, the root view
    /// `table` (`shader.rs` `SLOT_STRIDES`, `SLOT_SHIFTS`), in the current block.
    fn slot_entry(&mut self, table: u8, index: V) -> V {
        let c = self.cur;
        // Inside the table whatever the index (lanes that do not run compute one
        // too): a root view has no bounds of its own. A slot in the view heap is inside it.
        let slot = if self.s.in_heap.contains(&index) && (1..super::shader::SLOT_STRIDES_COUNT).contains(&super::shader::view_heap_limit()) {
            index
        } else {
            let last = self.s.m.i32(super::shader::SLOT_STRIDES_COUNT - 1);
            let i32t = self.s.t.i32;
            self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last])
        };
        let two = self.s.m.i32(2);
        let byte = self.s.m.bin(c, Bin::Shl, slot, two);
        let h = self.s.root_srv_handle(table);
        self.raw_load_dword(h, byte)
    }

    /// The byte offset `off` through a raw view that begins `shift` bytes
    /// early, in the current block: `min(off, 2 GiB) + shift`. An offset of
    /// 2^32 - 4, say (an element below index 0), lies outside the console's
    /// view and outside the host's, and must not wrap onto the bytes the
    /// host's view has before the console's; a shift is the host's, far
    /// below 2 GiB, so the sum cannot wrap, and the bound of a constant
    /// offset is taken here.
    fn shifted(&mut self, off: V, shift: V) -> V {
        let c = self.cur;
        const LAST: u32 = 0x7fff_ffc0;
        let within = match self.s.m.int_value(off) {
            Some(k) => self.s.m.i32((k as u32).min(LAST)),
            None => {
                let last = self.s.m.i32(LAST);
                self.s.op(c, "binary.i32", Attr::ReadNone, self.s.t.i32, 40, &[off, last])
            }
        };
        self.s.m.bin(c, Bin::Add, within, shift)
    }

    /// The heap index of a descriptor that may differ between lanes,
    /// computed in the current block (or, chosen by control flow, at the
    /// join).
    fn lane_heap_index(&mut self, src: &Source, sampler: bool) -> Result<V, Why> {
        match src {
            Source::Loaded { load, first } => self.heap_index(*load, *first, sampler),
            Source::Fetched { load, first } => self.fetched_index(*load, *first, sampler),
            Source::Lanes { mask, args } | Source::Select { scc: mask, args } => {
                let [a, b] = &args[..] else {
                    return Err("a descriptor chosen per lane");
                };
                let cond = if matches!(src, Source::Lanes { .. }) {
                    let &m = self
                        .x
                        .st
                        .masks
                        .get(mask)
                        .ok_or("a descriptor chosen per lane by an untracked mask")?;
                    self.boolean(m, self.cur)?
                } else {
                    match self.get(*mask)? {
                        Val::Bit(x) => x,
                        _ => return Err("SCC without a value"),
                    }
                };
                let set = self.lane_heap_index(a, sampler)?;
                let clear = self.lane_heap_index(b, sampler)?;
                Ok(self.s.m.select(self.cur, cond, set, clear))
            }
            Source::LanePhi { block, args } => {
                // Each predecessor computes its heap index at its end (what
                // it reads is there: the dwords are, on that edge); the join
                // picks the one of the edge the lane came by. An edge no
                // lane reading it takes gives index 0.
                let join =
                    self.block[*block].ok_or("a per-lane descriptor chosen by control flow")?;
                let mut incoming = Vec::new();
                for (&q, arg) in self.x.p.blocks[*block].preds.iter().zip(args) {
                    if self.block[q].is_none() {
                        continue;
                    }
                    let at =
                        self.tail[q].ok_or("a per-lane descriptor joined from a later block")?;
                    let index = match arg {
                        Some(arg) => {
                            let here = std::mem::replace(&mut self.cur, at);
                            let index = self.lane_heap_index(arg, sampler);
                            self.cur = here;
                            index?
                        }
                        None => self.s.m.i32(0),
                    };
                    incoming.push((index, at));
                }
                let phi = self.s.m.phi(join, self.s.t.i32);
                self.s.m.set_phi(phi, incoming);
                Ok(phi)
            }
            _ => Err("a per-lane descriptor from neither a heap load nor a choice of them"),
        }
    }

    /// The heap index of the descriptor at dword `first` of what the global
    /// load at `load` reads, in each lane: its address (base plus offsets)
    /// over the descriptor size.
    fn fetched_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        const WHY: Why = "a per-lane descriptor load";
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        let root = match self.x.native.layout.get(a.param).map(|p| p.root) {
            Some(root @ (RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap)) => root,
            _ => return Err("a descriptor outside the heaps"),
        };
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Flat {
            addr: Some(Operand::Vector { reg, .. }),
            saddr,
            offset,
            ..
        } = li.fields
        else {
            return Err(WHY);
        };
        let c = self.cur;
        // The low dword of the address: SGPR base plus VGPR offset, or the
        // VGPR pair's low half (heap addresses fit in 32 bits).
        let mut at = self.i32_of(li.read(Reg::V(reg)).ok_or(WHY)?)?;
        if let Some(Operand::Scalar { code, .. }) = saddr
            && code != NULL
        {
            let base = self.i32_of(li.read(Reg::S(code)).ok_or(WHY)?)?;
            at = self.s.m.bin(c, Bin::Add, base, at);
        }
        let k = self
            .s
            .m
            .i32((offset as i32 as u32).wrapping_add(4 * u32::from(first)));
        at = self.s.m.bin(c, Bin::Add, at, k);
        Ok(self.heap_slot(root, at, sampler))
    }

    /// The heap index of the descriptor at dword `first` of what the scalar
    /// load at `load` reads, computed in the current block.
    fn heap_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        let root = match self.x.native.layout.get(a.param).map(|p| p.root) {
            Some(root @ (RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap)) => root,
            _ => return Err("a descriptor outside the heaps"),
        };
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Smem {
            base,
            offset,
            soffset,
            ..
        } = &li.fields
        else {
            return Err("a descriptor load");
        };
        let Operand::Scalar { code, .. } = *base else {
            return Err("a descriptor load");
        };
        let fixed = a.dynamic.is_none() && !self.x.res.waterfall.loads.contains(&load);
        if root == RootType::Table && !sampler && fixed && !self.choosing
            && let Some(word) = self.user_slot(a.param, a.offset / 4 + u32::from(first))
        {
            return Ok(word);
        }
        // Else the list's word ([`Self::list_word`]).
        let k = a.offset.wrapping_add(4 * u32::from(first));
        if root == RootType::Table && !sampler && a.dynamic.is_none() && k < 1 << 31 {
            return self.list_word(a.param, k / 4).ok_or("a descriptor load");
        }
        let c = self.cur;
        let base = li.read(Reg::S(code)).ok_or("a descriptor load")?;
        let mut addr = self.i32_of(base)?;
        let k = self
            .s
            .m
            .i32((*offset as u32).wrapping_add(4 * u32::from(first)));
        addr = self.s.m.bin(c, Bin::Add, addr, k);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(li, soffset)?;
            addr = self.s.m.bin(c, Bin::Add, addr, so);
        }
        Ok(self.heap_slot(root, addr, sampler))
    }

    /// The list's word for the entry at dword `dword` of the view table of layout parameter
    /// `param`, in the current block: the table's own dword plus a constant. The host fills
    /// the dword with its list's byte offset times 8, a multiple of 32 (`d3d12x::draw`), so the
    /// list's byte is the dword over 8 plus the entry's word, the add one the driver folds
    /// into the load.
    fn list_word(&mut self, param: usize, dword: u32) -> Option<V> {
        let Val::I32(table) = self.user(param, 0) else { return None };
        let (three, word) = (self.s.m.i32(3), self.s.m.i32(dword / 8 * 4));
        let list = self.s.m.bin(self.cur, Bin::LShr, table, three);
        let byte = self.s.m.bin(self.cur, Bin::Add, list, word);
        let h = self.s.root_srv_handle(super::shader::SLOT_TABLES);
        Some(self.raw_load_dword(h, byte))
    }

    /// The heap index of the descriptor at byte `addr` of what a root
    /// parameter of type `root` points at, in the current block: `addr`
    /// over the descriptor size. A view table's descriptor is the slot in
    /// dword `addr / 32` of the stage's lists
    /// ([`super::shader::SLOT_TABLES`]), and an index the program computes
    /// into the view heap stops at the end of the title's slots
    /// ([`super::shader::view_title_limit`], a null slot).
    fn heap_slot(&mut self, root: RootType, addr: V, sampler: bool) -> V {
        let c = self.cur;
        let shift = self.s.m.i32(if sampler { 4 } else { 5 });
        let index = self.s.m.bin(c, Bin::LShr, addr, shift);
        if sampler {
            return index;
        }
        let i32t = self.s.t.i32;
        match root {
            RootType::Table => {
                let two = self.s.m.i32(2);
                let byte = self.s.m.bin(c, Bin::Shl, index, two);
                let h = self.s.root_srv_handle(super::shader::SLOT_TABLES);
                self.raw_load_dword(h, byte)
            }
            RootType::ResourceHeap => match super::shader::view_title_limit() {
                0 => index,
                limit => {
                    // (`dx.op.binary` UMin, as `Shader::heap_handle` clamps)
                    let end = self.s.m.i32(limit);
                    let index = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[index, end]);
                    self.s.in_heap.insert(index);
                    index
                }
            },
            _ => index,
        }
    }

    fn valu(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        if self.x.res.waterfall.compares.contains(&(b, i)) {
            // The first lane's dwords of a waterfall loop are each lane's
            // own (see `resource::Waterfall`).
            self.lane(inst, Some(true));
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("v_cmp_").or(name.strip_prefix("v_cmpx_")) {
            // A compare a select among values made of scalars reads ([`super::made`]): from
            // what the scalars make of its operands, so that every thread has its answer
            // (the same answer as from the registers in every lane that runs it).
            let free = self.scalars.compares.contains(&(b, i))
                && super::made::operands(self.x.p, inst)
                    .into_iter()
                    .filter(|r| matches!(r, Reg::V(_)))
                    .all(|r| inst.read(r).is_some_and(|x| self.free.contains_key(&x)));
            self.free_on = free;
            let r = if v.dpp.is_some() {
                Err("a compare with DPP")
            } else {
                self.compare(inst, rest)
            };
            self.free_on = false;
            if free
                && r.is_ok()
                && let Some(Operand::Scalar { code, .. }) = v.dst
                && let Some(lo) = inst.write(Reg::S(code))
            {
                self.free_bits.insert(lo);
            }
            if let Err(why) = r {
                for &(_, w) in &inst.writes {
                    self.lane_fail.insert(w, why);
                }
            }
            return r;
        }
        let mut guard = self.guard(b, i)?;
        if let Some(d) = v.dpp {
            let (x, enable) = self.dpp(inst, d, guard)?;
            guard = match (guard, enable) {
                (Some(g), Some(e)) => Some(self.s.m.bin(self.cur, Bin::And, g, e)),
                (g, e) => g.or(e),
            };
            self.src0 = Some(x);
        }
        // A value made of scalars alone ([`super::made`]): computed from what the scalars
        // made of its operands, so that every thread has it, not only the lanes of EXEC.
        self.free_on = match inst.writes.as_slice() {
            &[(Reg::V(_), w)] if self.scalars.needed.contains(&w) => super::made::operands(self.x.p, inst)
                .into_iter()
                .filter(|r| matches!(r, Reg::V(_)))
                .all(|r| inst.read(r).is_some_and(|x| self.free.contains_key(&x))),
            _ => false,
        };
        let r = self.valu_op(inst, guard);
        self.free_on = false;
        self.src0 = None;
        r
    }

    /// DPP: src0 as read from another lane, and which lanes write their
    /// result (none: all). Without fetch-inactive a source lane outside EXEC (`guard`) is
    /// one outside the row: 0 with bound control (and for DPP8), else no write.
    fn dpp(&mut self, inst: &Inst, dpp: Dpp, guard: Option<V>) -> Result<(V, Option<V>), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(&Operand::Vector { reg, .. }) = v.src.first() else {
            return Err("a DPP operand");
        };
        let x = self.i32_of(inst.read(Reg::V(reg)).ok_or("a DPP operand")?)?;
        let (fetch_off, zero_off) = match dpp {
            Dpp::Row { fi, bound_ctrl, .. } => (fi, bound_ctrl),
            Dpp::Lanes { fi, .. } => (fi, true),
        };
        let guard = guard.filter(|_| !fetch_off);
        let x = if zero_off { self.off_lanes_zero(x, guard) } else { x };
        let guard = guard.filter(|_| !zero_off);
        // Quad permutations and DPP8 stay in groups the pixel layout shares.
        let quad = matches!(dpp, Dpp::Row { ctrl: 0..=0xFF, .. });
        let mesh_quad = self.s.mesh.is_some() && quad;
        if !mesh_quad {
            self.cross_lane(quad)?;
        }
        // A pixel program's quad permutation goes through quad operations ([`Self::quad_read`]).
        let pixel_quad: Option<[u32; 4]> = match dpp {
            Dpp::Row { ctrl: ctrl @ 0..=0xFF, .. } if self.s.pixel => {
                Some(std::array::from_fn(|p| u32::from(ctrl) >> (2 * p) & 3))
            }
            _ => None,
        };
        if let (Some(pick), Dpp::Row { ctrl, row_mask: 0xF, bank_mask: 0xF, .. }) = (pixel_quad, dpp) {
            let r = self.quad_read(x, pick);
            let on = self.source_on(guard, |l, bit| l.quad_read(bit, pick));
            let at = (!fetch_off && self.presence.contains_key(&self.cur_ir)).then(|| self.quad_at(u32::from(ctrl)));
            return Ok(self.gate(r, on, at, true, zero_off));
        }
        let c = self.cur;
        let lane = self.lane_index();
        let k = |l: &mut Self, n: u32| l.s.m.i32(n);
        let (sixteen_mask, low) = (k(self, !15), k(self, 15));
        let row = self.s.m.bin(c, Bin::And, lane, sixteen_mask);
        let pos = self.s.m.bin(c, Bin::And, lane, low);
        // Source lane, and whether it lies in the row.
        let (src, inside, masks, zero) = match dpp {
            Dpp::Lanes { sel, .. } => {
                let (seven, not7, three) = (k(self, 7), k(self, !7), k(self, 3));
                let p = self.s.m.bin(c, Bin::And, lane, seven);
                let sh = self.s.m.bin(c, Bin::Mul, p, three);
                let sel = k(self, sel);
                let pick = self.s.m.bin(c, Bin::LShr, sel, sh);
                let pick = self.s.m.bin(c, Bin::And, pick, seven);
                let base = self.s.m.bin(c, Bin::And, lane, not7);
                (self.s.m.bin(c, Bin::Or, base, pick), None, None, false)
            }
            Dpp::Row {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                ..
            } => {
                let n = u32::from(ctrl & 15);
                let (src, inside) = match ctrl {
                    0..=0xFF => {
                        let (pick, not3) = (self.quad_at(u32::from(ctrl)), k(self, !3));
                        let base = self.s.m.bin(c, Bin::And, lane, not3);
                        (self.s.m.bin(c, Bin::Or, base, pick), None)
                    }
                    0x101..=0x10F | 0x111..=0x11F => {
                        let nn = k(self, n);
                        let left = ctrl < 0x110;
                        let (op, p) = if left {
                            (Bin::Add, pred::IULT)
                        } else {
                            (Bin::Sub, pred::IUGE)
                        };
                        let s = self.s.m.bin(c, op, lane, nn);
                        // Left: pos + n < 16; right: pos >= n.
                        let bound = if left { k(self, 16 - n) } else { nn };
                        let ok = self.s.m.cmp(c, p, pos, bound);
                        // Keep the lane index in-bounds for WaveReadLaneAt (DXIL UB otherwise).
                        (self.s.m.select(c, ok, s, lane), Some(ok))
                    }
                    0x121..=0x12F => {
                        let nn = k(self, n);
                        let t = self.s.m.bin(c, Bin::Sub, pos, nn);
                        let t = self.s.m.bin(c, Bin::And, t, low);
                        (self.s.m.bin(c, Bin::Or, row, t), None)
                    }
                    0x140 | 0x141 => {
                        let m = k(self, if ctrl == 0x140 { 15 } else { 7 });
                        let t = self.s.m.bin(c, Bin::Xor, lane, m);
                        (t, None)
                    }
                    0x150..=0x15F => {
                        let nn = k(self, n);
                        (self.s.m.bin(c, Bin::Or, row, nn), None)
                    }
                    0x160..=0x16F => {
                        let nn = k(self, n);
                        (self.s.m.bin(c, Bin::Xor, lane, nn), None)
                    }
                    _ => return Err("a DPP lane pattern"),
                };
                let masks = (row_mask != 0xF || bank_mask != 0xF).then_some((row_mask, bank_mask));
                (src, inside, masks, bound_ctrl)
            }
        };
        let read = |l: &mut Self, x| {
            if let Some(pick) = pixel_quad {
                l.quad_read(x, pick)
            } else if mesh_quad {
                l.quad_pick(x, src)
            } else {
                l.read_lane(x, src)
            }
        };
        let r = read(self, x);
        let on = self.source_on(guard, read);
        let (mut r, mut enable) = self.gate(r, on, (!fetch_off).then_some(src), pixel_quad.is_some(), zero_off);
        if let Some(inside) = inside {
            if zero {
                let z = k(self, 0);
                r = self.s.m.select(c, inside, r, z);
            } else {
                enable = Some(match enable {
                    Some(e) => self.s.m.bin(c, Bin::And, e, inside),
                    None => inside,
                });
            }
        }
        if let Some((rows, banks)) = masks {
            // Row (16 lanes) and bank (4 lanes of a row) write masks.
            let (four, two, three) = (k(self, 4), k(self, 2), k(self, 3));
            let ri = self.s.m.bin(c, Bin::LShr, lane, four);
            let ri = self.s.m.bin(c, Bin::And, ri, three);
            let bi = self.s.m.bin(c, Bin::LShr, lane, two);
            let bi = self.s.m.bin(c, Bin::And, bi, three);
            let (rm, bm) = (k(self, u32::from(rows)), k(self, u32::from(banks)));
            let rb = self.s.m.bin(c, Bin::LShr, rm, ri);
            let bb = self.s.m.bin(c, Bin::LShr, bm, bi);
            let both = self.s.m.bin(c, Bin::And, rb, bb);
            let (one, z) = (k(self, 1), k(self, 0));
            let both = self.s.m.bin(c, Bin::And, both, one);
            let on = self.s.m.cmp(c, pred::NE, both, z);
            enable = Some(match enable {
                Some(e) => self.s.m.bin(c, Bin::And, e, on),
                None => on,
            });
        }
        Ok((r, enable))
    }

    fn valu_op(&mut self, inst: &Inst, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        let c = self.cur;
        let f = |l: &mut Self, k| l.fsrc(inst, k);
        let s = |l: &mut Self, k| l.src(inst, k);
        let float = |l: &mut Self, r: V| l.write_f(inst, r, guard);
        let int = |l: &mut Self, r: V| l.write_i(inst, r, guard);
        if let Some(r) = self.valu16(inst, name, guard) {
            return r;
        }
        if let Some(op) = name.strip_prefix("v_pk_") {
            return self.packed16(inst, op, guard);
        }
        match name {
            "v_mad_u64_u32" => {
                // a * b + c, c and the result 64 bits wide; the carry out
                // of the sum is this lane's bit of the mask it names.
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let x = self.src64(inst, 2)?;
                let i64t = self.s.m.int(64);
                self.s.flags |= flags::INT64;
                let a = self.s.m.cast(c, Cast::ZExt, a, i64t);
                let b = self.s.m.cast(c, Cast::ZExt, b, i64t);
                let product = self.s.m.bin(c, Bin::Mul, a, b);
                let r = self.s.m.bin(c, Bin::Add, product, x);
                let carry = self.s.m.cmp(c, pred::IULT, r, x);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 64-bit result");
                };
                let (lo, hi) = self.split64(r);
                self.write(inst, Reg::V(reg), lo, guard);
                self.write(inst, Reg::V(reg + 1), hi, guard);
                if let Some(Operand::Scalar { code, .. }) = v.carry
                    && let Some(w) = inst.write(Reg::S(code))
                {
                    self.lane_bits.insert(w, carry);
                }
                for &(_, w) in &inst.writes {
                    self.vals
                        .entry(w)
                        .or_insert(Val::Missing("a lane mask read as data"));
                }
                Ok(())
            }
            "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => {
                let n = s(self, 0)?;
                let x = self.src64(inst, 1)?;
                let i64t = self.s.m.int(64);
                let k63 = self.s.m.i32(63);
                let n = self.s.m.bin(c, Bin::And, n, k63);
                let n = self.s.m.cast(c, Cast::ZExt, n, i64t);
                let op = match name {
                    "v_lshlrev_b64" => Bin::Shl,
                    "v_lshrrev_b64" => Bin::LShr,
                    _ => Bin::AShr,
                };
                let r = self.s.m.bin(c, op, x, n);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 64-bit result");
                };
                let (lo, hi) = self.split64(r);
                self.write(inst, Reg::V(reg), lo, guard);
                self.write(inst, Reg::V(reg + 1), hi, guard);
                Ok(())
            }
            "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32" => {
                // Cube-map face coordinates (AMD's ISA): the major axis is z
                // when |z| >= |x| and |z| >= |y|, else y when |y| >= |x|,
                // else x.
                let (x, y, z) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let (ax, ay, az) = (self.unary(6, x), self.unary(6, y), self.unary(6, z));
                let zx = self.s.m.cmp(c, pred::OGE, az, ax);
                let zy = self.s.m.cmp(c, pred::OGE, az, ay);
                let zmaj = self.s.m.bin(c, Bin::And, zx, zy);
                let ymaj = self.s.m.cmp(c, pred::OGE, ay, ax);
                let zero = self.s.m.f32(0);
                let neg = |l: &mut Self, v: V| l.s.m.cmp(c, pred::OLT, v, zero);
                let minus = |l: &mut Self, v: V| {
                    let z = l.s.m.f32(0x8000_0000);
                    l.s.m.bin(c, Bin::Sub, z, v)
                };
                let pick = |l: &mut Self, zv: V, yv: V, xv: V| {
                    let t = l.s.m.select(c, ymaj, yv, xv);
                    l.s.m.select(c, zmaj, zv, t)
                };
                let r = match name {
                    "v_cubeid_f32" => {
                        let k = |l: &mut Self, v: f32| l.s.m.f32(v.to_bits());
                        let (nz, ny, nx) = (neg(self, z), neg(self, y), neg(self, x));
                        let (f5, f4, f3, f2, f1, f0) = (
                            k(self, 5.0),
                            k(self, 4.0),
                            k(self, 3.0),
                            k(self, 2.0),
                            k(self, 1.0),
                            k(self, 0.0),
                        );
                        let zf = self.s.m.select(c, nz, f5, f4);
                        let yf = self.s.m.select(c, ny, f3, f2);
                        let xf = self.s.m.select(c, nx, f1, f0);
                        pick(self, zf, yf, xf)
                    }
                    "v_cubesc_f32" => {
                        let (nz, nx) = (neg(self, z), neg(self, x));
                        let (mx, mz) = (minus(self, x), minus(self, z));
                        let zf = self.s.m.select(c, nz, mx, x);
                        let xf = self.s.m.select(c, nx, z, mz);
                        pick(self, zf, x, xf)
                    }
                    "v_cubetc_f32" => {
                        let ny = neg(self, y);
                        let (my, mz) = (minus(self, y), minus(self, z));
                        let yf = self.s.m.select(c, ny, mz, z);
                        pick(self, my, yf, my)
                    }
                    _ => {
                        let t = pick(self, z, y, x);
                        let two = self.s.m.f32(2.0f32.to_bits());
                        self.s.m.bin(c, Bin::Mul, t, two)
                    }
                };
                float(self, r)
            }
            "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" => {
                // M0 indexes the source (movrels), the destination (movreld)
                // or both, from the encoded register up to the program's
                // VGPR count (the registers the instruction reads or writes).
                let m0_val = inst.read(Reg::S(crate::ir::M0)).ok_or("M0")?;
                let m0 = self.i32_of(m0_val)?;
                let m0_range = self
                    .s
                    .m
                    .int_value(m0)
                    .map(|k| (k as u32, k as u32, 1))
                    .or_else(|| self.u32_range(m0_val, 8));
                let const_m0 = m0_range.and_then(|(lo, hi, _)| (lo == hi).then_some(lo));
                let (
                    Some(&Operand::Vector { reg: sreg, .. }),
                    Some(Operand::Vector { reg: dreg, .. }),
                ) = (v.src.first(), v.dst)
                else {
                    return Err("an M0-relative move");
                };
                let indexed_src = name != "v_movreld_b32";
                let value = if indexed_src {
                    let max_k = 255u8.saturating_sub(sreg);
                    let (lo, hi, step) = m0_range.unwrap_or((0, u32::from(max_k), 1));
                    if lo > u32::from(max_k) {
                        self.s.m.i32(0)
                    } else {
                        let min_k = lo as u8;
                        let limit = hi.min(u32::from(max_k)) as u8;
                        let strided = if const_m0.is_none() && step > 1 {
                            let mut pairs = Vec::new();
                            let mut k = lo;
                            let mut all = hi <= u32::from(max_k);
                            while k <= u32::from(limit) {
                                if let Some(x) = inst.read(Reg::V(sreg + k as u8)) {
                                    pairs.push((k as u8, self.i32_of(x)?));
                                } else {
                                    all = false;
                                    break;
                                }
                                k = match k.checked_add(step) {
                                    Some(n) => n,
                                    None => break,
                                };
                            }
                            (all && pairs.len() <= 8 && pairs.len() * 2 < usize::from(limit - min_k) + 1)
                                .then_some(pairs)
                        } else {
                            None
                        };
                        if let Some(pairs) = strided {
                            let mut it = pairs.into_iter();
                            match it.next() {
                                None => self.s.m.i32(0),
                                Some((_, mut acc)) => {
                                    for (k, rv) in it {
                                        let kk = self.s.m.i32(u32::from(k));
                                        let is = self.s.m.cmp(c, pred::EQ, m0, kk);
                                        acc = self.s.m.select(c, is, rv, acc);
                                    }
                                    acc
                                }
                            }
                        } else {
                            let mut regs = Vec::new();
                            for k in min_k..=limit {
                                let Some(x) = inst.read(Reg::V(sreg + k)) else {
                                    break;
                                };
                                regs.push(self.i32_of(x)?);
                            }
                            match const_m0 {
                                Some(_) => regs.first().copied().unwrap_or_else(|| self.s.m.i32(0)),
                                None => {
                                    let idx = if min_k == 0 {
                                        m0
                                    } else {
                                        let base = self.s.m.i32(u32::from(min_k));
                                        self.s.m.bin(c, Bin::Sub, m0, base)
                                    };
                                    self.indexed_read(c, idx, regs)
                                }
                            }
                        }
                    }
                } else {
                    s(self, 0)?
                };
                if name == "v_movrels_b32" {
                    return int(self, value);
                }
                // Fold `guard` into `m0_dst` once (u32::MAX never matches k <= 255)
                // so each VGPR needs at most one select instead of two.
                let m0_dst = match (const_m0, guard) {
                    (None, Some(g)) => {
                        let none = self.s.m.i32(u32::MAX);
                        self.s.m.select(c, g, m0, none)
                    }
                    _ => m0,
                };
                for k in 0..=255u8.saturating_sub(dreg) {
                    let Some(_) = inst.write(Reg::V(dreg + k)) else {
                        break;
                    };
                    if const_m0 == Some(u32::from(k)) {
                        self.write_placed(inst, Reg::V(dreg + k), value, guard);
                        continue;
                    }
                    let old = match inst.read(Reg::V(dreg + k)) {
                        Some(o) => self.i32_of(o)?,
                        None => self.s.m.i32(0),
                    };
                    let out_of_range = m0_range.is_some_and(|(lo, hi, step)| {
                        let ku = u32::from(k);
                        ku < lo || ku > hi || (ku - lo) % step != 0
                    });
                    if const_m0.is_some() || out_of_range || old == value {
                        self.write_placed(inst, Reg::V(dreg + k), old, None);
                        continue;
                    }
                    let kk = self.s.m.i32(u32::from(k));
                    let is = self.s.m.cmp(c, pred::EQ, m0_dst, kk);
                    let x = self.s.m.select(c, is, value, old);
                    self.write_placed(inst, Reg::V(dreg + k), x, None);
                }
                Ok(())
            }
            "v_swap_b32" => {
                let (
                    Some(&Operand::Vector { reg: sreg, .. }),
                    Some(Operand::Vector { reg: dreg, .. }),
                ) = (v.src.first(), v.dst)
                else {
                    return Err("v_swap_b32");
                };
                let a = self.i32_of(inst.read(Reg::V(dreg)).ok_or("v_swap_b32")?)?;
                let b = self.i32_of(inst.read(Reg::V(sreg)).ok_or("v_swap_b32")?)?;
                self.write_placed(inst, Reg::V(dreg), b, guard);
                if dreg != sreg {
                    self.write_placed(inst, Reg::V(sreg), a, guard);
                }
                Ok(())
            }
            "v_ffbh_u32" | "v_ffbh_i32" => {
                // Counted from the top bit, -1 when none (DXIL's too).
                let a = s(self, 0)?;
                let op = if name == "v_ffbh_u32" { 33 } else { 34 };
                let r = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, op, &[a]);
                int(self, r)
            }
            "v_mov_b32" => {
                if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
                    let a = f(self, 0)?;
                    return float(self, a);
                }
                let a = s(self, 0)?;
                int(self, a)
            }
            "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32"
            | "v_max_f32" | "v_min_f32" => {
                let (a, bb) = (f(self, 0)?, f(self, 1)?);
                let r = match name {
                    // The three lower endpoints use min(x - y, span) + y.
                    // If x is NaN, keep its sign through the subtraction.
                    // The sign is observable in the packed integer result.
                    "v_sub_f32" if !under_wine() && super::by_hash::current_lowering().probe_endpoints
                        .is_some_and(|s| s.lower.iter().any(|p| usize::from(p[0]) == inst.machine.offset)) =>
                    {
                        let diff = self.s.m.bin(c, Bin::Sub, a, bb);
                        let nan = self.is_nan_f32(a);
                        self.s.m.select(c, nan, a, diff)
                    }
                    // Both endpoints can be NaNs with opposite signs. The
                    // first source supplies the sign packed into the block.
                    "v_add_f32" if !under_wine() && super::by_hash::current_lowering().probe_endpoints
                        .is_some_and(|s| s.lower.iter().any(|p| usize::from(p[1]) == inst.machine.offset)) =>
                    {
                        let sum = self.s.m.bin(c, Bin::Add, a, bb);
                        let nan = self.is_nan_f32(a);
                        self.s.m.select(c, nan, a, sum)
                    }
                    // Keep the four-channel contribution separate from the
                    // loop sum. Native Windows AMD otherwise reassociates
                    // the dot product with the accumulator. Subtracting
                    // the sign-flipped term preserves the f32 boundary.
                    "v_add_f32" if inst.machine.offset == 916 && super::by_hash::current_lowering().glass_sum =>
                        {
                        let bits = self.as_int(a);
                        let sign = self.s.m.i32(0x8000_0000);
                        let flipped = self.s.m.bin(c, Bin::Xor, bits, sign);
                        let neg = self.as_float(flipped);
                        self.s.m.bin(c, Bin::Sub, bb, neg)
                    }
                    "v_add_f32" => self.s.m.bin(c, Bin::Add, a, bb),
                    "v_sub_f32" => self.s.m.bin(c, Bin::Sub, a, bb),
                    "v_subrev_f32" => self.s.m.bin(c, Bin::Sub, bb, a),
                    "v_mul_f32" => self.s.m.bin(c, Bin::Mul, a, bb),
                    "v_mul_legacy_f32" => self.legacy_mul(inst, a, bb),
                    "v_max_f32" => self.max_min(true, a, bb),
                    _ => self.max_min(false, a, bb),
                };
                float(self, r)
            }
            "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" => {
                // shortcut: DXIL has no fused f32 multiply-add; FMad lets the driver fuse.
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                // The patch decoder adds its result to the previous image.
                // Splitting these products caused drift on native Windows.
                // Keep the separate v_fmac_f32 accumulation chain native.
                let r = if name == "v_fma_f32" && super::by_hash::current_lowering().patch_decode {
                    self.wide_mad(a, bb, cc)
                } else {
                    self.guest_mad(inst.machine.offset, a, bb, cc)
                };
                float(self, r)
            }
            "v_div_scale_f32" => {
                // RDNA2 IEEE f32 division expands into `v_div_scale_f32` -> NR ->
                // `v_div_fmas_f32` -> `v_div_fixup_f32`; `v_div_fixup_f32` lowers
                // directly to hardware `fdiv(num, den)`, so scale/fmas are stripped
                // by `opt::DEAD`.
                let a = f(self, 0)?;
                float(self, a)?;
                if let Some(Operand::Scalar { code, .. }) = v.carry
                    && let Some(w) = inst.write(Reg::S(code))
                {
                    let f_false = self.s.m.bool(false);
                    self.lane_bits.insert(w, f_false);
                }
                for &(_, w) in &inst.writes {
                    self.vals
                        .entry(w)
                        .or_insert(Val::Missing("a lane mask read as data"));
                }
                Ok(())
            }
            "v_div_fmas_f32" => {
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let r = self.fmad(a, bb, cc);
                float(self, r)
            }
            "v_div_fixup_f32" => {
                let (_q, den, num) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let r = self.s.m.bin(c, Bin::SDiv, num, den);
                float(self, r)
            }
            "v_fmac_f32" | "v_mac_f32" | "v_fmac_legacy_f32" => {
                let (a, bb) = (f(self, 0)?, f(self, 1)?);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("an accumulator");
                };
                let acc = inst.read(Reg::V(reg)).ok_or("an accumulator")?;
                let acc = match self.floats.get(&acc) {
                    Some(&x) => x,
                    None => {
                        let x = self.i32_of(acc)?;
                        self.as_float(x)
                    }
                };
                let r = match name {
                    // PS_WaterUpdateWet averages four normalized samples.
                    // Scaling by 1/4 is exact here. Keeping the running sum
                    // first avoids a reversed FMad chain on Linux AMD that
                    // feeds rounding errors into subsequent wetness draws.
                    "v_fmac_f32" if matches!(inst.machine.offset, 296 | 304 | 328 | 336 | 356 | 364)
                        && super::by_hash::current_lowering().wet_sum =>
                    {
                        let m = self.s.m.bin(c, Bin::Mul, a, bb);
                        self.s.m.bin(c, Bin::Add, acc, m)
                    }
                    // ptfx param5.y ends with s3 * v36 then s2 * v36.
                    // Express the final add with its accumulator first to
                    // preserve the two steps on Linux AMD.
                    "v_fmac_f32" if inst.machine.offset == 4152 && super::by_hash::current_lowering().particle_sum => {
                        let m = self.s.m.bin(c, Bin::Mul, a, bb);
                        self.s.m.bin(c, Bin::Add, acc, m)
                    }
                    "v_fmac_f32" => self.guest_mad(inst.machine.offset, a, bb, acc),
                    "v_mac_f32" => {
                        let m = self.s.m.bin(c, Bin::Mul, a, bb);
                        self.s.m.bin(c, Bin::Add, m, acc)
                    }
                    _ => self.legacy_fma(inst, a, bb, acc),
                };
                float(self, r)
            }
            "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" => {
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let m = self.s.m.bin(c, Bin::Mul, a, bb);
                let r = self.s.m.bin(c, Bin::Add, m, cc);
                float(self, r)
            }
            "v_fma_legacy_f32" => {
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let r = self.legacy_fma(inst, a, bb, cc);
                float(self, r)
            }
            "v_max3_f32" | "v_min3_f32" | "v_med3_f32" => {
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let r = match name {
                    "v_max3_f32" => {
                        let t = self.max_min(true, a, bb);
                        self.max_min(true, t, cc)
                    }
                    "v_min3_f32" => {
                        let t = self.max_min(false, a, bb);
                        self.max_min(false, t, cc)
                    }
                    _ => self.med3(a, bb, cc),
                };
                float(self, r)
            }
            "v_rcp_f32" | "v_rcp_iflag_f32" => {
                // shortcut: the hardware reciprocal is approximate (1 ULP); this divides.
                let a = f(self, 0)?;
                let one = self.s.m.f32(1.0f32.to_bits());
                let r = self.s.m.bin(c, Bin::SDiv, one, a);
                // Refine the depth viewport scales before truncating row
                // indices, and the timestep reciprocal at the velocity clamp.
                // A one-ulp clamp error propagates to neighboring cells.
                let lowering = super::by_hash::current_lowering();
                let depth_scale = lowering.histogram_depth.is_some_and(|sites| sites.contains(&inst.machine.offset));
                let timestep = self.velocity_reciprocal == Some(inst.machine.offset);
                // A low reciprocal of the waveform range sends saturated
                // samples to the penultimate bin when the product is floored.
                let waveform = lowering.scope_bins && inst.machine.offset == 0x184;
                // Only the two-layer interior has a reciprocal at this offset.
                // Keeping FMad order alone still leaves the red channel low.
                let interior = lowering.interior_color && inst.machine.offset == 94812;
                let attenuation = (lowering.ray_miss && matches!(inst.machine.offset, 14348 | 14492))
                    || (lowering.volumetric_miss && inst.machine.offset == 8488)
                    || (lowering.voxel_resolve && inst.machine.offset == 18304);
                // A one-ULP reciprocal error rounds the clamped product to 1.
                // Its complement then produces 0 * infinity at byte 13496,
                // changing the minimum and the transmission branch.
                let transmission = lowering.transmission_weight && inst.machine.offset == 12036;
                // Thirteen reciprocal weights feed the bloom sum.
                // Errors survive cancellation in the final channel.
                let bloom = lowering.bloom_weights && inst.machine.offset == 0x14c;
                // A depth of 9/16 can put a boundary pixel just inside
                // the weather volume and turn a discard into a write.
                let weather = (lowering.weather_depth && inst.machine.offset == 0xe4)
                    || (lowering.dust_normal && inst.machine.offset == 0x125c);
                // A low reciprocal changes three wet skin channels from 1 to NaN.
                // The f32 correction still crosses a blend boundary on WARP.
                // A one-step shift in reconstructed depth survives the
                // decal's cross product and changes the blend at 0x4c78.
                let projection = (lowering.srgb_round_trip.is_some() || lowering.default_decal)
                    && super::feedback::projected_depth(&self.x.native.code, inst.machine.offset);
                let decal_reciprocal = projection
                    || (lowering.srgb_round_trip.is_some() && super::feedback::normal_reciprocal(&self.x.native.code, inst.machine.offset))
                    || (lowering.wet_skin && inst.machine.offset == 0x49bc)
                    // At 0x109c a low reciprocal shifts the skin blend
                    // across 1, changing sqrt(1 - blend) from NaN to finite.
                    || (lowering.dust_skin && inst.machine.offset == 0x109c)
                    // The weight from 0x8e8 moves the final blend across 1.
                    || (lowering.default_decal && inst.machine.offset == 0x8e8);
                // One ULP in the cube reciprocal changes the sine hash
                // by a third of a turn on the second star of seed 3.
                let star = lowering.star_hash && inst.machine.offset == 0x250;
                // The constraint weight and inverse length feed both copies
                // of the projected position. Refine the roots below as well.
                let spline = lowering.spline_estimate && matches!(inst.machine.offset, 0xbfc | 0x10d4);
                let water = self.seed_inputs.contains(&inst.machine.offset);
                // A low reciprocal moved the mirror coordinates toward zero.
                use super::by_hash::TransformScale;
                let offset = inst.machine.offset;
                let octa = matches!(lowering.transform_scale, Some(TransformScale::Octa { reciprocals, .. }) if reciprocals.contains(&offset));
                let mirror = (lowering.mirror_frame && matches!(offset, 0x8cc | 0x8e4))
                    || matches!(lowering.transform_scale, Some(TransformScale::Wide(sites)) if sites.contains(&offset));
                let transform_float = match lowering.transform_scale {
                    Some(TransformScale::Single(site)) => site == offset,
                    Some(TransformScale::Float(sites)) => sites.contains(&offset),
                    Some(TransformScale::Lit { reciprocals, .. }) => reciprocals.contains(&offset),
                    _ => false,
                };
                // Both decal normals are packed to 12 bits and read on later draws.
                // A one-step packing error can grow even with unchanged inputs.
                let normal_feedback = (lowering.wet_decal && matches!(inst.machine.offset, 0x164 | 0x4f08 | 0x5254))
                    || (lowering.dust_skin && matches!(inst.machine.offset, 0x16c | 0x30f4 | 0x48f4));
                // Hue and Color amplify errors when converting the blended
                // channels back from x / (1 + x). Refining every reciprocal
                // can produce NaNs on finite reference draws.
                let footage_scale = lowering.footage_hue.is_some_and(|[end, restore]| {
                    inst.machine.offset < end || inst.machine.offset >= restore
                });
                let blend = lowering.blend_start.is_some_and(|pc| inst.machine.offset >= pc);
                let probe_index = lowering.probe_indices.is_some_and(|sites|
                    sites.iter().any(|&pc| usize::from(pc) == inst.machine.offset));
                let saturation = lowering.deferred_roots
                    && super::feedback::saturation_reciprocal(&self.x.native.code, inst.machine.offset);
                let r = if normal_feedback
                    || ((octa || star || spline || water || mirror || decal_reciprocal || lowering.dynamic_particle || lowering.skin_roots) && !under_wine())
                {
                    self.wide_inverse(a, r, false)
                } else if blend || saturation || (lowering.bvh_velocity && inst.machine.offset == 0x2114) || self.cascade.is_some() || lowering.mesh_depth || lowering.caustics || lowering.skinning || lowering.histogram_luminance || lowering.occlusion_depth || depth_scale || timestep || waveform || interior || attenuation || weather || transform_float || decal_reciprocal || transmission || self.dissolve_cos.is_some() || footage_scale || probe_index || bloom || lowering.temporal_static.is_some() || star || spline || water || lowering.ray_prepass.is_some() || lowering.octa_projection || lowering.skin_roots || lowering.particle_roots || lowering.skin_frame.is_some() {
                    let zero = self.s.m.f32(0);
                    let neg = self.s.m.bin(c, Bin::Sub, zero, a);
                    let error = self.fmad(neg, r, one);
                    let corrected = self.fmad(r, error, r);
                    // A black or white channel can give a zero denominator.
                    // Preserve its infinite reciprocal before the correction
                    // forms 0 * infinity, even under relaxed NaN handling.
                    let valid = if blend {
                        let magnitude = self.unary(6, r);
                        let limit = self.s.m.f32(f32::INFINITY.to_bits());
                        self.s.m.cmp(c, pred::OLT, magnitude, limit)
                    } else {
                        self.s.m.cmp(c, pred::OEQ, corrected, corrected)
                    };
                    self.s.m.select(c, valid, corrected, r)
                } else {
                    r
                };
                float(self, r)
            }
            "v_rsq_f32" | "v_sqrt_f32" | "v_log_f32" | "v_exp_f32" | "v_fract_f32"
            | "v_trunc_f32" | "v_floor_f32" | "v_ceil_f32" | "v_rndne_f32" | "v_sin_f32"
            | "v_cos_f32" => {
                let a = f(self, 0)?;
                let op = match name {
                    "v_rsq_f32" => 25,
                    "v_sqrt_f32" => 24,
                    "v_log_f32" => 23,
                    "v_exp_f32" => 21,
                    "v_fract_f32" => 22,
                    "v_trunc_f32" => 29,
                    "v_floor_f32" => 27,
                    "v_ceil_f32" => 28,
                    "v_rndne_f32" => 26,
                    "v_sin_f32" => 13,
                    _ => 12,
                };
                let rules = super::by_hash::current_lowering();
                // Weathering decals decode and re-encode sRGB in place. Small log2 and
                // exp2 errors darken even unchanged texels over repeated draws.
                let decal_color = rules.srgb_round_trip.is_some_and(|sites| sites.contains(inst.machine.offset));
                let aces = rules.in_aces_transform(inst.machine.offset);
                // The 2.4 multiplier amplifies log2 error. Even with the log
                // corrected, native exp2 can move the subsequent material
                // blend by several ULPs. The literal multiply occupies two
                // words between the log2 and exp2 in material_log.
                let color_log = aces || decal_color || rules.deferred_srgb.or(rules.color_logs)
                    .is_some_and(|sites| sites.contains(&(inst.machine.offset as u32)));
                use super::by_hash::TransformScale;
                let lit_basis = matches!(rules.transform_scale, Some(TransformScale::Lit { inverse_roots, .. })
                    if inverse_roots.contains(&inst.machine.offset));
                // Subtracting the inner root from one amplifies its error.
                // Correcting just that root leaves the outer root biased low.
                let deferred_root = op == 24 && self.deferred_roots.as_ref().is_some_and(|sites| sites.contains(&inst.machine.offset));
                let lit_length = matches!(rules.transform_scale, Some(TransformScale::Lit { length, .. })
                    if length == Some(inst.machine.offset));
                // Octa subtracts dot(p, axis) / dot(normalize(p), axis)
                // from length(p). Errors in the basis and either length
                // can dominate the small residual exported in parameter 6.
                // Reflection rays pack two 12-bit octahedral coordinates.
                // A one-ULP error in the basis can move a coordinate.
                let octa_basis = matches!(rules.transform_scale, Some(TransformScale::Octa { inverse_roots, .. })
                    if inverse_roots.contains(&inst.machine.offset));
                // A unit in either normalized vector can change the sign
                // of the projection. Missing the full blend leaves values
                // above one at sqrt(1 - color).
                let feedback_normal = op == 25 && rules.srgb_round_trip.is_some()
                    && super::feedback::normal_length(&self.x.native.code, inst.machine.offset);
                let refine_rsq = feedback_normal
                    || (op == 25 && self.normal_frame.as_ref().is_some_and(|sites| sites.contains(&inst.machine.offset)))
                    || octa_basis || rules.ray_prepass.is_some() || rules.skin_roots || rules.particle_roots || rules.skin_frame.is_some() || rules.octa_projection || rules.star_hash
                    || (rules.ray_miss && inst.machine.offset == 1168)
                    || (rules.voxel_resolve && inst.machine.offset == 1004)
                    || (rules.spline_estimate && inst.machine.offset == 0xa4c)
                    || self.seed_inputs.contains(&inst.machine.offset);
                // The hue blend divides sine by cosine. A last-bit error
                // in either component survives the RGB reconstruction.
                let blend = rules.blend_start.is_some_and(|pc| inst.machine.offset >= pc);
                let r = match op {
                    21 if blend || aces || rules.footage_hue.is_some() || rules.volume_weight == Some(inst.machine.offset)
                        || rules.deferred_srgb.is_some_and(|sites| sites.iter().any(|&log| log as usize + 12 == inst.machine.offset)) => {
                        let n = self.unary(26, a);
                        let x = self.s.m.bin(c, Bin::Sub, a, n);
                        // Keep the rounding residual of 1 + x ln(2). A single
                        // rounded slope skews 1 - exp2(x) toward positive errors.
                        let mut r = self.s.m.f32(1.3246388e-6f32.to_bits());
                        for coeff in [1.5297324e-5f32, 0.00015403492, 0.0013333502,
                                      0.009618129, 0.05550411, 0.2402265] {
                            let v = self.s.m.f32(coeff.to_bits());
                            r = self.fmad(x, r, v);
                        }
                        let one = self.s.m.f32(1f32.to_bits());
                        let ln2 = self.s.m.f32(std::f32::consts::LN_2.to_bits());
                        let hi = self.fmad(x, ln2, one);
                        let rem = self.s.m.bin(c, Bin::Sub, one, hi);
                        let e = self.fmad(x, ln2, rem);
                        let lo = std::f64::consts::LN_2 - f64::from(std::f32::consts::LN_2);
                        let lo = self.s.m.f32((lo as f32).to_bits());
                        let e = self.fmad(x, lo, e);
                        let t = self.s.m.bin(c, Bin::Mul, x, r);
                        let tail = self.fmad(x, t, e);
                        let r = self.s.m.bin(c, Bin::Add, hi, tail);
                        let scale = self.unary(21, n);
                        let y = self.s.m.bin(c, Bin::Mul, r, scale);
                        let limit = self.s.m.f32(127.5f32.to_bits());
                        let magnitude = self.unary(6, a);
                        let regular = self.s.m.cmp(c, pred::OLT, magnitude, limit);
                        let native = self.unary(21, a);
                        self.s.m.select(c, regular, y, native)
                    }
                    21 if rules.volumetric_miss && matches!(inst.machine.offset, 8156 | 8180 | 8208) => {
                        // A one-step error in exp2 can zero the weight 1 - exp2(x).
                        // A legacy multiply then discards even an infinite factor.
                        // For |x| < 2^-12 the cubic remainder is below 1e-12.
                        let native = self.unary(21, a);
                        let magnitude = self.unary(6, a);
                        let limit = self.s.m.f32(0x3980_0000);
                        let small = self.s.m.cmp(c, pred::OLT, magnitude, limit);
                        let one = self.s.m.f32(1.0f32.to_bits());
                        let linear = self.s.m.f32(std::f32::consts::LN_2.to_bits());
                        let quadratic = self.s.m.f32(0.2402265f32.to_bits());
                        let slope = self.fmad(a, quadratic, linear);
                        let rounded = self.fmad(a, slope, one);
                        self.s.m.select(c, small, rounded, native)
                    }
                    24 if rules.hair_sqrt.is_some_and(|pcs| pcs.contains(&inst.machine.offset)) => {
                        // One Newton step for each root in sqrt(1 - sqrt(x)).
                        // Subtraction amplifies the first root's error. Byte
                        // zero gives a zero second root. Every nonzero root
                        // exceeds 0.009, so the floor only guards zero.
                        let r = self.unary(24, a);
                        let zero = self.s.m.f32(0);
                        let neg = self.s.m.bin(c, Bin::Sub, zero, r);
                        let error = self.fmad(neg, r, a);
                        let half = self.s.m.f32(0.5f32.to_bits());
                        let floor = self.s.m.f32(0.001f32.to_bits());
                        let denom = self.max_min(true, r, floor);
                        let inv = self.s.m.bin(c, Bin::SDiv, half, denom);
                        self.fmad(inv, error, r)
                    }
                    // Wet decal feedback subtracts the first root from one.
                    // A one-step root error grows across subsequent draws.
                    // Dust encodes entry 15 with paired square roots before reading
                    // it on the next draw. On RTX PRO 6000 a five-ULP error here
                    // shifts the color in entry 11 by 53 ULP after sixteen draws.
                    24 if deferred_root || lit_length || (rules.mirror_normal && inst.machine.offset == 0x32c)
                        || (rules.wet_decal && (20652..=20952).contains(&inst.machine.offset))
                        || (rules.dust_skin && (18008..=18440).contains(&inst.machine.offset))
                        || rules.length_sqrt == Some(inst.machine.offset) || rules.ray_prepass.is_some() || rules.octa_projection || rules.skin_roots || rules.particle_roots || rules.skin_frame.is_some() || (rules.spline_estimate && inst.machine.offset == 0x10c4) => {
                        // One Newton step for the length. The residual a-r*r
                        // needs a fused product even on native Windows.
                        let r = self.unary(24, a);
                        let zero = self.s.m.f32(0);
                        let neg = self.s.m.bin(c, Bin::Sub, zero, r);
                        let error = if rules.static_particle() || under_wine() || rules.wet_decal { self.fmad(neg, r, a) } else { self.wide_mad(neg, r, a) };
                        let half = self.s.m.f32(0.5f32.to_bits());
                        // Zero is valid for both ray lengths and decal channels.
                        // Avoid inf * 0 in the correction, which can survive the
                        // NaN check on Wine. All positive f32 roots exceed this floor.
                        let denom = if deferred_root || rules.ray_prepass.is_some() || rules.dust_skin || rules.wet_decal {
                            let floor = self.s.m.f32(1e-30f32.to_bits());
                            self.max_min(true, r, floor)
                        } else { r };
                        let inv = self.s.m.bin(c, Bin::SDiv, half, denom);
                        let result = if rules.static_particle() || under_wine() || rules.wet_decal || rules.mirror_normal { self.fmad(inv, error, r) } else { self.wide_mad(inv, error, r) };
                        // sqrt(1 - 2^-24) is just below the midpoint to 1.
                        // The Newton step can round up, biasing the ray
                        // weight down when the length is in its denominator.
                        let result = if deferred_root || rules.wet_decal {
                            // Rounding this root up to one erases 2^-12 from
                            // the encoded channel on every subsequent draw.
                            let below_one = self.s.m.f32(0x3f7f_ffff);
                            let edge = self.s.m.cmp(c, pred::OEQ, a, below_one);
                            self.s.m.select(c, edge, below_one, result)
                        } else if rules.ray_prepass.is_some() {
                            let below_one = self.s.m.f32(0x3f7f_ffff);
                            let edge = self.s.m.cmp(c, pred::OEQ, a, below_one);
                            // The same edge at the next power of four
                            // affects the opaque SSR depth reconstruction.
                            let below_four = self.s.m.f32(0x407f_ffff);
                            let below_two = self.s.m.f32(0x3fff_ffff);
                            let scaled = self.s.m.cmp(c, pred::OEQ, a, below_four);
                            let corrected = self.s.m.select(c, scaled, below_two, result);
                            self.s.m.select(c, edge, below_one, corrected)
                        } else { result };
                        let valid = self.s.m.cmp(c, pred::OEQ, result, result);
                        self.s.m.select(c, valid, result, r)
                    }
                    23 if color_log || rules.histogram_luminance || rules.skin_frame.and_then(|s| s.falloff).is_some_and(|s| s.log.contains(&inst.machine.offset))
                        || self.seed_inputs.contains(&inst.machine.offset)
                        || rules.probe_endpoints.is_some_and(|s| {
                            usize::from(s.log) == inst.machine.offset
                                || (under_wine() && host_uses_wave32()
                                    && s.lower_logs.iter().any(|&pc| usize::from(pc) == inst.machine.offset))
                        }) => {
                        // The secondary skin position uses pow(abs(cos), k).
                        // Unlike the water seeds, this can start below one.
                        // Center the mantissa around one with a signed exponent.
                        let bits = self.as_int(a);
                        let start = self.s.m.i32(std::f32::consts::FRAC_1_SQRT_2.to_bits());
                        let n = self.s.m.bin(c, Bin::Sub, bits, start);
                        let mask = self.s.m.i32(0xff80_0000);
                        let e = self.s.m.bin(c, Bin::And, n, mask);
                        let inf = self.s.m.f32(f32::INFINITY.to_bits());
                        let finite = self.s.m.cmp(c, pred::OLT, a, inf);
                        let zero = self.s.m.i32(0);
                        let e = self.s.m.select(c, finite, e, zero);
                        let m = self.s.m.bin(c, Bin::Sub, bits, e);
                        let m = self.as_float(m);
                        let one = self.s.m.f32(1f32.to_bits());
                        let x = self.s.m.bin(c, Bin::Sub, m, one);
                        let shift = self.s.m.i32(23);
                        let power = self.s.m.bin(c, Bin::AShr, e, shift);
                        let power = self.s.m.cast(c, Cast::SiToFp, power, self.s.t.f32);
                        let r = self.water_curve(x, power, true);
                        if rules.color_logs.is_some_and(|logs| logs.contains(&(inst.machine.offset as u32))) {
                            // The nonlinear arm starts above 0.04045, so
                            // zero and subnormals take the linear path.
                            self.s.m.select(c, finite, r, a)
                        } else if color_log || rules.histogram_luminance || rules.skin_frame.is_some() || rules.probe_endpoints.is_some() {
                            // Preserve native log2 for zero and subnormal inputs.
                            let min = self.s.m.f32(f32::MIN_POSITIVE.to_bits());
                            let normal = self.s.m.cmp(c, pred::OGE, a, min);
                            let native = self.unary(23, a);
                            // A histogram range can overflow when divided by a tiny minimum.
                            let normal = if color_log || rules.histogram_luminance || rules.probe_endpoints.is_some() {
                                self.s.m.bin(c, Bin::And, normal, finite)
                            } else {
                                normal
                            };
                            self.s.m.select(c, normal, r, native)
                        } else {
                            self.s.m.select(c, finite, r, a)
                        }
                    }
                    // Skin deformation uses 1 - exp2(x). A last-bit difference
                    // near one survives the 24-bit position packing.
                    // Both water prepasses multiply the ray weight
                    // by exp2. A low estimate biases the result.
                    21 if rules.ray_prepass.is_some_and(|pass| pass.weight == Some(inst.machine.offset))
                        || decal_color || rules.histogram_luminance || rules.skin_frame.and_then(|s| s.falloff).is_some_and(|s| s.exp.contains(&inst.machine.offset))
                        || self.seed_inputs.contains(&inst.machine.offset) => {
                        let n = self.unary(26, a);
                        let x = self.s.m.bin(c, Bin::Sub, a, n);
                        let one = self.s.m.f32(1f32.to_bits());
                        let r = self.water_curve(x, one, false);
                        let scale = self.unary(21, n);
                        let y = self.s.m.bin(c, Bin::Mul, r, scale);
                        // exp2(round(x)) can overflow before exp2(x).
                        let limit = self.s.m.f32(127.5f32.to_bits());
                        let regular = self.s.m.cmp(c, pred::OLT, a, limit);
                        let native = self.unary(21, a);
                        // A zero input can send log2(0) into exp2. Subtracting
                        // round(-inf) from -inf would turn zero into a NaN.
                        let regular = if decal_color || rules.histogram_luminance || rules.ray_prepass.is_some() || rules.skin_frame.is_some() {
                            let low = self.s.m.f32((-126.0f32).to_bits());
                            let normal = self.s.m.cmp(c, pred::OGE, a, low);
                            self.s.m.bin(c, Bin::And, regular, normal)
                        } else {
                            regular
                        };
                        self.s.m.select(c, regular, y, native)
                    }
                    25 if (rules.wet_decal && matches!(inst.machine.offset, 0x150 | 0x5f4 | 0x2798 | 0x2d24 | 0x2d64 | 0x3e58 | 0x4b74 | 0x4bf4))
                        || (rules.default_decal && matches!(inst.machine.offset, 0x128 | 0x1cb0 | 0x1d30))
                        || (rules.dust_skin && matches!(inst.machine.offset, 0x128 | 0x5a8 | 0x144c | 0x2d54 | 0x2dd4)) => {
                        // The comparison at 0x4c78, 0x2e58 or 0x1db4 consumes a near-zero
                        // projection. The earlier inverse lengths also affect the packed
                        // normals carried between draws. Round only once.
                        let r = self.unary(25, a);
                        let refined = self.wide_inverse(a, r, true);
                        // At 1 - 2^-23 the first Newton step from 1 lands
                        // exactly on the midpoint. The true result is above it.
                        let near_one = self.s.m.f32(0x3f7f_fffe);
                        let correct = self.s.m.cmp(c, pred::OEQ, a, near_one);
                        let rounded = self.s.m.f32(0x3f80_0001);
                        self.s.m.select(c, correct, rounded, refined)
                    }
                    25 if (rules.wet_normal && inst.machine.offset == 0x2938)
                        || (rules.underwater_dust_skin && inst.machine.offset == 0x2bf0) => {
                        // rsqrt(1 - 2^-23) is just above 1 + 2^-24. A float
                        // Newton step lands on the midpoint and rounds down.
                        // The next projection cancels nearly the entire normal.
                        let r = self.unary(25, a);
                        let near_one = self.s.m.f32(0x3f7f_fffe);
                        let correct = self.s.m.cmp(c, pred::OEQ, a, near_one);
                        let rounded = self.s.m.f32(0x3f80_0001);
                        self.s.m.select(c, correct, rounded, r)
                    }
                    25 if refine_rsq && !rules.static_particle() && !under_wine() => {
                        let r = self.unary(25, a);
                        self.wide_inverse(a, r, true)
                    }
                    25 if rules.mirror_normal || refine_rsq || lit_basis || (rules.bvh_velocity && matches!(inst.machine.offset, 0x1a04 | 0x1a08 | 0x21c0)) => {
                        // Split a*r to retain its low bits in 1 - a*r*r.
                        let r = self.unary(25, a);
                        let zero = self.s.m.f32(0);
                        let one = self.s.m.f32(1.0f32.to_bits());
                        let half = self.s.m.f32(0.5f32.to_bits());
                        let ar = self.s.m.bin(c, Bin::Mul, a, r);
                        let neg_ar = self.s.m.bin(c, Bin::Sub, zero, ar);
                        let neg_r = self.s.m.bin(c, Bin::Sub, zero, r);
                        let lo = self.fmad(a, r, neg_ar);
                        let error = self.fmad(neg_r, ar, one);
                        let error = self.fmad(neg_r, lo, error);
                        let scale = self.s.m.bin(c, Bin::Mul, half, r);
                        let refined = self.fmad(scale, error, r);
                        // UnpackVB normalizes twice. At 1 - 2^-23 the second
                        // rsqrt rounds down at the Newton midpoint (as for
                        // wet_normal above), shrinking the displacement.
                        let refined = if feedback_normal || rules.mirror_normal || rules.bvh_velocity || rules.ray_prepass.is_some() || rules.particle_roots || (rules.unpack_normal && inst.machine.offset == 0xc78) {
                            // The same midpoint shortens the particle length
                            // stored at byte 48. It also moves the alpha SSR ray
                            // across a 12-bit coordinate boundary.
                            let near_one = self.s.m.f32(0x3f7f_fffe);
                            let correct = self.s.m.cmp(c, pred::OEQ, a, near_one);
                            let rounded = self.s.m.f32(0x3f80_0001);
                            self.s.m.select(c, correct, rounded, refined)
                        } else {
                            refined
                        };
                        let valid = self.s.m.cmp(c, pred::OEQ, refined, refined);
                        self.s.m.select(c, valid, refined, r)
                    }
                    // The glare loop forms a direction at 316/320. Each tap hashes
                    // its displaced UV with fract(sin(turns) * 43758.55) at 432.
                    // A one-ULP change at either step can wrap the fraction.
                    // Dynamic particle emission rotates the direction before
                    // normalizing it. Preserve the turn angle for both components.
                    // Skinning decodes a tangent from a packed angle. A few
                    // bits of error in either component can reverse the
                    // normalized cross product of nearly parallel vectors.
                    // The later cosines set the deformation weight. An error
                    // there shifted the packed Y positions toward smaller values.
                    13 if blend || self.noise_sines.contains(&inst.machine.offset) || rules.ray_prepass.is_some() || rules.particle_roots || rules.bvh_angles || rules.skin_frame.is_some_and(|sites| sites.rotation[0] == inst.machine.offset)
                        || (rules.star_hash && inst.machine.offset == 0x2cc)
                        || (rules.glare_jitter && matches!(inst.machine.offset, 320 | 432)) => {
                        let whole = self.unary(26, a);
                        let part = self.s.m.bin(c, Bin::Sub, a, whole);
                        let t = self.unary(6, part);
                        let half = self.s.m.f32(0.5f32.to_bits());
                        let folded = self.s.m.bin(c, Bin::Sub, half, t);
                        let x = self.max_min(false, t, folded);
                        let zero = self.s.m.f32(0);
                        let r = if self.noise_sines.contains(&inst.machine.offset) || rules.glare_jitter || rules.static_particle() || (under_wine() && !rules.dynamic_particle) { self.quarter_sine(x, zero) } else { self.sine_in_turns(x, false) };
                        let neg = self.s.m.bin(c, Bin::Sub, zero, r);
                        let below = self.s.m.cmp(c, pred::OLT, part, zero);
                        self.s.m.select(c, below, neg, r)
                    }
                    24 if {
                        let l = super::by_hash::current_lowering();
                        l.caustics || l.skinning
                            || (l.material_resolve && !super::by_hash::native_material_sqrt())
                    } => {
                        // Correct the output's last bit with the residual
                        // a - r*r evaluated by one fused multiply-add. Preserve
                        // zero, infinity and NaN when refinement is undefined.
                        let r = self.unary(24, a);
                        let zero = self.s.m.f32(0);
                        let neg = self.s.m.bin(c, Bin::Sub, zero, r);
                        let err = self.fmad(neg, r, a);
                        let half = self.s.m.f32(0.5f32.to_bits());
                        let inv = self.s.m.bin(c, Bin::SDiv, half, r);
                        let res = self.fmad(inv, err, r);
                        let ok = self.s.m.cmp(c, pred::OEQ, res, res);
                        self.s.m.select(c, ok, res, r)
                    }
                    25 if self.cascade.is_some() || super::by_hash::current_lowering().caustics || super::by_hash::current_lowering().skinning => {
                        // One Newton step r + r/2 * (1 - a*r*r). Split a*r into
                        // its rounded product and fused residual so cancellation
                        // near one does not erase the correction.
                        let r = self.unary(25, a);
                        let zero = self.s.m.f32(0);
                        let one = self.s.m.f32(1.0f32.to_bits());
                        let half = self.s.m.f32(0.5f32.to_bits());
                        let neg_r = self.s.m.bin(c, Bin::Sub, zero, r);
                        let product = self.s.m.bin(c, Bin::Mul, a, r);
                        let neg_product = self.s.m.bin(c, Bin::Sub, zero, product);
                        let error = self.fmad(a, r, neg_product);
                        let residual = self.fmad(neg_r, product, one);
                        let correction = self.fmad(neg_r, error, residual);
                        let scale = self.s.m.bin(c, Bin::Mul, half, r);
                        let refined = self.fmad(scale, correction, r);
                        // Keep the hardware result for zero, infinity and NaN.
                        let valid = self.s.m.cmp(c, pred::OEQ, refined, refined);
                        self.s.m.select(c, valid, refined, r)
                    }
                    12 if blend || rules.ray_prepass.is_some() || rules.particle_roots || rules.bvh_angles || rules.skin_frame.is_some_and(|sites| sites.rotation[1..].contains(&inst.machine.offset))
                        || self.dissolve_cos == Some(inst.machine.offset) || (rules.glare_jitter && inst.machine.offset == 316) => self.dissolve_cosine(a),
                    12 | 13 => self.trig_turns(a, op == 12, inst.machine.offset),
                    22 => self.fract(a, 1.0, f32::from_bits(0x3F7F_FFFF)),
                    _ => self.unary(op, a),
                };
                float(self, r)
            }
            "v_cvt_i32_f32" | "v_cvt_u32_f32" | "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32" => {
                let mut a = f(self, 0)?;
                if name == "v_cvt_rpi_i32_f32" {
                    let h = self.s.m.f32(0.5f32.to_bits());
                    a = self.s.m.bin(c, Bin::Add, a, h);
                }
                if name != "v_cvt_i32_f32" && name != "v_cvt_u32_f32" {
                    a = self.unary(27, a);
                }
                // D3D's conversions saturate and give 0 for NaN, as the
                // hardware does (checked on the RX 6700 XT and WARP).
                let op = if name == "v_cvt_u32_f32" {
                    // RADV can fold a signed integer converted through f32
                    // back to its original bits. Preserve saturation to zero
                    // at the left and top edges of the trail depth image.
                    if matches!(inst.machine.offset, 0x310 | 0x314 | 0x418 | 0x51c)
                        && super::by_hash::current_lowering().trail_coords
                    {
                        let zero = self.s.m.f32(0);
                        a = self.binary(35, a, zero);
                    }
                    Cast::FpToUi
                } else {
                    Cast::FpToSi
                };
                let r = self.s.m.cast(c, op, a, self.s.t.i32);
                int(self, r)
            }
            "v_permlane16_b32" | "v_permlanex16_b32" => {
                // Each lane reads src0 of a lane of its own 32-lane half,
                // picked by nibble (lane & 15) of {src2, src1}: within its
                // own row of 16 (`v_permlane16`) or the other row of its
                // half (`v_permlanex16`). The pick stays inside a half, so a
                // console wave of 64 run as two host waves of 32 needs no
                // exchange. A source lane outside EXEC is read as it is with
                // op_sel's fetch-inactive bit, else gives 0 with its bound
                // control bit and leaves vdst as it was without.
                self.cross_lane(false)?;
                let (fetch_off, zero_off) = (v.opsel & 1 != 0, v.opsel & 2 != 0);
                let off = guard.filter(|_| !fetch_off);
                let x = s(self, 0)?;
                let x = if zero_off { self.off_lanes_zero(x, off) } else { x };
                let (s1, s2) = (s(self, 1)?, s(self, 2)?);
                let lane = self.lane_index();
                let [k15, k8, k7, k2, k16, not31, not15] =
                    [15, 8, 7, 2, 16, !31, !15].map(|x| self.s.m.i32(x));
                let low = self.s.m.bin(c, Bin::And, lane, k15);
                // nibble `low` of the 64-bit selector: src1 holds lanes 0-7
                let hi_word = self.s.m.cmp(c, pred::IUGE, low, k8);
                let word = self.s.m.select(c, hi_word, s2, s1);
                let n = self.s.m.bin(c, Bin::And, low, k7);
                let sh = self.s.m.bin(c, Bin::Shl, n, k2);
                let pick = self.s.m.bin(c, Bin::LShr, word, sh);
                let pick = self.s.m.bin(c, Bin::And, pick, k15);
                let row = if name == "v_permlanex16_b32" {
                    // the other row of this half
                    let half = self.s.m.bin(c, Bin::And, lane, not31);
                    let other = self.s.m.bin(c, Bin::And, lane, k16);
                    let other = self.s.m.bin(c, Bin::Xor, other, k16);
                    self.s.m.bin(c, Bin::Or, half, other)
                } else {
                    self.s.m.bin(c, Bin::And, lane, not15)
                };
                let from = self.s.m.bin(c, Bin::Or, row, pick);
                let r = self.read_lane(x, from);
                let on = self.source_on(off.filter(|_| !zero_off), |l, bit| l.read_lane(bit, from));
                let (r, on) = self.gate(r, on, (!fetch_off).then_some(from), false, zero_off);
                let guard = match (guard, on) {
                    (Some(g), Some(on)) => Some(self.s.m.bin(c, Bin::And, g, on)),
                    (g, on) => g.or(on),
                };
                self.write_i(inst, r, guard)
            }
            "v_cvt_f32_f64" => {
                let (lo, hi) = self.f64_pair(inst, 0)?;
                let bits = self.f64_to_f32_bits(lo, hi);
                let r = self.as_float(bits);
                float(self, r)
            }
            "v_cvt_f32_i32" | "v_cvt_f32_u32" | "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1"
            | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                let mut a = s(self, 0)?;
                if let Some(n) = name.strip_prefix("v_cvt_f32_ubyte") {
                    let sh = self.s.m.i32(8 * u32::from(n.as_bytes()[0] - b'0'));
                    let ff = self.s.m.i32(0xff);
                    a = self.s.m.bin(c, Bin::LShr, a, sh);
                    a = self.s.m.bin(c, Bin::And, a, ff);
                }
                let op = if name == "v_cvt_f32_i32" {
                    Cast::SiToFp
                } else {
                    Cast::UiToFp
                };
                let r = self.s.m.cast(c, op, a, self.s.t.f32);
                float(self, r)
            }
            "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                // Each source is f32, or with op_sel_hi the low (op_sel: high)
                // f16 half; neg_hi is the absolute value here.
                let mut xs = Vec::new();
                for i in 0..3 {
                    let op = v.src.get(i).ok_or("a missing operand")?;
                    let mut x = if v.opsel_hi >> i & 1 != 0 {
                        let x = self.f16_operand(inst, op)?;
                        let h = if v.opsel >> i & 1 != 0 {
                            let k16 = self.s.m.i32(16);
                            self.s.m.bin(c, Bin::LShr, x, k16)
                        } else {
                            x
                        };
                        self.s
                            .op(c, "legacyF16ToF32", Attr::ReadNone, self.s.t.f32, 131, &[h])
                    } else {
                        let x = self.operand(inst, op)?;
                        self.as_float(x)
                    };
                    if v.neg_hi >> i & 1 != 0 {
                        x = self.unary(6, x);
                    }
                    if v.neg >> i & 1 != 0 {
                        let z = self.s.m.f32(0x8000_0000);
                        x = self.s.m.bin(c, Bin::Sub, z, x);
                    }
                    xs.push(x);
                }
                let mut r = self.fmad(xs[0], xs[1], xs[2]);
                if name == "v_fma_mix_f32" {
                    return float(self, r);
                }
                if v.clamp {
                    r = self.unary(7, r);
                }
                // The f16 result goes to one half; the other half stays.
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a mixed-precision result");
                };
                // An old value with none of its own (a first interpolation half the second
                // half recomputes) keeps zero, as in `write_half`.
                let old = match inst.read(Reg::V(reg)).map(|o| self.i32_of(o)) {
                    Some(Ok(o)) => o,
                    _ => self.s.m.i32(0),
                };
                let h = self.narrow_at(r, inst.machine.offset);
                let (keep, h) = if name == "v_fma_mixhi_f16" {
                    let k16 = self.s.m.i32(16);
                    (0xFFFF, self.s.m.bin(c, Bin::Shl, h, k16))
                } else {
                    (0xFFFF_0000, h)
                };
                let keep = self.s.m.i32(keep);
                let old = self.s.m.bin(c, Bin::And, old, keep);
                let x = self.s.m.bin(c, Bin::Or, old, h);
                self.write(inst, Reg::V(reg), x, guard);
                Ok(())
            }
            "v_cvt_pkrtz_f16_f32" => {
                let (a, bb) = (f(self, 0)?, f(self, 1)?);
                // (toward zero whatever MODE says)
                let lo = self.f16_bits(a);
                let hi = self.f16_bits(bb);
                let sh = self.s.m.i32(16);
                let hi = self.s.m.bin(c, Bin::Shl, hi, sh);
                let r = self.s.m.bin(c, Bin::Or, lo, hi);
                int(self, r)
            }
            "v_pack_b32_f16" => {
                // Two f16 sources (op_sel: their high halves; abs and neg on
                // the sign bit) into the low and high half.
                let mut halves = Vec::new();
                for k in 0..2 {
                    let op = v.src.get(k).ok_or("a missing operand")?;
                    let mut x = self.f16_operand(inst, op)?;
                    if v.opsel >> k & 1 != 0 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(c, Bin::LShr, x, k16);
                    }
                    let mask = if v.abs >> k & 1 != 0 { 0x7FFF } else { 0xFFFF };
                    let mask = self.s.m.i32(mask);
                    x = self.s.m.bin(c, Bin::And, x, mask);
                    if v.neg >> k & 1 != 0 {
                        let sign = self.s.m.i32(0x8000);
                        x = self.s.m.bin(c, Bin::Xor, x, sign);
                    }
                    halves.push(x);
                }
                let k16 = self.s.m.i32(16);
                let hi = self.s.m.bin(c, Bin::Shl, halves[1], k16);
                let r = self.s.m.bin(c, Bin::Or, halves[0], hi);
                int(self, r)
            }
            "v_cndmask_b32" => {
                let mask = match v.src.get(2) {
                    Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
                    _ => None,
                };
                const UNTRACKED: Why = "a select on an untracked mask";
                // a select among values made of scalars: on the compare's answer, which every
                // thread has, not on the lane's bit of the mask (clear outside EXEC)
                let answer = match mask {
                    Some(m) if self.free_on && self.free_bits.contains(&m) => self.lane_bits.get(&m).copied(),
                    _ => None,
                };
                if answer.is_none() {
                    self.free_on = false;
                }
                let cond = match mask.and_then(|m| self.x.st.masks.get(&m).copied()) {
                    _ if answer.is_some() => answer.expect("checked"),
                    Some(m) => self.boolean(m, c)?,
                    // A mask the code holds as a number (a constant bit
                    // pattern: every other lane, every other pair...):
                    // this lane's bit of it. Exact where host lanes are
                    // the console's.
                    None if self.mask_data == MaskData::Console => {
                        // Each host wave taken as a wave of its own has no
                        // console lane numbers to pick the bits by.
                        if self.local {
                            return Err("a constant lane mask in a half-wave");
                        }
                        let m = mask.ok_or(UNTRACKED)?;
                        let lo = self.i32_of(m).map_err(|_| UNTRACKED)?;
                        // wave64: the register after it holds lanes 32-63.
                        let high = match v.src.get(2) {
                            Some(&Operand::Scalar { code, .. }) if self.x.native.wave64 => {
                                Some(inst.read(Reg::S(code + 1)).ok_or(UNTRACKED)?)
                            }
                            _ => None,
                        };
                        let hi = match high {
                            Some(h) => Some(self.i32_of(h).map_err(|_| UNTRACKED)?),
                            None => None,
                        };
                        self.cross_lane(false)?;
                        self.lane_bit(c, lo, hi)
                    }
                    None => return Err(UNTRACKED),
                };
                if v.abs != 0 || v.neg != 0 {
                    let (a, bb) = (f(self, 0)?, f(self, 1)?);
                    let r = self.s.m.select(c, cond, bb, a);
                    return float(self, r);
                }
                // Keep material channel choices in float SSA. Routing these through
                // integer bitcasts can make wave32 drivers reuse a neighboring
                // channel for the default case of a chain of selects.
                if self.x.native.stage == HwStage::Cs && host_uses_wave32()
                    && v.sdwa.is_none() && v.dpp.is_none() && !v.clamp && v.omod == 0
                    && let [Operand::Vector { reg: a, .. }, Operand::Vector { reg: b, .. }, ..] = v.src.as_slice()
                    && let Some(&a) = inst.read(Reg::V(*a)).and_then(|x| self.floats.get(&x))
                    && let Some(&b) = inst.read(Reg::V(*b)).and_then(|x| self.floats.get(&x))
                    && let Some(cmp) = mask.and_then(|m| self.def_inst(m))
                    && let Some(index) = record_selector(cmp)
                    && self.def_inst(index).is_some_and(indexed_dword)
                {
                    let r = self.s.m.select(c, cond, b, a);
                    return float(self, r);
                }
                let (a, bb) = (s(self, 0)?, s(self, 1)?);
                let r = self.s.m.select(c, cond, bb, a);
                int(self, r)
            }
            "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32"
            | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
                // The carry (borrow) out is a lane mask: this lane's bit.
                let (mut a, mut bb) = (s(self, 0)?, s(self, 1)?);
                if name.contains("subrev") {
                    std::mem::swap(&mut a, &mut bb);
                }
                let cin = if name.ends_with("_ci_u32") {
                    let m = match v.src.get(2) {
                        Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
                        _ => None,
                    };
                    let m = m
                        .and_then(|m| self.x.st.masks.get(&m).copied())
                        .ok_or("a carry-in from an untracked mask")?;
                    Some(self.boolean(m, c)?)
                } else {
                    None
                };
                let (r, carry) = self.add_sub_carry(c, name.starts_with("v_add"), a, bb, cin);
                int(self, r)?;
                if let Some(Operand::Scalar { code, .. }) = v.carry
                    && let Some(w) = inst.write(Reg::S(code))
                {
                    self.lane_bits.insert(w, carry);
                }
                for &(_, w) in &inst.writes {
                    self.vals
                        .entry(w)
                        .or_insert(Val::Missing("a lane mask read as data"));
                }
                Ok(())
            }
            "v_readlane_b32" => {
                let (a, lane) = (s(self, 0)?, s(self, 1)?);
                // A computed lane in a pixel or vertex program is a host lane
                // (from a mask or `v_mbcnt`); a constant one is the console's.
                if self.mask_data == MaskData::Host && !matches!(lane, V::Const(_)) {
                    self.s.flags |= flags::WAVE_OPS;
                } else {
                    self.cross_lane(false)?;
                }
                if let Some(slot) = self.exchange.as_ref().map(|e| e.0) {
                    if self.local && self.local_any {
                        // this host wave's lane of that number (lanes 32..63 are 0..31 here)
                        let k31 = self.s.m.i32(31);
                        let here = self.s.m.bin(self.cur, Bin::And, lane, k31);
                        let r = self.read_lane(a, here);
                        return int(self, r);
                    }
                    if self.local {
                        return Err("a lane read in a half-wave");
                    }
                    if self.exchange.as_ref().is_some_and(|e| e.1) {
                        // a group of 32 or fewer: the lane is in this host wave
                        let r = self.read_lane(a, lane);
                        return int(self, r);
                    }
                    // the lane that holds it may be in the other host wave: it gives it through LDS
                    if !self.all_lanes(self.cur_ir) {
                        need(self.cur_ir);
                        return Err("a lane read where not every lane runs");
                    }
                    if self.batch_slots.is_some() {
                        let r = self.lane_reads(inst, a, lane);
                        return int(self, r);
                    }
                    let cl = self.console_lane();
                    let is = self.s.m.cmp(self.cur, pred::EQ, cl, lane);
                    let k = self.exchange_pair(slot);
                    let at = self.begin_guarded(Some(is));
                    let lds = self.s.lds();
                    let ptr = self.s.m.element(self.cur, lds, k);
                    self.s.m.store(self.cur, ptr, a);
                    self.end_guarded(at, &[]);
                    let c2 = self.cur;
                    self.group_sync(c2);
                    let ptr = self.s.m.element(c2, lds, k);
                    let r = self.s.m.load(c2, ptr);
                    self.group_sync(c2);
                    return int(self, r);
                }
                // A lane that left by a per-lane branch above, or a loop of its own block that
                // it reads in ([`lane_loop`]), keeps its register, which the console reads at a
                // computed lane whatever its EXEC; the host's read of a lane not there is
                // undefined: the branch is taken by the whole wave (`super::widen`; the host's
                // read where it cannot be, `with_split_joins`). Not for the first lane of a mask
                // (`s_ff1`), which is one that runs.
                let first_of_mask = matches!(v.src.get(1), Some(&Operand::Scalar { code, .. })
                    if inst.read(Reg::S(code)).is_some_and(|x| self.x.p.blocks.iter().flat_map(|b| &b.insts)
                        .any(|q| q.name().starts_with("s_ff1_i32") && q.write(Reg::S(code)) == Some(x))));
                if matches!(self.x.native.io, StageIo::Cs(_))
                    && !matches!(lane, V::Const(_))
                    && !first_of_mask
                    && !SPLIT_JOINS.get()
                    && (self.whole_blocks().is_some_and(|w| !w[self.cur_ir]) || lane_loop(self.x.st, self.cur_ir))
                {
                    need(self.cur_ir);
                    self.split_join_needed.set(true);
                }
                let mask = self.s.m.i32(if self.x.p.wave64 { 63 } else { 31 });
                let lane = self.s.m.bin(c, Bin::And, lane, mask);
                let r = self.read_lane(a, lane);
                int(self, r)
            }
            "v_writelane_b32" => {
                // The lane given takes the scalar; the others keep their value.
                // On RDNA2 v_writelane_b32 ignores EXEC (used to spill SGPRs into inactive lanes).
                let (a, lane) = (s(self, 0)?, s(self, 1)?);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a lane write");
                };
                let old = match inst.read(Reg::V(reg)) {
                    Some(o) => self.i32_of(o)?,
                    None => self.s.m.i32(0),
                };
                self.cross_lane(false)?;
                if self.local && !self.local_any {
                    return Err("a lane write in a half-wave");
                }
                let mask = self.s.m.i32(if self.x.p.wave64 { 63 } else { 31 });
                let lane = self.s.m.bin(c, Bin::And, lane, mask);
                let me = self.console_lane();
                let is = self.s.m.cmp(c, pred::EQ, me, lane);
                let r = self.s.m.select(c, is, a, old);
                self.write_i(inst, r, None)
            }
            "v_readfirstlane_b32"
                if inst
                    .writes
                    .first()
                    .is_some_and(|w| self.x.res.waterfall.reads.contains(&w.1)) =>
            {
                // A waterfall loop's read of a descriptor dword: the lane's own.
                let a = s(self, 0)?;
                int(self, a)
            }
            "v_readfirstlane_b32"
                if matches!(v.src.first(), Some(&Operand::Vector { reg, .. })
                    if inst.read(Reg::V(reg)).is_some_and(|x| self.own_bits.alike.contains(&x))) =>
            {
                // The bits a loop over a wave OR has still to visit (`own_bits`): every lane of
                // the host wave holds the same, so the first lane's is the lane's own.
                let a = s(self, 0)?;
                int(self, a)
            }
            "v_readfirstlane_b32"
                if self.made_of.reads.contains(&self.cur_site)
                    && matches!(v.src.first(), Some(&Operand::Vector { reg, .. })
                        if inst.read(Reg::V(reg)).is_some_and(|x| self.made.contains_key(&x))) =>
            {
                // A value made of scalars, which the lanes in EXEC hold: the number it was made
                // as, which every lane of the console wave computed for itself.
                let Some(&Operand::Vector { reg, .. }) = v.src.first() else { unreachable!() };
                let m = inst.read(Reg::V(reg)).and_then(|x| self.made.get(&x).copied()).expect("checked");
                int(self, m)
            }
            "v_readfirstlane_b32"
                if self.scalars.reads.contains(&(self.cur_ir, self.cur_inst))
                    && matches!(v.src.first(), Some(&Operand::Vector { reg, .. })
                        if inst.read(Reg::V(reg)).is_some_and(|x| self.free.contains_key(&x))) =>
            {
                // A value made of scalars alone, which every lane of EXEC holds: what this
                // thread's scalars make of it, with no wave operation ([`super::made`]).
                let Some(&Operand::Vector { reg, .. }) = v.src.first() else {
                    unreachable!()
                };
                let made = inst.read(Reg::V(reg)).and_then(|x| self.free.get(&x).copied()).expect("checked");
                int(self, made)
            }
            "v_readfirstlane_b32" => {
                let a = s(self, 0)?;
                // two host waves that exchange: the console's first lane may be in the other
                // one, unless every lane holds the same value
                let alike = match v.src.first() {
                    Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)).is_some_and(|x| match &self.alike {
                        Some(al) => al.holds(x, self.cur_ir),
                        None => self.uniform.contains(&x),
                    }),
                    _ => true,
                };
                if alike && self.alike.is_some() {
                    // Every lane of the console wave holds the same there (`alike`), inside
                    // EXEC or not: the first lane's value is this lane's own. No other lane
                    // is asked, so it does not matter which lanes the host runs together.
                    return int(self, a);
                }
                let (mine, any) = self.first_lane(a, guard);
                let halves = self.exchange.as_ref().is_some_and(|e| !e.1) && !self.local;
                let r = if halves && !alike {
                    if !self.all_lanes(self.cur_ir) {
                        // shortcut: this takes the host wave's own first lane, exact when
                        // the value is the same in every lane of the console wave (the
                        // ray-tracing builder's scans read a sum of scalars this way, inside
                        // a loop whose exit is per console wave).
                        return int(self, mine);
                    }
                    let c = self.cur;
                    if guard.is_none() {
                        // Every lane is in EXEC: the console's first lane is
                        // lane 0, which the lower half of every console wave
                        // has. No half needs to ask the other whether it has
                        // a lane (an exchange of the constant 1: two group
                        // barriers), and the lower half's value is the answer.
                        let (lo, _) = self.exchange_halves(c, mine);
                        lo
                    } else {
                        let i32t = self.s.t.i32;
                        let has = self.s.m.cast(c, Cast::ZExt, any, i32t);
                        let (lo_has, hi_has) = self.exchange_halves(c, has);
                        let (lo, hi) = self.exchange_halves(c, mine);
                        let z = self.s.m.i32(0);
                        let in_lo = self.s.m.cmp(c, pred::NE, lo_has, z);
                        let in_hi = self.s.m.cmp(c, pred::NE, hi_has, z);
                        // neither half has a lane in EXEC: the console reads lane 0
                        let hi = self.s.m.select(c, in_hi, hi, lo);
                        self.s.m.select(c, in_lo, lo, hi)
                    }
                } else {
                    mine
                };
                let r = self.helper_reads_own(a, r);
                int(self, r)
            }
            _ => {
                let r = self.integer(inst, name)?;
                int(self, r)
            }
        }
    }

    /// A 64-bit source (a register pair; inline constants sign-extend).
    fn src64(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            return Err("64-bit operand modifiers");
        }
        let c = self.cur;
        let i64t = self.s.m.int(64);
        self.s.flags |= flags::INT64;
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let pair = |l: &mut Self, r: Reg, r1: Reg| -> Result<V, Why> {
            let lo = l.i32_of(inst.read(r).ok_or("an unread operand")?)?;
            let hi = l.i32_of(inst.read(r1).ok_or("an unread operand")?)?;
            Ok(l.join64(lo, hi))
        };
        match op {
            Operand::Vector { reg, .. } => pair(self, Reg::V(reg), Reg::V(reg + 1)),
            Operand::Scalar { code, .. } if code != NULL => {
                pair(self, Reg::S(code), Reg::S(code + 1))
            }
            Operand::Const(k @ 128..=208) => {
                let x = crate::resource::inline(k).ok_or("a special operand")?;
                Ok(self.s.m.int_const(i64t, i64::from(x as i32)))
            }
            _ => {
                // Literals and the null register: zero-extended.
                let x = self.operand(inst, &op)?;
                Ok(self.s.m.cast(c, Cast::ZExt, x, i64t))
            }
        }
    }

    /// Reads an IEEE-754 binary64 operand as `(lo, hi)` 32-bit words, applying
    /// `abs` and `neg` input modifiers on operand `k`.
    fn f64_pair(&mut self, inst: &Inst, k: usize) -> Result<(V, V), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.sdwa.is_some() || v.dpp.is_some() {
            return Err("64-bit operand modifiers");
        }
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let pair = |l: &mut Self, r: Reg, r1: Reg| -> Result<(V, V), Why> {
            let lo = l.i32_of(inst.read(r).ok_or("an unread operand")?)?;
            let hi = l.i32_of(inst.read(r1).ok_or("an unread operand")?)?;
            Ok((lo, hi))
        };
        let (lo, mut hi) = match op {
            Operand::Vector { reg, .. } => pair(self, Reg::V(reg), Reg::V(reg + 1))?,
            Operand::Scalar { code, .. } if code != NULL => {
                pair(self, Reg::S(code), Reg::S(code + 1))?
            }
            Operand::Const(128) => (self.s.m.i32(0), self.s.m.i32(0)),
            Operand::Const(c @ 240..=248) => {
                const INLINE_F64: [f64; 9] = [
                    0.5,
                    -0.5,
                    1.0,
                    -1.0,
                    2.0,
                    -2.0,
                    4.0,
                    -4.0,
                    1.0 / std::f64::consts::TAU,
                ];
                let bits = INLINE_F64[(c - 240) as usize].to_bits();
                (self.s.m.i32(bits as u32), self.s.m.i32((bits >> 32) as u32))
            }
            // GFX10 places a 32-bit literal in the high 32 bits of a 64-bit float operand.
            Operand::Literal(x) => (self.s.m.i32(0), self.s.m.i32(x)),
            _ => return Err("a 64-bit float operand"),
        };
        let c = self.cur;
        if v.abs >> k & 1 != 0 {
            let mask = self.s.m.i32(0x7FFF_FFFF);
            hi = self.s.m.bin(c, Bin::And, hi, mask);
        }
        if v.neg >> k & 1 != 0 {
            let sign = self.s.m.i32(0x8000_0000);
            hi = self.s.m.bin(c, Bin::Xor, hi, sign);
        }
        Ok((lo, hi))
    }

    /// Converts IEEE-754 binary64 `(lo, hi)` to binary32 bits with round-to-nearest-even,
    /// without requiring host `DOUBLES` (`f64`) support.
    fn f64_to_f32_bits(&mut self, lo: V, hi: V) -> V {
        let c = self.cur;
        let k0 = self.s.m.i32(0);
        let k1 = self.s.m.i32(1);
        let sign_mask = self.s.m.i32(0x8000_0000);
        let sign = self.s.m.bin(c, Bin::And, hi, sign_mask);

        let k20 = self.s.m.i32(20);
        let k7ff = self.s.m.i32(0x7FF);
        let exp64 = self.s.m.bin(c, Bin::LShr, hi, k20);
        let exp64 = self.s.m.bin(c, Bin::And, exp64, k7ff);

        let frac_mask = self.s.m.i32(0x000F_FFFF);
        let frac_hi = self.s.m.bin(c, Bin::And, hi, frac_mask);
        let frac_any = self.s.m.bin(c, Bin::Or, frac_hi, lo);
        let frac_nz = self.s.m.cmp(c, pred::NE, frac_any, k0);

        let k3 = self.s.m.i32(3);
        let k29 = self.s.m.i32(29);
        let m23_hi = self.s.m.bin(c, Bin::Shl, frac_hi, k3);
        let m23_lo = self.s.m.bin(c, Bin::LShr, lo, k29);
        let m23 = self.s.m.bin(c, Bin::Or, m23_hi, m23_lo);

        let rem_mask = self.s.m.i32(0x1FFF_FFFF);
        let rem = self.s.m.bin(c, Bin::And, lo, rem_mask);
        let half_rem = self.s.m.i32(0x1000_0000);
        let gt_half = self.s.m.cmp(c, pred::IUGT, rem, half_rem);
        let eq_half = self.s.m.cmp(c, pred::EQ, rem, half_rem);
        let m23_odd_bit = self.s.m.bin(c, Bin::And, m23, k1);
        let m23_odd = self.s.m.cmp(c, pred::NE, m23_odd_bit, k0);
        let tie_up = self.s.m.bin(c, Bin::And, eq_half, m23_odd);
        let norm_round = self.s.m.bin(c, Bin::Or, gt_half, tie_up);
        let norm_inc = self.s.m.select(c, norm_round, k1, k0);

        // Normal range: exp64 in [897, 1150] -> exp32 in [1, 254].
        let k896 = self.s.m.i32(896);
        let k23 = self.s.m.i32(23);
        let exp32 = self.s.m.bin(c, Bin::Sub, exp64, k896);
        let exp32_sh = self.s.m.bin(c, Bin::Shl, exp32, k23);
        let norm_body = self.s.m.bin(c, Bin::Add, exp32_sh, m23);
        let norm_body = self.s.m.bin(c, Bin::Add, norm_body, norm_inc);
        let norm_res = self.s.m.bin(c, Bin::Or, sign, norm_body);

        // Subnormal range: exp64 in [874, 896] -> shift in [1, 23].
        let k897 = self.s.m.i32(897);
        let k32 = self.s.m.i32(32);
        let k31 = self.s.m.i32(31);
        let imp = self.s.m.i32(0x0080_0000);
        let sig24 = self.s.m.bin(c, Bin::Or, imp, m23);
        let raw_shift = self.s.m.bin(c, Bin::Sub, k897, exp64);
        // Clamp shift to [1, 23] so shifts never produce poison outside the subnormal branch.
        let lt1 = self.s.m.cmp(c, pred::IULT, raw_shift, k1);
        let shift = self.s.m.select(c, lt1, k1, raw_shift);
        let gt23 = self.s.m.cmp(c, pred::IUGT, shift, k23);
        let shift = self.s.m.select(c, gt23, k23, shift);
        let sub_m = self.s.m.bin(c, Bin::LShr, sig24, shift);
        let inv_shift = self.s.m.bin(c, Bin::Sub, k32, shift);
        let lost = self.s.m.bin(c, Bin::Shl, sig24, inv_shift);
        let round_bit = self.s.m.bin(c, Bin::LShr, lost, k31);
        let round_on = self.s.m.cmp(c, pred::NE, round_bit, k0);
        let low31 = self.s.m.i32(0x7FFF_FFFF);
        let lost_lo = self.s.m.bin(c, Bin::And, lost, low31);
        let sticky = self.s.m.bin(c, Bin::Or, lost_lo, rem);
        let sticky_on = self.s.m.cmp(c, pred::NE, sticky, k0);
        let sub_odd_bit = self.s.m.bin(c, Bin::And, sub_m, k1);
        let sub_odd = self.s.m.cmp(c, pred::NE, sub_odd_bit, k0);
        let sub_tie = self.s.m.bin(c, Bin::Or, sticky_on, sub_odd);
        let sub_round = self.s.m.bin(c, Bin::And, round_on, sub_tie);
        let sub_inc = self.s.m.select(c, sub_round, k1, k0);
        let sub_body = self.s.m.bin(c, Bin::Add, sub_m, sub_inc);
        let sub_res = self.s.m.bin(c, Bin::Or, sign, sub_body);

        // Underflow range: exp64 < 874. Only exp64 == 873 with non-zero fraction rounds up to min subnormal (1).
        let k873 = self.s.m.i32(873);
        let eq873 = self.s.m.cmp(c, pred::EQ, exp64, k873);
        let round_min = self.s.m.bin(c, Bin::And, eq873, frac_nz);
        let min_bit = self.s.m.select(c, round_min, k1, k0);
        let under_res = self.s.m.bin(c, Bin::Or, sign, min_bit);

        // Overflow / Inf / NaN: exp64 >= 1151.
        let is_exp_all = self.s.m.cmp(c, pred::EQ, exp64, k7ff);
        let is_nan = self.s.m.bin(c, Bin::And, is_exp_all, frac_nz);
        let inf_bits = self.s.m.i32(0x7F80_0000);
        let qnan_bits = self.s.m.i32(0x7FC0_0000);
        let nan_body = self.s.m.bin(c, Bin::Or, qnan_bits, m23);
        let over_body = self.s.m.select(c, is_nan, nan_body, inf_bits);
        let over_res = self.s.m.bin(c, Bin::Or, sign, over_body);

        // Select final result by exponent range.
        let k874 = self.s.m.i32(874);
        let k1151 = self.s.m.i32(1151);
        let is_under = self.s.m.cmp(c, pred::IULT, exp64, k874);
        let is_sub = self.s.m.cmp(c, pred::IULT, exp64, k897);
        let is_over = self.s.m.cmp(c, pred::IUGE, exp64, k1151);
        let r = self.s.m.select(c, is_over, over_res, norm_res);
        let r = self.s.m.select(c, is_sub, sub_res, r);
        self.s.m.select(c, is_under, under_res, r)
    }

    fn join64(&mut self, lo: V, hi: V) -> V {
        let c = self.cur;
        let ty = self.s.m.int(64);
        let lo = self.s.m.cast(c, Cast::ZExt, lo, ty);
        let hi = self.s.m.cast(c, Cast::ZExt, hi, ty);
        let shift = self.s.m.int_const(ty, 32);
        let hi = self.s.m.bin(c, Bin::Shl, hi, shift);
        self.s.m.bin(c, Bin::Or, lo, hi)
    }

    /// The low and high dwords of an i64.
    fn split64(&mut self, x: V) -> (V, V) {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let k32 = self.s.m.int_const(i64t, 32);
        let lo = self.s.m.cast(c, Cast::Trunc, x, self.s.t.i32);
        let hi = self.s.m.bin(c, Bin::LShr, x, k32);
        let hi = self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32);
        (lo, hi)
    }

    /// Source `k` of a 16-bit operation in the low 16 bits (the rest 0):
    /// op_sel (or an SDWA word select) picks the high half; inline float
    /// constants are f16 values when `float` is true.
    fn half_src(&mut self, inst: &Inst, k: usize, float: bool) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let mut high = v.opsel >> k & 1 != 0;
        if let Some(sd) = v.sdwa {
            match sd.src_sel.get(k).copied().unwrap_or(6) {
                4 => {}
                5 => high = true,
                6 => {}
                _ => return Err("a byte select on a 16-bit operation"),
            }
        }
        let x = match self.src0 {
            Some(x) if k == 0 => x,
            _ if float => self.f16_operand(inst, &op)?,
            _ => self.operand(inst, &op)?,
        };
        let c = self.cur;
        let x = if high {
            let k16 = self.s.m.i32(16);
            self.s.m.bin(c, Bin::LShr, x, k16)
        } else {
            x
        };
        let m = self.s.m.i32(0xFFFF);
        Ok(self.s.m.bin(c, Bin::And, x, m))
    }

    /// Extract `(dst, src, imm)` from an unmodified SOP or VALU instruction.
    fn plain_fields(inst: &Inst) -> Option<(Option<&Operand>, &[Operand], Option<u16>)> {
        match &inst.fields {
            Fields::Sop { dst, src, imm } => Some((dst.as_ref(), src, *imm)),
            Fields::Valu(vf)
                if vf.sdwa.is_none()
                    && vf.dpp.is_none()
                    && vf.abs == 0
                    && vf.neg == 0
                    && vf.opsel == 0
                    && vf.omod == 0
                    && !vf.clamp =>
            {
                Some((vf.dst.as_ref(), &vf.src, None))
            }
            _ => None,
        }
    }

    /// The IR instruction defining `v`, if `v` is not a phi or input.
    fn def_inst(&self, v: Value) -> Option<&Inst> {
        let &b = self.def_block.get(&v)?;
        self.x.p.blocks[b]
            .insts
            .iter()
            .find(|i| i.writes.iter().any(|&(_, w)| w == v))
    }

    /// Sound unsigned `(min, max, step)` range on IR value `v` (`min <= v <= max` and
    /// `(v - min) % step == 0`, with `step >= 1`), used to trim M0-relative VGPR ranges.
    fn u32_range(&self, v: Value, depth: u8) -> Option<(u32, u32, u32)> {
        if let Some(Val::I32(dv)) = self.vals.get(&v)
            && let Some(k) = self.s.m.int_value(*dv)
        {
            let k = k as u32;
            return Some((k, k, 1));
        }
        if depth == 0 {
            return None;
        }
        let &b = self.def_block.get(&v)?;
        let blk = &self.x.p.blocks[b];
        if let Some(phi) = blk.phis.iter().find(|p| p.value == v) {
            let (mut entries, mut backedges) = (Vec::new(), Vec::new());
            for (&pred, &arg) in blk.preds.iter().zip(&phi.args) {
                if crate::ir::dominates(&self.idom, b, pred) {
                    backedges.push((pred, arg));
                } else {
                    entries.push(arg);
                }
            }
            if backedges.is_empty() {
                let (mut lo, mut hi) = (u32::MAX, 0u32);
                for arg in entries {
                    let (a, b, _) = self.u32_range(arg, depth - 1)?;
                    lo = lo.min(a);
                    hi = hi.max(b);
                }
                return (lo <= hi).then_some((lo, hi, 1));
            }
            return self.loop_phi_range(b, v, &entries, &backedges, depth - 1);
        }
        let inst = blk.insts.iter().find(|i| i.writes.iter().any(|&(_, w)| w == v))?;
        let (dst, src, imm) = Self::plain_fields(inst)?;
        let op_range = |i: usize| -> Option<(u32, u32, u32)> {
            match src.get(i)? {
                Operand::Const(c) => crate::resource::inline(*c).map(|k| (k, k, 1)),
                Operand::Literal(k) => Some((*k, *k, 1)),
                Operand::Scalar { code, .. } => self.u32_range(inst.read(Reg::S(*code))?, depth - 1),
                Operand::Vector { reg, .. } => self.u32_range(inst.read(Reg::V(*reg))?, depth - 1),
                _ => None,
            }
        };
        let op_const = |i: usize| -> Option<u32> {
            let (lo, hi, _) = op_range(i)?;
            (lo == hi).then_some(lo)
        };
        let dst_range = || -> Option<(u32, u32, u32)> {
            let Operand::Scalar { code, .. } = dst? else {
                return None;
            };
            self.u32_range(inst.read(Reg::S(*code))?, depth - 1)
        };
        match inst.name() {
            "s_mov_b32" | "v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32" => op_range(0),
            "s_movk_i32" => {
                let k = i32::from(imm? as i16) as u32;
                Some((k, k, 1))
            }
            "s_and_b32" | "v_and_b32" => match (op_range(0), op_range(1)) {
                (Some((lo0, hi0, _)), Some((lo1, hi1, _))) if lo0 == hi0 && lo1 == hi1 => {
                    let k = lo0 & lo1;
                    Some((k, k, 1))
                }
                (Some((_, hi0, _)), Some((_, hi1, _))) => Some((0, hi0.min(hi1), 1)),
                (Some((_, hi, _)), None) | (None, Some((_, hi, _))) => Some((0, hi, 1)),
                (None, None) => None,
            },
            "s_min_u32" | "v_min_u32" => match (op_range(0), op_range(1)) {
                (Some((lo0, hi0, _)), Some((lo1, hi1, _))) => Some((lo0.min(lo1), hi0.min(hi1), 1)),
                (Some((_, hi, _)), None) | (None, Some((_, hi, _))) => Some((0, hi, 1)),
                (None, None) => None,
            },
            "s_max_u32" | "v_max_u32" => {
                let ((lo0, hi0, _), (lo1, hi1, _)) = (op_range(0)?, op_range(1)?);
                Some((lo0.max(lo1), hi0.max(hi1), 1))
            }
            "v_med3_u32" => {
                let r = [op_range(0), op_range(1), op_range(2)];
                let mut his = r.map(|x| x.map_or(u32::MAX, |t| t.1));
                his.sort_unstable();
                if his[1] == u32::MAX {
                    return None;
                }
                let mut los = r.map(|x| x.map_or(0, |t| t.0));
                los.sort_unstable();
                Some((los[1].min(his[1]), his[1], 1))
            }
            "s_lshr_b32" | "v_lshrrev_b32" => {
                let (val_i, sh_i) = if inst.name() == "s_lshr_b32" { (0, 1) } else { (1, 0) };
                let sh = op_const(sh_i)? & 31;
                let (lo, hi, _) = op_range(val_i).unwrap_or((0, u32::MAX, 1));
                Some((lo >> sh, hi >> sh, 1))
            }
            "s_lshl_b32" | "v_lshlrev_b32" => {
                let (val_i, sh_i) = if inst.name() == "s_lshl_b32" { (0, 1) } else { (1, 0) };
                let sh = op_const(sh_i)? & 31;
                let (lo, hi, step) = op_range(val_i)?;
                if sh == 0 {
                    return Some((lo, hi, step));
                }
                (hi <= (u32::MAX >> sh)).then(|| {
                    let s = if lo == hi { 1 } else { step.checked_mul(1u32 << sh).unwrap_or(1) };
                    (lo << sh, hi << sh, s)
                })
            }
            "v_bfe_u32" => {
                let w = op_const(2)? & 31;
                Some((0, if w == 0 { 0 } else { (1u32 << w) - 1 }, 1))
            }
            "s_bfe_u32" => {
                let w = (op_const(1)? >> 16) & 0x7F;
                if w == 0 {
                    Some((0, 0, 1))
                } else if w < 32 {
                    Some((0, (1u32 << w) - 1, 1))
                } else {
                    None
                }
            }
            "s_add_u32" | "s_add_i32" | "v_add_nc_u32" => {
                let ((lo0, hi0, s0), (lo1, hi1, s1)) = (op_range(0)?, op_range(1)?);
                let hi = hi0.checked_add(hi1)?;
                let lo = lo0 + lo1;
                let step = if lo == hi { 1 } else if lo1 == hi1 { s0 } else if lo0 == hi0 { s1 } else { 1 };
                Some((lo, hi, step))
            }
            "s_addk_i32" => {
                let (lo0, hi0, s0) = dst_range()?;
                let k = i32::from(imm? as i16);
                if k >= 0 {
                    let d = k as u32;
                    let hi = hi0.checked_add(d)?;
                    Some((lo0 + d, hi, s0))
                } else {
                    let d = k.unsigned_abs();
                    (lo0 >= d).then_some((lo0 - d, hi0 - d, s0))
                }
            }
            "s_sub_u32" | "s_sub_i32" | "v_sub_nc_u32" => {
                let ((lo0, hi0, s0), (lo1, hi1, _)) = (op_range(0)?, op_range(1)?);
                (lo0 >= hi1).then(|| {
                    let (lo, hi) = (lo0 - hi1, hi0 - lo1);
                    (lo, hi, if lo == hi || lo1 != hi1 { 1 } else { s0 })
                })
            }
            "s_mul_i32" | "v_mul_lo_u32" | "v_mul_u32_u24" => {
                let ((lo0, hi0, s0), (lo1, hi1, s1)) = (op_range(0)?, op_range(1)?);
                if inst.name() == "v_mul_u32_u24" && (hi0 >= (1 << 24) || hi1 >= (1 << 24)) {
                    return None;
                }
                let hi = hi0.checked_mul(hi1)?;
                let lo = lo0 * lo1;
                let step = if lo == hi {
                    1
                } else if lo1 == hi1 && lo1 > 0 {
                    s0.checked_mul(lo1).unwrap_or(1)
                } else if lo0 == hi0 && lo0 > 0 {
                    s1.checked_mul(lo0).unwrap_or(1)
                } else {
                    1
                };
                Some((lo, hi, step))
            }
            "s_mulk_i32" => {
                let (lo0, hi0, s0) = dst_range()?;
                let c = u32::try_from(i32::from(imm? as i16)).ok()?;
                let hi = hi0.checked_mul(c)?;
                let lo = lo0 * c;
                Some((lo, hi, if lo == hi { 1 } else { s0.checked_mul(c).unwrap_or(1) }))
            }
            "s_cselect_b32" | "v_cndmask_b32" => {
                let ((lo0, hi0, _), (lo1, hi1, _)) = (op_range(0)?, op_range(1)?);
                Some((lo0.min(lo1), hi0.max(hi1), 1))
            }
            _ => None,
        }
    }

    /// Bounds a loop-header induction `Phi(entries..., latch: phi + step)` from the latch's
    /// scalar compare branch condition.
    fn loop_phi_range(
        &self,
        header: usize,
        phi_val: Value,
        entries: &[Value],
        backedges: &[(usize, Value)],
        depth: u8,
    ) -> Option<(u32, u32, u32)> {
        if entries.is_empty() || backedges.len() != 1 {
            return None;
        }
        let (mut init_lo, mut init_hi) = (u32::MAX, 0u32);
        for &arg in entries {
            let (lo, hi, _) = self.u32_range(arg, depth)?;
            init_lo = init_lo.min(lo);
            init_hi = init_hi.max(hi);
        }
        let unwrap_mov = |mut v: Value| -> Value {
            for _ in 0..4 {
                let Some(inst) = self.def_inst(v) else { break };
                if !matches!(inst.name(), "s_mov_b32" | "v_mov_b32") {
                    break;
                }
                let Some((_, src, _)) = Self::plain_fields(inst) else { break };
                let next = match src.first() {
                    Some(Operand::Scalar { code, .. }) => inst.read(Reg::S(*code)),
                    Some(Operand::Vector { reg, .. }) => inst.read(Reg::V(*reg)),
                    _ => None,
                };
                match next {
                    Some(n) => v = n,
                    None => break,
                }
            }
            v
        };
        let op_const_val = |inst: &Inst, op: &Operand| -> Option<u32> {
            match op {
                Operand::Const(c) => crate::resource::inline(*c),
                Operand::Literal(k) => Some(*k),
                Operand::Scalar { code, .. } => {
                    let (lo, hi, _) = self.u32_range(inst.read(Reg::S(*code))?, depth)?;
                    (lo == hi).then_some(lo)
                }
                Operand::Vector { reg, .. } => {
                    let (lo, hi, _) = self.u32_range(inst.read(Reg::V(*reg))?, depth)?;
                    (lo == hi).then_some(lo)
                }
                _ => None,
            }
        };
        let op_read_val = |inst: &Inst, op: &Operand| -> Option<Value> {
            match op {
                Operand::Scalar { code, .. } => inst.read(Reg::S(*code)).map(unwrap_mov),
                Operand::Vector { reg, .. } => inst.read(Reg::V(*reg)).map(unwrap_mov),
                _ => None,
            }
        };
        let (latch, raw_step_val) = backedges[0];
        let step_val = unwrap_mov(raw_step_val);
        let step_inst = self.def_inst(step_val)?;
        let (step_dst, step_src, step_imm) = Self::plain_fields(step_inst)?;
        let step: i32 = match step_inst.name() {
            "s_addk_i32" if op_read_val(step_inst, step_dst?) == Some(phi_val) => {
                i32::from(step_imm? as i16)
            }
            "s_add_u32" | "s_add_i32" | "v_add_nc_u32" => {
                let (s0, s1) = (step_src.first()?, step_src.get(1)?);
                if op_read_val(step_inst, s0) == Some(phi_val) {
                    op_const_val(step_inst, s1)? as i32
                } else if op_read_val(step_inst, s1) == Some(phi_val) {
                    op_const_val(step_inst, s0)? as i32
                } else {
                    return None;
                }
            }
            "s_sub_u32" | "s_sub_i32" | "v_sub_nc_u32" => {
                let (s0, s1) = (step_src.first()?, step_src.get(1)?);
                if op_read_val(step_inst, s0) != Some(phi_val) {
                    return None;
                }
                (op_const_val(step_inst, s1)? as i32).checked_neg()?
            }
            _ => return None,
        };
        if step == 0 || step == i32::MIN {
            return None;
        }
        // Find the conditional branch that guards taking the backedge `latch -> header`.
        let (branch_blk, cont_target) = match self.x.p.blocks[latch].exit {
            Exit::Branch { .. } => (latch, header),
            Exit::Jump(t) if t == header && self.x.p.blocks[latch].preds.len() == 1 => {
                (self.x.p.blocks[latch].preds[0], latch)
            }
            _ => return None,
        };
        let Exit::Branch { taken, not_taken } = self.x.p.blocks[branch_blk].exit else {
            return None;
        };
        if (taken == cont_target) == (not_taken == cont_target) {
            return None;
        }
        let br = self.x.p.blocks[branch_blk].insts.last()?;
        let cont_when_true = match br.name() {
            "s_cbranch_scc1" => taken == cont_target,
            "s_cbranch_scc0" => not_taken == cont_target,
            _ => return None,
        };
        let cmp = self.def_inst(br.read(Reg::Scc)?)?;
        let (op_str, is_cmpk) = if let Some(rest) = cmp.name().strip_prefix("s_cmp_") {
            (rest, false)
        } else if let Some(rest) = cmp.name().strip_prefix("s_cmpk_") {
            (rest, true)
        } else {
            return None;
        };
        let signed = if op_str.ends_with("_u32") {
            false
        } else if op_str.ends_with("_i32") {
            true
        } else {
            return None;
        };
        let Fields::Sop { src: csrc, imm: cimm, .. } = &cmp.fields else {
            return None;
        };
        let (tested_is_step, limit, flipped) = if is_cmpk {
            let v = op_read_val(cmp, csrc.first()?)?;
            let k = (*cimm)?;
            let lim = if signed { i32::from(k as i16) as u32 } else { u32::from(k) };
            match v {
                x if x == step_val => (true, lim, false),
                x if x == phi_val => (false, lim, false),
                _ => return None,
            }
        } else {
            let (a, b) = (csrc.first()?, csrc.get(1)?);
            match (op_read_val(cmp, a), op_read_val(cmp, b)) {
                (Some(v), _) if v == step_val => (true, op_const_val(cmp, b)?, false),
                (Some(v), _) if v == phi_val => (false, op_const_val(cmp, b)?, false),
                (_, Some(v)) if v == step_val => (true, op_const_val(cmp, a)?, true),
                (_, Some(v)) if v == phi_val => (false, op_const_val(cmp, a)?, true),
                _ => return None,
            }
        };
        // Normalize predicate into `tested_val <op> limit` for continuing the loop.
        // Encoding: 0=Eq, 1=Ne, 2=Lt, 3=Ge, 4=Le, 5=Gt (negate = ^1; flip = Lt<->Gt, Le<->Ge).
        let mut op: u8 = match op_str.get(..2)? {
            "eq" => 0,
            "lg" => 1,
            "lt" => 2,
            "ge" => 3,
            "le" => 4,
            "gt" => 5,
            _ => return None,
        };
        if flipped && op >= 2 {
            op = [0, 1, 5, 4, 3, 2][usize::from(op)];
        }
        if !cont_when_true {
            op ^= 1;
        }
        let max_allowed = if signed { i32::MAX as u32 } else { u32::MAX };
        if init_hi > max_allowed || limit > max_allowed {
            return None;
        }
        if step > 0 {
            let d = step as u32;
            match op {
                1 => {
                    // Ne: continue while tested != limit
                    if init_lo != init_hi {
                        return None;
                    }
                    let k0 = init_lo;
                    let last = if tested_is_step {
                        if limit < k0.checked_add(d)? {
                            return None;
                        }
                        limit - d
                    } else {
                        if limit < k0 {
                            return None;
                        }
                        limit
                    };
                    ((last - k0) % d == 0).then_some((k0, last, if k0 == last { 1 } else { d }))
                }
                2 | 4 => {
                    // Lt (2) / Le (4): continue while tested < limit (or <= limit)
                    let upper = match op {
                        2 if limit == 0 => return Some((init_lo, init_hi, 1)),
                        2 => limit - 1,
                        _ => limit,
                    };
                    if !upper.checked_add(d).is_some_and(|s| s <= max_allowed)
                        || !init_hi.checked_add(d).is_some_and(|s| s <= max_allowed)
                    {
                        return None;
                    }
                    let extra = if tested_is_step { 0 } else { d };
                    if init_lo == init_hi {
                        let k0 = init_lo;
                        if k0 + (d - extra) > upper {
                            Some((k0, k0, 1))
                        } else {
                            let last = k0 + ((upper - k0) / d) * d + extra;
                            Some((k0, last, d))
                        }
                    } else {
                        Some((init_lo, init_hi.max(upper + extra), 1))
                    }
                }
                _ => None,
            }
        } else {
            let d = step.unsigned_abs();
            match op {
                1 => {
                    // Ne: continue while tested != limit (counting down)
                    if init_lo != init_hi {
                        return None;
                    }
                    let k0 = init_lo;
                    let first = if tested_is_step { limit.checked_add(d)? } else { limit };
                    (k0 >= first && (k0 - first) % d == 0)
                        .then_some((first, k0, if first == k0 { 1 } else { d }))
                }
                3 | 5 => {
                    // Ge (3) / Gt (5): continue while tested >= limit (or > limit)
                    let lower = if op == 5 { limit.checked_add(1)? } else { limit };
                    if lower > max_allowed {
                        return Some((init_lo, init_hi, 1));
                    }
                    if !signed && (lower < d || init_lo < d) {
                        return None;
                    }
                    if tested_is_step {
                        if init_lo == init_hi {
                            let k0 = init_lo;
                            if k0 < lower.saturating_add(d) {
                                Some((k0, k0, 1))
                            } else {
                                Some((k0 - ((k0 - lower) / d) * d, k0, d))
                            }
                        } else {
                            Some((init_lo.min(lower), init_hi, 1))
                        }
                    } else if init_lo == init_hi {
                        let k0 = init_lo;
                        if k0 < lower {
                            Some((k0, k0, 1))
                        } else {
                            let lo = (k0 - ((k0 - lower) / d) * d).checked_sub(d)?;
                            Some((lo, k0, d))
                        }
                    } else {
                        Some((init_lo.min(lower.checked_sub(d)?), init_hi, 1))
                    }
                }
                _ => None,
            }
        }
    }

    /// `h` (f16 bits in the low 16 bits) with `abs`/`neg` modifiers, as a float to
    /// compute with ([`Self::half_value`]). With `native`, applies abs/neg on `half`
    /// so `half -> i16 -> i32 -> i16 -> half` chains stay intact for optimization.
    fn half_mod(&mut self, mut h: V, native: bool, abs: bool, neg: bool) -> V {
        let c = self.cur;
        if native {
            let mut x = self.half_value(h, true);
            if abs {
                x = self.unary(6, x);
            }
            if neg {
                let z = self.s.m.f16(0x8000);
                x = self.s.m.bin(c, Bin::Sub, z, x);
            }
            return x;
        }
        if abs {
            let m = self.s.m.i32(0x7FFF);
            h = self.s.m.bin(c, Bin::And, h, m);
        }
        if neg {
            let m = self.s.m.i32(0x8000);
            h = self.s.m.bin(c, Bin::Xor, h, m);
        }
        self.half_value(h, false)
    }

    /// An f16 source with its abs/neg modifiers, as a float to compute
    /// with ([`Self::half_value`]).
    fn half_fsrc(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let h = self.half_src(inst, k, true)?;
        let native = self.native16(inst);
        Ok(self.half_mod(h, native, v.abs >> k & 1 != 0, v.neg >> k & 1 != 0))
    }

    /// Writes a 16-bit result (low bits of `x`) into the destination's low
    /// half, or its high half with op_sel bit 3 (or an SDWA WORD_1 select);
    /// the other half is kept (GFX10).
    fn write_half(&mut self, inst: &Inst, x: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a 16-bit result outside a VGPR");
        };
        let mut high = v.opsel >> 3 & 1 != 0;
        // SDWA: the word written, the other one kept (preserve) or zero
        // (pad; a sign extension above the high word adds nothing).
        let mut keep = true;
        if let Some(sd) = v.sdwa {
            match (sd.dst_sel, sd.dst_unused) {
                (4, 2) => {}
                (5, 2) => high = true,
                (4 | 6, _) => keep = false,
                (5, _) => (high, keep) = (true, false),
                _ => return Err("an SDWA destination of a 16-bit operation"),
            }
        }
        let c = self.cur;
        let old = match inst.read(Reg::V(reg)).map(|o| self.i32_of(o)) {
            Some(Ok(o)) if keep => o,
            _ => self.s.m.i32(0),
        };
        let (k16, low) = (self.s.m.i32(16), self.s.m.i32(0xFFFF));
        let x = self.s.m.bin(c, Bin::And, x, low);
        let r = if high {
            let o = self.s.m.bin(c, Bin::And, old, low);
            let x = self.s.m.bin(c, Bin::Shl, x, k16);
            self.s.m.bin(c, Bin::Or, o, x)
        } else {
            let keep = self.s.m.i32(0xFFFF_0000);
            let o = self.s.m.bin(c, Bin::And, old, keep);
            self.s.m.bin(c, Bin::Or, o, x)
        };
        self.write_placed(inst, Reg::V(reg), r, guard);
        Ok(())
    }

    /// 16-bit operations: floats in the host's 16-bit floats ([`Self::native16`]) or in
    /// f32, where f16 sums, differences and products are exact and round once to f16 (f32
    /// has the 2 x 11 + 2 bits that make double rounding harmless), integers in i32;
    /// `None` if `name` is none.
    fn valu16(&mut self, inst: &Inst, name: &str, guard: Option<V>) -> Option<Result<(), Why>> {
        const FLOAT2: &[&str] = &[
            "v_add_f16",
            "v_sub_f16",
            "v_subrev_f16",
            "v_mul_f16",
            "v_max_f16",
            "v_min_f16",
        ];
        const FLOAT3: &[&str] = &[
            "v_fma_f16",
            "v_mad_f16",
            "v_fmac_f16",
            "v_mac_f16",
            "v_max3_f16",
            "v_min3_f16",
            "v_med3_f16",
        ];
        const FLOAT1: &[&str] = &[
            "v_rcp_f16",
            "v_sqrt_f16",
            "v_rsq_f16",
            "v_log_f16",
            "v_exp_f16",
            "v_fract_f16",
            "v_trunc_f16",
            "v_floor_f16",
            "v_ceil_f16",
            "v_rndne_f16",
            "v_sin_f16",
            "v_cos_f16",
            "v_cvt_f16_u16",
            "v_cvt_f16_i16",
        ];
        const INT: &[&str] = &[
            "v_add_nc_u16",
            "v_sub_nc_u16",
            "v_subrev_nc_u16",
            "v_mul_lo_u16",
            "v_lshlrev_b16",
            "v_lshrrev_b16",
            "v_ashrrev_i16",
            "v_max_u16",
            "v_max_i16",
            "v_min_u16",
            "v_min_i16",
            "v_cvt_u16_f16",
            "v_cvt_i16_f16",
            "v_cvt_norm_i16_f16",
            "v_cvt_norm_u16_f16",
        ];
        let all = [FLOAT1, FLOAT2, FLOAT3, INT];
        if !all.iter().any(|l| l.contains(&name))
            && !matches!(name, "v_cvt_f16_f32" | "v_cvt_f32_f16")
        {
            return None;
        }
        Some(self.valu16_op(inst, name, guard, FLOAT1, FLOAT2, FLOAT3))
    }

    #[allow(clippy::too_many_arguments)]
    fn valu16_op(
        &mut self,
        inst: &Inst,
        name: &str,
        guard: Option<V>,
        float1: &[&str],
        float2: &[&str],
        float3: &[&str],
    ) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let c = self.cur;
        let i32t = self.s.t.i32;
        let f32t = self.s.t.f32;
        if name == "v_cvt_f32_f16" {
            if super::by_hash::current_lowering().octa_tint_green == Some(inst.machine.offset) {
                // On Windows AMD the green output can retain f32 precision
                // across the last packed half FMA. Flip the sign in the
                // half bits and restore it after expansion to keep the round.
                let h = self.half_src(inst, 0, true)?;
                let sign = self.s.m.i32(0x8000);
                let h = self.s.m.bin(c, Bin::Xor, h, sign);
                let f = self.half_value(h, false);
                let neg_zero = self.s.m.f32(0x8000_0000);
                let f = self.s.m.bin(c, Bin::Sub, neg_zero, f);
                return self.write_f(inst, f, guard);
            }
            let f = self.half_fsrc(inst, 0)?;
            return self.write_f(inst, f, guard);
        }
        let float_result = |l: &mut Self, mut f: V| -> Result<(), Why> {
            match v.omod {
                0 => {}
                k => {
                    let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(k)];
                    let k = l.s.m.f32(factor.to_bits());
                    f = l.s.m.bin(l.cur, Bin::Mul, f, k);
                }
            }
            if v.clamp {
                f = l.unary(7, f);
            }
            // The native half operations truncate on wave32 Wine. In a chain
            // of square roots the error reaches two half ULPs on pass two.
            if matches!(name, "v_sqrt_f16" | "v_rcp_f16" | "v_exp_f16") && l.round_half_rows() {
                let half = l.s.m.half();
                f = l.s.m.cast(l.cur, Cast::FpTrunc, f, half);
            }
            let h = l.narrow_at(f, inst.machine.offset);
            l.write_half(inst, h, guard)
        };
        if name == "v_cvt_f16_f32" {
            let mut f = self.fsrc(inst, 0)?;
            if self.mode16 == Some(0) && super::by_hash::current_lowering().shadow_mask_rne
                && super::feedback::mask_sample(&self.x.native.code, inst.machine.offset)
            {
                // The nine samples of CS_DenoiseShadowMaskLDS and its packed
                // variant are bytes or nibbles scaled by 1/255 or 1/15.
                // No nonzero sample is subnormal or halfway between halves.
                // Add half a half-precision ULP before truncating. Zero
                // remains below the smallest half. Truncating the samples
                // directly darkens the mask over repeated filter passes.
                let bits = self.as_int(f);
                let bias = self.s.m.i32(0x1000);
                let rounded = self.s.m.bin(self.cur, Bin::Add, bits, bias);
                // NVIDIA can retain the biased f32 through a half round trip.
                // Clear the discarded bits so both paths see the same sample.
                let keep = self.s.m.i32(0xffff_e000);
                let rounded = self.s.m.bin(self.cur, Bin::And, rounded, keep);
                f = self.as_float(rounded);
            }
            let rules = super::by_hash::current_lowering();
            if rules.octa_pixel_rtz || self.packed_uv.is_some_and(|sites| sites.contains(&inst.machine.offset)) {
                // Prevent the driver from carrying f32 coordinates through a
                // packed half round trip into dependent texture lookups.
                f = self.truncate_half_mantissa(f);
            }
            return float_result(self, f);
        }
        if float2.contains(&name) {
            let (a, b) = (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?);
            let r = match name {
                "v_add_f16" => self.s.m.bin(c, Bin::Add, a, b),
                "v_sub_f16" => self.s.m.bin(c, Bin::Sub, a, b),
                "v_subrev_f16" => self.s.m.bin(c, Bin::Sub, b, a),
                "v_mul_f16" => self.s.m.bin(c, Bin::Mul, a, b),
                "v_max_f16" => self.max_min(true, a, b),
                _ => self.max_min(false, a, b),
            };
            return float_result(self, r);
        }
        if float3.contains(&name) {
            let (a, b) = (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?);
            let acc = if matches!(name, "v_fmac_f16" | "v_mac_f16") {
                // The accumulator is the destination's half that is written.
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("an accumulator");
                };
                let x = self.i32_of(inst.read(Reg::V(reg)).ok_or("an accumulator")?)?;
                let x = if v.opsel >> 3 & 1 != 0 {
                    let k16 = self.s.m.i32(16);
                    self.s.m.bin(c, Bin::LShr, x, k16)
                } else {
                    x
                };
                let m = self.s.m.i32(0xFFFF);
                let x = self.s.m.bin(c, Bin::And, x, m);
                let native = self.native16(inst);
                self.half_value(x, native)
            } else {
                self.half_fsrc(inst, 2)?
            };
            let r = match name {
                // shortcut: fused f16 multiply-adds that f32 computes as FMad (the
                // product is exact; the sum rounds twice).
                "v_fma_f16" | "v_fmac_f16" | "v_mad_f16" | "v_mac_f16" => self.fmad(a, b, acc),
                "v_max3_f16" => {
                    let t = self.max_min(true, a, b);
                    self.max_min(true, t, acc)
                }
                "v_min3_f16" => {
                    let t = self.max_min(false, a, b);
                    self.max_min(false, t, acc)
                }
                _ => self.med3(a, b, acc),
            };
            return float_result(self, r);
        }
        if float1.contains(&name) {
            let r = match name {
                "v_cvt_f16_u16" | "v_cvt_f16_i16" => {
                    let mut x = self.half_src(inst, 0, false)?;
                    let op = if name == "v_cvt_f16_i16" {
                        let k16 = self.s.m.i32(16);
                        let t = self.s.m.bin(c, Bin::Shl, x, k16);
                        x = self.s.m.bin(c, Bin::AShr, t, k16);
                        Cast::SiToFp
                    } else {
                        Cast::UiToFp
                    };
                    self.s.m.cast(c, op, x, f32t)
                }
                "v_rcp_f16" => {
                    let a = self.half_fsrc(inst, 0)?;
                    let one = if self.native16(inst) {
                        self.s.m.f16(0x3C00)
                    } else {
                        self.s.m.f32(1.0f32.to_bits())
                    };
                    self.s.m.bin(c, Bin::SDiv, one, a)
                }
                _ => {
                    let a = self.half_fsrc(inst, 0)?;
                    let op = match name {
                        "v_sqrt_f16" => 24,
                        "v_rsq_f16" => 25,
                        "v_log_f16" => 23,
                        "v_exp_f16" => 21,
                        "v_fract_f16" => 22,
                        "v_trunc_f16" => 29,
                        "v_floor_f16" => 27,
                        "v_ceil_f16" => 28,
                        "v_rndne_f16" => 26,
                        "v_sin_f16" => 13,
                        _ => 12,
                    };
                    match op {
                        12 | 13 => self.trig_turns(a, op == 12, inst.machine.offset),
                        // Any f16 in (-2^-11, 0) has fract >= 1 - 2^-12; clamp to 0x3bff (1 - 2^-11).
                        22 => self.fract(a, 1.0 - 1.0 / 4096.0, 1.0 - 1.0 / 2048.0),
                        _ => self.unary(op, a),
                    }
                }
            };
            return float_result(self, r);
        }
        if matches!(name, "v_cvt_u16_f16" | "v_cvt_i16_f16") {
            if v.clamp || v.omod != 0 {
                return Err("modifiers on a 16-bit integer operation");
            }
            // Toward zero, saturating at the 16-bit range (infinities
            // included); NaN gives 0. Clamped in f32 first, where every
            // f16 is exact, so the conversion never leaves i32's range
            // (upstream PR #384's arithmetic; the source's abs and neg
            // modifiers are applied by `half_fsrc`, as before).
            let a = self.half_fsrc(inst, 0)?;
            let (lo, hi) = if name == "v_cvt_u16_f16" {
                (0.0f32, 65535.0f32)
            } else {
                (-32768.0, 32767.0)
            };
            let (lo, hi) = (self.s.m.f32(lo.to_bits()), self.s.m.f32(hi.to_bits()));
            let t = self.binary(35, a, lo);
            let t = self.binary(36, t, hi);
            let r = self.s.m.cast(c, Cast::FpToSi, t, i32t);
            let nan = self.is_nan_f32(a);
            let z = self.s.m.i32(0);
            let r = self.s.m.select(c, nan, z, r);
            return self.write_half(inst, r, guard);
        }
        if matches!(name, "v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16") {
            if v.clamp || v.omod != 0 {
                return Err("modifiers on a 16-bit integer operation");
            }
            let r = self.cvt_norm16(inst, name == "v_cvt_norm_i16_f16")?;
            return self.write_half(inst, r, guard);
        }
        // 16-bit integers: computed on the low halves, the low 16 bits kept.
        if v.clamp || v.omod != 0 || v.abs != 0 || v.neg != 0 {
            return Err("modifiers on a 16-bit integer operation");
        }
        let r = {
            let (mut a, mut b) = (self.half_src(inst, 0, false)?, self.half_src(inst, 1, false)?);
            let k16 = self.s.m.i32(16);
            let sext = |l: &mut Self, x: V| {
                let t = l.s.m.bin(c, Bin::Shl, x, k16);
                l.s.m.bin(c, Bin::AShr, t, k16)
            };
            if name.ends_with("_i16") {
                a = sext(self, a);
                b = sext(self, b);
            }
            let k15 = self.s.m.i32(15);
            match name {
                "v_add_nc_u16" => self.s.m.bin(c, Bin::Add, a, b),
                "v_sub_nc_u16" => self.s.m.bin(c, Bin::Sub, a, b),
                "v_subrev_nc_u16" => self.s.m.bin(c, Bin::Sub, b, a),
                "v_mul_lo_u16" => self.s.m.bin(c, Bin::Mul, a, b),
                "v_lshlrev_b16" | "v_lshrrev_b16" | "v_ashrrev_i16" => {
                    // src0 is the shift (4 bits), src1 the value (already sign-extended for _i16).
                    let sh = self.s.m.bin(c, Bin::And, a, k15);
                    let op = match name {
                        "v_lshlrev_b16" => Bin::Shl,
                        "v_lshrrev_b16" => Bin::LShr,
                        _ => Bin::AShr,
                    };
                    self.s.m.bin(c, op, b, sh)
                }
                _ => {
                    let op = match name {
                        "v_max_u16" => 39,
                        "v_min_u16" => 40,
                        "v_max_i16" => 37,
                        _ => 38,
                    };
                    self.ibinary(op, a, b)
                }
            }
        };
        self.write_half(inst, r, guard)
    }

    /// `v_cvt_norm_i16_f16` / `v_cvt_norm_u16_f16`: the f16 source (with its
    /// abs/neg modifiers) clamped to [-1, 1] or [0, 1], times 32767 or 65535,
    /// rounded to nearest even once from the exact product; NaN gives 0.
    /// Worked on the f16's bits in integers, because in f32 the product
    /// (up to 26 significant bits) would round before the rounding to an
    /// integer.
    fn cvt_norm16(&mut self, inst: &Inst, signed: bool) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let mut h = self.half_src(inst, 0, true)?;
        if v.abs & 1 != 0 {
            let m = k(self, 0x7FFF);
            h = self.s.m.bin(c, Bin::And, h, m);
        }
        if v.neg & 1 != 0 {
            let m = k(self, 0x8000);
            h = self.s.m.bin(c, Bin::Xor, h, m);
        }
        let scale = if signed { 0x7FFF } else { 0xFFFF };
        let (k0, k1, k10) = (k(self, 0), k(self, 1), k(self, 10));
        let mag_mask = k(self, 0x7FFF);
        let mag = self.s.m.bin(c, Bin::And, h, mag_mask);
        let k15 = k(self, 15);
        let neg = self.s.m.bin(c, Bin::LShr, h, k15);
        let neg = self.s.m.cmp(c, pred::NE, neg, k0);
        // |x| < 1: x = m * 2^-s with m < 2^11 and 11 <= s <= 24.
        let exp = self.s.m.bin(c, Bin::LShr, mag, k10);
        let man_mask = k(self, 0x3FF);
        let man = self.s.m.bin(c, Bin::And, mag, man_mask);
        let implicit = k(self, 0x400);
        let normal = self.s.m.bin(c, Bin::Or, man, implicit);
        let sub = self.s.m.cmp(c, pred::EQ, exp, k0);
        let m = self.s.m.select(c, sub, man, normal);
        let k25 = k(self, 25);
        let s_norm = self.s.m.bin(c, Bin::Sub, k25, exp);
        let k24 = k(self, 24);
        let sh = self.s.m.select(c, sub, k24, s_norm);
        let ks = k(self, scale);
        let p = self.s.m.bin(c, Bin::Mul, m, ks);
        let q = self.s.m.bin(c, Bin::LShr, p, sh);
        let one_s = self.s.m.bin(c, Bin::Shl, k1, sh);
        let low_mask = self.s.m.bin(c, Bin::Sub, one_s, k1);
        let rem = self.s.m.bin(c, Bin::And, p, low_mask);
        let half = self.s.m.bin(c, Bin::LShr, one_s, k1);
        let above = self.s.m.cmp(c, pred::IUGT, rem, half);
        let tie = self.s.m.cmp(c, pred::EQ, rem, half);
        let odd = self.s.m.bin(c, Bin::And, q, k1);
        let odd = self.s.m.cmp(c, pred::NE, odd, k0);
        let tie_up = self.s.m.bin(c, Bin::And, tie, odd);
        let up = self.s.m.bin(c, Bin::Or, above, tie_up);
        let r = self.s.m.select(c, up, k1, k0);
        let r = self.s.m.bin(c, Bin::Add, q, r);
        // |x| >= 1 (and infinity) saturates; NaN gives 0.
        let one_h = k(self, 0x3C00);
        let big = self.s.m.cmp(c, pred::IUGE, mag, one_h);
        let r = self.s.m.select(c, big, ks, r);
        let inf = k(self, 0x7C00);
        let nan = self.s.m.cmp(c, pred::IUGT, mag, inf);
        let r = self.s.m.select(c, nan, k0, r);
        let r = if signed {
            let n = self.s.m.bin(c, Bin::Sub, k0, r);
            self.s.m.select(c, neg, n, r)
        } else {
            self.s.m.select(c, neg, k0, r)
        };
        let m16 = k(self, 0xFFFF);
        Ok(self.s.m.bin(c, Bin::And, r, m16))
    }

    /// Half `high` of source `k` of a packed (VOP3P) operation, in the low
    /// 16 bits: op_sel picks the half the low result reads, op_sel_hi the
    /// half the high result reads. Packed integer instructions see the f32
    /// bits of an inline float constant.
    fn packed_src(&mut self, inst: &Inst, k: usize, high: bool, float: bool) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let sel = if high { v.opsel_hi } else { v.opsel } >> k & 1 != 0;
        let x = if float {
            self.f16_operand(inst, &op)?
        } else {
            self.operand(inst, &op)?
        };
        let c = self.cur;
        let x = if sel {
            let k16 = self.s.m.i32(16);
            self.s.m.bin(c, Bin::LShr, x, k16)
        } else {
            x
        };
        let m = self.s.m.i32(0xFFFF);
        Ok(self.s.m.bin(c, Bin::And, x, m))
    }

    /// Packed 16-bit operations (`v_pk_*`): each half computed as the
    /// 16-bit operation does, f16 as in [`Self::valu16`].
    fn packed16(&mut self, inst: &Inst, op: &str, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let float = op.ends_with("_f16");
        let n = match op {
            "fma_f16" | "mad_u16" | "mad_i16" => 3,
            "add_f16" | "mul_f16" | "min_f16" | "max_f16" | "add_u16" | "sub_u16" | "add_i16"
            | "sub_i16" | "mul_lo_u16" | "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16"
            | "max_u16" | "min_u16" | "max_i16" | "min_i16" => 2,
            _ => return Err("a packed 16-bit operation"),
        };
        if v.omod != 0 || !float && (v.clamp || v.neg != 0 || v.neg_hi != 0) {
            return Err("modifiers on a packed integer operation");
        }
        let c = self.cur;
        let native = self.native16(inst);
        let mut halves = Vec::new();
        for high in [false, true] {
            let mut xs = Vec::new();
            for k in 0..n {
                let mut h = self.packed_src(inst, k, high, float)?;
                if float {
                    let neg = if high { v.neg_hi } else { v.neg };
                    h = self.half_mod(h, native, false, neg >> k & 1 != 0);
                }
                xs.push(h);
            }
            let r = if float {
                let mut f = match op {
                    "add_f16" => self.s.m.bin(c, Bin::Add, xs[0], xs[1]),
                    "mul_f16" => self.s.m.bin(c, Bin::Mul, xs[0], xs[1]),
                    "min_f16" => self.max_min(false, xs[0], xs[1]),
                    "max_f16" => self.max_min(true, xs[0], xs[1]),
                    // shortcut: FMad in f32, as v_fma_f16.
                    _ => self.fmad(xs[0], xs[1], xs[2]),
                };
                if v.clamp {
                    f = self.unary(7, f);
                }
                self.f16_narrow(f)
            } else {
                let k16 = self.s.m.i32(16);
                let sext = |l: &mut Self, x: V| {
                    let t = l.s.m.bin(c, Bin::Shl, x, k16);
                    l.s.m.bin(c, Bin::AShr, t, k16)
                };
                if op.ends_with("_i16") {
                    for x in &mut xs {
                        *x = sext(self, *x);
                    }
                }
                let k15 = self.s.m.i32(15);
                match op {
                    "add_u16" | "add_i16" => self.s.m.bin(c, Bin::Add, xs[0], xs[1]),
                    "sub_u16" | "sub_i16" => self.s.m.bin(c, Bin::Sub, xs[0], xs[1]),
                    "mul_lo_u16" => self.s.m.bin(c, Bin::Mul, xs[0], xs[1]),
                    "mad_u16" | "mad_i16" => {
                        let m = self.s.m.bin(c, Bin::Mul, xs[0], xs[1]);
                        self.s.m.bin(c, Bin::Add, m, xs[2])
                    }
                    "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16" => {
                        let sh = self.s.m.bin(c, Bin::And, xs[0], k15);
                        let o = match op {
                            "lshlrev_b16" => Bin::Shl,
                            "lshrrev_b16" => Bin::LShr,
                            _ => Bin::AShr,
                        };
                        self.s.m.bin(c, o, xs[1], sh)
                    }
                    _ => {
                        let op = match op {
                            "max_u16" => 39,
                            "min_u16" => 40,
                            "max_i16" => 37,
                            _ => 38,
                        };
                        self.ibinary(op, xs[0], xs[1])
                    }
                }
            };
            let m = self.s.m.i32(0xFFFF);
            halves.push(self.s.m.bin(c, Bin::And, r, m));
        }
        let k16 = self.s.m.i32(16);
        let hi = self.s.m.bin(c, Bin::Shl, halves[1], k16);
        let r = self.s.m.bin(c, Bin::Or, halves[0], hi);
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a packed result outside a VGPR");
        };
        self.write(inst, Reg::V(reg), r, guard);
        Ok(())
    }

    fn integer(&mut self, inst: &Inst, name: &'static str) -> Result<V, Why> {
        let c = self.cur;
        let s = |l: &mut Self, k| l.src(inst, k);
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let m31 = |l: &mut Self, x: V| {
            let k31 = l.s.m.i32(31);
            l.s.m.bin(c, Bin::And, x, k31)
        };
        Ok(match name {
            "v_and_b32" | "v_or_b32" | "v_xor_b32" | "v_add_nc_u32" | "v_sub_nc_u32"
            | "v_subrev_nc_u32" | "v_mul_lo_u32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let (op, a, b) = match name {
                    "v_and_b32" => (Bin::And, a, b),
                    "v_or_b32" => (Bin::Or, a, b),
                    "v_xor_b32" => (Bin::Xor, a, b),
                    "v_add_nc_u32" => (Bin::Add, a, b),
                    "v_sub_nc_u32" => (Bin::Sub, a, b),
                    "v_subrev_nc_u32" => (Bin::Sub, b, a),
                    _ => (Bin::Mul, a, b),
                };
                self.s.m.bin(c, op, a, b)
            }
            "v_xnor_b32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let x = self.s.m.bin(c, Bin::Xor, a, b);
                let ones = k(self, u32::MAX);
                self.s.m.bin(c, Bin::Xor, x, ones)
            }
            "v_not_b32" => {
                let a = s(self, 0)?;
                let ones = k(self, u32::MAX);
                self.s.m.bin(c, Bin::Xor, a, ones)
            }
            "v_lshlrev_b32" | "v_lshrrev_b32" | "v_ashrrev_i32" => {
                let (sh, a) = (s(self, 0)?, s(self, 1)?);
                let sh = m31(self, sh);
                let op = match name {
                    "v_lshlrev_b32" => Bin::Shl,
                    "v_lshrrev_b32" => Bin::LShr,
                    _ => Bin::AShr,
                };
                self.s.m.bin(c, op, a, sh)
            }
            "v_lshl_add_u32" | "v_lshl_or_b32" | "v_add_lshl_u32" | "v_and_or_b32"
            | "v_or3_b32" | "v_xad_u32" | "v_add3_u32" | "v_xor3_b32" => {
                let (a, b, d) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                match name {
                    "v_lshl_add_u32" | "v_lshl_or_b32" => {
                        let b = m31(self, b);
                        let t = self.s.m.bin(c, Bin::Shl, a, b);
                        let op = if name == "v_lshl_add_u32" {
                            Bin::Add
                        } else {
                            Bin::Or
                        };
                        self.s.m.bin(c, op, t, d)
                    }
                    "v_add_lshl_u32" => {
                        let t = self.s.m.bin(c, Bin::Add, a, b);
                        let d = m31(self, d);
                        self.s.m.bin(c, Bin::Shl, t, d)
                    }
                    _ => {
                        let (o1, o2) = match name {
                            "v_and_or_b32" => (Bin::And, Bin::Or),
                            "v_or3_b32" => (Bin::Or, Bin::Or),
                            "v_xad_u32" => (Bin::Xor, Bin::Add),
                            "v_add3_u32" => (Bin::Add, Bin::Add),
                            _ => (Bin::Xor, Bin::Xor),
                        };
                        let t = self.s.m.bin(c, o1, a, b);
                        self.s.m.bin(c, o2, t, d)
                    }
                }
            }
            "v_mul_u32_u24" | "v_mul_i32_i24" | "v_mad_u32_u24" | "v_mad_i32_i24" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let (a, b) = if name.ends_with("i24") {
                    let sh = k(self, 8);
                    let a = self.s.m.bin(c, Bin::Shl, a, sh);
                    let a = self.s.m.bin(c, Bin::AShr, a, sh);
                    let b = self.s.m.bin(c, Bin::Shl, b, sh);
                    let b = self.s.m.bin(c, Bin::AShr, b, sh);
                    (a, b)
                } else {
                    let mask = k(self, 0x00FF_FFFF);
                    (
                        self.s.m.bin(c, Bin::And, a, mask),
                        self.s.m.bin(c, Bin::And, b, mask),
                    )
                };
                let m = self.s.m.bin(c, Bin::Mul, a, b);
                if name.starts_with("v_mad") {
                    let d = s(self, 2)?;
                    self.s.m.bin(c, Bin::Add, m, d)
                } else {
                    m
                }
            }
            "v_bfe_u32" | "v_bfe_i32" => {
                let (a, off, w) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                self.bfe(a, off, w, name == "v_bfe_i32")
            }
            "v_bfi_b32" => {
                let (m, a, b) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let t = self.s.m.bin(c, Bin::Xor, a, b);
                let t = self.s.m.bin(c, Bin::And, t, m);
                self.s.m.bin(c, Bin::Xor, t, b)
            }
            "v_max_i32" | "v_min_i32" | "v_max_u32" | "v_min_u32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let op = match name {
                    "v_max_i32" => 37,
                    "v_min_i32" => 38,
                    "v_max_u32" => 39,
                    _ => 40,
                };
                self.ibinary(op, a, b)
            }
            "v_mul_hi_u32" | "v_mul_hi_i32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                self.mul_hi(a, b, name == "v_mul_hi_i32")
            }
            "v_alignbit_b32" | "v_alignbyte_b32" => {
                // The low dword of {a, b} >> shift.
                let (a, b, sh) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let sh = if name == "v_alignbyte_b32" {
                    let three = k(self, 3);
                    let t = self.s.m.bin(c, Bin::And, sh, three);
                    let k3 = k(self, 3);
                    self.s.m.bin(c, Bin::Shl, t, k3)
                } else {
                    m31(self, sh)
                };
                let k32 = k(self, 32);
                let lo = self.s.m.bin(c, Bin::LShr, b, sh);
                let left = self.s.m.bin(c, Bin::Sub, k32, sh);
                let left = m31(self, left);
                let hi = self.s.m.bin(c, Bin::Shl, a, left);
                let zero = k(self, 0);
                let none = self.s.m.cmp(c, pred::EQ, sh, zero);
                let hi = self.s.m.select(c, none, zero, hi);
                self.s.m.bin(c, Bin::Or, lo, hi)
            }
            "v_bfrev_b32" => {
                let a = s(self, 0)?;
                self.s
                    .op(c, "unary.i32", Attr::ReadNone, self.s.t.i32, 30, &[a])
            }
            "v_bcnt_u32_b32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let n = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 31, &[a]);
                self.s.m.bin(c, Bin::Add, n, b)
            }
            "v_min3_i32" | "v_max3_i32" | "v_min3_u32" | "v_max3_u32" | "v_med3_i32"
            | "v_med3_u32" => {
                let (a, b, d) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let (min, max) = if name.ends_with("i32") {
                    (38, 37)
                } else {
                    (40, 39)
                };
                match &name[2..6] {
                    "min3" => {
                        let t = self.ibinary(min, a, b);
                        self.ibinary(min, t, d)
                    }
                    "max3" => {
                        let t = self.ibinary(max, a, b);
                        self.ibinary(max, t, d)
                    }
                    _ => {
                        let lo = self.ibinary(min, a, b);
                        let hi = self.ibinary(max, a, b);
                        let t = self.ibinary(min, hi, d);
                        self.ibinary(max, lo, t)
                    }
                }
            }
            "v_perm_b32" => {
                // Byte i of the result is byte S of {src0, src1} (src1 the
                // low dword) for selector byte S below 8; 8-11 repeat the
                // sign of bytes 1 and 3 of src1, then of src0; 12 is 0x00,
                // higher 0xFF.
                let Fields::Valu(v) = &inst.fields else {
                    unreachable!()
                };
                let sel = match v.src.get(2) {
                    Some(&Operand::Literal(x)) => Some(x),
                    Some(&Operand::Const(k)) => Some(crate::resource::inline(k).ok_or(name)?),
                    _ => None,
                };
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let sel = match sel {
                    Some(x) => Ok(x),
                    None => {
                        let sv = s(self, 2)?;
                        match self.s.m.int_k(sv) {
                            Some((32, x)) => Ok(x as u32),
                            _ => Err(sv),
                        }
                    }
                };
                match sel {
                    Ok(x) => self.perm_constant(a, b, x),
                    Err(sv) => self.perm_dynamic(a, b, sv),
                }
            }
            "v_bfm_b32" => {
                // ((1 << src0[4:0]) - 1) << src1[4:0]
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let one = k(self, 1);
                let (a, b) = (m31(self, a), m31(self, b));
                let m = self.s.m.bin(c, Bin::Shl, one, a);
                let m = self.s.m.bin(c, Bin::Sub, m, one);
                self.s.m.bin(c, Bin::Shl, m, b)
            }
            "v_cvt_pk_u8_f32" => {
                // src0 rounded to nearest even and saturated to a byte, into
                // byte src1[1:0] of src2.
                let f = self.fsrc(inst, 0)?;
                let (b, d) = (s(self, 1)?, s(self, 2)?);
                let f = self.unary(26, f);
                let (zero, max) = (self.s.m.f32(0), self.s.m.f32(255.0f32.to_bits()));
                let f = self.binary(35, f, zero);
                let f = self.binary(36, f, max);
                let x = self.s.m.cast(c, Cast::FpToUi, f, self.s.t.i32);
                let (three, k3) = (k(self, 3), k(self, 3));
                let sh = self.s.m.bin(c, Bin::And, b, three);
                let sh = self.s.m.bin(c, Bin::Shl, sh, k3);
                let x = self.s.m.bin(c, Bin::Shl, x, sh);
                let ff = k(self, 0xFF);
                let hole = self.s.m.bin(c, Bin::Shl, ff, sh);
                let ones = k(self, u32::MAX);
                let hole = self.s.m.bin(c, Bin::Xor, hole, ones);
                let d = self.s.m.bin(c, Bin::And, d, hole);
                self.s.m.bin(c, Bin::Or, d, x)
            }
            "v_ffbl_b32" => {
                // -1 for zero, as DXIL's first-bit-low.
                let a = s(self, 0)?;
                self.s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 32, &[a])
            }
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                // Bits of the mask's low (high) half below this lane, plus src1:
                // with an all-ones mask, the lane index.
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                // Mesh and geometry lanes are the console's by construction; pixel
                // and vertex lanes are the host's, as their masks are.
                if self.mask_data == MaskData::Host {
                    // Host lanes: the mask must be one (a ballot) or all lanes.
                    let Fields::Valu(v) = &inst.fields else {
                        unreachable!()
                    };
                    let host = match v.src.first() {
                        Some(&Operand::Const(193)) => true,
                        Some(&Operand::Scalar { code, .. }) => {
                            inst.read(Reg::S(code)).is_some_and(|m| {
                                self.x.st.masks.contains_key(&m) || self.x.st.highs.contains_key(&m)
                            })
                        }
                        _ => false,
                    };
                    if !host {
                        return Err("v_mbcnt of a mask that is no ballot (console lane layout)");
                    }
                    self.s.flags |= flags::WAVE_OPS;
                } else if self.s.mesh.is_none() && self.s.geometry.is_none() {
                    self.cross_lane(false)?;
                }
                // (a wave32 program's lane is 0 to 31 in either half of a host wave of 64,
                // `half`: left as the host's, the count stopped at 32 in the upper half, and
                // the glass program `b37565055f2f7d3b`, which dithers with it, showed
                // flickering bands on RADV)
                let lane = self.console_lane();
                let below = if name == "v_mbcnt_lo_u32_b32" {
                    lane
                } else {
                    let (k32, z) = (k(self, 32), k(self, 0));
                    let t = self.s.m.bin(c, Bin::Sub, lane, k32);
                    let low = self.s.m.cmp(c, pred::IULT, lane, k32);
                    self.s.m.select(c, low, z, t)
                };
                let n = if self.s.m.int_k(a) == Some((32, u64::from(u32::MAX))) {
                    if name == "v_mbcnt_lo_u32_b32" && self.x.native.wave64 {
                        let k32 = k(self, 32);
                        self.ibinary(40, below, k32)
                    } else {
                        below
                    }
                } else {
                    // (1 << below) - 1, all ones from 32 on.
                    let (one, k32, ones) = (k(self, 1), k(self, 32), k(self, u32::MAX));
                    let sh = m31(self, below);
                    let m = self.s.m.bin(c, Bin::Shl, one, sh);
                    let m = self.s.m.bin(c, Bin::Sub, m, one);
                    let full = self.s.m.cmp(c, pred::IUGE, below, k32);
                    let m = self.s.m.select(c, full, ones, m);
                    let x = self.s.m.bin(c, Bin::And, a, m);
                    self.s
                        .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 31, &[x])
                };
                self.s.m.bin(c, Bin::Add, n, b)
            }
            _ => return Err(name),
        })
    }

    fn compare(&mut self, inst: &Inst, rest: &str) -> Result<(), Why> {
        let (op, ty) = rest.rsplit_once('_').ok_or("a compare")?;
        let c = self.cur;
        let r = match ty {
            "f32" | "f16" if op == "class" => {
                // Bit k of src1 tests class k: signalling NaN, quiet NaN,
                // -inf, -normal, -denormal, -0, +0, +denormal, +normal, +inf.
                let f16 = ty == "f16";
                let x = if f16 {
                    let Fields::Valu(v) = &inst.fields else {
                        unreachable!()
                    };
                    let mut h = self.half_src(inst, 0, true)?;
                    if v.abs & 1 != 0 {
                        let m = self.s.m.i32(0x7FFF);
                        h = self.s.m.bin(c, Bin::And, h, m);
                    }
                    if v.neg & 1 != 0 {
                        let s = self.s.m.i32(0x8000);
                        h = self.s.m.bin(c, Bin::Xor, h, s);
                    }
                    h
                } else {
                    let x = self.fsrc(inst, 0)?;
                    self.as_int(x)
                };
                let mask = self.src(inst, 1)?;
                let k = |l: &mut Self, v: u32| l.s.m.i32(v);
                if let Some(r) = self
                    .s
                    .m
                    .int_k(mask)
                    .and_then(|(_, m)| self.cmp_class_const(x, m as u32 & 0x3FF, f16))
                {
                    r
                } else {
                    let (exp_sh, sign_sh, exp_mask, mant_mask, quiet_bit) = if f16 {
                        (10, 15, 0x1F, 0x03FF, 0x0200)
                    } else {
                        (23, 31, 0xFF, 0x7F_FFFF, 0x40_0000)
                    };
                    let (k_exp, k_sign, k_emax, mant, quiet) = (
                        k(self, exp_sh),
                        k(self, sign_sh),
                        k(self, exp_mask),
                        k(self, mant_mask),
                        k(self, quiet_bit),
                    );
                    let e = self.s.m.bin(c, Bin::LShr, x, k_exp);
                    let e = self.s.m.bin(c, Bin::And, e, k_emax);
                    let m = self.s.m.bin(c, Bin::And, x, mant);
                    let neg = self.s.m.bin(c, Bin::LShr, x, k_sign);
                    let zero = k(self, 0);
                    let (e0, emax) = (
                        self.s.m.cmp(c, pred::EQ, e, zero),
                        self.s.m.cmp(c, pred::EQ, e, k_emax),
                    );
                    let m0 = self.s.m.cmp(c, pred::EQ, m, zero);
                    let q = self.s.m.bin(c, Bin::And, x, quiet);
                    let q = self.s.m.cmp(c, pred::NE, q, zero);
                    // Positive classes 6-9; negative ones are 11 minus those.
                    let (normal, inf, zero_c, denorm) =
                        (k(self, 8), k(self, 9), k(self, 6), k(self, 7));
                    let t = self.s.m.select(c, m0, zero_c, denorm);
                    let t = self.s.m.select(c, e0, t, normal);
                    let t = self.s.m.select(c, emax, inf, t);
                    let eleven = k(self, 11);
                    let mirrored = self.s.m.bin(c, Bin::Sub, eleven, t);
                    let is_neg = self.s.m.cmp(c, pred::NE, neg, zero);
                    let t = self.s.m.select(c, is_neg, mirrored, t);
                    let (one, snan) = (k(self, 1), k(self, 0));
                    let nan_class = self.s.m.select(c, q, one, snan);
                    let yes = self.s.m.bool(true);
                    let nan = self.s.m.bin(c, Bin::Xor, m0, yes);
                    let nan = self.s.m.bin(c, Bin::And, nan, emax);
                    let t = self.s.m.select(c, nan, nan_class, t);
                    let bit = self.s.m.bin(c, Bin::LShr, mask, t);
                    let bit = self.s.m.bin(c, Bin::And, bit, one);
                    self.s.m.cmp(c, pred::NE, bit, zero)
                }
            }
            "f32" | "f16" => {
                // Always false or true, NaNs included: constants, as for the
                // integer compares. As `fcmp false`/`fcmp true`, which DXC
                // never emits, WARP removes its device at the first dispatch.
                if op == "f" || op == "tru" {
                    self.lane(inst, Some(op == "tru"));
                    return Ok(());
                }
                let (a, b) = if ty == "f16" {
                    (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?)
                } else {
                    (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?)
                };
                // Raw material flags can hold bit patterns such as 0x00000050.
                // GFX10 compares these as zero. A bitcast from an indexed buffer
                // load can preserve the subnormal through a host float compare.
                if ty == "f32" && matches!(op, "eq" | "neq" | "lg")
                    && let Fields::Valu(v) = &inst.fields
                    && let Some(i) = v.src.iter().take(2).position(|src| matches!(src, Operand::Const(128)))
                    && match v.src.get(1 - i) {
                        Some(Operand::Scalar { .. }) => super::by_hash::current_lowering().layered_resolve,
                        Some(&Operand::Vector { reg, .. })
                            if op == "eq" && self.x.native.stage == HwStage::Cs && host_uses_wave32() =>
                        {
                            inst.read(Reg::V(reg)).and_then(|value| self.def_inst(value))
                                .is_some_and(indexed_dword)
                        }
                        _ => false,
                    }
                {
                    let bits = self.as_int(if i == 0 { b } else { a });
                    let mask = self.s.m.i32(0x7fff_ffff);
                    let mag = self.s.m.bin(c, Bin::And, bits, mask);
                    let low = self.s.m.i32(0x0080_0000);
                    if op == "lg" {
                        let inf = self.s.m.i32(0x7f80_0000);
                        let nz = self.s.m.cmp(c, pred::IUGE, mag, low);
                        let ordered = self.s.m.cmp(c, pred::IULE, mag, inf);
                        self.s.m.bin(c, Bin::And, nz, ordered)
                    } else {
                        self.s.m.cmp(c, if op == "eq" { pred::IULT } else { pred::IUGE }, mag, low)
                    }
                } else if ty == "f32" && op == "o" {
                    // Integer NaN test so fast-math drivers (NVIDIA) do not fold `fcmp ord` away.
                    let oa = self.is_ordered_f32(a);
                    let ob = self.is_ordered_f32(b);
                    self.s.m.bin(c, Bin::And, oa, ob)
                } else if ty == "f32" && op == "u" {
                    // Integer NaN test so fast-math drivers (NVIDIA) do not fold `fcmp uno` away.
                    let na = self.is_nan_f32(a);
                    let nb = self.is_nan_f32(b);
                    self.s.m.bin(c, Bin::Or, na, nb)
                } else if op == "lg" {
                    // Ordered and not equal, false for a NaN, as `olt | ogt`.
                    // `fcmp one` means the same, but the AMD D3D12 driver
                    // runs it as unordered (true for a NaN) where NVIDIA
                    // and WARP do not; olt and ogt agree on all three.
                    let lt = self.s.m.cmp(c, pred::OLT, a, b);
                    let gt = self.s.m.cmp(c, pred::OGT, a, b);
                    self.s.m.bin(c, Bin::Or, lt, gt)
                } else {
                    let p = match op {
                        "lt" => pred::OLT,
                        "eq" => pred::OEQ,
                        "le" => pred::OLE,
                        "gt" => pred::OGT,
                        "ge" => pred::OGE,
                        "o" => pred::ORD,
                        "u" => pred::UNO,
                        "nge" => pred::ULT,
                        "nlg" => pred::UEQ,
                        "ngt" => pred::ULE,
                        "nle" => pred::UGT,
                        "neq" => pred::UNE,
                        "nlt" => pred::UGE,
                        _ => return Err(inst.name()),
                    };
                    self.s.m.cmp(c, p, a, b)
                }
            }
            "u64" | "i64" if matches!(op, "f" | "t") => {
                self.lane(inst, Some(op == "t"));
                return Ok(());
            }
            "u64" | "i64" => {
                let (a, b) = (self.src64(inst, 0)?, self.src64(inst, 1)?);
                let signed = ty == "i64";
                let p = match op {
                    "eq" => pred::EQ,
                    "ne" | "lg" => pred::NE,
                    "lt" if signed => pred::SLT,
                    "le" if signed => pred::SLE,
                    "gt" if signed => pred::SGT,
                    "ge" if signed => pred::SGE,
                    "lt" => pred::IULT,
                    "le" => pred::IULE,
                    "gt" => pred::IUGT,
                    "ge" => pred::IUGE,
                    _ => return Err("a 64-bit compare"),
                };
                self.s.m.cmp(c, p, a, b)
            }
            "u32" | "i32" | "u16" | "i16" => {
                if matches!(op, "f" | "t") {
                    self.lane(inst, Some(op == "t"));
                    return Ok(());
                }
                let (a, b) = if ty.ends_with("16") {
                    let (mut a, mut b) = (self.half_src(inst, 0, false)?, self.half_src(inst, 1, false)?);
                    if ty == "i16" {
                        let k16 = self.s.m.i32(16);
                        for x in [&mut a, &mut b] {
                            let t = self.s.m.bin(c, Bin::Shl, *x, k16);
                            *x = self.s.m.bin(c, Bin::AShr, t, k16);
                        }
                    }
                    (a, b)
                } else {
                    (self.src(inst, 0)?, self.src(inst, 1)?)
                };
                let signed = ty == "i32" || ty == "i16";
                let p = match op {
                    "eq" => pred::EQ,
                    "ne" | "lg" => pred::NE,
                    "lt" if signed => pred::SLT,
                    "le" if signed => pred::SLE,
                    "gt" if signed => pred::SGT,
                    "ge" if signed => pred::SGE,
                    "lt" => pred::IULT,
                    "le" => pred::IULE,
                    "gt" => pred::IUGT,
                    "ge" => pred::IUGE,
                    _ => return Err("an integer compare"),
                };
                self.s.m.cmp(c, p, a, b)
            }
            _ => return Err(inst.name()),
        };
        self.lane_bits_for(inst, r);
        Ok(())
    }

    fn lane(&mut self, inst: &Inst, value: Option<bool>) {
        let b = self.s.m.bool(value == Some(true));
        self.lane_bits_for(inst, b);
    }

    fn lane_bits_for(&mut self, inst: &Inst, r: V) {
        let Fields::Valu(v) = &inst.fields else {
            return;
        };
        let code = if inst.name().starts_with("v_cmpx") {
            Some(EXEC)
        } else {
            match v.dst {
                Some(Operand::Scalar { code, .. }) => Some(code),
                _ => None,
            }
        };
        if let Some(lo) = code.and_then(|c| inst.write(Reg::S(c))) {
            self.lane_bits.insert(lo, r);
        }
        for &(_, w) in &inst.writes {
            self.vals
                .entry(w)
                .or_insert(Val::Missing("a lane mask read as data"));
        }
    }

    fn interp(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        let Some(&interp) = self.interps.get(&site) else {
            return Err("the first half of an interpolation");
        };
        let name = inst.name();
        let (dst, src) = match &inst.fields {
            Fields::Vintrp { dst, src, .. } => (*dst, Some(*src)),
            Fields::Valu(v) => {
                if v.abs != 0 || v.neg != 0 {
                    return Err("interpolation operand modifiers");
                }
                (v.dst.ok_or("an interpolation")?, v.src.get(1).copied())
            }
            _ => unreachable!(),
        };
        let Operand::Vector { reg, .. } = dst else {
            return Err("an interpolation");
        };
        // A float operand of the instruction.
        let float = |l: &mut Self, op: Option<Operand>| -> Result<V, Why> {
            let x = l.operand(inst, &op.ok_or("an interpolation operand")?)?;
            Ok(l.as_float(x))
        };
        // What the result adds to the evaluated channel (a second half's
        // first half, when the halves evaluate on their own).
        let mut add = None;
        let (attribute, eval) = match *interp {
            Interp::Interpolated {
                attribute,
                barycentric,
                ..
            } => {
                let mode = interp_mode(barycentric).ok_or("pull-model interpolation")?;
                let eval = if self.per_vertex(attribute.row) {
                    // The element is read per vertex elsewhere, so it is
                    // constant: weigh its vertices with SV_Barycentrics.
                    let mut ij = [None; 2];
                    for (index, w) in ij.iter_mut().enumerate() {
                        let x = match self.barycentric(barycentric, index as u8) {
                            Val::I32(x) => x,
                            Val::Missing(w) => return Err(w),
                            Val::Bit(_) => unreachable!(),
                        };
                        *w = Some(self.as_float(x));
                    }
                    Eval::Weights {
                        p0: true,
                        i: ij[0],
                        j: ij[1],
                    }
                } else {
                    Eval::Mode(mode)
                };
                (attribute, eval)
            }
            // P0, the provoking vertex: a flat (nointerpolation) input.
            Interp::Vertex {
                attribute,
                vertex: 2,
            } => (attribute, Eval::Mode(1)),
            // P10 and P20: what the first and second halves weigh, P1 - P0
            // and P2 - P0, which is what the hardware holds for an
            // attribute the program also interpolates.
            Interp::Vertex { attribute, vertex } if self.interpolated(attribute.row) => {
                let one = Some(self.s.m.f32(1f32.to_bits()));
                let (i, j) = if vertex == 0 {
                    (one, None)
                } else {
                    (None, one)
                };
                (attribute, Eval::Weights { p0: false, i, j })
            }
            Interp::Vertex { .. } => return Err("a non-provoking vertex value"),
            // A half of an interpolation with computed i or j: P0 + i P10,
            // or the old dst (f16: the third operand) + j P20.
            Interp::Weighted { attribute } if name.starts_with("v_interp_p1") => {
                let i = Some(float(self, src)?);
                (
                    attribute,
                    Eval::Weights {
                        p0: true,
                        i,
                        j: None,
                    },
                )
            }
            Interp::Weighted { attribute } => {
                let old = match &inst.fields {
                    Fields::Valu(v) => v.src.get(2).copied(),
                    _ => Some(dst),
                };
                add = Some(float(self, old)?);
                let j = Some(float(self, src)?);
                (
                    attribute,
                    Eval::Weights {
                        p0: false,
                        i: None,
                        j,
                    },
                )
            }
        };
        let packing = match &self.x.native.io {
            StageIo::Ps { inputs, .. } => inputs
                .iter()
                .find(|i| i.row == attribute.row && i.fp16)
                .map(|i| {
                    let packs = if i.pack2 {
                        input_packs(&self.x.native.io, &self.s.inputs)
                    } else {
                        Vec::new()
                    };
                    (i.pack2, packs)
                }),
            _ => None,
        };
        let f16 = name.ends_with("_f16");
        // The evaluated channel plus `add`, as a float.
        let total = |l: &mut Self, row: u8, ch: u8| -> Result<V, Why> {
            let x = l.eval_channel(row, ch, eval)?;
            let x = l.as_float(x);
            Ok(match add {
                Some(a) => l.s.m.bin(l.cur, Bin::Add, a, x),
                None => x,
            })
        };
        let x = match packing {
            None if f16 || attribute.high => return Err("a 16-bit read of a 32-bit input"),
            None => {
                let x = total(self, attribute.row, attribute.channel)?;
                self.as_int(x)
            }
            Some((pack2, packs)) => {
                // 16-bit values: one in the low half of each dword, or two
                // per dword (`packed_half`); the host's are 32-bit floats.
                let half = |l: &mut Self, h: u8| -> Result<Option<V>, Why> {
                    let src = if pack2 {
                        packed_half(&l.s.inputs, &packs, attribute.row, h)
                    } else {
                        h.is_multiple_of(2).then_some((attribute.row, h / 2))
                    };
                    match src {
                        Some((row, ch)) => total(l, row, ch).map(Some),
                        None => Ok(None),
                    }
                };
                let to_f16 = |l: &mut Self, f: V| l.f16_narrow(f);
                let h = 2 * attribute.channel + u8::from(attribute.high);
                let c = self.cur;
                if name == "v_interp_p1ll_f16" {
                    // An f32 result from 16-bit vertex values.
                    let f = half(self, h)?.ok_or("a packed input half no element holds")?;
                    self.as_int(f)
                } else if f16 {
                    let f = half(self, h)?.ok_or("a packed input half no element holds")?;
                    let lo = to_f16(self, f);
                    self.low_half(inst, reg, lo)
                } else if matches!(eval, Eval::Mode(1)) {
                    // The whole dword of a flat input: both halves.
                    let h = 2 * attribute.channel;
                    let z = self.s.m.i32(0);
                    let lo = match half(self, h)? {
                        Some(f) => to_f16(self, f),
                        None => z,
                    };
                    let hi = match half(self, h + 1)? {
                        Some(f) => to_f16(self, f),
                        None => z,
                    };
                    let k16 = self.s.m.i32(16);
                    let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                    self.s.m.bin(c, Bin::Or, lo, hi)
                } else {
                    return Err("32-bit interpolation of a 16-bit input");
                }
            }
        };
        // A pixel interpolates in every lane; guards only hide inactive ones.
        self.write(inst, Reg::V(reg), x, None);
        Ok(())
    }

    /// Whether the program reads attribute row `row` per vertex (an interpolation with
    /// computed barycentrics, or P10 or P20), or the row cannot take one interpolation mode,
    /// as DXIL wants (an integer or provoking-vertex element beside an interpolated one, two
    /// modes; the console reads each attribute on its own): then its elements are declared
    /// constant and read with `attributeAtVertex`.
    fn per_vertex(&self, row: u8) -> bool {
        let mut modes: HashSet<u8> = self.s.inputs.iter().filter(|e| e.row == Some(u32::from(row)) && e.comp != 9).map(|_| 1).collect();
        for (_, i) in &self.x.io.interps {
            match *i {
                Interp::Weighted { attribute } if attribute.row == row => return true,
                Interp::Vertex { attribute, vertex } if attribute.row == row => {
                    if vertex != 2 && self.interpolated(row) {
                        return true;
                    }
                    modes.insert(1);
                }
                Interp::Interpolated { attribute, barycentric, .. } if attribute.row == row => {
                    modes.extend(interp_mode(barycentric));
                }
                _ => {}
            }
        }
        modes.len() > 1
    }

    /// Whether the program interpolates attribute row `row` (so the
    /// hardware holds P1 - P0 and P2 - P0 for it).
    fn interpolated(&self, row: u8) -> bool {
        self.x.io.interps.iter().any(|(_, i)| match *i {
            Interp::Interpolated { attribute, .. } | Interp::Weighted { attribute } => {
                attribute.row == row
            }
            Interp::Vertex { .. } => false,
        })
    }

    /// Channel `ch` of input row `row` evaluated as `eval` says, as raw bits.
    fn eval_channel(&mut self, row: u8, ch: u8, eval: Eval) -> Result<V, Why> {
        let (id, col) = self
            .find_input(row, ch)
            .ok_or("an input the signature lacks")?;
        let mode = match eval {
            Eval::Mode(mode) => mode,
            Eval::Weights { .. } => 1,
        };
        let e = &mut self.s.inputs[id];
        if e.interp != mode && e.usage != 0 {
            return Err("one input interpolated two ways");
        }
        e.interp = mode;
        let Eval::Weights { p0, i, j } = eval else {
            return match self.load_any_input(id, col) {
                Val::I32(x) => Ok(x),
                _ => Err("an input"),
            };
        };
        let v0 = self.vertex_input(id, col, 0);
        let c = self.cur;
        let mut acc = p0.then_some(v0);
        for (k, w) in [(1, i), (2, j)] {
            let Some(w) = w else { continue };
            let vk = self.vertex_input(id, col, k);
            let d = self.s.m.bin(c, Bin::Sub, vk, v0);
            acc = Some(match acc {
                Some(a) => self.fmad(w, d, a),
                None => self.s.m.bin(c, Bin::Mul, w, d),
            });
        }
        let acc = acc.ok_or("an interpolation")?;
        Ok(self.as_int(acc))
    }

    /// Vertex `k` (0 the provoking vertex, as `barycentric` orders them)
    /// of a constant input element's channel, as a float.
    fn vertex_input(&mut self, id: usize, col: u8, k: u8) -> V {
        let e = &mut self.s.inputs[id];
        e.usage |= 1 << col;
        let int = e.comp != 9;
        let (ty, suffix) = if int {
            (self.s.t.i32, ".i32")
        } else {
            (self.s.t.f32, ".f32")
        };
        self.s.flags |= flags::BARYCENTRICS;
        let entry = self.s.entry;
        let args = [
            self.s.m.i32(id as u32),
            self.s.m.i32(0),
            self.s.m.i8(col),
            self.s.m.i8(k),
        ];
        let v = self.s.op(
            entry,
            &format!("attributeAtVertex{suffix}"),
            Attr::ReadNone,
            ty,
            137,
            &args,
        );
        if int {
            self.s.m.cast(entry, Cast::Bitcast, v, self.s.t.f32)
        } else {
            v
        }
    }

    /// `x` (an f16 in the low bits) as the low half of VGPR `reg`: 16-bit
    /// results keep the register's high half (GFX10).
    fn low_half(&mut self, inst: &Inst, reg: u8, x: V) -> V {
        let c = self.cur;
        let old = match inst.read(Reg::V(reg)).map(|o| self.i32_of(o)) {
            Some(Ok(o)) => o,
            _ => self.s.m.i32(0),
        };
        let (high, low) = (self.s.m.i32(0xFFFF_0000), self.s.m.i32(0xFFFF));
        let old = self.s.m.bin(c, Bin::And, old, high);
        let x = self.s.m.bin(c, Bin::And, x, low);
        self.s.m.bin(c, Bin::Or, old, x)
    }

    fn image(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            dmask,
            dim,
            unorm,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *tfe || *lwe {
            return Err("an image access with tfe or lwe");
        }
        let name = inst.name();
        // A load or sample with no channel enabled returns the first.
        let dmask = if *dmask == 0 { &1 } else { dmask };
        let site = (b, i);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let (kind, coords) = match dim {
            0 => (1, 1),
            1 => (2, 2),
            2 => (4, 3),
            // Sampled (face coordinates and face, see `cube_direction`) or
            // sized only.
            3 if name.starts_with("image_sample")
                || name.starts_with("image_gather")
                || name == "image_get_resinfo" =>
            {
                (5, 3)
            }
            4 => (6, 2),
            5 => (
                if name.starts_with("image_sample") && super::by_hash::current_lowering().cube_arrays {
                    9
                } else {
                    7
                },
                3,
            ),
            _ => return Err("an image dimension (cube loads or MSAA)"),
        };
        let cube = matches!(kind, 5 | 9);
        // Address VGPRs in order.
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        // Full 32-bit address VGPR at `reg_idx` (offset, bias, z-compare).
        let addr_u32 = |l: &mut Self, reg_idx: usize| -> Result<V, Why> {
            let r = *regs.get(reg_idx).ok_or("an image address")?;
            let v = inst.read(Reg::V(r)).ok_or("an image address")?;
            l.i32_of(v)
        };
        // With a16, two 16-bit components per VGPR starting at `base_reg`, low half first.
        let addr_packed = |l: &mut Self, base_reg: usize, k: usize| -> Result<V, Why> {
            let x = addr_u32(l, base_reg + if *a16 { k / 2 } else { k })?;
            if !*a16 {
                return Ok(x);
            }
            let c = l.cur;
            let (sh, mask) = (l.s.m.i32(16 * (k as u32 % 2)), l.s.m.i32(0xFFFF));
            let x = l.s.m.bin(c, Bin::LShr, x, sh);
            Ok(l.s.m.bin(c, Bin::And, x, mask))
        };
        let addr_val = |l: &mut Self, k: usize| -> Result<V, Why> { addr_packed(l, 0, k) };
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked image")?;
        let store = name.starts_with("image_store");
        let uav = store
            || self
                .used_kind(src)
                .is_some_and(|u| u.kind == ResourceType::Uav);
        let props = (kind | if uav { 0x1000 } else { 0 }, 0x409);
        if let Some(op) = name.strip_prefix("image_atomic_") {
            // GLC returns the old value. DXIL implements subtraction by adding
            // the two's complement of the operand at the same width.
            let code = match op {
                "add" | "sub" => 0,
                "and" => 1,
                "or" => 2,
                "xor" => 3,
                "smin" => 4,
                "smax" => 5,
                "umin" => 6,
                "umax" => 7,
                "swap" => 8,
                "cmpswap" => u32::MAX,
                _ => return Err(name),
            };
            let Fields::Image { cache, .. } = &inst.fields else {
                unreachable!()
            };
            if *d16 || *a16 {
                return Err("a 16-bit image atomic");
            }
            // Compare-exchange consumes a replacement followed by a comparand.
            let compare = code == u32::MAX;
            let wide = match (compare, *dmask) {
                (false, 1) | (true, 3) => false,
                (false, 3) | (true, 15) => true,
                _ => return Err("an image atomic data mask"),
            };
            let iu = self.s.m.undef(self.s.t.i32);
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let Operand::Vector { reg, .. } = *data else {
                return Err("image atomic data");
            };
            let width = if wide { 2 } else { 1 };
            let vals = self.vgprs(inst, data, if compare { 2 * width } else { width })?;
            let (ty, component) = if wide {
                self.s.flags |= flags::INT64 | flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64;
                (self.s.m.int(64), 0x107) // one uint64_t in an R32G32_UINT view
            } else {
                (self.s.t.i32, 0x105)
            };
            let original = if wide {
                self.join64(vals[0], vals[1])
            } else {
                vals[0]
            };
            let value = if op == "sub" {
                let zero = self.s.m.int_const(ty, 0);
                self.s.m.bin(c, Bin::Sub, zero, original)
            } else {
                original
            };
            let h = self.handle(site, src, false, (kind | 0x1000, component))?;
            let mut args = vec![h];
            let (intrinsic, opcode) = if compare {
                let comparand = if wide {
                    self.join64(vals[2], vals[3])
                } else {
                    vals[1]
                };
                args.extend(cs);
                args.extend([comparand, value]);
                let intrinsic = if wide {
                    "atomicCompareExchange.i64"
                } else {
                    "atomicCompareExchange.i32"
                };
                (intrinsic, 79)
            } else {
                args.push(self.s.m.i32(code));
                args.extend(cs);
                args.push(value);
                (
                    if wide {
                        "atomicBinOp.i64"
                    } else {
                        "atomicBinOp.i32"
                    },
                    78,
                )
            };
            let at = self.begin_guarded(guard);
            let r = self
                .s
                .op(self.cur, intrinsic, Attr::NoUnwind, ty, opcode, &args);
            if cache.glc {
                let old = self.end_guarded(at, &[(r, original)])[0];
                if wide {
                    let (lo, hi) = self.split64(old);
                    self.write(inst, Reg::V(reg), lo, None);
                    self.write(inst, Reg::V(reg + 1), hi, None);
                } else {
                    self.write(inst, Reg::V(reg), old, None);
                }
            } else {
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        if store {
            if name != "image_store" {
                return Err("an image store to a mip level");
            }
            // shortcut: stores are taken to write all four channels of a
            // float format (the console converts by the view's format).
            if *dmask != 0xF {
                return Err("an image store of some channels");
            }
            let iu = self.s.m.undef(self.s.t.i32);
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let Operand::Vector { reg, .. } = *data else {
                return Err("image store data");
            };
            let mut vals = Vec::new();
            for k in 0..4u8 {
                // d16: two f16 channels per VGPR, low half first.
                let r = if *d16 { k / 2 } else { k };
                let v = inst.read(Reg::V(reg + r)).ok_or("image store data")?;
                vals.push(if *d16 {
                    let mut x = self.i32_of(v)?;
                    if k % 2 == 1 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(self.cur, Bin::LShr, x, k16);
                    }
                    let f32t = self.s.t.f32;
                    self.s
                        .op(self.cur, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x])
                } else {
                    self.float_of(v)?
                });
            }
            let h = self.handle(site, src, false, props)?;
            let at = self.begin_guarded(guard);
            let mut args = vec![h];
            args.extend(cs);
            args.extend(vals);
            args.push(self.s.m.i8(0xF));
            let void = self.s.t.void;
            self.s.op(
                self.cur,
                "textureStore.f32",
                Attr::NoUnwind,
                void,
                67,
                &args,
            );
            self.end_guarded(at, &[]);
            return Ok(());
        }
        let has_cl = name.ends_with("_cl");
        let (op, sample) = match name {
            "image_sample" | "image_sample_o" | "image_sample_cl" => (60, true),
            "image_sample_lz" | "image_sample_l" | "image_sample_lz_o" => (62, true),
            "image_sample_b" | "image_sample_b_cl" => (61, true),
            "image_sample_c_lz" => (65, true),
            "image_sample_d" | "image_sample_d_cl" => (63, true),
            "image_get_lod" if self.s.pixel => (81, true),
            // Implicit derivatives: pixel shaders only.
            "image_sample_c" if self.s.pixel => (64, true),
            "image_sample_c_cl" if self.s.pixel => (64, true),
            "image_gather4" | "image_gather4_lz" | "image_gather4_lz_o" | "image_gather4_l" | "image_gather4_l_o" => (73, true),
            "image_load" | "image_load_mip" => (66, false),
            "image_get_resinfo" => (72, false),
            _ => return Err(name),
        };
        if op == 72 {
            // Width, height, depth or layers, levels (per dmask) of the level
            // in the first address: DXIL's dimensions; a channel DXIL leaves
            // out reads 1 (UAVs: one level).
            let h = self.handle(site, src, false, props)?;
            let mip = if uav {
                self.s.m.undef(self.s.t.i32)
            } else {
                addr_val(self, 0)?
            };
            let i32t = self.s.t.i32;
            let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
            let d = self
                .s
                .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
            let one = self.s.m.i32(1);
            let present = match kind {
                1 => [true, false, false, true],
                2 | 5 | 6 => [true, true, false, true],
                _ => [true, true, true, true],
            };
            let Operand::Vector { reg, .. } = *data else {
                return Err("an image result");
            };
            for (k, ch) in (0..4u32).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
                let x = if ch == 3 && uav || !present[ch as usize] {
                    one
                } else {
                    self.s.m.extract(c, d, ch)
                };
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        if uav && op != 66 {
            return Err("sampling a UAV");
        }
        let int_load = !sample
            && !*d16
            && (image_load_read_as_int(self.x.p, &self.readers, inst)
                || (kind == 2
                    && !uav
                    && *dmask == 1
                    && super::by_hash::water_ray_load(
                        super::by_hash::current_lowering().water_fallback,
                        self.table_place(src),
                    )));
        let load_props = if int_load {
            (kind | if uav { 0x1000 } else { 0 }, 0x405)
        } else {
            props
        };
        let h = self.handle(site, src, false, load_props)?;
        let fu = self.s.m.undef(self.s.t.f32);
        let iu = self.s.m.undef(self.s.t.i32);
        // A gather at a named level, done as four texel reads (below).
        let mut gathered: Option<[V; 4]> = None;
        // The results to take the channels from: one, or one per sampler a branch chooses
        // between, with the number of the chosen one (`chosen_samplers`).
        let mut chosen = None;
        let mut nonnegative = None;
        let mut valid_ray = None;
        let rs = if sample {
            let ss = self
                .descriptors
                .get(&(site, true))
                .copied()
                .ok_or("an untracked sampler")?;
            // The blit sampler uses 4x anisotropy for gradients, but
            // image_sample_l gives an isotropic footprint at a single
            // explicit LOD. AMD SampleLevel with the anisotropic sampler
            // shifts the mip blend. Keep implicit uses of the same S#.
            let linear;
            let ss = if name == "image_sample_l" && kind == 2
                && let Source::Constant(words) = ss
                && words.as_slice() == [0x400, 0xc00000, 0x18f00000, 0]
            {
                linear = Source::Constant(vec![0, 0xc00000, 0x18500000, 0]);
                &linear
            } else {
                ss
            };
            // Comparison: the reference value is the first address after
            // the bias, and the sampler is a comparison sampler.
            let cmp = matches!(op, 64 | 65);
            if cmp && (*a16 || dmask.count_ones() != 1) {
                return Err("a comparison sample of 16-bit coordinates or several channels");
            }
            let sprops = (14 | if cmp { 0x8000 } else { 0 }, 0);
            let shs = match self.chosen_samplers(site, ss, sprops)? {
                Some((handles, edge)) => {
                    chosen = Some(edge);
                    handles
                }
                None => vec![self.handle(site, ss, true, sprops)?],
            };
            let sh = shs[0];
            // Texel offsets (`_o`) come first: x in bits 0-5, y in 8-13,
            // signed (programmable offsets: gathers only).
            let offset_word = name.ends_with("_o");
            let first = usize::from(offset_word)
                + usize::from(name.starts_with("image_sample_b"))
                + usize::from(cmp);
            // Coordinates the size divides (not the array slice); explicit
            // gradients (x then y) come before the coordinates.
            let spatial = coords - usize::from(kind == 6 || kind == 7);
            // A cube's gradients are the two of its face coordinates.
            let grads = if cube { 2 } else { spatial };
            let deriv_regs = if op == 63 {
                if *a16 {
                    grads.div_ceil(2)
                } else {
                    grads
                }
            } else {
                0
            };
            let coord_base = first + 2 * deriv_regs;
            // With a16, sampling coordinates, gradients, LOD and clamp are f16.
            let to_float = |l: &mut Self, x: V| {
                if *a16 {
                    let f = l.s.t.f32;
                    l.s.op(l.cur, "legacyF16ToF32", Attr::ReadNone, f, 131, &[x])
                } else {
                    l.as_float(x)
                }
            };
            if cube && (*unorm || op == 81) {
                return Err("a cube sample with texel coordinates or a level query");
            }
            // The coordinates the host's sampler takes, of the coordinate VGPRs' values `raw`
            // (from `coord_base`): the f16 halves under a16, a cube's direction, texel
            // coordinates divided by the size of level 0.
            let make_coords = |l: &mut Self, raw: &[V]| -> Vec<V> {
                let mut cs = vec![fu; 4];
                for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                    let mut x = raw[if *a16 { k / 2 } else { k }];
                    if *a16 {
                        let c = l.cur;
                        let (sh, mask) = (l.s.m.i32(16 * (k as u32 % 2)), l.s.m.i32(0xFFFF));
                        let t = l.s.m.bin(c, Bin::LShr, x, sh);
                        x = l.s.m.bin(c, Bin::And, t, mask);
                    }
                    *slot = to_float(l, x);
                }
                if cube {
                    let (dir, slice) = l.cube_direction(cs[0], cs[1], cs[2], kind == 9);
                    cs[..3].copy_from_slice(&dir);
                    if let Some(slice) = slice {
                        cs[3] = slice;
                    }
                }
                if *unorm {
                    // Texel coordinates: divided by the size of level 0.
                    let i32t = l.s.t.i32;
                    let dims = l.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                    let z = l.s.m.i32(0);
                    let d = l.s.op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, z]);
                    for (k, slot) in cs.iter_mut().enumerate().take(spatial) {
                        let n = l.s.m.extract(c, d, k as u32);
                        let n = l.s.m.cast(c, Cast::UiToFp, n, l.s.t.f32);
                        *slot = l.s.m.bin(c, Bin::SDiv, *slot, n);
                    }
                }
                cs
            };
            let coord_regs = if *a16 { coords.div_ceil(2) } else { coords };
            let raw = (0..coord_regs)
                .map(|j| addr_u32(self, coord_base + j))
                .collect::<Result<Vec<_>, _>>()?;
            let mut cs = make_coords(self, &raw);
            if op == 81 && shs.len() > 1 {
                return Err("a level query with a sampler chosen by control flow");
            }
            if op == 81 {
                // The clamped then the unclamped level of detail.
                let Operand::Vector { reg, .. } = *data else {
                    return Err("an image result");
                };
                // Only the spatial coordinates: an array's layer must be
                // undef (DXIL validation).
                for slot in cs.iter_mut().skip(spatial) {
                    *slot = fu;
                }
                let f32t = self.s.t.f32;
                for (k, ch) in (0..2u32).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
                    let clamped = self.s.m.bool(ch == 0);
                    let lod = self.s.op(
                        c,
                        "calculateLOD.f32",
                        Attr::ReadOnly,
                        f32t,
                        81,
                        &[h, sh, cs[0], cs[1], cs[2], clamped],
                    );
                    let x = self.as_int(lod);
                    self.write(inst, Reg::V(reg + k as u8), x, guard);
                }
                return Ok(());
            }
            let offsets = if cube {
                0
            } else {
                (coords - usize::from(kind == 6 || kind == 7)).min(3)
            };
            let zero = self.s.m.i32(0);
            let mut os = vec![iu; 3];
            for o in os.iter_mut().take(offsets) {
                *o = zero;
            }
            if offset_word && offsets > 0 {
                // The offset word is always 32-bit (6-bit signed X/Y/Z in bits
                // 0..5, 8..13, 16..21), even under `a16`. DXIL `sample*` ops
                // require immediate constant offsets in -8..=7; fold constant
                // words in range directly, and keep dynamic extraction for
                // programmable gathers / out-of-range offsets.
                let w = addr_u32(self, 0)?;
                let folded = self.s.m.int_value(w).and_then(|w| {
                    let w = w as u32;
                    let fields: Vec<i32> = (0..offsets)
                        .map(|k| {
                            let x = (w >> (8 * k) & 0x3F) as i32;
                            if x >= 32 { x - 64 } else { x }
                        })
                        .collect();
                    fields.iter().all(|&f| (-8..=7).contains(&f)).then_some(fields)
                });
                if let Some(fields) = folded {
                    for (o, f) in os.iter_mut().zip(fields) {
                        *o = self.s.m.i32(f as u32);
                    }
                } else {
                    for (k, at) in [(0, 26), (1, 18), (2, 10)].into_iter().take(offsets) {
                        // Bits at..at+5 sign-extended: shift up, then down.
                        let left = self.s.m.i32(at);
                        let t = self.s.m.bin(c, Bin::Shl, w, left);
                        let k26 = self.s.m.i32(26);
                        os[k] = self.s.m.bin(c, Bin::AShr, t, k26);
                    }
                }
            }
            let mut args = vec![h, sh];
            args.extend(&cs);
            let clamp = if has_cl {
                let x = addr_packed(self, coord_base, coords)?;
                to_float(self, x)
            } else {
                fu
            };
            // With a16 the bias is an f16 in the low half of its word (the word is whole, the
            // value is not).
            let read_bias = |l: &mut Self| -> Result<V, Why> {
                let bias = addr_u32(l, usize::from(offset_word))?;
                Ok(if *a16 {
                    let low = l.s.m.i32(0xFFFF);
                    let bias = l.s.m.bin(c, Bin::And, bias, low);
                    to_float(l, bias)
                } else {
                    l.as_float(bias)
                })
            };
            // The operation and its opcode, or none where the reads are made here (a gather at a
            // level).
            let call: Option<(&'static str, u32)> = match op {
                // A compute program: the console runs it in whole-quad mode and its sampler takes
                // the derivatives from the lanes of each quad (lanes 4k..4k+3, in the order top
                // left, top right, bottom left, bottom right). The host's compute programs have
                // no screen derivatives (the validator refuses `sample` there), so the sample is
                // made by gradients: across x lane 1's coordinates less lane 0's, across y lane
                // 2's less lane 0's, the same for the four lanes of the quad ([`Self::quad_lanes`]),
                // of the coordinates the host's sampler takes (a cube's direction, not the array
                // layer). A bias scales both gradients by 2^bias: the level they select is the
                // one the bias moves to, and their ratio (anisotropy) is kept.
                60 | 61 if self.s.threads.is_some() && self.s.mesh.is_none() => {
                    self.cross_lane(false)?;
                    let bias = if op == 61 { Some(read_bias(self)?) } else { None };
                    let mut lanes: [Vec<V>; 3] = Default::default();
                    let mut local = true;
                    for (j, &x) in raw.iter().enumerate() {
                        let r = *regs.get(coord_base + j).ok_or("an image address")?;
                        let v = inst.read(Reg::V(r)).ok_or("an image address")?;
                        let made_here = self.def_block.get(&v) == Some(&self.cur_ir);
                        local &= made_here;
                        let masked = made_here
                            && masked_followup(self.x.p, self.cur_ir)
                            && self.quad_every.get_or_insert_with(|| all_lane_blocks(self.x.st))
                                .as_ref().is_some_and(|all| !all[self.cur_ir]);
                        let q = self.quad_lanes(v, x, masked);
                        for (l, x) in lanes.iter_mut().zip(q) {
                            l.push(x);
                        }
                    }
                    let [c0, c1, c2] = lanes.map(|raw| make_coords(self, &raw));
                    let scale = bias.map(|b| self.unary(21, b)); // 2^bias (Exp is base 2)
                    let mut g = vec![fu; 6];
                    for k in 0..if cube { 3 } else { spatial } {
                        let mut dx = self.s.m.bin(c, Bin::Sub, c1[k], c0[k]);
                        let mut dy = self.s.m.bin(c, Bin::Sub, c2[k], c0[k]);
                        if let Some(s) = scale {
                            dx = self.s.m.bin(c, Bin::Mul, dx, s);
                            dy = self.s.m.bin(c, Bin::Mul, dy, s);
                        }
                        g[k] = dx;
                        g[3 + k] = dy;
                    }
                    if kind == 2 && self.s.wave_size == Some(32) && super::nvidia_wine()
                        && transpose_quad_gradients(self.x.native.wave64, local, self.x.p.blocks[self.cur_ir].preds.len())
                    {
                        g.swap(1, 3);
                    }
                    args.extend(&os);
                    args.extend(g);
                    args.push(clamp);
                    Some(("sampleGrad.f32", 63))
                }
                // A vertex or mesh program has no derivatives.
                // shortcut: such a sample reads level 0 (a bias: that level).
                60 if !self.s.pixel => {
                    args.extend(&os);
                    args.push(self.s.m.f32(0));
                    Some(("sampleLevel.f32", 62))
                }
                60 => {
                    args.extend(&os);
                    args.push(clamp);
                    Some(("sample.f32", 60))
                }
                61 => {
                    let bias = read_bias(self)?;
                    args.extend(&os);
                    if self.s.pixel {
                        args.extend([bias, clamp]);
                        Some(("sampleBias.f32", 61))
                    } else {
                        // As above: the bias is the level.
                        args.push(bias);
                        Some(("sampleLevel.f32", 62))
                    }
                }
                63 if cube => {
                    // A cube with explicit gradients: the host wants them
                    // as changes of the direction, the console gives the
                    // changes of the face coordinates (the face is one
                    // unit wide). The level they select is taken from the
                    // longer of the two, in texels, and sampled directly.
                    // shortcut: no anisotropic filtering for these samples
                    // (the longer axis alone decides the level).
                    let mut len = [fu; 2];
                    for (axis, slot) in len.iter_mut().enumerate() {
                        let mut sum = self.s.m.f32(0);
                        for k in 0..2 {
                            let x = addr_packed(self, first + axis * deriv_regs, k)?;
                            let x = to_float(self, x);
                            let sq = self.s.m.bin(c, Bin::Mul, x, x);
                            sum = self.s.m.bin(c, Bin::Add, sum, sq);
                        }
                        *slot = self.unary(24, sum); // square root
                    }
                    let longer = self.binary(35, len[0], len[1]); // maximum
                    let i32t = self.s.t.i32;
                    let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                    let z = self.s.m.i32(0);
                    let d = self
                        .s
                        .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, z]);
                    let width = self.s.m.extract(c, d, 0);
                    let width = self.s.m.cast(c, Cast::UiToFp, width, self.s.t.f32);
                    let texels = self.s.m.bin(c, Bin::Mul, longer, width);
                    // DXIL unary opcode 23 (`Log`) is base-2 log (`log2`); a
                    // length of 0 gives minus infinity, which the sampler
                    // clamps to level 0.
                    let lod = self.unary(23, texels);
                    args.extend(&os);
                    args.push(lod);
                    Some(("sampleLevel.f32", 62))
                }
                63 => {
                    let mut g = vec![fu; 6];
                    for k in 0..spatial {
                        let x = addr_packed(self, first, k)?;
                        g[k] = to_float(self, x);
                        let y = addr_packed(self, first + deriv_regs, k)?;
                        g[3 + k] = to_float(self, y);
                    }
                    args.extend(&os);
                    args.extend(g);
                    args.push(clamp);
                    Some(("sampleGrad.f32", 63))
                }
                64 | 65 => {
                    let reference = addr_u32(self, first - 1)?;
                    let reference = self.as_float(reference);
                    args.extend(&os);
                    args.push(reference);
                    let name = if op == 64 {
                        args.push(clamp);
                        "sampleCmp.f32"
                    } else {
                        "sampleCmpLevelZero.f32"
                    };
                    Some((name, op))
                }
                62 => {
                    let lod = if name == "image_sample_l" {
                        let x = addr_packed(self, coord_base, coords)?;
                        to_float(self, x)
                    } else {
                        self.s.m.f32(0)
                    };
                    args.extend(&os);
                    args.push(lod);
                    Some(("sampleLevel.f32", 62))
                }
                _ => {
                    if name == "image_gather4" {
                        return Err("a gather with implicit level");
                    }
                    if dmask.count_ones() != 1 {
                        return Err("a gather of several channels");
                    }
                    if matches!(name, "image_gather4_l" | "image_gather4_l_o")
                        && coords == 2
                        && spatial == 2
                    {
                        // The host's gather has no level: it read level 0
                        // where the title names one (the depth pyramid its
                        // occlusion tests read: most of the world was
                        // culled against the wrong depths). The four texels
                        // are read at the level instead, in the gather's
                        // order: (u0,v1) (u1,v1) (u1,v0) (u0,v0).
                        // With an offset too (`image_gather4_l_o`): the
                        // offset is in texels of that level.
                        // The title's meshlet culling takes a 4x4 block of
                        // the pyramid as one gather and three offset ones
                        // ((2,0), (0,2), (2,2)); the three read level 0,
                        // two texels beside the first one's place, so a
                        // meshlet three or four texels wide was tested
                        // against a quarter of what it covers.
                        // shortcut: the level is rounded to a whole one and
                        // coordinates past the edge are clamped, whatever
                        // the sampler says.
                        let lod = addr_packed(self, coord_base, coords)?;
                        let lod = to_float(self, lod);
                        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
                        let zero = self.s.m.f32(0);
                        let lod = self.binary(35, lod, zero); // maximum
                        let lod = self.unary(26, lod); // round to nearest
                        let mip = self.s.m.cast(c, Cast::FpToUi, lod, i32t);
                        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                        // The requested level may exceed a short depth pyramid.
                        // Clamp to the view before querying its size and fetching
                        // any of the four texels, including offset gathers.
                        let base = self.s.m.i32(0);
                        let view = self.s.op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, base]);
                        let levels = self.s.m.extract(c, view, 3);
                        let unit = self.s.m.i32(1);
                        let last_mip = self.s.m.bin(c, Bin::Sub, levels, unit);
                        let mip = self.ibinary(40, mip, last_mip);
                        let d = self
                            .s
                            .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
                        let half = self.s.m.f32(0.5f32.to_bits());
                        let one = self.s.m.f32(1.0f32.to_bits());
                        let (mut lo, mut hi) = ([iu; 2], [iu; 2]);
                        for k in 0..2 {
                            let n = self.s.m.extract(c, d, k as u32);
                            let n = self.s.m.cast(c, Cast::UiToFp, n, f32t);
                            let last = self.s.m.bin(c, Bin::Sub, n, one);
                            let t = self.s.m.bin(c, Bin::Mul, cs[k], n);
                            let t = self.s.m.bin(c, Bin::Sub, t, half);
                            let first = self.unary(27, t); // round down
                            // The offset word's field (0 without one).
                            let by = self.s.m.cast(c, Cast::SiToFp, os[k], f32t);
                            let first = self.s.m.bin(c, Bin::Add, first, by);
                            let next = self.s.m.bin(c, Bin::Add, first, one);
                            for (slot, x) in [(&mut lo[k], first), (&mut hi[k], next)] {
                                let x = self.binary(35, x, zero); // maximum
                                let x = self.binary(36, x, last); // minimum
                                *slot = self.s.m.cast(c, Cast::FpToSi, x, i32t);
                            }
                        }
                        let ch = dmask.trailing_zeros();
                        let mut g = [fu; 4];
                        let texels = [(lo[0], hi[1]), (hi[0], hi[1]), (hi[0], lo[1]), (lo[0], lo[1])];
                        for (slot, (x, y)) in g.iter_mut().zip(texels) {
                            let r = self.s.op(
                                c,
                                "textureLoad.f32",
                                Attr::ReadOnly,
                                self.s.t.res_ret,
                                66,
                                &[h, mip, x, y, iu, iu, iu, iu],
                            );
                            *slot = self.s.m.extract(c, r, ch);
                        }
                        gathered = Some(g);
                        None
                    } else {
                        args.extend(&os[..2]);
                        args.push(self.s.m.i32(dmask.trailing_zeros()));
                        Some(("textureGather.f32", 73))
                    }
                }
            };
            match call {
                Some((op_name, opcode)) => {
                    let mut rs = Vec::new();
                    for &sh in &shs {
                        args[1] = sh;
                        rs.push(self.s.op(c, op_name, Attr::ReadOnly, self.s.t.res_ret, opcode, &args));
                    }
                    rs
                }
                None => Vec::new(),
            }
        } else {
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let mip = if name == "image_load_mip" {
                addr_val(self, coords)?
            } else if uav {
                // Our declarations have four channels.
                self.s.flags |= flags::TYPED_UAV_LOADS;
                iu
            } else {
                self.s.m.i32(0)
            };
            // Both temporal passes take a 3x3 maximum for alpha. On native
            // AMD the edge loads can change that maximum. Match the
            // console's zero for negative coordinates without a size query.
            if super::by_hash::current_lowering().temporal_static.is_some_and(|pass| pass.alpha_load(inst.machine.offset))
                && !under_wine()
                && kind == 2 && !uav && !int_load
            {
                let xy = self.s.m.bin(c, Bin::Or, cs[0], cs[1]);
                let zero = self.s.m.i32(0);
                nonnegative = Some(self.s.m.cmp(c, pred::SGE, xy, zero));
            }
            let mut args = vec![h, mip];
            args.extend(&cs);
            args.extend([iu, iu, iu]);
            if int_load {
                let i32t = self.s.t.i32;
                let ret = self.s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
                vec![self.s.op(c, "textureLoad.i32", Attr::ReadOnly, ret, 66, &args)]
            } else {
                if kind == 2
                    && !uav
                    && !*d16
                    && super::by_hash::water_fallback_load(
                        super::by_hash::current_lowering().water_fallback,
                        inst.machine.offset,
                    )
                {
                    let ray_args = [h, mip, cs[0], cs[1], cs[2], iu, iu, iu];
                    valid_ray = self.water_ray_valid(src, ray_args);
                }
                vec![self.s.op(
                    c,
                    "textureLoad.f32",
                    Attr::ReadOnly,
                    self.s.t.res_ret,
                    66,
                    &args,
                )]
            }
        };
        let Operand::Vector { reg, .. } = *data else {
            return Err("an image result");
        };
        let channels: Vec<u32> = if op == 73 {
            vec![0, 1, 2, 3]
        } else {
            (0..4).filter(|ch| dmask >> ch & 1 != 0).collect()
        };
        let mut xs = Vec::new();
        for ch in channels {
            let x = match gathered {
                Some(g) => g[ch as usize],
                None => {
                    // The channel of the last result, or of the result the number picks.
                    let (&last, rest) = rs.split_last().ok_or("an image access without a result")?;
                    let mut x = self.s.m.extract(c, last, ch);
                    if let Some(edge) = chosen {
                        for (k, &r) in rest.iter().enumerate().rev() {
                            let y = self.s.m.extract(c, r, ch);
                            let k = self.s.m.i32(k as u32);
                            let is = self.s.m.cmp(c, pred::EQ, edge, k);
                            x = self.s.m.select(c, is, y, x);
                        }
                    }
                    x
                }
            };
            let x = if let Some(valid) = nonnegative {
                let zero = self.s.m.f32(0);
                self.s.m.select(c, valid, x, zero)
            } else {
                x
            };
            let x = if let Some(valid) = valid_ray {
                let black = self.s.m.f32(0);
                self.s.m.select(c, valid, x, black)
            } else {
                x
            };
            xs.push(if *d16 {
                // shortcut: d16 results are taken as floats, narrowed toward zero as every
                // f32 ([`Self::f16_narrow`]; the memory unit rounds to nearest even);
                // integer formats would keep 16 bits.
                // Match the implicit and biased D16 sample replay. The
                // explicit level-zero sample feeds quad differences.
                let rules = super::by_hash::current_lowering();
                let x = if rules.octa_pixel_rtz
                    || (rules.octa_tint_green.is_some() && matches!(name, "image_sample" | "image_sample_b"))
                {
                    self.truncate_half_mantissa(x)
                } else {
                    x
                };
                if self.pixel_half_blend() != HalfBlend::Default {
                    self.round_normal_half(x)
                } else {
                    self.f16_bits(x)
                }
            } else if int_load {
                x
            } else {
                self.as_int(x)
            });
        }
        if *d16 {
            // Two channels per VGPR, low half first (an odd last high half 0).
            let k16 = self.s.m.i32(16);
            xs = xs
                .chunks(2)
                .map(|p| match *p {
                    [lo, hi] => {
                        let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                        self.s.m.bin(c, Bin::Or, lo, hi)
                    }
                    _ => p[0],
                })
                .collect();
        }
        for (k, x) in xs.into_iter().enumerate() {
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
        Ok(())
    }

    /// Reads the paired ray-ID texture for a `CS_TemporalResolve2_Water`
    /// fallback tap and returns whether bit 29 ("no ray") is clear.
    fn water_ray_valid(&mut self, radiance: &Source, mut args: [V; 8]) -> Option<V> {
        let Source::Loaded { load, .. } = radiance else {
            return None;
        };
        let param = self.scalar.get(load)?.param;
        let (slot, dword) = super::by_hash::water_ray_view(
            self.table_place(radiance),
            self.x.native.layout.get(param)?.user_data,
            &self.x.native.used,
        )?;
        let Val::I32(base) = self.user(param, 0) else {
            return None;
        };
        self.slot_entries.insert((slot, dword / 8));
        let offset = self.s.m.i32(dword * 4);
        let address = self.s.m.bin(self.cur, Bin::Add, base, offset);
        let index = self.heap_slot(RootType::Table, address, false);
        let mask = self.s.m.i32(0x9fff_ffff);
        let index = self.s.m.bin(self.cur, Bin::And, index, mask);
        args[0] = self.s.heap_handle(self.cur, index, false, false, (2, 0x405));
        let ret = self.s.m.named_struct("dx.types.ResRet.i32", vec![self.s.t.i32; 5]);
        let result = self.s.op(self.cur, "textureLoad.i32", Attr::ReadOnly, ret, 66, &args);
        let id = self.s.m.extract(self.cur, result, 0);
        let reject = self.s.m.i32(super::by_hash::WATER_REJECT_BIT);
        let zero = self.s.m.i32(0);
        let masked = self.s.m.bin(self.cur, Bin::And, id, reject);
        Some(self.s.m.cmp(self.cur, pred::EQ, masked, zero))
    }

    /// The direction a cube sample's face coordinates stand for: the
    /// console takes s and t in [1, 2] (`v_cubesc`/`v_cubetc` over
    /// `|v_cubema|`, plus 1.5) and the face id (`v_cubeid`), which the
    /// host's cube sampling turns back into the same texel.
    /// With `array`, the third coordinate is `face + 8 * slice`, and the
    /// slice is returned alongside the direction.
    fn cube_direction(&mut self, s: V, t: V, face: V, array: bool) -> ([V; 3], Option<V>) {
        let c = self.cur;
        let k = |l: &mut Self, v: f32| l.s.m.f32(v.to_bits());
        let (two, mthree) = (k(self, 2.0), k(self, -3.0));
        let u = self.fmad(s, two, mthree);
        let v = self.fmad(t, two, mthree);
        let z = self.s.m.f32(0x8000_0000);
        let (nu, nv) = (
            self.s.m.bin(c, Bin::Sub, z, u),
            self.s.m.bin(c, Bin::Sub, z, v),
        );
        let (one, mone) = (k(self, 1.0), k(self, -1.0));
        let mut f = self.s.m.cast(c, Cast::FpToUi, face, self.s.t.i32);
        let mut slice = None;
        if array {
            let (three, seven) = (self.s.m.i32(3), self.s.m.i32(7));
            let n = self.s.m.bin(c, Bin::LShr, f, three);
            slice = Some(self.s.m.cast(c, Cast::UiToFp, n, self.s.t.f32));
            f = self.s.m.bin(c, Bin::And, f, seven);
        }
        let is_face: [V; 6] = std::array::from_fn(|n| {
            let kn = self.s.m.i32(n as u32);
            self.s.m.cmp(c, pred::EQ, f, kn)
        });
        // Per face +x, -x, +y, -y, +z, -z:
        //   x: [one, mone, u, u, u, nu] -> default u (3 selects)
        //   y: [nv,  nv, one, mone, nv, nv] -> default nv (2 selects)
        //   z: [nu,  u,   v,  nv, one, mone] -> default nu (5 selects)
        let mut pick = |default: V, overrides: &[(usize, V)]| {
            overrides.iter().fold(default, |r, &(n, x)| {
                self.s.m.select(c, is_face[n], x, r)
            })
        };
        (
            [
                pick(u, &[(0, one), (1, mone), (5, nu)]),
                pick(nv, &[(2, one), (3, mone)]),
                pick(nu, &[(1, u), (2, v), (3, nv), (4, one), (5, mone)]),
            ],
            slice,
        )
    }

    /// A buffer atomic `op` (an `atomicBinOp` operation, or `u32::MAX` for
    /// compare-exchange, whose `vals` are new then compare) through `h` at
    /// `coords`, in the current block: the value the memory held.
    fn buffer_atomic(&mut self, op: u32, h: V, coords: [V; 3], vals: &[V]) -> V {
        let i32t = self.s.t.i32;
        if op == u32::MAX {
            let mut args = vec![h];
            args.extend(coords);
            args.extend([vals[1], vals[0]]);
            self.s.op(self.cur, "atomicCompareExchange.i32", Attr::NoUnwind, i32t, 79, &args)
        } else {
            let mut args = vec![h, self.s.m.i32(op)];
            args.extend(coords);
            args.push(vals[0]);
            self.s.op(self.cur, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args)
        }
    }

    fn buffer(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Buffer {
            data,
            addr,
            soffset,
            offset,
            offen,
            idxen,
            format,
            lds,
            tfe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        if name == "buffer_gl0_inv" || name == "buffer_gl1_inv" {
            // The host has no console buffer cache to invalidate.
            return Ok(());
        }
        if *lds || *tfe {
            return Err("a buffer access to LDS or with tfe");
        }
        if format.is_some() && !name.starts_with("tbuffer_load_format_") {
            return Err(name);
        }
        let site = (b, i);
        let mut guard = self.guard(b, i)?;
        let c = self.cur;
        let store = name.starts_with("buffer_store_");
        // DXIL atomic operations: add, and, or, xor, signed and unsigned
        // min and max, exchange; compare-exchange apart.
        let atomic = match name.strip_prefix("buffer_atomic_") {
            None => None,
            Some("add") => Some(0),
            Some("and") => Some(1),
            Some("or") => Some(2),
            Some("xor") => Some(3),
            Some("smin") => Some(4),
            Some("smax") => Some(5),
            Some("umin") => Some(6),
            Some("umax") => Some(7),
            Some("swap") => Some(8),
            Some("cmpswap") => Some(u32::MAX),
            Some(_) => return Err(name),
        };
        // Byte and 16-bit accesses: bits, and whether a load sign-extends.
        let narrow = match name {
            "buffer_load_ubyte" | "buffer_store_byte" => Some((8, false)),
            "buffer_load_sbyte" => Some((8, true)),
            "buffer_load_ushort" | "buffer_store_short" => Some((16, false)),
            "buffer_load_sshort" => Some((16, true)),
            _ => None,
        };
        // d16: two 16-bit channels per VGPR, low half first.
        let d16 = name.contains("_format_d16_");
        let plain = name.replace("_format_d16_", "_format_");
        let (typed, count) = match plain
            .strip_prefix("buffer_load_")
            .or(plain.strip_prefix("buffer_store_"))
            .or(plain.strip_prefix("tbuffer_load_"))
        {
            _ if atomic.is_some() || narrow.is_some() => (false, 1),
            Some("dword") => (false, 1),
            Some("dwordx2") => (false, 2),
            Some("dwordx3") => (false, 3),
            Some("dwordx4") => (false, 4),
            Some("format_x") => (true, 1),
            Some("format_xy") => (true, 2),
            Some("format_xyz") => (true, 3),
            Some("format_xyzw") => (true, 4),
            _ => return Err(name),
        };
        let Operand::Vector { reg: areg, .. } = *addr else {
            return Err("a buffer address");
        };
        let vaddr = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::V(areg + k)).ok_or("a buffer address")?;
            l.i32_of(v)
        };
        let index = if *idxen { Some(vaddr(self, 0)?) } else { None };
        let mut off = self.s.m.i32(u32::from(*offset));
        if *offen {
            let o = vaddr(self, u8::from(*idxen))?;
            off = self.s.m.bin(c, Bin::Add, off, o);
        }
        if !matches!(
            soffset,
            Operand::Scalar { code: NULL, .. } | Operand::Const(128)
        ) {
            let so = self.operand(inst, soffset)?;
            off = self.s.m.bin(c, Bin::Add, off, so);
        }
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked buffer")?;
        let used = self.used_kind(src);
        // CS_ComputeHistogram and CS_ComputeVectorscope increment
        // typed bins and load them back as integers for the peak.
        // The separate summary counters at dword 8 stay raw.
        let scope_bin = super::by_hash::current_lowering().scope_bins && used.is_some_and(|u| {
            u.kind == ResourceType::Uav && u.slot == 1 && u.stride == 4
                && matches!(u.table_offset_dwords, 16 | 24 | 32 | 40)
        });
        if scope_bin && name == "buffer_load_format_x"
            && let Some((read, value)) = self.bin_readback.take()
            && read == site
        {
            let Some(Operand::Vector { reg, .. }) = *data else { return Err("missing bin readback"); };
            self.write(inst, Reg::V(reg), value, guard);
            return Ok(());
        }
        if scope_bin && atomic.is_some() {
            if atomic != Some(0) || *offen || *offset != 0 || matches!(off, V::Inst(_))
                || matches!(inst.fields, Fields::Buffer { cache, .. } if cache.glc)
            {
                return Err("unexpected scope bin increment");
            }
            let element = index.ok_or("missing scope bin index")?;
            let vals = self.vgprs(inst, data.as_ref().ok_or("scope bin data")?, 1)?;
            let h = self.handle(site, src, false, (10 | 0x1000, 0x105))?;
            let iu = self.s.m.undef(self.s.t.i32);
            let at = self.begin_guarded(guard);
            let old = self.buffer_atomic(0, h, [element, iu, iu], &vals);
            // A non-atomic reload can see a stale count on another wave.
            // The maximum of all post-increment values includes the final
            // count of every bin. Reuse the atomic result for this reduction.
            if super::feedback::immediate_peak(&self.x.native.code, inst.machine.offset)
                && let Some(next) = self.x.p.blocks[b].insts.get(i + 1)
                && next.machine.offset == inst.machine.offset + 8
                && self.x.st.guards[b][i] == self.x.st.guards[b][i + 1]
            {
                let sum = self.s.m.bin(self.cur, Bin::Add, old, vals[0]);
                let value = self.end_guarded(at, &[(sum, iu)])[0];
                self.bin_readback = Some(((b, i + 1), value));
            } else {
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        let scalar_uint = typed && !d16 && (scope_bin || used.is_some_and(|u| {
            u.kind == ResourceType::Uav
                && super::by_hash::current_lowering().uint_buffer == Some((u.user_data, u.table_offset_dwords))
                && self.table_place(src).is_some_and(|(_, dword)| dword == u.table_offset_dwords)
        }));
        // Sixteen bits a channel through a view loaded from a fixed place of
        // a table, where every access through that place moves halves: the
        // bits go as they are, as unsigned integers through an unsigned
        // handle, and the host is told the place, where it shows a 16-bit
        // float or signed view as its unsigned twin
        // ([`super::HostShader::half_views`]).
        let half = if typed { self.half_place(src, inst) } else { None };
        let halves = half.is_some();
        let (base, extra) = self.built_offset(src)?;
        if base != 0 {
            let b = self.s.m.i32(base);
            off = self.s.m.bin(c, Bin::Add, off, b);
        }
        if let Some(x) = extra {
            off = self.s.m.bin(c, Bin::Add, off, x);
        }
        // A buffer the program picks from the view heap by an index it
        // computes: no used-resource entry gives its stride, the host's
        // table by heap slot does; the access becomes a raw one at the
        // element's byte. (Also tells the host this shader reads such
        // buffers.)
        let mut index = index;
        let heap_stride = self.slot_stride(src)?;
        if let Some(stride) = heap_stride
            && let Some(element) = index
            && !typed
            && used.is_none()
        {
            let at = self.element_byte(element, stride);
            off = self.s.m.bin(c, Bin::Add, at, off);
            index = None;
        }
        // A structured buffer by its used-resource entry's stride: raw
        // bytes too. The host makes its buffer views raw (a raw read
        // through a structured view gives zeros on NVIDIA), and one kind
        // of view can then serve every shader that reads the buffer.
        if let (Some(element), Some(u)) = (index, used)
            && !typed
            && u.kind != ResourceType::Cbv
            && u.stride >= 4
            && u.stride.is_multiple_of(4)
        {
            let k = self.s.m.i32(u.stride);
            let at = self.element_byte(element, k);
            off = self.s.m.bin(c, Bin::Add, at, off);
            index = None;
        }
        // A typed-format load by index (`tbuffer`, raw bytes it converts
        // itself): at the index times the descriptor's stride (RDNA ISA
        // 8.1.5, a linear buffer). The stride is a built descriptor's own
        // (dword 1, bits 16..29), else the used-resource entry's, else the
        // host's table's by heap slot.
        if format.is_some()
            && let Some(element) = index
        {
            let stride = match src {
                Source::Built { bits, .. } if bits >> 31 != 0 => return Err("a swizzled buffer"),
                Source::Built { bits, .. } => Some(self.s.m.i32(bits >> 16 & 0x3FFF)),
                _ => match used.filter(|u| u.stride > 0) {
                    Some(u) => Some(self.s.m.i32(u.stride)),
                    None => heap_stride,
                },
            };
            let stride = stride.ok_or("a typed-format load by index of unknown stride")?;
            let at = self.element_byte(element, stride);
            off = self.s.m.bin(c, Bin::Add, at, off);
            index = None;
        }
        if used.is_some_and(|u| u.kind == ResourceType::Cbv) && !typed {
            // A constant buffer read per lane (a dynamically indexed array).
            // shortcut: the console's CBV descriptor is taken to have a 16-byte
            // stride, as the vector loads of whole rows suggest.
            let byte = match index {
                Some(i) => {
                    let sixteen = self.s.m.i32(16);
                    let rows = self.element_byte(i, sixteen);
                    self.s.m.bin(c, Bin::Add, rows, off)
                }
                None => off,
            };
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err("a buffer result");
            };
            // A table's constant view: its bytes where they lie
            // ([`Self::table_constants`]). Either at any byte ([`Self::unaligned_words`]).
            let words = match self.table_constants(src, None)? {
                Some((h, at)) => self.unaligned_words(byte, count, |l, byte, n| l.constants_dwords(h, at, byte, n)),
                None => {
                    let h = self.handle(site, src, false, (13, 0x1_0000))?;
                    self.unaligned_words(byte, count, |l, byte, n| l.cbuffer_dwords(h, byte, n))
                }
            };
            for (k, x) in words.into_iter().enumerate() {
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        let uav = store || atomic.is_some() || used.is_some_and(|u| u.kind == ResourceType::Uav);
        let u = if uav { 0x1000 } else { 0 };
        let iu = self.s.m.undef(self.s.t.i32);
        // A raw buffer (stride 1) by index: the index is the byte, bounded as an
        // element's ([`Self::element_byte`]).
        if !typed
            && let Some(element) = index
            && used.is_some_and(|u| u.stride == 1)
        {
            let one = self.s.m.i32(1);
            let at = self.element_byte(element, one);
            off = self.s.m.bin(c, Bin::Add, at, off);
            index = None;
        }
        // The console reads and writes the exact bytes at any address; a load
        // or store whose offset is not known to be a multiple of 4 takes them
        // so ([`Self::unaligned_words`], the stores below).
        let unaligned = !self.aligned(off);
        let before_shift = off;
        // Every access through a raw handle (all but typed ones through a
        // format view) reads and writes at its byte plus the bytes the
        // host's raw view begins before the console's view
        // (`shader.rs` `SLOT_SHIFTS`). One kind of view, raw, then serves
        // every access to an untyped buffer. (An access still by index has
        // no stride the code or the host knows, and stops below.)
        if (!typed || format.is_some())
            && index.is_none()
            && let Some(shift) = self.view_shift(src)?
        {
            off = self.shifted(off, shift);
        }
        if let Some((bits, signed)) = narrow {
            // Below a dword: raw buffers are read and written in dwords on
            // 4 bytes, so the dword that holds the value is read and
            // shifted, or changed with two atomic operations that touch
            // only the value's own bits (other lanes may write the rest of
            // the dword at the same time). A 16-bit value at a dword's
            // last byte continues in the next dword.
            let byte = match index {
                None => off,
                Some(_) => return Err("a byte or 16-bit buffer access by index"),
            };
            let h = self.handle(site, src, false, (11 | u, 0))?;
            let k3 = self.s.m.i32(3);
            let within = self.s.m.bin(c, Bin::And, byte, k3);
            let aligned = self.s.m.bin(c, Bin::Sub, byte, within);
            let shift = self.s.m.bin(c, Bin::Shl, within, k3);
            let four = self.s.m.i32(4);
            let next = self.s.m.bin(c, Bin::Add, aligned, four);
            let ones = self.s.m.i32(if bits == 8 { 0xff } else { 0xffff });
            let zero = self.s.m.i32(0);
            let k8 = self.s.m.i32(8);
            let straddles = self.s.m.cmp(c, pred::EQ, within, k3);
            let even = self.s.m.known_zero_bits(byte, 8) & 1 != 0;
            if !store {
                let low = self.raw_load_dword(h, aligned);
                let mut x = self.s.m.bin(c, Bin::LShr, low, shift);
                // A 2-byte aligned offset (`within` is 0 or 2) never straddles a dword boundary.
                if bits == 16 && !even {
                    let high = self.raw_load_dword(h, next);
                    let high = self.s.m.bin(c, Bin::Shl, high, k8);
                    let high = self.s.m.select(c, straddles, high, zero);
                    x = self.s.m.bin(c, Bin::Or, x, high);
                }
                x = self.s.m.bin(c, Bin::And, x, ones);
                if signed {
                    let up = self.s.m.i32(32 - bits);
                    x = self.s.m.bin(c, Bin::Shl, x, up);
                    x = self.s.m.bin(c, Bin::AShr, x, up);
                }
                let Some(Operand::Vector { reg, .. }) = *data else {
                    return Err("a buffer result");
                };
                self.write(inst, Reg::V(reg), x, guard);
                return Ok(());
            }
            let d = data.as_ref().ok_or("buffer store data")?;
            let v = self.vgprs(inst, d, 1)?[0];
            let v = self.s.m.bin(c, Bin::And, v, ones);
            let all = self.s.m.i32(u32::MAX);
            let clear = self.s.m.bin(c, Bin::Shl, ones, shift);
            let keep = self.s.m.bin(c, Bin::Xor, clear, all);
            let set = self.s.m.bin(c, Bin::Shl, v, shift);
            let keep_next = self.s.m.i32(0xffff_ff00);
            let set_next = self.s.m.bin(c, Bin::LShr, v, k8);
            let (and, or) = (self.s.m.i32(1), self.s.m.i32(2));
            let i32t = self.s.t.i32;
            let at = self.begin_guarded(guard);
            for (op, x) in [(and, keep), (or, set)] {
                let args = [h, op, aligned, iu, iu, x];
                self.s
                    .op(self.cur, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args);
            }
            if bits == 16 {
                let second = self.begin_guarded(Some(straddles));
                for (op, x) in [(and, keep_next), (or, set_next)] {
                    let args = [h, op, next, iu, iu, x];
                    self.s
                        .op(self.cur, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args);
                }
                self.end_guarded(second, &[]);
            }
            self.end_guarded(at, &[]);
            return Ok(());
        }
        if let Some(op) = atomic {
            let d = data.as_ref().ok_or("buffer atomic data")?;
            let vals = self.vgprs(inst, d, if op == u32::MAX { 2 } else { 1 })?;
            let (h, coords) = match index {
                Some(_) => return Err("a structured buffer of unknown stride"),
                None => (self.handle(site, src, false, (11 | u, 0))?, [off, iu, iu]),
            };
            let Operand::Vector { reg, .. } = *d else {
                return Err("buffer atomic data");
            };
            let returns = matches!(inst.fields, Fields::Buffer { cache, .. } if cache.glc);
            let old = match inst.read(Reg::V(reg)) {
                Some(v) if returns => self.i32_of(v)?,
                _ => self.s.m.i32(0),
            };
            // A view the program picks from the heap that the host made
            // typed: the title's view of a 32-bit integer format (the
            // host's table of strides marks it, [`Self::integer_view`],
            // with a stride of 4), as `RWBuffer<uint>` atomics reach it.
            // The console's atomics ignore the view's format; the host's
            // raw access through a typed view is not defined (GPU-based
            // validation: "UAV Dimension Expected: RawBuffer, UAV Dimension
            // In Descriptor: TypedBuffer"). Through such a view the atomic
            // is a typed one at the element, the byte over 4; through any
            // other it stays raw.
            let typed_view = match (heap_stride, self.integer_view(src)?) {
                (Some(stride), Some((int, signed))) => {
                    let four = self.s.m.i32(4);
                    let by_four = self.s.m.cmp(c, pred::EQ, stride, four);
                    let typed = self.s.m.bin(c, Bin::And, int, by_four);
                    let two = self.s.m.i32(2);
                    Some((typed, signed, self.s.m.bin(c, Bin::LShr, off, two)))
                }
                _ => None,
            };
            let at = self.begin_guarded(guard);
            let r = match typed_view {
                None => self.buffer_atomic(op, h, coords, &vals),
                Some((typed, signed, element)) => {
                    let [on_typed, on_uint, on_sint, on_raw, join] = [(); 5].map(|()| self.s.m.new_block());
                    self.s.m.terminate(self.cur, Term::CondBr(typed, on_typed, on_raw));
                    self.s.m.terminate(on_typed, Term::CondBr(signed, on_sint, on_uint));
                    // One 32-bit integer a element, of the view's sign: a
                    // handle of the other is a mismatch of its own ("Component
                    // Type Expected: UINT, Component Type In Descriptor: SINT").
                    let mut ends = Vec::new();
                    for (block, component) in [(on_uint, 0x105), (on_sint, 0x104)] {
                        self.cur = block;
                        let th = self.handle(site, src, false, (10 | 0x1000, component))?;
                        let r = self.buffer_atomic(op, th, [element, iu, iu], &vals);
                        ends.push((r, self.cur));
                        self.s.m.terminate(self.cur, Term::Br(join));
                    }
                    self.cur = on_raw;
                    let r = self.buffer_atomic(op, h, coords, &vals);
                    ends.push((r, self.cur));
                    self.s.m.terminate(self.cur, Term::Br(join));
                    self.cur = join;
                    let i32t = self.s.t.i32;
                    let phi = self.s.m.phi(join, i32t);
                    self.s.m.set_phi(phi, ends);
                    phi
                }
            };
            let r = self.end_guarded(at, &[(r, old)])[0];
            if returns {
                self.write(inst, Reg::V(reg), r, None);
            }
            return Ok(());
        }
        if store {
            let regs = if d16 { count.div_ceil(2) } else { count };
            let mut vals =
                self.vgprs(inst, data.as_ref().ok_or("buffer store data")?, regs as u8)?;
            if d16 {
                // Moving halves (`halves`), each 16 bits as they are.
                // Otherwise d16 data is taken as f16, widened for the 32-bit
                // float store; through a view of an integer format the
                // program picks from the heap, as the host's table of
                // strides marks it ([`Self::integer_view`]), it is a 16-bit
                // integer, zero- or sign-extended (VIctory 4243a96a, by
                // cool_fox 9a6c829d6: the face network keeps its tensors in
                // UINT views). The handle stays a float one, whose bits the
                // drivers pass.
                // shortcut: a view a table holds at a place not every access
                // through which moves halves, or that the program picks from
                // a table at run time, is still taken as one of floats.
                let integer = if typed && !halves { self.integer_view(src)? } else { None };
                let mut wide = Vec::new();
                for k in 0..count {
                    let mut x = vals[(k / 2) as usize];
                    if k % 2 == 1 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(c, Bin::LShr, x, k16);
                    }
                    if halves {
                        let low = self.s.m.i32(0xffff);
                        wide.push(self.s.m.bin(c, Bin::And, x, low));
                        continue;
                    }
                    let f32t = self.s.t.f32;
                    let f = self
                        .s
                        .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x]);
                    let mut w = self.as_int(f);
                    if let Some((int, signed)) = integer {
                        let (k16, low) = (self.s.m.i32(16), self.s.m.i32(0xFFFF));
                        let zero_ext = self.s.m.bin(c, Bin::And, x, low);
                        let up = self.s.m.bin(c, Bin::Shl, x, k16);
                        let sign_ext = self.s.m.bin(c, Bin::AShr, up, k16);
                        let n = self.s.m.select(c, signed, sign_ext, zero_ext);
                        w = self.s.m.select(c, int, n, w);
                    }
                    wide.push(w);
                }
                vals = wide;
            }
            if unaligned && !typed {
                // The bytes of each dword into the two dwords they fall in, with
                // atomic operations that touch only those bytes, as the byte and
                // 16-bit stores above (other lanes may write the rest).
                // shortcut: a dword that runs past the view's end writes its bytes
                // before the end, where the console drops it whole.
                if index.is_some() {
                    return Err("a structured buffer of unknown stride");
                }
                let h = self.handle(site, src, false, (11 | u, 0))?;
                let k = |l: &mut Self, x: u32| l.s.m.i32(x);
                let (three, one, k31, all, four) = (k(self, 3), k(self, 1), k(self, 31), k(self, !0), k(self, 4));
                let (and, or, not3, i32t) = (k(self, 1), k(self, 2), k(self, !3), self.s.t.i32);
                let first = self.s.m.bin(c, Bin::And, off, not3);
                let within = self.s.m.bin(c, Bin::And, off, three);
                let shift = self.s.m.bin(c, Bin::Shl, within, three);
                let up = self.s.m.bin(c, Bin::Sub, k31, shift);
                // Lanes at a dword's start store as below.
                let zero = k(self, 0);
                let odd = self.s.m.cmp(c, pred::NE, within, zero);
                let even = self.s.m.cmp(c, pred::EQ, within, zero);
                let lanes = |l: &mut Self, x: V| guard.map_or(x, |g| l.s.m.bin(c, Bin::And, g, x));
                let (odd, even) = (lanes(self, odd), lanes(self, even));
                // The view bias and saturation bound are multiples of four. If
                // the offset before applying them was aligned, the result is too.
                // Keep the original test for all other offsets. Strides selected
                // at a join become provable only after its inputs are populated.
                let (odd, even) = if super::by_hash::current_lowering().skinning {
                    let raw = self.s.m.bin(c, Bin::And, before_shift, three);
                    let misaligned = self.s.m.cmp(c, pred::NE, raw, zero);
                    let aligned = self.s.m.cmp(c, pred::EQ, raw, zero);
                    let odd = self.s.m.bin(c, Bin::And, odd, misaligned);
                    let aligned = lanes(self, aligned);
                    (odd, self.s.m.bin(c, Bin::Or, even, aligned))
                } else {
                    (odd, even)
                };
                let at = self.begin_guarded(Some(odd));
                for (n, &v) in vals.iter().enumerate() {
                    let b = self.cur;
                    let step = k(self, 4 * n as u32);
                    let low_at = self.s.m.bin(b, Bin::Add, first, step);
                    let high_at = self.s.m.bin(b, Bin::Add, low_at, four);
                    // (the bytes past the dword shifted down twice, none at a shift of 0)
                    let mut parts = Vec::new();
                    for x in [v, all] {
                        let low = self.s.m.bin(b, Bin::Shl, x, shift);
                        let high = self.s.m.bin(b, Bin::LShr, x, one);
                        parts.push((low, self.s.m.bin(b, Bin::LShr, high, up)));
                    }
                    let [(low, high), (low_mask, high_mask)] = parts[..] else { unreachable!() };
                    for (byte, set, mask) in [(low_at, low, low_mask), (high_at, high, high_mask)] {
                        let keep = self.s.m.bin(b, Bin::Xor, mask, all);
                        for (op, x) in [(and, keep), (or, set)] {
                            let args = [h, op, byte, iu, iu, x];
                            self.s.op(b, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args);
                        }
                    }
                }
                self.end_guarded(at, &[]);
                guard = Some(even);
            }
            let mut args = Vec::new();
            let (op, name) = if typed {
                // shortcut: typed stores are taken to write all four channels
                // of a float format.
                if count != 4 || *offen || *offset != 0 {
                    return Err("a typed buffer store of some channels or at an offset");
                }
                if scalar_uint {
                    // DXIL requires a full typed-store mask even for a scalar UAV.
                    args.push(self.handle(site, src, false, (10 | u, 0x105))?);
                    args.extend([index.unwrap_or(self.s.m.i32(0)), iu]);
                    args.extend(vals);
                    (69, "bufferStore.i32")
                } else if let Some(place) = half {
                    // Four unsigned integers.
                    self.half_views.insert(place);
                    self.half_accesses += 1;
                    args.push(self.handle(site, src, false, (10 | u, 0x405))?);
                    args.extend([index.unwrap_or(self.s.m.i32(0)), iu]);
                    args.extend(vals);
                    (69, "bufferStore.i32")
                } else {
                    args.push(self.handle(site, src, false, (10 | u, 0x409))?);
                    args.extend([index.unwrap_or(self.s.m.i32(0)), iu]);
                    for x in vals {
                        args.push(self.as_float(x));
                    }
                    (69, "bufferStore.f32")
                }
            } else {
                match index {
                    Some(_) => return Err("a structured buffer of unknown stride"),
                    None => {
                        args.push(self.handle(site, src, false, (11 | u, 0))?);
                        args.extend([off, iu]);
                    }
                }
                args.extend(&vals);
                args.resize(3 + 4, iu);
                (140, "rawBufferStore.i32")
            };
            args.push(self.s.m.i8(if typed { 0xF } else { (1u8 << count) - 1 }));
            if !typed {
                args.push(self.s.m.i32(4));
            }
            let at = self.begin_guarded(guard);
            let void = self.s.t.void;
            self.s.op(self.cur, name, Attr::NoUnwind, void, op, &args);
            self.end_guarded(at, &[]);
            return Ok(());
        }
        if let Some(f) = *format {
            let h = self.handle(site, src, false, (11 | u, 0))?;
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err("a buffer result");
            };
            let mut xs = self.format_load(h, off, f, count, d16)?;
            if d16 {
                // Two channels a VGPR, low half first (an odd last high half 0).
                let k16 = self.s.m.i32(16);
                xs = xs
                    .chunks(2)
                    .map(|p| match *p {
                        [lo, hi] => {
                            let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                            self.s.m.bin(c, Bin::Or, lo, hi)
                        }
                        _ => p[0],
                    })
                    .collect();
            }
            for (k, x) in xs.into_iter().enumerate() {
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        let r = if typed {
            if *offen || matches!(off, V::Inst(_)) || *offset != 0 {
                return Err("a typed buffer load at an offset");
            }
            if uav {
                self.s.flags |= flags::TYPED_UAV_LOADS;
            }
            let index = index.unwrap_or(self.s.m.i32(0));
            if scalar_uint || halves {
                if let Some(place) = half {
                    self.half_views.insert(place);
                    self.half_accesses += 1;
                }
                let kind = if scalar_uint { 0x105 } else { 0x405 };
                let h = self.handle(site, src, false, (10 | u, kind))?;
                let i32t = self.s.t.i32;
                let ret = self.s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
                self.s.op(c, "bufferLoad.i32", Attr::ReadOnly, ret, 68, &[h, index, iu])
            } else {
                let h = self.handle(site, src, false, (10 | u, 0x409))?;
                self.s.op(
                    c,
                    "bufferLoad.f32",
                    Attr::ReadOnly,
                    self.s.t.res_ret,
                    68,
                    &[h, index, iu],
                )
            }
        } else {
            match index {
                Some(_) => return Err("a structured buffer of unknown stride"),
                None => {
                    let h = self.handle(site, src, false, (11 | u, 0))?;
                    if unaligned {
                        let Some(Operand::Vector { reg, .. }) = *data else {
                            return Err("a buffer result");
                        };
                        let words = self.unaligned_words(off, count, |l, at, n| l.raw_load_dwords(h, at, n, None));
                        for (k, x) in words.into_iter().enumerate() {
                            self.write(inst, Reg::V(reg + k as u8), x, guard);
                        }
                        return Ok(());
                    }
                    self.raw_load(h, off, count)
                }
            }
        };
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err("a buffer result");
        };
        if d16 {
            // Two f16 channels per VGPR (an odd last high half 0); moving
            // halves (`halves`), the 16 bits of each as they are, and so
            // the low 16 bits of each through an integer view the program
            // picks from the heap (see the stores above).
            let integer = if typed && !halves { self.integer_view(src)? } else { None };
            let k16 = self.s.m.i32(16);
            for k in 0..count.div_ceil(2) {
                let mut x = None;
                for ch in (2 * k..(2 * k + 2).min(count)).rev() {
                    let f = self.s.m.extract(c, r, ch);
                    let h = if halves {
                        let low = self.s.m.i32(0xffff);
                        self.s.m.bin(c, Bin::And, f, low)
                    } else {
                        // (narrowed toward zero, as image d16 data)
                        let h = self.f16_bits(f);
                        match integer {
                            Some((int, _)) => {
                                let bits = self.as_int(f);
                                let low = self.s.m.i32(0xffff);
                                let low = self.s.m.bin(c, Bin::And, bits, low);
                                self.s.m.select(c, int, low, h)
                            }
                            None => h,
                        }
                    };
                    x = Some(match x {
                        Some(hi) => {
                            let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                            self.s.m.bin(c, Bin::Or, h, hi)
                        }
                        None => h,
                    });
                }
                self.write(inst, Reg::V(reg + k as u8), x.expect("a channel"), guard);
            }
            return Ok(());
        }
        for k in 0..count {
            let x = self.s.m.extract(c, r, k);
            let x = if !typed || scalar_uint || halves { x } else { self.as_int(x) };
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
        Ok(())
    }

    fn export(&mut self, b: usize, i: usize) -> Result<(), Why> {
        let e = *self
            .exports
            .get(&(b, i))
            .ok_or("an export I/O raising did not see")?;
        // Two f16 values a register (channels 0-1, then 2-3): stored as the
        // 32-bit floats of the halves. A pixel's color exports are 32-bit
        // after the export patch.
        if e.compressed && !matches!(e.target, Target::Position(0) | Target::Param { .. }) {
            return Err("a compressed export");
        }
        let guard = self.guard(b, i)?;
        let mesh = self.s.mesh.is_some();
        let c = self.cur;
        if let Some(g) = guard
            && !mesh
        {
            // Also a pixel's export before its last one under the EXEC of the last one: the
            // lanes outside that EXEC are discarded, which the last one does as well (killed
            // lanes that went on with their quad, [`crate::structure::live_quad_sources`],
            // get to them).
            let before_done = || {
                (i + 1..self.x.p.blocks[b].insts.len()).any(|k| {
                    self.exports.get(&(b, k)).is_some_and(|d| d.done)
                        && self.x.st.guards[b][k] == self.x.st.guards[b][i]
                })
            };
            if !(self.s.pixel && (e.done || before_done())) {
                return Err("a conditional export");
            }
            let t = self.s.m.bool(true);
            let kill = self.s.m.bin(c, Bin::Xor, g, t);
            self.s
                .op(c, "discard", Attr::NoUnwind, self.s.t.void, 82, &[kill]);
        }
        if mesh && e.target == Target::Primitive {
            return self.emit_indices(e, guard);
        }
        let param_row = |usage: Usage, row: u8| match usage {
            // The 2020 compiler leaves a mesh program's first entry zeroed
            // (usage "position"): its row is the one no other entry names.
            Usage::Other(0) if mesh => self.unnamed_row(),
            _ => Some(row),
        };
        // (output element, channel) per exported channel; per-primitive
        // outputs are elements of `prims`.
        let mut stores = Vec::new();
        let primitive = matches!(e.target, Target::PrimitiveParam { .. });
        let outputs = if primitive {
            &self.s.prims
        } else {
            &self.s.outputs
        };
        // 16-bit vertex outputs: the halves each dword carries, as (output
        // element, channel, high half) per channel.
        let halves = match e.target {
            Target::Param { usage, row } => {
                param_row(usage, row).and_then(|r| self.half_outputs.get(&r).map(|&h| (r, h)))
            }
            _ => None,
        };
        if e.compressed && halves.is_some() {
            return Err("a compressed export of 16-bit outputs");
        }
        if let Some((row, (pack2, _))) = halves {
            let packs: Vec<(u8, Option<u8>)> = self
                .half_outputs
                .iter()
                .filter(|(_, h)| h.0)
                .map(|(&r, h)| (r, h.1))
                .collect();
            for ch in 0..4u8 {
                let Some(value) = e.values[usize::from(ch)] else {
                    continue;
                };
                for high in [false, true] {
                    let h = 2 * ch + u8::from(high);
                    let src = if pack2 {
                        packed_half(outputs, &packs, row, h)
                    } else {
                        (!high).then_some((row, ch))
                    };
                    let found = src.and_then(|(r, c)| {
                        outputs.iter().position(|o| {
                            o.row == Some(u32::from(r)) && c >= o.col && c < o.col + o.cols
                        })
                    });
                    if let Some(id) = found {
                        let col = src.expect("found").1 - outputs[id].col;
                        stores.push((id, col, value, Some(high)));
                    }
                }
            }
        }
        // A row the stage data names twice is split by interpolation: the console exports its
        // integer elements (read flat) to the later entry's parameter and the rest to the
        // earlier one's, each padding the other's columns. Whether this is the later one.
        let later = match (&self.x.native.io, &self.x.p.blocks[b].insts[i].fields) {
            (StageIo::Vs { outputs: entries, .. }, Fields::Exp { target, .. }) => {
                let param = target.wrapping_sub(32);
                let row = entries.iter().find(|o| o.param == param).map(|o| o.row);
                let mut named = entries.iter().filter(|o| Some(o.row) == row);
                match (named.next(), named.next()) {
                    (Some(first), Some(_)) => Some(first.param != param),
                    _ => None,
                }
            }
            _ => None,
        };
        for ch in 0..4u8 {
            let Some(value) = e.values[usize::from(ch)] else {
                continue;
            };
            if halves.is_some() {
                break;
            }
            let found = self.output_channel(e.target, ch)?;
            if let Some((id, col)) = found
                && later.is_none_or(|l| l != matches!(outputs[id].comp, 8..=10))
            {
                if e.compressed && outputs[id].comp != 9 {
                    return Err("a compressed export of an integer output");
                }
                stores.push((id, col, value, e.compressed.then_some(ch & 1 == 1)));
            }
        }
        fn elements<'l>(l: &'l mut Lower, primitive: bool) -> &'l mut Vec<SigElement> {
            if primitive {
                &mut l.s.prims
            } else {
                &mut l.s.outputs
            }
        }
        if stores
            .iter()
            .any(|s| s.3.is_none() && elements(self, primitive)[s.0].half)
        {
            return Err("a 16-bit output the stage data does not mark");
        }
        // A mesh lane writes its own vertex or primitive, where it exports.
        let at = if mesh {
            let flat = self.mesh_thread();
            let limit = if let Some(m) = self.s.mesh {
                if primitive {
                    m.max_primitives
                } else {
                    m.max_vertices
                }
            } else {
                0
            };
            let threads = self.s.threads.map(|t| t[0]).unwrap_or(u32::MAX);
            let mesh_guard = if limit > 0 && threads > limit {
                let lim = self.s.m.i32(limit);
                let in_bounds = self.s.m.cmp(self.cur, pred::IULT, flat, lim);
                match guard {
                    Some(g) => Some(self.s.m.bin(self.cur, Bin::And, g, in_bounds)),
                    None => Some(in_bounds),
                }
            } else {
                guard
            };
            self.begin_guarded(mesh_guard)
        } else {
            None
        };
        let (name, opcode) = match (mesh, primitive) {
            (false, _) => ("storeOutput", 5),
            (true, false) => ("storeVertexOutput", 171),
            (true, true) => ("storePrimitiveOutput", 172),
        };
        // A position channel the export leaves out has no defined value on
        // the console; DXIL wants every channel of SV_Position written:
        // (0, 0, 0, 1) for those, as Mesa exports a position never written.
        if e.target == Target::Position(0)
            && let Some(id) = self.s.outputs.iter().position(|o| o.kind == 3)
        {
            for ch in (0..4u8).filter(|&ch| e.values[usize::from(ch)].is_none()) {
                self.s.outputs[id].usage |= 1 << ch;
                let mut args = vec![
                    self.s.m.i32(id as u32),
                    self.s.m.i32(0),
                    self.s.m.i8(ch),
                    self.s.m.f32(if ch == 3 { 1f32.to_bits() } else { 0 }),
                ];
                if mesh {
                    args.push(self.mesh_thread());
                }
                let void = self.s.t.void;
                self.s.op(self.cur, &format!("{name}.f32"), Attr::NoUnwind, void, opcode, &args);
            }
        }
        for (id, col, value, half) in stores {
            let mut x = self.i32_of(value)?;
            if let Some(high) = half {
                // An f16 half, declared a 32-bit float on the host.
                let c = self.cur;
                if high {
                    let k16 = self.s.m.i32(16);
                    x = self.s.m.bin(c, Bin::LShr, x, k16);
                }
                let f32t = self.s.t.f32;
                let f = self
                    .s
                    .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x]);
                x = self.as_int(f);
            }
            let el = &mut elements(self, primitive)[id];
            el.usage |= 1 << col;
            let (suffix, x) = match el.comp {
                9 if half.is_some() => (".f32", self.as_float(x)),
                9 => {
                    let f = match self.floats.get(&value) {
                        Some(&f) => f,
                        None => self.as_float(x),
                    };
                    (".f32", f)
                }
                _ => (".i32", x),
            };
            let mut args = vec![
                self.s.m.i32(id as u32),
                self.s.m.i32(0),
                self.s.m.i8(col),
                x,
            ];
            if mesh {
                args.push(self.mesh_thread());
            }
            let void = self.s.t.void;
            self.s.op(
                self.cur,
                &format!("{name}{suffix}"),
                Attr::NoUnwind,
                void,
                opcode,
                &args,
            );
        }
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// The output element (of `prims` for a per-primitive parameter) and its column that
    /// channel `ch` of an export to `target` writes, if any.
    fn output_channel(&self, target: Target, ch: u8) -> Result<Option<(usize, u8)>, Why> {
        let mesh = self.s.mesh.is_some();
        let outputs = if matches!(target, Target::PrimitiveParam { .. }) { &self.s.prims } else { &self.s.outputs };
        let by_kind = |kind: u8| outputs.iter().position(|o| o.kind == kind);
        let param_row = |usage: Usage, row: u8| match usage {
            // The 2020 compiler leaves a mesh program's first entry zeroed
            // (usage "position"): its row is the one no other entry names.
            Usage::Other(0) if mesh => self.unnamed_row(),
            _ => Some(row),
        };
        Ok(match target {
            Target::Color(n) => color_element(outputs, &self.x.native.io, n).map(|id| (id, ch)),
            Target::Position(0) => by_kind(3).map(|id| (id, ch)),
            Target::Depth => match ch {
                0 => by_kind(17)
                    .or(by_kind(18))
                    .or(by_kind(19))
                    .map(|id| (id, 0)),
                1 => by_kind(20).map(|id| (id, 0)),
                2 => by_kind(14).map(|id| (id, 0)),
                _ => None,
            },
            Target::Param { usage, row } | Target::PrimitiveParam { usage, row } => {
                let row = param_row(usage, row);
                outputs
                    .iter()
                    .position(|o| {
                        row.is_some_and(|r| o.row == Some(u32::from(r)))
                            && ch >= o.col
                            && ch < o.col + o.cols
                    })
                    .map(|id| (id, ch - outputs[id].col))
            }
            Target::Null | Target::Unread => None,
            Target::Position(n @ 1..=3) => {
                // After pos0 the misc vector (point size, edge flag,
                // render target and viewport index), if on, then the
                // clip and cull distances, four a vector, in semantic
                // order (Mesa `ac_nir_export_position`).
                if outputs.iter().any(|o| matches!(o.kind, 4 | 5)) {
                    return Err("render-target or viewport index exports");
                }
                let mut dists: Vec<usize> = (0..outputs.len())
                    .filter(|&i| matches!(outputs[i].kind, 6 | 7))
                    .collect();
                dists.sort_by_key(|&i| (outputs[i].kind, outputs[i].index));
                let flat: Vec<(usize, u8)> = dists
                    .iter()
                    .flat_map(|&i| (0..outputs[i].cols).map(move |c| (i, c)))
                    .collect();
                let first = 1 + u8::from(self.misc_vector(flat.len()));
                // Channels past the distances the signature declares are
                // ones the clipper does not enable (`PA_CL_VS_OUT_CNTL`).
                n.checked_sub(first)
                    .and_then(|v| flat.get(usize::from(v) * 4 + usize::from(ch)).copied())
            }
            Target::Position(_) => return Err("clip, cull or point-size exports"),
            Target::Primitive => return Err("a primitive export"),
        })
    }

    /// Whether `pos1` is the misc vector, before the clip and cull
    /// distances (`distances` of them). A mesh program's
    /// `PA_CL_VS_OUT_CNTL` says (`VS_OUT_MISC_VEC_ENA`, bit 21); a vertex
    /// program's stage data does not carry it, so there it is when the
    /// program exports more position vectors after pos0 than its distances
    /// fill.
    fn misc_vector(&self, distances: usize) -> bool {
        if let StageIo::Ms(ms) = &self.x.native.io {
            return ms.clip_cntl >> 21 & 1 != 0;
        }
        let last = self
            .exports
            .values()
            .filter_map(|e| match e.target {
                Target::Position(n) => Some(usize::from(n)),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        last > distances.div_ceil(4)
    }

    /// Mesh: `exp prim` as the lane's primitive. Bit 31 culls it (all
    /// indices 0: no area).
    fn emit_indices(&mut self, e: &Export, guard: Option<V>) -> Result<(), Why> {
        let v = e.values[0].ok_or("a primitive export without its indices")?;
        let x = self.i32_of(v)?;
        let flat = self.mesh_thread();
        let guard = if let Some(mesh) = self.s.mesh {
            let threads = self.s.threads.map(|t| t[0]).unwrap_or(u32::MAX);
            if threads > mesh.max_primitives {
                let p = self.s.m.i32(mesh.max_primitives);
                let in_bounds = self.s.m.cmp(self.cur, pred::IULT, flat, p);
                match guard {
                    Some(g) => Some(self.s.m.bin(self.cur, Bin::And, g, in_bounds)),
                    None => Some(in_bounds),
                }
            } else {
                guard
            }
        } else {
            guard
        };
        let at = self.begin_guarded(guard);
        let c = self.cur;
        let z = self.s.m.i32(0);
        let mut culled = self.s.m.cmp(c, pred::SLT, x, z);
        // A primitive that names a vertex past the declared count, or one
        // no lane writes (lane n writes vertex n alone), is culled too: the
        // host would read a vertex nothing set, at any position.
        let written = self.s.mesh.map(|m| {
            m.max_vertices
                .min(self.s.threads.map_or(u32::MAX, |t| t[0]))
        });
        let mut indices = [z; 3];
        for (k, slot) in indices.iter_mut().enumerate() {
            let (shift, mask) = (self.s.m.i32(10 * k as u32), self.s.m.i32(CORNER_INDEX_MASK));
            let i = self.s.m.bin(c, Bin::LShr, x, shift);
            let i = self.s.m.bin(c, Bin::And, i, mask);
            if let Some(n) = written {
                let n = self.s.m.i32(n);
                let past = self.s.m.cmp(c, pred::IUGE, i, n);
                culled = self.s.m.bin(c, Bin::Or, culled, past);
            }
            *slot = i;
        }
        let mut args = vec![flat];
        for i in indices {
            args.push(self.s.m.select(c, culled, z, i));
        }
        let void = self.s.t.void;
        self.s
            .op(c, "emitIndices", Attr::NoUnwind, void, 169, &args);
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// The per-vertex arbitrary row no mesh output entry names but one
    /// (the 2020 compiler's zeroed entry).
    fn unnamed_row(&self) -> Option<u8> {
        let StageIo::Ms(ms) = &self.x.native.io else {
            return None;
        };
        let named = |r: u32| {
            ms.outputs
                .iter()
                .any(|o| o.param & 0x80 == 0 && o.usage != Usage::Other(0) && u32::from(o.row) == r)
        };
        let free: std::collections::BTreeSet<u32> = self
            .s
            .outputs
            .iter()
            .filter(|o| o.kind == 0)
            .filter_map(|o| o.row)
            .filter(|&r| !named(r))
            .collect();
        match free.into_iter().collect::<Vec<_>>()[..] {
            [r] => u8::try_from(r).ok(),
            _ => None,
        }
    }

    fn exit(&mut self, b: usize) -> Result<(), Stop> {
        let offset = self.x.p.blocks[b]
            .insts
            .last()
            .map_or(self.x.p.blocks[b].offset, |i| i.machine.offset);
        let term = match self.x.st.exits[b] {
            LaneExit::Jump(t) if self.counters.contains_key(&t) && self.rpo[t] <= self.rpo[b] => {
                let ok = self.count_iteration(t, pred::IULT);
                let abort = self.abort_block();
                Term::CondBr(ok, self.block[t].expect("reachable"), abort)
            }
            LaneExit::Jump(t) => {
                self.enter_loop(t, self.cur);
                Term::Br(self.block[t].expect("reachable"))
            }
            LaneExit::Branch {
                when,
                taken,
                not_taken,
            } => {
                // A negated condition branches the other way round.
                let (cond, taken, not_taken) = match self.x.st.bools.node(when) {
                    _ if self.x.st.wide.contains(&b) => {
                        let c = self.wave_wide(b, when).map_err(|w| unsupported(offset, w))?;
                        (c, taken, not_taken)
                    }
                    Some((atom, Bool::TRUE, Bool::FALSE)) => {
                        let a = self
                            .atom(atom, self.cur)
                            .map_err(|w| unsupported(offset, w))?;
                        (a, not_taken, taken)
                    }
                    _ => {
                        let c = self
                            .boolean(when, self.cur)
                            .map_err(|w| unsupported(offset, w))?;
                        (c, taken, not_taken)
                    }
                };
                // Behind a branch a stripped form left out, a wave with no lane left takes
                // the way out of the loop (`ir::ways`), whatever the branch tests. Only in
                // the loops of the region: one around the branch itself goes on.
                // (The branch whose region holds the loop, the innermost such around `b`: a
                // branch nested in the loop's body may hold the loop's test but not its
                // header, and a wave gone at the outer one is gone there too.)
                let way = self.ways.get(b).copied().flatten();
                let site = way.and_then(|w| {
                    (0..self.left.len())
                        .filter(|&k| self.left[k].region[b] && self.left[k].region[w.header])
                        .filter(|&k| self.rpo[self.left[k].block] != usize::MAX)
                        .max_by_key(|&k| self.rpo[self.left[k].block])
                });
                let g = match site {
                    Some(k) => self.gone_site(k).map_err(|w| unsupported(offset, w))?,
                    None => None,
                };
                // (a wave gone at an early-out ended there)
                let g = g.filter(|g| !g.ended || site.is_some_and(|k| self.alone(k)));
                let cond = match (way, site, g) {
                    (Some(way), Some(k), Some(g)) => {
                        // Each lane that was out of EXEC at the branch goes that way on
                        // its own where no one can tell (`alone`): a loop kept going by a
                        // mask ("no lane has found its end yet") has no end for a lane in
                        // no mask. Else the wave goes when it is gone.
                        let alone = self.alone(k);
                        // A way against the lane's own mask bit takes it into code whose
                        // masks count it in from then on: only where nothing reads masks
                        // but guards, and nothing follows the region.
                        if way.against && !(alone && self.left[k].ends) {
                            return Err(unsupported(offset, "a loop a lane outside its masks cannot leave by them"));
                        }
                        let out = if alone { g.leaves } else { g.gone };
                        // A scalar test: its SCC is then what sends the lane that way, for
                        // whatever else reads it (the path conditions of the blocks behind
                        // the branch say so of every lane that comes that way).
                        if let Some((Atom::Uniform(scc), lo, hi)) = self.x.st.bools.node(when)
                            && matches!((lo, hi), (Bool::FALSE, Bool::TRUE) | (Bool::TRUE, Bool::FALSE))
                            && self.def_block.get(&scc) == Some(&b)
                            && !self.phi_at.contains_key(&scc)
                            && let Some(&Val::Bit(x)) = self.vals.get(&scc)
                        {
                            // (`when` is the atom, or its opposite; `taken` here is where
                            // the lane goes when the lowered condition holds)
                            let set = (hi == Bool::TRUE) == (way.to == match self.x.st.exits[b] {
                                LaneExit::Branch { taken, .. } => taken,
                                _ => way.to,
                            });
                            let forced = self.s.m.bool(set);
                            let v = self.s.m.select(self.cur, out, forced, x);
                            self.vals.insert(scc, Val::Bit(v));
                        }
                        if way.to == taken {
                            self.s.m.bin(self.cur, Bin::Or, cond, out)
                        } else {
                            let t = self.s.m.bool(true);
                            let stay = self.s.m.bin(self.cur, Bin::Xor, out, t);
                            self.s.m.bin(self.cur, Bin::And, cond, stay)
                        }
                    }
                    _ => cond,
                };
                // A back edge is taken only below the iteration limit.
                let back =
                    |l: &Self, to: usize| l.counters.contains_key(&to) && l.rpo[to] <= l.rpo[b];
                // (No `xor` of a compare: a loop exit testing one hung the
                // AMD driver.)
                let cond = if back(self, taken) {
                    let ok = self.count_iteration(taken, pred::IULT);
                    self.s.m.bin(self.cur, Bin::And, cond, ok)
                } else if back(self, not_taken) {
                    let stop = self.count_iteration(not_taken, pred::IUGE);
                    self.s.m.bin(self.cur, Bin::Or, cond, stop)
                } else {
                    cond
                };
                // (No block of its own for an edge into a join: with the exits of a loop
                // that lanes leave at different passes so split, the AMD driver lost the
                // value each lane left with, `buffer_tests::two_searches`.)
                for to in [taken, not_taken] {
                    if !back(self, to) {
                        self.enter_loop(to, self.cur);
                    }
                }
                if !self.x.st.wide.contains(&b) {
                    self.note_presence(b, cond, taken, not_taken);
                }
                let (t, f) = (self.block[taken], self.block[not_taken]);
                Term::CondBr(cond, t.expect("reachable"), f.expect("reachable"))
            }
            LaneExit::End => {
                if self.s.pixel && !self.exported[b] && !self.has_done_export(b) {
                    // A lane leaving without its final export was killed.
                    let t = self.s.m.bool(true);
                    self.s
                        .op(self.cur, "discard", Attr::NoUnwind, self.s.t.void, 82, &[t]);
                }
                Term::Ret
            }
            LaneExit::Indirect => return Err(unsupported(offset, "an indirect jump")),
        };
        let _ = Exit::End;
        self.s.m.terminate(self.cur, term);
        Ok(())
    }

    /// A forward edge into loop header `to` (from DXIL block `via`) starts
    /// its count at 0.
    fn enter_loop(&mut self, to: usize, via: usize) {
        if let Some((_, incoming)) = self.counters.get_mut(&to) {
            let z = self.s.m.i32(0);
            incoming.push((z, via));
        }
    }

    /// A back edge to header `to`: the count goes up; the result compares it with
    /// [`LOOP_LIMIT`] by `p` (below: go on; at or above: stop).
    fn count_iteration(&mut self, to: usize, p: u8) -> V {
        let c = self.cur;
        let (phi, _) = self.counters[&to];
        let one = self.s.m.i32(1);
        let next = self.s.m.bin(c, Bin::Add, phi, one);
        // Per stage: a loop that never meets its
        // exit (a count read from a buffer the host has not got yet, say)
        // runs to the limit in every lane. A million iterations a pixel
        // hung the GPU for seconds a draw until Windows reset it
        // (PS_Textured_Eight).
        // shortcut: most pixel loops past 128 iterations or a vertex or mesh
        // loop past 256 is cut short. (They were 1,024 and 4,096: the
        // opening cutscene then lost the card 14-25 frames in, in a minimap
        // or shadow mesh draw; with every loop cut at 64 it ran 90 frames.
        // Raise them again once shaders stop reading data that is not there
        // yet.) A compute loop's limit is back at 65,536, where it was, a net
        // for data not mirrored: under it a title's loop runs in full.
        let limit = if self.s.pixel {
            self.pixel_loop
                .filter(|&(target, _)| {
                    // A backward branch can land on a mask restore that
                    // jumps to the actual loop header. The interpreter
                    // counts the branch, the translation counts the join.
                    let block = &self.x.p.blocks[to];
                    block.offset == target || block.preds.iter().any(|&b| {
                        self.rpo[b] >= self.rpo[to] && self.x.p.blocks[b].offset == target
                            && self.x.p.blocks[b].exit == crate::ir::Exit::Jump(to)
                    })
                })
                .map_or(LOOP_LIMIT[0], |(_, limit)| limit)
        } else if self.s.mesh.is_some() || self.s.threads.is_none() {
            LOOP_LIMIT[1]
        } else {
            LOOP_LIMIT[2]
        };
        let limit = self.s.m.i32(limit);
        let over = self.s.m.cmp(c, p, next, limit);
        self.counters
            .get_mut(&to)
            .expect("header")
            .1
            .push((next, self.cur));
        over
    }

    /// The block a lane stopped by [`LOOP_LIMIT`] leaves through.
    fn abort_block(&mut self) -> usize {
        if let Some(a) = self.abort {
            return a;
        }
        let a = self.s.m.new_block();
        if self.s.pixel {
            let t = self.s.m.bool(true);
            self.s
                .op(a, "discard", Attr::NoUnwind, self.s.t.void, 82, &[t]);
        }
        self.s.m.terminate(a, Term::Ret);
        self.abort = Some(a);
        a
    }

    /// The incoming edges (phi, predecessor index) over which a join's value can reach a
    /// read. A join that only another read join consumes is read too (else a value with no
    /// DXIL form reaching a read through two joins would become zero), but only over edges
    /// a lane can take on its way there: each step back adds the branch a lane took on that
    /// edge, and a contradiction (a lane that skipped an arm is not one that ran it) leaves
    /// the edge dead. A back edge forgets the branches (the loop redefines their
    /// conditions); so does a loop's exit, taken at the iteration limit too. A branch the
    /// whole wave takes together (`wide`), and the way out a wave with no lane left takes
    /// behind a branch a stripped form left out ([`Self::exit`]), say nothing of the lane's
    /// own condition. Fewer conditions are weaker, so keeping only the last few stays sound.
    /// (Between a join and the edge into the join that reads it, a lane crosses no back edge
    /// of a loop holding the first join, whose value dominates that edge, so a condition
    /// names the same values on both edges; the control flow is reducible.)
    fn live_edges(&self) -> HashSet<(Value, usize)> {
        let (p, st) = (self.x.p, self.x.st);
        let empty = ([(Bool::TRUE, false); MAX_KNOWN], 0usize);
        let mut work: Vec<(Value, ([(Bool, bool); MAX_KNOWN], usize))> =
            self.read_phis.iter().map(|&v| (v, empty)).collect();
        let mut live = HashSet::new();
        let mut walked = Walked::default();
        while let Some((v, (known, klen))) = work.pop() {
            let Some(&(b, i)) = self.phi_at.get(&v) else {
                continue;
            };
            // Known of fewer lanes than before: nothing new is live.
            if !walked.first(v, &known[..klen]) {
                continue;
            }
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                if self.tail[q].is_none() {
                    continue;
                }
                let mut next = empty;
                let way = self.ways.get(q).copied().flatten().is_some_and(|w| w.to == b);
                // Forward edges out of a block that is no loop's latch.
                if let LaneExit::Branch {
                    when,
                    taken,
                    not_taken,
                } = st.exits[q]
                    && taken != not_taken
                    && self.rpo[taken] > self.rpo[q]
                    && self.rpo[not_taken] > self.rpo[q]
                    && !st.wide.contains(&q)
                    && !way
                {
                    if klen < MAX_KNOWN {
                        next.0[..klen].copy_from_slice(&known[..klen]);
                        next.0[klen] = (when, taken == b);
                        next.1 = klen + 1;
                    } else {
                        next.0[..MAX_KNOWN - 1].copy_from_slice(&known[1..MAX_KNOWN]);
                        next.0[MAX_KNOWN - 1] = (when, taken == b);
                        next.1 = MAX_KNOWN;
                    }
                    if !st.bools.meet(&next.0[..next.1]) {
                        continue;
                    }
                } else if self.rpo[q] < self.rpo[b] {
                    next = (known, klen);
                }
                live.insert((v, n));
                let arg = p.blocks[b].phis[i].args[n];
                if self.phi_at.contains_key(&arg) {
                    work.push((arg, next));
                }
            }
        }
        live
    }

    fn fill_phis(&mut self) -> Result<(), Stop> {
        // What an edge brings to a join of one kind may ask for a join of another (a mask
        // joined with numbers comes as its ballot, which asks for the mask's own join), so
        // rounds until none is left without its edges.
        let mut zeroed = Vec::new();
        let mut marked = None;
        // Joins read with a missing incoming value: each found in this filling, not one
        // per lowering (a missing value goes on through a chain of joins).
        let mut missing = Vec::new();
        loop {
            match self.fill_round(&mut zeroed, &mut marked, &mut missing) {
                Ok(()) => {}
                Err(_) if !missing.is_empty() => return Err(Stop::RetryAll(missing)),
                Err(e) => return Err(e),
            }
            if self.pending_masks.is_empty()
                && self.made_phis.is_empty()
                && self.data_phis.is_empty()
                && self.free_phis.is_empty()
            {
                break;
            }
        }
        if !missing.is_empty() {
            return Err(Stop::RetryAll(missing));
        }
        // A join first read while the joins were filled (a mask's ballot, an SCC test): an
        // edge taken for dead may be live.
        if marked.is_some_and(|n| n != self.read_phis.len()) {
            let live = self.live_edges();
            if let Some(&(v, _, why)) = zeroed.iter().find(|z| live.contains(&(z.0, z.1))) {
                return Err(Stop::Retry(v, why));
            }
        }
        for (phi, incoming) in std::mem::take(&mut self.counters).into_values() {
            self.s.m.set_phi(phi, incoming);
        }
        Ok(())
    }

    /// One round of [`Self::fill_phis`]: the joins made so far get their edges. `zeroed`
    /// gathers the edges taken for dead (join, edge, what the value lacked), `marked` the
    /// number of read joins when the first round judged them.
    fn fill_round(
        &mut self,
        zeroed: &mut Vec<(Value, usize, Why)>,
        marked: &mut Option<usize>,
        missing: &mut Vec<(Value, Why)>,
    ) -> Result<(), Stop> {
        let p = self.x.p;
        // Lane-mask joins first (what an edge brings may ask for more joins,
        // of masks and of numbers): each edge's mask as the structure
        // tracked it, a constant or a scalar-built one included.
        let st = self.x.st;
        while let Some((v, b, i)) = self.pending_masks.pop() {
            let phi = &p.blocks[b].phis[i];
            let offset = p.blocks[b].offset;
            let args = st
                .phi_masks
                .get(&phi.value)
                .ok_or_else(|| unsupported(offset, "a lane-mask join of an untracked mask"))?;
            let mut incoming = Vec::new();
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                let Some(qb) = self.tail[q] else { continue };
                let mut x = self.boolean(args[n], qb).map_err(|w| unsupported(offset, w))?;
                // EXEC as a region hands it on behind a branch a stripped form left out:
                // without the lanes that were out of EXEC at the branch (it holds none of
                // them on the console, `settle_left`; here such a lane may have come by a
                // way the mask's path conditions do not describe).
                if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
                    && let Some(k) = self.inner[q]
                    && !self.left[k].region[b]
                    && let Some(g) = self.gone(q).map_err(|w| unsupported(offset, w))?
                {
                    x = self.s.m.bin(qb, Bin::And, x, g.stays);
                }
                incoming.push((x, qb));
            }
            self.s.m.set_phi(v, incoming);
        }
        for (m, b, i) in std::mem::take(&mut self.made_phis) {
            let phi = &p.blocks[b].phis[i];
            let mut incoming = Vec::new();
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                let Some(qb) = self.tail[q] else { continue };
                let x = self.made.get(&phi.args[n]).copied().ok_or_else(|| {
                    unsupported(p.blocks[b].offset, "a join of values made of scalars without a number")
                })?;
                incoming.push((x, qb));
            }
            self.s.m.set_phi(m, incoming);
        }
        // The edges over which a join is read ([`Self::live_edges`]); what the others bring
        // is never read.
        let live = if self.data_phis.is_empty() {
            HashSet::new()
        } else {
            self.live_edges()
        };
        marked.get_or_insert(self.read_phis.len());
        for (v, b, i) in std::mem::take(&mut self.data_phis) {
            let phi = &p.blocks[b].phis[i];
            let bit = phi.reg == Reg::Scc;
            // A join of numbers with dead registers (`dead`): the paths that bring those
            // never read the result, so they bring zero. Not for a join that is itself a
            // lane mask (a ballot gives that one as data).
            let st = self.x.st;
            let numbers = !bit
                && !st.masks.contains_key(&phi.value)
                && !st.highs.contains_key(&phi.value)
                && phi
                    .args
                    .iter()
                    .any(|a| matches!(self.vals.get(a), Some(Val::I32(_))));
            let mut incoming = Vec::new();
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                let Some(qb) = self.tail[q] else { continue };
                let arg = phi.args[n];
                let read = live.contains(&(phi.value, n));
                if read && !self.vals.contains_key(&arg) {
                    let _ = self.lazy_barycentric(arg);
                    // A root parameter nothing read before the join (user
                    // data is loaded on first use, in the entry block).
                    if !self.vals.contains_key(&arg)
                        && let Some(&(param, dword)) = self.params.get(&arg)
                    {
                        let val = self.user(param, dword);
                        self.vals.insert(arg, val);
                    }
                }
                let x = match (self.vals.get(&arg).copied(), bit) {
                    (Some(Val::I32(x)), false) | (Some(Val::Bit(x)), true) => x,
                    (Some(Val::Missing(_)) | None, false)
                        if numbers && self.dead(arg, &mut Vec::new()) =>
                    {
                        self.s.m.i32(0)
                    }
                    // A lane mask joined with numbers (a traversal that keeps its lanes' masks on
                    // a stack with its node numbers): the mask comes as the number it is, the
                    // ballot of its lanes where it is written.
                    (Some(Val::Missing(_)) | None, false)
                        if read
                            && self.mask_data == MaskData::Console
                            && (st.masks.contains_key(&arg) || st.highs.contains_key(&arg)) =>
                    {
                        match self.mask_dword(arg) {
                            Ok(x) => x,
                            Err(why) => return Err(Stop::Retry(phi.value, why)),
                        }
                    }
                    // SCC of a mask operation ("some lane is left") joined with a scalar test:
                    // the compiler branches around code that sets SCC and tests SCC after it,
                    // the skip bringing "no lane" along. As data it is "some lane of the wave
                    // has the bit" - right only if the wave took that skip together, as the
                    // console does: a lane that skipped alone would bring "some lane" where the
                    // console has the skipped code's SCC. So the branch must be one the wave
                    // takes together; else its region is named for `emit`'s retry to widen it.
                    (Some(Val::Missing(_)) | None, true)
                        if read
                            && self.mask_data == MaskData::Console
                            && st.scc_some.contains_key(&arg) =>
                    {
                        let per_lane = !st.wide.contains(&q)
                            && matches!(st.exits[q], LaneExit::Branch { when, .. }
                                if !st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_))));
                        if per_lane {
                            for &other in p.blocks[b].preds.iter().filter(|&&o| o != q) {
                                need(other);
                            }
                            return Err(Stop::Retry(phi.value, LANE_MASK));
                        }
                        match self.scc_some(arg) {
                            Ok(x) => x,
                            Err(why) => return Err(Stop::Retry(phi.value, why)),
                        }
                    }
                    (Some(Val::Bit(_)), false) if read => {
                        return Err(Stop::Retry(phi.value, "an SCC joined with SGPR values"));
                    }
                    (Some(Val::Missing(why)), _) if read => {
                        if !missing.iter().any(|&(v, _)| v == phi.value) {
                            missing.push((phi.value, why));
                        }
                        if bit { self.s.m.bool(false) } else { self.s.m.i32(0) }
                    }
                    _ if read => {
                        return Err(Stop::Retry(phi.value, "a join of mismatched values"));
                    }
                    (val, _) => {
                        zeroed.push((
                            phi.value,
                            n,
                            match (val, bit) {
                                (Some(Val::Missing(why)), _) => why,
                                (Some(Val::Bit(_)), false) => "an SCC joined with SGPR values",
                                _ => "a join of mismatched values",
                            },
                        ));
                        if bit {
                            self.s.m.bool(false)
                        } else {
                            self.s.m.i32(0)
                        }
                    }
                };
                incoming.push((x, qb));
            }
            self.s.m.set_phi(v, incoming);
        }
        for (v, b, i) in std::mem::take(&mut self.free_phis) {
            let phi = &p.blocks[b].phis[i];
            let mut incoming = Vec::new();
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                let Some(qb) = self.tail[q] else { continue };
                let Some(&x) = self.free.get(&phi.args[n]) else {
                    return Err(unsupported(p.blocks[b].offset, "a join of values made of scalars that did not lower"));
                };
                incoming.push((x, qb));
            }
            self.s.m.set_phi(v, incoming);
        }
        Ok(())
    }
}

/// The DXIL interpolation mode of a kind of barycentrics (none for the
/// pull model).
fn interp_mode(kind: Barycentric) -> Option<u8> {
    Some(match kind {
        Barycentric::PerspectiveCenter => 2,
        Barycentric::PerspectiveCentroid => 3,
        Barycentric::PerspectiveSample => 6,
        Barycentric::LinearCenter => 4,
        Barycentric::LinearCentroid => 5,
        Barycentric::LinearSample => 7,
        Barycentric::PerspectivePullModel => return None,
    })
}

fn operand_has_reg(op: Operand, r: Reg) -> bool {
    match (op, r) {
        (Operand::Vector { reg, dwords }, Reg::V(v)) => {
            v >= reg && v < reg.saturating_add(dwords)
        }
        (Operand::Scalar { code, dwords }, Reg::S(s)) => {
            s >= code && s < code.saturating_add(dwords)
        }
        _ => false,
    }
}

/// Whether `inst` is an `image_load`/`image_load_mip` (non-d16) whose
/// loaded channels are consumed exclusively as integer values.
///
/// Declaring integer textures (`R32_UINT`, `R16_UINT`, `R8_UINT`, ...) with
/// `ElementType::F32` (`0x409`) and `textureLoad.f32` compiles under Vulkan
/// (`vkd3d-proton`) to `OpTypeImage %float` + `OpImageFetch %v4float` against
/// a `VK_FORMAT_*_UINT` view (`VUID-vkCmdDraw-None-08611`), corrupting
/// integer texel reads such as local-light shadow masks and tiled light
/// grids. When every use of the loaded value(s) is integer-only (after
/// following type-neutral moves/selects/bitwise ops), lower the load with
/// `ElementType::U32` (`0x405`) and `textureLoad.i32` instead.
fn image_load_read_as_int(p: &Program, r: &Readers, inst: &Inst) -> bool {
    let Fields::Image {
        data: Operand::Vector { reg, .. },
        dmask,
        d16,
        ..
    } = &inst.fields
    else {
        return false;
    };
    if *d16 || !matches!(inst.name(), "image_load" | "image_load_mip") {
        return false;
    }
    let count = dmask.count_ones() as u8;
    if count == 0 {
        return false;
    }
    let mut seen = HashSet::new();
    let mut work = Vec::new();
    for k in 0..count {
        if let Some(v) = inst.write(Reg::V(reg + k))
            && seen.insert(v)
        {
            work.push(v);
        }
    }
    if work.is_empty() {
        return false;
    }
    let mut saw_int = false;
    while let Some(val) = work.pop() {
        for &phi in r.phis.get(&val).into_iter().flatten() {
            if seen.insert(phi) {
                work.push(phi);
            }
        }
        for &(b, i) in r.insts.get(&val).into_iter().flatten() {
            let u = &p.blocks[b].insts[i];
            let operands = crate::ir::operand_reads(p, u);
            let regs: Vec<Reg> = u
                .reads
                .iter()
                .filter(|rd| rd.1 == val && operands.contains(&rd.0))
                .map(|rd| rd.0)
                .collect();
            if regs.is_empty() {
                continue;
            }
            if is_type_neutral_passthrough(u, &regs) {
                for &(wr, w) in &u.writes {
                    if matches!(wr, Reg::V(_) | Reg::S(_)) && seen.insert(w) {
                        work.push(w);
                    }
                }
                continue;
            }
            if is_int_only_consumer(u, &regs) {
                saw_int = true;
                continue;
            }
            return false;
        }
    }
    saw_int
}

/// The `image_load`s and `image_load_mip`s of `p` the translation reads as integers
/// ([`image_load_read_as_int`]): their views must be of unsigned formats.
pub fn integer_image_loads(p: &Program) -> Vec<Site> {
    let readers = Readers::from_program(p);
    let mut out = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if image_load_read_as_int(p, &readers, inst) {
                out.push((b, i));
            }
        }
    }
    out
}

/// Whether `u` copies, selects, or applies type-neutral bitwise/lane-shuffle
/// ops to `regs` without implying either float or integer interpretation on its
/// own.
fn is_type_neutral_passthrough(u: &Inst, regs: &[Reg]) -> bool {
    let name = u.name();
    match &u.fields {
        Fields::Valu(v) => {
            if v.abs != 0 || v.neg != 0 || v.neg_hi != 0 || v.clamp || v.omod != 0 {
                return false;
            }
            if matches!(
                name,
                "v_readlane_b32" | "v_permlane16_b32" | "v_permlanex16_b32"
            ) {
                return v.src.first().is_some_and(|&s0| {
                    regs.iter().all(|&r| operand_has_reg(s0, r))
                }) && !v.src.iter().skip(1).any(|&s| {
                    regs.iter().any(|&r| operand_has_reg(s, r))
                });
            }
            matches!(
                name,
                "v_mov_b32"
                    | "v_cndmask_b32"
                    | "v_readfirstlane_b32"
                    | "v_and_b32"
                    | "v_or_b32"
                    | "v_xor_b32"
                    | "v_not_b32"
                    | "v_or3_b32"
                    | "v_xor3_b32"
                    | "v_and_or_b32"
                    | "v_bfi_b32"
            )
        }
        Fields::Sop { .. } => matches!(
            name,
            "s_mov_b32"
                | "s_cmov_b32"
                | "s_cselect_b32"
                | "s_and_b32"
                | "s_andn2_b32"
                | "s_or_b32"
                | "s_orn2_b32"
                | "s_xor_b32"
                | "s_xnor_b32"
                | "s_nand_b32"
                | "s_nor_b32"
                | "s_not_b32"
        ),
        Fields::Ds { addr, data, .. } => {
            matches!(name, "ds_swizzle_b32" | "ds_bpermute_b32")
                && regs.iter().all(|&r| {
                    data.iter().any(|&d| operand_has_reg(d, r))
                        && !addr.is_some_and(|a| operand_has_reg(a, r))
                })
        }
        _ => false,
    }
}

/// Whether `u` consumes `regs` unambiguously as integer data (integer ALU,
/// integer compare/convert, bit shift/extract, or memory address/coordinate).
fn is_int_only_consumer(u: &Inst, regs: &[Reg]) -> bool {
    let name = u.name();
    match &u.fields {
        Fields::Valu(v) => {
            if v.abs != 0 || v.neg != 0 || v.neg_hi != 0 || v.clamp || v.omod != 0 {
                return false;
            }
            if matches!(
                name,
                "v_readlane_b32" | "v_permlane16_b32" | "v_permlanex16_b32"
            ) {
                return v.src.iter().skip(1).any(|&s| {
                    regs.iter().all(|&r| operand_has_reg(s, r))
                }) && !v.src.first().is_some_and(|&s0| {
                    regs.iter().any(|&r| operand_has_reg(s0, r))
                });
            }
            const INT_SUFFIXES: &[&str] = &[
                "_u32", "_i32", "_u16", "_i16", "_u24", "_i24", "_u8", "_i8", "_u64", "_i64",
                "_ubyte0", "_ubyte1", "_ubyte2", "_ubyte3",
            ];
            if INT_SUFFIXES.iter().any(|s| name.ends_with(s)) {
                return true;
            }
            matches!(
                name,
                "v_lshlrev_b32"
                    | "v_lshlrev_b16"
                    | "v_lshlrev_b64"
                    | "v_lshrrev_b32"
                    | "v_lshrrev_b16"
                    | "v_lshrrev_b64"
                    | "v_lshl_or_b32"
                    | "v_bfm_b32"
                    | "v_bfrev_b32"
                    | "v_ffbl_b32"
                    | "v_bcnt_u32_b32"
                    | "v_alignbit_b32"
                    | "v_alignbyte_b32"
                    | "v_perm_b32"
            )
        }
        Fields::Sop { .. } => {
            const SOP_INT_SUFFIXES: &[&str] = &["_u32", "_i32", "_u64", "_i64"];
            if SOP_INT_SUFFIXES.iter().any(|s| name.ends_with(s)) {
                return true;
            }
            matches!(
                name,
                "s_lshl_b32"
                    | "s_lshr_b32"
                    | "s_lshl_b64"
                    | "s_lshr_b64"
                    | "s_bitcmp0_b32"
                    | "s_bitcmp1_b32"
                    | "s_bitset0_b32"
                    | "s_bitset1_b32"
                    | "s_ff0_i32_b32"
                    | "s_ff1_i32_b32"
                    | "s_bcnt0_i32_b32"
                    | "s_bcnt1_i32_b32"
                    | "s_flbit_i32_b32"
            )
        }
        Fields::Image {
            addr,
            data,
            rsrc,
            sampler,
            ..
        } => {
            (matches!(name, "image_load" | "image_load_mip" | "image_store")
                || name.starts_with("image_atomic_"))
                && regs.iter().all(|&r| {
                    addr.iter().any(|&a| operand_has_reg(a, r))
                        && !operand_has_reg(*data, r)
                        && !operand_has_reg(*rsrc, r)
                        && !sampler.is_some_and(|s| operand_has_reg(s, r))
                })
        }
        Fields::Buffer {
            addr,
            soffset,
            data,
            rsrc,
            ..
        } => regs.iter().all(|&r| {
            (operand_has_reg(*addr, r) || operand_has_reg(*soffset, r))
                && !data.is_some_and(|d| operand_has_reg(d, r))
                && !operand_has_reg(*rsrc, r)
        }),
        Fields::Ds { addr, data, .. } => regs.iter().all(|&r| {
            addr.is_some_and(|a| operand_has_reg(a, r))
                && !data.iter().any(|&d| operand_has_reg(d, r))
        }),
        Fields::Smem {
            soffset,
            base,
            data,
            ..
        } => regs.iter().all(|&r| {
            operand_has_reg(*soffset, r)
                && !operand_has_reg(*base, r)
                && !data.is_some_and(|d| operand_has_reg(d, r))
        }),
        Fields::Flat {
            addr,
            saddr,
            data,
            ..
        } => regs.iter().all(|&r| {
            (addr.is_some_and(|a| operand_has_reg(a, r))
                || saddr.is_some_and(|s| operand_has_reg(s, r)))
                && !data.is_some_and(|d| operand_has_reg(d, r))
        }),
        _ => false,
    }
}

fn record_selector(cmp: &Inst) -> Option<Value> {
    let Fields::Valu(v) = &cmp.fields else { return None };
    if cmp.name() != "v_cmp_eq_u32" || v.sdwa.is_some() || v.dpp.is_some() {
        return None;
    }
    let [Operand::Const(128..=192), Operand::Vector { reg, .. }, ..] = v.src.as_slice() else {
        return None;
    };
    cmp.read(Reg::V(*reg))
}

fn indexed_dword(load: &Inst) -> bool {
    load.name() == "buffer_load_dword"
        && matches!(load.fields, Fields::Buffer { idxen: true, offen: false, .. })
}

#[cfg(test)]
#[test]
fn record_selector_follows_the_unsigned_comparison_input() {
    // v25 selects successive channels through vcc, then gets overwritten.
    let code = [
        0xe03023b0u32, 0x800a1916, // buffer_load_dword v25, v22, s[40:43], 0 idxen offset:944
        0xbf8c3f70,                // s_waitcnt vmcnt(0)
        0x7d843280, 0x02347337,    // compare with 0 and select v55 or v57
        0x7d843281, 0x0234711a,    // compare with 1 and select v26 or v56
        0x7d843282, 0x02324926,    // compare with 2 and overwrite v25
        0x7c043280, 0xbf810000,    // v_cmp_eq_f32, s_endpgm
    ].into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
    let p = crate::ir::build(&code, false, 64).unwrap();
    let insts = &p.blocks[0].insts;
    let index = insts[0].write(Reg::V(25)).unwrap();
    assert!(indexed_dword(&insts[0]));
    let selectors = insts.iter().filter_map(record_selector).collect::<Vec<_>>();
    assert_eq!(selectors, [index; 3]);
}

#[cfg(test)]
#[test]
fn indexed_flag_compare_requires_a_direct_record_load() {
    // buffer_load_dword v21, v88, s[40:43], 0 idxen offset:48
    // s_waitcnt vmcnt(0); v_cmp_eq_f32 vcc_lo, 0, v21
    for (op, expected) in [(0xe0302030u32, true), (0xe0301030, false), (0xe0303030, false)] {
        let code = [op, 0x800a1558, 0xbf8c3f70, 0x7c042a80, 0xbf810000]
            .into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        let p = crate::ir::build(&code, false, 96).unwrap();
        let insts = &p.blocks[0].insts;
        let cmp = insts.iter().find(|i| i.name() == "v_cmp_eq_f32").unwrap();
        assert_eq!(cmp.read(Reg::V(21)), insts[0].write(Reg::V(21)));
        assert_eq!(indexed_dword(&insts[0]), expected);
        assert!(!indexed_dword(cmp));
    }
}

#[cfg(test)]
mod int_image_load_tests {
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }

    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25,
        ]
    }

    const fn s_load_dwordx8(dst: u8, base: u8) -> [u32; 2] {
        [
            0x3D << 26 | 0x03 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25,
        ]
    }

    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    const fn vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
        (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
        [
            0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
            (src2 as u32 & 0x1FF) << 18 | (src1 as u32 & 0x1FF) << 9 | (src0 as u32 & 0x1FF),
        ]
    }

    const fn s_cmp_eq_u32(src0: u8, src1: u8) -> u32 {
        0xBF00_0000 | 0x06 << 16 | (src1 as u32) << 8 | src0 as u32
    }

    const fn s_cbranch_scc0(rel_dwords: i16) -> u32 {
        0xBF80_0000 | 0x04 << 16 | (rel_dwords as u16) as u32
    }

    const fn image_load_2d(vdata: u8, vaddr: u8, srsrc: u8, dmask: u8) -> [u32; 2] {
        [
            0x3C << 26 | (dmask as u32 & 0xF) << 8 | 1 << 3,
            ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    const fn image_load_mip_2d(vdata: u8, vaddr: u8, srsrc: u8, dmask: u8) -> [u32; 2] {
        [
            0x3C << 26 | 1 << 18 | (dmask as u32 & 0xF) << 8 | 1 << 3,
            ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    fn emit_image_load_cs_with(load: [u32; 2], body: &[u32]) -> Vec<u8> {
        emit_image_load_cs_with_lds(load, body, 0)
    }

    fn emit_image_load_cs_with_lds(load: [u32; 2], body: &[u32], lds_blocks: u32) -> Vec<u8> {
        // s0..s3: root constants -> v1..v4 (v1,v2 = 2D coords, v3 = mip/aux, v4 = aux2)
        // s4: UAV output table -> s[8:11]
        // s6: SRV image table  -> s[16:23]
        let mut words = vec![s_mov_b32(5, 0x80), s_mov_b32(7, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(&s_load_dwordx8(16, 6));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, i as u16));
        }
        words.extend_from_slice(&load);
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 6,
                    slot: 2,
                },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 6,
                    slot: 2,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 7 << 1 | lds_blocks << 15,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("resource::track");
        let stage_io = io::raise(&p, &native).expect("io::raise");
        let lowered = super::lower(&super::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &stage_io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        lowered.dxil
    }

    fn emit_image_load_cs(body: &[u32]) -> Vec<u8> {
        emit_image_load_cs_with(image_load_2d(5, 1, 16, 1), body)
    }

    #[test]
    fn only_a_nonreturning_lds_or_with_constant_zero_is_discarded() {
        let atomics = |op: u32, src: u16| {
            // v6 is the LDS address, v7 the operand. The returning form
            // puts the old word in v0, which the harness stores.
            let body = [
                vop1(0x001, 6, 128),
                vop1(0x001, 7, src),
                0x36 << 26 | op << 18,
                7 << 8 | 6,
            ];
            let dxil = emit_image_load_cs_with_lds(image_load_2d(5, 1, 16, 1), &body, 1);
            crate::emit::census::census(&dxil).unwrap().lds_atomics
        };
        assert_eq!(atomics(0x0a, 128), 0); // ds_or_b32 with zero
        assert_eq!(atomics(0x0a, 129), 1); // with one
        assert_eq!(atomics(0x0a, 256 + 5), 1); // with a loaded word
        assert_eq!(atomics(0x2a, 128), 1); // ds_or_rtn_b32 with zero
        assert_eq!(atomics(0x09, 128), 1); // ds_and_b32 with zero
    }

    /// Calls `record` with the enclosing block's id, the code and the operands of
    /// every record of a DXIL bitcode stream produced by `emit::bitcode::Module`
    /// (unabbreviated LLVM 3.7 records).
    fn dxil_records(dxil: &[u8], mut record: impl FnMut(Option<u64>, u64, &[u64])) {
        // Bitcode begins at the `BC\xc0\xde` magic inside the DXIL part.
        let start = dxil
            .windows(4)
            .position(|w| w == b"BC\xc0\xde")
            .expect("BC magic in DXIL");
        let bc = &dxil[start + 4..];
        struct Bits<'a> {
            data: &'a [u8],
            pos: usize,
        }
        impl Bits<'_> {
            fn read(&mut self, n: usize) -> u64 {
                let mut v = 0u64;
                for i in 0..n {
                    let byte = self.data[self.pos / 8];
                    let bit = (byte >> (self.pos % 8)) & 1;
                    v |= u64::from(bit) << i;
                    self.pos += 1;
                }
                v
            }
            fn vbr(&mut self, width: usize) -> u64 {
                let mask = (1u64 << (width - 1)) - 1;
                let mut v = 0u64;
                let mut shift = 0;
                loop {
                    let chunk = self.read(width);
                    v |= (chunk & mask) << shift;
                    if chunk >> (width - 1) == 0 {
                        return v;
                    }
                    shift += width - 1;
                }
            }
            fn align32(&mut self) {
                let rem = self.pos % 32;
                if rem != 0 {
                    self.pos += 32 - rem;
                }
            }
        }
        let mut b = Bits { data: bc, pos: 0 };
        let mut stack: Vec<(u64, usize)> = Vec::new();
        while b.pos + 2 <= bc.len() * 8 {
            let width = stack.last().map_or(2, |s| s.1);
            let abbrev = b.read(width);
            match abbrev {
                0 => {
                    b.align32();
                    if stack.pop().is_none() {
                        break;
                    }
                }
                1 => {
                    let id = b.vbr(8);
                    let new_width = b.vbr(4) as usize;
                    b.align32();
                    let _len_words = b.read(32);
                    stack.push((id, new_width));
                }
                3 => {
                    let code = b.vbr(6);
                    let n = b.vbr(6) as usize;
                    let mut ops = Vec::with_capacity(n);
                    for _ in 0..n {
                        ops.push(b.vbr(6));
                    }
                    record(stack.last().map(|s| s.0), code, &ops);
                }
                _ => break,
            }
        }
    }

    /// Extract symbol and named-struct strings from a DXIL bitcode stream
    /// ([`dxil_records`]).
    pub(super) fn dxil_names(dxil: &[u8]) -> Vec<String> {
        let mut names = Vec::new();
        dxil_records(dxil, |blk, code, ops| {
            if blk == Some(14) && code == 1 && ops.len() > 1 {
                // VALUE_SYMTAB_BLOCK: [val_id, chars...]
                let s: String = ops[1..].iter().map(|&c| c as u8 as char).collect();
                names.push(s);
            } else if blk == Some(17) && code == 19 && !ops.is_empty() {
                // TYPE_BLOCK STRUCT_NAME: [chars...]
                let s: String = ops.iter().map(|&c| c as u8 as char).collect();
                names.push(s);
            }
        });
        names
    }

    /// The `and` instructions of the emitted function.
    fn dxil_ands(dxil: &[u8]) -> usize {
        let mut ands = 0;
        dxil_records(dxil, |blk, code, ops| {
            // FUNCTION_BLOCK INST_BINOP: [lhs, rhs, opcode(, flags)], opcode 10 = and
            if blk == Some(12) && code == 2 && ops.get(2) == Some(&10) {
                ands += 1;
            }
        });
        ands
    }

    /// A pixel program that writes its lane's own number to its target, as a
    /// console wave of 32 or of 64 lanes: the count of all lanes below this one
    /// in the wave's low half (`lo`), in its high half (`hi`), or in both, which
    /// is how the number of a lane of a 64-lane wave is taken.
    fn emit_lane_number_ps(wave64: bool, lo: bool, hi: bool) -> Vec<u8> {
        // (v_mbcnt_lo_u32_b32 v4, -1, 0;) (v_mbcnt_hi_u32_b32 v4, -1, 0 or v4;)
        // v_cvt_f32_u32 v4, v4; exp mrt0 v4, v4, v4, v4 done vm
        let mut words = Vec::new();
        if lo {
            words.extend_from_slice(&vop3(0x365, 4, 193, 128, 128));
        }
        if hi {
            words.extend_from_slice(&vop3(0x366, 4, 193, if lo { 256 + 4 } else { 128 }, 128));
        }
        words.extend_from_slice(&[vop1(0x006, 4, 256 + 4), 0xF800_180F, 0x0404_0404, S_ENDPGM]);
        lower_ps(&words, wave64).expect("lower")
    }

    /// The pixel program `words` (no inputs, no root parameters) lowered with one float
    /// target.
    fn lower_ps(words: &[u32], wave64: bool) -> Result<Vec<u8>, crate::ShaderError> {
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 0,
                db_shader_control: 0,
                patches: Vec::new(),
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("resource::track");
        let stage_io = io::raise(&p, &native).expect("io::raise");
        let target = super::SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let osg1 = crate::emit::container::signature(&[target], false);
        let bytes = crate::emit::container::build(&[(b"OSG1", &osg1)]);
        let c = crate::Container::parse(&bytes)?;
        Ok(crate::emit::emit(&c, &native, &p, &st, &stage_io, &res)?.dxil)
    }

    /// Past a kill the console goes on in whole-quad mode: EXEC is its EXEC before the kill
    /// under `s_wqm` of the live mask, which holds every lane that went on. So a lane there
    /// runs unguarded, and a branch on EXEC is one it takes: the skip below (`v5` is -1 only
    /// where `s3` was loaded) never reaches the test of `s3`, which on that way still holds a
    /// lane mask. The mirror, weapon-sight and alpha-clip programs test a word of a record
    /// so; with the skip not seen they stopped with "a constant lane mask" and fell back to
    /// killed lanes leaving at the kill.
    #[test]
    fn a_skip_on_exec_past_a_kill_keeps_a_stale_lane_mask_from_its_test() {
        let words = [
            0xBE82_037E, // 00 s_mov_b32 s2, exec_lo (the live mask)
            0xBE83_037E, // 04 s_mov_b32 s3, exec_lo
            vop3(0x365, 4, 193, 128, 128)[0], // 08 v_mbcnt_lo_u32_b32 v4, -1, 0
            vop3(0x365, 4, 193, 128, 128)[1],
            0x7DA4_0880, // 10 v_cmpx_eq_u32 exec_lo, 0, v4
            0x8A02_7E02, // 14 s_andn2_b32 s2, s2, exec_lo (the kill)
            0xBF84_0013, // 18 s_cbranch_scc0 0x68
            0xBE81_0902, // 1c s_wqm_b32 s1, s2
            0x877E_0103, // 20 s_and_b32 exec_lo, s3, s1
            vop1(0x001, 5, 128), // 24 v_mov_b32 v5, 0
            0xBF06_8028, // 28 s_cmp_eq_u32 s40, 0
            0xBF85_0002, // 2c s_cbranch_scc1 0x38
            0xBE83_0328, // 30 s_mov_b32 s3, s40
            vop1(0x001, 5, 193), // 34 v_mov_b32 v5, -1
            0x7D84_0AC1, // 38 v_cmp_eq_u32 vcc_lo, -1, v5
            0xBE80_076A, // 3c s_not_b32 s0, vcc_lo
            0x876A_007E, // 40 s_and_b32 vcc_lo, exec_lo, s0
            0xBF87_0005, // 44 s_cbranch_vccnz 0x5c
            0x8700_FF03, // 48 s_and_b32 s0, s3, 0x100000
            0x0010_0000,
            0xBF06_8000, // 50 s_cmp_eq_u32 s0, 0
            0xBF85_0001, // 54 s_cbranch_scc1 0x5c
            vop1(0x001, 5, 242), // 58 v_mov_b32 v5, 1.0
            0xBEFE_0302, // 5c s_mov_b32 exec_lo, s2
            0xF800_180F, // 60 exp mrt0 v5, v5, v5, v5 done vm
            0x0505_0505,
            S_ENDPGM, // 68
        ];
        lower_ps(&words, false).expect("translated with its killed lanes going on");
    }

    /// An SGPR above those a pixel wave starts with (its user SGPRs, the prim mask, the
    /// scratch offset) holds what the last wave left, and a branch on it where no path
    /// writes it is one no program depends on: it reads zero, as in compute, and the
    /// program translates (ped alpha-clip programs read such a register on a path that
    /// skips their loop, and fell back to killed lanes leaving at the kill).
    #[test]
    fn a_pixel_sgpr_above_the_initialized_ones_reads_zero() {
        // v_mov_b32 v4, 0.5; s_cmp_eq_u32 s40, 0; s_cbranch_scc1 1; v_mov_b32 v4, 1.0;
        // exp mrt0 v4, v4, v4, v4 done vm
        let words = [vop1(0x001, 4, 240), 0xBF06_8028, 0xBF85_0001, vop1(0x001, 4, 242)];
        let words = [&words[..], &[0xF800_180F, 0x0404_0404, S_ENDPGM]].concat();
        lower_ps(&words, false).expect("lowered");
    }

    /// A compute sample's quad reads a value where it was made, by the lanes that made it,
    /// where some lanes left between (577248728544d74b): threads 12 up leave before the
    /// coordinate is made, thread 1 after, and threads 0, 2 and 3 take thread 1's.
    #[test]
    fn a_quad_reads_a_value_where_its_lanes_made_it() {
        // v_cmpx_gt_u32 exec, 12, v0; s_cbranch_execz 0x18; v_cvt_f32_u32 v1, v0;
        // v_cmpx_ne_u32 exec, 1, v0; s_cbranch_execz 0x18; v_mov_b32 v2, v1; s_endpgm
        let words = [0x7DA8_008C, 0xBF88_0004, vop1(0x06, 1, 256), 0x7DAA_0081, 0xBF88_0001, vop1(0x01, 2, 257), S_ENDPGM];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 4).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let every = super::all_lane_blocks(&st).expect("lane regions");
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        for (n, b) in crate::ir::reverse_postorder(&p.blocks).into_iter().enumerate() {
            rpo[b] = n;
        }
        let at = |offset| p.blocks.iter().position(|b| b.offset == offset).expect("a block there");
        let (made, here) = (at(0x08), at(0x14));
        assert!(!every[made] && !every[here]);
        assert_eq!(super::quad_block(&p.blocks, &rpo, Some(&every), here, Some(made)), Some(made));
    }

    /// A copy of EXEC as a pixel program starts, before whole-quad mode adds the helper lanes,
    /// tells them apart past `s_wqm`: EXEC and not the copy is a quad's helper lanes, which
    /// 909d7b7af414d9e0 PS_DeferredTextured counts in each quad to choose between sums over
    /// the quad and its own lane's values. Its lane bit is `!IsHelperLane()`, not every lane.
    #[test]
    fn the_lanes_whole_quad_mode_adds_are_the_helper_lanes() {
        let words = [
            0xBE82_037E, // 00 s_mov_b32 s2, exec_lo
            0xBEFE_097E, // 04 s_wqm_b32 exec_lo, exec_lo
            0x8A00_027E, // 08 s_andn2_b32 s0, exec_lo, s2 (the helper lanes)
            0xBEEA_0300, // 0c s_mov_b32 vcc_lo, s0
            vop1(0x001, 6, 242), // 10 v_mov_b32 v6, 1.0
            0x020A_0C80, // 14 v_cndmask_b32 v5, 0, v6, vcc_lo
            0xF800_180F, // 18 exp mrt0 v5, v5, v5, v5 done vm
            0x0505_0505,
            S_ENDPGM, // 20
        ];
        let names = dxil_names(&lower_ps(&words, false).expect("lowered"));
        assert!(names.iter().any(|n| n == "dx.op.isHelperLane.i1"), "{names:?}");
    }

    /// A branch on a compare of what tells the helper lanes apart is the wave's: the console
    /// wave goes the way of its lanes with the bit set if any has it, so here, with some
    /// helper lane in the wave, every lane skips the write of 0.5 (909d7b7af414d9e0 takes
    /// per-lane values for every quad of a wave with one quad short of pixels, and sums
    /// across each quad only where none is). Not each lane its own way. (A wave32 program's
    /// wave is its half of the host's: a ballot's word, by the lane's half.)
    #[test]
    fn a_branch_on_what_tells_the_helper_lanes_apart_is_the_waves() {
        let words = [
            0xBE82_037E, // 00 s_mov_b32 s2, exec_lo
            0xBEFE_097E, // 04 s_wqm_b32 exec_lo, exec_lo
            0x8A00_027E, // 08 s_andn2_b32 s0, exec_lo, s2 (the helper lanes)
            0xBEEA_0300, // 0c s_mov_b32 vcc_lo, s0
            vop1(0x001, 6, 242), // 10 v_mov_b32 v6, 1.0
            0x020A_0C80, // 14 v_cndmask_b32 v5, 0, v6, vcc_lo
            0x7D8A_0A80, // 18 v_cmp_ne_u32 vcc_lo, 0, v5
            0xBF87_0001, // 1c s_cbranch_vccnz 0x24
            vop1(0x001, 5, 240), // 20 v_mov_b32 v5, 0.5
            0xF800_180F, // 24 exp mrt0 v5, v5, v5, v5 done vm
            0x0505_0505,
            S_ENDPGM, // 2c
        ];
        let names = dxil_names(&lower_ps(&words, false).expect("lowered"));
        assert!(["dx.op.waveActiveBallot", "dx.op.waveGetLaneIndex"].iter().all(|w| names.iter().any(|n| n == w)), "{names:?}");
    }

    /// A wave32 pixel program's lane mask read as a number is its half of a host wave of 64
    /// (AMD's pixel waves hold two console waves): the ballot's word by the lane's half, not
    /// the low word in every lane, which gave lanes 32 to 63 the other half's lanes.
    #[test]
    fn a_wave32_pixel_programs_lane_mask_is_its_half_of_the_host_wave() {
        let words = [
            0xBE84_0F7E, // 00 s_bcnt1_i32_b32 s4, exec_lo
            vop1(0x001, 5, 4), // 04 v_mov_b32 v5, s4
            0xF800_180F, // 08 exp mrt0 v5, v5, v5, v5 done vm
            0x0505_0505,
            S_ENDPGM, // 10
        ];
        let names = dxil_names(&lower_ps(&words, false).expect("lowered"));
        assert!(["dx.op.waveActiveBallot", "dx.op.waveGetLaneIndex"].iter().all(|w| names.iter().any(|n| n == w)), "{names:?}");
    }

    /// A wave32 pixel program's first-lane read is its half's of a host wave of 64: the
    /// upper half's first lane is read apart, not the host wave's first lane, which gave
    /// lanes 32 to 63 the other console wave's value (a light loop's bits, a light's index).
    #[test]
    fn a_wave32_pixel_programs_first_lane_is_its_half_of_the_host_wave() {
        let words = [
            vop3(0x365, 4, 193, 128, 128)[0], // 00 v_mbcnt_lo_u32_b32 v4, -1, 0
            vop3(0x365, 4, 193, 128, 128)[1],
            vop1(0x002, 4, 256 + 4), // 08 v_readfirstlane_b32 s4, v4
            vop1(0x001, 5, 4), // 0c v_mov_b32 v5, s4
            0xF800_180F, // 10 exp mrt0 v5, v5, v5, v5 done vm
            0x0505_0505,
            S_ENDPGM, // 18
        ];
        let names = dxil_names(&lower_ps(&words, false).expect("lowered"));
        assert!(["dx.op.waveActiveBallot", "dx.op.waveReadLaneAt.i32"].iter().all(|w| names.iter().any(|n| n == w)), "{names:?}");
    }

    /// Past a kill the lanes of a quad with a live lane go on and the others leave: whether
    /// the quad has one is two quad exchanges of the lanes' own bits (across x, then across
    /// y), not a read of each of its four lanes.
    #[test]
    fn a_quads_live_lane_is_found_with_two_quad_exchanges() {
        let words = [
            0xBE82_037E, // 00 s_mov_b32 s2, exec_lo (the live mask)
            0xBE83_037E, // 04 s_mov_b32 s3, exec_lo
            vop3(0x365, 4, 193, 128, 128)[0], // 08 v_mbcnt_lo_u32_b32 v4, -1, 0
            vop3(0x365, 4, 193, 128, 128)[1],
            0x7DA4_0880, // 10 v_cmpx_eq_u32 exec_lo, 0, v4
            0x8A02_7E02, // 14 s_andn2_b32 s2, s2, exec_lo (the kill)
            0xBF84_0005, // 18 s_cbranch_scc0 0x30
            0xBE81_0902, // 1c s_wqm_b32 s1, s2
            0x877E_0103, // 20 s_and_b32 exec_lo, s3, s1
            vop1(0x001, 5, 242), // 24 v_mov_b32 v5, 1.0
            0xF800_180F, // 28 exp mrt0 v5, v5, v5, v5 done vm
            0x0505_0505,
            S_ENDPGM, // 30
        ];
        let names = dxil_names(&lower_ps(&words, false).expect("lowered"));
        assert!(names.iter().any(|n| n == "dx.op.quadOp.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.quadReadLaneAt.i32"), "{names:?}");
    }

    #[test]
    fn a_swizzle_after_a_kill_checks_which_neighbors_took_the_branch() {
        let words = [
            0xBE82_037E, // 00 s_mov_b32 s2, exec_lo (the live mask)
            0xBE83_037E, // 04 s_mov_b32 s3, exec_lo
            vop3(0x365, 4, 193, 128, 128)[0], // 08 v_mbcnt_lo_u32_b32 v4, -1, 0
            vop3(0x365, 4, 193, 128, 128)[1],
            0x7DA4_0880, // 10 v_cmpx_eq_u32 exec_lo, 0, v4
            0x8A02_7E02, // 14 s_andn2_b32 s2, s2, exec_lo (the kill)
            0xBF84_000A, // 18 s_cbranch_scc0 0x44
            0xBE81_0902, // 1c s_wqm_b32 s1, s2
            0x877E_0103, // 20 s_and_b32 exec_lo, s3, s1
            vop1(0x001, 5, 242), // 24 v_mov_b32 v5, 1.0
            0x7DAA_0881, // 28 v_cmpx_ne_u32 exec_lo, 1, v4
            0xBF88_0002, // 2c s_cbranch_execz 0x38
            0xD8D4_80B1, 0x0500_0004, // 30 ds_swizzle_b32 v5, v4 across x
            0xBEFE_0302, // 38 s_mov_b32 exec_lo, s2
            0xF800_180F, 0x0505_0505, // 3c exp mrt0 v5, v5, v5, v5 done vm
            S_ENDPGM, // 44
        ];
        let names = dxil_names(&lower_ps(&words, false).expect("lowered"));
        // The exchange itself uses quadOp. Only the branch mask reads
        // individual quad positions.
        assert!(names.iter().any(|n| n == "dx.op.quadReadLaneAt.i32"), "{names:?}");
    }

    #[test]
    fn wave32_pixel_lane_number_stays_in_the_console_wave() {
        // A pixel program cannot declare its wave size, and the host may run a
        // wave32 one in waves of 64 lanes (RADV does). Its lane's own number,
        // `v_mbcnt_lo_u32_b32 vN, -1, x`, is 0 to 31 on the console, so the host
        // lane is masked to the console's wave: one `and` more than the same
        // program as wave64, whose lanes count to 63. Without it lanes 32 to 63
        // all get 32, and glass that dithers by lane number shows bands.
        let ands = |wave64, lo, hi| dxil_ands(&emit_lane_number_ps(wave64, lo, hi));
        let (wave32, wave64) = (ands(false, true, false), ands(true, true, false));
        // For `lo`, `v_mbcnt_lo_u32_b32 -1, x` takes the lane directly (wave32)
        // or `UMin(lane, 32)` (wave64): wave32 masks `lane & 31` (one `and` more).
        assert_eq!(wave32, wave64 + 1, "`and`s, low half: wave32 {wave32}, wave64 {wave64}");
        // `v_mbcnt_hi_u32_b32 vN, -1, x` counts the lanes below from lane 32 on.
        // It takes the same lane, so in a wave32 program it is masked too (one
        // `and` more): no lane of the console's wave is past 31, and it adds
        // nothing, where the host's lanes 32 to 63 would have added 0 to 31.
        let (wave32, wave64) = (ands(false, false, true), ands(true, false, true));
        assert_eq!(wave32, wave64 + 1, "`and`s, high half: wave32 {wave32}, wave64 {wave64}");
        // The pair, low half then high half added to it, is how a 64-lane wave's
        // lane number is taken. Both instructions use the one masked lane: one
        // `and` more for the two of them.
        let (wave32, wave64) = (ands(false, true, true), ands(true, true, true));
        assert_eq!(wave32, wave64 + 1, "`and`s, the pair: wave32 {wave32}, wave64 {wave64}");
    }

    #[test]
    fn int_image_load_emits_texture_load_i32() {
        // v_cvt_f32_u32 v0, v5
        let names = dxil_names(&emit_image_load_cs(&[vop1(0x006, 0, 256 + 5)]));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
        assert!(names.iter().any(|n| n == "dx.types.ResRet.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
    }

    #[test]
    fn int_image_load_signed_cvt_emits_texture_load_i32() {
        // v_cvt_f32_i32 v0, v5
        let names = dxil_names(&emit_image_load_cs(&[vop1(0x005, 0, 256 + 5)]));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
    }

    #[test]
    fn int_image_load_mip_emits_texture_load_i32() {
        // image_load_mip v5, v[1:3], s[16:23] dmask:0x1; v_cvt_f32_u32 v0, v5
        let names = dxil_names(&emit_image_load_cs_with(
            image_load_mip_2d(5, 1, 16, 1),
            &[vop1(0x006, 0, 256 + 5)],
        ));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
    }

    #[test]
    fn int_image_load_sparse_dmask_emits_texture_load_i32() {
        // image_load v[5:6], v[1:2], s[16:23] dmask:0xA (G, A); v_add_nc_u32 v0, v5, v6
        let names = dxil_names(&emit_image_load_cs_with(
            image_load_2d(5, 1, 16, 0xA),
            &[vop2(0x25, 0, 6, 256 + 5)],
        ));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
    }

    #[test]
    fn int_image_load_through_bitwise_mask_emits_texture_load_i32() {
        // v_and_b32 v6, 0xff, v5 (literal); v_cvt_f32_u32 v0, v6
        let names = dxil_names(&emit_image_load_cs(&[
            vop2(0x1b, 6, 5, 255),
            0xff,
            vop1(0x006, 0, 256 + 6),
        ]));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
    }

    #[test]
    fn lane_batch_slots_require_repeated_broadcasts_from_a_fixed_lane() {
        let slots = |lanes: &[u16]| {
            let mut words = Vec::new();
            for (i, &lane) in lanes.iter().enumerate() {
                // A normal vector write keeps this VGPR out of scalar spill recovery.
                words.push(vop1(0x001, i as u8, 256 + 63));
                words.extend(vop3(0x360, i as u8, 256 + i as u16, lane, 0));
            }
            words.push(S_ENDPGM);
            let code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            super::lane_batch_slots(&ir::build(&code, true, 64).unwrap())
        };
        assert_eq!(slots(&[128; 7]), None);
        assert_eq!(slots(&[128, 129, 128, 129, 128, 129, 128, 129]), None);
        assert_eq!(slots(&[64; 8]), None);
        assert_eq!(slots(&[129; 8]), Some(8));
        assert_eq!(slots(&[128; 40]), Some(32));
    }

    #[test]
    fn int_image_load_through_permlanex16_wave_or_emits_texture_load_i32() {
        // Matches deferred PBR 3D light-grid bitmask reduction:
        // v_or_b32 v6, v5, v3; v_permlanex16_b32 v7, v6, 0, 0;
        // v_or_b32 v6, v7, v6; v_readlane_b32 s2, v6, 0;
        // s_cmp_eq_u32 s2, 0; v_cvt_f32_u32 v0, s2
        let mut body = vec![vop2(0x1c, 6, 3, 256 + 5)];
        body.extend_from_slice(&vop3(0x378, 7, 256 + 6, 128, 128));
        body.push(vop2(0x1c, 6, 6, 256 + 7));
        body.extend_from_slice(&vop3(0x360, 2, 256 + 6, 128, 0));
        body.push(s_cmp_eq_u32(2, 128));
        body.push(vop1(0x006, 0, 2));
        let names = dxil_names(&emit_image_load_cs(&body));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
    }

    #[test]
    fn int_image_load_through_branch_phi_emits_texture_load_i32() {
        // s_cmp_eq_u32 s0, 0; s_cbranch_scc0 +1; v_mov_b32 v5, v3;
        // (phi on v5) -> v_cvt_f32_u32 v0, v5
        let names = dxil_names(&emit_image_load_cs(&[
            s_cmp_eq_u32(0, 128),
            s_cbranch_scc0(1),
            vop1(0x001, 5, 256 + 3),
            vop1(0x006, 0, 256 + 5),
        ]));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
    }

    #[test]
    fn float_image_load_stays_texture_load_f32() {
        // v_add_f32 v0, v5, v3
        let names = dxil_names(&emit_image_load_cs(&[vop2(0x03, 0, 3, 256 + 5)]));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
    }

    #[test]
    fn float_abs_bit_hack_stays_texture_load_f32() {
        // v_and_b32 v6, 0x7fffffff, v5; v_add_f32 v0, v6, v3
        let names = dxil_names(&emit_image_load_cs(&[
            vop2(0x1b, 6, 5, 255),
            0x7fff_ffff,
            vop2(0x03, 0, 3, 256 + 6),
        ]));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
    }

    #[test]
    fn float_bfi_and_or_sign_ops_stay_texture_load_f32() {
        // copysign idiom: v_bfi_b32 v6, 0x7fffffff, v5, v3; v_add_f32 v0, v6, v4
        let mut bfi_body = Vec::new();
        bfi_body.extend_from_slice(&vop3(0x14a, 6, 255, 256 + 5, 256 + 3));
        bfi_body.push(0x7fff_ffff);
        bfi_body.push(vop2(0x03, 0, 4, 256 + 6));
        let names = dxil_names(&emit_image_load_cs(&bfi_body));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");

        // sign-bit injection: v_and_or_b32 v6, v5, 0x7fffffff, v3; v_add_f32 v0, v6, v4
        let mut and_or_body = Vec::new();
        and_or_body.extend_from_slice(&vop3(0x371, 6, 256 + 5, 255, 256 + 3));
        and_or_body.push(0x7fff_ffff);
        and_or_body.push(vop2(0x03, 0, 4, 256 + 6));
        let names = dxil_names(&emit_image_load_cs(&and_or_body));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
    }

    #[test]
    fn mixed_shift_and_float_stays_texture_load_f32() {
        // v_lshrrev_b32 v6, 16, v5; v_add_f32 v0, v5, v6
        let names = dxil_names(&emit_image_load_cs(&[
            vop2(0x16, 6, 5, 128 + 16),
            vop2(0x03, 0, 6, 256 + 5),
        ]));
        assert!(names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
        assert!(!names.iter().any(|n| n == "dx.op.textureLoad.i32"), "{names:?}");
    }
}

#[cfg(test)]
mod walked_tests {
    use super::{MAX_KNOWN, Walked};
    use crate::ir::Value;
    use std::collections::HashMap;

    /// A small xorshift generator: the same walks on every run.
    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// [`Walked`] answers as the lists it replaced: a walk is old when every condition of a
    /// list walked from its join before is among its own, repeats and order aside.
    #[test]
    fn walked_is_the_subset_test_of_every_list_kept() {
        let mut state = 0x2545_F491_4F6C_DD1D;
        let mut walked = Walked::default();
        let mut lists: HashMap<Value, Vec<Vec<(u32, bool)>>> = HashMap::new();
        let (mut new, mut old) = (0, 0);
        for _ in 0..20_000 {
            let v = Value(next(&mut state) as u32 % 64);
            // (now and then no condition at all, which every later walk from the join is under)
            let r = next(&mut state) as usize;
            let len = if r.is_multiple_of(64) { 0 } else { 1 + r % MAX_KNOWN };
            let known: Vec<(u32, bool)> = (0..len)
                .map(|_| {
                    let r = next(&mut state);
                    (r as u32 % 8, r >> 32 & 1 != 0)
                })
                .collect();
            let done = lists.entry(v).or_default();
            let expected = !done.iter().any(|d| d.iter().all(|c| known.contains(c)));
            if expected {
                done.push(known.clone());
                new += 1;
            } else {
                old += 1;
            }
            assert_eq!(walked.first(v, &known), expected, "{v:?} {known:?}");
        }
        // (both answers came up often)
        assert!(new > 100 && old > 100, "{new} new, {old} old");
    }

    #[test]
    fn walked_takes_a_set() {
        let mut walked = Walked::default();
        assert!(walked.first(Value(1), &[(3, true), (1, false)]));
        // the same conditions in another order, and with a repeat: walked
        assert!(!walked.first(Value(1), &[(1, false), (3, true), (1, false)]));
        // more conditions (fewer lanes): walked; another join: not
        assert!(!walked.first(Value(1), &[(1, false), (2, true), (3, true)]));
        assert!(walked.first(Value(2), &[(1, false), (3, true)]));
        // fewer conditions (more lanes): new, and then it covers what it is part of
        assert!(walked.first(Value(1), &[(3, true)]));
        assert!(!walked.first(Value(1), &[(3, true), (0, true)]));
        // no condition: new once, then every walk from that join is old
        assert!(walked.first(Value(1), &[]));
        assert!(!walked.first(Value(1), &[(0, false)]));
    }
}

#[cfg(all(test, target_os = "windows"))]
mod native_alu_gpu_tests {
    use super::int_image_load_tests::dxil_names;
    use crate::emit::buffer_tests::gpu::{
        build_valu_cs, d3d12_cases::run_dwords_cases, sgpr, vgpr, vop1, vop2, vop3,
    };

    const fn sop2(op: u32, sdst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | (op << 23) | ((sdst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
    }

    fn bfe_ref(a: u32, off: u32, width: u32, signed: bool) -> u32 {
        let off = off & 31;
        if width == 0 {
            return 0;
        }
        if width >= 32 {
            return if signed {
                ((a as i32) >> off) as u32
            } else {
                a >> off
            };
        }
        let shifted = if signed {
            ((a as i32) >> off) as u32
        } else {
            a >> off
        };
        let mask = (1u32 << width) - 1;
        let v = shifted & mask;
        if signed && (v >> (width - 1)) & 1 != 0 {
            v | !mask
        } else {
            v
        }
    }

    #[test]
    fn native_dxil_bfe_matches_rdna2_on_gpu() {
        let cases: &[[u32; 4]] = &[
            [0x8765_4321, 0, 0, 0],
            [0x8765_4321, 4, 8, 0],
            [0x8765_4321, 28, 4, 0],
            [0x8765_4321, 31, 1, 0],
            [0x8765_4321, 24, 16, 0],
            [0x7654_3210, 24, 16, 0],
            [0xFFFF_0000, 15, 4, 0],
            [0x8000_0001, 31, 31, 0],
            [0xDEAD_BEEF, 35, 36, 0], // off&31=3, w&31=4
            [0xDEAD_BEEF, 0, 32, 0],  // w&31=0 -> 0 for v_bfe
        ];
        for (op, signed) in [(0x148u16, false), (0x149u16, true)] {
            let shader = build_valu_cs(&vop3(op, 0, vgpr(1), vgpr(2), vgpr(3)));
            let names = dxil_names(&shader.dxil);
            assert!(names.iter().any(|n| n == "dx.op.tertiary.i32"), "{names:?}");
            run_dwords_cases(&shader, cases, 1, |backend, i, got| {
                let [a, off, w, _] = cases[i];
                let want = bfe_ref(a, off, w & 31, signed);
                assert_eq!(
                    got[0], want,
                    "{backend} v_bfe(signed={signed}) a={a:#x} off={off} w={w}"
                );
            });
        }
        // s_bfe_u32 / s_bfe_i32: dynamic src1 (including width >= 32) and constant src1.
        let s_cases: &[[u32; 4]] = &[
            [0x8765_4321, 0x0000_0004, 0, 0], // w=0, off=4
            [0x8765_4321, 0x0008_0004, 0, 0], // w=8, off=4
            [0x8765_4321, 0x0020_0004, 0, 0], // w=32, off=4 -> a >> 4
            [0x8765_4321, 0x0040_001F, 0, 0], // w=64, off=31 -> a >> 31
            [0x7654_3210, 0x0020_0004, 0, 0], // w=32, off=4, positive
        ];
        for (op, signed) in [(0x27u32, false), (0x28u32, true)] {
            let body = [
                vop1(0x02, 12, vgpr(1)),
                vop1(0x02, 13, vgpr(2)),
                sop2(op, 14, 12, 13),
                vop1(0x01, 0, sgpr(14)),
            ];
            let shader = build_valu_cs(&body);
            let names = dxil_names(&shader.dxil);
            assert!(names.iter().any(|n| n == "dx.op.tertiary.i32"), "{names:?}");
            run_dwords_cases(&shader, s_cases, 1, |backend, i, got| {
                let [a, b, _, _] = s_cases[i];
                let want = bfe_ref(a, b & 31, (b >> 16) & 0x7F, signed);
                assert_eq!(got[0], want, "{backend} s_bfe dyn signed={signed} b={b:#x}");
            });
            // Constant src1 with width < 32 and width >= 32
            for &ctrl in &[0x0008_0004u32, 0x0020_0004] {
                let body = [
                    vop1(0x02, 12, vgpr(1)),
                    sop2(op, 14, 12, 0xFF),
                    ctrl,
                    vop1(0x01, 0, sgpr(14)),
                ];
                let shader = build_valu_cs(&body);
                run_dwords_cases(&shader, &[[0x8765_4321, 0, 0, 0]], 1, |backend, _, got| {
                    let want = bfe_ref(0x8765_4321, ctrl & 31, (ctrl >> 16) & 0x7F, signed);
                    assert_eq!(got[0], want, "{backend} s_bfe const signed={signed} ctrl={ctrl:#x}");
                });
            }
        }
    }

    #[test]
    fn native_dxil_int_minmax_med3_and_u24_bfi_match_rdna2_on_gpu() {
        let cases: &[[u32; 4]] = &[
            [0x8000_0000, 0x7FFF_FFFF, 0, 0],
            [0xFFFF_FFFF, 1, 0x8000_0000, 0],
            [42, 42, 10, 0],
            [0xFF12_3456, 0xAB00_0003, 0x1122_3344, 0],
        ];
        // v_med3_i32 / v_med3_u32
        for (op, signed) in [(0x158u16, true), (0x159u16, false)] {
            let shader = build_valu_cs(&vop3(op, 0, vgpr(1), vgpr(2), vgpr(3)));
            let names = dxil_names(&shader.dxil);
            assert!(names.iter().any(|n| n == "dx.op.binary.i32"), "{names:?}");
            run_dwords_cases(&shader, cases, 1, |backend, i, got| {
                let [a, b, d, _] = cases[i];
                let want = if signed {
                    let mut v = [a as i32, b as i32, d as i32];
                    v.sort();
                    v[1] as u32
                } else {
                    let mut v = [a, b, d];
                    v.sort();
                    v[1]
                };
                assert_eq!(got[0], want, "{backend} med3 signed={signed} case={i}");
            });
        }
        // s_min_i32 with SCC check (pack result low 16 + scc<<16? just test s_cselect on scc)
        let smin_scc = build_valu_cs(&[
            vop1(0x02, 12, vgpr(1)),
            vop1(0x02, 13, vgpr(2)),
            sop2(0x06, 14, 12, 13),       // s_min_i32 s14, s12, s13 (scc = s12 < s13)
            sop2(0x0a, 15, 129, 128),     // s_cselect_b32 s15, 1, 0
            vop1(0x01, 0, sgpr(14)),
            vop2(0x1d, 0, sgpr(15), 0),   // v_xor_b32 v0, s15, v0
        ]);
        run_dwords_cases(&smin_scc, cases, 1, |backend, i, got| {
            let [a, b, _, _] = cases[i];
            let scc = u32::from((a as i32) < (b as i32));
            let res = (a as i32).min(b as i32) as u32;
            assert_eq!(got[0], res ^ scc, "{backend} s_min_i32+scc case={i}");
        });
        // v_mad_u32_u24 & v_bfi_b32
        let mad_u24 = build_valu_cs(&vop3(0x143, 0, vgpr(1), vgpr(2), vgpr(3)));
        run_dwords_cases(&mad_u24, cases, 1, |backend, i, got| {
            let [a, b, d, _] = cases[i];
            let want = (a & 0x00FF_FFFF).wrapping_mul(b & 0x00FF_FFFF).wrapping_add(d);
            assert_eq!(got[0], want, "{backend} v_mad_u32_u24 case={i}");
        });
        let bfi = build_valu_cs(&vop3(0x14a, 0, vgpr(1), vgpr(2), vgpr(3)));
        run_dwords_cases(&bfi, cases, 1, |backend, i, got| {
            let [m, a, b, _] = cases[i];
            let want = (m & a) | (!m & b);
            assert_eq!(got[0], want, "{backend} v_bfi_b32 case={i}");
        });
    }

    #[test]
    fn cmp_class_const_masks_match_ieee_on_gpu() {
        // One sample from each of the 10 IEEE 754 f32 classes (bits 0..=9).
        let samples: [(u32, u32); 10] = [
            (0x7F80_0001, 0), // sNaN
            (0x7FC0_0000, 1), // qNaN
            (0xFF80_0000, 2), // -inf
            (0xBF80_0000, 3), // -normal (-1.0)
            (0x8000_0001, 4), // -denorm
            (0x8000_0000, 5), // -0.0
            (0x0000_0000, 6), // +0.0
            (0x0000_0001, 7), // +denorm
            (0x3F80_0000, 8), // +normal (+1.0)
            (0x7F80_0000, 9), // +inf
        ];
        let inputs: Vec<[u32; 4]> = samples.iter().map(|&(bits, _)| [bits, 0, 0, 0]).collect();
        for &mask in &[
            0x000u32, 0x3FF, 0x003, 0x3FC, 0x204, 0x207, 0x1F8, 0x060, 0x0F0, 0x108, 0x090, 0x198,
            0x30C, 0x39C, 0x040, 0x020, 0x200, 0x004, 0x203, 0x007, 0x303,
        ] {
            let mut body = vop3(0x088, 106, vgpr(1), 0xFF, 0).to_vec();
            body.push(mask);
            body.extend_from_slice(&vop3(0x101, 0, 128, 129, 106)); // v_cndmask_b32 v0, 0, 1, vcc
            let shader = build_valu_cs(&body);
            run_dwords_cases(&shader, &inputs, 1, |backend, i, got| {
                let want = u32::from((mask >> samples[i].1) & 1 != 0);
                assert_eq!(got[0], want, "{backend} v_cmp_class_f32 mask={mask:#x} class={}", samples[i].1);
            });
        }
    }

    #[test]
    fn cmp_ordered_and_unordered_f32_match_ieee_on_gpu() {
        let cases: &[[u32; 4]] = &[
            [0x3F80_0000, 0xBF80_0000, 0, 0], // +1.0, -1.0 -> ordered
            [0x0000_0000, 0x8000_0000, 0, 0], // +0.0, -0.0 -> ordered
            [0x7F80_0000, 0xFF80_0000, 0, 0], // +inf, -inf -> ordered
            [0x7FC0_0000, 0x3F80_0000, 0, 0], // qNaN, +1.0 -> unordered
            [0x3F80_0000, 0x7F80_0001, 0, 0], // +1.0, sNaN -> unordered
            [0x7FC0_0000, 0xFFC0_0001, 0, 0], // qNaN, -qNaN -> unordered
        ];
        // VOP3 v_cmp_o_f32 = 0x007, v_cmp_u_f32 = 0x008
        for (op, is_unordered) in [(0x007u16, false), (0x008u16, true)] {
            let mut body = vop3(op, 106, vgpr(1), vgpr(2), 0).to_vec();
            body.extend_from_slice(&vop3(0x101, 0, 128, 129, 106)); // v_cndmask_b32 v0, 0, 1, vcc
            let shader = build_valu_cs(&body);
            run_dwords_cases(&shader, cases, 1, |backend, i, got| {
                let a = f32::from_bits(cases[i][0]);
                let b = f32::from_bits(cases[i][1]);
                let want = u32::from(if is_unordered { a.is_nan() || b.is_nan() } else { !a.is_nan() && !b.is_nan() });
                assert_eq!(got[0], want, "{backend} op={op:#x} case={i}");
            });
        }
    }

    #[test]
    fn uav_write_reaches_blocks_only_after_uav_store_or_loop_backedge() {
        use crate::emit::lower::uav_write_reaches_blocks;
        use crate::gfx10::{Encoding, Instruction, Words};
        use crate::ir::{Block, Exit, Inst, Program};
        // Real MUBUF buffer_store_dword instruction (opcode 24).
        let store_inst = || {
            let machine = Instruction {
                offset: 0,
                encoding: Encoding::Mubuf,
                opcode: 24,
                words: Words::from_slice(&[0xE060_0000, 0x0000_0000]),
            };
            let fields = machine.fields(false);
            Inst { machine, fields, reads: Vec::new(), writes: Vec::new() }
        };
        // Straight line: B0 (no store) -> B1 (no store) -> B2 (buffer_store) -> B3 (no store)
        let straight = Program {
            blocks: vec![
                Block { offset: 0, phis: vec![], insts: vec![], exit: Exit::Jump(1), preds: vec![] },
                Block { offset: 4, phis: vec![], insts: vec![], exit: Exit::Jump(2), preds: vec![0] },
                Block { offset: 8, phis: vec![], insts: vec![store_inst()], exit: Exit::Jump(3), preds: vec![1] },
                Block { offset: 12, phis: vec![], insts: vec![], exit: Exit::End, preds: vec![2] },
            ],
            wave64: false,
            vgprs: 8,
            inputs: vec![],
        };
        assert_eq!(uav_write_reaches_blocks(&straight), vec![false, false, false, true]);

        // Loop: B0 -> B1 (barrier) -> B2 (buffer_store) -> B1 (back-edge)
        let looped = Program {
            blocks: vec![
                Block { offset: 0, phis: vec![], insts: vec![], exit: Exit::Jump(1), preds: vec![] },
                Block { offset: 4, phis: vec![], insts: vec![], exit: Exit::Jump(2), preds: vec![0, 2] },
                Block { offset: 8, phis: vec![], insts: vec![store_inst()], exit: Exit::Jump(1), preds: vec![1] },
            ],
            wave64: false,
            vgprs: 8,
            inputs: vec![],
        };
        assert_eq!(uav_write_reaches_blocks(&looped), vec![false, true, true]);
    }
}

/// The row offset advances from 0 to 8 once per workgroup. Each eligible
/// exchange gets two private LDS words, shared by the two host waves.
struct CascadeLoop {
    band: V,
    slots: u32,
    first_slot: u32,
    repeated: Vec<bool>,
    isolated: Vec<usize>,
}
