//! [`super`] on hand-assembled code (opcodes looked up by name in the decoder's tables): a
//! walk reduced to what each rule reads, in registers of its own.

use super::*;
use crate::gfx10::{self, Encoding, Instruction};

const EXEC_LO: u32 = 126;
const LIT: u32 = 255;

fn op(enc: Encoding, name: &str) -> u32 {
    (0..1024u16)
        .find(|&o| {
            let i = Instruction { offset: 0, encoding: enc, opcode: o, words: gfx10::Words::from_slice(&[0]) };
            i.name() == Some(name)
        })
        .unwrap_or_else(|| panic!("no {enc:?} {name}")) as u32
}

/// Operand codes.
const fn v(n: u32) -> u32 {
    256 + n
}
const fn k(n: u32) -> u32 {
    128 + n
}

fn sop1(name: &str, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op(Encoding::Sop1, name) << 8 | src
}
fn vop1(name: &str, dst: u32, src0: u32) -> u32 {
    0x7E00_0000 | dst << 17 | op(Encoding::Vop1, name) << 9 | src0
}
fn vop2(name: &str, dst: u32, src0: u32, vsrc1: u32) -> u32 {
    op(Encoding::Vop2, name) << 25 | dst << 17 | vsrc1 << 9 | src0
}

const NULL: u32 = 125;
/// -1.
const M1: u32 = 193;

fn sop2(name: &str, dst: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | op(Encoding::Sop2, name) << 23 | dst << 16 | b << 8 | a
}
fn sopc(name: &str, a: u32, b: u32) -> u32 {
    0xBF00_0000 | op(Encoding::Sopc, name) << 16 | b << 8 | a
}
fn sopp(name: &str, imm: i32) -> u32 {
    0xBF80_0000 | op(Encoding::Sopp, name) << 16 | (imm as u32 & 0xFFFF)
}
fn vopc(name: &str, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op(Encoding::Vopc, name) << 17 | vsrc1 << 9 | src0
}
fn vop3(name: &str, dst: u32, s: [u32; 3]) -> [u32; 2] {
    [
        0xD400_0000 | op(Encoding::Vop3, name) << 16 | dst,
        s[0] | s[1] << 9 | s[2] << 18,
    ]
}
/// `name s[data..], s[base:base+1], offset`.
fn smem(name: &str, data: u32, base: u32, offset: u32) -> [u32; 2] {
    [
        0xF400_0000 | op(Encoding::Smem, name) << 18 | data << 6 | base >> 1,
        NULL << 25 | offset,
    ]
}
/// `name v[dst..], v[addr:addr+1], null`.
fn global(name: &str, dst: u32, addr: u32) -> [u32; 2] {
    [
        0xDC00_0000 | op(Encoding::Global, name) << 18 | 2 << 14,
        dst << 24 | NULL << 16 | addr,
    ]
}
/// `image_bvh64_intersect_ray v[data:data+3], v[addr:addr+11], s[4:11]`.
fn node_test(data: u32, addr: u32) -> [u32; 2] {
    let o = op(Encoding::Mimg, "image_bvh64_intersect_ray");
    [
        0xF000_0000 | (o >> 7) & 1 | (o & 0x7F) << 18 | 0xF << 8,
        addr | data << 8 | 1 << 16,
    ]
}

/// Words, with branches to labels.
#[derive(Default)]
struct Asm {
    words: Vec<u32>,
    labels: HashMap<&'static str, usize>,
    branches: Vec<(usize, &'static str, &'static str)>,
}

impl Asm {
    fn w(&mut self, words: impl IntoIterator<Item = u32>) -> usize {
        let at = self.words.len() * 4;
        self.words.extend(words);
        at
    }
    fn label(&mut self, name: &'static str) -> usize {
        self.labels.insert(name, self.words.len());
        self.words.len() * 4
    }
    fn branch(&mut self, name: &'static str, to: &'static str) {
        self.branches.push((self.words.len(), name, to));
        self.words.push(0);
    }
    fn program(mut self) -> Program {
        for &(at, name, to) in &self.branches {
            self.words[at] = sopp(name, self.labels[to] as i32 - (at as i32 + 1));
        }
        let code: Vec<u8> = self.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        crate::ir::build(&code, false, 128).expect("builds")
    }
}

/// What a walk is made with.
struct Walked {
    /// The cull multiplier's operand.
    cull: u32,
    /// The t min test as the template makes it (`t min <= t`), else `t < t min`.
    t_min: bool,
    /// The committed pointer cleared under a mask after the commit.
    cleared: bool,
}

const TEMPLATE: Walked = Walked {
    cull: k(0),
    t_min: true,
    cleared: false,
};

/// The offsets a test names: the view load, the root load, E, the node test, the t min
/// test, X.
struct At {
    view: usize,
    root: usize,
    e: usize,
    test: usize,
    t_min: usize,
    x: usize,
}

/// One walk of the 64-bit form with no candidate path. Before it the view at table +0x20
/// (s[8:11]) and the root pointer loaded from its header's +48 into v3; v20 the node
/// pointer, v21 the committed triangle's (0 at E), v42 to v48 the ray, v31 t min. The code
/// after X reads whether v21 is 0, and v42.
fn walk(with: &Walked) -> (Program, At) {
    let mut a = Asm::default();
    let view = a.w(smem("s_load_dwordx4", 8, 2, 0x20));
    a.w([sop2("s_and_b32", 12, 8, LIT), 0xFFFF_FF00]);
    a.w([sop2("s_or_b32", 12, 12, k(48))]);
    a.w([vop1("v_mov_b32", 1, 12), vop1("v_mov_b32", 2, 9)]);
    let root = a.w(global("global_load_dword", 3, 1));
    // (another load into the node pointer's register, which the copy of the root replaces:
    // the copy's old value is no source of the root)
    a.w(global("global_load_dword", 20, 5));
    a.w([vop1("v_mov_b32", 20, v(3)), vop1("v_mov_b32", 21, k(0))]);
    // (nodes are addressed from the view's base plus the node pointer)
    a.w([vop1("v_mov_b32", 22, 8), vop1("v_mov_b32", 23, 9)]);
    let e = a.label("e");
    // (`v_add_co_u32 v40, vcc_lo, v22, v20`)
    let [add, sources] = vop3("v_add_co_u32", 40, [v(22), v(20), 0]);
    a.w([add | 106 << 8, sources, vop1("v_mov_b32", 41, v(23))]);
    let test = a.w(node_test(10, 40));
    // The instance: its mask and flags at +48 and +52.
    a.w(global("global_load_dwordx2", 52, 54));
    a.w([
        vop2("v_lshrrev_b32", 56, k(24), 53),
        vop2("v_xor_b32", 57, k(1), 56),
    ]);
    a.w(vop3("v_bfe_i32", 58, [v(57), k(0), k(2)]));
    a.w([
        vop2("v_and_b32", 59, k(1), 58),
        vop2("v_mul_i32_i24", 60, v(58), 59),
    ]);
    a.w([vop2("v_mul_i32_i24", 61, with.cull, 60)]);
    a.w(vop3("v_and_or_b32", 62, [v(61), k(3), k(4)]));
    a.w([vop2("v_and_b32", 63, LIT, 52), 0xFF00_0000]);
    // The triangle: t, the commit's mask, and what a commit takes.
    a.w([
        vop1("v_rcp_f32", 14, v(11)),
        vop2("v_mul_legacy_f32", 15, v(14), 10),
    ]);
    a.w(vop3("v_cmp_lt_f32", 24, [v(15), v(42), 0]));
    let t_min = match with.t_min {
        true => a.w(vop3("v_cmp_le_f32", 25, [v(31), v(15), 0])),
        false => a.w(vop3("v_cmp_lt_f32", 25, [v(15), v(31), 0])),
    };
    a.w([sop2("s_and_b32", 26, 24, 25)]);
    a.w(vop3("v_cndmask_b32", 42, [v(42), v(15), 26]));
    a.w(vop3("v_cndmask_b32", 33, [k(3), k(0), 26]));
    a.w([
        vop2("v_and_b32", 65, k(7), 20),
        vopc("v_cmp_eq_u32", k(6), 65),
        vop2("v_cndmask_b32", 27, v(20), 28),
    ]);
    a.w(vop3("v_cndmask_b32", 21, [v(21), v(27), 26]));
    if with.cleared {
        a.w(vop3("v_cndmask_b32", 21, [v(21), k(0), 25]));
    }
    a.w([
        vop2("v_add_nc_u32", 7, k(1), 7),
        vop1("v_mov_b32", 20, v(12)),
    ]);
    a.w([sopc("s_cmp_eq_u32", 30, k(0))]);
    a.branch("s_cbranch_scc1", "x");
    a.w([sopc("s_cmp_lg_u32", 31, k(0))]);
    a.branch("s_cbranch_scc1", "e");
    // (the walk's other way out: a block that only jumps on to X)
    a.branch("s_branch", "x");
    let x = a.label("x");
    a.w([
        vopc("v_cmp_ne_u32", k(0), 21),
        vop1("v_mov_b32", 71, v(42)),
        sopp("s_endpgm", 0),
    ]);
    (
        a.program(),
        At {
            view,
            root,
            e,
            test,
            t_min,
            x,
        },
    )
}

fn derived(p: &Program) -> Result<Vec<Site>, String> {
    let st = crate::structure::structure(p).map_err(|e| e.to_string())?;
    derive(p, &st, None)
}

#[test]
fn a_walk_is_read_whole() {
    let (p, at) = walk(&TEMPLATE);
    let sites = derived(&p).expect("derives");
    let [site] = &sites[..] else {
        panic!("{} sites", sites.len())
    };
    let offset = |(b, i): (usize, usize)| p.blocks[b].insts[i].machine.offset;
    assert_eq!(
        (site.entry, p.blocks[site.e].offset, p.blocks[site.x].offset),
        (at.e, at.e, at.x)
    );
    assert_eq!((offset(site.test), site.bottom), (at.test, None));
    assert_eq!(site.ray, [42, 43, 44, 45, 46, 47, 48]);
    assert_eq!(site.view, at.view);
    assert_eq!(
        site.roots.iter().map(|&r| offset(r)).collect::<Vec<_>>(),
        [at.root]
    );
    assert_eq!(site.flags, FORCE_OPAQUE | ACCEPT_FIRST_HIT_AND_END_SEARCH);
    assert_eq!(site.mask, 0xFF);
    assert!(
        matches!(site.tmin, Tmin::Reg { reg: 31, test } if test == at.t_min),
        "{:?}",
        site.tmin
    );
    assert_eq!(
        site.outputs,
        [(21, Meaning::Hit), (42, Meaning::CommittedTOrEntry)]
    );
    assert!(site.loads.is_empty() && site.body.is_none() && site.pair.is_none());
    // What was read passes the checks a site is held to.
    let sites: &'static [Site] = Vec::leak(sites);
    check_all(0, sites, &p, None).expect("checks");
}

#[test]
fn the_cull_multiplier_gives_the_cull_flag() {
    for (cull, flag) in [
        (k(1), CULL_BACK_FACING_TRIANGLES),
        (M1, CULL_FRONT_FACING_TRIANGLES),
    ] {
        let sites = derived(&walk(&Walked { cull, ..TEMPLATE }).0).expect("derives");
        assert_eq!(
            sites[0].flags,
            flag | FORCE_OPAQUE | ACCEPT_FIRST_HIT_AND_END_SEARCH
        );
    }
    // (a multiplier in a register: the ray's flags are not the code's)
    let why = derived(
        &walk(&Walked {
            cull: v(80),
            ..TEMPLATE
        })
        .0,
    )
    .expect_err("no constant");
    assert!(why.contains("flags"), "{why}");
}

#[test]
fn a_commit_under_t_below_t_min_is_not_read() {
    let why = derived(
        &walk(&Walked {
            t_min: false,
            ..TEMPLATE
        })
        .0,
    )
    .expect_err("the test is the other way round");
    assert!(why.contains("commit"), "{why}");
}

#[test]
fn a_pointer_cleared_under_a_mask_is_still_the_pointer() {
    let sites = derived(
        &walk(&Walked {
            cleared: true,
            ..TEMPLATE
        })
        .0,
    )
    .expect("derives");
    assert_eq!(
        sites[0].outputs,
        [(21, Meaning::Hit), (42, Meaning::CommittedTOrEntry)]
    );
}

#[test]
fn a_masked_move_is_a_constant_only_in_its_lanes() {
    let mut a = Asm::default();
    a.w([
        vop1("v_mov_b32", 1, k(5)),
        sop1("s_mov_b32", 0, EXEC_LO),
        vopc("v_cmpx_gt_u32", v(2), 3),
    ]);
    a.w([vop1("v_mov_b32", 1, k(0)), vop2("v_add_nc_u32", 4, v(1), 1)]);
    a.w([
        sop1("s_mov_b32", EXEC_LO, 0),
        vop2("v_add_nc_u32", 5, v(1), 1),
        sopp("s_endpgm", 0),
    ]);
    let p = a.program();
    let st = crate::structure::structure(&p).expect("structures");
    let code = Code::new(&p, Lanes::new(&p, &st, None).expect("lanes"));
    let adds: Vec<&Inst> = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.name() == "v_add_nc_u32")
        .collect();
    // Under the mask every lane reads the 0 moved there; after it some lanes still hold 5.
    assert_eq!(code.args(adds[0]), [Arg::K(0), Arg::K(0)]);
    assert!(
        matches!(code.args(adds[1])[..], [Arg::V(_), Arg::V(_)]),
        "{:?}",
        code.args(adds[1])
    );
}
