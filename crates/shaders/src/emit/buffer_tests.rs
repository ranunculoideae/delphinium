//! Typed buffer accesses as the console's buffer unit makes them, after
//! cool_fox 9a6c829d6 (whose `valu_tests` these follow):
//!
//! - Normalized buffer codes load as the float nearest their quotient
//!   (`lower.rs` `norm_quotient`; VIctory da82e444). The split-reciprocal
//!   `fmad(a, hi, a * lo)` is checked for every code of every width `2..=16`,
//!   the top's and the negative codes' too, both fused (hardware) and
//!   unfused (WARP).
//! - d16 data through a typed view of an integer format the program picks
//!   from the view heap keeps its 16 bits (`lower.rs` `integer_view`,
//!   `shader.rs` `VIEW_INTEGER`; VIctory 4243a96a).
//!
//! On Windows, synthetic console programs are translated and run on the
//! host GPU and on WARP, their results compared bit for bit.

/// Models of `Lower::norm_quotient` (`fmad(a, hi, a * lo)`): both fused
/// (hardware) and unfused (WARP).
fn model_quotient(a: i32, w: u32) -> (u32, u32) {
    let recip = 1.0f64 / ((1u32 << w) - 1) as f64;
    let hi = f32::from_bits((recip as f32).to_bits() & 0xFFFF_0000);
    let lo = (recip - f64::from(hi)) as f32;
    let f = a as f32;
    let t = f * lo;
    (f.mul_add(hi, t).to_bits(), (f * hi + t).to_bits())
}

/// The bits of the float nearest to `a / d`, ties to even, by exact
/// integer comparison of the candidates around the host's quotient.
pub fn nearest(a: u32, d: u32) -> u32 {
    if a == 0 {
        return 0;
    }
    let f = (f64::from(a) / f64::from(d)) as f32;
    // |m * 2^e * d - a| as an exact rational over 2^-e: compare
    // |m * d - a * 2^-e| at a common scale (the floats here lie in (0, 1)).
    let error = |bits: u32| -> u128 {
        let (exp, frac) = (bits >> 23 & 0xFF, bits & 0x7F_FFFF);
        let m = u128::from(frac | 0x80_0000);
        let k = 150 - exp; // value = m / 2^k
        let lhs = m * u128::from(d);
        let rhs = u128::from(a) << k;
        lhs.abs_diff(rhs)
    };
    let b = f.to_bits();
    let mut best = b;
    for c in [b - 1, b + 1] {
        let (ec, eb) = (error(c), error(best));
        if ec < eb || (ec == eb && c & 1 == 0) {
            best = c;
        }
    }
    best
}

/// Every code of every width from 2 to 16 gives the exact nearest float
/// via `norm_quotient`, both fused (hardware) and unfused (WARP): the top
/// exactly 1.0, a negative code its magnitude's quotient negated.
#[test]
fn normalized_quotients_are_nearest_for_every_code() {
    for w in 2..=16u32 {
        let d = (1u32 << w) - 1;
        for a in 0..=d {
            for (code, sign) in [(a as i32, 0), (-(a as i32), u32::from(a > 0) << 31)] {
                let want = nearest(a, d) | sign;
                let (fused, unfused) = model_quotient(code, w);
                assert_eq!(fused, want, "norm_quotient (fused): {w}-bit code {code}: {fused:#010x}, want {want:#010x}");
                assert_eq!(unfused, want, "norm_quotient (unfused): {w}-bit code {code}: {unfused:#010x}, want {want:#010x}");
            }
        }
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub mod gpu {
    #[cfg(windows)]
    use windows::Win32::Graphics::Direct3D12::*;
    #[cfg(windows)]
    use windows::Win32::Graphics::Dxgi::Common::*;
    #[cfg(windows)]
    use windows::core::Interface;

    #[cfg(windows)]
    use super::super::host::Host;
    #[cfg(windows)]
    use super::super::test_gpu::{buffer, device, transition};
    use super::super::{HostShader, lower, validator};
    use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    use crate::{io, ir, resource, structure};

    pub const S_ENDPGM: u32 = 0xBF81_0000;

    /// SOP1 `s_mov_b32 sdst, src0`.
    pub const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0` (soffset = null).
    pub const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25]
    }

    /// VOP1 `op vdst, src0` (`src0`: 0..105 = SGPR, 256..511 = VGPR).
    pub const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    /// VOP2 `op vdst, src0, vsrc1`.
    pub const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        (op as u32 & 0x3F) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    /// VOP3 `op vdst, src0, src1, src2`.
    pub const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
        [
            0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
            (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9 | (src2 as u32 & 0x1FF) << 18,
        ]
    }

    /// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
    pub const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    /// MTBUF `op vdata, off, s[srsrc:srsrc+3], 0 format:format` (at byte 0).
    pub const fn mtbuf(op: u8, vdata: u8, srsrc: u8, format: u8) -> [u32; 2] {
        [
            0x3A << 26 | (format as u32 & 0x7F) << 19 | (op as u32 & 7) << 16,
            0x80 << 24 | (op as u32 >> 3 & 1) << 21 | (srsrc as u32 >> 2 & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    pub const fn sgpr(n: u8) -> u16 {
        n as u16
    }

    pub const fn vgpr(n: u8) -> u16 {
        256 + n as u16
    }

    /// MUBUF `op vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen] offset:byte_off`
    /// (soffset the inline constant 0).
    pub const fn mubuf(op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | (op as u32 >> 7 & 1) << 25 | (op as u32 & 0x7F) << 18 | (idxen as u32) << 13 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], s<soffset>`.
    pub const fn s_load_dwordx4_at(dst: u8, base: u8, soffset: u8) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), (soffset as u32) << 25]
    }

    /// A one-thread console compute program: 4 dwords of root constants in
    /// `s0..s3` (copied to `v1..v4`), the descriptor of a raw buffer from a
    /// table (user data `s4`) in `s[8:11]`; runs `body`, then stores `v0` to
    /// byte 0 of the buffer. Translated, and validated where `dxil.dll` is.
    pub(crate) fn build_valu_cs(body: &[u32]) -> HostShader {
        build_cs(body, false)
    }

    pub fn lower_validated(native: &NativeProgram) -> HostShader {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        lower_ir_validated(native, &p)
    }

    pub(crate) fn lower_ir_validated(native: &NativeProgram, p: &ir::Program) -> HostShader {
        lower_ir_validated_with(native, p, |_| {})
    }

    fn lower_ir_validated_with(
        native: &NativeProgram,
        p: &ir::Program,
        check: impl FnOnce(&lower::Lowered),
    ) -> HostShader {
        let st = structure::structure(p).expect("structure");
        let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(p, native).expect("io::raise");
        let l = lower::lower(&lower::Parts {
            native,
            p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        check(&l);
        let mut dxil = l.dxil;
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut dxil).expect("DXIL validation failed");
        }
        HostShader {
            stage: native.stage,
            dxil,
            user_data: l.user_data,
            static_samplers: Vec::new(),
            samplers: l.samplers,
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_indexed_views: res.root_indexed_views.clone(),
            half_views: l.half_views,
            constant_views: l.constant_views,
            half_accesses: l.half_accesses,
            lds_meetings: l.lds_meetings,
            slot_views: l.slot_views,
        }
    }

    /// [`build_valu_cs`], with `heap` the view heap's address in `s6` (a
    /// `ResourceHeap` parameter; the body sets `s7`), for descriptors the
    /// body picks from it.
    fn build_cs(body: &[u32], heap: bool) -> HostShader {
        build_cs_full(body, heap, [1, 1, 1], false, false, None, 0, |_| {})
    }

    /// [`build_cs`] for `threads`, a wave64 program with `wave64`; `emitted`: through
    /// [`super::super::emit`] (its retries included, such as taking per-lane branches
    /// wave-wide), else lowered once.
    fn build_cs_with(body: &[u32], heap: bool, threads: [u32; 3], wave64: bool, emitted: bool) -> HostShader {
        build_cs_full(body, heap, threads, wave64, emitted, None, 0, |_| {})
    }

    fn build_cs_with_table_entry(
        body: &[u32],
        heap: bool,
        extra_uav: Option<u32>,
        check: impl FnOnce(&lower::Lowered),
    ) -> HostShader {
        build_cs_full(body, heap, [1, 1, 1], false, false, extra_uav, 0, check)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_cs_full(
        body: &[u32],
        heap: bool,
        threads: [u32; 3],
        wave64: bool,
        emitted: bool,
        extra_uav: Option<u32>,
        stride: u32,
        check: impl FnOnce(&lower::Lowered),
    ) -> HostShader {
        let native = console_cs(body, heap, threads, wave64, extra_uav, stride);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        if emitted {
            let st = structure::structure(&p).expect("structure");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
            let io = io::raise(&p, &native).expect("io::raise");
            let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
            let shader = crate::emit::emit(&c, &native, &p, &st, &io, &res).expect("emit");
            if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy).expect("DXIL validation failed");
            }
            return shader;
        }
        lower_ir_validated_with(&native, &p, check)
    }

    /// The console program [`build_cs_full`] translates: the root
    /// constants in `s0..s3` copied to `v1..v4`, the table's first
    /// descriptor (user data `s4`) in `s[8:11]`, `body`, then `v0` stored to
    /// byte 0 of that buffer.
    pub fn console_cs(
        body: &[u32],
        heap: bool,
        threads: [u32; 3],
        wave64: bool,
        extra_uav: Option<u32>,
        stride: u32,
    ) -> NativeProgram {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, sgpr(i)));
        }
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);
        let mut native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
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
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
                threads,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        if let Some(table_offset_dwords) = extra_uav {
            native.used.push(UsedResource { table_offset_dwords, ..native.used[0] });
        }
        if heap {
            native.layout.push(RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 6,
                slot: 2,
            });
            native.io = StageIo::Cs(ComputeIo {
                rsrc2: 8 << 1, // 8 user SGPRs: s0..s7
                threads,
            });
        }
        native
    }

    /// Stores `v1` to the buffer, then reads it back into `v0` with the
    /// tbuffer load `op` in buffer format `format`.
    pub fn tbuffer_load_body(op: u8, format: u8) -> Vec<u32> {
        let mut body = buffer_store_dword(1, 8, 0).to_vec();
        body.extend(mtbuf(op, 0, 8, format));
        body
    }

    /// [`tbuffer_load_body`], translated.
    #[cfg(windows)]
    fn tbuffer_load_of_v1(op: u8, format: u8) -> HostShader {
        build_valu_cs(&tbuffer_load_body(op, format))
    }

    /// The table entry a program loads from a fixed place is read from user-data dwords
    /// the host makes of the table's list's word, placed after every other dword: the
    /// slot, and for a raw view the byte its bytes begin at; the stage still declares the
    /// lists the words come from.
    #[test]
    fn a_fixed_table_entry_is_read_from_user_data() {
        let s = build_valu_cs(&[]);
        let of = |kind| s.user_data.iter().filter(move |u| u.root == RootType::Other(kind));
        let words: Vec<_> = of(crate::emit::USER_VIEW_HOST_SLOT).chain(of(crate::emit::USER_VIEW_AT)).collect();
        assert_eq!(words.iter().map(|u| (u.slot, u.dword)).collect::<Vec<_>>(), [(1, 0), (1, 0)]);
        assert_eq!(words[0].index % 4, 0);
        assert_eq!(words[1].index, words[0].index + 1);
        assert!(s.user_data.iter().all(|u| u.index <= words[1].index));
        assert!(s.root_srvs.contains(&super::super::SLOT_TABLES));
    }

    /// A program that reads three constants at immediate offsets of the constant view at entry 1
    /// of the table at s[4:5], and its translation.
    fn constant_view_cs() -> (NativeProgram, HostShader) {
        let native = console_cs(
            &[
            // s_load_dwordx4 s[12:15], s[4:5], 32: table entry 1
            0x3D << 26 | 0x02 << 18 | 12 << 6 | 4 >> 1,
            125 << 25 | 32,
            // s_buffer_load_dword s16, s[12:15], 0x40 (and s17 at 0x50, s18 at 0x60)
            0x3D << 26 | 0x08 << 18 | 16 << 6 | 12 >> 1,
            125 << 25 | 0x40,
            0x3D << 26 | 0x08 << 18 | 17 << 6 | 12 >> 1,
            125 << 25 | 0x50,
            0x3D << 26 | 0x08 << 18 | 18 << 6 | 12 >> 1,
            125 << 25 | 0x60,
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            vop1(1, 0, 16), // v_mov_b32 v0, s16
            vop1(1, 1, 17), // v_mov_b32 v1, s17
            vop1(1, 2, 18), // v_mov_b32 v2, s18
            ],
            false,
            [1, 1, 1],
            false,
            None,
            0,
        );
        let shader = lower_validated(&native);
        (native, shader)
    }

    /// The constants of a constant view a program loads from a fixed table entry more than once are read
    /// through a root view of their own, which the host binds at their first byte, and the
    /// entry takes no slot word.
    #[test]
    fn a_fixed_constant_view_is_read_through_a_root_view_of_its_own() {
        let (_, s) = constant_view_cs();
        assert_eq!(s.constant_views, [(1, 8, 0x70)]);
        assert!(s.root_srvs.contains(&super::super::SLOT_CONSTANT_VIEWS));
        assert!(!s.user_data.iter().any(|u| u.root == RootType::Other(super::super::USER_VIEW_SLOT) && u.dword == 8));
    }

    #[test]
    fn scalar_uint_table_uav_emits_integer_load_and_full_mask_store() {
        use super::super::by_hash::{Lowering, enter_lowering};

        let _lowering = enter_lowering(Lowering {
            uint_buffer: Some((4, 480)),
            ..Lowering::default()
        });
        for (dword, format, ty) in [(480, 0x105, "i32"), (484, 0x409, "f32")] {
            let mut body = vec![vop1(0x001, 5, 128)]; // element 0
            let mut descriptor = s_load_dwordx4(12, 4);
            descriptor[1] |= dword * 4;
            body.extend(descriptor);
            body.extend(mubuf(0x07, 1, 5, 12, true, 0));
            body.extend(mubuf(0x00, 0, 5, 12, true, 0));
            // Put the next descriptor inside the same declared UAV range; it is not the UINT view.
            build_cs_with_table_entry(&body, false, Some(480), |lowered| {
                assert_eq!(
                    lowered.typed_buffer_accesses,
                    [
                        (format!("dx.op.bufferStore.{ty}"), [0x100a, format], Some(15)),
                        (format!("dx.op.bufferLoad.{ty}"), [0x100a, format], None),
                    ],
                    "table dword {dword}"
                );
            });
        }
    }

    /// Codes of the normalized formats sampled below: every code of up to
    /// 10 bits; for 16 bits a stride, the RX 6700 XT's division misses
    /// (257, 261, ...) and the ends.
    pub fn normalized_codes(bits: u32) -> Vec<u32> {
        if bits <= 10 {
            return (0..1 << bits).collect();
        }
        let edges = [1, 2, 3, 255, 256, 257, 261, 265, 269, 511, 512, 1000, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF];
        (0..=0xFFFF).step_by(257).chain(edges).collect()
    }

    /// MTBUF `op vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen] format:format offset:byte_off`
    /// (soffset the inline constant 0).
    pub const fn mtbuf_at(op: u8, vdata: u8, vaddr: u8, srsrc: u8, format: u8, idxen: bool, byte_off: u16) -> [u32; 2] {
        [
            0x3A << 26 | (format as u32 & 0x7F) << 19 | (op as u32 & 7) << 16 | (idxen as u32) << 13 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | (op as u32 >> 3 & 1) << 21 | (srsrc as u32 >> 2 & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    #[cfg(windows)]
    pub mod d3d12_cases {
        use super::*;

    /// What the view heap holds besides the raw view of the buffer at slot
    /// 0: at `slot`, a typed view of `format` of 4 elements, and the host's
    /// table of strides by slot ([`crate::emit::SLOT_STRIDES`]) its
    /// `stride` there. An unordered view of the buffer from byte 64 (for
    /// stores; the translation reads a view the program picks from the heap
    /// and does not write as a shader resource), or with `read` a shader
    /// resource view of other memory whose first four dwords are those, of
    /// component mapping `mapping` (`Shader4ComponentMapping`); of format
    /// `R32_TYPELESS` a raw view. The host's table of view shifts by slot
    /// ([`crate::emit::SLOT_SHIFTS`]) has `shift` there, and the table's list
    /// ([`crate::emit::SLOT_TABLES`]) names `slot` for the descriptor at the
    /// table's byte 32 (its dword 1; slot 0 for every other).
    #[derive(Clone, Copy)]
    struct Typed {
        slot: u32,
        format: DXGI_FORMAT,
        stride: u32,
        read: Option<[u32; 4]>,
        mapping: u32,
        shift: u32,
    }

    /// Runs `shader` once per case (the case in its root constants) on
    /// `host`; the `dwords_per_case` dwords it stores, per case. The table's
    /// list (t252) and every other root view the translation declares read
    /// zeros (the table's descriptor is the raw view at heap slot 0), but the
    /// tables of strides and shifts and the list's dword 1, which hold `typed`'s.
    fn run_dwords(
        host: &Host,
        shader: &HostShader,
        cases: &[[u32; 4]],
        dwords_per_case: usize,
        typed: Option<Typed>,
    ) -> Result<Vec<Vec<u32>>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        let case_bytes = (4 * dwords_per_case) as u64;
        let out_bytes = case_bytes * cases.len() as u64;
        let target_bytes = case_bytes.max(256);
        // SAFETY: D3D12 calls on live objects with valid descriptions; the
        // list's resources outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .map_err(|e| e.to_string())?;
            let target = buffer(device, target_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, out_bytes.max(256), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: (target_bytes / 4) as u32,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            for k in 0..16 {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k * step };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            let strides = buffer(device, 1 << 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            strides.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 1 << 16);
            let shifts = buffer(device, 1 << 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut q = std::ptr::null_mut();
            shifts.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(q.cast::<u8>(), 0, 1 << 16);
            let lists = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut l = std::ptr::null_mut();
            lists.Map(0, None, Some(&mut l)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(l.cast::<u8>(), 0, 256);
            let mut _source = None;
            if let Some(t) = typed {
                p.cast::<u32>().add(t.slot as usize).write(t.stride);
                q.cast::<u32>().add(t.slot as usize).write(t.shift);
                l.cast::<u32>().add(1).write(t.slot);
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + t.slot as usize * step };
                match t.read {
                    None => {
                        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_UAV { FirstElement: 8, NumElements: 4, ..Default::default() },
                            },
                        };
                        device.CreateUnorderedAccessView(&target, None, Some(&view), at);
                    }
                    Some(words) => {
                        let b = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                        let mut q = std::ptr::null_mut();
                        b.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
                        std::ptr::write_bytes(q.cast::<u8>(), 0, 256);
                        std::ptr::copy_nonoverlapping(words.as_ptr(), q.cast::<u32>(), 4);
                        b.Unmap(0, None);
                        let raw = t.format == DXGI_FORMAT_R32_TYPELESS;
                        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                            Shader4ComponentMapping: t.mapping,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_SRV {
                                    FirstElement: 0,
                                    NumElements: 4,
                                    Flags: if raw { D3D12_BUFFER_SRV_FLAG_RAW } else { D3D12_BUFFER_SRV_FLAG_NONE },
                                    ..Default::default()
                                },
                            },
                        };
                        device.CreateShaderResourceView(&b, Some(&view), at);
                        _source = Some(b);
                    }
                }
            }
            strides.Unmap(0, None);
            shifts.Unmap(0, None);
            lists.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            // Root views after the user data, by slot then kind, as
            // `Host::root_signature_for` declares them.
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == crate::emit::SLOT_STRIDES => {
                        list.SetComputeRootShaderResourceView(param, strides.GetGPUVirtualAddress())
                    }
                    1 if slot == crate::emit::SLOT_SHIFTS => {
                        list.SetComputeRootShaderResourceView(param, shifts.GetGPUVirtualAddress())
                    }
                    1 if slot == crate::emit::SLOT_TABLES => {
                        list.SetComputeRootShaderResourceView(param, lists.GetGPUVirtualAddress())
                    }
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            for (i, case) in cases.iter().enumerate() {
                let mut ud = vec![0u32; dwords];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Constants, 0) => case[u.dword as usize],
                        (RootType::Table, _) | (RootType::ResourceHeap, 2) => 0,
                        // The list's word: 0, the typed view's slot at entry 1.
                        (RootType::Other(crate::emit::USER_VIEW_SLOT | crate::emit::USER_VIEW_HOST_SLOT), _) => {
                            typed.filter(|_| u.dword == 8).map_or(0, |t| t.slot)
                        }
                        (RootType::Other(crate::emit::USER_VIEW_AT), _) => 0,
                        other => return Err(format!("unexpected user data {other:?}")),
                    };
                }
                list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                list.Dispatch(1, 1, 1);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&back, case_bytes * i as u64, &target, 0, case_bytes);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatches did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let flat = std::slice::from_raw_parts(p.cast::<u32>(), cases.len() * dwords_per_case);
            let out = flat.chunks(dwords_per_case).map(|c| c.to_vec()).collect();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    fn run_cases_dwords_with(
        shader: &HostShader,
        cases: &[[u32; 4]],
        dwords_per_case: usize,
        typed: Option<Typed>,
        mut check: impl FnMut(&str, usize, &[u32]),
    ) {
        let _one = crate::emit::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        for (label, warp) in [("warp", true), ("hardware", false)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {label} device ({e}); skipped");
                    continue;
                }
            };
            // (WARP's waves are of neither 32 nor 64 lanes: a pipeline that keeps the console's
            // wave size is refused there)
            if warp && let Err(e) = host.compute_pipeline(shader) {
                eprintln!("{label}: no pipeline ({e}); skipped");
                continue;
            }
            let got = run_dwords(&host, shader, cases, dwords_per_case, typed)
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            for (idx, val) in got.iter().enumerate() {
                check(label, idx, val);
            }
            ran += 1;
        }
        assert!(ran > 0, "no SM 6.6 device");
    }

    /// [`run_dwords`] on WARP, then the hardware adapter (those there are),
    /// checking each result with `check(backend, case_index, dwords)`.
    pub fn run_dwords_cases(
        shader: &HostShader,
        cases: &[[u32; 4]],
        dwords_per_case: usize,
        check: impl FnMut(&str, usize, &[u32]),
    ) {
        run_cases_dwords_with(shader, cases, dwords_per_case, None, check);
    }

    /// [`run_dwords`] (1 dword per case) on WARP, then the hardware adapter
    /// (those there are), checking each result with `check(backend, case, result)`.
    fn run_cases(shader: &HostShader, cases: &[[u32; 4]], check: impl FnMut(&str, [u32; 4], u32)) {
        run_cases_with(shader, cases, None, check);
    }

    /// [`run_cases`] with a typed view in the heap ([`Typed`]).
    fn run_cases_with(
        shader: &HostShader,
        cases: &[[u32; 4]],
        typed: Option<Typed>,
        mut check: impl FnMut(&str, [u32; 4], u32),
    ) {
        run_cases_dwords_with(shader, cases, 1, typed, |label, idx, got| {
            check(label, cases[idx], got[0]);
        });
    }

    /// GPU time of `shader` (a [`build_cs_full`] program) in `groups` groups:
    /// microseconds a dispatch, between timestamps around `reps` dispatches
    /// (each after a UAV barrier), the least of three submissions. Root
    /// constant 0 is `n`; the program's table names the raw view at heap
    /// slot 0, its other root views zeros or scratch memory, as [`run`] binds them.
    fn time_dispatches(host: &Host, shader: &HostShader, n: u32, groups: u32, reps: u32) -> Result<f64, String> {
        let e = |e: windows::core::Error| e.to_string();
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        // SAFETY: D3D12 calls on live objects with valid descriptions; every
        // resource outlives the lists, which are waited for.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(e)?;
            let frequency = queue.GetTimestampFrequency().map_err(e)? as f64;
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
            let target = buffer(device, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, 16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let mut queries: Option<ID3D12QueryHeap> = None;
            device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 },
                    &mut queries,
                )
                .map_err(e)?;
            let queries = queries.ok_or("no query heap")?;
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(e)?;
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: 64, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                },
            };
            device.CreateUnorderedAccessView(&target, None, Some(&uav), heap.GetCPUDescriptorHandleForHeapStart());
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let scratch: Vec<ID3D12Resource> = views
                .iter()
                .map(|_| buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
                .collect();
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot, u.dword) {
                    (RootType::Constants, 0, 0) => n,
                    (RootType::Constants, 0, _) | (RootType::Table, 1, _) | (RootType::Other(crate::emit::USER_VIEW_SLOT | crate::emit::USER_VIEW_HOST_SLOT | crate::emit::USER_VIEW_AT), 1, _) => 0,
                    other => return Err(format!("unexpected user data {other:?}")),
                };
            }
            let uav_barrier = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::transmute_copy(&target) }),
                },
            };
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(e)?;
            let mut best = f64::INFINITY;
            for submission in 1..=3u64 {
                alloc.Reset().map_err(e)?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(e)?;
                list.SetDescriptorHeaps(&[Some(heap.clone())]);
                list.SetComputeRootSignature(&root);
                list.SetPipelineState(&pso);
                for (k, (&(_, kind), b)) in views.iter().zip(&scratch).enumerate() {
                    let param = 1 + k as u32;
                    match kind {
                        0 => list.SetComputeRootConstantBufferView(param, zeros.GetGPUVirtualAddress()),
                        1 => list.SetComputeRootShaderResourceView(param, zeros.GetGPUVirtualAddress()),
                        _ => list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress()),
                    }
                }
                list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                list.EndQuery(&queries, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                for _ in 0..reps {
                    list.Dispatch(groups, 1, 1);
                    list.ResourceBarrier(std::slice::from_ref(&uav_barrier));
                }
                list.EndQuery(&queries, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                list.ResolveQueryData(&queries, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &back, 0);
                list.Close().map_err(e)?;
                queue.ExecuteCommandLists(&[Some(list.cast().map_err(e)?)]);
                queue.Signal(&fence, submission).map_err(e)?;
                let start = std::time::Instant::now();
                while fence.GetCompletedValue() < submission {
                    if let Err(err) = device.GetDeviceRemovedReason() {
                        return Err(format!("device removed: {err}"));
                    }
                    if start.elapsed().as_secs() > 60 {
                        return Err("the dispatches did not complete".to_owned());
                    }
                    std::thread::yield_now();
                }
                let mut p = std::ptr::null_mut();
                back.Map(0, None, Some(&mut p)).map_err(e)?;
                let [t0, t1] = std::ptr::read(p.cast::<[u64; 2]>());
                back.Unmap(0, None);
                best = best.min(t1.saturating_sub(t0) as f64 / frequency * 1e6 / f64::from(reps));
            }
            Ok(best)
        }
    }

    /// SOP2 `s_add_u32 sdst, src0, src1`.
    const fn s_add_u32(sdst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | (sdst as u32) << 16 | (src1 as u32) << 8 | src0 as u32
    }
    /// SOPC `s_cmp_lt_u32 src0, src1`.
    const fn s_cmp_lt_u32(src0: u8, src1: u8) -> u32 {
        0xBF00_0000 | 0x0A << 16 | (src1 as u32) << 8 | src0 as u32
    }
    /// SOPP `s_cbranch_scc1` `rel` dwords from the next instruction.
    const fn s_cbranch_scc1(rel: i16) -> u32 {
        0xBF80_0000 | 0x05 << 16 | rel as u16 as u32
    }
    /// VOP2 `v_add_nc_u32 vdst, src0, vsrc1`.
    const fn v_add_nc_u32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        0x25 << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
    }
    /// VOP2 `v_xor_b32 vdst, src0, vsrc1`.
    const fn v_xor_b32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        0x1D << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
    }
    /// SOP1 `s_bcnt1_i32_b64 sdst, vcc` (the lanes of a 64-lane compare).
    const fn s_bcnt1_vcc64(sdst: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x10 << 8 | VCC_LO
    }

    /// `body` run `s0` times: `s20` counts up to the root constant `s0`.
    fn looped(body: &[u32]) -> Vec<u32> {
        let mut words = vec![s_mov_b32(20, 0x80)];
        words.extend_from_slice(body);
        let back = -(body.len() as i16) - 3;
        words.extend([s_add_u32(20, 20, 0x81), s_cmp_lt_u32(20, 0), s_cbranch_scc1(back)]);
        words
    }

    /// The patterns the benchmark times: `(name, wave64, body)`, each a
    /// loop of the root constant's iterations in groups of 64 threads.
    fn timed_patterns() -> Vec<(&'static str, bool, Vec<u32>)> {
        // v0 = the thread's id, v1 = s0: v0 += v1, v0 ^= v1
        let alu = [v_add_nc_u32(0, vgpr(1), 0), v_xor_b32(0, vgpr(1), 0)];
        // the ALU in a region lanes but the first skip on their own
        let mut guarded = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(22), s_cbranch_execz(2)];
        guarded.extend(alu);
        guarded.push(s_or_exec(22));
        guarded.extend(alu);
        let guarded64: Vec<u32> = {
            let mut g = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc64(22), s_cbranch_execz(2)];
            g.extend(alu);
            g.push(s_or_exec64(22));
            g.extend(alu);
            g
        };
        // a wave-wide count of a per-lane compare, added to every lane
        let ballot = |extra: &[u32]| {
            let mut b = vec![v_cmp_eq_v0(0), s_bcnt1_vcc64(23), v_add_nc_u32(0, sgpr(23), 0)];
            b.extend_from_slice(extra);
            b
        };
        // Seed the dependent chain with half a turn. Keep the initial
        // addition outside the loop so the pair shares its argument.
        let angles = |body: &[u32]| {
            let mut code = vec![vop2(3, 0, 240, 0)];
            code.extend(looped(body));
            code
        };
        let cos = vop1(0x36, 0, vgpr(0));
        vec![
            ("sine_loop", false, angles(&[vop1(0x35, 0, vgpr(0))])),
            ("cosine_loop", false, angles(&[cos])),
            ("sincos_loop", false, angles(&[vop1(0x35, 1, vgpr(0)), cos, vop2(3, 0, vgpr(1), 0)])),
            ("alu_loop", false, looped(&alu)),
            ("alu_loop_wave64", true, looped(&alu)),
            ("guarded_loop", false, looped(&guarded)),
            ("guarded_loop_wave64", true, looped(&guarded64)),
            ("ballot_loop_wave64", true, looped(&ballot(&alu))),
        ]
    }

    /// The patterns' encodings are the instructions meant.
    #[test]
    fn timed_patterns_decode_as_written() {
        let text = |words: &[u32], wave64| -> Vec<String> {
            let bytes: Vec<u8> = words.iter().chain(&[S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
            crate::gfx10::decode(&bytes).expect("decode").iter().map(|i| i.text(wave64)).collect()
        };
        let (_, wave64, pair) = timed_patterns().into_iter().find(|p| p.0 == "sincos_loop").unwrap();
        let pair = text(&pair, wave64);
        assert_eq!(pair[0], "v_add_f32 v0, 0.5, v0");
        assert_eq!(pair[2..5], ["v_sin_f32 v1, v0", "v_cos_f32 v0, v0", "v_add_f32 v0, v1, v0"]);
        let loop_text = text(&looped(&[v_add_nc_u32(0, vgpr(1), 0)]), false);
        assert_eq!(loop_text[0], "s_mov_b32 s20, 0");
        assert_eq!(loop_text[1], "v_add_nc_u32 v0, v1, v0");
        assert_eq!(loop_text[2], "s_add_u32 s20, s20, 1");
        assert_eq!(loop_text[3], "s_cmp_lt_u32 s20, s0");
        assert_eq!(loop_text[4], "s_cbranch_scc1 label_0004");
        assert_eq!(text(&[v_xor_b32(0, vgpr(1), 0), s_bcnt1_vcc64(23)], true)[..2], ["v_xor_b32 v0, v1, v0", "s_bcnt1_i32_b64 s23, vcc"]);
    }

    /// GPU time of each pattern on the hardware adapter, by its translation
    /// as `emit` makes it for this host: `cargo test --release -p shaders
    /// gpu_time_patterns -- --ignored --nocapture`. The rows (with the
    /// census of each translation) go to `shaders-gpu-bench.csv` in the
    /// temporary folder, for `delphinium bench-diff`.
    #[test]
    #[ignore = "a benchmark: run on its own"]
    fn gpu_time_patterns() {
        let _one = crate::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let host = device(false).expect("a hardware SM 6.6 device");
        let (iterations, groups, reps) = (1024, 4096, 20);
        let mut out = String::from("key,stage,status,gpu_us,dxil_bytes");
        for name in crate::emit::census::Census::NAMES {
            out.push(',');
            out.push_str(name);
        }
        out.push('\n');
        for (name, wave64, body) in timed_patterns() {
            let shader = build_cs_with(&body, false, [64, 1, 1], wave64, true);
            let census = crate::emit::census::census(&shader.dxil).expect("a census");
            let us = time_dispatches(&host, &shader, iterations, groups, reps).unwrap_or_else(|e| panic!("{name}: {e}"));
            println!("{name:<22} {us:>10.1} us a dispatch of {groups} groups  {census:?}");
            out.push_str(&format!("{name},Cs,emitted,{us:.1},{}", shader.dxil.len()));
            for v in census.values() {
                out.push_str(&format!(",{v}"));
            }
            out.push('\n');
        }
        let path = std::env::temp_dir().join("shaders-gpu-bench.csv");
        std::fs::write(&path, out).expect("writing the results");
        println!("results in {}", path.display());
    }


    /// A normalized format's ends load as exactly 1.0 and -1.0, the signed
    /// formats' two lowest codes both -1.0.
    #[test]
    fn normalized_buffer_formats_load_their_ends_exactly() {
        // tbuffer_load_format_x; (format, dword stored, value loaded).
        let cases: &[(u8, u32, f32)] = &[
            (1, 0xFF, 1.0),   // 8_UNORM
            (7, 0xFFFF, 1.0), // 16_UNORM
            (2, 0x7F, 1.0),   // 8_SNORM: the top, the one above the lowest, the lowest
            (2, 0x81, -1.0),
            (2, 0x80, -1.0),
            (8, 0x7FFF, 1.0), // 16_SNORM
            (8, 0x8001, -1.0),
            (8, 0x8000, -1.0),
        ];
        for &(format, stored, want) in cases {
            let shader = tbuffer_load_of_v1(0, format);
            run_cases(&shader, &[[stored, 0, 0, 0]], |backend, _, got| {
                assert_eq!(got, want.to_bits(), "{backend}: format {format} of {stored:#x} = {got:#010x}, want {want}");
            });
        }
    }

    /// Every normalized code loads as the float nearest its exact quotient,
    /// as the console's buffer unit converts it, not as the host divides:
    /// unsigned and signed, 8, 10 (the x channel of 2_10_10_10) and 16
    /// bits, the signed formats' two lowest codes -1.0.
    #[test]
    fn normalized_buffer_formats_load_correctly_rounded_quotients() {
        // (format, bits, signed): 8_UNORM, 16_UNORM, 8_SNORM, 16_SNORM,
        // 2_10_10_10_UNORM and _SNORM.
        for (format, bits, signed) in [(1u8, 8u32, false), (7, 16, false), (2, 8, true), (8, 16, true), (50, 10, false), (51, 10, true)] {
            let shader = tbuffer_load_of_v1(0, format);
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                // The magnitude's nearest quotient, its sign; the ends 1.0
                // and -1.0 (and the lowest code -1.0 too).
                let (m, d, negative) = if signed {
                    let top = (1i32 << (bits - 1)) - 1;
                    let s = (((a << (32 - bits)) as i32) >> (32 - bits)).max(-top);
                    (s.unsigned_abs(), top as u32, s < 0)
                } else {
                    (a, (1u32 << bits) - 1, false)
                };
                let q = if m == d { 1.0f32.to_bits() } else { crate::emit::buffer_tests::nearest(m, d) };
                let want = if negative { q | 0x8000_0000 } else { q };
                let sign = if signed { "signed" } else { "unsigned" };
                assert_eq!(got, want, "{backend}: {bits}-bit {sign} normalized {a:#x} loads as {got:#010x}, want {want:#010x}");
            });
        }
    }

    /// The legacy products (`v_mul_legacy_f32`, and GFX10.3's `v_fma_legacy_f32`, VOP3
    /// 0x140, and `v_fmac_legacy_f32`, VOP2 6) take a zero factor as a +0 product against
    /// an infinity a reciprocal made (`x * (1 / 0)`) in either place, also where a maximum
    /// hands it on, so a multiply-add gives its addend.
    #[test]
    fn legacy_products_take_a_zero_factor_as_zero_against_a_made_infinity() {
        let f = |x: f32| x.to_bits();
        let cases = [[0, 0, f(5.0), 0], [1 << 31, 1 << 31, f(-1.5), 0], [f(2.0), f(3.0), f(1.0), 0], [0, f(3.0), f(1.0), 0]];
        let legacy = |a: f32, b: f32, c: f32| if a == 0.0 || b == 0.0 { 0.0 + c } else { a.mul_add(b, c) }.to_bits();
        let parts = |[a, b, c, _]: [u32; 4]| (1.0 / f32::from_bits(a), f32::from_bits(b), f32::from_bits(c));
        // v_rcp_f32 v5, v1
        let rcp = vop1(0x02A, 5, vgpr(1));
        // v_mul_legacy_f32 v0, v5, v2
        let mul = build_valu_cs(&[rcp, vop2(0x07, 0, vgpr(5), 2)]);
        // v_mul_legacy_f32 v0, v2, v5
        let swapped = build_valu_cs(&[rcp, vop2(0x07, 0, vgpr(2), 5)]);
        // v_max_f32 v5, v5, v3; v_mul_legacy_f32 v0, v5, v2
        let handed = build_valu_cs(&[rcp, vop2(0x10, 5, vgpr(5), 3), vop2(0x07, 0, vgpr(5), 2)]);
        // v_fma_legacy_f32 v0, v5, v2, v3
        let fma = build_valu_cs(&[rcp, 0xD540_0000, 261 | 258 << 9 | 259 << 18]);
        // v_mov_b32 v0, v3; v_fmac_legacy_f32 v0, v5, v2
        let fmac = build_valu_cs(&[rcp, vop1(0x001, 0, vgpr(3)), vop2(0x06, 0, vgpr(5), 2)]);
        type Want = fn((f32, f32, f32)) -> (f32, f32, f32);
        let shaders: [(&str, HostShader, Want); 5] = [
            ("v_mul_legacy_f32", mul, |(r, b, _)| (r, b, 0.0)),
            ("v_mul_legacy_f32 of the infinity second", swapped, |(r, b, _)| (r, b, 0.0)),
            ("v_mul_legacy_f32 of a maximum", handed, |(r, b, c)| (r.max(c), b, 0.0)),
            ("v_fma_legacy_f32", fma, |p| p),
            ("v_fmac_legacy_f32", fmac, |p| p),
        ];
        for (what, shader, of) in shaders {
            run_cases(&shader, &cases, |backend, case, got| {
                let (a, b, c) = of(parts(case));
                assert_eq!(got, legacy(a, b, c), "{backend}: {what} {case:x?} gives {got:#010x}");
            });
        }
        // The infinity's own product is no infinity by its making, and a root's zero
        // meets it (`(x × 1/len) × len` of a rope's zero-length segment): the zero is
        // of the factor that may be infinite, so both factors are tested.
        // v_mul_legacy_f32 v6, v5, v3; v_sqrt_f32 v7, v2; v_mul_legacy_f32 v0, v6, v7
        let chained = build_valu_cs(&[rcp, vop2(0x07, 6, vgpr(5), 3), vop1(0x033, 7, vgpr(2)), vop2(0x07, 0, vgpr(6), 7)]);
        let cases = [[0, 0, f(5.0), 0], [0, f(4.0), f(5.0), 0], [f(2.0), f(4.0), f(1.0), 0], [f(2.0), 0, f(1.0), 0]];
        run_cases(&chained, &cases, |backend, case, got| {
            let (r, b, c) = parts(case);
            let want = legacy(f32::from_bits(legacy(r, c, 0.0)), b.sqrt(), 0.0);
            assert_eq!(got, want, "{backend}: a product of the infinity by a root {case:x?} gives {got:#010x}");
        });
    }

    /// A product then a sum (`v_mul_f32`, `v_add_f32`) round twice on the console, so
    /// a host that fuses them into one multiply-add (rounded once) differs, on operands
    /// where the product is not exact and the sum cancels it.
    #[test]
    fn a_product_then_a_sum_round_twice() {
        let f = |x: f32| x.to_bits();
        let cases = [[f(1.0 + 3.0 * f32::EPSILON); 2], [f(1.0 / 3.0), f(3.0)], [f(0.1), f(10.0)]].map(|[a, b]| [a, b, f(-1.0), 0]);
        let parts = |[a, b, c, _]: [u32; 4]| (f32::from_bits(a), f32::from_bits(b), f32::from_bits(c));
        assert!(cases.iter().all(|&case| {
            let (a, b, c) = parts(case);
            a * b + c != a.mul_add(b, c)
        }));
        // v_mul_f32 v5, v1, v2; v_add_f32 v0, v5, v3
        let shader = build_valu_cs(&[vop2(0x08, 5, vgpr(1), 2), vop2(0x03, 0, vgpr(5), 3)]);
        let mut fused = Vec::new();
        run_cases(&shader, &cases, |backend, case, got| {
            let (a, b, c) = parts(case);
            if got != (a * b + c).to_bits() {
                fused.push(format!("{backend}: {case:x?} gives {got:#010x}, fused {:#010x}", a.mul_add(b, c).to_bits()));
            }
        });
        assert!(fused.is_empty(), "{}", fused.join("\n"));
    }

    /// The five footage dissolves disagreed on coverage at these angles.
    /// Check the rounded cosine *before* fract(127507 * cosine) amplifies it.
    #[test]
    fn dissolve_cosine_preserves_the_fraction_at_the_discard_boundary() {
        use crate::emit::by_hash::{enter_lowering, lowering};

        let shader = {
            let _lowering = enter_lowering(lowering(0x5214cf552d1db684));
            build_valu_cs(&[vop1(0x36, 0, vgpr(1))])
        };
        let cases = [0x3f361ee9, 0x3eef5b8d, 0x3eaa66a0, 0x3f23c4c6, 0xbe61720e, 0, 0x3e800000, 0xbf000000]
            .map(|a| [a, 0, 0, 0]);
        run_cases(&shader, &cases, |backend, [a, ..], got| {
            let turns = f64::from(f32::from_bits(a));
            let expected = if turns == 0.25 { 0.0 } else { (turns * std::f64::consts::TAU).cos() as f32 };
            // WARP can evaluate FMad without fusion.
            if backend == "warp" {
                assert!((f32::from_bits(got) - expected).abs() <= 2.0 * f32::EPSILON);
            } else {
                assert_eq!(f32::from_bits(got), expected, "cosine of {turns} turns");
            }
        });
    }

    /// The card's sine and cosine of turns (`v_sin_f32`, `v_cos_f32`) are within 2^-23 of
    /// the exact ones over 4000 turns of every size from 2^-8 to a half, both signs, as its
    /// hardware gives them of the console's turns: the translation hands the host's sine
    /// the turns over the f32 nearest 1/(2π), which the AMD compiler folds with its own
    /// product by it. Turned to radians by a product by 2π, 1 in 6 came back a unit off,
    /// twice that from the sine (vs_stars `6e750a37`). WARP's own sine is coarser.
    #[test]
    fn the_cards_sine_takes_the_consoles_turns() {
        let mut x = 0x1234_5678u64;
        let cases: Vec<[u32; 4]> = (0..4000u32)
            .map(|k| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                [(x as u32 & 0x7F_FFFF) | (119 + (x >> 50) as u32 % 7) << 23 | (k & 1) << 31, 0, 0, 0]
            })
            .collect();
        for (name, op) in [("v_sin_f32", 0x35u16), ("v_cos_f32", 0x36)] {
            let shader = build_valu_cs(&[vop1(op, 0, vgpr(1))]);
            let mut far = Vec::new();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                let turns = f64::from(f32::from_bits(a)) * std::f64::consts::TAU;
                let exact = if op == 0x35 { turns.sin() } else { turns.cos() };
                if backend != "warp" && (f64::from(f32::from_bits(got)) - exact).abs() > 2f64.powi(-23) {
                    far.push(format!("{backend}: {name} of {a:#010x} gives {got:#010x}, the exact {exact}"));
                }
            });
            assert!(far.is_empty(), "{} far:\n{}", far.len(), far[..far.len().min(8)].join("\n"));
        }
    }

    /// Three compares of root constants with 0 (`v_cmp_le_f32 0, v1..v3`, in the
    /// translation three `fcmp oge` of loaded floats) joined by `s_and_b32` (`and i1`):
    /// 1 only where all three are 0 or more, as an ordered compare gives; a NaN among
    /// them gives 0.
    #[test]
    fn an_and_of_compares_with_zero_is_false_where_one_is_a_nan() {
        let f = |x: f32| x.to_bits();
        let mut cases = vec![[f(1.0); 4], [0, f(-0.0), f(2.0), 0], [f(-1.0), f(1.0), f(1.0), 0]];
        for nan in [0x7FC0_0000, 0xFFFF_0023] {
            for k in 0..3 {
                let mut case = [f(1.0); 4];
                case[k] = nan;
                cases.push(case);
            }
        }
        // v_cmp_le_f32 vcc_lo, 0, v1; v_cmp_le_f32 s12, 0, v2; v_cmp_le_f32 s13, 0, v3;
        // s_and_b32 vcc_lo, vcc_lo, s12; s_and_b32 vcc_lo, vcc_lo, s13; v_mov_b32 v5, 1;
        // v_cndmask_b32 v0, 0, v5, vcc_lo
        let mut body = vec![0x7C00_0000 | 0x03 << 17 | 1 << 9 | 128];
        body.extend(vop3(0x003, 12, 128, vgpr(2), 0));
        body.extend(vop3(0x003, 13, 128, vgpr(3), 0));
        let and = |s: u32| 0x8000_0000 | 0x0E << 23 | VCC_LO << 16 | s << 8 | VCC_LO;
        body.extend([and(12), and(13), vop1(0x001, 5, 129), vop2(0x01, 0, 128, 5)]);
        let shader = build_valu_cs(&body);
        let _ = std::fs::write(std::env::temp_dir().join("nan_and.dxil"), &shader.dxil);
        let mut wrong = Vec::new();
        run_cases(&shader, &cases, |backend, case, got| {
            let want = u32::from(case[..3].iter().all(|&x| 0.0 <= f32::from_bits(x)));
            wrong.extend((got != want).then(|| format!("{backend}: {case:x?} gives {got}, want {want}")));
        });
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// A compute loop whose end the data sets (`s20` counts to the root constant `s0`, `v0`
    /// goes up by one a pass) runs every pass up to `LOOP_LIMIT`'s 65,536: 5,000 passes give
    /// 5,000 where a limit of 4,096 left the lane out before its store.
    #[test]
    fn a_compute_loop_of_5000_passes_the_data_asks_for_runs_them_all() {
        let shader = build_valu_cs(&looped(&[v_add_nc_u32(0, 129, 0)]));
        let cases = [[1, 0, 0, 0], [4096, 0, 0, 0], [5000, 0, 0, 0]];
        let mut wrong = Vec::new();
        run_cases(&shader, &cases, |backend, case, got| {
            wrong.extend((got != case[0]).then(|| format!("{backend}: {} passes give {got}", case[0])));
        });
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// A title truncates `x * (2^n - 1)` back to the code it stored (a
    /// material index read from a vertex colour's alpha, as
    /// `v_mul_legacy_f32` by 255.0 then `v_cvt_u32_f32`): every code comes
    /// back as itself, which a quotient one ulp low breaks.
    #[test]
    fn normalized_codes_truncate_back_to_themselves() {
        for (format, bits) in [(1u8, 8u32), (7, 16)] {
            let scale = (((1u32 << bits) - 1) as f32).to_bits();
            let mut body = buffer_store_dword(1, 8, 0).to_vec();
            body.extend(mtbuf(0, 0, 8, format));
            // v_mul_legacy_f32 v0, literal, v0; v_cvt_u32_f32 v0, v0.
            body.extend([0x07 << 25 | 0xFF, scale]);
            body.push(vop1(0x07, 0, vgpr(0)));
            let shader = build_valu_cs(&body);
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                assert_eq!(got, a, "{backend}: {bits}-bit code {a} comes back as {got}");
            });
        }
    }

    /// d16 data through a typed view the program picks from the view heap,
    /// as the face network keeps its tensors (`R16G16B16A16_UINT`): stored
    /// (`buffer_store_format_d16_xyzw` at element 0 of the unordered view at
    /// slot 1, then the memory read back raw) and loaded
    /// (`buffer_load_format_d16_xyzw` of the view at slot 2), each channel's
    /// 16 bits through a view of an integer format, unsigned or signed, as
    /// they are; through a float view (`R16G16B16A16_FLOAT`) halves, as
    /// before.
    #[test]
    fn d16_data_of_integer_views_picked_from_the_heap_keeps_its_bits() {
        use crate::emit::{VIEW_INTEGER, VIEW_SIGNED};
        // s7 = 0, the heap address's high half; v_mov_b32 v5, 0: element 0;
        // s[12:15] the descriptor at byte s3 of the view heap.
        let program = |access: [u32; 2], out: [u32; 2]| {
            let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 128)];
            body.extend(s_load_dwordx4_at(12, 6, 3));
            body.extend(access);
            body.extend(out);
            build_cs(&body, true)
        };
        // buffer_store_format_d16_xyzw v[1:2], v5, s[12:15] idxen, then
        // buffer_load_dword v0, off, s[8:11] offset:64 / 68.
        let store = mubuf(0x87, 1, 5, 12, true, 0);
        let stores = [mubuf(0x0C, 0, 0, 8, false, 64), mubuf(0x0C, 0, 0, 8, false, 68)];
        // buffer_load_format_d16_xyzw v[6:7], v5, s[12:15] idxen, then
        // v_mov_b32 v0, v6 / v7 (and once more, for two words).
        let load = mubuf(0x83, 6, 5, 12, true, 0);
        let loads = [6, 7].map(|r| [vop1(0x001, 0, vgpr(r)), vop1(0x001, 0, vgpr(r))]);
        // (format, the table's dword, two dwords of data)
        let views = [
            (DXGI_FORMAT_R16G16B16A16_UINT, 8 | VIEW_INTEGER, [0xBEEF_1234u32, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_SINT, 8 | VIEW_INTEGER | VIEW_SIGNED, [0xBEEF_1234, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 8, [0x4000_3C00, 0x3555_C200]),
        ];
        let mut wrong = Vec::new();
        for (format, stride, data) in views {
            for k in 0..2 {
                for (what, slot, access, out, read) in [
                    ("stored", 1u32, store, stores[k], None),
                    ("loaded", 2, load, loads[k], Some([data[0], data[1], 0, 0])),
                ] {
                    let mapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                    let typed = Typed { slot, format, stride, read, mapping, shift: 0 };
                    let case = [data[0], data[1], 0, 32 * slot];
                    run_cases_with(&program(access, out), &[case], Some(typed), |backend, _, got| {
                        let want = data[k];
                        if got != want {
                            wrong.push(format!(
                                "{backend}: {format:?} ({stride:#x}), dword {k} {what}: {got:#010x}, want {want:#010x}"
                            ));
                        }
                    });
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }


    /// A typed load from the view heap (`buffer_load_format_*`) takes the
    /// view's format and channel selects (RDNA ISA 8.1.4, Table 31:
    /// `BUFFER_LOAD_FORMAT_*` take data format, numeric format and DST_SEL
    /// from the resource), and integer formats load as integers (8.1.3).
    /// The host's view carries both, so the bits must come through it: a
    /// (Z, Y, X, W) view of (1, 2, 3, 4) in `R32G32B32A32_UINT` reads
    /// (3, 2, 1, 4), `R32_UINT` 7 reads 7, and narrower integer formats read
    /// their channels zero- or sign-extended.
    #[test]
    fn typed_heap_loads_take_the_views_selects_and_integers() {
        // s7 = 0; v5 = 0: element 0; s[12:15] the descriptor at byte s3 of the
        // view heap; buffer_load_format_x / _xyzw v[0:3], v5, s[12:15] idxen;
        // v_mov_b32 v0, v<k>.
        let program = |op: u8, k: u8| {
            let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 128)];
            body.extend(s_load_dwordx4_at(12, 6, 3));
            body.extend(mubuf(op, 0, 5, 12, true, 0));
            body.push(vop1(0x001, 0, vgpr(k)));
            build_cs(&body, true)
        };
        // D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(2, 1, 0, 3)
        let zyxw = 2 | 1 << 3 | 3 << 9 | 1 << 12;
        let views = [
            (0x03u8, DXGI_FORMAT_R32G32B32A32_UINT, 16, zyxw, [1u32, 2, 3, 4], vec![3u32, 2, 1, 4]),
            (0x00, DXGI_FORMAT_R32_UINT, 4, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, [7, 0, 0, 0], vec![7]),
            (0x03, DXGI_FORMAT_R8G8B8A8_UINT, 4, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, [0x0403_0201, 0, 0, 0], vec![1, 2, 3, 4]),
            (0x01, DXGI_FORMAT_R16G16_SINT, 4, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, [0x8000_FFFF, 0, 0, 0], vec![u32::MAX, 0xFFFF_8000]),
        ];
        let mut wrong = Vec::new();
        for (op, format, stride, mapping, data, want) in views {
            for (k, &want) in want.iter().enumerate() {
                let stride = stride | super::super::super::VIEW_INTEGER;
                let typed = Typed { slot: 2, format, stride, read: Some(data), mapping, shift: 0 };
                run_cases_with(&program(op, k as u8), &[[0, 0, 0, 64]], Some(typed), |backend, _, got| {
                    if got != want {
                        wrong.push(format!("{backend}: {format:?} channel {k}: {got:#x}, want {want:#x}"));
                    }
                });
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// A raw load through a view the program picks from the heap reads at
    /// its byte plus the bytes the host's raw view begins early by
    /// (`SLOT_SHIFTS`, 8 here: the console's view is the host's from byte 8),
    /// and an offset whose sum with them passes 2^32 is outside the view, as
    /// on the console, never the bytes before it: offsets 0 and 4 read the
    /// view's two dwords, 8 is past them, and 2^32 - 8 and 2^32 - 4 read
    /// zeros, not the host's first two dwords.
    #[test]
    fn raw_loads_through_a_shifted_view_read_its_bytes_and_never_wrap_onto_the_ones_before() {
        // s7 = 0x80; s[12:15] the descriptor at byte s3 of the view heap;
        // buffer_load_dword v0, off, s[12:15], s0.
        let mut body = vec![s_mov_b32(7, 0x80)];
        body.extend(s_load_dwordx4_at(12, 6, 3));
        let [w0, w1] = mubuf(0x0C, 0, 0, 12, false, 0);
        body.extend([w0, w1 & 0x00FF_FFFF]);
        let shader = build_cs(&body, true);
        let data = [0xA0u32, 0xA1, 0xA2, 0xA3];
        let format = DXGI_FORMAT_R32_TYPELESS;
        let mapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        let typed = Typed { slot: 2, format, stride: 4, read: Some(data), mapping, shift: 8 };
        let cases = [0u32, 4, 8, 8u32.wrapping_neg(), 4u32.wrapping_neg()].map(|off| [off, 0, 0, 64]);
        let mut wrong = Vec::new();
        run_cases_with(&shader, &cases, Some(typed), |backend, [off, ..], got| {
            let want = match off {
                0 => 0xA2,
                4 => 0xA3,
                _ => 0,
            };
            if got != want {
                wrong.push(format!("{backend}: offset {off:#x}: {got:#x}, want {want:#x}"));
            }
        });
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// An element far past a view's end reads zeros with nothing bounding
    /// the index but the host: the console bounds an indexed load by the
    /// view's record count, and Direct3D a load by the view's size (indices
    /// here up to 2^32 - 1, which a title computes for the record before the
    /// first). A `R32_UINT` view of four elements reads them at 0 to 3 and
    /// zero at every other index.
    #[test]
    fn typed_heap_loads_far_past_the_view_read_zeros() {
        // s7 = 0x80; s[12:15] the descriptor at byte s3 of the view heap;
        // buffer_load_format_x v0, v1, s[12:15] idxen (v1: the case's first dword).
        let mut body = vec![s_mov_b32(7, 0x80)];
        body.extend(s_load_dwordx4_at(12, 6, 3));
        body.extend(mubuf(0x00, 0, 1, 12, true, 0));
        let shader = build_cs(&body, true);
        let data = [0xA0u32, 0xA1, 0xA2, 0xA3];
        let stride = 4 | super::super::super::VIEW_INTEGER;
        let mapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        let typed = Typed { slot: 2, format: DXGI_FORMAT_R32_UINT, stride, read: Some(data), mapping, shift: 0 };
        let cases = [0u32, 3, 4, 0x0800_0000, 0x4000_0000, 0x8000_0000, u32::MAX].map(|i| [i, 0, 0, 64]);
        let mut wrong = Vec::new();
        run_cases_with(&shader, &cases, Some(typed), |backend, [i, ..], got| {
            let want = data.get(i as usize).copied().unwrap_or(0);
            if got != want {
                wrong.push(format!("{backend}: element {i:#x}: {got:#x}, want {want:#x}"));
            }
        });
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// A constant view's 16-byte rows by index (`buffer_load_dword v0, v1, s[12:15] idxen`
    /// through the table's view at byte 32, its constants in a raw view of 16 bytes): an
    /// index whose row's byte passes 2^32 reads zeros, as past the view's records on the
    /// console, not the row it wraps onto: index 0 reads the first dword, multiples of 2^28
    /// (row bytes of 2^32 and more, byte 0 wrapped) zeros.
    #[test]
    fn constant_rows_whose_bytes_pass_2_32_read_zeros() {
        // s_load_dwordx4 s[12:15], s[4:5], 32
        let mut body = vec![s_load_dwordx4(12, 4)[0], 125 << 25 | 32];
        body.extend(mubuf(0x0C, 0, 1, 12, true, 0));
        let mut native = console_cs(&body, false, [1, 1, 1], false, None, 0);
        native.used.push(UsedResource { kind: ResourceType::Cbv, table_offset_dwords: 8, ..native.used[0] });
        let shader = lower_validated(&native);
        let data = [0xA0u32, 0xA1, 0xA2, 0xA3];
        let format = DXGI_FORMAT_R32_TYPELESS;
        let mapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        let typed = Typed { slot: 2, format, stride: 0, read: Some(data), mapping, shift: 0 };
        let cases = [0u32, 0x1000_0000, 0x2000_0000, 0xF000_0000].map(|i| [i, 0, 0, 0]);
        let mut wrong = Vec::new();
        run_cases_with(&shader, &cases, Some(typed), |backend, [i, ..], got| {
            let want = if i == 0 { data[0] } else { 0 };
            if got != want {
                wrong.push(format!("{backend}: row {i:#x}: {got:#x}, want {want:#x}"));
            }
        });
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// A constant view read per lane at a byte not a dword's start (`buffer_load_dword v0, v1,
    /// s[12:15] offen` through the table's view at byte 32, v1 root constant 0): the exact bytes,
    /// as the console reads them.
    #[test]
    fn constants_read_per_lane_at_any_byte_take_the_exact_bytes() {
        let mut body = vec![s_load_dwordx4(12, 4)[0], 125 << 25 | 32];
        let [w0, w1] = mubuf(0x0C, 0, 1, 12, false, 0);
        body.extend([w0 | 1 << 12, w1]);
        let mut native = console_cs(&body, false, [1, 1, 1], false, None, 0);
        native.used.push(UsedResource { kind: ResourceType::Cbv, table_offset_dwords: 8, ..native.used[0] });
        let shader = lower_validated(&native);
        let data = [0xA3A2_A1A0u32, 0xA7A6_A5A4, 0xABAA_A9A8, 0xAFAE_ADAC];
        let format = DXGI_FORMAT_R32_TYPELESS;
        let mapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        let typed = Typed { slot: 2, format, stride: 0, read: Some(data), mapping, shift: 0 };
        let cases = [0u32, 1, 2, 3, 5].map(|i| [i, 0, 0, 0]);
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut wrong = Vec::new();
        run_cases_with(&shader, &cases, Some(typed), |backend, [i, ..], got| {
            let want = u32::from_le_bytes(std::array::from_fn(|b| bytes[i as usize + b]));
            if got != want {
                wrong.push(format!("{backend}: byte {i}: {got:#x}, want {want:#x}"));
            }
        });
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// `tbuffer_load_format_d16_xy` packs its two 16-bit channels into one
    /// VGPR, low half first (RDNA ISA 8.1.4, "D16 Instructions"): 16_16_FLOAT
    /// 0x40003C00 loads as 0x40003C00, 16_16_UINT as itself, and 8_8_UNORM
    /// (0xFF, 0x00) as the halves (1.0, 0.0).
    #[test]
    fn d16_tbuffer_loads_pack_two_halves_per_vgpr() {
        let cases = [
            (29u8, 0x4000_3C00u32, 0x4000_3C00u32), // 16_16_FLOAT
            (27, 0xBEEF_1234, 0xBEEF_1234),        // 16_16_UINT
            (14, 0x00FF, 0x3C00),                  // 8_8_UNORM
            (15, 0x807F, 0xBC00_3C00),             // 8_8_SNORM
            (16, 0x0201, 0x4000_3C00),             // 8_8_USCALED
            (17, 0xFE01, 0xC000_3C00),             // 8_8_SSCALED
            (22, 0x3FC0_0000, 0x3E00),             // 32_FLOAT, missing Y
        ];
        for (format, stored, want) in cases {
            let shader = tbuffer_load_of_v1(0x9, format);
            run_cases(&shader, &[[stored, 0, 0, 0]], |backend, _, got| {
                assert_eq!(got, want, "{backend}: format {format} of {stored:#x}: {got:#010x}, want {want:#010x}");
            });
        }
    }

    /// An indexed `tbuffer` load (`idxen`) reads at index times the
    /// descriptor's stride plus the offset (RDNA ISA 8.1.5, linear buffer
    /// addressing): index 2, stride 16, offset 4 is byte 36.
    #[test]
    fn indexed_tbuffer_loads_read_at_index_times_stride() {
        // buffer_store_dword v1, off, s[8:11], 0 offset:36; v_mov_b32 v5, 2;
        // tbuffer_load_format_x v0, v5, s[8:11], 0 idxen format:32_UINT offset:4.
        let mut body = buffer_store_dword(1, 8, 36).to_vec();
        body.push(vop1(0x001, 5, 130));
        body.extend(mtbuf_at(0, 0, 5, 8, 20, true, 4));
        let shader = build_cs_full(&body, false, [1, 1, 1], false, false, None, 16, |_| {});
        run_cases(&shader, &[[0xC0FF_EE01, 0, 0, 0]], |backend, _, got| {
            assert_eq!(got, 0xC0FF_EE01, "{backend}: {got:#010x}");
        });
    }

    /// The channels a `tbuffer` load asks for past its format's are 0, W
    /// included: the instruction's DST_SEL is the identity, "X000, XY00,
    /// XYZ0, or XYZW" by the format's channels (RDNA ISA 8.1.4, Table 31),
    /// for integer and float formats alike: `tbuffer_load_format_xyzw` of
    /// 32_UINT 7 is (7, 0, 0, 0), of 32_FLOAT 1.0 (1.0, 0, 0, 0).
    #[test]
    fn tbuffer_loads_fill_missing_channels_with_zero() {
        for (format, stored) in [(20u8, 7u32), (22, 1.0f32.to_bits())] {
            for k in 0..4u8 {
                // buffer_store_dword v1; tbuffer_load_format_xyzw v[4:7]; v_mov_b32 v0, v<4 + k>.
                let mut body = buffer_store_dword(1, 8, 0).to_vec();
                body.extend(mtbuf(3, 4, 8, format));
                body.push(vop1(0x001, 0, vgpr(4 + k)));
                let shader = build_valu_cs(&body);
                let want = if k == 0 { stored } else { 0 };
                run_cases(&shader, &[[stored, 0, 0, 0]], |backend, _, got| {
                    assert_eq!(got, want, "{backend}: format {format}, channel {k}: {got:#x}, want {want:#x}");
                });
            }
        }
    }

    }
    const VCC_LO: u32 = 106;
    const EXEC_LO: u32 = 126;
    /// VOPC `v_cmp_eq_u32 vcc_lo, k, v0` (`k` an inline constant 0..=64; v0: the thread's id).
    const fn v_cmp_eq_v0(k: u32) -> u32 {
        0x7C00_0000 | 0xC2 << 17 | (128 + k)
    }
    /// SOP1 `s_and_saveexec_b32 s<sdst>, vcc_lo`.
    const fn s_and_saveexec_vcc(sdst: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x3C << 8 | VCC_LO
    }
    /// SOP2 `s_or_b32 exec_lo, exec_lo, s<s>`.
    const fn s_or_exec(s: u32) -> u32 {
        0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
    }
    /// SOPP `s_cbranch_execz` `skip` dwords ahead of the next instruction.
    const fn s_cbranch_execz(skip: u32) -> u32 {
        0xBF80_0000 | 8 << 16 | skip
    }

    /// SOPP `s_barrier`.
    const S_BARRIER: u32 = 0xBF8A_0000;
    /// SOP1 `s_and_saveexec_b64 s[sdst:sdst+1], vcc`.
    const fn s_and_saveexec_vcc64(sdst: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x24 << 8 | VCC_LO
    }
    /// SOP2 `s_or_b64 exec, exec, s[s:s+1]`.
    const fn s_or_exec64(s: u32) -> u32 {
        0x8000_0000 | 0x11 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
    }
    /// SOP1 `s_mov_b64 exec, src` (an SGPR pair or an inline constant).
    const fn s_mov_exec64(src: u32) -> u32 {
        0xBE80_0000 | EXEC_LO << 16 | 0x04 << 8 | src
    }

    /// A wave64 group's EXEC restored from the copy `s_and_saveexec_b64` kept (every lane) is
    /// followed as a lane mask, with no number made of it: the translation is that of EXEC
    /// set to every lane. (`v_mbcnt` makes the program's lanes the console's; only a geometry
    /// program's EXEC, its GS lanes, is read as a number.)
    #[test]
    fn a_compute_programs_exec_restored_from_its_saved_copy_is_no_number() {
        let restore = |src: u32| {
            // v_mbcnt_lo_u32_b32 v2, -1, 0; v0 += v2 in lane 0
            let mut body = vec![0xD765_0002, 193 | 128 << 9, v_cmp_eq_v0(0), s_and_saveexec_vcc64(20)];
            body.extend([vop2(0x25, 0, vgpr(2), 0), s_mov_exec64(src)]);
            build_cs_with(&body, false, [64, 1, 1], true, true).dxil
        };
        assert!(restore(20) == restore(193), "EXEC restored from s[20:21] translates otherwise than set to -1");
    }

    /// The heap handles (`(sampler, nonuniform)`) that translating `body` (a wave64 program
    /// with `wave64`) in a group of `threads` as `emit` does makes, and how many branches it
    /// took wave-wide. `host_wave32`: on a host whose widest wave is 32 lanes.
    #[cfg(test)]
    fn translated(body: &[u32], threads: u32, wave64: bool, host_wave32: bool) -> (Vec<(bool, bool)>, usize) {
        super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        super::super::WIDENED.set(0);
        let was = lower::TEST_HOST_WAVE32.replace(Some(host_wave32));
        build_cs_with(body, false, [threads, 1, 1], wave64, true);
        lower::TEST_HOST_WAVE32.set(was);
        let handles = super::super::shader::HEAP_HANDLES.with(|h| h.take());
        assert!(!handles.is_empty(), "no heap handle made");
        (handles, super::super::WIDENED.get())
    }

    /// [`translated`] for a wave32 program in a group of 32 threads.
    #[cfg(test)]
    fn handles_of(body: &[u32]) -> (Vec<(bool, bool)>, usize) {
        translated(body, 32, false, false)
    }

    fn all_uniform(handles: &[(bool, bool)]) -> bool {
        handles.iter().all(|&(_, nonuniform)| !nonuniform)
    }

    fn all_non_uniform(handles: &[(bool, bool)]) -> bool {
        handles.iter().all(|&(_, nonuniform)| nonuniform)
    }

    /// SMEM [`s_load_dwordx4`] of the table's next descriptor (byte 32): not the one first
    /// loaded, so a join of the two may differ between lanes.
    const fn s_load_next(dst: u8, base: u8) -> [u32; 2] {
        let [a, b] = s_load_dwordx4(dst, base);
        [a, b | 32]
    }

    /// A descriptor loaded again in a region that lanes skip on their own (`s_and_saveexec`
    /// of a per-lane compare, `s_cbranch_execz`), used after the join: a phi of two edges,
    /// the skip's and the region's.
    fn per_lane_skip() -> Vec<u32> {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_next(8, 4));
        body.push(s_or_exec(20));
        body
    }

    /// [`per_lane_skip`] in wave64 form (`s_and_saveexec_b64`, `s_or_b64 exec`).
    fn per_lane_skip64() -> Vec<u32> {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc64(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_next(8, 4));
        body.push(s_or_exec64(20));
        body
    }

    /// [`per_lane_skip`]: the descriptor phi joins the skip's edge and the region's. On the
    /// console the region's scalar load runs once for the wave; the lowering asks for the skip
    /// to be the wave's, the retry takes that one branch wave-wide, and the joined descriptor
    /// is the wave's one, a uniform handle.
    #[test]
    fn a_descriptor_joined_from_two_edges_after_a_per_lane_skip_takes_the_skip_wave_wide() {
        let (handles, widened) = handles_of(&per_lane_skip());
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// Per-lane skips one inside the other, each loading the descriptor: both taken
    /// wave-wide, uniform.
    #[test]
    fn a_descriptor_joined_after_nested_per_lane_skips_takes_both_wave_wide() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(8)];
        body.extend_from_slice(&s_load_next(8, 4));
        body.extend([v_cmp_eq_v0(1), s_and_saveexec_vcc(21), s_cbranch_execz(2)]);
        body.extend_from_slice(&s_load_next(8, 4));
        body.extend([s_or_exec(21), s_or_exec(20)]);
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 2, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// [`per_lane_skip`] with the region's load of the descriptor from the address it was first
    /// loaded from: both ways into the join bring one descriptor, a uniform handle, and no skip
    /// is taken wave-wide.
    #[test]
    fn a_descriptor_loaded_from_one_address_both_ways_into_a_join_needs_no_wave_wide_skip() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec(20));
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 0, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave32 program on a wave32 host in a group of one wave: the console wave is the
    /// host's, the skip is taken wave-wide.
    #[test]
    fn a_wave32_join_on_a_wave32_host_takes_the_skip_wave_wide() {
        let (handles, widened) = translated(&per_lane_skip(), 32, false, true);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave64 program on a host of 64-lane waves in a group of one wave: the console wave is
    /// the host's, the skip is taken wave-wide.
    #[test]
    fn a_wave64_join_on_a_wave64_host_takes_the_skip_wave_wide() {
        let (handles, widened) = translated(&per_lane_skip64(), 64, true, false);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A descriptor at an offset a first-lane read gave, in a wave32 group of two console
    /// waves on a host of 64-lane waves: each half reads its own first lane, so the two
    /// waves' descriptors may differ in one host wave, and the handle is non-uniform.
    #[test]
    fn a_descriptor_at_a_first_lanes_offset_in_a_host_wave_of_two_is_non_uniform() {
        let mut body = vec![vop1(0x002, 16, 256)]; // v_readfirstlane_b32 s16, v0
        body.extend_from_slice(&s_load_dwordx4_at(8, 4, 16));
        let (handles, _) = translated(&body, 64, false, false);
        assert!(all_non_uniform(&handles), "{handles:?}");
    }

    /// The same joins in groups of several console waves (four of 32 lanes, on either host;
    /// two of 64 on a wave64 host): each wave would take the skip on its own, so it is not
    /// taken wave-wide. Each lane keeps its own descriptor (non-uniform), nothing is asked of
    /// the retry, and the program is still translated.
    #[test]
    fn a_join_in_a_group_of_several_waves_falls_back_to_non_uniform() {
        for (body, threads, wave64, host_wave32) in [
            (per_lane_skip(), 128, false, true),
            (per_lane_skip(), 128, false, false),
            (per_lane_skip64(), 128, true, false),
        ] {
            let (handles, widened) = translated(&body, threads, wave64, host_wave32);
            let case = format!("{threads} threads, wave64 {wave64}, wave32 host {host_wave32}");
            assert_eq!(widened, 0, "{case}: {handles:?}");
            assert!(all_non_uniform(&handles), "{case}: {handles:?}");
        }
    }

    /// [`per_lane_skip`] with a group barrier (`s_barrier`) in the skipped region, in a group of
    /// four waves: taking the skip wave-wide would leave the barrier to the waves with a lane
    /// in the region, and the group would wait for the others forever. Not widened: each
    /// lane's own descriptor, non-uniform, and still a translation.
    #[test]
    fn a_join_after_a_skip_holding_a_group_barrier_in_several_waves_falls_back_to_non_uniform() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(3)];
        body.extend_from_slice(&s_load_next(8, 4));
        body.extend([S_BARRIER, s_or_exec(20)]);
        for host_wave32 in [true, false] {
            let (handles, widened) = translated(&body, 128, false, host_wave32);
            assert_eq!(widened, 0, "wave32 host {host_wave32}: {handles:?}");
            assert!(all_non_uniform(&handles), "wave32 host {host_wave32}: {handles:?}");
        }
    }

    /// A panic inside [`lower::with_split_joins`] (caught, as a compile worker does) leaves the
    /// setting it found: the next program on the thread is widened again, and inside an outer
    /// `with_split_joins` it stays per-lane.
    #[test]
    fn a_panic_inside_with_split_joins_restores_the_setting_before() {
        let caught = std::panic::catch_unwind(|| lower::with_split_joins(|| panic!("a lowering that panics")));
        assert!(caught.is_err());
        let (handles, widened) = handles_of(&per_lane_skip());
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
        lower::with_split_joins(|| {
            let caught = std::panic::catch_unwind(|| lower::with_split_joins(|| panic!("a lowering that panics")));
            assert!(caught.is_err());
            let (handles, widened) = handles_of(&per_lane_skip());
            assert_eq!(widened, 0, "{handles:?}");
            assert!(all_non_uniform(&handles), "{handles:?}");
        });
    }

    /// A console mesh program of one wave of 32 lanes with a raw buffer view in its table (user
    /// data 0, so `s8` after the 8 system SGPRs: [`HwStage::user_sgpr`]): `s[12:15]` holds the
    /// view's descriptor, the lane's number is in `v0`, then `body` runs and every lane stores
    /// `v0` through `s[12:15]`. It exports nothing. Translated as `emit` does, and validated
    /// where `dxil.dll` is. The heap handles it made.
    #[cfg(test)]
    fn mesh_handles_of(body: &[u32]) -> Vec<(bool, bool)> {
        let mut words = vec![s_mov_b32(9, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(12, 8));
        // v_mbcnt_lo_u32_b32 v0, -1, 0
        words.extend([0xD765_0000, 193 | 128 << 9]);
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 12, 0));
        words.push(S_ENDPGM);
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: Vec::new(),
                clip_cntl: 0,
                threads: 32,
                max_vertices: 3,
                max_primitives: 1,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        super::super::WIDENED.set(0);
        let shader = crate::emit::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        assert_eq!(shader.stage, HwStage::Ms);
        assert_eq!(super::super::WIDENED.get(), 0, "a mesh program is not widened");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let handles = super::super::shader::HEAP_HANDLES.with(|h| h.take());
        assert!(!handles.is_empty(), "no heap handle made");
        handles
    }

    /// [`per_lane_skip`] in a mesh program (the descriptor `s[12:15]`, loaded again in the
    /// region from the table at `s[8:9]`): only compute programs take a skip wave-wide, so each
    /// lane keeps its own descriptor (non-uniform) and the mesh program still translates.
    #[test]
    fn a_descriptor_joined_after_a_per_lane_skip_in_a_mesh_program_is_non_uniform() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_next(12, 8));
        body.push(s_or_exec(20));
        let handles = mesh_handles_of(&body);
        assert!(all_non_uniform(&handles), "{handles:?}");
    }

    /// The control for [`a_descriptor_joined_after_a_per_lane_skip_in_a_mesh_program_is_non_uniform`]:
    /// the same mesh program without the skip makes a uniform handle.
    #[test]
    fn a_descriptor_loaded_once_in_a_mesh_program_is_uniform() {
        let handles = mesh_handles_of(&[]);
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave64 program on a wave32 host, in a group of one console wave and of two: each
    /// console wave is two host waves, and such programs go through the forms of their own
    /// (`emit_forms`), so the skip is not taken wave-wide. Each lane keeps its own descriptor
    /// (non-uniform), nothing is asked of the retry, and the program is still translated.
    #[test]
    fn a_wave64_join_split_across_wave32_halves_falls_back_to_non_uniform() {
        for threads in [64, 128] {
            let (handles, widened) = translated(&per_lane_skip64(), threads, true, true);
            assert_eq!(widened, 0, "{threads} threads: {handles:?}");
            assert!(all_non_uniform(&handles), "{threads} threads: {handles:?}");
        }
    }

    /// [`per_lane_skip`] where the skip is not taken wave-wide (the form after the retry
    /// failed): each lane's own descriptor, a non-uniform handle, and still a translation.
    #[test]
    fn a_descriptor_joined_after_a_skip_left_per_lane_falls_back_to_non_uniform() {
        let (handles, widened) = lower::with_split_joins(|| handles_of(&per_lane_skip()));
        assert_eq!(widened, 0, "{handles:?}");
        assert!(all_non_uniform(&handles), "{handles:?}");
    }

    /// The same join after a branch on SCC of a scalar compare: the whole wave goes one way;
    /// uniform, nothing asked.
    #[test]
    fn a_descriptor_joined_after_a_scalar_branch_stays_uniform() {
        let mut body = vec![
            // s_cmp_eq_u32 s0, 0
            0xBF00_0000 | 0x06 << 16 | 128 << 8,
            // s_cbranch_scc0 over the load
            0xBF80_0000 | 4 << 16 | 2,
        ];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 0, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// [`per_lane_skip`] with another scalar the region writes (`s12`) read past the join: with
    /// the skip the wave's, every lane holds the wave's `s12` as on the console; uniform.
    #[test]
    fn a_descriptor_joined_beside_another_escaping_scalar_is_uniform_once_the_skip_is_the_waves() {
        let mut body = vec![s_mov_b32(12, 128), v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(3)];
        body.extend_from_slice(&s_load_next(8, 4));
        body.extend([s_mov_b32(12, 133), s_or_exec(20), vop1(0x001, 0, sgpr(12))]);
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// [`per_lane_skip`] taken by `s_cbranch_execnz` (the region runs only when no lane is left
    /// in the mask): wave-wide too, uniform.
    #[test]
    fn a_descriptor_joined_after_an_execnz_skip_is_uniform_once_the_skip_is_the_waves() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), 0xBF80_0000 | 9 << 16 | 2];
        body.extend_from_slice(&s_load_next(8, 4));
        body.push(s_or_exec(20));
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    #[cfg(windows)]
    mod d3d12_two_views {
        use super::*;

        /// A one-group console compute program of 32 threads (wave32) with two raw buffer views in
    /// its table, at table bytes 0 and 32 (`s4` the table, `s0..s3` root constants): `s[8:11]`
    /// holds the first view's descriptor, then `body` runs. Translated as `emit` does, and
    /// validated where `dxil.dll` is.
    fn build_two_view_cs(body: &[u32]) -> HostShader {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(body);
        words.push(S_ENDPGM);
        let used = |at: u32| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: at,
            lower_bound: at / 8,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
            ],
            used: vec![used(0), used(8)],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        // (as `emit` translates it, its retries included)
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        let shader = crate::emit::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// Runs `shader` (from [`build_two_view_cs`]) as one group of 32 threads on `host`, the
    /// table's first view the raw buffer view of bytes 0..256 of a buffer (heap slot 0), the
    /// second that of bytes 256..512 (slot 1); the table's list (t252) names them. The buffer's
    /// 128 dwords after the run.
    fn run_two_views(host: &Host, shader: &HostShader) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the list's resources
        // outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(|e| e.to_string())?;
            let target = buffer(device, 512, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, 512, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            // (the root signature indexes the sampler heap too: one must be bound)
            let samplers: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            for k in 0..2u64 {
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 64 * k,
                            NumElements: 64,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k as usize * step };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            // the table's list: the descriptor at table byte b is the view at the slot in dword b / 32
            let lists = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            lists.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 256);
            p.cast::<u32>().add(1).write(1);
            lists.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone()), Some(samplers.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == crate::emit::SLOT_TABLES => list.SetComputeRootShaderResourceView(param, lists.GetGPUVirtualAddress()),
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            let mut ud = vec![0u32; dwords];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) | (RootType::Table, 1) => 0,
                    (RootType::Other(crate::emit::USER_VIEW_SLOT | crate::emit::USER_VIEW_HOST_SLOT), 1) => u32::from(u.dword == 8),
                    (RootType::Other(crate::emit::USER_VIEW_AT), 1) => 0,
                    other => return Err(format!("unexpected user data {other:?}")),
                };
            }
            list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&back, 0, &target, 0, 512);
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatch did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(p.cast::<u32>(), 128).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// Lanes 0..7 of a wave of 32 load the table's second descriptor in a region the others
    /// skip (`s_and_saveexec` of `v_cmp_gt_u32 8, v0`, `s_cbranch_execz`), and after the join
    /// every lane stores 1 at byte `4 * (lane + 1)` through `s[8:11]`. On the console the
    /// region's scalar load runs once for the wave, so every lane stores through the second
    /// view. Per backend (hardware, WARP): the view each lane stored through; WARP may refuse
    /// the console's wave size.
    #[test]
    fn lanes_that_skipped_a_region_store_through_the_descriptor_it_loaded() {
        const VCC_LO: u32 = 106;
        const EXEC_LO: u32 = 126;
        let body = [
            // v_cmp_gt_u32 vcc_lo, 8, v0
            0x7C00_0000 | 0xC4 << 17 | (128 + 8),
            // s_mov_b32 s13, 32
            s_mov_b32(13, 128 + 32),
            // s_and_saveexec_b32 s20, vcc_lo
            0xBE80_0000 | 20 << 16 | 0x3C << 8 | VCC_LO,
            // s_cbranch_execz over the load
            0xBF80_0000 | 8 << 16 | 2,
            // s_load_dwordx4 s[8:11], s[4:5], s13 (the table's second descriptor)
            s_load_dwordx4_at(8, 4, 13)[0],
            s_load_dwordx4_at(8, 4, 13)[1],
            // s_or_b32 exec_lo, exec_lo, s20
            0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | 20 << 8 | EXEC_LO,
            // v_lshlrev_b32 v1, 2, v0; v_add_nc_u32 v1, 4, v1; v_mov_b32 v2, 1
            0x1A << 25 | 1 << 17 | (128 + 2), // (vsrc1 v0: 0 in bits 9..17)
            0x25 << 25 | 1 << 17 | 1 << 9 | (128 + 4),
            vop1(0x001, 2, 128 + 1),
            // buffer_store_dword v2, v1, s[8:11], 0 offen
            0x38 << 26 | 0x1C << 18 | 1 << 12,
            0x80 << 24 | (8 >> 2) << 16 | 2 << 8 | 1,
        ];
        let shader = build_two_view_cs(&body);
        let mut wrong = Vec::new();
        for (backend, warp) in [("hardware", false), ("WARP", true)] {
            let _one = crate::emit::host::GPU_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("{backend}: no device: {e}");
                    continue;
                }
            };
            // (WARP's waves are not of 32 lanes: a pipeline that keeps the console's wave of 32
            // is refused there)
            if let Err(e) = host.compute_pipeline(&shader) {
                eprintln!("{backend}: no pipeline: {e}");
                continue;
            }
            let words = match run_two_views(&host, &shader) {
                Ok(words) => words,
                Err(e) => panic!("{backend}: {e}"),
            };
            let by: Vec<char> = (0..32)
                .map(|lane| match (words[lane + 1], words[64 + lane + 1]) {
                    (0, 1) => 'B',
                    (1, 0) => 'A',
                    (0, 0) => '-',
                    _ => '?',
                })
                .collect();
            let by: String = by.into_iter().collect();
            eprintln!("{backend}: lanes 0..31 stored through {by}");
            if by != "B".repeat(32) {
                wrong.push(format!("{backend}: a lane that skipped the region stored through another view: {by}"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
    }

    /// MUBUF `buffer_atomic_add` (0x32) or `buffer_atomic_cmpswap` (0x31)
    /// `vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen]`, returning the memory's
    /// value with `glc`.
    const fn buffer_atomic(op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool, glc: bool) -> [u32; 2] {
        let [w0, w1] = mubuf(op, vdata, vaddr, srsrc, idxen, 0);
        [w0 | (glc as u32) << 14, w1]
    }

    /// A buffer atomic (`op`) through a view picked from the heap, at
    /// element 1 of the slot in root constant 3, or at byte 0 of the
    /// table's raw view (`heap` false): the `dx.op` calls and handles it
    /// emits.
    #[cfg(test)]
    fn atomic_ops(op: u8, heap: bool) -> Vec<String> {
        // s7 = 0 (the heap's high dword), v5 = 1 (the element), v0 = 7, v1 = 3.
        let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 129), vop1(0x001, 0, 135), vop1(0x001, 1, 131)];
        let srsrc = if heap {
            body.extend(s_load_dwordx4_at(12, 6, 3));
            12
        } else {
            8
        };
        body.extend(buffer_atomic(op, 0, 5, srsrc, heap, true));
        let (_, ops) = super::super::shader::recording(|| build_cs(&body, heap));
        ops
    }

    fn after<'a>(ops: &'a [String], handle: &str) -> Vec<&'a str> {
        let at = ops.iter().position(|o| o == handle).unwrap_or_else(|| panic!("no {handle} in {ops:?}"));
        ops[at + 1..].iter().map(String::as_str).collect()
    }

    /// An atomic through a view the program picks from the heap is a typed
    /// one at the element where the host's table marks the slot's view as
    /// one of a 32-bit integer format (a typed view on the host, unsigned
    /// or signed as the table says), raw
    /// elsewhere; one through the table's view stays raw alone.
    #[test]
    fn heap_atomics_go_typed_through_integer_views_and_raw_elsewhere() {
        for (op, name) in [(0x32, "atomicBinOp.i32"), (0x31, "atomicCompareExchange.i32")] {
            let ops = atomic_ops(op, true);
            for handle in ["handle 0x100a 0x105", "handle 0x100a 0x104"] {
                let typed = after(&ops, handle);
                assert_eq!(typed.iter().find(|o| o.starts_with("atomic")), Some(&name), "{handle}: {ops:?}");
            }
            assert_eq!(ops.iter().filter(|o| *o == name).count(), 3, "two typed and a raw {name}: {ops:?}");
            assert!(ops.iter().any(|o| o == "handle 0x100b 0x0"), "the raw handle: {ops:?}");

            let ops = atomic_ops(op, false);
            assert!(!ops.iter().any(|o| o.starts_with("handle 0x100a")), "no typed handle: {ops:?}");
            assert_eq!(ops.iter().filter(|o| *o == name).count(), 1, "{ops:?}");
        }
    }

    /// A wave64 program of 64 threads whose lane mask `s[12:13]` (the lanes below root constant
    /// 0) goes round a loop of three passes parked in lanes 0 and 1 of `v8` (`v_writelane_b32`
    /// both halves, `v_readlane_b32` both back), as the console compiler parks scalars when it
    /// runs out of them; lane 0 of `v8` later parks a lone scalar too (root constant 1, read
    /// back into `s21`). Each pass adds the lane's bit of the mask to `v5` where some running
    /// lane has it (`s_and_b64 vcc, exec`, `s_cbranch_vccz`), and copies the mask through
    /// `s[16:17]` in a region the even lanes skip. Each lane stores `v5` at byte
    /// `4 * (lane + 1)`, then `v0 = s21` at byte 0 (the root constant).
    pub fn parked_mask_loop() -> NativeProgram {
        const VCC: u32 = 106;
        const EXEC: u32 = 126;
        let s_mov_b64 = |d: u32, s: u32| 0xBE80_0000 | d << 16 | 4 << 8 | s;
        let v_add_nc_u32 = |d: u32, s0: u16, s1: u32| 0x25 << 25 | d << 17 | s1 << 9 | u32::from(s0);
        let mut body = Vec::new();
        // v_cmp_gt_u32 s[12:13], s0, v0; s_mov_b32 s20, 0; v_mov_b32 v5, 0
        body.extend(vop3(0x0C4, 12, sgpr(0), vgpr(0), 0));
        body.extend([s_mov_b32(20, 0x80), vop1(0x001, 5, 128)]);
        let head = body.len();
        // s_and_b64 vcc, exec, s[12:13]; s_cbranch_vccz over the next three words
        body.extend([0x8000_0000 | 0x0F << 23 | VCC << 16 | 12 << 8 | EXEC, 0xBF80_0000 | 6 << 16 | 3]);
        // v_cndmask_b32 v6, 0, 1, s[12:13]; v_add_nc_u32 v5, v5, v6
        body.extend(vop3(0x101, 6, 128, 129, 12));
        body.push(v_add_nc_u32(5, vgpr(5), 6));
        // v_and_b32 v7, 1, v0; v_cmp_ne_u32 vcc, 0, v7; s_and_saveexec_b64 s[14:15], vcc;
        // s_cbranch_execz over the copies
        body.extend([vop2(0x1B, 7, 129, 0), 0x7C00_0000 | 0xC5 << 17 | 7 << 9 | 128, s_and_saveexec_vcc64(14), s_cbranch_execz(3)]);
        // s_mov_b64 s[16:17], s[12:13]; s_mov_b64 s[12:13], 0; s_mov_b64 s[12:13], s[16:17]
        body.extend([s_mov_b64(16, 12), s_mov_b64(12, 128), s_mov_b64(12, 16)]);
        body.push(s_or_exec64(14));
        // v_writelane_b32 v8, s12, 0; v_writelane_b32 v8, s13, 1; s_mov_b64 s[12:13], 0;
        // v_readlane_b32 s12, v8, 0; v_readlane_b32 s13, v8, 1
        body.extend(vop3(0x361, 8, sgpr(12), 128, 0));
        body.extend(vop3(0x361, 8, sgpr(13), 129, 0));
        body.push(s_mov_b64(12, 128));
        body.extend(vop3(0x360, 12, vgpr(8), 128, 0));
        body.extend(vop3(0x360, 13, vgpr(8), 129, 0));
        // s_add_u32 s20, s20, 1; s_cmp_lt_u32 s20, 3; s_cbranch_scc1 to the head
        body.extend([0x8000_0000 | 20 << 16 | 129 << 8 | 20, 0xBF0A_0000 | 131 << 8 | 20]);
        let back = head as i32 - body.len() as i32 - 1;
        body.push(0xBF85_0000 | (back as u32 & 0xFFFF));
        // v_writelane_b32 v8, s1, 0; v_readlane_b32 s21, v8, 0
        body.extend(vop3(0x361, 8, sgpr(1), 128, 0));
        body.extend(vop3(0x360, 21, vgpr(8), 128, 0));
        // v_lshlrev_b32 v6, 2, v0; v_add_nc_u32 v6, 4, v6; buffer_store_dword v5, v6, s[8:11], 0 offen
        body.extend([vop2(0x1A, 6, 130, 0), v_add_nc_u32(6, 132, 6)]);
        body.extend([0x38 << 26 | 0x1C << 18 | 1 << 12, 0x80 << 24 | (8 >> 2) << 16 | 5 << 8 | 6]);
        // v_mov_b32 v0, s21
        body.push(vop1(0x001, 0, sgpr(21)));
        let mut native = console_cs(&body, false, [64, 1, 1], true, None, 0);
        native.vgprs = 16;
        native
    }

    /// `native` as `emit` translates it, on a host of 64-lane waves.
    #[cfg(test)]
    fn translated_for_wave64(native: &NativeProgram) -> HostShader {
        translated_on(native, false)
    }

    /// `native` as `emit` translates it, on a host of 32-lane waves (`wave32`) or 64-lane ones.
    #[cfg(test)]
    fn translated_on(native: &NativeProgram, wave32: bool) -> HostShader {
        let p = crate::spill::build(native).expect("build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, native).expect("io::raise");
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        let was = lower::TEST_HOST_WAVE32.replace(Some(wave32));
        let shader = crate::emit::emit(&c, native, &p, &st, &io, &res);
        lower::TEST_HOST_WAVE32.set(was);
        let shader = shader.expect("emit");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// The parked mask comes back as the mask it is (`ir::unspill` moves lanes 0 and 1 as a
    /// pair where they are saved and restored together, though lane 0 also parks a lone
    /// scalar), so the program translates; with its halves back as two numbers the mask joined
    /// at the loop's head was data read where not every lane runs, and it did not.
    #[test]
    fn a_lane_mask_parked_beside_a_lone_scalar_translates() {
        translated_for_wave64(&parked_mask_loop());
    }

    /// Root constants of the runs of [`parked_mask_loop`]: the lanes counted (below the first),
    /// the scalar parked alone.
    pub const PARKED_MASK_CASES: [[u32; 4]; 6] =
        [[0, 7, 0, 0], [1, 8, 0, 0], [37, 9, 0, 0], [63, 10, 0, 0], [64, 11, 0, 0], [200, 12, 0, 0]];

    /// What [`parked_mask_loop`] stores for root constants `case`, worked out by hand: the scalar
    /// parked alone at byte 0, then each lane's count, 3 for a lane below the first constant.
    pub fn parked_mask_want(case: [u32; 4]) -> Vec<u32> {
        let [below, lone, ..] = case;
        std::iter::once(lone).chain((0..64).map(|lane| if lane < below { 3 } else { 0 })).collect()
    }

    /// A counter of 4-byte records (the table's view of stride 4): `COUNTER` stored to records 0
    /// and 1, one added to the record root constant 0 names (`buffer_atomic_add v5, v1, s[8:11]
    /// idxen`), then record 0 loaded into `v0` for the store. GenerateShaderBins adds to its
    /// counter at index 2^31 so: past the view's records, the console adds nothing, where the
    /// host took 2^31 × 4, wrapped, for byte 0 and added one to record 0.
    pub fn counter_add() -> NativeProgram {
        let mut body = vec![vop1(0x001, 6, 255), COUNTER];
        body.extend(buffer_store_dword(6, 8, 0));
        body.extend(buffer_store_dword(6, 8, 4));
        body.push(vop1(0x001, 5, 129));
        body.extend(mubuf(0x32, 5, 1, 8, true, 0));
        body.extend(mubuf(0x0C, 0, 0, 8, false, 0));
        console_cs(&body, false, [1, 1, 1], false, None, 4)
    }

    const COUNTER: u32 = 0xC0FF_EE00;

    /// Root constants of the runs of [`counter_add`]: records 0 and 1, then indices whose
    /// bytes wrap at 32 bits onto them.
    pub const COUNTER_CASES: [[u32; 4]; 4] = [[0, 0, 0, 0], [1, 0, 0, 0], [0x8000_0000, 0, 0, 0], [0x8000_0001, 0, 0, 0]];

    /// What [`counter_add`] leaves in records 0 and 1: one more in the record the index names.
    pub fn counter_want([index, ..]: [u32; 4]) -> Vec<u32> {
        (0..2).map(|k| COUNTER + u32::from(index == k)).collect()
    }

    /// [`counter_add`] on the host GPU, as in the interpreter: an index whose byte passes
    /// 2^32 adds nothing (`element_byte` bounds it), not one to the record it wraps onto.
    #[cfg(windows)]
    #[test]
    fn an_index_past_the_records_adds_nothing_on_the_gpu() {
        let shader = lower_validated(&counter_add());
        d3d12_cases::run_dwords_cases(&shader, &COUNTER_CASES, 2, |backend, i, got| {
            let case = COUNTER_CASES[i];
            assert_eq!(got, &counter_want(case)[..], "{backend}: case {case:x?}");
        });
    }

    /// A raw buffer by index (the table's view of stride 1): `COUNTER` stored to dwords 0 to 2,
    /// then `buffer_load_dword v0, v1, s[8:11] idxen offset:8` (the index is the byte). An
    /// index whose byte with the offset passes 2^32 is past the view's bytes on the console.
    pub fn raw_index_load() -> NativeProgram {
        let mut body = vec![vop1(0x001, 6, 255), COUNTER];
        for byte in [0, 4, 8] {
            body.extend(buffer_store_dword(6, 8, byte));
        }
        body.extend(mubuf(0x0C, 0, 1, 8, true, 8));
        console_cs(&body, false, [1, 1, 1], false, None, 1)
    }

    /// Root constants of the runs of [`raw_index_load`]: byte 8, then bytes 2^32 and 2^32 + 4,
    /// which wrap onto dwords 0 and 1.
    pub const RAW_INDEX_CASES: [[u32; 4]; 3] = [[0, 0, 0, 0], [0xFFFF_FFF8, 0, 0, 0], [0xFFFF_FFFC, 0, 0, 0]];

    /// What [`raw_index_load`] loads: dword 2 at index 0, nothing past 2^32.
    pub fn raw_index_want([index, ..]: [u32; 4]) -> u32 {
        if index == 0 { COUNTER } else { 0 }
    }

    /// [`raw_index_load`] on the host GPU, as in the interpreter: an index whose byte passes
    /// 2^32 with the offset reads 0, not the dword it wraps onto.
    #[cfg(windows)]
    #[test]
    fn a_raw_index_past_2_32_reads_zero_on_the_gpu() {
        let shader = lower_validated(&raw_index_load());
        d3d12_cases::run_dwords_cases(&shader, &RAW_INDEX_CASES, 1, |backend, i, got| {
            let case = RAW_INDEX_CASES[i];
            assert_eq!(got, [raw_index_want(case)], "{backend}: case {case:x?}");
        });
    }

    /// The dwords [`unaligned_access`] stores at bytes 28 to 43 first, and the dword it stores
    /// after them.
    const UNALIGNED_BYTES: [u32; 4] = [0x0403_0201, 0x4433_2211, 0x8877_6655, 0xCCBB_AA99];
    const UNALIGNED_DWORD: u32 = 0xF0E0_D0C0;

    /// [`UNALIGNED_BYTES`] stored, then `buffer_store_dword v7, v1, s[8:11] offen offset:37`
    /// (v7 [`UNALIGNED_DWORD`], v1 root constant 0) and `buffer_load_dwordx2 v[5:6], v1, s[8:11]
    /// offen offset:32`, `v5` to byte 0 and `v6` to byte 4: an offset whose constant part is not
    /// a multiple of 4, as e99d19aac5b0bcb4 writes, and one whose register part is not, as
    /// 1162a5a999c82101 reads a byte from a table.
    fn unaligned_access() -> NativeProgram {
        let mut body = Vec::new();
        for (k, x) in UNALIGNED_BYTES.into_iter().enumerate() {
            body.extend([vop1(0x001, 5, 255), x]);
            body.extend(buffer_store_dword(5, 8, 28 + 4 * k as u16));
        }
        body.extend([vop1(0x001, 7, 255), UNALIGNED_DWORD]);
        for [w0, w1] in [mubuf(0x1C, 7, 1, 8, false, 37), mubuf(0x0D, 5, 1, 8, false, 32)] {
            body.extend([w0 | 1 << 12, w1]);
        }
        body.push(vop1(0x001, 0, vgpr(5)));
        body.extend(buffer_store_dword(6, 8, 4));
        console_cs(&body, false, [1, 1, 1], false, None, 0)
    }

    /// [`unaligned_access`] on the host GPU: the exact bytes stored at 37 to 40 and loaded at 32
    /// to 35, as the console takes them, where the host's raw accesses take a byte down to a
    /// dword's start.
    #[cfg(windows)]
    #[test]
    fn accesses_at_odd_offsets_take_the_exact_bytes_on_the_gpu() {
        let shader = lower_validated(&unaligned_access());
        let cases = [0, 1, 2, 3].map(|r| [r, 0, 0, 0]);
        d3d12_cases::run_dwords_cases(&shader, &cases, 2, |backend, i, got| {
            let mut bytes: Vec<u8> = UNALIGNED_BYTES.iter().flat_map(|x| x.to_le_bytes()).collect();
            bytes[37 + i - 28..41 + i - 28].copy_from_slice(&UNALIGNED_DWORD.to_le_bytes());
            let at = 32 + i - 28;
            let want: Vec<u32> = (0..2).map(|k| u32::from_le_bytes(std::array::from_fn(|b| bytes[at + 4 * k + b]))).collect();
            assert_eq!(got, &want[..], "{backend}: root constant {i}");
        });
    }

    /// A wave64 program in a group of 40 threads, on a host of 32-lane waves: each lane stores
    /// its quad neighbour's number (`v_mov_b32_dpp quad_perm:[1,0,3,2]`, which splits the
    /// console wave into two host waves) at byte `4 * (lane + 1)`. Every lane stores: the host
    /// wave of 8 lanes holds console threads 32 to 39 whichever wave takes its threads first
    /// (it took 0 to 7 on the 2070 and WARP, threads 24 to 31 storing nothing).
    #[cfg(windows)]
    #[test]
    fn a_groups_last_short_wave_holds_its_last_threads_on_the_gpu() {
        // v_mov_b32_dpp v5, v0 quad_perm:[1,0,3,2] bound_ctrl:1; v_lshlrev_b32 v6, 2, v0;
        // v_add_nc_u32 v6, 4, v6; buffer_store_dword v5, v6, s[8:11], 0 offen; v_mov_b32 v0, 0
        let mut body = vec![vop1(0x001, 5, 0xFA), 0xFF08_B100];
        body.extend([vop2(0x1A, 6, 130, 0), 0x25 << 25 | 6 << 17 | 6 << 9 | 132]);
        body.extend([0x38 << 26 | 0x1C << 18 | 1 << 12, 0x80 << 24 | (8 >> 2) << 16 | 5 << 8 | 6]);
        body.push(vop1(0x001, 0, 128));
        let shader = translated_on(&console_cs(&body, false, [40, 1, 1], true, None, 0), true);
        let want: Vec<u32> = std::iter::once(0).chain((0..64).map(|l| if l < 40 { l ^ 1 } else { 0 })).collect();
        d3d12_cases::run_dwords_cases(&shader, &[[0; 4]], 65, |backend, _, got| assert_eq!(got, &want[..], "{backend}"));
    }

    /// A wave64 group of 64 threads on a host of 32-lane waves: each lane adds 1 to an LDS
    /// dword it zeroed (`ds_write_b32`, `ds_add_rtn_u32`) and stores the old value at byte
    /// `4 * (lane + 1)`. The console adds lane by lane, so lanes 0..31 get 0..31 and the high
    /// half's base is 32: the low half's host wave adds first, whichever wave the GPU runs first.
    #[cfg(windows)]
    #[test]
    fn a_split_waves_low_half_takes_its_lds_atomic_first_on_the_gpu() {
        // v_mov_b32 v5, 0; v_mov_b32 v6, 0; v_mov_b32 v7, 1; ds_write_b32 v6, v5;
        // ds_add_rtn_u32 v5, v6, v7
        let mut body = vec![vop1(0x001, 5, 128), vop1(0x001, 6, 128), vop1(0x001, 7, 129)];
        body.extend([0x36 << 26 | 0x0D << 18, 5 << 8 | 6, 0x36 << 26 | 0x20 << 18, 5 << 24 | 7 << 8 | 6]);
        // v_lshlrev_b32 v6, 2, v0; v_add_nc_u32 v6, 4, v6; buffer_store_dword v5, v6, s[8:11], 0
        // offen; v_mov_b32 v0, 0
        body.extend([vop2(0x1A, 6, 130, 0), 0x25 << 25 | 6 << 17 | 6 << 9 | 132]);
        body.extend([0x38 << 26 | 0x1C << 18 | 1 << 12, 0x80 << 24 | (8 >> 2) << 16 | 5 << 8 | 6]);
        body.push(vop1(0x001, 0, 128));
        let mut native = console_cs(&body, false, [64, 1, 1], true, None, 0);
        native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 15, threads: [64, 1, 1] });
        let shader = translated_on(&native, true);
        d3d12_cases::run_dwords_cases(&shader, &[[0; 4]; 16], 65, |backend, i, got| {
            let mut sorted = got[1..].to_vec();
            sorted.sort_unstable();
            let low = got[1..].iter().enumerate().all(|(l, &x)| (x < 32) == (l < 32));
            assert!(low && sorted == (0..64).collect::<Vec<u32>>(), "{backend}, run {i}: {got:?}");
        });
    }

    /// [`a_split_waves_low_half_takes_its_lds_atomic_first_on_the_gpu`]'s atomic in a loop each
    /// lane leaves on its own (lane `l` goes round `l % 4 + 1` times), in a group of two console
    /// waves: no form takes the loop wave-wide ([`super::super::widen`] refuses such a group), so
    /// the halves take it unordered as before, a split wave (it meets), not one of 64 lanes,
    /// which the host refuses.
    #[test]
    fn a_returning_lds_atomic_no_form_brings_both_halves_to_stays_split() {
        // (v_mov_b32_dpp v7, v0 quad_perm:[1,0,3,2]: code within a half, which splits the wave)
        let mut body = vec![vop1(0x001, 7, 0xFA), 0xFF08_B100];
        body.extend([vop1(0x001, 5, 128), vop1(0x001, 6, 128), vop1(0x001, 7, 129)]);
        body.extend([0x36 << 26 | 0x0D << 18, 5 << 8 | 6]);
        // v_and_b32 v9, 3, v0; v_add_nc_u32 v9, 1, v9; s_mov_b64 s[20:21], exec
        body.extend([vop2(0x1B, 9, 131, 0), vop2(0x25, 9, 129, 9), 0xBE80_0000 | 20 << 16 | 0x04 << 8 | EXEC_LO]);
        // loop: ds_add_rtn_u32 v5, v6, v7; v_add_nc_u32 v9, -1, v9; v_cmp_ne_u32 vcc, 0, v9;
        // s_and_b64 exec, exec, vcc; s_cbranch_execnz loop; s_mov_b64 exec, s[20:21]
        body.extend([0x36 << 26 | 0x20 << 18, 5 << 24 | 7 << 8 | 6, vop2(0x25, 9, 193, 9)]);
        body.extend([0x7C00_0000 | 0xC5 << 17 | 9 << 9 | 128, 0x8000_0000 | 0x0F << 23 | EXEC_LO << 16 | VCC_LO << 8 | EXEC_LO]);
        body.extend([0xBF80_0000 | 9 << 16 | 0xFFFA, s_mov_exec64(20)]);
        body.extend([vop2(0x1A, 6, 130, 0), 0x25 << 25 | 6 << 17 | 6 << 9 | 132]);
        body.extend([0x38 << 26 | 0x1C << 18 | 1 << 12, 0x80 << 24 | (8 >> 2) << 16 | 5 << 8 | 6]);
        body.push(vop1(0x001, 0, 128));
        let mut native = console_cs(&body, false, [128, 1, 1], true, None, 0);
        native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 15, threads: [128, 1, 1] });
        native.vgprs = 16;
        let shader = translated_on(&native, true);
        assert!(shader.lds_meetings[0] > 0, "{:?}", shader.lds_meetings);
    }

    /// [`parked_mask_loop`] on the host GPU, as worked out by hand ([`parked_mask_want`]).
    #[cfg(windows)]
    #[test]
    fn a_lane_mask_parked_beside_a_lone_scalar_counts_its_lanes_on_the_gpu() {
        let shader = translated_for_wave64(&parked_mask_loop());
        d3d12_cases::run_dwords_cases(&shader, &PARKED_MASK_CASES, 65, |backend, i, got| {
            let case = PARKED_MASK_CASES[i];
            assert_eq!(got, &parked_mask_want(case)[..], "{backend}: case {case:?}");
        });
    }

    /// A wave64 program of 64 threads in which the lanes outside a set leave (`v_cmpx_le_u32`,
    /// `v_cmpx_gt_u32` and `v_cmpx_ne_u32` on `exec`, then `s_cbranch_execz` to the end): those
    /// from root constant 0 up, below root constant 1, whose bit (of the lane's number mod 32)
    /// is set in root constant 2. The others sum their terms, 16-bit floats, over the wave as
    /// the console compiler writes a wave sum (`s_or_saveexec_b64 -1`, each lane's term or 0
    /// outside the saved EXEC, the `v_add_f16` tree over DPP and `v_permlanex16_b32`, the two
    /// halves added through `v_readlane_b32`): a lane's term is its number plus root constant
    /// 3. Then every lane is back (EXEC as it came), and stores at byte `4 * (lane + 1)` the sum
    /// where it summed, 0 where it left; byte 0 gets 0.
    pub fn sparse_half_sum() -> NativeProgram {
        let v_add_f16 = |src0: u16, vsrc1: u32| 0x32 << 25 | 1 << 17 | vsrc1 << 9 | u32::from(src0);
        let dpp8 = |sel: [u32; 8]| sel.iter().enumerate().fold(1, |w, (i, &l)| w | l << (8 + 3 * i));
        let mut tail = Vec::new();
        // v_mov_b32 v8, 0; v_add_nc_u32 v9, s3, v0; v_cvt_f16_u16 v8, v9
        tail.extend([vop1(0x001, 8, 128), 0x25 << 25 | 9 << 17 | 3, vop1(0x050, 8, vgpr(9))]);
        // s_or_saveexec_b64 s[14:15], -1; v_cndmask_b32 v1, 0, v8, s[14:15]
        tail.push(0xBE8E_25C1);
        tail.extend(vop3(0x101, 1, 128, vgpr(8), 14));
        // v_add_f16 v1, v1, v1 with dpp8 [1,0,3,2,5,4,7,6], [2,2,0,0,6,6,4,4], [4,4,4,4,0,0,0,0];
        // v_add_f16 v1, v1, v1 row_mirror bound_ctrl:1
        for sel in [[1, 0, 3, 2, 5, 4, 7, 6], [2, 2, 0, 0, 6, 6, 4, 4], [4, 4, 4, 4, 0, 0, 0, 0]] {
            tail.extend([v_add_f16(0xE9, 1), dpp8(sel)]);
        }
        tail.extend([v_add_f16(0xFA, 1), 0xFF09_4001]);
        // v_permlanex16_b32 v2, v1, 0, 0; v_add_f16 v1, v2, v1; v_readlane_b32 s16, v1, 32;
        // v_add_f16 v1, s16, v1; v_readlane_b32 s16, v1, 0; s_mov_b64 exec, s[14:15]
        tail.extend(vop3(0x378, 2, vgpr(1), 128, 128));
        tail.push(v_add_f16(vgpr(2), 1));
        tail.extend(vop3(0x360, 16, vgpr(1), 160, 0));
        tail.push(v_add_f16(sgpr(16), 1));
        tail.extend(vop3(0x360, 16, vgpr(1), 128, 0));
        // s_mov_b64 exec, s[14:15]; v_mov_b32 v5, s16
        tail.extend([0xBEFE_040E, vop1(0x001, 5, sgpr(16))]);
        // s_mov_b64 s[18:19], exec; v_mov_b32 v5, 0;
        // v_cmpx_le_u32 exec, s0, v0; v_cmpx_gt_u32 exec, s1, v0; v_mov_b32 v9, s2;
        // v_lshrrev_b32 v9, v0, v9; v_and_b32 v9, 1, v9; v_cmpx_ne_u32 exec, 0, v9;
        // s_cbranch_execz to the end of the sum
        let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | op << 17 | vsrc1 << 9 | src0;
        let mut body = vec![0xBE92_047E, vop1(0x001, 5, 128), vopc(0xD3, 0, 0), vopc(0xD4, 1, 0)];
        body.push(vop1(0x001, 9, sgpr(2)));
        body.extend([vop2(0x16, 9, vgpr(0), 9), vop2(0x1B, 9, 129, 9), vopc(0xD5, 128, 9)]);
        body.push(s_cbranch_execz(tail.len() as u32));
        body.extend(tail);
        // s_mov_b64 exec, s[18:19]; v_lshlrev_b32 v6, 2, v0; v_add_nc_u32 v6, 4, v6;
        // buffer_store_dword v5, v6, s[8:11], 0 offen; v_mov_b32 v0, 0
        body.extend([0xBEFE_0412, vop2(0x1A, 6, 130, 0), 0x25 << 25 | 6 << 17 | 6 << 9 | 132]);
        body.extend([0x38 << 26 | 0x1C << 18 | 1 << 12, 0x80 << 24 | (8 >> 2) << 16 | 5 << 8 | 6]);
        body.push(vop1(0x001, 0, 128));
        let mut native = console_cs(&body, false, [64, 1, 1], true, None, 0);
        native.vgprs = 16;
        native
    }

    /// Root constants of the runs of [`sparse_half_sum`]: the lanes that sum (from the first,
    /// below the second, with their bit set in the third) and what a term adds to the lane's
    /// number. From 512 up the partial sums round, so that the order of the additions counts.
    pub const SPARSE_HALF_SUM_CASES: [[u32; 4]; 13] = [
        [0, 64, !0, 0],
        [0, 64, !0, 512],
        [1, 64, !0, 512],
        [0, 1, !0, 512],
        [33, 64, !0, 512],
        // The last lane alone in either half, and a pair across the boundary.
        [31, 32, !0, 512],
        [63, 64, !0, 512],
        [31, 33, !0, 512],
        [5, 40, 0x5555_5555, 512],
        [3, 61, 0x8000_0001, 1000],
        [0, 64, 0xF0F0_0F0F, 512],
        [10, 20, 0x0001_0000, 7],
        [0, 0, !0, 0],
    ];

    /// What [`sparse_half_sum`] stores for root constants `case`, worked out by hand: the
    /// balanced tree of the 64 lanes' terms (+0 for a lane that left), each addition rounded
    /// to the nearest 16-bit float (every sum here exact in 32 bits, so rounding that is
    /// rounding the exact sum), in each running lane's dword.
    pub fn sparse_half_sum_want(case: [u32; 4]) -> Vec<u32> {
        let [from, below, bits, plus] = case;
        let runs = |l: u32| from <= l && l < below && bits >> (l & 31) & 1 == 1;
        // 16-bit floats of positive normal values, and +0
        let wide = |h: u32| if h == 0 { 0.0 } else { f32::from_bits(((h >> 10) + 112) << 23 | (h & 0x3FF) << 13) };
        let narrow = |f: f32| {
            let b = f.to_bits();
            if b == 0 { 0 } else { ((b + 0xFFF + (b >> 13 & 1)) >> 13) - (112 << 10) }
        };
        let mut sums: Vec<u32> = (0..64).map(|l| if runs(l) { narrow((l + plus) as f32) } else { 0 }).collect();
        while sums.len() > 1 {
            sums = sums.chunks(2).map(|p| narrow(wide(p[0]) + wide(p[1]))).collect();
        }
        std::iter::once(0).chain((0..64).map(|l| if runs(l) { sums[0] } else { 0 })).collect()
    }

    /// A wave64 program of `threads` threads (a wave's lanes from there up do not run) that takes
    /// the maximum of a float over the wave as the
    /// console compiler writes `WaveActiveMax` (`s_or_saveexec_b64 -1`, each lane's term or
    /// -inf outside the saved EXEC, the `v_max_f32` tree over DPP and `v_permlanex16_b32`, the
    /// two halves through `v_readlane_b32`): lane 0's term is root constant 0, lane 1's root
    /// constant 1, every other lane's root constant 2. Every lane stores the maximum at byte
    /// `4 * (lane + 1)`; byte 0 gets 0.
    pub fn wave_max(threads: u32) -> NativeProgram {
        let v_max_f32 = |src0: u16, vsrc1: u32| 0x10 << 25 | 1 << 17 | vsrc1 << 9 | u32::from(src0);
        let dpp8 = |sel: [u32; 8]| sel.iter().enumerate().fold(1, |w, (i, &l)| w | l << (8 + 3 * i));
        let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | op << 17 | vsrc1 << 9 | src0;
        // v_mov_b32 v8, s2; for lane 1 then 0: v_mov_b32 v9, s1 (s0); v_cmp_eq_u32 vcc, 1 (0), v0;
        // v_cndmask_b32 v8, v8, v9
        let mut body = vec![vop1(0x001, 8, sgpr(2))];
        for (lane, k) in [(129, 1), (128, 0)] {
            body.extend([vop1(0x001, 9, sgpr(k)), vopc(0xC2, lane, 0), vop2(0x01, 8, vgpr(8), 9)]);
        }
        // s_or_saveexec_b64 s[14:15], -1; v_mov_b32 v3, -inf; v_cndmask_b32 v1, v3, v8, s[14:15]
        body.extend([0xBE8E_25C1, vop1(0x001, 3, 255), 0xFF80_0000]);
        body.extend(vop3(0x101, 1, vgpr(3), vgpr(8), 14));
        // v_max_f32 v1, v1, v1 with dpp8 [1,0,3,2,5,4,7,6], [2,2,0,0,6,6,4,4], [4,4,4,4,0,0,0,0];
        // v_max_f32 v1, v1, v1 row_mirror bound_ctrl:1
        for sel in [[1, 0, 3, 2, 5, 4, 7, 6], [2, 2, 0, 0, 6, 6, 4, 4], [4, 4, 4, 4, 0, 0, 0, 0]] {
            body.extend([v_max_f32(0xE9, 1), dpp8(sel)]);
        }
        body.extend([v_max_f32(0xFA, 1), 0xFF09_4001]);
        // v_permlanex16_b32 v2, v1, 0, 0; v_max_f32 v1, v2, v1; v_readlane_b32 s16, v1, 32;
        // v_max_f32 v1, s16, v1; v_readlane_b32 s16, v1, 0
        body.extend(vop3(0x378, 2, vgpr(1), 128, 128));
        body.push(v_max_f32(vgpr(2), 1));
        body.extend(vop3(0x360, 16, vgpr(1), 160, 0));
        body.push(v_max_f32(sgpr(16), 1));
        body.extend(vop3(0x360, 16, vgpr(1), 128, 0));
        // s_mov_b64 exec, s[14:15]; v_mov_b32 v5, s16; v_lshlrev_b32 v6, 2, v0;
        // v_add_nc_u32 v6, 4, v6; buffer_store_dword v5, v6, s[8:11], 0 offen; v_mov_b32 v0, 0
        body.extend([0xBEFE_040E, vop1(0x001, 5, sgpr(16))]);
        body.extend([vop2(0x1A, 6, 130, 0), 0x25 << 25 | 6 << 17 | 6 << 9 | 132]);
        body.extend([0x38 << 26 | 0x1C << 18 | 1 << 12, 0x80 << 24 | (8 >> 2) << 16 | 5 << 8 | 6]);
        body.push(vop1(0x001, 0, 128));
        let mut native = console_cs(&body, false, [threads, 1, 1], true, None, 0);
        native.vgprs = 16;
        native
    }

    /// Root constants of the runs of [`wave_max`]: lane 0's, lane 1's and the other lanes'
    /// terms, NaNs (quiet and signalling) among them.
    pub const WAVE_MAX_CASES: [[u32; 4]; 6] = [
        [0x7FC0_0000, 0x7F80_0000, 0xBF80_0000, 0],
        [0xBF80_0000, 0x7FC0_0000, 0x4000_0000, 0],
        [0x7F80_0001, 0x3F80_0000, 0x3F00_0000, 0],
        [0xFFC0_0000, 0xFF80_0000, 0x7FC0_0000, 0],
        [0x3F80_0000, 0x7F80_0000, 0x7FC0_0000, 0],
        [0x7FC0_0000, 0x7FC0_0000, 0x7FC0_0000, 0],
    ];

    /// What [`wave_max`] of `threads` stores for root constants `case`: the greatest term, a
    /// lane that does not run -inf, a NaN losing to any number (`v_max_f32`), so a NaN only
    /// where every lane runs and its term is one.
    pub fn wave_max_want(threads: u32, case: [u32; 4]) -> Vec<u32> {
        let terms = (0..64).map(|l| if l < threads { f32::from_bits(case[l.min(2) as usize]) } else { f32::NEG_INFINITY });
        let max = terms.reduce(|a, b| if a.is_nan() || b > a { b } else { a }).unwrap();
        std::iter::once(0).chain((0..64).map(|l| if l < threads { max.to_bits() } else { 0 })).collect()
    }

    /// A wave64 program of 64 threads whose lanes from root constant 0 up leave EXEC
    /// (`v_cmpx_gt_u32 exec, s0, v0`, no branch), then read each other's `v1` (the lane's
    /// number plus 1) across lanes: `ds_swizzle_b32` with xor 1 into v2 and DPP `quad_perm
    /// [1,0,3,2] bound_ctrl:1` into v3, both from 9, and DPP `row_shl:1` without bound
    /// control into v4, from 7. With EXEC back, lane `l` stores v2, v3, v4 and v1 at byte
    /// `4 + 16 * l`; byte 0 gets 0. With `skip`, an `s_cbranch_execz` takes the reads
    /// apart, behind a branch the lanes outside leave by.
    pub fn reads_of_lanes_off(skip: bool) -> NativeProgram {
        let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | op << 17 | vsrc1 << 9 | src0;
        // v_add_nc_u32 v1, 1, v0; v_mov_b32 v2, 9; v_mov_b32 v3, 9; v_mov_b32 v4, 7;
        // s_mov_b64 s[18:19], exec; v_cmpx_gt_u32 exec, s0, v0
        let mut body = vec![0x25 << 25 | 1 << 17 | 129, vop1(0x001, 2, 137), vop1(0x001, 3, 137), vop1(0x001, 4, 135)];
        body.extend([0xBE92_047E, vopc(0xD4, 0, 0)]);
        if skip {
            // s_cbranch_execz past the three reads
            body.push(0xBF88_0006);
        }
        // ds_swizzle_b32 v2, v1 offset:swizzle(BITMASK_PERM, and 0x1f, or 0, xor 1)
        body.extend([0x36 << 26 | 0x035 << 18 | (0x1F | 1 << 10), 2 << 24 | 1]);
        // v_mov_b32_dpp v3, v1 quad_perm:[1,0,3,2] bound_ctrl:1; v_mov_b32_dpp v4, v1 row_shl:1
        body.extend([vop1(0x001, 3, 0xFA), 0xFF08_B101, vop1(0x001, 4, 0xFA), 0xFF01_0101]);
        // s_mov_b64 exec, s[18:19]; v_lshlrev_b32 v6, 4, v0; v_add_nc_u32 v6, 4, v6
        body.extend([0xBEFE_0412, vop2(0x1A, 6, 132, 0), 0x25 << 25 | 6 << 17 | 6 << 9 | 132]);
        // buffer_store_dword v2/v3/v4/v1, v6, s[8:11], 0 offen offset:0/4/8/12; v_mov_b32 v0, 0
        for (k, v) in [2u32, 3, 4, 1].into_iter().enumerate() {
            body.extend([0x38 << 26 | 0x1C << 18 | 1 << 12 | 4 * k as u32, 0x80 << 24 | (8 >> 2) << 16 | v << 8 | 6]);
        }
        body.push(vop1(0x001, 0, 128));
        let mut native = console_cs(&body, false, [64, 1, 1], true, None, 0);
        native.vgprs = 16;
        native
    }

    /// What [`reads_of_lanes_off`] stores with root constant 0 `on`, as the console has it: a
    /// read of a lane outside EXEC gives 0 (`ds_swizzle`; DPP with bound control) or leaves
    /// the lane's register as it was (DPP without), as does a read across the row's end.
    pub fn reads_of_lanes_off_want(on: u32) -> Vec<u32> {
        let mut out = vec![0];
        for l in 0..64u32 {
            let read = |src: u32| if src < on { src + 1 } else { 0 };
            let (v2, v3) = if l < on { (read(l ^ 1), read(l ^ 1)) } else { (9, 9) };
            let v4 = if l < on && l % 16 < 15 && l + 1 < on { l + 2 } else { 7 };
            out.extend([v2, v3, v4, l + 1]);
        }
        out
    }

    /// [`reads_of_lanes_off`] on the host GPU: `ds_swizzle` and DPP read a lane outside
    /// EXEC as the console does, not as the register the host keeps for it.
    #[cfg(windows)]
    #[test]
    fn cross_lane_reads_of_a_lane_outside_exec_give_the_consoles_value_on_the_gpu() {
        for skip in [false, true] {
            let shader = translated_for_wave64(&reads_of_lanes_off(skip));
            let cases = [64, 0, 5, 17, 32, 63].map(|n| [n, 0, 0, 0]);
            d3d12_cases::run_dwords_cases(&shader, &cases, 257, |backend, i, got| {
                let n = cases[i][0];
                assert_eq!(got, &reads_of_lanes_off_want(n)[..], "{backend}: skip {skip}, lanes below {n}");
            });
        }
    }

    /// A wave64 program of 64 threads in which v1 is the lane's number plus 1 and v2 is 9.
    /// Where root constant 1 is 0 (`s_cmp_eq_u32; s_cbranch_scc1`) every lane goes straight to
    /// a `ds_swizzle_b32` that reads v1 of lane `l ^ 1` into v2; else the lanes from root
    /// constant 0 up leave by a branch (`v_cmpx_gt_u32 exec, s0, v0; s_cbranch_execz`) and the
    /// others set v2 to 7 and then reach the same read, where a lane that left reads as 0.
    /// With EXEC back, lane `l` stores v2 at byte `4 + 4 * l`; byte 0 gets 0.
    pub fn swizzle_of_a_lane_that_left() -> NativeProgram {
        let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | op << 17 | vsrc1 << 9 | src0;
        // v_add_nc_u32 v1, 1, v0; v_mov_b32 v2, 9; s_mov_b64 s[18:19], exec; s_cmp_eq_u32 s1, 0;
        // s_cbranch_scc1 to the read; v_cmpx_gt_u32 exec, s0, v0; s_cbranch_execz past it;
        // v_mov_b32 v2, 7
        let mut body = vec![0x25 << 25 | 1 << 17 | 129, vop1(0x001, 2, 137), 0xBE92_047E, 0xBF06_8001, 0xBF85_0003];
        body.extend([vopc(0xD4, 0, 0), 0xBF88_0004, vop1(0x001, 2, 135)]);
        // ds_swizzle_b32 v2, v1 offset:swizzle(BITMASK_PERM, xor 1); s_waitcnt lgkmcnt(0);
        // s_mov_b64 exec, s[18:19]
        body.extend([0xD8D4_041F, 0x0200_0001, 0xBF8C_C07F, 0xBEFE_0412]);
        // v_lshlrev_b32 v6, 2, v0; v_add_nc_u32 v6, 4, v6; buffer_store_dword v2, v6, s[8:11], 0
        // offen; v_mov_b32 v0, 0
        body.extend([vop2(0x1A, 6, 130, 0), 0x25 << 25 | 6 << 17 | 6 << 9 | 132]);
        body.extend([0x38 << 26 | 0x1C << 18 | 1 << 12, 0x80 << 24 | (8 >> 2) << 16 | 2 << 8 | 6, vop1(0x001, 0, 128)]);
        let mut native = console_cs(&body, false, [64, 1, 1], true, None, 0);
        native.vgprs = 16;
        native
    }

    /// The branch above [`swizzle_of_a_lane_that_left`]'s read, which the lanes from the
    /// uniform branch join below it (so no record of the lanes going in stands there), is
    /// taken by the whole wave: the host's read of a lane that left is undefined.
    #[test]
    fn a_swizzle_below_a_per_lane_branch_with_no_record_takes_the_branch_wave_wide() {
        super::super::WIDENED.set(0);
        translated_for_wave64(&swizzle_of_a_lane_that_left());
        assert_eq!(super::super::WIDENED.get(), 1);
    }

    /// [`swizzle_of_a_lane_that_left`] on the host GPU: a lane that left reads as 0.
    #[cfg(windows)]
    #[test]
    fn a_swizzle_of_a_lane_that_left_reads_zero_on_the_gpu() {
        let shader = translated_for_wave64(&swizzle_of_a_lane_that_left());
        let cases = [[5, 1, 0, 0], [33, 1, 0, 0], [64, 1, 0, 0], [0, 1, 0, 0], [6, 0, 0, 0]];
        d3d12_cases::run_dwords_cases(&shader, &cases, 65, |backend, i, got| {
            let [on, uniform, ..] = cases[i];
            let read = |l: u32| if uniform == 0 || l ^ 1 < on { (l ^ 1) + 1 } else { 0 };
            let want: Vec<u32> =
                std::iter::once(0).chain((0..64).map(|l| if uniform == 0 || l < on { read(l) } else { 9 })).collect();
            assert_eq!(got, &want[..], "{backend}: lanes below {on}, s1 {uniform}");
        });
    }

    /// A wave64 program of 64 threads in which v1 is the lane's number plus 1 and v2 is 9,
    /// whose lanes from root constant 0 up leave by a branch (`v_cmpx_gt_u32 exec, s0, v0;
    /// s_cbranch_execz`), and the lanes left read v1 of lane s1 (`v_readlane_b32`) into v2.
    /// With EXEC back, lane `l` stores v2 at byte `4 + 4 * l`; byte 0 gets 0.
    pub fn read_of_a_lane_that_left() -> NativeProgram {
        let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | op << 17 | vsrc1 << 9 | src0;
        // v_add_nc_u32 v1, 1, v0; v_mov_b32 v2, 9; s_mov_b64 s[18:19], exec;
        // v_cmpx_gt_u32 exec, s0, v0; s_cbranch_execz past the read
        let mut body = vec![0x25 << 25 | 1 << 17 | 129, vop1(0x001, 2, 137), 0xBE92_047E, vopc(0xD4, 0, 0), 0xBF88_0003];
        // v_readlane_b32 s2, v1, s1; v_mov_b32 v2, s2; s_mov_b64 exec, s[18:19]
        body.extend([0xD760_0002, 1 << 9 | 257, vop1(0x001, 2, 2), 0xBEFE_0412]);
        // v_lshlrev_b32 v6, 2, v0; v_add_nc_u32 v6, 4, v6; buffer_store_dword v2, v6, s[8:11], 0
        // offen; v_mov_b32 v0, 0
        body.extend([vop2(0x1A, 6, 130, 0), 0x25 << 25 | 6 << 17 | 6 << 9 | 132]);
        body.extend([0x38 << 26 | 0x1C << 18 | 1 << 12, 0x80 << 24 | (8 >> 2) << 16 | 2 << 8 | 6, vop1(0x001, 0, 128)]);
        let mut native = console_cs(&body, false, [64, 1, 1], true, None, 0);
        native.vgprs = 16;
        native
    }

    /// A wave64 program of 64 threads in which v1 is the lane's number plus 1, and lane `l`
    /// reads v1 of lane `l - 1` (mod 64) into v2 in a lane loop (`v_readfirstlane_b32`,
    /// `v_cmpx_eq_u32`, `v_readlane_b32`, `s_andn2_wrexec_b64`, `s_cbranch_execnz`): lane `l`
    /// is served on pass `l + 1`, after lane `l - 1` has left the loop. With EXEC back, lane `l`
    /// stores v2 at byte `4 + 4 * l`; byte 0 gets 0.
    pub fn read_in_a_lane_loop() -> NativeProgram {
        // v_add_nc_u32 v1, 1, v0; v_add_nc_u32 v8, 63, v0; v_and_b32 v8, 63, v8;
        // s_mov_b64 s[4:5], exec; s_mov_b64 s[6:7], exec
        let mut body = vec![0x25 << 25 | 1 << 17 | 129, 0x25 << 25 | 8 << 17 | 191, vop2(0x1B, 8, 191, 8), 0xBE84_047E, 0xBE86_047E];
        // v_readfirstlane_b32 s16, v8; v_cmpx_eq_u32 exec, s16, v8; v_readlane_b32 s16, v1, s16;
        // v_mov_b32 v2, s16; s_andn2_wrexec_b64 s[6:7], s[6:7]; s_cbranch_execnz back;
        // s_mov_b64 exec, s[4:5]
        body.extend([0x7E20_0508, 0x7DA4_1010, 0xD760_0010, 16 << 9 | 257, vop1(0x001, 2, 16), 0xBE86_3A06, 0xBF89_FFF9, 0xBEFE_0404]);
        // v_lshlrev_b32 v6, 2, v0; v_add_nc_u32 v6, 4, v6; buffer_store_dword v2, v6, s[8:11], 0
        // offen; v_mov_b32 v0, 0
        body.extend([vop2(0x1A, 6, 130, 0), 0x25 << 25 | 6 << 17 | 6 << 9 | 132]);
        body.extend([0x38 << 26 | 0x1C << 18 | 1 << 12, 0x80 << 24 | (8 >> 2) << 16 | 2 << 8 | 6, vop1(0x001, 0, 128)]);
        let mut native = console_cs(&body, false, [64, 1, 1], true, None, 0);
        native.vgprs = 16;
        native
    }

    /// The branch around [`read_of_a_lane_that_left`]'s lane read, and the loop of
    /// [`read_in_a_lane_loop`]'s, are taken by the whole wave, so the lane each reads is there;
    /// the host's read of a lane that left is undefined.
    #[test]
    fn a_lane_read_where_lanes_left_takes_the_branch_wave_wide() {
        for native in [read_of_a_lane_that_left(), read_in_a_lane_loop()] {
            super::super::WIDENED.set(0);
            translated_for_wave64(&native);
            assert_eq!(super::super::WIDENED.get(), 1);
        }
    }

    /// [`read_in_a_lane_loop`] on the host GPU: each lane gets v1 of the lane below it, which
    /// left the loop before it was read.
    #[cfg(windows)]
    #[test]
    fn a_lane_read_of_a_lane_that_left_the_loop_gives_its_register_on_the_gpu() {
        let shader = translated_for_wave64(&read_in_a_lane_loop());
        d3d12_cases::run_dwords_cases(&shader, &[[0; 4]], 65, |backend, _, got| {
            let want: Vec<u32> = std::iter::once(0).chain((0..64).map(|l| (l + 63) % 64 + 1)).collect();
            assert_eq!(got, &want[..], "{backend}");
        });
    }

    /// [`read_of_a_lane_that_left`] on the host GPU: the lane read gives the register of a
    /// lane outside EXEC as the console's `v_readlane_b32` does.
    #[cfg(windows)]
    #[test]
    fn a_lane_read_of_a_lane_that_left_gives_its_register_on_the_gpu() {
        let shader = translated_for_wave64(&read_of_a_lane_that_left());
        let cases = [[5, 40, 0, 0], [5, 2, 0, 0], [33, 63, 0, 0], [64, 0, 0, 0], [0, 7, 0, 0], [1, 31, 0, 0]];
        d3d12_cases::run_dwords_cases(&shader, &cases, 65, |backend, i, got| {
            let [on, at, ..] = cases[i];
            let want: Vec<u32> = std::iter::once(0).chain((0..64).map(|l| if l < on { at + 1 } else { 9 })).collect();
            assert_eq!(got, &want[..], "{backend}: lanes below {on}, lane {at} read");
        });
    }

    /// The wave sum translates though not every lane runs: the lanes that left are outside
    /// the console's mask, their terms +0, and a partner group's partial sum is read from a
    /// lane of it that runs (+0 where none does); it was refused.
    #[test]
    fn a_wave_sum_of_16_bit_floats_where_lanes_left_translates() {
        translated_for_wave64(&sparse_half_sum());
    }

    /// [`sparse_half_sum`] on the host GPU, as worked out by hand ([`sparse_half_sum_want`]).
    #[cfg(windows)]
    #[test]
    fn a_wave_sum_of_16_bit_floats_where_lanes_left_sums_on_the_gpu() {
        let shader = translated_for_wave64(&sparse_half_sum());
        d3d12_cases::run_dwords_cases(&shader, &SPARSE_HALF_SUM_CASES, 65, |backend, i, got| {
            let case = SPARSE_HALF_SUM_CASES[i];
            assert_eq!(got, &sparse_half_sum_want(case)[..], "{backend}: case {case:x?}");
        });
    }

    /// [`wave_max`] translates on hosts of either wave size, with every lane or some off.
    #[test]
    fn a_wave_maximum_translates() {
        for (wave32, threads) in [(true, 64), (true, 32), (false, 64), (false, 40)] {
            translated_on(&wave_max(threads), wave32);
        }
    }

    /// [`wave_max`] on the host GPU: a NaN lane loses to the others' numbers, as on the console,
    /// where the host's wave maximum may give the NaN (it gave 1e30 for an inf beside a NaN in
    /// `alphaResolve:CS_AlphaTransmissionDepthTileGenerationMip1` on NVIDIA).
    #[cfg(windows)]
    #[test]
    fn a_wave_maximum_drops_a_nan_on_the_gpu() {
        for (wave32, threads) in [(true, 64), (true, 32), (false, 64), (false, 40)] {
            let shader = translated_on(&wave_max(threads), wave32);
            d3d12_cases::run_dwords_cases(&shader, &WAVE_MAX_CASES, 65, |backend, i, got| {
                // Any NaN for a NaN: which one the console gives is not followed.
                let nan = |d: &[u32]| d.iter().map(|&x| if f32::from_bits(x).is_nan() { u32::MAX } else { x }).collect::<Vec<_>>();
                let case = WAVE_MAX_CASES[i];
                let want = wave_max_want(threads, case);
                assert_eq!(nan(got), nan(&want), "{backend}, wave32 {wave32}, {threads} threads: case {case:x?}");
            });
        }
    }

    /// A wave of 32 lanes that looks up each lane's record twice, as the skinning pass of
    /// `bvh_skinning:CSComputeSkinningPedVelocity` (#dd24ff46af3ae6ee) does: record `r` holds
    /// the keys from `r * s1` below `(r + 1) * s1`, and a search walks the records from `s2`
    /// (at most `s3` of them) for the one holding the lane's number, each lane leaving the
    /// loop at its own record (its value then) or with -1 when the records ran out; both
    /// searches skip their loop for a value of -1 when `s3` is 0 (`s_cbranch_vccnz` on a mask
    /// made once). A lane whose first search found nothing leaves (`v_cmpx_ne_u32 -1`,
    /// `s_cbranch_execz` to the end); the others search again and store what the second
    /// search found at byte `4 * (lane + 1)`, and 0 at byte 0.
    pub fn two_searches() -> NativeProgram {
        let search = |found: u8| {
            // v_mov_b32 v<found>, -1; s_and_b32 vcc_lo, exec_lo, s12; s_cbranch_vccnz to the
            // end (set below); s_mov_b32 s16, exec_lo; s_mov_b32 s17, exec_lo; s_mov_b32 s14, 0
            let mut w = vec![vop1(0x001, found, 0xC1), 0x8700_0000 | VCC_LO << 16 | 12 << 8 | EXEC_LO, 0];
            w.extend([s_mov_b32(16, EXEC_LO as u8), s_mov_b32(17, EXEC_LO as u8), s_mov_b32(14, 128)]);
            let head = w.len();
            // s_add_i32 s13, s14, s2; v_mov_b32 v<found>, s13; s_mul_i32 s18, s13, s1;
            // s_add_i32 s19, s18, s1; v_cmp_le_u32 vcc_lo, s18, v0; v_cmp_gt_u32 s20, s19, v0
            w.extend([0x810D_020E, vop1(0x001, found, sgpr(13)), 0x9312_010D, 0x8113_0112, 0x7D86_0012]);
            w.extend(vop3(0x0C4, 20, sgpr(19), vgpr(0), 0));
            // s_and_b32 s20, vcc_lo, s20; s_and_saveexec_b32 s20, s20; s_andn2_b32 s17, s17,
            // exec_lo; s_cbranch_scc0 to the join; s_and_b32 exec_lo, s20, s17;
            // s_add_i32 s14, s14, 1; s_cmp_ge_u32 s14, s3; s_cbranch_scc0 to the head
            w.extend([0x8714_146A, 0xBE94_3C14, 0x8A11_7E11, 0xBF84_0005, 0x877E_1114, 0x810E_810E, 0xBF09_030E]);
            let back = head as i32 - w.len() as i32 - 1;
            w.push(0xBF84_0000 | (back as u32 & 0xFFFF));
            // v_mov_b32 v<found>, -1; the join: s_mov_b32 exec_lo, s16
            w.extend([vop1(0x001, found, 0xC1), s_mov_b32(EXEC_LO as u8, 16)]);
            w[2] = 0xBF87_0000 | (w.len() as u32 - 3);
            w
        };
        let mut tail = search(6);
        // v_lshlrev_b32 v1, 2, v0; buffer_store_dword v6, v1, s[8:11], 0 offen offset:4;
        // v_mov_b32 v0, 0
        tail.extend([vop2(0x1A, 1, 130, 0), 0x38 << 26 | 0x1C << 18 | 1 << 12 | 4, 0x80 << 24 | (8 >> 2) << 16 | 6 << 8 | 1]);
        tail.push(vop1(0x001, 0, 128));
        // s_cmp_eq_u32 s3, 0; s_cselect_b32 s12, exec_lo, 0
        let mut body = vec![0xBF06_8003, 0x850C_807E];
        body.extend(search(5));
        // v_cmpx_ne_u32 exec_lo, -1, v5; s_cbranch_execz to the end
        body.extend([0x7DAA_0AC1, s_cbranch_execz(tail.len() as u32)]);
        body.extend(tail);
        console_cs(&body, false, [32, 1, 1], false, None, 0)
    }

    /// Root constants of the runs of [`two_searches`]: keys a record (`s1`), the first record
    /// (`s2`) and how many there are (`s3`), so that every lane finds its own (lanes that left
    /// would keep what the GPU's buffer held from the case before).
    pub const TWO_SEARCHES_CASES: [[u32; 4]; 5] = [[0, 4, 0, 8], [0, 1, 0, 32], [0, 32, 0, 1], [0, 3, 0, 11], [0, 5, 0, 7]];

    /// What [`two_searches`] stores for root constants `case`: 0, then each lane's record.
    pub fn two_searches_want([_, keys, _, _]: [u32; 4]) -> Vec<u32> {
        std::iter::once(0).chain((0..32).map(|lane| lane / keys)).collect()
    }

    /// [`two_searches`] on the host GPU, as worked out by hand ([`two_searches_want`]). With
    /// the edges out of each search's loop in blocks of their own, the AMD driver stored -1
    /// for every lane's second search but the first lane's.
    #[cfg(windows)]
    #[test]
    fn lanes_leaving_a_search_at_their_own_records_find_them_again_on_the_gpu() {
        let shader = translated_for_wave64(&two_searches());
        d3d12_cases::run_dwords_cases(&shader, &TWO_SEARCHES_CASES, 33, |backend, i, got| {
            let case = TWO_SEARCHES_CASES[i];
            assert_eq!(got, &two_searches_want(case)[..], "{backend}: case {case:?}");
        });
    }

    /// A wave64 if/else on `x = lane & 3` without branches, as the console compiler makes
    /// short ones: the lanes where `x` is not 3 (`v_cmpx_ne_u32 exec, 3, v5`) store 2, the
    /// others (the mask negated: `s_andn2_b64 exec, s[2:3], exec`) 3, at byte `4 * (lane + 1)`.
    pub fn negated_else() -> NativeProgram {
        const EXEC: u32 = 126;
        // v_mov_b32 v6, k; buffer_store_dword v6, v7, s[8:11], 0 offen offset:4
        let store = |k: u16| [vop1(0x001, 6, 128 + k), 0x38 << 26 | 0x1C << 18 | 1 << 12 | 4, 0x80 << 24 | (8 >> 2) << 16 | 6 << 8 | 7];
        let mut body = vec![
            vop2(0x1B, 5, 131, 0),                                   // v_and_b32 v5, 3, v0
            vop2(0x1A, 7, 130, 0),                                   // v_lshlrev_b32 v7, 2, v0
            0xBE80_0000 | 2 << 16 | 4 << 8 | EXEC,                   // s_mov_b64 s[2:3], exec
            0x7C00_0000 | 0xD5 << 17 | 5 << 9 | 131,                 // v_cmpx_ne_u32 exec, 3, v5
        ];
        body.extend(store(2));
        body.push(0x8000_0000 | 0x15 << 23 | EXEC << 16 | EXEC << 8 | 2); // s_andn2_b64 exec, s[2:3], exec
        body.extend(store(3));
        // s_mov_b64 exec, s[2:3]; v_mov_b32 v0, 0
        body.extend([0xBE80_0000 | EXEC << 16 | 4 << 8 | 2, vop1(0x001, 0, 128)]);
        console_cs(&body, false, [64, 1, 1], true, None, 0)
    }

    /// [`negated_else`] lowered: the lowering guards the second store with the negated
    /// mask, `xor (icmp ne 3, x), true`, and the branch on it is written as one on
    /// `icmp ne 3, x` with the targets swapped (the writer refuses the other:
    /// [`super::super::bitcode::Module::not_of`]).
    #[test]
    fn a_negated_mask_is_branched_on_uninverted() {
        lower_validated(&negated_else());
    }

    /// 64 threads, each with `x` the two low bits of its number, that leave where `x` is 3
    /// by a branch on `xor (icmp ne 3, x), true`, as the optimiser once made of the title's
    /// cascade-shadow test (`v_cmpx_ne_u32 exec, 3, v5`, `s_cbranch_execz`); the others count
    /// themselves into dword `x` (atomically) and store `x` at dword `16 + thread`. Built by
    /// hand: no console program lowers to that branch now.
    fn inverted_test() -> HostShader {
        use super::super::bitcode::{Attr, Bin, Term, pred};
        let mut s = super::super::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let (b, body, end) = (s.entry, s.m.new_block(), s.m.new_block());
        let (i32t, void, undef) = (s.t.i32, s.t.void, s.m.undef(s.t.i32));
        let [k0, k1, k2, k3, k4, k16] = [0, 1, 2, 3, 4, 16].map(|k| s.m.i32(k));
        let thread = s.op(b, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[k0]);
        let x = s.m.bin(b, Bin::And, thread, k3);
        let ne = s.m.cmp(b, pred::NE, k3, x);
        let yes = s.m.bool(true);
        let inverted = s.m.bin(b, Bin::Xor, ne, yes);
        s.m.terminate(b, Term::CondBr(inverted, end, body));
        // The buffer: the raw view at heap slot 0.
        let h = s.heap_handle(body, k0, false, false, (11 | 0x1000, 0));
        let byte = s.m.bin(body, Bin::Shl, x, k2);
        s.op(body, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, k0, byte, undef, undef, k1]);
        let at = s.m.bin(body, Bin::Add, thread, k16);
        let at = s.m.bin(body, Bin::Shl, at, k2);
        let one = s.m.i8(1);
        s.op(body, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[h, at, undef, x, undef, undef, undef, one, k4]);
        s.m.terminate(body, Term::Br(end));
        s.m.terminate(end, Term::Ret);
        let mut dxil = s.finish();
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut dxil).expect("DXIL validation failed");
        }
        HostShader {
            stage: HwStage::Cs,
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

    /// Root constants 0 to 2 as floats, each compared `0 <= x` (`fcmp ole`), the three
    /// joined by `join` into an `i1`, and 1 or 0 stored at byte 0 of the raw view at heap
    /// slot 0. Built by hand: the forms of [`an_and_of_compares_with_zero_is_false_where_one_is_a_nan`]
    /// the card is tried in.
    fn compares_joined(join: fn(&mut super::super::shader::Shader, usize, [super::super::bitcode::V; 3], [super::super::bitcode::V; 3]) -> super::super::bitcode::V) -> HostShader {
        use super::super::bitcode::{Attr, Cast, pred};
        let base = build_valu_cs(&[]);
        let mut s = super::super::shader::Shader::new(false);
        s.threads = Some([1, 1, 1]);
        s.user_data = 8;
        let b = s.entry;
        let (i32t, f32t, void, undef) = (s.t.i32, s.m.float(), s.t.void, s.m.undef(s.t.i32));
        let [k0, k1, k4] = [0, 1, 4].map(|k| s.m.i32(k));
        let u = s.user_data_handle();
        let row = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[u, k0]);
        let xs: [super::super::bitcode::V; 3] = std::array::from_fn(|k| {
            let x = s.m.extract(b, row, k as u32);
            s.m.cast(b, Cast::Bitcast, x, f32t)
        });
        let zero = s.m.f32(0);
        let cs = xs.map(|x| s.m.cmp(b, pred::OLE, zero, x));
        let all = join(&mut s, b, xs, cs);
        let r = s.m.select(b, all, k1, k0);
        let h = s.heap_handle(b, k0, false, false, (11 | 0x1000, 0));
        let one = s.m.i8(1);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[h, k0, undef, r, undef, undef, undef, one, k4]);
        s.m.terminate(b, super::super::bitcode::Term::Ret);
        let mut dxil = s.finish();
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut dxil).expect("DXIL validation failed");
        }
        let _ = i32t;
        HostShader { dxil, ..base }
    }

    /// [`compares_joined`] with `join` making the `i1` of the floats alone.
    fn compares_joined_any(join: fn(&mut super::super::shader::Shader, usize, [super::super::bitcode::V; 3]) -> super::super::bitcode::V) -> HostShader {
        thread_local!(static JOIN: std::cell::Cell<Option<fn(&mut super::super::shader::Shader, usize, [super::super::bitcode::V; 3]) -> super::super::bitcode::V>> = const { std::cell::Cell::new(None) });
        JOIN.with(|j| j.set(Some(join)));
        compares_joined(|s, b, xs, _| JOIN.with(|j| j.get().expect("join"))(s, b, xs))
    }

    /// [`compares_joined`] in each form on the host GPU, a NaN in each place.
    #[cfg(windows)]
    #[test]
    fn compares_with_zero_joined_on_the_gpu() {
        use super::super::bitcode::{Bin, Cast, V, pred};
        type S = super::super::shader::Shader;
        let f = |x: f32| x.to_bits();
        let mut cases = vec![[f(1.0); 4], [0, f(-0.0), f(2.0), 0], [f(-1.0), f(1.0), f(1.0), 0], [f(-0.5); 4], [f(1.0), f(-1.0), f(-1.0), 0]];
        for nan in [0x7FC0_0000, 0xFFFF_0023] {
            for k in 0..3 {
                for other in [f(1.0), f(-1.0)] {
                    let mut case = [other; 4];
                    case[k] = nan;
                    cases.push(case);
                }
            }
        }
        let forms: [(&str, fn(&mut S, usize, [V; 3], [V; 3]) -> V); 10] = [
            ("and", |s, b, _, [c1, c2, c3]| {
                let a = s.m.bin(b, Bin::And, c2, c1);
                s.m.bin(b, Bin::And, c3, a)
            }),
            ("and of two", |s, b, _, [c1, c2, _]| s.m.bin(b, Bin::And, c2, c1)),
            ("select", |s, b, _, [c1, c2, c3]| {
                let f = s.m.bool(false);
                let a = s.m.select(b, c1, c2, f);
                s.m.select(b, a, c3, f)
            }),
            ("and of i32s", |s, b, _, cs| {
                let i32t = s.t.i32;
                let [a, c, d] = cs.map(|c| s.m.cast(b, Cast::ZExt, c, i32t));
                let a = s.m.bin(b, Bin::And, a, c);
                let a = s.m.bin(b, Bin::And, a, d);
                let k0 = s.m.i32(0);
                s.m.cmp(b, pred::NE, a, k0)
            }),
            ("and, and the sum ordered", |s, b, [x1, x2, x3], [c1, c2, c3]| {
                let a = s.m.bin(b, Bin::And, c2, c1);
                let a = s.m.bin(b, Bin::And, c3, a);
                let sum = s.m.bin(b, Bin::Add, x1, x2);
                let sum = s.m.bin(b, Bin::Add, sum, x3);
                let zero = s.m.f32(0);
                let ord = s.m.cmp(b, pred::ORD, sum, zero);
                s.m.bin(b, Bin::And, a, ord)
            }),
            ("and, and each ordered", |s, b, xs, [c1, c2, c3]| {
                let zero = s.m.f32(0);
                let [o1, o2, o3] = xs.map(|x| s.m.cmp(b, pred::ORD, x, zero));
                let a = [c2, o1, c3, o2, o3].into_iter().fold(c1, |a, c| s.m.bin(b, Bin::And, a, c));
                a
            }),
            ("and of isNaN-guarded", |s, b, xs, [c1, c2, c3]| {
                let (i1t, t) = (s.t.i1, s.m.bool(true));
                let [n1, n2, n3] = xs.map(|x| {
                    let n = s.op(b, "isSpecialFloat.f32", super::super::bitcode::Attr::ReadNone, i1t, 8, &[x]);
                    s.m.bin(b, Bin::Xor, n, t)
                });
                [c2, n1, c3, n2, n3].into_iter().fold(c1, |a, c| s.m.bin(b, Bin::And, a, c))
            }),
            ("not of an or of unordered", |s, b, xs, _| {
                let (zero, t) = (s.m.f32(0), s.m.bool(true));
                let [u1, u2, u3] = xs.map(|x| s.m.cmp(b, pred::UGT, zero, x));
                let o = s.m.bin(b, Bin::Or, u1, u2);
                let o = s.m.bin(b, Bin::Or, o, u3);
                s.m.bin(b, Bin::Xor, o, t)
            }),
            ("integer", |s, b, xs, _| {
                let (i32t, lim, neg0) = (s.t.i32, s.m.i32(0x7F80_0001), s.m.i32(0x8000_0000));
                let [a, c, d] = xs.map(|x| {
                    let i = s.m.cast(b, Cast::Bitcast, x, i32t);
                    let pos = s.m.cmp(b, pred::IULT, i, lim);
                    let z = s.m.cmp(b, pred::EQ, i, neg0);
                    s.m.bin(b, Bin::Or, pos, z)
                });
                let a = s.m.bin(b, Bin::And, a, c);
                s.m.bin(b, Bin::And, a, d)
            }),
            ("and, and the product ordered", |s, b, [x1, x2, x3], [c1, c2, c3]| {
                let a = s.m.bin(b, Bin::And, c2, c1);
                let a = s.m.bin(b, Bin::And, c3, a);
                let p = s.m.bin(b, Bin::Mul, x1, x2);
                let p = s.m.bin(b, Bin::Mul, p, x3);
                let zero = s.m.f32(0);
                let ord = s.m.cmp(b, pred::ORD, p, zero);
                s.m.bin(b, Bin::And, a, ord)
            }),
        ];
        let cmp = |s: &mut S, b, p, x: V, y: V| s.m.cmp(b, p, x, y);
        let and3 = |s: &mut S, b, [a, c, d]: [V; 3]| {
            let a = s.m.bin(b, Bin::And, a, c);
            s.m.bin(b, Bin::And, a, d)
        };
        let or3 = |s: &mut S, b, [a, c, d]: [V; 3]| {
            let a = s.m.bin(b, Bin::Or, a, c);
            s.m.bin(b, Bin::Or, a, d)
        };
        type Other = (&'static str, fn(&mut S, usize, [V; 3]) -> V, fn([f32; 3]) -> bool);
        let others: [Other; 10] = [
            ("and of x < 1", |s, b, xs| { let k = s.m.f32(1.0f32.to_bits()); let cs = xs.map(|x| s.m.cmp(b, pred::OLT, x, k)); let a = s.m.bin(b, Bin::And, cs[0], cs[1]); s.m.bin(b, Bin::And, a, cs[2]) }, |xs| xs.iter().all(|&x| x < 1.0)),
            ("and of x <= 1", |s, b, xs| { let k = s.m.f32(1.0f32.to_bits()); let cs = xs.map(|x| s.m.cmp(b, pred::OLE, x, k)); let a = s.m.bin(b, Bin::And, cs[0], cs[1]); s.m.bin(b, Bin::And, a, cs[2]) }, |xs| xs.iter().all(|&x| x <= 1.0)),
            ("and of -1 < x", |s, b, xs| { let k = s.m.f32((-1.0f32).to_bits()); let cs = xs.map(|x| s.m.cmp(b, pred::OLT, k, x)); let a = s.m.bin(b, Bin::And, cs[0], cs[1]); s.m.bin(b, Bin::And, a, cs[2]) }, |xs| xs.iter().all(|&x| -1.0 < x)),
            ("and of x1 <= x3, x2 <= x3", |s, b, [x1, x2, x3]| { let c = s.m.cmp(b, pred::OLE, x1, x3); let d = s.m.cmp(b, pred::OLE, x2, x3); s.m.bin(b, Bin::And, c, d) }, |[a, b, c]| a <= c && b <= c),
            ("and, other constants (0 <= x1, -1 <= x2, -2 <= x3)", |s, b, [x1, x2, x3]| {
                let ks = [0.0f32, -1.0, -2.0].map(|k| s.m.f32(k.to_bits()));
                let cs = [(ks[0], x1), (ks[1], x2), (ks[2], x3)].map(|(k, x)| s.m.cmp(b, pred::OLE, k, x));
                let a = s.m.bin(b, Bin::And, cs[0], cs[1]);
                s.m.bin(b, Bin::And, a, cs[2])
            }, |[a, b, c]| 0.0 <= a && -1.0 <= b && -2.0 <= c),
            ("and of 0 < x", |s, b, xs| { let z = s.m.f32(0); let cs = xs.map(|x| s.m.cmp(b, pred::OLT, z, x)); let a = s.m.bin(b, Bin::And, cs[0], cs[1]); s.m.bin(b, Bin::And, a, cs[2]) }, |xs| xs.iter().all(|&x| 0.0 < x)),
            ("and of x < 2", |s, b, xs| { let k = s.m.f32(2.0f32.to_bits()); let cs = xs.map(|x| s.m.cmp(b, pred::OLT, x, k)); let a = s.m.bin(b, Bin::And, cs[0], cs[1]); s.m.bin(b, Bin::And, a, cs[2]) }, |xs| xs.iter().all(|&x| x < 2.0)),
            ("or of !(x >= 0) (ult)", |s, b, xs| { let z = s.m.f32(0); let cs = xs.map(|x| s.m.cmp(b, pred::ULT, x, z)); let a = s.m.bin(b, Bin::Or, cs[0], cs[1]); s.m.bin(b, Bin::Or, a, cs[2]) }, |xs| xs.iter().any(|&x| !(x >= 0.0))),
            ("and of x1 <= x2, x1 <= x3", |s, b, [x1, x2, x3]| { let c = s.m.cmp(b, pred::OLE, x1, x2); let d = s.m.cmp(b, pred::OLE, x1, x3); s.m.bin(b, Bin::And, c, d) }, |[a, b, c]| a <= b && a <= c),
            ("or of 0 > x (ordered)", |s, b, xs| { let z = s.m.f32(0); let cs = xs.map(|x| s.m.cmp(b, pred::OGT, z, x)); let a = s.m.bin(b, Bin::Or, cs[0], cs[1]); s.m.bin(b, Bin::Or, a, cs[2]) }, |xs| xs.iter().any(|&x| 0.0 > x)),
        ];
        let _ = (cmp, and3, or3);
        let mut report = Vec::new();
        for (name, join, want) in others {
            let shader = compares_joined_any(join);
            let mut wrong = Vec::new();
            d3d12_cases::run_dwords_cases(&shader, &cases, 1, |backend, i, got| {
                let (case, got) = (cases[i], got[0]);
                let w = u32::from(want([case[0], case[1], case[2]].map(f32::from_bits)));
                wrong.extend((got != w).then(|| format!("{backend} {case:x?} {got}")));
            });
            report.push(format!("{name}: {}", if wrong.is_empty() { "right".to_owned() } else { wrong.join(", ") }));
        }
        for (name, join) in forms {
            let shader = compares_joined(join);
            let mut wrong = Vec::new();
            d3d12_cases::run_dwords_cases(&shader, &cases, 1, |backend, i, got| {
                let (case, got) = (cases[i], got[0]);
                let two = name == "and of two";
                let want = u32::from(case[..if two { 2 } else { 3 }].iter().all(|&x| 0.0 <= f32::from_bits(x)));
                wrong.extend((got != want).then(|| format!("{backend} {case:x?} {got}")));
            });
            report.push(format!("{name}: {}", if wrong.is_empty() { "right".to_owned() } else { wrong.join(", ") }));
        }
        println!("{}", report.join("\n"));
    }

    /// Root constants 0 to 2 as floats `xs`, `join` making of them, from the entry block, the
    /// block that ends the program and the `i32` it stores there: 1 or 0 at byte 0 of the
    /// raw view at heap slot 0. Built by hand, for compares joined by branches.
    fn compares_branched(join: impl FnOnce(&mut super::super::shader::Shader, usize, [super::super::bitcode::V; 3]) -> (usize, super::super::bitcode::V)) -> HostShader {
        use super::super::bitcode::{Attr, Cast};
        let base = build_valu_cs(&[]);
        let mut s = super::super::shader::Shader::new(false);
        s.threads = Some([1, 1, 1]);
        s.user_data = 8;
        let b = s.entry;
        let (f32t, void, undef) = (s.m.float(), s.t.void, s.m.undef(s.t.i32));
        let [k0, k4] = [0, 4].map(|k| s.m.i32(k));
        let u = s.user_data_handle();
        let row = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[u, k0]);
        let xs: [super::super::bitcode::V; 3] = std::array::from_fn(|k| {
            let x = s.m.extract(b, row, k as u32);
            s.m.cast(b, Cast::Bitcast, x, f32t)
        });
        let (end, r) = join(&mut s, b, xs);
        let h = s.heap_handle(end, k0, false, false, (11 | 0x1000, 0));
        let one = s.m.i8(1);
        s.op(end, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[h, k0, undef, r, undef, undef, undef, one, k4]);
        s.m.terminate(end, super::super::bitcode::Term::Ret);
        let mut dxil = s.finish();
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut dxil).expect("DXIL validation failed");
        }
        HostShader { dxil, ..base }
    }

    /// Ordered compares of `x1`, `x2` sharing an operand, joined by nested branches (`if c1 {
    /// if c2 { 1 } }`, each compare in the block that branches on it, as dxc writes `&&`), by
    /// selects and by `and`, on the host GPU with a NaN in each place: the driver may fold
    /// `0 < x2 && x1 < x2` into `max(0, x1) < x2`, which drops a NaN in `x1`.
    #[cfg(windows)]
    #[test]
    fn compares_sharing_an_operand_joined_by_branches_on_the_gpu() {
        use super::super::bitcode::{Bin, Term, V, pred};
        type S = super::super::shader::Shader;
        let f = |x: f32| x.to_bits();
        let vals = [f(1.0), f(-1.0), f(0.5), f(2.0), 0x7FC0_0000, 0xFFFF_0023];
        let cases: Vec<[u32; 4]> = vals.iter().flat_map(|&a| vals.iter().map(move |&b| [a, b, 0, 0])).collect();
        // a level: the compare (pred, lhs, rhs: 0 for the constant 0, 1 for x1, 2 for x2) and
        // whether the program goes on where it holds
        type Level = (u8, u8, u8, bool);
        // `inverted`: the levels from which on each branches on the opposite (unordered)
        // compare, its successors swapped
        let chain = |levels: Vec<Level>, hoisted: bool, inverted: usize| {
            move |s: &mut S, b0: usize, [x1, x2, _]: [V; 3]| {
                let zero = s.m.f32(0);
                let pick = |k: u8| [zero, x1, x2][k as usize];
                let (k0, k1) = (s.m.i32(0), s.m.i32(1));
                let end = s.m.new_block();
                let mut cs: Vec<V> = Vec::new();
                if hoisted {
                    cs = levels.iter().enumerate().map(|(k, &(p, l, r, _))| {
                        let p = if k >= inverted { p ^ 15 } else { p };
                        s.m.cmp(b0, p, pick(l), pick(r))
                    }).collect();
                }
                let (mut b, mut incoming) = (b0, Vec::new());
                for (k, &(p, l, r, on)) in levels.iter().enumerate() {
                    let (p, on) = if k >= inverted { (p ^ 15, !on) } else { (p, on) };
                    let c = if hoisted { cs[k] } else { s.m.cmp(b, p, pick(l), pick(r)) };
                    let next = s.m.new_block();
                    s.m.terminate(b, if on { Term::CondBr(c, next, end) } else { Term::CondBr(c, end, next) });
                    incoming.push((k0, b));
                    b = next;
                }
                s.m.terminate(b, Term::Br(end));
                incoming.push((k1, b));
                let i32t = s.t.i32;
                let phi = s.m.phi(end, i32t);
                s.m.set_phi(phi, incoming);
                (end, phi)
            }
        };
        let holds = |levels: &[Level], [a, b]: [f32; 2]| {
            levels.iter().all(|&(p, l, r, on)| {
                let pick = |k: u8| [0.0, a, b][k as usize];
                let (x, y) = (pick(l), pick(r));
                let c = match p {
                    pred::OLT => x < y,
                    pred::OLE => x <= y,
                    pred::OGT => x > y,
                    pred::OGE => x >= y,
                    _ => unreachable!(),
                };
                c == on
            })
        };
        let forms: Vec<(&str, Vec<Level>)> = vec![
            ("0 < x2 && x1 < x2", vec![(pred::OLT, 0, 2, true), (pred::OLT, 1, 2, true)]),
            ("x1 < x2 && 0 < x2", vec![(pred::OLT, 1, 2, true), (pred::OLT, 0, 2, true)]),
            ("0 <= x2 && x1 <= x2", vec![(pred::OLE, 0, 2, true), (pred::OLE, 1, 2, true)]),
            ("!(x1 > 0) && 0 < x2 && x1 < x2", vec![(pred::OGT, 1, 0, false), (pred::OLT, 0, 2, true), (pred::OLT, 1, 2, true)]),
            ("0 <= x1 && 0 <= x2", vec![(pred::OLE, 0, 1, true), (pred::OLE, 0, 2, true)]),
            ("x1 < 0 && x1 < x2", vec![(pred::OLT, 1, 0, true), (pred::OLT, 1, 2, true)]),
            ("x2 > 0 && x2 > x1", vec![(pred::OGT, 2, 0, true), (pred::OGT, 2, 1, true)]),
        ];
        let mut report = Vec::new();
        for (name, levels) in forms {
            let n = levels.len();
            for (how, hoisted, inverted) in [("branches", false, n), ("branches, compares first", true, n), ("branches, inner inverted", false, n - 1), ("branches, all inverted", false, 0), ("branches, compares first, all inverted", true, 0), ("selects", false, n), ("and", false, n)] {
                let lv = levels.clone();
                let shader = match how {
                    "selects" | "and" => compares_branched(move |s: &mut S, b: usize, [x1, x2, _]: [V; 3]| {
                        let zero = s.m.f32(0);
                        let pick = |k: u8| [zero, x1, x2][k as usize];
                        let (t, fl) = (s.m.bool(true), s.m.bool(false));
                        let cs: Vec<V> = lv.iter().map(|&(p, l, r, on)| {
                            let c = s.m.cmp(b, p, pick(l), pick(r));
                            if on { c } else { s.m.bin(b, Bin::Xor, c, t) }
                        }).collect();
                        let all = cs[1..].iter().fold(cs[0], |a, &c| if how == "and" { s.m.bin(b, Bin::And, a, c) } else { s.m.select(b, a, c, fl) });
                        let (k0, k1) = (s.m.i32(0), s.m.i32(1));
                        (b, s.m.select(b, all, k1, k0))
                    }),
                    _ => compares_branched(chain(lv, hoisted, inverted)),
                };
                let mut wrong = Vec::new();
                d3d12_cases::run_dwords_cases(&shader, &cases, 1, |backend, i, got| {
                    let (case, got) = (cases[i], got[0]);
                    let w = u32::from(holds(&levels, [case[0], case[1]].map(f32::from_bits)));
                    wrong.extend((got != w).then(|| format!("{backend} {:x?} {got}", &case[..2])));
                });
                report.push(format!("{name}, {how}: {}", if wrong.is_empty() { "right".to_owned() } else { wrong.join(", ") }));
            }
        }
        println!("{}", report.join("\n"));
        assert!(report.iter().all(|r| r.ends_with("right")), "{}", report.join("\n"));
    }

    /// A branch on `select c2, (xor c1, true), true` (lanes where the compares do not both
    /// hold leave, the form of a bounds test) on the host GPU, which `uninvert_branches`
    /// turns into one on `select c2, c1, false` the other way round, with a NaN in each place:
    /// compares of different lower sides (`x1 > 0`, `x2 > 1`, rewritten) and of one (`x1 > 0`,
    /// `x2 > 0`, kept).
    #[cfg(windows)]
    #[test]
    fn a_branch_on_two_compares_not_both_holding_on_the_gpu() {
        use super::super::bitcode::{Term, V, pred};
        let vals = [1.0f32, -1.0, 0.5, 2.0, f32::NAN].map(f32::to_bits);
        let cases: Vec<[u32; 4]> = vals.iter().flat_map(|&a| vals.iter().map(move |&b| [a, b, 0, 0])).collect();
        for k in [1.0f32, 0.0] {
            let shader = compares_branched(move |s, b, [x1, x2, _]: [V; 3]| {
                let (zero, kk, t) = (s.m.f32(0), s.m.f32(k.to_bits()), s.m.bool(true));
                let c1 = s.m.cmp(b, pred::OGT, x1, zero);
                let c2 = s.m.cmp(b, pred::OGT, x2, kk);
                let n = s.m.bin(b, super::super::bitcode::Bin::Xor, c1, t);
                let not_both = s.m.select(b, c2, n, t);
                let (body, end) = (s.m.new_block(), s.m.new_block());
                s.m.terminate(b, Term::CondBr(not_both, end, body));
                s.m.terminate(body, Term::Br(end));
                let (k0, k1) = (s.m.i32(0), s.m.i32(1));
                let phi = s.m.phi(end, s.t.i32);
                s.m.set_phi(phi, vec![(k0, b), (k1, body)]);
                (end, phi)
            });
            d3d12_cases::run_dwords_cases(&shader, &cases, 1, |backend, i, got| {
                let [a, c] = [cases[i][0], cases[i][1]].map(f32::from_bits);
                assert_eq!(got[0], u32::from(a > 0.0 && c > k), "{backend}: x1 {a}, x2 {c}, x2 > {k}");
            });
        }
    }

    /// [`inverted_test`] on the host GPU: 16 threads counted into each of lists 0 to 2, and
    /// each thread's `x` stored but where it is 3. Branching on the inversion, the AMD driver
    /// (Adrenalin 32.0.32029.2010) took `x` for 3 past the branch, counting the 48 threads
    /// into list 3 and storing 3 ([`super::super::bitcode::Module::not_of`]).
    #[cfg(windows)]
    #[test]
    fn lanes_past_an_inverted_test_keep_their_own_values_on_the_gpu() {
        let shader = inverted_test();
        let mut want = vec![16, 16, 16, 0];
        want.resize(16, 0);
        want.extend((0..64).map(|t| if t & 3 == 3 { 0 } else { t & 3 }));
        d3d12_cases::run_dwords_cases(&shader, &[[0; 4]], 80, |backend, _, got| {
            assert_eq!(got, &want[..], "{backend}");
        });
    }
}
