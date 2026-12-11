//! Cross-platform unit and regression tests for `shaders` (no Windows GPU required).
//!
//! Lives under `tests/` so adding or updating tests does not change `shaders::sources()`
//! or invalidate on-disk shader caches.

use shaders::cache::CacheKey;
use shaders::dxbc::{Container, FourCC};
use shaders::dxil::{DxilProgram, ShaderKind};
use shaders::emit::{self, StaticSampler};
use shaders::gfx10::{self, Fields, Operand};
use shaders::native::{
    ComputeIo, HwStage, NativeProgram, PsInput, ResourceType, RootParam, RootType, StageIo, Usage,
    UsedResource, VsInput,
};
use shaders::{ShaderError, io, ir, resource, spill, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | u32::from(sdst) << 16 | 0x03 << 8 | u32::from(src0)
}

fn s_add_u32(sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | u32::from(sdst) << 16 | u32::from(src1) << 8 | u32::from(src0)
}

fn s_load_dwordx4(dst: u8, base: u8, byte_offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | u32::from(dst) << 6 | (u32::from(base) >> 1),
        125 << 25 | (byte_offset & 0x1F_FFFF),
    ]
}

fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | u32::from(vdst) << 17 | u32::from(op) << 9 | (u32::from(src0) & 0x1FF)
}

fn vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    u32::from(op) << 25 | u32::from(vdst) << 17 | u32::from(vsrc1) << 9 | (u32::from(src0) & 0x1FF)
}

fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    [
        0xD400_0000 | u32::from(op) << 16 | u32::from(vdst),
        (u32::from(src0) & 0x1FF)
            | (u32::from(src1) & 0x1FF) << 9
            | (u32::from(src2) & 0x1FF) << 18,
    ]
}

fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | u32::from(byte_off & 0xFFF),
        0x80 << 24 | (u32::from(srsrc) >> 2) << 16 | u32::from(vdata) << 8,
    ]
}

/// Builds a minimal wave32 compute shader with a raw UAV in table `s4` (descriptor in `s[8:11]`),
/// root constants `s0..s3`, and `body` followed by storing `v0` to byte 0 and `s_endpgm`.
fn emit_cs(body: &[u32], wave64: bool, lds_bytes: u32) -> emit::HostShader {
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4, 0));
    words.extend_from_slice(body);
    words.extend_from_slice(&buffer_store_dword(0, 8, 0));
    words.push(S_ENDPGM);
    let rsrc2 = (5 << 1) | ((lds_bytes / 512) << 15);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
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
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2,
            threads: [if wave64 { 64 } else { 32 }, 1, 1],
        }),
        code: words_to_bytes(&words),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
    let io = io::raise(&p, &native).expect("io::raise");
    let c = Container {
        digest: [0; 16],
        version: (0, 0),
        size: 0,
        parts: Vec::new(),
        raw: &[],
    };
    let shader = emit::emit(&c, &native, &p, &st, &io, &res).expect("emit");
    // Round-trip the emitted DXBC container and verify every chunk offset is 4-byte aligned.
    let parsed = Container::parse(&shader.dxil).expect("emitted DXBC parses");
    assert_eq!(parsed.digest, emit::container_digest(&shader.dxil));
    assert!(parsed.part(FourCC::DXIL).is_some());
    shader
}

// ---------------------------------------------------------------------------
// 1. Frontend: DXBC, DXIL, Native metadata, StaticSampler, CacheKey
// ---------------------------------------------------------------------------

fn make_dxbc(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|(_, d)| 8 + d.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
    let mut off = table;
    for (_, d) in parts {
        out.extend_from_slice(&(off as u32).to_le_bytes());
        off += 8 + d.len();
    }
    for (cc, d) in parts {
        out.extend_from_slice(*cc);
        out.extend_from_slice(&(d.len() as u32).to_le_bytes());
        out.extend_from_slice(d);
    }
    out
}

#[test]
fn dxbc_parse_valid_and_malformed_containers() {
    assert_eq!(Container::parse(b"NOT_DXBC").unwrap_err(), ShaderError::NotDxbc);
    assert_eq!(Container::parse(b"DXBC").unwrap_err(), ShaderError::NotDxbc);

    let ok = make_dxbc(&[(b"TEST", &[1, 2, 3, 4])]);
    let parsed = Container::parse(&ok).unwrap();
    assert_eq!(parsed.parts.len(), 1);
    assert_eq!(parsed.part(FourCC(*b"TEST")).map(|p| p.data), Some(&[1u8, 2, 3, 4][..]));

    // Declared total > actual length.
    let mut big = ok.clone();
    big[0x18..0x1C].copy_from_slice(&(9999u32).to_le_bytes());
    assert!(matches!(Container::parse(&big), Err(ShaderError::Malformed(_))));

    // Declared total < HEADER_SIZE.
    let mut tiny = ok.clone();
    tiny[0x18..0x1C].copy_from_slice(&16u32.to_le_bytes());
    assert!(matches!(Container::parse(&tiny), Err(ShaderError::Malformed(_))));

    // Implausible part count (> 256).
    let mut many = ok.clone();
    many[0x1C..0x20].copy_from_slice(&300u32.to_le_bytes());
    assert!(matches!(Container::parse(&many), Err(ShaderError::Malformed(_))));
}

#[test]
fn dxil_parse_valid_and_malformed_programs() {
    let bc = [b'B', b'C', 0xC0, 0xDE, 0, 0, 0, 0];
    let mut part = Vec::new();
    // Compute shader (kind = 5), SM 6.6 -> (5 << 16) | (6 << 4) | 6.
    part.extend_from_slice(&((5u32 << 16) | (6 << 4) | 6).to_le_bytes());
    part.extend_from_slice(&8u32.to_le_bytes()); // 8 dwords = 32 bytes
    part.extend_from_slice(b"DXIL");
    part.extend_from_slice(&0x106u32.to_le_bytes());
    part.extend_from_slice(&16u32.to_le_bytes()); // bitcode offset from byte 8 -> 24
    part.extend_from_slice(&(bc.len() as u32).to_le_bytes());
    part.extend_from_slice(&bc);

    let prog = DxilProgram::parse(&part).unwrap();
    assert_eq!(prog.kind, ShaderKind::Compute);
    assert_eq!(prog.shader_model, (6, 6));
    assert_eq!(prog.bitcode, &bc);
    assert!(prog.prefix.is_empty());

    // Corrupt LLVM magic.
    let mut bad_magic = part.clone();
    bad_magic[24] = 0;
    assert!(matches!(DxilProgram::parse(&bad_magic), Err(ShaderError::Malformed(_))));

    // Truncated part.
    assert!(matches!(DxilProgram::parse(&part[..12]), Err(ShaderError::Malformed(_))));
}

#[test]
fn compute_io_bitfields_and_user_sgpr_bounds() {
    // Reserved thread_id_vgprs value 3 must clamp to 3 (never 4).
    let cs = ComputeIo {
        rsrc2: (14 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (3 << 11) | (4 << 15),
        threads: [64, 1, 1],
    };
    assert_eq!(cs.user_sgprs(), 14);
    assert_eq!(cs.thread_id_vgprs(), 3);
    assert_eq!(cs.lds_bytes(), 4 * 512);
    assert_eq!(cs.system_sgprs(), ([Some(14), Some(15), Some(16)], None));
    assert_eq!(cs.initialized_sgprs(), 17);
    assert_eq!(HwStage::Ms.user_sgpr(250), 255); // saturates instead of panicking
}

#[test]
fn static_sampler_decodes_filters_address_and_lod() {
    let s = StaticSampler::from_words([0, 0x00C0_0100, 0x0850_0000, 0x8000_0000]);
    assert_eq!(s.address, [1, 1, 1]); // wrap
    assert_eq!(s.min_lod, 1.0);
    assert_eq!(s.border, 2); // opaque white
    assert_eq!(s.filter, 0x15); // linear min/mag/mip
}

#[test]
fn cache_key_varies_with_id_version_and_input() {
    let k1 = CacheKey::new("a", 1, &[b"hi"]);
    assert_ne!(k1, CacheKey::new("b", 1, &[b"hi"]));
    assert_ne!(k1, CacheKey::new("a", 2, &[b"hi"]));
    assert_ne!(k1, CacheKey::new("a", 1, &[b"yo"]));
    assert_eq!(k1, CacheKey::new("a", 1, &[b"h", b"i"]));
}

// ---------------------------------------------------------------------------
// 2. GFX10 Decoder, Fields, and SP3 Disassembly
// ---------------------------------------------------------------------------

#[test]
fn gfx10_vop3_v_interp_f16_attr63_w_is_two_dwords() {
    // v_interp_p1ll_f16 (VOP3 opcode 0x342) with src0 = attr63.w (0xFF).
    // Regression: 0xFF in src0 is an attribute code, not a 32-bit literal.
    let [w0, w1] = vop3(0x342, 1, 0xFF, 256, 0);
    let code = words_to_bytes(&[w0, w1, S_ENDPGM]);
    let list = gfx10::decode(&code).expect("decode v_interp_p1ll_f16");
    assert_eq!(list.len(), 2);
    assert_eq!(list[0].words.len(), 2);
    let Fields::Valu(v) = list[0].fields(false) else { panic!("expected VALU") };
    assert_eq!(
        v.src[0],
        Operand::Attr {
            index: 63,
            chan: 3,
            high: false
        }
    );
}

#[test]
fn gfx10_vop3_v_cmpx_writes_exec() {
    // VOP3 v_cmpx_eq_u32 (opcode 0xD2), vdst field = 0 (ignored on GFX10; writes EXEC).
    let [w0, w1] = vop3(0xD2, 0, 256, 257, 0);
    let code = words_to_bytes(&[w0, w1, S_ENDPGM]);
    let list = gfx10::decode(&code).unwrap();
    let Fields::Valu(v) = list[0].fields(false) else { panic!("expected VALU") };
    assert_eq!(v.dst, Some(Operand::Scalar { code: 126, dwords: 1 }));
}

#[test]
fn gfx10_ds_wrap_rtn_has_two_data_operands() {
    // ds_wrap_rtn_b32 (DS opcode 0x34)
    let w0 = 0x36 << 26 | 0x34 << 18;
    let w1 = 3 << 24 | 2 << 16 | 1 << 8 | 0; // vdst=v3, data1=v2, data0=v1, addr=v0
    let code = words_to_bytes(&[w0, w1, S_ENDPGM]);
    let list = gfx10::decode(&code).unwrap();
    let Fields::Ds { dst, data, .. } = list[0].fields(false) else { panic!("expected DS") };
    assert!(dst.is_some());
    assert_eq!(data.len(), 2);
}

#[test]
fn gfx10_image_sample_d_g16_packs_gradients() {
    // image_sample_d_g16 (MIMG opcode 0xA2 -> bit7=1 (w0&1=1), low7=0x22).
    // dim=1 (2D: 2 coords, 2 grads per axis) is in w0[5:3], a16=0 is in w1[30].
    let w0 = 0x3C << 26 | 0x22 << 18 | 1 << 8 | 1 << 3 | 1;
    let w1 = 0;
    let code = words_to_bytes(&[w0, w1, S_ENDPGM]);
    let list = gfx10::decode(&code).unwrap();
    assert_eq!(list[0].name(), Some("image_sample_d_g16"));
    let Fields::Image { addr, .. } = list[0].fields(false) else { panic!("expected Image") };
    // 2D with g16 & !a16: 2 coords + 2 * div_ceil(2, 2) = 4 dwords (not 6!).
    assert_eq!(addr.len(), 1);
    assert_eq!(addr[0], Operand::Vector { reg: 0, dwords: 4 });
}

#[test]
fn gfx10_far_jump_rejects_unaligned_target() {
    // s_getpc_b64 s[0:1] (offset 0), s_add_u32 s0, s0, literal 2 (offset 4, len 2 -> next=12),
    // s_setpc_b64 s[0:1] (offset 12): target = 0 + 4 + 2 = 6 (unaligned!).
    let s_getpc = 0xBE80_0000 | 0x1F << 8;
    let s_add_lit = 0x8000_0000 | (0xFF << 8) | 0;
    let s_setpc = 0xBE80_0000 | 0x20 << 8;
    let code = words_to_bytes(&[s_getpc, s_add_lit, 2, s_setpc, S_ENDPGM]);
    assert!(matches!(gfx10::decode(&code), Err(ShaderError::Isa { .. })));
}

#[test]
fn gfx10_sp3_formats_exp_pos4() {
    // exp pos4 (target = 16)
    let w0 = 0x3E << 26 | 16 << 4 | 0xF;
    let code = words_to_bytes(&[w0, 0, S_ENDPGM]);
    let list = gfx10::decode(&code).unwrap();
    assert!(list[0].text(false).contains("pos4"));
}

// ---------------------------------------------------------------------------
// 3. IR, Structuring, IO, Spill, and Resource Analysis
// ---------------------------------------------------------------------------

#[test]
fn ir_effects_deduplicates_writes_for_self_swap_and_swaprel() {
    // v_swap_b32 v0, v0 (VOP1 opcode 0x51)
    let swap_self = vop1(0x51, 0, 256);
    // v_swaprel_b32 v0, v1 (VOP1 opcode 0x68)
    let swaprel = vop1(0x68, 0, 257);
    let code = words_to_bytes(&[swap_self, swaprel, S_ENDPGM]);
    let p = ir::build(&code, false, 4).expect("ir::build");
    for inst in &p.blocks[0].insts {
        let mut regs: Vec<_> = inst.writes.iter().map(|w| w.0).collect();
        let before = regs.len();
        regs.sort_by_key(|r| format!("{r:?}"));
        regs.dedup();
        assert_eq!(regs.len(), before, "duplicate write in {}", inst.name());
    }
}

#[test]
fn structure_recognizes_wave32_s_cmp_eq_i32_and_null_mask_operand() {
    // v_cmp_eq_u32 vcc_lo, 0, v0
    // s_and_b32 s2, vcc_lo, null   (NULL = 125 -> Bool::FALSE)
    // s_cmp_eq_i32 vcc_lo, 0       (wave32 signed eq on mask)
    // s_cbranch_scc1 +1
    // s_endpgm
    let v_cmp = 0x7C00_0000 | 0xC2 << 17 | 128;
    let s_and_null = 0x8000_0000 | 0x0E << 23 | 2 << 16 | 125 << 8 | 106;
    let s_cmp_eq_i32 = 0xBF00_0000 | 0 << 16 | 128 << 8 | 106;
    let s_cbranch_scc1 = 0xBF80_0000 | 5 << 16 | 1;
    let code = words_to_bytes(&[v_cmp, s_and_null, s_cmp_eq_i32, s_cbranch_scc1, S_ENDPGM, S_ENDPGM]);
    let p = ir::build(&code, false, 4).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    // s2 = vcc_lo & NULL must fold to Bool::FALSE (not opaque).
    let s2_val = p.blocks[0].insts[1].write(ir::Reg::S(2)).unwrap();
    assert_eq!(st.masks.get(&s2_val), Some(&structure::Bool::FALSE));
}

#[test]
fn io_rejects_ps_exp_param0_and_vs_vgpr_overflow() {
    // PS with exp param0 (target = 32) must be Rejected, not Target::Unread.
    let exp_param0 = [0x3E << 26 | 32 << 4 | 0xF, 0];
    let ps = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ps {
            inputs: vec![PsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0xF,
                attr: 0,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            }],
            input_addr: 0,
            db_shader_control: 0,
            patches: Vec::new(),
        },
        code: words_to_bytes(&[exp_param0[0], exp_param0[1], S_ENDPGM]),
    };
    let p = ir::build(&ps.code, false, 4).unwrap();
    assert!(io::raise(&p, &ps).is_err());

    // VS with vgpr = 255 and mask = 0xF (channel 1 overflows u8).
    let vs = NativeProgram {
        stage: HwStage::Vs,
        wave64: false,
        vgprs: 4,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Vs {
            inputs: vec![VsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0xF,
                vgpr: 255,
            }],
            outputs: Vec::new(),
        },
        code: words_to_bytes(&[S_ENDPGM]),
    };
    let p_vs = ir::build(&vs.code, false, 4).unwrap();
    assert!(matches!(io::raise(&p_vs, &vs), Err(ShaderError::Malformed(_))));
}

#[test]
fn spill_does_not_collide_with_compute_system_sgprs() {
    // user_sgprs = 15 with tgid_x + tgid_y enabled -> initialized_sgprs = 17 > 16.
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 16,
            slot: 0,
        }],
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: (15 << 1) | (1 << 7) | (1 << 8),
            threads: [32, 1, 1],
        }),
        code: words_to_bytes(&[S_ENDPGM]),
    };
    assert!(!spill::is_spilled(&native));
}

#[test]
fn resource_track_handles_deep_diamond_s_add_dag_without_blowup() {
    // 36-level diamond DAG: s10 = s10 + s10 repeated 36 times (2^36 paths if unmemoized/uncapped).
    let mut words = vec![s_mov_b32(10, 129)]; // s10 = 1
    for _ in 0..36 {
        words.push(s_add_u32(10, 10, 10));
    }
    words.push(s_mov_b32(11, 128));
    // s_load_dword s12, s[10:11], 0 -> fails cleanly as non-root-param, but MUST finish instantly!
    words.extend_from_slice(&[0x3D << 26 | 12 << 6 | (10 >> 1), 125 << 25]);
    words.push(S_ENDPGM);
    let code = words_to_bytes(&words);
    let p = ir::build(&code, false, 4).unwrap();
    let _ = resource::track(&p, &[], HwStage::Cs, None);
}

// ---------------------------------------------------------------------------
// 4. End-to-End Cross-Platform Lowering Coverage (SOP, VALU, 16-bit, DPP, LDS, Wave64)
// ---------------------------------------------------------------------------

#[test]
fn lower_sop_and_valu32_and_compares() {
    let mut body = vec![
        // SOP: s_bfe_u32 (0x27), s_bfm_b32 (0x24), s_ff1_i32_b32 (0x13), s_flbit_i32_b32 (0x15)
        0x8000_0000 | 0x27 << 23 | 12 << 16 | 129 << 8 | 0,
        0x8000_0000 | 0x24 << 23 | 13 << 16 | 129 << 8 | 132,
        0xBE80_0000 | 14 << 16 | 0x13 << 8 | 12,
        0xBE80_0000 | 15 << 16 | 0x15 << 8 | 13,
        // VALU32: v_add_f32, v_max_f32, v_min_f32, v_sin_f32, v_fract_f32
        vop2(0x03, 1, 0, 12), // v_add_f32 v1, s12, v0
        vop2(0x10, 1, 1, 13), // v_max_f32 v1, s13, v1
        vop2(0x0F, 1, 1, 14), // v_min_f32 v1, s14, v1
        vop1(0x35, 1, 257), // v_sin_f32 v1, v1
        vop1(0x20, 0, 257), // v_fract_f32 v0, v1
    ];
    // VOP3: v_med3_f32 (0x157), v_bfe_u32 (0x148), v_alignbit_b32 (0x14E), v_cmp_t_u64, v_cmp_f_u64
    body.extend_from_slice(&vop3(0x157, 0, 256, 257, 128));
    body.extend_from_slice(&vop3(0x148, 0, 256, 129, 132)); // v_bfe_u32
    body.extend_from_slice(&vop3(0x14E, 0, 256, 257, 130)); // v_alignbit_b32
    body.extend_from_slice(&vop3(0xE7, 106, 256, 256, 0)); // v_cmp_t_u64
    body.extend_from_slice(&vop3(0xE0, 106, 256, 256, 0)); // v_cmp_f_u64
    emit_cs(&body, false, 0);
}

#[test]
fn lower_16bit_and_packed16_valu() {
    let mut body = vec![
        vop1(0x07, 1, 256), // v_cvt_f16_f32 v1, v0
        vop1(0x5B, 2, 257), // v_cvt_u16_f16 v2, v1 (uses is_nan_f32, not fcmp uno)
        vop1(0x5A, 3, 257), // v_cvt_i16_f16 v3, v1
    ];
    // v_add_nc_u16 (VOP3 0x303), v_ashrrev_i16 (VOP3 0x30C), v_pack_b32_f16 (VOP3 0x311)
    body.extend_from_slice(&vop3(0x303, 2, 258, 129, 0));
    body.extend_from_slice(&vop3(0x30C, 3, 129, 259, 0));
    body.extend_from_slice(&vop3(0x311, 0, 257, 258, 0));
    // VOP3P: v_pk_add_i16 (0x0A), v_pk_ashrrev_i16 (0x06)
    let pk_add = [0xCC00_0000 | 0x0A << 16 | 0, 256 | 257 << 9];
    let pk_ashr = [0xCC00_0000 | 0x06 << 16 | 0, 129 | 256 << 9];
    body.extend_from_slice(&pk_add);
    body.extend_from_slice(&pk_ashr);
    emit_cs(&body, false, 0);
}

#[test]
fn lower_cross_lane_writelane_dpp_and_permlane() {
    let mut body = Vec::new();
    // v_writelane_b32 v1, s0, s1 (VOP3 0x361) — works with arbitrary lane index (masked)
    body.extend_from_slice(&vop3(0x361, 1, 0, 1, 0));
    // v_readlane_b32 s12, v1, s1 (VOP3 0x360)
    body.extend_from_slice(&vop3(0x360, 12, 257, 1, 0));
    // DPP16 ROW_SHR(1) on v_mov_b32 v2, v1: src0=0xFA, ctrl=0x111, bound_ctrl=1, row/bank=0xF
    body.push(vop1(0x01, 2, 0xFA));
    body.push(1 | (0x111 << 8) | (1 << 19) | (0xF << 24) | (0xF << 28));
    // v_permlane16_b32 v3, v2, s0, s1 (VOP3 0x377)
    body.extend_from_slice(&vop3(0x377, 3, 258, 0, 1));
    // v_permlanex16_b32 v0, v3, s0, s1 (VOP3 0x378)
    body.extend_from_slice(&vop3(0x378, 0, 259, 0, 1));
    emit_cs(&body, false, 0);
}

#[test]
fn lower_lds_reads_writes_and_float_max() {
    let body = vec![
        vop1(0x01, 1, 128), // v1 = 0 (addr)
        // ds_write_b32 v1, v0 (DS 0x0D)
        0x36 << 26 | 0x0D << 18,
        0 << 8 | 1,
        // ds_write_b16 v1, v0 (DS 0x1F)
        0x36 << 26 | 0x1F << 18,
        0 << 8 | 1,
        // ds_read_u16 v2, v1 (DS 0x38)
        0x36 << 26 | 0x38 << 18,
        2 << 24 | 1,
        // ds_max_f32 v1, v0 (DS 0x12)
        0x36 << 26 | 0x12 << 18,
        0 << 8 | 1,
        // ds_read_b32 v0, v1 (DS 0x36)
        0x36 << 26 | 0x36 << 18,
        0 << 24 | 1,
    ];
    emit_cs(&body, false, 1024);
}

#[test]
fn lower_wave64_compute_shader_end_to_end() {
    let body = vec![vop2(0x03, 0, 0, 129)]; // v_add_f32 v0, 1, v0
    emit_cs(&body, true, 0);
}
