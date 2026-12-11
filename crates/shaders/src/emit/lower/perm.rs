//! `v_perm_b32` and `v_movrels_b32` for the DXIL emitter.
//!
//! For `v_perm_b32`, each result byte is a byte of `{src0, src1}` (`src1` the low dword) picked by
//! the matching selector byte of `src2`; 8-11 repeat the sign of bytes 1 and 3 of `src1`, then of
//! `src0`; 12 is `0x00`, higher `0xFF`.
//!
//! For `v_movrels_b32`, `regs[m0]` (or `0` when `M0` names no register in `regs`) lowers as a
//! `log2(regs.len())`-deep binary select tree instead of a linear chain of compares and selects.

use super::{Attr, Bin, Lower, V, pred};

/// What one result byte of `v_perm_b32` is, for a constant selector byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Byte {
    /// Byte `j` of `src0` (`true`) or `src1` (`false`).
    Data(bool, u32),
    /// Sign of bit 15 (`false`) or bit 31 (`true`) of `src0` (`true`) or `src1` (`false`).
    Sign(bool, bool),
    Zero,
    Ones,
}

fn byte(pick: u32) -> Byte {
    match pick {
        0..=3 => Byte::Data(false, pick),
        4..=7 => Byte::Data(true, pick - 4),
        8..=11 => Byte::Sign(pick >= 10, pick % 2 == 1),
        12 => Byte::Zero,
        _ => Byte::Ones,
    }
}

impl Lower<'_> {
    /// `v_perm_b32` with selector `sel` known at translation time: result bytes coming from the
    /// same source moved by the same distance become one shift and one mask (omitted when the shift
    /// already clears every other bit), sign bytes of one source become one arithmetic shift and
    /// a mask (omitted for `0xFFFF_FFFF`), and `0xFF` bytes fold into one constant.
    pub(super) fn perm_constant(&mut self, a: V, b: V, sel: u32) -> V {
        let c = self.cur;
        // (source, left shift in bits, negative right) -> result bit mask
        let mut moves: Vec<(bool, i32, u32)> = Vec::new();
        let mut signs: Vec<(bool, bool, u32)> = Vec::new();
        let mut ones = 0u32;
        for i in 0..4u32 {
            let at = 0xFFu32 << (8 * i);
            match byte(sel >> (8 * i) & 0xFF) {
                Byte::Data(src, j) => {
                    let shift = 8 * (i as i32 - j as i32);
                    match moves.iter_mut().find(|m| m.0 == src && m.1 == shift) {
                        Some(m) => m.2 |= at,
                        None => moves.push((src, shift, at)),
                    }
                }
                Byte::Sign(src, high) => match signs.iter_mut().find(|s| s.0 == src && s.1 == high)
                {
                    Some(s) => s.2 |= at,
                    None => signs.push((src, high, at)),
                },
                Byte::Zero => {}
                Byte::Ones => ones |= at,
            }
        }
        let mut parts = Vec::new();
        for (src, shift, mask) in moves {
            let x = if src { a } else { b };
            let (x, live) = match shift {
                0 => (x, u32::MAX),
                s if s > 0 => {
                    let k = self.s.m.i32(s as u32);
                    (self.s.m.bin(c, Bin::Shl, x, k), u32::MAX << s)
                }
                s => {
                    let k = self.s.m.i32((-s) as u32);
                    (self.s.m.bin(c, Bin::LShr, x, k), u32::MAX >> -s)
                }
            };
            parts.push(if live & !mask == 0 {
                x
            } else {
                let m = self.s.m.i32(mask);
                self.s.m.bin(c, Bin::And, x, m)
            });
        }
        for (src, high, mask) in signs {
            let mut x = if src { a } else { b };
            if !high {
                let k16 = self.s.m.i32(16);
                x = self.s.m.bin(c, Bin::Shl, x, k16);
            }
            let k31 = self.s.m.i32(31);
            let x = self.s.m.bin(c, Bin::AShr, x, k31);
            parts.push(if mask == u32::MAX {
                x
            } else {
                let m = self.s.m.i32(mask);
                self.s.m.bin(c, Bin::And, x, m)
            });
        }
        if ones != 0 || parts.is_empty() {
            parts.push(self.s.m.i32(ones));
        }
        let mut r = parts[0];
        for &p in &parts[1..] {
            r = self.s.m.bin(c, Bin::Or, r, p);
        }
        r
    }

    /// `v_perm_b32` with a selector known only at run time. Selector bytes 0-15 index the 16 bytes
    /// of four dwords: `src1`, `src0`, the sign bytes (8-11) and `0xFFFF_FF00` (12 is `0x00`,
    /// 13-15 `0xFF`); a byte above 15 counts as 15. Per result byte: the selector byte, an
    /// unsigned minimum (`UMin`), a choice of dword among the four, a shift and a mask.
    pub(super) fn perm_dynamic(&mut self, a: V, b: V, sv: V) -> V {
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        // The sign bytes: bit 15 then 31 of src1, then of src0.
        let mut sx = None;
        for (i, (src, high)) in [(b, false), (b, true), (a, false), (a, true)]
            .into_iter()
            .enumerate()
        {
            let mut x = src;
            if !high {
                let k16 = k(self, 16);
                x = self.s.m.bin(c, Bin::Shl, x, k16);
            }
            let k31 = k(self, 31);
            let x = self.s.m.bin(c, Bin::AShr, x, k31);
            let m = k(self, 0xFF << (8 * i));
            let x = self.s.m.bin(c, Bin::And, x, m);
            sx = Some(match sx {
                None => x,
                Some(s) => self.s.m.bin(c, Bin::Or, s, x),
            });
        }
        let sx = sx.expect("four sign bytes");
        let fixed = k(self, 0xFFFF_FF00);
        let (ff, fifteen, seven, four, three, zero) = (
            k(self, 0xFF),
            k(self, 15),
            k(self, 7),
            k(self, 4),
            k(self, 3),
            k(self, 0),
        );
        let mut r = None;
        for i in 0..4u32 {
            let mut s = sv;
            if i > 0 {
                let at = k(self, 8 * i);
                s = self.s.m.bin(c, Bin::LShr, s, at);
            }
            if i < 3 {
                s = self.s.m.bin(c, Bin::And, s, ff);
            }
            let i32t = self.s.t.i32;
            let s = self
                .s
                .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[s, fifteen]);
            let high = self.s.m.cmp(c, pred::IUGT, s, seven);
            let odd = self.s.m.bin(c, Bin::And, s, four);
            let odd = self.s.m.cmp(c, pred::NE, odd, zero);
            let low_word = self.s.m.select(c, odd, a, b);
            let high_word = self.s.m.select(c, odd, fixed, sx);
            let word = self.s.m.select(c, high, high_word, low_word);
            let n = self.s.m.bin(c, Bin::And, s, three);
            let n = self.s.m.bin(c, Bin::Shl, n, three);
            let x = self.s.m.bin(c, Bin::LShr, word, n);
            let mut x = self.s.m.bin(c, Bin::And, x, ff);
            if i > 0 {
                let at = k(self, 8 * i);
                x = self.s.m.bin(c, Bin::Shl, x, at);
            }
            r = Some(match r {
                None => x,
                Some(r) => self.s.m.bin(c, Bin::Or, r, x),
            });
        }
        r.expect("four bytes")
    }

    /// `regs[m0]`, or 0 when `M0` names no register of `regs` (`v_movrels_b32`): a tree of selects
    /// on `M0`'s bits, `log2(regs.len())` deep, rather than a linear compare-and-select chain.
    pub(super) fn indexed_read(&mut self, c: usize, m0: V, regs: Vec<V>) -> V {
        let zero = self.s.m.i32(0);
        if regs.is_empty() {
            return zero;
        }
        let levels = regs.len().next_power_of_two().trailing_zeros();
        let (mut level, one) = (regs, self.s.m.i32(1));
        for bit in 0..levels {
            let at = self.s.m.i32(bit);
            let shifted = self.s.m.bin(c, Bin::LShr, m0, at);
            let low = self.s.m.bin(c, Bin::And, shifted, one);
            let set = self.s.m.cmp(c, pred::NE, low, zero);
            level = level
                .chunks(2)
                .map(|pair| {
                    let hi = pair.get(1).copied().unwrap_or(zero);
                    self.s.m.select(c, set, hi, pair[0])
                })
                .collect();
        }
        // Past the last power of two the tree covers: no register.
        let span = self.s.m.i32(1 << levels);
        let within = self.s.m.cmp(c, pred::IULT, m0, span);
        self.s.m.select(c, within, level[0], zero)
    }
}

#[cfg(test)]
mod tests {
    use super::{Byte, byte};

    #[test]
    fn byte_classification_covers_all_selector_codes() {
        for j in 0..4u32 {
            assert_eq!(byte(j), Byte::Data(false, j));
            assert_eq!(byte(4 + j), Byte::Data(true, j));
        }
        assert_eq!(byte(8), Byte::Sign(false, false));
        assert_eq!(byte(9), Byte::Sign(false, true));
        assert_eq!(byte(10), Byte::Sign(true, false));
        assert_eq!(byte(11), Byte::Sign(true, true));
        assert_eq!(byte(12), Byte::Zero);
        for p in 13..=255u32 {
            assert_eq!(byte(p), Byte::Ones);
        }
    }

    #[cfg(windows)]
    mod gpu {
        use crate::dxbc::{Container, FourCC};
        use crate::emit::buffer_tests::gpu::{
            S_ENDPGM, build_valu_cs, d3d12_cases::run_dwords_cases, lower_ir_validated,
            lower_validated, s_load_dwordx4, s_mov_b32, sgpr, vgpr, vop1, vop2, vop3,
        };
        use crate::ir;
        use crate::native::{
            ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo,
            UsedResource,
        };

        fn sfi0_flags(dxil: &[u8]) -> u64 {
            let parsed = Container::parse(dxil).expect("parse DXBC");
            let sfi0 = parsed.part(FourCC::SFI0).expect("SFI0 part");
            u64::from_le_bytes(sfi0.data.try_into().expect("SFI0 len"))
        }

        #[test]
        fn perm_b32_constant_and_dynamic_selectors_match_rdna2() {
            fn perm_model(a: u32, b: u32, sel: u32) -> u32 {
                let mut out = 0;
                for i in 0..4 {
                    let s = sel >> (8 * i) & 0xFF;
                    let byte = match s {
                        0..=3 => b >> (8 * s) & 0xFF,
                        4..=7 => a >> (8 * (s - 4)) & 0xFF,
                        8..=11 => {
                            let src = if s < 10 { b } else { a };
                            let bit = if s.is_multiple_of(2) { 15 } else { 31 };
                            if src >> bit & 1 != 0 { 0xFF } else { 0 }
                        }
                        12 => 0,
                        _ => 0xFF,
                    };
                    out |= byte << (8 * i);
                }
                out
            }

            let dyn_shader = build_valu_cs(&vop3(0x344, 0, vgpr(1), vgpr(2), vgpr(3)));
            assert_eq!(
                sfi0_flags(&dyn_shader.dxil) & 0x8000,
                0,
                "dynamic v_perm_b32 must not require INT64"
            );

            let a = 0x81_42_F3_04u32;
            let b = 0x11_99_22_FFu32;
            let sels = [
                0x0405_0607u32,
                0x0504_0100,
                0x0302_0100,
                0x0A0A_0504,
                0x0A0A_0A0A,
                0x0B09_080C,
                0x0C0C_0C0C,
                0x0C0D_0E0F,
                0x80FF_0C03,
            ];
            let inputs: Vec<[u32; 4]> = sels.iter().map(|&s| [a, b, s, 0]).collect();
            run_dwords_cases(&dyn_shader, &inputs, 1, |backend, i, got| {
                assert_eq!(
                    got[0],
                    perm_model(a, b, sels[i]),
                    "{backend} dyn {:#010x}",
                    sels[i]
                );
            });

            for &sel in &sels {
                let mut lit_words = vop3(0x344, 0, vgpr(1), vgpr(2), 0xFF).to_vec();
                lit_words.push(sel);
                let lit_shader = build_valu_cs(&lit_words);
                assert_eq!(
                    sfi0_flags(&lit_shader.dxil) & 0x8000,
                    0,
                    "constant v_perm_b32 must not require INT64"
                );
                run_dwords_cases(&lit_shader, &[[a, b, 0, 0]], 1, |backend, _, got| {
                    assert_eq!(got[0], perm_model(a, b, sel), "{backend} lit {sel:#010x}");
                });

                // Constant selector moved into an SGPR so `s.m.int_k(sv)` triggers `perm_constant`.
                let mut sgpr_words = vec![0xBE8C_03FF, sel]; // s_mov_b32 s12, sel
                sgpr_words.extend_from_slice(&vop3(0x344, 0, vgpr(1), vgpr(2), sgpr(12)));
                let sgpr_shader = build_valu_cs(&sgpr_words);
                assert_eq!(sfi0_flags(&sgpr_shader.dxil) & 0x8000, 0);
                run_dwords_cases(&sgpr_shader, &[[a, b, 0, 0]], 1, |backend, _, got| {
                    assert_eq!(got[0], perm_model(a, b, sel), "{backend} sgpr {sel:#010x}");
                });
            }
        }

        #[test]
        fn indexed_read_handles_non_power_of_two_ranges_and_oob() {
            for vgprs in [10u32, 20, 130] {
                let last = vgprs - 1;
                let mut words = vec![s_mov_b32(5, 0x80)];
                words.extend_from_slice(&s_load_dwordx4(8, 4));
                for r in 1..last {
                    if r <= 64 {
                        words.push(vop2(0x25, r as u8, 128 + r as u16, 0));
                    } else {
                        words.extend([vop2(0x25, r as u8, 255, 0), r]);
                    }
                }
                words.extend([
                    vop1(0x01, last as u8, 255),
                    7777,
                    0xBE80_0300 | (124u32 << 16) | 1, // s_mov_b32 m0, s1
                    vop1(0x43, last as u8, vgpr(1)),
                    vop2(0x1A, 1, 130, 0),
                    0xE070_1000,
                    0x8002_0000 | last << 8 | 1,
                    S_ENDPGM,
                ]);
                let shader = lower_validated(&NativeProgram {
                    stage: HwStage::Cs,
                    wave64: false,
                    vgprs: vgprs as u16,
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
                            slot: 0,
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
                        slot: 0,
                    }],
                    io: StageIo::Cs(ComputeIo {
                        rsrc2: 5 << 1,
                        threads: [64, 1, 1],
                    }),
                    code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
                });
                let pow2 = (vgprs - 1).next_power_of_two();
                let m0_vals = [0u32, 1, vgprs - 3, vgprs - 2, vgprs - 1, pow2, u32::MAX];
                let cases: Vec<[u32; 4]> = m0_vals.iter().map(|&m| [0, m, 0, 0]).collect();
                run_dwords_cases(&shader, &cases, 64, |backend, i, got| {
                    let m0 = m0_vals[i];
                    let want: Vec<u32> = (0..64)
                        .map(|t| match m0 {
                            m if m < vgprs - 2 => t + 1 + m,
                            m if m == vgprs - 2 => 7777,
                            _ => 0,
                        })
                        .collect();
                    assert_eq!(got, want.as_slice(), "{backend} {vgprs} vgprs, m0={m0:#x}");
                });
            }
        }

        #[test]
        fn indexed_read_empty_range_for_unavailable_base_vgpr_returns_zero() {
            let cs_program = |src_vgpr: u8, vgprs: u16| {
                let mut words = vec![s_mov_b32(5, 0x80)];
                words.extend_from_slice(&s_load_dwordx4(8, 4));
                words.extend([
                    vop1(0x01, 2, 255),
                    7777,
                    0xBE80_0300 | (124u32 << 16) | 1, // s_mov_b32 m0, s1
                    vop1(0x43, 3, vgpr(src_vgpr)),   // v_movrels_b32 v3, v[src_vgpr]
                    vop2(0x1A, 1, 130, 0),
                    0xE070_1000,
                    0x8002_0000 | (3 << 8) | 1,
                    S_ENDPGM,
                ]);
                NativeProgram {
                    stage: HwStage::Cs,
                    wave64: false,
                    vgprs,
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
                            slot: 0,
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
                        slot: 0,
                    }],
                    io: StageIo::Cs(ComputeIo {
                        rsrc2: 5 << 1,
                        threads: [64, 1, 1],
                    }),
                    code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
                }
            };

            // Out-of-range starting VGPR is rejected by IR build before lowering.
            let oob = cs_program(4, 4);
            let err = ir::build(&oob.code, oob.wave64, oob.vgprs)
                .expect_err("v_movrels_b32 base >= vgprs must fail ir::build");
            assert!(
                matches!(err, crate::ShaderError::Isa { .. }),
                "unexpected error for out-of-range base VGPR: {err:?}"
            );

            // Simulate an unavailable starting VGPR in IR (`inst.read(Reg::V(2)) == None`)
            // so `lower` passes an empty source list to `indexed_read` and falls back to 0.
            let native = cs_program(2, 4);
            let mut p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            for block in &mut p.blocks {
                for inst in &mut block.insts {
                    if inst.name() == "v_movrels_b32" {
                        inst.reads.retain(|(reg, _)| !matches!(reg, ir::Reg::V(_)));
                        assert!(inst.read(ir::Reg::V(2)).is_none());
                    }
                }
            }
            let shader = lower_ir_validated(&native, &p);
            let m0_vals = [0u32, 1, 2, 3, 4, u32::MAX];
            let cases: Vec<[u32; 4]> = m0_vals.iter().map(|&m| [0, m, 0, 0]).collect();
            let want = [0u32; 64];
            run_dwords_cases(&shader, &cases, 64, |backend, i, got| {
                assert_eq!(
                    got, &want,
                    "{backend} empty indexed_read range, m0={:#x}",
                    m0_vals[i]
                );
            });
        }
    }
}
