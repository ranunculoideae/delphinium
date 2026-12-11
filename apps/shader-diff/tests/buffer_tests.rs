//! The tests of `shaders`' `emit::buffer_tests` that run the reference
//! interpreter ([`shader_diff::interp`]): its runs of their programs against
//! the hand-computed expectations, and their translations on the host GPU
//! against it.

mod gpu {
    use shaders::emit::buffer_tests::gpu::{
        COUNTER_CASES, PARKED_MASK_CASES, RAW_INDEX_CASES, SPARSE_HALF_SUM_CASES, TWO_SEARCHES_CASES, buffer_store_dword, console_cs,
        counter_add, counter_want, d3d12_cases, lower_validated, mtbuf, mtbuf_at, negated_else, normalized_codes, parked_mask_loop, parked_mask_want,
        raw_index_load, raw_index_want, sparse_half_sum, sparse_half_sum_want, tbuffer_load_body, two_searches, two_searches_want, vgpr,
        vop1, vop2, vop3,
    };
    use shaders::emit::buffer_tests::gpu::{S_ENDPGM, mubuf, s_load_dwordx4, s_mov_b32};
    use shaders::native::{ComputeIo, NativeProgram, StageIo};

    /// The console programs of the tbuffer and multiply-add cases of
    /// [`d3d12_cases`], run in the reference interpreter
    /// ([`shader_diff::interp`]) against the same hand-computed expectations:
    /// what the translation must match, checked without a GPU.
    mod interp_oracle {
        use super::*;
        use shader_diff::interp::{self, BufferDescriptor, Ranges};

        const TABLE: u32 = 0x1000;
        const BUFFER: u64 = 0x8000;

        /// The dword the [`console_cs`] of `body` stores at byte 0, for the
        /// root constants `case`; the table's first entry a raw V# of a
        /// 256-byte buffer with `stride`.
        fn run(body: &[u32], stride: u32, case: [u32; 4]) -> u32 {
            let native = console_cs(body, false, [1, 1, 1], false, None, stride);
            let v = interp::encode_buffer_descriptor(&BufferDescriptor {
                base: BUFFER,
                stride,
                num_records: 256,
                dst_sel: [4, 5, 6, 7],
                format: 22,
                oob_select: 3,
                ..BufferDescriptor::default()
            });
            let mut mem = Ranges::default();
            mem.map(u64::from(TABLE), v.iter().flat_map(|w| w.to_le_bytes()).collect());
            mem.map(BUFFER, vec![0; 256]);
            let d = interp::Dispatch { program: &native, user_sgprs: [&case[..], &[TABLE]].concat(), groups: [1, 1, 1] };
            interp::run_compute(&d, &mut mem).unwrap_or_else(|e| panic!("{e}"));
            u32::from_le_bytes(mem.bytes(BUFFER).expect("the buffer")[..4].try_into().expect("4 bytes"))
        }

        #[test]
        fn normalized_buffer_formats_load_their_ends_exactly() {
            let cases: &[(u8, u32, f32)] =
                &[(1, 0xFF, 1.0), (7, 0xFFFF, 1.0), (2, 0x7F, 1.0), (2, 0x81, -1.0), (2, 0x80, -1.0), (8, 0x7FFF, 1.0), (8, 0x8001, -1.0), (8, 0x8000, -1.0)];
            for &(format, stored, want) in cases {
                let got = run(&tbuffer_load_body(0, format), 0, [stored, 0, 0, 0]);
                assert_eq!(got, want.to_bits(), "format {format} of {stored:#x}");
            }
        }

        #[test]
        fn normalized_buffer_formats_load_correctly_rounded_quotients() {
            for (format, bits, signed) in [(1u8, 8u32, false), (7, 16, false), (2, 8, true), (8, 16, true), (50, 10, false), (51, 10, true)] {
                let body = tbuffer_load_body(0, format);
                for a in normalized_codes(bits) {
                    let (m, d, negative) = if signed {
                        let top = (1i32 << (bits - 1)) - 1;
                        let s = (((a << (32 - bits)) as i32) >> (32 - bits)).max(-top);
                        (s.unsigned_abs(), top as u32, s < 0)
                    } else {
                        (a, (1u32 << bits) - 1, false)
                    };
                    let q = if m == d { 1.0f32.to_bits() } else { shaders::emit::buffer_tests::nearest(m, d) };
                    let want = if negative { q | 0x8000_0000 } else { q };
                    assert_eq!(run(&body, 0, [a, 0, 0, 0]), want, "{bits}-bit format {format} code {a:#x}");
                }
            }
        }

        #[test]
        fn legacy_fma_takes_a_zero_factor_as_a_zero_product() {
            let (inf, nan) = (f32::INFINITY.to_bits(), f32::NAN.to_bits());
            let f = |x: f32| x.to_bits();
            let cases = [[0, inf, f(5.0), 0], [inf, 0, f(5.0), 0], [nan, 0x8000_0000, f(-1.5), 0], [f(2.0), f(3.0), f(1.0), 0]];
            let want = |[a, b, c, _]: [u32; 4]| {
                let (a, b, c) = (f32::from_bits(a), f32::from_bits(b), f32::from_bits(c));
                if a == 0.0 || b == 0.0 { 0.0 + c } else { a.mul_add(b, c) }.to_bits()
            };
            let fma = [0xD540_0000, 257 | 258 << 9 | 259 << 18];
            let fmac = [vop1(0x001, 0, vgpr(3)), 0x06 << 25 | 2 << 9 | 257];
            for body in [&fma[..], &fmac[..]] {
                for case in cases {
                    assert_eq!(run(body, 0, case), want(case), "{body:x?} {case:x?}");
                }
            }
        }

        #[test]
        fn normalized_codes_truncate_back_to_themselves() {
            for (format, bits) in [(1u8, 8u32), (7, 16)] {
                let scale = (((1u32 << bits) - 1) as f32).to_bits();
                let mut body = tbuffer_load_body(0, format);
                body.extend([0x07 << 25 | 0xFF, scale, vop1(0x07, 0, vgpr(0))]);
                for a in normalized_codes(bits) {
                    assert_eq!(run(&body, 0, [a, 0, 0, 0]), a, "{bits}-bit code {a}");
                }
            }
        }

        #[test]
        fn d16_tbuffer_loads_pack_two_halves_per_vgpr() {
            for (format, stored, want) in [(29u8, 0x4000_3C00u32, 0x4000_3C00u32), (27, 0xBEEF_1234, 0xBEEF_1234), (14, 0x00FF, 0x3C00)] {
                assert_eq!(run(&tbuffer_load_body(0x9, format), 0, [stored, 0, 0, 0]), want, "format {format}");
            }
        }

        #[test]
        fn indexed_tbuffer_loads_read_at_index_times_stride() {
            let mut body = buffer_store_dword(1, 8, 36).to_vec();
            body.push(vop1(0x001, 5, 130));
            body.extend(mtbuf_at(0, 0, 5, 8, 20, true, 4));
            assert_eq!(run(&body, 16, [0xC0FF_EE01, 0, 0, 0]), 0xC0FF_EE01);
        }

        #[test]
        fn tbuffer_loads_fill_missing_channels_with_zero() {
            for (format, stored) in [(20u8, 7u32), (22, 1.0f32.to_bits())] {
                for k in 0..4u8 {
                    let mut body = buffer_store_dword(1, 8, 0).to_vec();
                    body.extend(mtbuf(3, 4, 8, format));
                    body.push(vop1(0x001, 0, vgpr(4 + k)));
                    let want = if k == 0 { stored } else { 0 };
                    assert_eq!(run(&body, 0, [stored, 0, 0, 0]), want, "format {format}, channel {k}");
                }
            }
        }
    }

    /// The first `dwords` dwords that `native` (a [`console_cs`] of one group) stores for root
    /// constants `case`, run in the reference interpreter ([`shader_diff::interp`]), its view 512
    /// bytes of the table's stride, bounded raw (`OOB_SELECT` 3), or of the dwords if more.
    fn interp_dwords(native: &NativeProgram, case: [u32; 4], dwords: usize) -> Vec<u32> {
        use shader_diff::interp::{self, BufferDescriptor, Ranges};
        const TABLE: u32 = 0x1000;
        const BUFFER: u64 = 0x8000;
        let bytes = (4 * dwords).max(512);
        let v = interp::encode_buffer_descriptor(&BufferDescriptor {
            base: BUFFER,
            stride: native.used.first().map_or(0, |u| u.stride),
            num_records: bytes as u32,
            dst_sel: [4, 5, 6, 7],
            format: 22,
            oob_select: 3,
            ..BufferDescriptor::default()
        });
        let mut mem = Ranges::default();
        mem.map(u64::from(TABLE), v.iter().flat_map(|w| w.to_le_bytes()).collect());
        mem.map(BUFFER, vec![0; bytes]);
        let d = interp::Dispatch { program: native, user_sgprs: [&case[..], &[TABLE]].concat(), groups: [1, 1, 1] };
        interp::run_compute(&d, &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let bytes = mem.bytes(BUFFER).expect("the buffer");
        bytes[..4 * dwords].chunks(4).map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes"))).collect()
    }

    /// The reference interpreter ([`shader_diff::interp`]) runs [`parked_mask_loop`] as worked out
    /// by hand.
    #[test]
    fn a_lane_mask_parked_beside_a_lone_scalar_counts_its_lanes_in_the_interpreter() {
        let native = parked_mask_loop();
        for case in PARKED_MASK_CASES {
            assert_eq!(interp_dwords(&native, case, 65), parked_mask_want(case), "case {case:?}");
        }
    }

    /// The reference interpreter ([`shader_diff::interp`]) adds to the records [`counter_add`]
    /// names and nothing at an index past them.
    #[test]
    fn an_index_past_the_records_adds_nothing_in_the_interpreter() {
        for case in COUNTER_CASES {
            assert_eq!(interp_dwords(&counter_add(), case, 2), counter_want(case), "case {case:x?}");
        }
    }

    /// The reference interpreter ([`shader_diff::interp`]) reads nothing past a raw view's bytes.
    #[test]
    fn a_raw_index_past_2_32_reads_zero_in_the_interpreter() {
        for case in RAW_INDEX_CASES {
            assert_eq!(interp_dwords(&raw_index_load(), case, 1), [raw_index_want(case)], "case {case:x?}");
        }
    }

    /// The reference interpreter ([`shader_diff::interp`]) runs [`sparse_half_sum`] as worked out by
    /// hand.
    #[test]
    fn a_wave_sum_of_16_bit_floats_where_lanes_left_sums_in_the_interpreter() {
        let native = sparse_half_sum();
        for case in SPARSE_HALF_SUM_CASES {
            assert_eq!(interp_dwords(&native, case, 65), sparse_half_sum_want(case), "case {case:x?}");
        }
    }

    /// f32 bit patterns at the edges of rounding to 16 bits, of both signs: zeros and f32
    /// denormals, the half denormals (their ties, the last of them and what rounds up out
    /// of them), normal halves' ties, both sides of the overflow, infinities and NaNs with
    /// payloads; and eight mantissas (ties, below and above them, the last) of every exponent.
    #[cfg(windows)]
    fn f16_edges() -> Vec<u32> {
        let mut edges = vec![
            0, 1, 0x007F_FFFF, 0x0080_0000, 0x32FF_FFFF, 0x3300_0000, 0x3300_0001, 0x3380_0000, 0x33BF_FFFF,
            0x33C0_0000, 0x33C0_0001, 0x3420_0000, 0x3420_0001, 0x387F_C000, 0x387F_DFFF, 0x387F_E000, 0x387F_FFFF,
            0x3880_0000, 0x3880_1000, 0x3F80_0000, 0x3F80_0FFF, 0x3F80_1000, 0x3F80_1001, 0x3F80_3000, 0x477F_E000,
            0x477F_EFFF, 0x477F_F000, 0x477F_FFFF, 0x4780_0000, 0x7F7F_FFFF, 0x7F80_0000, 0x7F80_0001, 0x7F80_2000,
            0x7FA5_A000, 0x7FC0_0000, 0x7FFF_FFFF,
        ];
        for e in 0..=255 {
            edges.extend([0, 0x1000, 0x0FFF, 0x1FFF, 0x2000, 0x7F_E000, 0x7F_F001, 0x7F_FFFF].map(|m| e << 23 | m));
        }
        edges.iter().flat_map(|&x| [x, x | 1 << 31]).collect()
    }

    /// Floats narrow to 16 bits on the host GPU toward zero, over [`f16_edges`], as the reference
    /// interpreter ([`shader_diff::interp`]) runs `v_cvt_pkrtz_f16_f32` (two a dword): that
    /// instruction, and `v_cvt_f16_f32`, which the console rounds to nearest even and the
    /// translation narrows with the host's own conversion (`Lower::f16_narrow`).
    /// A NaN is any NaN.
    #[cfg(windows)]
    #[test]
    fn floats_narrow_to_16_bits_on_the_gpu_toward_zero() {
        let edges = f16_edges();
        // v_cvt_pkrtz_f16_f32 v0, v1, v2
        let toward_zero = console_cs(&[vop2(0x2F, 0, vgpr(1), 2)], false, [1, 1, 1], false, None, 0);
        // v_mov_b32 v0, 0; v_cvt_f16_f32 v0, v1
        let nearest = console_cs(&[vop1(0x001, 0, 128), vop1(0x00A, 0, vgpr(1))], false, [1, 1, 1], false, None, 0);
        let mut wrong = Vec::new();
        for (what, native, per, kept) in [("v_cvt_pkrtz_f16_f32", &toward_zero, 2, !0), ("v_cvt_f16_f32", &nearest, 1, 0xFFFF)] {
            let cases: Vec<[u32; 4]> = edges.chunks(per).map(|c| [c[0], c[per - 1], 0, 0]).collect();
            let want: Vec<u32> = cases.iter().map(|&case| interp_dwords(&toward_zero, case, 1)[0] & kept).collect();
            d3d12_cases::run_dwords_cases(&lower_validated(native), &cases, 1, |backend, i, got| {
                let nan = |x: u32| x & 0x7C00 == 0x7C00 && x & 0x3FF != 0;
                let halves = |x: u32| [x & 0xFFFF, x >> 16];
                let same = |(g, w): (u32, u32)| g == w || nan(g) && nan(w);
                if !halves(got[0]).into_iter().zip(halves(want[i])).all(same) {
                    wrong.push(format!("{backend}: {:x?} {what}: {:#010x}, want {:#010x}", &cases[i][..2], got[0], want[i]));
                }
            });
        }
        assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong[..wrong.len().min(20)].join("\n"));
    }

    /// A buffer two blocks store to, one of them only where a branch falls through, has its
    /// heap handle made once, in the block that loads its descriptor, and both stores go
    /// through it as in the reference interpreter ([`shader_diff::interp`]).
    #[cfg(windows)]
    #[test]
    fn a_descriptor_two_blocks_use_is_looked_up_once_where_it_is_loaded() {
        // v_mov_b32 v0, v1; s_cmp_lt_u32 s0, s1; s_cbranch_scc1 past the store;
        // buffer_store_dword v2, s[8:11], offset 4
        let mut body = vec![vop1(0x001, 0, vgpr(1)), 0xBF0A_0100, 0xBF85_0002];
        body.extend(buffer_store_dword(2, 8, 4));
        let native = console_cs(&body, false, [1, 1, 1], false, None, 0);
        shaders::emit::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        let shader = lower_validated(&native);
        let handles = shaders::emit::HEAP_HANDLES.with(|h| h.take());
        assert_eq!(handles, [(false, false)], "a handle a block");
        let cases = [[1, 2, 0, 0], [2, 1, 0, 0], [7, 7, 0, 0]];
        d3d12_cases::run_dwords_cases(&shader, &cases, 2, |backend, i, got| {
            assert_eq!(got, interp_dwords(&native, cases[i], 2), "{backend}: {:?}", cases[i]);
        });
    }

    /// The minimum, maximum and median of floats on the host GPU as in the reference
    /// interpreter ([`shader_diff::interp`]): a NaN is skipped (the median with one is the
    /// minimum of the others), and -0 orders below +0. DXIL leaves the order of the zeros
    /// to the host: the hardware's own instruction orders them, WARP gives the second
    /// operand; and the median of zeros of both signs is not held to the interpreter's.
    #[cfg(windows)]
    #[test]
    fn float_minimum_maximum_and_median_on_the_gpu_as_in_the_interpreter() {
        let f = |x: f32| x.to_bits();
        let values = [0, 1 << 31, f(f32::NAN), f(1.0), f(-1.0), f(f32::INFINITY), f(f32::NEG_INFINITY), f(1.5)];
        let pairs: Vec<[u32; 4]> = values.iter().flat_map(|&a| values.map(|b| [a, b, 0, 0])).collect();
        let triples: Vec<[u32; 4]> = pairs.iter().flat_map(|&[a, b, ..]| values.map(|c| [a, b, c, 0])).collect();
        let of_three = |op: u16| vop3(op, 0, vgpr(1), vgpr(2), vgpr(3)).to_vec();
        let programs = [
            ("v_max_f32", vec![vop2(0x10, 0, vgpr(1), 2)], &pairs, 2),
            ("v_min_f32", vec![vop2(0x0F, 0, vgpr(1), 2)], &pairs, 2),
            ("v_max3_f32", of_three(0x154), &triples, 3),
            ("v_min3_f32", of_three(0x151), &triples, 3),
            ("v_med3_f32", of_three(0x157), &triples, 3),
        ];
        let mut wrong = Vec::new();
        for (what, body, cases, operands) in programs {
            let native = console_cs(&body, false, [1, 1, 1], false, None, 0);
            let want: Vec<u32> = cases.iter().map(|&case| interp_dwords(&native, case, 1)[0]).collect();
            d3d12_cases::run_dwords_cases(&lower_validated(&native), cases, 1, |backend, i, got| {
                let nan = |x: u32| x & 0x7FFF_FFFF > 0x7F80_0000;
                let zeros = cases[i][..operands].iter().filter(|&&x| x << 1 == 0).count();
                let free = if what == "v_med3_f32" { zeros >= 2 } else { backend != "hardware" && zeros >= 2 };
                let same = got[0] == want[i] || nan(got[0]) && nan(want[i]) || free && (got[0] | want[i]) << 1 == 0;
                if !same {
                    wrong.push(format!("{backend}: {what} {:x?}: {:#010x}, want {:#010x}", &cases[i][..operands], got[0], want[i]));
                }
            });
        }
        assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong[..wrong.len().min(40)].join("\n"));
    }

    /// An invalid operation (0 times an infinity, an infinity less itself; in 32 and 16 bits)
    /// gives on the host GPU the reference interpreter's default NaN to the bit, its sign
    /// set: a program that tests a plane's sign decides on it. (WARP's 16-bit one is all
    /// ones, its sign set too.)
    #[cfg(windows)]
    #[test]
    fn invalid_operations_give_the_default_nan_on_the_gpu_as_in_the_interpreter() {
        let (inf, one) = (f32::INFINITY.to_bits(), 1f32.to_bits());
        let programs: [(&str, Vec<u32>, [u32; 4]); 4] = [
            ("v_mul_f32 0, inf", vec![vop2(0x08, 0, vgpr(1), 2)], [0, inf, 0, 0]),
            ("v_sub_f32 inf, inf", vec![vop2(0x04, 0, vgpr(1), 2)], [inf, inf, 0, 0]),
            ("v_fma_f32 0, inf, 1", vop3(0x14B, 0, vgpr(1), vgpr(2), vgpr(3)).to_vec(), [0, inf, one, 0]),
            ("v_mul_f16 0, inf", vec![vop1(0x001, 0, vgpr(3)), vop2(0x35, 0, vgpr(1), 2)], [0, 0x7C00, 0, 0]),
        ];
        let mut wrong = Vec::new();
        for (what, body, case) in programs {
            let native = console_cs(&body, false, [1, 1, 1], false, None, 0);
            let want = interp_dwords(&native, case, 1)[0];
            d3d12_cases::run_dwords_cases(&lower_validated(&native), &[case], 1, |backend, _, got| {
                let warp16 = backend == "warp" && what.contains("f16") && got[0] & !0x1FF == want & !0x1FF;
                if got[0] != want && !warp16 {
                    wrong.push(format!("{backend}: {what}: {:#010x}, want {want:#010x}", got[0]));
                }
            });
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Operands of 16-bit float arithmetic, two halves a dword: every pair of the edges
    /// (zeros, denormals, the ends of the normal halves, what makes ties and sums and
    /// products past the largest half, infinities and NaNs, of both signs) with a third,
    /// halves at random, and pairs a few last bits apart (sums that cancel).
    #[cfg(windows)]
    fn half_operands() -> Vec<[u32; 4]> {
        let edges: Vec<u32> = [
            0, 1, 2, 0x3FF, 0x400, 0x401, 0x0801, 0x17FE, 0x3555, 0x3BFF, 0x3C00, 0x3C01, 0x3E00, 0x4000, 0x4E01,
            0x5BFF, 0x5C00, 0x77FE, 0x7800, 0x7BFE, 0x7BFF, 0x7C00, 0x7C01, 0x7E00, 0x7FFF,
        ]
        .iter()
        .flat_map(|&h| [h, h | 0x8000])
        .collect();
        let n = edges.len();
        let mut cases = Vec::new();
        for i in 0..n {
            for j in 0..n {
                let (k, l) = ((7 * i + 13 * j) % n, (i + j) % n);
                cases.push([edges[i] | edges[j] << 16, edges[j] | edges[l] << 16, edges[k] | edges[i] << 16, 0]);
            }
        }
        let mut seed = 0x1234_5678u32;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for _ in 0..4000 {
            cases.push([random(), random(), random(), 0]);
        }
        for _ in 0..1000 {
            let (a, r) = (random(), random());
            cases.push([a, a ^ (r & 0x8007_8007), random(), 0]);
        }
        cases
    }

    /// The 16-bit float arithmetic the host's own 16-bit floats compute (`Lower::native16`)
    /// gives on the host GPU what the reference interpreter ([`shader_diff::interp`]) does, over
    /// [`half_operands`]: every sum, difference, product and fused multiply-add, the operand
    /// modifiers, the clamp and both halves of the packed forms, rounded once to nearest
    /// even. A NaN is any NaN. (In f32 the multiply-adds rounded twice: one half off the
    /// fused result in about one case of two thousand.) WARP is not the hardware's equal
    /// in two things, which only it may do: a result that rounds up past the largest half
    /// is that half there, not infinity, and its multiply-add is not fused (computed wider
    /// and rounded twice: a half off).
    #[cfg(windows)]
    #[test]
    fn halves_add_and_multiply_on_the_gpu_as_in_the_interpreter() {
        let cases = half_operands();
        // (each result half of its operands' halves: op_sel 0, op_sel_hi every operand's bit)
        let vop3p = |op: u32, n: u32| [0xCC00_0000 | op << 16 | (n >> 2) << 14, 0x101 | 0x102 << 9 | (n & 3) << 27];
        let [mul, add] = [vop3p(0x10, 3), vop3p(0x0F, 3)];
        let [fma_lo, fma_hi] = vop3p(0x0E, 7);
        let (fma, mul3) = (vop3(0x34B, 0, vgpr(1), vgpr(2), vgpr(3)), vop3(0x135, 0, vgpr(1), vgpr(2), 0));
        // (v0 is v3 before each: the third operand, and the half a 16-bit result keeps)
        let programs: [(&str, bool, Vec<u32>); 14] = [
            ("v_add_f16 v0, v1, v2", false, vec![vop2(0x32, 0, vgpr(1), 2)]),
            ("v_sub_f16 v0, v1, v2", false, vec![vop2(0x33, 0, vgpr(1), 2)]),
            ("v_subrev_f16 v0, v1, v2", false, vec![vop2(0x34, 0, vgpr(1), 2)]),
            ("v_mul_f16 v0, v1, v2", false, vec![vop2(0x35, 0, vgpr(1), 2)]),
            // (with pack/unpack elided, the host driver may contract fmul+fadd into fma)
            ("v_mul_f16 v4, v1, v2; v_add_f16 v0, v4, v3", false, vec![vop2(0x35, 4, vgpr(1), 2), vop2(0x32, 0, vgpr(4), 3)]),
            ("v_fmac_f16 v0, v1, v2", true, vec![vop2(0x36, 0, vgpr(1), 2)]),
            ("v_fma_f16 v0, v1, v2, v3", true, fma.to_vec()),
            ("v_fma_f16 v0, -v1, |v2|, -|v3|", true, vec![fma[0] | 6 << 8, fma[1] | 5 << 29]),
            ("v_fma_f16 v0, v1, v2, v3 clamp", true, vec![fma[0] | 1 << 15, fma[1]]),
            ("v_mul_f16 v0, v1, v2 clamp", false, vec![mul3[0] | 1 << 15, mul3[1]]),
            ("v_pk_add_f16 v0, v1, v2 clamp", false, vec![add[0] | 1 << 15, add[1]]),
            ("v_pk_add_f16 v0, v1, v2", false, add.to_vec()),
            ("v_pk_mul_f16 v0, v1, v2", false, mul.to_vec()),
            ("v_pk_fma_f16 v0, v1, v2, v3", true, vec![fma_lo, fma_hi | 0x103 << 18]),
        ];
        let fma_native = console_cs(&[&[vop1(0x001, 0, vgpr(3))][..], &fma].concat(), false, [1, 1, 1], false, None, 0);
        let fma_want: Vec<u32> = cases.iter().map(|&case| interp_dwords(&fma_native, case, 1)[0]).collect();
        let mut wrong = Vec::new();
        for (what, fused, body) in programs {
            let body = [&[vop1(0x001, 0, vgpr(3))][..], &body].concat();
            let native = console_cs(&body, false, [1, 1, 1], false, None, 0);
            let want: Vec<u32> = cases.iter().map(|&case| interp_dwords(&native, case, 1)[0]).collect();
            let may_contract = what.contains(';');
            d3d12_cases::run_dwords_cases(&lower_validated(&native), &cases, 1, |backend, i, got| {
                let nan = |x: u32| x & 0x7C00 == 0x7C00 && x & 0x3FF != 0;
                let halves = |x: u32| [x & 0xFFFF, x >> 16];
                let same = |(g, w): (u32, u32)| {
                    let warps = w & 0x7FFF == 0x7C00 && g + 1 == w || fused && g.abs_diff(w) == 1;
                    g == w || nan(g) && nan(w) || backend == "warp" && warps
                };
                let ok = halves(got[0]).into_iter().zip(halves(want[i])).all(same)
                    || may_contract && halves(got[0]).into_iter().zip(halves(fma_want[i])).all(same);
                if !ok {
                    wrong.push(format!("{backend}: {what} of {:08x?}: {:#010x}, want {:#010x}", &cases[i][..3], got[0], want[i]));
                }
            });
        }
        assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong[..wrong.len().min(20)].join("\n"));
    }

    /// Expanded `Lower::native16` ops (`min/max/min3/max3/med3/pk_min/pk_max`,
    /// `floor/ceil/trunc/rndne`, `rcp/sqrt/rsq/exp/log`) validate in DXIL and match the
    /// reference interpreter on both hardware GPU and WARP.
    #[cfg(windows)]
    #[test]
    fn halves_minmax_rounding_and_transcendentals_on_the_gpu() {
        // Representative f16 values: +-0, subnormals, +-0.5, +-1, +-1.5, +-2.5, +-4, 10, max, +-inf, NaN.
        let vals: [u32; 16] = [
            0x0000, 0x8000, 0x0001, 0x3800, 0xB800, 0x3C00, 0xBC00, 0x3E00,
            0xBE00, 0x4100, 0xC100, 0x4400, 0x4900, 0x7BFF, 0x7C00, 0x7E00,
        ];
        let mut cases = Vec::new();
        for (i, &a) in vals.iter().enumerate() {
            for (j, &b) in vals.iter().enumerate() {
                let c = vals[(i * 3 + j * 5) % vals.len()];
                cases.push([a | b << 16, b | c << 16, c | a << 16, 0]);
            }
        }
        let vop3p = |op: u32| [0xCC00_0000 | op << 16, 0x101 | 0x102 << 9 | 3 << 27];
        let of3 = |op: u16| vop3(op, 0, vgpr(1), vgpr(2), vgpr(3)).to_vec();
        // (name, body, approx_ulp, zero_sign_free)
        let programs: [(&str, Vec<u32>, u32, bool); 16] = [
            ("v_min_f16", vec![vop2(0x3A, 0, vgpr(1), 2)], 0, true),
            ("v_max_f16", vec![vop2(0x39, 0, vgpr(1), 2)], 0, true),
            ("v_min3_f16", of3(0x351), 0, true),
            ("v_max3_f16", of3(0x354), 0, true),
            ("v_med3_f16", of3(0x357), 0, true),
            ("v_pk_min_f16", vop3p(0x11).to_vec(), 0, true),
            ("v_pk_max_f16", vop3p(0x12).to_vec(), 0, true),
            ("v_floor_f16", vec![vop1(0x5B, 0, vgpr(1))], 0, false),
            ("v_ceil_f16", vec![vop1(0x5C, 0, vgpr(1))], 0, false),
            ("v_trunc_f16", vec![vop1(0x5D, 0, vgpr(1))], 0, false),
            ("v_rndne_f16", vec![vop1(0x5E, 0, vgpr(1))], 0, false),
            ("v_rcp_f16", vec![vop1(0x54, 0, vgpr(1))], 1, false),
            ("v_sqrt_f16", vec![vop1(0x55, 0, vgpr(1))], 1, false),
            ("v_rsq_f16", vec![vop1(0x56, 0, vgpr(1))], 1, false),
            ("v_exp_f16", vec![vop1(0x58, 0, vgpr(1))], 1, false),
            ("v_log_f16", vec![vop1(0x57, 0, vgpr(1))], 1, false),
        ];
        let mut wrong = Vec::new();
        for (what, body, ulp, zero_free) in programs {
            let body = [&[vop1(0x001, 0, vgpr(3))][..], &body].concat();
            let native = console_cs(&body, false, [1, 1, 1], false, None, 0);
            let want: Vec<u32> = cases.iter().map(|&case| interp_dwords(&native, case, 1)[0]).collect();
            d3d12_cases::run_dwords_cases(&lower_validated(&native), &cases, 1, |backend, i, got| {
                let nan = |x: u32| x & 0x7C00 == 0x7C00 && x & 0x3FF != 0;
                let halves = |x: u32| [x & 0xFFFF, x >> 16];
                let same = |(g, w): (u32, u32)| {
                    g == w
                        || nan(g) && nan(w)
                        || zero_free && (g | w) & 0x7FFF == 0
                        || ulp > 0 && (g & 0x8000 == w & 0x8000) && g.abs_diff(w) <= ulp
                };
                if !halves(got[0]).into_iter().zip(halves(want[i])).all(same) {
                    wrong.push(format!("{backend}: {what} of {:08x?}: {:#010x}, want {:#010x}", &cases[i][..3], got[0], want[i]));
                }
            });
        }
        assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong[..wrong.len().min(20)].join("\n"));
    }

    /// The reference interpreter ([`shader_diff::interp`]) runs [`two_searches`] as worked out by
    /// hand.
    #[test]
    fn lanes_leaving_a_search_at_their_own_records_find_them_again_in_the_interpreter() {
        let native = two_searches();
        for case in TWO_SEARCHES_CASES {
            assert_eq!(interp_dwords(&native, case, 33), two_searches_want(case), "case {case:?}");
        }
    }

    /// The reference interpreter ([`shader_diff::interp`]) runs [`negated_else`] as worked out
    /// by hand: lanes whose two low bits are not 3 store 2, the others 3.
    #[test]
    fn a_negated_mask_stores_each_side_in_the_interpreter() {
        let want: Vec<u32> = std::iter::once(0).chain((0..64).map(|l| if l & 3 == 3 { 3 } else { 2 })).collect();
        assert_eq!(interp_dwords(&negated_else(), [0; 4], 65), want);
    }

    /// A console program of a group of `threads` (in waves of 64 with `wave64`) in which each
    /// thread stores its lane (`v_mbcnt`) at its flat index in the group, made of its thread id
    /// in `v0`-`v2`: the console's lane of flat index i is i modulo the wave size.
    fn lane_order(threads: [u32; 3], wave64: bool) -> NativeProgram {
        let [x, y, _] = threads.map(|n| 128 + n as u16);
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        // v_mbcnt_lo_u32_b32 v3, -1, 0 (and v_mbcnt_hi_u32_b32 v3, -1, v3)
        words.extend([0xD765_0003, 193 | 128 << 9]);
        if wave64 {
            words.extend([0xD766_0003, 193 | 259 << 9]);
        }
        // v_mad_u32_u24 v4, v2, y, v1; v_mad_u32_u24 v4, v4, x, v0
        words.extend(vop3(0x143, 4, vgpr(2), y, vgpr(1)));
        words.extend(vop3(0x143, 4, vgpr(4), x, vgpr(0)));
        // v_lshlrev_b32 v4, 2, v4; buffer_store_dword v3, v4, s[8:11], 0 offen
        words.push(vop2(0x1A, 4, 130, 4));
        let [store, operands] = mubuf(0x1C, 3, 4, 8, false, 0);
        words.extend([store | 1 << 12, operands]);
        words.push(S_ENDPGM);
        let mut native = console_cs(&[], false, threads, wave64, None, 0);
        native.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        // thread ids x, y and z in v0-v2
        native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 2 << 11, threads });
        native
    }

    /// Each thread of a group takes the console's lane of its place in the group, the
    /// translation's as the reference's: of 8x8, 16x16 and 4x4x4 groups and of 12x12 (two
    /// waves of 64 and a part of one), in waves of 64, and of 8x4 in waves of 32.
    #[test]
    fn a_threads_lane_is_the_consoles_lane_of_its_place_in_the_group() {
        for (threads, wave64) in [([8, 8, 1], true), ([16, 16, 1], true), ([4, 4, 4], true), ([12, 12, 1], true), ([8, 4, 1], false)] {
            let native = lane_order(threads, wave64);
            let n = threads.iter().product::<u32>() as usize;
            let wave = if wave64 { 64 } else { 32 };
            let want: Vec<u32> = (0..n as u32).map(|i| i % wave).collect();
            assert_eq!(interp_dwords(&native, [0; 4], n), want, "{threads:?} in the interpreter");
            #[cfg(windows)]
            d3d12_cases::run_dwords_cases(&lower_validated(&native), &[[0; 4]], n, |backend, _, got| {
                assert_eq!(got, &want[..], "{threads:?} on {backend}");
            });
        }
    }
}
