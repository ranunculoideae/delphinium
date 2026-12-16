//! Vertex and pixel programs the title draws together: whether each input dword, or 16-bit
//! half, a pixel program's translation reads gets from the translation of the vertex program
//! it is drawn with what the console's pixel program gets there from the console's vertex
//! program ([`mismatches`]).
//!
//! On the console, the pixel program's attribute is the vertex program's parameter whose
//! output has the semantic (name and index) of the input register the attribute is read
//! from, copied dword for dword. On the host, D3D12 links an input to the output of its
//! semantic, which must be at the same register and columns, or more columns
//! (`a_semantic_elsewhere_does_not_link`). The
//! runs of `shader-diff` check each translation against the console on its own, through the
//! translator's map from parameters to registers (a vertex program's stream,
//! [`diff::vertex_draw`]; a pixel program's item, [`diff::pixel_draw`]). This check composes
//! the two maps, which the translator works out from each program's own signature (the packed
//! 16-bit layout, `shaders::emit::packed_half`). It is static: no world, no GPU.
//!
//! Not compared: inputs other than generic ones (clip and cull distances, system values),
//! and inputs whose parameter channel the console's vertex program does not export.

use shaders::emit::{HostShader, SigElement};
use shaders::native::{NativeProgram, StageIo};

use crate::diff::{self, Part};

/// The vertex and pixel programs' keys of each graphics pipeline of just those two stages
/// that `list` names, once each: `list` is a pipeline cache's `created-pipelines.bin`
/// (`d3d12x`'s `pipeline::created`: a tag, then records behind their lengths, each its
/// shaders' count, then each shader's stage, 0 vertex and 1 pixel, and key).
pub fn pairs(list: &[u8]) -> Result<Vec<(String, String)>, String> {
    let mut rest = list.strip_prefix(b"VICPSOS1").ok_or("not a list of created pipelines")?;
    let mut out = std::collections::BTreeSet::new();
    while let Some((len, more)) = rest.split_first_chunk::<4>() {
        let Some((record, more)) = more.split_at_checked(u32::from_le_bytes(*len) as usize) else { break };
        rest = more;
        let Some((&count, shaders)) = record.split_first() else { continue };
        let key = |s: &[u8]| format!("{:016x}", u64::from_le_bytes(s[1..9].try_into().expect("8 bytes")));
        let stages: Vec<_> = shaders.chunks_exact(9).take(usize::from(count)).map(|s| (s[0], key(s))).collect();
        if let [(0, v), (1, p)] | [(1, p), (0, v)] = &stages[..] {
            out.insert((v.clone(), p.clone()));
        }
    }
    Ok(out.into_iter().collect())
}

/// One program of a pair: its console container, the program, its translation.
pub type Program<'a> = (&'a [u8], &'a NativeProgram, &'a HostShader);

/// How many input dwords and halves `pixel`'s translation reads were compared with what the
/// console's attribute holds there, drawn with `vertex` ([module docs](self)), and each that
/// differs, as text.
pub fn mismatches(vertex: Program, pixel: Program) -> Result<(usize, Vec<String>), String> {
    let (StageIo::Vs { outputs: params, .. }, StageIo::Ps { inputs, .. }) = (&vertex.1.io, &pixel.1.io) else {
        return Err("not a vertex and a pixel program".to_owned());
    };
    let vd = diff::vertex_draw(vertex.0, vertex.1, vertex.2)?;
    let (stream, streamed) = (&vd.stream, &vd.vertex.as_ref().expect("a vertex draw").streamed);
    let pd = diff::pixel_draw(pixel.0, pixel.1, pixel.2)?;
    let halves = &pd.pixel.as_ref().expect("a pixel draw").halves;
    let sig = |bytes, part| diff::signature(bytes, part);
    let (console_out, console_in) = (sig(vertex.0, shaders::FourCC::OSG1)?, sig(pixel.0, shaders::FourCC::ISG1)?);
    let (host_out, host_in) = (sig(&vertex.2.dxil, shaders::FourCC::OSG1)?, sig(&pixel.2.dxil, shaders::FourCC::ISG1)?);
    let same = |a: &SigElement, b: &SigElement| a.name.eq_ignore_ascii_case(&b.name) && a.index == b.index;
    let (mut compared, mut differ) = (0, Vec::new());
    for i in inputs {
        // The console's parameter: the one of the output of the semantic of the input's register.
        let param = console_in
            .iter()
            .filter(|e| e.row == Some(u32::from(i.row)))
            .min_by_key(|e| e.col)
            .and_then(|e| console_out.iter().find(|o| same(o, e)))
            .and_then(|o| params.iter().find(|q| q.param & 0x80 == 0 && o.row == Some(u32::from(q.row))))
            .map(|q| 32 + q.param);
        // Each dword of the item the translation reads, and the channel and part of the attribute there.
        let read: Vec<(u32, u8, Part)> = match halves.iter().find(|h| h.0 == i.attr) {
            Some((_, of)) => of
                .iter()
                .zip(0u8..)
                .filter_map(|(k, h)| k.map(|k| (k, h / 2, if h % 2 == 1 { Part::High } else { Part::Low })))
                .collect(),
            None => (0..4u8).filter(|c| i.mask >> c & 1 != 0).map(|c| (4 * u32::from(i.row) + u32::from(c), c, Part::Whole)).collect(),
        };
        for (k, ch, part) in read {
            let (row, col) = (k / 4, (k % 4) as u8);
            let Some(e) = host_in.iter().find(|e| e.kind == 0 && e.row == Some(row) && (e.col..e.col + e.cols).contains(&col)) else {
                continue;
            };
            let want = param.map(|p| (p, ch, part));
            if want.is_some_and(|w| !stream.contains(&Some(w))) {
                continue;
            }
            compared += 1;
            let got = match host_out.iter().position(|o| same(o, e)) {
                None => Err(format!("no output {}{}", e.name, e.index)),
                Some(o) if (host_out[o].row, host_out[o].col) != (e.row, e.col) || host_out[o].cols < e.cols => {
                    let at = |e: &SigElement| format!("register {:?} columns {}..{}", e.row, e.col, e.col + e.cols);
                    Err(format!("{}{} at {} of the vertex translation and {} of the pixel's", e.name, e.index, at(&host_out[o]), at(e)))
                }
                // Each element streamed whole, in order.
                Some(o) => Ok(streamed.iter().position(|&s| s == o).and_then(|j| {
                    stream[streamed[..j].iter().map(|&k| usize::from(host_out[k].cols)).sum::<usize>() + usize::from(col - host_out[o].col)]
                })),
            };
            if got != Ok(want) {
                differ.push(format!("attribute {} channel {ch} {part:?}: the console's {want:?}, the host's {got:?}", i.attr));
            }
        }
    }
    Ok((compared, differ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diff::tests::{Vertex, exp, translated_in, vertex_program};
    use shaders::emit::buffer_tests::gpu::S_ENDPGM;

    #[test]
    fn the_pairs_of_a_pipeline_list_are_its_vertex_and_pixel_ones_once_each() {
        let record = |shaders: &[(u8, u64)]| {
            let mut r = vec![shaders.len() as u8];
            for &(stage, key) in shaders {
                r.push(stage);
                r.extend(key.to_le_bytes());
            }
            r.push(0);
            [&(r.len() as u32).to_le_bytes()[..], &r].concat()
        };
        let mut list = b"VICPSOS1".to_vec();
        for shaders in [&[(0, 0xA), (1, 0xB)][..], &[(1, 0xD), (0, 0xC)], &[(0, 0xA), (1, 0xB)], &[(5, 0xE)], &[(1, 0xF), (7, 0x10)], &[(0, 1), (4, 2), (1, 3)]] {
            list.extend(record(shaders));
        }
        list.extend([200, 0, 0, 0, 2]);
        let key = |k: u64| format!("{k:016x}");
        assert_eq!(pairs(&list), Ok(vec![(key(0xA), key(0xB)), (key(0xC), key(0xD))]));
        assert!(pairs(b"VICPSHD1").is_err());
    }

    /// A pixel program reading [`vertex_program`]'s outputs as its own inputs (the console
    /// container, the program, its translation): attribute 0 from register 1 (P, S),
    /// attribute 1 from register `h` (H, 16-bit, a value a dword), attribute 2 from
    /// register 3 (Q, and with `pack2` R, `r` columns, from register 4, 16-bit).
    fn reader(h: u8, pack2: bool, r: u8) -> (Vec<u8>, NativeProgram, HostShader) {
        use crate::interp::tests::{op, v};
        use shaders::emit::container;
        use shaders::gfx10::Encoding;
        use shaders::native::{HwStage, PsInput, Usage};
        let interp = 0xC800_0000 | 2 << 18 | op(Encoding::Vintrp, "v_interp_mov_f32") << 16 | 2;
        let vop3 = |name: &str, dst: u32, s: [u32; 3]| [0xD400_0000 | op(Encoding::Vop3, name) << 16 | dst, s[0] | s[1] << 9 | s[2] << 18];
        let mut words = vec![0xBEFC_0300, interp];
        // v3 = attribute 1's channel 0, v4 attribute 2's channel 1 (low halves): each its p1ll then its p2.
        for (dst, attr) in [(3, 1), (4, 2 | 1 << 6)] {
            words.extend(vop3("v_interp_p1ll_f16", dst, [attr, v(0), 0]));
            words.extend(vop3("v_interp_p2_f16", dst, [attr, v(1), v(dst)]));
        }
        let [e0, e1] = exp(0, 0xF, true, [2, 3, 4, 4]);
        words.extend([e0 | 1 << 12, e1, S_ENDPGM]);
        let element = |name: &str, kind, row: u8, col, cols| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp: 0,
            row: Some(row.into()),
            col,
            cols,
            usage: 0,
            half: false,
        };
        let inputs = [
            element("SV_Position", 3, 0, 0, 4),
            element("P", 0, 1, 0, 2),
            element("S", 0, 1, 2, 2),
            element("H", 0, h, 0, 1),
            element("Q", 0, 3, 0, 2),
            element("R", 0, 4, 0, r),
        ];
        let mut isg1 = container::signature(&inputs, true);
        // H, Q and R are 16-bit floats on the console (component type 6).
        for k in 3..6 {
            isg1[8 + 32 * k + 16] = 6;
        }
        let bytes = container::build(&[(b"ISG1", &isg1), (b"OSG1", &container::signature(&[element("SV_Target", 16, 0, 0, 4)], false))]);
        let input = |attr, row, fp16, pack2| PsInput { usage: Usage::Generic, row, mask: 0xF, attr, flat: false, fp16, pack2, row2: row };
        let io = StageIo::Ps {
            inputs: vec![input(0, 1, false, false), input(1, h, true, false), input(2, 3, true, pack2)],
            input_addr: 0x302,
            db_shader_control: 0,
            patches: Vec::new(),
        };
        let code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram { stage: HwStage::Ps, wave64: false, vgprs: 32, layout: Vec::new(), used: Vec::new(), io, code };
        let shader = translated_in(&shaders::Container::parse(&bytes).expect("container"), &native);
        (bytes, native, shader)
    }

    /// Each input dword and half of [`reader`] gets on the host the parameter dword and half
    /// the console gives it from [`vertex_program`]; with its packed attribute read a value a
    /// dword (the layout the two programs' metadata disagree on), a semantic at another
    /// register or of more columns than the output's, the half or input that differs is named. A parameter the console's vertex
    /// program does not export is not compared.
    #[test]
    fn a_pixel_programs_inputs_get_from_its_vertex_program_what_the_consoles_do() {
        let vs = vertex_program(Vertex::Right);
        let vertex = (&vs.0[..], &vs.1, &vs.2);
        let check = |ps: &(Vec<u8>, NativeProgram, HostShader)| mismatches(vertex, (&ps.0, &ps.1, &ps.2)).unwrap();
        // P.xy S.zw; H.x; Q.xy and R.x in two halves and a half.
        assert_eq!(check(&reader(2, true, 1)), (8, Vec::new()));
        let (n, differ) = check(&reader(2, false, 1));
        assert_eq!((n, &differ[..]), (7, &["attribute 2 channel 1 Low: the console's Some((34, 1, Low)), the host's Ok(Some((34, 0, High)))".to_owned()][..]));
        let (n, differ) = check(&reader(5, true, 1));
        assert_eq!((n, differ.len()), (8, 1));
        assert!(differ[0].starts_with("attribute 1 channel 0 Low: the console's Some((33, 0, Low)), the host's Err(\"H0 at register Some(2)"), "{differ:?}");
        let (n, differ) = check(&reader(2, true, 2));
        assert_eq!((n, differ.len()), (8, 1));
        assert!(differ[0].contains("R0 at register Some(4) columns 0..1 of the vertex translation and register Some(4) columns 0..2"), "{differ:?}");
        // Parameter 1 (H) not exported (`exp param1` with no channel on).
        let mut quiet = vs.1.clone();
        for w in quiet.code.chunks_exact_mut(4) {
            let x = u32::from_le_bytes(w.try_into().unwrap());
            if x >> 26 == 0x3E && x >> 4 & 0x3F == 33 {
                w.copy_from_slice(&(x & !0xF).to_le_bytes());
            }
        }
        let ps = reader(2, true, 1);
        assert_eq!(mismatches((&vs.0, &quiet, &vs.2), (&ps.0, &ps.1, &ps.2)), Ok((7, Vec::new())));
    }

    /// D3D12 links a pixel shader's input to the vertex shader's output of its semantic only
    /// at the same register and columns or more, as [`mismatches`] takes it: a pipeline of
    /// `pixel_program` whose vertex shader has its inputs' semantics at each other's registers,
    /// one under another name, or one of fewer columns, is not made, on WARP or the card.
    #[cfg(windows)]
    #[test]
    fn a_semantic_elsewhere_does_not_link() {
        use crate::diff::tests::{Pixel, pixel_program};
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let hosts: Vec<_> = [true, false].into_iter().filter_map(|warp| shaders::emit::host::adapter(warp).ok()).collect();
        assert!(!hosts.is_empty(), "no SM 6.6 device");
        let (_, shader) = pixel_program(Pixel::Right);
        let fed = diff::fed(diff::signature(&shader.dxil, shaders::FourCC::ISG1).unwrap());
        let moved = |f: &dyn Fn(&mut SigElement)| -> Vec<SigElement> {
            let mut outputs = fed.clone();
            outputs.iter_mut().for_each(f);
            outputs
        };
        // A in register 0, B in register 1.
        let swapped = moved(&|e| e.row = e.row.map(|r| if e.kind == 0 { 1 - r } else { r }));
        let renamed = moved(&|e| if e.name == "A" { e.name = "Z".into() });
        let narrowed = moved(&|e| if e.name == "A" { e.cols = 1 });
        for h in &hosts {
            let make = |outputs: &Vec<SigElement>| {
                let vs = shaders::emit::host::pass_vs(outputs.clone());
                h.pipeline_with(&h.root_signature(&vs, &shader)?, &vs.dxil, None, Some(&shader.dxil))
            };
            assert!(make(&fed).is_ok());
            assert!(make(&swapped).is_err());
            assert!(make(&renamed).is_err());
            assert!(make(&narrowed).is_err());
        }
    }
}
