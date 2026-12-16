#[path = "../build_support/fused_mads.rs"]
mod fused_mads;

// Small DXC-style bitstream fixtures. Build expected blocks independently
// so that comparisons cover alignment and lengths at every nesting level.
#[derive(Default)]
struct Bits(Vec<bool>);

impl Bits {
    fn emit(&mut self, value: u32, width: usize) {
        self.0.extend((0..width).map(|i| value & (1 << i) != 0));
    }

    fn align(&mut self) {
        self.0.resize(self.0.len().next_multiple_of(32), false);
    }

    fn block(&mut self, parent: usize, id: u32, width: usize, fill: impl FnOnce(&mut Self)) {
        self.emit(1, parent);
        self.emit(id, 8);
        self.emit(width as u32, 4);
        self.align();
        let mut body = Self::default();
        fill(&mut body);
        body.emit(0, width);
        body.align();
        self.emit((body.0.len() / 32) as u32, 32);
        self.0.extend(body.0);
    }

    fn record(&mut self, code: u32, values: &[u32]) {
        self.emit(3, 3);
        for v in [code, values.len() as u32].into_iter().chain(values.iter().copied()) {
            assert!(v < 1024);
            if v >= 32 {
                self.emit(v | 32, 6);
                self.emit(v >> 5, 6);
            } else {
                self.emit(v, 6);
            }
        }
    }
}

fn container(kind: &[u8], functions: &[&[&[u32]]], record: u32) -> Vec<u8> {
    let mut bits = Bits::default();
    bits.emit(0xdec04342, 32);
    bits.block(2, 8, 3, |module| {
        module.block(3, 15, 3, |metadata| {
            let mut values = vec![17];
            values.extend(kind.iter().copied().map(u32::from));
            metadata.record(6, &values);
        });
        for function in functions {
            module.block(3, 12, 4, |body| {
                body.block(4, 16, 3, |attachments| {
                    for args in *function {
                        attachments.record(record, args);
                    }
                });
            });
        }
    });
    let code: Vec<u8> = bits
        .0
        .chunks_exact(8)
        .map(|b| b.iter().rev().fold(0, |v, &x| v * 2 + u8::from(x)))
        .collect();
    let words = |w: &[u32]| w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    let part = 24 + code.len() as u32;
    let mut c = [
        b"DXBC".to_vec(),
        vec![0; 16],
        words(&[1, 60 + part, 2, 40, 48 + part]),
        b"DXIL".to_vec(),
    ]
    .concat();
    c.extend(
        [
            words(&[part, 0x5_0060, part / 4]),
            b"DXIL".to_vec(),
            words(&[0x106, 16, code.len() as u32]),
            code,
        ]
        .concat(),
    );
    c.extend(b"TEST\x04\0\0\0tail");
    let digest = fused_mads::hash::hash(&c[20..]);
    c[4..20].copy_from_slice(&digest);
    c
}

#[test]
fn preserves_other_attachments_and_relocates_later_parts() {
    let input = container(
        b"dx.precise",
        &[&[&[18, 2, 17, 4], &[77, 17, 1, 18, 2], &[88, 17, 5]], &[&[1, 17, 6]]],
        11,
    );
    let expected = container(b"dx.precise", &[&[&[18, 2], &[77, 18, 2]], &[]], 11);
    let actual = fused_mads::unmark_precise(input).unwrap();
    assert_eq!(actual, expected);
    assert_eq!(fused_mads::unmark_precise(actual), Ok(expected));
}

#[test]
fn ignores_other_kinds() {
    let original = container(b"dx.nonuniform", &[&[&[77, 17, 2]]], 11);
    assert_eq!(fused_mads::unmark_precise(original.clone()), Ok(original));
}

#[test]
fn rejects_unknown_attachments_and_bad_block_lengths() {
    assert!(fused_mads::unmark_precise(container(b"dx.precise", &[&[&[1, 17, 2]]], 12)).is_err());
    let mut bad = container(b"dx.precise", &[&[&[1, 17, 2]]], 11);
    bad[80..84].fill(0xff);
    assert!(fused_mads::unmark_precise(bad).is_err());
}
