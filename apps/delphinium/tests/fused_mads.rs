#[path = "../build_support/fused_mads.rs"]
mod fused_mads;

/// A signed container of one DXIL part whose bitcode holds `name` as an unabbreviated record's operands (each
/// character VBR6), from bit 3.
fn container(name: &[u8]) -> Vec<u8> {
    let mut bits = vec![1u8, 0, 1];
    for v in name.iter().flat_map(|&c| [c & 31 | 32, c >> 5]) {
        bits.extend((0..6).map(|k| v >> k & 1));
    }
    let mut code = vec![0u8; bits.len().div_ceil(32) * 4];
    bits.iter().enumerate().for_each(|(i, b)| code[i / 8] |= b << (i % 8));
    let words = |w: &[u32]| w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    let part = 24 + code.len() as u32;
    let mut c = [b"DXBC".to_vec(), vec![0; 16], words(&[1, 44 + part, 1, 36]), b"DXIL".to_vec()].concat();
    c.extend([words(&[part, 0x5_0060, part / 4]), b"DXIL".to_vec(), words(&[0x106, 16, code.len() as u32]), code].concat());
    let digest = fused_mads::hash::hash(&c[20..]);
    c[4..20].copy_from_slice(&digest);
    c
}

#[test]
fn renames_the_precise_kind_and_signs_again() {
    assert_eq!(fused_mads::unmark_precise(container(b"dx.precise")), Ok(container(b"dx.precisx")));
    assert_eq!(fused_mads::unmark_precise(container(b"dx.nonuniform")), Ok(container(b"dx.nonuniform")));
}
