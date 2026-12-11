//! A replacement shader (`shaders/replace`) writes the console's fused multiply-adds as `mad()` and keeps every other
//! float value `precise`; this makes its FMads compile fused, as the translation's do.

#[path = "../../../crates/shaders/src/emit/container/hash.rs"]
pub(crate) mod hash;

/// `container` with dxc's metadata kind `dx.precise` renamed and signed again; unchanged where dxc wrote none.
pub(crate) fn unmark_precise(mut container: Vec<u8>) -> Result<Vec<u8>, String> {
    let u32_at = |c: &[u8], at: usize| u32::from_le_bytes(c[at..at + 4].try_into().unwrap()) as usize;
    let parts = (0..u32_at(&container, 28)).map(|i| u32_at(&container, 32 + 4 * i));
    let dxil = parts.filter(|&at| &container[at..at + 4] == b"DXIL").collect::<Vec<_>>();
    let [part] = dxil[..] else { return Err("not one DXIL part".into()) };
    let (at, size) = (part + 16 + u32_at(&container, part + 24), u32_at(&container, part + 28));
    let bits: Vec<u8> = container[at..at + size].iter().flat_map(|b| (0..8).map(move |k| b >> k & 1)).collect();
    // The name's bits as a record's operands: unabbreviated (each character VBR6: two 6-bit chunks, the low one
    // with the "more" bit), which dxc writes, or as an abbreviated array (Char6, Fixed 8 or 7), which it does not.
    let bits_of = |s: &[u8], enc: &dyn Fn(u8) -> Vec<(u8, u8)>| -> Vec<u8> {
        s.iter().flat_map(|&c| enc(c)).flat_map(|(v, w)| (0..w).map(move |k| v >> k & 1)).collect()
    };
    let vbr6 = |c: u8| vec![(c & 31 | 32, 6), (c >> 5, 6)];
    let find = |p: Vec<u8>| bits.windows(p.len()).enumerate().filter(|(_, w)| *w == p).map(|(i, _)| i).collect::<Vec<_>>();
    let abbreviated: [&dyn Fn(u8) -> Vec<(u8, u8)>; 3] =
        [&|c| vec![(if c == b'.' { 62 } else { c - b'a' }, 6)], &|c| vec![(c, 8)], &|c| vec![(c, 7)]];
    let other = |s: &[u8]| abbreviated.iter().any(|enc| !find(bits_of(s, enc)).is_empty());
    match find(bits_of(b"dx.precise", &vbr6))[..] {
        [] if other(b"dx.precise") => Err("dxc wrote the metadata kind dx.precise in an encoding this step does not rename".into()),
        [] => Ok(container),
        [i] => {
            // dxc marks every call a precise value depends on, and AMD's compiler splits a marked FMad into a multiply
            // and an add; the translation marks none. A name of the same length (no bit moves) unmarks them all: the
            // validator rejects the kind no call now uses, but D3D12 checks only the hash, signed again here.
            for (k, bit) in bits_of(b"dx.precisx", &vbr6).into_iter().enumerate() {
                let (byte, shift) = (at + (i + k) / 8, (i + k) % 8);
                container[byte] = container[byte] & !(1 << shift) | bit << shift;
            }
            let digest = hash::hash(&container[20..]);
            container[4..20].copy_from_slice(&digest);
            Ok(container)
        }
        _ => Err("the metadata kind dx.precise is written more than once".into()),
    }
}
