//! `SGD5`: the engine's shader file. Each record holds one shader container,
//! deflate-packed. The header tables are not decoded yet, so records are
//! found by their marker and cross-checked by their sizes:
//!
//! ```text
//! u8 name length (with NUL), name, NUL, u8 kind,
//! u32 n, u32 0x000DDCE7, u32 n, u32 unpacked size, raw deflate (n - 12 bytes)
//! ```

pub const MAGIC: &[u8; 4] = b"SGD5";
const MARKER: [u8; 4] = 0x000D_DCE7_u32.to_le_bytes();
/// Containers are at most a few MiB; refuse to allocate for absurd sizes.
const MAX_UNPACKED: usize = 64 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Record<'a> {
    /// Offset of the marker in the file.
    pub offset: usize,
    /// Like `PS_<name>_<hash>_Wrapped`; `None` if the bytes before the
    /// record do not read as one.
    pub name: Option<&'a str>,
    /// Record type, meaning unknown (0x32 most shaders, 0x41 mesh shaders
    /// and some material families, 0x3c compute, 0x40, 0x42).
    pub kind: u8,
    packed: &'a [u8],
    unpacked_size: usize,
}

impl Record<'_> {
    /// The container, or `None` if the stream is corrupt.
    pub fn unpack(&self) -> Option<Vec<u8>> {
        let mut state = zlib_rs::Inflate::new(false, 15);
        let mut out = Vec::new();
        let (mut in_pos, mut out_pos) = (0usize, 0usize);
        loop {
            if out_pos == self.unpacked_size {
                let mut extra = [0u8; 1];
                let status = state
                    .decompress(
                        &self.packed[in_pos..],
                        &mut extra,
                        zlib_rs::InflateFlush::NoFlush,
                    )
                    .ok()?;
                return (status == zlib_rs::Status::StreamEnd
                    && state.total_out() as usize == self.unpacked_size)
                    .then_some(out);
            }
            if out_pos == out.len() {
                let next_len = if out.is_empty() {
                    self.unpacked_size
                        .min(self.packed.len().saturating_mul(4).max(4096))
                } else {
                    out.len().saturating_mul(2).min(self.unpacked_size)
                };
                out.resize(next_len, 0);
            }
            let status = state
                .decompress(
                    &self.packed[in_pos..],
                    &mut out[out_pos..],
                    zlib_rs::InflateFlush::NoFlush,
                )
                .ok()?;
            let next_in = state.total_in() as usize;
            let next_out = state.total_out() as usize;
            match status {
                zlib_rs::Status::StreamEnd => {
                    out.truncate(next_out);
                    return (next_out == self.unpacked_size).then_some(out);
                }
                zlib_rs::Status::Ok if next_in != in_pos || next_out != out_pos => {
                    in_pos = next_in;
                    out_pos = next_out;
                }
                zlib_rs::Status::Ok | zlib_rs::Status::BufError => return None,
            }
        }
    }
}

/// An SGD5 file, or a file holding one (an archive: records are found by
/// their marker, so no index is needed).
pub fn is_sgd5(file: &[u8]) -> bool {
    memchr::memmem::find(file, MAGIC).is_some()
}

/// Every record in an SGD5 file, in file order.
pub fn records(file: &[u8]) -> impl Iterator<Item = Record<'_>> {
    let mut previous_end = 0;
    memchr::memmem::find_iter(file, &MARKER).filter_map(move |at| {
        let record = record(file, at, previous_end)?;
        previous_end = at + 12 + record.packed.len();
        Some(record)
    })
}

fn record(file: &[u8], at: usize, previous_end: usize) -> Option<Record<'_>> {
    let u32_at = |o: usize| {
        file.get(o..o + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")) as usize)
    };
    let n = u32_at(at.checked_sub(4)?)?;
    let unpacked_size = u32_at(at + 8)?;
    if u32_at(at + 4)? != n || n < 12 || unpacked_size > MAX_UNPACKED {
        return None;
    }
    let nul = at.checked_sub(6)?;
    Some(Record {
        offset: at,
        name: (file[nul] == 0)
            .then(|| name_before(file, nul, previous_end))
            .flatten(),
        kind: file[at - 5],
        packed: file.get(at + 12..at + n)?,
        unpacked_size,
    })
}

/// The printable name that ends at `nul` and follows its length byte.
fn name_before(file: &[u8], nul: usize, previous_end: usize) -> Option<&str> {
    // A printable final byte of the preceding compressed stream can also
    // match the length, incorrectly including the real length in the name.
    let run = file
        .get(previous_end..nul)?
        .iter()
        .rposition(|b| !b.is_ascii_graphic())
        .map_or(previous_end, |p| previous_end + p);
    // From 32 characters on, the length byte is printable too.
    // The '5' in SGD5 can look like a length of 53 when a 51-character
    // name immediately follows the magic and its own length byte.
    let header = if file.starts_with(MAGIC) {
        MAGIC.len()
    } else {
        0
    };
    (run.max(header)..nul)
        .find(|&l| usize::from(file[l]) == nul - l)
        .and_then(|l| std::str::from_utf8(&file[l + 1..nul]).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_name_does_not_include_its_printable_length() {
        let name = "MSNC_VS_TransformSkin_PositionOnly_74d32bcb_Wrapped";
        let mut bytes = MAGIC.to_vec();
        bytes.push((name.len() + 1) as u8);
        bytes.extend_from_slice(name.as_bytes());
        let nul = bytes.len();
        bytes.push(0);
        assert_eq!(name_before(&bytes, nul, 0), Some(name));
    }

    #[test]
    fn previous_payload_cannot_supply_a_name_length() {
        let name = "PS_MirrorReflectionDeferredDecalTextured_e3251b40_Wrapped";
        let mut bytes = MAGIC.to_vec();
        for label in ["first", name] {
            bytes.push((label.len() + 1) as u8);
            bytes.extend_from_slice(label.as_bytes());
            bytes.extend_from_slice(&[0, 0x32]);
            bytes.extend_from_slice(&13u32.to_le_bytes());
            bytes.extend_from_slice(&MARKER);
            bytes.extend_from_slice(&13u32.to_le_bytes());
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.push((name.len() + 2) as u8);
        }
        assert_eq!(records(&bytes).nth(1).unwrap().name, Some(name));
    }
}
