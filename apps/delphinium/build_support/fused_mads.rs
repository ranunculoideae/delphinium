//! Remove DXC's dx.precise attachments after optimization. This lets AMD
//! fuse mad() calls without giving DXC license to reassociate other math.

#[path = "../../../crates/shaders/src/emit/container/hash.rs"]
pub(crate) mod hash;

use std::collections::BTreeMap;

type Result<T> = std::result::Result<T, &'static str>;

fn word(bytes: &[u8], at: usize) -> Result<usize> {
    let bytes = bytes.get(at..).and_then(|b| b.get(..4)).ok_or("short DXIL container")?;
    Ok(u32::from_le_bytes(bytes.try_into().unwrap()) as usize)
}

fn put(bytes: &mut [u8], at: usize, value: usize) {
    bytes[at..at + 4].copy_from_slice(&(value as u32).to_le_bytes());
}

/// Preserve the other container parts and adjust offsets of parts after DXIL.
pub(crate) fn unmark_precise(mut bytes: Vec<u8>) -> std::result::Result<Vec<u8>, String> {
    if !bytes.starts_with(b"DXBC") || word(&bytes, 24)? != bytes.len() {
        return Err("invalid DXIL container".into());
    }
    let count = word(&bytes, 28)?;
    let mut part = None;
    for i in 0..count {
        let p = word(&bytes, 32 + 4 * i)?;
        if p < 32 + 4 * count || p + 8 + word(&bytes, p + 4)? > bytes.len() {
            return Err("invalid DXIL part offset".into());
        }
        if bytes.get(p..p + 4) == Some(b"DXIL") && part.replace(p).is_some() {
            return Err("multiple DXIL parts".into());
        }
    }
    let part = part.ok_or("missing DXIL part")?;
    let size = word(&bytes, part + 4)?;
    let start = part + 16 + word(&bytes, part + 24)?;
    let len = word(&bytes, part + 28)?;
    if &bytes[part + 16..part + 20] != b"DXIL"
        || start < part + 32
        || start + len > part + 8 + size
        || part + 8 + size > bytes.len()
        || word(&bytes, part + 12)? * 4 != size
    {
        return Err("invalid DXIL program size".into());
    }
    let code = &mut bytes[start..start + len];
    let Some(new_len) = strip(code)? else {
        return Ok(bytes);
    };
    let removed = len - new_len;
    if removed != 0 {
        bytes.drain(start + new_len..start + len);
        let total = bytes.len();
        put(&mut bytes, 24, total);
        put(&mut bytes, part + 4, size - removed);
        put(&mut bytes, part + 12, (size - removed) / 4);
        put(&mut bytes, part + 28, new_len);
        for i in 0..count {
            let p = word(&bytes, 32 + 4 * i)?;
            if p > part {
                if p < part + 8 + size {
                    return Err("overlapping DXIL parts".into());
                }
                put(&mut bytes, 32 + 4 * i, p - removed);
            }
        }
    }
    let digest = hash::hash(&bytes[20..]);
    bytes[4..20].copy_from_slice(&digest);
    Ok(bytes)
}

// LLVM bitstream block IDs. Skip unrelated blocks by their declared lengths.
// The module's BLOCKINFO supplies abbreviations inherited by its functions.
const INFO: u32 = 0;
const MODULE: u32 = 8;
const FUNCTION: u32 = 12;
const METADATA: u32 = 15;
const ATTACHMENTS: u32 = 16;
const KIND: u32 = 6;
const ATTACHMENT: u32 = 11;

struct Reader<'a> {
    bytes: &'a [u8],
    bit: usize,
}

#[derive(Clone, Copy)]
enum Op {
    Literal,
    Fixed(u32),
    Vbr(u32),
    Array,
    Blob,
}

impl Reader<'_> {
    fn read(&mut self, width: u32) -> Result<u32> {
        if width == 0 || width > 32 {
            return Err("bad bitcode width");
        }
        let mut value = 0;
        for k in 0..width {
            let byte = self.bytes.get(self.bit / 8).ok_or("truncated bitcode")?;
            value |= u32::from(byte >> (self.bit % 8) & 1) << k;
            self.bit += 1;
        }
        Ok(value)
    }

    fn vbr(&mut self, width: u32) -> Result<u32> {
        if !(2..=32).contains(&width) {
            return Err("bad VBR width");
        }
        let more = 1 << (width - 1);
        let mut value = 0;
        for shift in (0..32).step_by((width - 1) as usize) {
            let n = self.read(width)?;
            let payload = n & (more - 1);
            if payload > u32::MAX >> shift {
                return Err("oversized bitcode integer");
            }
            value |= payload << shift;
            if n & more == 0 {
                return Ok(value);
            }
        }
        Err("oversized bitcode integer")
    }

    // A skipped operand can be a 64-bit constant.
    fn skip_vbr(&mut self, width: u32) -> Result<()> {
        if width < 2 {
            return Err("bad VBR width");
        }
        while self.read(width)? >> (width - 1) != 0 {}
        Ok(())
    }

    fn abbrev(&mut self) -> Result<Vec<Op>> {
        let mut ops = Vec::new();
        for _ in 0..self.vbr(5)? {
            ops.push(if self.read(1)? != 0 {
                self.skip_vbr(8)?;
                Op::Literal
            } else {
                match self.read(3)? {
                    1 => Op::Fixed(self.vbr(5)?),
                    2 => Op::Vbr(self.vbr(5)?),
                    3 => Op::Array,
                    4 => Op::Fixed(6), // Char6
                    5 => Op::Blob,
                    _ => return Err("unknown bitcode encoding"),
                }
            });
        }
        Ok(ops)
    }

    fn skip_record(&mut self, ops: &[Op]) -> Result<()> {
        let mut n = 1;
        for &op in ops {
            match op {
                Op::Literal => (),
                Op::Fixed(width) => self.bit += width as usize * n,
                Op::Vbr(width) => {
                    for _ in 0..n {
                        self.skip_vbr(width)?;
                    }
                }
                Op::Array => {
                    n = self.vbr(6)? as usize;
                    continue;
                }
                Op::Blob => {
                    let len = self.vbr(6)? as usize;
                    self.bit = self.bit.next_multiple_of(32) + len.next_multiple_of(4) * 8;
                }
            }
            n = 1;
        }
        Ok(())
    }
}

#[derive(Default)]
struct Scan {
    inherited: BTreeMap<u32, Vec<Vec<Op>>>,
    precise: Option<u32>,
    removed: usize,
    edits: Vec<(usize, usize, Vec<u8>)>,
}

// Only attachment blocks are rewritten. Record indices, metadata node IDs,
// instruction bytes and all other kinds of attachments stay unchanged.
impl Scan {
    fn block(&mut self, r: &mut Reader<'_>, id: u32, width: u32, end: usize) -> Result<()> {
        let mut local = Vec::new();
        let mut target = None;
        let mut output = Writer::default();
        let mut changed = false;
        let start = r.bit / 8;
        let before = self.removed;
        while r.bit < end * 8 {
            match r.read(width)? {
                0 => {
                    r.bit = r.bit.next_multiple_of(32);
                    if r.bit != end * 8 {
                        return Err("wrong bitcode block length");
                    }
                    if changed {
                        output.emit(0, width);
                        output.bytes.resize(output.bytes.len().next_multiple_of(4), 0);
                        self.removed += (end - start)
                            .checked_sub(output.bytes.len())
                            .ok_or("attachment block grew")?;
                        self.edits.push((start, end, output.bytes));
                    }
                    if self.removed != before {
                        let words = (end - start - (self.removed - before)) / 4;
                        self.edits
                            .push((start - 4, start, (words as u32).to_le_bytes().to_vec()));
                    }
                    return Ok(());
                }
                1 => {
                    if id == ATTACHMENTS {
                        return Err("nested DXIL attachment block");
                    }
                    let child = r.vbr(8)?;
                    let bits = r.vbr(4)?;
                    r.bit = r.bit.next_multiple_of(32);
                    let len = r.read(32)? as usize;
                    let stop = r.bit / 8 + 4 * len;
                    if stop > end {
                        return Err("bitcode block exceeds parent");
                    }
                    match (id, child) {
                        (MODULE, INFO | METADATA | FUNCTION) | (FUNCTION, ATTACHMENTS) => {
                            self.block(r, child, bits, stop)?
                        }
                        _ => r.bit = stop * 8,
                    }
                }
                2 => {
                    let ops = r.abbrev()?;
                    if id == INFO {
                        self.inherited
                            .entry(target.ok_or("missing block ID")?)
                            .or_default()
                            .push(ops);
                    } else if id == ATTACHMENTS {
                        return Err("abbreviated DXIL attachments");
                    } else {
                        local.push(ops);
                    }
                }
                3 => {
                    let code = r.vbr(6)?;
                    let n = r.vbr(6)?;
                    match (id, code) {
                        (INFO, 1) if n == 1 => target = Some(r.vbr(6)?),
                        (METADATA, KIND) if n > 0 => {
                            let kind = r.vbr(6)?;
                            let mut name = Vec::new();
                            for _ in 1..n {
                                name.push(u8::try_from(r.vbr(6)?).map_err(|_| "invalid metadata kind")?);
                            }
                            if name == b"dx.precise" {
                                self.precise = Some(kind);
                            }
                        }
                        (ATTACHMENTS, ATTACHMENT) => {
                            // An odd length starts with an instruction ordinal.
                            // Even lengths attach to the function itself.
                            let mut args = Vec::new();
                            if n % 2 != 0 {
                                args.push(r.vbr(6)?);
                            }
                            for _ in 0..n / 2 {
                                let kind = r.vbr(6)?;
                                let node = r.vbr(6)?;
                                if Some(kind) == self.precise {
                                    changed = true;
                                } else {
                                    args.extend([kind, node]);
                                }
                            }
                            if args.len() >= 2 {
                                output.record(width, &args);
                            }
                        }
                        (ATTACHMENTS, _) => return Err("unknown DXIL attachment"),
                        _ => {
                            for _ in 0..n {
                                r.skip_vbr(6)?;
                            }
                        }
                    }
                }
                abbrev => {
                    if id == ATTACHMENTS {
                        return Err("abbreviated DXIL attachment");
                    }
                    let common = self.inherited.get(&id).map_or(&[][..], Vec::as_slice);
                    let i = abbrev as usize - 4;
                    let ops = if i < common.len() {
                        common.get(i)
                    } else {
                        local.get(i - common.len())
                    };
                    r.skip_record(ops.ok_or("unknown bitcode abbreviation")?)?;
                }
            }
        }
        Err("missing bitcode block end")
    }
}

#[derive(Default)]
struct Writer {
    bytes: Vec<u8>,
    bit: usize,
}

impl Writer {
    fn emit(&mut self, x: u32, width: u32) {
        for i in 0..width {
            if self.bit % 8 == 0 {
                self.bytes.push(0);
            }
            self.bytes[self.bit / 8] |= (((x >> i) & 1) as u8) << (self.bit % 8);
            self.bit += 1;
        }
    }
    fn record(&mut self, width: u32, args: &[u32]) {
        self.emit(3, width);
        for mut value in [ATTACHMENT, args.len() as u32].into_iter().chain(args.iter().copied()) {
            while value >= 32 {
                self.emit(32 | (value & 31), 6);
                value >>= 5;
            }
            self.emit(value, 6);
        }
    }
}

fn strip(code: &mut [u8]) -> Result<Option<usize>> {
    let mut r = Reader { bytes: code, bit: 0 };
    if r.read(32)? != 0xdec04342 || r.read(2)? != 1 || r.vbr(8)? != MODULE {
        return Err("expected DXIL bitcode module");
    }
    let width = r.vbr(4)?;
    r.bit = r.bit.next_multiple_of(32);
    let len = r.read(32)? as usize;
    let end = r.bit / 8 + len * 4;
    if end != code.len() {
        return Err("bad DXIL module size");
    }
    let mut scan = Scan::default();
    scan.block(&mut r, MODULE, width, end)?;
    if scan.edits.is_empty() {
        return Ok(None);
    }
    scan.edits.sort_by_key(|e| e.0);
    let (mut src, mut dst) = (0, 0);
    for (a, b, data) in scan.edits {
        code.copy_within(src..a, dst);
        dst += a - src;
        code[dst..dst + data.len()].copy_from_slice(&data);
        dst += data.len();
        src = b;
    }
    code.copy_within(src.., dst);
    Ok(Some(dst + code.len() - src))
}
