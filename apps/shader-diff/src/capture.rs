//! A mesh translation with its outputs captured: the host draws nothing a
//! program of shader-diff can read back, so its DXIL is rewritten to store
//! what it outputs to a buffer instead ([`capture`]), as
//! [`crate::diff::MeshDraw`] lays it out.
//!
//! The rewrite reads the bitcode as the translator writes it
//! (`shaders::emit::bitcode`: LLVM 3.7, unabbreviated records, one function)
//! and refuses any other. It changes only where the outputs go:
//!
//! * `storeVertexOutput`, `storePrimitiveOutput` and `emitIndices` each gain
//!   one `rawBufferStore` of the same values into a structured UAV, element
//!   the call's vertex or primitive index, at the slot's offset of the
//!   output's element and column (the indices at theirs);
//! * `emitIndices` sends only degenerate triangles to the rasterizer.
//!   The buffer receives the original indices.
//! * The counts given to `setMeshOutputCounts` are also stored in the
//!   dword after the indices, the vertices' in slot 0,
//!   the primitives' in slot 1;
//! * the entry block begins with the UAV's handle: view heap slot `heap_slot`
//!   plus the group id ([`capture`]), a structured UAV of the slot's stride;
//! * the shader flags and `SFI0` take descriptor heap indexing.
//!
//! Every other instruction is the translation's, the values stored included
//! (the conversions of 16-bit outputs, the guards, the defaults of a position
//! channel never exported, the index masking and culling of `emitIndices`).
//!
//! What it does not see, so the verdicts do not judge: what the host's
//! pipeline does after the mesh stage (clipping, culling by the rasterizer, by
//! the clip and cull distances, by `SV_CullPrimitive`, which the translation
//! leaves out of its primitive signature anyway, viewport transform); whether
//! the host draws the outputs written past its declared counts (it draws none
//! here); the order of a vertex's output writes against another lane's reads
//! of it (mesh outputs cannot be read back); and the counts the translation
//! declares (the declared maxima: the reference's counts only decide which
//! slots are compared).

use shaders::{Container, FourCC};

/// The `dx.types.ResourceProperties` of the capture: a structured buffer
/// (kind 12) UAV (bit 12); the stride follows.
const STRUCTURED_UAV: u32 = 12 | 0x1000;

/// The shader flag and `SFI0` feature bit of descriptor heap indexing.
const HEAP_FLAG: u64 = 1 << 30;
const HEAP_FEATURE: u64 = 0x200_0000;

/// The DXIL opcodes it rewrites and makes.
const SET_COUNTS: u64 = 168;
const EMIT_INDICES: u64 = 169;
const STORE_VERTEX: u64 = 171;
const STORE_PRIMITIVE: u64 = 172;
const RAW_STORE: u64 = 140;
const GROUP_ID: u64 = 94;
const FROM_HEAP: u64 = 218;
const ANNOTATE: u64 = 216;

/// The bitstream's blocks and records.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Item {
    Record(u64, Vec<u64>),
    Block(Block),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Block {
    id: u64,
    width: u32,
    items: Vec<Item>,
}

const MODULE: u64 = 8;
const CONSTANTS: u64 = 11;
const FUNCTION: u64 = 12;
const SYMBOLS: u64 = 14;
const METADATA: u64 = 15;
const METADATA_ATTACHMENT: u64 = 16;
const TYPES: u64 = 17;

struct Bits<'a> {
    words: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn read(&mut self, n: u32) -> Result<u64, String> {
        let mut v = 0;
        for k in 0..n as usize {
            let byte = self.words.get((self.at + k) / 8).ok_or("bitcode ends early")?;
            v |= u64::from(byte >> ((self.at + k) % 8) & 1) << k;
        }
        self.at += n as usize;
        Ok(v)
    }

    fn vbr(&mut self, n: u32) -> Result<u64, String> {
        let (mut v, mut shift) = (0, 0);
        loop {
            let piece = self.read(n)?;
            v |= (piece & ((1 << (n - 1)) - 1)) << shift;
            if piece >> (n - 1) == 0 {
                return Ok(v);
            }
            shift += n - 1;
            if shift > 63 {
                return Err("a VBR past 64 bits".into());
            }
        }
    }

    fn items(&mut self, width: u32, top: bool) -> Result<Vec<Item>, String> {
        let mut items = Vec::new();
        loop {
            if top && self.at >= self.words.len() * 8 {
                return Ok(items);
            }
            match self.read(width)? {
                0 if !top => {
                    self.at = self.at.div_ceil(32) * 32;
                    return Ok(items);
                }
                1 => {
                    let id = self.vbr(8)?;
                    let width = self.vbr(4)? as u32;
                    self.at = self.at.div_ceil(32) * 32 + 32;
                    items.push(Item::Block(Block { id, width, items: self.items(width, false)? }));
                }
                3 => {
                    let code = self.vbr(6)?;
                    let n = self.vbr(6)?;
                    let ops = (0..n).map(|_| self.vbr(6)).collect::<Result<_, _>>()?;
                    items.push(Item::Record(code, ops));
                }
                a => return Err(format!("abbreviation {a}: bitcode the translator does not write")),
            }
        }
    }
}

#[derive(Default)]
struct Writer {
    bits: Vec<bool>,
}

impl Writer {
    fn emit(&mut self, v: u64, n: u32) {
        self.bits.extend((0..n).map(|k| v >> k & 1 != 0));
    }

    fn vbr(&mut self, mut v: u64, n: u32) {
        let hi = 1 << (n - 1);
        while v >= hi {
            self.emit(v & (hi - 1) | hi, n);
            v >>= n - 1;
        }
        self.emit(v, n);
    }

    fn align(&mut self) {
        while !self.bits.len().is_multiple_of(32) {
            self.bits.push(false);
        }
    }

    fn items(&mut self, items: &[Item], width: u32) {
        for item in items {
            match item {
                Item::Record(code, ops) => {
                    self.emit(3, width);
                    self.vbr(*code, 6);
                    self.vbr(ops.len() as u64, 6);
                    ops.iter().for_each(|&o| self.vbr(o, 6));
                }
                Item::Block(b) => {
                    self.emit(1, width);
                    self.vbr(b.id, 8);
                    self.vbr(u64::from(b.width), 4);
                    self.align();
                    let at = self.bits.len();
                    self.emit(0, 32);
                    self.items(&b.items, b.width);
                    self.emit(0, b.width);
                    self.align();
                    let words = ((self.bits.len() - at) / 32 - 1) as u64;
                    for k in 0..32 {
                        self.bits[at + k] = words >> k & 1 != 0;
                    }
                }
            }
        }
    }

    fn bytes(&self) -> Vec<u8> {
        self.bits.chunks(8).map(|b| b.iter().enumerate().fold(0u8, |x, (k, &bit)| x | u8::from(bit) << k)).collect()
    }
}

fn read(bitcode: &[u8]) -> Result<Vec<Item>, String> {
    if bitcode.get(..4) != Some(b"BC\xC0\xDE") {
        return Err("no bitcode magic".into());
    }
    Bits { words: &bitcode[4..], at: 0 }.items(2, true)
}

fn write(items: &[Item]) -> Vec<u8> {
    let mut w = Writer::default();
    w.items(items, 2);
    w.align();
    let mut out = b"BC\xC0\xDE".to_vec();
    out.extend(w.bytes());
    out
}

/// The text of a record's operands from `from` on (names, strings).
fn text(ops: &[u64], from: usize) -> String {
    ops.iter().skip(from).map(|&c| c as u8 as char).collect()
}

fn signed(v: i64) -> u64 {
    if v < 0 { ((v.unsigned_abs()) << 1) | 1 } else { (v as u64) << 1 }
}

fn unsigned(v: u64) -> i64 {
    if v & 1 != 0 { -((v >> 1) as i64) } else { (v >> 1) as i64 }
}

/// The module's tables as the rewrite needs them.
struct Module {
    /// Each type's record (code, operands) and struct name.
    types: Vec<(u64, Vec<u64>, Option<String>)>,
    new_types: Vec<(u64, Vec<u64>, Option<String>)>,
    globals: u64,
    /// Each function's type and name.
    funcs: Vec<(u64, String)>,
    new_funcs: Vec<(u64, String, u64)>,
    /// Each constant's type and record.
    consts: Vec<(u64, u64, Vec<u64>)>,
    new_consts: Vec<(u64, u64, Vec<u64>)>,
}

impl Module {
    fn ty(&mut self, code: u64, ops: Vec<u64>, name: Option<&str>) -> u64 {
        let key = |t: &(u64, Vec<u64>, Option<String>)| match name {
            Some(n) => t.2.as_deref() == Some(n),
            None => t.0 == code && t.1 == ops && t.2.is_none(),
        };
        if let Some(k) = self.types.iter().chain(&self.new_types).position(key) {
            return k as u64;
        }
        self.new_types.push((code, ops, name.map(str::to_owned)));
        (self.types.len() + self.new_types.len() - 1) as u64
    }

    fn int(&mut self, bits: u64) -> u64 {
        self.ty(7, vec![bits], None)
    }

    fn void(&mut self) -> u64 {
        self.ty(2, vec![], None)
    }

    /// The type of a function's return.
    fn returns(&self, fnty: u64) -> Option<u64> {
        let all: Vec<_> = self.types.iter().chain(&self.new_types).collect();
        let (code, ops, _) = all.get(fnty as usize)?;
        (*code == 21).then(|| ops.get(1).copied()).flatten()
    }

    fn is_void(&self, ty: u64) -> bool {
        self.types.iter().chain(&self.new_types).nth(ty as usize).is_some_and(|t| t.0 == 2)
    }

    /// The new value id of function `dx.op.<name>` of type `ret(params)` (attributes `attr`).
    fn func(&mut self, name: &str, ret: u64, params: Vec<u64>, attr: u64) -> (u64, u64) {
        let mut sig = vec![0, ret];
        sig.extend(params);
        let ty = self.ty(21, sig, None);
        let name = format!("dx.op.{name}");
        if let Some(k) = self.funcs.iter().position(|f| f.1 == name) {
            return (self.globals + k as u64, self.funcs[k].0);
        }
        if let Some(k) = self.new_funcs.iter().position(|f| f.1 == name) {
            return (self.globals + (self.funcs.len() + k) as u64, ty);
        }
        self.new_funcs.push((ty, name, attr));
        (self.globals + (self.funcs.len() + self.new_funcs.len() - 1) as u64, ty)
    }

    fn first_const(&self) -> u64 {
        self.globals + (self.funcs.len() + self.new_funcs.len()) as u64
    }

    /// The new value id of the constant of type `ty` and record `(code, ops)`.
    fn constant(&mut self, ty: u64, code: u64, ops: Vec<u64>) -> u64 {
        let all = self.consts.iter().chain(&self.new_consts);
        if let Some(k) = all.clone().position(|c| c.0 == ty && c.1 == code && c.2 == ops) {
            return self.first_const() + k as u64;
        }
        self.new_consts.push((ty, code, ops));
        self.first_const() + (self.consts.len() + self.new_consts.len() - 1) as u64
    }

    fn i32(&mut self, v: u32) -> u64 {
        let t = self.int(32);
        self.constant(t, 4, vec![signed(i64::from(v))])
    }

    /// The integer an old constant id holds.
    fn int_of(&self, old: u64) -> Option<i64> {
        let c = self.consts.get(old.checked_sub(self.globals + self.funcs.len() as u64)? as usize)?;
        (c.1 == 4).then(|| unsigned(c.2[0]))
    }
}

fn block(items: &[Item], id: u64) -> Option<&Block> {
    items.iter().find_map(|i| match i {
        Item::Block(b) if b.id == id => Some(b),
        _ => None,
    })
}

/// The types, functions and constants of `module`.
fn tables(module: &Block) -> Result<Module, String> {
    let mut m = Module { types: Vec::new(), new_types: Vec::new(), globals: 0, funcs: Vec::new(), new_funcs: Vec::new(), consts: Vec::new(), new_consts: Vec::new() };
    let mut name = None;
    for item in &block(&module.items, TYPES).ok_or("no type table")?.items {
        match item {
            Item::Record(1, _) => {}
            Item::Record(19, ops) => name = Some(text(ops, 0)),
            Item::Record(code, ops) => m.types.push((*code, ops.clone(), if *code == 20 { name.take() } else { None })),
            Item::Block(_) => return Err("a block in the type table".into()),
        }
    }
    let symbols: Vec<(u64, String)> = block(&module.items, SYMBOLS)
        .map(|b| b.items.iter().filter_map(|i| if let Item::Record(1, ops) = i { Some((ops[0], text(ops, 1))) } else { None }).collect())
        .unwrap_or_default();
    for item in &module.items {
        match item {
            Item::Record(7, _) => m.globals += 1,
            Item::Record(8, ops) => {
                let id = m.globals + m.funcs.len() as u64;
                m.funcs.push((ops[0], symbols.iter().find(|s| s.0 == id).map(|s| s.1.clone()).unwrap_or_default()));
            }
            _ => {}
        }
    }
    let mut ty = 0;
    for item in &block(&module.items, CONSTANTS).ok_or("no constants")?.items {
        match item {
            Item::Record(1, ops) => ty = ops[0],
            Item::Record(code, ops) => m.consts.push((ty, *code, ops.clone())),
            Item::Block(_) => return Err("a block among the constants".into()),
        }
    }
    Ok(m)
}

fn block_mut(items: &mut [Item], id: u64) -> Option<&mut Block> {
    items.iter_mut().find_map(|i| match i {
        Item::Block(b) if b.id == id => Some(b),
        _ => None,
    })
}

/// The translation `dxil` (a container) of a mesh program with its outputs
/// stored to the structured UAV at view heap slot `heap_slot` plus the group
/// id: slots of `slot` dwords, vertex outputs (four dwords an element of
/// its output signature) first, then the three indices and a dword not
/// written, then the primitive outputs (four an element of its primitive
/// signature), as [`crate::diff::MeshDraw`] says.
pub fn capture(dxil: &[u8], heap_slot: u32) -> Result<Vec<u8>, String> {
    let c = Container::parse(dxil).map_err(|e| e.to_string())?;
    let elements = |part| crate::diff::signature(dxil, part).map(|s| s.len() as u32);
    let (outputs, prims) = (elements(FourCC::OSG1)?, elements(FourCC::PSG1)?);
    let slot = 4 * outputs + 4 + 4 * prims;
    let program = c.part(FourCC::DXIL).ok_or("no DXIL part")?.data;
    let at = *program.get(16).ok_or("a short DXIL part")? as usize + 8;
    let len = u32::from_le_bytes(program.get(20..24).ok_or("a short DXIL part")?.try_into().expect("4")) as usize;
    let mut items = read(program.get(at..at + len).ok_or("bitcode past its part")?)?;
    let [Item::Block(module)] = &mut items[..] else {
        return Err("not one module block".into());
    };
    if module.id != MODULE {
        return Err("not a module".into());
    }
    rewrite(module, slot, (outputs, heap_slot))?;
    let bitcode = write(&items);
    let mut part = Vec::with_capacity(24 + bitcode.len());
    part.extend_from_slice(&program[..4]);
    part.extend((((24 + bitcode.len()) / 4) as u32).to_le_bytes());
    part.extend_from_slice(&program[8..16]);
    part.extend(16u32.to_le_bytes());
    part.extend((bitcode.len() as u32).to_le_bytes());
    part.extend(bitcode);
    let mut parts: Vec<([u8; 4], Vec<u8>)> = c.parts.iter().map(|p| (p.fourcc.0, p.data.to_vec())).collect();
    for (fourcc, data) in &mut parts {
        match &*fourcc {
            b"DXIL" => *data = std::mem::take(&mut part),
            b"SFI0" if data.len() >= 8 => {
                let features = u64::from_le_bytes(data[..8].try_into().expect("8")) | HEAP_FEATURE;
                data[..8].copy_from_slice(&features.to_le_bytes());
            }
            _ => {}
        }
    }
    Ok(container(&parts))
}

/// A container of `parts`, in order, with its digest (`emit::container` is the
/// tests' alone).
fn container(parts: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let mut out = b"DXBC".to_vec();
    out.extend([0; 16]);
    out.extend([1, 0, 0, 0]);
    out.extend(((table + parts.iter().map(|p| 8 + p.1.len()).sum::<usize>()) as u32).to_le_bytes());
    out.extend((parts.len() as u32).to_le_bytes());
    let mut offset = table;
    for p in parts {
        out.extend((offset as u32).to_le_bytes());
        offset += 8 + p.1.len();
    }
    for (fourcc, data) in parts {
        out.extend(fourcc);
        out.extend((data.len() as u32).to_le_bytes());
        out.extend(data);
    }
    let digest = shaders::emit::container_digest(&out);
    out[4..20].copy_from_slice(&digest);
    out
}

/// Which operands of an instruction record are values relative to it (a
/// phi's signed), and whether it has a result: the records `bitcode` writes.
fn operands(m: &Module, code: u64, ops: &[u64]) -> Result<(Vec<usize>, bool), String> {
    Ok(match code {
        2 | 28 => (vec![0, 1], true),
        3 | 26 | 20 => (vec![0], true),
        29 | 46 => (vec![0, 1, 2], true),
        38 => (vec![0, 1], true),
        44 => (vec![0, 1], false),
        34 => ((3..ops.len()).collect(), !m.is_void(m.returns(*ops.get(2).ok_or("a short call")?).ok_or("a call of no function type")?)),
        16 => ((1..ops.len()).step_by(2).collect(), true),
        43 => ((2..ops.len()).collect(), true),
        19 => (Vec::new(), true),
        10 => (Vec::new(), false),
        11 => (if ops.len() == 3 { vec![2] } else { Vec::new() }, false),
        1 => (Vec::new(), false),
        _ => return Err(format!("instruction record {code}, which the translator does not write")),
    })
}

/// The output calls of the function's records, by record index: the call's opcode,
/// what it stores (its old value ids: index, then values) and the byte offset in a slot.
struct Call {
    record: usize,
    opcode: u64,
    float: bool,
    index: u64,
    values: Vec<u64>,
    offset: u32,
}

fn rewrite(module: &mut Block, slot: u32, (outputs, heap_slot): (u32, u32)) -> Result<(), String> {
    let mut m = tables(module)?;
    let (g, f, k) = (m.globals, m.funcs.len() as u64, m.consts.len() as u64);
    let old_base = g + f + k;

    // The shader flags (old ids).
    let metadata = block_mut(&mut module.items, METADATA).ok_or("no metadata")?;
    let ids: Vec<usize> = metadata.items.iter().enumerate().filter(|(_, i)| matches!(i, Item::Record(1..=3, _))).map(|(k, _)| k).collect();
    let record = |md: u64| match ids.get(usize::try_from(md).ok()?).map(|&k| &metadata.items[k]) {
        Some(Item::Record(_, ops)) => Some(ops.clone()),
        _ => None,
    };
    let entry_at = metadata.items.iter().position(|i| matches!(i, Item::Record(4, ops) if text(ops, 0) == "dx.entryPoints")).ok_or("no entry point")?;
    let Some(Item::Record(10, entries)) = metadata.items.get(entry_at + 1) else {
        return Err("no entry point node".into());
    };
    let entry_md = entries[0];
    let entry = record(entry_md).ok_or("no entry point node")?;
    let props_md = entry.get(4).copied().unwrap_or(0).checked_sub(1);
    let props_ops = match props_md {
        Some(p) => record(p).ok_or("no entry properties")?,
        None => Vec::new(),
    };
    let int_md = |op: u64| record(op.checked_sub(1)?).filter(|r| r.len() == 2).and_then(|r| m.int_of(r[1]));
    let mut flags = 0;
    let mut flag_op = None;
    for (n, pair) in props_ops.chunks(2).enumerate() {
        if pair.len() == 2 && int_md(pair[0]) == Some(0) {
            flags = int_md(pair[1]).ok_or("shader flags not a constant")? as u64;
            flag_op = Some(2 * n + 1);
        }
    }

    // The output calls (old ids).
    let callee = |id: u64| id.checked_sub(g).and_then(|k| m.funcs.get(k as usize)).map(|f| f.1.clone());
    let function = block_mut(&mut module.items, FUNCTION).ok_or("no function body")?;
    // The emitter puts dx.precise attachments after the last instruction.
    // Their indices count every instruction, including void calls and
    // terminators. DECLAREBLOCKS (record 1) has no instruction ordinal.
    let mut attachments = match function.items.last() {
        Some(Item::Block(b)) if b.id == METADATA_ATTACHMENT => function.items.pop(),
        _ => None,
    };
    let mut calls = Vec::new();
    let mut old_id = old_base;
    for (r, item) in function.items.iter().enumerate() {
        let Item::Record(code, ops) = item else {
            return Err("a block in the function".into());
        };
        let (_, result) = operands(&m, *code, ops)?;
        if *code == 34 && let Some(name) = callee(old_id - ops[3]) {
            let arg = |n: usize| ops.get(4 + n).map(|&o| old_id - o).ok_or_else(|| format!("{name} without argument {n}"));
            let int = |n: usize| arg(n).and_then(|a| m.int_of(a).ok_or_else(|| format!("{name}: argument {n} not a constant")));
            let opcode = int(0).map_or(0, |o| o as u64);
            let float = name.ends_with(".f32");
            match opcode {
                SET_COUNTS => calls.push(Call { record: r, opcode, float: false, index: 0, values: vec![arg(1)?, arg(2)?], offset: 16 * outputs + 12 }),
                STORE_VERTEX | STORE_PRIMITIVE => {
                    if !float && !name.ends_with(".i32") {
                        return Err(format!("{name}: an overload not captured"));
                    }
                    if int(2)? != 0 {
                        return Err(format!("{name} of a row past an element's first"));
                    }
                    let base = if opcode == STORE_VERTEX { 0 } else { 4 * outputs + 4 };
                    let offset = 4 * (base + 4 * int(1)? as u32 + int(3)? as u32);
                    calls.push(Call { record: r, opcode, float, index: arg(5)?, values: vec![arg(4)?], offset });
                }
                EMIT_INDICES => calls.push(Call { record: r, opcode, float: false, index: arg(1)?, values: vec![arg(2)?, arg(3)?, arg(4)?], offset: 16 * outputs }),
                _ => {}
            }
        }
        old_id += u64::from(result);
    }

    // What the new code needs: functions, then constants.
    let (void, i1, i8, i32, f32, i64t) = (m.void(), m.int(1), m.int(8), m.int(32), m.ty(3, vec![], None), m.int(64));
    let i8p = m.ty(8, vec![i8, 0], None);
    let handle = m.ty(20, vec![0, i8p], Some("dx.types.Handle"));
    let props = m.ty(20, vec![0, i32, i32], Some("dx.types.ResourceProperties"));
    let group = m.func("groupId.i32", i32, vec![i32, i32], 1);
    let from_heap = m.func("createHandleFromHeap", handle, vec![i32, i32, i1, i1], 1);
    let annotate = m.func("annotateHandle", handle, vec![i32, handle, props], 1);
    let stores = [f32, i32].map(|t| m.func(if t == f32 { "rawBufferStore.f32" } else { "rawBufferStore.i32" }, void, vec![i32, handle, i32, i32, t, t, t, t, i8, i32], 2));
    let [c94, c0, c1, c218, c216, c140, ck, c4] = [GROUP_ID as u32, 0, 1, FROM_HEAP as u32, ANNOTATE as u32, RAW_STORE as u32, heap_slot, 4].map(|v| m.i32(v));
    let cfalse = m.constant(i1, 4, vec![0]);
    let [mask1, mask7] = [1, 7].map(|v| m.constant(i8, 4, vec![v << 1]));
    let undef = [f32, i32].map(|t| m.constant(t, 3, vec![]));
    let (p0, p1) = (m.i32(STRUCTURED_UAV), m.i32(4 * slot));
    let cprops = m.constant(props, 7, vec![p0, p1]);
    let offsets: Vec<u64> = calls.iter().map(|c| m.i32(c.offset)).collect();
    // Raw and structured buffers, and descriptor heap indexing.
    let cflags = m.constant(i64t, 4, vec![signed((flags | HEAP_FLAG | 1 << 4) as i64)]);
    let (nf, nk) = (m.new_funcs.len() as u64, m.new_consts.len() as u64);
    // Old ids made new: globals, functions, constants, instructions (four new first).
    let map = |a: u64| if a < g + f { a } else if a < old_base { a + nf } else { a + nf + nk + 4 };
    let new_base = old_base + nf + nk;
    let h = new_base + 3;

    // Renumber values and copy the outputs to the capture buffer.
    let function = block_mut(&mut module.items, FUNCTION).expect("read");
    let (mut old_id, mut new_id) = (old_base, new_base + 4);
    let mut out = Vec::with_capacity(function.items.len() + 4);
    let mut ordinals = Vec::new();
    let mut calls = calls.iter().zip(&offsets).peekable();
    for (r, item) in std::mem::take(&mut function.items).into_iter().enumerate() {
        let Item::Record(code, mut ops) = item else { unreachable!("read") };
        if attachments.is_some() && code != 1 {
            ordinals.push(out.len().checked_sub(1).ok_or("missing block count")? as u64);
        }
        let (values, result) = operands(&m, code, &ops)?;
        let rel = |a: u64| new_id - a;
        for &i in &values {
            ops[i] = if code == 16 { signed(new_id as i64 - map((old_id as i64 - unsigned(ops[i])) as u64) as i64) } else { new_id - map(old_id - ops[i]) };
        }
        if code == 19 {
            ops[2] = map(ops[2]);
        }
        if let Some((c, &offset)) = calls.next_if(|c| c.0.record == r) {
            // Keep all output declarations live and write the complete
            // position signature. Emit degenerate triangles so no pixels
            // are shaded. Capture the original indices from Call below.
            if c.opcode == EMIT_INDICES {
                ops[6..9].fill(rel(c0));
            }
            out.push(Item::Record(code, ops));
            // A store of `values` (new ids) at element `index`.
            let store = |index: u64, values: &[u64]| {
                let t = usize::from(!c.float);
                let (fid, fty) = stores[t];
                let mut v = values.to_vec();
                let mask = if v.len() == 1 { mask1 } else { mask7 };
                v.resize(4, undef[t]);
                let mut args = vec![0, 1 << 15, fty, rel(fid), rel(c140), rel(h), rel(index), rel(offset)];
                args.extend(v.into_iter().map(rel));
                args.extend([rel(mask), rel(c4)]);
                Item::Record(34, args)
            };
            let values: Vec<u64> = c.values.iter().map(|&a| map(a)).collect();
            if c.opcode == SET_COUNTS {
                out.extend([store(c0, &values[..1]), store(c1, &values[1..])]);
            } else {
                out.push(store(map(c.index), &values));
            }
            continue;
        }
        out.push(Item::Record(code, ops));
        if code == 1 {
            // The capture's handle, first in the entry block.
            let n = new_base;
            out.push(Item::Record(34, vec![0, 1 << 15, group.1, n - group.0, n - c94, n - c0]));
            out.push(Item::Record(2, vec![1, (n + 1) - ck, 0]));
            out.push(Item::Record(34, vec![0, 1 << 15, from_heap.1, (n + 2) - from_heap.0, (n + 2) - c218, 1, (n + 2) - cfalse, (n + 2) - cfalse]));
            out.push(Item::Record(34, vec![0, 1 << 15, annotate.1, (n + 3) - annotate.0, (n + 3) - c216, 1, (n + 3) - cprops]));
        }
        if result {
            old_id += 1;
            new_id += 1;
        }
    }
    let shift = 2 + u64::from(props_md.is_none());
    if let Some(Item::Block(ref mut block)) = attachments {
        for item in &mut block.items {
            let Item::Record(11, ops) = item else { return Err("unknown instruction attachment".into()) };
            let [ordinal, _kind, node] = ops.as_mut_slice() else { return Err("unexpected attachment format".into()) };
            *ordinal = *ordinals.get(*ordinal as usize).ok_or("attachment past last instruction")?;
            *node = node.checked_add(shift).ok_or("attachment metadata overflow")?;
        }
    }
    out.extend(attachments);
    function.items = out;

    // The metadata: values renumbered, then two (three without properties) first: the
    // flags' tag and the flags (and the properties), every other id that many on.
    let metadata = block_mut(&mut module.items, METADATA).expect("read");
    for item in &mut metadata.items {
        match item {
            Item::Record(2, ops) => ops[1] = map(ops[1]),
            Item::Record(3, ops) => ops.iter_mut().filter(|o| **o != 0).for_each(|o| *o += shift),
            Item::Record(10, ops) => ops.iter_mut().for_each(|o| *o += shift),
            _ => {}
        }
    }
    let mut first = vec![Item::Record(2, vec![i32, c0]), Item::Record(2, vec![i64t, cflags])];
    let node = match props_md {
        Some(p) => p,
        None => {
            first.push(Item::Record(3, vec![1, 2]));
            entry_md
        }
    };
    let Item::Record(3, ops) = &mut metadata.items[ids[node as usize]] else {
        return Err("entry properties that are not a node".into());
    };
    match (props_md, flag_op) {
        (Some(_), Some(n)) => ops[n] = 2,
        (Some(_), None) => ops.extend([1, 2]),
        (None, _) => {
            ops.resize(5, 0);
            ops[4] = 3;
        }
    }
    metadata.items.splice(0..0, first);

    // The tables, with what was added.
    for item in &mut module.items {
        if let Item::Record(7, ops) = item
            && ops[2] != 0
        {
            ops[2] = map(ops[2] - 1) + 1;
        }
    }
    let types = block_mut(&mut module.items, TYPES).expect("read");
    for (code, ops, name) in &m.new_types {
        if let Some(n) = name {
            types.items.push(Item::Record(19, n.bytes().map(u64::from).collect()));
        }
        types.items.push(Item::Record(*code, ops.clone()));
    }
    let count = (m.types.len() + m.new_types.len()) as u64;
    for item in &mut types.items {
        if let Item::Record(1, ops) = item {
            ops[0] = count;
        }
    }
    let constants = block_mut(&mut module.items, CONSTANTS).expect("read");
    for item in &mut constants.items {
        if let Item::Record(7, ops) = item {
            ops.iter_mut().for_each(|o| *o = map(*o));
        }
    }
    let mut current = None;
    for (ty, code, ops) in &m.new_consts {
        if current != Some(*ty) {
            constants.items.push(Item::Record(1, vec![*ty]));
            current = Some(*ty);
        }
        constants.items.push(Item::Record(*code, ops.clone()));
    }
    let last = module.items.iter().rposition(|i| matches!(i, Item::Record(8, _))).ok_or("no function")?;
    let mut names = Vec::new();
    for (k, (ty, name, attr)) in m.new_funcs.iter().enumerate() {
        module.items.insert(last + 1 + k, Item::Record(8, vec![*ty, 0, 1, 0, *attr, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
        let mut ops = vec![g + f + k as u64];
        ops.extend(name.bytes().map(u64::from));
        names.push(Item::Record(1, ops));
    }
    block_mut(&mut module.items, SYMBOLS).ok_or("no symbol table")?.items.extend(names);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The module of translation `dxil`.
    fn module(dxil: &[u8]) -> Block {
        let c = Container::parse(dxil).unwrap();
        let program = c.part(FourCC::DXIL).unwrap().data;
        let len = u32::from_le_bytes(program[20..24].try_into().unwrap()) as usize;
        let [Item::Block(m)] = &read(&program[24..24 + len]).unwrap()[..] else { panic!("not one module") };
        m.clone()
    }

    /// The function's records as text, each value named by what it is: a function by its
    /// name, a constant by its type and record, an instruction's result by its place among
    /// them past the first `skip`.
    fn listing(dxil: &[u8], skip: u64) -> Vec<String> {
        let module = module(dxil);
        let m = tables(&module).unwrap();
        let (g, f) = (m.globals, m.funcs.len() as u64);
        let base = g + f + m.consts.len() as u64;
        fn named(m: &Module, g: u64, base: u64, skip: u64, a: u64) -> String {
            if a < g {
                format!("g{a}")
            } else if a < g + m.funcs.len() as u64 {
                m.funcs[(a - g) as usize].1.clone()
            } else if a < base {
                let (ty, code, ops) = &m.consts[(a - g - m.funcs.len() as u64) as usize];
                let t = &m.types[*ty as usize];
                let ops: Vec<String> = if *code == 7 { ops.iter().map(|&o| named(m, g, base, skip, o)).collect() } else { ops.iter().map(u64::to_string).collect() };
                format!("{}{:?}:{code}[{}]", t.2.clone().unwrap_or_default(), (t.0, &t.1), ops.join(",")).replace(' ', "")
            } else {
                format!("%{}", a as i64 - (base + skip) as i64)
            }
        }
        let mut id = base;
        let mut out = Vec::new();
        for item in &block(&module.items, FUNCTION).unwrap().items {
            let Item::Record(code, ops) = item else { panic!("a block") };
            let (values, result) = operands(&m, *code, ops).unwrap();
            let text: Vec<String> = ops
                .iter()
                .enumerate()
                .map(|(i, &o)| match () {
                    _ if *code == 16 && values.contains(&i) => named(&m, g, base, skip, (id as i64 - unsigned(o)) as u64),
                    _ if values.contains(&i) => named(&m, g, base, skip, id - o),
                    _ if *code == 19 && i == 2 => named(&m, g, base, skip, o),
                    _ => o.to_string(),
                })
                .collect();
            out.push(format!("{code} {}", text.join(" ")));
            id += u64::from(result);
        }
        out
    }

    #[test]
    fn the_translators_bitcode_reads_and_writes_back_the_same() {
        let (_, _, shader) = crate::diff::tests::mesh_program(128, 128, false);
        let c = Container::parse(&shader.dxil).unwrap();
        let program = c.part(FourCC::DXIL).unwrap().data;
        let len = u32::from_le_bytes(program[20..24].try_into().unwrap()) as usize;
        let bitcode = &program[24..24 + len];
        assert_eq!(write(&read(bitcode).unwrap()), bitcode);
    }

    #[test]
    fn capture_keeps_instruction_attachments_on_the_same_operations() {
        let (_, _, shader) = crate::diff::tests::mesh_program(128, 128, false);
        let mut m = module(&shader.dxil);
        let function = block_mut(&mut m.items, FUNCTION).unwrap();
        let last = (function.items.len() - 2) as u64;
        // The final ordinal moves past every added store. Metadata
        // node IDs move independently of instruction ordinals.
        function.items.push(Item::Block(Block {
            id: METADATA_ATTACHMENT, width: 3,
            items: vec![Item::Record(11, vec![0, 14, 3]), Item::Record(11, vec![last, 14, 3])],
        }));
        let nodes = |m: &Block| block(&m.items, METADATA).unwrap().items.iter()
            .filter(|i| matches!(i, Item::Record(1..=3, _))).count() as u64;
        let before = nodes(&m);
        rewrite(&mut m, 64, (1, 5000)).unwrap();
        let node = 3 + nodes(&m) - before;
        let function = block(&m.items, FUNCTION).unwrap();
        let records = &block(&function.items, METADATA_ATTACHMENT).unwrap().items;
        let end = (function.items.len() - 3) as u64; // exclude the count and attachment records
        assert!(end > last + 6);
        assert_eq!(records, &[Item::Record(11, vec![4, 14, node]), Item::Record(11, vec![end, 14, node])]);
    }

    /// The capture is the translation's instructions one for one: the handle's four first,
    /// followed by the original calls with degenerate triangle indices.
    /// Every output has an extra store and the counts have two.
    #[test]
    fn a_capture_is_the_translation_but_where_its_outputs_go() {
        let (_, _, shader) = crate::diff::tests::mesh_program(128, 128, false);
        let captured = capture(&shader.dxil, 5000).unwrap();
        let (old, mut new) = (listing(&shader.dxil, 0), listing(&captured, 4));
        let prologue: Vec<String> = new.drain(1..5).collect();
        assert!(prologue[0].contains("dx.op.groupId.i32") && prologue[1].starts_with("2 %-4 ") && prologue[2].contains("createHandleFromHeap") && prologue[3].contains("annotateHandle"), "{prologue:#?}");
        assert!(prologue[1].contains(":4[10000]"), "the heap slot 5000: {}", prologue[1]);

        let mut new = new.iter();
        let mut replaced = [0; 4];
        for o in &old {
            let n = new.next().unwrap();
            let kind = ["storeVertexOutput", "storePrimitiveOutput", "emitIndices", "setMeshOutputCounts"].iter().position(|k| o.contains(k));
            let Some(kind) = kind else {
                assert_eq!(o, n);
                continue;
            };
            replaced[kind] += 1;
            if kind == 2 {
                assert!(n.contains("emitIndices"));
                assert_eq!(n.split(' ').take(7).collect::<Vec<_>>(), o.split(' ').take(7).collect::<Vec<_>>());
                assert!(n.ends_with(&" (7,[32]):4[0]".repeat(3)));
            } else {
                assert_eq!(o, n);
            }
            let args: Vec<&str> = o.split(' ').skip(5).collect();
            // The index and the values the call outputs, stored.
            let stores: Vec<(&String, &str, &[&str])> = match kind {
                3 => {
                    vec![(new.next().unwrap(), "(7,[32]):4[0]", &args[1..2]), (new.next().unwrap(), "(7,[32]):4[2]", &args[2..3])]
                }
                2 => vec![(new.next().unwrap(), args[1], &args[2..5])],
                _ => vec![(new.next().unwrap(), args[5], &args[4..5])],
            };
            for (n, index, values) in stores {
                assert!(n.contains("dx.op.rawBufferStore") && n.contains(" %-1 "), "{o} -> {n}");
                let stored: Vec<&str> = n.split(' ').skip(5).collect();
                assert_eq!(stored[2], index, "{o} -> {n}");
                assert_eq!(&stored[4..4 + values.len()], values, "{o} -> {n}");
            }
        }
        assert!(new.next().is_none());
        assert!(replaced.iter().all(|&r| r > 0), "{replaced:?}");
    }
}
