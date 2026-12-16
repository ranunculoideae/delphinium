//! Expanded recording pool for the build with the subrender table.
//! A task's top four bits carry the worker number plus one. Zero means
//! no waiter, so a sixteenth worker would never get a wakeup.
//! Fifteen workers need 31 contexts including the render thread.

use std::sync::atomic::{AtomicU32, Ordering};

const LIMIT: usize = 15;

pub(super) fn workers(setting: Option<&str>, cpus: usize) -> Option<usize> {
    let requested = match setting? {
        "auto" => cpus,
        value => value.parse().ok()?,
    };
    Some(requested.clamp(super::BUILT, LIMIT))
}

// Each texture has 32 context tags at 0..0x80. Its subresource count
// stays at 0x80 and each subresource now needs 32 eight-byte states.
// Reserve the last 0x120 bytes of the allocation for the two arrays of
// sixteen worker pointers, past the optional 16-byte clear value.
// These stubs replace single instructions and preserve rax and flags.
unsafe extern "C" {
    fn delphinium_wide_track_load_first();
    fn delphinium_wide_track_store_first();
    fn delphinium_wide_track_clear_second();
    fn delphinium_wide_track_load_second();
    fn delphinium_wide_track_store_second();
    fn delphinium_wide_track_clear_first();
}

pub(super) const ROUTINES: [unsafe extern "C" fn(); 6] = [
    delphinium_wide_track_load_first,
    delphinium_wide_track_store_first,
    delphinium_wide_track_clear_second,
    delphinium_wide_track_load_second,
    delphinium_wide_track_store_second,
    delphinium_wide_track_clear_first,
];

std::arch::global_asm!(
    "
    .globl delphinium_wide_track_load_first
delphinium_wide_track_load_first:
    pushfq
    push rax
    movzx eax, word ptr [r13 + 0x80]
    shl eax, 8
    add rax, r13
    mov r12, [rax + rdi*8 + 0x98]
    pop rax
    popfq
    ret

    .globl delphinium_wide_track_store_first
delphinium_wide_track_store_first:
    pushfq
    push rax
    movzx eax, word ptr [r13 + 0x80]
    shl eax, 8
    add rax, r13
    mov [rax + rdi*8 + 0x98], r12
    pop rax
    popfq
    ret

    .globl delphinium_wide_track_clear_second
delphinium_wide_track_clear_second:
    pushfq
    push rax
    movzx eax, word ptr [r13 + 0x80]
    shl eax, 8
    add rax, r13
    mov qword ptr [rax + rdi*8 + 0x118], 0
    pop rax
    popfq
    ret

    .globl delphinium_wide_track_load_second
delphinium_wide_track_load_second:
    pushfq
    push rax
    movzx eax, word ptr [r14 + 0x80]
    shl eax, 8
    add rax, r14
    mov rbx, [rax + r12*8 + 0x118]
    pop rax
    popfq
    ret

    .globl delphinium_wide_track_store_second
delphinium_wide_track_store_second:
    pushfq
    push rax
    movzx eax, word ptr [r14 + 0x80]
    shl eax, 8
    add rax, r14
    mov [rax + r12*8 + 0x118], rbx
    pop rax
    popfq
    ret

    .globl delphinium_wide_track_clear_first
delphinium_wide_track_clear_first:
    pushfq
    push rax
    movzx eax, word ptr [r14 + 0x80]
    shl eax, 8
    add rax, r14
    mov qword ptr [rax + r12*8 + 0x98], 0
    pop rax
    popfq
    ret
"
);

/// # Safety
/// The exact image with the recording table is mapped at base. No title
/// code may have run. The loader checks all 376 references before use.
pub(super) unsafe fn move_arrays(base: usize) {
    // Five graphics tokens precede the compute tokens. Each ring starts
    // with an empty token and a zero counter.
    let lanes = [loader::Moved {
        rva: 0x75df050,
        len: 11 * 8,
        room: 21 * 8,
        sites: 13,
        extra: &[],
        fields: &[],
    }];
    let tokens = unsafe { loader::move_data(base, &lanes) }.expect("compute tokens")[0];
    unsafe { std::ptr::write_bytes(tokens as *mut u8, 0xff, 21 * 8) };
    let per_context = [
        (0x75e7ec0, 8, 2),
        (0x75e7f20, 8, 2),
        (0x75e8f34, 4, 5),
        (0x75e8f80, 128, 5),
        (0x75e9580, 480, 5),
        (0x7663cf0, 648, 2),
        (0x91ac980, 8, 8),
        (0x9188c70, 8, 3),
        (0x9ab3b80, 4, 92),
        (0x9ab3bb0, 4, 81),
        (0x9ab3be0, 4, 80),
        (0x9ab3c10, 8, 78),
    ]
    .map(|(rva, stride, sites)| loader::Moved {
        rva,
        len: stride * 12,
        room: stride * 32,
        sites,
        extra: &[],
        fields: &[],
    });
    unsafe { loader::move_data(base, &per_context) }.expect("cannot relocate per-context tables");
}

/// # Safety
/// Same image and ordering as move_arrays. Any failure after patching
/// starts must prevent execution of the partially modified image.
pub(super) unsafe fn install(base: usize, threads: usize) -> Result<(), String> {
    let patch = |what: &str, rva: usize, old: &[u8], new: &[u8]| unsafe {
        loader::patch(base + rva, old, new).map_err(|e| format!("{what} at title+{rva:#x} not patched: {e}"))
    };

    // The original compute allocator only has six bits. Preserve its
    // lane IDs starting at 5 and pass the ID in dl to the constructor.
    patch("compute rings", 0x247a6e1, &[0xb9, 0x60, 0x0c, 0, 0], &[0xb9, 0, 0x21, 0, 0])?;
    patch(
        "compute lanes",
        0x247aa57,
        &[0xc7, 0x46, 0x24, 6, 0, 0, 0],
        &[0xc7, 0x46, 0x24, 16, 0, 0, 0],
    )?;
    let mut lane = vec![0x48, 0xb8];
    lane.extend((take_compute as *const () as usize).to_le_bytes());
    lane.extend([
        0xff, 0xd0, 0x89, 0xc2, 0x48, 0x85, 0xf6, 0x48, 0x8d, 0x8e, 0, 0x23, 1, 0, 0x0f, 0x94, 0xc3,
    ]);
    lane.resize(0x1c2b7ef - 0x1c2b7b1, 0x90);
    patch(
        "take compute",
        0x1c2b7b1,
        &[
            0x8a, 0x0d, 0x5e, 0xc4, 0x9b, 0x05, 0x89, 0xca, 0x41, 0x89, 0xc8, 0x89, 0xc8, 0xf6, 0xda, 0x20, 0xca, 0x41, 0x28, 0xd0, 0xf0, 0x44,
            0x0f, 0xb0, 0x05, 0x47, 0xc4, 0x9b, 0x05, 0x38, 0xc1, 0x89, 0xc1, 0x75, 0xe3, 0x48, 0x85, 0xf6, 0x0f, 0xb6, 0xc2, 0xb2, 0x0c, 0x48,
            0x8d, 0x8e, 0x00, 0x23, 0x01, 0x00, 0x0f, 0x94, 0xc3, 0xf3, 0x0f, 0xbd, 0xc0, 0x83, 0xc0, 0xe8, 0x28, 0xc2,
        ],
        &lane,
    )?;
    let mut drop_lane = vec![0x0f, 0xb6, 0x8e, 0, 0x23, 1, 0, 0x48, 0xb8];
    drop_lane.extend((release_compute as *const () as usize).to_le_bytes());
    drop_lane.extend([0xff, 0xd0, 0x48, 0x8d, 0x8e, 0, 0x23, 1, 0]);
    drop_lane.resize(0x24753d2 - 0x24753b7, 0x90);
    patch(
        "return compute",
        0x24753b7,
        &[
            0x48, 0x81, 0xc1, 0x00, 0x23, 0x01, 0x00, 0x8a, 0x86, 0x00, 0x23, 0x01, 0x00, 0x04, 0xfb, 0xc4, 0xe2, 0x79, 0xf7, 0xc2, 0xf0, 0x08,
            0x05, 0x43, 0x28, 0x17, 0x05,
        ],
        &drop_lane,
    )?;
    WORKERS.store((1 << threads) - 1, Ordering::Release);
    let mut take = vec![0x48, 0xb8];
    take.extend((take_worker as *const () as usize).to_le_bytes());
    take.extend([0xff, 0xd0]);
    take.resize(49, 0x90);
    patch(
        "take worker",
        0x583645c,
        &[
            0x8a, 0x0d, 0x1a, 0x77, 0xda, 0x01, 0x89, 0xca, 0x41, 0x89, 0xc8, 0x89, 0xc8, 0xf6, 0xda, 0x20, 0xca, 0x41, 0x28, 0xd0, 0xf0, 0x44,
            0x0f, 0xb0, 0x05, 0x03, 0x77, 0xda, 0x01, 0x38, 0xc1, 0x89, 0xc1, 0x75, 0xe3, 0x0f, 0xb6, 0xc2, 0xf3, 0x0f, 0xbd, 0xc8, 0xb8, 0x1f,
            0x00, 0x00, 0x00, 0x29, 0xc8,
        ],
        &take,
    )?;
    patch(
        "release worker",
        0x2483ab0,
        &[0x83, 0xf9, 0xff, 0x74, 0x11, 0xb8, 0x01, 0x00, 0x00, 0x00, 0xc4, 0xe2],
        &[&[0x48, 0xb8][..], &(release_worker as *const () as usize).to_le_bytes(), &[0xff, 0xe0]].concat(),
    )?;

    // Expand allocation, initialization and all five clear-value accesses
    // together. The former 12 tags at 0x50 move to the front of the record.
    patch(
        "tracking tail",
        0x48d84f,
        &[0x48, 0x8d, 0x14, 0xc5, 0x84, 0, 0, 0, 0x48, 0x8d, 0x04, 0xc5, 0x87, 0, 0, 0],
        &[0x48, 0x8d, 0x14, 0xc5, 0xa4, 1, 0, 0, 0x48, 0x8d, 0x04, 0xc5, 0xa7, 1, 0, 0],
    )?;
    patch("track layout", 0x48d84c, &[0x8d, 0x04, 0x40], &[0xc1, 0xe0, 0x03])?;
    patch("track layout", 0x48d9b4, &[0x4b, 0x8d, 0x14, 0x40], &[0x41, 0x6b, 0xd0, 0x08])?;
    patch("track layout", 0x164ea3, &[0x48, 0x8d, 0x14, 0x52], &[0x48, 0xc1, 0xe2, 0x03])?;
    patch("track layout", 0x193e0a5, &[0x48, 0x8d, 0x0c, 0x49], &[0x48, 0xc1, 0xe1, 0x03])?;
    patch("track layout", 0x193e0da, &[0x48, 0x8d, 0x0c, 0x49], &[0x48, 0xc1, 0xe1, 0x03])?;
    patch("track layout", 0x50a62ba, &[0x48, 0x8d, 0x0c, 0x49], &[0x48, 0xc1, 0xe1, 0x03])?;
    patch("track layout", 0x50a6468, &[0x48, 0x8d, 0x0c, 0x49], &[0x48, 0xc1, 0xe1, 0x03])?;
    patch(
        "track layout",
        0x15331ee,
        &[0x41, 0x89, 0x54, 0x82, 0x50],
        &[0x41, 0x89, 0x54, 0x82, 0x00],
    )?;
    patch(
        "track layout",
        0x1533215,
        &[0x41, 0x89, 0x54, 0x80, 0x50],
        &[0x41, 0x89, 0x54, 0x80, 0x00],
    )?;
    patch(
        "track layout",
        0x4dbd748,
        &[0x41, 0x8b, 0x5c, 0xad, 0x50],
        &[0x41, 0x8b, 0x5c, 0xad, 0x00],
    )?;
    patch(
        "track layout",
        0x4dbd7f2,
        &[0x41, 0x89, 0x74, 0xad, 0x50],
        &[0x41, 0x89, 0x74, 0xad, 0x00],
    )?;
    patch(
        "track layout",
        0x4dbe4ea,
        &[0x47, 0x8b, 0x6c, 0xbe, 0x50],
        &[0x47, 0x8b, 0x6c, 0xbe, 0x00],
    )?;
    patch(
        "track layout",
        0x4dbe584,
        &[0x43, 0x89, 0x6c, 0xbe, 0x50],
        &[0x43, 0x89, 0x6c, 0xbe, 0x00],
    )?;
    patch(
        "context allocator",
        0x5eb21b0,
        &[0x66, 0x8b, 0x15, 0x01, 0x5d, 0x73, 0x01, 0xc4, 0xe2, 0x38, 0xf3, 0xda],
        &[&[0x48, 0xb8][..], &(take_context as *const () as usize).to_le_bytes(), &[0xff, 0xe0]].concat(),
    )?;
    patch(
        "context allocator",
        0x24751c0,
        &[0x8a, 0x81, 0x90, 0x21, 0x01, 0x00, 0xba, 0x01, 0x00, 0x00, 0x00, 0xc4],
        &[&[0x48, 0xb8][..], &(release_context as *const () as usize).to_le_bytes(), &[0xff, 0xe0]].concat(),
    )?;
    // A 16-bit length field limits this layout to 254 subresources.
    // Check edi before allocating, so a larger record cannot wrap.
    unsafe {
        loader::call_stub(
            base + 0x48d845,
            &[0x8d, 0x04, 0xbd, 0x00, 0x00, 0x00, 0x00],
            &[
                0x81, 0xff, 0xfe, 0x00, 0x00, 0x00, 0x76, 0x02, 0x0f, 0x0b, 0x8d, 0x04, 0xbd, 0x00, 0x00, 0x00, 0x00, 0xc3,
            ],
        )
    }
    .map_err(|e| e.to_string())?;

    Ok(())
}
static CONTEXTS: AtomicU32 = AtomicU32::new(u32::MAX);

extern "system" fn take_context(ctx: *mut u8) {
    let mask = CONTEXTS
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |m| m.checked_sub(1).map(|n| n & m))
        .expect("context slots exhausted");
    let slot = mask.trailing_zeros();
    unsafe { ctx.add(0x12190).cast::<u32>().write(slot) };
    tracing::debug!("context obtained {slot}");
}

extern "system" fn release_context(ctx: *mut u8) {
    let ptr = unsafe { ctx.add(0x12190).cast::<u32>() };
    let slot = unsafe { ptr.read() };
    assert!(slot < 32);
    let bit = 1 << slot;
    assert_eq!(CONTEXTS.fetch_or(bit, Ordering::AcqRel) & bit, 0);
    unsafe { ptr.write(0x80808080) };
}

static WORKERS: AtomicU32 = AtomicU32::new(0);
extern "system" fn take_worker() -> u32 {
    WORKERS
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |m| m.checked_sub(1).map(|n| n & m))
        .expect("worker slots exhausted")
        .trailing_zeros()
}
extern "system" fn release_worker(slot: u32) {
    if slot == u32::MAX {
        return;
    }
    assert!(slot < 15);
    let bit = 1 << slot;
    assert_eq!(WORKERS.fetch_or(bit, Ordering::AcqRel) & bit, 0);
}

static COMPUTE: AtomicU32 = AtomicU32::new(0xffff);
extern "system" fn take_compute() -> u32 {
    COMPUTE
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |m| m.checked_sub(1).map(|n| n & m))
        .expect("compute slots exhausted")
        .trailing_zeros()
        + 5
}
extern "system" fn release_compute(slot: u32) {
    assert!((5..21).contains(&slot));
    let bit = 1 << (slot - 5);
    assert_eq!(COMPUTE.fetch_or(bit, Ordering::AcqRel) & bit, 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn waiter_tag_never_wraps() {
        assert_eq!(workers(None, 32), None);
        assert_eq!(workers(Some("auto"), 32), Some(15));
        assert_eq!(workers(Some("auto"), 8), Some(8));
        assert_eq!(workers(Some("16"), 32), Some(15));
        assert_eq!(workers(Some("4"), 32), Some(5));
        assert_eq!(workers(Some("bad"), 32), None);
    }

    #[test]
    fn graphics_and_compute_slots_are_reusable() {
        for n in 6..=LIMIT {
            let mask = (1 << n) - 1;
            WORKERS.store(mask, Ordering::Release);
            for slot in 0..n as u32 {
                assert_eq!(take_worker(), slot);
            }
            for lane in 5..21 {
                assert_eq!(take_compute(), lane);
            }
            assert_eq!(WORKERS.load(Ordering::Acquire), 0);
            assert_eq!(COMPUTE.load(Ordering::Acquire), 0);
            for slot in (0..n as u32).rev() {
                release_worker(slot);
            }
            for lane in (5..21).rev() {
                release_compute(lane);
            }
            assert_eq!(WORKERS.swap(0, Ordering::AcqRel), mask);
            assert_eq!(COMPUTE.load(Ordering::Acquire), 0xffff);
        }
    }

    #[test]
    fn distinct_elements_in_each_table() {
        use loader::game::subrender::ASYNC_SUBRENDER as layout;
        assert_eq!(layout.added.len() + super::super::BUILT, LIMIT);
        for t in layout.tables {
            let mut used = std::collections::HashSet::new();
            let bytes = super::super::room(t, *layout.added.last().unwrap());
            for &row in t.rows {
                for (k, &index) in layout.added.iter().enumerate() {
                    let at = row + t.stride * super::super::element(t.by, k, index);
                    assert!(at >= t.len && at + t.stride <= bytes);
                    assert!(used.insert(at));
                }
            }
        }
    }
}
