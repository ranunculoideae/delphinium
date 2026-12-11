//! Frame-mixing repros in the host ray-tracing builds: what a build takes
//! from title memory, and when. Device-backed (`--ignored`), on a card with
//! ray-tracing tier 1.1.

use std::time::{Duration, Instant};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::*;
use crate::list::bleed_tests::{DIRECT, GuestObject, signal, submit, title_fence, title_list, title_queue};

const MEMORY: usize = 1 << 20;
const SCRATCH: usize = 4 << 20;
const BLOCK: u64 = 1 << 20;

/// Title memory of the test: plain committed memory for the descriptions,
/// buffers and transforms, and memory the GPU owns for the builds' scratch
/// (as the title's `gbuf_new_rw_transient`).
struct Title {
    memory: usize,
    scratch: usize,
    registered: Vec<usize>,
}

impl Title {
    fn new() -> Self {
        // SAFETY: fresh allocations owned by the fixture.
        let (memory, scratch) = unsafe {
            (
                VirtualAlloc(std::ptr::null(), MEMORY, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize,
                VirtualAlloc(std::ptr::null(), SCRATCH, MEM_RESERVE, PAGE_NOACCESS) as usize,
            )
        };
        assert!(memory != 0 && scratch != 0);
        assert!(crate::regions::take(scratch, SCRATCH));
        crate::shadow::register(scratch, scratch as u64, SCRATCH as u64);
        assert!(crate::shadow::find(scratch as u64, 1).is_some_and(|c| c.owned()));
        Self { memory, scratch, registered: vec![scratch] }
    }

    fn at(&self, offset: usize) -> u64 {
        (self.memory + offset) as u64
    }

    fn put<T: Copy>(&self, offset: usize, v: T) {
        // SAFETY: inside the fixture's committed memory.
        unsafe { ((self.memory + offset) as *mut T).write_unaligned(v) };
    }

    /// A title buffer of `len` bytes at `offset` (its host copy is brought up to date from
    /// title memory at each submission that reads it).
    fn buffer(&mut self, offset: usize, len: usize) {
        crate::shadow::register(self.memory + offset, self.at(offset), len as u64);
        self.registered.push(self.memory + offset);
    }

    /// A bottom level's geometry description (56 bytes) at `offset`: three R32G32B32_FLOAT
    /// vertices at `vb`, no indices, its transform at `transform` (0: none).
    fn triangle(&self, offset: usize, vb: u64, transform: u64) {
        self.put(offset, 0u32); // triangles
        self.put(offset + 4, 1u32); // opaque
        self.put(offset + 8, transform);
        self.put(offset + 16, 0u32); // no index format
        self.put(offset + 20, 6u32); // DXGI_FORMAT_R32G32B32_FLOAT
        self.put(offset + 24, 0u32);
        self.put(offset + 28, 3u32);
        self.put(offset + 32, 0u64);
        self.put(offset + 40, vb);
        self.put(offset + 48, 12u64);
    }

    /// One 80-byte description of a batched build at `offset`: `dest`, the 24-byte inputs
    /// (`top`, `count`, descriptions at `descs`), the scratch at `scratch`, no post-build asks.
    fn build(&self, offset: usize, dest: u64, top: bool, count: u32, descs: u64, scratch: u64) {
        self.put(offset, dest);
        self.put(offset + 8, u32::from(!top));
        self.put(offset + 12, 0u32);
        self.put(offset + 16, count);
        self.put(offset + 20, 0u32);
        self.put(offset + 24, descs);
        self.put(offset + 32, 0u64);
        self.put(offset + 0x28, scratch);
        self.put(offset + 0x30, 0u32);
        self.put(offset + 0x38, 0u64);
    }
}

impl Drop for Title {
    fn drop(&mut self) {
        for &at in &self.registered {
            crate::shadow::unregister(at, at as u64);
        }
        crate::regions::untake(self.scratch);
        // SAFETY: the fixture's own allocations; nothing in flight names them (settled).
        unsafe {
            VirtualFree(self.memory as *mut _, 0, MEM_RELEASE);
            VirtualFree(self.scratch as *mut _, 0, MEM_RELEASE);
        }
    }
}

/// Host ray tracing as the title's hooks make it.
fn ready_for_test() -> &'static Ready {
    let h = host().expect("a D3D12 device");
    println!("D3D12 adapter: {}", crate::host::wait_test_support::adapter_name(h));
    crate::bvh::now_hooked(0);
    ready().expect("host ray tracing (tier 1.1)")
}

/// `ExecuteCommandLists` of `list` on a title queue, then the queue's signal; returns once it
/// has landed.
fn run(list: &GuestObject) {
    let queue = title_queue(DIRECT);
    let fence = title_fence(0);
    submit(&queue, list);
    signal(&queue, &fence, 1);
    let deadline = Instant::now() + Duration::from_secs(10);
    while crate::fence::value(fence.0) < 1 {
        assert!(Instant::now() < deadline, "the title's list never landed");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// `len` bytes of the positions' pool at `at`, read back.
fn pool_bytes(ready: &Ready, at: u64, len: u64) -> Vec<u8> {
    let h = host().unwrap();
    let (out, data) = h.shared_buffer(crate::hostmem::Pool::RayTracing, len).unwrap();
    let l = h.new_list().unwrap();
    // SAFETY: an open list; both buffers live through the wait.
    unsafe { l.list.CopyBufferRegion(&out, 0, &ready.copies._pool, at, len) };
    l.close();
    h.execute(&[&l]);
    // SAFETY: the mapping of `len` bytes, written by the landed copy.
    unsafe { std::slice::from_raw_parts(data, len as usize).to_vec() }
}

fn dwords(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// The pool range of the structure at `dest` (its copy of positions, or a top level's instance
/// array).
fn range_of(dest: u64) -> (u64, u64) {
    let m = map_read();
    let s = m.as_ref().and_then(|m| m.get(&dest)).expect("a host structure at the destination");
    let r = s.range.as_ref().expect("a range of the pool");
    (r.at, r.len)
}

/// Risk 3 of the frame-mixing audit: a geometry's 3x4 transform is taken from title memory
/// when the title records the build (`geometry`, `place_transforms`), while the vertices are
/// taken when the list is submitted (the host copy's refresh). On the console the GPU reads
/// both when the build runs. A title that writes the transform after recording the build and
/// before `ExecuteCommandLists` (as it may: nothing has run) gets a structure of this
/// submission's vertices under the previous transform.
///
/// The build's inputs are seen in its copy of positions (`write_copies`: the same
/// `Transform3x4` the build reads, applied to the same vertices).
#[test]
#[ignore = "requires D3D12 ray-tracing tier 1.1"]
fn build_takes_the_transform_title_memory_holds_at_submission() {
    let ready = ready_for_test();
    let mut t = Title::new();
    let (vb, transform, geometry, call) = (0x1000, 0x2000, 0x3000, 0x4000);
    for (i, v) in [[0f32, 0., 0.], [1., 0., 0.], [0., 1., 0.]].iter().enumerate() {
        t.put(vb + i * 12, *v);
    }
    t.buffer(vb, 36);
    let moved = |x: f32| [1f32, 0., 0., x, 0., 1., 0., 0., 0., 0., 1., 0.];
    t.put(transform, moved(10.0));
    t.triangle(geometry, t.at(vb), t.at(transform));
    let dest = block(BLOCK, |_| 0);
    assert_ne!(dest, 0, "no block of structure memory");
    t.build(call, dest, false, 1, t.at(geometry), t.scratch as u64);

    let list = title_list(DIRECT);
    built(list.0 as usize, 1, t.at(call) as *const u8);
    // The title moves the object after recording the build, before submitting the list.
    t.put(transform, moved(20.0));
    run(&list);

    let (at, len) = range_of(dest);
    let copy = pool_bytes(ready, at, len);
    let header = dwords(&copy[..12]);
    assert_eq!(header, [1, 0, 1], "one geometry of one triangle");
    let x: Vec<f32> = copy[12..48].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).step_by(3).collect();
    assert_eq!(
        x,
        [20.0, 21.0, 20.0],
        "the structure was built under the transform title memory held when its build was recorded \
         (x offset 10), not the one it held when the list was submitted (x offset 20)"
    );
}

/// Risk 4 of the frame-mixing audit: a batched build call that holds a bottom level and a top
/// level naming it. `record_jobs` records all the call's builds back to back with no barrier
/// between them (the top level's build may read the bottom level while it is being built:
/// not deterministic, so not what this checks), and it makes the top level's instance table
/// (`live`) before any of the call's builds is entered in the map: a bottom level first built
/// in the same call is not in the table, so the top level's instance names no host structure
/// (mask 0, no copy of positions) though the bottom level is built ahead of it on the card.
/// Deterministic: the instance array (one dword an instance, the pool offset of the bottom
/// level's copy) holds [`NONE`].
#[test]
#[ignore = "requires D3D12 ray-tracing tier 1.1"]
fn a_top_level_sees_the_bottom_level_built_before_it_in_the_same_call() {
    let ready = ready_for_test();
    let mut t = Title::new();
    let (vb, geometry, instances, call) = (0x1000, 0x3000, 0x5000, 0x6000);
    for (i, v) in [[0f32, 0., 0.], [1., 0., 0.], [0., 1., 0.]].iter().enumerate() {
        t.put(vb + i * 12, *v);
    }
    t.buffer(vb, 36);
    t.triangle(geometry, t.at(vb), 0);
    let bottom = block(BLOCK, |_| 0);
    let top = block(BLOCK, |_| 0);
    assert!(bottom != 0 && top != 0, "no block of structure memory");
    // One instance of the bottom level: identity transform, id 0, mask 0xFF.
    for (i, w) in [1f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.].iter().enumerate() {
        t.put(instances + i * 4, *w);
    }
    t.put(instances + 48, 0xFF00_0000u32);
    t.put(instances + 52, 0u32);
    t.put(instances + 56, bottom);
    t.buffer(instances, 64);
    // The bottom level, then the top level, in one call; each its own scratch range.
    t.build(call, bottom, false, 1, t.at(geometry), t.scratch as u64);
    t.build(call + 80, top, true, 1, t.at(instances), (t.scratch + (SCRATCH / 2)) as u64);

    let list = title_list(DIRECT);
    built(list.0 as usize, 2, t.at(call) as *const u8);
    run(&list);

    let (bottom_copy, _) = range_of(bottom);
    let (at, _) = range_of(top);
    let array = dwords(&pool_bytes(ready, at, 4));
    assert_eq!(
        array[0],
        bottom_copy as u32,
        "the top level's instance names no host structure (array entry {:#x}, NONE is {NONE:#x}): its instance \
         table was made before the bottom level of the same call was recorded",
        array[0]
    );
}
