//! Frame-mixing repros: title work that runs before or with the work the
//! title ordered it behind. Device-backed (`--ignored`), on the card.

use std::mem::transmute;
use std::ptr::null;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::sleep;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
};

use super::{
    ALLOCATOR_IIDS, LIST_FUNCTIONS, LIST_IIDS, List, NEWER_LIST_FUNCTIONS, Object, PAGEABLE_IIDS,
    S_OK, This, Written, close, create_allocator, defer_write, new_list,
};
use crate::host::host;
use crate::host::wait_test_support::{QueueGate, adapter_name, queue_state};
use crate::queue::{Releaser, release_held};
use crate::queues::{COMPUTE, GRAPHICS, for_kind};

pub(crate) const DIRECT: u32 = D3D12_COMMAND_LIST_TYPE_DIRECT.0 as u32;
pub(crate) const COMPUTE_KIND: u32 = D3D12_COMMAND_LIST_TYPE_COMPUTE.0 as u32;
const TIMEOUT: Duration = Duration::from_secs(5);

/// A title object of ours (queue, list, fence), released at its drop.
pub(crate) struct GuestObject(pub(crate) This);

impl GuestObject {
    pub(crate) fn slot(&self, index: usize) -> *const () {
        // SAFETY: a live object of ours; the tests name slots of its table.
        unsafe { *(*self.0).table().add(index) }
    }
}

impl Drop for GuestObject {
    fn drop(&mut self) {
        let release: extern "system" fn(This) -> u32 = unsafe { transmute(self.slot(2)) };
        release(self.0);
    }
}

pub(crate) fn title_queue(kind: u32) -> GuestObject {
    let desc = D3D12_COMMAND_QUEUE_DESC {
        Type: if kind == COMPUTE_KIND { D3D12_COMMAND_LIST_TYPE_COMPUTE } else { D3D12_COMMAND_LIST_TYPE_DIRECT },
        ..Default::default()
    };
    let mut result = null();
    assert_eq!(crate::queue::create(null(), (&raw const desc).cast(), &PAGEABLE_IIDS[0], &mut result), S_OK);
    GuestObject(result)
}

pub(crate) fn title_list(kind: u32) -> GuestObject {
    let mut allocator = null();
    assert_eq!(create_allocator(null(), kind, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
    let allocator = GuestObject(allocator);
    let mut result = null();
    assert_eq!(new_list(kind, allocator.0, null(), &LIST_IIDS[0], &mut result), S_OK);
    // The older table, whatever the title profile says (as `wait_tests`).
    unsafe {
        (*result.cast_mut().cast::<List>()).object =
            Object::new(if crate::device::newer() { &NEWER_LIST_FUNCTIONS } else { &LIST_FUNCTIONS });
    }
    crate::object::add_ref(result);
    assert!(super::host_list(result).is_some());
    GuestObject(result)
}

pub(crate) fn title_fence(initial: u64) -> GuestObject {
    let mut out: This = null();
    assert_eq!(crate::fence::create(null(), initial, 0, &crate::fence::FENCE_IIDS[0], &mut out), S_OK);
    GuestObject(out)
}

/// The queue slot of `older` (the 2020-era table), in the table the queue has.
fn queue_slot(older: usize) -> usize {
    if crate::device::newer() && older >= 14 { older + 2 } else { older }
}

/// `ExecuteCommandLists` of one list, closed here.
pub(crate) fn submit(queue: &GuestObject, list: &GuestObject) {
    assert_eq!(close(list.0), S_OK);
    let execute: extern "system" fn(This, u32, *const This) = unsafe { transmute(queue.slot(10)) };
    execute(queue.0, 1, &list.0);
}

pub(crate) fn signal(queue: &GuestObject, fence: &GuestObject, value: u64) {
    let f: extern "system" fn(This, This, u64) -> i32 = unsafe { transmute(queue.slot(queue_slot(14))) };
    assert_eq!(f(queue.0, fence.0, value), S_OK);
}

pub(crate) fn wait(queue: &GuestObject, fence: &GuestObject, value: u64) {
    let f: extern "system" fn(This, This, u64) -> i32 = unsafe { transmute(queue.slot(queue_slot(15))) };
    assert_eq!(f(queue.0, fence.0, value), S_OK);
}

/// A counter in title memory that a list's bottom-of-pipe write adds one to.
struct Counter(AtomicU64);

impl Counter {
    fn after(&'static self, list: &GuestObject) {
        static ONE: u64 = 1;
        defer_write(list.0, self.0.as_ptr() as u64, Written::Add((&raw const ONE) as usize), 8);
    }

    fn get(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }
}

/// Risk 2 of the frame-mixing audit: at a present the layer runs what a
/// queue still holds behind an unmet *fence* wait (`queue.rs`
/// `release_held_at_present`, `drain_held_with(all)`). For a memory-value
/// wait the forced part is put behind every flight in the air
/// (`latest_fences`, 95018c3); for a fence wait it is put behind nothing
/// (`Held::Wait(..) => {}`). So a consumer forced past its wait runs on the
/// graphics queue while the producer whose signal it waits for is still
/// running on the compute queue: it reads what the producer has not written
/// yet (the frame before's bytes).
///
/// Producer: a compute list, the compute host queue held shut by a gate so
/// it stays in the air, then `Signal(fence, 1)` (set when it lands).
/// Consumer: `Wait(fence, 1)` and a graphics list. The present's forced pass
/// must still keep the consumer behind the producer on the card.
#[test]
#[ignore = "requires a D3D12 adapter with two host queues"]
fn forced_fence_wait_at_present_stays_behind_the_producer() {
    static PRODUCED: Counter = Counter(AtomicU64::new(0));
    static CONSUMED: Counter = Counter(AtomicU64::new(0));
    let host = host().expect("a D3D12 device");
    println!("D3D12 adapter: {}", adapter_name(host));
    assert_eq!(for_kind(COMPUTE_KIND), COMPUTE, "test requires separate host queues");

    let producer = title_queue(COMPUTE_KIND);
    let consumer = title_queue(DIRECT);
    let fence = title_fence(0);

    // The producer goes to the card and stays there.
    let gate = QueueGate::new(host, COMPUTE, TIMEOUT);
    let compute_before = queue_state(host, COMPUTE).signalled;
    let producer_list = title_list(COMPUTE_KIND);
    PRODUCED.after(&producer_list);
    submit(&producer, &producer_list);
    signal(&producer, &fence, 1);
    let deadline = Instant::now() + TIMEOUT;
    while queue_state(host, COMPUTE).signalled == compute_before && Instant::now() < deadline {
        sleep(Duration::from_millis(1));
    }
    let producer_fence = queue_state(host, COMPUTE).signalled;
    assert!(producer_fence > compute_before, "the producer was not sent to the card");
    assert_eq!(crate::fence::value(fence.0), 0, "the title fence was set before the producer ran");

    // The consumer waits for the producer's signal: held.
    let graphics_before = queue_state(host, GRAPHICS).signalled;
    wait(&consumer, &fence, 1);
    let consumer_list = title_list(DIRECT);
    CONSUMED.after(&consumer_list);
    submit(&consumer, &consumer_list);
    release_held(false, Releaser::Queue);
    assert_eq!(queue_state(host, GRAPHICS).signalled, graphics_before, "the consumer was not held");

    // The present: its normal pass moves nothing, its forced pass runs the consumer.
    release_held(false, Releaser::Present);
    release_held(true, Releaser::Present);
    println!("held after the present: {:?}", crate::queue::held_report());
    // The forced part goes to the card through the submitting thread.
    let deadline = Instant::now() + Duration::from_secs(1);
    while queue_state(host, GRAPHICS).signalled == graphics_before && Instant::now() < deadline {
        sleep(Duration::from_millis(1));
    }
    let graphics = queue_state(host, GRAPHICS);
    let sent = graphics.signalled > graphics_before;

    // Give the card time to run the consumer if nothing holds it.
    let deadline = Instant::now() + Duration::from_millis(500);
    while sent && queue_state(host, GRAPHICS).completed < graphics.signalled && Instant::now() < deadline {
        sleep(Duration::from_millis(1));
    }
    let graphics = queue_state(host, GRAPHICS);
    let compute = queue_state(host, COMPUTE);
    println!("sent {sent}, graphics {graphics:?}, compute {compute:?}, producer's value {producer_fence}");
    assert!(gate.is_closed(), "the gate timed out during the test");
    let ran_first = sent && graphics.completed >= graphics.signalled && compute.completed < producer_fence;
    // Kept on the CPU until the producer lands is ordered too.
    let ordered = !sent || graphics.waited_for_other >= producer_fence;
    drop(gate);
    let deadline = Instant::now() + TIMEOUT;
    while (CONSUMED.get() == 0 || PRODUCED.get() == 0) && Instant::now() < deadline {
        release_held(false, Releaser::Queue);
        sleep(Duration::from_millis(1));
    }
    assert!(
        ordered && !ran_first,
        "the consumer forced past its unmet fence wait at a present is not behind the producer in the air: \
         graphics queue waited for compute value {} (the producer's is {producer_fence}); consumer finished on the card \
         ({} of {}) while the producer had not ({} of {producer_fence})",
        graphics.waited_for_other,
        graphics.completed,
        graphics.signalled,
        compute.completed,
    );
}
