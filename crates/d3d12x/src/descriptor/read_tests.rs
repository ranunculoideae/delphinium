use std::cell::{Cell, RefCell};
use std::sync::mpsc::{Sender, channel};
use std::time::Duration;

#[derive(Debug, PartialEq)]
enum Step {
    Waiting { spins: u32 },
    Copied,
}

thread_local! {
    static SPINS: Cell<u32> = const { Cell::new(0) };
    static STEPS: RefCell<Option<Sender<(Step, Sender<()>)>>> = const { RefCell::new(None) };
}

// Only the instrumented reader pauses. Dropping the reply lets it continue.
fn pause_at(step: Step) {
    STEPS.with_borrow(|steps| {
        if let Some(steps) = steps {
            let (resume, wait) = channel();
            if steps.send((step, resume)).is_ok() {
                let _ = wait.recv();
            }
        }
    });
}

pub(super) fn spin_loop() {
    std::hint::spin_loop();
    SPINS.set(SPINS.get().saturating_add(1));
}

pub(super) fn before_wait() {
    pause_at(Step::Waiting {
        spins: SPINS.replace(0),
    });
}

pub(super) fn read_words<const N: usize>(handle: u64) -> [u32; N] {
    let words = super::read_words(handle);
    pause_at(Step::Copied);
    words
}

#[test]
fn contended_reader_retries_until_the_record_is_published() {
    #[repr(align(32))]
    struct Slot([u32; 8]);
    let mut slot = Slot([0; 8]);
    let record = &raw mut slot.0;
    let handle = record as u64;
    let first = [1; 8];
    let last = [2; 8];

    std::thread::scope(|scope| {
        let (steps, events) = channel();
        let next = || {
            events
                .recv_timeout(Duration::from_secs(10))
                .expect("reader did not reach checkpoint")
        };
        let writer = super::writing(handle);
        // SAFETY: this aligned slot outlives the reader; it has not started yet.
        unsafe { (*record)[0] = first[0] };
        let reader = scope.spawn(move || {
            STEPS.set(Some(steps));
            super::read_record::<8>(handle)
        });

        let (step, resume) = next();
        assert_eq!(
            step,
            Step::Waiting {
                spins: super::READ_SPINS,
            }
        );
        // SAFETY: the reader is paused before parking. Finish the partial record.
        unsafe { record.write(first) };
        drop(writer);
        drop(resume);

        // Other tests may briefly write a different slot in the same stripe.
        let resume = loop {
            let (step, resume) = next();
            if step == Step::Copied {
                break resume;
            }
        };
        let writer = super::writing(handle);
        // SAFETY: the reader copied the first record and is paused before validation.
        unsafe { record.write(last) };
        drop(writer);
        drop(events);
        drop(resume);
        assert_eq!(reader.join().unwrap(), last);
    });
}

#[test]
fn last_overlapping_writer_releases_all_readers() {
    #[repr(align(32))]
    struct Slot([u32; 8]);
    let slot = Slot([17; 8]);
    let handle = slot.0.as_ptr() as u64;
    std::thread::scope(|scope| {
        let first = super::writing(handle);
        let last = super::writing(handle);
        let (steps, events) = channel();
        let (done, results) = channel();
        for _ in 0..5 {
            let (steps, done) = (steps.clone(), done.clone());
            scope.spawn(move || {
                STEPS.set(Some(steps));
                done.send(super::read_record::<8>(handle)).unwrap();
            });
        }
        for _ in 0..5 {
            let (step, resume) = events.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(matches!(step, Step::Waiting { .. }));
            drop(resume);
        }
        drop(events);
        drop(first);
        assert!(results.try_recv().is_err());
        drop(last);
        for _ in 0..5 {
            assert_eq!(
                results.recv_timeout(Duration::from_secs(5)).unwrap(),
                [17; 8]
            );
        }
    });
    std::hint::black_box(&slot);
}
