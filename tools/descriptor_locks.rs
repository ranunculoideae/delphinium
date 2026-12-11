//! Times the production descriptor lock mapping under five access patterns.
#[allow(dead_code)]
#[path = "../crates/d3d12x/src/descriptor/stripes.rs"]
mod plan;
use std::{
    hint::black_box,
    sync::{
        Barrier, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};
const T: usize = 8;
const N: usize = 65536;
const S: usize = 1 << 20;
fn key(pattern: usize, t: usize, i: usize) -> usize {
    let z = (i as u32)
        .wrapping_mul(0x7feb352d)
        .wrapping_add((t as u32).wrapping_mul(0x846ca68b));
    let r = ((z ^ (z >> 16)).wrapping_mul(0x45d9f3b) >> 12) as usize;
    match pattern {
        0 => t * 65536 + (i & 1023),
        1 => r,
        2 => t * 65536 + ((i & 31) * 8 + t * 64) % 512,
        3 => i & 7,
        4 => {
            if i % 5 == 0 {
                r
            } else {
                t * 65536 + ((i / 64) * 2048 + i % 64) % (65536)
            }
        }
        _ => unreachable!(),
    }
}
fn run(pattern: usize) -> (f64, u64) {
    let pitch = 64 / size_of::<Mutex<()>>();
    let locks: Vec<_> = (0..plan::COUNT * pitch).map(|_| Mutex::new(())).collect();
    let keys: Vec<_> = (0..S).map(|_| AtomicU64::new(0)).collect();
    let ready = Barrier::new(T + 1);
    let start = Barrier::new(T + 1);
    let end = Barrier::new(T + 1);
    let (ms, collisions) = std::thread::scope(|scope| {
        let mut hs = vec![];
        for t in 0..T {
            let seq: Vec<_> = (0..N).map(|i| key(pattern, t, i)).collect();
            let ready = &ready;
            let (start, end, locks, keys) = (&start, &end, &locks, &keys);
            hs.push(scope.spawn(move || {
                let mut misses = 0u64;
                ready.wait();
                start.wait();
                for k in seq.iter().copied() {
                    let ix = plan::index(k as u32);
                    let m = &locks[ix * pitch];
                    let _guard = match m.try_lock() {
                        Ok(g) => g,
                        Err(_) => {
                            misses += 1;
                            m.lock().unwrap()
                        }
                    };
                    let old = keys[k].load(Ordering::Acquire);
                    let mut x = k as u64;
                    for _ in 0..16 {
                        x = x.wrapping_mul(0x2545f4914f6cdd1d).rotate_left(17);
                    }
                    black_box(x);
                    keys[k].store(old + 1, Ordering::Release);
                }
                end.wait();
                misses
            }));
        }
        ready.wait();
        let now = Instant::now();
        start.wait();
        end.wait();
        let ms = now.elapsed().as_secs_f64() * 1000.;
        (ms, hs.into_iter().map(|h| h.join().unwrap()).sum::<u64>())
    });
    assert_eq!(
        keys.iter().map(|v| v.load(Ordering::Relaxed)).sum::<u64>(),
        (N * T) as u64
    );
    (ms, collisions)
}
fn main() {
    println!("round,pattern,elapsed_ms,contended,ops");
    for rep in 0..14 {
        for i in 0..5 {
            let pattern = (i + rep) % 5;
            let (ms, misses) = run(pattern);
            if rep >= 2 {
                println!("{rep},{pattern},{ms:.6},{misses},{}", N * T);
            }
        }
    }
}
