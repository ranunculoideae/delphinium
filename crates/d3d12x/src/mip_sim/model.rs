//! Count only live allocations observed at least once in this F9 session.
//! The ring stores bytes by last bind. Each allocation contributes to at
//! most one bucket, even when several views refer to the same texture.
use std::collections::HashMap;

pub(crate) const WINDOWS: [usize; 5] = [1, 2, 4, 8, 16];
const N: usize = 16;

#[derive(Default, Copy, Clone, Debug, PartialEq)]
pub(crate) struct Sample {
    pub cold: u64,
    pub reload: u64,
    pub misses: u64,
    pub peak: u64,
}

#[derive(Default)]
pub(crate) struct Model {
    live: HashMap<usize, (u64, Option<usize>)>,
    pub total: u64,
    pub seen: u64,
    frame: usize,
    recent: [u64; N],
    pub samples: [Sample; 5],
    burst: [u64; 5],
}

impl Model {
    pub fn create(&mut self, id: usize, bytes: u64) {
        self.live.insert(id, (bytes, None));
        self.total += bytes;
    }

    pub fn remove(&mut self, id: usize) {
        let Some((bytes, last)) = self.live.remove(&id) else {
            return;
        };
        self.total -= bytes;
        if let Some(last) = last {
            self.seen -= bytes;
            if self.frame - last < N {
                self.recent[last % N] -= bytes;
            }
        }
    }

    pub fn reset(&mut self) {
        for (_, last) in self.live.values_mut() {
            *last = None;
        }
        *self = Self {
            live: std::mem::take(&mut self.live),
            total: self.total,
            ..Self::default()
        };
    }

    pub fn bind(&mut self, id: usize) {
        let Some((bytes, last)) = self.live.get_mut(&id) else {
            return;
        };
        if let Some(last) = last.replace(self.frame) {
            let gap = self.frame - last;
            if gap == 0 {
                return;
            }
            if gap < N {
                self.recent[last % N] -= *bytes;
            }
            // Two consecutive frames have zero complete idle frames between them.
            for (i, window) in WINDOWS.into_iter().enumerate() {
                if gap <= window {
                    break;
                }
                self.burst[i] += *bytes;
                self.samples[i].misses += 1;
            }
        } else {
            self.seen += *bytes;
        }
        self.recent[self.frame % N] += *bytes;
    }

    pub fn finish(&mut self) {
        let mut resident = 0;
        let mut age = 0;
        for (i, window) in WINDOWS.into_iter().enumerate() {
            while age < window {
                resident += self.recent[(self.frame + N - age) % N];
                age += 1;
            }
            let sample = &mut self.samples[i];
            sample.cold += self.seen - resident;
            sample.reload += self.burst[i];
            sample.peak = sample.peak.max(std::mem::take(&mut self.burst[i]));
        }
        self.frame += 1;
        self.recent[self.frame % N] = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundaries_bursts_and_lifetimes() {
        for idle in 0..=35 {
            let mut m = Model::default();
            for id in 1..=4 {
                m.create(id, id as u64);
            }
            for id in [1, 2, 1, 3] {
                m.bind(id);
            }
            m.finish();
            for _ in 0..idle {
                m.finish();
            }
            m.remove(3);
            m.create(3, 12);
            for id in [1, 1, 2, 3] {
                m.bind(id);
            }
            m.finish();
            assert_eq!((m.seen, m.total), (15, 19));
            for (s, w) in m.samples.into_iter().zip(WINDOWS) {
                let miss = u64::from(idle >= w);
                assert_eq!(
                    s,
                    Sample {
                        cold: 6 * (idle + 1).saturating_sub(w) as u64,
                        reload: 3 * miss,
                        misses: 2 * miss,
                        peak: 3 * miss,
                    }
                );
            }
            m.reset();
            m.bind(4);
            m.finish();
            assert_eq!((m.seen, m.total), (4, 19));
            assert_eq!(m.samples, [Sample::default(); 5]);
        }
    }
}
