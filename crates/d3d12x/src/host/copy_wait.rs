//! Dependencies of the two consumer queues on the copy queue. A global
//! signal covers only the uploads up to that point. Newer uploads retain
//! their own destinations until completed or superseded by a later wait.

pub(super) struct CopySignal {
    value: u64,
    pub(super) global: bool,
    pub(super) shadows: Vec<usize>,
}

#[derive(Default)]
pub(super) struct CopyWaitState {
    pub(super) waited: [u64; 2],
    pending_global: bool,
    pending_shadows: Vec<usize>,
    signals: std::collections::VecDeque<CopySignal>,
}

impl CopyWaitState {
    pub(super) fn note_batch(&mut self, global: bool, shadows: impl IntoIterator<Item = usize>) {
        if global {
            self.pending_global = true;
        }
        if self.pending_global {
            self.pending_shadows.clear();
        } else {
            for ptr in shadows {
                if !self.pending_shadows.contains(&ptr) {
                    self.pending_shadows.push(ptr);
                }
            }
        }
    }

    pub(super) fn record_signal(&mut self, value: u64, completed: u64) {
        let global = std::mem::take(&mut self.pending_global);
        let shadows = std::mem::take(&mut self.pending_shadows);
        self.prune(completed);
        if value > completed {
            self.signals.push_back(CopySignal {
                value,
                global,
                shadows,
            });
        }
    }

    pub(super) fn prune(&mut self, completed: u64) {
        while self.signals.front().is_some_and(|s| s.value <= completed) {
            self.signals.pop_front();
        }
    }

    pub(super) fn wait_target(
        &self,
        queue: usize,
        mut predicate: impl FnMut(&CopySignal) -> bool,
    ) -> u64 {
        let waited = self.waited[queue];
        for sig in self.signals.iter().rev() {
            if sig.value <= waited {
                break;
            }
            if predicate(sig) {
                return sig.value;
            }
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn use_buffer(state: &mut CopyWaitState, queue: usize, key: usize) -> u64 {
        let target = state.wait_target(queue, |s| s.global || s.shadows.contains(&key));
        if target != 0 {
            state.waited[queue] = target;
        }
        target
    }

    #[test]
    fn heap_can_run_before_unrelated_uploads_finish() {
        let mut state = CopyWaitState::default();
        state.note_batch(true, []);
        state.note_batch(false, [1]);
        state.record_signal(10, 0);
        state.note_batch(false, [2, 2, 3]);
        state.record_signal(11, 0);
        assert_eq!(use_buffer(&mut state, 0, 1), 10);
        assert_eq!(use_buffer(&mut state, 0, 1), 0);
        assert_eq!(use_buffer(&mut state, 1, 3), 11);
        assert_eq!(use_buffer(&mut state, 0, 2), 11);
        assert_eq!(use_buffer(&mut state, 1, 1), 0);
    }

    #[test]
    fn completed_prefix_does_not_hide_pending_tail() {
        let mut state = CopyWaitState::default();
        state.note_batch(true, []);
        state.record_signal(1, 0);
        state.note_batch(false, [1]);
        state.record_signal(2, 1);
        assert_eq!(use_buffer(&mut state, 0, 2), 0);
        assert_eq!(use_buffer(&mut state, 0, 1), 2);
        state.prune(2);
        assert_eq!(use_buffer(&mut state, 1, 1), 0);
    }

    #[test]
    fn every_consumer_waits_for_its_latest_write() {
        // Independent queues, advancing fence, whole-batch fallbacks and
        // repeated writes. The oracle stores only the last write per buffer.
        let mut state = CopyWaitState::default();
        let mut needed = [0u64; 8];
        let mut waited = [0u64; 2];
        let mut seed = 0x7233e14a_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as usize
        };
        let mut completed = 0;
        for value in 1..=10000u64 {
            for _ in 0..=next() % 4 {
                let key = next() % 8;
                let global = next() % 13 == 0;
                if global {
                    needed.fill(value);
                } else {
                    needed[key] = value;
                }
                state.note_batch(global, [key]);
            }
            completed = completed.max(value.saturating_sub((next() % 12) as u64));
            state.record_signal(value, completed);
            for _ in 0..=next() % 5 {
                let queue = next() % 2;
                let key = next() % 8;
                let expected = if needed[key] > completed.max(waited[queue]) {
                    waited[queue] = needed[key];
                    needed[key]
                } else {
                    0
                };
                assert_eq!(use_buffer(&mut state, queue, key), expected);
            }
        }
    }
}
