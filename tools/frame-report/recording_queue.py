"""Replay CPU recording on a fixed trace. Run with python recording_queue.py.

Jobs may publish at different times. Only recording order changes. A prefix
can be submitted once every job in it has finished. Worker availability on
entry and individual service times come from the capture. The replay does
not model resource hazards, GPU execution, or changes in CPU contention.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from heapq import heapify, heapreplace
from itertools import accumulate
from math import ceil
from pathlib import Path
from statistics import median


@dataclass(frozen=True)
class Job:
    phase: int
    release: int
    start: int
    finish: int
    worker: int

    @property
    def duration(self):
        return self.finish - self.start


def load_batches():
    trace = Path(__file__).with_name("recording_jobs.trace")
    for line in trace.read_text().splitlines():
        if line and not line.startswith("#"):
            yield [Job(*map(int, item.split(","))) for item in line.split()]


def replay(jobs, history, lookahead, promote_one=False):
    """Prefer costly published work. A single promotion targets the costliest known phase."""
    first = {}
    for job in jobs:
        first[job.worker] = min(first.get(job.worker, job.start), job.start)
    workers = list(first.values())
    heapify(workers)
    pending = list(range(len(jobs)))
    finish = [0] * len(jobs)
    costliest = max(history, key=history.get, default=None)
    promoted = False
    while pending:
        head = pending[0]
        now = max(workers[0], jobs[head].release)
        pick = 0
        for pos in range(1, len(pending)):
            i = pending[pos]
            if jobs[i].release > now or (i > head + lookahead and not promote_one):
                break
            if promote_one:
                if promoted or jobs[head].phase == costliest:
                    break
                if jobs[i].phase == costliest:
                    pick, promoted = pos, True
                    break
                continue
            if history.get(jobs[i].phase, 0) > history.get(jobs[pending[pick]].phase, 0):
                pick = pos
        i = pending.pop(pick)
        finish[i] = now + jobs[i].duration
        heapreplace(workers, finish[i])
    return list(accumulate(finish, max))


def p95(values):
    return sorted(values)[ceil(0.95 * len(values)) - 1]


def consumer_finish(prefix, total_work):
    """One ordered consumer with equal service per job, in microseconds."""
    finish = 0
    for ready in prefix:
        finish = max(finish, ready) + total_work / len(prefix)
    return finish


def phase_gains(jobs, total_work):
    """Time saved when one phase records 20% faster. Other jobs keep their observed times."""
    baseline = consumer_finish([j.finish for j in jobs], total_work)
    gains = {}
    for phase in {j.phase for j in jobs}:
        ready = [j.finish - (j.duration / 5 if j.phase == phase else 0) for j in jobs]
        gains[phase] = baseline - consumer_finish(ready, total_work)
    return gains


def main():
    samples = defaultdict(list)
    consumer_gains = {budget: Counter() for budget in (8000, 16000, 21000, 24000)}
    durations = defaultdict(list)
    last_phases = Counter()
    sensitivity = []
    errors = []
    count = 0
    for jobs in load_batches():
        count += len(jobs)
        for budget, gains in consumer_gains.items():
            gains.update(phase_gains(jobs, budget))
        history = {phase: median(times) for phase, times in durations.items()}
        fifo = replay(jobs, history, 0)
        last = max(jobs, key=lambda job: job.finish)
        last_phases[last.phase] += 1
        errors.append(abs(fifo[-1] - last.finish))
        # Phase 1 was the recurring last finisher in the exploratory capture.
        shorter = [replace(j, finish=j.start + round(j.duration * 0.8)) if j.phase == 1 else j
                   for j in jobs]
        sensitivity.append(replay(shorter, history, 0)[-1])
        for name, limit, one in (("FIFO", 0, False), ("window 3", 3, False),
                                 ("window 7", 7, False), ("one promotion", 0, True)):
            prefix = replay(jobs, history, limit, one) if limit or one else fifo
            delay = max(0, max(end - base for end, base in zip(prefix, fifo)))
            samples[name].append((prefix[-1], delay, *(consumer_finish(prefix, budget)
                                  for budget in (8000, 16000, 24000))))
        # Held out until every policy has replayed this batch.
        for job in jobs:
            durations[job.phase].append(job.duration)
    print(f"{len(errors)} batches, {count} jobs. FIFO absolute batch-finish error "
          f"median {median(errors)/1000:.2f} ms, p95 {p95(errors)/1000:.2f} ms")
    print("policy           record_p50  record_p95  prefix_delay_p95  "
          "consumer_p50_8ms  consumer_p50_16ms  consumer_p50_24ms (ms)")
    for name, rows in samples.items():
        finish, delay, light, medium, heavy = zip(*rows)
        values = (median(finish), p95(finish), p95(delay), median(light), median(medium), median(heavy))
        print(f"{name:15} " + "  ".join(f"{v/1000:10.2f}" for v in values))
    print(f"Phase 1 finished last in {last_phases[1]}/{len(errors)} measured batches. "
          f"Median observed phase duration {median(durations[1])/1000:.2f} ms.")
    print(f"FIFO with 20% less phase 1 service time (modeled): "
          f"record p50 {median(sensitivity)/1000:.2f} ms, p95 {p95(sensitivity)/1000:.2f} ms")
    for budget, gains in consumer_gains.items():
        ranking = ", ".join(f"phase {phase} {gain / len(errors) / 1000:.2f} ms"
                            for phase, gain in gains.most_common(2))
        print(f"{budget / 1000:g} ms GPU work, mean end-to-end saving with 20% faster recording: {ranking}")


if __name__ == "__main__":
    main()
