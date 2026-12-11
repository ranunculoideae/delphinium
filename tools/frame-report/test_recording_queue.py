import unittest

from recording_queue import Job, consumer_finish, load_batches, phase_gains, replay


class RecordingQueueTests(unittest.TestCase):
    def test_only_published_jobs_can_bypass_the_head(self):
        jobs = [Job(0, 0, 0, 2, 0), Job(1, 0, 2, 3, 0),
                Job(2, 0, 3, 5, 0), Job(3, 4, 5, 10, 0)]
        self.assertEqual(replay(jobs, {}, 0), [2, 3, 5, 10])
        self.assertEqual(replay(jobs, {2: 2, 3: 5}, 1), [2, 5, 5, 10])
        self.assertEqual(replay(jobs, {2: 2, 3: 5}, 0, True), [2, 3, 5, 10])

    def test_promotion_runs_once_and_preserves_submission_order(self):
        jobs = [Job(k, 0, i, i + 1, 0) for i, k in enumerate([1, 9, 1, 9])]
        self.assertEqual(replay(jobs, {9: 10}, 0, True), [2, 2, 3, 4])

    def test_ordered_consumer_only_waits_when_it_runs_dry(self):
        self.assertEqual(consumer_finish([2, 2, 10], 6), 12)
        self.assertEqual(consumer_finish([2, 4, 6], 6), 8)

    def test_gpu_service_time_changes_which_recording_job_limits_completion(self):
        jobs = [Job(65, 0, 0, 5, 0), Job(1, 0, 0, 10, 1)]
        self.assertEqual(phase_gains(jobs, 2), {65: 0, 1: 2})
        self.assertEqual(phase_gains(jobs, 20), {65: 1, 1: 0})

    def test_capture_is_well_formed(self):
        batches = list(load_batches())
        self.assertEqual(len(batches), 64)
        for jobs in batches:
            self.assertEqual(jobs[0].release, 0)
            self.assertEqual({j.worker for j in jobs}, set(range(5)))
            self.assertTrue(all(a.release <= b.release for a, b in zip(jobs, jobs[1:])))
            self.assertTrue(all(j.release <= j.start <= j.finish for j in jobs))
            for worker in range(5):
                ordered = sorted((j for j in jobs if j.worker == worker), key=lambda j: j.start)
                self.assertTrue(all(a.finish <= b.start for a, b in zip(ordered, ordered[1:])))


if __name__ == "__main__":
    unittest.main()
