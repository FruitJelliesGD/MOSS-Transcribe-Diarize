from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

from moss_transcribe_diarize.app.jobs import estimate_remaining_seconds


def make_job(status: str, progress: float, elapsed_sec: float | None = 10.0, updated_at: float = 100.0):
    return SimpleNamespace(
        status=status,
        progress=progress,
        elapsed_sec=elapsed_sec,
        updated_at=updated_at,
    )


class RemainingTimeEstimateTest(unittest.TestCase):
    def test_extrapolates_from_progress_and_elapsed_time(self):
        job = make_job("transcribing", 0.5)
        self.assertAlmostEqual(estimate_remaining_seconds(job, now=100.0), 10.0)

    def test_includes_time_since_last_reported_update(self):
        job = make_job("transcribing", 0.5)
        self.assertAlmostEqual(estimate_remaining_seconds(job, now=102.0), 12.0)

    def test_waits_for_meaningful_transcription_progress(self):
        self.assertIsNone(estimate_remaining_seconds(make_job("transcribing", 0.05), now=100.0))
        self.assertIsNone(estimate_remaining_seconds(make_job("transcribing", 0.10), now=100.0))
        self.assertAlmostEqual(
            estimate_remaining_seconds(make_job("transcribing", 0.11), now=100.0),
            10.0 * 0.89 / 0.11,
        )

    def test_estimates_late_pipeline_stages(self):
        self.assertIsNotNone(estimate_remaining_seconds(make_job("merging", 0.81), now=100.0))
        self.assertAlmostEqual(
            estimate_remaining_seconds(make_job("postprocessing", 0.88), now=100.0),
            10.0 * 0.12 / 0.88,
        )

    def test_stages_without_reliable_progress_do_not_guess(self):
        for status, progress in (
            ("queued", 0.0),
            ("loading_model", 0.05),
            ("preparing_audio", 0.01),
            ("rendering", 0.97),
            ("waiting_review", 0.95),
            ("done", 1.0),
        ):
            with self.subTest(status=status):
                self.assertIsNone(estimate_remaining_seconds(make_job(status, progress), now=100.0))

    def test_rejects_missing_or_invalid_timing_inputs(self):
        self.assertIsNone(estimate_remaining_seconds(make_job("transcribing", 0.5, None), now=100.0))
        self.assertIsNone(estimate_remaining_seconds(make_job("transcribing", 0.5, 0.0), now=100.0))
        self.assertIsNone(estimate_remaining_seconds(make_job("transcribing", math.nan), now=100.0))
        self.assertIsNone(estimate_remaining_seconds(make_job("transcribing", 0.5, -1.0), now=100.0))
        self.assertIsNone(estimate_remaining_seconds(make_job("transcribing", 0.5, math.inf), now=100.0))

    def test_current_time_is_never_earlier_than_last_update(self):
        job = make_job("transcribing", 0.5, updated_at=200.0)
        self.assertAlmostEqual(estimate_remaining_seconds(job, now=100.0), 10.0)

    def test_complete_progress_has_no_remaining_time(self):
        self.assertEqual(estimate_remaining_seconds(make_job("postprocessing", 1.0), now=100.0), 0.0)


if __name__ == "__main__":
    unittest.main()
