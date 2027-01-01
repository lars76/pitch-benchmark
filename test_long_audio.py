import unittest

import numpy as np

from algorithms.base import ContinuousPitchAlgorithm
from context_suite import aggregate
from long_audio import excerpt, measure


class Clips:
    sample_rate, hop_size = 16000, 256
    fmin, fmax = 65, 1200

    def __len__(self):
        return 2

    def role(self, index):
        return ("valid", "test")[index]

    def key(self, index):
        return str(index)

    def __getitem__(self, index):
        if self.role(index) != "test":
            raise AssertionError("Validation clip used")
        return {"audio": np.ones(64000 + 30, np.float32), "pitch": np.full(250, 220.),
                "trusted": np.ones(250, bool)}


class DropsLastSection(ContinuousPitchAlgorithm):
    def _extract_raw_pitch_and_periodicity(self, audio):
        if len(audio) != 60 * self.sample_rate:
            raise AssertionError("Probe split into short inputs")
        times = self._compute_target_times(len(audio))
        return times, np.full(len(times), 220.), (times < 40).astype(float)


class SensitiveToLevel(DropsLastSection):
    def _extract_raw_pitch_and_periodicity(self, audio):
        times, pitch, voiced = super()._extract_raw_pitch_and_periodicity(audio)
        if np.max(audio) < .5:
            voiced[:] = 1.
        return times, pitch, voiced


class LongInputTests(unittest.TestCase):
    def test_incomplete_context_has_no_partial_mean(self):
        rows = {("X", "A"): measure(Clips(), SensitiveToLevel), ("X", "B"): {"error": "exit -11"}}
        summary = aggregate(rows, ["X"], ["A", "B"])["X"]
        self.assertEqual(summary, {"success": 1, "expected": 2, "failures": {"B": "exit -11"}})

    def test_context_drift_and_step_separate(self):
        rows = {("X", "A"): measure(Clips(), SensitiveToLevel), ("X", "B"): measure(Clips(), DropsLastSection)}
        summary = aggregate(rows, ["X"], ["A", "B"])["X"]
        self.assertEqual(summary["after"]["delta"], -.5)
        self.assertEqual(summary["after"]["disagreement"], .5)
        self.assertEqual(summary["drift"], -.5)

    def test_mismatched_excerpts_are_rejected(self):
        record = measure(Clips(), SensitiveToLevel)
        rows = {("X", "A"): record, ("Y", "A"): dict(record, sources=[("2", 1250)])}
        with self.assertRaises(ValueError):
            aggregate(rows, ["X", "Y"], ["A"])

    def test_alignment_and_levels(self):
        audio, pitch, _, keep, sources = excerpt(Clips())
        self.assertEqual(len(audio), 320000)
        self.assertEqual(len(pitch), 1250)
        self.assertEqual(sources, [("1", 250)] * 5)
        self.assertEqual(keep.sum(), 5 * (250 - 14))
        self.assertAlmostEqual(float(np.max(audio)), .9)

    def test_time_only_failure_is_visible_in_both_runs(self):
        result = measure(Clips(), DropsLastSection)
        self.assertEqual(result["step"]["before"]["pitch_f1"], 1.)
        self.assertEqual(result["step"]["after"]["pitch_f1"], 0.)
        self.assertEqual(result["control"], result["step"])
        self.assertEqual(result["effects"]["after"]["pitch_f1_change"], 0.)

    def test_only_the_loud_middle_affects_the_last_section(self):
        result = measure(Clips(), SensitiveToLevel)
        self.assertEqual(result["effects"]["before"]["pitch_f1_change"], 0.)
        self.assertEqual(result["effects"]["after"]["pitch_f1_change"], -1.)
        self.assertEqual(result["effects"]["after"]["voicing_disagreement"], 1.)
        self.assertEqual(result["control"]["after"]["pitch_f1"], 1.)


if __name__ == "__main__":
    unittest.main()
