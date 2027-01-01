import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import diagnostics
import score
from algorithms.base import ContinuousPitchAlgorithm
from context_suite import aggregate, excerpt, measure
from suite_report import validate_grid


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.design = score.Design("identity", ["scene"], ["level"], {
            "identity": [], "level": ["level"], "scene": ["level", "scene"]})
        self.cells = []
        self.add_corpus("A")

    def add_corpus(self, name):
        path = self.root / name
        path.mkdir()
        roles = {"v": "valid", "h": "test", "l": "test"}
        (path / "clips.json").write_text(json.dumps({k: {"role": v} for k, v in roles.items()}))
        renders = {k: {"scene": {"scene": {"stratum": s}}}
                   for k, s in (("l", "light"), ("h", "heavy"))}
        (path / "renders.json").write_text(json.dumps(renders))
        # At theta=0 the validation clip fails. At all higher thresholds it passes.
        # Test performance at theta=0 is deliberately better for the heavy scene.
        miss = score.crashed_clip_stats(1, 1)[0]
        hit = score.sweep_clip_stats([(np.array([100.]), np.array([True]))],
                                     np.array([100.]))[0]
        n = len(score.THRESHOLDS)
        for panel in self.design.scored:
            heavy = [hit] + [miss if panel == "scene" else hit] * (n - 1)
            self.cells.append(dict(
                metadata=dict(dataset_name=name, panel=panel, algorithm_name="X", crashed=False),
                results=dict(clips=list(roles), roles=list(roles.values()), thresholds=score.THRESHOLDS,
                             crashed=[False] * 3, crash_kinds=[None] * 3,
                             stats=[[miss] + [hit] * (n - 1), heavy, [hit] * n])))

    def report(self, corpora=("A",)):
        return diagnostics.summarize(self.cells, self.design, self.root, corpora)

    def test_interval_pairing(self):
        twin = [dict(metadata=dict(c["metadata"], algorithm_name="Y"), results=c["results"])
                for c in self.cells]
        idx = score.index_cells(self.cells + twin)
        result = diagnostics.bootstrap(idx, ["X","Y"], ["A"], self.design, self.root, draws=64)
        self.assertEqual(result["trackers"]["X"], result["trackers"]["Y"])
        for bounds in result["paired"]["X minus Y"].values():
            self.assertEqual(bounds, [0., 0.])

    def test_complete_grid_includes_identity(self):
        with self.assertRaises(ValueError):
            validate_grid(self.cells, self.design, ["X"], ["A"])
        ref = self.cells[0]
        cell = dict(metadata=dict(ref["metadata"], panel="identity"), results=ref["results"])
        validate_grid(self.cells+[cell], self.design, ["X"], ["A"])
        with self.assertRaises(ValueError):
            validate_grid(self.cells+[cell, cell], self.design, ["X"], ["A"])

    def test_deficit(self):
        ref = np.array([100., 100., 100., 100., 100., 0.])
        pred = np.array([100., 105., 200., 150., 0., 100.])
        rows = score.sweep_clip_stats([(pred, pred > 0)], ref)
        loss = diagnostics.loss_breakdown(rows)
        self.assertEqual(loss, dict(missed=10., false_voiced=10., near=20.,
                                    octave=20., other=20., unsupported=0., total=80.))
        empty = diagnostics.loss_breakdown(np.zeros_like(rows))
        self.assertEqual(empty["unsupported"], 100.)
        self.assertEqual(empty["total"], 100.)

    def test_deficit_macro(self):
        x = self.report()["trackers"]["X"]
        self.assertAlmostEqual(x["loss_pp"]["total"], 100*(1-x["pitch_f1"]["50"]))
        self.assertEqual(x["panels"]["level"]["loss_pp"]["total"], 0.)
        self.assertEqual(x["corpora"]["A"]["pitch_f1"], x["pitch_f1"])

    def test_fixed_threshold_and_matched_clips(self):
        result = self.report()
        x = result["trackers"]["X"]
        self.assertEqual(x["theta"], .025)
        self.assertEqual(result["test_clips"]["heavy"], {"A": 1})
        self.assertEqual(x["scene"]["heavy"], dict(off=1., on=0., delta=-1.))
        self.assertEqual(x["scene"]["light"]["delta"], 0.)
        self.assertNotIn("moderate", x["scene"])
        self.assertAlmostEqual(x["pitch_f1"]["50"], (1 + 2/3) / 2)

    def test_equal_corpus_weight_and_headline_parity(self):
        self.add_corpus("B")
        for c in self.cells[2:]:
            c["results"]["stats"][1:] = [score.crashed_clip_stats(100, 100)] * 2
        x = self.report(("A", "B"))["trackers"]["X"]
        identities = [dict(metadata=dict(c["metadata"], panel="identity"), results=c["results"])
                      for c in self.cells if c["metadata"]["panel"] == "level"]
        expected = score.score_all(self.cells + identities, self.design, n_boot=8)["algos"]["X"]
        self.assertAlmostEqual(x["pitch_f1"]["50"], expected["score"])
        self.assertEqual(x["scene"]["heavy"]["off"], .5)

    def test_pitch_errors_misses_false_alarms_and_untrusted_labels(self):
        ref = np.array([100., 100., 100., 0., 100.])
        pred = np.array([100., 101., 0., 100., 100.])
        rows = score.sweep_clip_stats([(pred, pred > 0)], ref, [1, 1, 1, 1, 0])
        # Two voiced matches, one missed note, one false alarm. 101 Hz is ~17 cents high.
        for c, expected in zip(score.LADDER_CENTS, [1/3, 2/3, 2/3, 2/3]):
            self.assertAlmostEqual(diagnostics.tolerance_f1(rows, c)[0], expected)
        self.assertEqual(diagnostics.tolerance_f1(np.zeros(len(score.STAT_COLS)), 10), 0.)

    def test_crashed_cell_skips_tracker(self):
        self.cells[1]["metadata"]["crashed"] = True
        self.assertIn("X", self.report()["skipped"])

    def test_threshold_grid_is_checked(self):
        self.cells[1]["results"]["thresholds"] = score.THRESHOLDS[::-1]
        with self.assertRaisesRegex(ValueError, "thresholds"):
            self.report()

    def test_duplicate_cell_is_rejected(self):
        self.cells.append(self.cells[0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.report()

    def test_no_calibration_clips_skips_tracker(self):
        path = self.root / "A/clips.json"
        clips = json.loads(path.read_text())
        clips["v"]["role"] = "test"
        path.write_text(json.dumps(clips))
        path = self.root / "A/renders.json"
        renders = json.loads(path.read_text())
        renders["v"] = renders["h"]
        path.write_text(json.dumps(renders))
        for c in self.cells:
            c["results"]["roles"][0] = "test"
        self.assertEqual(self.report()["skipped"]["X"], "no calibration data")

    def test_incomplete_tracker_is_skipped(self):
        self.cells.pop()
        self.assertIn("X", self.report()["skipped"])

    def test_scene_membership_must_match_across_panels(self):
        path = self.root / "A/renders.json"
        renders = json.loads(path.read_text())
        renders["h"]["scene_room"] = renders["l"]["scene"]
        path.write_text(json.dumps(renders))
        with self.assertRaisesRegex(ValueError, "inconsistent scene"):
            diagnostics.read_groups(self.root, "A", [("level", "scene"), ("room", "scene_room")])

    def test_mismatched_metadata_is_rejected(self):
        self.cells[0]["results"]["roles"][0] = "test"
        with self.assertRaisesRegex(ValueError, "roles"):
            self.report()

    def test_reordered_test_clips_are_rejected(self):
        self.cells[1]["results"]["clips"] = ["v", "l", "h"]
        with self.assertRaisesRegex(ValueError, "different order"):
            self.report()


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
