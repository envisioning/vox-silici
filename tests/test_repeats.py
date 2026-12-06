"""Repeated calls per cell and the within-model noise floor (issue #3). Mock models only."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from voxsilici.analysis import NOISE_SPLIT_FACTOR, split_status
from voxsilici.models import load_population, load_study, parse_repeats, study_from_data
from voxsilici.runner import run_study

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "voxsilici" / "examples"
MOCKS = ["mock:gemini", "mock:claude", "mock:gpt"]


def _read(run_dir: Path) -> tuple[dict, list[dict]]:
    analysis = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    return analysis, records


class RepeatsParsing(unittest.TestCase):
    def test_parse_repeats(self) -> None:
        self.assertEqual(parse_repeats(None), 1)
        self.assertEqual(parse_repeats(3), 3)
        with self.assertRaises(ValueError):
            parse_repeats(0)
        with self.assertRaises(ValueError):
            parse_repeats("many")

    def test_opinion_and_feed_studies_read_repeats(self) -> None:
        opinion = study_from_data({"question": "Q?", "population": "us_broad_6", "repeats": 4})
        self.assertEqual(opinion.repeats, 4)
        feed = load_study(EXAMPLES / "studies" / "feed_example.toml")
        self.assertEqual(feed.repeats, 1)

    def test_split_status(self) -> None:
        self.assertEqual(split_status(0.5, 0.1, 3), "beyond_noise")
        self.assertEqual(split_status(0.5, 0.5 / NOISE_SPLIT_FACTOR, 3), "within_noise")
        self.assertEqual(split_status(0.5, 0.1, 1), "single_model")


class OpinionRepeats(unittest.TestCase):
    def setUp(self) -> None:
        self.study = load_study(EXAMPLES / "studies" / "remote_work_benchmark.toml")
        self.pop = load_population(EXAMPLES / "populations" / "us_broad_6.toml")

    def test_single_call_run_has_no_repeat_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = run_study(self.study, self.pop, Path(tmp), model_overrides=MOCKS, quiet=True)
            analysis, records = _read(run_dir)
        self.assertNotIn("repeats", analysis)
        self.assertTrue(all("repeat" not in r for r in records))
        fr = analysis["framings"][0]
        self.assertNotIn("noise_floor", fr["headline"])
        for sub in fr["subgroups"]:
            self.assertNotIn("noise_floor", sub["convergence"])
            for cell in sub["by_model"].values():
                self.assertNotIn("within", cell)

    def test_three_repeats_measure_a_noise_floor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = run_study(self.study, self.pop, Path(tmp), model_overrides=MOCKS, quiet=True, repeats=3)
            analysis, records = _read(run_dir)
            raw = sorted(p.name for p in (run_dir / "raw").iterdir())
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

        cells = len(self.study.framings) * len(self.pop.subgroups) * len(MOCKS)
        self.assertEqual(analysis["repeats"], 3)
        self.assertEqual(manifest["repeats"], 3)
        self.assertEqual(analysis["execution"]["total_calls"], cells * 3)
        self.assertEqual(sorted({r["repeat"] for r in records}), [1, 2, 3])
        self.assertEqual(len(raw), cells * 3)
        self.assertTrue(all("__r" in name for name in raw))

        fr = analysis["framings"][0]
        noise = fr["headline"]["noise_floor"]
        self.assertEqual(sorted(noise["by_model"]), sorted(MOCKS))
        for v in noise["by_model"].values():
            self.assertEqual(v["repeats"], 3)
            self.assertGreater(v["score_spread"], 0.0)
        for sub in fr["subgroups"]:
            nf = sub["convergence"]["noise_floor"]
            self.assertEqual(nf["models_measured"], 3)
            self.assertIn(nf["split_status"], ("beyond_noise", "within_noise"))
            for cell in sub["by_model"].values():
                self.assertEqual(cell["repeats"], 3)
                self.assertEqual(len(cell["repeat_scores"]), 3)
                self.assertAlmostEqual(sum(cell["distribution"].values()), 100.0, places=1)
                self.assertGreaterEqual(cell["mean_score"], min(cell["repeat_scores"]) - 1e-6)
                self.assertLessEqual(cell["mean_score"], max(cell["repeat_scores"]) + 1e-6)

    def test_report_shows_the_noise_floor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = run_study(self.study, self.pop, Path(tmp), model_overrides=MOCKS, quiet=True, repeats=2)
            html = (run_dir / "report.html").read_text(encoding="utf-8")
        self.assertIn("noise_floor", html)
        self.assertIn("noiseFloor", html)


class FeedRepeats(unittest.TestCase):
    def test_feed_repeats_average_and_noise(self) -> None:
        study = load_study(EXAMPLES / "studies" / "feed_example.toml")
        pop = load_population(EXAMPLES / "populations" / "x_ai_builders.toml")
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = run_study(study, pop, Path(tmp), model_overrides=MOCKS[:2], quiet=True, repeats=2)
            analysis, records = _read(run_dir)
        self.assertEqual(analysis["repeats"], 2)
        self.assertEqual(sorted({r["repeat"] for r in records}), [1, 2])
        for v in analysis["feed"]["variants"]:
            nf = v["convergence"]["noise_floor"]
            self.assertIn(nf["split_status"], ("beyond_noise", "within_noise"))
            for sub in v["subgroups"]:
                for cell in sub["by_model"].values():
                    self.assertEqual(cell["repeats"], 2)
                    self.assertIn("within_spread_pp", cell)


if __name__ == "__main__":
    unittest.main()
