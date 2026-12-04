"""Tests for rate studies (kind = "rate") with mock models only."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from voxsilici.models import RateStudy, load_study, rate_study_from_data, validate_and_normalize_rate_response
from voxsilici.rate import analyze_rate_run
from voxsilici.runner import run_study

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "voxsilici" / "examples" / "studies" / "rate_example.toml"


class RateStudyTests(unittest.TestCase):
    def test_example_loads(self) -> None:
        study = load_study(EXAMPLE)
        self.assertIsInstance(study, RateStudy)
        self.assertEqual(study.plot, ["approachable", "fast"])

    def test_rejects_unknown_plot_axis(self) -> None:
        with self.assertRaises(ValueError):
            rate_study_from_data({"kind": "rate", "axes": [{"id": "a"}], "items": [{"name": "x"}], "plot": ["b"]})

    def test_validator_clamps_and_requires_axes(self) -> None:
        out = validate_and_normalize_rate_response(
            {"scores": {"a": 12, "b": -1}, "rationales": {}, "familiarity": "High", "uncertainty_note": ""}, ["a", "b"]
        )
        self.assertEqual(out["scores"], {"a": 10.0, "b": 0.0})
        self.assertEqual(out["familiarity"], "high")
        with self.assertRaises(ValueError):
            validate_and_normalize_rate_response({"scores": {"a": 1}, "familiarity": "high"}, ["a", "b"])

    def test_mock_run_end_to_end(self) -> None:
        study = load_study(EXAMPLE)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = run_study(study, None, Path(tmp), model_overrides=["mock:claude", "mock:gemini"], quiet=True)
            analysis = json.loads((run_dir / "analysis.json").read_text())
            self.assertEqual(analysis["kind"], "rate")
            self.assertEqual(analysis["execution"]["failed"], 0)
            first = analysis["rate"]["items"][0]
            self.assertEqual(first["models_answered"], 2)
            self.assertIn(first["axes"]["fast"]["tier"], ("agree", "mixed", "split"))
            self.assertIn("<html", (run_dir / "report.html").read_text())

    def test_familiarity_none_is_left_out(self) -> None:
        manifest = {
            "run_id": "r", "created_utc": "2026-01-01", "models": [
                {"label": "m1", "provider": "mock", "raw": "mock:m1"}, {"label": "m2", "provider": "mock", "raw": "mock:m2"}],
            "study": {"id": "s", "title": "t", "subject": "app", "axes": [{"id": "a"}], "items": [{"id": "x", "name": "X"}]},
        }
        rec = lambda m, v, f: {"item_id": "x", "model_label": m, "ok": True, "response": {
            "scores": {"a": v}, "rationales": {"a": ""}, "familiarity": f, "uncertainty_note": ""}}
        out = analyze_rate_run(manifest, [rec("m1", 8.0, "high"), rec("m2", 2.0, "none")])
        self.assertEqual(out["rate"]["items"][0]["axes"]["a"]["mean"], 8.0)
        self.assertEqual(out["rate"]["items"][0]["models_counted"], 1)


if __name__ == "__main__":
    unittest.main()
