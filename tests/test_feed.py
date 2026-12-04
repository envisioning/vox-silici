"""Tests for the feed-test mode (kind = "feed") with mock models only."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from voxsilici import cli
from voxsilici.adapters import FEED_CONTRACT, invoke_model, parse_model_spec
from voxsilici.analysis import analyze_feed_run, feed_composite
from voxsilici.calibration import evaluate_feed_calibration, export_calibration_dataset
from voxsilici.models import (
    FeedStudy,
    Study,
    feed_study_from_data,
    load_population,
    load_study,
    parse_feed_actuals,
    validate_and_normalize_feed_response,
)
from voxsilici.portfolio import build_portfolio
from voxsilici.runner import run_study

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "voxsilici" / "examples"
EXAMPLE = EXAMPLES / "studies" / "feed_example.toml"
MOCKS = ["mock:gemini", "mock:claude", "mock:gpt"]


class TestFeedStudyParsing(unittest.TestCase):
    def test_example_study_is_feed(self) -> None:
        study = load_study(EXAMPLE)
        self.assertIsInstance(study, FeedStudy)
        assert isinstance(study, FeedStudy)
        self.assertEqual(study.network, "x")
        self.assertEqual([v.id for v in study.variants], ["disagree", "subscriptions", "plain_pitch"])
        self.assertTrue(study.variants[0].media)

    def test_existing_studies_default_to_opinion(self) -> None:
        self.assertIsInstance(load_study(EXAMPLES / "studies" / "remote_work_benchmark.toml"), Study)

    def test_slides_and_validation(self) -> None:
        study = feed_study_from_data(
            {
                "kind": "feed",
                "network": "tiktok",
                "format": "tiktok-slide-3-cta",
                "population": "x_ai_builders",
                "variants": [{"id": "s", "slides": ["One", "Two", "Three"]}],
            }
        )
        self.assertEqual(study.variants[0].text, "One / Two / Three")
        self.assertEqual(study.variants[0].slides, ["One", "Two", "Three"])
        with self.assertRaises(ValueError):
            feed_study_from_data({"network": "myspace", "population": "x", "variants": [{"id": "a", "text": "t"}]})
        with self.assertRaises(ValueError):
            feed_study_from_data({"network": "x", "population": "x", "variants": [{"id": "a", "text": "t"}, {"id": "a", "text": "u"}]})

    def test_feed_populations_load(self) -> None:
        for name in ("x_ai_builders",):
            pop = load_population(EXAMPLES / "populations" / f"{name}.toml")
            self.assertTrue(4 <= len(pop.subgroups) <= 6)
            self.assertAlmostEqual(sum(pop.normalized_weights().values()), 1.0, places=6)

    def test_response_validation_clamps(self) -> None:
        out = validate_and_normalize_feed_response(
            {
                "stop_rate": 120, "comprehension": 40, "save_rate": -3, "reply_rate": 1,
                "perceived_as_ad": 10, "one_line_takeaway": "a todo app", "confusions": ["what", ""],
                "best_line": "x", "weakest_line": "y", "uncertainty_note": "z",
            }
        )
        self.assertEqual(out["stop_rate"], 100.0)
        self.assertEqual(out["save_rate"], 0.0)
        self.assertEqual(out["confusions"], ["what"])
        with self.assertRaises(ValueError):
            validate_and_normalize_feed_response({"stop_rate": 1})

    def test_mock_feed_is_deterministic(self) -> None:
        meta = {"kind": "feed", "subgroup_id": "a", "subgroup_tags": [], "variant_text": "Hello world"}
        r1 = invoke_model(parse_model_spec("mock:claude"), "p", meta=meta, contract=FEED_CONTRACT)
        r2 = invoke_model(parse_model_spec("mock:claude"), "p", meta=meta, contract=FEED_CONTRACT)
        self.assertTrue(r1.ok, r1.error)
        self.assertEqual(r1.normalized, r2.normalized)


class TestFeedAnalysis(unittest.TestCase):
    def _record(self, vid: str, sid: str, model: str, stop: float, comp: float) -> dict:
        return {
            "variant_id": vid, "subgroup_id": sid, "model_label": model, "ok": True, "latency_ms": 1,
            "response": {
                "stop_rate": stop, "comprehension": comp, "save_rate": 2.0, "reply_rate": 1.0,
                "perceived_as_ad": 20.0, "one_line_takeaway": "t", "confusions": ["huh"],
                "best_line": "b", "weakest_line": "w", "uncertainty_note": "u",
            },
        }

    def test_ranking_flag_and_weights(self) -> None:
        manifest = {
            "run_id": "r", "created_utc": "now", "prompt_version": "feed-v1",
            "study": {"id": "s", "title": "S", "network": "x", "format": "", "variants": [
                {"id": "clear", "label": "Clear", "text": "a"},
                {"id": "murky", "label": "Murky", "text": "b"},
            ]},
            "population": {"id": "p", "name": "P", "subgroups": [
                {"id": "big", "label": "Big", "weight": 3.0},
                {"id": "small", "label": "Small", "weight": 1.0},
            ]},
            "models": [{"label": "m1", "provider": "mock", "raw": "m1"}, {"label": "m2", "provider": "mock", "raw": "m2"}],
        }
        records = []
        for m in ("m1", "m2"):
            records += [
                self._record("clear", "big", m, 20, 80), self._record("clear", "small", m, 20, 40),
                self._record("murky", "big", m, 30, 30), self._record("murky", "small", m, 30, 30),
            ]
        analysis = analyze_feed_run(manifest, records)
        feed = analysis["feed"]
        clear = next(v for v in feed["variants"] if v["variant"]["id"] == "clear")
        # Weighted 3:1 across subgroups -> 0.75*80 + 0.25*40 = 70
        self.assertAlmostEqual(clear["ensemble"]["comprehension"], 70.0, places=2)
        self.assertEqual(clear["low_comprehension_subgroups"], ["small"])
        self.assertEqual([r["variant_id"] for r in feed["ranking"]], ["clear", "murky"])
        self.assertTrue(feed["ranking"][1]["nobody_gets_it"])
        self.assertFalse(feed["ranking"][0]["nobody_gets_it"])
        self.assertEqual(clear["convergence"]["tier"], "high")
        self.assertEqual(clear["confusions"][0], {"text": "huh", "count": 4})
        self.assertAlmostEqual(
            feed_composite({"stop_rate": 20, "comprehension": 50, "perceived_as_ad": 100, "save_rate": 2, "reply_rate": 2}),
            20 * 0.5 * 0.5 + 2.0,
        )


class TestFeedEndToEnd(unittest.TestCase):
    def test_run_report_and_portfolio(self) -> None:
        study = load_study(EXAMPLE)
        pop = load_population(EXAMPLES / "populations" / "x_ai_builders.toml")
        with tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp)
            run_dir = run_study(study, pop, runs_root, model_overrides=MOCKS, max_workers=4, quiet=True)
            analysis = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
            self.assertEqual(analysis["kind"], "feed")
            self.assertEqual(analysis["execution"]["total_calls"], 3 * 5 * 3)
            self.assertEqual(analysis["execution"]["succeeded"], 45)
            ranking = analysis["feed"]["ranking"]
            self.assertEqual([r["rank"] for r in ranking], [1, 2, 3])
            comps = [r["composite"] for r in ranking]
            self.assertEqual(comps, sorted(comps, reverse=True))

            recs = [json.loads(x) for x in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(recs), 45)
            for key in ("schema_version", "prompt_version", "prompt_sha256", "variant_id", "model_label", "raw_file", "allow_web"):
                self.assertIn(key, recs[0])
            self.assertEqual(recs[0]["prompt_version"], "feed-v1")
            self.assertTrue((run_dir / recs[0]["raw_file"]).exists())

            html_text = (run_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn("Variants ranked by composite", html_text)
            self.assertIn("Where the models disagree", html_text)

            # An opinion run in the same root keeps the hub working, and lists the feed run.
            opinion = load_study(EXAMPLES / "studies" / "remote_work_benchmark.toml")
            run_study(opinion, load_population(EXAMPLES / "populations" / "us_broad_6.toml"), runs_root, quiet=True)
            _, count = build_portfolio(runs_root=runs_root, output_path=runs_root / "index.html")
            self.assertEqual(count, 2)
            self.assertIn("Feed tests (1)", (runs_root / "index.html").read_text(encoding="utf-8"))

    def test_cli_json_output_path_and_stdin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                rc = cli.main(["feed", str(EXAMPLE), "-m", "mock:gemini,mock:gpt", "-w", "2", "--json", "--runs-dir", tmp])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())  # stdout must be exactly one JSON document
            self.assertEqual(out["kind"], "feed")
            self.assertEqual(len(out["feed"]["ranking"]), 3)
            self.assertTrue(Path(out["run_dir"]).exists())

            payload = {
                "id": "stdin_case", "network": "bluesky", "format": "text",
                "population": {"id": "tiny", "name": "Tiny", "subgroups": [
                    {"id": "a", "label": "A", "weight": 1, "tags": ["operator"], "profile": "Stops for tools."},
                ]},
                "models": ["mock:claude"],
                "variants": [{"id": "v1", "text": "One"}, {"id": "v2", "text": "Two words here?"}],
            }
            buf = io.StringIO()
            with mock.patch("sys.stdin", io.StringIO(json.dumps(payload))), contextlib.redirect_stdout(buf), \
                    contextlib.redirect_stderr(io.StringIO()):
                rc = cli.main(["feed", "--json", "--quiet", "--runs-dir", tmp])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["study"]["id"], "stdin_case")
            self.assertEqual(out["population"]["id"], "tiny")
            self.assertEqual(out["execution"]["total_calls"], 2)

    def test_calibration_with_three_actuals(self) -> None:
        study = load_study(EXAMPLE)
        pop = load_population(EXAMPLES / "populations" / "x_ai_builders.toml")
        with tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp)
            run_dir = run_study(study, pop, runs_root, model_overrides=MOCKS, quiet=True)
            analysis = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))

            two = parse_feed_actuals({"disagree": {"views": 100, "likes": 5}, "subscriptions": {"views": 100, "likes": 2}})
            self.assertIsNone(evaluate_feed_calibration(analysis, two)["leaderboard"][0]["rank_spearman_composite_vs_engagement"])

            actuals_path = Path(tmp) / "actuals.toml"
            actuals_path.write_text(
                'source = "fake"\n'
                '[variants.disagree]\nviews = 1000\nlikes = 50\nsaves = 10\nreplies = 5\nclicks = 5\n'
                '[variants.subscriptions]\nviews = 1000\nlikes = 10\nsaves = 2\nreplies = 1\nclicks = 1\n'
                '[variants.plain_pitch]\nviews = 1000\nlikes = 30\nsaves = 5\nreplies = 2\nclicks = 3\n',
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                rc = cli.main(["calibrate", str(run_dir), "--actuals", str(actuals_path)])
            self.assertEqual(rc, 0)
            cal = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))["calibration"]
            self.assertTrue(cal["enough_for_rank"])
            self.assertEqual(len(cal["leaderboard"]), 4)
            for row in cal["leaderboard"]:
                rho = row["rank_spearman_composite_vs_engagement"]
                self.assertIsNotNone(rho)
                self.assertTrue(-1.0 <= rho <= 1.0)
            self.assertAlmostEqual(cal["actuals_variants"]["disagree"]["engagement_per_view"], 0.07, places=6)

            export_path = Path(tmp) / "dataset.jsonl"
            self.assertEqual(export_calibration_dataset(runs_root, export_path), 3)
            row = json.loads(export_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(row["kind"], "feed")
            self.assertIn("model_preds", row)
            self.assertIn("actual_engagement_per_view", row)


if __name__ == "__main__":
    unittest.main()
