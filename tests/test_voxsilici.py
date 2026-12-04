"""Unit and integration tests for Vox Silici v0."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from voxsilici.adapters import extract_json_object, invoke_model, parse_model_spec
from voxsilici.analysis import (
    analyze_run,
    average_distributions,
    classify_agreement,
    classify_fault_line,
    jensen_shannon_distance,
    polarization_index,
)
from voxsilici.calibration import (
    bucket_mae,
    evaluate_calibration,
    export_calibration_dataset,
    spearman_correlation,
)
from voxsilici.models import (
    BUCKETS,
    distribution_mean_score,
    distribution_net_support,
    load_population,
    load_study,
    normalize_distribution,
    validate_and_normalize_response,
)
from voxsilici.portfolio import build_portfolio
from voxsilici.report import generate_html_report
from voxsilici.runner import run_study

ROOT = Path(__file__).resolve().parent.parent


class TestModelsAndSchema(unittest.TestCase):
    def test_normalize_distribution_from_proportions(self) -> None:
        raw = {
            "strongly_oppose": 0.1,
            "oppose": 0.2,
            "neutral": 0.2,
            "support": 0.3,
            "strongly_support": 0.2,
        }
        norm = normalize_distribution(raw)
        self.assertAlmostEqual(sum(norm.values()), 100.0, places=2)
        self.assertAlmostEqual(norm["support"], 30.0, places=2)
        self.assertAlmostEqual(distribution_mean_score(norm), 0.3, places=3)
        self.assertAlmostEqual(distribution_net_support(norm), 20.0, places=2)

    def test_validate_and_normalize_recomputes_mean(self) -> None:
        payload = {
            "distribution": {
                "strongly_oppose": 0,
                "oppose": 0,
                "neutral": 0,
                "support": 50,
                "strongly_support": 50,
            },
            "mean_score": 0.0,  # deliberately wrong self-reported mean
            "salience": 0.82,
            "primary_frames": ["Economic Security", "Fairness"],
            "top_for": ["Helps families"],
            "top_against": ["Costs money"],
            "tipping_point": "Pilot results",
            "uncertainty_note": "Low recent polling",
        }
        out = validate_and_normalize_response(payload)
        self.assertAlmostEqual(out["mean_score"], 1.5, places=3)
        self.assertEqual(out["primary_frames"], ["economic_security", "fairness"])

    def test_extract_json_from_fenced_output(self) -> None:
        raw = 'Here is the result:\n```json\n{"a": 1, "b": {"c": 2}}\n```\n'
        self.assertEqual(extract_json_object(raw), {"a": 1, "b": {"c": 2}})


class TestConvergenceAndCalibration(unittest.TestCase):
    def test_js_distance_bounds(self) -> None:
        d1 = {"strongly_oppose": 100, "oppose": 0, "neutral": 0, "support": 0, "strongly_support": 0}
        d2 = {"strongly_oppose": 0, "oppose": 0, "neutral": 0, "support": 0, "strongly_support": 100}
        self.assertEqual(jensen_shannon_distance([d1, d1, d1]), 0.0)
        self.assertAlmostEqual(jensen_shannon_distance([d1, d2]), 1.0, places=3)

    def test_polarization_index(self) -> None:
        split = {"strongly_oppose": 25, "oppose": 25, "neutral": 0, "support": 25, "strongly_support": 25}
        unanimous = {"strongly_oppose": 0, "oppose": 0, "neutral": 0, "support": 20, "strongly_support": 80}
        self.assertAlmostEqual(polarization_index(split), 1.0, places=3)
        self.assertAlmostEqual(polarization_index(unanimous), 0.0, places=3)

    def test_fault_line_classification(self) -> None:
        self.assertEqual(classify_agreement(0.91, 0.20, 3), "high")
        self.assertEqual(classify_agreement(0.60, 1.10, 3), "low")
        self.assertEqual(classify_fault_line("low", 0.5, 0.2), "model_disagreement")
        self.assertEqual(classify_fault_line("high", 0.05, 0.85), "internally_divided")
        self.assertEqual(classify_fault_line("high", 0.75, 0.25), "consensus_support")

    def test_spearman_and_mae(self) -> None:
        self.assertAlmostEqual(spearman_correlation([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=4)
        self.assertAlmostEqual(spearman_correlation([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, places=4)
        a = {b: 20.0 for b in BUCKETS}
        b = {"strongly_oppose": 30.0, "oppose": 20.0, "neutral": 20.0, "support": 20.0, "strongly_support": 10.0}
        self.assertAlmostEqual(bucket_mae(a, b), 4.0, places=2)

    def test_average_distributions_sums_to_100(self) -> None:
        d1 = {"strongly_oppose": 10, "oppose": 20, "neutral": 30, "support": 25, "strongly_support": 15}
        d2 = {"strongly_oppose": 30, "oppose": 10, "neutral": 20, "support": 20, "strongly_support": 20}
        avg = average_distributions([d1, d2], [0.75, 0.25])
        self.assertAlmostEqual(sum(avg.values()), 100.0, places=2)


class TestEndToEndRunner(unittest.TestCase):
    def test_mock_adapter_invocation(self) -> None:
        res = invoke_model(
            parse_model_spec("mock:gemini"),
            "prompt",
            meta={"study_id": "s1", "subgroup_id": "urban", "subgroup_tags": ["urban"]},
        )
        self.assertTrue(res.ok)
        assert res.normalized is not None
        self.assertAlmostEqual(sum(res.normalized["distribution"].values()), 100.0, places=2)

    def test_full_run_calibration_and_export(self) -> None:
        study = load_study(ROOT / "voxsilici" / "examples" / "studies" / "remote_work_benchmark.toml")
        pop = load_population(ROOT / "voxsilici" / "examples" / "populations" / "us_broad_6.toml")

        with tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp) / "runs"
            run_dir = run_study(
                study=study,
                population=pop,
                runs_root=runs_root,
                max_workers=3,
                quiet=True,
            )
            self.assertTrue((run_dir / "manifest.json").exists())
            self.assertTrue((run_dir / "results.jsonl").exists())
            self.assertTrue((run_dir / "analysis.json").exists())
            self.assertTrue((run_dir / "report.html").exists())

            analysis = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
            self.assertEqual(analysis["execution"]["total_calls"], 18)
            self.assertEqual(analysis["execution"]["succeeded"], 18)
            self.assertFalse(analysis["allow_web"])
            self.assertIn("subgroup_range", analysis["framings"][0]["headline"])
            self.assertIsNotNone(analysis["calibration"])
            self.assertEqual(len(analysis["calibration"]["leaderboard"]), 4)

            html_text = (run_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn("Vox Silici", html_text)
            self.assertIn("No web search", html_text)
            self.assertIn("Sterk voor", html_text)
            self.assertIn("Calibration vs. Real-World Survey Actuals", html_text)

            # Verify linked portfolio hub and back-navigation links were generated
            self.assertTrue((runs_root / "index.html").exists())
            hub_html = (runs_root / "index.html").read_text(encoding="utf-8")
            self.assertIn("remote_work_benchmark", hub_html)
            self.assertIn("../index.html", html_text)

            # Verify filtered portfolio build
            filtered_path, count_f = build_portfolio(
                runs_root=runs_root,
                output_path=runs_root / "custom_portfolio.html",
                population_id="us_broad_6",
            )
            self.assertEqual(count_f, 1)
            self.assertTrue(filtered_path.exists())

            # Verify dataset export produces 6 calibrated subgroup rows
            export_path = Path(tmp) / "dataset.jsonl"
            count = export_calibration_dataset(runs_root, export_path)
            self.assertEqual(count, 6)
            rows = [json.loads(line) for line in export_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 6)
            self.assertIn("model_preds", rows[0])
            self.assertIn("actual_distribution", rows[0])

    def test_html_report_escapes_script_tags(self) -> None:
        study = load_study(ROOT / "voxsilici" / "examples" / "studies" / "ai_job_levy.toml")
        pop = load_population(ROOT / "voxsilici" / "examples" / "populations" / "us_broad_6.toml")
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = run_study(study=study, population=pop, runs_root=Path(tmp), quiet=True)
            analysis = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
            analysis["study"]["question"] = "Test </script><script>alert(1)</script>"
            out = generate_html_report(analysis)
            self.assertNotIn("</script><script>alert(1)", out)


if __name__ == "__main__":
    unittest.main()
