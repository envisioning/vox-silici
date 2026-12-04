"""Calibration against real-world survey actuals & supervised dataset export."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from voxsilici.analysis import _ranks, jensen_shannon_distance, spearman_correlation  # noqa: F401 (re-exported)
from voxsilici.models import (
    BUCKETS,
    Actuals,
    FEED_RATE_METRICS,
    FeedActuals,
    distribution_mean_score,
    distribution_net_support,
)


def bucket_mae(pred: dict[str, float], actual: dict[str, float]) -> float:
    """Mean Absolute Error across the 5 percentage buckets (in percentage points)."""
    return round(sum(abs(pred[b] - actual[b]) for b in BUCKETS) / len(BUCKETS), 2)


def bucket_rmse(pred: dict[str, float], actual: dict[str, float]) -> float:
    """Root Mean Squared Error across the 5 percentage buckets (in percentage points)."""
    mse = sum((pred[b] - actual[b]) ** 2 for b in BUCKETS) / len(BUCKETS)
    return round(math.sqrt(mse), 2)


def _score_predictor(
    name: str,
    headline_pred: dict[str, float] | None,
    subgroup_preds: dict[str, dict[str, float]],
    actuals: Actuals,
) -> dict[str, Any]:
    overall_metrics: dict[str, Any] | None = None
    if actuals.overall and headline_pred:
        pred_net = distribution_net_support(headline_pred)
        act_net = distribution_net_support(actuals.overall)
        pred_mean = distribution_mean_score(headline_pred)
        act_mean = distribution_mean_score(actuals.overall)
        overall_metrics = {
            "bucket_mae_pp": bucket_mae(headline_pred, actuals.overall),
            "bucket_rmse_pp": bucket_rmse(headline_pred, actuals.overall),
            "js_distance": jensen_shannon_distance([headline_pred, actuals.overall]),
            "mean_score_error": round(pred_mean - act_mean, 4),
            "net_support_bias_pp": round(pred_net - act_net, 2),
        }

    matched_subgroups: list[dict[str, Any]] = []
    pred_means: list[float] = []
    act_means: list[float] = []
    for sid, act_dist in actuals.subgroups.items():
        pdist = subgroup_preds.get(sid)
        if not pdist:
            continue
        p_mean = distribution_mean_score(pdist)
        a_mean = distribution_mean_score(act_dist)
        p_net = distribution_net_support(pdist)
        a_net = distribution_net_support(act_dist)
        pred_means.append(p_mean)
        act_means.append(a_mean)
        matched_subgroups.append(
            {
                "subgroup_id": sid,
                "bucket_mae_pp": bucket_mae(pdist, act_dist),
                "js_distance": jensen_shannon_distance([pdist, act_dist]),
                "pred_mean": p_mean,
                "actual_mean": a_mean,
                "mean_error": round(p_mean - a_mean, 4),
                "net_support_bias_pp": round(p_net - a_net, 2),
            }
        )

    sub_summary: dict[str, Any] | None = None
    if matched_subgroups:
        n = len(matched_subgroups)
        sub_summary = {
            "matched_count": n,
            "avg_bucket_mae_pp": round(sum(m["bucket_mae_pp"] for m in matched_subgroups) / n, 2),
            "avg_js_distance": round(sum(m["js_distance"] for m in matched_subgroups) / n, 4),
            "mean_signed_bias_pp": round(
                sum(m["net_support_bias_pp"] for m in matched_subgroups) / n, 2
            ),
            "mean_abs_score_error": round(
                sum(abs(m["mean_error"]) for m in matched_subgroups) / n, 4
            ),
            "rank_correlation_spearman": spearman_correlation(pred_means, act_means),
            "per_subgroup": matched_subgroups,
        }

    return {
        "predictor": name,
        "overall": overall_metrics,
        "subgroups": sub_summary,
    }


def evaluate_calibration(
    analysis: dict[str, Any],
    actuals: Actuals,
    framing_id: str | None = None,
) -> dict[str, Any]:
    """Compare ensemble and individual models in a run against known survey actuals."""
    framings = analysis.get("framings") or []
    if not framings:
        raise ValueError("Run analysis contains no framing results")

    target_framing = framings[0]
    if framing_id:
        for fr in framings:
            if fr["framing"]["id"] == framing_id:
                target_framing = fr
                break

    models = analysis.get("models", [])
    sub_list = target_framing["subgroups"]

    # Ensemble predictions
    ens_headline = target_framing["headline"]["ensemble"]["distribution"]
    ens_subs = {s["subgroup_id"]: s["ensemble"]["distribution"] for s in sub_list}

    leaderboard: list[dict[str, Any]] = [
        _score_predictor("ensemble", ens_headline, ens_subs, actuals)
    ]

    for mlabel in models:
        m_head_obj = target_framing["headline"]["by_model"].get(mlabel)
        m_headline = m_head_obj["distribution"] if m_head_obj else None
        m_subs = {
            s["subgroup_id"]: s["by_model"][mlabel]["distribution"]
            for s in sub_list
            if mlabel in s["by_model"]
        }
        leaderboard.append(_score_predictor(mlabel, m_headline, m_subs, actuals))

    # Rank leaderboard by subgroup avg_bucket_mae_pp (fallback to overall bucket_mae_pp)
    def _sort_key(row: dict[str, Any]) -> float:
        if row["subgroups"] is not None:
            return row["subgroups"]["avg_bucket_mae_pp"]
        if row["overall"] is not None:
            return row["overall"]["bucket_mae_pp"]
        return 999.0

    leaderboard.sort(key=_sort_key)

    return {
        "framing_id": target_framing["framing"]["id"],
        "actuals_meta": {
            "source": actuals.source,
            "field_dates": actuals.field_dates,
            "sample_size": actuals.sample_size,
            "notes": actuals.notes,
        },
        "actuals_overall": actuals.overall,
        "actuals_subgroups": actuals.subgroups,
        "leaderboard": leaderboard,
    }


MIN_FEED_VARIANTS_FOR_RANK = 3
FEED_ENGAGEMENT_FORMULA = "engagement_per_view = (likes + saves + replies + clicks) / views"


def feed_engagement_per_view(metrics: dict[str, float]) -> float:
    views = metrics.get("views", 0.0)
    if views <= 0:
        return 0.0
    engaged = sum(metrics.get(k, 0.0) for k in ("likes", "saves", "replies", "clicks"))
    return round(engaged / views, 6)


def evaluate_feed_calibration(analysis: dict[str, Any], actuals: FeedActuals) -> dict[str, Any]:
    """Score each model and the ensemble on how well they ORDER variants by real engagement.

    Rank agreement is Spearman between predicted composite and real engagement-per-view over
    the variants that have actuals. It is null below 3 matched variants. With fewer than ~30
    posted variants in total the numbers are anecdotes, not a calibration.
    """
    variants = {v["variant"]["id"]: v for v in analysis["feed"]["variants"]}
    matched = [vid for vid in actuals.variants if vid in variants and variants[vid]["ensemble"]]
    real = {
        vid: {
            **actuals.variants[vid],
            "engagement_per_view": feed_engagement_per_view(actuals.variants[vid]),
            "save_per_view": round(actuals.variants[vid].get("saves", 0.0) / actuals.variants[vid]["views"], 6),
            "reply_per_view": round(actuals.variants[vid].get("replies", 0.0) / actuals.variants[vid]["views"], 6),
        }
        for vid in matched
    }

    def _score(name: str, preds: dict[str, dict[str, float]]) -> dict[str, Any]:
        vids = [vid for vid in matched if vid in preds]
        return {
            "predictor": name,
            "matched_variants": len(vids),
            "rank_spearman_composite_vs_engagement": spearman_correlation(
                [preds[v]["composite"] for v in vids], [real[v]["engagement_per_view"] for v in vids]
            ),
            "rank_spearman_save_rate_vs_saves": spearman_correlation(
                [preds[v]["save_rate"] for v in vids], [real[v]["save_per_view"] for v in vids]
            ),
            "rank_spearman_reply_rate_vs_replies": spearman_correlation(
                [preds[v]["reply_rate"] for v in vids], [real[v]["reply_per_view"] for v in vids]
            ),
        }

    leaderboard = [_score("ensemble", {vid: variants[vid]["ensemble"] for vid in matched})]
    for mlabel in analysis.get("models", []):
        leaderboard.append(
            _score(mlabel, {vid: variants[vid]["by_model"][mlabel] for vid in matched if mlabel in variants[vid]["by_model"]})
        )
    leaderboard.sort(
        key=lambda r: -r["rank_spearman_composite_vs_engagement"]
        if r["rank_spearman_composite_vs_engagement"] is not None
        else 99.0
    )

    return {
        "kind": "feed",
        "actuals_meta": {"source": actuals.source, "notes": actuals.notes},
        "engagement_formula": FEED_ENGAGEMENT_FORMULA,
        "matched_variants": matched,
        "unmatched_actuals": [vid for vid in actuals.variants if vid not in matched],
        "enough_for_rank": len(matched) >= MIN_FEED_VARIANTS_FOR_RANK,
        "caveat": (
            "Rank agreement needs at least 3 variants with actuals and means little below ~30 posted "
            "variants across runs. Engagement also depends on reach, timing and the account."
        ),
        "actuals_variants": real,
        "leaderboard": leaderboard,
    }


def _feed_dataset_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    cal = data.get("calibration") or {}
    real = cal.get("actuals_variants") or {}
    rows: list[dict[str, Any]] = []
    for v in data["feed"]["variants"]:
        vid = v["variant"]["id"]
        if vid not in real or not v["ensemble"]:
            continue
        rows.append(
            {
                "kind": "feed",
                "run_id": data["run_id"],
                "prompt_version": data.get("prompt_version"),
                "study_id": data["study"]["id"],
                "network": data["feed"]["network"],
                "format": data["feed"]["format"],
                "population_id": data["population"]["id"],
                "variant_id": vid,
                "variant_text": v["variant"]["text"],
                "variant_media": v["variant"].get("media", ""),
                "convergence": v["convergence"],
                "ensemble_pred": v["ensemble"],
                "model_preds": v["by_model"],
                "actual_source": cal["actuals_meta"]["source"],
                "actual_metrics": {k: x for k, x in real[vid].items() if k not in FEED_RATE_METRICS},
                "actual_engagement_per_view": real[vid]["engagement_per_view"],
            }
        )
    return rows


def export_calibration_dataset(runs_root: Path, output_path: Path) -> int:
    """Export all calibrated runs under runs_root into a flat supervised JSONL dataset.

    Feed runs add one row per (run, variant) with actual post metrics (`"kind": "feed"`).
    Opinion rows represent one (run, framing, subgroup) with:
    - Features: domain, question, subgroup metadata, per-model distributions/scores/salience,
      cross-model convergence metrics.
    - Target: actual 5-bucket survey distribution + actual mean_score & net_support.
    """
    rows: list[dict[str, Any]] = []
    if not runs_root.exists():
        output_path.write_text("", encoding="utf-8")
        return 0

    # Feed runs default to runs/feed/ (see cli.FEED_RUNS_SUBDIR); include them when present.
    analysis_files = sorted(runs_root.glob("*/analysis.json")) + sorted(runs_root.glob("feed/*/analysis.json"))
    for analysis_file in analysis_files:
        data = json.loads(analysis_file.read_text(encoding="utf-8"))
        cal = data.get("calibration")
        if not cal:
            continue
        if data.get("kind") == "feed":
            rows.extend(_feed_dataset_rows(data))
            continue
        actual_subs = cal.get("actuals_subgroups") or {}
        if not actual_subs:
            continue

        fid = cal.get("framing_id")
        target_fr = next(
            (fr for fr in data.get("framings", []) if fr["framing"]["id"] == fid),
            data["framings"][0] if data.get("framings") else None,
        )
        if not target_fr:
            continue

        for sub in target_fr["subgroups"]:
            sid = sub["subgroup_id"]
            if sid not in actual_subs:
                continue
            act_dist = actual_subs[sid]
            rows.append(
                {
                    "run_id": data["run_id"],
                    "prompt_version": data.get("prompt_version"),
                    "study_id": data["study"]["id"],
                    "domain": data["study"].get("domain", "general"),
                    "question": data["study"]["question"],
                    "framing_id": fid,
                    "population_id": data["population"]["id"],
                    "subgroup_id": sid,
                    "subgroup_weight": sub["weight"],
                    "subgroup_tags": sub.get("tags", []),
                    "convergence": sub["convergence"],
                    "ensemble_pred": sub["ensemble"]["distribution"],
                    "model_preds": {
                        m: {
                            "distribution": cell["distribution"],
                            "mean_score": cell["mean_score"],
                            "salience": cell["salience"],
                        }
                        for m, cell in sub["by_model"].items()
                    },
                    "actual_source": cal["actuals_meta"]["source"],
                    "actual_distribution": act_dist,
                    "actual_mean_score": distribution_mean_score(act_dist),
                    "actual_net_support": distribution_net_support(act_dist),
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return len(rows)
