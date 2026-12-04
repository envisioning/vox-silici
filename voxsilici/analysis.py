"""Convergence, polarization, weighted population polling, and frame overlap metrics."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from voxsilici.models import (
    BUCKETS,
    BUCKET_WEIGHTS,
    FEED_RATE_METRICS,
    distribution_mean_score,
    distribution_net_support,
    normalize_distribution,
)


def _ranks(values: list[float]) -> list[float]:
    """Average ranks (1-based) handling ties cleanly."""
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    out = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[indexed[k][0]] = avg_rank
        i = j + 1
    return out


def spearman_correlation(xs: list[float], ys: list[float]) -> float | None:
    """Spearman rank correlation (returns None if <3 points or constant)."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0 or den_y == 0:
        return None
    return round(num / (den_x * den_y), 4)


def _to_probs(dist: dict[str, float]) -> list[float]:
    total = sum(dist[b] for b in BUCKETS)
    if total <= 0:
        return [0.2] * len(BUCKETS)
    return [dist[b] / total for b in BUCKETS]


def jensen_shannon_distance(distributions: list[dict[str, float]]) -> float:
    """Multi-distribution Jensen-Shannon distance in [0, 1] (base-2 log).

    0.0 = identical distributions across all models.
    1.0 = maximally disjoint distributions.
    """
    if len(distributions) <= 1:
        return 0.0
    return jensen_shannon_distance_probs([_to_probs(d) for d in distributions])


def jensen_shannon_distance_probs(probs_list: list[list[float]]) -> float:
    """Multi-distribution Jensen-Shannon distance in [0, 1] for probability vectors of equal length."""
    if len(probs_list) <= 1:
        return 0.0
    k = len(probs_list)
    width = len(probs_list[0])
    mean_p = [sum(p[i] for p in probs_list) / k for i in range(width)]

    jsd = 0.0
    for p in probs_list:
        kl = 0.0
        for pi, mi in zip(p, mean_p):
            if pi > 0 and mi > 0:
                kl += pi * math.log2(pi / mi)
        jsd += kl / k
    # Normalize by log2(k) so JSD is bounded by 1.0 even for k > 2 models
    norm = math.log2(k) if k > 1 else 1.0
    normalized_jsd = max(0.0, min(1.0, jsd / norm))
    return round(math.sqrt(normalized_jsd), 4)


def average_distributions(
    distributions: list[dict[str, float]],
    weights: list[float] | None = None,
) -> dict[str, float]:
    """Compute (optionally weighted) average distribution normalized to sum to 100."""
    if not distributions:
        return {b: 20.0 for b in BUCKETS}
    if weights is None:
        weights = [1.0] * len(distributions)
    w_sum = sum(weights)
    if w_sum <= 0:
        weights = [1.0] * len(distributions)
        w_sum = float(len(distributions))

    agg = {b: 0.0 for b in BUCKETS}
    for d, w in zip(distributions, weights):
        for b in BUCKETS:
            agg[b] += d[b] * (w / w_sum)
    return normalize_distribution(agg)


def distribution_std(dist: dict[str, float]) -> float:
    """Internal dispersion (std dev on [-2..+2]) of a single subgroup distribution."""
    probs = _to_probs(dist)
    mu = sum(p * w for p, w in zip(probs, BUCKET_WEIGHTS))
    var = sum(p * ((w - mu) ** 2) for p, w in zip(probs, BUCKET_WEIGHTS))
    return round(math.sqrt(max(0.0, var)), 4)


def polarization_index(dist: dict[str, float]) -> float:
    """0..1 measure of how split a subgroup is between oppose and support."""
    oppose = (dist["strongly_oppose"] + dist["oppose"]) / 100.0
    support = (dist["support"] + dist["strongly_support"]) / 100.0
    # 4 * oppose * support peaks at 1.0 when 50% oppose / 50% support
    return round(min(1.0, max(0.0, 4.0 * oppose * support)), 4)


def classify_agreement(convergence: float, score_spread: float, model_count: int) -> str:
    if model_count <= 1:
        return "single_model"
    if convergence >= 0.85 and score_spread <= 0.45:
        return "high"
    if convergence >= 0.72 and score_spread <= 0.90:
        return "moderate"
    return "low"


def classify_fault_line(
    agreement_tier: str,
    ensemble_mean: float,
    internal_polarization: float,
) -> str:
    if agreement_tier == "low":
        return "model_disagreement"
    if internal_polarization >= 0.62 and abs(ensemble_mean) < 0.45:
        return "internally_divided"
    if ensemble_mean >= 0.40:
        return "consensus_support"
    if ensemble_mean <= -0.40:
        return "consensus_oppose"
    return "consensus_neutral"


def _analyze_framing(
    framing_meta: dict[str, Any],
    subgroups_meta: list[dict[str, Any]],
    model_labels: list[str],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    total_w = sum(float(s.get("weight", 1.0)) for s in subgroups_meta) or 1.0
    sub_weights = {s["id"]: float(s.get("weight", 1.0)) / total_w for s in subgroups_meta}

    by_sub: dict[str, list[dict[str, Any]]] = {s["id"]: [] for s in subgroups_meta}
    for r in records:
        if r.get("ok") and r.get("response"):
            by_sub.setdefault(r["subgroup_id"], []).append(r)

    subgroup_summaries: list[dict[str, Any]] = []
    # Track per-model weighted headline poll
    per_model_dists: dict[str, list[tuple[dict[str, float], float]]] = {m: [] for m in model_labels}
    ensemble_weighted_inputs: list[tuple[dict[str, float], float]] = []

    for sub in subgroups_meta:
        sid = sub["id"]
        sub_recs = by_sub.get(sid, [])
        weight = sub_weights[sid]

        model_cells: dict[str, Any] = {}
        valid_dists: list[dict[str, float]] = []
        valid_scores: list[float] = []
        valid_saliences: list[float] = []
        frame_counter: Counter[str] = Counter()

        for rec in sub_recs:
            mlabel = rec["model_label"]
            resp = rec["response"]
            dist = resp["distribution"]
            score = resp["mean_score"]
            model_cells[mlabel] = {
                "distribution": dist,
                "mean_score": score,
                "net_support": resp["net_support"],
                "salience": resp["salience"],
                "primary_frames": resp["primary_frames"],
                "top_for": resp["top_for"],
                "top_against": resp["top_against"],
                "tipping_point": resp["tipping_point"],
                "uncertainty_note": resp["uncertainty_note"],
                "latency_ms": rec.get("latency_ms", 0),
            }
            valid_dists.append(dist)
            valid_scores.append(score)
            valid_saliences.append(resp["salience"])
            per_model_dists.setdefault(mlabel, []).append((dist, weight))
            for f in set(resp["primary_frames"]):
                frame_counter[f] += 1

        if valid_dists:
            ens_dist = average_distributions(valid_dists)
            ens_mean = distribution_mean_score(ens_dist)
            ens_net = distribution_net_support(ens_dist)
            js_dist = jensen_shannon_distance(valid_dists)
            convergence = round(1.0 - js_dist, 4)
            score_spread = round(max(valid_scores) - min(valid_scores), 4)
            mean_v = sum(valid_scores) / len(valid_scores)
            score_std = round(
                math.sqrt(sum((x - mean_v) ** 2 for x in valid_scores) / len(valid_scores)),
                4,
            )
            mean_salience = round(sum(valid_saliences) / len(valid_saliences), 3)
            internal_pol = polarization_index(ens_dist)
            internal_std = distribution_std(ens_dist)
            tier = classify_agreement(convergence, score_spread, len(valid_dists))
            fault_line = classify_fault_line(tier, ens_mean, internal_pol)
            ensemble_weighted_inputs.append((ens_dist, weight))
        else:
            ens_dist = {b: 20.0 for b in BUCKETS}
            ens_mean = 0.0
            ens_net = 0.0
            js_dist = 1.0
            convergence = 0.0
            score_spread = 0.0
            score_std = 0.0
            mean_salience = 0.0
            internal_pol = 0.0
            internal_std = 0.0
            tier = "no_data"
            fault_line = "no_data"

        n_models_ok = len(valid_dists)
        shared_frames = [
            {"frame": f, "count": c}
            for f, c in frame_counter.most_common()
            if c >= 2 or n_models_ok == 1
        ]
        unique_frames = [
            {"frame": f, "count": c}
            for f, c in frame_counter.most_common()
            if c == 1 and n_models_ok > 1
        ]

        subgroup_summaries.append(
            {
                "subgroup_id": sid,
                "label": sub["label"],
                "weight": round(weight, 4),
                "tags": sub.get("tags", []),
                "profile": sub.get("profile", ""),
                "models_succeeded": n_models_ok,
                "ensemble": {
                    "distribution": ens_dist,
                    "mean_score": ens_mean,
                    "net_support": ens_net,
                    "salience": mean_salience,
                    "internal_polarization": internal_pol,
                    "internal_std": internal_std,
                },
                "convergence": {
                    "score": convergence,
                    "js_distance": js_dist,
                    "score_spread": score_spread,
                    "score_std": score_std,
                    "tier": tier,
                    "fault_line": fault_line,
                },
                "frames": {
                    "shared": shared_frames,
                    "unique": unique_frames,
                },
                "by_model": model_cells,
            }
        )

    # Headline weighted population estimates (ensemble + per model)
    headline_ensemble_dist = average_distributions(
        [d for d, _ in ensemble_weighted_inputs],
        [w for _, w in ensemble_weighted_inputs],
    )
    headline_by_model: dict[str, Any] = {}
    for mlabel, items in per_model_dists.items():
        if not items:
            continue
        mdist = average_distributions([d for d, _ in items], [w for _, w in items])
        headline_by_model[mlabel] = {
            "distribution": mdist,
            "mean_score": distribution_mean_score(mdist),
            "net_support": distribution_net_support(mdist),
        }

    headline_model_dists = [v["distribution"] for v in headline_by_model.values()]
    headline_scores = [v["mean_score"] for v in headline_by_model.values()]
    headline_js = jensen_shannon_distance(headline_model_dists)
    headline_conv = round(1.0 - headline_js, 4)
    headline_spread = (
        round(max(headline_scores) - min(headline_scores), 4) if headline_scores else 0.0
    )

    conv_scores = [s["convergence"]["score"] for s in subgroup_summaries if s["models_succeeded"] > 0]
    avg_sub_conv = round(sum(conv_scores) / len(conv_scores), 4) if conv_scores else 0.0

    # Subgroup differentiation (helps detect regression-to-the-mean flattening per model)
    ens_sub_means = [s["ensemble"]["mean_score"] for s in subgroup_summaries if s["models_succeeded"] > 0]
    ens_sub_range = round(max(ens_sub_means) - min(ens_sub_means), 4) if len(ens_sub_means) >= 2 else 0.0
    per_model_sub_range: dict[str, float] = {}
    for mlabel in model_labels:
        m_means = [
            s["by_model"][mlabel]["mean_score"]
            for s in subgroup_summaries
            if mlabel in s["by_model"]
        ]
        if len(m_means) >= 2:
            per_model_sub_range[mlabel] = round(max(m_means) - min(m_means), 4)

    # Fault-line buckets
    fault_buckets: dict[str, list[str]] = {
        "consensus_support": [],
        "consensus_oppose": [],
        "consensus_neutral": [],
        "internally_divided": [],
        "model_disagreement": [],
    }
    for s in subgroup_summaries:
        fl = s["convergence"]["fault_line"]
        if fl in fault_buckets:
            fault_buckets[fl].append(s["subgroup_id"])

    return {
        "framing": framing_meta,
        "headline": {
            "ensemble": {
                "distribution": headline_ensemble_dist,
                "mean_score": distribution_mean_score(headline_ensemble_dist),
                "net_support": distribution_net_support(headline_ensemble_dist),
            },
            "by_model": headline_by_model,
            "convergence_score": headline_conv,
            "js_distance": headline_js,
            "score_spread": headline_spread,
            "agreement_tier": classify_agreement(
                headline_conv, headline_spread, len(headline_model_dists)
            ),
            "avg_subgroup_convergence": avg_sub_conv,
            "subgroup_range": {
                "ensemble": ens_sub_range,
                "by_model": per_model_sub_range,
            },
        },
        "fault_lines": fault_buckets,
        "subgroups": subgroup_summaries,
    }


def analyze_run(manifest: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute full convergence & population summary for a run."""
    study = manifest["study"]
    population = manifest["population"]
    model_labels = [m["label"] for m in manifest["models"]]

    framings_out: list[dict[str, Any]] = []
    for fr in study["framings"]:
        fr_recs = [r for r in records if r["framing_id"] == fr["id"]]
        framings_out.append(
            _analyze_framing(fr, population["subgroups"], model_labels, fr_recs)
        )

    ok_count = sum(1 for r in records if r.get("ok"))
    err_count = len(records) - ok_count

    model_provenance = _provenance(manifest, records)

    return {
        "run_id": manifest["run_id"],
        "created_utc": manifest["created_utc"],
        "prompt_version": manifest.get("prompt_version", "unknown"),
        "allow_web": bool(manifest.get("allow_web", False)),
        "model_provenance": model_provenance,
        "study": {
            "id": study["id"],
            "title": study["title"],
            "domain": study.get("domain", "general"),
            "question": study["question"],
            "context": study.get("context", ""),
        },
        "population": {
            "id": population["id"],
            "name": population["name"],
            "geography": population.get("geography", ""),
            "description": population.get("description", ""),
            "subgroup_count": len(population["subgroups"]),
            "population_size": population.get("population_size"),
            "size_label": population.get("size_label", ""),
        },
        "models": model_labels,
        "execution": {
            "total_calls": len(records),
            "succeeded": ok_count,
            "failed": err_count,
            "errors": [
                {
                    "framing_id": r["framing_id"],
                    "subgroup_id": r["subgroup_id"],
                    "model_label": r["model_label"],
                    "error": r.get("error"),
                }
                for r in records
                if not r.get("ok")
            ],
        },
        "framings": framings_out,
    }


# ---------------------------------------------------------------------------
# Feed tests (kind = "feed")
# ---------------------------------------------------------------------------

COMPREHENSION_FLAG_THRESHOLD = 50.0
FEED_COMPOSITE_FORMULA = (
    "composite = stop_rate * (comprehension / 100) * (1 - perceived_as_ad / 200) "
    "+ 0.5 * (save_rate + reply_rate)"
)


def feed_composite(metrics: dict[str, float]) -> float:
    """Rank score for a post variant (see FEED_COMPOSITE_FORMULA).

    The first term is the share of the audience who stop AND understand the post, cut by up to
    half when everyone reads it as an ad. The second term adds half the save and reply rates as
    an intent bonus. Units are percentage points of the audience; only the order is meaningful.
    """
    attention = metrics["stop_rate"] * (metrics["comprehension"] / 100.0)
    ad_penalty = 1.0 - metrics["perceived_as_ad"] / 200.0
    return round(attention * ad_penalty + 0.5 * (metrics["save_rate"] + metrics["reply_rate"]), 3)


def classify_feed_agreement(max_spread_pp: float, model_count: int) -> str:
    """Cross-model agreement on one variant from the largest per-metric spread (pp)."""
    if model_count <= 1:
        return "single_model"
    if max_spread_pp <= 10.0:
        return "high"
    if max_spread_pp <= 25.0:
        return "moderate"
    return "low"


def _weighted_metrics(items: list[tuple[dict[str, float], float]]) -> dict[str, float] | None:
    if not items:
        return None
    if sum(w for _, w in items) <= 0:
        items = [(metrics, 1.0) for metrics, _ in items]
    w_sum = sum(w for _, w in items)
    out = {m: round(sum(metrics[m] * w for metrics, w in items) / w_sum, 2) for m in FEED_RATE_METRICS}
    out["composite"] = feed_composite(out)
    return out


def _count_texts(texts: list[str], limit: int = 8) -> list[dict[str, Any]]:
    counter: Counter[str] = Counter()
    first_form: dict[str, str] = {}
    for t in texts:
        key = " ".join(t.lower().strip(" .!?\"'").split())
        if not key:
            continue
        counter[key] += 1
        first_form.setdefault(key, t.strip())
    return [{"text": first_form[k], "count": c} for k, c in counter.most_common(limit)]


def _analyze_feed_variant(
    variant_meta: dict[str, Any],
    subgroups_meta: list[dict[str, Any]],
    model_labels: list[str],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    total_w = sum(float(s.get("weight", 1.0)) for s in subgroups_meta) or 1.0
    sub_weights = {s["id"]: float(s.get("weight", 1.0)) / total_w for s in subgroups_meta}

    by_sub: dict[str, list[dict[str, Any]]] = {s["id"]: [] for s in subgroups_meta}
    for r in records:
        if r.get("ok") and r.get("response"):
            by_sub.setdefault(r["subgroup_id"], []).append(r)

    per_model_items: dict[str, list[tuple[dict[str, float], float]]] = {m: [] for m in model_labels}
    ensemble_items: list[tuple[dict[str, float], float]] = []
    subgroup_summaries: list[dict[str, Any]] = []
    confusions: list[str] = []
    best_lines: list[str] = []
    weakest_lines: list[str] = []
    takeaways: list[dict[str, str]] = []

    for sub in subgroups_meta:
        sid = sub["id"]
        weight = sub_weights[sid]
        cells: dict[str, Any] = {}
        for rec in by_sub.get(sid, []):
            resp = rec["response"]
            mlabel = rec["model_label"]
            metrics = {m: resp[m] for m in FEED_RATE_METRICS}
            cells[mlabel] = {**metrics, **{k: resp[k] for k in (
                "one_line_takeaway", "confusions", "best_line", "weakest_line", "uncertainty_note"
            )}, "latency_ms": rec.get("latency_ms", 0)}
            per_model_items.setdefault(mlabel, []).append((metrics, weight))
            confusions.extend(resp["confusions"])
            if resp["best_line"]:
                best_lines.append(resp["best_line"])
            if resp["weakest_line"]:
                weakest_lines.append(resp["weakest_line"])
            takeaways.append({"subgroup_id": sid, "model": mlabel, "text": resp["one_line_takeaway"]})

        ens = _weighted_metrics([({m: c[m] for m in FEED_RATE_METRICS}, 1.0) for c in cells.values()])
        if ens is not None:
            ensemble_items.append(({m: ens[m] for m in FEED_RATE_METRICS}, weight))
        subgroup_summaries.append(
            {
                "subgroup_id": sid,
                "label": sub["label"],
                "weight": round(weight, 4),
                "tags": sub.get("tags", []),
                "models_succeeded": len(cells),
                "ensemble": ens,
                "by_model": cells,
            }
        )

    by_model = {m: agg for m, items in per_model_items.items() if (agg := _weighted_metrics(items))}
    ensemble = _weighted_metrics(ensemble_items)

    model_metric_sets = list(by_model.values())
    spreads = {
        m: round(max(x[m] for x in model_metric_sets) - min(x[m] for x in model_metric_sets), 2)
        if model_metric_sets else 0.0
        for m in (*FEED_RATE_METRICS, "composite")
    }
    # Treat each rate as a Bernoulli share and reuse the multi-model JS distance.
    js_by_metric = {
        m: jensen_shannon_distance_probs([[x[m] / 100.0, 1.0 - x[m] / 100.0] for x in model_metric_sets])
        for m in FEED_RATE_METRICS
    }
    convergence_score = round(1.0 - sum(js_by_metric.values()) / len(js_by_metric), 4) if model_metric_sets else 0.0
    max_spread = max(spreads[m] for m in FEED_RATE_METRICS)
    tier = classify_feed_agreement(max_spread, len(model_metric_sets)) if model_metric_sets else "no_data"

    nobody_gets_it = bool(ensemble and ensemble["comprehension"] < COMPREHENSION_FLAG_THRESHOLD)
    low_comp_subs = [
        s["subgroup_id"]
        for s in subgroup_summaries
        if s["ensemble"] and s["ensemble"]["comprehension"] < COMPREHENSION_FLAG_THRESHOLD
    ]

    return {
        "variant": variant_meta,
        "ensemble": ensemble,
        "by_model": by_model,
        "convergence": {
            "score": convergence_score,
            "js_distance_by_metric": js_by_metric,
            "spread_pp": spreads,
            "max_metric_spread_pp": max_spread,
            "tier": tier,
        },
        "nobody_gets_it": nobody_gets_it,
        "low_comprehension_subgroups": low_comp_subs,
        "confusions": _count_texts(confusions),
        "best_lines": _count_texts(best_lines, 5),
        "weakest_lines": _count_texts(weakest_lines, 5),
        "takeaways": takeaways,
        "subgroups": subgroup_summaries,
    }


def _provenance(manifest: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    model_provenance: dict[str, dict[str, Any]] = {}
    for m in manifest["models"]:
        mlabel = m["label"]
        m_recs = [r for r in records if r["model_label"] == mlabel and r.get("ok")]
        resolved = next((r.get("resolved_model") for r in m_recs if r.get("resolved_model")), m.get("model") or mlabel)
        cli_ver = next((r.get("cli_version") for r in m_recs if r.get("cli_version")), "")
        web_vals = [r.get("web_search_requests") for r in m_recs if r.get("web_search_requests") is not None]
        model_provenance[mlabel] = {
            "provider": m["provider"],
            "requested": m["raw"],
            "resolved_model": resolved,
            "cli_version": cli_ver,
            "web_search_requests": sum(web_vals) if web_vals else None,
        }
    return model_provenance


def analyze_feed_run(manifest: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Rank post variants and measure cross-model agreement for a feed run."""
    study = manifest["study"]
    population = manifest["population"]
    model_labels = [m["label"] for m in manifest["models"]]

    variants_out = [
        _analyze_feed_variant(
            {k: v.get(k) for k in ("id", "label", "text", "slides", "media")},
            population["subgroups"],
            model_labels,
            [r for r in records if r["variant_id"] == v["id"]],
        )
        for v in study["variants"]
    ]

    scored = [v for v in variants_out if v["ensemble"]]
    scored.sort(key=lambda v: v["ensemble"]["composite"], reverse=True)
    ranking = [
        {
            "rank": i + 1,
            "variant_id": v["variant"]["id"],
            "label": v["variant"]["label"],
            **{m: v["ensemble"][m] for m in (*FEED_RATE_METRICS, "composite")},
            "agreement_tier": v["convergence"]["tier"],
            "nobody_gets_it": v["nobody_gets_it"],
        }
        for i, v in enumerate(scored)
    ]

    by_model_ranking: dict[str, list[str]] = {}
    for mlabel in model_labels:
        rows = [(v["variant"]["id"], v["by_model"][mlabel]["composite"]) for v in variants_out if mlabel in v["by_model"]]
        by_model_ranking[mlabel] = [vid for vid, _ in sorted(rows, key=lambda x: x[1], reverse=True)]

    # Do the models agree on the ORDER of the variants? (needs >= 3 variants)
    pairwise: dict[str, float | None] = {}
    for i, a in enumerate(model_labels):
        for b in model_labels[i + 1:]:
            common = [v for v in variants_out if a in v["by_model"] and b in v["by_model"]]
            pairwise[f"{a}|{b}"] = spearman_correlation(
                [v["by_model"][a]["composite"] for v in common],
                [v["by_model"][b]["composite"] for v in common],
            )
    valid = [x for x in pairwise.values() if x is not None]

    ok_count = sum(1 for r in records if r.get("ok"))
    return {
        "kind": "feed",
        "run_id": manifest["run_id"],
        "created_utc": manifest["created_utc"],
        "prompt_version": manifest.get("prompt_version", "unknown"),
        "allow_web": bool(manifest.get("allow_web", False)),
        "model_provenance": _provenance(manifest, records),
        "study": {
            "id": study["id"],
            "title": study["title"],
            "kind": "feed",
            "network": study["network"],
            "format": study.get("format", ""),
            "context": study.get("context", ""),
            # `question` keeps generic readers (portfolio, terminal) working.
            "question": f"{study['network']} · {study.get('format') or 'post'} · {len(study['variants'])} variant(s)",
        },
        "population": {
            "id": population["id"],
            "name": population["name"],
            "geography": population.get("geography", ""),
            "description": population.get("description", ""),
            "subgroup_count": len(population["subgroups"]),
            "population_size": population.get("population_size"),
            "size_label": population.get("size_label", ""),
        },
        "models": model_labels,
        "execution": {
            "total_calls": len(records),
            "succeeded": ok_count,
            "failed": len(records) - ok_count,
            "errors": [
                {
                    "variant_id": r["variant_id"],
                    "subgroup_id": r["subgroup_id"],
                    "model_label": r["model_label"],
                    "error": r.get("error"),
                }
                for r in records
                if not r.get("ok")
            ],
        },
        "feed": {
            "network": study["network"],
            "format": study.get("format", ""),
            "composite_formula": FEED_COMPOSITE_FORMULA,
            "comprehension_flag_threshold": COMPREHENSION_FLAG_THRESHOLD,
            "ranking": ranking,
            "by_model_ranking": by_model_ranking,
            "model_rank_agreement": {
                "pairwise_spearman": pairwise,
                "mean_spearman": round(sum(valid) / len(valid), 4) if valid else None,
                "note": "Spearman between models' variant composites; null with fewer than 3 variants.",
            },
            "variants": variants_out,
        },
    }
