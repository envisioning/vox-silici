"""Parallel matrix runner with retries, full provenance JSONL logging, and raw audit trail."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from voxsilici.adapters import (
    FEED_CONTRACT,
    OPINION_CONTRACT,
    AdapterResult,
    ModelSpec,
    ResponseContract,
    invoke_model,
    parse_model_spec,
)
from voxsilici.analysis import analyze_feed_run, analyze_run
from voxsilici.calibration import evaluate_calibration, evaluate_feed_calibration
from voxsilici.models import FeedStudy, FeedVariant, FramingVariant, Population, RateStudy, Study, Subgroup
from voxsilici.prompts import FEED_PROMPT_VERSION, PROMPT_VERSION, build_feed_prompt, build_prompt
from voxsilici.report import generate_html_report

SCHEMA_VERSION = "voxpopuli.result.v1"
FEED_SCHEMA_VERSION = "voxpopuli.feed_result.v1"


def _slugify(value: str) -> str:
    out = "".join(ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in value.lower())
    return out.strip("-") or "study"


def _repeat_suffix(repeats: int, repeat: int) -> str:
    """Raw file suffix. Empty for single-call runs, so their file names stay as before."""
    return f"__r{repeat}" if repeats > 1 else ""


def _with_repeat(record: dict[str, Any], repeats: int, repeat: int) -> dict[str, Any]:
    """Add the repeat index to a result record only when the run repeats cells."""
    if repeats > 1:
        record["repeat"] = repeat
    return record


def _invoke_with_retries(
    model_spec: ModelSpec,
    prompt: str,
    retries: int,
    timeout_s: int,
    allow_web: bool,
    meta: dict[str, Any],
    contract: ResponseContract,
) -> tuple[AdapterResult, int]:
    last_result: AdapterResult | None = None
    attempts = 0
    for attempt in range(1, retries + 2):
        attempts = attempt
        res = invoke_model(
            model_spec, prompt, timeout_s=timeout_s, allow_web=allow_web, meta=meta, contract=contract
        )
        last_result = res
        if res.ok:
            break
    assert last_result is not None
    return last_result, attempts


def _run_matrix(
    jobs: list[Callable[[], dict[str, Any]]],
    max_workers: int,
    quiet: bool,
    item_key: str,
) -> list[dict[str, Any]]:
    """Run cell jobs in a thread pool and print one progress line per finished cell."""
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = [pool.submit(job) for job in jobs]
        completed = 0
        for fut in as_completed(futures):
            rec = fut.result()
            records.append(rec)
            completed += 1
            if not quiet:
                status = "OK" if rec["ok"] else f"ERR: {rec['error']}"
                print(
                    f"  [{completed}/{len(jobs)}] {rec[item_key]} | "
                    f"{rec['subgroup_id']} | {rec['model_label']} -> {status} ({rec['latency_ms']}ms)",
                    file=sys.stderr,
                )
    return records


def _execute_cell(
    run_id: str,
    study: Study,
    population: Population,
    weights: dict[str, float],
    subgroup: Subgroup,
    framing: FramingVariant,
    model_spec: ModelSpec,
    raw_dir: Path,
    retries: int,
    timeout_s: int,
    allow_web: bool,
    repeat: int = 1,
) -> dict[str, Any]:
    prompt, prompt_sha = build_prompt(study, population, subgroup, framing, allow_web=allow_web)
    meta = {
        "study_id": study.id,
        "subgroup_id": subgroup.id,
        "subgroup_tags": subgroup.tags,
        "framing_id": framing.id,
    }
    if study.repeats > 1:
        meta["repeat"] = repeat

    last_result, attempts = _invoke_with_retries(
        model_spec, prompt, retries, timeout_s, allow_web, meta, OPINION_CONTRACT
    )
    raw_name = f"{framing.id}__{subgroup.id}__{_slugify(model_spec.label)}{_repeat_suffix(study.repeats, repeat)}.txt"
    raw_path = raw_dir / raw_name
    raw_path.write_text(last_result.raw_text or (last_result.error or ""), encoding="utf-8")

    return _with_repeat({
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": study.id,
        "study_title": study.title,
        "domain": study.domain,
        "question": study.question,
        "context": study.context,
        "framing_id": framing.id,
        "framing_label": framing.label,
        "framing_text": framing.text,
        "population_id": population.id,
        "subgroup_id": subgroup.id,
        "subgroup_label": subgroup.label,
        "subgroup_weight": round(weights[subgroup.id], 6),
        "subgroup_tags": subgroup.tags,
        "provider": model_spec.provider,
        "model_spec": model_spec.raw,
        "model_label": model_spec.label,
        "resolved_model": last_result.resolved_model,
        "cli_version": last_result.cli_version,
        "web_search_requests": last_result.web_search_requests,
        "prompt_version": PROMPT_VERSION,
        "prompt_language": framing.language or study.language or "en",
        "prompt_sha256": prompt_sha,
        "allow_web": allow_web,
        "latency_ms": last_result.latency_ms,
        "attempts": attempts,
        "ok": last_result.ok,
        "error": last_result.error,
        "raw_file": f"raw/{raw_name}",
        "response": last_result.normalized,
    }, study.repeats, repeat)


def run_study(
    study: Study | FeedStudy | RateStudy,
    population: Population | None,
    runs_root: Path,
    model_overrides: list[str] | None = None,
    max_workers: int = 4,
    retries: int = 1,
    timeout_s: int = 120,
    allow_web: bool = False,
    quiet: bool = False,
    repeats: int | None = None,
) -> Path:
    """Execute the full (framing x subgroup x model x repeat) matrix and emit artifacts + report.html.

    A FeedStudy runs the (variant x subgroup x model x repeat) feed matrix instead (see run_feed_study).
    `repeats` overrides the study's own `repeats` (calls per cell).
    """
    if repeats is not None:
        if repeats < 1:
            raise ValueError("repeats must be >= 1")
        study = replace(study, repeats=repeats)
    if isinstance(study, RateStudy):
        from voxsilici.rate import run_rate_study

        return run_rate_study(
            study, runs_root, model_overrides=model_overrides, max_workers=max_workers,
            retries=retries, timeout_s=timeout_s, allow_web=allow_web, quiet=quiet,
        )
    assert population is not None, "opinion and feed studies need a population"
    if isinstance(study, FeedStudy):
        return run_feed_study(
            study, population, runs_root, model_overrides=model_overrides, max_workers=max_workers,
            retries=retries, timeout_s=timeout_s, allow_web=allow_web, quiet=quiet,
        )
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{ts}_{_slugify(study.id)}"
    run_dir = runs_root / run_id
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    models_raw = model_overrides if model_overrides else study.models
    model_specs = [parse_model_spec(m) for m in models_raw]
    weights = population.normalized_weights()

    # Save frozen study & population snapshot for full reproducibility
    manifest = {
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "prompt_version": PROMPT_VERSION,
        "allow_web": allow_web,
        "repeats": study.repeats,
        "study": asdict(study),
        "population": asdict(population),
        "models": [asdict(ms) for ms in model_specs],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    tasks: list[tuple[FramingVariant, Subgroup, ModelSpec, int]] = [
        (framing, subgroup, mspec, rep)
        for framing in study.framings
        for subgroup in population.subgroups
        for mspec in model_specs
        for rep in range(1, study.repeats + 1)
    ]

    if not quiet:
        mode = "web-enabled" if allow_web else "closed-book"
        print(
            f"[vox] Starting run {run_id} ({mode}): "
            f"{len(study.framings)} framing(s) x {len(population.subgroups)} subgroups "
            f"x {len(model_specs)} models x {study.repeats} repeat(s) = {len(tasks)} calls",
            file=sys.stderr,
        )

    jobs = [
        (
            lambda framing=framing, subgroup=subgroup, mspec=mspec, rep=rep: _execute_cell(
                run_id, study, population, weights, subgroup, framing, mspec,
                raw_dir, retries, timeout_s, allow_web, rep,
            )
        )
        for framing, subgroup, mspec, rep in tasks
    ]
    records = _run_matrix(jobs, max_workers, quiet, "framing_id")

    # Deterministic ordering in results.jsonl
    order_sub = {s.id: i for i, s in enumerate(population.subgroups)}
    order_fr = {f.id: i for i, f in enumerate(study.framings)}
    order_mod = {m.label: i for i, m in enumerate(model_specs)}
    records.sort(
        key=lambda r: (
            order_fr.get(r["framing_id"], 999),
            order_sub.get(r["subgroup_id"], 999),
            order_mod.get(r["model_label"], 999),
            r.get("repeat", 1),
        )
    )

    results_path = run_dir / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    analysis = analyze_run(manifest, records)
    if study.actuals is not None:
        analysis["calibration"] = evaluate_calibration(analysis, study.actuals)
    else:
        analysis["calibration"] = None

    (run_dir / "analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    report_html = generate_html_report(analysis)
    (run_dir / "report.html").write_text(report_html, encoding="utf-8")

    # Keep the linked portfolio hub (runs/index.html) and sibling report links up to date
    from voxsilici.portfolio import build_portfolio

    build_portfolio(runs_root=runs_root, output_path=runs_root / "index.html", relink_reports=True)

    return run_dir


def _execute_feed_cell(
    run_id: str,
    study: FeedStudy,
    population: Population,
    weights: dict[str, float],
    subgroup: Subgroup,
    variant: FeedVariant,
    model_spec: ModelSpec,
    raw_dir: Path,
    retries: int,
    timeout_s: int,
    allow_web: bool,
    repeat: int = 1,
) -> dict[str, Any]:
    prompt, prompt_sha = build_feed_prompt(study, population, subgroup, variant, allow_web=allow_web)
    meta = {
        "kind": "feed",
        "study_id": study.id,
        "subgroup_id": subgroup.id,
        "subgroup_tags": subgroup.tags,
        "variant_id": variant.id,
        "variant_text": variant.text,
    }
    if study.repeats > 1:
        meta["repeat"] = repeat
    last_result, attempts = _invoke_with_retries(
        model_spec, prompt, retries, timeout_s, allow_web, meta, FEED_CONTRACT
    )
    raw_name = f"{variant.id}__{subgroup.id}__{_slugify(model_spec.label)}{_repeat_suffix(study.repeats, repeat)}.txt"
    (raw_dir / raw_name).write_text(last_result.raw_text or (last_result.error or ""), encoding="utf-8")

    return _with_repeat({
        "schema_version": FEED_SCHEMA_VERSION,
        "kind": "feed",
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": study.id,
        "study_title": study.title,
        "network": study.network,
        "format": study.format,
        "variant_id": variant.id,
        "variant_label": variant.label,
        "variant_text": variant.text,
        "variant_slides": variant.slides,
        "variant_media": variant.media,
        "population_id": population.id,
        "subgroup_id": subgroup.id,
        "subgroup_label": subgroup.label,
        "subgroup_weight": round(weights[subgroup.id], 6),
        "subgroup_tags": subgroup.tags,
        "provider": model_spec.provider,
        "model_spec": model_spec.raw,
        "model_label": model_spec.label,
        "resolved_model": last_result.resolved_model,
        "cli_version": last_result.cli_version,
        "web_search_requests": last_result.web_search_requests,
        "prompt_version": FEED_PROMPT_VERSION,
        "prompt_language": study.language or "en",
        "prompt_sha256": prompt_sha,
        "allow_web": allow_web,
        "latency_ms": last_result.latency_ms,
        "attempts": attempts,
        "ok": last_result.ok,
        "error": last_result.error,
        "raw_file": f"raw/{raw_name}",
        "response": last_result.normalized,
    }, study.repeats, repeat)


def run_feed_study(
    study: FeedStudy,
    population: Population,
    runs_root: Path,
    model_overrides: list[str] | None = None,
    max_workers: int = 4,
    retries: int = 1,
    timeout_s: int = 120,
    allow_web: bool = False,
    quiet: bool = False,
) -> Path:
    """Execute the (variant x subgroup x model) feed matrix and emit artifacts + report.html."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{ts}_{_slugify(study.id)}"
    run_dir = runs_root / run_id
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    models_raw = model_overrides if model_overrides else study.models
    model_specs = [parse_model_spec(m) for m in models_raw]
    weights = population.normalized_weights()

    manifest = {
        "run_id": run_id,
        "kind": "feed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "prompt_version": FEED_PROMPT_VERSION,
        "allow_web": allow_web,
        "repeats": study.repeats,
        "study": asdict(study),
        "population": asdict(population),
        "models": [asdict(ms) for ms in model_specs],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    tasks = [
        (variant, subgroup, mspec, rep)
        for variant in study.variants
        for subgroup in population.subgroups
        for mspec in model_specs
        for rep in range(1, study.repeats + 1)
    ]
    if not quiet:
        mode = "web-enabled" if allow_web else "closed-book"
        print(
            f"[vox] Starting feed run {run_id} ({mode}, {study.network}): "
            f"{len(study.variants)} variant(s) x {len(population.subgroups)} subgroups "
            f"x {len(model_specs)} models x {study.repeats} repeat(s) = {len(tasks)} calls",
            file=sys.stderr,
        )

    jobs = [
        (
            lambda variant=variant, subgroup=subgroup, mspec=mspec, rep=rep: _execute_feed_cell(
                run_id, study, population, weights, subgroup, variant, mspec,
                raw_dir, retries, timeout_s, allow_web, rep,
            )
        )
        for variant, subgroup, mspec, rep in tasks
    ]
    records = _run_matrix(jobs, max_workers, quiet, "variant_id")

    order_var = {v.id: i for i, v in enumerate(study.variants)}
    order_sub = {s.id: i for i, s in enumerate(population.subgroups)}
    order_mod = {m.label: i for i, m in enumerate(model_specs)}
    records.sort(
        key=lambda r: (
            order_var.get(r["variant_id"], 999),
            order_sub.get(r["subgroup_id"], 999),
            order_mod.get(r["model_label"], 999),
            r.get("repeat", 1),
        )
    )
    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    analysis = analyze_feed_run(manifest, records)
    analysis["calibration"] = (
        evaluate_feed_calibration(analysis, study.actuals) if study.actuals is not None else None
    )
    (run_dir / "analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    (run_dir / "report.html").write_text(generate_html_report(analysis), encoding="utf-8")

    from voxsilici.portfolio import build_portfolio

    build_portfolio(runs_root=runs_root, output_path=runs_root / "index.html", relink_reports=True)
    return run_dir
