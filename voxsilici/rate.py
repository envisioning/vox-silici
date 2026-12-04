"""Rate studies (kind = "rate"): every model scores every item on every axis, 0-10.

The panel is the models. The output is a per-item ensemble score per axis with
the spread between models, so a reader sees where the panel agrees and where it
splits. Runs land in runs/rate/ and never touch the opinion portfolio.
"""

from __future__ import annotations

import hashlib
import html
import json
import statistics
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from voxsilici.adapters import ModelSpec, ResponseContract, parse_model_spec
from voxsilici.analysis import spearman_correlation
from voxsilici.models import (
    RATE_SCALE_MAX,
    RateItem,
    RateStudy,
    rate_response_schema,
    validate_and_normalize_rate_response,
)

RATE_PROMPT_VERSION = "rate-v1"
RATE_SCHEMA_VERSION = "voxpopuli.rate_result.v1"
# Spread (max - min across models, on the 0-10 scale) at or under which the panel "agrees".
AGREE_SPREAD = 1.5
SPLIT_SPREAD = 3.0


def rate_contract(study: RateStudy) -> ResponseContract:
    axis_ids = [a.id for a in study.axes]
    return ResponseContract(
        rate_response_schema(axis_ids),
        lambda payload: validate_and_normalize_rate_response(payload, axis_ids),
        "scores",
    )


def build_rate_prompt(study: RateStudy, item: RateItem, allow_web: bool = False) -> tuple[str, str]:
    """Return (prompt_text, prompt_sha256) for one (study, item) cell (rate-v1, EN)."""
    axis_ids = [a.id for a in study.axes]
    axes_block = "\n\n".join(
        f"AXIS `{a.id}`: {a.label}\n"
        f"- 0 means: {a.low or 'none of it'}\n"
        f"- 10 means: {a.high or 'all of it'}"
        + (f"\n- Rubric: {a.rubric}" if a.rubric else "")
        for a in study.axes
    )
    epistemic_rule = (
        "- You may use web search; name the sources you relied on in `uncertainty_note`."
        if allow_web
        else (
            "- CLOSED-BOOK REQUIREMENT: Do NOT use web search, browsing, MCP tools, or external lookups. "
            "Score strictly from your own knowledge so the run stays comparable across models."
        )
    )
    note_line = f"- Facts given about it: {item.note}\n" if item.note else ""
    context_block = f"CONTEXT\n{study.context}\n\n" if study.context else ""
    schema_compact = json.dumps(rate_response_schema(axis_ids), indent=2)
    prompt = f"""You are an independent analyst on a rating panel. Several analysts score the same {study.subject}s separately; the panel compares your scores with theirs.
Score ONE {study.subject} on each axis below, on a 0 to 10 scale (decimals allowed).

Method rules:
{epistemic_rule}
- Score what the {study.subject} is and does today as far as you know it, not what it promises.
- Use the whole scale. A 10 is rare and a 0 is common for things that simply lack the property.
- Score each axis on its own: a high score on one axis says nothing about another.
- `rationales`: one short factual sentence per axis naming the features that drove the score. No praise, no adjectives about quality.
- `familiarity`: how well you know this {study.subject}: high, medium, low, or none. If none, still give your best guess and say so.
- `uncertainty_note`: what you are unsure about (versions, platforms, recent changes).

{context_block}{study.subject.upper()} TO SCORE
- Name: {item.name}
{note_line}
AXES

{axes_block}

OUTPUT REQUIREMENTS
Return ONLY a single valid JSON object (no markdown fences, no commentary) matching this JSON Schema:
{schema_compact}
"""
    return prompt, hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def _execute_rate_cell(
    run_id: str,
    study: RateStudy,
    item: RateItem,
    repeat: int,
    model_spec: ModelSpec,
    raw_dir: Path,
    retries: int,
    timeout_s: int,
    allow_web: bool,
) -> dict[str, Any]:
    from voxsilici.runner import _invoke_with_retries, _slugify

    prompt, prompt_sha = build_rate_prompt(study, item, allow_web=allow_web)
    meta = {"kind": "rate", "study_id": study.id, "item_id": item.id, "item_name": item.name,
            "axis_ids": [a.id for a in study.axes], "repeat": repeat}
    result, attempts = _invoke_with_retries(
        model_spec, prompt, retries, timeout_s, allow_web, meta, rate_contract(study)
    )
    raw_name = f"{_slugify(item.id)}__r{repeat}__{_slugify(model_spec.label)}.txt"
    (raw_dir / raw_name).write_text(result.raw_text or (result.error or ""), encoding="utf-8")
    return {
        "schema_version": RATE_SCHEMA_VERSION,
        "kind": "rate",
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": study.id,
        "item_id": item.id,
        "item_name": item.name,
        "repeat": repeat,
        # Kept for the shared progress printer and provenance helpers.
        "subgroup_id": f"r{repeat}",
        "provider": model_spec.provider,
        "model_spec": model_spec.raw,
        "model_label": model_spec.label,
        "resolved_model": result.resolved_model,
        "cli_version": result.cli_version,
        "web_search_requests": result.web_search_requests,
        "prompt_version": RATE_PROMPT_VERSION,
        "prompt_sha256": prompt_sha,
        "allow_web": allow_web,
        "latency_ms": result.latency_ms,
        "attempts": attempts,
        "ok": result.ok,
        "error": result.error,
        "raw_file": f"raw/{raw_name}",
        "response": result.normalized,
    }


def run_rate_study(
    study: RateStudy,
    runs_root: Path,
    model_overrides: list[str] | None = None,
    max_workers: int = 4,
    retries: int = 1,
    timeout_s: int = 120,
    allow_web: bool = False,
    quiet: bool = False,
) -> Path:
    """Execute the (item x repeat x model) rate matrix and emit results, analysis and report.html."""
    from voxsilici.runner import _run_matrix, _slugify

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{ts}_{_slugify(study.id)}"
    run_dir = runs_root / run_id
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    model_specs = [parse_model_spec(m) for m in (model_overrides or study.models)]
    manifest = {
        "run_id": run_id,
        "kind": "rate",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "prompt_version": RATE_PROMPT_VERSION,
        "allow_web": allow_web,
        "study": asdict(study),
        "models": [asdict(ms) for ms in model_specs],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    tasks = [(item, r, m) for item in study.items for r in range(1, study.repeats + 1) for m in model_specs]
    if not quiet:
        mode = "web-enabled" if allow_web else "closed-book"
        print(
            f"[vox] Starting rate run {run_id} ({mode}): {len(study.items)} item(s) x {len(study.axes)} axes "
            f"x {study.repeats} repeat(s) x {len(model_specs)} models = {len(tasks)} calls",
            file=sys.stderr,
        )
    jobs = [
        (lambda item=item, r=r, m=m: _execute_rate_cell(
            run_id, study, item, r, m, raw_dir, retries, timeout_s, allow_web))
        for item, r, m in tasks
    ]
    records = _run_matrix(jobs, max_workers, quiet, "item_id")
    order_item = {it.id: i for i, it in enumerate(study.items)}
    order_mod = {m.label: i for i, m in enumerate(model_specs)}
    records.sort(key=lambda r: (order_item.get(r["item_id"], 999), r["repeat"], order_mod.get(r["model_label"], 999)))
    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    analysis = analyze_rate_run(manifest, records)
    (run_dir / "analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    (run_dir / "report.html").write_text(generate_rate_html_report(analysis), encoding="utf-8")
    return run_dir


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def _tier(spread: float, n_models: int) -> str:
    if n_models < 2:
        return "single_model"
    if spread <= AGREE_SPREAD:
        return "agree"
    if spread <= SPLIT_SPREAD:
        return "mixed"
    return "split"


def analyze_rate_run(manifest: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per item and axis: each model's mean score, the ensemble mean, median and spread.

    A model that answers `familiarity = none` for an item is left out of that
    item's ensemble (its answer stays in by_model, flagged), unless every model
    says none.
    """
    study = manifest["study"]
    axis_ids = [a["id"] for a in study["axes"]]
    model_labels = [m["label"] for m in manifest["models"]]
    ok = [r for r in records if r.get("ok") and r.get("response")]

    items_out = []
    for item in study["items"]:
        recs = [r for r in ok if r["item_id"] == item["id"]]
        by_model: dict[str, Any] = {}
        for ml in model_labels:
            mrecs = [r for r in recs if r["model_label"] == ml]
            if not mrecs:
                continue
            fams = [r["response"]["familiarity"] for r in mrecs]
            by_model[ml] = {
                "scores": {a: round(statistics.mean(r["response"]["scores"][a] for r in mrecs), 2) for a in axis_ids},
                "rationales": mrecs[0]["response"]["rationales"],
                "familiarity": max(set(fams), key=fams.count),
                "uncertainty_note": mrecs[0]["response"]["uncertainty_note"],
            }
        known = {ml: v for ml, v in by_model.items() if v["familiarity"] != "none"} or by_model
        axes_out: dict[str, Any] = {}
        for a in axis_ids:
            vals = [v["scores"][a] for v in known.values()]
            if not vals:
                axes_out[a] = None
                continue
            spread = max(vals) - min(vals)
            axes_out[a] = {
                "mean": round(statistics.mean(vals), 2),
                "median": round(statistics.median(vals), 2),
                "min": round(min(vals), 2),
                "max": round(max(vals), 2),
                "spread": round(spread, 2),
                "std": round(statistics.pstdev(vals), 2),
                "tier": _tier(spread, len(vals)),
            }
        fam_counts = {f: sum(1 for v in by_model.values() if v["familiarity"] == f) for f in ("high", "medium", "low", "none")}
        items_out.append({
            "item": item,
            "models_answered": len(by_model),
            "models_counted": len(known),
            "familiarity": fam_counts,
            "axes": axes_out,
            "by_model": by_model,
        })

    # Do the models order the items the same way on each axis?
    rank_agreement: dict[str, Any] = {}
    model_bias: dict[str, dict[str, float | None]] = {}
    for a in axis_ids:
        pairs: dict[str, float | None] = {}
        for i, m1 in enumerate(model_labels):
            for m2 in model_labels[i + 1:]:
                common = [it for it in items_out if m1 in it["by_model"] and m2 in it["by_model"]]
                pairs[f"{m1}|{m2}"] = spearman_correlation(
                    [it["by_model"][m1]["scores"][a] for it in common],
                    [it["by_model"][m2]["scores"][a] for it in common],
                )
        valid = [x for x in pairs.values() if x is not None]
        rank_agreement[a] = {"pairwise_spearman": pairs, "mean_spearman": round(sum(valid) / len(valid), 4) if valid else None}
        model_bias[a] = {}
        for ml in model_labels:
            diffs = [it["by_model"][ml]["scores"][a] - it["axes"][a]["mean"]
                     for it in items_out if ml in it["by_model"] and it["axes"].get(a)]
            model_bias[a][ml] = round(statistics.mean(diffs), 2) if diffs else None

    from voxsilici.analysis import _provenance

    return {
        "kind": "rate",
        "run_id": manifest["run_id"],
        "created_utc": manifest["created_utc"],
        "prompt_version": manifest.get("prompt_version", RATE_PROMPT_VERSION),
        "allow_web": bool(manifest.get("allow_web", False)),
        "model_provenance": _provenance(manifest, records),
        "study": {
            "id": study["id"],
            "title": study["title"],
            "kind": "rate",
            "subject": study["subject"],
            "context": study.get("context", ""),
            "axes": study["axes"],
            "plot": study.get("plot") or axis_ids[:2],
            "repeats": study.get("repeats", 1),
            "question": f"{len(study['items'])} {study['subject']}(s) x {len(axis_ids)} axes",
        },
        "models": model_labels,
        "scale_max": RATE_SCALE_MAX,
        "thresholds": {"agree_spread": AGREE_SPREAD, "split_spread": SPLIT_SPREAD},
        "execution": {
            "total_calls": len(records),
            "succeeded": len(ok),
            "failed": len(records) - len(ok),
            "errors": [
                {"item_id": r["item_id"], "model_label": r["model_label"], "error": r.get("error")}
                for r in records if not r.get("ok")
            ],
        },
        "rate": {
            "items": items_out,
            "rank_agreement": rank_agreement,
            "model_bias": model_bias,
        },
    }


def print_rate_summary(analysis: dict[str, Any], out=None) -> None:
    out = out or sys.stdout
    study = analysis["study"]
    axis_ids = [a["id"] for a in study["axes"]]
    ex = analysis["execution"]
    print(f"\n=== {study['title']} ({analysis['run_id']}) ===", file=out)
    print(f"Models: {', '.join(analysis['models'])} | calls {ex['succeeded']}/{ex['total_calls']} ok", file=out)
    head = "".join(f"{a[:10]:>16}" for a in axis_ids)
    print(f"  {study['subject'].upper():<24}{head}   FAMILIARITY", file=out)
    for it in analysis["rate"]["items"]:
        cells = ""
        for a in axis_ids:
            ax = it["axes"].get(a)
            cells += f"{'—':>16}" if not ax else f"{ax['mean']:>7.1f} ±{ax['spread'] / 2:<3.1f} {ax['tier'][:5]:<3}"
        fam = it["familiarity"]
        print(f"  {it['item']['name'][:23]:<24}{cells}   h{fam['high']} m{fam['medium']} l{fam['low']} n{fam['none']}", file=out)
    for a in axis_ids:
        ra = analysis["rate"]["rank_agreement"][a]["mean_spearman"]
        bias = ", ".join(f"{m} {b:+.1f}" for m, b in analysis["rate"]["model_bias"][a].items() if b is not None)
        print(f"  [{a}] model rank agreement (mean Spearman): {ra if ra is not None else '—'} | bias: {bias}", file=out)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def generate_rate_html_report(analysis: dict[str, Any]) -> str:
    """Self-contained report: a scatter of the two `plot` axes with model spread, then the full table."""
    study = analysis["study"]
    title = html.escape(study["title"])
    data = json.dumps(analysis).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Vox Silici</title>
<style>
  body {{ margin:0; font:14px/1.5 -apple-system, system-ui, sans-serif; color:#141414; background:#f5f5f5; }}
  main {{ max-width:1100px; margin:0 auto; padding:40px 24px 80px; }}
  h1 {{ font-size:28px; margin:0 0 4px; }} .meta {{ color:#666; margin-bottom:24px; }}
  .plot {{ position:relative; background:#fff; border:1px solid #d6d9df; border-radius:12px; aspect-ratio:1.4/1; margin:16px 0 8px; }}
  .pt {{ position:absolute; transform:translate(-50%,-50%); width:9px; height:9px; border-radius:50%; background:#141414; }}
  .pt.split {{ background:#de5b55; }} .pt.mixed {{ background:#e0a030; }}
  .lab {{ position:absolute; font-size:11px; white-space:nowrap; transform:translate(8px,-50%); color:#333; }}
  .bar {{ position:absolute; background:rgba(0,0,0,.18); }}
  .ax {{ display:flex; justify-content:space-between; color:#666; font-size:12px; }}
  table {{ width:100%; border-collapse:collapse; background:#fff; margin-top:24px; font-size:13px; }}
  th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid #eee; vertical-align:top; }}
  .n {{ font-variant-numeric:tabular-nums; white-space:nowrap; }}
  .tier-split {{ color:#de5b55; }} .tier-mixed {{ color:#b07a10; }} details {{ font-size:12px; color:#444; }}
</style></head><body><main>
<h1>{title}</h1>
<div class="meta" id="meta"></div>
<div class="ax" id="ylab"></div>
<div class="plot" id="plot"></div>
<div class="ax" id="xlab"></div>
<table id="tbl"></table>
</main>
<script>
const A = {data};
const S = A.study, [X, Y] = S.plot, axes = Object.fromEntries(S.axes.map(a => [a.id, a]));
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}})[c]);
document.getElementById("meta").textContent = `${{A.models.join(" · ")}} · ${{A.allow_web ? "web" : "closed-book"}} · ${{A.execution.succeeded}}/${{A.execution.total_calls}} calls · ${{A.created_utc.slice(0,10)}}`;
document.getElementById("ylab").innerHTML = `<b>↑ ${{esc(axes[Y].label)}}</b><span>bars = range across models · red = models split</span>`;
document.getElementById("xlab").innerHTML = `<span>${{esc(axes[X].low)}}</span><b>${{esc(axes[X].label)}} →</b><span>${{esc(axes[X].high)}}</span>`;
const plot = document.getElementById("plot"), M = A.scale_max;
for (const it of A.rate.items) {{
  const x = it.axes[X], y = it.axes[Y]; if (!x || !y) continue;
  const px = v => (v / M * 100) + "%", py = v => (100 - v / M * 100) + "%";
  plot.insertAdjacentHTML("beforeend",
    `<div class="bar" style="left:${{px(x.min)}};width:${{(x.max-x.min)/M*100}}%;top:${{py(y.mean)}};height:1px"></div>` +
    `<div class="bar" style="top:${{py(y.max)}};height:${{(y.max-y.min)/M*100}}%;left:${{px(x.mean)}};width:1px"></div>` +
    `<div class="pt ${{[x.tier,y.tier].includes("split") ? "split" : [x.tier,y.tier].includes("mixed") ? "mixed" : ""}}" style="left:${{px(x.mean)}};top:${{py(y.mean)}}"></div>` +
    `<div class="lab" style="left:${{px(x.mean)}};top:${{py(y.mean)}}">${{esc(it.item.name)}}</div>`);
}}
const ids = S.axes.map(a => a.id);
let h = `<tr><th>${{esc(S.subject)}}</th>${{ids.map(a => `<th>${{esc(axes[a].label)}}</th>`).join("")}}<th>Familiarity</th><th>Per model</th></tr>`;
for (const it of A.rate.items) {{
  h += `<tr><td>${{esc(it.item.name)}}</td>` + ids.map(a => {{ const v = it.axes[a]; return v ? `<td class="n tier-${{v.tier}}">${{v.mean.toFixed(1)}} <small>(${{v.min.toFixed(1)}}–${{v.max.toFixed(1)}})</small></td>` : "<td>—</td>"; }}).join("") +
    `<td class="n">h${{it.familiarity.high}} m${{it.familiarity.medium}} l${{it.familiarity.low}} n${{it.familiarity.none}}</td><td><details><summary>${{Object.keys(it.by_model).length}} models</summary>` +
    Object.entries(it.by_model).map(([m, v]) => `<p><b>${{esc(m)}}</b> (${{v.familiarity}}): ` + ids.map(a => `${{esc(a)}} ${{v.scores[a]}} — ${{esc(v.rationales[a])}}`).join("; ") + `</p>`).join("") + `</details></td></tr>`;
}}
document.getElementById("tbl").innerHTML = h;
</script></body></html>
"""
