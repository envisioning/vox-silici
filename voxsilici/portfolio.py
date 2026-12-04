"""Bilingual (EN/NL) Civic Editorial portfolio hub generator for Vox Silici."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from voxsilici.report import (
    generate_html_report,
    load_amsterdam_logos,
    load_amsterdam_map,
    load_envisioning_logo,
)


def collect_runs(
    runs_root: Path,
    population_id: str | None = None,
    latest_per_study: bool = True,
    exclude_mock: bool = False,
) -> list[dict[str, Any]]:
    """Load analysis.json files from runs_root with optional filtering."""
    if not runs_root.exists():
        return []

    loaded: list[dict[str, Any]] = []
    for analysis_path in sorted(runs_root.glob("*/analysis.json")):
        try:
            data = json.loads(analysis_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data.get("execution", {}).get("succeeded", 0) <= 0:
            continue
        if population_id and data.get("population", {}).get("id") != population_id:
            continue
        if exclude_mock and all(str(m).startswith("mock:") for m in data.get("models", [])):
            continue
        data["_run_dir_name"] = analysis_path.parent.name
        loaded.append(data)

    if latest_per_study:
        by_key: dict[tuple[str, str], dict[str, Any]] = {}
        for item in loaded:
            key = (item["population"]["id"], item["study"]["id"])
            by_key[key] = item
        loaded = list(by_key.values())

    return loaded


def _build_portfolio_payload(
    title: str,
    subtitle: str,
    runs: list[dict[str, Any]],
) -> dict[str, Any]:
    studies_out: list[dict[str, Any]] = []
    populations_map: dict[str, dict[str, Any]] = {}
    feed_out: list[dict[str, Any]] = []

    for r in runs:
        if r.get("kind") == "feed":
            top = (r.get("feed") or {}).get("ranking") or []
            feed_out.append(
                {
                    "href": f"./{r['_run_dir_name']}/report.html",
                    "title": r["study"]["title"],
                    "network": r["feed"]["network"],
                    "format": r["feed"]["format"],
                    "population_name": r["population"]["name"],
                    "models": r["models"],
                    "created_utc": r["created_utc"],
                    "top_variant": top[0]["label"] if top else None,
                    "variant_count": len(r["feed"]["variants"]),
                }
            )
            continue
        fr0 = next((f for f in r["framings"] if f["framing"]["id"] == "prompt_nl"), r["framings"][0])
        hl = fr0["headline"]
        pop = r["population"]
        pop_size = pop.get("population_size")
        if pop_size is None and pop["id"] == "amsterdam_stadsdelen_8":
            pop_size = 934374
        populations_map.setdefault(
            pop["id"],
            {
                "id": pop["id"],
                "name": pop["name"],
                "geography": pop.get("geography", ""),
                "population_size": pop_size,
                "size_label": pop.get("size_label", ""),
                "subgroups": [
                    {"id": s["subgroup_id"], "label": s["label"], "weight": s["weight"]}
                    for s in fr0["subgroups"]
                ],
            },
        )

        cal = r.get("calibration")
        cal_summary = None
        if cal and cal.get("leaderboard"):
            ens_row = next((x for x in cal["leaderboard"] if x["predictor"] == "ensemble"), cal["leaderboard"][0])
            cal_summary = {
                "source": cal["actuals_meta"]["source"],
                "headline_mae_pp": ens_row["overall"]["bucket_mae_pp"] if ens_row.get("overall") else None,
                "subgroup_mae_pp": ens_row["subgroups"]["avg_bucket_mae_pp"] if ens_row.get("subgroups") else None,
                "rank_rho": ens_row["subgroups"]["rank_correlation_spearman"] if ens_row.get("subgroups") else None,
            }

        st = r["study"]
        studies_out.append(
            {
                "run_id": r["run_id"],
                "dir_name": r["_run_dir_name"],
                "href": f"./{r['_run_dir_name']}/report.html",
                "created_utc": r["created_utc"],
                "study_id": st["id"],
                "title": st["title"],
                "title_en": st.get("title_en"),
                "title_nl": st.get("title_nl"),
                "domain": st.get("domain", "general"),
                "question": st["question"],
                "question_en": st.get("question_en"),
                "question_nl": st.get("question_nl"),
                "population_id": pop["id"],
                "population_name": pop["name"],
                "models": r["models"],
                "model_provenance": r.get("model_provenance", {}),
                "calls_succeeded": r.get("execution", {}).get("succeeded", 0),
                "is_mock": all(str(m).startswith("mock:") for m in r["models"]),
                "allow_web": bool(r.get("allow_web", False)),
                "prompt_version": r.get("prompt_version", "unknown"),
                "framing_count": len(r["framings"]),
                "headline": hl,
                "fault_lines": fr0["fault_lines"],
                "subgroups": {
                    s["subgroup_id"]: {
                        "label": s["label"],
                        "mean_score": s["ensemble"]["mean_score"],
                        "net_support": s["ensemble"]["net_support"],
                        "salience": s["ensemble"]["salience"],
                        "convergence": s["convergence"]["score"],
                        "tier": s["convergence"]["tier"],
                        "fault_line": s["convergence"]["fault_line"],
                    }
                    for s in fr0["subgroups"]
                },
                "calibration": cal_summary,
            }
        )

    payload: dict[str, Any] = {
        "title": title,
        "subtitle": subtitle,
        "populations": list(populations_map.values()),
        "studies": studies_out,
    }
    if feed_out:
        payload["feed_runs"] = feed_out
    return payload


def _feed_runs_section(feed_runs: list[dict[str, Any]]) -> str:
    """Static list of feed-test runs under the opinion hub (feed runs have no framings)."""
    if not feed_runs:
        return ""
    esc = html.escape
    items = "".join(
        f'<li><a href="{esc(f["href"])}">{esc(f["title"])}</a> '
        f'<span style="color:#59606d">· {esc(f["network"])} · {esc(f["format"] or "post")} · '
        f'{f["variant_count"]} variants · {esc(f["population_name"])} · top: {esc(str(f["top_variant"]))}</span></li>'
        for f in feed_runs
    )
    return "\n" + (
        '<div class="wrap" style="padding-top:0"><div style="background:#fff;border:1px solid #d6d9df;padding:18px 20px">'
        f'<h2 style="margin:0 0 10px;font-size:15px">Feed tests ({len(feed_runs)})</h2>'
        f'<ul style="margin:0;padding-left:18px;font-size:13.5px;line-height:1.7">{items}</ul></div></div>'
    )


def generate_portfolio_html(payload: dict[str, Any]) -> str:
    """Render self-contained EN/NL Civic Editorial portfolio hub linking all study reports."""
    title = html.escape(payload["title"])
    safe_json = json.dumps(payload).replace("</", "<\\/")
    logos_json = json.dumps(load_amsterdam_logos()).replace("</", "<\\/")
    has_ams = any(p.get("id") == "amsterdam_stadsdelen_8" for p in payload.get("populations", []))
    map_json = json.dumps(load_amsterdam_map() if has_ams else None).replace("</", "<\\/")
    env_logo_json = json.dumps(load_envisioning_logo()).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="nl">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title}</title>
<style>
  :root {{
    --bg: #f5f5f5;
    --surface: #ffffff;
    --surface-2: #f9fafb;
    --border: #d6d9df;
    --border-strong: #191919;
    --text: #141414;
    --muted: #59606d;
    --civic-blue: #004699;
    --civic-blue-hover: #003370;
    --ams-red: #ec0000;
    --so: #b91c1c;
    --op: #f59e0b;
    --ne: #cbd5e1;
    --su: #5eead4;
    --ss: #006837;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "Avenir Next", "Inter", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
    font-weight: 400;
    -webkit-font-smoothing: antialiased;
  }}
  .brand-stripe {{
    height: 4px;
    background: linear-gradient(90deg, var(--ams-red) 0%, var(--ams-red) 140px, var(--civic-blue) 140px, var(--civic-blue) 100%);
  }}
  .top-bar {{ background: var(--surface); border-bottom: 1px solid var(--border); }}
  .top-bar-inner {{
    max-width: 1260px; margin: 0 auto; padding: 11px 24px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
    font-size: 13px;
  }}
  .brand-lockup {{
    display: inline-flex; align-items: center; gap: 14px;
    font-weight: 600; letter-spacing: 0.01em; color: var(--text);
  }}
  .ams-logo-svg {{ height: 34px; width: auto; display: block; }}
  .brand-divider {{ width: 1px; height: 24px; background: var(--border); display: inline-block; }}
  .lang-switch {{
    display: inline-flex; border: 1px solid var(--border-strong); border-radius: 2px; overflow: hidden;
    background: var(--surface);
  }}
  .lang-btn {{
    border: none; background: transparent; color: var(--text); padding: 4px 11px;
    font-size: 11.5px; font-weight: 600; cursor: pointer; letter-spacing: 0.04em;
  }}
  .lang-btn.active {{ background: var(--border-strong); color: #ffffff; }}
  .wrap {{ max-width: 1260px; margin: 0 auto; padding: 28px 24px 72px; }}
  header {{
    background: var(--surface); border: 1px solid var(--border); border-left: 4px solid var(--ams-red);
    padding: 22px 24px; margin-bottom: 22px;
  }}
  h1 {{ margin: 0 0 8px; font-size: 27px; font-weight: 600; letter-spacing: -0.01em; color: #000; line-height: 1.25; }}
  .subtitle {{ margin: 0; color: var(--muted); font-size: 15px; max-width: 860px; font-weight: 400; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 18px 0 22px; align-items: center; }}
  .tab {{
    background: var(--surface); color: var(--text); border: 1px solid var(--border);
    border-radius: 2px; padding: 8px 15px; cursor: pointer; font-size: 13px; font-weight: 600;
  }}
  .tab:hover {{ border-color: var(--civic-blue); color: var(--civic-blue); }}
  .tab.active {{ background: var(--civic-blue); color: #ffffff; border-color: var(--civic-blue); }}
  .grid-4 {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 2px;
    padding: 18px 20px;
  }}
  .kpi-card {{ border-top: 3px solid var(--civic-blue); }}
  .kpi-label {{ font-size: 12.5px; color: var(--muted); font-weight: 500; margin-bottom: 4px; }}
  .card h2 {{
    margin: 0 0 14px; font-size: 13.5px; letter-spacing: 0.01em;
    color: var(--text); font-weight: 600; border-bottom: 1px solid #eceef2; padding-bottom: 8px;
  }}
  .section {{ margin-bottom: 22px; }}
  .stat-val {{ font-size: 28px; font-weight: 600; margin: 2px 0; color: #000; }}
  .stat-sub {{ font-size: 12px; color: var(--muted); }}
  .study-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(350px, 1fr)); gap: 14px;
  }}
  .study-card {{
    display: block; text-decoration: none; color: inherit;
    background: var(--surface-2); border: 1px solid var(--border); border-top: 3px solid var(--border-strong);
    border-radius: 2px; padding: 16px; transition: border-color 0.12s, background 0.12s;
  }}
  .study-card:hover {{ border-color: var(--civic-blue); border-top-color: var(--ams-red); background: #ffffff; }}
  .study-card h3 {{ margin: 8px 0 6px; font-size: 16px; color: #000; font-weight: 600; line-height: 1.3; }}
  .study-q {{ font-size: 13px; color: #374151; margin: 0 0 10px; }}
  .pill {{
    display: inline-block; font-size: 11px; color: var(--text); background: var(--surface);
    border: 1px solid var(--border); border-radius: 2px; padding: 2px 8px; margin-right: 5px; font-weight: 500;
  }}
  .pill.live {{ border-color: #86efac; color: #006837; background: #dcfce7; font-weight: 600; }}
  .pill.mock {{ border-color: #cbd5e1; color: #475569; background: #f1f5f9; }}
  .pill.cal {{ border-color: #93c5fd; color: var(--civic-blue); background: #eef4fc; font-weight: 600; }}
  .bar {{
    display: flex; gap: 1.5px; height: 20px; width: 100%; border-radius: 2px; overflow: hidden;
    background: #eef0f4; margin: 8px 0;
  }}
  .bar-seg {{
    display: flex; align-items: center; justify-content: center;
    font-size: 10.5px; font-weight: 600; overflow: hidden; white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }}
  .seg-so {{ background: var(--so); color: #fff; }}
  .seg-op {{ background: var(--op); color: #1c1006; }}
  .seg-ne {{ background: var(--ne); color: #1e293b; }}
  .seg-su {{ background: var(--su); color: #042f2e; }}
  .seg-ss {{ background: var(--ss); color: #fff; }}
  .legend {{
    display: flex; flex-wrap: wrap; gap: 18px; font-size: 12.5px; color: var(--text);
    margin-top: 14px; padding-top: 10px; border-top: 1px solid #eceef2;
  }}
  .legend span {{ display: inline-flex; align-items: center; gap: 7px; font-weight: 400; }}
  .dot {{ width: 12px; height: 12px; border-radius: 2px; display: inline-block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th, td {{ padding: 10px 8px; border-bottom: 1px solid #e5e7eb; text-align: left; vertical-align: top; }}
  th {{
    color: var(--text); font-size: 12px; letter-spacing: 0.01em;
    font-weight: 600; background: var(--surface-2); border-bottom: 2px solid var(--border-strong);
    vertical-align: bottom;
  }}
  table.matrix-table {{ table-layout: fixed; min-width: 960px; }}
  table.matrix-table th:first-child, table.matrix-table td:first-child {{ width: 138px; }}
  table.matrix-table th:not(:first-child), table.matrix-table td:not(:first-child) {{ text-align: center; }}
  a.cell-link {{
    text-decoration: none; color: inherit; display: flex; flex-direction: column;
    align-items: center; gap: 5px; padding: 4px 2px; border-radius: 2px;
  }}
  a.cell-link:hover {{ background: #eef4fc; }}
  .cell-meta {{ font-size: 11px; color: var(--muted); white-space: nowrap; font-variant-numeric: tabular-nums; }}
  .score-chip {{
    display: inline-block; font-weight: 600; padding: 3px 8px; border-radius: 2px;
    font-variant-numeric: tabular-nums; width: 64px; text-align: center;
  }}
  .card-head {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px;
    border-bottom: 1px solid #eceef2; padding-bottom: 8px; margin-bottom: 14px;
  }}
  .card-head h2 {{ border-bottom: none; padding-bottom: 0; margin: 0; }}
  .card-hint {{ font-size: 12px; color: var(--muted); }}
  .num {{ font-variant-numeric: tabular-nums; }}
  strong {{ font-weight: 600; }}
  .disclaimer {{
    margin-top: 28px; padding: 12px 16px; background: var(--surface); border: 1px solid var(--border);
    border-left: 3px solid var(--civic-blue); font-size: 12px; color: var(--muted);
  }}
  .glossary-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px;
    margin-top: 14px;
  }}
  .glossary-item {{
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 2px;
    padding: 12px 14px;
  }}
  .glossary-term {{ font-size: 13px; font-weight: 600; color: #000; margin-bottom: 4px; }}
  .glossary-def {{ font-size: 12.5px; color: #374151; margin: 0; line-height: 1.5; }}
  .baseline-box {{
    background: #eef4fc; border: 1px solid #bfdbfe; border-left: 3px solid var(--civic-blue);
    padding: 12px 15px; border-radius: 2px; font-size: 13px; color: #1e293b;
  }}
  .top-right-group {{ display: flex; align-items: center; gap: 16px; }}
  .top-right-group a {{ color: var(--civic-blue); text-decoration: none; font-weight: 500; }}
  .top-right-group a:hover {{ text-decoration: underline; }}
  .findings-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); gap: 14px;
  }}
  .finding-card {{
    background: var(--surface-2); border: 1px solid var(--border); border-left: 3px solid var(--civic-blue);
    border-radius: 2px; padding: 14px 16px; display: flex; flex-direction: column; justify-content: space-between;
  }}
  .finding-kicker {{ font-size: 11.5px; font-weight: 600; color: var(--civic-blue); margin-bottom: 4px; }}
  .finding-card h3 {{ margin: 0 0 6px; font-size: 14.5px; font-weight: 600; color: #000; line-height: 1.3; }}
  .finding-card p {{ margin: 0 0 10px; font-size: 12.8px; color: #374151; line-height: 1.5; }}
  .finding-link {{ font-size: 12px; font-weight: 600; color: var(--civic-blue); text-decoration: none; }}
  .finding-link:hover {{ text-decoration: underline; }}
  .next-step-bar {{
    margin-top: 14px; padding: 11px 14px; background: #eef4fc; border: 1px solid #bfdbfe;
    border-radius: 2px; font-size: 12.8px; color: #1e293b;
  }}
  .map-tabs {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }}
  .map-tab {{
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 2px; padding: 6px 12px; cursor: pointer; font-size: 12.5px; font-weight: 500;
  }}
  .map-tab:hover {{ border-color: var(--civic-blue); color: var(--civic-blue); }}
  .map-tab.active {{ background: var(--civic-blue); color: #ffffff; border-color: var(--civic-blue); font-weight: 600; }}
  .map-layout {{
    display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(280px, 1fr); gap: 20px;
    align-items: start;
  }}
  @media (max-width: 880px) {{ .map-layout {{ grid-template-columns: 1fr; }} }}
  .ams-map-wrap {{
    background: #eef3f8; border: 1px solid var(--border); border-radius: 2px; padding: 10px;
  }}
  .ams-map-svg {{ width: 100%; height: auto; display: block; }}
  .ams-dist {{
    stroke: #ffffff; stroke-width: 1.8; cursor: pointer; transition: opacity 0.12s, stroke-width 0.12s;
  }}
  .ams-dist:hover {{ opacity: 0.9; stroke: #141414; stroke-width: 2.2; }}
  .ams-dist.selected {{ stroke: #004699; stroke-width: 3; }}
  .ams-nonres {{ fill: #dde3ea; stroke: #ffffff; stroke-width: 1.5; }}
  .ams-lbl {{
    font-size: 11px; font-weight: 600; text-anchor: middle; pointer-events: none;
    paint-order: stroke; stroke-width: 3px; stroke-linejoin: round;
  }}
  .ams-val {{
    font-size: 10.5px; font-weight: 600; text-anchor: middle; pointer-events: none;
    paint-order: stroke; stroke-width: 3px; stroke-linejoin: round; font-variant-numeric: tabular-nums;
  }}
  .map-legend {{
    display: flex; align-items: center; gap: 10px; margin-top: 10px; font-size: 11.5px; color: var(--muted);
  }}
  .map-grad {{
    flex: 1; height: 9px; border-radius: 2px;
    background: linear-gradient(90deg, #c8232c 0%, #fb923c 25%, #e2e8f0 50%, #5eead4 75%, #006837 100%);
  }}
  .map-panel {{
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 2px; padding: 16px;
  }}
  .map-panel h3 {{ margin: 0 0 2px; font-size: 17px; font-weight: 600; color: #000; }}
  .map-kv {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 12px 0 14px; }}
  .map-kv-box {{ background: var(--surface); border: 1px solid var(--border); padding: 8px 10px; border-radius: 2px; }}
  .mini-policy-row {{
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    padding: 5px 6px; border-bottom: 1px solid #e5e7eb; font-size: 12.5px; cursor: pointer;
  }}
  .mini-policy-row:hover {{ background: #eef4fc; }}
  .mini-policy-row.active {{ background: #e6effa; font-weight: 600; }}
  .mini-policy-row:last-child {{ border-bottom: none; }}
  .open-study-btn {{
    display: inline-block; margin-top: 12px; padding: 7px 12px; background: var(--civic-blue);
    color: #fff; text-decoration: none; font-size: 12.5px; font-weight: 600; border-radius: 2px;
  }}
  .open-study-btn:hover {{ background: var(--civic-blue-hover); }}
  .site-footer {{
    margin-top: 32px; padding: 20px 22px; background: var(--surface); border: 1px solid var(--border);
    border-top: 2px solid var(--border-strong); border-radius: 2px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 18px;
  }}
  .footer-text {{ max-width: 720px; font-size: 12.5px; color: var(--muted); line-height: 1.55; }}
  .footer-text strong {{ color: var(--text); }}
  .footer-brand {{ display: inline-flex; flex-direction: column; align-items: flex-end; gap: 6px; text-decoration: none; color: var(--muted); font-size: 11.5px; }}
  .envisioning-logo-svg {{ height: 16px; width: auto; display: block; opacity: 0.9; }}
  .footer-brand:hover .envisioning-logo-svg {{ opacity: 1; }}
</style>
</head>
<body>
<div class="brand-stripe"></div>
<div id="topbar"></div>
<div class="wrap" id="app"></div>{_feed_runs_section(payload.get("feed_runs") or [])}
<script id="portfolio-data" type="application/json">{safe_json}</script>
<script id="portfolio-logos" type="application/json">{logos_json}</script>
<script id="portfolio-map" type="application/json">{map_json}</script>
<script id="portfolio-env-logo" type="application/json">{env_logo_json}</script>
<script>
const DATA = JSON.parse(document.getElementById("portfolio-data").textContent);
const LOGOS = JSON.parse(document.getElementById("portfolio-logos").textContent);
const AMS_MAP = JSON.parse(document.getElementById("portfolio-map").textContent);
const ENV_LOGO = JSON.parse(document.getElementById("portfolio-env-logo").textContent);
const BUCKETS = ["strongly_oppose", "oppose", "neutral", "support", "strongly_support"];
const BUCKET_CLASS = ["seg-so", "seg-op", "seg-ne", "seg-su", "seg-ss"];

const I18N = {{
  en: {{
    brand: "Vox Silici",
    titleEn: DATA.populations.length === 1 && DATA.populations[0].id === "amsterdam_stadsdelen_8"
      ? "Policy Perceptions by District"
      : DATA.title,
    subtitleEn: DATA.populations.length === 1 && DATA.populations[0].id === "amsterdam_stadsdelen_8"
      ? `An experimental research project by Envisioning — multi-model opinion simulations across ${{DATA.studies.length}} Amsterdam policy topics, weighted across all eight districts.`
      : DATA.subtitle,
    methLink: "Methodology & Glossary",
    findingsLink: "Key Findings",
    allPop: "All Populations",
    linkedStudies: "Policy Studies",
    clickStudy: "Click any study to inspect full breakdown",
    avgConv: "Avg Cross-Model Convergence",
    acrossMulti: "Across {{n}} multi-model runs",
    modeledPop: "Modeled Population",
    segmentsWeighted: "{{n}} O&S-weighted districts",
    segmentsGeneric: "{{n}} stratified segments",
    totalSims: "Model Runs",
    simsSub: "3 independent frontier models",
    calibratedStudies: "Calibrated Studies",
    scoredActuals: "Scored against survey actuals",
    matrixTitle: "District × Policy Matrix",
    matrixHint: "Click any cell to open full breakdown",
    mapTitle: "Amsterdam District Map",
    mapHint: "Select a policy topic above and click any district to compare",
    mapSource: "Boundaries: Gemeente Amsterdam Open Data (WFS)",
    mapOppose: "Oppose proposal (-1.0)",
    mapSupport: "Support proposal (+1.0)",
    salience: "Salience",
    acrossTopics: "All proposals in this district",
    openStudy: "Open full study →",
    subgroupCol: "District",
    shortCols: {{
      amsterdam_tourism_caps: "Cap tourism",
      amsterdam_autoluw_bilingual: "Cut street parking",
      amsterdam_autoluw_parking: "Cut street parking",
      amsterdam_vuurwerkverbod: "Ban fireworks",
      amsterdam_fatbike_rules: "Regulate fatbikes",
      amsterdam_housing_midrent: "Keep 40-40-20 rule",
      amsterdam_zero_emission_2030: "Ban petrol cars (2030)",
      amsterdam_ai_handhaving: "AI camera enforcement",
      amsterdam_hoogbouw_groen: "Build taller vs. 15% green",
      amsterdam_zero_emission_packages: "Petrol ban: 3 packages",
    }},
    weightWord: "weight",
    studiesTitle: "Studies in Portfolio",
    noMatch: "No matching studies.",
    mockBadge: "Mock Fixture",
    liveWeb: "With web search",
    calBadge: "Calibrated · MAE",
    modelsWord: "models",
    net: "Net",
    conv: "Conv",
    range: "Range",
    biasTitle: "Cross-Study Model Prior Comparison",
    biasNote: "Systematic offsets across all studies reveal each model's baseline tendency — illustrating why a multi-model ensemble is more reliable than any single provider.",
    modelCol: "Model & CLI Version",
    studiesCol: "Studies",
    avgMeanCol: "Avg Headline Mean",
    avgOffsetCol: "Avg Offset vs. Ensemble",
    footerLead: "Made with Vox Silici, an open-source research tool by Envisioning.",
    footerBody: "Not an official City of Amsterdam publication. Created to explore how multi-model ensembles can pre-test policy framing and district fault lines ahead of probability-sampled O&S / Burgerpanel surveys.",
    footerBy: "An experiment by",
    methTitle: "Methodology & Glossary",
    methBaseline: "<strong>Baseline protocol:</strong> All studies run across three independent frontier language models (<code>gpt-6-luna</code>, <code>claude-opus-5-5</code>, <code>gemini-4-neon-medium</code>) with <strong>web search disabled</strong> — models reason solely from internal knowledge and cannot look up published polls. Rather than roleplaying individual personas, each model estimates the full 5-bucket opinion distribution per district, weighted by official O&amp;S 2025 population shares (~934,374 residents). Vox Silici is designed as a rapid pre-fielding wind tunnel to complement — never replace — probability-sampled municipal research (O&amp;S / Burgerpanel).",
    glossary: [
      ["Score (−2.00 to +2.00)", "Expected stance calculated directly from the 5-bucket distribution (Strongly Oppose = −2, Oppose = −1, Neutral = 0, Support = +1, Strongly Support = +2)."],
      ["Net (pp)", "Net support in percentage points: (% Support + % Strongly Support) minus (% Oppose + % Strongly Oppose). Ranges from −100 to +100."],
      ["Convergence (Conv.)", "Cross-model agreement from 0% to 100%, computed as 1 − √(normalized Jensen-Shannon divergence) across models. High (≥85%) means all models independently predict a similar distribution; low (<72%) flags model disagreement where real polling adds the most value."],
      ["Salience (0–100%)", "Estimated day-to-day relevance and intensity of the issue for a district. Low-salience opinions are softer and more sensitive to framing or media coverage."],
      ["Range", "Spread between the highest-scoring and lowest-scoring district in a study — measures how geographically polarized a policy is across the city."],
      ["Fault Lines & Frames", "Each district is classified as Consensus Support/Oppose, Internally Divided (models agree residents are split), or Model Disagreement (low confidence). Frames use a 20-tag taxonomy separating shared reasoning (≥2 models) from single-model accents."],
    ],
    buckets: ["Strongly Oppose", "Oppose", "Neutral", "Support", "Strongly Support"],
  }},
  nl: {{
    brand: "Vox Silici",
    titleEn: DATA.populations.length === 1 && DATA.populations[0].id === "amsterdam_stadsdelen_8"
      ? "Beleidspercepties per stadsdeel"
      : DATA.title,
    subtitleEn: `Een experimenteel onderzoeksproject van Envisioning — multi-model opiniesimulaties over ${{DATA.studies.length}} actuele Amsterdamse beleidsthema’s, gewogen naar alle acht stadsdelen.`,
    methLink: "Methodologie & begrippen",
    findingsLink: "Bevindingen",
    allPop: "Alle populaties",
    linkedStudies: "Beleidsthema's",
    clickStudy: "Klik op een studie voor de volledige analyse",
    avgConv: "Gem. model-convergentie",
    acrossMulti: "Over {{n}} multi-model studies",
    modeledPop: "Gemodelleerde populatie",
    segmentsWeighted: "{{n}} stadsdelen · O&S-gewogen",
    segmentsGeneric: "{{n}} gestratificeerde segmenten",
    totalSims: "Modelmetingen",
    simsSub: "3 onafhankelijke taalmodellen",
    calibratedStudies: "Gekalibreerde studies",
    scoredActuals: "Getoetst aan werkelijke peilingen",
    matrixTitle: "Stadsdeel × Beleidsmatrix",
    matrixHint: "Klik op een cel voor de volledige analyse",
    mapTitle: "Kaart van Amsterdam per stadsdeel",
    mapHint: "Kies een thema hierboven en klik op een stadsdeel om te vergelijken",
    mapSource: "Kaartgrenzen: Gemeente Amsterdam Open Data (WFS)",
    mapOppose: "Tegen voorstel (-1,0)",
    mapSupport: "Voor voorstel (+1,0)",
    salience: "Belang",
    acrossTopics: "Alle voorstellen in dit stadsdeel",
    openStudy: "Open volledige studie →",
    subgroupCol: "Stadsdeel",
    shortCols: {{
      amsterdam_tourism_caps: "Toerisme beperken",
      amsterdam_autoluw_bilingual: "Minder parkeren",
      amsterdam_autoluw_parking: "Minder parkeren",
      amsterdam_vuurwerkverbod: "Vuurwerkverbod",
      amsterdam_fatbike_rules: "Fatbike-regels",
      amsterdam_housing_midrent: "40-40-20 behouden",
      amsterdam_zero_emission_2030: "Benzine weren (2030)",
      amsterdam_ai_handhaving: "AI-handhaving",
      amsterdam_hoogbouw_groen: "Hoogbouw vs. 15% groen",
      amsterdam_zero_emission_packages: "Uitstootvrij: 3 pakketten",
    }},
    weightWord: "gewicht",
    studiesTitle: "Studies in dit portfolio",
    noMatch: "Geen overeenkomende studies.",
    mockBadge: "Test-simulatie (Mock)",
    liveWeb: "Met websearch",
    calBadge: "Gekalibreerd · MAE",
    modelsWord: "modellen",
    net: "Netto",
    conv: "Conv.",
    range: "Bereik",
    biasTitle: "Modelvergelijking over alle studies heen",
    biasNote: "Structurele afwijkingen over alle studies laten het basisprofiel van elk taalmodel zien — en waarom een 3-model-ensemble betrouwbaarder is dan één enkel model.",
    modelCol: "Model & CLI-versie",
    studiesCol: "Studies",
    avgMeanCol: "Gem. totaalscore",
    avgOffsetCol: "Gem. afwijking t.o.v. ensemble",
    footerLead: "Gemaakt met Vox Silici, een open-source onderzoekstool van Envisioning.",
    footerBody: "Geen officiële publicatie van de Gemeente Amsterdam. Ontwikkeld om te verkennen hoe multi-model ensembles beleidsformuleringen en stadsdeelbreuklijnen kunnen voorverkennen naast representatief O&S-onderzoek of het Burgerpanel.",
    footerBy: "Een project van",
    methTitle: "Methodologie & begrippenlijst",
    methBaseline: "<strong>Basisopzet:</strong> Alle studies draaien op drie onafhankelijke taalmodellen (<code>gpt-6-luna</code>, <code>claude-opus-5-5</code>, <code>gemini-4-neon-medium</code>) met <strong>websearch uitgeschakeld</strong> — modellen redeneren uitsluitend vanuit eigen kennis en kunnen geen gepubliceerde peilingen opzoeken. In plaats van individuele karikaturen te spelen, schat elk model de volledige 5-punts verdeling per stadsdeel, gewogen naar O&amp;S-inwoneraantallen 2025 (~934.374 inwoners). Vox Silici fungeert als snelle beleidswindtunnel vóór en naast — nooit ter vervanging van — representatief O&amp;S-onderzoek of het Burgerpanel.",
    glossary: [
      ["Score (−2,00 tot +2,00)", "Gewogen gemiddelde positie berekend uit de 5-puntsverdeling (Sterk tegen = −2, Tegen = −1, Neutraal = 0, Voor = +1, Sterk voor = +2)."],
      ["Netto (pp)", "Netto steun in procentpunten: (% Voor + % Sterk voor) minus (% Tegen + % Sterk tegen). Loopt van −100 tot +100."],
      ["Convergentie (Conv.)", "Mate van overeenstemming tussen de 3 modellen (0–100%), berekend via 1 − √(genormaliseerde Jensen-Shannon-divergentie). Hoog (≥85%) betekent dat modellen onafhankelijk een vergelijkbare verdeling voorspellen; laag (<72%) markeert onzekerheid waar echt veldonderzoek het meest oplevert."],
      ["Belang / Urgentie (0–100%)", "Ingeschatte mate waarin het thema dagelijks leeft bij bewoners van een stadsdeel. Bij laag belang zijn meningen zachter en gevoeliger voor framing."],
      ["Bereik (Range)", "Verschil tussen het hoogst en laagst scorende stadsdeel binnen een studie — laat zien hoe sterk een maatregel de stad geografisch verdeelt."],
      ["Breuklijnen & Frames", "Elk stadsdeel wordt ingedeeld als Consensus voor/tegen, Intern verdeeld (modellen zien een echte splitsing) of Modellen oneens (lage zekerheid). Frames gebruiken een vaste taxonomie van 20 thema's om gedeelde argumenten (≥2 modellen) van unieke accenten te scheiden."],
    ],
    buckets: ["Sterk tegen", "Tegen", "Neutraal", "Voor", "Sterk voor"],
  }},
}};

const urlLang = new URLSearchParams(window.location.search).get("lang");
let lang = (urlLang === "nl" || urlLang === "en")
  ? urlLang
  : (localStorage.getItem("vox_silici_lang") || "nl");

let activePop = DATA.populations.length === 1
  ? DATA.populations[0].id
  : (DATA.populations.some(p => p.id === "amsterdam_stadsdelen_8") ? "amsterdam_stadsdelen_8" : "all");
let activeMapStudyId = DATA.studies.find(s => s.study_id === "amsterdam_autoluw_bilingual")?.study_id
  || DATA.studies[0]?.study_id
  || null;
let activeMapDistrictId = "centrum";

function t(k) {{ return I18N[lang][k] ?? I18N.en[k] ?? k; }}
function locField(obj, base) {{
  const keyed = obj?.[`${{base}}_${{lang}}`];
  if (keyed) return keyed;
  const raw = String(obj?.[base] ?? "");
  if (raw.includes(" / ")) {{
    const [enPart, nlPart] = raw.split(" / ", 2);
    return lang === "nl" ? nlPart.trim() : enPart.trim();
  }}
  return raw;
}}
function studyHref(s) {{
  const p = window.location.pathname;
  // Support cleanUrls subpath hosting (e.g. /vox-silici-amsterdam without trailing slash)
  if (!p.endsWith("/") && !p.endsWith(".html") && p.length > 1) {{
    const seg = p.split("/").pop();
    return `${{seg}}/${{s.dir_name}}/report.html`;
  }}
  return s.href;
}}
function setLang(next) {{
  lang = next;
  localStorage.setItem("vox_silici_lang", next);
  document.documentElement.lang = next;
  render();
}}
function esc(s) {{
  return String(s ?? "").replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[c]));
}}
function fmtScore(x) {{
  const n = Number(x || 0);
  return (n >= 0 ? "+" : "") + n.toFixed(2);
}}
function scoreStyle(x) {{
  const n = Number(x || 0);
  if (n >= 0.4) return "background: #dcfce7; color: #006837; border: 1px solid #86efac;";
  if (n <= -0.4) return "background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5;";
  return "background: #f1f5f9; color: #1e293b; border: 1px solid #cbd5e1;";
}}
function mapFill(score) {{
  const s = Number(score || 0);
  if (s >= 0.70) return "#006837";
  if (s >= 0.45) return "#1b9e63";
  if (s >= 0.22) return "#5eead4";
  if (s >= 0.06) return "#b7f3e8";
  if (s > -0.06) return "#e2e8f0";
  if (s > -0.25) return "#fde68a";
  if (s > -0.45) return "#fb923c";
  return "#c8232c";
}}
function mapTextColor(score) {{
  const s = Number(score || 0);
  return (s >= 0.45 || s <= -0.45) ? "#ffffff" : "#111827";
}}
function mapStrokeColor(score) {{
  const s = Number(score || 0);
  return (s >= 0.45 || s <= -0.45) ? "rgba(0,0,0,0.45)" : "rgba(255,255,255,0.9)";
}}
function renderBar(dist) {{
  const bNames = I18N[lang].buckets;
  const segs = BUCKETS.map((b, i) => {{
    const pct = Number(dist?.[b] || 0);
    if (pct <= 0.05) return "";
    const lbl = pct >= 14 ? `${{Math.round(pct)}}%` : "";
    return `<div class="bar-seg ${{BUCKET_CLASS[i]}}" style="width:${{pct}}%" title="${{esc(bNames[i])}}: ${{pct.toFixed(1)}}%">${{lbl}}</div>`;
  }}).join("");
  return `<div class="bar">${{segs}}</div>`;
}}

function render() {{
  const isAms = activePop === "amsterdam_stadsdelen_8" || DATA.populations.some(p => p.id === "amsterdam_stadsdelen_8");
  const logoHtml = (isAms && LOGOS[lang]) ? `${{LOGOS[lang]}}<span class="brand-divider"></span>` : "";
  document.getElementById("topbar").innerHTML = `<div class="top-bar"><div class="top-bar-inner">
    <div class="brand-lockup">
      ${{logoHtml}}
      <span>${{esc(t('brand'))}}</span>
    </div>
    <div class="top-right-group">
      ${{DATA.findings ? `<a href="#findings">${{esc(t('findingsLink'))}}</a>` : ""}}
      <a href="#methodology">${{esc(t('methLink'))}}</a>
      <div class="lang-switch">
        <button class="lang-btn ${{lang === 'en' ? 'active' : ''}}" onclick="setLang('en')">EN</button>
        <button class="lang-btn ${{lang === 'nl' ? 'active' : ''}}" onclick="setLang('nl')">NL</button>
      </div>
    </div>
  </div></div>`;

  const studies = DATA.studies.filter(s => activePop === "all" || s.population_id === activePop);
  const selectedPopObj = DATA.populations.find(p => p.id === activePop) || (DATA.populations.length === 1 ? DATA.populations[0] : null);

  const multiModelStudies = studies.filter(s => s.models.length > 1);
  const avgConv = multiModelStudies.length
    ? multiModelStudies.reduce((a, s) => a + s.headline.convergence_score, 0) / multiModelStudies.length
    : null;
  const totalCalls = studies.reduce((a, s) => a + Number(s.calls_succeeded || 0), 0);
  const calCount = studies.filter(s => s.calibration).length;

  let popVal = `${{DATA.populations.length}}`;
  let popSub = t('segmentsGeneric').replace('{{n}}', DATA.populations.reduce((a, p) => a + p.subgroups.length, 0));
  if (selectedPopObj) {{
    if (selectedPopObj.population_size) {{
      popVal = `~${{selectedPopObj.population_size.toLocaleString(lang === 'nl' ? 'nl-NL' : 'en-US')}}`;
    }} else {{
      popVal = `${{selectedPopObj.subgroups.length}}`;
    }}
    popSub = (selectedPopObj.id === "amsterdam_stadsdelen_8" ? t('segmentsWeighted') : t('segmentsGeneric'))
      .replace('{{n}}', selectedPopObj.subgroups.length);
  }}

  const fourthKpi = calCount > 0
    ? `<div class="card kpi-card"><div class="kpi-label">${{esc(t('calibratedStudies'))}}</div><div class="stat-val num">${{calCount}}</div><div class="stat-sub">${{esc(t('scoredActuals'))}}</div></div>`
    : `<div class="card kpi-card"><div class="kpi-label">${{esc(t('totalSims'))}}</div><div class="stat-val num">${{totalCalls}}</div><div class="stat-sub">${{esc(t('simsSub'))}}</div></div>`;

  const modelTotals = {{}};
  for (const s of studies) {{
    if (s.models.length < 2) continue;
    const ensMean = s.headline.ensemble.mean_score;
    for (const [m, v] of Object.entries(s.headline.by_model)) {{
      const prov = s.model_provenance?.[m];
      const displayKey = prov?.resolved_model ? `${{prov.resolved_model}} (${{prov.provider}})` : m;
      if (!modelTotals[displayKey]) modelTotals[displayKey] = {{ sum: 0, delta: 0, n: 0, cli: prov?.cli_version || "" }};
      modelTotals[displayKey].sum += v.mean_score;
      modelTotals[displayKey].delta += (v.mean_score - ensMean);
      modelTotals[displayKey].n += 1;
    }}
  }}
  const modelBiasRows = Object.entries(modelTotals).map(([m, x]) => `<tr>
    <td><strong>${{esc(m)}}</strong>${{x.cli ? `<div class="stat-sub">${{esc(x.cli)}}</div>` : ''}}</td>
    <td class="num">${{x.n}}</td>
    <td class="num">${{fmtScore(x.sum / x.n)}}</td>
    <td class="num">${{fmtScore(x.delta / x.n)}}</td>
  </tr>`).join("");

  const tabsHtml = DATA.populations.length > 1 ? [
    `<button class="tab ${{activePop === 'all' ? 'active' : ''}}" onclick="setPop('all')">${{esc(t('allPop'))}} (${{DATA.studies.length}})</button>`,
    ...DATA.populations.map(p => {{
      const count = DATA.studies.filter(s => s.population_id === p.id).length;
      return `<button class="tab ${{activePop === p.id ? 'active' : ''}}" onclick="setPop('${{esc(p.id)}}')">${{esc(p.name)}} (${{count}})</button>`;
    }})
  ].join("") : "";

  const cardsHtml = studies.map(s => {{
    const hl = s.headline;
    const modePill = s.is_mock
      ? `<span class="pill mock">${{esc(t('mockBadge'))}}</span>`
      : (s.allow_web ? `<span class="pill live">${{esc(t('liveWeb'))}}</span>` : "");
    const calPill = s.calibration
      ? `<span class="pill cal">${{esc(t('calBadge'))}} ${{s.calibration.headline_mae_pp ?? '—'}} pp</span>`
      : "";
    const stressPill = s.framing_count >= 3
      ? `<span class="pill cal">${{s.framing_count}} ${{lang === 'nl' ? 'pakketten (stresstest)' : 'packages (stress test)'}}</span>`
      : "";
    const modelList = s.models.map(m => s.model_provenance?.[m]?.resolved_model || m).join(" · ");
    const pillsRow = (modePill || calPill || stressPill) ? `<div style="margin-bottom:4px">${{modePill}}${{stressPill}}${{calPill}}</div>` : "";
    return `<a class="study-card" href="${{esc(studyHref(s))}}">
      ${{pillsRow}}
      <h3>${{esc(locField(s, 'title'))}}</h3>
      <p class="study-q">${{esc(locField(s, 'question'))}}</p>
      <div class="stat-sub" style="margin-bottom:6px;font-weight:500">${{esc(modelList)}}</div>
      ${{renderBar(hl.ensemble.distribution)}}
      <div style="display:flex;justify-content:space-between;font-size:12.5px;margin-top:8px" class="num">
        <span><strong>${{fmtScore(hl.ensemble.mean_score)}}</strong> (${{esc(t('net'))}} ${{hl.ensemble.net_support >= 0 ? '+' : ''}}${{hl.ensemble.net_support.toFixed(1)}} pp)</span>
        <span style="color:var(--muted)">${{esc(t('conv'))}} ${{Math.round(hl.convergence_score * 100)}}% · ${{esc(t('range'))}} ${{(hl.subgroup_range?.ensemble ?? 0).toFixed(2)}}</span>
      </div>
    </a>`;
  }}).join("");

  let mapHtml = "";
  if (AMS_MAP && AMS_MAP.features && selectedPopObj?.id === "amsterdam_stadsdelen_8" && studies.length > 0) {{
    const shortCols = I18N[lang].shortCols || {{}};
    if (!studies.some(s => s.study_id === activeMapStudyId)) {{
      activeMapStudyId = studies[0].study_id;
    }}
    const activeStudy = studies.find(s => s.study_id === activeMapStudyId) || studies[0];
    const mapTabs = studies.map(s => {{
      const lbl = shortCols[s.study_id] || s.study_id.replace(/^amsterdam_/, "").replaceAll("_", " ");
      return `<button class="map-tab ${{s.study_id === activeStudy.study_id ? 'active' : ''}}" onclick="setMapStudy('${{esc(s.study_id)}}')">${{esc(lbl)}}</button>`;
    }}).join("");

    const polys = AMS_MAP.features.map(f => {{
      if (!f.residential) {{
        return `<path class="ams-nonres" d="${{f.d}}"><title>${{esc(f.name)}}</title></path>`;
      }}
      const cell = activeStudy.subgroups[f.id];
      const sc = cell ? cell.mean_score : 0;
      const isSel = f.id === activeMapDistrictId;
      return `<path class="ams-dist ${{isSel ? 'selected' : ''}}" d="${{f.d}}" fill="${{mapFill(sc)}}" onclick="setMapDistrict('${{esc(f.id)}}')">
        <title>${{esc(f.name)}}: ${{fmtScore(sc)}} (${{esc(t('net'))}} ${{cell ? (cell.net_support >= 0 ? '+' : '') + cell.net_support.toFixed(0) : '0'}} pp)</title>
      </path>`;
    }}).join("");

    const labels = AMS_MAP.features.map(f => {{
      if (!f.residential) {{
        return `<text x="${{f.cx}}" y="${{f.cy}}" class="ams-lbl" style="font-size:9px;fill:#64748b;stroke:rgba(255,255,255,0.85);font-weight:500">${{esc(f.name)}}</text>`;
      }}
      const cell = activeStudy.subgroups[f.id];
      const sc = cell ? cell.mean_score : 0;
      const tc = mapTextColor(sc);
      const st = mapStrokeColor(sc);
      return `<text x="${{f.cx}}" y="${{f.cy - 3}}" class="ams-lbl" style="fill:${{tc}};stroke:${{st}}">${{esc(f.name)}}</text>
        <text x="${{f.cx}}" y="${{f.cy + 10}}" class="ams-val" style="fill:${{tc}};stroke:${{st}}">${{fmtScore(sc)}}</text>`;
    }}).join("");

    const selSg = selectedPopObj.subgroups.find(g => g.id === activeMapDistrictId) || selectedPopObj.subgroups[0];
    const selCell = activeStudy.subgroups[selSg.id];
    const topicRows = studies.map(s => {{
      const c = s.subgroups[selSg.id];
      const lbl = shortCols[s.study_id] || s.study_id;
      return `<div class="mini-policy-row ${{s.study_id === activeStudy.study_id ? 'active' : ''}}" onclick="setMapStudy('${{esc(s.study_id)}}')">
        <span>${{esc(lbl)}}</span>
        <span class="score-chip num" style="${{scoreStyle(c?.mean_score || 0)}};width:58px;padding:2px 6px;font-size:12px">${{fmtScore(c?.mean_score || 0)}}</span>
      </div>`;
    }}).join("");

    mapHtml = `<div class="card section">
      <div class="card-head">
        <h2>${{esc(t('mapTitle'))}} — ${{esc(shortCols[activeStudy.study_id] || locField(activeStudy, 'title'))}}</h2>
        <span class="card-hint">${{esc(t('mapHint'))}}</span>
      </div>
      <div class="map-tabs">${{mapTabs}}</div>
      <p class="stat-sub" style="margin:0 0 12px;color:var(--text);font-size:13px">${{esc(locField(activeStudy, 'question'))}}</p>
      <div class="map-layout">
        <div>
          <div class="ams-map-wrap">
            <svg class="ams-map-svg" viewBox="${{AMS_MAP.viewBox}}" role="img" aria-label="Amsterdam districts map">
              ${{polys}}
              ${{labels}}
            </svg>
          </div>
          <div class="map-legend">
            <span>${{esc(t('mapOppose'))}}</span>
            <div class="map-grad"></div>
            <span>${{esc(t('mapSupport'))}}</span>
          </div>
          <div class="stat-sub" style="margin-top:4px">${{esc(t('mapSource'))}}</div>
        </div>
        <div class="map-panel">
          <h3>${{esc(selSg.label.replace(/^Stadsdeel\\s+|^Stadsgebied\\s+/i, ""))}}</h3>
          <div class="stat-sub">${{Math.round(selSg.weight * 100)}}% ${{esc(t('weightWord'))}} · ${{esc(locField(activeStudy, 'title'))}}</div>
          <div class="map-kv">
            <div class="map-kv-box"><div class="stat-sub">${{esc(t('net'))}}</div><div style="font-size:19px;font-weight:600" class="num">${{selCell && selCell.net_support >= 0 ? '+' : ''}}${{selCell ? selCell.net_support.toFixed(0) : '0'}} pp</div></div>
            <div class="map-kv-box"><div class="stat-sub">${{esc(t('conv'))}}</div><div style="font-size:19px;font-weight:600" class="num">${{selCell ? Math.round(selCell.convergence * 100) : 0}}%</div></div>
            <div class="map-kv-box"><div class="stat-sub">${{esc(t('salience'))}}</div><div style="font-size:18px;font-weight:600" class="num">${{selCell ? Math.round(selCell.salience * 100) : 0}}%</div></div>
            <div class="map-kv-box"><div class="stat-sub">Score</div><div style="font-size:18px;font-weight:600" class="num">${{fmtScore(selCell?.mean_score || 0)}}</div></div>
          </div>
          <div class="stat-sub" style="font-weight:600;margin-bottom:6px;color:var(--text)">${{esc(t('acrossTopics'))}}</div>
          <div style="background:var(--surface);border:1px solid var(--border);border-radius:2px">${{topicRows}}</div>
          <a class="open-study-btn" href="${{esc(studyHref(activeStudy))}}">${{esc(t('openStudy'))}}</a>
        </div>
      </div>
    </div>`;
  }}

  let matrixHtml = "";
  if (selectedPopObj && studies.length > 0 && studies.every(s => s.population_id === selectedPopObj.id)) {{
    const shortCols = I18N[lang].shortCols || {{}};
    const cols = studies.map(s => {{
      const shortCol = shortCols[s.study_id] || s.study_id.replace(/^amsterdam_/, "").replace(/_bilingual$/, "").replaceAll("_", " ");
      const fullQ = locField(s, 'question');
      return `<th title="${{esc(fullQ)}}"><a href="${{esc(studyHref(s))}}" style="color:var(--civic-blue);text-decoration:none">${{esc(shortCol)}}</a></th>`;
    }}).join("");
    const rows = selectedPopObj.subgroups.map(sg => {{
      const cleanLabel = sg.label.replace(/^Stadsdeel\\s+|^Stadsgebied\\s+/i, "");
      const tds = studies.map(s => {{
        const cell = s.subgroups[sg.id];
        if (!cell) return `<td>—</td>`;
        const shortCol = shortCols[s.study_id] || locField(s, 'title');
        const tip = `${{cleanLabel}} — ${{shortCol}}: ${{fmtScore(cell.mean_score)}} (${{t('net')}} ${{cell.net_support >= 0 ? '+' : ''}}${{cell.net_support.toFixed(1)}} pp) | ${{locField(s, 'question')}}`;
        return `<td><a class="cell-link" href="${{esc(studyHref(s))}}" title="${{esc(tip)}}">
          <span class="score-chip num" style="${{scoreStyle(cell.mean_score)}}">${{fmtScore(cell.mean_score)}}</span>
          <span class="cell-meta">${{esc(t('net'))}} ${{cell.net_support >= 0 ? '+' : ''}}${{cell.net_support.toFixed(0)}} · ${{Math.round(cell.convergence * 100)}}%</span>
        </a></td>`;
      }}).join("");
      return `<tr><td><strong>${{esc(cleanLabel)}}</strong><div class="stat-sub num">${{Math.round(sg.weight * 100)}}% ${{esc(t('weightWord'))}}</div></td>${{tds}}</tr>`;
    }}).join("");
    matrixHtml = `<div class="card section">
      <div class="card-head">
        <h2>${{esc(t('matrixTitle'))}}</h2>
        <span class="card-hint">${{esc(t('matrixHint'))}}</span>
      </div>
      <div style="overflow-x:auto">
        <table class="matrix-table">
          <thead><tr><th>${{esc(t('subgroupCol'))}}</th>${{cols}}</tr></thead>
          <tbody>${{rows}}</tbody>
        </table>
      </div>
    </div>`;
  }}

  const biasHtml = modelBiasRows ? `<div class="card section">
    <h2>${{esc(t('biasTitle'))}}</h2>
    <p class="stat-sub" style="margin:0 0 12px">${{esc(t('biasNote'))}}</p>
    <table>
      <thead><tr><th>${{esc(t('modelCol'))}}</th><th>${{esc(t('studiesCol'))}}</th><th>${{esc(t('avgMeanCol'))}}</th><th>${{esc(t('avgOffsetCol'))}}</th></tr></thead>
      <tbody>${{modelBiasRows}}</tbody>
    </table>
  </div>` : "";

  const bNames = I18N[lang].buckets;
  const legendHtml = `<div class="legend">
    <span><i class="dot seg-so"></i>${{esc(bNames[0])}}</span>
    <span><i class="dot seg-op"></i>${{esc(bNames[1])}}</span>
    <span><i class="dot seg-ne"></i>${{esc(bNames[2])}}</span>
    <span><i class="dot seg-su"></i>${{esc(bNames[3])}}</span>
    <span><i class="dot seg-ss"></i>${{esc(bNames[4])}}</span>
  </div>`;

  let findingsHtml = "";
  const F = (DATA.findings && (DATA.findings[lang] || DATA.findings.en)) || null;
  if (F && (F.items || []).length) {{
    const byStudyId = Object.fromEntries(studies.map(s => [s.study_id, s]));
    const cards = F.items.map(item => {{
      const target = byStudyId[item.studyId];
      const linkHtml = target
        ? `<a class="finding-link" href="${{esc(studyHref(target))}}">${{esc(item.cta)}}</a>`
        : "";
      return `<div class="finding-card">
        <div>
          <div class="finding-kicker">${{esc(item.kicker)}}</div>
          <h3>${{esc(item.title)}}</h3>
          <p>${{esc(item.body)}}</p>
        </div>
        ${{linkHtml}}
      </div>`;
    }}).join("");
    findingsHtml = `<div class="card section" id="findings">
      <div class="card-head">
        <h2>${{esc(F.title || t('findingsLink'))}}</h2>
        <span class="card-hint">${{esc(F.hint || '')}}</span>
      </div>
      <div class="findings-grid">${{cards}}</div>
      ${{F.next_step_html ? `<div class="next-step-bar">${{F.next_step_html}}</div>` : ""}}
    </div>`;
  }}

  const glossaryItems = (I18N[lang].glossary || []).map(([term, def]) => `
    <div class="glossary-item">
      <div class="glossary-term">${{esc(term)}}</div>
      <p class="glossary-def">${{esc(def)}}</p>
    </div>`).join("");

  const methodologyHtml = `<div class="card section" id="methodology">
    <h2>${{esc(t('methTitle'))}}</h2>
    <div class="baseline-box">${{I18N[lang].methBaseline}}</div>
    <div class="glossary-grid">${{glossaryItems}}</div>
  </div>`;

  document.getElementById("app").innerHTML = `
    <header>
      <h1>${{esc(t('titleEn'))}}</h1>
      <p class="subtitle">${{esc(t('subtitleEn'))}}</p>
    </header>

    ${{tabsHtml ? `<div class="controls">${{tabsHtml}}</div>` : ''}}

    <div class="grid-4">
      <div class="card kpi-card"><div class="kpi-label">${{esc(t('linkedStudies'))}}</div><div class="stat-val num">${{studies.length}}</div><div class="stat-sub">${{esc(t('clickStudy'))}}</div></div>
      <div class="card kpi-card"><div class="kpi-label">${{esc(t('modeledPop'))}}</div><div class="stat-val num">${{popVal}}</div><div class="stat-sub">${{esc(popSub)}}</div></div>
      <div class="card kpi-card"><div class="kpi-label">${{esc(t('avgConv'))}}</div><div class="stat-val num">${{avgConv != null ? Math.round(avgConv * 100) + '%' : '—'}}</div><div class="stat-sub">${{esc(t('acrossMulti').replace('{{n}}', multiModelStudies.length))}}</div></div>
      ${{fourthKpi}}
    </div>

    ${{findingsHtml}}

    ${{mapHtml}}

    ${{matrixHtml}}

    <div class="card section">
      <h2>${{esc(t('studiesTitle'))}}</h2>
      <div class="study-grid">${{cardsHtml || `<div class="stat-sub">${{esc(t('noMatch'))}}</div>`}}</div>
      ${{legendHtml}}
    </div>

    ${{biasHtml}}
    ${{methodologyHtml}}
    <footer class="site-footer">
      <div class="footer-text">
        <strong>${{esc(t('footerLead'))}}</strong> ${{esc(t('footerBody'))}}
      </div>
      <a class="footer-brand" href="https://www.envisioning.com" target="_blank" rel="noopener noreferrer">
        <span>${{esc(t('footerBy'))}}</span>
        ${{ENV_LOGO}}
      </a>
    </footer>
  `;
}}

function setPop(id) {{ activePop = id; render(); }}
function setMapStudy(id) {{ activeMapStudyId = id; render(); }}
function setMapDistrict(id) {{ activeMapDistrictId = id; render(); }}
render();
</script>
</body>
</html>
"""


def build_portfolio(
    runs_root: Path,
    output_path: Path | None = None,
    population_id: str | None = None,
    title: str = "Vox Silici — Study Portfolio",
    subtitle: str = "Multi-model closed-book population opinion simulations, convergence diagnostics, and real-world survey calibration.",
    latest_per_study: bool = True,
    exclude_mock: bool = False,
    relink_reports: bool = True,
    findings: dict[str, Any] | None = None,
) -> tuple[Path, int]:
    """Generate a portfolio hub HTML and optionally inject linked nav bars into each study report."""
    runs = collect_runs(
        runs_root=runs_root,
        population_id=population_id,
        latest_per_study=latest_per_study,
        exclude_mock=exclude_mock,
    )
    out = output_path or (runs_root / "index.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = _build_portfolio_payload(title=title, subtitle=subtitle, runs=runs)
    # Hand-written findings come from the researcher's workspace, never from code.
    payload["findings"] = findings
    out.write_text(generate_portfolio_html(payload), encoding="utf-8")

    if relink_reports and runs:
        hub_rel = f"../{out.name}"
        siblings = [
            {
                "run_id": r["run_id"],
                "study_id": r["study"]["id"],
                "title": r["study"]["title"],
                "population_id": r["population"]["id"],
                "href": f"../{r['_run_dir_name']}/report.html",
            }
            for r in runs
        ]
        for idx, r in enumerate(runs):
            nav = {
                "portfolio_title": title,
                "hub_href": hub_rel,
                "prev": siblings[idx - 1] if idx > 0 else None,
                "next": siblings[idx + 1] if idx + 1 < len(siblings) else None,
                "siblings": siblings,
            }
            clean_analysis = {k: v for k, v in r.items() if not k.startswith("_")}
            clean_analysis["portfolio_nav"] = nav
            report_path = runs_root / r["_run_dir_name"] / "report.html"
            report_path.write_text(generate_html_report(clean_analysis), encoding="utf-8")

    return out, len(runs)
