"""Self-contained bilingual (EN/NL) Civic Editorial HTML report generator for Vox Silici."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def _asset(name: str) -> Path:
    """An asset in <workspace>/assets/ (for example a client logo you may not redistribute) wins over the bundled one."""
    from voxsilici.paths import workspace

    own = workspace() / "assets" / name
    return own if own.is_file() else _ASSETS_DIR / name


# Shared report stylesheet (opinion and feed reports).
REPORT_CSS = """  :root {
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
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Avenir Next", "Inter", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
    font-weight: 400;
    -webkit-font-smoothing: antialiased;
  }
  .brand-stripe {
    height: 4px;
    background: linear-gradient(90deg, var(--ams-red) 0%, var(--ams-red) 140px, var(--civic-blue) 140px, var(--civic-blue) 100%);
  }
  .top-bar {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
  }
  .top-bar-inner {
    max-width: 1240px; margin: 0 auto; padding: 11px 24px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
    font-size: 13px;
  }
  .brand-lockup {
    display: inline-flex; align-items: center; gap: 14px;
    text-decoration: none; color: var(--text); font-weight: 600; letter-spacing: 0.01em;
  }
  .ams-logo-svg { height: 34px; width: auto; display: block; }
  .brand-divider { width: 1px; height: 24px; background: var(--border); display: inline-block; }
  .top-nav-right { display: flex; flex-wrap: wrap; gap: 16px; align-items: center; }
  .top-nav-right a {
    color: var(--civic-blue); text-decoration: none; font-weight: 500;
  }
  .top-nav-right a:hover { text-decoration: underline; color: var(--civic-blue-hover); }
  .lang-switch {
    display: inline-flex; border: 1px solid var(--border-strong); border-radius: 2px; overflow: hidden;
    background: var(--surface);
  }
  .lang-btn {
    border: none; background: transparent; color: var(--text); padding: 4px 10px;
    font-size: 11.5px; font-weight: 600; cursor: pointer; letter-spacing: 0.04em;
  }
  .lang-btn.active { background: var(--border-strong); color: #ffffff; }
  .wrap { max-width: 1240px; margin: 0 auto; padding: 28px 24px 72px; }
  header {
    background: var(--surface); border: 1px solid var(--border); border-left: 4px solid var(--ams-red);
    padding: 22px 24px; margin-bottom: 22px;
  }
  h1 { margin: 0 0 8px; font-size: 26px; font-weight: 600; letter-spacing: -0.01em; color: #000; line-height: 1.25; }
  .question { font-size: 16px; color: #222831; max-width: 920px; margin: 0; font-weight: 400; }
  .meta-pills { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
  .pill {
    font-size: 12px; color: var(--text); background: var(--surface-2);
    border: 1px solid var(--border); border-radius: 2px; padding: 3px 9px; font-weight: 400;
  }
  .pill.mode { border-color: var(--civic-blue); color: var(--civic-blue); background: #eef4fc; font-weight: 600; }
  .tabs { display: flex; gap: 8px; margin-bottom: 20px; flex-wrap: wrap; }
  .tab {
    background: var(--surface); color: var(--text); border: 1px solid var(--border);
    border-radius: 2px; padding: 8px 16px; cursor: pointer; font-size: 13px; font-weight: 600;
  }
  .tab:hover { border-color: var(--civic-blue); color: var(--civic-blue); }
  .tab.active { background: var(--civic-blue); color: #ffffff; border-color: var(--civic-blue); }
  .grid-4 {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 2px;
    padding: 18px 20px;
  }
  .card h2 {
    margin: 0 0 14px; font-size: 13px; letter-spacing: 0.01em;
    color: var(--text); font-weight: 600; border-bottom: 1px solid #eceef2; padding-bottom: 8px;
  }
  .kpi-card { border-top: 3px solid var(--civic-blue); }
  .kpi-label { font-size: 12.5px; color: var(--muted); font-weight: 500; margin-bottom: 4px; }
  .stat-val { font-size: 28px; font-weight: 600; margin: 2px 0; color: #000; }
  .stat-sub { font-size: 12px; color: var(--muted); }
  .section { margin-bottom: 22px; }
  .bar {
    display: flex; gap: 2px; height: 24px; width: 100%; border-radius: 2px; overflow: hidden;
    background: #eef0f4;
  }
  .bar.sm { height: 11px; gap: 1px; }
  .bar-seg {
    display: flex; align-items: center; justify-content: center;
    font-size: 11px; font-weight: 600; overflow: hidden; white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }
  .seg-so { background: var(--so); color: #ffffff; }
  .seg-op { background: var(--op); color: #1c1006; }
  .seg-ne { background: var(--ne); color: #1e293b; }
  .seg-su { background: var(--su); color: #042f2e; }
  .seg-ss { background: var(--ss); color: #ffffff; }
  .legend {
    display: flex; flex-wrap: wrap; gap: 18px; font-size: 12.5px; color: var(--text);
    margin-top: 14px; padding-top: 10px; border-top: 1px solid #eceef2;
  }
  .legend span { display: inline-flex; align-items: center; gap: 7px; font-weight: 400; }
  .dot { width: 12px; height: 12px; border-radius: 2px; display: inline-block; }
  .model-row {
    display: grid; grid-template-columns: 210px 1fr 74px 92px; gap: 14px;
    align-items: center; padding: 9px 0; border-bottom: 1px solid #eceef2;
    font-size: 13.5px;
  }
  .model-row:last-child { border-bottom: none; }
  table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  th, td { padding: 11px 10px; border-bottom: 1px solid #e5e7eb; text-align: left; vertical-align: middle; }
  th {
    color: var(--text); font-size: 12px; letter-spacing: 0.02em;
    font-weight: 600; background: var(--surface-2); border-bottom: 2px solid var(--border-strong);
  }
  table.conv-table { table-layout: fixed; min-width: 840px; }
  table.conv-table th.col-sub, table.conv-table td.col-sub { width: 205px; }
  table.conv-table th.col-wt, table.conv-table td.col-wt { width: 66px; }
  table.conv-table th.col-conv, table.conv-table td.col-conv { width: 138px; }
  table.conv-table th.col-model { overflow-wrap: anywhere; }
  table.conv-table td.col-model .bar.sm { width: 100%; }
  tr.clickable { cursor: pointer; transition: background 0.1s; }
  tr.clickable:hover { background: #f0f5fc; }
  tr.clickable.selected { background: #e6effa; outline: 1px solid var(--civic-blue); }
  .badge {
    display: inline-block; font-size: 11px; font-weight: 600; padding: 2px 8px;
    border-radius: 2px; text-transform: uppercase; letter-spacing: 0.03em;
  }
  .badge.high { background: #dcfce7; color: #006837; border: 1px solid #86efac; }
  .badge.moderate { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
  .badge.low { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
  .badge.single_model, .badge.no_data { background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; }
  .score-chip {
    display: inline-block; font-weight: 600; padding: 3px 8px; border-radius: 2px;
    font-variant-numeric: tabular-nums; min-width: 58px; text-align: center;
  }
  .fault-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px;
  }
  .fault-box {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 2px;
    padding: 12px 14px;
  }
  .fault-box h3 { margin: 0 0 8px; font-size: 13px; font-weight: 600; }
  .fault-item {
    display: inline-block; font-size: 12px; background: var(--surface);
    border: 1px solid var(--border); border-radius: 2px; padding: 3px 8px; margin: 2px 4px 2px 0;
    font-weight: 500; color: var(--text);
  }
  .fault-item:hover { border-color: var(--civic-blue); color: var(--civic-blue); }
  .inspector-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 14px;
    margin-top: 14px;
  }
  .model-card {
    background: var(--surface-2); border: 1px solid var(--border); border-top: 3px solid var(--border-strong);
    border-radius: 2px; padding: 15px;
  }
  .model-card h4 { margin: 0 0 10px; font-size: 14px; font-weight: 600; display: flex; justify-content: space-between; align-items: baseline; }
  .tag {
    display: inline-block; font-size: 11.5px; padding: 2px 8px; border-radius: 2px;
    margin: 2px 4px 2px 0; background: #e8f0fb; color: var(--civic-blue); font-weight: 500;
    border: 1px solid #bfdbfe;
  }
  .tag.unique { background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }
  ul.compact { margin: 5px 0 12px; padding-left: 18px; font-size: 13px; color: #1f2937; }
  ul.compact li { margin-bottom: 4px; }
  .small-label {
    font-size: 11.5px; color: var(--muted); font-weight: 600; margin-top: 10px;
  }
  .num { font-variant-numeric: tabular-nums; }
  strong { font-weight: 600; }
  .disclaimer {
    margin-top: 28px; padding: 12px 16px; background: var(--surface); border: 1px solid var(--border);
    border-left: 3px solid var(--civic-blue); font-size: 12px; color: var(--muted);
  }
  .map-layout {
    display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(260px, 1fr); gap: 20px;
    align-items: center;
  }
  @media (max-width: 860px) { .map-layout { grid-template-columns: 1fr; } }
  .ams-map-wrap {
    background: #eef3f8; border: 1px solid var(--border); border-radius: 2px; padding: 10px;
  }
  .ams-map-svg { width: 100%; height: auto; display: block; }
  .ams-dist {
    stroke: #ffffff; stroke-width: 1.8; cursor: pointer; transition: opacity 0.12s, stroke-width 0.12s;
  }
  .ams-dist:hover { opacity: 0.9; stroke: #141414; stroke-width: 2.2; }
  .ams-dist.selected { stroke: #004699; stroke-width: 3; }
  .ams-nonres { fill: #dde3ea; stroke: #ffffff; stroke-width: 1.5; }
  .ams-lbl {
    font-size: 11px; font-weight: 600; text-anchor: middle; pointer-events: none;
    paint-order: stroke; stroke: rgba(255,255,255,0.85); stroke-width: 3px; stroke-linejoin: round;
    fill: #111827;
  }
  .ams-val {
    font-size: 10.5px; font-weight: 600; text-anchor: middle; pointer-events: none;
    paint-order: stroke; stroke: rgba(255,255,255,0.9); stroke-width: 3px; stroke-linejoin: round;
    fill: #111827; font-variant-numeric: tabular-nums;
  }
  .map-legend {
    display: flex; align-items: center; gap: 8px; margin-top: 10px; font-size: 11.5px; color: var(--muted);
  }
  .map-grad {
    flex: 1; height: 9px; border-radius: 2px;
    background: linear-gradient(90deg, #b91c1c 0%, #fca5a5 28%, #e2e8f0 50%, #5eead4 72%, #006837 100%);
  }
  .map-info {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 2px; padding: 16px;
  }
  .map-info h3 { margin: 0 0 4px; font-size: 17px; font-weight: 600; color: #000; }
  .map-kv { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 12px 0; }
  .map-kv-box { background: var(--surface); border: 1px solid var(--border); padding: 8px 10px; border-radius: 2px; }
  .site-footer {
    margin-top: 32px; padding: 20px 22px; background: var(--surface); border: 1px solid var(--border);
    border-top: 2px solid var(--border-strong); border-radius: 2px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 18px;
  }
  .footer-text { max-width: 720px; font-size: 12.5px; color: var(--muted); line-height: 1.55; }
  .footer-text strong { color: var(--text); }
  .footer-brand { display: inline-flex; flex-direction: column; align-items: flex-end; gap: 6px; text-decoration: none; color: var(--muted); font-size: 11.5px; }
  .envisioning-logo-svg { height: 16px; width: auto; display: block; opacity: 0.9; }
  .footer-brand:hover .envisioning-logo-svg { opacity: 1; }
"""


def load_amsterdam_logos() -> dict[str, str]:
    """Load official Gemeente Amsterdam (NL) and City of Amsterdam (EN) inline SVGs."""
    out: dict[str, str] = {}
    for code in ("nl", "en"):
        p = _asset(f"amsterdam-logo-{code}.svg")
        if p.exists():
            svg = p.read_text(encoding="utf-8").strip()
            svg = svg.replace("<svg ", '<svg class="ams-logo-svg" ', 1)
            out[code] = svg
    return out


def load_amsterdam_map() -> dict[str, Any] | None:
    """Load simplified official Gemeente Amsterdam WFS stadsdelen SVG geometry."""
    p = _asset("amsterdam-map.json")
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def load_envisioning_logo() -> str:
    """Load official Envisioning SVG wordmark for footer attribution."""
    p = _asset("envisioning-logo.svg")
    if not p.exists():
        return ""
    svg = p.read_text(encoding="utf-8").strip()
    if svg.startswith("<?xml"):
        svg = svg.split("?>", 1)[1].strip()
    svg = svg.replace("<svg ", '<svg class="envisioning-logo-svg" ', 1)
    return svg


def generate_html_report(analysis: dict[str, Any]) -> str:
    """Render an offline EN/NL Civic Editorial HTML report (Amsterdam-inspired clarity, independent Vox Silici identity)."""
    if analysis.get("kind") == "feed":
        return generate_feed_html_report(analysis)
    if analysis.get("kind") == "rate":
        from voxsilici.rate import generate_rate_html_report

        return generate_rate_html_report(analysis)
    title = html.escape(analysis["study"]["title"])
    safe_json = json.dumps(analysis).replace("</", "<\\/")
    logos_json = json.dumps(load_amsterdam_logos()).replace("</", "<\\/")
    ams_map = load_amsterdam_map() if "amsterdam" in str(analysis.get("population", {}).get("id", "")) else None
    map_json = json.dumps(ams_map).replace("</", "<\\/")
    env_logo_json = json.dumps(load_envisioning_logo()).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="nl">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Vox Silici — {title}</title>
<style>
{REPORT_CSS}</style>
</head>
<body>
<div class="brand-stripe"></div>
<div id="topbar"></div>
<div class="wrap" id="app"></div>
<script id="vox-data" type="application/json">{safe_json}</script>
<script id="vox-logos" type="application/json">{logos_json}</script>
<script id="vox-map" type="application/json">{map_json}</script>
<script id="vox-env-logo" type="application/json">{env_logo_json}</script>
<script>
const DATA = JSON.parse(document.getElementById("vox-data").textContent);
const LOGOS = JSON.parse(document.getElementById("vox-logos").textContent);
const AMS_MAP = JSON.parse(document.getElementById("vox-map").textContent);
const ENV_LOGO = JSON.parse(document.getElementById("vox-env-logo").textContent);
const BUCKETS = ["strongly_oppose", "oppose", "neutral", "support", "strongly_support"];
const BUCKET_CLASS = ["seg-so", "seg-op", "seg-ne", "seg-su", "seg-ss"];

const I18N = {{
  en: {{
    brand: "Vox Silici",
    pilotTag: "Independent Multi-Model Simulation",
    portfolioHub: "Portfolio Hub",
    methLink: "Methodology & Glossary",
    population: "Population",
    segments: "segments",
    models: "Models",
    callsSucceeded: "simulations",
    prompt: "Prompt",
    closedBook: "No web search",
    webEnabled: "With web search",
    ensembleStance: "Ensemble Stance",
    weightedScale: "Weighted scale [-2, +2]",
    net: "Net",
    headlineConvergence: "Headline Convergence",
    spread: "spread",
    noise: "noise",
    beyondNoise: "split beyond noise",
    withinNoise: "within noise",
    noiseFloor: "Noise floor: each model answered {{n}} times. Spread between its own answers",
    avgSubgroupConv: "Avg Subgroup Agreement",
    acrossSegments: "Across {{n}} population segments",
    divergenceAlerts: "Model Disagreement Alerts",
    subgroupsDiverge: "Subgroups where models diverge",
    headlinePollTitle: "Weighted Population Estimate — Cross-Model Comparison",
    ensembleWeighted: "Ensemble (Weighted)",
    faultLinesTitle: "Fault-Lines Matrix (Convergence vs. Polarization)",
    heatmapTitle: "Subgroup × Model Convergence Matrix (click a row to inspect reasoning)",
    mapTitle: "Geographic Distribution — Amsterdam Districts (click a district to inspect)",
    mapSource: "Boundaries: Gemeente Amsterdam Open Data (WFS) · Click any district to inspect below",
    mapOppose: "Oppose proposal (-1.0)",
    mapNeutral: "Neutral (0)",
    mapSupport: "Support proposal (+1.0)",
    mapInspectHint: "Click any district on the map to update the model deep-dive below.",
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
    footerLead: "Made with Vox Silici, an open-source research tool by Envisioning.",
    footerBody: "Not an official City of Amsterdam publication. Multi-model opinion estimates run without web search to complement — never replace — probability-sampled municipal research (O&S / Burgerpanel).",
    footerBy: "An experiment by",
    subgroupCol: "Subgroup",
    weightCol: "Weight",
    ensembleCol: "Ensemble",
    convergenceCol: "Convergence",
    salience: "Salience",
    deepDive: "Subgroup Deep-Dive",
    convergentFrames: "Convergent Frames:",
    uniqueFrames: "Model-Unique Frames:",
    topFor: "Top Arguments For",
    topAgainst: "Top Arguments Against",
    tippingPoint: "Tipping Point",
    uncertaintyNote: "Structural Uncertainty",
    noData: "No data",
    none: "None",
    calTitle: "Calibration vs. Real-World Survey Actuals",
    fieldDates: "Field dates",
    sample: "Sample",
    framingEvaluated: "Framing evaluated",
    predictorCol: "Predictor",
    headlineMaeCol: "Headline MAE",
    headlineBiasCol: "Headline Net Bias",
    subMaeCol: "Subgroup Avg MAE",
    subJsCol: "Subgroup Avg JS Dist",
    rankRhoCol: "Subgroup Rank ρ",
    disclaimer: "Methodological note: Vox Silici is an independent multi-model simulation wind tunnel (run without web search) designed to complement — never replace — probability-sampled municipal research (such as O&S / Burgerpanel).",
    buckets: {{
      strongly_oppose: "Strongly Oppose",
      oppose: "Oppose",
      neutral: "Neutral",
      support: "Support",
      strongly_support: "Strongly Support",
    }},
    shortBuckets: ["SO", "O", "N", "S", "SS"],
    tiers: {{ high: "high", moderate: "moderate", low: "low", single_model: "single model", no_data: "no data" }},
    faults: {{
      consensus_support: "Consensus Support",
      consensus_oppose: "Consensus Oppose",
      internally_divided: "Internally Divided",
      consensus_neutral: "Consensus Neutral / Mixed",
      model_disagreement: "Model Disagreement (Low Confidence)",
    }},
    frames: {{}},
  }},
  nl: {{
    brand: "Vox Silici",
    pilotTag: "Onafhankelijke multi-model opiniesimulatie",
    portfolioHub: "Portfolio-overzicht",
    methLink: "Methodologie & begrippen",
    population: "Populatie",
    segments: "segmenten",
    models: "Modellen",
    callsSucceeded: "simulaties",
    prompt: "Prompt",
    closedBook: "Zonder websearch",
    webEnabled: "Met websearch",
    ensembleStance: "Ensemble-positie",
    weightedScale: "Gewogen schaal [-2, +2]",
    net: "Netto",
    headlineConvergence: "Convergentie totaalbeeld",
    spread: "spreiding",
    noise: "ruis",
    beyondNoise: "verschil groter dan ruis",
    withinNoise: "binnen ruis",
    noiseFloor: "Ruisvloer: elk model antwoordde {{n}} keer. Spreiding tussen de eigen antwoorden",
    avgSubgroupConv: "Gem. subgroep-convergentie",
    acrossSegments: "Over {{n}} bevolkingssegmenten",
    divergenceAlerts: "Model-discrepantie alerts",
    subgroupsDiverge: "Subgroepen waar modellen uiteenlopen",
    headlinePollTitle: "Gewogen stadsbeeld — Vergelijking per taalmodel",
    ensembleWeighted: "Ensemble (gewogen)",
    faultLinesTitle: "Breuklijnenmatrix (Convergentie vs. Polarisatie)",
    heatmapTitle: "Subgroep × Model convergentiematrix (klik op een rij voor argumenten)",
    mapTitle: "Geografische verdeling — Amsterdamse stadsdelen (klik op een stadsdeel)",
    mapSource: "Kaartgrenzen: Gemeente Amsterdam Open Data (WFS) · Klik op een stadsdeel voor details",
    mapOppose: "Tegen voorstel (-1,0)",
    mapNeutral: "Neutraal (0)",
    mapSupport: "Voor voorstel (+1,0)",
    mapInspectHint: "Klik op een stadsdeel op de kaart om onderaan de modelargumenten te bekijken.",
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
    footerLead: "Gemaakt met Vox Silici, een open-source onderzoekstool van Envisioning.",
    footerBody: "Geen officiële publicatie van de Gemeente Amsterdam. Multi-model verdelingsschattingen zonder websearch — bedoeld als vooronderzoek naast, nooit ter vervanging van, representatief O&S-onderzoek of het Burgerpanel.",
    footerBy: "Een project van",
    subgroupCol: "Stadsdeel / Subgroep",
    weightCol: "Gewicht",
    ensembleCol: "Ensemble",
    convergenceCol: "Convergentie",
    salience: "Belang",
    deepDive: "Verdieping subgroep",
    convergentFrames: "Gedeelde frames:",
    uniqueFrames: "Model-unieke frames:",
    topFor: "Belangrijkste argumenten vóór",
    topAgainst: "Belangrijkste argumenten tégen",
    tippingPoint: "Kantelpunt",
    uncertaintyNote: "Structurele onzekerheid",
    noData: "Geen data",
    none: "Geen",
    calTitle: "Kalibratie t.o.v. werkelijke enquêtes",
    fieldDates: "Veldwerk",
    sample: "Steekproef",
    framingEvaluated: "Geëvalueerde framing",
    predictorCol: "Voorspeller",
    headlineMaeCol: "Totaal MAE",
    headlineBiasCol: "Netto vertekening",
    subMaeCol: "Gem. subgroep MAE",
    subJsCol: "Gem. JS-afstand",
    rankRhoCol: "Rangcorrelatie ρ",
    disclaimer: "Methodologische noot: Vox Silici is een onafhankelijke multi-model simulatie-windtunnel (zonder websearch) bedoeld als vooronderzoek vóór en naast representatief gemeentelijk onderzoek (zoals O&S / Burgerpanel), niet als vervanging daarvan.",
    buckets: {{
      strongly_oppose: "Sterk tegen",
      oppose: "Tegen",
      neutral: "Neutraal",
      support: "Voor",
      strongly_support: "Sterk voor",
    }},
    shortBuckets: ["ST", "T", "N", "V", "SV"],
    tiers: {{ high: "hoog", moderate: "matig", low: "laag", single_model: "1 model", no_data: "geen data" }},
    faults: {{
      consensus_support: "Consensus vóór",
      consensus_oppose: "Consensus tégen",
      internally_divided: "Intern verdeeld",
      consensus_neutral: "Consensus neutraal / gemengd",
      model_disagreement: "Modellen oneens (lage zekerheid)",
    }},
    frames: {{
      economic_security: "economische zekerheid",
      cost_of_living: "kosten van levensonderhoud",
      competitiveness: "concurrentiekracht",
      regulatory_burden: "regeldruk",
      child_safety: "kindveiligheid",
      public_health: "volksgezondheid",
      privacy_civil_liberties: "privacy & burgerrechten",
      personal_autonomy: "persoonlijke autonomie",
      parental_authority: "ouderlijk gezag",
      government_overreach: "overheidsbemoeienis",
      institutional_trust: "institutioneel vertrouwen",
      fairness_equity: "rechtvaardigheid",
      social_cohesion: "sociale cohesie",
      community_self_reliance: "zelfredzaamheid",
      free_expression: "vrijheid van meningsuiting",
      national_security: "nationale veiligheid",
      environmental_stewardship: "milieu & klimaat",
      technological_innovation: "technologische innovatie",
      practical_enforceability: "handhaafbaarheid",
      convenience_friction: "gemak & frictie",
    }},
  }},
}};

const urlLang = new URLSearchParams(window.location.search).get("lang");
let lang = (urlLang === "nl" || urlLang === "en")
  ? urlLang
  : (localStorage.getItem("vox_silici_lang") || (DATA.population?.id?.includes("amsterdam") ? "nl" : "en"));

let activeFramingIdx = DATA.framings.findIndex(f => f.framing.id === (lang === "nl" ? "prompt_nl" : "prompt_en"));
if (activeFramingIdx < 0) activeFramingIdx = 0;
let activeSubgroupId = null;

function t(key) {{ return I18N[lang][key] ?? I18N.en[key] ?? key; }}
function tFrame(f) {{ return I18N[lang].frames[f] || f.replaceAll("_", " "); }}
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
function setLang(next) {{
  lang = next;
  localStorage.setItem("vox_silici_lang", next);
  document.documentElement.lang = next;
  // Auto-switch bilingual framing tab if present
  const matchIdx = DATA.framings.findIndex(f => f.framing.id === (next === "nl" ? "prompt_nl" : "prompt_en"));
  if (matchIdx >= 0) activeFramingIdx = matchIdx;
  render();
}}
function esc(s) {{
  return String(s ?? "").replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[c]));
}}
function fmtScore(x) {{
  const n = Number(x || 0);
  return (n >= 0 ? "+" : "") + n.toFixed(2);
}}
function fmtPct(x) {{
  return Math.round(Number(x || 0) * 100) + "%";
}}
function scoreStyle(x) {{
  const n = Number(x || 0);
  if (n >= 0.4) return "background: #dcfce7; color: #006837; border: 1px solid #86efac;";
  if (n <= -0.4) return "background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5;";
  return "background: #f1f5f9; color: #1e293b; border: 1px solid #cbd5e1;";
}}
function mDisplay(m) {{
  const p = DATA.model_provenance?.[m];
  if (!p) return m;
  return p.resolved_model && p.resolved_model !== m ? `${{p.resolved_model}}` : m;
}}
function mSub(m) {{
  const p = DATA.model_provenance?.[m];
  if (!p) return "";
  const parts = [p.provider];
  if (p.cli_version) parts.push(p.cli_version);
  return parts.join(" · ");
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
function renderBar(dist, small=false) {{
  const bNames = I18N[lang].buckets;
  const segs = BUCKETS.map((b, i) => {{
    const pct = Number(dist?.[b] || 0);
    if (pct <= 0.05) return "";
    const label = (!small && pct >= 11) ? `${{Math.round(pct)}}%` : "";
    return `<div class="bar-seg ${{BUCKET_CLASS[i]}}" style="width:${{pct}}%" title="${{esc(bNames[b])}}: ${{pct.toFixed(1)}}%">${{label}}</div>`;
  }}).join("");
  return `<div class="bar ${{small ? 'sm' : ''}}">${{segs}}</div>`;
}}

function render() {{
  const fr = DATA.framings[activeFramingIdx];
  if (!activeSubgroupId || !fr.subgroups.some(s => s.subgroup_id === activeSubgroupId)) {{
    activeSubgroupId = fr.subgroups[0]?.subgroup_id || null;
  }}
  const selectedSub = fr.subgroups.find(s => s.subgroup_id === activeSubgroupId);
  const hl = fr.headline;
  const bNames = I18N[lang].buckets;
  const sB = I18N[lang].shortBuckets;
  const tiers = I18N[lang].tiers;
  const faults = I18N[lang].faults;

  const langSwitch = `<div class="lang-switch">
    <button class="lang-btn ${{lang === 'en' ? 'active' : ''}}" onclick="setLang('en')">EN</button>
    <button class="lang-btn ${{lang === 'nl' ? 'active' : ''}}" onclick="setLang('nl')">NL</button>
  </div>`;

  const nav = DATA.portfolio_nav;
  const shortCols = I18N[lang].shortCols || {{}};
  const navLbl = item => shortCols[item.study_id] || item.study_id.replace(/^amsterdam_/, "").replaceAll("_", " ");
  const isAms = String(DATA.population?.id || "").includes("amsterdam");
  const logoHtml = (isAms && LOGOS[lang]) ? `${{LOGOS[lang]}}<span class="brand-divider"></span>` : "";
  document.getElementById("topbar").innerHTML = `<div class="top-bar"><div class="top-bar-inner">
    <a class="brand-lockup" href="${{nav ? esc(nav.hub_href) : '#'}}">
      ${{logoHtml}}
      <span>${{esc(t('brand'))}}</span>
    </a>
    <div class="top-nav-right">
      ${{nav ? `<a href="${{esc(nav.hub_href)}}">← ${{esc(t('portfolioHub'))}}</a>` : ''}}
      ${{nav ? `<a href="${{esc(nav.hub_href)}}#methodology">${{esc(t('methLink'))}}</a>` : ''}}
      ${{nav?.prev ? `<a href="${{esc(nav.prev.href)}}">‹ ${{esc(navLbl(nav.prev))}}</a>` : ''}}
      ${{nav?.next ? `<a href="${{esc(nav.next.href)}}">${{esc(navLbl(nav.next))}} ›</a>` : ''}}
      ${{langSwitch}}
    </div>
  </div></div>`;

  const framingTabs = DATA.framings.length > 1
    ? `<div class="tabs">${{DATA.framings.map((f, idx) =>
        `<button class="tab ${{idx === activeFramingIdx ? 'active' : ''}}" onclick="setFraming(${{idx}})">${{esc(f.framing.label)}}</button>`
      ).join("")}}</div>`
    : "";

  const headlineModelsHtml = [
    `<div class="model-row">
      <strong>${{esc(t('ensembleWeighted'))}}</strong>
      ${{renderBar(hl.ensemble.distribution)}}
      <span class="num" style="text-align:right;font-weight:600">${{fmtScore(hl.ensemble.mean_score)}}</span>
      <span class="num" style="text-align:right;color:var(--muted)">${{esc(t('net'))}} ${{hl.ensemble.net_support >= 0 ? '+' : ''}}${{hl.ensemble.net_support.toFixed(1)}}</span>
    </div>`,
    ...DATA.models.map(m => {{
      const cell = hl.by_model[m];
      if (!cell) return "";
      return `<div class="model-row">
        <span><strong>${{esc(mDisplay(m))}}</strong><div class="stat-sub">${{esc(mSub(m))}}</div></span>
        ${{renderBar(cell.distribution)}}
        <span class="num" style="text-align:right;font-weight:500">${{fmtScore(cell.mean_score)}}</span>
        <span class="num" style="text-align:right;color:var(--muted)">${{esc(t('net'))}} ${{cell.net_support >= 0 ? '+' : ''}}${{cell.net_support.toFixed(1)}}</span>
      </div>`;
    }})
  ].join("");

  const heatHeader = `<tr>
    <th class="col-sub">${{esc(t('subgroupCol'))}}</th>
    <th class="col-wt">${{esc(t('weightCol'))}}</th>
    ${{DATA.models.map(m => `<th class="col-model">${{esc(mDisplay(m))}}</th>`).join("")}}
    <th class="col-model">${{esc(t('ensembleCol'))}}</th>
    <th class="col-conv">${{esc(t('convergenceCol'))}}</th>
  </tr>`;

  const heatRows = fr.subgroups.map(s => {{
    const isSel = s.subgroup_id === activeSubgroupId;
    const modelTds = DATA.models.map(m => {{
      const cell = s.by_model[m];
      if (!cell) return `<td class="col-model" style="color:var(--muted)">—</td>`;
      return `<td class="col-model">
        <span class="score-chip num" style="${{scoreStyle(cell.mean_score)}}">${{fmtScore(cell.mean_score)}}</span>
        <div style="margin-top:6px">${{renderBar(cell.distribution, true)}}</div>
      </td>`;
    }}).join("");
    return `<tr class="clickable ${{isSel ? 'selected' : ''}}" onclick="selectSub('${{esc(s.subgroup_id)}}')">
      <td class="col-sub"><strong>${{esc(s.label)}}</strong><div class="stat-sub">${{esc(t('salience'))}} ${{fmtPct(s.ensemble.salience)}}</div></td>
      <td class="col-wt num">${{Math.round(s.weight * 100)}}%</td>
      ${{modelTds}}
      <td class="col-model">
        <span class="score-chip num" style="${{scoreStyle(s.ensemble.mean_score)}}">${{fmtScore(s.ensemble.mean_score)}}</span>
        <div style="margin-top:6px">${{renderBar(s.ensemble.distribution, true)}}</div>
      </td>
      <td class="col-conv">
        <span class="badge ${{esc(s.convergence.tier)}}">${{esc(tiers[s.convergence.tier] || s.convergence.tier)}}</span>
        <div class="stat-sub num">${{fmtPct(s.convergence.score)}} (Δ ${{s.convergence.score_spread.toFixed(2)}})</div>
        ${{s.convergence.noise_floor ? `<div class="stat-sub num">${{esc(t('noise'))}} Δ ${{s.convergence.noise_floor.score_spread.toFixed(2)}} · ${{esc(t(s.convergence.noise_floor.split_status === 'beyond_noise' ? 'beyondNoise' : 'withinNoise'))}}</div>` : ''}}
      </td>
    </tr>`;
  }}).join("");

  const flDefs = [
    ["consensus_support", "#006837"],
    ["consensus_oppose", "#b91c1c"],
    ["internally_divided", "#b45309"],
    ["consensus_neutral", "#475569"],
    ["model_disagreement", "#dc2626"],
  ];
  const subLabelMap = Object.fromEntries(fr.subgroups.map(s => [s.subgroup_id, s.label]));
  const faultHtml = flDefs.map(([key, color]) => {{
    const ids = fr.fault_lines[key] || [];
    const items = ids.length
      ? ids.map(id => `<span class="fault-item" style="cursor:pointer" onclick="selectSub('${{esc(id)}}')">${{esc(subLabelMap[id] || id)}}</span>`).join("")
      : `<span class="stat-sub">${{esc(t('none'))}}</span>`;
    return `<div class="fault-box"><h3 style="color:${{color}}">${{esc(faults[key] || key)}} (${{ids.length}})</h3>${{items}}</div>`;
  }}).join("");

  let inspectorHtml = "";
  if (selectedSub) {{
    const sharedTags = selectedSub.frames.shared.map(x => `<span class="tag">${{esc(tFrame(x.frame))}} (${{x.count}})</span>`).join("");
    const uniqueTags = selectedSub.frames.unique.map(x => `<span class="tag unique">${{esc(tFrame(x.frame))}} (1)</span>`).join("");
    const cards = DATA.models.map(m => {{
      const c = selectedSub.by_model[m];
      if (!c) return `<div class="model-card"><h4>${{esc(mDisplay(m))}}</h4><div class="stat-sub">${{esc(t('noData'))}}</div></div>`;
      return `<div class="model-card">
        <h4><span>${{esc(mDisplay(m))}} <span class="stat-sub" style="font-weight:400">(${{esc(mSub(m))}})</span></span><span class="num">${{fmtScore(c.mean_score)}} · ${{esc(t('salience'))}} ${{fmtPct(c.salience)}}</span></h4>
        ${{renderBar(c.distribution)}}
        <div class="stat-sub num" style="margin-top:6px">
          ${{sB[0]}} ${{c.distribution.strongly_oppose.toFixed(0)}}% · ${{sB[1]}} ${{c.distribution.oppose.toFixed(0)}}% · ${{sB[2]}} ${{c.distribution.neutral.toFixed(0)}}% · ${{sB[3]}} ${{c.distribution.support.toFixed(0)}}% · ${{sB[4]}} ${{c.distribution.strongly_support.toFixed(0)}}%
        </div>
        <div class="small-label">${{esc(t('topFor'))}}</div>
        <ul class="compact">${{c.top_for.map(x => `<li>${{esc(x)}}</li>`).join("")}}</ul>
        <div class="small-label">${{esc(t('topAgainst'))}}</div>
        <ul class="compact">${{c.top_against.map(x => `<li>${{esc(x)}}</li>`).join("")}}</ul>
        <div class="small-label">${{esc(t('tippingPoint'))}}</div>
        <div style="font-size:13px;color:#1f2937">${{esc(c.tipping_point)}}</div>
        <div class="small-label">${{esc(t('uncertaintyNote'))}}</div>
        <div style="font-size:12.5px;color:var(--muted)">${{esc(c.uncertainty_note)}}</div>
      </div>`;
    }}).join("");

    inspectorHtml = `<div class="card section">
      <h2>${{esc(t('deepDive'))}} — ${{esc(selectedSub.label)}}</h2>
      <div class="stat-sub" style="margin-bottom:10px">${{esc(selectedSub.profile)}}</div>
      <div style="margin-bottom:8px">
        <span class="small-label" style="margin-right:8px">${{esc(t('convergentFrames'))}}</span>${{sharedTags || `<span class="stat-sub">${{esc(t('none'))}}</span>`}}
        <span class="small-label" style="margin:0 8px 0 14px">${{esc(t('uniqueFrames'))}}</span>${{uniqueTags || `<span class="stat-sub">${{esc(t('none'))}}</span>`}}
      </div>
      <div class="inspector-grid">${{cards}}</div>
    </div>`;
  }}

  let calHtml = "";
  if (DATA.calibration && DATA.calibration.leaderboard) {{
    const cal = DATA.calibration;
    const rows = cal.leaderboard.map(r => {{
      const o = r.overall || {{}};
      const s = r.subgroups || {{}};
      return `<tr>
        <td><strong>${{esc(r.predictor)}}</strong></td>
        <td class="num">${{o.bucket_mae_pp != null ? o.bucket_mae_pp.toFixed(2) + ' pp' : '—'}}</td>
        <td class="num">${{o.net_support_bias_pp != null ? (o.net_support_bias_pp >= 0 ? '+' : '') + o.net_support_bias_pp.toFixed(1) + ' pp' : '—'}}</td>
        <td class="num">${{s.avg_bucket_mae_pp != null ? s.avg_bucket_mae_pp.toFixed(2) + ' pp' : '—'}}</td>
        <td class="num">${{s.avg_js_distance != null ? s.avg_js_distance.toFixed(3) : '—'}}</td>
        <td class="num">${{s.rank_correlation_spearman != null ? s.rank_correlation_spearman.toFixed(3) : '—'}}</td>
      </tr>`;
    }}).join("");
    calHtml = `<div class="card section">
      <h2>${{esc(t('calTitle'))}} (${{esc(cal.actuals_meta.source)}})</h2>
      <div class="stat-sub" style="margin-bottom:12px">
        ${{esc(t('fieldDates'))}}: ${{esc(cal.actuals_meta.field_dates || 'n/a')}} · ${{esc(t('sample'))}}: ${{esc(cal.actuals_meta.sample_size || 'n/a')}} · ${{esc(t('framingEvaluated'))}}: ${{esc(cal.framing_id)}}
        ${{cal.actuals_meta.notes ? ' · ' + esc(cal.actuals_meta.notes) : ''}}
      </div>
      <table>
        <thead><tr>
          <th>${{esc(t('predictorCol'))}}</th>
          <th>${{esc(t('headlineMaeCol'))}}</th>
          <th>${{esc(t('headlineBiasCol'))}}</th>
          <th>${{esc(t('subMaeCol'))}}</th>
          <th>${{esc(t('subJsCol'))}}</th>
          <th>${{esc(t('rankRhoCol'))}}</th>
        </tr></thead>
        <tbody>${{rows}}</tbody>
      </table>
    </div>`;
  }}

  const popSizeNote = DATA.population.population_size
    ? ` · ~${{Math.round(DATA.population.population_size / 1000).toLocaleString(lang === 'nl' ? 'nl-NL' : 'en-US')}}k`
    : "";

  let mapSectionHtml = "";
  if (AMS_MAP && AMS_MAP.features) {{
    const subById = Object.fromEntries(fr.subgroups.map(s => [s.subgroup_id, s]));
    const polys = AMS_MAP.features.map(f => {{
      if (!f.residential) {{
        return `<path class="ams-nonres" d="${{f.d}}"><title>${{esc(f.name)}} (non-residential)</title></path>`;
      }}
      const s = subById[f.id];
      const sc = s ? s.ensemble.mean_score : 0;
      const isSel = f.id === activeSubgroupId;
      return `<path class="ams-dist ${{isSel ? 'selected' : ''}}" d="${{f.d}}" fill="${{mapFill(sc)}}" onclick="selectSub('${{esc(f.id)}}')">
        <title>${{esc(f.name)}}: ${{fmtScore(sc)}} (${{esc(t('net'))}} ${{s ? (s.ensemble.net_support >= 0 ? '+' : '') + s.ensemble.net_support.toFixed(0) : '0'}} pp)</title>
      </path>`;
    }}).join("");
    const labels = AMS_MAP.features.map(f => {{
      if (!f.residential) {{
        return `<text x="${{f.cx}}" y="${{f.cy}}" class="ams-lbl" style="font-size:9px;fill:#64748b;font-weight:500">${{esc(f.name)}}</text>`;
      }}
      const s = subById[f.id];
      const sc = s ? s.ensemble.mean_score : 0;
      const tc = mapTextColor(sc);
      const st = mapStrokeColor(sc);
      return `<text x="${{f.cx}}" y="${{f.cy - 3}}" class="ams-lbl" style="fill:${{tc}};stroke:${{st}}">${{esc(f.name)}}</text>
        <text x="${{f.cx}}" y="${{f.cy + 10}}" class="ams-val" style="fill:${{tc}};stroke:${{st}}">${{fmtScore(sc)}}</text>`;
    }}).join("");

    const sel = selectedSub;
    const infoPanel = sel ? `<div class="map-info">
      <h3>${{esc(sel.label)}}</h3>
      <div class="stat-sub">${{Math.round(sel.weight * 100)}}% ${{esc(t('weightCol').toLowerCase())}} · ${{esc(faults[sel.convergence.fault_line] || sel.convergence.fault_line)}}</div>
      <div class="map-kv">
        <div class="map-kv-box"><div class="stat-sub">${{esc(t('ensembleCol'))}}</div><div style="font-size:20px;font-weight:600" class="num">${{fmtScore(sel.ensemble.mean_score)}}</div></div>
        <div class="map-kv-box"><div class="stat-sub">${{esc(t('net'))}}</div><div style="font-size:20px;font-weight:600" class="num">${{sel.ensemble.net_support >= 0 ? '+' : ''}}${{sel.ensemble.net_support.toFixed(0)}} pp</div></div>
        <div class="map-kv-box"><div class="stat-sub">${{esc(t('convergenceCol'))}}</div><div style="font-size:18px;font-weight:600" class="num">${{fmtPct(sel.convergence.score)}}</div></div>
        <div class="map-kv-box"><div class="stat-sub">${{esc(t('salience'))}}</div><div style="font-size:18px;font-weight:600" class="num">${{fmtPct(sel.ensemble.salience)}}</div></div>
      </div>
      ${{renderBar(sel.ensemble.distribution)}}
      <div class="stat-sub" style="margin-top:10px">${{esc(t('mapInspectHint'))}}</div>
    </div>` : "";

    mapSectionHtml = `<div class="card section">
      <h2>${{esc(t('mapTitle'))}}</h2>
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
        ${{infoPanel}}
      </div>
    </div>`;
  }}

  document.getElementById("app").innerHTML = `
    <header>
      <h1>${{esc(locField(DATA.study, 'title'))}}</h1>
      <p class="question">${{esc(locField(DATA.study, 'question'))}}</p>
      <div class="meta-pills">
        ${{DATA.allow_web ? `<span class="pill mode">${{esc(t('webEnabled'))}}</span>` : ''}}
        <span class="pill">${{esc(t('population'))}}: ${{esc(DATA.population.name)}} (${{DATA.population.subgroup_count}} ${{esc(t('segments'))}}${{popSizeNote}})</span>
        <span class="pill">${{esc(t('models'))}}: ${{esc(DATA.models.map(mDisplay).join(" · "))}}</span>
        <span class="pill">${{DATA.execution.succeeded}} ${{esc(t('callsSucceeded'))}}</span>
      </div>
    </header>
    ${{framingTabs}}
    ${{hl.noise_floor ? `<p class="stat-sub">${{esc(t('noiseFloor').replace('{{n}}', DATA.repeats || ''))}}: ${{Object.entries(hl.noise_floor.by_model).map(([m, v]) => `${{esc(m)}} Δ ${{v.score_spread.toFixed(2)}}`).join(' · ')}}.</p>` : ''}}
    <div class="grid-4">
      <div class="card kpi-card">
        <div class="kpi-label">${{esc(t('ensembleStance'))}}</div>
        <div class="stat-val num">${{fmtScore(hl.ensemble.mean_score)}}</div>
        <div class="stat-sub">${{esc(t('weightedScale'))}} · ${{esc(t('net'))}} ${{hl.ensemble.net_support >= 0 ? '+' : ''}}${{hl.ensemble.net_support.toFixed(1)}} pp</div>
      </div>
      <div class="card kpi-card">
        <div class="kpi-label">${{esc(t('headlineConvergence'))}}</div>
        <div class="stat-val num">${{fmtPct(hl.convergence_score)}}</div>
        <div class="stat-sub"><span class="badge ${{esc(hl.agreement_tier)}}">${{esc(tiers[hl.agreement_tier] || hl.agreement_tier)}}</span> · ${{esc(t('spread'))}} Δ ${{hl.score_spread.toFixed(2)}}${{hl.noise_floor ? ` · ${{esc(t('noise'))}} Δ ${{hl.noise_floor.score_spread.toFixed(2)}}` : ''}}</div>
      </div>
      <div class="card kpi-card">
        <div class="kpi-label">${{esc(t('avgSubgroupConv'))}}</div>
        <div class="stat-val num">${{fmtPct(hl.avg_subgroup_convergence)}}</div>
        <div class="stat-sub">${{esc(t('acrossSegments').replace('{{n}}', fr.subgroups.length))}}</div>
      </div>
      <div class="card kpi-card">
        <div class="kpi-label">${{esc(t('divergenceAlerts'))}}</div>
        <div class="stat-val num">${{(fr.fault_lines.model_disagreement || []).length}}</div>
        <div class="stat-sub">${{esc(t('subgroupsDiverge'))}}</div>
      </div>
    </div>

    <div class="card section">
      <h2>${{esc(t('headlinePollTitle'))}}</h2>
      ${{headlineModelsHtml}}
      <div class="legend">
        <span><i class="dot seg-so"></i>${{esc(bNames.strongly_oppose)}}</span>
        <span><i class="dot seg-op"></i>${{esc(bNames.oppose)}}</span>
        <span><i class="dot seg-ne"></i>${{esc(bNames.neutral)}}</span>
        <span><i class="dot seg-su"></i>${{esc(bNames.support)}}</span>
        <span><i class="dot seg-ss"></i>${{esc(bNames.strongly_support)}}</span>
      </div>
    </div>

    ${{mapSectionHtml}}

    <div class="card section">
      <h2>${{esc(t('faultLinesTitle'))}}</h2>
      <div class="fault-grid">${{faultHtml}}</div>
    </div>

    <div class="card section">
      <h2>${{esc(t('heatmapTitle'))}}</h2>
      <div style="overflow-x:auto">
        <table class="conv-table">
          <thead>${{heatHeader}}</thead>
          <tbody>${{heatRows}}</tbody>
        </table>
      </div>
    </div>

    ${{inspectorHtml}}
    ${{calHtml}}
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

function setFraming(idx) {{ activeFramingIdx = idx; render(); }}
function selectSub(id) {{ activeSubgroupId = id; render(); }}
render();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Feed test report (kind = "feed"): server-rendered, same stylesheet
# ---------------------------------------------------------------------------

_FEED_METRIC_LABELS = (
    ("stop_rate", "Stop"),
    ("comprehension", "Gets it"),
    ("save_rate", "Save"),
    ("reply_rate", "Reply"),
    ("perceived_as_ad", "Reads as ad"),
)

_FEED_CSS = """
  .feed-bar-row { display: grid; grid-template-columns: 190px 1fr 56px; gap: 10px; align-items: center; font-size: 12.5px; padding: 2px 0; }
  .feed-bar { height: 10px; background: #eef0f4; border-radius: 2px; overflow: hidden; }
  .feed-bar > i { display: block; height: 100%; background: var(--civic-blue); }
  .feed-bar.ens > i { background: var(--border-strong); }
  .feed-bar.ad > i { background: var(--op); }
  .post-text { white-space: pre-wrap; background: var(--surface-2); border: 1px solid var(--border); padding: 12px 14px; font-size: 14px; margin: 0 0 10px; }
  .flag { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
  .metric-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 16px; }
  .rank-num { font-size: 20px; font-weight: 600; }
"""


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _feed_bar(label: str, value: float, cls: str = "") -> str:
    width = max(0.0, min(100.0, float(value)))
    return (
        f'<div class="feed-bar-row"><span>{_esc(label)}</span>'
        f'<div class="feed-bar {cls}"><i style="width:{width:.1f}%"></i></div>'
        f'<span class="num">{_fmt(value)}%</span></div>'
    )


def generate_feed_html_report(analysis: dict[str, Any]) -> str:
    """Render the feed-test report: ranked variants, per-model bars, confusions and takeaways."""
    feed = analysis["feed"]
    study = analysis["study"]
    title = _esc(study["title"])
    models = analysis.get("models", [])
    nav = analysis.get("portfolio_nav") or {}

    pills = [
        f"Network: {feed['network']}",
        f"Format: {feed['format'] or 'unspecified'}",
        f"Audience: {analysis['population']['name']} ({analysis['population']['subgroup_count']} segments)",
        f"Models: {' · '.join(models)}",
        f"{analysis['execution']['succeeded']}/{analysis['execution']['total_calls']} simulations",
        f"Prompt: {analysis.get('prompt_version', '')}",
    ]
    mode_pill = (
        '<span class="pill mode">With web search</span>' if analysis.get("allow_web") else '<span class="pill">No web search</span>'
    )

    rank_rows = []
    for r in feed["ranking"]:
        flag = '<span class="badge flag">nobody gets it</span>' if r["nobody_gets_it"] else ""
        rank_rows.append(
            f"<tr><td class=\"rank-num\">{r['rank']}</td><td><strong>{_esc(r['label'])}</strong>"
            f"<div class=\"stat-sub\">{_esc(r['variant_id'])}</div></td>"
            f"<td class=\"num\"><strong>{_fmt(r['composite'], 2)}</strong></td>"
            + "".join(f"<td class=\"num\">{_fmt(r[m])}</td>" for m, _ in _FEED_METRIC_LABELS)
            + f"<td><span class=\"badge {_esc(r['agreement_tier'])}\">{_esc(r['agreement_tier'])}</span></td>"
            f"<td>{flag}</td></tr>"
        )
    head_cells = "".join(f"<th>{_esc(lbl)} %</th>" for _, lbl in _FEED_METRIC_LABELS)
    agree = feed.get("model_rank_agreement") or {}
    agree_line = (
        f"Models agree on the order: mean Spearman {_fmt(agree['mean_spearman'], 2)}."
        if agree.get("mean_spearman") is not None
        else "Order agreement between models needs at least 3 variants and 2 models."
    )

    variant_cards = []
    ranked_ids = [r["variant_id"] for r in feed["ranking"]]
    by_id = {v["variant"]["id"]: v for v in feed["variants"]}
    ordered = [by_id[i] for i in ranked_ids] + [v for v in feed["variants"] if v["variant"]["id"] not in ranked_ids]
    for v in ordered:
        var = v["variant"]
        if var.get("slides"):
            post_html = "<ol>" + "".join(f"<li>{_esc(sl)}</li>" for sl in var["slides"]) + "</ol>"
        else:
            post_html = f'<p class="post-text">{_esc(var["text"])}</p>'
        media_html = f'<div class="stat-sub">Visual: {_esc(var["media"])}</div>' if var.get("media") else ""

        metric_blocks = []
        for m, lbl in _FEED_METRIC_LABELS:
            rows = []
            if v["ensemble"]:
                rows.append(_feed_bar("Ensemble", v["ensemble"][m], "ens"))
            for mlabel in models:
                cell = v["by_model"].get(mlabel)
                if cell:
                    rows.append(_feed_bar(mlabel, cell[m], "ad" if m == "perceived_as_ad" else ""))
            spread = v["convergence"]["spread_pp"].get(m, 0.0)
            metric_blocks.append(
                f'<div><div class="small-label">{_esc(lbl)} · model spread {_fmt(spread)} pp</div>{"".join(rows)}</div>'
            )

        conf_html = "".join(
            f'<li>{_esc(c["text"])} <span class="stat-sub">×{c["count"]}</span></li>' for c in v["confusions"]
        ) or "<li>None reported.</li>"
        take_html = "".join(
            f'<li><span class="stat-sub">{_esc(t["subgroup_id"])} · {_esc(t["model"])}:</span> {_esc(t["text"])}</li>'
            for t in v["takeaways"]
        )
        best = v["best_lines"][0]["text"] if v["best_lines"] else ""
        weak = v["weakest_lines"][0]["text"] if v["weakest_lines"] else ""
        flag_html = (
            f'<p><span class="badge flag">nobody gets it</span> Ensemble comprehension '
            f'{_fmt(v["ensemble"]["comprehension"] if v["ensemble"] else None)}% is below '
            f'{_fmt(feed["comprehension_flag_threshold"], 0)}%.</p>'
            if v["nobody_gets_it"]
            else ""
        )
        low_subs = (
            f'<div class="stat-sub">Comprehension below {_fmt(feed["comprehension_flag_threshold"], 0)}% in: '
            f'{_esc(", ".join(v["low_comprehension_subgroups"]))}</div>'
            if v["low_comprehension_subgroups"]
            else ""
        )
        composite = _fmt(v["ensemble"]["composite"], 2) if v["ensemble"] else "—"
        nf = v["convergence"].get("noise_floor")
        noise_html = (
            f' · noise {_fmt(nf["max_metric_spread_pp"])} pp ('
            + ("split beyond noise" if nf["split_status"] == "beyond_noise" else "within noise") + ")"
            if nf else ""
        )
        variant_cards.append(
            f"""<div class="card section">
  <h2>{_esc(var["label"])} <span class="stat-sub">({_esc(var["id"])}) · composite {composite} ·
  <span class="badge {_esc(v["convergence"]["tier"])}">{_esc(v["convergence"]["tier"])}</span>{_esc(noise_html)}</span></h2>
  {flag_html}{post_html}{media_html}{low_subs}
  <div class="metric-grid" style="margin-top:12px">{"".join(metric_blocks)}</div>
  <div class="inspector-grid">
    <div><div class="small-label">Confusions</div><ul class="compact">{conf_html}</ul>
      <div class="small-label">Best line (most cited)</div><p>{_esc(best) or "—"}</p>
      <div class="small-label">Weakest line (most cited)</div><p>{_esc(weak) or "—"}</p></div>
    <div><div class="small-label">What they think it is about</div><ul class="compact">{take_html}</ul></div>
  </div>
</div>"""
        )

    cal_html = ""
    cal = analysis.get("calibration")
    if cal and cal.get("kind") == "feed":
        cal_rows = "".join(
            f"<tr><td>{_esc(row['predictor'])}</td><td class=\"num\">{row['matched_variants']}</td>"
            f"<td class=\"num\">{_fmt(row['rank_spearman_composite_vs_engagement'], 3)}</td>"
            f"<td class=\"num\">{_fmt(row['rank_spearman_save_rate_vs_saves'], 3)}</td>"
            f"<td class=\"num\">{_fmt(row['rank_spearman_reply_rate_vs_replies'], 3)}</td></tr>"
            for row in cal["leaderboard"]
        )
        cal_html = f"""<div class="card section">
  <h2>Calibration vs. real post metrics ({_esc(cal["actuals_meta"]["source"])})</h2>
  <table><thead><tr><th>Predictor</th><th>Variants</th><th>ρ composite vs engagement/view</th>
  <th>ρ save rate vs saves/view</th><th>ρ reply rate vs replies/view</th></tr></thead><tbody>{cal_rows}</tbody></table>
  <p class="stat-sub">{_esc(cal["engagement_formula"])}. {_esc(cal["caveat"])}</p>
</div>"""

    hub_link = f'<a href="{_esc(nav["hub_href"])}">Portfolio Hub</a>' if nav.get("hub_href") else ""
    errors = analysis["execution"].get("errors") or []
    err_html = ""
    if errors:
        err_items = "".join(
            f"<li>{_esc(e['variant_id'])} · {_esc(e['subgroup_id'])} · {_esc(e['model_label'])}: {_esc(e['error'])}</li>"
            for e in errors[:20]
        )
        err_html = f'<div class="card section"><h2>Failed calls ({len(errors)})</h2><ul class="compact">{err_items}</ul></div>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Vox Silici — {title}</title>
<style>
{REPORT_CSS}{_FEED_CSS}
</style>
</head>
<body>
<div class="brand-stripe"></div>
<div class="top-bar"><div class="top-bar-inner"><span class="brand-lockup">Vox Silici · Feed test</span>
<span class="top-nav-right">{hub_link}</span></div></div>
<div class="wrap">
<header>
  <h1>{title}</h1>
  <p class="question">{_esc(study.get("context", ""))}</p>
  <div class="meta-pills">{mode_pill}{"".join(f'<span class="pill">{_esc(p)}</span>' for p in pills)}</div>
</header>
<div class="card section">
  <h2>Variants ranked by composite</h2>
  <div style="overflow-x:auto"><table>
    <thead><tr><th>#</th><th>Variant</th><th>Composite</th>{head_cells}<th>Agreement</th><th></th></tr></thead>
    <tbody>{"".join(rank_rows)}</tbody>
  </table></div>
  <p class="stat-sub">{_esc(feed["composite_formula"])}. Ensemble = equal-weight mean of models, audience-weighted across segments. {_esc(agree_line)}</p>
</div>
{"".join(variant_cards)}
{cal_html}
{err_html}
<div class="disclaimer">Feed tests are a filter, not a forecast. Language models are poor at predicting virality: use this to catch hooks nobody understands and to rank variants weakly. Every run is logged so predictions can be calibrated against real post metrics (<code>vox calibrate</code>).</div>
</div>
</body>
</html>
"""
