"""Command-line interface: doctor, ask, run, feed, view, calibrate, export-dataset, portfolio.

`vox run` also runs rate studies (kind = "rate", runs/rate/).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from voxsilici import paths
from voxsilici.adapters import doctor_report
from voxsilici.calibration import (
    evaluate_calibration,
    evaluate_feed_calibration,
    export_calibration_dataset,
)
from voxsilici.models import (
    STUDY_KIND_FEED,
    STUDY_KIND_RATE,
    FeedStudy,
    RateStudy,
    Population,
    load_population,
    load_structured_file,
    load_study,
    parse_actuals,
    parse_feed_actuals,
    population_from_data,
    study_from_data,
    study_kind,
)
from voxsilici.portfolio import build_portfolio
from voxsilici.report import generate_html_report
from voxsilici.runner import run_study

# Feed runs live in runs/feed/ so they never rebuild or relink the opinion portfolio in runs/.
FEED_RUNS_SUBDIR = "feed"
# Rate runs (kind = "rate") live in runs/rate/ for the same reason.
RATE_RUNS_SUBDIR = "rate"

_resolve_population = paths.resolve_population
_resolve_study = paths.resolve_study


def _latest_run_dir(runs_root: Path) -> Path:
    runs = sorted(p for p in runs_root.iterdir() if p.is_dir() and (p / "analysis.json").exists())
    if not runs:
        raise FileNotFoundError(f"No completed runs found under {runs_root}")
    return runs[-1]


def cmd_doctor(_: argparse.Namespace) -> int:
    rows = doctor_report()
    print(f"{'PROVIDER':<10} {'STATUS':<10} {'VERSION':<22} {'NOTES'}")
    print("-" * 84)
    for r in rows:
        status = "READY" if r["available"] else "MISSING"
        print(f"{r['provider']:<10} {status:<10} {r['version'][:21]:<22} {r['notes']}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    slug = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in args.id.lower()).strip("_")
    out_path = paths.workspace() / "studies" / f"{slug}.toml"
    if out_path.exists() and not args.force:
        print(f"Error: {out_path} already exists (pass --force to overwrite)", file=sys.stderr)
        return 1
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    models_toml = ", ".join(json.dumps(m) for m in models)
    content = f"""id = {json.dumps(slug)}
title = {json.dumps(args.title or args.id)}
domain = {json.dumps(args.domain)}
question = {json.dumps(args.question)}
context = {json.dumps(args.context or "")}
population = {json.dumps(args.population)}
models = [{models_toml}]

[[framings]]
id = "neutral"
label = "Neutral Baseline"
text = ""
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    print(f"Created study: {out_path}")
    print(f"Next: vox run {out_path.stem}")
    return 0


def _runs_root(args: argparse.Namespace, study: object) -> Path:
    if getattr(args, "runs_dir", None):
        return Path(args.runs_dir)
    if isinstance(study, FeedStudy):
        return paths.runs_root() / FEED_RUNS_SUBDIR
    if isinstance(study, RateStudy):
        return paths.runs_root() / RATE_RUNS_SUBDIR
    return paths.runs_root()


def _population_for(study: object, override: str | None) -> Population | None:
    if isinstance(study, RateStudy):
        return None  # the panel is the models; a rate study has no population
    if override:
        return load_population(_resolve_population(override))
    if isinstance(study, FeedStudy) and study.population_inline is not None:
        return population_from_data(study.population_inline, default_id=study.population)
    return load_population(_resolve_population(study.population))  # type: ignore[attr-defined]


def _print_feed_summary(analysis: dict, out=None) -> None:
    out = out or sys.stdout
    feed = analysis["feed"]
    print(file=out)
    print(f"=== {analysis['study']['title']} ({analysis['run_id']}) ===", file=out)
    print(f"Feed:     {feed['network']} · {feed['format'] or 'post'} · {analysis['population']['name']}", file=out)
    print(f"Models:   {', '.join(analysis['models'])}", file=out)
    print(
        f"\n  {'#':>2}  {'VARIANT':<28} {'COMP':>6} {'STOP':>5} {'GETS':>5} {'SAVE':>5} {'REPLY':>5} {'AD':>5}  {'AGREE':<9} FLAG",
        file=out,
    )
    for r in feed["ranking"]:
        flag = "nobody gets it" if r["nobody_gets_it"] else ""
        print(
            f"  {r['rank']:>2}  {r['label'][:28]:<28} {r['composite']:6.2f} {r['stop_rate']:5.1f} "
            f"{r['comprehension']:5.1f} {r['save_rate']:5.1f} {r['reply_rate']:5.1f} {r['perceived_as_ad']:5.1f}  "
            f"{r['agreement_tier']:<9} {flag}",
            file=out,
        )
    agree = feed.get("model_rank_agreement") or {}
    if agree.get("mean_spearman") is not None:
        print(f"\n  Model order agreement (mean Spearman): {agree['mean_spearman']:+.2f}", file=out)
    failed = analysis["execution"]["failed"]
    if failed:
        print(f"  Failed calls: {failed} (see analysis.json execution.errors)", file=out)
    cal = analysis.get("calibration")
    if cal and cal.get("leaderboard"):
        print(f"\n[Calibration vs real post metrics: {cal['actuals_meta']['source']}]", file=out)
        print(f"  {'PREDICTOR':<26} {'VARIANTS':>8} {'RHO COMPOSITE~ENG/VIEW':>23}", file=out)
        for row in cal["leaderboard"]:
            rho = row["rank_spearman_composite_vs_engagement"]
            print(f"  {row['predictor']:<26} {row['matched_variants']:>8} {('%.3f' % rho) if rho is not None else '—':>23}", file=out)
        print(f"  {cal['caveat']}", file=out)


def _print_terminal_summary(analysis: dict) -> None:
    if analysis.get("kind") == STUDY_KIND_FEED:
        _print_feed_summary(analysis)
        return
    if analysis.get("kind") == STUDY_KIND_RATE:
        from voxsilici.rate import print_rate_summary

        print_rate_summary(analysis)
        return
    print()
    print(f"=== {analysis['study']['title']} ({analysis['run_id']}) ===")
    print(f"Question: {analysis['study']['question']}")
    print(f"Models:   {', '.join(analysis['models'])}")
    for fr in analysis["framings"]:
        hl = fr["headline"]
        ens = hl["ensemble"]
        print(
            f"\n[{fr['framing']['label']}] "
            f"Ensemble mean: {ens['mean_score']:+.2f} | Net support: {ens['net_support']:+.1f} pp | "
            f"Headline convergence: {hl['convergence_score']*100:.0f}% ({hl['agreement_tier']})"
        )
        print(f"  {'SUBGROUP':<30} {'ENS':>6}  {'NET':>7}  {'CONV':>6}  {'TIER':<10} {'FAULT LINE'}")
        for s in fr["subgroups"]:
            c = s["convergence"]
            e = s["ensemble"]
            print(
                f"  {s['label'][:29]:<30} {e['mean_score']:+6.2f}  {e['net_support']:+6.1f}  "
                f"{c['score']*100:5.0f}%  {c['tier']:<10} {c['fault_line']}"
            )
    cal = analysis.get("calibration")
    if cal and cal.get("leaderboard"):
        print(f"\n[Calibration vs Actuals: {cal['actuals_meta']['source']}]")
        print(f"  {'PREDICTOR':<20} {'HEADLINE MAE':>13} {'SUB AVG MAE':>13} {'RANK RHO':>10}")
        for row in cal["leaderboard"]:
            h_mae = f"{row['overall']['bucket_mae_pp']:.2f} pp" if row["overall"] else "—"
            s_mae = f"{row['subgroups']['avg_bucket_mae_pp']:.2f} pp" if row["subgroups"] else "—"
            rho = (
                f"{row['subgroups']['rank_correlation_spearman']:.3f}"
                if row["subgroups"] and row["subgroups"]["rank_correlation_spearman"] is not None
                else "—"
            )
            print(f"  {row['predictor']:<20} {h_mae:>13} {s_mae:>13} {rho:>10}")


def cmd_run(args: argparse.Namespace) -> int:
    study_path = _resolve_study(args.study)
    study = load_study(study_path)
    population = _population_for(study, args.population)

    model_overrides = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else None
    )
    runs_root = _runs_root(args, study)
    run_dir = run_study(
        study=study,
        population=population,
        runs_root=runs_root,
        model_overrides=model_overrides,
        max_workers=args.workers,
        retries=args.retries,
        timeout_s=args.timeout,
        allow_web=args.allow_web,
        quiet=args.quiet,
        repeats=args.repeats,
    )
    analysis = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
    if args.json:
        analysis["run_dir"] = str(run_dir.resolve())
        sys.stdout.write(json.dumps(analysis) + "\n")
        return 0
    if not args.quiet:
        _print_terminal_summary(analysis)
        print(f"\nArtifacts: {run_dir}")
        print(f"Report:    {run_dir / 'report.html'}")
    if args.cmux:
        subprocess.run(["cmux", "browser", "open", f"file://{run_dir / 'report.html'}"], check=False)
    elif args.open:
        subprocess.run(["open", str(run_dir / "report.html")], check=False)
    return 0


def _read_feed_study_input(ref: str | None) -> FeedStudy:
    """Load a feed study from a path/name, or JSON on stdin (ref '-' or no ref with piped stdin)."""
    if ref is None or ref == "-":
        if ref is None and sys.stdin.isatty():
            raise ValueError("Pass a feed study path/name, or pipe a JSON study on stdin")
        data = json.loads(sys.stdin.read())
        if not isinstance(data, dict):
            raise ValueError("Feed study JSON must be an object")
        default_id = "feed_stdin"
    else:
        path = _resolve_study(ref)
        data = load_structured_file(path)
        default_id = path.stem
    data.setdefault("kind", STUDY_KIND_FEED)
    if study_kind(data) != STUDY_KIND_FEED:
        raise ValueError(f"`vox feed` needs kind = \"feed\" (got {study_kind(data)!r}); use `vox run` for opinion studies")
    study = study_from_data(data, default_id=default_id)
    assert isinstance(study, FeedStudy)
    return study


def cmd_feed(args: argparse.Namespace) -> int:
    try:
        study = _read_feed_study_input(args.study)
        population = _population_for(study, args.population)
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    model_overrides = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    run_dir = run_study(
        study=study,
        population=population,
        runs_root=_runs_root(args, study),
        model_overrides=model_overrides,
        max_workers=args.workers,
        retries=args.retries,
        timeout_s=args.timeout,
        allow_web=args.allow_web,
        quiet=args.quiet,
        repeats=args.repeats,
    )
    analysis = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
    if args.json:
        analysis["run_dir"] = str(run_dir.resolve())
        sys.stdout.write(json.dumps(analysis) + "\n")
        return 0
    _print_feed_summary(analysis)
    print(f"\nArtifacts: {run_dir}")
    print(f"Report:    {run_dir / 'report.html'}")
    if args.cmux:
        subprocess.run(["cmux", "browser", "open", f"file://{run_dir / 'report.html'}"], check=False)
    elif args.open:
        subprocess.run(["open", str(run_dir / "report.html")], check=False)
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    runs_root = Path(args.runs_dir) if args.runs_dir else paths.runs_root()
    run_dir = Path(args.run) if args.run else _latest_run_dir(runs_root)
    analysis_path = run_dir / "analysis.json"
    if not analysis_path.exists():
        print(f"Error: {analysis_path} not found", file=sys.stderr)
        return 1
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    report_path = run_dir / "report.html"
    if args.rebuild or not report_path.exists():
        report_path.write_text(generate_html_report(analysis), encoding="utf-8")
    _print_terminal_summary(analysis)
    print(f"\nReport: {report_path}")
    if args.cmux:
        subprocess.run(["cmux", "browser", "open", f"file://{report_path}"], check=False)
    elif args.open:
        subprocess.run(["open", str(report_path)], check=False)
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    runs_root = Path(args.runs_dir) if args.runs_dir else paths.runs_root()
    run_dir = Path(args.run) if args.run else _latest_run_dir(runs_root)
    analysis_path = run_dir / "analysis.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))

    actuals_path = Path(args.actuals).expanduser()
    if not actuals_path.is_file():
        actuals_path = paths.resolve_study(args.actuals)  # actuals often sit in the study file
    raw = load_structured_file(actuals_path)
    actuals_dict = raw.get("actuals", raw)
    if analysis.get("kind") == STUDY_KIND_FEED:
        cal = evaluate_feed_calibration(analysis, parse_feed_actuals(actuals_dict))
    else:
        actuals = parse_actuals(actuals_dict)
        assert actuals is not None
        cal = evaluate_calibration(analysis, actuals, framing_id=args.framing)
    analysis["calibration"] = cal
    analysis_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    (run_dir / "report.html").write_text(generate_html_report(analysis), encoding="utf-8")
    _print_terminal_summary(analysis)
    print(f"\nUpdated calibration & report in: {run_dir}")
    return 0


def cmd_export_dataset(args: argparse.Namespace) -> int:
    runs_root = Path(args.runs_dir) if args.runs_dir else paths.runs_root()
    out_path = Path(args.output)
    count = export_calibration_dataset(runs_root, out_path)
    print(f"Exported {count} calibrated subgroup rows to {out_path}")
    return 0


def cmd_portfolio(args: argparse.Namespace) -> int:
    runs_root = Path(args.runs_dir) if args.runs_dir else paths.runs_root()
    out_path = Path(args.output) if args.output else (runs_root / "index.html")
    hub_path, count = build_portfolio(
        runs_root=runs_root,
        output_path=out_path,
        population_id=args.population,
        title=args.title,
        subtitle=args.subtitle,
        latest_per_study=not args.all_runs,
        exclude_mock=args.live_only,
        relink_reports=True,
        findings=load_structured_file(Path(args.findings).expanduser()) if args.findings else None,
    )
    print(f"Built linked portfolio with {count} study(ies): {hub_path}")
    if args.cmux:
        subprocess.run(["cmux", "browser", "open", f"file://{hub_path}"], check=False)
    elif args.open:
        subprocess.run(["open", str(hub_path)], check=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vox",
        description="Vox Silici: local multi-model population opinion simulation and calibration",
    )
    p.add_argument(
        "--home",
        help="Workspace folder for your studies, populations and runs (default: $VOX_HOME, else the current directory)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp_doc = sub.add_parser("doctor", help="Check installed local model CLIs")
    sp_doc.set_defaults(func=cmd_doctor)

    sp_ask = sub.add_parser("ask", help="Create a new study TOML file")
    sp_ask.add_argument("id", help="Short study slug (e.g. congestion_pricing)")
    sp_ask.add_argument("-q", "--question", required=True, help="Survey question to test")
    sp_ask.add_argument("-t", "--title", help="Human-readable title")
    sp_ask.add_argument("-c", "--context", default="", help="Optional neutral policy/background context")
    sp_ask.add_argument("-d", "--domain", default="policy", help="Topic domain tag")
    sp_ask.add_argument("-p", "--population", default="us_broad_6", help="Population preset name or path")
    sp_ask.add_argument(
        "-m",
        "--models",
        default="mock:gemini,mock:claude,mock:gpt",
        help="Comma-separated model specs (e.g. codex,claude,gemini)",
    )
    sp_ask.add_argument("--force", action="store_true", help="Overwrite existing study")
    sp_ask.set_defaults(func=cmd_ask)

    sp_run = sub.add_parser("run", help="Run a study across subgroups and models")
    sp_run.add_argument("study", help="Study name (in studies/) or path to TOML/JSON")
    sp_run.add_argument("-p", "--population", help="Override population preset or path")
    sp_run.add_argument("-m", "--models", help="Override comma-separated models (e.g. codex,claude,agy:gemini-4-neon-medium)")
    sp_run.add_argument("-w", "--workers", type=int, default=4, help="Parallel CLI worker count")
    sp_run.add_argument("--retries", type=int, default=1, help="Retries per failed cell")
    sp_run.add_argument("-n", "--repeats", type=int, help="Calls per cell (overrides the study's `repeats`); 3 or more measures the noise floor")
    sp_run.add_argument("--timeout", type=int, default=120, help="Per-call timeout in seconds")
    sp_run.add_argument("--allow-web", action="store_true", help="Allow web search in CLIs (default: strict closed-book)")
    sp_run.add_argument("--runs-dir", help="Custom runs output directory")
    sp_run.add_argument("--open", action="store_true", help="Open report.html in default macOS browser after run")
    sp_run.add_argument("--cmux", action="store_true", help="Open report.html in cmux browser split after run")
    sp_run.add_argument("--quiet", action="store_true", help="Suppress progress output")
    sp_run.add_argument("--json", action="store_true", help="Print only the analysis JSON (with run_dir) on stdout")
    sp_run.set_defaults(func=cmd_run)

    sp_feed = sub.add_parser(
        "feed",
        help="Run a feed test (post variants x audience x models); accepts a path, a name, or JSON on stdin",
    )
    sp_feed.add_argument("study", nargs="?", help="Feed study name/path (TOML/JSON), or '-' / omitted to read JSON on stdin")
    sp_feed.add_argument("-p", "--population", help="Override audience population preset or path")
    sp_feed.add_argument("-m", "--models", help="Override comma-separated models (e.g. claude,codex,agy)")
    sp_feed.add_argument("-w", "--workers", type=int, default=4, help="Parallel CLI worker count")
    sp_feed.add_argument("--retries", type=int, default=1, help="Retries per failed cell")
    sp_feed.add_argument("-n", "--repeats", type=int, help="Calls per cell (overrides the study's `repeats`)")
    sp_feed.add_argument("--timeout", type=int, default=120, help="Per-call timeout in seconds")
    sp_feed.add_argument("--allow-web", action="store_true", help="Allow web search in CLIs (default: strict closed-book)")
    sp_feed.add_argument("--runs-dir", help="Custom runs output directory (default: runs/feed)")
    sp_feed.add_argument("--json", action="store_true", help="Print only the analysis JSON on stdout (progress stays on stderr)")
    sp_feed.add_argument("--open", action="store_true", help="Open report.html in default macOS browser after run")
    sp_feed.add_argument("--cmux", action="store_true", help="Open report.html in cmux browser split after run")
    sp_feed.add_argument("--quiet", action="store_true", help="Suppress progress output on stderr")
    sp_feed.set_defaults(func=cmd_feed)

    sp_view = sub.add_parser("view", help="View summary & HTML report for a run")
    sp_view.add_argument("run", nargs="?", help="Run directory (defaults to latest)")
    sp_view.add_argument("--runs-dir", help="Custom runs directory")
    sp_view.add_argument("--rebuild", action="store_true", help="Regenerate report.html from analysis.json")
    sp_view.add_argument("--open", action="store_true", help="Open report.html in default macOS browser")
    sp_view.add_argument("--cmux", action="store_true", help="Open report.html in cmux browser split")
    sp_view.set_defaults(func=cmd_view)

    sp_cal = sub.add_parser("calibrate", help="Attach/evaluate real-world actuals against a run")
    sp_cal.add_argument("run", nargs="?", help="Run directory (defaults to latest in runs/; pass feed runs from runs/feed/)")
    sp_cal.add_argument(
        "--actuals",
        required=True,
        help="TOML/JSON with survey actuals, or for a feed run: variant id -> views/likes/saves/replies/clicks",
    )
    sp_cal.add_argument("--framing", help="Framing ID to evaluate (defaults to first)")
    sp_cal.add_argument("--runs-dir", help="Custom runs directory")
    sp_cal.set_defaults(func=cmd_calibrate)

    sp_exp = sub.add_parser(
        "export-dataset",
        help="Export all calibrated runs into a supervised JSONL dataset for calibration modeling",
    )
    sp_exp.add_argument("-o", "--output", default="calibration_dataset.jsonl", help="Output JSONL path")
    sp_exp.add_argument("--runs-dir", help="Custom runs directory")
    sp_exp.set_defaults(func=cmd_export_dataset)

    sp_port = sub.add_parser(
        "portfolio",
        help="Build a linked shareable HTML portfolio hub across runs",
    )
    sp_port.add_argument("-p", "--population", help="Filter to a single population ID (e.g. amsterdam_stadsdelen_8)")
    sp_port.add_argument("-t", "--title", default="Vox Silici — Study Portfolio", help="Portfolio title")
    sp_port.add_argument(
        "--subtitle",
        default="Multi-model closed-book population opinion simulations, convergence diagnostics, and real-world survey calibration.",
        help="Portfolio subtitle",
    )
    sp_port.add_argument("-o", "--output", help="Output HTML path (defaults to runs/index.html)")
    sp_port.add_argument(
        "--findings",
        help="JSON/TOML with hand-written key findings to show on the hub: {en: {title, hint, next_step_html, items: [{kicker, title, body, studyId, cta}]}, nl: {...}}",
    )
    sp_port.add_argument("--all-runs", action="store_true", help="Include superseded earlier runs of the same study")
    sp_port.add_argument("--live-only", action="store_true", help="Exclude mock:* fixture runs")
    sp_port.add_argument("--runs-dir", help="Custom runs directory")
    sp_port.add_argument("--open", action="store_true", help="Open portfolio in default macOS browser")
    sp_port.add_argument("--cmux", action="store_true", help="Open portfolio in cmux browser")
    sp_port.set_defaults(func=cmd_portfolio)

    sp_mcp = sub.add_parser("mcp", help="Serve Vox Silici as an MCP server on stdio (for Claude Code, Codex, other agents)")
    sp_mcp.set_defaults(func=cmd_mcp)

    return p


def cmd_mcp(_: argparse.Namespace) -> int:
    from voxsilici.mcp import serve

    return serve()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.home:
        os.environ["VOX_HOME"] = str(Path(args.home).expanduser().resolve())
    return args.func(args)
