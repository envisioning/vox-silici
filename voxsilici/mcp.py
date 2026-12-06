"""Vox Silici as an MCP server (stdio, JSON-RPC 2.0, standard library only).

Start it with `vox mcp` (or `python -m voxsilici mcp`). Every tool works on the
workspace (`$VOX_HOME`, else the directory the server starts in). A study run can
take minutes, so `run_study` starts a background job and returns at once; poll
`run_status` until the job is done, then read the result with `get_run`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from voxsilici import __version__, paths
from voxsilici.adapters import doctor_report

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
RUN_KINDS = {"opinion": "", "feed": "feed", "rate": "rate"}
MAX_TEXT = 400_000
# Children started by this server process, so run_status can reap them (no zombies).
_PROCS: dict[str, subprocess.Popen] = {}


def _jobs_dir() -> Path:
    d = paths.runs_root() / ".jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _vox_cmd(*args: str) -> list[str]:
    return [sys.executable, "-m", "voxsilici", "--home", str(paths.workspace()), *args]


def _child_env() -> dict[str, str]:
    """Let the child import voxsilici from a source checkout as well as from an install."""
    env = dict(os.environ)
    src = str(paths.PACKAGE_DIR.parent)
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _find_run_dir(ref: str) -> Path:
    direct = Path(ref).expanduser()
    if (direct / "analysis.json").is_file():
        return direct
    for sub in RUN_KINDS.values():
        cand = paths.runs_root() / sub / ref
        if (cand / "analysis.json").is_file():
            return cand
    raise FileNotFoundError(f"Run '{ref}' not found under {paths.runs_root()}")


# ---- tools -----------------------------------------------------------------


def tool_doctor(_: dict[str, Any]) -> Any:
    return {"workspace": str(paths.workspace()), "providers": doctor_report()}


def tool_list_inputs(_: dict[str, Any]) -> Any:
    return {
        "workspace": str(paths.workspace()),
        "studies": paths.list_named("studies"),
        "populations": paths.list_named("populations"),
    }


def tool_read_input(args: dict[str, Any]) -> Any:
    kind = args.get("kind", "study")
    name = str(args["name"])
    path = paths.resolve_population(name) if kind == "population" else paths.resolve_study(name)
    return {"path": str(path), "text": path.read_text(encoding="utf-8")}


def tool_run_study(args: dict[str, Any]) -> Any:
    job_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:6]
    jobs = _jobs_dir()
    study = args.get("study")
    if isinstance(study, dict):
        study_path = jobs / f"{job_id}.study.json"
        study_path.write_text(json.dumps(study, indent=2), encoding="utf-8")
        study_ref = str(study_path)
    elif isinstance(study, str) and study:
        study_ref = str(paths.resolve_study(study))
    else:
        raise ValueError("`study` must be a study name, a path, or an inline study object")

    cmd = _vox_cmd("run", study_ref, "--json", "-w", str(int(args.get("workers", 4))))
    cmd += ["--timeout", str(int(args.get("timeout", 180))), "--retries", str(int(args.get("retries", 1)))]
    models = args.get("models")
    if models:
        cmd += ["-m", ",".join(models) if isinstance(models, list) else str(models)]
    if args.get("population"):
        cmd += ["-p", str(args["population"])]
    if args.get("allow_web"):
        cmd.append("--allow-web")
    if args.get("repeats"):
        cmd += ["--repeats", str(int(args["repeats"]))]

    out = open(jobs / f"{job_id}.out.json", "w", encoding="utf-8")
    log = open(jobs / f"{job_id}.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=out, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True, env=_child_env())
    out.close()
    log.close()
    _PROCS[job_id] = proc
    (jobs / f"{job_id}.job.json").write_text(
        json.dumps({"job_id": job_id, "pid": proc.pid, "study": study_ref, "cmd": cmd[3:]}, indent=2),
        encoding="utf-8",
    )
    return {"job_id": job_id, "state": "running", "next": "call run_status with this job_id until state is done"}


def tool_run_status(args: dict[str, Any]) -> Any:
    jobs = _jobs_dir()
    job_id = str(args["job_id"])
    meta_path = jobs / f"{job_id}.job.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"No job '{job_id}'")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    log_lines = (jobs / f"{job_id}.log").read_text(encoding="utf-8", errors="replace").splitlines()
    out_text = (jobs / f"{job_id}.out.json").read_text(encoding="utf-8").strip()
    if out_text:
        analysis = json.loads(out_text)
        ex = analysis.get("execution", {})
        return {
            "job_id": job_id,
            "state": "done",
            "run_id": analysis.get("run_id"),
            "run_dir": analysis.get("run_dir"),
            "kind": analysis.get("kind", "opinion"),
            "calls": f"{ex.get('succeeded')}/{ex.get('total_calls')} ok",
            "report": str(Path(analysis.get("run_dir", "")) / "report.html"),
            "next": "call get_run with run_id for the full analysis",
        }
    proc = _PROCS.get(job_id)
    alive = proc.poll() is None if proc is not None else _pid_alive(int(meta["pid"]))
    if alive:
        return {"job_id": job_id, "state": "running", "progress": log_lines[-5:]}
    return {"job_id": job_id, "state": "failed", "log_tail": log_lines[-20:]}


def tool_list_runs(args: dict[str, Any]) -> Any:
    kinds = [args["kind"]] if args.get("kind") else list(RUN_KINDS)
    rows = []
    for kind in kinds:
        base = paths.runs_root() / RUN_KINDS[kind]
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir(), reverse=True):
            mf = d / "manifest.json"
            if not mf.is_file():
                continue
            m = json.loads(mf.read_text(encoding="utf-8"))
            rows.append(
                {
                    "run_id": d.name,
                    "kind": kind,
                    "created_utc": m.get("created_utc"),
                    "study": (m.get("study") or {}).get("title") or (m.get("study") or {}).get("id"),
                    "models": [x.get("label", x) if isinstance(x, dict) else x for x in m.get("models", [])],
                    "complete": (d / "analysis.json").is_file(),
                }
            )
    limit = int(args.get("limit", 50))
    return {"runs_root": str(paths.runs_root()), "runs": rows[:limit]}


def tool_get_run(args: dict[str, Any]) -> Any:
    run_dir = _find_run_dir(str(args["run"]))
    text = (run_dir / "analysis.json").read_text(encoding="utf-8")
    result: dict[str, Any] = {"run_dir": str(run_dir), "report": str(run_dir / "report.html")}
    if len(text) > MAX_TEXT:
        result["truncated"] = True
        result["analysis_path"] = str(run_dir / "analysis.json")
        text = text[:MAX_TEXT]
    result["analysis"] = text
    return result


def tool_calibrate(args: dict[str, Any]) -> Any:
    run_dir = _find_run_dir(str(args["run"]))
    actuals = args["actuals"]
    if isinstance(actuals, dict):
        fd, tmp = tempfile.mkstemp(suffix=".json", dir=_jobs_dir())
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(actuals, fh)
        actuals_path = tmp
    else:
        actuals_path = str(Path(str(actuals)).expanduser())
    cmd = _vox_cmd("calibrate", str(run_dir), "--actuals", actuals_path)
    if args.get("framing"):
        cmd += ["--framing", str(args["framing"])]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=_child_env())
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout).strip()[-2000:])
    analysis = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
    return {"run_dir": str(run_dir), "calibration": analysis.get("calibration"), "summary": proc.stdout[-4000:]}


_STR = {"type": "string"}
TOOLS: dict[str, tuple[Callable[[dict[str, Any]], Any], str, dict[str, Any]]] = {
    "doctor": (tool_doctor, "List the model providers (subscription CLIs, API providers, mock) and which are ready on this machine.", {}),
    "list_inputs": (tool_list_inputs, "List the studies and populations in the workspace and the bundled examples.", {}),
    "read_input": (
        tool_read_input,
        "Read a study or population file (TOML/JSON) by name, to copy or adapt it.",
        {"kind": {"type": "string", "enum": ["study", "population"]}, "name": _STR},
    ),
    "run_study": (
        tool_run_study,
        "Start a study run in the background and return a job_id. `study` is a study name, a file path, or an inline "
        "study object (same fields as the TOML). `models` overrides the study's panel, e.g. "
        "[\"claude\", \"codex\", \"agy:gemini-4-neon-medium\", \"minimax\"]; use mock:<name> for a zero-cost dry run.",
        {
            "study": {"anyOf": [_STR, {"type": "object"}]},
            "models": {"type": "array", "items": _STR},
            "population": _STR,
            "workers": {"type": "integer", "minimum": 1, "maximum": 32},
            "timeout": {"type": "integer", "description": "Per-call timeout in seconds (default 180)"},
            "retries": {"type": "integer", "minimum": 0, "maximum": 5},
            "allow_web": {"type": "boolean", "description": "Let CLIs search the web (default false: closed-book)"},
            "repeats": {"type": "integer", "minimum": 1, "maximum": 10, "description": "Calls per cell (default: the study's, usually 1). 3 or more measures each model's noise floor; cost grows with it."},
        },
    ),
    "run_status": (tool_run_status, "Check a run_study job: running (with progress), done (with run_id) or failed (with log).", {"job_id": _STR}),
    "list_runs": (
        tool_list_runs,
        "List runs in the workspace, newest first.",
        {"kind": {"type": "string", "enum": list(RUN_KINDS)}, "limit": {"type": "integer"}},
    ),
    "get_run": (tool_get_run, "Read a run's analysis.json by run_id or run directory.", {"run": _STR}),
    "calibrate": (
        tool_calibrate,
        "Score a run against real-world actuals (survey results, or post metrics for a feed run). `actuals` is a file path or an object.",
        {"run": _STR, "actuals": {"anyOf": [_STR, {"type": "object"}]}, "framing": _STR},
    ),
}
_REQUIRED = {"read_input": ["name"], "run_study": ["study"], "run_status": ["job_id"], "get_run": ["run"], "calibrate": ["run", "actuals"]}


def _tool_list() -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "description": desc,
            "inputSchema": {"type": "object", "properties": props, "required": _REQUIRED.get(name, [])},
        }
        for name, (_, desc, props) in TOOLS.items()
    ]


def handle(msg: dict[str, Any]) -> dict[str, Any] | None:
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}
    if msg_id is None:
        return None  # notification
    if method == "initialize":
        asked = params.get("protocolVersion")
        result: Any = {
            "protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "vox-silici", "version": __version__},
            "instructions": (
                "Vox Silici runs multi-model opinion, feed and rate studies on the user's own model subscriptions. "
                "Results stay in the local workspace. run_study is asynchronous: poll run_status, then get_run."
            ),
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": _tool_list()}
    elif method == "tools/call":
        name = params.get("name")
        if name not in TOOLS:
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32602, "message": f"Unknown tool: {name}"}}
        try:
            out = TOOLS[name][0](params.get("arguments") or {})
            result = {"content": [{"type": "text", "text": json.dumps(out, indent=2, default=str)}], "isError": False}
        except Exception as exc:
            result = {"content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}], "isError": True}
    else:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def serve() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply: dict[str, Any] | None = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        else:
            reply = handle(msg) if isinstance(msg, dict) else None
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()
    return 0
