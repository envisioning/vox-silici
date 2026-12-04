"""Where studies, populations and runs live.

The code ships logic and example inputs only. Your own studies, populations and
every run (results) live in a workspace folder: `$VOX_HOME`, or the current
directory when `VOX_HOME` is not set. Layout:

    <workspace>/studies/*.toml|json
    <workspace>/populations/*.toml|json
    <workspace>/runs/            (opinion runs; runs/feed and runs/rate for the other kinds)

A name resolves in the workspace first, then in the bundled examples.
"""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = PACKAGE_DIR / "examples"
_EXTS = (".toml", ".json", "")


def workspace() -> Path:
    return Path(os.environ.get("VOX_HOME") or os.getcwd()).expanduser().resolve()


def runs_root() -> Path:
    return workspace() / "runs"


def _resolve(ref: str, folder: str, what: str) -> Path:
    direct = Path(ref).expanduser()
    if direct.is_file():
        return direct
    for base in (workspace() / folder, EXAMPLES_DIR / folder):
        for ext in _EXTS:
            cand = base / f"{ref}{ext}"
            if cand.is_file():
                return cand
    raise FileNotFoundError(
        f"{what} '{ref}' not found in {workspace() / folder} or the bundled examples ({EXAMPLES_DIR / folder})"
    )


def resolve_study(ref: str) -> Path:
    return _resolve(ref, "studies", "Study")


def resolve_population(ref: str) -> Path:
    return _resolve(ref, "populations", "Population")


def list_named(folder: str) -> list[dict[str, str]]:
    """List study or population files: workspace entries shadow examples of the same name."""
    seen: dict[str, dict[str, str]] = {}
    for source, base in (("examples", EXAMPLES_DIR / folder), ("workspace", workspace() / folder)):
        if not base.is_dir():
            continue
        for p in sorted(base.iterdir()):
            if p.suffix in (".toml", ".json") and p.is_file():
                seen[p.stem] = {"name": p.stem, "source": source, "path": str(p)}
    return sorted(seen.values(), key=lambda r: r["name"])
