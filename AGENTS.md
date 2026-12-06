# Vox Silici: notes for agents

Public repository (MIT). It holds logic and example inputs only.

## Factory

This repo is an issue repo of the `envisioning` factory target: read the factory standard (`michellzappa/factory`, `standards/factory.md`) and the playbook `targets/envisioning.md` there before a factory run. Lane: mz. Gate: CI (`.github/workflows/test.yml`, Python 3.11 and 3.13); the mini has no Python 3.11, so there is no local gate. Milestones rank in `docs/MILESTONES.md` of `envisioning/envisioning.com`. Labels follow the factory standard §3.

## Invariants

- **No results in this repo.** Runs, reports, hand-written findings, client logos and private studies live in a workspace folder (`$VOX_HOME`, `--home`, or the current directory). `runs/` is gitignored. Never commit a run, a report or numbers from a run, also not in docs or code strings.
- **Zero dependencies.** Standard library only, Python 3.11+. The MCP server is hand-written JSON-RPC over stdio for this reason.
- **Closed-book by default.** Every adapter turns web access off unless `--allow-web`. A new adapter must do the same and record what it resolved (`resolved_model`).
- **Secrets.** HTTP providers read keys from an env var or the macOS Keychain (`HTTP_PROVIDERS` in `voxsilici/adapters.py`). Never write a key to `raw/`, `results.jsonl`, logs or errors.
- **Stable schema names.** `results.jsonl` records keep `voxpopuli.result.v1`, `voxpopuli.feed_result.v1`, `voxpopuli.rate_result.v1` (the project's first name). Old runs must stay readable; change a schema only with a new version string.
- **One registry per concept.** Model providers: `adapters.py` (`HTTP_PROVIDERS` for API providers). Workspace and example lookup: `paths.py`. MCP tools: the `TOOLS` table in `mcp.py`.

## Layout

- `voxsilici/`: engine (`adapters`, `runner`, `analysis`, `rate`, `calibration`, `report`, `portfolio`, `cli`, `mcp`, `paths`)
- `voxsilici/examples/`: bundled studies and populations (inputs only)
- `voxsilici/assets/`: bundled report assets; `<workspace>/assets/` overrides them
- `tests/`: unittest suite, mock models only
- `docs/ARCHITECTURE.md`: the direction (operations registry, formats, providers, workflows, exporters, ledger). Read it before adding a surface or a format.

## Commands

- Tests: `python3 -m unittest discover -s tests -v`
- Dry run: `./vox --home /tmp/vox run ai_job_levy -m mock:gemini,mock:claude`
- MCP smoke test: pipe an `initialize` and a `tools/list` JSON line into `./vox mcp`
