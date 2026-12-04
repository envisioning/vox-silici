# Vox Silici architecture

Status: accepted direction, 2026-12-04. Work is tracked in the milestones `v0.3 Replication` and `v0.4 Platform`.

Vox Silici gives one question to several language models, measures where they disagree, and checks the answers against real outcomes. Its first uses are opinion (how each group in a population would react), feed and rate studies. This document says how the engine is built so that other people can run it, call it from other software and build on it.

## Principles

1. **Logic is open, results are not.** The repository holds code, formats, workflows and example inputs. Runs live in a workspace that the user controls.
2. **One list of operations.** Every operation (run a study, read a run, calibrate, replay, diff, export) is defined once. The command line, the MCP server and the HTTP API are generated views of that list, so they cannot drift.
3. **Plain files at every boundary.** Studies, populations, workflows, runs and ledger entries are JSON or TOML with a published JSON Schema and a version string. Any language can read and write them.
4. **Bring your own models.** Subscription CLIs, Anthropic-compatible APIs, OpenAI-compatible APIs (OpenRouter, Ollama, vLLM) and local open-weight models are adapters behind one interface.
5. **Every result says how far to trust it.** Cross-model convergence, the within-model noise floor and, when actuals exist, calibration scores travel with every number.
6. **Standard library only.** No runtime dependencies, so the engine installs anywhere Python 3.11 runs.

## Layers

```
            CLI (vox)      MCP (vox mcp)      HTTP (vox serve, OpenAPI)
                 \              |              /
                  operations registry (voxsilici/ops.py)
                               |
     workflows ──> study kinds: opinion · feed · rate ──> analysis ──> exporters
                               |                                    (report, JSON, CSV,
                         runner + cache                              Envisioning app manifest)
                               |
                 providers: subscription CLIs · Anthropic-compatible
                            · OpenAI-compatible · mock
                               |
                 workspace: studies/ populations/ runs/ ledger/ assets/
```

### Operations registry

One module lists every operation with its name, description, input schema, output schema and handler. Today `voxsilici/mcp.py` has its own `TOOLS` table and `cli.py` its own parser. Both move onto the registry, and `vox serve` adds an HTTP API with an OpenAPI document generated from the same list. Long operations (runs) are jobs on every surface: start, poll status, read result.

### Formats

Each format gets a JSON Schema under `schemas/` and a version string inside the file:

| Format | Version | What it holds |
|---|---|---|
| Study | `vox.study.v1` | kind, question or variants or items, framings, models, population reference |
| Population | `vox.population.v1` | segments with weights, tags and profiles |
| Run manifest | `vox.manifest.v1` | the frozen study and population, panel with resolved models, prompt version, environment |
| Result record | `voxpopuli.result.v1` (and feed, rate) | one normalized model answer with provenance (kept name, so old runs stay readable) |
| Analysis | `vox.analysis.v1` | per kind: weighted distributions, convergence, fault lines, calibration |
| Workflow | `vox.workflow.v1` | named steps, inputs and outputs, the calibration hook |
| Ledger entry | `vox.ledger.v1` | a dated prediction, later the outcome and its grade |

### Providers

An adapter turns a prompt plus a JSON Schema into one validated answer and records what it resolved (model, version, web access). Families:

- **Subscription CLIs:** `claude`, `codex`, `agy`, `gemini`, `llm`. Closed-book flags per CLI.
- **Anthropic-compatible HTTP:** `minimax`, `anthropic`. The schema rides on a forced tool call.
- **OpenAI-compatible HTTP:** one adapter with presets (OpenRouter, Ollama, vLLM, any base URL). The schema rides on structured output.
- **mock:** deterministic, for tests and dry runs.

### Workflows

A workflow is a file that chains study steps. A step's output feeds the next step's input. Every workflow ends with a calibration hook: the prediction goes to the ledger, and real outcomes can be attached later.

Reference workflows that ship with the engine:

- **policy-wind-tunnel:** question, framings, segments, run, find the segments where models split, recommend where to survey.
- **signal-reaction:** a list of signals or items, a stakeholder reaction per item, an export as a radar layer.
- **message-pretest:** post variants, audience, ranking, later real post metrics.
- **panel-scoring:** items on axes by a model panel.

Anyone can publish a workflow file in their own repository and run it with `vox workflow run <path-or-url>`.

### Exporters

The analysis is the source. Exporters render it:

- **report:** the self-contained HTML report (today).
- **json / csv:** flat tables for any tool.
- **envisioning-app:** a manifest and data payload for `@envisioning/app` (`configFromManifest`): entity = the thing people react to, cluster = theme, tags = fault-line type and domain, metrics = net support, convergence, salience, polarization, with segments as a filter. This renders results in the same system as Envisioning radars.

Every exporter labels the numbers as simulated and carries convergence next to each value.

### Ledger

Each run that makes a prediction writes ledger entries: what was predicted, when, with which panel. When an outcome arrives (a survey, a vote, post metrics), `vox calibrate` grades the entry. The ledger follows the rules of Envisioning's Hindsight: dated, sourced, graded with evidence, no single total score.

### Workspace

`$VOX_HOME`, `--home` or the current directory. Studies and populations resolve in the workspace first, then in the bundled examples. `assets/` overrides bundled report assets. Nothing in the workspace is ever written to the repository.

## Compatibility

- Old runs stay readable. A format changes only with a new version string and a reader for the old one.
- The command line keeps its current commands and flags. New operations are additions.
