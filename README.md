# Vox Silici

Put one question to several AI models and see where they disagree. Then check how often they were right.

Vox Silici gives the same question to a panel of language models from different labs. Each model answers on its own, with web search off. The tool reports the ensemble answer next to the spread between the models, so you can tell an answer they agree on from one that splits them. When a real outcome arrives, such as a survey result or post metrics, Vox Silici scores each model and the ensemble against it. Over time this builds a record of when the method can be trusted and when it cannot.

It runs on your own machine and on the model subscriptions you already pay for. Each model runs through its own command-line tool (Claude Code, Codex, Antigravity, Gemini CLI, `llm`) or through an Anthropic-compatible API (MiniMax M4, Anthropic). It needs no cloud service, no database and no Python packages.

What you can ask it today:

- **Opinion** (default): how would each segment of a population answer a survey question? A question x population segments x framings x models. The output is a weighted support distribution per segment, cross-model convergence, fault lines and frame overlap.
- **Feed**: which version of a social post will people understand and stop for? Post variants x audience segments x models. A filter for hooks that nobody understands, not a virality forecast.
- **Rate**: where does each item sit on a set of axes? Items x axes x models. Each model scores each item 0 to 10 with a reason.

Read [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for how the engine is built and where it is going, and [`METHODOLOGY.md`](METHODOLOGY.md) for the statistical design, the closed-book rules, the convergence math and the calibration roadmap.

> **This repository holds the logic, not results.** It ships the code and example inputs (studies and populations). Your studies, populations and every run stay in your own workspace folder, outside the repository. Simulated opinion is not survey data: use it to test wording and to find where to survey, never as a replacement for a survey.

## Install

Python 3.11 or later. No other packages.

```bash
pipx install git+https://github.com/envisioning/vox-silici
vox doctor
```

Or run from a checkout: `git clone https://github.com/envisioning/vox-silici && cd vox-silici && ./vox doctor`.

## Workspace

Vox Silici reads and writes one workspace folder: `$VOX_HOME`, or the current directory when `VOX_HOME` is not set (`--home <dir>` overrides both).

```
<workspace>/studies/       your studies (TOML or JSON)
<workspace>/populations/   your populations
<workspace>/runs/          every run: opinion runs, runs/feed/, runs/rate/
```

A study or population name resolves in the workspace first, then in the bundled examples. Keep the workspace in its own (private) folder or repository.

## Quickstart

```bash
mkdir -p ~/vox-research && cd ~/vox-research

vox run ai_job_levy -m mock:gemini,mock:claude,mock:gpt       # zero-cost dry run on a bundled example
vox run social_media_under_16_ban -m claude,codex,agy,minimax -w 6
vox view --open                                                # terminal summary and HTML report
vox portfolio --open                                           # one linked hub across runs

vox ask congestion_pricing -q "Should major cities charge peak-hour tolls to fund public transit?" -p us_broad_6
vox run congestion_pricing

vox run remote_work_benchmark                                  # a study with real survey actuals
vox run congestion_pricing -m claude,codex,agy -n 3           # each model answers 3 times: averages plus a noise floor
vox calibrate --actuals remote_work_benchmark.toml             # score each model and the ensemble
vox export-dataset -o calibration_dataset.jsonl                # supervised rows for a calibration model
```

## Models (`-m`)

Several subscriptions in one panel is the point: every model family has its own priors, and the spread between them is a measurement.

| Spec | Runs through | Closed-book enforcement (default) |
| :--- | :--- | :--- |
| `claude` / `claude:<model>` | Claude Code CLI (`claude -p`), your Claude plan | `--tools "" --strict-mcp-config --no-session-persistence --json-schema` |
| `codex` / `codex:<model>` | Codex CLI (`codex exec`), your ChatGPT plan | `-c web_search="disabled"`, `--output-schema`, read-only ephemeral run |
| `agy` / `agy:<model>` | Antigravity CLI (`agy --print`) | `--json-schema` and closed-book prompt (e.g. `agy:gemini-4-neon-medium`) |
| `gemini` / `gemini:<model>` | Gemini CLI (`gemini -p`) | Closed-book prompt and JSON extraction |
| `llm` / `llm:<model>` | Simon Willison's `llm` CLI | Any API or local open-weight model through its plugins |
| `minimax` / `minimax:<model>` | MiniMax Anthropic-compatible API (default `MiniMax-M4`) | No tools besides a forced `respond` call that carries the JSON schema |
| `anthropic` / `anthropic:<model>` | Anthropic API, pay per token | Same as `minimax` |
| [Chat Completions](#chat-completions-panels) | Local or hosted HTTP | No tools, schema or prompt JSON |
| `mock:<name>` | Built-in deterministic simulator | Offline tests, zero tokens |

API keys for the HTTP providers come from an environment variable, or on macOS from a login Keychain item. Vox Silici never writes the key to a run.

| Provider | Environment variable | Keychain item | Base URL override |
| :--- | :--- | :--- | :--- |
| `minimax` | `MINIMAX_API_KEY` | `minimax-api-key` | `MINIMAX_BASE_URL` |
| `anthropic` | `ANTHROPIC_API_KEY` | `anthropic-api-key` | `ANTHROPIC_BASE_URL` |

```bash
security add-generic-password -s minimax-api-key -a "$USER" -w
```

Add another Anthropic-compatible provider with one entry in `HTTP_PROVIDERS` in `voxsilici/adapters.py`.

Pass `--allow-web` on `vox run` only when you want web-grounded forecasting. The mode is logged in `manifest.json` and shown in the report. With it, `claude` gets only `WebSearch` and `WebFetch` (pre-approved, no other tools, no MCP servers), `codex` runs with `-c web_search="live"`, and `agy` and `gemini` use their built-in search.

### Chat Completions panels

Use `-m` with a comma-separated panel, for example
`-m ollama:your-installed-model,vllm:your-served-model`. Replace both model
names with the IDs served on your machine. Local presets send no credentials.
For a protected vLLM server use the custom row below.

| Spec | Chat API base | Key variable |
| --- | --- | --- |
| `ollama:<model>` | `http://127.0.0.1:11434/v1` | none |
| `vllm:<model>` | `http://127.0.0.1:8000/v1` | none |
| `openrouter:<author/model>` | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` |
| `deftrouter:gpt-6.3-astra` | `https://api.deftrouter.com/v1` | `DEFTROUTER_API_KEY` |
| `openai-compat:<model>` | `VOX_OPENAI_BASE_URL` including the version prefix | `VOX_OPENAI_API_KEY` |

`vox doctor` checks configuration without sending a study or verifying model access.
Base URLs are recorded for reproducibility. Keep secrets out of them.
Only choose a trusted service. Hosted calls transmit the study prompt and may cost money.
The adapter sends no tools. Disable server-side retrieval separately if necessary.

`VOX_CHAT_FORMAT=auto` starts with JSON Schema. An explicit unsupported
`response_format` error permits one switch to prompt-based JSON extraction.
Choose `prompt` for servers known to lack schema support or `json_schema` to
disable that switch. The raw envelope records the selected format and the
model returned by the server. The same validator checks both paths.

## MCP server

`vox mcp` serves the same engine over the Model Context Protocol (stdio), so an agent can design a study, run it on your subscriptions and read the results.

```bash
claude mcp add vox-silici --env VOX_HOME="$HOME/vox-research" -- vox mcp
codex mcp add vox-silici --env VOX_HOME="$HOME/vox-research" -- vox mcp
```

Tools: `doctor`, `list_inputs`, `read_input`, `run_study`, `run_status`, `list_runs`, `get_run`, `calibrate`. A run takes minutes, so `run_study` starts a background job and returns a `job_id`. Poll `run_status`, then read the result with `get_run`. `run_study` accepts a study name, a path, or an inline study object with the same fields as the TOML.

---

## Rate studies (`kind = "rate"`)

Score items on axes with a panel of models: items x axes x models, each a 0-10 score with a one-line reason and the model's familiarity with the item. The report shows the ensemble mean per axis, the range across models, and where the models split (spread over 3 points). A model that says it does not know an item (`familiarity = none`) is left out of that item's mean. Runs land in `runs/rate/`.

```bash
vox run rate_example -w 6 --timeout 240      # rate_example (bundled)
vox run rate_example -m mock:gemini,mock:claude   # zero-token dry run
```

## Feed tests (`kind = "feed"`)

Pre-test social posts before they go out: post variants x audience segments x models. The output is a filter (catch hooks nobody understands, rank variants weakly), not a virality forecast. Every prediction is logged so it can be calibrated against real post metrics later. See METHODOLOGY.md section 7.

```bash
# Run the example (3 variants of one X post, audience bundled population x_ai_builders)
vox feed feed_example -m claude,codex,agy -w 4
vox run feed_example            # same thing through `run`

# Machine-readable: stdout is only the analysis JSON (progress goes to stderr; add --quiet to silence it)
vox feed feed_example -m mock:gemini,mock:claude --json
cat study.json | vox feed --json        # JSON study on stdin ('-' also reads stdin)

# After posting: attach real metrics and score rank agreement
vox calibrate <run_id> --actuals actuals.toml
vox export-dataset -o runs/calibration_dataset.jsonl   # includes runs/feed/*
```

Feed runs are written to `runs/feed/` (own `index.html`), so they never rebuild the opinion portfolio in `runs/`.

**Study shape** (TOML or JSON; `kind` defaults to `"opinion"`, and `vox feed` assumes `"feed"`):

```toml
kind = "feed"
id = "feed_example"
title = "..."
network = "x"                    # x | tiktok | instagram | threads | linkedin | reddit | bluesky
format = "x-text-plus-screenshot" # free string, e.g. tiktok-slide-3-cta
population = "x_ai_builders" # preset name, path, or (JSON) an inline population object
models = ["claude", "codex", "agy"]
context = "Background the viewer does NOT see (optional)"

[[variants]]
id = "disagree"
label = "Where the models disagree"
text = "Post text. For slideshows: slide texts joined with ' / ', or use slides = [...]"
media = "one-line description of the visual (optional)"
```

**`vox feed --json` output** (values illustrative): the run's `analysis.json` plus `run_dir` (absolute path). Key parts:

```json
{
  "kind": "feed", "run_id": "20261202T120000Z_feed_example", "prompt_version": "feed-v1",
  "run_dir": "/abs/path/runs/feed/20261202T120000Z_feed_example",
  "execution": {"total_calls": 45, "succeeded": 45, "failed": 0, "errors": []},
  "feed": {
    "network": "x", "format": "x-text-plus-screenshot",
    "composite_formula": "composite = stop_rate * (comprehension / 100) * (1 - perceived_as_ad / 200) + 0.5 * (save_rate + reply_rate)",
    "comprehension_flag_threshold": 50.0,
    "ranking": [{"rank": 1, "variant_id": "disagree", "label": "Where the models disagree", "composite": 6.1,
                 "stop_rate": 9.0, "comprehension": 62.0, "save_rate": 1.5, "reply_rate": 0.8,
                 "perceived_as_ad": 18.0, "agreement_tier": "moderate", "nobody_gets_it": false}],
    "by_model_ranking": {"claude": ["disagree", "review_list", "plain_pitch"]},
    "model_rank_agreement": {"pairwise_spearman": {"claude|codex": 0.5}, "mean_spearman": 0.5},
    "variants": [{"variant": {}, "ensemble": {}, "by_model": {}, "convergence": {}, "nobody_gets_it": false,
                  "low_comprehension_subgroups": [], "confusions": [], "takeaways": [], "subgroups": []}]
  },
  "calibration": null
}
```

Exit code 2 and a message on stderr when the study is invalid.

**Actuals for `vox calibrate`** (TOML or JSON; a flat `variant id -> metrics` mapping also works):

```toml
source = "X analytics, 7 days after posting"
[variants.disagree]
views = 12000
likes = 140
saves = 35
replies = 18
clicks = 60
installs = 4   # optional
```

---

---

## Run artifacts (`runs/<timestamp>_<study>/`)

- `manifest.json`: the frozen study, population, model specs, `prompt_version` and `allow_web` mode
- `raw/`: the exact raw output of each cell (framing or variant or item, segment, model)
- `results.jsonl`: normalized records with provenance (`voxpopuli.result.v1`, `voxpopuli.feed_result.v1`, `voxpopuli.rate_result.v1`; the schema names keep the project's first name so old runs stay readable)
- `analysis.json`: the analysis for the study kind (weighted poll, convergence, fault lines, frame overlap, calibration; or the feed ranking; or the rate table)
- `report.html`: a self-contained offline report (EN / NL)

A run records the prompt version, the prompt hash, the CLI version and the model each provider resolved, so another researcher can repeat it with the same inputs.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The tests use the mock models only and need no network.

## License

MIT. See [`LICENSE`](LICENSE).
