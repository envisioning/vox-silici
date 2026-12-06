# Vox Silici — Methodology, Convergence Math & Calibration Roadmap

This document specifies how **Vox Silici** simulates population perceptions across multiple frontier LLMs, measures cross-model convergence vs. real polarization, enforces closed-book discipline, tests bilingual (EN/NL) prompt drift, and prepares a supervised data pipeline for calibration and future model training.

---

## 1. Core Simulation Design: Why Third-Person Distributional Estimation

Most synthetic-opinion prototypes fail because they ask an LLM to roleplay a stereotype (*"Act as a 55-year-old rural voter and answer this poll"*). That approach suffers from three well-documented failure modes:

1. **Caricature & variance collapse:** Roleplay exaggerates partisan/cultural tropes and compresses within-group disagreement.
2. **RLHF politeness / consensus bias:** Post-trained models skew polite, WEIRD (Western, Educated, Industrialized, Rich, Democratic), and overly moderate.
3. **Single-model priors:** Each frontier family (OpenAI, Anthropic, Google, open-weight) has distinct pretraining corpora, alignment objectives, and framing sensitivities.

Vox Silici addresses these via three design choices (`PROMPT_VERSION = "distributional-v2"`):

- **Third-person pollster framing:** Models estimate the *full 5-bucket probability distribution* (`strongly_oppose`, `oppose`, `neutral`, `support`, `strongly_support`, summing to `100%`) for a defined demographic/socioeconomic segment, explicitly preserving internal disagreement and undecided share.
- **Anti-flattening guidance:** Prompts explicitly instruct models to reason from the subgroup's material incentives, daily friction, institutional trust, and media diet rather than regressing every segment toward a generic national average. We track `headline.subgroup_range.by_model` to detect when a specific model over-flattens subgroups.
- **Canonical frame taxonomy (20 controlled frames):** Models tag `primary_frames` from a controlled 20-tag vocabulary (`child_safety`, `privacy_civil_liberties`, `parental_authority`, `government_overreach`, `economic_security`, `cost_of_living`, `regulatory_burden`, etc.), making cross-model **frame convergence** cleanly comparable without synonym drift (`privacy` vs. `personal_privacy`).

---

## 2. Closed-Book vs. Web-Grounded Regimes

During initial live testing, agentic CLIs (like `codex exec`) silently invoked web search and anchored directly onto published 2026 polls. That revealed a critical methodological boundary:

| Regime | CLI Flag | Intended Use | Behavior |
| :--- | :--- | :--- | :--- |
| **Closed-Book (Default)** | *(default)* | Benchmarking, calibration, model-prior comparison, novel/unpolled policies | Disables web search in both prompt and CLI (`codex`: `-c web_search="disabled"`; `claude`: `--tools "" --strict-mcp-config`; `agy`: explicit closed-book prompt). |
| **Web-Grounded** | `--allow-web` | Live forecasting when incorporating recent real-world polling is desired | Permits CLI web tools; recorded explicitly as `"allow_web": true` in `manifest.json` and `analysis.json`. |

**Rule:** Never mix `allow_web: true` runs into calibration benchmarks against historical polls—otherwise models can look up the ground truth instead of testing true simulation accuracy.

---

## 3. Convergence, Polarization & Fault-Line Math

Every `(framing, subgroup, model)` response is validated and normalized to a 5-bucket distribution $P = (p_1, p_2, p_3, p_4, p_5)$ with $\sum p_i = 1$.

### 3.1 Expected Stance & Net Support
- **Mean score** $\mu \in [-2, +2]$: recomputed directly from the distribution over weights $(-2, -1, 0, +1, +2)$ so it is guaranteed consistent even if a model miscalculates its own reported mean.
- **Net support** (percentage points): $(p_4 + p_5) - (p_1 + p_2) \in [-100, +100]$.
- **Weighted population headline:** Combines subgroup distributions using normalized population weights $w_s$ ($\sum w_s = 1$), computed both per model and for the equal-weight ensemble.

### 3.2 Cross-Model Convergence (Multi-Distribution Jensen-Shannon Distance)
For $K$ models predicting distributions $P_1, \dots, P_K$ on the same subgroup, let $M = \frac{1}{K}\sum_{k=1}^K P_k$:

$$\text{JSD}(P_1, \dots, P_K) = \frac{1}{K}\sum_{k=1}^K D_{\text{KL}}(P_k \parallel M), \qquad d_{\text{JS}} = \sqrt{\frac{\text{JSD}}{\log_2 K}} \in [0, 1]$$

- **Convergence score:** $C = 1 - d_{\text{JS}} \in [0, 1]$ (`100%` = identical distributions across all models).
- **Score spread:** $\Delta = \max_k \mu_k - \min_k \mu_k$.
- **Agreement tiers:**
  - `high`: $C \ge 0.85$ and $\Delta \le 0.45$
  - `moderate`: $C \ge 0.72$ and $\Delta \le 0.90$
  - `low`: models meaningfully disagree — treat ensemble mean as low-confidence and inspect why.

### 3.3 Internal Polarization & Fault-Line Bucketing
For the ensemble distribution $M$ of a subgroup:
- **Internal polarization index:** $\pi = 4 \cdot (p_1 + p_2) \cdot (p_4 + p_5) \in [0, 1]$ (peaks at `1.0` for a 50/50 oppose/support split).
- **Fault-line classification:**
  1. `model_disagreement` — `tier == low` (epistemic uncertainty / model bias).
  2. `internally_divided` — models agree, $\pi \ge 0.62$, $|\mu| < 0.45$ (genuine within-subgroup split).
  3. `consensus_support` — models agree, $\mu \ge +0.40$.
  4. `consensus_oppose` — models agree, $\mu \le -0.40$.
  5. `consensus_neutral` — models agree, $-0.40 < \mu < +0.40$ without high polarization.

### 3.4 Repeats and the Noise Floor
One call per cell mixes two things: real disagreement between model families and plain sampling noise inside one model. `repeats = N` in a study (or `vox run -n N`) asks each model N times per cell.
- **Per model:** the N distributions are averaged; `mean_score` and `net_support` come from the average. The cell keeps `repeat_scores` and `within` (the JS distance between the repeats and their score spread).
- **Noise floor per segment:** the average `within` spread over the models that repeated.
- **Split status:** `beyond_noise` when the cross-model score spread is more than twice the noise floor (`NOISE_SPLIT_FACTOR`), else `within_noise`. Treat a `within_noise` disagreement as unresolved, not as a model lean.
- **Feed studies:** metrics are averaged per model; the noise floor is the average within-model spread per metric in percentage points.
- `repeats = 1` produces the same analysis as before. Cost grows linearly with N; 3 is the useful minimum.

---

## 4. High-Leverage Ways to Make Simulations Even Better (Next Iterations)

1. **Multi-Run / Prompt-Perturbation Variance (Within-Model Consistency):**
   Run each `(subgroup, model)` 2–3 times with minor wording permutations (e.g., flipped scale order: Strongly Support → Strongly Oppose vs. Strongly Oppose → Strongly Support) to separate true signal from scale-order bias.
2. **A/B Framing Batteries:**
   Test neutral wording alongside real competing frames (already supported via `[[framings]]` in study TOMLs) to measure **elasticity**—which segments move and which stay anchored.
3. **Hybrid Panel + Distributional Cross-Check:**
   Add an optional micro-panel mode (sampling 12–30 concrete persona cards from census joint marginals) and compare aggregated micro-panel results against direct distributional predictions.
4. **Non-Western & Open-Weight Diversity:**
   Add a 4th/5th model family (e.g., `agy:gpt-oss-120b-medium`, Qwen, DeepSeek, or Mistral via `llm`/API) to expose Western/US RLHF skew on global or European populations.
5. **Post-Cutoff Holdout Discipline:**
   Reserve newly fielded surveys (published *after* model training cutoffs) as a pure out-of-time validation set.

---

## 5. Long-Term Calibration & Model-Training Ladder

Every run emits schema-versioned records (`voxpopuli.result.v1`) in `results.jsonl` with full provenance (`prompt_version`, `prompt_sha256`, `allow_web`, per-model distributions, salience, convergence). Running `vox export-dataset` joins calibrated runs against actual survey crosstabs into a flat supervised JSONL file.

### Stage 1 — Benchmark Suite (50–200 Historical + Post-Cutoff Polls)
- Curate real demographic crosstabs from **Pew Research (ATP)**, **YouGov**, **GSS**, **ANES**, **ESS**, and **Eurobarometer**.
- Measure per-model and ensemble **Bucket MAE (pp)**, **JS Distance**, **Signed Net Bias (pp)**, and **Subgroup Rank Correlation (Spearman $\rho$)**.

### Stage 2 — Learned Calibration / Stacking Meta-Model (100–500 Questions)
- Train a lightweight simplex/probabilistic calibrator (e.g., Dirichlet regression, log-ratio ridge stacking, or gradient-boosted trees with KL/JS loss) mapping:
  - **Features:** Per-model 5-bucket distributions, `salience`, `convergence_score`, `score_spread`, `subgroup_tags`, `domain`, and canonical frame indicators.
  - **Target:** Actual 5-bucket survey distribution.
- Automatically learns domain-specific model weights, corrects systematic model skew, and outputs calibrated confidence intervals driven by cross-model convergence. Cheap to refit whenever new frontier models ship.

### Stage 3 — Specialist Post-Trained Simulation Model (1,000+ Questions / Microdata)
- Fine-tune an open-weight model (LoRA SFT on frontier reasoning traces + **GRPO / RL** using **negative Jensen-Shannon distance to real survey distributions** as a verifiable reward).
- Deploy the calibrated specialist locally alongside frontier models to get both high accuracy and low-cost high-volume runs.

---

## 6. Design Rules From the First Live Runs

The first live runs (Nov 2026) used three CLI model families. They produced five rules that the pipeline now follows. This repository ships the rules, not the run results.

### Rule 1: Closed-book by default
An agentic CLI with web search can find published poll numbers and copy them. That is useful for live forecasting, but it makes a benchmark invalid: the model reads the answer key. Every adapter therefore turns web access off at the CLI-flag layer and the prompt layer (`codex`: `-c web_search="disabled"`; `claude`: `--tools "" --strict-mcp-config`, with `web_search_requests` recorded; HTTP providers: no tools besides the forced `respond` call). Web grounding needs `--allow-web` and is logged in `manifest.json` and the report.

### Rule 2: Anti-flattening instructions and canonical frames
Without explicit instructions, models pull all segments toward the same mild answer, and free-form frame tags (`privacy` vs. `personal_privacy`) hide real frame overlap. Prompt version `distributional-v2` adds anti-flattening instructions and a closed list of 20 canonical frames. Subgroup differentiation rose clearly after this change.

### Rule 3: Ask in the population's language
Running the same local study in English and in the local language moved the headline very little, but the local-language answers used local discourse and concrete local detail. Run local studies in the population's language (`language = "nl"` for a Dutch city).

### Rule 4: Use several model families
Each model family shows a consistent lean across studies. A single-model run hides that lean; a multi-model panel exposes it at once, and gives calibration a repeatable signal to correct.

### Rule 5: Disagreement tells you where to survey
Where the models converge, a survey adds less. Where they split on one segment, that segment is where real fieldwork pays off. Vox Silici is not a replacement for probability sampling or public consultation. It is an upstream wind tunnel for wording sensitivity, tipping points and high-uncertainty segments before a survey goes out.


---

## 7. Feed Tests (`kind = "feed"`, `PROMPT_VERSION = "feed-v1"`)

Feed tests reuse the same engine (adapters, closed-book flags, runner, raw storage, provenance, convergence ideas, calibration export) to pre-test social posts: **post variants × audience segments × models**.

**What it is for.** Language models are poor at predicting virality. A feed test is a **filter**: it catches hooks that nobody understands and ranks variants weakly. It is not a reach forecast. Every prediction is logged so it can be checked against real post metrics.

**Prompt.** The model acts as a feed-behavior researcher, not as a viewer. It estimates how the real members of one audience segment behave when the post appears in that network's feed (a short per-network description of what the viewer sees first is part of the prompt). Closed-book by default, same CLI flags as opinion runs. Response per `(variant, segment, model)` cell, enforced with the same `--json-schema` / `--output-schema` paths:

| Field | Meaning |
| :--- | :--- |
| `stop_rate` | % of the segment who stop scrolling |
| `comprehension` | % of those who stop who correctly get what the post or product is about from the first line or first slide |
| `save_rate`, `reply_rate` | % who save, % who reply |
| `perceived_as_ad` | % who read it as an ad |
| `one_line_takeaway`, `confusions`, `best_line`, `weakest_line`, `uncertainty_note` | qualitative read |

Audience populations (for example `x_ai_builders`) use the normal population format; their profiles describe feed behavior (what they stop for, what they scroll past), not opinions.

**Aggregation.**
- Per model: audience-weighted mean of each metric across segments.
- Ensemble: equal-weight mean of the models per segment, then audience-weighted across segments.
- **Composite** (rank score, computed from the aggregated metrics):
  $$\text{composite} = \text{stop} \cdot \frac{\text{comprehension}}{100} \cdot \left(1 - \frac{\text{ad}}{200}\right) + 0.5\,(\text{save} + \text{reply})$$
  The first term is the share who stop *and* understand, cut by up to half when everyone reads it as an ad. The second term is an intent bonus. Only the order of composites is meaningful.
- **"Nobody gets it" flag:** ensemble comprehension < 50. Segments below 50 are listed per variant.

**Cross-model agreement.** Per variant: spread (max − min, pp) of each metric across models; tier `high` (largest metric spread ≤ 10 pp), `moderate` (≤ 25 pp), `low`. A convergence score treats each rate as a Bernoulli share and reuses the multi-model Jensen-Shannon distance (1 − mean JSD over the five rates). With ≥ 3 variants, pairwise Spearman between the models' variant composites shows whether the models agree on the *order*.

**Calibration.** `vox calibrate <feed run> --actuals <file>` takes real metrics per variant id (`views`, `likes`, `saves`, `replies`, `clicks`, optional `installs`). Real engagement per view = (likes + saves + replies + clicks) / views. Each model and the ensemble get Spearman ρ between predicted composite and real engagement per view (also save rate vs saves/view and reply rate vs replies/view), only when ≥ 3 variants have actuals. `vox export-dataset` appends one row per calibrated variant (`"kind": "feed"`).

**Honesty rule.** Three variants give a ρ of ±1, ±0.5 or 0: an anecdote. Reach, timing, account size and the ranking algorithm move real metrics more than the copy does. Do not trust model or ensemble ranking skill before **~30 posted variants** with actuals, pooled across runs from the exported dataset.
