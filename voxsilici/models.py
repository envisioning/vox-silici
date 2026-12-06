"""Data models, TOML/JSON loading, and strict response schema validation."""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BUCKETS = (
    "strongly_oppose",
    "oppose",
    "neutral",
    "support",
    "strongly_support",
)
BUCKET_WEIGHTS = (-2.0, -1.0, 0.0, 1.0, 2.0)

RESPONSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "distribution",
        "mean_score",
        "salience",
        "primary_frames",
        "top_for",
        "top_against",
        "tipping_point",
        "uncertainty_note",
    ],
    "properties": {
        "distribution": {
            "type": "object",
            "additionalProperties": False,
            "required": list(BUCKETS),
            "properties": {
                b: {"type": "number", "minimum": 0, "maximum": 100}
                for b in BUCKETS
            },
        },
        "mean_score": {"type": "number", "minimum": -2.0, "maximum": 2.0},
        "salience": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "primary_frames": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 5,
        },
        "top_for": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 3,
        },
        "top_against": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 3,
        },
        "tipping_point": {"type": "string"},
        "uncertainty_note": {"type": "string"},
    },
}


@dataclass(frozen=True)
class Subgroup:
    id: str
    label: str
    weight: float
    profile: str
    tags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Population:
    id: str
    name: str
    description: str
    geography: str
    subgroups: list[Subgroup]
    population_size: int | None = None
    size_label: str = ""

    def normalized_weights(self) -> dict[str, float]:
        total = sum(s.weight for s in self.subgroups)
        if total <= 0:
            equal = 1.0 / max(len(self.subgroups), 1)
            return {s.id: equal for s in self.subgroups}
        return {s.id: s.weight / total for s in self.subgroups}


@dataclass(frozen=True)
class FramingVariant:
    id: str
    label: str
    text: str
    language: str = ""


@dataclass(frozen=True)
class Actuals:
    source: str
    field_dates: str
    sample_size: int | None
    notes: str
    overall: dict[str, float] | None
    subgroups: dict[str, dict[str, float]]


@dataclass(frozen=True)
class Study:
    id: str
    title: str
    question: str
    context: str
    population: str
    models: list[str]
    framings: list[FramingVariant]
    actuals: Actuals | None = None
    domain: str = "general"
    language: str = "en"
    repeats: int = 1


STUDY_KIND_OPINION = "opinion"
STUDY_KIND_FEED = "feed"
STUDY_KIND_RATE = "rate"

FEED_NETWORKS = ("x", "tiktok", "instagram", "threads", "linkedin", "reddit", "bluesky")
FEED_RATE_METRICS = ("stop_rate", "comprehension", "save_rate", "reply_rate", "perceived_as_ad")
FEED_ACTUAL_METRICS = ("views", "likes", "saves", "replies", "clicks", "installs")

FEED_RESPONSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        *FEED_RATE_METRICS,
        "one_line_takeaway",
        "confusions",
        "best_line",
        "weakest_line",
        "uncertainty_note",
    ],
    "properties": {
        **{m: {"type": "number", "minimum": 0, "maximum": 100} for m in FEED_RATE_METRICS},
        "one_line_takeaway": {"type": "string"},
        "confusions": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 5,
        },
        "best_line": {"type": "string"},
        "weakest_line": {"type": "string"},
        "uncertainty_note": {"type": "string"},
    },
}


@dataclass(frozen=True)
class FeedVariant:
    id: str
    label: str
    text: str
    slides: list[str] = field(default_factory=list)
    media: str = ""


@dataclass(frozen=True)
class FeedActuals:
    """Real post metrics per variant id (views, likes, saves, replies, clicks, installs)."""

    source: str
    notes: str
    variants: dict[str, dict[str, float]]


@dataclass(frozen=True)
class FeedStudy:
    """A feed test: post variants x audience subgroups x models (study kind "feed")."""

    id: str
    title: str
    network: str
    format: str
    population: str
    models: list[str]
    variants: list[FeedVariant]
    context: str = ""
    language: str = "en"
    kind: str = STUDY_KIND_FEED
    population_inline: dict[str, Any] | None = None
    actuals: FeedActuals | None = None
    repeats: int = 1


def load_structured_file(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    raw = path.read_bytes()
    if suffix == ".toml":
        return tomllib.loads(raw.decode("utf-8"))
    if suffix == ".json":
        return json.loads(raw.decode("utf-8"))
    raise ValueError(f"Unsupported config format '{suffix}' for {path} (use .toml or .json)")


def load_population(path: Path) -> Population:
    return population_from_data(load_structured_file(path), default_id=path.stem, source=str(path))


def population_from_data(data: dict[str, Any], default_id: str = "population", source: str = "") -> Population:
    path_stem = default_id
    raw_subgroups = data.get("subgroups") or []
    if not raw_subgroups:
        raise ValueError(f"Population {source or default_id} must define at least one subgroup")
    subgroups = [
        Subgroup(
            id=str(s["id"]),
            label=str(s["label"]),
            weight=float(s.get("weight", 1.0)),
            profile=str(s["profile"]).strip(),
            tags=[str(t) for t in s.get("tags", [])],
        )
        for s in raw_subgroups
    ]
    pop_size_raw = data.get("population_size")
    return Population(
        id=str(data.get("id", path_stem)),
        name=str(data.get("name", path_stem)),
        description=str(data.get("description", "")).strip(),
        geography=str(data.get("geography", "")),
        subgroups=subgroups,
        population_size=int(pop_size_raw) if pop_size_raw is not None else None,
        size_label=str(data.get("size_label", "")),
    )


def parse_actuals(data: dict[str, Any] | None) -> Actuals | None:
    if not data:
        return None
    overall_raw = data.get("overall")
    overall = normalize_distribution(overall_raw) if overall_raw else None
    subgroups_raw = data.get("subgroups") or {}
    subgroups = {
        str(k): normalize_distribution(v)
        for k, v in subgroups_raw.items()
    }
    sample_size = data.get("sample_size")
    return Actuals(
        source=str(data.get("source", "unknown")),
        field_dates=str(data.get("field_dates", "")),
        sample_size=int(sample_size) if sample_size is not None else None,
        notes=str(data.get("notes", "")).strip(),
        overall=overall,
        subgroups=subgroups,
    )


def parse_repeats(value: Any, kind: str = "Study") -> int:
    """Calls per cell (model x segment x framing, variant or item). Every study kind uses it."""
    try:
        repeats = int(value if value is not None else 1)
    except (TypeError, ValueError):
        raise ValueError(f"{kind} `repeats` must be an integer >= 1 (got {value!r})") from None
    if repeats < 1:
        raise ValueError(f"{kind} `repeats` must be >= 1")
    return repeats


def study_kind(data: dict[str, Any]) -> str:
    return str(data.get("kind", STUDY_KIND_OPINION)).strip().lower() or STUDY_KIND_OPINION


def load_study(path: Path) -> "Study | FeedStudy | RateStudy":
    """Load a study file. `kind = "feed"` returns a FeedStudy; anything else the opinion Study."""
    return study_from_data(load_structured_file(path), default_id=path.stem)


def study_from_data(data: dict[str, Any], default_id: str = "study") -> "Study | FeedStudy | RateStudy":
    kind = study_kind(data)
    if kind == STUDY_KIND_FEED:
        return feed_study_from_data(data, default_id=default_id)
    if kind == STUDY_KIND_RATE:
        return rate_study_from_data(data, default_id=default_id)
    if kind != STUDY_KIND_OPINION:
        raise ValueError(f"Unknown study kind '{kind}' (use 'opinion', 'feed' or 'rate')")
    path_stem = default_id
    raw_framings = data.get("framings") or [
        {"id": "neutral", "label": "Neutral", "text": ""}
    ]
    default_lang = str(data.get("language", "en")).strip().lower() or "en"
    framings = [
        FramingVariant(
            id=str(f["id"]),
            label=str(f.get("label", f["id"])),
            text=str(f.get("text", "")).strip(),
            language=str(f.get("language", default_lang)).strip().lower() or default_lang,
        )
        for f in raw_framings
    ]
    models = [str(m) for m in (data.get("models") or ["mock:gemini", "mock:claude", "mock:gpt"])]
    return Study(
        id=str(data.get("id", path_stem)),
        title=str(data.get("title", data.get("id", path_stem))),
        question=str(data["question"]).strip(),
        context=str(data.get("context", "")).strip(),
        population=str(data["population"]),
        models=models,
        framings=framings,
        actuals=parse_actuals(data.get("actuals")),
        domain=str(data.get("domain", "general")),
        language=default_lang,
        repeats=parse_repeats(data.get("repeats"), "Study"),
    )


def normalize_distribution(raw: dict[str, Any]) -> dict[str, float]:
    """Validate and normalize a 5-bucket percentage distribution to sum to 100.0."""
    if not isinstance(raw, dict):
        raise ValueError("distribution must be an object")
    vals: dict[str, float] = {}
    for b in BUCKETS:
        if b not in raw:
            raise ValueError(f"distribution missing bucket '{b}'")
        v = float(raw[b])
        if v < 0:
            raise ValueError(f"distribution bucket '{b}' cannot be negative ({v})")
        vals[b] = v
    total = sum(vals.values())
    if total <= 0:
        raise ValueError("distribution sum must be positive")
    # Support models that emit 0..1 proportions instead of 0..100 percentages
    scale = 100.0 / total
    normalized = {b: round(vals[b] * scale, 2) for b in BUCKETS}
    # Fix rounding drift on the largest bucket so exact sum == 100.0
    drift = round(100.0 - sum(normalized.values()), 2)
    if drift != 0:
        largest = max(BUCKETS, key=lambda b: normalized[b])
        normalized[largest] = round(normalized[largest] + drift, 2)
    return normalized


def distribution_mean_score(dist: dict[str, float]) -> float:
    """Compute exact expected stance in [-2, +2] from a 5-bucket distribution."""
    total = sum(dist[b] for b in BUCKETS)
    if total <= 0:
        return 0.0
    return round(
        sum((dist[b] / total) * w for b, w in zip(BUCKETS, BUCKET_WEIGHTS)),
        4,
    )


def distribution_net_support(dist: dict[str, float]) -> float:
    """Net support in percentage points: (support + strongly_support) - (oppose + strongly_oppose)."""
    return round(
        (dist["support"] + dist["strongly_support"])
        - (dist["oppose"] + dist["strongly_oppose"]),
        2,
    )


def validate_and_normalize_response(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate model JSON against the v0 contract and normalize derived fields."""
    if not isinstance(payload, dict):
        raise ValueError("Response must be a JSON object")

    dist = normalize_distribution(payload.get("distribution"))
    computed_mean = distribution_mean_score(dist)

    salience_raw = payload.get("salience")
    if salience_raw is None:
        raise ValueError("Missing required field 'salience'")
    salience = max(0.0, min(1.0, round(float(salience_raw), 3)))

    def _clean_str_list(key: str, max_items: int) -> list[str]:
        val = payload.get(key)
        if not isinstance(val, list) or not val:
            raise ValueError(f"Field '{key}' must be a non-empty list of strings")
        cleaned = [str(x).strip() for x in val if str(x).strip()]
        if not cleaned:
            raise ValueError(f"Field '{key}' contained no non-empty strings")
        return cleaned[:max_items]

    primary_frames = [
        f.lower().replace(" ", "_")
        for f in _clean_str_list("primary_frames", 5)
    ]
    top_for = _clean_str_list("top_for", 3)
    top_against = _clean_str_list("top_against", 3)

    tipping_point = str(payload.get("tipping_point", "")).strip()
    uncertainty_note = str(payload.get("uncertainty_note", "")).strip()
    if not tipping_point:
        raise ValueError("Missing required field 'tipping_point'")
    if not uncertainty_note:
        raise ValueError("Missing required field 'uncertainty_note'")

    reported_mean = payload.get("mean_score")
    reported_mean_f = round(float(reported_mean), 4) if reported_mean is not None else computed_mean

    return {
        "distribution": dist,
        "mean_score": computed_mean,
        "reported_mean_score": reported_mean_f,
        "net_support": distribution_net_support(dist),
        "salience": salience,
        "primary_frames": primary_frames,
        "top_for": top_for,
        "top_against": top_against,
        "tipping_point": tipping_point,
        "uncertainty_note": uncertainty_note,
    }


# ---------------------------------------------------------------------------
# Feed tests (kind = "feed")
# ---------------------------------------------------------------------------

SLIDE_SEPARATOR = " / "


def _parse_feed_variant(raw: dict[str, Any], index: int) -> FeedVariant:
    vid = str(raw.get("id") or f"v{index + 1}").strip()
    slides_raw = raw.get("slides")
    slides: list[str] = []
    if isinstance(slides_raw, list):
        slides = [str(s).strip() for s in slides_raw if str(s).strip()]
    text = str(raw.get("text", "")).strip()
    if not text and slides:
        text = SLIDE_SEPARATOR.join(slides)
    if not text:
        raise ValueError(f"Feed variant '{vid}' needs `text` or `slides`")
    return FeedVariant(
        id=vid,
        label=str(raw.get("label", vid)).strip() or vid,
        text=text,
        slides=slides,
        media=str(raw.get("media", "")).strip(),
    )


def feed_study_from_data(data: dict[str, Any], default_id: str = "feed_study") -> FeedStudy:
    """Build a FeedStudy from TOML/JSON data (see examples/studies/feed_example.toml)."""
    network = str(data.get("network", "")).strip().lower()
    if network not in FEED_NETWORKS:
        raise ValueError(f"Feed study `network` must be one of {', '.join(FEED_NETWORKS)} (got {network!r})")
    raw_variants = data.get("variants") or []
    if not isinstance(raw_variants, list) or not raw_variants:
        raise ValueError("Feed study must define at least one [[variants]] entry")
    variants = [_parse_feed_variant(v, i) for i, v in enumerate(raw_variants)]
    ids = [v.id for v in variants]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Feed variant ids must be unique (got {ids})")

    pop_raw = data.get("population")
    if isinstance(pop_raw, dict):
        population_ref = str(pop_raw.get("id", "inline_population"))
        population_inline: dict[str, Any] | None = pop_raw
    elif pop_raw:
        population_ref = str(pop_raw)
        population_inline = None
    else:
        raise ValueError("Feed study needs `population` (a preset name, a path, or an inline object)")

    sid = str(data.get("id", default_id))
    actuals_raw = data.get("actuals")
    return FeedStudy(
        id=sid,
        title=str(data.get("title", sid)),
        network=network,
        format=str(data.get("format", "")).strip(),
        population=population_ref,
        models=[str(m) for m in (data.get("models") or ["mock:gemini", "mock:claude", "mock:gpt"])],
        variants=variants,
        context=str(data.get("context", "")).strip(),
        language=str(data.get("language", "en")).strip().lower() or "en",
        population_inline=population_inline,
        actuals=parse_feed_actuals(actuals_raw) if actuals_raw else None,
        repeats=parse_repeats(data.get("repeats"), "Feed study"),
    )


def parse_feed_actuals(data: dict[str, Any]) -> FeedActuals:
    """Parse real post metrics.

    Accepted shapes (TOML or JSON):
      {"source": "...", "variants": {"<variant id>": {"views": 1200, "likes": 30, ...}}}
      {"<variant id>": {"views": 1200, ...}, ...}            (flat mapping)
    """
    if not isinstance(data, dict):
        raise ValueError("Feed actuals must be a mapping of variant id -> metrics")
    raw_variants = data.get("variants") if isinstance(data.get("variants"), dict) else {
        k: v for k, v in data.items() if isinstance(v, dict)
    }
    variants: dict[str, dict[str, float]] = {}
    for vid, metrics in raw_variants.items():
        if not isinstance(metrics, dict):
            continue
        clean: dict[str, float] = {}
        for key in FEED_ACTUAL_METRICS:
            if key in metrics and metrics[key] is not None:
                val = float(metrics[key])
                if val < 0:
                    raise ValueError(f"Actual '{key}' for variant '{vid}' cannot be negative")
                clean[key] = val
        if clean.get("views", 0) <= 0:
            raise ValueError(f"Actuals for variant '{vid}' need `views` > 0")
        variants[str(vid)] = clean
    if not variants:
        raise ValueError("Feed actuals contain no variants with metrics")
    return FeedActuals(
        source=str(data.get("source", "unknown")),
        notes=str(data.get("notes", "")).strip(),
        variants=variants,
    )


def validate_and_normalize_feed_response(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a feed-v1 model response and clamp rates to [0, 100]."""
    if not isinstance(payload, dict):
        raise ValueError("Response must be a JSON object")
    out: dict[str, Any] = {}
    for m in FEED_RATE_METRICS:
        if payload.get(m) is None:
            raise ValueError(f"Missing required field '{m}'")
        out[m] = round(max(0.0, min(100.0, float(payload[m]))), 2)

    for key in ("one_line_takeaway", "best_line", "weakest_line", "uncertainty_note"):
        val = str(payload.get(key, "")).strip()
        if not val and key in ("one_line_takeaway", "uncertainty_note"):
            raise ValueError(f"Missing required field '{key}'")
        out[key] = val

    confusions = payload.get("confusions", [])
    if not isinstance(confusions, list):
        raise ValueError("Field 'confusions' must be a list of strings")
    out["confusions"] = [str(c).strip() for c in confusions if str(c).strip()][:5]
    return out


# ---------------------------------------------------------------------------
# Rate studies (kind = "rate"): items x axes x models, one 0-10 score per axis
# ---------------------------------------------------------------------------

RATE_SCALE_MAX = 10.0
RATE_FAMILIARITY = ("high", "medium", "low", "none")


@dataclass(frozen=True)
class RateAxis:
    id: str
    label: str
    low: str
    high: str
    rubric: str = ""


@dataclass(frozen=True)
class RateItem:
    id: str
    name: str
    note: str = ""


@dataclass(frozen=True)
class RateStudy:
    """A rating panel: every model scores every item on every axis (study kind "rate").

    No population: the panel members are the models. `plot` names the two axes
    the report draws as x and y.
    """

    id: str
    title: str
    subject: str
    models: list[str]
    axes: list[RateAxis]
    items: list[RateItem]
    context: str = ""
    plot: list[str] = field(default_factory=list)
    repeats: int = 1
    language: str = "en"
    kind: str = STUDY_KIND_RATE


def _unique_ids(kind: str, ids: list[str]) -> None:
    if len(set(ids)) != len(ids):
        raise ValueError(f"Rate study {kind} ids must be unique (got {ids})")


def rate_study_from_data(data: dict[str, Any], default_id: str = "rate_study") -> RateStudy:
    """Build a RateStudy from TOML/JSON data (see studies/task_app_landscape.toml)."""
    raw_axes = data.get("axes") or []
    if not isinstance(raw_axes, list) or not raw_axes:
        raise ValueError("Rate study must define at least one [[axes]] entry")
    axes = []
    for i, a in enumerate(raw_axes):
        aid = str(a.get("id") or f"axis{i + 1}").strip()
        axes.append(
            RateAxis(
                id=aid,
                label=str(a.get("label", aid)).strip() or aid,
                low=str(a.get("low", "")).strip(),
                high=str(a.get("high", "")).strip(),
                rubric=str(a.get("rubric", "")).strip(),
            )
        )
    _unique_ids("axis", [a.id for a in axes])

    raw_items = data.get("items") or []
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("Rate study must define at least one [[items]] entry")
    items = []
    for i, it in enumerate(raw_items):
        name = str(it.get("name", "")).strip()
        if not name:
            raise ValueError(f"Rate item {i + 1} needs a `name`")
        items.append(RateItem(id=str(it.get("id") or name).strip(), name=name, note=str(it.get("note", "")).strip()))
    _unique_ids("item", [it.id for it in items])

    axis_ids = [a.id for a in axes]
    plot = [str(x) for x in (data.get("plot") or axis_ids[:2])]
    unknown = [x for x in plot if x not in axis_ids]
    if unknown:
        raise ValueError(f"Rate study `plot` names unknown axes: {unknown}")
    repeats = parse_repeats(data.get("repeats"), "Rate study")

    sid = str(data.get("id", default_id))
    return RateStudy(
        id=sid,
        title=str(data.get("title", sid)),
        subject=str(data.get("subject", "item")).strip() or "item",
        models=[str(m) for m in (data.get("models") or ["mock:gemini", "mock:claude", "mock:gpt"])],
        axes=axes,
        items=items,
        context=str(data.get("context", "")).strip(),
        plot=plot,
        repeats=repeats,
        language=str(data.get("language", "en")).strip().lower() or "en",
    )


def rate_response_schema(axis_ids: list[str]) -> dict[str, Any]:
    """Strict JSON schema for one rate-v1 answer (every key required, as codex --output-schema needs)."""

    def _obj(value_schema: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "required": list(axis_ids),
            "properties": {a: value_schema for a in axis_ids},
        }

    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["scores", "rationales", "familiarity", "uncertainty_note"],
        "properties": {
            "scores": _obj({"type": "number", "minimum": 0, "maximum": RATE_SCALE_MAX}),
            "rationales": _obj({"type": "string"}),
            "familiarity": {"type": "string", "enum": list(RATE_FAMILIARITY)},
            "uncertainty_note": {"type": "string"},
        },
    }


def validate_and_normalize_rate_response(payload: dict[str, Any], axis_ids: list[str]) -> dict[str, Any]:
    """Validate a rate-v1 answer and clamp scores to [0, 10]."""
    if not isinstance(payload, dict):
        raise ValueError("Response must be a JSON object")
    scores = payload.get("scores")
    if not isinstance(scores, dict):
        raise ValueError("Missing object field 'scores'")
    out_scores: dict[str, float] = {}
    for a in axis_ids:
        if scores.get(a) is None:
            raise ValueError(f"Missing score for axis '{a}'")
        out_scores[a] = round(max(0.0, min(RATE_SCALE_MAX, float(scores[a]))), 2)
    rationales = payload.get("rationales") if isinstance(payload.get("rationales"), dict) else {}
    familiarity = str(payload.get("familiarity", "")).strip().lower()
    if familiarity not in RATE_FAMILIARITY:
        raise ValueError(f"Field 'familiarity' must be one of {RATE_FAMILIARITY} (got {familiarity!r})")
    return {
        "scores": out_scores,
        "rationales": {a: str(rationales.get(a, "")).strip() for a in axis_ids},
        "familiarity": familiarity,
        "uncertainty_note": str(payload.get("uncertainty_note", "")).strip(),
    }
