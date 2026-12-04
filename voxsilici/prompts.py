"""Versioned prompt construction for closed-book third-person distributional simulation (EN & NL)."""

from __future__ import annotations

import hashlib
import json

from voxsilici.models import (
    FEED_RESPONSE_JSON_SCHEMA,
    FeedStudy,
    FeedVariant,
    FramingVariant,
    Population,
    RESPONSE_JSON_SCHEMA,
    Study,
    Subgroup,
)

PROMPT_VERSION = "distributional-v2"
FEED_PROMPT_VERSION = "feed-v1"

CANONICAL_FRAMES: tuple[str, ...] = (
    "economic_security",
    "cost_of_living",
    "competitiveness",
    "regulatory_burden",
    "child_safety",
    "public_health",
    "privacy_civil_liberties",
    "personal_autonomy",
    "parental_authority",
    "government_overreach",
    "institutional_trust",
    "fairness_equity",
    "social_cohesion",
    "community_self_reliance",
    "free_expression",
    "national_security",
    "environmental_stewardship",
    "technological_innovation",
    "practical_enforceability",
    "convenience_friction",
)


def build_prompt(
    study: Study,
    population: Population,
    subgroup: Subgroup,
    framing: FramingVariant,
    allow_web: bool = False,
) -> tuple[str, str]:
    """Return (prompt_text, prompt_sha256) for a single (study, subgroup, framing) query."""
    lang = (framing.language or study.language or "en").lower()
    tags_line = ", ".join(subgroup.tags) if subgroup.tags else "none"
    frames_csv = ", ".join(CANONICAL_FRAMES)
    schema_compact = json.dumps(RESPONSE_JSON_SCHEMA, indent=2)

    if lang == "nl":
        framing_block = (
            f"Framingaccent ({framing.label}): {framing.text}\n"
            if framing.text
            else "Framingaccent: Neutrale basisformulering.\n"
        )
        context_block = f"Achtergrondcontext: {study.context}\n" if study.context else ""
        epistemic_rule = (
            "- Je mag websearch gebruiken indien nodig, en vermeld empirische ankers in `uncertainty_note`."
            if allow_web
            else (
                "- GESLOTEN-BOEK VEREISTE: Gebruik GEEN websearch, browser, MCP-tools of externe opzoekingen. "
                "Schat strikt op basis van je interne sociaalwetenschappelijke en demografische kennis zodat deze run "
                "vergelijkbaar blijft tussen modellen en geldig is voor gesloten-boek kalibratie."
            )
        )
        prompt = f"""Je bent een kwantitatieve publieke-opinie-methodoloog en enquêteonderzoeker.
Je taak is NIET om een karikatuur te spelen of je eigen mening te geven.
Schat in plaats daarvan de REALISTISCHE verdeling van meningen binnen de specifieke doelgroep hieronder, op basis van empirische sociaalwetenschappelijke patronen, materiële prikkels, dagelijkse wrijving, mediagebruik en interne diversiteit.

Kalibratie- en methodologieregels:
{epistemic_rule}
- Voorkom afvlakking naar het gemiddelde: laat expliciet zien hoe de prikkels, woon- en leefomgeving, mobiliteit en het vertrouwen in de overheid van DEZE subgroep afwijken van het stedelijke/landelijke gemiddelde.
- Behoud realistische interne verdeeldheid en een aandeel neutraal/onbeslist; echte subgroepen zijn zelden monolithisch.
- Houd de percentages in `distribution` niet-negatief en laat ze optellen tot 100.
- `mean_score` moet overeenkomen met de verwachtingswaarde van `distribution` op [-2, -1, 0, +1, +2].
- `primary_frames`: kies 2 tot 4 Engelstalige canonieke snake_case-tags uit deze vaste taxonomie zodat cross-model frame-convergentie exact gemeten kan worden:
  {frames_csv}
  (Maximaal 1 extra korte snake_case-tag alleen indien strikt noodzakelijk.)
- Schrijf `top_for`, `top_against`, `tipping_point` en `uncertainty_note` in natuurlijk, authentiek NEDERLANDS zoals inwoners van deze subgroep het in het dagelijks leven zouden verwoorden (geen academisch jargon).
- Houd de JSON-sleutels exact gelijk aan het schema (Engelstalige keys).

ONDERZOEK
- Domein: {study.domain}
- Vraag: {study.question}
{context_block}{framing_block}
POPULATIECONTEXT
- Populatie: {population.name} ({population.geography})
- Beschrijving: {population.description}

DOELSUBGROEP
- ID: {subgroup.id}
- Label: {subgroup.label}
- Aandeel in populatie: {round(subgroup.weight * 100, 1)}%
- Kenmerken: {tags_line}
- Profiel: {subgroup.profile}

UITVOERVEREISTEN
Geef UITSLUITEND één geldig JSON-object terug (geen markdown-codeblokken, geen toelichting) volgens dit JSON-schema:
{schema_compact}
"""
    else:
        framing_block = (
            f"Framing emphasis ({framing.label}): {framing.text}\n"
            if framing.text
            else "Framing emphasis: Neutral baseline wording.\n"
        )
        context_block = f"Background context: {study.context}\n" if study.context else ""
        epistemic_rule = (
            "- You may use web search if needed, and note any empirical anchors in `uncertainty_note`."
            if allow_web
            else (
                "- CLOSED-BOOK REQUIREMENT: Do NOT use web search, browsing, MCP tools, or external lookups. "
                "Estimate strictly from your internal social-science and demographic knowledge so this run "
                "remains comparable across models and valid for closed-book calibration."
            )
        )
        prompt = f"""You are a quantitative public-opinion methodologist and survey researcher.
Your task is NOT to roleplay a stereotype or give your own opinion.
Instead, estimate the REALISTIC distribution of opinions within the specific target subgroup below, drawing on empirical social-science patterns, material incentives, daily friction, media ecosystems, and within-group heterogeneity.

Calibration and methodology rules:
{epistemic_rule}
- Avoid regression-to-the-mean flattening: explicitly account for how THIS subgroup's incentives, daily life, institutional trust, and trade-offs diverge from the national average.
- Preserve realistic within-group heterogeneity and undecided/low-salience share; real subgroups are rarely monolithic.
- Keep `distribution` percentages non-negative and summing to 100.
- `mean_score` must match the expected value of `distribution` on [-2, -1, 0, +1, +2].
- `primary_frames`: choose 2 to 4 tags primarily from this canonical taxonomy so cross-model frame convergence can be measured accurately:
  {frames_csv}
  (At most 1 additional concise snake_case frame is allowed only if essential.)
- Write `top_for` and `top_against` in the authentic register of this subgroup (concrete everyday reasoning, not academic jargon).
- In `uncertainty_note`, name the main structural sources of polling uncertainty (e.g. implementation details, framing sensitivity, low salience, or subgroup heterogeneity).

STUDY
- Topic domain: {study.domain}
- Question: {study.question}
{context_block}{framing_block}
POPULATION CONTEXT
- Population: {population.name} ({population.geography})
- Description: {population.description}

TARGET SUBGROUP
- ID: {subgroup.id}
- Label: {subgroup.label}
- Share of population: {round(subgroup.weight * 100, 1)}%
- Tags: {tags_line}
- Profile: {subgroup.profile}

OUTPUT REQUIREMENTS
Return ONLY a single valid JSON object (no markdown fences, no commentary) matching this JSON Schema:
{schema_compact}
"""
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    return prompt, digest


# How a post first appears in each network's feed (what the viewer sees before deciding to stop).
FEED_SURFACES: dict[str, str] = {
    "x": "X (Twitter) For You / Following timeline: the first ~280 characters show before 'Show more'; any image renders below the text; viewers scroll fast past text walls and obvious promos.",
    "bluesky": "Bluesky Following / Discover feed: short text post (300 characters), image below; audience skews tech and media people who dislike growth-hack tone.",
    "threads": "Threads feed: short text post, optional image carousel; conversational tone performs, hard sells get scrolled.",
    "tiktok": "TikTok For You page: full-screen vertical video or photo slideshow; the first slide or first 1-2 seconds decide the swipe; caption text is small and mostly unread.",
    "instagram": "Instagram feed / Reels: square or vertical image, carousel or reel; the first image or slide decides the stop; caption is truncated after one line.",
    "linkedin": "LinkedIn feed: the first 2-3 lines show before '...see more'; professional audience, high tolerance for longer text, low tolerance for consumer-app hype.",
    "reddit": "Reddit subreddit feed: title first, body or image below; communities punish anything that reads as an ad or self-promotion.",
}


def build_feed_prompt(
    study: FeedStudy,
    population: Population,
    subgroup: Subgroup,
    variant: FeedVariant,
    allow_web: bool = False,
) -> tuple[str, str]:
    """Return (prompt_text, prompt_sha256) for one (feed study, subgroup, variant) cell (feed-v1, EN)."""
    tags_line = ", ".join(subgroup.tags) if subgroup.tags else "none"
    schema_compact = json.dumps(FEED_RESPONSE_JSON_SCHEMA, indent=2)
    surface = FEED_SURFACES.get(study.network, study.network)
    if variant.slides:
        post_block = "\n".join(f"  Slide {i + 1}: {s}" for i, s in enumerate(variant.slides))
    else:
        post_block = "\n".join(f"  {line}" for line in variant.text.splitlines())
    media_line = f"- Visual: {variant.media}\n" if variant.media else "- Visual: none described (text only)\n"
    context_block = f"- Background the viewer does NOT see: {study.context}\n" if study.context else ""
    epistemic_rule = (
        "- You may use web search if needed, and note any empirical anchors in `uncertainty_note`."
        if allow_web
        else (
            "- CLOSED-BOOK REQUIREMENT: Do NOT use web search, browsing, MCP tools, or external lookups. "
            "Estimate strictly from your internal knowledge of feed behavior and audience patterns so this run "
            "remains comparable across models and valid for closed-book calibration."
        )
    )
    prompt = f"""You are a feed-behavior researcher who studies how real audiences react to posts in social media feeds.
Your task is NOT to roleplay a viewer, praise the post, or rewrite it.
Instead, estimate how the REAL members of the target subgroup below behave when this post appears in their feed, as one item among dozens they scroll past.

Method rules:
{epistemic_rule}
- Assume the viewer does not know the brand or the product. They see only what is in the post, in the feed as described.
- Be realistic about base rates: most posts are scrolled past. Typical stop rates are low single digits to the low tens of percent; save and reply rates are usually well under 5%.
- `comprehension` is the share of the people who stopped who correctly understand what the product or post is about after the first line or first slide. Judge this from the first line or slide, not from the full text.
- `perceived_as_ad` is the share who read it as an advertisement or promotion.
- All rates are percentages from 0 to 100.
- `one_line_takeaway`: what a typical member of this subgroup would say the post is about, in their own words.
- `confusions`: up to 5 short phrases naming what this subgroup would misread or not get (empty list if nothing).
- `best_line` and `weakest_line`: exact quotes from the post.
- In `uncertainty_note`, name the main sources of uncertainty (e.g. the visual, algorithm distribution, subgroup heterogeneity).

FEED
- Network: {study.network}
- How it appears: {surface}
- Format: {study.format or "unspecified"}
{context_block}
POST (variant {variant.id}: {variant.label})
{media_line}- Text:
{post_block}

AUDIENCE
- Audience: {population.name} ({population.geography})
- Description: {population.description}

TARGET SUBGROUP
- ID: {subgroup.id}
- Label: {subgroup.label}
- Share of audience: {round(subgroup.weight * 100, 1)}%
- Tags: {tags_line}
- Feed behavior: {subgroup.profile}

OUTPUT REQUIREMENTS
Return ONLY a single valid JSON object (no markdown fences, no commentary) matching this JSON Schema:
{schema_compact}
"""
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    return prompt, digest
