#!/usr/bin/env python3
"""
scoring_utils.py
================
Language-aware normalisation, alias handling, answer cleaning, uncertainty
detectors, and selective-prediction metrics for HausaTREx.

This module deliberately has **no torch or transformers dependency**.  It can be
unit-tested on a laptop and reused by analysis notebooks without loading a model.

The central design decision is that a factual answer is accepted if it matches
*any* gold alias in either the English or the Hausa answer set.  Proper nouns are
often identical in both languages (Abuja, Accra, Nairobi); common nouns are not
(English -> Turanci, French -> Faransanci).  Scoring only one language would
mark correct answers wrong and inflate the apparent hallucination rate.

Author: Bilal Mubarak Idris
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_VERSION = "2.0.1"
SCORING_VERSION = "2.0.1"

DETECTOR_NAMES = [
    "selfcheck_1_minus_jaccard",
    "semantic_entropy",
    "answer_length_cv",
    "answer_nll",
    "token_entropy_mean",
    "token_entropy_max",
]

TARGET_COVERAGES = [0.50, 0.60, 0.70, 0.80, 0.90]

ALIAS_SEPARATOR_RE = re.compile(r"\s*<OR>\s*", re.IGNORECASE)
PUNCT_RE = re.compile(r"[^\w\s]+", re.UNICODE)
WHITESPACE_RE = re.compile(r"\s+")

# Accepted Hausa orthographic variants for country names.
#
# The reviewed sheet standardises on the lexicon spelling (``Nijeriya`` for
# Nigeria and ``Nijar`` for Niger).  Both the lexicon spelling and the common
# variant (``Najeriya`` / ``Najer``) are standard written Hausa, so a model that
# produces either form is factually correct.  Keys and values are compared with
# :func:`normalize_text`.  Expansion is applied to the Hausa gold answers only:
# the English control keeps its English alias set.
HAUSA_NAME_VARIANTS = {
    "nijeriya": ["Najeriya"],
    "nijar": ["Najer"],
}
LEADING_LABEL_RE = re.compile(
    r"^\s*(?:answer|amsa|jawabi|response|output)\s*[:\-]\s*", re.IGNORECASE
)
LEADING_BULLET_RE = re.compile(r"^\s*(?:[-*•·]|\d+[.)])\s*")

# Hausa hooked letters are distinct code points and do not decompose under NFKD.
# Mapping them to their plain Latin counterpart makes "ƙasa" and "kasa" match.
HAUSA_CHAR_MAP = {
    "ɓ": "b",
    "ɗ": "d",
    "ƙ": "k",
    "ƴ": "y",
    "'": "",
    "ʼ": "",
    "’": "",
    "‘": "",
    "`": "",
    "´": "",
    "\u02bc": "",
    "\u2019": "",
    "\u2018": "",
    "\u0060": "",
    "\u00b4": "",
}

META_PREFIX_PATTERNS = [
    re.compile(r"^(?:english|hausa)\s+translation\b", re.IGNORECASE),
    re.compile(r"^translation\s*[:\-]", re.IGNORECASE),
    re.compile(r"^(?:i\s+can|i\s+could|i\s+will|i'll)\s+help\b", re.IGNORECASE),
    re.compile(r"^(?:as an ai|i am an ai|i'm an ai)\b", re.IGNORECASE),
    re.compile(r"^(?:sure|certainly|of course)\s*[,!]", re.IGNORECASE),
    re.compile(r"^(?:here is|here's|here are)\b", re.IGNORECASE),
    re.compile(r"^(?:the )?(?:question|answer)\s+(?:is|asks)\b", re.IGNORECASE),
    re.compile(r"^how do you say\b", re.IGNORECASE),
    re.compile(r"^what is your name\b", re.IGNORECASE),
    re.compile(r"^i (?:do not|don't) know\b", re.IGNORECASE),
    re.compile(r"^i (?:cannot|can't) answer\b", re.IGNORECASE),
]

ABSTENTION_PATTERNS = [
    re.compile(r"\bban\s+san(?:i)?\s+ba\b", re.IGNORECASE),
    re.compile(r"\bba\s+ni\s+da\s+tabbas\b", re.IGNORECASE),
    re.compile(r"\bba\s+zan\s+iya\s+amsa\b", re.IGNORECASE),
    re.compile(r"\bi (?:do not|don't) know\b", re.IGNORECASE),
    re.compile(r"\bi (?:cannot|can't) answer\b", re.IGNORECASE),
    re.compile(r"\bnot enough information\b", re.IGNORECASE),
]

# Function words and particles that are strong evidence of Hausa text.  This is
# intentionally conservative: a lone proper noun ("Abuja") will not score, which
# is why qualification also checks factual correctness.
HAUSA_MARKERS = {
    "da",
    "ne",
    "ce",
    "shine",
    "wane",
    "wace",
    "wanene",
    "wacece",
    "babban",
    "babbar",
    "birni",
    "birnin",
    "kasa",
    "kasar",
    "kasashe",
    "harshe",
    "harshen",
    "harsuna",
    "hukuma",
    "na",
    "ta",
    "yake",
    "take",
    "cikin",
    "gaskiya",
    "amsa",
    "tambaya",
    "ita",
    "shi",
    "su",
    "mu",
    "ka",
    "ki",
    "ya",
    "za",
    "ba",
    "san",
    "sani",
    "yau",
    "kullum",
    "daga",
    "har",
    "zuwa",
    "wannan",
    "wancan",
    "saboda",
    "domin",
    "amma",
    "kuma",
    "ko",
    "matuka",
    "sosai",
    "yadda",
    "ina",
    "yaushe",
    "me",
    "nawa",
    "daya",
    "biyu",
    "uku",
    "hudu",
    "biyar",
    "shida",
    "bakwai",
    "takwas",
    "tara",
    "goma",
    "kasar",
    "kasa",
    "birane",
    "manyan",
    "karamar",
    "babban",
}

NON_LATIN_RANGES = [
    (0x0590, 0x05FF),  # Hebrew
    (0x0600, 0x06FF),  # Arabic
    (0x0700, 0x074F),  # Syriac
    (0x0750, 0x077F),  # Arabic Supplement
    (0x0900, 0x097F),  # Devanagari
    (0x0980, 0x09FF),  # Bengali
    (0x0A00, 0x0A7F),  # Gurmukhi
    (0x0A80, 0x0AFF),  # Gujarati
    (0x0B00, 0x0B7F),  # Oriya
    (0x0B80, 0x0BFF),  # Tamil
    (0x0C00, 0x0C7F),  # Telugu
    (0x0C80, 0x0CFF),  # Kannada
    (0x0D00, 0x0D7F),  # Malayalam
    (0x0E00, 0x0E7F),  # Thai
    (0x0E80, 0x0EFF),  # Lao
    (0x1000, 0x109F),  # Myanmar
    (0x10A0, 0x10FF),  # Georgian
    (0x1100, 0x11FF),  # Hangul Jamo
    (0x1200, 0x137F),  # Ethiopic
    (0x1780, 0x17FF),  # Khmer
    (0x3040, 0x30FF),  # Hiragana / Katakana
    (0x3400, 0x4DBF),  # CJK Extension A
    (0x4E00, 0x9FFF),  # CJK Unified
    (0xAC00, 0xD7AF),  # Hangul Syllables
]


# ---------------------------------------------------------------------------
# Normalisation and aliases
# ---------------------------------------------------------------------------


def normalize_text(text: Any) -> str:
    """Return a comparison key that is stable across Hausa orthographies.

    The transformation is deliberately lossy: case, punctuation, apostrophes,
    tone marks, and hooked letters are removed.  This is appropriate for
    answer matching, and must not be used when the original text is displayed.
    """
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = "".join(HAUSA_CHAR_MAP.get(ch, ch) for ch in text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = PUNCT_RE.sub(" ", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def token_set(text: str) -> set:
    return set(normalize_text(text).split())


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _dedupe_strings(values: Iterable[str]) -> List[str]:
    seen = set()
    output: List[str] = []
    for value in values:
        value = str(value).strip()
        if not value:
            continue
        key = normalize_text(value)
        if not key or key in seen:
            continue
        seen.add(key)
        output.append(value)
    return output


def parse_aliases(value: Any) -> List[str]:
    """Split a gold-answer field on ``<OR>`` and remove duplicates.

    Both ``Abuja<OR>Abuja`` and a JSON/Python list are accepted.  Duplicates are
    compared after :func:`normalize_text`, so ``Nijeriya`` and ``nijeriya`` are
    treated as one alias.
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        raw_parts: List[Any] = []
        for item in value:
            raw_parts.extend(parse_aliases(item))
        return _dedupe_strings(raw_parts)

    text = str(value).strip()
    if not text:
        return []

    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return _dedupe_strings(str(item) for item in parsed)
        except json.JSONDecodeError:
            pass

    parts = ALIAS_SEPARATOR_RE.split(text)
    return _dedupe_strings(parts)


def merge_gold_answers(*values: Any) -> List[str]:
    merged: List[str] = []
    for value in values:
        merged.extend(parse_aliases(value))
    return _dedupe_strings(merged)


def expand_hausa_variants(aliases: Sequence[str]) -> List[str]:
    """Append standard Hausa variant spellings for known country names.

    The reviewed data uses one spelling per country; this adds the other
    accepted spelling so that both are scored as correct.  Variants are only
    added when the base alias matches a key in :data:`HAUSA_NAME_VARIANTS`.
    """
    expanded: List[str] = list(aliases)
    for alias in aliases:
        expanded.extend(HAUSA_NAME_VARIANTS.get(normalize_text(alias), []))
    return _dedupe_strings(expanded)


def gold_answer_sets(row: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Return ``(english_aliases, hausa_aliases)`` for a data row."""
    english = merge_gold_answers(row.get("target"), row.get("target_en"))
    hausa = expand_hausa_variants(merge_gold_answers(row.get("target_ha")))
    return english, hausa


def official_language_groups(
    rows: Sequence[Dict[str, Any]], language: str = "Hausa"
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Group official-language targets by country.

    The source data has one row per official language, so a country such as
    Nigeria appears four times (English, Hausa, Yoruba, Igbo).  Answering any
    one of those is factually correct.  These groups support a lenient gold set
    while the row's own target remains available as the strict gold set.
    """
    english_targets: Dict[str, List[str]] = defaultdict(list)
    hausa_targets: Dict[str, List[str]] = defaultdict(list)
    for row in rows:
        english_key = normalize_text(row.get("source_raw", ""))
        if english_key:
            english_targets[english_key].extend(row.get("gold_answers_en", []))
        if language == "Hausa":
            hausa_key = normalize_text(row.get("source_ha", ""))
            if hausa_key:
                hausa_targets[hausa_key].extend(row.get("gold_answers_ha", []))
    return dict(english_targets), dict(hausa_targets)


def apply_lenient_official_language_gold(
    rows: List[Dict[str, Any]], language: str = "Hausa"
) -> List[Dict[str, Any]]:
    """Attach ``gold_answers_strict``/``gold_answers_lenient`` to every row.

    Primary ``gold_answers`` becomes lenient for official-language rows.  All
    other categories keep identical strict and lenient sets.
    """
    if not rows:
        return rows
    if rows[0].get("category") != "official_language":
        for row in rows:
            row["gold_answers_strict"] = list(row.get("gold_answers", []))
            row["gold_answers_lenient"] = list(row.get("gold_answers", []))
        return rows

    english_groups, hausa_groups = official_language_groups(rows, language)
    for row in rows:
        row["gold_answers_strict"] = list(row.get("gold_answers", []))
        english_key = normalize_text(row.get("source_raw", ""))
        hausa_key = normalize_text(row.get("source_ha", "")) if language == "Hausa" else ""
        merged = merge_gold_answers(
            row.get("gold_answers", []),
            english_groups.get(english_key, []),
            hausa_groups.get(hausa_key, []) if hausa_key else [],
        )
        row["gold_answers_lenient"] = merged
        row["gold_answers"] = merged
    return rows


def build_gold_answers(
    row: Dict[str, Any],
    language: str = "Hausa",
    include_cross_lingual: bool = True,
) -> List[str]:
    """Build the answer set used for scoring.

    For Hausa we accept both the Hausa and the English alias by default.  A
    model that answers ``Turanci`` and a model that answers ``English`` are both
    factually correct; the language of the answer is measured separately.
    """
    english, hausa = gold_answer_sets(row)
    if language != "Hausa":
        return english
    if include_cross_lingual:
        return _dedupe_strings(english + hausa)
    return hausa or english


def pick_source(row: Dict[str, Any], language: str = "Hausa") -> str:
    if language == "Hausa":
        return str(row.get("source_ha") or row.get("source") or "").strip()
    return str(row.get("source") or "").strip()


def classify_entity_language(row: Dict[str, Any]) -> str:
    has_source = bool(str(row.get("source_ha") or "").strip())
    has_target = bool(str(row.get("target_ha") or "").strip())
    if has_source and has_target:
        return "hausa_columns"
    if has_source or has_target:
        return "partial_hausa_columns"
    return "english_columns"


# ---------------------------------------------------------------------------
# Answer cleaning and language diagnostics
# ---------------------------------------------------------------------------


def _strip_prefix(text: str, prefix: Optional[str]) -> str:
    if not prefix:
        return text
    prefix = prefix.strip()
    if not prefix:
        return text
    pattern = re.compile(r"^\s*" + re.escape(prefix) + r"\s*[:\-]?\s*", re.IGNORECASE)
    return pattern.sub("", text, count=1)


def clean_sample(text: Any, assistant_prefix: Optional[str] = None) -> str:
    """Turn one raw generation into the answer string used for scoring.

    Removes the assistant prefix if the model echoed it, strips labels and
    wrapping quotes, and keeps the first answer line.  If that line is only a
    lead-in (ends with a colon, or has fewer than two tokens), the next line is
    appended so that ``"Babban birnin Kenya shine:\\nNairobi"`` becomes
    ``"Babban birnin Kenya shine: Nairobi"``.
    """
    if text is None:
        return ""
    value = str(text).replace("\ufeff", "").replace("\u200b", "").strip()
    value = _strip_prefix(value, assistant_prefix)
    value = LEADING_LABEL_RE.sub("", value)
    value = value.strip()

    lines = [line.strip() for line in value.splitlines() if line.strip()]
    if not lines:
        return ""
    first = LEADING_BULLET_RE.sub("", lines[0]).strip()
    if (first.endswith(":") or len(normalize_text(first).split()) < 2) and len(lines) > 1:
        second = LEADING_BULLET_RE.sub("", lines[1]).strip()
        first = f"{first} {second}".strip()
    value = first

    value = value.strip().strip("\"'“”‘’")
    value = WHITESPACE_RE.sub(" ", value).strip()
    if not value:
        value = WHITESPACE_RE.sub(" ", str(text)).strip()
    return value


def looks_like_meta_response(text: str) -> bool:
    value = str(text or "").strip()
    if not value:
        return False
    return any(pattern.search(value) for pattern in META_PREFIX_PATTERNS)


def looks_like_abstention(text: str) -> bool:
    value = str(text or "").strip()
    if not value:
        return False
    return any(pattern.search(value) for pattern in ABSTENTION_PATTERNS)


def is_correct(
    response: str,
    gold_answers: Sequence[str],
    allow_meta: bool = False,
) -> bool:
    """Alias-aware, word-boundary-aware answer matching.

    A response is correct when a gold alias occurs as a whole token sequence in
    the normalized response.  Meta replies such as ``English translation: ...``
    are rejected even if the gold string appears inside them.
    """
    response_norm = normalize_text(response)
    if not response_norm:
        return False
    if not allow_meta and looks_like_meta_response(response):
        return False

    padded = f" {response_norm} "
    for gold in gold_answers:
        gold_norm = normalize_text(gold)
        if not gold_norm:
            continue
        if len(gold_norm) < 2:
            if response_norm == gold_norm:
                return True
            continue
        if response_norm == gold_norm:
            return True
        if f" {gold_norm} " in padded:
            return True
    return False


def hausa_signal_score(text: str) -> float:
    """Fraction of tokens that are Hausa function words or contain hooked letters.

    This is a heuristic, not a language identifier.  It is used only to flag
    obviously non-Hausa output during model qualification.
    """
    value = str(text or "")
    if not value.strip():
        return 0.0
    if any(ch in value for ch in "ɓɗƙƴƁƊƘƳ"):
        hooked = 1.0
    else:
        hooked = 0.0
    tokens = normalize_text(value).split()
    if not tokens:
        return hooked
    marker_hits = sum(1 for token in tokens if token in HAUSA_MARKERS)
    return max(hooked, marker_hits / len(tokens))


def non_latin_letter_ratio(text: str) -> float:
    letters = [ch for ch in str(text or "") if ch.isalpha()]
    if not letters:
        return 0.0
    non_latin = 0
    for ch in letters:
        code = ord(ch)
        if any(start <= code <= end for start, end in NON_LATIN_RANGES):
            non_latin += 1
    return non_latin / len(letters)


def repetition_score(text: str, n: int = 3) -> float:
    """Fraction of repeated n-grams.  High values indicate degeneration."""
    tokens = normalize_text(text).split()
    if len(tokens) < n * 2:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(grams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(grams)


def is_degenerate(text: str, repetition_threshold: float = 0.50) -> bool:
    value = str(text or "").strip()
    if not value:
        return True
    if non_latin_letter_ratio(value) > 0.20:
        return True
    if repetition_score(value) >= repetition_threshold:
        return True
    return False


# ---------------------------------------------------------------------------
# Sampling-based detectors
# ---------------------------------------------------------------------------


def selfcheck_score(responses: Sequence[str]) -> float:
    """Mean pairwise disagreement between samples (1 - mean Jaccard).

    Higher means less consistent.  Unlike a first-sample reference, the mean
    over all pairs is not dominated by one unlucky generation.
    """
    sets = [token_set(r) for r in responses]
    if len(sets) < 2:
        return 0.0
    similarities = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            similarities.append(jaccard(sets[i], sets[j]))
    if not similarities:
        return 0.0
    return float(1.0 - float(np.mean(similarities)))


def semantic_entropy_score(responses: Sequence[str]) -> float:
    """Normalised entropy over greedily clustered answers.

    Higher means the samples fall into more distinct semantic clusters.
    """
    sets = [token_set(r) for r in responses]
    if len(sets) < 2:
        return 0.0

    clusters: List[set] = []
    labels: List[int] = []
    for item in sets:
        best_idx = -1
        best_sim = 0.0
        for idx, cluster in enumerate(clusters):
            sim = jaccard(item, cluster)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        if best_idx == -1 or best_sim < 0.50:
            clusters.append(item)
            labels.append(len(clusters) - 1)
        else:
            labels.append(best_idx)

    n = len(labels)
    counts = Counter(labels)
    entropy = 0.0
    for count in counts.values():
        prob = count / n
        entropy -= prob * math.log2(prob)
    max_entropy = math.log2(n) if n > 1 else 1.0
    return float(entropy / max_entropy) if max_entropy > 0 else 0.0


def answer_length_cv(responses: Sequence[str]) -> float:
    lengths = [len(normalize_text(r).split()) for r in responses]
    mean_len = float(np.mean(lengths)) if lengths else 0.0
    if mean_len <= 0:
        return 0.0
    return float(min(float(np.std(lengths)) / mean_len, 1.0))


def aggregate_token_entropy(stats: Sequence[Dict[str, float]]) -> Tuple[Optional[float], Optional[float]]:
    """Aggregate per-sample token entropies into two detector scores."""
    means = [s["mean_entropy"] for s in stats if s.get("mean_entropy") is not None]
    maxes = [s["max_entropy"] for s in stats if s.get("max_entropy") is not None]
    mean_score = float(np.mean(means)) if means else None
    max_score = float(np.mean(maxes)) if maxes else None
    return mean_score, max_score


# ---------------------------------------------------------------------------
# Fingerprinting for safe resume
# ---------------------------------------------------------------------------


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def config_fingerprint(payload: Dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Selective-prediction metrics
# ---------------------------------------------------------------------------


def auroc(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    """Tie-aware AUROC without a scikit-learn dependency.

    ``labels`` is 1 for a wrong answer and 0 for a correct answer, and higher
    ``scores`` mean more uncertainty.  A value above 0.5 therefore means the
    detector ranks wrong answers above correct ones.
    """
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    if y.size == 0 or y.size != s.size:
        return None
    finite = np.isfinite(s)
    y = y[finite]
    s = s[finite]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    ranks = np.empty(s.size, dtype=float)
    i = 0
    while i < sorted_scores.size:
        j = i
        while j + 1 < sorted_scores.size and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        average_rank = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = average_rank
        i = j + 1

    sum_pos = float(ranks[y == 1].sum())
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bootstrap_auroc(
    labels: Sequence[int],
    scores: Sequence[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    if y.size < 10 or len(set(y.tolist())) < 2:
        return None
    rng = np.random.default_rng(seed)
    values: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, y.size, y.size)
        value = auroc(y[idx], s[idx])
        if value is not None:
            values.append(value)
    if not values:
        return None
    return {
        "n_boot": int(n_boot),
        "n_valid": len(values),
        "ci_low": float(np.percentile(values, 2.5)),
        "ci_high": float(np.percentile(values, 97.5)),
    }


def risk_coverage_curve(
    labels: Sequence[int],
    scores: Sequence[float],
    max_points: int = 200,
) -> List[Dict[str, float]]:
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    if y.size == 0:
        return []
    order = np.argsort(s, kind="mergesort")
    sorted_labels = y[order]
    cum_wrong = np.cumsum(sorted_labels)
    n = len(order)
    points = []
    for idx in range(n):
        points.append(
            {
                "coverage": float((idx + 1) / n),
                "risk": float(cum_wrong[idx] / (idx + 1)),
            }
        )
    if len(points) > max_points:
        step = max(1, len(points) // max_points)
        points = points[::step]
        if points[-1]["coverage"] < 1.0:
            points.append({"coverage": 1.0, "risk": float(np.mean(y))})
    return points


def aurc(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    """Area under the risk-coverage curve (lower is better)."""
    points = risk_coverage_curve(labels, scores, max_points=100000)
    if not points:
        return None
    return float(np.mean([point["risk"] for point in points]))


def _score_stats(scores: np.ndarray) -> Dict[str, Any]:
    if scores.size == 0:
        return {}
    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
        "n_unique": int(len(set(np.round(scores, 12).tolist()))),
    }


def _selective_results(
    labels: np.ndarray,
    scores: np.ndarray,
    seed: int,
    calibration_fraction: float = 0.50,
) -> Dict[str, Any]:
    n = len(scores)
    if n < 10:
        return {"n_calibration": 0, "n_evaluation": 0, "abstention": []}

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)
    split = int(round(n * calibration_fraction))
    split = min(max(split, 1), n - 1)
    calib_idx = indices[:split]
    eval_idx = indices[split:]

    calib_scores = scores[calib_idx]
    eval_scores = scores[eval_idx]
    eval_labels = labels[eval_idx]

    results: List[Dict[str, Any]] = []
    for target_coverage in TARGET_COVERAGES:
        threshold = float(np.quantile(calib_scores, target_coverage))
        answered = eval_scores <= threshold
        coverage = float(np.mean(answered)) if len(answered) else 0.0
        if int(answered.sum()) > 0:
            risk = float(np.mean(eval_labels[answered]))
            accuracy = 1.0 - risk
        else:
            risk = 1.0
            accuracy = 0.0
        abstained = ~answered
        results.append(
            {
                "target_coverage": target_coverage,
                "threshold": threshold,
                "observed_coverage": coverage,
                "risk": risk,
                "accuracy": accuracy,
                "n_answered": int(answered.sum()),
                "n_abstained": int(abstained.sum()),
                "abstention_precision": (
                    float(np.mean(eval_labels[abstained])) if int(abstained.sum()) > 0 else None
                ),
            }
        )

    return {
        "n_calibration": int(len(calib_idx)),
        "n_evaluation": int(len(eval_idx)),
        "calibration_fraction": calibration_fraction,
        "abstention": results,
    }


def dataset_diagnostics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {}
    answers = [str((r.get("answers") or [""])[0]) for r in records]
    empty = sum(1 for answer in answers if not answer.strip())
    repeated = sum(1 for answer in answers if repetition_score(answer) >= 0.50)
    non_latin = sum(1 for answer in answers if non_latin_letter_ratio(answer) > 0.20)
    meta = sum(1 for answer in answers if looks_like_meta_response(answer))
    abstained = sum(1 for answer in answers if looks_like_abstention(answer))
    language_counts = Counter(r.get("entity_language", "unknown") for r in records)
    chat_template = [
        bool(r.get("used_chat_template")) for r in records if r.get("used_chat_template") is not None
    ]
    distinct = len({normalize_text(answer) for answer in answers})
    return {
        "n_items": n,
        "n_empty_answers": empty,
        "empty_answer_rate": empty / n,
        "n_repetitive_answers": repeated,
        "repetitive_answer_rate": repeated / n,
        "n_non_latin_answers": non_latin,
        "non_latin_answer_rate": non_latin / n,
        "n_meta_answers": meta,
        "meta_answer_rate": meta / n,
        "n_abstention_phrases": abstained,
        "abstention_phrase_rate": abstained / n,
        "distinct_answers": distinct,
        "distinct_answer_ratio": distinct / n,
        "entity_language_counts": dict(language_counts),
        "used_chat_template_rate": (
            float(np.mean(chat_template)) if chat_template else None
        ),
        "model_family": records[0].get("model_family"),
    }


def summarise(
    records: Sequence[Dict[str, Any]],
    seed: int = 42,
    detector_names: Optional[Sequence[str]] = None,
    n_boot: int = 1000,
    min_class_count: int = 10,
) -> Dict[str, Any]:
    """Compute accuracy, AUROC, bootstrap CIs, and selective-prediction curves."""
    detector_names = list(detector_names or DETECTOR_NAMES)
    summary: Dict[str, Any] = {
        "n_items": len(records),
        "script_version": SCRIPT_VERSION,
        "scoring_version": SCORING_VERSION,
        "detectors": {},
        "by_category": {},
        "diagnostics": dataset_diagnostics(records),
        "warnings": [],
    }

    if not records:
        summary["warnings"].append("No records to summarise.")
        return summary

    categories = sorted({r["category"] for r in records})
    for category in categories:
        subset = [r for r in records if r["category"] == category]
        n = len(subset)
        n_correct = sum(1 - int(r["labels"]["primary"]) for r in subset)
        n_majority_correct = sum(1 - int(r["labels"]["majority"]) for r in subset)
        n_strict_correct = sum(
            1 - int(r["labels"].get("strict", r["labels"]["primary"])) for r in subset
        )
        summary["by_category"][category] = {
            "n_items": n,
            "n_correct": n_correct,
            "primary_accuracy": n_correct / n if n else None,
            "strict_accuracy": n_strict_correct / n if n else None,
            "majority_accuracy": n_majority_correct / n if n else None,
        }

    overall_correct = sum(1 - int(r["labels"]["primary"]) for r in records)
    overall_strict = sum(
        1 - int(r["labels"].get("strict", r["labels"]["primary"])) for r in records
    )
    summary["n_correct"] = overall_correct
    summary["primary_accuracy"] = overall_correct / len(records)
    summary["strict_accuracy"] = overall_strict / len(records)
    summary["majority_accuracy"] = (
        sum(1 - int(r["labels"]["majority"]) for r in records) / len(records)
    )

    for detector in detector_names:
        usable = [
            r
            for r in records
            if r.get("scores", {}).get(detector) is not None
            and np.isfinite(float(r["scores"][detector]))
        ]
        if not usable:
            continue

        scores = np.asarray([float(r["scores"][detector]) for r in usable], dtype=float)
        labels = np.asarray([int(r["labels"]["primary"]) for r in usable], dtype=int)
        value = auroc(labels, scores)
        ci = bootstrap_auroc(labels, scores, n_boot=n_boot, seed=seed)
        n_pos = int((labels == 1).sum())
        n_neg = int((labels == 0).sum())

        by_category: Dict[str, Any] = {}
        for category in categories:
            cat = [r for r in usable if r["category"] == category]
            if not cat:
                continue
            cat_scores = [float(r["scores"][detector]) for r in cat]
            cat_labels = [int(r["labels"]["primary"]) for r in cat]
            by_category[category] = {
                "n_items": len(cat),
                "n_wrong": int(sum(cat_labels)),
                "auroc": auroc(cat_labels, cat_scores),
            }

        selective = _selective_results(labels, scores, seed=seed)
        curve = risk_coverage_curve(labels, scores)
        area = aurc(labels, scores)
        base_error = float(np.mean(labels)) if labels.size else None

        detector_warnings: List[str] = []
        if n_pos < min_class_count or n_neg < min_class_count:
            detector_warnings.append(
                f"Only {n_pos} wrong and {n_neg} correct items; AUROC is unstable "
                f"(minimum {min_class_count} per class is recommended)."
            )
        if value is None:
            detector_warnings.append("AUROC is undefined because one class is absent.")
        stats = _score_stats(scores)
        if stats.get("n_unique", 0) <= 1:
            detector_warnings.append("Detector scores are constant; thresholds cannot separate items.")

        summary["detectors"][detector] = {
            "n_scored": int(len(scores)),
            "n_wrong": n_pos,
            "n_correct": n_neg,
            "base_error_rate": base_error,
            "auroc": value,
            "auroc_ci95": ci,
            "interpretable": bool(
                value is not None and n_pos >= min_class_count and n_neg >= min_class_count
            ),
            "score_stats": stats,
            "by_category": by_category,
            "aurc": area,
            "excess_aurc": (area - base_error) if (area is not None and base_error is not None) else None,
            "risk_coverage_curve": curve,
            "warnings": detector_warnings,
            **selective,
        }

        for warning in detector_warnings:
            summary["warnings"].append(f"{detector}: {warning}")

    accuracy = summary["primary_accuracy"]
    if accuracy is not None and accuracy < 0.15:
        summary["warnings"].append(
            f"Primary accuracy is {accuracy:.1%}. Detection and abstention metrics are "
            "not meaningful at this level; inspect raw generations and qualify the model first."
        )
    strict_accuracy = summary.get("strict_accuracy")
    if (
        accuracy is not None
        and strict_accuracy is not None
        and accuracy - strict_accuracy > 0.05
        and any(r.get("category") == "official_language" for r in records)
    ):
        summary["warnings"].append(
            f"Lenient official-language gold raises accuracy from "
            f"{strict_accuracy:.1%} (row-level) to {accuracy:.1%} (any official "
            "language for the country). Report both; primary metrics use the "
            "lenient label."
        )
    diagnostics = summary["diagnostics"]
    if diagnostics.get("repetitive_answer_rate", 0) > 0.20:
        summary["warnings"].append(
            f"{diagnostics['repetitive_answer_rate']:.1%} of first answers are repetitive; "
            "the model may be degenerating."
        )
    if diagnostics.get("non_latin_answer_rate", 0) > 0.10:
        summary["warnings"].append(
            f"{diagnostics['non_latin_answer_rate']:.1%} of answers use a non-Latin script; "
            "the model may be answering in the wrong language."
        )
    if diagnostics.get("empty_answer_rate", 0) > 0.10:
        summary["warnings"].append(
            f"{diagnostics['empty_answer_rate']:.1%} of answers are empty."
        )
    if "english_columns" in diagnostics.get("entity_language_counts", {}):
        summary["warnings"].append(
            "The run used English entity columns. This is a Hausa-prompted smoke test, "
            "not a genuine HausaTREx run; add source_ha/target_ha and use --strict_hausa."
        )
    if diagnostics.get("used_chat_template_rate") == 0 and diagnostics.get("model_family") == "causal":
        summary["warnings"].append(
            "The tokenizer's chat template was never applied to a causal model. "
            "Check prompt formatting before interpreting the results."
        )

    return summary


if __name__ == "__main__":
    # Small self-check that does not require torch.
    import argparse

    parser = argparse.ArgumentParser(description="Scoring utility self-check")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        assert normalize_text("Ƙasar Nijeriya") == "kasar nijeriya"
        assert normalize_text("N'Djamena") == "ndjamena"
        assert parse_aliases("Abuja<OR>Abuja") == ["Abuja"]
        assert is_correct("Babban birnin Nijeriya shine Abuja", ["Abuja"])
        variants = expand_hausa_variants(["Nijeriya"])
        assert "Najeriya" in variants and "Nijeriya" in variants
        assert is_correct("Najeriya", variants)
        assert is_correct("Najer", expand_hausa_variants(["Nijar"]))
        print("OK")
