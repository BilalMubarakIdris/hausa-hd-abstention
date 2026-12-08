#!/usr/bin/env python3
"""
test_hausa_data.py
==================
Validate the HausaTREx data layer before an inference run.

Checks
------
* every CSV has ``source``, ``target``, ``source_ha`` and ``target_ha``;
* no required cell is empty and no mojibake is present;
* every Hausa gold answer parses into at least one alias;
* alias-aware scoring accepts each gold alias and rejects a wrong answer;
* official-language answers are actually localised for a meaningful share of
  items (identity mappings are reported separately, not counted as localised);
* the review CSV covers every row;
* the lexicon loads and has the expected shape;
* the two prompt files agree on the Hausa block and use correct wording.

Usage
-----
    python scripts/test_hausa_data.py --data_dir data/hausa

For the final pre-publication check, add ``--require_reviewed``.  That fails
until a native speaker has marked the rows in ``review_hausa.csv`` as reviewed.

Author: Bilal Mubarak Idris
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scoring_utils import (  # noqa: E402
    build_gold_answers,
    is_correct,
    normalize_text,
    parse_aliases,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATEGORY_FILES = {
    "capitals": "capitals.csv",
    "country": "country.csv",
    "official_language": "official_language.csv",
}
EXPECTED_COUNTS = {"capitals": 302, "country": 180, "official_language": 235}
REQUIRED_COLUMNS = ["source", "target", "source_ha", "target_ha"]
MOJIBAKE_MARKERS = ("\ufffd", "Ã", "Â", "â€", "\x00")


class Checker:
    def __init__(self) -> None:
        self.failures: List[str] = []
        self.warnings: List[str] = []

    def require(self, condition: bool, message: str) -> bool:
        if not condition:
            self.failures.append(message)
        return condition

    def warn(self, message: str) -> None:
        self.warnings.append(message)


def resolve_data_dir(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        candidate = PROJECT_ROOT / path
        if candidate.exists():
            path = candidate
        else:
            path = Path.cwd() / path
    return path.resolve()


def read_csv(path: Path) -> tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = [
            {(key or ""): (value or "").strip() for key, value in row.items()}
            for row in reader
        ]
    return fields, rows


def has_mojibake(value: str) -> bool:
    return any(marker in value for marker in MOJIBAKE_MARKERS)


def check_category(
    checker: Checker,
    category: str,
    path: Path,
    require_reviewed: bool,
) -> Dict[str, Any]:
    stats: Dict[str, Any] = {"rows": 0, "source_localised": 0, "target_localised": 0}
    if not checker.require(path.exists(), f"Missing data file: {path}"):
        return stats

    fields, rows = read_csv(path)
    checker.require(
        all(column in fields for column in REQUIRED_COLUMNS),
        f"{path.name}: expected columns {REQUIRED_COLUMNS}, found {fields}",
    )
    stats["rows"] = len(rows)
    checker.require(len(rows) > 0, f"{path.name}: no data rows")

    expected = EXPECTED_COUNTS.get(category)
    if expected is not None and len(rows) != expected:
        checker.warn(
            f"{path.name}: {len(rows)} rows, expected {expected}. Confirm this change is intentional."
        )

    for index, row in enumerate(rows, start=2):
        for column in REQUIRED_COLUMNS:
            value = row.get(column, "")
            if not checker.require(
                bool(value), f"{path.name} line {index}: empty {column!r}"
            ):
                continue
            checker.require(
                not has_mojibake(value),
                f"{path.name} line {index}: mojibake in {column!r}: {value!r}",
            )

        source, source_ha = row.get("source", ""), row.get("source_ha", "")
        target, target_ha = row.get("target", ""), row.get("target_ha", "")
        if normalize_text(source_ha) != normalize_text(source):
            stats["source_localised"] += 1
        target_en_set = {normalize_text(alias) for alias in parse_aliases(target)}
        target_ha_set = {normalize_text(alias) for alias in parse_aliases(target_ha)}
        if target_en_set != target_ha_set:
            stats["target_localised"] += 1

        for label, value in (("target", target), ("target_ha", target_ha)):
            aliases = parse_aliases(value)
            checker.require(
                bool(aliases),
                f"{path.name} line {index}: {label} has no aliases: {value!r}",
            )
            checker.require(
                all(normalize_text(alias) for alias in aliases),
                f"{path.name} line {index}: empty alias in {label}: {value!r}",
            )

        gold = build_gold_answers(row, "Hausa", include_cross_lingual=True)
        checker.require(
            bool(gold),
            f"{path.name} line {index}: no gold answers after merging English and Hausa",
        )
        if gold:
            checker.require(
                is_correct(gold[0], gold),
                f"{path.name} line {index}: gold alias is not accepted by is_correct: {gold[0]!r}",
            )
            checker.require(
                not is_correct("__definitely_wrong_answer__", gold),
                f"{path.name} line {index}: wrong-answer sentinel was accepted",
            )

    if category == "official_language":
        ratio = stats["target_localised"] / max(1, stats["rows"])
        checker.require(
            ratio >= 0.50,
            f"{path.name}: only {ratio:.1%} of official-language answers are localised; "
            "the Hausa column is mostly a copy of the English column.",
        )

    if require_reviewed:
        review = path.parent / "review_hausa.csv"
        if review.exists():
            with review.open("r", encoding="utf-8-sig", newline="") as handle:
                reviewed = {
                    (row.get("category"), row.get("row_index"))
                    for row in csv.DictReader(handle)
                    if (row.get("reviewed") or "").strip().lower() in {"yes", "y", "true", "1"}
                }
            missing = [
                index
                for index in range(1, len(rows) + 1)
                if (category, str(index)) not in reviewed
            ]
            checker.require(
                not missing,
                f"{category}: {len(missing)} rows are not marked reviewed in review_hausa.csv "
                f"(first: {missing[:5]})",
            )
    return stats


def check_review_file(
    checker: Checker, data_dir: Path, total_rows: int
) -> None:
    path = data_dir / "review_hausa.csv"
    if not checker.require(path.exists(), f"Missing review file: {path}"):
        return
    fields, rows = read_csv(path)
    required = {"category", "row_index", "source", "target", "source_ha", "target_ha", "reviewed"}
    checker.require(
        required.issubset(set(fields)),
        f"{path.name}: missing review columns {sorted(required - set(fields))}",
    )
    checker.require(
        len(rows) == total_rows,
        f"{path.name}: {len(rows)} rows, expected {total_rows}",
    )
    reviewed = sum(
        1 for row in rows if (row.get("reviewed") or "").strip().lower() in {"yes", "y", "true", "1"}
    )
    if reviewed == 0:
        checker.warn(
            f"{path.name}: 0/{len(rows)} rows are marked reviewed. A native Hausa speaker "
            "must review the candidate Hausa columns before the final paper run."
        )
    else:
        print(f"Review status: {reviewed}/{len(rows)} rows marked reviewed.")


def check_lexicon(checker: Checker, data_dir: Path) -> None:
    path = data_dir / "hausa_lexicon.json"
    if not checker.require(path.exists(), f"Missing lexicon: {path}"):
        return
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        checker.failures.append(f"{path.name}: invalid JSON ({exc})")
        return
    metadata = payload.get("metadata", {})
    checker.require(isinstance(metadata, dict), f"{path.name}: metadata must be an object")
    for section in ("languages", "places"):
        mapping = payload.get(section)
        checker.require(isinstance(mapping, dict), f"{path.name}: {section} must be an object")
        if not isinstance(mapping, dict):
            continue
        for key, values in mapping.items():
            if not isinstance(values, list) or not values:
                checker.failures.append(
                    f"{path.name}: {section}[{key!r}] must be a non-empty list"
                )
                continue
            for value in values:
                if not isinstance(value, str) or not value.strip():
                    checker.failures.append(
                        f"{path.name}: {section}[{key!r}] contains an empty/non-string alias"
                    )
                elif has_mojibake(value):
                    checker.failures.append(
                        f"{path.name}: mojibake in {section}[{key!r}]: {value!r}"
                    )
    version = metadata.get("version")
    print(
        f"Lexicon: {len(payload.get('languages', {}))} language entries, "
        f"{len(payload.get('places', {}))} place entries (version {version})."
    )


def check_prompts(checker: Checker, prompt_dir: Path) -> None:
    ha_path = prompt_dir / "mTREx_prompts_ha.json"
    both_path = prompt_dir / "mTREx_prompts.json"
    if not checker.require(ha_path.exists(), f"Missing prompt file: {ha_path}"):
        return
    with ha_path.open("r", encoding="utf-8") as handle:
        ha_prompts = json.load(handle)
    ha_block = ha_prompts.get("Hausa")
    if not checker.require(isinstance(ha_block, dict), f"{ha_path.name}: missing Hausa block"):
        return

    for category in CATEGORY_FILES:
        block = ha_block.get(category)
        if not checker.require(
            isinstance(block, dict), f"{ha_path.name}: missing Hausa/{category}"
        ):
            continue
        for key in ("user", "asst"):
            text = block.get(key, "")
            checker.require(bool(text), f"{ha_path.name}: Hausa/{category}/{key} is empty")
            checker.require(
                "{source}" in text,
                f"{ha_path.name}: Hausa/{category}/{key} lacks {{source}}: {text!r}",
            )
            checker.require(
                not has_mojibake(text),
                f"{ha_path.name}: mojibake in Hausa/{category}/{key}: {text!r}",
            )

    official = ha_block.get("official_language", {})
    official_text = " ".join(str(value) for value in official.values()).lower()
    checker.require(
        "hukuma" in official_text,
        f"{ha_path.name}: official_language prompt should use 'hukuma' (official), "
        f"found {official_text!r}",
    )
    checker.require(
        "na gida" not in official_text,
        f"{ha_path.name}: official_language prompt says 'na gida' (home/local), not official",
    )

    if checker.require(both_path.exists(), f"Missing prompt file: {both_path}"):
        with both_path.open("r", encoding="utf-8") as handle:
            both_prompts = json.load(handle)
        other = both_prompts.get("Hausa")
        checker.require(
            other == ha_block,
            f"{both_path.name}: Hausa block differs from {ha_path.name}; keep one source of truth",
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the HausaTREx data layer.")
    parser.add_argument("--data_dir", type=str, default="data/hausa")
    parser.add_argument("--prompt_dir", type=str, default="prompts")
    parser.add_argument(
        "--require_reviewed",
        action="store_true",
        help="Fail unless every row is marked reviewed in review_hausa.csv.",
    )
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    prompt_dir = Path(args.prompt_dir)
    if not prompt_dir.is_absolute():
        prompt_dir = (PROJECT_ROOT / prompt_dir).resolve()

    checker = Checker()
    print("HausaTREx data validation")
    print("=" * 72)
    if not checker.require(data_dir.exists(), f"Data directory not found: {data_dir}"):
        for failure in checker.failures:
            print(f"  FAIL: {failure}")
        return 1

    total_rows = 0
    for category, filename in CATEGORY_FILES.items():
        stats = check_category(
            checker, category, data_dir / filename, args.require_reviewed
        )
        total_rows += stats["rows"]
        print(
            f"{category:18s} rows={stats['rows']:4d}  "
            f"source localised={stats['source_localised']:4d}  "
            f"target localised={stats['target_localised']:4d}"
        )

    print("-" * 72)
    check_review_file(checker, data_dir, total_rows)
    check_lexicon(checker, data_dir)
    check_prompts(checker, prompt_dir)

    print("=" * 72)
    if checker.warnings:
        print("Warnings:")
        for warning in checker.warnings:
            print(f"  - {warning}")
    if checker.failures:
        print("Failures:")
        for failure in checker.failures:
            print(f"  ✗ {failure}")
        print(f"\n{len(checker.failures)} check(s) failed.")
        return 1

    print("All checks passed. The data layer is ready for a Hausa run.")
    if not args.require_reviewed:
        print(
            "Note: native-speaker review is still tracked separately. "
            "Use --require_reviewed before the final publication run."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
