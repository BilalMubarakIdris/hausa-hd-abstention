#!/usr/bin/env python3
"""
add_hausa_columns.py
====================
Add ``source_ha`` and ``target_ha`` columns to the HausaTREx CSVs.

The script follows the mTREx convention used in the paper:

* the question template is Hausa;
* proper nouns (countries, cities, regions) are preserved in their source
  orthography, but established Hausa forms are added as aliases;
* common-noun answers, especially official languages, are localised into Hausa
  where the lexicon has a term;
* the English form remains in ``target`` and is accepted as a cross-lingual
  alias by the scoring code.

It is deliberately conservative.  If a name is not in the lexicon, the original
form is preserved and the item is flagged for native-speaker review.  Nothing is
invented silently.

Typical workflow
----------------
1. Build or refresh the columns and the review file::

       python scripts/add_hausa_columns.py

2. Open ``data/hausa/review_hausa.csv`` in Excel, check every row, and correct
   ``source_ha`` / ``target_ha`` where needed.  Save as UTF-8 CSV.

3. Apply the reviewed values to the data files::

       python scripts/add_hausa_columns.py --apply_review data/hausa/review_hausa.csv

4. Verify with::

       python scripts/test_hausa_data.py --data_dir data/hausa

Author: Bilal Mubarak Idris
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scoring_utils import normalize_text, parse_aliases  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATEGORY_FILES = {
    "capitals": "capitals.csv",
    "country": "country.csv",
    "official_language": "official_language.csv",
}
NEW_COLUMNS = ["source_ha", "target_ha"]


def load_lexicon(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise SystemExit(f"{path} must contain a JSON object.")
    return payload


def build_lookup(mapping: Dict[str, Sequence[str]]) -> Dict[str, List[str]]:
    lookup: Dict[str, List[str]] = {}
    for key, values in mapping.items():
        key_norm = normalize_text(key)
        if not key_norm:
            continue
        aliases = parse_aliases(values if isinstance(values, list) else [values])
        if aliases:
            lookup[key_norm] = aliases
    return lookup


def lookup_aliases(value: str, lookup: Dict[str, List[str]]) -> List[str]:
    key = normalize_text(value)
    if not key:
        return []
    return list(lookup.get(key, []))


def iter_rows(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = []
        for index, row in enumerate(reader, start=1):
            clean = {key: (value or "").strip() for key, value in row.items() if key is not None}
            clean["_row_index"] = str(index)
            rows.append(clean)
    return fields, rows


def write_rows(path: Path, fields: Sequence[str], rows: Iterable[Dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def localise_source(
    source: str,
    places: Dict[str, List[str]],
) -> Tuple[str, str, str]:
    mapped = lookup_aliases(source, places)
    if mapped:
        # Use the first Hausa form as the prompt entity.  If that form is the
        # same as the source string, report it as preserved rather than
        # inflating the localisation count.
        value = mapped[0]
        if normalize_text(value) == normalize_text(source):
            return source, "preserved", "source form is also the accepted Hausa form"
        return value, "localised", "Hausa form supplied by lexicon"
    return source, "preserved", "proper noun preserved; no Hausa form in lexicon"


def localise_target(
    target: str,
    category: str,
    languages: Dict[str, List[str]],
    places: Dict[str, List[str]],
) -> Tuple[str, str, str]:
    original_aliases = parse_aliases(target)
    if not original_aliases:
        return "", "empty", "no target aliases"

    lookup = languages if category == "official_language" else places
    output: List[str] = []
    localised_count = 0
    identity_count = 0
    unmapped_count = 0
    for alias in original_aliases:
        mapped = lookup_aliases(alias, lookup)
        if mapped:
            output.extend(mapped)
            if any(normalize_text(item) != normalize_text(alias) for item in mapped):
                localised_count += 1
            else:
                identity_count += 1
        else:
            output.append(alias)
            unmapped_count += 1

    deduped: List[str] = []
    seen = set()
    for alias in output:
        key = normalize_text(alias)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(alias)

    value = "<OR>".join(deduped)
    if localised_count and (identity_count or unmapped_count):
        status = "partly_localised"
        note = (
            f"{localised_count} alias(es) localised; "
            f"{identity_count} already valid; {unmapped_count} preserved"
        )
    elif localised_count:
        status = "localised"
        note = "Hausa form supplied by lexicon"
    elif unmapped_count:
        if category == "official_language":
            status = "needs_review"
            note = "no Hausa language name in lexicon; source form retained"
        else:
            status = "proper_noun_preserved"
            note = "no Hausa place form in lexicon; source form retained"
    else:
        status = "preserved"
        note = "source form is also the accepted Hausa form"
    return value, status, note


def build_columns(
    data_dir: Path,
    lexicon: Dict[str, Any],
    refresh: bool,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    languages = build_lookup(lexicon.get("languages", {}))
    places = build_lookup(lexicon.get("places", {}))

    review_rows: List[Dict[str, str]] = []
    coverage: Dict[str, Any] = {"categories": {}, "unmapped_language_targets": []}
    unmapped_language_targets = set()

    for category, filename in CATEGORY_FILES.items():
        path = data_dir / filename
        if not path.exists():
            raise SystemExit(f"Missing data file: {path}")
        fields, rows = iter_rows(path)
        existing = set(fields) & set(NEW_COLUMNS)
        stats = {
            "n_rows": len(rows),
            "source_localised": 0,
            "source_preserved": 0,
            "target_localised": 0,
            "target_partly_localised": 0,
            "target_preserved": 0,
            "target_needs_review": 0,
            "manual_preserved": 0,
        }
        prepared_rows: List[Dict[str, str]] = []

        for row in rows:
            source = row.get("source", "")
            target = row.get("target", "")
            source_ha, source_status, source_note = localise_source(source, places)
            target_ha, target_status, target_note = localise_target(
                target, category, languages, places
            )

            if not refresh and existing:
                old_source = row.get("source_ha", "").strip()
                old_target = row.get("target_ha", "").strip()
                if old_source:
                    source_ha = old_source
                    source_status = "manual"
                    source_note = "existing value preserved"
                    stats["manual_preserved"] += 1
                if old_target:
                    target_ha = old_target
                    target_status = "manual"
                    target_note = "existing value preserved"
                    stats["manual_preserved"] += 1

            if source_status == "localised":
                stats["source_localised"] += 1
            elif source_status != "manual":
                stats["source_preserved"] += 1
            if target_status == "localised":
                stats["target_localised"] += 1
            elif target_status == "partly_localised":
                stats["target_partly_localised"] += 1
            elif target_status == "needs_review":
                stats["target_needs_review"] += 1
            elif target_status != "manual":
                stats["target_preserved"] += 1

            if target_status == "needs_review" and category == "official_language":
                for alias in parse_aliases(target):
                    if not lookup_aliases(alias, languages):
                        unmapped_language_targets.add(alias)

            new_row = dict(row)
            new_row["source_ha"] = source_ha
            new_row["target_ha"] = target_ha
            prepared_rows.append(new_row)

            review_rows.append(
                {
                    "category": category,
                    "row_index": row["_row_index"],
                    "source": source,
                    "target": target,
                    "source_ha": source_ha,
                    "target_ha": target_ha,
                    "source_status": source_status,
                    "target_status": target_status,
                    "source_note": source_note,
                    "target_note": target_note,
                    "reviewed": "no",
                    "reviewer_note": "",
                }
            )

        coverage["categories"][category] = stats
        coverage["categories"][category]["path"] = str(path)
        # Keep the prepared rows for the write stage.
        coverage["categories"][category]["_prepared_rows"] = prepared_rows
        coverage["categories"][category]["_fields"] = fields

    coverage["unmapped_language_targets"] = sorted(unmapped_language_targets)
    return review_rows, coverage


def write_data(
    data_dir: Path,
    coverage: Dict[str, Any],
    backup: bool,
) -> None:
    for category, filename in CATEGORY_FILES.items():
        path = data_dir / filename
        stats = coverage["categories"][category]
        rows = stats["_prepared_rows"]
        fields = list(stats["_fields"])
        for column in NEW_COLUMNS:
            if column not in fields:
                fields.append(column)
        if backup:
            backup_path = path.with_suffix(path.suffix + ".bak")
            if not backup_path.exists():
                shutil.copy2(path, backup_path)
        write_rows(path, fields, rows)


def apply_review(data_dir: Path, review_path: Path, backup: bool = True) -> None:
    with review_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        review = {}
        for row in reader:
            category = (row.get("category") or "").strip()
            row_index = (row.get("row_index") or "").strip()
            if not category or not row_index:
                continue
            review[(category, row_index)] = (
                (row.get("source_ha") or "").strip(),
                (row.get("target_ha") or "").strip(),
            )

    for category, filename in CATEGORY_FILES.items():
        path = data_dir / filename
        if not path.exists():
            raise SystemExit(f"Missing data file: {path}")
        fields, rows = iter_rows(path)
        for column in NEW_COLUMNS:
            if column not in fields:
                fields.append(column)
        applied = 0
        for row in rows:
            key = (category, row["_row_index"])
            if key not in review:
                continue
            source_ha, target_ha = review[key]
            if source_ha:
                row["source_ha"] = source_ha
            if target_ha:
                row["target_ha"] = target_ha
            applied += 1
        if backup:
            backup_path = path.with_suffix(path.suffix + ".reviewbak")
            if not backup_path.exists():
                shutil.copy2(path, backup_path)
        write_rows(path, fields, rows)
        print(f"{category}: applied {applied} reviewed rows to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add source_ha/target_ha to HausaTREx and produce a review file."
    )
    parser.add_argument("--data_dir", type=str, default="data/hausa")
    parser.add_argument(
        "--lexicon",
        type=str,
        default=None,
        help="Defaults to <data_dir>/hausa_lexicon.json.",
    )
    parser.add_argument(
        "--review_file",
        type=str,
        default=None,
        help="Defaults to <data_dir>/review_hausa.csv.",
    )
    parser.add_argument(
        "--coverage_file",
        type=str,
        default=None,
        help="Defaults to <data_dir>/translation_coverage.json.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Ignore existing source_ha/target_ha values and rebuild them.",
    )
    parser.add_argument(
        "--apply_review",
        type=str,
        default=None,
        help="Apply a reviewed CSV produced by this script and exit.",
    )
    parser.add_argument("--no_backup", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = (PROJECT_ROOT / data_dir).resolve()
    if not data_dir.exists():
        raise SystemExit(f"Data directory not found: {data_dir}")

    if args.apply_review:
        apply_review(data_dir, Path(args.apply_review), backup=not args.no_backup)
        return

    lexicon_path = Path(args.lexicon) if args.lexicon else data_dir / "hausa_lexicon.json"
    review_path = Path(args.review_file) if args.review_file else data_dir / "review_hausa.csv"
    coverage_path = Path(args.coverage_file) if args.coverage_file else data_dir / "translation_coverage.json"
    lexicon = load_lexicon(lexicon_path)

    review_rows, coverage = build_columns(data_dir, lexicon, refresh=args.refresh)

    public_coverage = {
        "lexicon": str(lexicon_path),
        "categories": {
            category: {key: value for key, value in stats.items() if not key.startswith("_")}
            for category, stats in coverage["categories"].items()
        },
        "unmapped_language_targets": coverage["unmapped_language_targets"],
    }

    print("Hausa column build")
    print("=" * 72)
    for category, stats in public_coverage["categories"].items():
        print(
            f"{category:18s} rows={stats['n_rows']:4d}  "
            f"source localised={stats['source_localised']:4d}  "
            f"target localised={stats['target_localised']:4d}  "
            f"target partly={stats['target_partly_localised']:4d}  "
            f"needs review={stats['target_needs_review']:4d}"
        )
    print(
        f"Official-language targets without a Hausa form: "
        f"{len(public_coverage['unmapped_language_targets'])}"
    )
    if public_coverage["unmapped_language_targets"]:
        print("  " + ", ".join(public_coverage["unmapped_language_targets"]))
    print("=" * 72)

    if args.dry_run:
        print("Dry run: no files written.")
        return

    write_data(data_dir, coverage, backup=not args.no_backup)
    review_fields = [
        "category",
        "row_index",
        "source",
        "target",
        "source_ha",
        "target_ha",
        "source_status",
        "target_status",
        "source_note",
        "target_note",
        "reviewed",
        "reviewer_note",
    ]
    write_rows(review_path, review_fields, review_rows)
    with coverage_path.open("w", encoding="utf-8") as handle:
        json.dump(public_coverage, handle, ensure_ascii=False, indent=2)

    print(f"Wrote Hausa columns to {data_dir}")
    print(f"Review file: {review_path}")
    print(f"Coverage:    {coverage_path}")
    print(
        "\nNext: review review_hausa.csv as a native speaker, correct the Hausa "
        "columns, then run:\n"
        f"  python scripts/add_hausa_columns.py --apply_review {review_path}\n"
        "and verify with:\n"
        f"  python scripts/test_hausa_data.py --data_dir {data_dir}"
    )


if __name__ == "__main__":
    main()
