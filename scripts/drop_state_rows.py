#!/usr/bin/env python3
"""
drop_state_rows.py
==================

Remove the 37 Nigerian state entries from the country relation.

The ``country`` relation asks "which country is X in?" and must contain
sovereign countries only.  ``expand_dataset.py`` appended Nigerian state
capitals to its country list under a ``# Nigerian Cities`` heading, so rows such
as ``Asaba -> Delta`` and ``Minna -> Niger`` had state names as gold answers.
Those answers are wrong for the country question: Asaba and Minna are in
Nigeria, and Delta/Niger are states, not countries.

This script

* removes the 37 ``(source, target)`` pairs from ``country.csv``;
* removes the matching rows from ``review_hausa.csv``;
* renumbers the remaining country review indices so they still match the file;
* writes ``.bak_statefix`` backups on first use;
* verifies the resulting counts (180 countries, 717 items, 717 review rows).

It is idempotent: a second run reports that the fix is already applied.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

# (city, state) pairs appended to generate_country_data() under "# Nigerian Cities".
STATE_PAIRS = {
    ("Umuahia", "Abia"),
    ("Yola", "Adamawa"),
    ("Uyo", "Akwa Ibom"),
    ("Awka", "Anambra"),
    ("Bauchi City", "Bauchi"),
    ("Yenagoa", "Bayelsa"),
    ("Makurdi", "Benue"),
    ("Maiduguri", "Borno"),
    ("Calabar", "Cross River"),
    ("Asaba", "Delta"),
    ("Abakaliki", "Ebonyi"),
    ("Benin City", "Edo"),
    ("Ado-Ekiti", "Ekiti"),
    ("Enugu City", "Enugu"),
    ("Gombe City", "Gombe"),
    ("Owerri", "Imo"),
    ("Dutse", "Jigawa"),
    ("Kaduna City", "Kaduna"),
    ("Kano City", "Kano"),
    ("Katsina City", "Katsina"),
    ("Birnin Kebbi", "Kebbi"),
    ("Lokoja", "Kogi"),
    ("Ilorin", "Kwara"),
    ("Ikeja", "Lagos"),
    ("Lafia", "Nasarawa"),
    ("Minna", "Niger"),
    ("Abeokuta", "Ogun"),
    ("Akure", "Ondo"),
    ("Oshogbo", "Osun"),
    ("Ibadan", "Oyo"),
    ("Jos", "Plateau"),
    ("Port Harcourt", "Rivers"),
    ("Sokoto City", "Sokoto"),
    ("Jalingo", "Taraba"),
    ("Damaturu", "Yobe"),
    ("Gusau", "Zamfara"),
    ("Abuja", "FCT"),
}

EXPECTED_COUNTRY_ROWS = 180
EXPECTED_TOTAL_ROWS = 717


def read_rows(path: Path):
    raw = path.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    crlf = b"\r\n" in raw[:8000]
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    return fields, rows, bom, crlf


def write_rows(path: Path, fields, rows, bom: bool, crlf: bool) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig" if bom else "utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, lineterminator="\r\n" if crlf else "\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def first_alias(value: str) -> str:
    return (value or "").split("<OR>")[0].strip()


def backup_once(path: Path) -> Path:
    backup = path.with_suffix(path.suffix + ".bak_statefix")
    if not backup.exists():
        shutil.copy2(path, backup)
    return backup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default="data/hausa")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        candidate = root / data_dir
        data_dir = candidate if candidate.exists() else Path.cwd() / data_dir
    data_dir = data_dir.resolve()

    country_path = data_dir / "country.csv"
    review_path = data_dir / "review_hausa.csv"
    for path in (country_path, review_path):
        if not path.exists():
            print(f"ERROR: missing {path}", file=sys.stderr)
            return 1

    fields, country_rows, country_bom, country_crlf = read_rows(country_path)
    review_fields, review_rows, review_bom, review_crlf = read_rows(review_path)

    kept_country = []
    removed_country = []
    for row in country_rows:
        pair = (row.get("source", "").strip(), first_alias(row.get("target", "")))
        if pair in STATE_PAIRS:
            removed_country.append(pair)
        else:
            kept_country.append(row)

    kept_review = []
    removed_review = []
    for row in review_rows:
        pair = (row.get("source", "").strip(), first_alias(row.get("target", "")))
        if row.get("category") == "country" and pair in STATE_PAIRS:
            removed_review.append(pair)
        else:
            kept_review.append(row)

    if not removed_country and not removed_review:
        print("State rows already removed; verifying counts only.")
    else:
        print(f"Removing {len(removed_country)} country rows and "
              f"{len(removed_review)} review rows.")
        print(f"Backup: {backup_once(country_path)}")
        print(f"Backup: {backup_once(review_path)}")

        # Renumber country review indices to match the shortened country.csv.
        index = 0
        for row in kept_review:
            if row.get("category") == "country":
                index += 1
                row["row_index"] = str(index)

        write_rows(country_path, fields, kept_country, country_bom, country_crlf)
        write_rows(review_path, review_fields, kept_review, review_bom, review_crlf)

    # Re-read and verify.
    _, final_country, _, _ = read_rows(country_path)
    _, final_review, _, _ = read_rows(review_path)
    final_pairs = {
        (row.get("source", "").strip(), first_alias(row.get("target", "")))
        for row in final_country
    }
    leftovers = final_pairs & STATE_PAIRS
    country_review = [row for row in final_review if row.get("category") == "country"]
    indices = sorted(int(row["row_index"]) for row in country_review)

    problems = []
    if len(final_country) != EXPECTED_COUNTRY_ROWS:
        problems.append(f"country.csv has {len(final_country)} rows, expected {EXPECTED_COUNTRY_ROWS}")
    if len(final_review) != EXPECTED_TOTAL_ROWS:
        problems.append(f"review_hausa.csv has {len(final_review)} rows, expected {EXPECTED_TOTAL_ROWS}")
    if len(country_review) != EXPECTED_COUNTRY_ROWS:
        problems.append(f"review has {len(country_review)} country rows, expected {EXPECTED_COUNTRY_ROWS}")
    if indices != list(range(1, EXPECTED_COUNTRY_ROWS + 1)):
        problems.append("country review row_index values are not 1..180")
    if leftovers:
        problems.append(f"state pairs still present: {sorted(leftovers)}")

    print(f"country.csv rows: {len(final_country)}")
    print(f"review_hausa.csv rows: {len(final_review)}")
    print(f"reviewed: {sum(1 for row in final_review if row.get('reviewed','').strip().lower() in {'yes','y','true','1'})}/{len(final_review)}")

    if problems:
        for problem in problems:
            print(f"ERROR: {problem}", file=sys.stderr)
        return 1
    print("State-row removal verified: 180 countries, 717 items, 717 review rows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
