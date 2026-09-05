"""
HausaTREx Translation Validator
Native speaker validation of Hausa translations for factual QA data.

Usage:
    python validate_hausatx.py --hausa_dir data/hausa --output_dir data/hausa_validated

Author: Bilal Mubarak Idris
"""

import os
import sys
import csv
import json
import argparse
from pathlib import Path


def load_translations(hausa_dir: str, category: str) -> list:
    """Load Hausa translations from CSV file."""
    filepath = os.path.join(hausa_dir, f"{category}.csv")
    if not os.path.exists(filepath):
        print(f"Error: {filepath} not found")
        return []
    
    rows = []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)  # Skip header
        for row in reader:
            if len(row) >= 2:
                rows.append({
                    'source': row[0].strip(),
                    'target': row[1].strip()
                })
    return rows


def validate_translation(source: str, target: str, category: str) -> dict:
    """
    Validate a single translation.
    Returns validation result with suggestions.
    """
    result = {
        'source': source,
        'target': target,
        'category': category,
        'valid': True,
        'issues': [],
        'corrected_target': target
    }
    
    # Check for common issues
    issues = []
    
    # 1. Check if target contains <OR> separators
    if '<OR>' in target:
        parts = target.split('<OR>')
        for i, part in enumerate(parts):
            part = part.strip()
            if not part:
                issues.append(f"Empty alternative in position {i+1}")
            elif len(part) < 2:
                issues.append(f"Very short alternative: '{part}'")
    
    # 2. Check for obvious translation errors
    # (These are placeholder checks - you'll need to add real validation)
    
    # 3. Check if source and target are different (should be translated)
    if source.lower() == target.lower():
        issues.append("Source and target are identical (may not be translated)")
    
    # 4. Check for common Hausa words
    # (Placeholder - add actual Hausa vocabulary checks)
    
    result['issues'] = issues
    result['valid'] = len(issues) == 0
    
    return result


def interactive_validation(rows: list, category: str) -> list:
    """
    Interactive validation where user reviews each translation.
    Returns validated rows.
    """
    validated = []
    
    print(f"\n{'='*60}")
    print(f"Validating {category} translations")
    print(f"{'='*60}")
    print(f"Total rows: {len(rows)}")
    print(f"Type 'q' to quit, 's' to skip, 'e' to edit")
    print()
    
    for i, row in enumerate(rows):
        source = row['source']
        target = row['target']
        
        # Check for issues
        result = validate_translation(source, target, category)
        
        # Display
        print(f"[{i+1}/{len(rows)}] {category}")
        print(f"  Source: {source}")
        print(f"  Target: {target}")
        
        if result['issues']:
            print(f"  ⚠ Issues: {', '.join(result['issues'])}")
        
        # Get user input
        user_input = input("  [Enter=ok, e=edit, s=skip, q=quit]: ").strip().lower()
        
        if user_input == 'q':
            print("Quitting validation...")
            break
        elif user_input == 's':
            print("  Skipped")
            continue
        elif user_input == 'e':
            new_target = input(f"  New target (was '{target}'): ").strip()
            if new_target:
                row['target'] = new_target
                print(f"  Updated to: {new_target}")
        
        validated.append(row)
        print()
    
    return validated


def auto_validate(rows: list, category: str) -> dict:
    """
    Automatic validation based on heuristics.
    Returns dict with 'valid' and 'flagged' lists.
    """
    valid = []
    flagged = []
    
    for row in rows:
        result = validate_translation(row['source'], row['target'], category)
        
        if result['valid']:
            valid.append(row)
        else:
            flagged.append({
                'row': row,
                'issues': result['issues']
            })
    
    return {
        'valid': valid,
        'flagged': flagged,
        'category': category,
        'total': len(rows),
        'valid_count': len(valid),
        'flagged_count': len(flagged)
    }


def save_validated(validated: list, output_file: str) -> None:
    """Save validated translations to CSV."""
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source', 'target'])
        for row in validated:
            writer.writerow([row['source'], row['target']])
    
    print(f"Saved {len(validated)} validated rows to {output_file}")


def save_validation_report(report: dict, output_file: str) -> None:
    """Save validation report to JSON."""
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"Saved validation report to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Validate HausaTREx translations")
    parser.add_argument("--hausa_dir", type=str, default="data/hausa",
                        help="Directory containing Hausa translations")
    parser.add_argument("--output_dir", type=str, default="data/hausa_validated",
                        help="Directory to save validated translations")
    parser.add_argument("--mode", type=str, choices=["interactive", "auto"], default="auto",
                        help="Validation mode: interactive (manual) or auto (heuristic)")
    parser.add_argument("--categories", type=str, nargs="+",
                        default=["capitals", "country", "official_language"],
                        help="Categories to validate")
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Validate each category
    all_reports = {}
    
    for category in args.categories:
        print(f"\nLoading {category} translations...")
        rows = load_translations(args.hausa_dir, category)
        
        if not rows:
            print(f"No rows found for {category}, skipping...")
            continue
        
        print(f"Loaded {len(rows)} rows for {category}")
        
        if args.mode == "interactive":
            # Interactive validation
            validated = interactive_validation(rows, category)
            output_file = os.path.join(args.output_dir, f"{category}.csv")
            save_validated(validated, output_file)
        else:
            # Auto validation
            report = auto_validate(rows, category)
            all_reports[category] = report
            
            # Save flagged items for manual review
            if report['flagged_count'] > 0:
                flagged_file = os.path.join(args.output_dir, f"{category}_flagged.json")
                with open(flagged_file, 'w', encoding='utf-8') as f:
                    json.dump(report['flagged'], f, ensure_ascii=False, indent=2)
                print(f"  Flagged {report['flagged_count']} items for review: {flagged_file}")
            
            # Save valid items
            valid_file = os.path.join(args.output_dir, f"{category}.csv")
            save_validated(report['valid'], valid_file)
    
    # Save overall report
    if all_reports:
        report_file = os.path.join(args.output_dir, "validation_report.json")
        save_validation_report(all_reports, report_file)
    
    print(f"\nValidation complete. Results saved to {args.output_dir}")
    print("Next step: Run detection experiments using run_detection.py")


if __name__ == "__main__":
    main()
