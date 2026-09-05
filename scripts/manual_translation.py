"""
Manual Hausa Translation Helper
Helps you manually create Hausa translations for mTREx data.

Usage:
    python manual_translation.py --input_dir data/english --output_dir data/hausa

Author: Bilal Mubarak Idris
"""

import os
import csv
import json
import argparse
from pathlib import Path


def load_english_data(data_dir: str, category: str) -> list:
    """Load English data from CSV."""
    filepath = os.path.join(data_dir, f"{category}.csv")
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


def save_hausa_data(rows: list, output_dir: str, category: str) -> None:
    """Save Hausa data to CSV."""
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, f"{category}.csv")
    
    with open(filepath, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source', 'target'])
        for row in rows:
            writer.writerow([row['source'], row['target']])
    
    print(f"Saved {len(rows)} rows to {filepath}")


def create_sample_hausa_data() -> dict:
    """Create sample Hausa data for testing."""
    # Sample data - you should replace these with actual translations
    sample_data = {
        "capitals": [
            {"source": "Yunnan Province", "target": "Babban birnin Yunnan<OR>Kunming"},
            {"source": "Owari Domain", "target": "Babban birnin Owari<OR>Nagoya"},
            {"source": "Kuwait", "target": "Babban birnin Kuwait<OR>Kuwait City"},
            {"source": "Benue-Plateau", "target": "Babban birnin Benue-Plateau<OR>Jos"},
            {"source": "Duplin County", "target": "Babban birnin Duplin County<OR>Kenansville"},
        ],
        "country": [
            {"source": "Yunnan Province", "target": "Kasashen Yunnan<OR>Yunnan"},
            {"source": "Owari Domain", "target": "Kasashen Owari<OR>Owari"},
            {"source": "Kuwait", "target": "Kasashen Kuwait<OR>Kuwait"},
            {"source": "Benue-Plateau", "target": "Kasashen Benue-Plateau<OR>Benue-Plateau"},
            {"source": "Duplin County", "target": "Kasashen Duplin<OR>Duplin County"},
        ],
        "official_language": [
            {"source": "Yunnan Province", "target": "Harshe na gida<OR>Harshe na yau da kullum"},
            {"source": "Owari Domain", "target": "Harshe na gida<OR>Harshe na yau da kullum"},
            {"source": "Kuwait", "target": "Harshe na gida<OR>Larabci"},
            {"source": "Benue-Plateau", "target": "Harshe na gida<OR>Ingilishi"},
            {"source": "Duplin County", "target": "Harshe na gida<OR>Ingilishi"},
        ]
    }
    return sample_data


def main():
    parser = argparse.ArgumentParser(description="Manual Hausa translation helper")
    parser.add_argument("--input_dir", type=str, default="data/english",
                        help="Directory containing English data")
    parser.add_argument("--output_dir", type=str, default="data/hausa",
                        help="Directory to save Hausa data")
    parser.add_argument("--mode", type=str, choices=["sample", "interactive"], default="sample",
                        help="Mode: sample (create sample data) or interactive (manual input)")
    parser.add_argument("--categories", type=str, nargs="+",
                        default=["capitals", "country", "official_language"],
                        help="Categories to process")
    args = parser.parse_args()
    
    if args.mode == "sample":
        print("Creating sample Hausa data...")
        sample_data = create_sample_hausa_data()
        
        for category in args.categories:
            if category in sample_data:
                save_hausa_data(sample_data[category], args.output_dir, category)
        
        print("\nSample data created!")
        print("Next steps:")
        print("1. Review the sample translations in data/hausa/")
        print("2. Replace with actual Hausa translations")
        print("3. Run validation: python scripts/validate_hausatx.py")
    
    elif args.mode == "interactive":
        print("Interactive mode - Enter Hausa translations manually")
        print("=" * 60)
        
        all_data = {}
        
        for category in args.categories:
            print(f"\nProcessing {category}...")
            english_data = load_english_data(args.input_dir, category)
            
            if not english_data:
                print(f"No English data found for {category}")
                continue
            
            print(f"Found {len(english_data)} English entries")
            print("Enter Hausa translations for each entry")
            print("Format: source,target (separate alternatives with <OR>)")
            print("Type 'done' when finished, 'skip' to skip this entry")
            print()
            
            hausa_data = []
            for i, entry in enumerate(english_data):
                print(f"[{i+1}/{len(english_data)}] English: {entry['source']}")
                print(f"  English target: {entry['target']}")
                
                user_input = input(f"  Hausa translation: ").strip()
                
                if user_input.lower() == 'done':
                    break
                elif user_input.lower() == 'skip':
                    continue
                elif user_input:
                    hausa_data.append({
                        'source': entry['source'],
                        'target': user_input
                    })
            
            if hausa_data:
                all_data[category] = hausa_data
                save_hausa_data(hausa_data, args.output_dir, category)
        
        print("\nTranslation complete!")
        print(f"Data saved to {args.output_dir}")


if __name__ == "__main__":
    main()
