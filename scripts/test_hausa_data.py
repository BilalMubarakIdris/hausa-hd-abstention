"""
Quick Test Script
Tests the Hausa dataset and prompts.

Usage:
    python test_hausa_data.py

Author: Bilal Mubarak Idris
"""

import os
import csv
import json
from pathlib import Path


def test_hausa_data():
    """Test that Hausa data is properly formatted."""
    print("Testing Hausa dataset...")
    print("=" * 60)
    
    # Test data directory
    data_dir = "data/hausa"
    if not os.path.exists(data_dir):
        print(f"Error: {data_dir} not found")
        print("Run: python scripts/manual_translation.py --mode sample")
        return False
    
    # Test each category
    categories = ["capitals", "country", "official_language"]
    all_passed = True
    
    for category in categories:
        filepath = os.path.join(data_dir, f"{category}.csv")
        if not os.path.exists(filepath):
            print(f"Error: {filepath} not found")
            all_passed = False
            continue
        
        # Load and validate
        rows = []
        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                if len(row) >= 2:
                    rows.append(row)
        
        # Check format
        valid = True
        for i, row in enumerate(rows):
            source = row[0].strip()
            target = row[1].strip()
            
            if not source:
                print(f"  Error: Empty source in row {i+1}")
                valid = False
            if not target:
                print(f"  Error: Empty target in row {i+1}")
                valid = False
            if '<OR>' not in target and len(target) < 2:
                print(f"  Warning: Very short target in row {i+1}: '{target}'")
        
        if valid:
            print(f"  ✓ {category}: {len(rows)} entries, all valid")
        else:
            print(f"  ✗ {category}: {len(rows)} entries, has errors")
            all_passed = False
    
    # Test prompts
    prompts_file = "prompts/mTREx_prompts_ha.json"
    if os.path.exists(prompts_file):
        with open(prompts_file, 'r', encoding='utf-8') as f:
            prompts = json.load(f)
        
        if "Hausa" in prompts:
            print(f"  ✓ Hausa prompts found")
            
            # Test prompt formatting
            for category in categories:
                if category in prompts["Hausa"]:
                    template = prompts["Hausa"][category]
                    if "user" in template and "asst" in template:
                        print(f"    ✓ {category} prompts OK")
                    else:
                        print(f"    ✗ {category} prompts incomplete")
                        all_passed = False
        else:
            print(f"  ✗ Hausa prompts not found")
            all_passed = False
    else:
        print(f"  ✗ Prompts file not found: {prompts_file}")
        all_passed = False
    
    print("=" * 60)
    if all_passed:
        print("All tests passed! Dataset is ready.")
        print("\nNext steps:")
        print("1. Run detection: python scripts/run_detection.py --language Hausa --data_dir data/hausa")
        print("2. Run combined: python scripts/run_combined.py --language Hausa --data_dir data/hausa")
    else:
        print("Some tests failed. Please fix the errors above.")
    
    return all_passed


if __name__ == "__main__":
    test_hausa_data()
