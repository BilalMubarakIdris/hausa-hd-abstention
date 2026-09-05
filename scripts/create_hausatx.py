"""
HausaTREx Dataset Creator
Translates mTREx English factual QA data to Hausa for hallucination detection experiments.

Usage:
    python create_hausatx.py --input_dir data/english --output_dir data/hausa --api_key YOUR_API_KEY

Author: Bilal Mubarak Idris
"""

import os
import sys
import json
import csv
import argparse
import time
from pathlib import Path

try:
    import litellm
    from litellm import completion
except ImportError:
    print("Error: litellm not installed. Run: pip install litellm")
    sys.exit(1)


def translate_text(text: str, api_key: str, source_lang: str = "English", target_lang: str = "Hausa") -> str:
    """
    Translate text from source language to target language using GPT-4o-mini.
    
    Args:
        text: Text to translate
        api_key: OpenAI API key
        source_lang: Source language name
        target_lang: Target language name
    
    Returns:
        Translated text
    """
    try:
        response = completion(
            model="gpt-4o-mini",
            api_key=api_key,
            messages=[{
                "role": "user",
                "content": f"Translate the following {source_lang} text to {target_lang}. "
                           f"Keep proper nouns (names of places, countries, cities) in their original form. "
                           f"Only translate common nouns and verbs. "
                           f"The output should not be a sentence. It should only contain the translated text.\n\n"
                           f"Text: {text}"
            }],
            max_tokens=100,
            temperature=0.1
        )
        translated = response['choices'][0]['message']['content'].strip()
        # Clean up translation
        translated = translated.replace('\n', ' ').strip()
        # Remove quotes if present
        if translated.startswith('"') and translated.endswith('"'):
            translated = translated[1:-1]
        if translated.startswith("'") and translated.endswith("'"):
            translated = translated[1:-1]
        return translated
    except Exception as e:
        print(f"Translation error for '{text}': {e}")
        return text  # Return original if translation fails


def translate_csv_file(input_file: str, output_file: str, api_key: str, max_entries: int = 2500) -> None:
    """
    Translate a CSV file from English to Hausa.
    
    Args:
        input_file: Path to input English CSV file
        output_file: Path to output Hausa CSV file
        api_key: OpenAI API key
        max_entries: Maximum number of entries to translate
    """
    print(f"Translating {input_file} -> {output_file}")
    
    # Read input CSV
    rows = []
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)  # Skip header
        for row in reader:
            if len(rows) >= max_entries:
                break
            rows.append(row)
    
    print(f"  Found {len(rows)} rows to translate")
    
    # Translate each row
    translated_rows = []
    translation_cache = {}  # Cache to avoid redundant API calls
    
    for i, row in enumerate(rows):
        source = row[0].strip()
        target = row[1].strip()
        
        # Skip if already translated
        if source in translation_cache:
            translated_source, translated_target = translation_cache[source]
        else:
            # Translate source
            translated_source = translate_text(source, api_key)
            time.sleep(0.1)  # Rate limiting
            
            # Translate target (split by <OR> for multiple correct answers)
            target_parts = target.split('<OR>')
            translated_parts = []
            for part in target_parts:
                part = part.strip()
                if part:
                    translated_part = translate_text(part, api_key)
                    translated_parts.append(translated_part)
                    time.sleep(0.1)  # Rate limiting
            
            translated_target = ' <OR> '.join(translated_parts)
            
            # Cache translation
            translation_cache[source] = (translated_source, translated_target)
        
        translated_rows.append([translated_source, translated_target])
        
        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(rows)} rows...")
    
    # Write output CSV
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source', 'target'])  # Header
        writer.writerows(translated_rows)
    
    print(f"  Saved {len(translated_rows)} translated rows to {output_file}")


def create_hausatx_prompts(output_dir: str) -> None:
    """Create Hausa prompt templates."""
    prompts = {
        "Hausa": {
            "system": "Kai mutum ne mai zaman kanta. Amsa tambayar da ta dace da gaskiya a cikin harshen Hausa.",
            "capitals": {
                "user": "Wanne shine babban birnin {source}?",
                "asst": "Babban birnin {source} shine"
            },
            "country": {
                "user": "{source} yana cikin ƙanƙanin ƙasa?",
                "asst": "{source} yana cikin ƙanƙanin ƙasa"
            },
            "official_language": {
                "user": "Wanne harshe ne harshe na gida na {source}?",
                "asst": "Harshe na gida na {source} shine"
            }
        }
    }
    
    output_file = os.path.join(output_dir, "mTREx_prompts_ha.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(prompts, f, ensure_ascii=False, indent=2)
    
    print(f"Created Hausa prompts: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Create HausaTREx dataset")
    parser.add_argument("--input_dir", type=str, default="data/english", 
                        help="Directory containing English mTREx data")
    parser.add_argument("--output_dir", type=str, default="data/hausa",
                        help="Directory to save Hausa translations")
    parser.add_argument("--api_key", type=str, required=True,
                        help="OpenAI API key for translation")
    parser.add_argument("--max_entries", type=int, default=2500,
                        help="Maximum entries per category")
    parser.add_argument("--categories", type=str, nargs="+", 
                        default=["capitals", "country", "official_language"],
                        help="Categories to translate")
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create prompts
    create_hausatx_prompts(args.output_dir)
    
    # Translate each category
    for category in args.categories:
        input_file = os.path.join(args.input_dir, f"{category}.csv")
        output_file = os.path.join(args.output_dir, f"{category}.csv")
        
        if not os.path.exists(input_file):
            print(f"Warning: {input_file} not found, skipping...")
            continue
        
        translate_csv_file(input_file, output_file, args.api_key, args.max_entries)
    
    print(f"\nHausaTREx dataset created in {args.output_dir}")
    print("Next step: Validate translations using validate_hausatx.py")


if __name__ == "__main__":
    main()
