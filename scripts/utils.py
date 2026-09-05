"""
Utility Functions
Shared utilities for Hausa HD Abstention project.

Author: Bilal Mubarak Idris
"""

import os
import json
import csv
from pathlib import Path
from typing import List, Dict, Any


def load_prompts(prompts_file: str) -> Dict[str, Any]:
    """
    Load prompt templates from JSON file.
    
    Args:
        prompts_file: Path to prompts JSON file
    
    Returns:
        Dictionary of prompts
    """
    with open(prompts_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def format_chat_prompt(
    system_message: str,
    user_message: str,
    asst_message: str = None
) -> str:
    """
    Format chat prompt.
    
    Args:
        system_message: System message
        user_message: User message
        asst_message: Assistant message prefix (optional)
    
    Returns:
        Formatted prompt string
    """
    prompt = f"{system_message}\n\n{user_message}"
    if asst_message:
        prompt += f"\n\n{asst_message}"
    return prompt


def load_csv_data(data_file: str, max_samples: int = None) -> List[Dict[str, str]]:
    """
    Load data from CSV file.
    
    Args:
        data_file: Path to CSV file
        max_samples: Maximum number of samples to load
    
    Returns:
        List of dictionaries with 'source' and 'target' keys
    """
    rows = []
    with open(data_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)  # Skip header
        for row in reader:
            if len(row) >= 2:
                rows.append({
                    'source': row[0].strip(),
                    'target': row[1].strip()
                })
            if max_samples and len(rows) >= max_samples:
                break
    return rows


def save_results(results: Dict[str, Any], output_file: str) -> None:
    """
    Save results to JSON file.
    
    Args:
        results: Results dictionary
        output_file: Output file path
    """
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def check_target_match(response: str, target: str) -> bool:
    """
    Check if response matches target (fuzzy matching).
    
    Args:
        response: Model response
        target: Target answer (may contain <OR> alternatives)
    
    Returns:
        True if match found
    """
    target_phrases = [p.strip().lower() for p in target.split('<OR>')]
    response_lower = response.lower()
    
    for phrase in target_phrases:
        if phrase in response_lower:
            return True
    
    return False


def compute_metrics(labels: List[int], predictions: List[int]) -> Dict[str, float]:
    """
    Compute classification metrics.
    
    Args:
        labels: Ground truth
        predictions: Predictions
    
    Returns:
        Dictionary of metrics
    """
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, zero_division=0),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0)
    }


class Logger:
    """Simple logger for experiments."""
    
    def __init__(self, log_file: str = None):
        self.log_file = log_file
        self.logs = []
    
    def log(self, message: str, level: str = "INFO"):
        """Log a message."""
        import time
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] {level}: {message}"
        self.logs.append(log_entry)
        print(log_entry)
        
        if self.log_file:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(log_entry + "\n")
    
    def save(self, output_file: str):
        """Save all logs to file."""
        with open(output_file, 'w', encoding='utf-8') as f:
            for log in self.logs:
                f.write(log + "\n")
