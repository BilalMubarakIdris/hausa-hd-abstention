"""
Evaluation Script
Computes all metrics for detection, abstention, and combined experiments.

Usage:
    python evaluation.py --results_dir results

Author: Bilal Mubarak Idris
"""

import os
import json
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score


def compute_detection_metrics(scores: List[float], labels: List[int]) -> Dict[str, float]:
    """
    Compute detection metrics.
    
    Args:
        scores: Hallucination scores
        labels: Ground truth (1 = hallucination, 0 = correct)
    
    Returns:
        Dictionary of metrics
    """
    if len(set(labels)) < 2:
        return {
            "auroc": 0.0,
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "accuracy": 0.0
        }
    
    # Binary predictions
    predictions = [1 if s > 0.5 else 0 for s in scores]
    
    try:
        auroc = roc_auc_score(labels, scores)
    except:
        auroc = 0.0
    
    try:
        f1 = f1_score(labels, predictions)
    except:
        f1 = 0.0
    
    try:
        precision = precision_score(labels, predictions)
    except:
        precision = 0.0
    
    try:
        recall = recall_score(labels, predictions)
    except:
        recall = 0.0
    
    accuracy = sum(p == l for p, l in zip(predictions, labels)) / len(labels)
    
    return {
        "auroc": auroc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy
    }


def compute_abstention_metrics(
    scores: List[float],
    labels: List[int],
    threshold: float
) -> Dict[str, float]:
    """
    Compute abstention metrics.
    
    Args:
        scores: Detection scores
        labels: Ground truth
        threshold: Abstention threshold
    
    Returns:
        Dictionary of metrics
    """
    n_total = len(scores)
    
    answered_idx = [i for i, s in enumerate(scores) if s <= threshold]
    abstained_idx = [i for i, s in enumerate(scores) if s > threshold]
    
    n_answered = len(answered_idx)
    n_abstained = len(abstained_idx)
    
    coverage = n_answered / n_total if n_total > 0 else 0
    
    if n_answered > 0:
        risk = sum(labels[i] for i in answered_idx) / n_answered
        accuracy = 1 - risk
    else:
        risk = 1.0
        accuracy = 0
    
    if n_abstained > 0:
        abstention_accuracy = sum(labels[i] for i in abstained_idx) / n_abstained
    else:
        abstention_accuracy = 0
    
    return {
        "coverage": coverage,
        "risk": risk,
        "accuracy": accuracy,
        "abstention_accuracy": abstention_accuracy,
        "n_total": n_total,
        "n_answered": n_answered,
        "n_abstained": n_abstained
    }


def compute_risk_coverage_auc(
    scores: List[float],
    labels: List[int],
    n_points: int = 20
) -> float:
    """
    Compute risk-coverage AUC.
    
    Args:
        scores: Detection scores
        labels: Ground truth
        n_points: Number of points on curve
    
    Returns:
        AUC value
    """
    sorted_scores = sorted(set(scores))
    thresholds = np.linspace(min(sorted_scores), max(sorted_scores), n_points)
    
    coverages = []
    risks = []
    
    for threshold in thresholds:
        answered_idx = [i for i, s in enumerate(scores) if s <= threshold]
        
        coverage = len(answered_idx) / len(scores) if len(scores) > 0 else 0
        
        if len(answered_idx) > 0:
            risk = sum(labels[i] for i in answered_idx) / len(answered_idx)
        else:
            risk = 1.0
        
        coverages.append(coverage)
        risks.append(risk)
    
    # Compute AUC
    sorted_pairs = sorted(zip(coverages, risks))
    coverages_sorted = [p[0] for p in sorted_pairs]
    risks_sorted = [p[1] for p in sorted_pairs]
    
    auc = 0.0
    for i in range(1, len(coverages_sorted)):
        dx = coverages_sorted[i] - coverages_sorted[i-1]
        avg_risk = (risks_sorted[i] + risks_sorted[i-1]) / 2
        auc += dx * avg_risk
    
    return auc


def evaluate_all_results(results_dir: str) -> Dict[str, any]:
    """
    Evaluate all experiment results.
    
    Args:
        results_dir: Directory containing result files
    
    Returns:
        Dictionary of all evaluation results
    """
    all_evaluations = {}
    
    # Check for detection results
    detection_dir = os.path.join(results_dir, "detection")
    if os.path.exists(detection_dir):
        print("\nEvaluating detection results...")
        for filename in os.listdir(detection_dir):
            if filename.endswith('.json'):
                filepath = os.path.join(detection_dir, filename)
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                print(f"\n  {filename}:")
                for category, methods in data.items():
                    print(f"    {category}:")
                    for method, metrics in methods.items():
                        print(f"      {method}: AUROC={metrics['auroc']:.3f}, F1={metrics['f1']:.3f}")
                
                all_evaluations[f"detection_{filename}"] = data
    
    # Check for abstention results
    abstention_dir = os.path.join(results_dir, "abstention")
    if os.path.exists(abstention_dir):
        print("\nEvaluating abstention results...")
        filepath = os.path.join(abstention_dir, "abstention_results.json")
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            print(f"\n  Abstention results:")
            for method, metrics in data['results'].items():
                print(f"    {method}: Coverage={metrics['coverage']:.3f}, Risk={metrics['risk']:.3f}, Accuracy={metrics['accuracy']:.3f}")
            
            print(f"  Risk-Coverage AUC: {data['risk_coverage_auc']:.3f}")
            
            all_evaluations["abstention"] = data
    
    # Check for combined results
    combined_dir = os.path.join(results_dir, "combined")
    if os.path.exists(combined_dir):
        print("\nEvaluating combined results...")
        for filename in os.listdir(combined_dir):
            if filename.endswith('.json'):
                filepath = os.path.join(combined_dir, filename)
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                print(f"\n  {filename}:")
                for category, metrics in data.items():
                    print(f"    {category}: AUROC={metrics['auroc']:.3f}, Coverage={metrics['coverage']:.3f}, Risk={metrics['risk']:.3f}, Accuracy={metrics['accuracy']:.3f}")
                
                all_evaluations[f"combined_{filename}"] = data
    
    return all_evaluations


def generate_summary_table(evaluations: Dict[str, any]) -> str:
    """
    Generate summary table of results.
    
    Args:
        evaluations: All evaluation results
    
    Returns:
        Formatted table string
    """
    lines = []
    lines.append("=" * 80)
    lines.append("EXPERIMENT SUMMARY")
    lines.append("=" * 80)
    
    # Detection results
    lines.append("\n1. DETECTION PERFORMANCE")
    lines.append("-" * 40)
    for key, data in evaluations.items():
        if key.startswith("detection_"):
            lines.append(f"\n{key}:")
            for category, methods in data.items():
                lines.append(f"  {category}:")
                for method, metrics in methods.items():
                    lines.append(f"    {method:20s} AUROC={metrics['auroc']:.3f}  F1={metrics['f1']:.3f}")
    
    # Abstention results
    lines.append("\n2. ABSTENTION PERFORMANCE")
    lines.append("-" * 40)
    if "abstention" in evaluations:
        data = evaluations["abstention"]
        for method, metrics in data['results'].items():
            lines.append(f"  {method:20s} Coverage={metrics['coverage']:.3f}  Risk={metrics['risk']:.3f}  Accuracy={metrics['accuracy']:.3f}")
        lines.append(f"  Risk-Coverage AUC: {data['risk_coverage_auc']:.3f}")
    
    # Combined results
    lines.append("\n3. COMBINED PIPELINE PERFORMANCE")
    lines.append("-" * 40)
    for key, data in evaluations.items():
        if key.startswith("combined_"):
            lines.append(f"\n{key}:")
            for category, metrics in data.items():
                lines.append(f"  {category:20s} AUROC={metrics['auroc']:.3f}  Coverage={metrics['coverage']:.3f}  Risk={metrics['risk']:.3f}  Accuracy={metrics['accuracy']:.3f}")
    
    lines.append("\n" + "=" * 80)
    
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Evaluate experiment results")
    parser.add_argument("--results_dir", type=str, default="results",
                        help="Directory containing result files")
    parser.add_argument("--output_file", type=str, default="results/summary.txt",
                        help="Output file for summary")
    args = parser.parse_args()
    
    # Evaluate all results
    evaluations = evaluate_all_results(args.results_dir)
    
    # Generate summary table
    summary = generate_summary_table(evaluations)
    print(summary)
    
    # Save summary
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        f.write(summary)
    
    print(f"\nSummary saved to {args.output_file}")


if __name__ == "__main__":
    main()
