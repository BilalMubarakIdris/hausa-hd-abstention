"""
Abstention Mechanism Script
Implements uncertainty-aware abstention for Hausa LLMs.

Usage:
    python run_abstention.py --detection_scores results/detection/scores.json --output_dir results/abstention

Author: Bilal Mubarak Idris
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
from sklearn.metrics import roc_auc_score


class AbstentionMechanism:
    """
    Uncertainty-aware abstention mechanism.
    
    When the model is uncertain (detection score > threshold), it abstains
    by saying "Baƙa Sani" (I don't know) instead of giving a potentially
    wrong answer.
    """
    
    def __init__(self, method: str = "threshold"):
        """
        Initialize abstention mechanism.
        
        Args:
            method: Abstention method ("threshold", "quantile", "adaptive")
        """
        self.method = method
        self.threshold = 0.5
    
    def calibrate(self, scores: List[float], labels: List[int], 
                  target_coverage: float = 0.7) -> float:
        """
        Calibrate abstention threshold on validation set.
        
        Args:
            scores: Detection scores from validation set
            labels: Ground truth labels (1 = hallucination, 0 = correct)
            target_coverage: Desired coverage (fraction of questions answered)
        
        Returns:
            Optimal threshold
        """
        if self.method == "threshold":
            # Find threshold that achieves target coverage
            # Higher threshold = more answers = less abstention
            sorted_scores = sorted(scores, reverse=True)
            k = int(len(sorted_scores) * target_coverage)
            threshold = sorted_scores[k] if k < len(sorted_scores) else 0.0
            self.threshold = threshold
            
        elif self.method == "quantile":
            # Use quantile of scores
            self.threshold = np.percentile(scores, (1 - target_coverage) * 100)
            
        elif self.method == "adaptive":
            # Adaptive threshold based on risk-coverage trade-off
            # Find threshold that minimizes risk while maintaining coverage
            best_threshold = 0.5
            best_risk = 1.0
            
            for threshold in np.arange(0.1, 0.9, 0.05):
                # Compute coverage and risk at this threshold
                answered = [i for i, s in enumerate(scores) if s <= threshold]
                if len(answered) < len(scores) * target_coverage:
                    continue
                
                # Risk on answered questions
                if len(answered) > 0:
                    risk = sum(labels[i] for i in answered) / len(answered)
                    if risk < best_risk:
                        best_risk = risk
                        best_threshold = threshold
            
            self.threshold = best_threshold
        
        return self.threshold
    
    def abstain(self, score: float) -> bool:
        """
        Decide whether to abstain for a given score.
        
        Args:
            score: Detection score (higher = more likely hallucination)
        
        Returns:
            True if should abstain, False if should answer
        """
        return score > self.threshold
    
    def evaluate(self, scores: List[float], labels: List[int]) -> Dict[str, float]:
        """
        Evaluate abstention performance.
        
        Args:
            scores: Detection scores
            labels: Ground truth (1 = hallucination, 0 = correct)
        
        Returns:
            Dictionary of metrics
        """
        n_total = len(scores)
        
        # Separate answered and abstained
        answered_indices = [i for i, s in enumerate(scores) if not self.abstain(s)]
        abstained_indices = [i for i, s in enumerate(scores) if self.abstain(s)]
        
        n_answered = len(answered_indices)
        n_abstained = len(abstained_indices)
        
        # Coverage: fraction of questions answered
        coverage = n_answered / n_total if n_total > 0 else 0
        
        # Risk: fraction of answered questions that are wrong
        if n_answered > 0:
            risk = sum(labels[i] for i in answered_indices) / n_answered
        else:
            risk = 1.0
        
        # Accuracy: fraction of answered questions that are correct
        accuracy = 1 - risk if n_answered > 0 else 0
        
        # Abstention accuracy: fraction of abstained questions that were actually wrong
        if n_abstained > 0:
            abstention_accuracy = sum(labels[i] for i in abstained_indices) / n_abstained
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


def compute_risk_coverage_curve(
    scores: List[float],
    labels: List[int],
    n_points: int = 20
) -> Dict[str, List[float]]:
    """
    Compute risk-coverage curve for different thresholds.
    
    Args:
        scores: Detection scores
        labels: Ground truth labels
        n_points: Number of points on the curve
    
    Returns:
        Dictionary with 'coverage' and 'risk' lists
    """
    # Sort scores and thresholds
    sorted_scores = sorted(set(scores))
    thresholds = np.linspace(min(sorted_scores), max(sorted_scores), n_points)
    
    coverages = []
    risks = []
    
    for threshold in thresholds:
        # At this threshold, answer if score <= threshold
        answered_indices = [i for i, s in enumerate(scores) if s <= threshold]
        
        coverage = len(answered_indices) / len(scores) if len(scores) > 0 else 0
        
        if len(answered_indices) > 0:
            risk = sum(labels[i] for i in answered_indices) / len(answered_indices)
        else:
            risk = 1.0
        
        coverages.append(coverage)
        risks.append(risk)
    
    return {
        "coverage": coverages,
        "risk": risks,
        "thresholds": thresholds.tolist()
    }


def compute_risk_coverage_auc(coverages: List[float], risks: List[float]) -> float:
    """
    Compute area under risk-coverage curve (lower = better).
    
    Args:
        coverages: Coverage values (increasing)
        risks: Risk values
    
    Returns:
        AUC value
    """
    # Sort by coverage
    sorted_pairs = sorted(zip(coverages, risks))
    coverages_sorted = [p[0] for p in sorted_pairs]
    risks_sorted = [p[1] for p in sorted_pairs]
    
    # Compute AUC using trapezoidal rule
    auc = 0.0
    for i in range(1, len(coverages_sorted)):
        dx = coverages_sorted[i] - coverages_sorted[i-1]
        avg_risk = (risks_sorted[i] + risks_sorted[i-1]) / 2
        auc += dx * avg_risk
    
    return auc


def run_abstention_experiment(
    detection_scores_file: str,
    output_dir: str,
    target_coverage: float = 0.7,
    methods: List[str] = ["threshold", "quantile", "adaptive"]
):
    """
    Run abstention experiment.
    
    Args:
        detection_scores_file: Path to detection scores JSON
        output_dir: Directory to save results
        target_coverage: Target coverage for calibration
        methods: Abstention methods to evaluate
    """
    print(f"\n{'='*60}")
    print(f"Running Abstention Experiment")
    print(f"{'='*60}\n")
    
    # Load detection scores
    with open(detection_scores_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    scores = data['scores']
    labels = data['labels']
    
    print(f"Loaded {len(scores)} samples")
    print(f"  Hallucinations: {sum(labels)}")
    print(f"  Correct: {len(labels) - sum(labels)}")
    
    # Run each abstention method
    all_results = {}
    
    for method in methods:
        print(f"\nEvaluating {method} abstention...")
        
        # Create abstention mechanism
        abstainer = AbstentionMechanism(method=method)
        
        # Calibrate on first half of data
        n_calib = len(scores) // 2
        calib_scores = scores[:n_calib]
        calib_labels = labels[:n_calib]
        
        threshold = abstainer.calibrate(calib_scores, calib_labels, target_coverage)
        print(f"  Calibrated threshold: {threshold:.3f}")
        
        # Evaluate on second half
        eval_scores = scores[n_calib:]
        eval_labels = labels[n_calib:]
        
        metrics = abstainer.evaluate(eval_scores, eval_labels)
        all_results[method] = metrics
        
        print(f"  Coverage: {metrics['coverage']:.3f}")
        print(f"  Risk: {metrics['risk']:.3f}")
        print(f"  Accuracy: {metrics['accuracy']:.3f}")
        print(f"  Abstention Accuracy: {metrics['abstention_accuracy']:.3f}")
    
    # Compute risk-coverage curve
    print("\nComputing risk-coverage curve...")
    rc_curve = compute_risk_coverage_curve(scores, labels)
    rc_auc = compute_risk_coverage_auc(rc_curve['coverage'], rc_curve['risk'])
    print(f"  Risk-Coverage AUC: {rc_auc:.3f}")
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, "abstention_results.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            "results": all_results,
            "risk_coverage_curve": rc_curve,
            "risk_coverage_auc": rc_auc
        }, f, ensure_ascii=False, indent=2)
    
    print(f"\nResults saved to {output_file}")
    
    return all_results, rc_curve, rc_auc


def main():
    parser = argparse.ArgumentParser(description="Run abstention experiments")
    parser.add_argument("--detection_scores", type=str, required=True,
                        help="Path to detection scores JSON file")
    parser.add_argument("--output_dir", type=str, default="results/abstention",
                        help="Directory to save results")
    parser.add_argument("--target_coverage", type=float, default=0.7,
                        help="Target coverage for calibration")
    parser.add_argument("--methods", type=str, nargs="+",
                        default=["threshold", "quantile", "adaptive"],
                        help="Abstention methods to evaluate")
    args = parser.parse_args()
    
    run_abstention_experiment(
        detection_scores_file=args.detection_scores,
        output_dir=args.output_dir,
        target_coverage=args.target_coverage,
        methods=args.methods
    )


if __name__ == "__main__":
    main()
