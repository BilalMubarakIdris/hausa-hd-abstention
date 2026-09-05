"""
Combined Detection + Abstention Pipeline
Full pipeline for Hausa hallucination detection and abstention.

Usage:
    python run_combined.py --model_name meta-llama/Llama-3.1-8B-Instruct --language Hausa

Author: Bilal Mubarak Idris
"""

import os
import sys
import json
import csv
import argparse
import time
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
from sklearn.metrics import roc_auc_score, f1_score

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from utils import load_prompts, format_chat_prompt


class DetectionAbstentionPipeline:
    """
    Two-stage pipeline:
    Stage 1: Hallucination Detection
    Stage 2: Uncertainty-Aware Abstention
    """
    
    def __init__(self, detection_method: str = "selfcheck", abstention_method: str = "threshold"):
        """
        Initialize pipeline.
        
        Args:
            detection_method: Detection method ("selfcheck", "entropy", "artifacts")
            abstention_method: Abstention method ("threshold", "quantile", "adaptive")
        """
        self.detection_method = detection_method
        self.abstention_method = abstention_method
        self.threshold = 0.5
    
    def detect_hallucination(self, responses: List[str], **kwargs) -> float:
        """
        Stage 1: Detect hallucination.
        
        Args:
            responses: Multiple responses from model
        
        Returns:
            Hallucination score (higher = more likely hallucination)
        """
        if self.detection_method == "selfcheck":
            return self._selfcheck_detection(responses)
        elif self.detection_method == "entropy":
            return self._entropy_detection(responses)
        elif self.detection_method == "artifacts":
            return self._artifacts_detection(responses)
        else:
            raise ValueError(f"Unknown detection method: {self.detection_method}")
    
    def _selfcheck_detection(self, responses: List[str]) -> float:
        """SelfCheckGPT-style detection."""
        if len(responses) < 2:
            return 0.0
        
        reference = responses[0]
        samples = responses[1:]
        
        scores = []
        for sample in samples:
            ref_tokens = set(reference.lower().split())
            sample_tokens = set(sample.lower().split())
            
            if len(ref_tokens) == 0:
                scores.append(1.0)
                continue
            
            intersection = ref_tokens & sample_tokens
            union = ref_tokens | sample_tokens
            similarity = len(intersection) / len(union) if len(union) > 0 else 0
            scores.append(1 - similarity)
        
        return float(np.mean(scores))
    
    def _entropy_detection(self, responses: List[str]) -> float:
        """Semantic entropy detection."""
        if len(responses) < 2:
            return 0.0
        
        clusters = {}
        for resp in responses:
            words = resp.lower().split()[:3]
            key = ' '.join(words)
            clusters[key] = clusters.get(key, 0) + 1
        
        total = len(responses)
        entropy = 0.0
        for count in clusters.values():
            prob = count / total
            if prob > 0:
                entropy -= prob * np.log2(prob)
        
        max_entropy = np.log2(len(clusters)) if len(clusters) > 1 else 1
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0
        
        return float(normalized_entropy)
    
    def _artifacts_detection(self, responses: List[str]) -> float:
        """Model artifacts detection (simplified)."""
        if len(responses) < 2:
            return 0.0
        
        lengths = [len(r.split()) for r in responses]
        mean_len = np.mean(lengths)
        std_len = np.std(lengths)
        
        cv = std_len / mean_len if mean_len > 0 else 0
        return float(min(cv, 1.0))
    
    def calibrate_threshold(
        self,
        scores: List[float],
        labels: List[int],
        target_coverage: float = 0.7
    ) -> float:
        """
        Calibrate abstention threshold.
        
        Args:
            scores: Detection scores on calibration set
            labels: Ground truth on calibration set
            target_coverage: Desired coverage
        
        Returns:
            Optimal threshold
        """
        sorted_scores = sorted(scores, reverse=True)
        k = int(len(sorted_scores) * target_coverage)
        self.threshold = sorted_scores[k] if k < len(sorted_scores) else 0.0
        return self.threshold
    
    def decide(self, score: float) -> Dict[str, any]:
        """
        Stage 2: Decide whether to answer or abstain.
        
        Args:
            score: Detection score from Stage 1
        
        Returns:
            Dictionary with decision and confidence
        """
        if score > self.threshold:
            return {
                "decision": "abstain",
                "response": "Baƙa Sani",  # I don't know in Hausa
                "confidence": 1 - score
            }
        else:
            return {
                "decision": "answer",
                "confidence": 1 - score
            }
    
    def process_question(
        self,
        model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        prompt: str,
        num_generations: int = 5
    ) -> Dict[str, any]:
        """
        Process a single question through the pipeline.
        
        Args:
            model: Language model
            tokenizer: Tokenizer
            prompt: Input prompt
            num_generations: Number of samples to generate
        
        Returns:
            Dictionary with detection score, decision, and response
        """
        # Generate multiple responses
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        responses = []
        with torch.no_grad():
            for _ in range(num_generations):
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=50,
                    temperature=1.0,
                    do_sample=True,
                    top_p=0.9,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )
                response = tokenizer.decode(
                    outputs[0][inputs['input_ids'].shape[1]:],
                    skip_special_tokens=True
                )
                responses.append(response.strip())
        
        # Stage 1: Detection
        detection_score = self.detect_hallucination(responses)
        
        # Stage 2: Abstention decision
        decision = self.decide(detection_score)
        
        # Get primary response
        primary_response = responses[0] if decision["decision"] == "answer" else decision["response"]
        
        return {
            "detection_score": detection_score,
            "decision": decision["decision"],
            "response": primary_response,
            "confidence": decision["confidence"],
            "all_responses": responses
        }


def run_combined_experiment(
    model_name: str,
    language: str,
    data_dir: str,
    output_dir: str,
    detection_method: str = "selfcheck",
    num_samples: int = 100,
    num_generations: int = 5,
    categories: List[str] = ["capitals", "country", "official_language"]
):
    """
    Run combined detection + abstention experiment.
    
    Args:
        model_name: HuggingFace model name
        language: Language to evaluate
        data_dir: Directory containing data
        output_dir: Directory to save results
        detection_method: Detection method to use
        num_samples: Number of samples per category
        num_generations: Number of generations per sample
        categories: Categories to evaluate
    """
    print(f"\n{'='*60}")
    print(f"Running Combined Detection + Abstention Pipeline")
    print(f"Model: {model_name}")
    print(f"Language: {language}")
    print(f"Detection: {detection_method}")
    print(f"{'='*60}\n")
    
    # Load model
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()
    
    # Load prompts
    prompts_file = os.path.join(os.path.dirname(data_dir), "prompts", "mTREx_prompts.json")
    prompts = load_prompts(prompts_file)
    
    # Initialize pipeline
    pipeline = DetectionAbstentionPipeline(detection_method=detection_method)
    
    # Calibration data (first 20% of each category)
    print("Calibrating threshold...")
    calib_scores = []
    calib_labels = []
    
    for category in categories[:1]:  # Use first category for calibration
        data_file = os.path.join(data_dir, f"{category}.csv")
        if not os.path.exists(data_file):
            continue
        
        rows = []
        with open(data_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                if len(row) >= 2:
                    rows.append({'source': row[0].strip(), 'target': row[1].strip()})
                if len(rows) >= 50:  # Calibration samples
                    break
        
        for row in rows:
            source = row['source']
            target = row['target']
            
            lang_prompts = prompts.get(language, prompts.get("English"))
            prompt_template = lang_prompts.get(category, {})
            user_message = prompt_template.get('user', '').format(source=source)
            system_message = lang_prompts.get('system', '')
            prompt = f"{system_message}\n\n{user_message}"
            
            result = pipeline.process_question(model, tokenizer, prompt, num_generations)
            
            # Check if correct
            target_phrases = [p.strip().lower() for p in target.split('<OR>')]
            correct = any(phrase in result['response'].lower() for phrase in target_phrases)
            
            calib_scores.append(result['detection_score'])
            calib_labels.append(1 - int(correct))  # 1 = hallucination
    
    # Calibrate threshold
    threshold = pipeline.calibrate_threshold(calib_scores, calib_labels, target_coverage=0.7)
    print(f"Calibrated threshold: {threshold:.3f}")
    
    # Run evaluation
    all_results = {}
    
    for category in categories:
        print(f"\nEvaluating {category}...")
        
        data_file = os.path.join(data_dir, f"{category}.csv")
        if not os.path.exists(data_file):
            print(f"  Data file not found: {data_file}")
            continue
        
        rows = []
        with open(data_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                if len(row) >= 2:
                    rows.append({'source': row[0].strip(), 'target': row[1].strip()})
                if len(rows) >= num_samples:
                    break
        
        print(f"  Loaded {len(rows)} samples")
        
        # Process each sample
        scores = []
        labels = []
        decisions = []
        responses = []
        
        for i, row in enumerate(rows):
            source = row['source']
            target = row['target']
            
            lang_prompts = prompts.get(language, prompts.get("English"))
            prompt_template = lang_prompts.get(category, {})
            user_message = prompt_template.get('user', '').format(source=source)
            system_message = lang_prompts.get('system', '')
            prompt = f"{system_message}\n\n{user_message}"
            
            result = pipeline.process_question(model, tokenizer, prompt, num_generations)
            
            # Check if correct
            target_phrases = [p.strip().lower() for p in target.split('<OR>')]
            correct = any(phrase in result['response'].lower() for phrase in target_phrases)
            
            scores.append(result['detection_score'])
            labels.append(1 - int(correct))
            decisions.append(result['decision'])
            responses.append(result['response'])
            
            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(rows)} samples...")
        
        # Compute metrics
        n_total = len(scores)
        answered_idx = [i for i, d in enumerate(decisions) if d == "answer"]
        abstained_idx = [i for i, d in enumerate(decisions) if d == "abstain"]
        
        coverage = len(answered_idx) / n_total if n_total > 0 else 0
        risk = sum(labels[i] for i in answered_idx) / len(answered_idx) if len(answered_idx) > 0 else 1.0
        accuracy = 1 - risk if len(answered_idx) > 0 else 0
        
        # Detection AUROC
        try:
            auroc = roc_auc_score(labels, scores)
        except:
            auroc = 0.0
        
        category_results = {
            "auroc": auroc,
            "coverage": coverage,
            "risk": risk,
            "accuracy": accuracy,
            "n_total": n_total,
            "n_answered": len(answered_idx),
            "n_abstained": len(abstained_idx)
        }
        
        all_results[category] = category_results
        
        print(f"  AUROC: {auroc:.3f}")
        print(f"  Coverage: {coverage:.3f}")
        print(f"  Risk: {risk:.3f}")
        print(f"  Accuracy: {accuracy:.3f}")
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"combined_{model_name.split('/')[-1]}_{language}.json")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    print(f"\nResults saved to {output_file}")
    
    return all_results


def main():
    parser = argparse.ArgumentParser(description="Run combined detection + abstention pipeline")
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.1-8B-Instruct",
                        help="HuggingFace model name")
    parser.add_argument("--language", type=str, choices=["English", "Hausa"], required=True,
                        help="Language to evaluate")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory containing data")
    parser.add_argument("--output_dir", type=str, default="results/combined",
                        help="Directory to save results")
    parser.add_argument("--detection_method", type=str, default="selfcheck",
                        choices=["selfcheck", "entropy", "artifacts"],
                        help="Detection method to use")
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Number of samples per category")
    parser.add_argument("--num_generations", type=int, default=5,
                        help="Number of generations per sample")
    parser.add_argument("--categories", type=str, nargs="+",
                        default=["capitals", "country", "official_language"],
                        help="Categories to evaluate")
    args = parser.parse_args()
    
    run_combined_experiment(
        model_name=args.model_name,
        language=args.language,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        detection_method=args.detection_method,
        num_samples=args.num_samples,
        num_generations=args.num_generations,
        categories=args.categories
    )


if __name__ == "__main__":
    main()
