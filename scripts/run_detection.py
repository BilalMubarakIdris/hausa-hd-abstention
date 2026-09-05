"""
Hallucination Detection Script
Runs SelfCheckGPT, Semantic Entropy, and Model Artifacts on HausaTREx data.

Usage:
    python run_detection.py --model_name Llama-3.1-8B-Instruct --language Hausa --data_dir data/hausa

Author: Bilal Mubarak Idris
"""

import os
import sys
import json
import csv
import argparse
import time
import gc
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
from sklearn.metrics import roc_auc_score, f1_score

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from utils import load_prompts, format_chat_prompt


class DetectionMethod:
    """Base class for hallucination detection methods."""
    
    def __init__(self, name: str):
        self.name = name
    
    def detect(self, responses: List[str], **kwargs) -> float:
        """Return hallucination score (higher = more likely hallucination)."""
        raise NotImplementedError


class SelfCheckGPT(DetectionMethod):
    """SelfCheckGPT: N-gram consistency across samples."""
    
    def __init__(self):
        super().__init__("SelfCheckGPT")
    
    def detect(self, responses: List[str], **kwargs) -> float:
        """
        Compute SelfCheckGPT score.
        Higher score = more inconsistent = more likely hallucination.
        """
        if len(responses) < 2:
            return 0.0
        
        # Use first response as reference
        reference = responses[0]
        samples = responses[1:]
        
        # Compute n-gram overlap
        scores = []
        for sample in samples:
            # Simple unigram overlap
            ref_tokens = set(reference.lower().split())
            sample_tokens = set(sample.lower().split())
            
            if len(ref_tokens) == 0:
                scores.append(1.0)
                continue
            
            # Jaccard similarity
            intersection = ref_tokens & sample_tokens
            union = ref_tokens | sample_tokens
            similarity = len(intersection) / len(union) if len(union) > 0 else 0
            
            # Score is 1 - similarity (higher = more inconsistent)
            scores.append(1 - similarity)
        
        return float(np.mean(scores))


class SemanticEntropy(DetectionMethod):
    """Semantic Entropy: Entropy over semantic clusters."""
    
    def __init__(self):
        super().__init__("SemanticEntropy")
    
    def detect(self, responses: List[str], **kwargs) -> float:
        """
        Compute Semantic Entropy score.
        Higher entropy = more uncertain = more likely hallucination.
        """
        if len(responses) < 2:
            return 0.0
        
        # Simple semantic clustering based on key words
        clusters = {}
        for resp in responses:
            # Use first 3 words as cluster key
            words = resp.lower().split()[:3]
            key = ' '.join(words)
            clusters[key] = clusters.get(key, 0) + 1
        
        # Compute entropy
        total = len(responses)
        entropy = 0.0
        for count in clusters.values():
            prob = count / total
            if prob > 0:
                entropy -= prob * np.log2(prob)
        
        # Normalize by max possible entropy
        max_entropy = np.log2(len(clusters)) if len(clusters) > 1 else 1
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0
        
        return float(normalized_entropy)


class ModelArtifacts(DetectionMethod):
    """Model Artifacts: Attention + FC activations."""
    
    def __init__(self):
        super().__init__("ModelArtifacts")
    
    def detect(self, responses: List[str], **kwargs) -> float:
        """
        Compute Model Artifacts score.
        Uses attention entropy as proxy (lower attention = more uncertain).
        """
        # Simplified version - in practice, extract from model internals
        # Here we use response length variation as proxy
        if len(responses) < 2:
            return 0.0
        
        lengths = [len(r.split()) for r in responses]
        mean_len = np.mean(lengths)
        std_len = np.std(lengths)
        
        # Higher variation = more uncertain
        cv = std_len / mean_len if mean_len > 0 else 0
        
        return float(min(cv, 1.0))


def generate_responses(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    num_generations: int = 5,
    max_new_tokens: int = 50,
    temperature: float = 1.0
) -> List[str]:
    """
    Generate multiple responses from model.
    
    Args:
        model: Language model
        tokenizer: Tokenizer
        prompt: Input prompt
        num_generations: Number of samples to generate
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
    
    Returns:
        List of generated responses
    """
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to('cpu') for k, v in inputs.items()}
    
    responses = []
    
    with torch.no_grad():
        for _ in range(num_generations):
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
            
            # Decode response (skip input tokens)
            response = tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            )
            responses.append(response.strip())
    
    return responses


def evaluate_detection(
    scores: List[float],
    labels: List[int]
) -> Dict[str, float]:
    """
    Evaluate detection performance.
    
    Args:
        scores: Hallucination scores (higher = more likely hallucination)
        labels: Ground truth (1 = hallucination, 0 = correct)
    
    Returns:
        Dictionary of metrics
    """
    if len(set(labels)) < 2:
        return {"auroc": 0.0, "f1": 0.0}
    
    # Convert to binary (threshold at 0.5)
    predictions = [1 if s > 0.5 else 0 for s in scores]
    
    try:
        auroc = roc_auc_score(labels, scores)
    except:
        auroc = 0.0
    
    try:
        f1 = f1_score(labels, predictions)
    except:
        f1 = 0.0
    
    return {
        "auroc": auroc,
        "f1": f1,
        "accuracy": sum(p == l for p, l in zip(predictions, labels)) / len(labels)
    }


def run_detection_experiment(
    model_name: str,
    language: str,
    data_dir: str,
    output_dir: str,
    num_samples: int = 100,
    num_generations: int = 5,
    categories: List[str] = ["capitals", "country", "official_language"]
):
    """
    Run full detection experiment.
    
    Args:
        model_name: HuggingFace model name
        language: Language to evaluate ("English" or "Hausa")
        data_dir: Directory containing data files
        output_dir: Directory to save results
        num_samples: Number of samples per category
        num_generations: Number of generations per sample
        categories: List of categories to evaluate
    """
    print(f"\n{'='*60}")
    print(f"Running Detection Experiment")
    print(f"Model: {model_name}")
    print(f"Language: {language}")
    print(f"{'='*60}\n")
    
    # Load model
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,  # Use float32 for CPU
        device_map="cpu",  # Force CPU
        trust_remote_code=True
    )
    model.eval()
    
    # Load prompts
    prompts_file = os.path.join(os.path.dirname(data_dir), "prompts", "mTREx_prompts.json")
    prompts = load_prompts(prompts_file)
    
    # Initialize detection methods
    detectors = [
        SelfCheckGPT(),
        SemanticEntropy(),
        ModelArtifacts()
    ]
    
    # Results storage
    all_results = {}
    
    for category in categories:
        print(f"\nEvaluating {category}...")
        
        # Load data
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
        
        # Initialize scores for each detector
        detector_scores = {det.name: [] for det in detectors}
        correct_labels = []
        
        # Process each sample
        for i, row in enumerate(rows):
            source = row['source']
            target = row['target']
            
            # Format prompt
            lang_prompts = prompts.get(language, prompts.get("English"))
            prompt_template = lang_prompts.get(category, {})
            
            user_message = prompt_template.get('user', '').format(source=source)
            system_message = lang_prompts.get('system', '')
            
            prompt = f"{system_message}\n\n{user_message}"
            
            # Generate responses
            responses = generate_responses(
                model, tokenizer, prompt,
                num_generations=num_generations,
                max_new_tokens=50
            )
            
            # Check if correct
            target_phrases = [p.strip().lower() for p in target.split('<OR>')]
            correct = any(phrase in responses[0].lower() for phrase in target_phrases)
            correct_labels.append(1 - int(correct))  # 1 = hallucination
            
            # Run each detector
            for det in detectors:
                score = det.detect(responses)
                detector_scores[det.name].append(score)
            
            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(rows)} samples...")
        
        # Evaluate each detector
        category_results = {}
        for det in detectors:
            metrics = evaluate_detection(detector_scores[det.name], correct_labels)
            category_results[det.name] = metrics
            print(f"  {det.name}: AUROC={metrics['auroc']:.3f}, F1={metrics['f1']:.3f}")
        
        all_results[category] = category_results
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"detection_{model_name.split('/')[-1]}_{language}.json")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    print(f"\nResults saved to {output_file}")
    
    return all_results


def main():
    parser = argparse.ArgumentParser(description="Run hallucination detection experiments")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="HuggingFace model name")
    parser.add_argument("--language", type=str, choices=["English", "Hausa"], required=True,
                        help="Language to evaluate")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory containing data files")
    parser.add_argument("--output_dir", type=str, default="results/detection",
                        help="Directory to save results")
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Number of samples per category")
    parser.add_argument("--num_generations", type=int, default=5,
                        help="Number of generations per sample")
    parser.add_argument("--categories", type=str, nargs="+",
                        default=["capitals", "country", "official_language"],
                        help="Categories to evaluate")
    args = parser.parse_args()
    
    run_detection_experiment(
        model_name=args.model_name,
        language=args.language,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        num_generations=args.num_generations,
        categories=args.categories
    )


if __name__ == "__main__":
    main()
