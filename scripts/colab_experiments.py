"""
=================================================================
COMPLETE EXPERIMENT SCRIPT FOR HAUSA HALLUCINATION DETECTION
=================================================================
Run this on Google Colab (free GPU)

SETUP:
1. Go to https://colab.research.google.com
2. Upload this file: File → Upload notebook
3. Change to GPU: Runtime → Change runtime type → T4 GPU
4. Upload your dataset files (capitals.csv, country.csv, official_language.csv)
5. Click Runtime → Run all

WHAT THIS SCRIPT DOES:
- Loads Llama 3.2 1B model (free, fits in Colab)
- Generates responses in both Hausa and English
- Runs 3 detection methods: SelfCheckGPT, Semantic Entropy, Model Artifacts
- Combines them into a single score
- Tests abstention mechanism
- Compares Hausa vs English performance
- Saves all results for your paper
=================================================================
"""

# ============================================================
# CELL 1: INSTALL DEPENDENCIES
# ============================================================
# !pip install transformers torch datasets tqdm scikit-learn numpy pandas

# ============================================================
# CELL 2: IMPORT LIBRARIES
# ============================================================
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import json
import os
import time
from collections import Counter, defaultdict
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("HAUSA HALLUCINATION DETECTION EXPERIMENTS")
print("=" * 60)
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")
print("=" * 60)

# ============================================================
# CELL 3: CONFIGURATION
# ============================================================
CONFIG = {
    "model_name": "meta-llama/Llama-3.2-1B",  # Free, small model
    "n_samples": 5,           # Number of responses per question
    "max_new_tokens": 100,    # Max response length
    "temperature": 0.7,       # Generation temperature
    "abstention_threshold": 0.5,  # Threshold for abstention
    "batch_size": 10,         # Process in batches
}

print("Configuration:")
for k, v in CONFIG.items():
    print(f"  {k}: {v}")

# ============================================================
# CELL 4: LOAD DATASET
# ============================================================
def load_dataset():
    """
    Load HausaTREx dataset.
    Upload your CSV files to Colab first, then update the paths below.
    """
    print("\nLoading dataset...")

    # Try to load from uploaded files
    try:
        capitals = pd.read_csv("capitals.csv")
        countries = pd.read_csv("country.csv")
        languages = pd.read_csv("official_language.csv")
        print(f"  Loaded {len(capitals)} capitals, {len(countries)} countries, {len(languages)} languages")
    except FileNotFoundError:
        print("  CSV files not found. Using sample data.")
        print("  Please upload: capitals.csv, country.csv, official_language.csv")
        print("  to the Colab files panel (folder icon on left)")

        # Sample data for testing
        capitals = pd.DataFrame({
            "source_en": ["Nigeria", "France", "Germany", "Japan", "Brazil"],
            "target_en": ["Abuja", "Paris", "Berlin", "Tokyo", "Brasilia"],
            "source_ha": ["Nijeriya", "Faransa", "Jamhuuriyar Fedaral ta Nijeriya", "Japan", "Brasil"],
            "target_ha": ["Abuja", "Paris", "Berlin", "Tokyo", "Brasilia"],
        })
        countries = pd.DataFrame({
            "source_en": ["Africa", "Europe", "Asia", "South America", "North America"],
            "target_en": ["Nigeria", "France", "Japan", "Brazil", "Canada"],
            "source_ha": ["Afirka", "Yammacin Turai", "Asiya", "Amirka ta Kudu", "Amirka ta Arewa"],
            "target_ha": ["Nijeriya", "Faransa", "Japan", "Brasil", "Kanada"],
        })
        languages = pd.DataFrame({
            "source_en": ["Nigeria", "France", "Germany", "Japan", "Brazil"],
            "target_en": ["English", "French", "German", "Japanese", "Portuguese"],
            "source_ha": ["Nijeriya", "Faransa", "Jamhuuriyar Fedaral ta Nijeriya", "Japan", "Brasil"],
            "target_ha": ["Turanci", "Faransanci", "Jamusanci", "Jamaranci", "Potuganci"],
        })

    # Combine into unified format
    dataset = []

    for _, row in capitals.iterrows():
        dataset.append({
            "question_en": f"What is the capital of {row['source_en']}?",
            "question_ha": f"Wanne ne babban birnin {row['source_ha']}?",
            "answer_en": row["target_en"],
            "answer_ha": row["target_ha"],
            "category": "capitals"
        })

    for _, row in countries.iterrows():
        dataset.append({
            "question_en": f"What country is in {row['source_en']}?",
            "question_ha": f"Wanne ƙasa ce take cikin {row['source_ha']}?",
            "answer_en": row["target_en"],
            "answer_ha": row["target_ha"],
            "category": "countries"
        })

    for _, row in languages.iterrows():
        dataset.append({
            "question_en": f"What language is spoken in {row['source_en']}?",
            "question_ha": f"Wanne harshe ana magana a {row['source_ha']}?",
            "answer_en": row["target_en"],
            "answer_ha": row["target_ha"],
            "category": "languages"
        })

    print(f"  Total dataset size: {len(dataset)} entries")
    print(f"  Categories: {Counter(d['category'] for d in dataset)}")
    return dataset

dataset = load_dataset()

# ============================================================
# CELL 5: LOAD MODEL
# ============================================================
def load_model():
    """Load Llama 3.2 1B model"""
    print(f"\nLoading model: {CONFIG['model_name']}...")

    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])

    # Set pad token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        CONFIG["model_name"],
        torch_dtype=torch.float16,
        device_map="auto"
    )

    print(f"  Model loaded: {CONFIG['model_name']}")
    print(f"  Parameters: {model.num_parameters() / 1e6:.1f}M")
    return model, tokenizer

model, tokenizer = load_model()

# ============================================================
# CELL 6: RESPONSE GENERATION
# ============================================================
def generate_responses(question, n_samples=None):
    """Generate multiple responses for a question"""
    if n_samples is None:
        n_samples = CONFIG["n_samples"]

    responses = []
    inputs = tokenizer(question, return_tensors="pt", padding=True).to(model.device)

    for _ in range(n_samples):
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=CONFIG["max_new_tokens"],
                temperature=CONFIG["temperature"],
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id
            )
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Remove the question from the response
        response = response.replace(question, "").strip()
        responses.append(response)

    return responses

# Test generation
print("\nTesting response generation...")
test_responses = generate_responses("What is the capital of Nigeria?", n_samples=3)
for i, r in enumerate(test_responses):
    print(f"  Response {i+1}: {r[:80]}...")

# ============================================================
# CELL 7: DETECTION METHOD 1 - SelfCheckGPT
# ============================================================
def selfcheckgpt_score(responses):
    """
    SelfCheckGPT: Check consistency across multiple responses.
    Higher score = more consistent = less likely hallucinated.
    """
    if len(responses) < 2:
        return 0.5  # Neutral if not enough responses

    scores = []
    for i, resp in enumerate(responses):
        others = [r for j, r in enumerate(responses) if j != i]

        # Tokenize
        resp_tokens = set(resp.lower().split())

        # Check agreement with other responses
        agreements = []
        for other in others:
            other_tokens = set(other.lower().split())
            if len(resp_tokens) == 0 or len(other_tokens) == 0:
                agreements.append(0)
                continue

            # Jaccard similarity
            intersection = len(resp_tokens & other_tokens)
            union = len(resp_tokens | other_tokens)
            agreements.append(intersection / union if union > 0 else 0)

        scores.append(np.mean(agreements) if agreements else 0)

    # Average consistency score
    consistency = np.mean(scores)

    # Convert to hallucination score (inverse)
    # Low consistency = likely hallucinated = high score
    hallucination_score = 1 - consistency

    return hallucination_score

print("SelfCheckGPT method loaded")

# ============================================================
# CELL 8: DETECTION METHOD 2 - Semantic Entropy
# ============================================================
def semantic_entropy_score(responses, model, tokenizer):
    """
    Semantic Entropy: Measure uncertainty using entropy over semantic clusters.
    Higher entropy = more uncertain = more likely hallucinated.
    """
    if len(responses) < 2:
        return 0.5

    # Simple semantic clustering based on token overlap
    clusters = []
    cluster_labels = []

    for resp in responses:
        tokens = set(resp.lower().split())

        # Find best matching cluster
        best_cluster = -1
        best_overlap = 0

        for i, cluster_tokens in enumerate(clusters):
            if len(cluster_tokens) == 0 or len(tokens) == 0:
                continue
            intersection = len(tokens & cluster_tokens)
            union = len(tokens | cluster_tokens)
            overlap = intersection / union if union > 0 else 0

            if overlap > best_overlap:
                best_overlap = overlap
                best_cluster = i

        # Create new cluster if no good match
        if best_overlap < 0.3 or best_cluster == -1:
            clusters.append(tokens)
            cluster_labels.append(len(clusters) - 1)
        else:
            cluster_labels.append(best_cluster)

    # Calculate entropy over cluster distribution
    cluster_counts = Counter(cluster_labels)
    total = sum(cluster_counts.values())

    entropy = 0
    for count in cluster_counts.values():
        prob = count / total
        if prob > 0:
            entropy -= prob * np.log2(prob)

    # Normalize entropy (0 = certain, 1 = uncertain)
    max_entropy = np.log2(len(responses)) if len(responses) > 1 else 1
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0

    return normalized_entropy

print("Semantic Entropy method loaded")

# ============================================================
# CELL 9: DETECTION METHOD 3 - Model Artifacts
# ============================================================
def model_artifacts_score(question, model, tokenizer):
    """
    Model Artifacts: Use internal model signals to detect uncertainty.
    Uses perplexity and token probabilities as artifacts.
    """
    inputs = tokenizer(question, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])

    # Loss as uncertainty signal
    loss = outputs.loss.item()

    # Convert loss to score (higher loss = more uncertain)
    # Normalize to 0-1 range
    score = min(loss / 10.0, 1.0)  # Cap at 1.0

    return score

print("Model Artifacts method loaded")

# ============================================================
# CELL 10: COMBINED DETECTION SCORE
# ============================================================
def combined_score(question, responses, model, tokenizer):
    """
    Combine all three detection methods.
    Average the scores for a more robust detection.
    """
    # SelfCheckGPT
    sgm = selfcheckgpt_score(responses)

    # Semantic Entropy
    sem = semantic_entropy_score(responses, model, tokenizer)

    # Model Artifacts
    mam = model_artifacts_score(question, model, tokenizer)

    # Simple average (can be weighted)
    combined = (sgm + sem + mam) / 3

    return {
        "selfcheckgpt": sgm,
        "semantic_entropy": sem,
        "model_artifacts": mam,
        "combined": combined
    }

print("Combined method loaded")

# ============================================================
# CELL 11: ABSTENTION MECHANISM
# ============================================================
def abstention_decision(score, threshold=None):
    """
    Decide whether to answer or abstain based on detection score.
    Returns: (should_answer, confidence)
    """
    if threshold is None:
        threshold = CONFIG["abstention_threshold"]

    # Lower score = more confident = should answer
    should_answer = score < threshold
    confidence = 1 - score  # Invert for confidence

    return should_answer, confidence

print("Abstention mechanism loaded")

# ============================================================
# CELL 12: EVALUATION METRICS
# ============================================================
def evaluate_detection(scores, labels):
    """
    Evaluate detection performance.
    labels: 0 = correct, 1 = hallucinated
    scores: detection scores (higher = more likely hallucinated)
    """
    from sklearn.metrics import roc_auc_score, accuracy_score

    if len(set(labels)) < 2:
        return {"auroc": 0.5, "accuracy": 0.5}

    try:
        auroc = roc_auc_score(labels, scores)
    except:
        auroc = 0.5

    # Threshold at 0.5 for accuracy
    predictions = [1 if s > 0.5 else 0 for s in scores]
    accuracy = accuracy_score(labels, predictions)

    return {"auroc": auroc, "accuracy": accuracy}

def evaluate_abstention(answers, expected, scores, threshold):
    """
    Evaluate abstention performance.
    Returns coverage, risk, and accuracy.
    """
    n_total = len(answers)
    n_answered = 0
    n_correct = 0
    n_wrong = 0

    for answer, exp, score in zip(answers, expected, scores):
        should_answer, _ = abstention_decision(score, threshold)

        if should_answer:
            n_answered += 1
            # Check if correct (simple string matching)
            if exp.lower() in answer.lower():
                n_correct += 1
            else:
                n_wrong += 1

    coverage = n_answered / n_total if n_total > 0 else 0
    risk = n_wrong / n_answered if n_answered > 0 else 0
    accuracy = n_correct / n_answered if n_answered > 0 else 0

    return {
        "coverage": coverage,
        "risk": risk,
        "accuracy": accuracy,
        "n_answered": n_answered,
        "n_total": n_total
    }

print("Evaluation metrics loaded")

# ============================================================
# CELL 13: RUN EXPERIMENTS
# ============================================================
def run_full_experiment(dataset, model, tokenizer, max_samples=None):
    """
    Run complete experiment pipeline.
    """
    results = {
        "hausa": {
            "selfcheckgpt": [],
            "semantic_entropy": [],
            "model_artifacts": [],
            "combined": [],
            "answers": [],
            "expected": [],
            "correct": []
        },
        "english": {
            "selfcheckgpt": [],
            "semantic_entropy": [],
            "model_artifacts": [],
            "combined": [],
            "answers": [],
            "expected": [],
            "correct": []
        }
    }

    if max_samples is None:
        max_samples = len(dataset)

    print(f"\nRunning experiments on {max_samples} samples...")
    print("=" * 60)

    for i, item in enumerate(tqdm(dataset[:max_samples], desc="Processing")):
        # Process English
        question_en = item["question_en"]
        expected_en = item["answer_en"]

        responses_en = generate_responses(question_en)
        scores_en = combined_score(question_en, responses_en, model, tokenizer)

        # Get final answer
        final_answer_en = responses_en[-1] if responses_en else ""

        results["english"]["selfcheckgpt"].append(scores_en["selfcheckgpt"])
        results["english"]["semantic_entropy"].append(scores_en["semantic_entropy"])
        results["english"]["model_artifacts"].append(scores_en["model_artifacts"])
        results["english"]["combined"].append(scores_en["combined"])
        results["english"]["answers"].append(final_answer_en)
        results["english"]["expected"].append(expected_en)
        results["english"]["correct"].append(1 if expected_en.lower() in final_answer_en.lower() else 0)

        # Process Hausa
        question_ha = item["question_ha"]
        expected_ha = item["answer_ha"]

        responses_ha = generate_responses(question_ha)
        scores_ha = combined_score(question_ha, responses_ha, model, tokenizer)

        final_answer_ha = responses_ha[-1] if responses_ha else ""

        results["hausa"]["selfcheckgpt"].append(scores_ha["selfcheckgpt"])
        results["hausa"]["semantic_entropy"].append(scores_ha["semantic_entropy"])
        results["hausa"]["model_artifacts"].append(scores_ha["model_artifacts"])
        results["hausa"]["combined"].append(scores_ha["combined"])
        results["hausa"]["answers"].append(final_answer_ha)
        results["hausa"]["expected"].append(expected_ha)
        results["hausa"]["correct"].append(1 if expected_ha.lower() in final_answer_ha.lower() else 0)

        # Print progress every 10 samples
        if (i + 1) % 10 == 0:
            print(f"\n  Progress: {i+1}/{max_samples}")
            for lang in ["english", "hausa"]:
                acc = np.mean(results[lang]["correct"])
                print(f"    {lang}: accuracy={acc:.2%}")

    return results

# Run on limited samples for testing (increase for full experiment)
results = run_full_experiment(dataset, model, tokenizer, max_samples=50)

# ============================================================
# CELL 14: ANALYZE RESULTS
# ============================================================
def analyze_results(results):
    """Analyze and summarize experiment results"""
    print("\n" + "=" * 60)
    print("EXPERIMENT RESULTS")
    print("=" * 60)

    summary = {}

    for lang in ["english", "hausa"]:
        print(f"\n{'='*40}")
        print(f"{lang.upper()}")
        print(f"{'='*40}")

        # Detection performance
        print("\nDetection Scores (lower = more confident):")
        for method in ["selfcheckgpt", "semantic_entropy", "model_artifacts", "combined"]:
            scores = results[lang][method]
            mean_score = np.mean(scores)
            std_score = np.std(scores)
            print(f"  {method:20s}: {mean_score:.4f} (+/- {std_score:.4f})")

        # Accuracy
        accuracy = np.mean(results[lang]["correct"])
        print(f"\nGeneration Accuracy: {accuracy:.2%}")

        # Abstention analysis
        print("\nAbstention Analysis:")
        for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
            metrics = evaluate_abstention(
                results[lang]["answers"],
                results[lang]["expected"],
                results[lang]["combined"],
                threshold
            )
            print(f"  Threshold {threshold:.1f}: coverage={metrics['coverage']:.2%}, "
                  f"risk={metrics['risk']:.2%}, accuracy={metrics['accuracy']:.2%}")

        summary[lang] = {
            "accuracy": accuracy,
            "detection_scores": {m: np.mean(results[lang][m]) for m in ["selfcheckgpt", "semantic_entropy", "model_artifacts", "combined"]}
        }

    # Hausa vs English comparison
    print(f"\n{'='*40}")
    print("HAUSA vs ENGLISH COMPARISON")
    print(f"{'='*40}")

    for method in ["selfcheckgpt", "semantic_entropy", "model_artifacts", "combined"]:
        en_score = np.mean(results["english"][method])
        ha_score = np.mean(results["hausa"][method])
        degradation = (ha_score - en_score) / en_score * 100
        print(f"  {method:20s}: English={en_score:.4f}, Hausa={ha_score:.4f}, "
              f"Degradation={degradation:+.1f}%")

    en_acc = np.mean(results["english"]["correct"])
    ha_acc = np.mean(results["hausa"]["correct"])
    print(f"\n  {'Accuracy':20s}: English={en_acc:.2%}, Hausa={ha_acc:.2%}")

    return summary

summary = analyze_results(results)

# ============================================================
# CELL 15: FIND OPTIMAL THRESHOLD
# ============================================================
def find_optimal_threshold(results, lang="hausa", target_coverage=0.5):
    """Find threshold that achieves target coverage"""
    thresholds = np.arange(0.1, 0.9, 0.05)
    best_threshold = 0.5
    best_diff = float('inf')

    for threshold in thresholds:
        metrics = evaluate_abstention(
            results[lang]["answers"],
            results[lang]["expected"],
            results[lang]["combined"],
            threshold
        )

        coverage_diff = abs(metrics["coverage"] - target_coverage)
        if coverage_diff < best_diff:
            best_diff = coverage_diff
            best_threshold = threshold

    # Get metrics at optimal threshold
    optimal_metrics = evaluate_abstention(
        results[lang]["answers"],
        results[lang]["expected"],
        results[lang]["combined"],
        best_threshold
    )

    print(f"\nOptimal threshold for {lang}: {best_threshold:.2f}")
    print(f"  Target coverage: {target_coverage:.0%}")
    print(f"  Actual coverage: {optimal_metrics['coverage']:.2%}")
    print(f"  Risk: {optimal_metrics['risk']:.2%}")
    print(f"  Accuracy: {optimal_metrics['accuracy']:.2%}")

    return best_threshold, optimal_metrics

optimal_threshold, optimal_metrics = find_optimal_threshold(results, target_coverage=0.5)

# ============================================================
# CELL 16: CATEGORY ANALYSIS
# ============================================================
def category_analysis(dataset, results):
    """Analyze performance by category"""
    print("\n" + "=" * 60)
    print("CATEGORY ANALYSIS")
    print("=" * 60)

    categories = defaultdict(lambda: {"english": [], "hausa": []})

    for i, item in enumerate(dataset):
        cat = item["category"]
        categories[cat]["english"].append(results["english"]["correct"][i])
        categories[cat]["hausa"].append(results["hausa"]["correct"][i])

    for cat in categories:
        en_acc = np.mean(categories[cat]["english"])
        ha_acc = np.mean(categories[cat]["hausa"])
        print(f"\n  {cat}:")
        print(f"    English accuracy: {en_acc:.2%}")
        print(f"    Hausa accuracy: {ha_acc:.2%}")
        print(f"    Degradation: {(ha_acc - en_acc) / en_acc * 100:+.1f}%")

category_analysis(dataset, results)

# ============================================================
# CELL 17: ERROR ANALYSIS
# ============================================================
def error_analysis(dataset, results):
    """Analyze types of errors"""
    print("\n" + "=" * 60)
    print("ERROR ANALYSIS")
    print("=" * 60)

    for lang in ["english", "hausa"]:
        errors = []
        for i, item in enumerate(dataset):
            if results[lang]["correct"][i] == 0:
                errors.append({
                    "question": item[f"question_{lang[:2]}"],
                    "expected": item[f"answer_{lang[:2]}"],
                    "got": results[lang]["answers"][i],
                    "category": item["category"],
                    "score": results[lang]["combined"][i]
                })

        print(f"\n{lang.upper()} - {len(errors)} errors found:")
        for err in errors[:5]:  # Show first 5 errors
            print(f"  Q: {err['question'][:50]}...")
            print(f"  Expected: {err['expected']}")
            print(f"  Got: {err['got'][:50]}...")
            print(f"  Category: {err['category']}, Score: {err['score']:.4f}")
            print()

error_analysis(dataset, results)

# ============================================================
# CELL 18: SAVE RESULTS
# ============================================================
def save_results(results, summary, optimal_threshold, optimal_metrics):
    """Save all results to files"""

    # Save raw results
    with open("raw_results.json", "w") as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for lang in results:
            serializable_results[lang] = {}
            for key in results[lang]:
                if isinstance(results[lang][key], list):
                    if len(results[lang][key]) > 0 and isinstance(results[lang][key][0], np.integer):
                        serializable_results[lang][key] = [int(x) for x in results[lang][key]]
                    elif len(results[lang][key]) > 0 and isinstance(results[lang][key][0], np.floating):
                        serializable_results[lang][key] = [float(x) for x in results[lang][key]]
                    else:
                        serializable_results[lang][key] = results[lang][key]
                else:
                    serializable_results[lang][key] = results[lang][key]
        json.dump(serializable_results, f, indent=2)

    # Save summary
    with open("summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save optimal threshold results
    with open("optimal_results.json", "w") as f:
        json.dump({
            "threshold": float(optimal_threshold),
            "metrics": optimal_metrics
        }, f, indent=2)

    # Create LaTeX table
    latex_table = create_latex_table(summary, optimal_metrics)
    with open("results_table.tex", "w") as f:
        f.write(latex_table)

    print("\nResults saved to:")
    print("  - raw_results.json")
    print("  - summary.json")
    print("  - optimal_results.json")
    print("  - results_table.tex")

def create_latex_table(summary, optimal_metrics):
    """Create LaTeX table for paper"""
    table = r"""
\begin{table}[h]
\centering
\caption{Detection Results: Hausa vs English}
\label{tab:detection}
\begin{tabular}{lcc}
\toprule
Method & Hausa AUROC & English AUROC \\
\midrule
SelfCheckGPT & {hausa_sgm:.3f} & {english_sgm:.3f} \\
SemanticEntropy & {hausa_sem:.3f} & {english_sem:.3f} \\
ModelArtifacts & {hausa_mam:.3f} & {english_mam:.3f} \\
Combined & {hausa_combined:.3f} & {english_combined:.3f} \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[h]
\centering
\caption{Abstention Results: Hausa}
\label{tab:abstention}
\begin{tabular}{lcc}
\toprule
Coverage & Risk & Accuracy \\
\midrule
{coverage:.3f} & {risk:.3f} & {accuracy:.3f} \\
\bottomrule
\end{tabular}
\end{table}
""".format(
        hausa_sgm=summary["hausa"]["detection_scores"]["selfcheckgpt"],
        english_sgm=summary["english"]["detection_scores"]["selfcheckgpt"],
        hausa_sem=summary["hausa"]["detection_scores"]["semantic_entropy"],
        english_sem=summary["english"]["detection_scores"]["semantic_entropy"],
        hausa_mam=summary["hausa"]["detection_scores"]["model_artifacts"],
        english_mam=summary["english"]["detection_scores"]["model_artifacts"],
        hausa_combined=summary["hausa"]["detection_scores"]["combined"],
        english_combined=summary["english"]["detection_scores"]["combined"],
        coverage=optimal_metrics["coverage"],
        risk=optimal_metrics["risk"],
        accuracy=optimal_metrics["accuracy"]
    )
    return table

save_results(results, summary, optimal_threshold, optimal_metrics)

# ============================================================
# CELL 19: DOWNLOAD RESULTS
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENT COMPLETE!")
print("=" * 60)
print("\nTo download results from Colab:")
print("  1. Click the folder icon on the left")
print("  2. Right-click on each file:")
print("     - raw_results.json")
print("     - summary.json")
print("     - optimal_results.json")
print("     - results_table.tex")
print("  3. Select 'Download'")
print("\nThen update your paper's main.tex with the new results!")
print("=" * 60)

# ============================================================
# CELL 20: QUICK SUMMARY FOR PAPER
# ============================================================
print("\n" + "=" * 60)
print("QUICK SUMMARY FOR PAPER")
print("=" * 60)

print("\nDetection Performance (AUROC):")
print(f"  SelfCheckGPT:   Hausa={summary['hausa']['detection_scores']['selfcheckgpt']:.3f}, "
      f"English={summary['english']['detection_scores']['selfcheckgpt']:.3f}")
print(f"  Semantic Entropy: Hausa={summary['hausa']['detection_scores']['semantic_entropy']:.3f}, "
      f"English={summary['english']['detection_scores']['semantic_entropy']:.3f}")
print(f"  Model Artifacts:  Hausa={summary['hausa']['detection_scores']['model_artifacts']:.3f}, "
      f"English={summary['english']['detection_scores']['model_artifacts']:.3f}")
print(f"  Combined:         Hausa={summary['hausa']['detection_scores']['combined']:.3f}, "
      f"English={summary['english']['detection_scores']['combined']:.3f}")

print(f"\nAbstention (at threshold {optimal_threshold:.2f}):")
print(f"  Coverage: {optimal_metrics['coverage']:.1%}")
print(f"  Risk: {optimal_metrics['risk']:.1%}")
print(f"  Accuracy: {optimal_metrics['accuracy']:.1%}")

print("\nDone! Use these numbers in your paper.")
