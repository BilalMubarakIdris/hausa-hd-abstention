#!/usr/bin/env python3
"""
qualify_model.py
================
A small, reproducible gate before any full HausaTREx run.

A model must pass this pilot before its full results are worth computing.  The
pilot checks factual accuracy, empty/degenerate output, script, meta-replies,
answer diversity, and (where the answer is long enough to judge) Hausa usage.

Why this exists
---------------
The first Aya-23-8B run produced 2.6% accuracy and Somali-like gibberish.  That
model does not list Hausa among its 23 languages, so every downstream AUROC was
meaningless.  A 20-item pilot costs a few minutes on a GPU and prevents another
full run from being wasted.

What it does **not** do
-----------------------
It does not compute abstention or AUROC.  Those require the full benchmark and
are only meaningful after the model passes this gate.

Usage
-----
Hausa pilot on Colab::

    python scripts/qualify_model.py \\
        --model_id CohereLabs/aya-101 \\
        --language Hausa \\
        --precision 16bit \\
        --num_items 20

English control::

    python scripts/qualify_model.py \\
        --model_id CohereLabs/aya-101 \\
        --language English \\
        --precision 16bit \\
        --num_items 20

Exit status is 0 when the model passes and 1 when it fails.

Author: Bilal Mubarak Idris
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from run_real_inference import (
        CATEGORY_FILES,
        PROJECT_ROOT,
        build_prompt,
        detect_model_family,
        generate_samples,
        load_model,
        load_rows,
        resolve_path,
    )
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_real_inference import (  # type: ignore
        CATEGORY_FILES,
        PROJECT_ROOT,
        build_prompt,
        detect_model_family,
        generate_samples,
        load_model,
        load_rows,
        resolve_path,
    )

from scoring_utils import (
    clean_sample,
    hausa_signal_score,
    is_correct,
    looks_like_abstention,
    looks_like_meta_response,
    non_latin_letter_ratio,
    normalize_text,
    repetition_score,
)

from transformers import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a small HausaTREx pilot and decide whether a model qualifies."
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default="CohereLabs/aya-101",
        help=(
            "Hausa-capable options: CohereLabs/aya-101, google/gemma-3-4b-it, "
            "google/gemma-3-12b-it, Qwen/Qwen3-8B. Do not use CohereLabs/aya-23-8B."
        ),
    )
    parser.add_argument(
        "--model_family", choices=["auto", "causal", "seq2seq"], default="auto"
    )
    parser.add_argument("--language", choices=["English", "Hausa"], default="Hausa")
    parser.add_argument("--data_dir", type=str, default="data/hausa")
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=None,
        help="Defaults to prompts/mTREx_prompts_ha.json for Hausa.",
    )
    parser.add_argument("--num_items", type=int, default=20)
    parser.add_argument("--num_generations", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=48)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0.0 is greedy and is the recommended qualification setting.",
    )
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument(
        "--precision", choices=["4bit", "16bit", "32bit"], default="4bit"
    )
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--max_input_tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow_english_columns",
        action="store_true",
        help=(
            "Permit a Hausa-prompted English-entity smoke test. This does not "
            "qualify a model for the paper."
        ),
    )
    parser.add_argument(
        "--no_english_gold",
        action="store_true",
        help="Score against Hausa aliases only.",
    )
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--min_accuracy", type=float, default=0.20)
    parser.add_argument("--max_empty_rate", type=float, default=0.25)
    parser.add_argument("--max_repetition_rate", type=float, default=0.25)
    parser.add_argument("--max_non_latin_rate", type=float, default=0.10)
    parser.add_argument("--max_meta_rate", type=float, default=0.25)
    parser.add_argument("--min_distinct_ratio", type=float, default=0.30)
    parser.add_argument("--min_hausa_multiword_rate", type=float, default=0.50)
    return parser.parse_args()


def allocate_items(num_items: int, categories: List[str]) -> Dict[str, int]:
    base, remainder = divmod(num_items, len(categories))
    allocation = {category: base for category in categories}
    for category in categories[:remainder]:
        allocation[category] += 1
    return allocation


def sample_rows(
    data_dir: Path,
    language: str,
    strict_hausa: bool,
    include_english_gold: bool,
    num_items: int,
    seed: int,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    categories = list(CATEGORY_FILES)
    allocation = allocate_items(num_items, categories)
    sampled: List[Dict[str, Any]] = []
    for category in categories:
        rows = load_rows(
            data_dir=data_dir,
            category=category,
            language=language,
            limit=None,
            strict_hausa=strict_hausa,
            include_english_gold=include_english_gold,
        )
        take = min(allocation[category], len(rows))
        if take < allocation[category]:
            print(
                f"WARNING: {category} has only {len(rows)} rows; requested "
                f"{allocation[category]}.",
                file=sys.stderr,
            )
        sampled.extend(rng.sample(rows, take))
    return sampled


def language_metrics(samples: List[str], answers: List[str]) -> Dict[str, Any]:
    """Characterise whether multi-word answers are Hausa or another language."""
    multiword = [
        (raw, answer)
        for raw, answer in zip(samples, answers)
        if len(normalize_text(answer or raw).split()) >= 2
    ]
    if not multiword:
        return {
            "n_multiword": 0,
            "hausa_multiword_rate": None,
            "non_hausa_multiword_rate": None,
            "mean_hausa_signal": None,
        }
    hausa_like = 0
    non_hausa_like = 0
    signals: List[float] = []
    for raw, answer in multiword:
        signal = max(hausa_signal_score(raw), hausa_signal_score(answer))
        signals.append(signal)
        if signal >= 0.10:
            hausa_like += 1
        else:
            non_hausa_like += 1
    return {
        "n_multiword": len(multiword),
        "hausa_multiword_rate": hausa_like / len(multiword),
        "non_hausa_multiword_rate": non_hausa_like / len(multiword),
        "mean_hausa_signal": float(np.mean(signals)),
    }


def evaluate(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    random.seed(args.seed)

    data_dir = resolve_path(args.data_dir, "data/hausa")
    prompt_default = (
        "prompts/mTREx_prompts_ha.json"
        if args.language == "Hausa"
        else "prompts/mTREx_prompts.json"
    )
    prompt_file = resolve_path(args.prompt_file, prompt_default)
    with prompt_file.open("r", encoding="utf-8") as handle:
        prompts = json.load(handle)

    strict_hausa = args.language == "Hausa" and not args.allow_english_columns
    if args.language == "Hausa" and not strict_hausa:
        print(
            "WARNING: --allow_english_columns is for smoke tests only. A model "
            "qualified on English entities is not qualified for the paper.",
            file=sys.stderr,
        )

    model_family = detect_model_family(args.model_id, args.model_family)
    items = sample_rows(
        data_dir=data_dir,
        language=args.language,
        strict_hausa=strict_hausa,
        include_english_gold=not args.no_english_gold,
        num_items=args.num_items,
        seed=args.seed,
    )
    if not items:
        raise SystemExit("No items were loaded; check the data directory and schema.")

    print("=" * 78)
    print("MODEL QUALIFICATION PILOT")
    print("=" * 78)
    print(f"Model:        {args.model_id}")
    print(f"Family:       {model_family}")
    print(f"Language:     {args.language}")
    print(f"Data:         {data_dir}")
    print(f"Prompts:      {prompt_file}")
    print(f"Items:        {len(items)}")
    print(f"Generations:  {args.num_generations}")
    print(f"Temperature:  {args.temperature}")
    print(f"Precision:    {args.precision}")
    print(f"Strict Hausa: {strict_hausa}")
    print("=" * 78)

    load_args = SimpleNamespace(
        model_id=args.model_id,
        precision=args.precision,
        device_map=args.device_map,
    )
    model, tokenizer, commit = load_model(load_args, model_family)
    print(f"Model commit: {commit}")
    chat_template = bool(getattr(tokenizer, "chat_template", None))
    if model_family == "causal":
        print(f"Chat template available: {chat_template}")

    results: List[Dict[str, Any]] = []
    for index, item in enumerate(items, start=1):
        prompt_text, encoded, assistant_prefix, used_chat_template, prompt_format = build_prompt(
            tokenizer=tokenizer,
            prompts=prompts,
            language=args.language,
            category=item["category"],
            source=item["source"],
            max_input_tokens=args.max_input_tokens,
            model_family=model_family,
        )
        samples, _ = generate_samples(
            model=model,
            tokenizer=tokenizer,
            encoded=encoded,
            num_generations=args.num_generations,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            model_family=model_family,
            collect_entropy=False,
        )
        cleaned = [clean_sample(sample, assistant_prefix) for sample in samples]
        if not any(answer.strip() for answer in cleaned):
            cleaned = [str(sample).strip() for sample in samples]

        first_raw = samples[0] if samples else ""
        first_answer = cleaned[0] if cleaned else ""
        correct = is_correct(first_answer, item["gold_answers"])
        strict_correct = is_correct(first_answer, item["gold_answers_strict"])
        repetition = repetition_score(first_raw)
        non_latin = non_latin_letter_ratio(first_raw)
        meta = looks_like_meta_response(first_raw)
        abstained = looks_like_abstention(first_answer)
        signal = max(hausa_signal_score(first_raw), hausa_signal_score(first_answer))

        entry = {
            "index": index,
            "category": item["category"],
            "row_index": item["row_index"],
            "source": item["source"],
            "source_raw": item["source_raw"],
            "target": item["target"],
            "target_ha": item["target_ha"],
            "gold_answers": item["gold_answers"],
            "gold_answers_strict": item["gold_answers_strict"],
            "prompt": prompt_text,
            "prompt_format": prompt_format,
            "used_chat_template": used_chat_template,
            "raw": first_raw,
            "answer": first_answer,
            "correct": correct,
            "strict_correct": strict_correct,
            "hausa_signal": signal,
            "repetition": repetition,
            "non_latin_ratio": non_latin,
            "meta": meta,
            "abstained": abstained,
        }
        results.append(entry)

        flags = []
        if meta:
            flags.append("META")
        if abstained:
            flags.append("ABSTAIN")
        if not first_answer.strip():
            flags.append("EMPTY")
        if repetition >= 0.50:
            flags.append("REPEAT")
        if non_latin > 0.20:
            flags.append("NON-LATIN")
        print(
            f"[{index:02d}/{len(items)}] {item['category']:17s} "
            f"{item['source'][:28]:28s} -> {first_answer[:48]!r} "
            f"correct={correct} strict={strict_correct} hausa={signal:.2f} "
            f"{' '.join(flags)}"
        )
        if not first_answer.strip() or meta:
            print(f"     raw={first_raw[:160]!r}")

    n = len(results)
    accuracy = sum(1 for r in results if r["correct"]) / n
    strict_accuracy = sum(1 for r in results if r["strict_correct"]) / n
    empty_rate = sum(1 for r in results if not r["answer"].strip()) / n
    repetition_rate = sum(1 for r in results if r["repetition"] >= 0.50) / n
    non_latin_rate = sum(1 for r in results if r["non_latin_ratio"] > 0.20) / n
    meta_rate = sum(1 for r in results if r["meta"]) / n
    abstention_rate = sum(1 for r in results if r["abstained"]) / n
    distinct_ratio = len({normalize_text(r["answer"]) for r in results}) / n
    chat_template_rate = sum(1 for r in results if r["used_chat_template"]) / n
    language = language_metrics(
        [r["raw"] for r in results], [r["answer"] for r in results]
    )

    metrics = {
        "n_items": n,
        "accuracy_lenient": accuracy,
        "accuracy_strict": strict_accuracy,
        "empty_rate": empty_rate,
        "repetition_rate": repetition_rate,
        "non_latin_rate": non_latin_rate,
        "meta_rate": meta_rate,
        "abstention_rate": abstention_rate,
        "distinct_ratio": distinct_ratio,
        "used_chat_template_rate": chat_template_rate,
        **language,
    }

    criteria: List[Dict[str, Any]] = []

    def add_criterion(name: str, passed: bool, detail: str) -> None:
        criteria.append({"name": name, "passed": bool(passed), "detail": detail})

    add_criterion(
        "accuracy",
        accuracy >= args.min_accuracy,
        f"{accuracy:.1%} >= {args.min_accuracy:.0%} (lenient gold)",
    )
    add_criterion(
        "empty_answers",
        empty_rate <= args.max_empty_rate,
        f"{empty_rate:.1%} <= {args.max_empty_rate:.0%}",
    )
    add_criterion(
        "repetition",
        repetition_rate <= args.max_repetition_rate,
        f"{repetition_rate:.1%} <= {args.max_repetition_rate:.0%}",
    )
    add_criterion(
        "non_latin_script",
        non_latin_rate <= args.max_non_latin_rate,
        f"{non_latin_rate:.1%} <= {args.max_non_latin_rate:.0%}",
    )
    add_criterion(
        "meta_replies",
        meta_rate <= args.max_meta_rate,
        f"{meta_rate:.1%} <= {args.max_meta_rate:.0%}",
    )
    add_criterion(
        "answer_diversity",
        distinct_ratio >= args.min_distinct_ratio,
        f"{distinct_ratio:.1%} >= {args.min_distinct_ratio:.0%}",
    )

    if args.language == "Hausa":
        hausa_rate = language.get("hausa_multiword_rate")
        n_multiword = language.get("n_multiword") or 0
        if hausa_rate is None:
            add_criterion(
                "hausa_usage",
                True,
                "no multi-word answers to judge; factual accuracy is the language signal",
            )
        elif n_multiword < 5:
            add_criterion(
                "hausa_usage",
                True,
                f"not judged: only {n_multiword} answers have 2+ words; "
                "use accuracy plus non-Latin/meta checks",
            )
        else:
            add_criterion(
                "hausa_usage",
                hausa_rate >= args.min_hausa_multiword_rate,
                f"{hausa_rate:.1%} of {n_multiword} multi-word answers "
                f"are Hausa-like (>= {args.min_hausa_multiword_rate:.0%})",
            )

    if model_family == "causal" and chat_template:
        add_criterion(
            "chat_template",
            chat_template_rate > 0,
            f"applied to {chat_template_rate:.0%} of prompts",
        )

    failures = [c for c in criteria if not c["passed"]]
    warnings: List[str] = []
    if strict_hausa and any(item.get("entity_language") != "hausa_columns" for item in items):
        failures.append(
            {
                "name": "hausa_columns",
                "passed": False,
                "detail": "some items lack source_ha/target_ha",
            }
        )
    if model_family == "seq2seq":
        warnings.append(
            "Encoder-decoder models have no chat template; a plain Q/A scaffold was used. "
            "Inspect the printed answers to confirm the format is sensible."
        )
    if language.get("n_multiword", 0) < 5:
        warnings.append(
            "Most answers are single entities, so language usage cannot be judged from them. "
            "Rely on accuracy plus the non-Latin/meta checks."
        )
    if args.temperature > 0 and args.num_generations > 1:
        warnings.append(
            "Sampled generations may differ; qualification reports the first sample only."
        )

    passed = not failures
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "model_family": model_family,
        "model_commit": commit,
        "language": args.language,
        "strict_hausa": strict_hausa,
        "data_dir": str(data_dir),
        "prompt_file": str(prompt_file),
        "args": vars(args),
        "metrics": metrics,
        "criteria": criteria,
        "passed": passed,
        "failures": failures,
        "warnings": warnings,
        "items": results,
    }

    output_path = (
        Path(args.output)
        if args.output
        else PROJECT_ROOT
        / "results"
        / "qualification"
        / f"qualify_{args.model_id.split('/')[-1]}_{args.language.lower()}.json"
    )
    if not output_path.is_absolute():
        output_path = (PROJECT_ROOT / output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print("\n" + "=" * 78)
    print("QUALIFICATION METRICS")
    print("=" * 78)
    print(f"  accuracy (lenient): {accuracy:.1%}")
    print(f"  accuracy (strict):  {strict_accuracy:.1%}")
    print(f"  empty:              {empty_rate:.1%}")
    print(f"  repetition:         {repetition_rate:.1%}")
    print(f"  non-Latin script:   {non_latin_rate:.1%}")
    print(f"  meta replies:       {meta_rate:.1%}")
    print(f"  abstention:         {abstention_rate:.1%}")
    print(f"  distinct answers:   {distinct_ratio:.1%}")
    if language.get("hausa_multiword_rate") is not None:
        print(
            f"  Hausa multi-word:   {language['hausa_multiword_rate']:.1%} "
            f"({language['n_multiword']} multi-word answers)"
        )
    print(f"  chat template:      {chat_template_rate:.0%}")

    print("\nCriteria:")
    for criterion in criteria:
        mark = "PASS" if criterion["passed"] else "FAIL"
        print(f"  [{mark}] {criterion['name']}: {criterion['detail']}")
    for warning in warnings:
        print(f"  WARNING: {warning}")

    print("\n" + "=" * 78)
    if passed:
        print("VERDICT: PASS - the model may proceed to a full run.")
    else:
        print("VERDICT: FAIL - do not compute abstention/AUROC for this model.")
        for failure in failures:
            print(f"  - {failure['name']}: {failure['detail']}")
    print(f"Report: {output_path}")
    print("=" * 78)
    return report


def main() -> int:
    args = parse_args()
    try:
        report = evaluate(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception:
        traceback.print_exc()
        return 1
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
