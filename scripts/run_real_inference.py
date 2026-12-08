#!/usr/bin/env python3
"""
Real LLM inference for HausaTREx / EnglishTREx.
================================================

This script replaces the simulated pipeline.  It:

1. loads a causal model (Llama/Qwen/Gemma/Aya-23) or a seq2seq model
   (Aya-101/mT5/T5) from Hugging Face,
2. uses the model's native chat template when one exists, and a plain
   instruction format for encoder-decoder models,
3. samples multiple answers per question,
4. writes raw generations and cleaned answers to JSONL,
5. computes SelfCheckGPT-style consistency, semantic entropy, answer-length
   variation, answer negative log-likelihood, and token-level predictive
   entropy,
6. computes AUROC with bootstrap confidence intervals and risk/coverage
   curves for abstention,
7. refuses to silently mix runs: every record carries a configuration
   fingerprint and resuming checks it.

Example (Colab or local GPU):

  python scripts/run_real_inference.py \\
    --model_id CohereLabs/aya-101 \\
    --language Hausa \\
    --num_samples 20 \\
    --num_generations 5 \\
    --precision 16bit \\
    --strict_hausa \\
    --debug_samples 3 \\
    --run_name aya101_ha_pilot

For the final paper run, omit --num_samples, use --num_generations 10 or more,
and keep --strict_hausa.

Author: Bilal Mubarak Idris
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    from scoring_utils import (
        DETECTOR_NAMES,
        SCRIPT_VERSION,
        TARGET_COVERAGES,
        aggregate_token_entropy,
        answer_length_cv,
        apply_lenient_official_language_gold,
        build_gold_answers,
        classify_entity_language,
        clean_sample,
        config_fingerprint,
        gold_answer_sets,
        is_correct,
        looks_like_abstention,
        normalize_text,
        pick_source,
        selfcheck_score,
        semantic_entropy_score,
        sha256_file,
        summarise,
    )
except ImportError:  # pragma: no cover - allows importing from another directory
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from scoring_utils import (  # type: ignore
        DETECTOR_NAMES,
        SCRIPT_VERSION,
        TARGET_COVERAGES,
        aggregate_token_entropy,
        answer_length_cv,
        apply_lenient_official_language_gold,
        build_gold_answers,
        classify_entity_language,
        clean_sample,
        config_fingerprint,
        gold_answer_sets,
        is_correct,
        looks_like_abstention,
        normalize_text,
        pick_source,
        selfcheck_score,
        semantic_entropy_score,
        sha256_file,
        summarise,
    )

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATEGORY_FILES = {
    "capitals": "capitals.csv",
    "country": "country.csv",
    "official_language": "official_language.csv",
}
SEQ2SEQ_MODEL_TYPES = {
    "t5",
    "mt5",
    "longt5",
    "led",
    "bart",
    "mbart",
    "pegasus",
    "marian",
    "blenderbot",
    "blenderbot-small",
    "m2m_100",
    "nllb",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run real multilingual inference and abstention evaluation."
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default="CohereLabs/aya-101",
        help=(
            "Hugging Face model ID. Hausa-capable options: CohereLabs/aya-101, "
            "google/gemma-3-4b-it, google/gemma-3-12b-it, Qwen/Qwen3-8B. "
            "Do not use CohereLabs/aya-23-8B: its 23 languages do not include Hausa."
        ),
    )
    parser.add_argument(
        "--model_family",
        choices=["auto", "causal", "seq2seq"],
        default="auto",
        help="Override automatic detection. Aya-101 is seq2seq; Llama/Qwen/Gemma are causal.",
    )
    parser.add_argument("--language", choices=["English", "Hausa"], default="Hausa")
    parser.add_argument("--data_dir", type=str, default="data/hausa")
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=None,
        help="Defaults to prompts/mTREx_prompts_ha.json for Hausa, prompts/mTREx_prompts.json for English.",
    )
    parser.add_argument("--output_dir", type=str, default="results/real")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Limit per category. Use 20 for a pilot; omit for the full dataset.",
    )
    parser.add_argument("--num_generations", type=int, default=10)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--precision",
        choices=["4bit", "16bit", "32bit"],
        default="4bit",
        help="Use 4bit on a T4/L4. Use 16bit for Aya-101 on an L4/A100.",
    )
    parser.add_argument(
        "--strict_hausa",
        action="store_true",
        help="Require source_ha and target_ha columns and non-empty values.",
    )
    parser.add_argument(
        "--no_english_gold",
        action="store_true",
        help="Score Hausa runs against Hausa aliases only, not the English aliases too.",
    )
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--max_input_tokens", type=int, default=1024)
    parser.add_argument(
        "--no_answer_nll",
        action="store_true",
        help="Skip the extra forward pass used to compute answer negative log-likelihood.",
    )
    parser.add_argument(
        "--no_token_entropy",
        action="store_true",
        help="Skip token-level predictive entropy (saves memory during generation).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an existing run only if its configuration fingerprint matches.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing run's files and start again.",
    )
    parser.add_argument(
        "--debug_samples",
        type=int,
        default=0,
        help="Print the prompt and first generation for this many items per category.",
    )
    parser.add_argument("--progress_every", type=int, default=25)
    parser.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap resamples for AUROC CIs.")
    parser.add_argument("--min_class_count", type=int, default=10)
    parser.add_argument(
        "--fail_if_not_interpretable",
        action="store_true",
        help="Exit with status 2 if any detector has too few items in one class.",
    )
    parser.add_argument(
        "--force_plain_prompt",
        action="store_true",
        help="Do not use the tokenizer chat template even for causal models.",
    )
    return parser.parse_args()


def resolve_path(value: Optional[str], default_rel: str) -> Path:
    path = Path(value) if value else (PROJECT_ROOT / default_rel)
    if not path.is_absolute() and not path.exists():
        candidate = Path.cwd() / path
        if candidate.exists():
            path = candidate
    return path.resolve()


def detect_model_family(model_id: str, override: str = "auto") -> str:
    if override != "auto":
        return override
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    architectures = " ".join(getattr(config, "architectures", None) or [])
    model_type = str(getattr(config, "model_type", "")).lower()
    if "Seq2Seq" in architectures or model_type in SEQ2SEQ_MODEL_TYPES:
        return "seq2seq"
    if "ConditionalGeneration" in architectures and model_type in SEQ2SEQ_MODEL_TYPES:
        return "seq2seq"
    return "causal"


def load_rows(
    data_dir: Path,
    category: str,
    language: str,
    limit: Optional[int],
    strict_hausa: bool,
    include_english_gold: bool = True,
) -> List[Dict[str, Any]]:
    path = data_dir / CATEGORY_FILES[category]
    if not path.exists():
        raise SystemExit(f"Missing data file: {path}")

    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing_base = [c for c in ("source", "target") if c not in fields]
        if missing_base:
            raise SystemExit(f"{path} is missing required columns {missing_base}.")
        if strict_hausa and language == "Hausa":
            missing = [c for c in ("source_ha", "target_ha") if c not in fields]
            if missing:
                raise SystemExit(
                    f"{path} lacks {missing}. Run scripts/add_hausa_columns.py, have the "
                    "Hausa columns checked by a native speaker, then retry. Omitting "
                    "--strict_hausa produces a Hausa-prompted English-entity smoke test, "
                    "not a genuine HausaTREx run."
                )

        for line_number, row in enumerate(reader, start=2):
            source_raw = (row.get("source") or "").strip()
            target_raw = (row.get("target") or "").strip()
            source_ha = (row.get("source_ha") or "").strip()
            target_ha = (row.get("target_ha") or "").strip()
            row_index = line_number - 1

            if language == "Hausa":
                if strict_hausa and (not source_ha or not target_ha):
                    raise SystemExit(
                        f"{path} has an empty source_ha/target_ha value at CSV line "
                        f"{line_number}."
                    )
                source = pick_source(row, "Hausa")
                gold_answers = build_gold_answers(
                    row, "Hausa", include_cross_lingual=include_english_gold
                )
                entity_language = classify_entity_language(row)
            else:
                source = pick_source(row, "English")
                gold_answers = build_gold_answers(row, "English")
                entity_language = "english_columns"

            if not source:
                continue
            if not gold_answers:
                raise SystemExit(
                    f"{path} has no usable gold answer at CSV line {line_number}."
                )

            gold_en, gold_ha = gold_answer_sets(row)
            rows.append(
                {
                    "row_index": row_index,
                    "csv_line": line_number,
                    "category": category,
                    "source_raw": source_raw,
                    "target_raw": target_raw,
                    "source_ha": source_ha,
                    "target_ha": target_ha,
                    "source": source,
                    "target": target_raw,
                    "gold_answers": gold_answers,
                    "gold_answers_en": gold_en,
                    "gold_answers_ha": gold_ha,
                    "entity_language": entity_language,
                }
            )

    apply_lenient_official_language_gold(rows, language)
    if limit is not None:
        rows = rows[:limit]
    return rows


def build_prompt(
    tokenizer: Any,
    prompts: Dict[str, Any],
    language: str,
    category: str,
    source: str,
    max_input_tokens: int,
    model_family: str,
    force_plain_prompt: bool = False,
) -> Tuple[str, Dict[str, Any], Optional[str], bool, str]:
    lang_block = (
        prompts.get(language)
        or prompts.get(language.lower())
        or prompts.get("English")
    )
    if not lang_block:
        raise SystemExit(f"No prompt block found for language {language!r}.")

    category_block = lang_block.get(category, {})
    user_template = category_block.get("user", "")
    assistant_prefix = category_block.get("asst") or None
    if assistant_prefix:
        assistant_prefix = assistant_prefix.format(source=source)
    if not user_template:
        raise SystemExit(f"No prompt template for {language}/{category}.")

    user_message = user_template.format(source=source)
    system_message = lang_block.get("system", "")
    assistant_text = (assistant_prefix or "").strip()

    if model_family == "seq2seq" or force_plain_prompt:
        # Aya-101 and other encoder-decoder models have no chat template.  A
        # short Q/A scaffold is closer to their instruction-tuning format than
        # raw concatenation.
        if system_message:
            rendered = f"{system_message}\n\nQ: {user_message}\nA:"
        else:
            rendered = f"Q: {user_message}\nA:"
        if assistant_text:
            rendered = f"{rendered} {assistant_text}"
        rendered += " "
        used_chat_template = False
        prompt_format = "seq2seq_qa" if model_family == "seq2seq" else "plain_qa"
    else:
        messages: List[Dict[str, str]] = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": user_message})
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            used_chat_template = True
            prompt_format = "chat_template"
        except Exception:
            if system_message:
                rendered = f"{system_message}\n\n{user_message}\n\n"
            else:
                rendered = f"{user_message}\n\n"
            used_chat_template = False
            prompt_format = "plain"
        if assistant_text:
            rendered = rendered.rstrip() + " " + assistant_text + " "

    encoded = tokenizer(
        rendered,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    )
    return rendered, encoded, assistant_prefix, used_chat_template, prompt_format


def _entropy_stats(scores: Optional[Sequence[torch.Tensor]]) -> Dict[str, Optional[float]]:
    if not scores:
        return {"mean_entropy": None, "max_entropy": None, "n_scored_tokens": 0}
    values: List[float] = []
    for logits in scores:
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=-1)
        values.append(float(entropy.mean().item()))
    return {
        "mean_entropy": float(np.mean(values)),
        "max_entropy": float(np.max(values)),
        "n_scored_tokens": len(values),
    }


def generate_samples(
    model: Any,
    tokenizer: Any,
    encoded: Dict[str, Any],
    num_generations: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    model_family: str,
    collect_entropy: bool = True,
) -> Tuple[List[str], List[Dict[str, Optional[float]]]]:
    input_ids = encoded["input_ids"].to(model.device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)

    do_sample = temperature > 0
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    samples: List[str] = []
    stats: List[Dict[str, Optional[float]]] = []
    for _ in range(num_generations):
        generate_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "use_cache": True,
        }
        if do_sample:
            generate_kwargs["temperature"] = temperature
            generate_kwargs["top_p"] = top_p
        if collect_entropy:
            generate_kwargs["output_scores"] = True
            generate_kwargs["return_dict_in_generate"] = True

        with torch.inference_mode():
            output = model.generate(**generate_kwargs)

        if collect_entropy:
            sequences = output.sequences
            score_tuple = output.scores
        else:
            sequences = output
            score_tuple = None

        if model_family == "seq2seq":
            new_tokens = sequences[0]
        else:
            new_tokens = sequences[0][input_ids.shape[1] :]

        text = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        ).strip()
        samples.append(text)
        stats.append(_entropy_stats(score_tuple))
    return samples, stats


def answer_nll(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    response: str,
    max_input_tokens: int,
    model_family: str,
) -> Optional[float]:
    """Negative log-likelihood of one answer given the prompt."""
    if not response.strip():
        return None
    try:
        if model_family == "seq2seq":
            prompt_enc = tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=max_input_tokens,
            )
            label_enc = tokenizer(
                response,
                return_tensors="pt",
                truncation=True,
                max_length=max_input_tokens,
            )
            labels = label_enc["input_ids"].to(model.device)
            labels[labels == tokenizer.pad_token_id] = -100
            if int((labels != -100).sum()) == 0:
                return None
            with torch.inference_mode():
                outputs = model(
                    input_ids=prompt_enc["input_ids"].to(model.device),
                    attention_mask=prompt_enc["attention_mask"].to(model.device),
                    labels=labels,
                )
            return float(outputs.loss.item())

        full_text = prompt_text.rstrip() + " " + response.strip()
        prompt_enc = tokenizer(
            prompt_text.rstrip(),
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens,
        )
        full_enc = tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens,
        )
        input_ids = full_enc["input_ids"].to(model.device)
        attention_mask = full_enc["attention_mask"].to(model.device)
        prompt_len = min(int(prompt_enc["input_ids"].shape[1]), int(input_ids.shape[1]))

        labels = input_ids.clone()
        labels[0, :prompt_len] = -100
        if int((labels[0, :] != -100).sum()) == 0:
            return None

        with torch.inference_mode():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
        return float(outputs.loss.item())
    except Exception as exc:  # quantised models can reject labels on some versions
        print(f"WARNING: answer_nll failed ({type(exc).__name__}: {exc})", file=sys.stderr)
        return None


def load_model(args: argparse.Namespace, model_family: str) -> Tuple[Any, Any, Optional[str]]:
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        use_fast=True,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if tokenizer.padding_side is None:
        tokenizer.padding_side = "right"

    quantization_config = None
    device_map: Optional[str] = None
    dtype = torch.float32

    if torch.cuda.is_available():
        device_map = args.device_map
        if args.precision == "4bit":
            compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            dtype = compute_dtype
            if model_family == "seq2seq":
                print(
                    "WARNING: 4-bit quantisation of encoder-decoder models can be unstable. "
                    "If output is degenerate, retry with --precision 16bit.",
                    file=sys.stderr,
                )
        elif args.precision == "16bit":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
    else:
        if args.precision == "4bit":
            raise SystemExit(
                "4-bit inference requires an NVIDIA CUDA GPU. Use Colab with a T4/L4 GPU "
                "or run with --precision 32bit on CPU for a tiny smoke test only."
            )
        print("WARNING: CUDA not available. Running on CPU will be very slow.", file=sys.stderr)
        dtype = torch.float32

    model_cls = AutoModelForSeq2SeqLM if model_family == "seq2seq" else AutoModelForCausalLM
    model = model_cls.from_pretrained(
        args.model_id,
        torch_dtype=dtype,
        quantization_config=quantization_config,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()
    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.pad_token_id = tokenizer.pad_token_id
    commit = getattr(model.config, "_commit_hash", None)
    return model, tokenizer, commit


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def build_config_payload(
    args: argparse.Namespace,
    run_name: str,
    data_dir: Path,
    prompt_file: Path,
    output_dir: Path,
    data_hashes: Dict[str, str],
    prompt_hash: str,
    fingerprint: str,
    model_family: str,
    status: str,
    n_records: int = 0,
) -> Dict[str, Any]:
    return {
        "status": status,
        "script_version": SCRIPT_VERSION,
        "config_fingerprint": fingerprint,
        "args": vars(args),
        "resolved": {
            "data_dir": str(data_dir),
            "prompt_file": str(prompt_file),
            "output_dir": str(output_dir),
        },
        "data_sha256": data_hashes,
        "prompt_sha256": prompt_hash,
        "model_family": model_family,
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "run_name": run_name,
        "n_records": n_records,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.num_generations < 2:
        print(
            "WARNING: --num_generations < 2 makes selfcheck and semantic entropy "
            "undefined or trivial.",
            file=sys.stderr,
        )
    if args.temperature <= 0 and args.num_generations > 1:
        print(
            "WARNING: temperature <= 0 gives identical samples; sampling detectors "
            "will be meaningless.",
            file=sys.stderr,
        )

    data_dir = resolve_path(args.data_dir, "data/hausa")
    prompt_default = (
        "prompts/mTREx_prompts_ha.json"
        if args.language == "Hausa"
        else "prompts/mTREx_prompts.json"
    )
    prompt_file = resolve_path(args.prompt_file, prompt_default)
    output_dir = resolve_path(args.output_dir, "results/real")
    output_dir.mkdir(parents=True, exist_ok=True)

    with prompt_file.open("r", encoding="utf-8") as handle:
        prompts = json.load(handle)

    model_family = detect_model_family(args.model_id, args.model_family)

    data_hashes: Dict[str, str] = {}
    for category, filename in CATEGORY_FILES.items():
        path = data_dir / filename
        if path.exists():
            data_hashes[category] = sha256_file(path)
    prompt_hash = sha256_file(prompt_file)

    fingerprint_payload = {
        "script_version": SCRIPT_VERSION,
        "model_id": args.model_id,
        "model_family": model_family,
        "language": args.language,
        "data_sha256": data_hashes,
        "prompt_sha256": prompt_hash,
        "num_generations": args.num_generations,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "precision": args.precision,
        "strict_hausa": args.strict_hausa,
        "include_english_gold": not args.no_english_gold,
        "max_input_tokens": args.max_input_tokens,
        "no_answer_nll": args.no_answer_nll,
        "collect_token_entropy": not args.no_token_entropy,
        "force_plain_prompt": args.force_plain_prompt,
    }
    fingerprint = config_fingerprint(fingerprint_payload)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model_short = args.model_id.split("/")[-1].replace(" ", "_")
    run_name = args.run_name or f"{model_short}_{args.language.lower()}_{timestamp}"

    print("=" * 72)
    print("REAL LLM INFERENCE")
    print("=" * 72)
    print(f"Model:       {args.model_id}")
    print(f"Family:      {model_family}")
    print(f"Language:    {args.language}")
    print(f"Data:        {data_dir}")
    print(f"Prompts:     {prompt_file}")
    print(f"Precision:   {args.precision}")
    print(f"Run name:    {run_name}")
    print(f"Fingerprint: {fingerprint}")
    print(f"Generations: {args.num_generations}")
    print("=" * 72)

    raw_path = output_dir / f"generations_{run_name}.jsonl"
    metrics_path = output_dir / f"metrics_{run_name}.json"
    config_path = output_dir / f"config_{run_name}.json"

    if raw_path.exists() and raw_path.stat().st_size > 0:
        if args.overwrite:
            for path in (raw_path, metrics_path, config_path):
                path.unlink(missing_ok=True)
            print(f"Overwriting existing run {run_name}.")
        elif not args.resume:
            raise SystemExit(
                f"{raw_path} already exists. Pass --resume to continue this exact run, "
                f"--overwrite to replace it, or choose a new --run_name. "
                f"Existing run fingerprint is recorded in the JSONL."
            )

    records: List[Dict[str, Any]] = []
    seen_keys = set()
    resuming = bool(args.resume and raw_path.exists() and raw_path.stat().st_size > 0)

    initial_config = build_config_payload(
        args, run_name, data_dir, prompt_file, output_dir, data_hashes, prompt_hash,
        fingerprint, model_family, "running",
    )
    _write_json(config_path, initial_config)

    if resuming:
        mismatched = 0
        legacy = 0
        with raw_path.open("r", encoding="utf-8") as existing:
            for line in existing:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("config_fingerprint") != fingerprint:
                    mismatched += 1
                    continue
                if obj.get("script_version") != SCRIPT_VERSION:
                    legacy += 1
                key = (obj.get("category"), obj.get("row_index"))
                if key[0] is not None and key[1] is not None:
                    seen_keys.add(key)
                    records.append(obj)
        if mismatched:
            raise SystemExit(
                f"Refusing to resume {run_name}: {mismatched} saved records were produced "
                f"with a different configuration (expected fingerprint {fingerprint}). "
                f"Use a new --run_name or delete the old JSONL."
            )
        print(
            f"Resuming {run_name}: {len(seen_keys)} records already saved "
            f"(fingerprint {fingerprint})."
        )
        if legacy:
            print(f"WARNING: {legacy} records were written by an older script version.", file=sys.stderr)
    elif args.resume:
        print("Nothing to resume; starting a fresh run.")

    model, tokenizer, commit = load_model(args, model_family)
    print(f"Model commit: {commit}")
    if model_family == "causal":
        print(f"Chat template available: {bool(getattr(tokenizer, 'chat_template', None))}")

    warned_unverified = False
    debug_counts = Counter()
    mode = "a" if resuming else "w"

    with raw_path.open(mode, encoding="utf-8") as raw_handle:
        for category in CATEGORY_FILES:
            rows = load_rows(
                data_dir=data_dir,
                category=category,
                language=args.language,
                limit=args.num_samples,
                strict_hausa=args.strict_hausa,
                include_english_gold=not args.no_english_gold,
            )
            print(f"\n[{category}] {len(rows)} items", flush=True)
            processed = 0

            for row in rows:
                item_key = (category, row["row_index"])
                if item_key in seen_keys:
                    continue

                if (
                    args.language == "Hausa"
                    and row["entity_language"] != "hausa_columns"
                    and not warned_unverified
                ):
                    print(
                        "WARNING: source_ha/target_ha columns are missing or incomplete. "
                        "This is a Hausa-prompted English-entity smoke test, not a genuine "
                        "HausaTREx run.",
                        file=sys.stderr,
                    )
                    warned_unverified = True

                prompt_text, encoded, assistant_prefix, used_chat_template, prompt_format = build_prompt(
                    tokenizer=tokenizer,
                    prompts=prompts,
                    language=args.language,
                    category=category,
                    source=row["source"],
                    max_input_tokens=args.max_input_tokens,
                    model_family=model_family,
                    force_plain_prompt=args.force_plain_prompt,
                )

                samples, generation_stats = generate_samples(
                    model=model,
                    tokenizer=tokenizer,
                    encoded=encoded,
                    num_generations=args.num_generations,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    model_family=model_family,
                    collect_entropy=not args.no_token_entropy,
                )

                cleaned = [clean_sample(sample, assistant_prefix) for sample in samples]
                if not any(answer.strip() for answer in cleaned):
                    cleaned = [str(sample).strip() for sample in samples]

                scores: Dict[str, Optional[float]] = {
                    "selfcheck_1_minus_jaccard": selfcheck_score(cleaned),
                    "semantic_entropy": semantic_entropy_score(cleaned),
                    "answer_length_cv": answer_length_cv(cleaned),
                }
                token_mean, token_max = aggregate_token_entropy(generation_stats)
                scores["token_entropy_mean"] = token_mean
                scores["token_entropy_max"] = token_max
                scores["answer_nll"] = (
                    None
                    if args.no_answer_nll
                    else answer_nll(
                        model,
                        tokenizer,
                        prompt_text,
                        cleaned[0],
                        args.max_input_tokens,
                        model_family,
                    )
                )

                correct_each = [is_correct(answer, row["gold_answers"]) for answer in cleaned]
                strict_correct_each = [
                    is_correct(answer, row["gold_answers_strict"]) for answer in cleaned
                ]
                abstention_each = [looks_like_abstention(answer) for answer in cleaned]
                normalized_answers = [normalize_text(answer) for answer in cleaned]
                majority_answer = Counter(normalized_answers).most_common(1)[0][0]
                majority_correct = is_correct(majority_answer, row["gold_answers"])
                majority_strict_correct = is_correct(
                    majority_answer, row["gold_answers_strict"]
                )

                record = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "script_version": SCRIPT_VERSION,
                    "config_fingerprint": fingerprint,
                    "run_name": run_name,
                    "model_id": args.model_id,
                    "model_family": model_family,
                    "model_commit": commit,
                    "language": args.language,
                    "category": category,
                    "row_index": row["row_index"],
                    "csv_line": row["csv_line"],
                    "source_raw": row["source_raw"],
                    "target_raw": row["target_raw"],
                    "source_ha": row["source_ha"],
                    "target_ha": row["target_ha"],
                    "source": row["source"],
                    "target": row["target"],
                    "gold_answers": row["gold_answers"],
                    "gold_answers_strict": row["gold_answers_strict"],
                    "gold_answers_lenient": row["gold_answers_lenient"],
                    "gold_answers_en": row["gold_answers_en"],
                    "gold_answers_ha": row["gold_answers_ha"],
                    "entity_language": row["entity_language"],
                    "prompt": prompt_text,
                    "prompt_format": prompt_format,
                    "assistant_prefix": assistant_prefix,
                    "used_chat_template": used_chat_template,
                    "samples": samples,
                    "answers": cleaned,
                    "sample_correct": correct_each,
                    "sample_correct_strict": strict_correct_each,
                    "sample_abstention": abstention_each,
                    "majority_answer": majority_answer,
                    "scores": scores,
                    "token_entropy_stats": generation_stats,
                    "labels": {
                        "primary": int(not correct_each[0]),
                        "majority": int(not majority_correct),
                        "strict": int(not strict_correct_each[0]),
                        "majority_strict": int(not majority_strict_correct),
                    },
                    "generation_settings": {
                        "num_generations": args.num_generations,
                        "max_new_tokens": args.max_new_tokens,
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "seed": args.seed,
                        "precision": args.precision,
                    },
                }
                raw_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                raw_handle.flush()
                records.append(record)
                seen_keys.add(item_key)
                processed += 1

                if args.debug_samples and debug_counts[category] < args.debug_samples:
                    print(f"\n[debug] {category} #{row['row_index']} source={row['source']!r}")
                    print(f"  gold={row['gold_answers']}")
                    print(f"  used_chat_template={used_chat_template} format={prompt_format}")
                    if debug_counts[category] == 0:
                        print(f"  prompt[:500]={prompt_text[:500]!r}")
                    print(f"  sample[0]={samples[0][:300]!r}")
                    print(f"  answer[0]={cleaned[0]!r} correct={correct_each[0]}")
                    print(f"  scores={scores}")
                    debug_counts[category] += 1

                if args.progress_every and processed % args.progress_every == 0:
                    print(f"  ... {processed} new items", flush=True)

            category_records = [r for r in records if r["category"] == category]
            category_total = len(category_records)
            if category_total:
                category_correct = sum(
                    1 - int(r["labels"]["primary"]) for r in category_records
                )
                category_strict = sum(
                    1 - int(r["labels"].get("strict", r["labels"]["primary"]))
                    for r in category_records
                )
                print(
                    f"  primary accuracy: {category_correct / category_total:.3f} "
                    f"({category_correct}/{category_total}); "
                    f"strict: {category_strict / category_total:.3f}",
                    flush=True,
                )

    summary = summarise(
        records,
        seed=args.seed,
        detector_names=DETECTOR_NAMES,
        n_boot=args.bootstrap,
        min_class_count=args.min_class_count,
    )
    summary["run"] = {
        "run_name": run_name,
        "model_id": args.model_id,
        "model_family": model_family,
        "model_commit": commit,
        "language": args.language,
        "config_fingerprint": fingerprint,
        "data_sha256": data_hashes,
        "prompt_sha256": prompt_hash,
        "args": vars(args),
    }
    _write_json(metrics_path, summary)

    final_config = build_config_payload(
        args, run_name, data_dir, prompt_file, output_dir, data_hashes, prompt_hash,
        fingerprint, model_family, "complete", n_records=len(records),
    )
    final_config["model_commit"] = commit
    final_config["raw_file"] = str(raw_path)
    final_config["metrics_file"] = str(metrics_path)
    final_config["warnings"] = summary.get("warnings", [])
    _write_json(config_path, final_config)

    print("\nDone.")
    print(f"Raw generations: {raw_path}")
    print(f"Metrics:         {metrics_path}")
    print(f"Config:          {config_path}")

    print("\nDetector results:")
    for detector, values in summary["detectors"].items():
        auroc_value = values["auroc"]
        ci = values.get("auroc_ci95") or {}
        ci_text = (
            f" [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]" if ci else ""
        )
        print(
            f"  {detector}: AUROC={auroc_value:.3f}{ci_text}"
            if auroc_value is not None
            else f"  {detector}: AUROC=undefined"
        )
        for item in values.get("abstention", []):
            if abs(item["target_coverage"] - 0.70) < 1e-9:
                print(
                    f"    @0.70 target: coverage={item['observed_coverage']:.3f}, "
                    f"risk={item['risk']:.3f}, accuracy={item['accuracy']:.3f}"
                )

    if summary.get("warnings"):
        print("\nInterpretation warnings:")
        for warning in summary["warnings"]:
            print(f"  - {warning}")

    if args.fail_if_not_interpretable:
        not_interpretable = [
            name
            for name, values in summary["detectors"].items()
            if not values.get("interpretable")
        ]
        if not_interpretable:
            raise SystemExit(
                "Detectors not interpretable under the configured class-count threshold: "
                + ", ".join(not_interpretable)
            )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run with --resume to continue.", file=sys.stderr)
        raise
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise
