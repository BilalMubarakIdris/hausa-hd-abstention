# -*- coding: utf-8 -*-
"""Verify the empirical Aya-101 manuscript against results/real/ artifacts.

Run from the project root after copying the six real artifacts into results/real/:

    python build/verify_clean.py

Checks contract values (fingerprints, counts, accuracies, AUROCs, selective
prediction), confirms the manuscript does not mention simulation data, and
checks citations, abstract length, and keywords. Exits non-zero on failure.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
REAL = ROOT / "results" / "real"
TEX_PATH = PAPER / "lre_submission_clean.tex"
BIB_PATH = PAPER / "references_verified.bib"

RUNS = {
    "aya101_ha_full": {
        "fingerprint": "b5bae146accef659",
        "language": "ha",
        "overall": (0.566, 0.519, 0.612),
        "by_category": {
            "capitals": (302, 0.599, 0.599, None),
            "country": (180, 0.633, 0.633, None),
            "official_language": (235, 0.472, 0.328, None),
        },
        "auroc": {
            "selfcheck_1_minus_jaccard": 0.795,
            "semantic_entropy": 0.797,
            "answer_length_cv": 0.686,
            "answer_nll": 0.790,
        },
    },
    "aya101_en_full": {
        "fingerprint": "256f282bcf5d2e5c",
        "language": "en",
        "overall": (0.735, 0.681, 0.767),
        "by_category": {
            "capitals": (302, 0.679, 0.679, None),
            "country": (180, 0.789, 0.789, None),
            "official_language": (235, 0.766, 0.600, None),
        },
        "auroc": {
            "selfcheck_1_minus_jaccard": 0.807,
            "semantic_entropy": 0.826,
            "answer_length_cv": 0.620,
            "answer_nll": 0.809,
        },
    },
}

# Table 4 (selective prediction at 70% target coverage): (coverage, risk, accuracy).
SELECTIVE_70 = {
    "aya101_ha_full": {
        "selfcheck_1_minus_jaccard": (0.666, 0.280, 0.720),
        "semantic_entropy": (0.691, 0.294, 0.706),
        "answer_length_cv": (0.716, 0.346, 0.654),
        "answer_nll": (0.755, 0.328, 0.672),
    },
    "aya101_en_full": {
        "selfcheck_1_minus_jaccard": (0.721, 0.112, 0.888),
        "semantic_entropy": (0.744, 0.120, 0.880),
        "answer_length_cv": (0.741, 0.222, 0.778),
        "answer_nll": (0.671, 0.125, 0.876),
    },
}

# Table 5 (semantic-entropy coverage-risk profile): target -> (coverage, risk, accuracy).
PROFILE = {
    "aya101_ha_full": {
        0.50: (0.507, 0.198, 0.802),
        0.60: (0.632, 0.273, 0.727),
        0.70: (0.691, 0.294, 0.706),
        0.80: (0.788, 0.339, 0.661),
        0.90: (0.889, 0.389, 0.611),
    },
    "aya101_en_full": {
        0.50: (0.624, 0.080, 0.920),
        0.60: (0.624, 0.080, 0.920),
        0.70: (0.744, 0.120, 0.880),
        0.80: (0.819, 0.160, 0.840),
        0.90: (0.911, 0.193, 0.807),
    },
}

DIAGNOSTICS = {
    "aya101_ha_full": {"n_repetitive_answers": 2, "distinct_answer_ratio": 0.717},
    "aya101_en_full": {"n_repetitive_answers": 1, "distinct_answer_ratio": 0.706},
}

failures = []
checks = 0


def check(ok, message):
    global checks
    checks += 1
    if not ok:
        failures.append(message)
        print(f"FAIL  {message}")
    else:
        print(f"ok    {message}")


def close(a, b, tol=0.0006):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def load_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def main():
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")

    metrics = {}
    for run, spec in RUNS.items():
        gen = REAL / f"generations_{run}.jsonl"
        met_path = REAL / f"metrics_{run}.json"
        cfg_path = REAL / f"config_{run}.json"
        if not (gen.exists() and met_path.exists() and cfg_path.exists()):
            check(False, f"{run}: missing artifact in results/real/")
            continue

        cfg = load_json(cfg_path)
        met = load_json(met_path)
        metrics[run] = met

        check(cfg.get("status") == "complete", f"{run}: config status is complete")
        check(cfg.get("n_records") == 717, f"{run}: config n_records == 717")
        check(
            (cfg.get("config_fingerprint")
             or met.get("run", {}).get("config_fingerprint")) == spec["fingerprint"],
            f"{run}: fingerprint {spec['fingerprint']}",
        )
        check(met.get("n_items") == 717, f"{run}: metrics n_items == 717")
        check(met.get("script_version") == "2.0.1", f"{run}: scoring script 2.0.1")

        with gen.open(encoding="utf-8") as handle:
            lines = sum(1 for line in handle if line.strip())
        check(lines == 717, f"{run}: generations file has 717 records (found {lines})")

        primary, strict, majority = spec["overall"]
        check(close(met.get("primary_accuracy"), primary),
              f"{run}: overall primary accuracy {primary:.3f}")
        check(close(met.get("strict_accuracy"), strict),
              f"{run}: overall strict accuracy {strict:.3f}")
        check(close(met.get("majority_accuracy"), majority),
              f"{run}: overall majority accuracy {majority:.3f}")

        by_cat = met.get("by_category", {})
        check(sorted(by_cat) == ["capitals", "country", "official_language"],
              f"{run}: three relation categories")
        for category, (n_items, acc_primary, acc_strict, _) in spec["by_category"].items():
            entry = by_cat.get(category, {})
            check(entry.get("n_items") == n_items,
                  f"{run}/{category}: {n_items} items")
            check(close(entry.get("primary_accuracy"), acc_primary),
                  f"{run}/{category}: primary accuracy {acc_primary:.3f}")
            check(close(entry.get("strict_accuracy"), acc_strict),
                  f"{run}/{category}: strict accuracy {acc_strict:.3f}")

        detectors = met.get("detectors", {})
        for detector, auroc in spec["auroc"].items():
            check(close(detectors.get(detector, {}).get("auroc"), auroc),
                  f"{run}/{detector}: AUROC {auroc:.3f}")

        for detector, (coverage, risk, accuracy) in SELECTIVE_70[run].items():
            points = detectors.get(detector, {}).get("abstention", [])
            point = next((p for p in points if close(p.get("target_coverage"), 0.70, 1e-9)), None)
            check(point is not None, f"{run}/{detector}: has a 70% target point")
            if point:
                check(close(point.get("observed_coverage"), coverage),
                      f"{run}/{detector}@70: coverage {coverage:.3f}")
                check(close(point.get("risk"), risk),
                      f"{run}/{detector}@70: risk {risk:.3f}")
                check(close(point.get("accuracy"), accuracy),
                      f"{run}/{detector}@70: accuracy {accuracy:.3f}")

        entropy_points = detectors.get("semantic_entropy", {}).get("abstention", [])
        for target, (coverage, risk, accuracy) in PROFILE[run].items():
            point = next(
                (p for p in entropy_points if close(p.get("target_coverage"), target, 1e-9)),
                None,
            )
            check(point is not None, f"{run}/semantic_entropy: has {target:.2f} point")
            if point:
                label = f"{run}/semantic_entropy@{target:.2f}"
                check(close(point.get("observed_coverage"), coverage),
                      f"{label}: coverage {coverage:.3f}")
                check(close(point.get("risk"), risk), f"{label}: risk {risk:.3f}")
                check(close(point.get("accuracy"), accuracy),
                      f"{label}: accuracy {accuracy:.3f}")

        diag = met.get("diagnostics", {})
        expect = DIAGNOSTICS[run]
        check(diag.get("n_repetitive_answers") == expect["n_repetitive_answers"],
              f"{run}: {expect['n_repetitive_answers']} repetitive answers")
        check(close(diag.get("distinct_answer_ratio"), expect["distinct_answer_ratio"], 0.0005),
              f"{run}: distinct-answer ratio {expect['distinct_answer_ratio']:.3f}")
        check(diag.get("n_empty_answers") == 0, f"{run}: no empty answers")

    # ---- manuscript text checks
    repo_url = "https://github.com/BilalMubarakIdris/hausa-hd-abstention"
    check(tex.count(repo_url) == 2, "manuscript cites the public repository URL twice")
    for stale in ("bilal-idris/hausa_hd_abstention", "coding-agent-lab/hausa-hd-abstention"):
        check(stale not in tex, f"no stale repository URL ({stale})")

    check("simulation" not in tex.lower(), "manuscript contains no 'simulation'")
    for word in ("synthetic", "placeholder", "dummy"):
        check(word not in tex.lower(), f"manuscript contains no '{word}'")

    cited = set()
    for match in re.finditer(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex):
        cited.update(key.strip() for key in match.group(1).split(","))
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    check(not (cited - bib_keys), f"all {len(cited)} cited keys resolve in bib")
    check(not (bib_keys - cited), f"no uncited bib entries ({len(bib_keys)} entries)")

    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    check(abstract is not None, "abstract environment present")
    if abstract:
        text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", abstract.group(1))
        words = re.findall(r"\b[\w'-]+\b", text.replace("%", " "))
        check(150 <= len(words) <= 250, f"abstract length {len(words)} words (150-250)")

    keywords = re.search(r"\\textbf\{Keywords:\}(.*?)(?:\n\s*\n|\\par|\\section)", tex, re.S)
    check(keywords is not None, "keywords line present")
    if keywords:
        items = [k.strip() for k in keywords.group(1).split(",") if k.strip()]
        check(4 <= len(items) <= 6, f"{len(items)} keywords (4-6)")

    availability = re.search(r"\\paragraph\{Data availability\.\}(.*?)(?:\n\s*\n|\\end\{document\})",
                             tex, re.S)
    check(availability is not None, "Data availability paragraph present")
    if availability:
        block = availability.group(1)
        for run in RUNS:
            for kind, ext in (("generations", "jsonl"), ("metrics", "json"), ("config", "json")):
                name = f"{kind}_{run}.{ext}"
                check(name.replace("_", r"\_") in block or name in block,
                      f"Data availability names {name}")
        check("results/real/" in block or r"results/real/" in block,
              "Data availability points at results/real/")

    if failures:
        print(f"\n{len(failures)} of {checks} checks failed.")
        return 1
    print(f"\nAll {checks} checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
