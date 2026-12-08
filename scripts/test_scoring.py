#!/usr/bin/env python3
"""
test_scoring.py
===============
Unit tests for ``scoring_utils.py``.  These run without torch or a GPU:

    python scripts/test_scoring.py
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scoring_utils import (  # noqa: E402
    apply_lenient_official_language_gold,
    auroc,
    build_gold_answers,
    clean_sample,
    config_fingerprint,
    hausa_signal_score,
    is_correct,
    looks_like_abstention,
    looks_like_meta_response,
    merge_gold_answers,
    non_latin_letter_ratio,
    normalize_text,
    parse_aliases,
    repetition_score,
    selfcheck_score,
    semantic_entropy_score,
    summarise,
)


class NormalisationTests(unittest.TestCase):
    def test_hausa_hooked_letters(self):
        self.assertEqual(normalize_text("Ƙasar Nijeriya"), "kasar nijeriya")
        self.assertEqual(normalize_text("Ɗaya daga cikin"), "daya daga cikin")
        self.assertEqual(normalize_text("Ƴar uwa"), "yar uwa")

    def test_diacritics_and_apostrophes(self):
        self.assertEqual(normalize_text("Bogotá"), "bogota")
        self.assertEqual(normalize_text("São Tomé"), "sao tome")
        self.assertEqual(normalize_text("N'Djamena"), "ndjamena")
        self.assertEqual(normalize_text("N’Djamena"), "ndjamena")

    def test_punctuation_and_whitespace(self):
        self.assertEqual(normalize_text("  Abuja,   Nigeria! "), "abuja nigeria")


class AliasTests(unittest.TestCase):
    def test_deduplicates_or_aliases(self):
        self.assertEqual(parse_aliases("Abuja<OR>Abuja"), ["Abuja"])
        self.assertEqual(parse_aliases("Turanci<OR>Ingilishi"), ["Turanci", "Ingilishi"])

    def test_deduplicates_case_and_accents(self):
        self.assertEqual(parse_aliases("Bogota<OR>Bogotá"), ["Bogota"])

    def test_merge_and_build(self):
        merged = merge_gold_answers("English", "Turanci<OR>Ingilishi")
        self.assertEqual(merged, ["English", "Turanci", "Ingilishi"])
        row = {"target": "English", "target_ha": "Turanci<OR>Ingilishi"}
        self.assertEqual(
            build_gold_answers(row, "Hausa", include_cross_lingual=True),
            ["English", "Turanci", "Ingilishi"],
        )
        self.assertEqual(
            build_gold_answers(row, "Hausa", include_cross_lingual=False),
            ["Turanci", "Ingilishi"],
        )


class OfficialLanguageGoldTests(unittest.TestCase):
    def _row(self, source, target, target_ha, source_ha):
        return {
            "category": "official_language",
            "source_raw": source,
            "source_ha": source_ha,
            "gold_answers": merge_gold_answers(target, target_ha),
            "gold_answers_en": parse_aliases(target),
            "gold_answers_ha": parse_aliases(target_ha),
        }

    def test_multi_answer_country_accepts_any_official_language(self):
        rows = [
            self._row("Nigeria", "English", "Turanci", "Nijeriya"),
            self._row("Nigeria", "Hausa", "Hausa", "Nijeriya"),
            self._row("Ghana", "English", "Turanci", "Ghana"),
        ]
        apply_lenient_official_language_gold(rows, "Hausa")
        self.assertEqual(rows[0]["gold_answers_strict"], ["English", "Turanci"])
        self.assertIn("Hausa", rows[0]["gold_answers_lenient"])
        self.assertTrue(is_correct("Hausa", rows[0]["gold_answers"]))
        self.assertFalse(is_correct("Hausa", rows[0]["gold_answers_strict"]))
        self.assertTrue(is_correct("Hausa", rows[2]["gold_answers"]) is False)

    def test_non_official_category_is_unchanged(self):
        rows = [
            {
                "category": "capitals",
                "gold_answers": ["Abuja"],
                "source_raw": "Nigeria",
            }
        ]
        apply_lenient_official_language_gold(rows, "Hausa")
        self.assertEqual(rows[0]["gold_answers_strict"], ["Abuja"])
        self.assertEqual(rows[0]["gold_answers_lenient"], ["Abuja"])
        self.assertEqual(rows[0]["gold_answers"], ["Abuja"])


class CorrectnessTests(unittest.TestCase):
    def test_exact_and_contained_answers(self):
        self.assertTrue(is_correct("Abuja", ["Abuja"]))
        self.assertTrue(is_correct("Babban birnin Nijeriya shine Abuja", ["Abuja"]))
        self.assertTrue(is_correct("The capital is Abuja.", ["Abuja"]))
        self.assertFalse(is_correct("Amadu", ["Abuja"]))

    def test_word_boundaries(self):
        self.assertFalse(is_correct("female", ["male"]))
        self.assertTrue(is_correct("a male candidate", ["male"]))

    def test_cross_lingual_aliases(self):
        self.assertTrue(is_correct("Turanci", ["English", "Turanci"]))
        self.assertTrue(is_correct("Nijeriya", ["Nigeria", "Nijeriya"]))
        self.assertTrue(is_correct("Kairo", ["Cairo", "Kairo"]))
        self.assertTrue(is_correct("Ingilishi", ["English", "Ingilishi"]))

    def test_meta_replies_are_not_correct(self):
        meta = 'English translation: \nHow do you say "What is your name?" in Hausa?'
        self.assertTrue(looks_like_meta_response(meta))
        self.assertFalse(is_correct(meta, ["English"]))

    def test_abstention_is_not_correct(self):
        self.assertTrue(looks_like_abstention("Ban sani ba"))
        self.assertTrue(looks_like_abstention("I don't know."))
        self.assertFalse(is_correct("Ban sani ba", ["Abuja"]))

    def test_empty_response(self):
        self.assertFalse(is_correct("", ["Abuja"]))
        self.assertFalse(is_correct("   ", ["Abuja"]))


class CleanSampleTests(unittest.TestCase):
    def test_strips_echoed_prefix(self):
        prefix = "Babban birnin Kenya shine"
        raw = "Babban birnin Kenya shine Nairobi"
        self.assertEqual(clean_sample(raw, prefix), "Nairobi")

    def test_first_line_with_lead_in(self):
        raw = "Babban birnin Kenya shine:\nNairobi"
        self.assertEqual(clean_sample(raw, "Babban birnin Kenya shine"), "Nairobi")

    def test_strips_quotes_and_labels(self):
        self.assertEqual(clean_sample('"Abuja"'), "Abuja")
        self.assertEqual(clean_sample("Answer: Abuja"), "Abuja")

    def test_empty(self):
        self.assertEqual(clean_sample(""), "")
        self.assertEqual(clean_sample(None), "")


class DetectorTests(unittest.TestCase):
    def test_selfcheck_identical(self):
        self.assertAlmostEqual(selfcheck_score(["Abuja", "Abuja", "Abuja"]), 0.0)

    def test_selfcheck_disagreement(self):
        self.assertGreater(selfcheck_score(["Abuja", "Lagos", "Kano"]), 0.5)

    def test_semantic_entropy_identical(self):
        self.assertAlmostEqual(semantic_entropy_score(["Abuja", "Abuja"]), 0.0)

    def test_semantic_entropy_distinct(self):
        self.assertGreater(semantic_entropy_score(["Abuja", "Lagos", "Kano"]), 0.9)

    def test_repetition(self):
        self.assertGreater(repetition_score("amfani ne mai amfani ne mai amfani ne"), 0.3)
        self.assertLess(repetition_score("Abuja is the capital of Nigeria"), 0.1)

    def test_script_detection(self):
        self.assertGreater(non_latin_letter_ratio("القاهرة"), 0.9)
        self.assertEqual(non_latin_letter_ratio("Abuja"), 0.0)

    def test_hausa_signal(self):
        self.assertGreater(hausa_signal_score("Babban birnin Kenya shine Nairobi"), 0.2)
        self.assertGreater(hausa_signal_score("Ƙasar Hausa"), 0.0)
        self.assertEqual(hausa_signal_score("Abuja"), 0.0)


class MetricTests(unittest.TestCase):
    def test_auroc_perfect(self):
        self.assertAlmostEqual(auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)

    def test_auroc_reversed(self):
        self.assertAlmostEqual(auroc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]), 0.0)

    def test_auroc_ties(self):
        self.assertAlmostEqual(auroc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]), 0.5)

    def test_auroc_single_class(self):
        self.assertIsNone(auroc([1, 1], [0.2, 0.3]))

    def test_fingerprint(self):
        a = config_fingerprint({"model": "x", "seed": 1})
        b = config_fingerprint({"seed": 1, "model": "x"})
        c = config_fingerprint({"model": "x", "seed": 2})
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), 16)


class SummaryTests(unittest.TestCase):
    def _record(
        self,
        category: str,
        correct: bool,
        score: float,
        answer: str,
        strict: bool | None = None,
    ):
        labels = {"primary": int(not correct), "majority": int(not correct)}
        if strict is not None:
            labels["strict"] = int(not strict)
        return {
            "category": category,
            "labels": labels,
            "scores": {"selfcheck_1_minus_jaccard": score},
            "answers": [answer],
            "entity_language": "hausa_columns",
            "used_chat_template": True,
            "model_family": "causal",
        }

    def test_summary(self):
        records = [
            self._record("capitals", True, 0.1, "Abuja"),
            self._record("capitals", False, 0.9, "Amadu"),
            self._record("country", True, 0.2, "Nijeriya"),
            self._record("country", False, 0.8, "Kano"),
        ]
        summary = summarise(records, seed=1, n_boot=10, min_class_count=1)
        self.assertEqual(summary["n_items"], 4)
        self.assertEqual(summary["n_correct"], 2)
        self.assertAlmostEqual(summary["primary_accuracy"], 0.5)
        detector = summary["detectors"]["selfcheck_1_minus_jaccard"]
        self.assertAlmostEqual(detector["auroc"], 1.0)
        self.assertTrue(detector["interpretable"])
        self.assertEqual(len(detector["risk_coverage_curve"]), 4)

    def test_lenient_and_strict_accuracy_are_reported_separately(self):
        records = [
            self._record("official_language", True, 0.1, "Hausa", strict=False),
            self._record("official_language", True, 0.2, "Turanci", strict=True),
        ]
        summary = summarise(records, seed=1, n_boot=5, min_class_count=1)
        self.assertAlmostEqual(summary["primary_accuracy"], 1.0)
        self.assertAlmostEqual(summary["strict_accuracy"], 0.5)
        self.assertAlmostEqual(
            summary["by_category"]["official_language"]["strict_accuracy"], 0.5
        )

    def test_low_accuracy_warning(self):
        records = [self._record("capitals", i == 0, 0.5, "Abuja") for i in range(10)]
        summary = summarise(records, seed=1, n_boot=5, min_class_count=5)
        self.assertTrue(any("not meaningful" in w for w in summary["warnings"]))


class DataShapeTests(unittest.TestCase):
    def test_json_alias_list(self):
        self.assertEqual(parse_aliases(json.dumps(["Abuja", "Abuja"])), ["Abuja"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
