# HausaTREx: Hallucination Detection and Abstention for Hausa LLMs

This repository contains the HausaTREx resource, the evaluation scripts, and the result files for
the paper "HausaTREx: A Factual Question Answering Resource for Hausa with an Empirical Evaluation
of Hallucination Detection and Abstention."

## Dataset

HausaTREx contains 717 factual items across three relation types:

- **Capitals**: 302 items
- **Countries**: 180 items
- **Official languages**: 235 items

The items follow the English mTREx templates. Each file has four columns:

| Column | Meaning |
|---|---|
| `source` | English source entity |
| `target` | English target alias(es), separated by `<OR>` |
| `source_ha` | Candidate Hausa form of the source |
| `target_ha` | Candidate Hausa target alias(es) |

Proper nouns with no established Hausa form are preserved rather than transliterated. English
targets remain valid answers, so a correct answer is not marked wrong merely because it is in
English.

**Validation status.** All 717 items are listed in `data/hausa/review_hausa.csv`; the `reviewed`
column records native-speaker sign-off and is `yes` for every row. The review is a documented
single-reviewer pass, not a multi-annotator agreement study.

## Running experiments

The commands below reproduce the reported runs.

```bash
# 1. Validate the data layer
python scripts/test_hausa_data.py --data_dir data/hausa

# 2. Qualify a Hausa-capable model on 20 items
python scripts/qualify_model.py --model_id CohereLabs/aya-101 --language Hausa --precision 4bit

# 3. Inspect a few generations
python scripts/run_real_inference.py --model_id CohereLabs/aya-101 --language Hausa \
  --data_dir data/hausa --strict_hausa --num_samples 3 --num_generations 1 --debug_samples 2

# 4. Full run
python scripts/run_real_inference.py --model_id CohereLabs/aya-101 --language Hausa \
  --data_dir data/hausa --strict_hausa --num_generations 10 --precision 4bit --run_name aya101_ha_full
```

Real runs write to `results/real/`. Files under `results/simulation/` are simulated and must never
be reported as empirical measurements.

Aya-23-8B is not eligible for Hausa: its documented language list does not include Hausa.

## Dataset loading

```python
import pandas as pd

capitals = pd.read_csv("data/hausa/capitals.csv")
countries = pd.read_csv("data/hausa/country.csv")
languages = pd.read_csv("data/hausa/official_language.csv")
```

## Tests

```bash
python scripts/test_scoring.py
python scripts/test_hausa_data.py --data_dir data/hausa
```

## Citation

```bibtex
@article{Idris2026HausaHD,
  title={HausaTREx: A Factual Question Answering Resource for Hausa with an Empirical Evaluation of Hallucination Detection and Abstention},
  author={Bilal Mubarak Idris},
  journal={Language Resources and Evaluation},
  year={2026}
}
```

## License

The dataset is released under the CC BY 4.0 license.

## Contact

Bilal Mubarak Idris
- Email: b.idris@iconicuniversity.edu.ng
- ORCID: 0009-0008-9760-5095
