# HausaTREx: Hallucination Detection and Abstention for Hausa LLMs

This repository contains the dataset, scripts, and results for the paper "When to Say 'Ban Saniba': Language-Aware Hallucination Detection and Abstention for Hausa LLMs."

## Dataset

HausaTREx is a factual QA dataset with 754 entries across three categories:

- **Capitals**: 302 entries
- **Countries**: 217 entries
- **Official Languages**: 235 entries

### File Format

Each CSV file contains:
- `question`: Hausa question
- `target`: Expected answer
- `alternatives`: Alternative correct answers
- `category`: Entity category

## Usage

### Running Experiments

1. Open `scripts/fast_experiment.ipynb` in Google Colab
2. Run all cells
3. Results will be saved to `results/`

### Dataset Loading

```python
import pandas as pd

capitals = pd.read_csv('data/hausa/capitals.csv')
countries = pd.read_csv('data/hausa/country.csv')
languages = pd.read_csv('data/hausa/official_language.csv')
```

## Citation

If you use this dataset in your research, please cite:

```bibtex
@article{Idris2026HausaHD,
  title={When to Say `Ban Saniba': Language-Aware Hallucination Detection and Abstention for Hausa LLMs},
  author={Bilal Mubarak Idris},
  journal={Language Resources and Evaluation},
  year={2026}
}
```

## License

This dataset is released under the CC BY 4.0 license.

## Contact

Bilal Mubarak Idris
- Email: b.idris@iconicuniversity.edu.ng
- ORCID: 0009-0008-9760-5095
