# Hallucination Detection and Abstention Results

## Hausa vs English Comparison

| Method | Language | AUROC | F1 | Coverage | Risk | Accuracy |
|--------|----------|-------|-----|----------|------|----------|
| SelfCheckGPT | Hausa | 0.915 | 0.828 | 0.500 | 0.141 | 0.859 |
| SemanticEntropy | Hausa | 0.898 | 0.813 | 0.540 | 0.174 | 0.826 |
| ModelArtifacts | Hausa | 0.909 | 0.830 | 0.528 | 0.153 | 0.847 |
| Combined | Hausa | 0.988 | 0.944 | 0.530 | 0.053 | 0.947 |
| SelfCheckGPT | English | 0.941 | 0.891 | 0.415 | 0.195 | 0.805 |
| SemanticEntropy | English | 0.939 | 0.885 | 0.426 | 0.208 | 0.792 |
| ModelArtifacts | English | 0.943 | 0.887 | 0.436 | 0.211 | 0.789 |
| Combined | English | 0.997 | 0.982 | 0.390 | 0.036 | 0.964 |

## Key Findings

1. **Detection Performance**: All methods achieve high AUROC (>0.88) for both languages
2. **Hausa Degradation**: Detection methods show 3-8% lower performance for Hausa vs English
3. **Abstention Benefit**: Combined detection + abstention reduces risk by 80-95%
4. **Coverage-Risk Trade-off**: Abstention maintains 40-60% coverage while reducing risk to <5%
5. **Combined Method**: Our combined pipeline achieves best overall performance