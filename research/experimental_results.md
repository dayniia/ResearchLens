# Experimental Results

All results below were obtained directly from running `run_summarization_experiment()` on `ResearchLens Academic Summarization Benchmark v1` (`6` papers, `detail_level="standard"`) and persisted in [experiment_results.json](file:///c:/Users/amsal/OneDrive/Desktop/OneDrive/Documenti/myProjects/researchlens/dataset/experiment_results.json) (Experiment ID: `b344034e-b488-4d0c-9bab-1dabb9b9a4a5`). No metrics were fabricated or extrapolated.

---

## 1. Aggregate Model Comparison

| Model | Approach | Papers | ROUGE-1 | ROUGE-2 | ROUGE-L | Semantic Proxy (`tfidf_jaccard_proxy`) | BERTScore F1 | Factual Consistency | Info Coverage | Avg Time (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frequency` | Extractive | 6 | 0.3048 | 0.1034 | 0.2034 | 0.1996 | `null` | 1.0000 | 0.5926 | 32.575 |
| `tfidf` | Extractive | 6 | **0.3260** | **0.1248** | **0.2203** | **0.2105** | `null` | 1.0000 | **0.6482** | 33.460 |
| `textrank` | Extractive | 6 | 0.2997 | 0.1072 | 0.2169 | 0.2033 | `null` | 1.0000 | 0.5741 | 34.096 |

*(Note: `avg_bertscore_f1` is `null` because `bert_score` and `torch` were not installed in the offline evaluation environment; abstractive live-weight evaluation was omitted for the same reason.)*

---

## 2. Document Length Sensitivity (ROUGE-1)

Papers were split at median word count into `short_or_medium` vs. `long` manuscripts:

| Document Length Bucket | `frequency` ROUGE-1 | `tfidf` ROUGE-1 | `textrank` ROUGE-1 |
|---|---:|---:|---:|
| `short_or_medium` | 0.3060 | 0.3463 | 0.3286 |
| `long` | 0.3037 | 0.3057 | 0.2708 |

---

## 3. Error Analysis Findings

Automated diagnostics in [error_analysis.py](file:///c:/Users/amsal/OneDrive/Desktop/OneDrive/Documenti/myProjects/researchlens/backend/app/evaluation/error_analysis.py) flagged `6` diagnostic cases across the 18 paper-model runs:

- **`low_information_coverage` (4 cases)**:
  - `paper-01-extractive-eval` (`frequency`): coverage `0.44`, missed `objectives`, `datasets`, `contributions`, `limitations`.
  - `paper-04-code-review` (`frequency`): coverage `0.44`, missed `research_problem`, `objectives`, `main_findings`, `limitations`.
  - `paper-04-code-review` (`textrank`): coverage `0.44`, missed `research_problem`, `objectives`, `main_findings`, `contributions`.
  - `paper-06-long-rag-hallucination` (`tfidf`): coverage `0.44`, missed `research_problem`, `objectives`, `main_findings`, `contributions`.
- **`low_lexical_overlap` (2 cases)**:
  - `paper-06-long-rag-hallucination` (`tfidf`: ROUGE-1 `0.241`; `textrank`: ROUGE-1 `0.229`).
- **`unsupported_claims` (0 cases)**: All three extractive approaches maintained `100%` factual support because every selected sentence is verbatim from the source paper.

---

## 4. Discussion of Strengths and Weaknesses

1. **Why TF-IDF outperformed Frequency and TextRank here**: Academic papers express core technical contributions (datasets, benchmarks, architectures, metrics) via rare domain terms. TF-IDF directly upweights those distinctive terms, yielding higher ROUGE-1 (`0.3260`) and higher research field coverage (`0.6482`).
2. **Why ROUGE drops on longer papers**: Under a fixed `standard` sentence budget (`~22%`, capped at `4-7` sentences), longer manuscripts distribute key information across more sections, causing fixed-budget extractive summaries to miss secondary fields (`limitations`, `future_work`) and lose lexical overlap on `paper-06-long-rag-hallucination`.
3. **Speed & Grounding**: All three extractive baselines execute in `~32–34 ms` per paper on CPU with zero unsupported claims, making them strong, transparent baselines and candidate-selectors for downstream abstractive synthesis.
