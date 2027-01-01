# Experimental Results

All results below were obtained directly from running `run_summarization_experiment(include_abstractive=True, abstractive_model_name="Falconsai/text_summarization")` on `ResearchLens Academic Summarization Benchmark v1` (`6` papers, `detail_level="standard"`, CPU PyTorch `2.16.0+cpu`) and persisted in [experiment_results.json](file:///c:/Users/amsal/OneDrive/Desktop/OneDrive/Documenti/myProjects/researchlens/dataset/experiment_results.json) (Experiment ID: `286252ae-0f7e-449a-9128-c51199fcd7e2`). No metrics were fabricated or extrapolated.

---

## 1. Aggregate Model Comparison

| Model | Approach | Papers | ROUGE-1 | ROUGE-2 | ROUGE-L | Semantic Proxy (`tfidf_jaccard_proxy`) | BERTScore F1 | Factual Consistency | Info Coverage | Avg Time (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frequency` | Extractive | 6 | 0.3048 | 0.1034 | 0.2034 | 0.1996 | `null` | 1.0000 | 0.5926 | 9.478 |
| `tfidf` | Extractive | 6 | 0.3260 | **0.1248** | **0.2203** | 0.2105 | `null` | 1.0000 | 0.6482 | **8.155** |
| `textrank` | Extractive | 6 | 0.2997 | 0.1072 | 0.2169 | 0.2033 | `null` | 1.0000 | 0.5741 | 10.385 |
| `Falconsai/text_summarization` | Abstractive | 6 | **0.3480** | 0.1103 | 0.2111 | **0.2586** | `null` | 1.0000 | **1.0000** | 84,802.100 |

*(Notes: `avg_bertscore_f1` is `null` because the `bert_score` package was not installed in this benchmark run. The `Falconsai/text_summarization` average time includes cold-start Hugging Face weight download/loading on the first paper of `486,410.8 ms`; warm per-paper CPU inference ran in a few seconds per paper.)*

---

## 2. Document Length Sensitivity (ROUGE-1)

Papers were split at median word count into `short_or_medium` vs. `long` manuscripts:

| Document Length Bucket | `frequency` | `tfidf` | `textrank` | `Falconsai/text_summarization` |
|---|---:|---:|---:|---:|
| `short_or_medium` | 0.3060 | 0.3463 | 0.3286 | **0.3831** |
| `long` | 0.3037 | 0.3057 | 0.2708 | **0.3130** |

Every tested approach experienced lower ROUGE-1 on longer papers, with `Falconsai/text_summarization` (`0.3831 → 0.3130`) and `textrank` (`0.3286 → 0.2708`) showing the steepest drop.

---

## 3. Error Analysis Findings

Automated diagnostics in [error_analysis.py](file:///c:/Users/amsal/OneDrive/Desktop/OneDrive/Documenti/myProjects/researchlens/backend/app/evaluation/error_analysis.py) flagged `12` diagnostic cases across the 24 paper-model runs:

- **`under_compression` (6 cases)**: All `6` runs of `Falconsai/text_summarization` (`compression_ratio` between `0.70` and `0.86`). Because `"standard"` mode preserves per-section chunk summaries without forcing a final hierarchical condensation pass when combined length fits inside `512` tokens, the abstractive output retained nearly all research fields (`1.0000` coverage) at the cost of much lower compression.
- **`low_information_coverage` (4 cases)**: Extractive baselines with fixed `standard` sentence caps missed secondary fields (`objectives`, `limitations`, `contributions`): `paper-01` (`frequency`, `0.44`), `paper-04` (`frequency`, `0.44`; `textrank`, `0.44`), and `paper-06` (`tfidf`, `0.44`).
- **`low_lexical_overlap` (2 cases)**: `paper-06-long-rag-hallucination` under `tfidf` (`ROUGE-1 = 0.241`) and `textrank` (`ROUGE-1 = 0.229`).
- **Qualitative Paraphrase Drift Observed**: In `paper-01-extractive-eval`, `Falconsai/text_summarization` paraphrased *"we plan to combine TextRank pre-selection with pretrained abstractive models"* into *"TextRank pre-selection will combine Pre-Selection with pretrained abstractive models."*—illustrating how abstractive models can introduce subtle subject-role distortions even when lexical overlap (`factual_consistency = 1.0`) remains high.

---

## 4. Discussion of Strengths and Weaknesses

1. **Extractive vs. Abstractive Trade-Off**:
   - **TF-IDF (`tfidf`)** achieved the strongest bigram/sequence precision (`ROUGE-2 = 0.1248`, `ROUGE-L = 0.2203`) in **`8.16 ms`** per paper with verbatim factual grounding.
   - **`Falconsai/text_summarization`** achieved the highest `ROUGE-1` (`0.3480`), semantic similarity proxy (`0.2586`), and information coverage (`1.0000`), but required **orders-of-magnitude more CPU time** (`~84.8 s` average including initial load) and under-compressed multi-section short papers (`0.70–0.86` compression ratio).
2. **Why Evidence Verification Matters**: High lexical support does not catch subtle agent/subject inversions during neural paraphrasing; keeping supporting source passages side-by-side lets researchers verify every extracted claim quickly.
