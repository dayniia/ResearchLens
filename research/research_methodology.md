# Research Methodology

## 1. Central Research Question

> **How do extractive and abstractive summarization approaches compare in preserving important information and factual consistency when summarizing academic research papers?**

### Research Subquestions
1. Which approach produces summaries with stronger lexical and semantic alignment to human reference summaries?
2. Which approach preserves more structured research elements (problem, objectives, methodology, datasets, models, findings, limitations, future work)?
3. How frequently do generated summaries introduce unsupported claims?
4. How does document length affect summarization quality?
5. How do Frequency, TF-IDF, TextRank, and pretrained abstractive models compare on academic documents under CPU constraints?

---

## 2. Benchmark Dataset

Experiments use **`ResearchLens Academic Summarization Benchmark v1`** ([benchmark_papers.json](file:///c:/Users/amsal/OneDrive/Desktop/OneDrive/Documenti/myProjects/researchlens/dataset/benchmark_papers.json)), comprising 6 multi-page/multi-segment academic manuscripts across NLP, clinical informatics, computer vision, software security, climate modeling, and RAG citation grounding, spanning `.pdf`, `.md`, `.tex`, and `.txt` structural conventions with human-written reference summaries.

---

## 3. Preprocessing and Pipeline Standardization

Every benchmark manuscript passes through the exact same deterministic pipeline before summarization:
1. **Preprocessing (`text_preprocessor.py`)**: Unicode NFKC normalization, hyphenation repair, line-wrap merging, and inline Markdown/LaTeX cleanup.
2. **Section Detection (`section_detector.py`)**: Identifies canonical sections (`abstract`, `introduction`, `related_work`, `methodology`, `results`, `discussion`, `limitations`, `future_work`, `references`) and preserves per-page provenance.
3. **Candidate Filtering**: `references`, `acknowledgments`, and `preamble` lines are excluded from candidate summary sentences so bibliography entries never pollute summaries.

---

## 4. Compared Models & Configuration

- **Frequency Baseline**: Normalized non-stopword counts with square-root length damping (`detail_level="standard"`).
- **TF-IDF Weighting**: `TfidfVectorizer(sublinear_tf=True, norm=None)` normalized by $\sqrt{\text{non-zero terms}}$.
- **TextRank**: TF-IDF cosine similarity graph with zeroed self-loops and PageRank power iteration ($d = 0.85$, $\text{tol} = 10^{-6}$).
- **Abstractive Module (`abstractive_summarizer.py`)**: CPU-compatible Hugging Face Seq2Seq pipeline (`Falconsai/text_summarization`, `t5-small`, `sshleifer/distilbart-cnn-12-6`, `google/pegasus-arxiv`) using deterministic beam search (`num_beams=2`, `do_sample=False`, `no_repeat_ngram_size=3`). *(Note: Live PyTorch weight execution requires installing CPU `torch`; offline benchmark runs report extractive baselines without fabricating abstractive scores.)*

---

## 5. Evaluation Metrics

Implemented in [metrics.py](file:///c:/Users/amsal/OneDrive/Desktop/OneDrive/Documenti/myProjects/researchlens/backend/app/evaluation/metrics.py), [experiments.py](file:///c:/Users/amsal/OneDrive/Desktop/OneDrive/Documenti/myProjects/researchlens/backend/app/evaluation/experiments.py), and [error_analysis.py](file:///c:/Users/amsal/OneDrive/Desktop/OneDrive/Documenti/myProjects/researchlens/backend/app/evaluation/error_analysis.py):
- **ROUGE-1, ROUGE-2, ROUGE-L** (F1 overlap against human reference summaries).
- **Semantic Similarity** (`tfidf_jaccard_proxy` offline; `bertscore` when `bert_score` + `torch` are installed).
- **Factual Consistency**: `verify_summary_claims()` computes `support_ratio` and flags unverified sentences (`similarity < 0.35`).
- **Information Coverage**: Fraction of identified research fields (`research_problem`, `objectives`, `methodology`, `datasets`, `models`, `main_findings`, `contributions`, `limitations`, `future_work`) reflected in the summary ($\ge 25\%$ non-stopword token overlap).
- **Processing Time**: Wall-clock milliseconds per paper (`time.perf_counter()`).
- **Document Length Analysis**: Papers split at median document word count into `short_or_medium` and `long` buckets.
