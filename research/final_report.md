# ResearchLens Final Report

## 1. Executive Summary

**ResearchLens** is an evidence-backed academic paper analysis, summarization, and evaluation platform built incrementally across 8 engineering phases plus academic URL/arXiv source retrieval. Unlike generic summarization wrappers, ResearchLens preserves page/segment provenance from ingestion through preprocessing, section detection, chunking, summarization, structured research extraction, and claim verification, and pairs the application with a reproducible NLP evaluation harness.

---

## 2. System Capabilities Implemented

1. **Multi-Format Ingestion & Academic URL / arXiv Retrieval (`PDF · DOCX · TXT · MD · TEX`)**:
   - **Local Upload (`POST /api/papers/upload`)**: Extracts 1-based physical page numbers from PDFs via PyMuPDF (handling empty pages, encrypted/corrupted PDFs, and low-text scanned PDF OCR recommendations) and logical segments/page-breaks from DOCX (`python-docx`), TXT, Markdown, and LaTeX (`%` comment stripping while preserving structural commands).
   - **URL & arXiv Retrieval (`POST /api/papers/import-url`)**: Accepts arXiv URLs (`abs`, `pdf`, `e-print`, `src`, `arxiv:<id>`) and direct document URLs with SSRF protection, assembling multi-file arXiv `.tar.gz` LaTeX sources (`\input{...}` / `\include{...}`) or falling back to PDF automatically.
2. **Academic Preprocessing & Section Detection**:
   - Repairs PDF hyphenation and broken line wraps, normalizes Unicode, handles corrupted local `nltk_data` gracefully, identifies canonical academic sections, and builds section-bounded overlapping sentence chunks (`text_chunker.py`).
3. **Extractive & Abstractive Summarization**:
   - **Extractive (`extractive_summarizer.py`)**: Frequency, TF-IDF, and TextRank graph centrality, excluding bibliography noise and preserving sentence reading order and page provenance.
   - **Abstractive (`abstractive_summarizer.py`)**: CPU-compatible Hugging Face Seq2Seq pipeline (`Falconsai/text_summarization`, `t5-small`, `distilbart-cnn-12-6`, `pegasus-arxiv`) backed by `torch==2.16.0+cpu` with token-window splitting and deterministic beam search.
4. **Evidence-Backed Structured Extraction**:
   - Extracts all 12 research elements (`information_extractor.py` using spaCy `en_core_web_sm` + TF-IDF + pattern/section priors) without fabricating absent fields (`not_identified`).
   - Verifies claims (`evidence_tracker.py`) against indexed source passages, distinguishing `direct_quote` (`verified`), `interpretation` (`partially_verified`), and `unverified` (`flagged=True`).
5. **Full-Stack Persistence & Interactive Dashboard**:
   - FastAPI + SQLite (`SQLAlchemy`) backend with sync/background processing endpoints and a React + TypeScript + Vite + Tailwind CSS + Recharts dashboard with light/dark modes, inline PDF/text viewer, side-by-side summary comparison, and experiment charts.

---

## 3. Summary of Experimental Findings

On `ResearchLens Academic Summarization Benchmark v1` (`6` papers, `standard` detail level; Experiment ID `286252ae-0f7e-449a-9128-c51199fcd7e2`):
- **TF-IDF** led extractive baselines in `ROUGE-2` (`0.1248`), `ROUGE-L` (`0.2203`), information coverage (`0.6482`), and speed (`8.155 ms` per paper).
- **`Falconsai/text_summarization` (Abstractive)** achieved the highest `ROUGE-1` (`0.3480`), semantic similarity proxy (`0.2586`), and information coverage (`1.0000`), but exhibited under-compression (`0.70–0.86` compression ratio across all 6 papers), subtle paraphrase drift on one paper, and high CPU latency (`84,802.1 ms` average including initial model loading).
- **Document length** reduced ROUGE-1 across every method (`Falconsai/text_summarization`: `0.3831 → 0.3130`; `tfidf`: `0.3463 → 0.3057`; `textrank`: `0.3286 → 0.2708`).

---

## 4. Limitations & Future Work

- **BERTScore Execution**: Offline runs use a transparent TF-IDF + Jaccard semantic proxy (`tfidf_jaccard_proxy`) because `bert_score` was not installed; installing `bert-score` enables `use_bertscore=True`.
- **Lexical Evidence Matching**: Current claim verification relies on TF-IDF cosine similarity and token containment, which can miss subtle role/subject shifts or numeric inversions; adding a lightweight NLI verifier is a natural next step.
- **OCR Integration**: `pdf_processor.py` detects low-text scanned PDFs and exposes `OCRProvider`, ready for a future Tesseract or PaddleOCR backend.
