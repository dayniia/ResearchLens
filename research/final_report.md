# ResearchLens Final Report

## 1. Executive Summary

**ResearchLens** is an evidence-backed academic paper analysis, summarization, and evaluation platform built across 8 incremental engineering phases. Unlike generic summarization wrappers, ResearchLens preserves page/segment provenance from ingestion through preprocessing, section detection, chunking, summarization, structured research extraction, and claim verification, and pairs the application with a reproducible NLP evaluation harness.

---

## 2. System Capabilities Implemented

1. **Multi-Format Document Ingestion (`PDF · DOCX · TXT · MD · TEX`)**:
   - Extracts physical 1-based page numbers from PDFs via PyMuPDF (handling empty pages, encrypted/corrupted PDFs, and low-text scanned PDF OCR recommendations) and logical segments/page-breaks from DOCX (`python-docx`), TXT, Markdown, and LaTeX (`%` comment stripping while preserving structural commands).
   - Schema fields (`source_type`, `source_url`) and modular `extract_document()` design prepare the backend for future arXiv / academic URL source retrieval.
2. **Academic Preprocessing & Section Detection**:
   - Repairs PDF hyphenation and broken line wraps, normalizes Unicode, identifies canonical academic sections (`abstract`, `introduction`, `related_work`, `methodology`, `results`, `discussion`, `conclusion`, `limitations`, `future_work`, `references`), and creates section-bounded overlapping sentence chunks (`text_chunker.py`).
3. **Extractive & Abstractive Summarization**:
   - **Extractive (`extractive_summarizer.py`)**: Frequency, TF-IDF, and TextRank graph centrality, excluding references/acknowledgments and preserving sentence reading order and page numbers.
   - **Abstractive (`abstractive_summarizer.py`)**: Token-windowed Hugging Face Seq2Seq pipeline (`Falconsai/text_summarization`, `t5-small`, `distilbart-cnn-12-6`, `pegasus-arxiv`) with hierarchical condensation and deterministic beam search.
4. **Evidence-Backed Structured Extraction**:
   - Extracts all 12 research elements (`information_extractor.py` using spaCy `en_core_web_sm` + TF-IDF + pattern/section priors) without fabricating absent fields (`not_identified`).
   - Verifies claims (`evidence_tracker.py`) against indexed source passages, distinguishing `direct_quote` (`verified`), `interpretation` (`partially_verified`), and `unverified` (`flagged=True`).
5. **Full-Stack Persistence & Interactive Dashboard**:
   - FastAPI + SQLite (`SQLAlchemy`) backend with sync/background processing endpoints and a React + TypeScript + Vite + Tailwind CSS + Recharts dashboard with light/dark modes, inline PDF/text viewer, side-by-side summary comparison, and experiment charts.

---

## 3. Summary of Experimental Findings

On `ResearchLens Academic Summarization Benchmark v1` (`6` papers, `standard` detail level):
- **TF-IDF** led extractive baselines on ROUGE-1 (`0.3260`), ROUGE-2 (`0.1248`), ROUGE-L (`0.2203`), semantic similarity proxy (`0.2105`), and structured information coverage (`0.6482`).
- **All extractive methods** achieved `1.0000` factual consistency (`0` unsupported claims) in `~33 ms` per paper on CPU.
- **Document length** reduced ROUGE-1 for TF-IDF (`0.3463` short/medium → `0.3057` long) and TextRank (`0.3286` → `0.2708`), showing that fixed-sentence-cap extractive summaries benefit from section-aware budgeting on longer papers.

---

## 4. Limitations & Future Work

- **Live Abstractive & BERTScore Execution**: `transformers` (`5.17.0`) is integrated and unit-tested with a deterministic Seq2Seq stub, while downloading `torch` (`134 MB`) and `bert_score` weights was deferred due to slow local network bandwidth. Running live abstractive benchmarks on a standard connection is immediately supported via `run_summarization_experiment(include_abstractive=True, use_bertscore=True)`.
- **Lexical Evidence Matching**: Current claim verification relies on TF-IDF cosine similarity and token containment, which can miss subtle numeric inversions; adding a lightweight NLI verifier is a natural next step.
- **Academic URL / arXiv Retrieval & OCR**: Plugging an arXiv fetcher into the existing `extract_document()` pipeline and wiring a Tesseract/PaddleOCR implementation of `OCRProvider` into `pdf_processor.py` are cleanly supported by existing hooks.
