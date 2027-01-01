# ResearchLens

**ResearchLens** is an AI-powered academic research paper analysis, summarization, evidence verification, and NLP evaluation platform. It ingests scholarly manuscripts in **PDF, DOCX, TXT, Markdown (`.md`), and LaTeX (`.tex`)** formats, extracts structured research insights linked back to their original source passages and page/segment numbers, and benchmarks extractive and abstractive summarization approaches.

---

## Core Capabilities

- **Multi-Format Document Ingestion (`PDF · DOCX · TXT · MD · TEX`)**:
  - **PDF**: Page-by-page extraction via PyMuPDF (`fitz`) preserving 1-based physical page numbers, blank-page tracking, encrypted/corrupt file checks, and low-text scanned PDF OCR recommendations (`OCRProvider` hook).
  - **DOCX**: Paragraph and table extraction in reading order with explicit Word page-break segmentation (`python-docx`).
  - **TXT / MD / TEX**: Encoding fallback (`utf-8-sig`, `utf-8`, `cp1252`, `latin-1`), binary rejection, and LaTeX `%` comment stripping while keeping `\section{...}` markers intact.
  - **URL & arXiv Retrieval (`POST /api/papers/import-url`)**: Paste an arXiv URL (`abs`, `pdf`, `e-print`, `arxiv:<id>`) or direct document URL to retrieve available LaTeX (`.tex` / `.tar.gz` with `\input` assembly) or PDF source documents safely.
- **Text Preprocessing & Section Detection**:
  - Unicode NFKC normalization, PDF hyphenation repair, soft line-wrap merging, canonical academic section identification (`abstract`, `introduction`, `related_work`, `methodology`, `results`, `discussion`, `conclusion`, `limitations`, `future_work`, `references`), and overlapping sentence-aware chunking.
- **Extractive & Abstractive Summarization**:
  - **Extractive**: Frequency scoring, TF-IDF weighting, and TextRank graph centrality (PageRank over TF-IDF cosine similarity), excluding bibliography noise and preserving reading order and page provenance.
  - **Abstractive**: CPU-compatible Hugging Face Seq2Seq pipeline (`Falconsai/text_summarization`, `t5-small`, `sshleifer/distilbart-cnn-12-6`, `google/pegasus-arxiv`) with token-window splitting and hierarchical condensation.
- **Evidence-Backed Structured Extraction**:
  - Extracts 12 research fields (title, problem, objectives, research questions, methodology, datasets, models, findings, contributions, limitations, future work, keywords) without fabricating missing fields (`not_identified`).
  - Links claims to source passages (`direct_quote`, `interpretation`, or `unverified` / flagged).
- **Reproducible Evaluation & Interactive Dashboard**:
  - Evaluates ROUGE-1/2/L, semantic similarity (+ optional BERTScore), factual consistency, information coverage, processing time, and document-length sensitivity.
  - React + TypeScript + Vite + Tailwind CSS + Recharts web dashboard with SQLite persistence.

---

## Project Structure

```text
researchlens/
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI routers (uploads, papers, summaries, evaluation)
│   │   ├── database/       # SQLAlchemy SQLite engine & session management
│   │   ├── evaluation/     # metrics.py, experiments.py, error_analysis.py
│   │   ├── models/         # SQLAlchemy ORM models
│   │   ├── schemas/        # Pydantic request/response & domain contracts
│   │   └── services/       # Multi-format extraction, preprocessing, summarizers, evidence
│   ├── tests/              # Pytest unit and API integration tests (65 tests)
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/     # Status & verification badges
│   │   ├── pages/          # Dashboard, Upload, Paper Analysis, Comparison, Experiments
│   │   ├── services/       # Typed Fetch API client
│   │   └── types/          # TypeScript domain interfaces
│   ├── Dockerfile
│   ├── nginx.conf
│   └── package.json
├── dataset/
│   ├── benchmark_papers.json
│   └── experiment_results.json
├── research/
│   ├── literature_review.md
│   ├── research_methodology.md
│   ├── experimental_results.md
│   └── final_report.md
└── docker-compose.yml
```

---

## Benchmark Results Summary

Evaluated on `ResearchLens Academic Summarization Benchmark v1` (`6` papers, `standard` detail level; see [experimental_results.md](research/experimental_results.md)):

| Model | Approach | ROUGE-1 | ROUGE-2 | ROUGE-L | Factual Consistency | Info Coverage | Avg Time (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `frequency` | Extractive | 0.3048 | 0.1034 | 0.2034 | 1.0000 | 0.5926 | 9.478 |
| `tfidf` | Extractive | 0.3260 | **0.1248** | **0.2203** | 1.0000 | 0.6482 | **8.155** |
| `textrank` | Extractive | 0.2997 | 0.1072 | 0.2169 | 1.0000 | 0.5741 | 10.385 |
| `Falconsai/text_summarization` | Abstractive | **0.3480** | 0.1103 | 0.2111 | 1.0000 | **1.0000** | 84,802.100 |

---

## Local Development Setup

### 1. Backend (Python 3.12+ Virtual Environment)

**Windows (PowerShell):**

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Optional: install CPU PyTorch to run Hugging Face abstractive models locally
pip install torch --index-url https://download.pytorch.org/whl/cpu

uvicorn app.main:app --reload --port 8000
```

**macOS / Linux:**

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
pip install torch --index-url https://download.pytorch.org/whl/cpu

uvicorn app.main:app --reload --port 8000
```

API documentation is served at `http://127.0.0.1:8000/docs`.

### 2. Frontend (Node.js 20+)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite automatically proxies `/api/*` requests to `http://127.0.0.1:8000`.

---

## Running Tests

```bash
# Backend unit & integration tests (65 tests)
cd backend
python -m pytest -v

# Frontend tests & production build check
cd ../frontend
npm test
npm run build
```

---

## Docker Deployment

Run both backend and frontend together using Docker Compose:

```bash
docker compose up --build
```

- Frontend dashboard: `http://localhost:5173`
- Backend API: `http://localhost:8000/docs`

Uploaded files and the SQLite database persist in named Docker volumes (`researchlens_uploads` and `researchlens_db`).
