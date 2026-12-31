## 1. Project Overview

**Project Name:** ResearchLens

**Category:** Artificial Intelligence, Natural Language Processing, Machine Learning, Research Tools

**Project Description:**

ResearchLens is an AI-powered academic research paper analysis and evaluation platform. It allows users to upload academic papers in PDF format and automatically extracts, summarizes, and analyzes their contents.

The platform aims to help students, researchers, and academics understand research papers more efficiently by identifying important information, including research problems, objectives, methodologies, datasets, models, findings, contributions, limitations, and future research directions.

Unlike ordinary PDF summarization applications, ResearchLens will emphasize evidence-backed extraction and the experimental evaluation of different NLP summarization approaches.

Every extracted piece of information should, where possible, be traceable to its original source passage and PDF page number.

The project has two objectives:

1. Build a useful academic research assistant.
2. Conduct meaningful experiments comparing NLP approaches for academic paper summarization and information extraction.

---

## 2. Core Objectives

- Allow users to upload academic research papers in PDF format.
- Extract and preprocess text from uploaded documents.
- Identify important academic paper sections.
- Generate concise and structured paper summaries.
- Extract important research information.
- Provide evidence and page references for extracted claims.
- Compare extractive and abstractive summarization approaches.
- Evaluate summarization quality using established NLP metrics.
- Present results through an intuitive research dashboard.
- Document experimental findings, limitations, and methodology.

---

## 3. Technology Stack

### Frontend
- React
- TypeScript
- Vite
- Tailwind CSS
- Lucide React
- Recharts for data visualization

### Backend
- Python
- FastAPI
- Uvicorn

### NLP and Machine Learning
- NLTK for basic NLP preprocessing.
- spaCy for linguistic processing and entity extraction.
- Hugging Face Transformers for pretrained summarization models.
- Sentence Transformers for semantic similarity.
- Scikit-learn for traditional machine learning and evaluation experiments.

### PDF Processing
- PyMuPDF for PDF text extraction.
- OCR support can be introduced later for scanned documents.

### Database
- SQLite for the initial implementation.
- SQLAlchemy for database interaction.

### Testing
- Pytest for backend tests.
- Vitest for frontend tests.

### Deployment
- Docker for containerization.
- Hugging Face Spaces or another suitable hosting platform for deployment.

Do not introduce additional technologies unless there is a clear technical reason.

---

## 4. Main Features

### Feature 1: PDF Upload and Processing

Users should be able to upload academic research papers in PDF format.

Requirements:

- Accept PDF files only.
- Validate file type and size.
- Extract text from every page using PyMuPDF.
- Preserve page numbers.
- Handle empty pages and extraction errors.
- Detect documents that contain little or no extractable text.
- Prepare an architecture that can support OCR in a future version.

Extracted content should follow a structure similar to:

```python
[
    {
        "page": 1,
        "text": "Abstract: This research investigates..."
    },
    {
        "page": 2,
        "text": "1. Introduction..."
    }
]
```

### Feature 2: Text Preprocessing and Section Identification

Clean and organize extracted PDF text.

Implement:

- Removal of unnecessary whitespace.
- Handling of broken line endings.
- Identification of common academic sections.
- Section segmentation.
- Text normalization where appropriate.

Identify sections such as:

- Abstract
- Introduction
- Related Work
- Literature Review
- Methodology
- Results
- Discussion
- Conclusion
- Limitations
- Future Work
- References

Section identification should account for different academic paper formats. Do not assume every paper uses identical headings.

### Feature 3: Academic Paper Summarization

Implement two distinct summarization approaches.

**A. Extractive Summarization**

Select important sentences from the original paper without generating new sentences.

Experiment with approaches such as:

- Frequency-based sentence scoring.
- TF-IDF.
- TextRank.
- Other suitable traditional NLP approaches.

**B. Abstractive Summarization**

Generate new sentences that preserve the meaning of the original document.

Experiment with pretrained Hugging Face summarization models, such as suitable BART, T5, or PEGASUS variants.

Requirements:

- Support long documents through text chunking.
- Preserve section and page references.
- Handle model input-length limitations.
- Generate summaries at different levels of detail.
- Avoid silently inventing missing information.

Provide a comparison interface showing extractive and abstractive summaries side by side.

### Feature 4: Structured Research Information Extraction

Automatically identify and organize:

1. Research title.
2. Research problem.
3. Research objectives.
4. Research questions.
5. Methodology.
6. Dataset used.
7. Models or algorithms used.
8. Main findings.
9. Research contributions.
10. Limitations.
11. Future research directions.
12. Important keywords.

Each extracted item should include:

- Extracted information.
- Source page number.
- Supporting text passage.
- Confidence or verification status where meaningful.

If information is not explicitly available, indicate that it was not identified instead of fabricating an answer.

### Feature 5: Evidence-Backed Extraction

This is one of the most important features of ResearchLens.

Every extracted research claim should be linked to its supporting passage in the original document.

Requirements:

- Store the source text for each extracted claim.
- Preserve the original PDF page number.
- Allow users to inspect supporting passages.
- Clearly distinguish direct evidence from model-generated interpretations.
- Flag claims that cannot be traced to reliable source text.

The goal is to improve transparency and reduce hallucinations.

### Feature 6: Research Paper Dashboard

Create an organized dashboard displaying:

- Uploaded papers.
- Paper title and metadata.
- Abstract and summary.
- Research objectives.
- Methodology.
- Dataset and models.
- Main findings.
- Contributions.
- Limitations.
- Future research directions.
- Keywords.

Include a PDF preview or document viewer where practical.

Allow users to navigate between extracted sections and their supporting evidence.

### Feature 7: Research Paper History

Users should be able to:

- View previously uploaded papers.
- Reopen processed papers.
- View their summaries.
- Review extracted research information.
- Delete papers and associated data.

Use SQLite for initial persistence.

---

## 5. Research and Experimental Component

This project must include a genuine experimental component.

The central research question is:

**How do extractive and abstractive summarization approaches compare in preserving important information and factual consistency when summarizing academic research papers?**

### Research Subquestions

1. Which approach produces summaries with better semantic similarity to reference summaries?
2. Which approach preserves more important research information?
3. How frequently do abstractive models generate unsupported claims?
4. How does document length affect summarization quality?
5. How do different summarization models perform on academic documents?

### Experimental Methodology

Create a dataset of academic papers with suitable human-written reference summaries.

Use the same papers to evaluate the different approaches.

Compare:

- Frequency-based extractive summarization.
- TF-IDF-based summarization.
- TextRank.
- At least one pretrained abstractive summarization model.

### Evaluation Metrics

**ROUGE**

Measures lexical overlap between generated and reference summaries.

Include:
- ROUGE-1
- ROUGE-2
- ROUGE-L

**BERTScore**

Evaluates semantic similarity between generated summaries and reference summaries.

**Factual Consistency**

Investigate whether statements in generated summaries are supported by the original paper.

Use human verification or a carefully validated automated evaluation approach.

**Information Coverage**

Evaluate whether important research information is retained in the generated summary.

**Processing Time**

Measure the time required by each summarization approach.

### Experimental Results

Present results using:

- Comparison tables.
- Bar charts.
- Performance metrics.
- Example summaries.
- Error analysis.
- Discussion of strengths and weaknesses.

Do not fabricate experimental results.

Only display actual results obtained from implemented experiments.

---

## 6. Project Architecture

Use a modular architecture.

Suggested structure:

```text
researchlens/
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── api/
│   │   │   ├── uploads.py
│   │   │   ├── papers.py
│   │   │   ├── summaries.py
│   │   │   └── evaluation.py
│   │   │
│   │   ├── services/
│   │   │   ├── pdf_processor.py
│   │   │   ├── text_preprocessor.py
│   │   │   ├── section_detector.py
│   │   │   ├── text_chunker.py
│   │   │   ├── extractive_summarizer.py
│   │   │   ├── abstractive_summarizer.py
│   │   │   ├── information_extractor.py
│   │   │   └── evidence_tracker.py
│   │   │
│   │   ├── evaluation/
│   │   │   ├── metrics.py
│   │   │   ├── experiments.py
│   │   │   └── error_analysis.py
│   │   │
│   │   ├── database/
│   │   ├── models/
│   │   └── schemas/
│   │
│   ├── tests/
│   ├── uploads/
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/
│   │   ├── hooks/
│   │   ├── types/
│   │   └── App.tsx
│   │
│   └── package.json
│
├── research/
│   ├── literature_review.md
│   ├── research_methodology.md
│   ├── experimental_results.md
│   └── final_report.md
│
├── dataset/
├── README.md
├── .gitignore
└── docker-compose.yml
```

Adjust the structure when implementation requires it, but maintain clear separation of responsibilities.

---

## 7. API Design

Create RESTful FastAPI endpoints.

Suggested endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| POST | /api/papers/upload | Upload PDF |
| GET | /api/papers | List papers |
| GET | /api/papers/{id} | Get paper details |
| DELETE | /api/papers/{id} | Delete paper |
| POST | /api/papers/{id}/process | Process paper |
| GET | /api/papers/{id}/summary | Retrieve summaries |
| GET | /api/papers/{id}/extraction | Retrieve extracted information |
| GET | /api/papers/{id}/evidence | Retrieve evidence references |
| POST | /api/evaluation/run | Run summarization experiments |
| GET | /api/evaluation/results | Retrieve experiment results |

Use appropriate HTTP status codes and validation.

For long-running processing operations, design the API to support processing status rather than making the user wait indefinitely.

---

## 8. User Interface and Design

Build a clean, modern academic research interface.

Design direction:

- Minimal and professional.
- Academic/research-oriented.
- Easy navigation.
- Clear typography.
- Responsive layouts.
- Light and dark themes if practical.

Main pages:

**Dashboard**
- Overview of uploaded papers.
- Recent activity.
- Summary statistics.

**Upload Paper**
- Drag-and-drop PDF upload.
- File validation.
- Processing status.

**Paper Analysis**
- Paper metadata.
- Structured summary.
- Research information extraction.
- Evidence references.
- PDF preview.

**Summarization Comparison**
- Extractive versus abstractive results.
- Side-by-side summaries.
- Evaluation metrics.

**Research Experiments**
- Model comparisons.
- Performance charts.
- Experiment history.
- Results analysis.

Prioritize usability over unnecessary visual effects.

---

## 9. Development Instructions

Build this project incrementally.

Do not attempt to implement everything in one step.

Follow this development sequence:

**Phase 1: Project Setup and PDF Processing**
- Initialize backend.
- Set up FastAPI.
- Configure dependencies.
- Implement PDF upload.
- Extract text with PyMuPDF.
- Preserve page numbers.
- Test PDF extraction.

**Phase 2: Text Preprocessing**
- Clean extracted text.
- Identify academic sections.
- Implement text chunking.
- Preserve document references.

**Phase 3: Extractive Summarization**
- Implement frequency-based summarization.
- Implement TF-IDF summarization.
- Implement TextRank.
- Compare outputs.

**Phase 4: Abstractive Summarization**
- Integrate pretrained Hugging Face models.
- Implement chunk-based summarization.
- Handle long documents.
- Compare generated summaries.

**Phase 5: Information Extraction**
- Extract research questions.
- Identify methodology.
- Extract findings and limitations.
- Implement evidence tracking.

**Phase 6: Evaluation**
- Prepare a research dataset.
- Implement evaluation metrics.
- Run experiments.
- Store results.
- Analyze errors.

**Phase 7: Frontend Development**
- Build dashboard.
- Build upload interface.
- Build paper analysis page.
- Build model comparison interface.
- Connect frontend and backend.

**Phase 8: Testing and Deployment**
- Add automated tests.
- Handle errors and edge cases.
- Document setup.
- Dockerize the application.
- Deploy.

---

## 10. Important Development Rules

You are acting as a technical mentor and development assistant, not just a code generator.

I am a Computer Science student developing this project while learning NLP and ML concepts.

Follow these rules:

1. Explain the purpose of each major technology and library before using it.
2. Explain important functions, algorithms, and technical decisions.
3. Build one phase at a time.
4. Do not jump to the next phase until the current phase works and has been tested.
5. Write readable, maintainable, beginner-friendly code.
6. Avoid unnecessary abstractions and overengineering.
7. Do not implement everything using an external LLM API.
8. Prioritize understanding traditional NLP and ML techniques before relying on pretrained models.
9. Explain the difference between extractive and abstractive summarization in practical terms.
10. Include testing for each important feature.
11. Do not invent experimental findings or performance metrics.
12. Explain the limitations of the selected models and methods.
13. Keep the research component scientifically grounded.
14. Do not unnecessarily repeat explanations or ask for confirmation after every small implementation step.
15. When debugging, explain the root cause rather than merely providing replacement code.

### Hardware and Resource Constraints

Develop with reasonable computational requirements.

- Prefer smaller pretrained models initially.
- Avoid unnecessarily large downloads.
- Make CPU-compatible options available.
- Do not require expensive GPUs or paid APIs.
- Keep the architecture flexible enough to support better models later.

---

## 11. Expected Final Deliverables

At completion, the project should include:

1. A functional web application.
2. A modular Python backend.
3. PDF extraction and processing functionality.
4. Extractive and abstractive summarization.
5. Structured research information extraction.
6. Evidence-backed claims and page references.
7. A model comparison and evaluation dashboard.
8. A reproducible experimental setup.
9. A documented research methodology.
10. A research report discussing experimental results.
11. A comprehensive GitHub README.
12. Deployment instructions.

The final project should demonstrate practical software development skills alongside an understanding of NLP, machine learning, experimental design, and academic research.

---

## 12. Initial Instruction

Start with Phase 1 only.

First, inspect the existing project directory and identify what has already been implemented.

If the project is empty, initialize the backend structure and dependencies.

Then:

1. Explain the architecture of Phase 1.
2. Implement PDF text extraction using PyMuPDF.
3. Preserve page numbers.
4. Add basic PDF validation and error handling.
5. Write tests using sample PDF documents.
6. Run the tests and fix any errors.

Do not start building the frontend or implementing summarization yet.

At the end of Phase 1, explain what was implemented, what was learned, and what comes next.

**The ultimate goal is not just to build a working AI application. It is to produce a technically sound, research-oriented project that can be presented in a Computer Science portfolio and used as a foundation for future academic research.**
:::