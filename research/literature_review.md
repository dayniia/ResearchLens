# Literature Review: Academic Paper Summarization and Evidence Grounding

## 1. Background and Problem Motivation

Academic papers differ markedly from news articles in structure, length, and precision requirements. Whereas news summarization exhibits strong *lead bias* (most key facts appear in the opening sentences), scholarly manuscripts distribute research problems, methodology, datasets, empirical results, limitations, and future directions across dedicated sections spanning multiple pages.

A central risk in applying neural sequence-to-sequence models to scientific text is **factual inconsistency** (hallucination)—generating plausible prose that swaps model names, invents dataset sizes, or reverses experimental conclusions. ResearchLens addresses this gap by combining traditional extractive baselines, chunk-based abstractive pipelines, structured information extraction, and passage-level evidence verification.

---

## 2. Extractive Summarization Foundations

Extractive summarization selects verbatim sentences from the source document without synthesizing new wording:

- **Frequency-Based Scoring (Luhn, 1958)**: Measures sentence salience from normalized term frequencies after stopword filtering. Length normalization (such as square-root damping) prevents very long sentences from dominating purely by token count.
- **TF-IDF Weighting (Sparck Jones, 1972)**: Weights words by term frequency penalized by inverse document frequency across sentences, elevating sentences containing rare technical terms (e.g., dataset names, evaluation metrics, or model architectures) over generic academic boilerplate.
- **TextRank (Mihalcea & Tarau, 2004)**: Represents sentences as nodes in a similarity graph (weighted via TF-IDF cosine similarity) and computes centrality with PageRank power iteration ($d = 0.85$). Rather than relying on isolated keywords, TextRank favors sentences connected to many other sentences across the paper.

**Key Trade-Off**: Extractive methods guarantee high lexical faithfulness to source sentences, but cannot paraphrase across sections, resolve dangling anaphora, or compress repetitive phrasing smoothly.

---

## 3. Abstractive Summarization and Long-Document Constraints

Pretrained encoder-decoder transformers—such as **T5** (Raffel et al., 2020), **BART** (Lewis et al., 2020), and **PEGASUS** (Zhang et al., 2020)—generate fluent, paraphrased summaries. However, standard self-attention incurs quadratic memory growth and imposes fixed input token budgets (`512` tokens for T5-small/Flan-T5-small; `1024` tokens for DistilBART/PEGASUS).

To handle full academic papers on CPU hardware without truncating later sections (like Results and Limitations), ResearchLens adopts **section-aware overlapping chunking** paired with **hierarchical map-reduce condensation** when brief summaries are requested.

---

## 4. Evaluation Metrics and Factual Consistency

Evaluating academic summaries requires complementary perspectives:

1. **ROUGE (Lin, 2004)**: ROUGE-1, ROUGE-2, and ROUGE-L measure $n$-gram and Longest Common Subsequence overlap against human reference summaries. While standard and reproducible, ROUGE penalizes valid paraphrases.
2. **Semantic Similarity & BERTScore (Zhang et al., 2020)**: Embedding-based metrics capture paraphrase similarity better than exact $n$-gram overlap. In resource-constrained or offline environments, TF-IDF cosine + token Jaccard similarity provides a fast lexical-semantic proxy while keeping full BERTScore optional.
3. **Factual Consistency & Evidence Grounding**: Checking every generated summary sentence against indexed source passages distinguishes verbatim quotes from paraphrased interpretations and flags unsupported statements—directly addressing the central research question of ResearchLens.
