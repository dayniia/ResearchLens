import { Clock, GitCompare } from "lucide-react";
import type { ExtractiveMethod, PaperDetail, PaperSummaryResponse } from "../types/researchlens";

interface SummarizationComparisonPageProps {
  paper: PaperDetail | null;
  summary: PaperSummaryResponse | null;
}

const EXTRACTIVE_ORDER: Array<{ key: ExtractiveMethod; title: string; subtitle: string }> = [
  { key: "frequency", title: "Frequency Baseline", subtitle: "Length-damped normalized word frequency" },
  { key: "tfidf", title: "TF-IDF Weighting", subtitle: "Sublinear term-frequency inverse document frequency" },
  { key: "textrank", title: "TextRank Graph", subtitle: "PageRank centrality over sentence cosine similarity" },
];

export function SummarizationComparisonPage({
  paper,
  summary,
}: SummarizationComparisonPageProps) {
  if (!paper || !summary) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-10 text-center dark:border-slate-800 dark:bg-slate-900">
        <GitCompare className="mx-auto h-8 w-8 text-slate-400" />
        <p className="mt-3 text-sm text-slate-600 dark:text-slate-400">
          Select and process a paper first to compare Frequency, TF-IDF, TextRank, and Abstractive summaries side by side.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Summarization Comparison</h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Paper: <strong>{paper.title || paper.filename}</strong> · Detail level:{" "}
          <span className="capitalize">{summary.detail_level}</span> · Candidate sentences:{" "}
          {summary.extractive.total_candidate_sentences}
        </p>
      </div>

      {summary.warnings.length > 0 && (
        <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200">
          {summary.warnings.map((w, idx) => (
            <p key={idx}>{w}</p>
          ))}
        </div>
      )}

      <div className="grid gap-5 lg:grid-cols-3">
        {EXTRACTIVE_ORDER.map(({ key, title, subtitle }) => {
          const item = summary.extractive.results[key];
          return (
            <section
              key={key}
              className="flex flex-col rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900"
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <h2 className="text-base font-semibold">{title}</h2>
                  <p className="text-xs text-slate-500 dark:text-slate-400">{subtitle}</p>
                </div>
                <span className="inline-flex items-center gap-1 rounded bg-slate-100 px-2 py-0.5 text-xs text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                  <Clock className="h-3 w-3" />
                  {item.processing_time_ms.toFixed(1)} ms
                </span>
              </div>

              <div className="mt-4 flex-1 space-y-2.5">
                {item.sentences.map((sent) => (
                  <div
                    key={sent.sentence_index}
                    className="rounded-lg border border-slate-100 bg-slate-50 p-2.5 text-xs leading-relaxed dark:border-slate-800 dark:bg-slate-950/50"
                  >
                    <div className="mb-1 flex items-center justify-between text-[11px] font-medium text-indigo-600 dark:text-indigo-400">
                      <span>{sent.section_heading}</span>
                      <span>
                        {paper.location_type === "page" ? "p." : "#"}
                        {sent.page}
                      </span>
                    </div>
                    <p className="font-serif text-slate-700 dark:text-slate-300">{sent.text}</p>
                  </div>
                ))}
              </div>
            </section>
          );
        })}
      </div>

      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold">Abstractive Summarization (Pretrained Seq2Seq)</h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Paraphrased summary generated across section-aware chunks.
            </p>
          </div>
          {summary.abstractive && (
            <span className="text-xs font-medium text-slate-600 dark:text-slate-300">
              Model: {summary.abstractive.model_name} · {summary.abstractive.processing_time_ms.toFixed(1)} ms
            </span>
          )}
        </div>

        {summary.abstractive ? (
          <div className="mt-3 space-y-3">
            <p className="font-serif text-sm leading-relaxed text-slate-700 dark:text-slate-300">
              {summary.abstractive.summary_text}
            </p>
            <div className="grid gap-2 sm:grid-cols-2">
              {summary.abstractive.chunk_summaries.map((chunk) => (
                <div
                  key={chunk.chunk_id}
                  className="rounded-lg border border-slate-100 bg-slate-50 p-2.5 text-xs dark:border-slate-800 dark:bg-slate-950/50"
                >
                  <div className="font-medium text-indigo-600 dark:text-indigo-400">
                    {chunk.section_heading} (p.{chunk.page_numbers.join(", ")})
                  </div>
                  <p className="mt-1 text-slate-600 dark:text-slate-400">{chunk.summary_text}</p>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <p className="mt-3 text-sm text-slate-500">
            Abstractive summarization was not enabled for this run. Enable it on the Upload page (with CPU PyTorch installed) to compare abstractive output alongside the extractive baselines.
          </p>
        )}
      </section>
    </div>
  );
}
