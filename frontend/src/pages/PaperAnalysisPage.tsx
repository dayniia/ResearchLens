import { useState } from "react";
import { AlertTriangle, FileSearch, Play, ShieldCheck } from "lucide-react";
import { FormatBadge, PaperStatusBadge, VerificationBadge } from "../components/StatusBadge";
import { api } from "../services/api";
import type {
  DetailLevel,
  ExtractedField,
  PaperDetail,
  PaperEvidenceResponse,
  PaperSummaryResponse,
  StructuredPaperExtraction,
} from "../types/researchlens";

interface PaperAnalysisPageProps {
  paper: PaperDetail | null;
  summary: PaperSummaryResponse | null;
  extraction: StructuredPaperExtraction | null;
  evidence: PaperEvidenceResponse | null;
  loading: boolean;
  onProcessPaper: (paperId: string, detailLevel: DetailLevel, includeAbstractive: boolean) => Promise<void>;
  onOpenComparison: () => void;
}

const EXTRACTION_FIELDS: Array<{ key: keyof StructuredPaperExtraction; label: string }> = [
  { key: "title", label: "Research Title" },
  { key: "research_problem", label: "Research Problem" },
  { key: "objectives", label: "Research Objectives" },
  { key: "research_questions", label: "Research Questions" },
  { key: "methodology", label: "Methodology" },
  { key: "datasets", label: "Datasets Used" },
  { key: "models", label: "Models & Algorithms" },
  { key: "main_findings", label: "Main Findings" },
  { key: "contributions", label: "Contributions" },
  { key: "limitations", label: "Limitations" },
  { key: "future_work", label: "Future Work" },
  { key: "keywords", label: "Keywords" },
];

export function PaperAnalysisPage({
  paper,
  summary,
  extraction,
  evidence,
  loading,
  onProcessPaper,
  onOpenComparison,
}: PaperAnalysisPageProps) {
  const [activePage, setActivePage] = useState<number | null>(null);
  const [selectedFieldKey, setSelectedFieldKey] = useState<string>("research_problem");
  const [processing, setProcessing] = useState(false);

  if (loading) {
    return <div className="p-8 text-center text-sm text-slate-500">Loading paper analysis...</div>;
  }

  if (!paper) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-10 text-center dark:border-slate-800 dark:bg-slate-900">
        <FileSearch className="mx-auto h-8 w-8 text-slate-400" />
        <p className="mt-3 text-sm text-slate-600 dark:text-slate-400">
          Select a paper from the Dashboard or upload a new manuscript to inspect its analysis.
        </p>
      </div>
    );
  }

  const displayedPage = activePage ?? (paper.pages[0]?.page ?? 1);
  const selectedField = extraction
    ? (extraction[selectedFieldKey as keyof StructuredPaperExtraction] as ExtractedField | undefined)
    : undefined;

  async function triggerProcess() {
    if (!paper) return;
    setProcessing(true);
    try {
      await onProcessPaper(paper.paper_id, "standard", false);
    } finally {
      setProcessing(false);
    }
  }

  return (
    <div className="space-y-6">
      {/* Header & Metadata */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <FormatBadge format={paper.file_format} />
              <PaperStatusBadge status={paper.status} />
              <span className="text-xs text-slate-500 dark:text-slate-400">
                {paper.total_pages} {paper.location_type === "page" ? "pages" : "segments"} ·{" "}
                {paper.total_characters.toLocaleString()} chars
              </span>
            </div>
            <h1 className="text-xl font-semibold text-slate-900 dark:text-slate-100">
              {paper.title || paper.filename}
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              File: {paper.filename}
              {paper.source_url ? (
                <>
                  {" "}
                  · Source:{" "}
                  <a
                    href={paper.source_url}
                    target="_blank"
                    rel="noreferrer"
                    className="text-indigo-600 underline dark:text-indigo-400"
                  >
                    {paper.source_url}
                  </a>
                </>
              ) : null}
            </p>
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={processing}
              onClick={() => void triggerProcess()}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {processing ? "Processing..." : paper.status === "completed" ? "Re-run Analysis" : "Analyze Paper"}
            </button>
            {summary && (
              <button
                type="button"
                onClick={onOpenComparison}
                className="rounded-lg border border-slate-300 px-3.5 py-2 text-xs font-medium hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
              >
                Compare Summaries
              </button>
            )}
          </div>
        </div>

        {paper.warning && (
          <div className="mt-4 flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{paper.warning}</span>
          </div>
        )}
      </div>

      {/* Main Split: Structured Extraction + Document Viewer */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="space-y-6 lg:col-span-7">
          {summary && (
            <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="flex items-center justify-between">
                <h2 className="text-base font-semibold">TextRank Overview Summary</h2>
                <span className="text-xs text-slate-500">
                  {summary.extractive.results.textrank.selected_count} sentences
                </span>
              </div>
              <p className="mt-2 font-serif text-sm leading-relaxed text-slate-700 dark:text-slate-300">
                {summary.extractive.results.textrank.summary_text || "No summary sentences extracted."}
              </p>
            </section>
          )}

          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between">
              <h2 className="text-base font-semibold">Structured Research Extraction</h2>
              <span className="inline-flex items-center gap-1 text-xs text-slate-500">
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" />
                Click any item to inspect evidence
              </span>
            </div>

            {!extraction ? (
              <p className="mt-3 text-sm text-slate-500">
                Click <strong>Analyze Paper</strong> above to extract research questions, methodology, datasets, models, findings, and evidence references.
              </p>
            ) : (
              <div className="mt-4 grid gap-3 sm:grid-cols-2">
                {EXTRACTION_FIELDS.map(({ key, label }) => {
                  const field = extraction[key] as ExtractedField;
                  const isSelected = selectedFieldKey === key;
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => {
                        setSelectedFieldKey(key);
                        if (field.page) setActivePage(field.page);
                      }}
                      className={`rounded-lg border p-3 text-left transition ${
                        isSelected
                          ? "border-indigo-500 bg-indigo-50/50 dark:bg-indigo-950/30"
                          : "border-slate-200 hover:border-slate-300 dark:border-slate-800 dark:hover:border-slate-700"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-slate-700 dark:text-slate-300">
                          {label}
                        </span>
                        <VerificationBadge status={field.verification_status} />
                      </div>
                      <p className="mt-1.5 line-clamp-3 text-xs text-slate-600 dark:text-slate-400">
                        {field.value}
                      </p>
                      {field.page && (
                        <p className="mt-1.5 text-[11px] font-medium text-indigo-600 dark:text-indigo-400">
                          {paper.location_type === "page" ? "Page" : "Segment"} {field.page}
                          {field.section_name ? ` · ${field.section_name}` : ""}
                        </p>
                      )}
                    </button>
                  );
                })}
              </div>
            )}

            {selectedField && (
              <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-950/60">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Supporting Evidence Passage
                  </span>
                  {selectedField.page && (
                    <span className="text-xs font-medium text-indigo-600 dark:text-indigo-400">
                      Source {paper.location_type === "page" ? "Page" : "Segment"} {selectedField.page} · Confidence{" "}
                      {(selectedField.confidence * 100).toFixed(0)}%
                    </span>
                  )}
                </div>
                <p className="mt-2 font-serif text-sm italic text-slate-700 dark:text-slate-300">
                  {selectedField.supporting_passage
                    ? `"${selectedField.supporting_passage}"`
                    : "No supporting source passage was identified for this field."}
                </p>
              </div>
            )}
          </section>

          {paper.sections.length > 0 && (
            <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <h2 className="text-base font-semibold">Detected Sections</h2>
              <div className="mt-3 flex flex-wrap gap-2">
                {paper.sections.map((sec) => (
                  <button
                    key={sec.section_id}
                    type="button"
                    onClick={() => setActivePage(sec.start_page)}
                    className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium hover:border-indigo-400 dark:border-slate-700 dark:bg-slate-800"
                  >
                    {sec.heading} (p.{sec.start_page})
                  </button>
                ))}
              </div>
            </section>
          )}
        </div>

        {/* Right Column: PDF / Document Viewer + Evidence Index */}
        <div className="space-y-6 lg:col-span-5">
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-base font-semibold">
                {paper.file_format === "pdf" ? "PDF & Text Viewer" : "Document Viewer"}
              </h2>
              {paper.pages.length > 0 && (
                <div className="flex items-center gap-1">
                  {paper.pages.map((p) => (
                    <button
                      key={p.page}
                      type="button"
                      onClick={() => setActivePage(p.page)}
                      className={`rounded px-2 py-0.5 text-xs font-medium ${
                        displayedPage === p.page
                          ? "bg-indigo-600 text-white"
                          : "bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300"
                      }`}
                    >
                      {paper.location_type === "page" ? `p.${p.page}` : `#${p.page}`}
                    </button>
                  ))}
                </div>
              )}
            </div>

            {paper.file_format === "pdf" && (
              <iframe
                title={`PDF preview for ${paper.filename}`}
                src={`${api.getPaperFileUrl(paper.paper_id)}#page=${displayedPage}`}
                className="mt-3 h-72 w-full rounded-lg border border-slate-200 dark:border-slate-700"
              />
            )}

            <div className="mt-3 max-h-80 overflow-y-auto rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs leading-relaxed text-slate-700 dark:border-slate-800 dark:bg-slate-950/60 dark:text-slate-300">
              <pre className="whitespace-pre-wrap font-sans">
                {paper.pages.find((p) => p.page === displayedPage)?.text ||
                  "No extractable text on this page."}
              </pre>
            </div>
          </section>

          {evidence && (
            <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <h2 className="text-base font-semibold">Evidence Verification Summary</h2>
              <div className="mt-3 space-y-2">
                {Object.entries(evidence.summary_verification).map(([modelName, report]) => (
                  <div
                    key={modelName}
                    className="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2 text-xs dark:border-slate-800"
                  >
                    <span className="font-semibold uppercase">{modelName}</span>
                    <span className="text-slate-600 dark:text-slate-300">
                      Support: {(report.support_ratio * 100).toFixed(0)}% ({report.verified_count}/
                      {report.total_claims} direct)
                    </span>
                  </div>
                ))}
              </div>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
