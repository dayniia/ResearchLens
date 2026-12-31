import { BookOpen, CheckCircle2, FileText, Layers, Trash2, Upload } from "lucide-react";
import { FormatBadge, PaperStatusBadge } from "../components/StatusBadge";
import type { PaperListItem } from "../types/researchlens";

interface DashboardPageProps {
  papers: PaperListItem[];
  loading: boolean;
  onOpenPaper: (paperId: string) => void;
  onDeletePaper: (paperId: string) => Promise<void>;
  onNavigateUpload: () => void;
}

export function DashboardPage({
  papers,
  loading,
  onOpenPaper,
  onDeletePaper,
  onNavigateUpload,
}: DashboardPageProps) {
  const completedCount = papers.filter((p) => p.status === "completed").length;
  const totalPages = papers.reduce((sum, p) => sum + p.total_pages, 0);
  const totalChars = papers.reduce((sum, p) => sum + p.total_characters, 0);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Research Dashboard</h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Overview of uploaded academic papers, extracted evidence, and recent processing activity.
          </p>
        </div>
        <button
          type="button"
          onClick={onNavigateUpload}
          className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-indigo-700"
        >
          <Upload className="h-4 w-4" />
          Upload Paper
        </button>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          icon={<FileText className="h-5 w-5 text-indigo-600 dark:text-indigo-400" />}
          label="Uploaded Papers"
          value={String(papers.length)}
        />
        <StatCard
          icon={<CheckCircle2 className="h-5 w-5 text-emerald-600 dark:text-emerald-400" />}
          label="Analyzed Papers"
          value={String(completedCount)}
        />
        <StatCard
          icon={<Layers className="h-5 w-5 text-amber-600 dark:text-amber-400" />}
          label="Total Pages / Segments"
          value={String(totalPages)}
        />
        <StatCard
          icon={<BookOpen className="h-5 w-5 text-sky-600 dark:text-sky-400" />}
          label="Extracted Characters"
          value={totalChars.toLocaleString()}
        />
      </div>

      <section className="rounded-xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="border-b border-slate-200 px-5 py-4 dark:border-slate-800">
          <h2 className="text-base font-semibold">Paper History</h2>
        </div>

        {loading ? (
          <div className="p-8 text-center text-sm text-slate-500">Loading papers...</div>
        ) : papers.length === 0 ? (
          <div className="p-10 text-center">
            <p className="text-sm text-slate-600 dark:text-slate-400">
              No papers uploaded yet. Upload a PDF, DOCX, TXT, MD, or TEX manuscript to begin.
            </p>
            <button
              type="button"
              onClick={onNavigateUpload}
              className="mt-4 inline-flex items-center gap-2 rounded-lg border border-indigo-300 bg-indigo-50 px-4 py-2 text-sm font-medium text-indigo-700 hover:bg-indigo-100 dark:border-indigo-800 dark:bg-indigo-950/50 dark:text-indigo-300"
            >
              <Upload className="h-4 w-4" />
              Upload First Paper
            </button>
          </div>
        ) : (
          <div className="divide-y divide-slate-200 dark:divide-slate-800">
            {papers.map((paper) => (
              <div
                key={paper.paper_id}
                className="flex flex-wrap items-center justify-between gap-4 px-5 py-4 transition hover:bg-slate-50/70 dark:hover:bg-slate-800/40"
              >
                <div className="min-w-0 flex-1 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <FormatBadge format={paper.file_format} />
                    <PaperStatusBadge status={paper.status} />
                    <button
                      type="button"
                      onClick={() => onOpenPaper(paper.paper_id)}
                      className="truncate text-left text-sm font-semibold text-slate-900 hover:text-indigo-600 dark:text-slate-100 dark:hover:text-indigo-400"
                    >
                      {paper.title || paper.filename}
                    </button>
                  </div>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    {paper.filename} · {paper.total_pages} pages/segments ·{" "}
                    {(paper.file_size_bytes / 1024).toFixed(1)} KB ·{" "}
                    {new Date(paper.updated_at).toLocaleString()}
                  </p>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => onOpenPaper(paper.paper_id)}
                    className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
                  >
                    Open Analysis
                  </button>
                  <button
                    type="button"
                    aria-label={`Delete ${paper.filename}`}
                    onClick={() => void onDeletePaper(paper.paper_id)}
                    className="rounded-lg border border-rose-200 p-1.5 text-rose-600 hover:bg-rose-50 dark:border-rose-900 dark:text-rose-400 dark:hover:bg-rose-950/50"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}

function StatCard({
  icon,
  label,
  value,
}: {
  icon: React.ReactNode;
  label: string;
  value: string;
}) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">
          {label}
        </span>
        {icon}
      </div>
      <p className="mt-2 text-2xl font-semibold text-slate-900 dark:text-slate-100">{value}</p>
    </div>
  );
}
