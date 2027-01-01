import { useState, type DragEvent } from "react";
import { AlertCircle, CheckCircle2, FileUp, Globe, Loader2 } from "lucide-react";
import { api } from "../services/api";
import type { DetailLevel } from "../types/researchlens";

const ALLOWED_EXTENSIONS = [".pdf", ".docx", ".txt", ".md", ".tex"];
const MAX_FILE_BYTES = 25 * 1024 * 1024;

interface UploadPageProps {
  onUploadedAndProcessed: (paperId: string) => Promise<void>;
}

export function UploadPage({ onUploadedAndProcessed }: UploadPageProps) {
  const [inputMode, setInputMode] = useState<"file" | "url">("file");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [paperUrl, setPaperUrl] = useState("");
  const [preferSource, setPreferSource] = useState(true);
  const [detailLevel, setDetailLevel] = useState<DetailLevel>("standard");
  const [includeAbstractive, setIncludeAbstractive] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [stage, setStage] = useState<"idle" | "uploading" | "processing" | "done">("idle");
  const [error, setError] = useState<string | null>(null);
  const [uploadWarning, setUploadWarning] = useState<string | null>(null);

  function validateFile(file: File): string | null {
    const dotIndex = file.name.lastIndexOf(".");
    const ext = dotIndex >= 0 ? file.name.slice(dotIndex).toLowerCase() : "";
    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      return `Unsupported file type '${ext || "unknown"}'. Accepted formats: PDF, DOCX, TXT, MD, TEX.`;
    }
    if (file.size === 0) {
      return "Selected file is empty (0 bytes).";
    }
    if (file.size > MAX_FILE_BYTES) {
      return "Selected file exceeds the 25 MB limit.";
    }
    return null;
  }

  function handleSelectFile(file: File | null) {
    setError(null);
    setUploadWarning(null);
    if (!file) {
      setSelectedFile(null);
      return;
    }
    const validationError = validateFile(file);
    if (validationError) {
      setError(validationError);
      setSelectedFile(null);
      return;
    }
    setSelectedFile(file);
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0] ?? null;
    handleSelectFile(file);
  }

  async function handleSubmit() {
    setError(null);
    setUploadWarning(null);

    if (inputMode === "file" && !selectedFile) return;
    if (inputMode === "url" && !paperUrl.trim()) {
      setError("Please enter an arXiv URL (or arxiv:<id>) or direct document URL.");
      return;
    }

    try {
      setStage("uploading");
      const uploaded =
        inputMode === "file"
          ? await api.uploadPaper(selectedFile!)
          : await api.importPaperFromUrl(paperUrl.trim(), preferSource);

      if (uploaded.warning) {
        setUploadWarning(uploaded.warning);
      }

      setStage("processing");
      await api.processPaper(uploaded.paper_id, {
        detail_level: detailLevel,
        include_abstractive: includeAbstractive,
      });

      setStage("done");
      await onUploadedAndProcessed(uploaded.paper_id);
    } catch (err) {
      setStage("idle");
      setError(err instanceof Error ? err.message : "Upload failed.");
    }
  }

  const busy = stage === "uploading" || stage === "processing";
  const canSubmit =
    !busy && (inputMode === "file" ? selectedFile !== null : paperUrl.trim().length > 0);

  return (
    <div className="mx-auto max-w-2xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Upload or Import Paper</h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Supported formats: <strong>PDF · DOCX · TXT · MD · TEX</strong> (up to 25 MB), or retrieve papers directly from <strong>arXiv</strong> and academic URLs.
        </p>
      </div>

      <div className="inline-flex rounded-lg border border-slate-200 bg-white p-1 dark:border-slate-800 dark:bg-slate-900">
        <button
          type="button"
          onClick={() => {
            setInputMode("file");
            setError(null);
          }}
          className={`inline-flex items-center gap-1.5 rounded-md px-3.5 py-1.5 text-xs font-medium transition ${
            inputMode === "file"
              ? "bg-indigo-600 text-white"
              : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
          }`}
        >
          <FileUp className="h-3.5 w-3.5" />
          Upload Local File
        </button>
        <button
          type="button"
          onClick={() => {
            setInputMode("url");
            setError(null);
          }}
          className={`inline-flex items-center gap-1.5 rounded-md px-3.5 py-1.5 text-xs font-medium transition ${
            inputMode === "url"
              ? "bg-indigo-600 text-white"
              : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
          }`}
        >
          <Globe className="h-3.5 w-3.5" />
          Import URL / arXiv
        </button>
      </div>

      {inputMode === "file" ? (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-10 text-center transition ${
            isDragging
              ? "border-indigo-500 bg-indigo-50/70 dark:bg-indigo-950/30"
              : "border-slate-300 bg-white dark:border-slate-700 dark:bg-slate-900"
          }`}
        >
          <FileUp className="h-10 w-10 text-indigo-600 dark:text-indigo-400" />
          <p className="mt-3 text-sm font-medium">
            Drag and drop an academic paper here, or choose a file from disk
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            PDF, DOCX, TXT, Markdown (.md), or LaTeX (.tex)
          </p>
          <label className="mt-4 cursor-pointer rounded-lg border border-slate-300 bg-slate-50 px-4 py-2 text-xs font-medium hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:hover:bg-slate-700">
            Browse File
            <input
              type="file"
              accept=".pdf,.docx,.txt,.md,.tex"
              className="sr-only"
              onChange={(e) => handleSelectFile(e.target.files?.[0] ?? null)}
            />
          </label>

          {selectedFile && (
            <div className="mt-4 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-2 text-xs font-medium text-indigo-800 dark:border-indigo-800 dark:bg-indigo-950/50 dark:text-indigo-200">
              Selected: {selectedFile.name} ({(selectedFile.size / 1024).toFixed(1)} KB)
            </div>
          )}
        </div>
      ) : (
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <label htmlFor="paper-url" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
            arXiv URL, arXiv ID, or Direct Document URL
          </label>
          <input
            id="paper-url"
            type="text"
            placeholder="https://arxiv.org/abs/1706.03762 or arxiv:1706.03762"
            value={paperUrl}
            onChange={(e) => setPaperUrl(e.target.value)}
            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
          />
          <label className="mt-3 flex items-center gap-2 text-xs text-slate-600 dark:text-slate-400">
            <input
              type="checkbox"
              checked={preferSource}
              onChange={(e) => setPreferSource(e.target.checked)}
              className="h-4 w-4 rounded border-slate-300 text-indigo-600"
            />
            Prefer arXiv LaTeX (.tex) source archive when available (falls back automatically to PDF)
          </label>
        </div>
      )}

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h2 className="text-sm font-semibold">Processing Options</h2>
        <div className="mt-4 grid gap-4 sm:grid-cols-2">
          <div>
            <label htmlFor="detail-level" className="block text-xs font-medium text-slate-600 dark:text-slate-400">
              Summary Detail Level
            </label>
            <select
              id="detail-level"
              value={detailLevel}
              onChange={(e) => setDetailLevel(e.target.value as DetailLevel)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="brief">Brief (Concise overview)</option>
              <option value="standard">Standard (Balanced)</option>
              <option value="detailed">Detailed (In-depth)</option>
            </select>
          </div>

          <div className="flex items-end">
            <label className="flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300">
              <input
                type="checkbox"
                checked={includeAbstractive}
                onChange={(e) => setIncludeAbstractive(e.target.checked)}
                className="h-4 w-4 rounded border-slate-300 text-indigo-600"
              />
              Run pretrained abstractive model (Falconsai/text_summarization)
            </label>
          </div>
        </div>

        <button
          type="button"
          disabled={!canSubmit}
          onClick={() => void handleSubmit()}
          className="mt-5 inline-flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {busy ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              {stage === "uploading"
                ? inputMode === "file"
                  ? "Uploading and Extracting Text..."
                  : "Retrieving Source & Extracting Text..."
                : "Running NLP Analysis..."}
            </>
          ) : stage === "done" ? (
            <>
              <CheckCircle2 className="h-4 w-4" />
              Processed Successfully
            </>
          ) : inputMode === "file" ? (
            "Upload & Analyze Paper"
          ) : (
            "Import & Analyze Paper"
          )}
        </button>
      </div>

      {uploadWarning && (
        <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{uploadWarning}</span>
        </div>
      )}

      {error && (
        <div className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800 dark:border-rose-800 dark:bg-rose-950/50 dark:text-rose-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
}
