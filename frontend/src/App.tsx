import { useEffect, useState } from "react";
import {
  BookOpen,
  FileSearch,
  FlaskConical,
  GitCompare,
  LayoutDashboard,
  Moon,
  Sun,
  Upload,
} from "lucide-react";
import { DashboardPage } from "./pages/DashboardPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { PaperAnalysisPage } from "./pages/PaperAnalysisPage";
import { SummarizationComparisonPage } from "./pages/SummarizationComparisonPage";
import { UploadPage } from "./pages/UploadPage";
import { api } from "./services/api";
import type {
  DetailLevel,
  ExperimentRunResult,
  PaperDetail,
  PaperEvidenceResponse,
  PaperListItem,
  PaperSummaryResponse,
  StructuredPaperExtraction,
} from "./types/researchlens";

type TabId = "dashboard" | "upload" | "analysis" | "comparison" | "experiments";

const NAV_ITEMS: Array<{ id: TabId; label: string; icon: React.ReactNode }> = [
  { id: "dashboard", label: "Dashboard", icon: <LayoutDashboard className="h-4 w-4" /> },
  { id: "upload", label: "Upload Paper", icon: <Upload className="h-4 w-4" /> },
  { id: "analysis", label: "Paper Analysis", icon: <FileSearch className="h-4 w-4" /> },
  { id: "comparison", label: "Summarization Comparison", icon: <GitCompare className="h-4 w-4" /> },
  { id: "experiments", label: "Research Experiments", icon: <FlaskConical className="h-4 w-4" /> },
];

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>("dashboard");
  const [darkMode, setDarkMode] = useState(false);

  const [papers, setPapers] = useState<PaperListItem[]>([]);
  const [papersLoading, setPapersLoading] = useState(true);
  const [globalError, setGlobalError] = useState<string | null>(null);

  const [selectedPaper, setSelectedPaper] = useState<PaperDetail | null>(null);
  const [selectedSummary, setSelectedSummary] = useState<PaperSummaryResponse | null>(null);
  const [selectedExtraction, setSelectedExtraction] = useState<StructuredPaperExtraction | null>(null);
  const [selectedEvidence, setSelectedEvidence] = useState<PaperEvidenceResponse | null>(null);
  const [analysisLoading, setAnalysisLoading] = useState(false);

  const [experiments, setExperiments] = useState<ExperimentRunResult[]>([]);
  const [experimentsLoading, setExperimentsLoading] = useState(false);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
  }, [darkMode]);

  async function refreshPapers() {
    setPapersLoading(true);
    try {
      const data = await api.listPapers();
      setPapers(data);
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : "Failed to load papers.");
    } finally {
      setPapersLoading(false);
    }
  }

  async function loadExperiments() {
    setExperimentsLoading(true);
    try {
      const data = await api.getExperimentResults();
      setExperiments(data);
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : "Failed to load experiments.");
    } finally {
      setExperimentsLoading(false);
    }
  }

  useEffect(() => {
    void refreshPapers();
    void loadExperiments();
  }, []);

  async function openPaper(paperId: string) {
    setActiveTab("analysis");
    setAnalysisLoading(true);
    setGlobalError(null);
    setSelectedSummary(null);
    setSelectedExtraction(null);
    setSelectedEvidence(null);

    try {
      const detail = await api.getPaper(paperId);
      setSelectedPaper(detail);
      if (detail.status === "completed") {
        const [sum, ext, ev] = await Promise.all([
          api.getSummary(paperId),
          api.getExtraction(paperId),
          api.getEvidence(paperId),
        ]);
        setSelectedSummary(sum);
        setSelectedExtraction(ext);
        setSelectedEvidence(ev);
      }
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : "Failed to load paper details.");
    } finally {
      setAnalysisLoading(false);
    }
  }

  async function handleProcessPaper(
    paperId: string,
    detailLevel: DetailLevel,
    includeAbstractive: boolean
  ) {
    setGlobalError(null);
    try {
      await api.processPaper(paperId, {
        detail_level: detailLevel,
        include_abstractive: includeAbstractive,
      });
      await refreshPapers();
      await openPaper(paperId);
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : "Processing failed.");
    }
  }

  async function handleDeletePaper(paperId: string) {
    setGlobalError(null);
    try {
      await api.deletePaper(paperId);
      if (selectedPaper?.paper_id === paperId) {
        setSelectedPaper(null);
        setSelectedSummary(null);
        setSelectedExtraction(null);
        setSelectedEvidence(null);
      }
      await refreshPapers();
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : "Delete failed.");
    }
  }

  async function handleUploadedAndProcessed(paperId: string) {
    await refreshPapers();
    await openPaper(paperId);
  }

  async function handleRunExperiment(detailLevel: DetailLevel) {
    setGlobalError(null);
    try {
      await api.runExperiment(detailLevel);
      await loadExperiments();
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : "Failed to run experiment.");
    }
  }

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 transition-colors dark:bg-slate-950 dark:text-slate-100">
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur dark:border-slate-800 dark:bg-slate-900/95">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-white">
              <BookOpen className="h-4 w-4" />
            </div>
            <div>
              <span className="text-base font-bold tracking-tight">ResearchLens</span>
              <span className="ml-2 hidden text-xs text-slate-500 sm:inline dark:text-slate-400">
                Evidence-Backed Paper Analysis
              </span>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1" aria-label="Main navigation">
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    active
                      ? "bg-indigo-600 text-white"
                      : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
                  }`}
                >
                  {item.icon}
                  {item.label}
                </button>
              );
            })}
          </nav>

          <button
            type="button"
            aria-label="Toggle dark mode"
            onClick={() => setDarkMode((prev) => !prev)}
            className="rounded-lg border border-slate-200 p-2 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {globalError && (
          <div className="mb-5 flex items-center justify-between rounded-lg border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-800 dark:border-rose-800 dark:bg-rose-950/50 dark:text-rose-200">
            <span>{globalError}</span>
            <button
              type="button"
              onClick={() => setGlobalError(null)}
              className="ml-4 font-semibold underline"
            >
              Dismiss
            </button>
          </div>
        )}

        {activeTab === "dashboard" && (
          <DashboardPage
            papers={papers}
            loading={papersLoading}
            onOpenPaper={(id) => void openPaper(id)}
            onDeletePaper={handleDeletePaper}
            onNavigateUpload={() => setActiveTab("upload")}
          />
        )}

        {activeTab === "upload" && (
          <UploadPage onUploadedAndProcessed={handleUploadedAndProcessed} />
        )}

        {activeTab === "analysis" && (
          <PaperAnalysisPage
            paper={selectedPaper}
            summary={selectedSummary}
            extraction={selectedExtraction}
            evidence={selectedEvidence}
            loading={analysisLoading}
            onProcessPaper={handleProcessPaper}
            onOpenComparison={() => setActiveTab("comparison")}
          />
        )}

        {activeTab === "comparison" && (
          <SummarizationComparisonPage paper={selectedPaper} summary={selectedSummary} />
        )}

        {activeTab === "experiments" && (
          <ExperimentsPage
            experiments={experiments}
            loading={experimentsLoading}
            onRunExperiment={handleRunExperiment}
          />
        )}
      </main>
    </div>
  );
}

export default App;
