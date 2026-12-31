import { useState } from "react";
import { FlaskConical, Play } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { DetailLevel, ExperimentRunResult } from "../types/researchlens";

interface ExperimentsPageProps {
  experiments: ExperimentRunResult[];
  loading: boolean;
  onRunExperiment: (detailLevel: DetailLevel) => Promise<void>;
}

export function ExperimentsPage({
  experiments,
  loading,
  onRunExperiment,
}: ExperimentsPageProps) {
  const [detailLevel, setDetailLevel] = useState<DetailLevel>("standard");
  const [running, setRunning] = useState(false);

  const latest = experiments[0] ?? null;

  async function handleRun() {
    setRunning(true);
    try {
      await onRunExperiment(detailLevel);
    } finally {
      setRunning(false);
    }
  }

  const chartData = latest
    ? latest.model_aggregates.map((m) => ({
        model: m.model_name.toUpperCase(),
        "ROUGE-1": Number((m.avg_rouge_1 * 100).toFixed(1)),
        "ROUGE-2": Number((m.avg_rouge_2 * 100).toFixed(1)),
        "ROUGE-L": Number((m.avg_rouge_l * 100).toFixed(1)),
        "Info Coverage": Number((m.avg_information_coverage * 100).toFixed(1)),
        "Factual Support": Number((m.avg_factual_consistency * 100).toFixed(1)),
      }))
    : [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Research Experiments</h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Reproducible evaluation across the benchmark dataset using ROUGE, semantic similarity, factual consistency, and information coverage.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <select
            aria-label="Experiment detail level"
            value={detailLevel}
            onChange={(e) => setDetailLevel(e.target.value as DetailLevel)}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium dark:border-slate-700 dark:bg-slate-800"
          >
            <option value="brief">Brief</option>
            <option value="standard">Standard</option>
            <option value="detailed">Detailed</option>
          </select>
          <button
            type="button"
            disabled={running}
            onClick={() => void handleRun()}
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            {running ? "Running Benchmark..." : "Run Benchmark Experiment"}
          </button>
        </div>
      </div>

      {loading ? (
        <div className="p-8 text-center text-sm text-slate-500">Loading experiment history...</div>
      ) : !latest ? (
        <div className="rounded-xl border border-slate-200 bg-white p-10 text-center dark:border-slate-800 dark:bg-slate-900">
          <FlaskConical className="mx-auto h-8 w-8 text-slate-400" />
          <p className="mt-3 text-sm text-slate-600 dark:text-slate-400">
            No experiments recorded yet. Click <strong>Run Benchmark Experiment</strong> to evaluate all models on the 6-paper benchmark dataset.
          </p>
        </div>
      ) : (
        <>
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-base font-semibold">{latest.dataset_name}</h2>
              <span className="text-xs text-slate-500">
                {latest.papers_count} papers · Detail: {latest.detail_level}
              </span>
            </div>

            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                  <tr>
                    <th className="py-2 pr-4">Model</th>
                    <th className="py-2 pr-4">ROUGE-1</th>
                    <th className="py-2 pr-4">ROUGE-2</th>
                    <th className="py-2 pr-4">ROUGE-L</th>
                    <th className="py-2 pr-4">Semantic Proxy</th>
                    <th className="py-2 pr-4">Factual Consistency</th>
                    <th className="py-2 pr-4">Info Coverage</th>
                    <th className="py-2">Avg Time (ms)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {latest.model_aggregates.map((row) => (
                    <tr key={row.model_name}>
                      <td className="py-2.5 pr-4 font-semibold uppercase">{row.model_name}</td>
                      <td className="py-2.5 pr-4">{row.avg_rouge_1.toFixed(4)}</td>
                      <td className="py-2.5 pr-4">{row.avg_rouge_2.toFixed(4)}</td>
                      <td className="py-2.5 pr-4">{row.avg_rouge_l.toFixed(4)}</td>
                      <td className="py-2.5 pr-4">{row.avg_semantic_similarity.toFixed(4)}</td>
                      <td className="py-2.5 pr-4">{(row.avg_factual_consistency * 100).toFixed(1)}%</td>
                      <td className="py-2.5 pr-4">{(row.avg_information_coverage * 100).toFixed(1)}%</td>
                      <td className="py-2.5">{row.avg_processing_time_ms.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <h2 className="text-base font-semibold">Metric Comparison (%)</h2>
            <div className="mt-4 h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                  <XAxis dataKey="model" />
                  <YAxis domain={[0, 100]} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="ROUGE-1" fill="#4f46e5" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="ROUGE-L" fill="#0ea5e9" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Info Coverage" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Factual Support" fill="#10b981" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>

          <section className="grid gap-4 md:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <h2 className="text-base font-semibold">Error Analysis Summary</h2>
              <p className="mt-1 text-xs text-slate-500">
                Total diagnostic findings flagged: {latest.error_analysis.total_cases_flagged}
              </p>
              <div className="mt-3 space-y-2">
                {Object.entries(latest.error_analysis.category_counts).map(([cat, count]) => (
                  <div
                    key={cat}
                    className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-2 text-xs dark:bg-slate-800/60"
                  >
                    <span className="font-medium">{cat.replace(/_/g, " ")}</span>
                    <span className="font-semibold">{count}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <h2 className="text-base font-semibold">ROUGE-1 by Document Length</h2>
              <div className="mt-3 space-y-2">
                {Object.entries(latest.error_analysis.length_bucket_rouge1).map(([bucket, scores]) => (
                  <div
                    key={bucket}
                    className="rounded-lg bg-slate-50 px-3 py-2 text-xs dark:bg-slate-800/60"
                  >
                    <div className="font-semibold capitalize">{bucket.replace(/_/g, " ")}</div>
                    <div className="mt-1 flex flex-wrap gap-3 text-slate-600 dark:text-slate-300">
                      {Object.entries(scores).map(([model, val]) => (
                        <span key={model}>
                          {model.toUpperCase()}: {val.toFixed(4)}
                        </span>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
