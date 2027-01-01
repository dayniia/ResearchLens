import type {
  DetailLevel,
  ExperimentRunResult,
  PaperDetail,
  PaperEvidenceResponse,
  PaperListItem,
  PaperSummaryResponse,
  PaperUploadResponse,
  ProcessPaperResponse,
  StructuredPaperExtraction,
} from "../types/researchlens";

const API_BASE = import.meta.env.VITE_API_BASE ?? "/api";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${url}`, init);
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const data = await response.json();
      if (data?.detail) {
        message = String(data.detail);
      }
    } catch {
      // Keep default status message when body is not JSON.
    }
    throw new Error(message);
  }
  if (response.status === 204) {
    return undefined as T;
  }
  return response.json() as Promise<T>;
}

export const api = {
  listPapers: () => requestJson<PaperListItem[]>("/papers"),

  getPaper: (paperId: string) => requestJson<PaperDetail>(`/papers/${paperId}`),

  getPaperFileUrl: (paperId: string) => `${API_BASE}/papers/${paperId}/file`,

  uploadPaper: (file: File) => {
    const formData = new FormData();
    formData.append("file", file);
    return requestJson<PaperUploadResponse>("/papers/upload", {
      method: "POST",
      body: formData,
    });
  },

  importPaperFromUrl: (url: string, preferSource: boolean = true) =>
    requestJson<PaperUploadResponse>("/papers/import-url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, prefer_source: preferSource }),
    }),

  processPaper: (
    paperId: string,
    options: {
      detail_level: DetailLevel;
      include_abstractive: boolean;
      abstractive_model?: string;
    }
  ) =>
    requestJson<ProcessPaperResponse>(`/papers/${paperId}/process`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(options),
    }),

  deletePaper: (paperId: string) =>
    requestJson<void>(`/papers/${paperId}`, { method: "DELETE" }),

  getSummary: (paperId: string) =>
    requestJson<PaperSummaryResponse>(`/papers/${paperId}/summary`),

  getExtraction: (paperId: string) =>
    requestJson<StructuredPaperExtraction>(`/papers/${paperId}/extraction`),

  getEvidence: (paperId: string) =>
    requestJson<PaperEvidenceResponse>(`/papers/${paperId}/evidence`),

  runExperiment: (detailLevel: DetailLevel = "standard") =>
    requestJson<ExperimentRunResult>("/evaluation/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ detail_level: detailLevel, include_abstractive: false }),
    }),

  getExperimentResults: () =>
    requestJson<ExperimentRunResult[]>("/evaluation/results"),
};
