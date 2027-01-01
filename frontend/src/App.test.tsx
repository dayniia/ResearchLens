import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { UploadPage } from "./pages/UploadPage";

describe("ResearchLens Frontend", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders dashboard with paper list and navigates across tabs", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/papers")) {
        return new Response(
          JSON.stringify([
            {
              paper_id: "p-1",
              filename: "sample.tex",
              title: "Grounded Summarization",
              file_format: "tex",
              file_size_bytes: 2048,
              source_type: "upload",
              source_url: null,
              total_pages: 1,
              total_characters: 500,
              ocr_status: "not_applicable",
              status: "completed",
              created_at: "2026-12-31T10:00:00Z",
              updated_at: "2026-12-31T10:00:00Z",
            },
          ]),
          { status: 200 }
        );
      }
      if (url.endsWith("/evaluation/results")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      return new Response("{}", { status: 404 });
    });

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText("Grounded Summarization")).toBeInTheDocument();
    });
    expect(fetchMock).toHaveBeenCalled();

    const user = userEvent.setup();
    const nav = screen.getByRole("navigation", { name: /main navigation/i });
    await user.click(within(nav).getByRole("button", { name: /upload paper/i }));
    expect(screen.getByText(/PDF · DOCX · TXT · MD · TEX/i)).toBeInTheDocument();

    await user.click(within(nav).getByRole("button", { name: /research experiments/i }));
    expect(screen.getByRole("button", { name: /run benchmark experiment/i })).toBeInTheDocument();
  });

  it("rejects unsupported file extensions on UploadPage", async () => {
    const onDone = vi.fn();
    render(<UploadPage onUploadedAndProcessed={onDone} />);

    const user = userEvent.setup({ applyAccept: false });
    const input = document.querySelector('input[type="file"]') as HTMLInputElement;
    const badFile = new File(["a,b\n1,2"], "data.csv", { type: "text/csv" });
    await user.upload(input, badFile);

    expect(screen.getByText(/Unsupported file type/i)).toBeInTheDocument();
    expect(onDone).not.toHaveBeenCalled();
  });

  it("supports importing an arXiv URL on UploadPage", async () => {
    const onDone = vi.fn(async () => {});
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/papers/import-url")) {
        return new Response(
          JSON.stringify({
            paper_id: "arxiv-1",
            filename: "arxiv_1706.03762.tex",
            file_format: "tex",
            file_size_bytes: 1024,
            source_type: "arxiv_url",
            source_url: "https://arxiv.org/abs/1706.03762",
            location_type: "segment",
            total_pages: 1,
            extracted_pages_count: 1,
            empty_pages: [],
            total_characters: 400,
            has_low_text: false,
            ocr_status: "not_applicable",
            warning: null,
            pages: [{ page: 1, text: "Attention Is All You Need" }],
          }),
          { status: 201 }
        );
      }
      if (url.endsWith("/papers/arxiv-1/process")) {
        return new Response(
          JSON.stringify({
            paper_id: "arxiv-1",
            status: "completed",
            detail_level: "standard",
            sections_count: 3,
            chunks_count: 3,
            abstractive_included: false,
            warnings: [],
            error_message: null,
          }),
          { status: 200 }
        );
      }
      return new Response("{}", { status: 404 });
    });

    render(<UploadPage onUploadedAndProcessed={onDone} />);
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: /import url \/ arxiv/i }));

    const urlInput = screen.getByLabelText(/arXiv URL/i);
    await user.type(urlInput, "https://arxiv.org/abs/1706.03762");
    await user.click(screen.getByRole("button", { name: /import & analyze paper/i }));

    await waitFor(() => {
      expect(onDone).toHaveBeenCalledWith("arxiv-1");
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });
});
