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
});
