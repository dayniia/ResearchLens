"""Abstractive academic paper summarization using pretrained Hugging Face models."""

from dataclasses import dataclass
from functools import lru_cache
import time
from typing import Protocol

from app.schemas.preprocessing import PreprocessedDocument, TextChunk
from app.schemas.summary import (
    AbstractiveChunkSummary,
    AbstractiveSummaryResult,
    DetailLevel,
    SideBySideSummaryComparison,
)
from app.services.extractive_summarizer import compare_extractive_methods


_EXCLUDED_SECTIONS = frozenset({"references", "acknowledgments", "preamble"})

DEFAULT_ABSTRACTIVE_MODEL = "Falconsai/text_summarization"


@dataclass(frozen=True)
class ModelProfile:
    """Model-specific prompt prefix and input length limits."""

    prefix: str
    max_input_tokens: int


MODEL_PROFILES: dict[str, ModelProfile] = {
    "Falconsai/text_summarization": ModelProfile(prefix="summarize: ", max_input_tokens=512),
    "t5-small": ModelProfile(prefix="summarize: ", max_input_tokens=512),
    "t5-base": ModelProfile(prefix="summarize: ", max_input_tokens=512),
    "google/flan-t5-small": ModelProfile(prefix="Summarize the following academic passage:\n", max_input_tokens=512),
    "sshleifer/distilbart-cnn-12-6": ModelProfile(prefix="", max_input_tokens=1024),
    "facebook/bart-large-cnn": ModelProfile(prefix="", max_input_tokens=1024),
    "google/pegasus-arxiv": ModelProfile(prefix="", max_input_tokens=1024),
}

# (chunk_min_tokens, chunk_max_tokens, final_min_tokens, final_max_tokens)
_DETAIL_TOKEN_BUDGETS: dict[DetailLevel, tuple[int, int, int, int]] = {
    "brief": (20, 60, 40, 110),
    "standard": (35, 100, 70, 180),
    "detailed": (55, 150, 100, 260),
}


class Seq2SeqBackend(Protocol):
    """Protocol abstracting model inference so tests can run without downloading weights."""

    def count_tokens(self, text: str) -> int:
        """Return token count for ``text`` under the model's tokenizer."""
        ...

    def split_to_token_windows(self, text: str, max_tokens: int, overlap_tokens: int = 32) -> list[str]:
        """Split ``text`` into sub-strings each fitting within ``max_tokens``."""
        ...

    def generate_summary(self, text: str, min_length: int, max_length: int) -> str:
        """Generate an abstractive summary for ``text`` within token length bounds."""
        ...


def get_model_profile(model_name: str) -> ModelProfile:
    """Return known prefix/limit profile for a model or safe generic defaults."""
    if model_name in MODEL_PROFILES:
        return MODEL_PROFILES[model_name]
    lower = model_name.lower()
    if "t5" in lower:
        return ModelProfile(prefix="summarize: ", max_input_tokens=512)
    return ModelProfile(prefix="", max_input_tokens=1024)


class HuggingFaceSeq2SeqBackend:
    """CPU-compatible Hugging Face Transformers backend for Seq2Seq summarization."""

    def __init__(self, model_name: str = DEFAULT_ABSTRACTIVE_MODEL) -> None:
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is required to run HuggingFaceSeq2SeqBackend locally. "
                "Install CPU PyTorch with: pip install torch --index-url https://download.pytorch.org/whl/cpu"
            ) from exc

        self.model_name = model_name
        self.profile = get_model_profile(model_name)
        self._tokenizer, self._model = _load_hf_model(model_name)

    def count_tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=True, truncation=False))

    def split_to_token_windows(
        self,
        text: str,
        max_tokens: int,
        overlap_tokens: int = 32,
    ) -> list[str]:
        token_ids = self._tokenizer.encode(text, add_special_tokens=False, truncation=False)
        if not token_ids:
            return []
        effective_max = max(max_tokens - 16, 32)
        if len(token_ids) <= effective_max:
            return [text]

        step = max(effective_max - overlap_tokens, 16)
        windows: list[str] = []
        for start in range(0, len(token_ids), step):
            slice_ids = token_ids[start : start + effective_max]
            decoded = self._tokenizer.decode(slice_ids, skip_special_tokens=True).strip()
            if decoded:
                windows.append(decoded)
            if start + effective_max >= len(token_ids):
                break
        return windows

    def generate_summary(self, text: str, min_length: int, max_length: int) -> str:
        import torch

        prompt = f"{self.profile.prefix}{text}" if self.profile.prefix else text
        inputs = self._tokenizer(
            prompt,
            max_length=self.profile.max_input_tokens,
            truncation=True,
            return_tensors="pt",
        )
        input_len = int(inputs["input_ids"].shape[1])
        # Avoid asking a model to generate more tokens than its input on very short passages.
        safe_max = max(min(max_length, max(input_len, 24)), 24)
        safe_min = min(min_length, max(safe_max - 10, 5))

        with torch.no_grad():
            output_ids = self._model.generate(
                inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                min_length=safe_min,
                max_length=safe_max,
                num_beams=2,
                no_repeat_ngram_size=3,
                early_stopping=True,
                do_sample=False,
            )
        return self._tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


@lru_cache(maxsize=2)
def _load_hf_model(model_name: str):
    """Load and cache tokenizer and Seq2Seq model on CPU."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def _select_candidate_chunks(preprocessed: PreprocessedDocument) -> list[TextChunk]:
    """Filter out reference/bibliography chunks unless no body chunks exist."""
    body_chunks = [c for c in preprocessed.chunks if c.section_name not in _EXCLUDED_SECTIONS]
    return body_chunks if body_chunks else list(preprocessed.chunks)


def summarize_abstractive(
    preprocessed: PreprocessedDocument,
    model_name: str = DEFAULT_ABSTRACTIVE_MODEL,
    detail_level: DetailLevel = "standard",
    backend: Seq2SeqBackend | None = None,
) -> AbstractiveSummaryResult:
    """Summarize a preprocessed academic paper using chunking and optional hierarchical reduction."""
    start = time.perf_counter()
    candidate_chunks = _select_candidate_chunks(preprocessed)

    if not candidate_chunks:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return AbstractiveSummaryResult(
            model_name=model_name,
            detail_level=detail_level,
            chunks_processed=0,
            summary_text="",
            chunk_summaries=[],
            warnings=["No extractable body chunks available for abstractive summarization."],
            processing_time_ms=round(elapsed_ms, 3),
        )

    active_backend = backend if backend is not None else HuggingFaceSeq2SeqBackend(model_name)
    profile = get_model_profile(model_name)
    chunk_min, chunk_max, final_min, final_max = _DETAIL_TOKEN_BUDGETS[detail_level]

    # Reserve token budget for model prompt prefix (e.g., "summarize: ").
    prefix_tokens = active_backend.count_tokens(profile.prefix) if profile.prefix else 0
    window_budget = max(profile.max_input_tokens - prefix_tokens, 64)

    chunk_summaries: list[AbstractiveChunkSummary] = []
    warnings: list[str] = []

    for chunk in candidate_chunks:
        sub_windows = active_backend.split_to_token_windows(chunk.text, max_tokens=window_budget)
        if len(sub_windows) > 1:
            warnings.append(
                f"Chunk {chunk.chunk_id} ({chunk.section_heading}, p.{chunk.primary_page}) "
                f"exceeded {profile.max_input_tokens} tokens and was split into {len(sub_windows)} windows."
            )

        window_outputs: list[str] = []
        total_input_tokens = 0
        for window_text in sub_windows:
            total_input_tokens += active_backend.count_tokens(window_text)
            generated = active_backend.generate_summary(
                window_text,
                min_length=chunk_min,
                max_length=chunk_max,
            )
            if generated:
                window_outputs.append(generated)

        combined_chunk_summary = " ".join(window_outputs).strip()
        chunk_summaries.append(
            AbstractiveChunkSummary(
                chunk_id=chunk.chunk_id,
                section_name=chunk.section_name,
                section_heading=chunk.section_heading,
                page_numbers=chunk.page_numbers,
                primary_page=chunk.primary_page,
                input_token_count=total_input_tokens,
                summary_text=combined_chunk_summary,
            )
        )

    joined_summary = " ".join(item.summary_text for item in chunk_summaries if item.summary_text).strip()

    # For multi-chunk documents in brief/standard modes, condense chunk summaries hierarchically
    # when the combined text is longer than a single input window or brief conciseness is requested.
    if len(chunk_summaries) > 1 and (
        detail_level == "brief" or active_backend.count_tokens(joined_summary) > window_budget
    ):
        condensed_windows = active_backend.split_to_token_windows(joined_summary, max_tokens=window_budget)
        final_parts = [
            active_backend.generate_summary(win, min_length=final_min, max_length=final_max)
            for win in condensed_windows
        ]
        final_summary = " ".join(part for part in final_parts if part).strip()
    else:
        final_summary = joined_summary

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return AbstractiveSummaryResult(
        model_name=model_name,
        detail_level=detail_level,
        chunks_processed=len(chunk_summaries),
        summary_text=final_summary,
        chunk_summaries=chunk_summaries,
        warnings=warnings,
        processing_time_ms=round(elapsed_ms, 3),
    )


def compare_extractive_and_abstractive(
    preprocessed: PreprocessedDocument,
    detail_level: DetailLevel = "standard",
    model_name: str = DEFAULT_ABSTRACTIVE_MODEL,
    backend: Seq2SeqBackend | None = None,
) -> SideBySideSummaryComparison:
    """Run extractive baselines and abstractive summarization side by side."""
    extractive = compare_extractive_methods(preprocessed, detail_level=detail_level)
    abstractive = summarize_abstractive(
        preprocessed,
        model_name=model_name,
        detail_level=detail_level,
        backend=backend,
    )
    return SideBySideSummaryComparison(
        detail_level=detail_level,
        extractive=extractive,
        abstractive=abstractive,
    )
