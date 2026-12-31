export type SupportedFormat = "pdf" | "docx" | "txt" | "md" | "tex";
export type LocationType = "page" | "segment";
export type SourceType = "upload" | "arxiv_url" | "url";
export type OCRStatus = "not_needed" | "recommended" | "completed" | "not_applicable";
export type PaperStatus = "uploaded" | "processing" | "completed" | "failed";
export type DetailLevel = "brief" | "standard" | "detailed";
export type ExtractiveMethod = "frequency" | "tfidf" | "textrank";
export type VerificationStatus =
  | "verified"
  | "partially_verified"
  | "unverified"
  | "not_identified";
export type EvidenceType = "direct_quote" | "interpretation" | "none";

export interface PageContent {
  page: number;
  text: string;
}

export interface DetectedSection {
  section_id: number;
  canonical_name: string;
  heading: string;
  start_page: number;
  end_page: number;
  pages: number[];
  page_segments: PageContent[];
  text: string;
  word_count: number;
}

export interface PaperListItem {
  paper_id: string;
  filename: string;
  title: string | null;
  file_format: SupportedFormat;
  file_size_bytes: number;
  source_type: SourceType;
  source_url: string | null;
  total_pages: number;
  total_characters: number;
  ocr_status: OCRStatus;
  status: PaperStatus;
  created_at: string;
  updated_at: string;
}

export interface PaperDetail {
  paper_id: string;
  filename: string;
  title: string | null;
  file_format: SupportedFormat;
  file_size_bytes: number;
  source_type: SourceType;
  source_url: string | null;
  location_type: LocationType;
  total_pages: number;
  extracted_pages_count: number;
  empty_pages: number[];
  total_characters: number;
  has_low_text: boolean;
  ocr_status: OCRStatus;
  warning: string | null;
  status: PaperStatus;
  error_message: string | null;
  pages: PageContent[];
  sections: DetectedSection[];
  created_at: string;
  updated_at: string;
}

export interface PaperUploadResponse {
  paper_id: string;
  filename: string;
  file_format: SupportedFormat;
  file_size_bytes: number;
  source_type: SourceType;
  source_url: string | null;
  location_type: LocationType;
  total_pages: number;
  extracted_pages_count: number;
  empty_pages: number[];
  total_characters: number;
  has_low_text: boolean;
  ocr_status: OCRStatus;
  warning: string | null;
  pages: PageContent[];
}

export interface ProcessPaperResponse {
  paper_id: string;
  status: PaperStatus;
  detail_level: DetailLevel;
  sections_count: number;
  chunks_count: number;
  abstractive_included: boolean;
  warnings: string[];
  error_message: string | null;
}

export interface ExtractedSummarySentence {
  sentence_index: number;
  page: number;
  section_name: string;
  section_heading: string;
  score: number;
  text: string;
}

export interface ExtractiveSummaryResult {
  method: ExtractiveMethod;
  detail_level: DetailLevel;
  total_candidate_sentences: number;
  selected_count: number;
  summary_text: string;
  sentences: ExtractedSummarySentence[];
  processing_time_ms: number;
}

export interface ExtractiveComparisonResult {
  detail_level: DetailLevel;
  total_candidate_sentences: number;
  results: Record<ExtractiveMethod, ExtractiveSummaryResult>;
}

export interface AbstractiveChunkSummary {
  chunk_id: number;
  section_name: string;
  section_heading: string;
  page_numbers: number[];
  primary_page: number;
  input_token_count: number;
  summary_text: string;
}

export interface AbstractiveSummaryResult {
  model_name: string;
  detail_level: DetailLevel;
  chunks_processed: number;
  summary_text: string;
  chunk_summaries: AbstractiveChunkSummary[];
  warnings: string[];
  processing_time_ms: number;
}

export interface PaperSummaryResponse {
  paper_id: string;
  detail_level: DetailLevel;
  extractive: ExtractiveComparisonResult;
  abstractive: AbstractiveSummaryResult | null;
  warnings: string[];
}

export interface EvidenceReference {
  claim_text: string;
  evidence_type: EvidenceType;
  verification_status: VerificationStatus;
  flagged: boolean;
  similarity_score: number;
  page: number | null;
  section_name: string | null;
  section_heading: string | null;
  supporting_passage: string | null;
}

export interface ExtractedField {
  field_name: string;
  identified: boolean;
  value: string;
  items: string[];
  page: number | null;
  section_name: string | null;
  supporting_passage: string | null;
  evidence_type: EvidenceType;
  verification_status: VerificationStatus;
  confidence: number;
  flagged: boolean;
}

export interface StructuredPaperExtraction {
  title: ExtractedField;
  research_problem: ExtractedField;
  objectives: ExtractedField;
  research_questions: ExtractedField;
  methodology: ExtractedField;
  datasets: ExtractedField;
  models: ExtractedField;
  main_findings: ExtractedField;
  contributions: ExtractedField;
  limitations: ExtractedField;
  future_work: ExtractedField;
  keywords: ExtractedField;
  evidence_items: EvidenceReference[];
}

export interface EvidenceReport {
  total_claims: number;
  verified_count: number;
  partially_verified_claims?: number;
  partially_verified_count: number;
  unverified_count: number;
  support_ratio: number;
  references: EvidenceReference[];
}

export interface PaperEvidenceResponse {
  paper_id: string;
  extraction_evidence: EvidenceReference[];
  summary_verification: Record<string, EvidenceReport>;
}

export interface ModelAggregateMetrics {
  model_name: string;
  approach: string;
  papers_evaluated: number;
  avg_rouge_1: number;
  avg_rouge_2: number;
  avg_rouge_l: number;
  avg_semantic_similarity: number;
  avg_bertscore_f1: number | null;
  avg_factual_consistency: number;
  avg_information_coverage: number;
  avg_processing_time_ms: number;
}

export interface SummaryEvaluationResult {
  paper_id: string;
  paper_title: string;
  document_word_count: number;
  model_name: string;
  approach: string;
  generated_summary: string;
  rouge: { rouge_1: number; rouge_2: number; rouge_l: number };
  semantic_similarity: number;
  semantic_backend: string;
  bertscore_f1: number | null;
  factual_consistency: {
    support_ratio: number;
    total_claims: number;
    verified_claims: number;
    partially_verified_claims: number;
    unverified_claims: number;
    unverified_sentences: string[];
  };
  information_coverage: {
    coverage_ratio: number;
    total_identified_fields: number;
    covered_fields: string[];
    missed_fields: string[];
  };
  compression_ratio: number;
  processing_time_ms: number;
}

export interface ErrorAnalysisCase {
  paper_id: string;
  model_name: string;
  category: string;
  severity: string;
  description: string;
  example_excerpt: string | null;
}

export interface ErrorAnalysisReport {
  total_cases_flagged: number;
  category_counts: Record<string, number>;
  length_bucket_rouge1: Record<string, Record<string, number>>;
  cases: ErrorAnalysisCase[];
}

export interface ExperimentRunResult {
  experiment_id: string;
  dataset_name: string;
  papers_count: number;
  detail_level: string;
  model_aggregates: ModelAggregateMetrics[];
  per_paper_results: SummaryEvaluationResult[];
  error_analysis: ErrorAnalysisReport;
}
