"""Domain exceptions for document validation and extraction."""


class DocumentValidationError(ValueError):
    """Raised when an uploaded document fails format, size, or integrity checks."""


class DocumentExtractionError(RuntimeError):
    """Raised when text cannot be extracted from an otherwise valid document."""
