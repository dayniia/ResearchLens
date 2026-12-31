"""REST endpoint for retrieving paper summaries."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.papers import get_paper_or_404
from app.database.session import get_db
from app.schemas.api import PaperSummaryResponse


router = APIRouter(prefix="/api/papers", tags=["summaries"])


@router.get(
    "/{paper_id}/summary",
    response_model=PaperSummaryResponse,
    summary="Retrieve extractive and abstractive summaries for a processed paper",
)
def get_paper_summary(
    paper_id: str,
    db: Session = Depends(get_db),
) -> PaperSummaryResponse:
    """Return stored Frequency, TF-IDF, TextRank, and optional abstractive summaries."""
    record = get_paper_or_404(paper_id, db)
    if not record.summaries_json:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Paper has not been processed yet. Call POST /api/papers/{id}/process first.",
        )
    return PaperSummaryResponse.model_validate_json(record.summaries_json)
