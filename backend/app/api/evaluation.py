"""REST endpoints for running and retrieving benchmark evaluation experiments."""

from fastapi import APIRouter, Body, Depends, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.evaluation.experiments import run_summarization_experiment
from app.models.paper import ExperimentRecord
from app.schemas.api import RunExperimentRequest
from app.schemas.evaluation import ExperimentRunResult


router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


@router.post(
    "/run",
    response_model=ExperimentRunResult,
    status_code=status.HTTP_201_CREATED,
    summary="Run benchmark summarization experiment",
)
def run_evaluation(
    options: RunExperimentRequest = Body(default_factory=RunExperimentRequest),
    db: Session = Depends(get_db),
) -> ExperimentRunResult:
    """Run Frequency, TF-IDF, TextRank (and optional abstractive) on the benchmark dataset."""
    result = run_summarization_experiment(
        detail_level=options.detail_level,
        include_abstractive=options.include_abstractive,
        abstractive_model_name=options.abstractive_model,
    )

    record = ExperimentRecord(
        id=result.experiment_id,
        dataset_name=result.dataset_name,
        papers_count=result.papers_count,
        detail_level=result.detail_level,
        result_json=result.model_dump_json(),
    )
    db.add(record)
    db.commit()
    return result


@router.get(
    "/results",
    response_model=list[ExperimentRunResult],
    summary="Retrieve stored evaluation experiment results",
)
def list_evaluation_results(db: Session = Depends(get_db)) -> list[ExperimentRunResult]:
    """Return past experiment runs ordered from newest to oldest."""
    records = db.scalars(
        select(ExperimentRecord).order_by(ExperimentRecord.created_at.desc())
    ).all()
    return [ExperimentRunResult.model_validate_json(r.result_json) for r in records]
