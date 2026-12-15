"""FastAPI inference microservice for real-time pure-CPU comment category prediction."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from comment_category_prediction.config import DEFAULT_SERVING_BUNDLE_REL_PATH
from comment_category_prediction.serving import (
    VERIFIED_PROGRESSION_SUMMARY,
    CommentCategoryPredictor,
)


class CommentRequest(BaseModel):
    """Single-comment inference payload matching raw dataset metadata fields."""

    model_config = ConfigDict(extra="forbid")

    comment: str = Field(..., description="Raw comment text.")
    post_id: int = Field(default=72, ge=0, description="Source thread/post identifier.")
    if_1: int = Field(default=0, ge=0, description="Internal identity-evaluation count feature.")
    if_2: int = Field(default=10, ge=0, description="Internal moderation-regime count feature.")
    upvote: int = Field(default=0, ge=0, description="Comment upvote count.")
    downvote: int = Field(default=0, ge=0, description="Comment downvote count.")
    emoticon_1: int = Field(default=0, ge=0)
    emoticon_2: int = Field(default=0, ge=0)
    emoticon_3: int = Field(default=0, ge=0)
    race: str | None = Field(default=None, description="Optional race attribute tag.")
    religion: str | None = Field(default=None, description="Optional religion attribute tag.")
    gender: str | None = Field(default=None, description="Optional gender attribute tag.")
    disability: bool = Field(default=False, description="Whether disability attribute is present.")
    created_date: str = Field(
        default="2024-05-01 12:00:00+00:00",
        description="ISO-8601 UTC timestamp.",
    )


class PredictionResponse(BaseModel):
    """Single-comment prediction with probability distribution and fairness routing signal."""

    model_config = ConfigDict(extra="forbid")

    predicted_class: int
    predicted_label: str
    probabilities: dict[str, float]
    confidence: float
    top1_top2_margin: float
    latency_ms: float
    has_identity_tag: bool
    review_recommended: bool
    review_reason: str
    model_name: str
    model_version: str


class BatchPredictionRequest(BaseModel):
    """Batch inference payload."""

    model_config = ConfigDict(extra="forbid")

    items: list[CommentRequest] = Field(..., min_length=1, max_length=256)


class BatchPredictionResponse(BaseModel):
    """Batch inference response with aggregate latency and human-review flag counts."""

    model_config = ConfigDict(extra="forbid")

    predictions: list[PredictionResponse]
    n_items: int
    total_latency_ms: float
    mean_latency_ms: float
    flagged_for_review_count: int


class HealthResponse(BaseModel):
    """Service readiness and verified two-tier benchmark summary."""

    model_config = ConfigDict(extra="forbid")

    status: str
    bundle_loaded: bool
    bundle_path: str
    model_version: str | None
    feature_schema_version: str | None
    verified_progression: dict[str, Any]
    message: str | None = None


def _resolve_bundle_path(explicit_path: Path | str | None) -> Path:
    if explicit_path is not None:
        return Path(explicit_path)
    env_val = os.environ.get("CCP_SERVING_BUNDLE")
    if env_val:
        return Path(env_val)
    return Path.cwd() / DEFAULT_SERVING_BUNDLE_REL_PATH


def create_app(
    bundle_path: Path | str | None = None,
    *,
    predictor: CommentCategoryPredictor | None = None,
) -> FastAPI:
    """Build configured FastAPI inference service."""
    service = FastAPI(
        title="Comment Category Prediction API",
        version="0.1.0",
        description=(
            "Low-latency pure-CPU comment moderation API backed by SparseLinearBundle "
            "with fairness-aware borderline Class 1/Class 2 review routing."
        ),
    )

    resolved_path = _resolve_bundle_path(bundle_path)
    service.state.bundle_path = resolved_path
    if predictor is not None:
        service.state.predictor = predictor
    elif resolved_path.exists():
        service.state.predictor = CommentCategoryPredictor.from_path(resolved_path)
    else:
        service.state.predictor = None

    def _ensure_predictor() -> CommentCategoryPredictor:
        pred: CommentCategoryPredictor | None = service.state.predictor
        if pred is None and service.state.bundle_path.exists():
            pred = CommentCategoryPredictor.from_path(service.state.bundle_path)
            service.state.predictor = pred
        if pred is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Serving bundle not found at '{service.state.bundle_path}'. "
                    "Export it first with: uv run ccp-export-serving-bundle"
                ),
            )
        return pred

    @service.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        pred: CommentCategoryPredictor | None = service.state.predictor
        if pred is None and service.state.bundle_path.exists():
            pred = CommentCategoryPredictor.from_path(service.state.bundle_path)
            service.state.predictor = pred

        if pred is None:
            return HealthResponse(
                status="degraded",
                bundle_loaded=False,
                bundle_path=str(service.state.bundle_path),
                model_version=None,
                feature_schema_version=None,
                verified_progression=VERIFIED_PROGRESSION_SUMMARY,
                message="Serving bundle missing. Run: uv run ccp-export-serving-bundle",
            )

        return HealthResponse(
            status="ok",
            bundle_loaded=True,
            bundle_path=str(service.state.bundle_path),
            model_version=pred.bundle.model_version,
            feature_schema_version=pred.bundle.feature_schema_version,
            verified_progression=pred.bundle.benchmark_summary,
            message=None,
        )

    @service.post("/predict", response_model=PredictionResponse)
    def predict(request: CommentRequest) -> PredictionResponse:
        pred = _ensure_predictor()
        result = pred.predict_one(request.model_dump())
        return PredictionResponse(**result)

    @service.post("/predict/batch", response_model=BatchPredictionResponse)
    def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
        pred = _ensure_predictor()
        payloads = [item.model_dump() for item in request.items]
        result = pred.predict_batch(payloads)
        return BatchPredictionResponse(
            predictions=[PredictionResponse(**row) for row in result["predictions"]],
            n_items=result["n_items"],
            total_latency_ms=result["total_latency_ms"],
            mean_latency_ms=result["mean_latency_ms"],
            flagged_for_review_count=result["flagged_for_review_count"],
        )

    return service


app = create_app()
