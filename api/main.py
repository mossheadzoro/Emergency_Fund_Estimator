"""FastAPI application for Emergency Fund Analyser."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.schemas import HealthResponse, ModelInfoResponse, PredictRequest, PredictResponse
from src.predict import load_artifacts, predict_emergency_fund
from src.validate import verify_all_data_checksums


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="Emergency Fund Analyser API",
    version="1.0.0",
    description="Estimates monthly household expenditure and 6-month emergency fund with conformal intervals.",
    lifespan=lifespan,
)

allowed_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allowed_origins if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        load_artifacts()
        model_loaded = True
    except FileNotFoundError:
        model_loaded = False

    try:
        verify_all_data_checksums()
        checksum_ok = True
    except Exception:
        checksum_ok = False

    status = "ok" if (model_loaded and checksum_ok) else "degraded"
    return HealthResponse(
        status=status,
        model_loaded=model_loaded,
        dataset_sha256_verified=checksum_ok,
    )


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    try:
        _, metadata = load_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return ModelInfoResponse(
        selected_model=metadata["selected_model"],
        target_mode=metadata["target_mode"],
        used_ensemble=metadata["used_ensemble"],
        ensemble_weights=metadata["ensemble_weights"],
        conformal_alpha=metadata["conformal_alpha"],
        conformal_q80=metadata["conformal_q80"],
        cv_metrics=metadata["selected_cv_metrics"],
        test_metrics=metadata.get("test_metrics"),
        test_ef_coverage=metadata.get("test_ef_coverage"),
        training_ranges=metadata["training_ranges"],
        top_factors=metadata.get("top_factors", []),
        dataset_sha256=metadata["dataset_sha256"],
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    try:
        result = predict_emergency_fund(req.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return PredictResponse(**result)


_web_dist = Path(__file__).resolve().parent.parent / "web" / "dist"
if _web_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(_web_dist), html=True), name="web")
