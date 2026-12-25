from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from .predictor import PredictorService
from .schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    SinglePredictionResponse,
    WineFeatures,
)


predictor = PredictorService(artifacts_dir=Path(__file__).resolve().parent.parent / "artifacts")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        predictor.load()
    except Exception as exc:  # noqa: BLE001
        # Keep app alive for observability; health endpoint will expose degraded state.
        app.state.model_load_error = str(exc)
    else:
        app.state.model_load_error = None
    yield


app = FastAPI(
    title="Wine Quality Prediction API",
    version="1.0.0",
    description="Predicts wine quality class (good / not_good) from physicochemical features.",
    lifespan=lifespan,
)


def get_model_version() -> str:
    return predictor.model_info.get("model_version", "unknown")


@app.get("/", response_model=HealthResponse)
def root_health() -> HealthResponse:
    return HealthResponse(
        status="ok" if predictor.is_ready else "degraded",
        model_loaded=predictor.is_ready,
        model_version=get_model_version(),
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return root_health()


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    if not predictor.is_ready:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training and restart service.")

    return ModelInfoResponse(
        model_version=get_model_version(),
        model_type=predictor.model_info.get("model_type", type(predictor.model).__name__),
        features_expected=predictor.model_info.get("features", []),
        target_definition=predictor.model_info.get("target_definition", "Unknown"),
        final_test_metrics=predictor.metrics.get("final_test_metrics", {}),
    )


@app.post("/predict", response_model=SinglePredictionResponse)
def predict(payload: WineFeatures) -> SinglePredictionResponse:
    if not predictor.is_ready:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training and restart service.")

    try:
        result = predictor.predict(payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    return SinglePredictionResponse(**result)


@app.post("/predict-batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    if not predictor.is_ready:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training and restart service.")

    try:
        results = predictor.predict_batch([item.model_dump() for item in payload.records])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {exc}") from exc

    return BatchPredictionResponse(count=len(results), predictions=results)


@app.exception_handler(FileNotFoundError)
async def file_not_found_handler(_, exc: FileNotFoundError):
    return JSONResponse(status_code=500, content={"error": "file_not_found", "message": str(exc)})
