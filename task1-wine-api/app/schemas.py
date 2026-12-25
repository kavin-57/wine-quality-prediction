from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, ConfigDict, Field


class WineFeatures(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "fixed_acidity": 7.4,
                "volatile_acidity": 0.70,
                "citric_acid": 0.0,
                "residual_sugar": 1.9,
                "chlorides": 0.076,
                "free_sulfur_dioxide": 11,
                "total_sulfur_dioxide": 34,
                "density": 0.9978,
                "pH": 3.51,
                "sulphates": 0.56,
                "alcohol": 9.4,
            }
        }
    )

    fixed_acidity: float = Field(..., ge=0, le=20)
    volatile_acidity: float = Field(..., ge=0, le=2)
    citric_acid: float = Field(..., ge=0, le=2)
    residual_sugar: float = Field(..., ge=0, le=100)
    chlorides: float = Field(..., ge=0, le=5)
    free_sulfur_dioxide: float = Field(..., ge=0, le=300)
    total_sulfur_dioxide: float = Field(..., ge=0, le=500)
    density: float = Field(..., ge=0.8, le=1.5)
    pH: float = Field(..., ge=0, le=14)
    sulphates: float = Field(..., ge=0, le=5)
    alcohol: float = Field(..., ge=0, le=25)


class BatchPredictionRequest(BaseModel):
    records: List[WineFeatures] = Field(..., min_length=1, max_length=1000)


class PredictionItem(BaseModel):
    prediction: int = Field(..., description="Predicted class (0=not_good, 1=good)")
    label: Literal["not_good", "good"]
    confidence: float = Field(..., ge=0, le=1)
    model_version: str


class SinglePredictionResponse(PredictionItem):
    pass


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: List[PredictionItem]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str


class ModelInfoResponse(BaseModel):
    model_version: str
    model_type: str
    features_expected: List[str]
    target_definition: str
    final_test_metrics: dict
