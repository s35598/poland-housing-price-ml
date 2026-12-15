"""FastAPI application for Poland Housing Price Prediction API."""

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from poland_housing.config import (
    BUILDING_TYPES,
    CONDITION_TYPES,
    OWNERSHIP_TYPES,
    POLISH_CITIES,
    get_settings,
)
from poland_housing.features.engineering import create_features
from poland_housing.models.predict import get_feature_importance, load_model

# Global model variable
model = None
explainer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    global model, explainer
    settings = get_settings()

    if settings.model_path.exists():
        model = load_model(settings.model_path)
        print(f"Model loaded from {settings.model_path}")

        # Create SHAP explainer (for tree-based models)
        try:
            if hasattr(model.named_steps["model"], "feature_importances_"):
                explainer = shap.TreeExplainer(model.named_steps["model"])
                print("SHAP explainer created")
        except Exception as e:
            print(f"Could not create SHAP explainer: {e}")
            explainer = None
    else:
        print(f"Warning: No model found at {settings.model_path}")

    yield

    model = None
    explainer = None


app = FastAPI(
    title="Poland Housing Price Prediction API",
    description=(
        "An ML-powered API for predicting apartment prices in Polish cities. "
        "Built as a portfolio project demonstrating end-to-end machine learning."
    ),
    version="1.0.0",
    contact={
        "name": "Eren Can Kilic",
        "url": "https://github.com/username/poland-housing-prices",
    },
    lifespan=lifespan,
)


class ApartmentInput(BaseModel):
    """Input schema for apartment prediction."""

    city: str = Field(
        ...,
        description="City name",
        examples=["Warszawa"],
    )
    type: str = Field(
        default="apartmentBuilding",
        description="Building type",
        examples=["apartmentBuilding", "blockOfFlats", "tenement"],
    )
    squareMeters: float = Field(
        ...,
        gt=10,
        lt=500,
        description="Apartment size in square meters",
        examples=[55.0],
    )
    rooms: int = Field(
        ...,
        ge=1,
        le=10,
        description="Number of rooms",
        examples=[2],
    )
    floor: int = Field(
        ...,
        ge=0,
        le=50,
        description="Floor number (0 = ground floor)",
        examples=[3],
    )
    floorCount: int = Field(
        ...,
        ge=1,
        le=50,
        description="Total number of floors in building",
        examples=[10],
    )
    buildYear: int = Field(
        ...,
        ge=1900,
        le=2025,
        description="Year the building was constructed",
        examples=[2015],
    )
    centreDistance: float = Field(
        ...,
        ge=0,
        le=50,
        description="Distance from city centre in kilometers",
        examples=[5.5],
    )
    poiCount: int = Field(
        default=10,
        ge=0,
        le=50,
        description="Number of points of interest within 500m",
        examples=[12],
    )
    ownership: str = Field(
        default="full",
        description="Ownership type",
        examples=["full", "cooperative", "share"],
    )
    condition: str = Field(
        default="good",
        description="Apartment condition",
        examples=["good", "premium", "developer", "low"],
    )
    hasParkingSpace: bool = Field(default=False, description="Has assigned parking space")
    hasBalcony: bool = Field(default=True, description="Has balcony")
    hasElevator: bool = Field(default=True, description="Has elevator in building")
    hasSecurity: bool = Field(default=False, description="Has security/gated community")
    hasStorageRoom: bool = Field(default=False, description="Has storage room")

    # POI distances (optional, with defaults)
    schoolDistance: float = Field(default=0.5, ge=0, description="Distance to nearest school in km")
    clinicDistance: float = Field(default=0.8, ge=0, description="Distance to nearest clinic in km")
    postOfficeDistance: float = Field(
        default=0.4, ge=0, description="Distance to nearest post office in km"
    )
    kindergartenDistance: float = Field(
        default=0.6, ge=0, description="Distance to nearest kindergarten in km"
    )
    restaurantDistance: float = Field(
        default=0.3, ge=0, description="Distance to nearest restaurant in km"
    )
    collegeDistance: float = Field(
        default=1.5, ge=0, description="Distance to nearest college in km"
    )
    pharmacyDistance: float = Field(
        default=0.4, ge=0, description="Distance to nearest pharmacy in km"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "city": "Warszawa",
                    "type": "apartmentBuilding",
                    "squareMeters": 55.0,
                    "rooms": 2,
                    "floor": 5,
                    "floorCount": 10,
                    "buildYear": 2018,
                    "centreDistance": 4.5,
                    "poiCount": 15,
                    "ownership": "full",
                    "condition": "good",
                    "hasParkingSpace": True,
                    "hasBalcony": True,
                    "hasElevator": True,
                    "hasSecurity": False,
                    "hasStorageRoom": True,
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    """Response schema for predictions."""

    predicted_price: float = Field(..., description="Predicted price in PLN")
    predicted_price_per_m2: float = Field(..., description="Predicted price per square meter")
    confidence_note: str = Field(
        ...,
        description="Note about prediction confidence",
    )
    input_summary: dict[str, Any] = Field(..., description="Summary of input parameters")


class PredictionWithExplanation(PredictionResponse):
    """Response with SHAP explanation."""

    feature_contributions: list[dict[str, Any]] = Field(
        ...,
        description="Top features contributing to the prediction",
    )


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    timestamp: str
    version: str


class MetadataResponse(BaseModel):
    """API metadata response."""

    cities: list[str]
    building_types: list[str]
    ownership_types: list[str]
    condition_types: list[str]


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Check API health and model status."""
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        timestamp=datetime.now(UTC).isoformat(),
        version="1.0.0",
    )


@app.get("/metadata", response_model=MetadataResponse, tags=["System"])
async def get_metadata() -> MetadataResponse:
    """Get available options for input fields."""
    return MetadataResponse(
        cities=list(POLISH_CITIES.keys()),
        building_types=BUILDING_TYPES,
        ownership_types=OWNERSHIP_TYPES,
        condition_types=CONDITION_TYPES,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_price(apartment: ApartmentInput) -> PredictionResponse:
    """Predict apartment price based on features."""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please ensure the model is trained.",
        )

    # Validate city
    if apartment.city not in POLISH_CITIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown city: {apartment.city}. Valid cities: {list(POLISH_CITIES.keys())}",
        )

    # Convert to DataFrame
    input_dict = apartment.model_dump()
    df = pd.DataFrame([input_dict])

    # Create features
    df = create_features(df)

    # Make prediction
    try:
        prediction = model.predict(df)[0]
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}",
        ) from e

    return PredictionResponse(
        predicted_price=round(prediction, 0),
        predicted_price_per_m2=round(prediction / apartment.squareMeters, 0),
        confidence_note="Prediction based on synthetic training data. For reference only.",
        input_summary={
            "city": apartment.city,
            "size_m2": apartment.squareMeters,
            "rooms": apartment.rooms,
            "floor": f"{apartment.floor}/{apartment.floorCount}",
            "build_year": apartment.buildYear,
            "centre_distance_km": apartment.centreDistance,
        },
    )


@app.post("/predict/explain", response_model=PredictionWithExplanation, tags=["Prediction"])
async def predict_with_explanation(apartment: ApartmentInput) -> PredictionWithExplanation:
    """Predict apartment price with SHAP feature explanations."""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please ensure the model is trained.",
        )

    # Validate city
    if apartment.city not in POLISH_CITIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown city: {apartment.city}. Valid cities: {list(POLISH_CITIES.keys())}",
        )

    # Convert to DataFrame
    input_dict = apartment.model_dump()
    df = pd.DataFrame([input_dict])

    # Create features
    df = create_features(df)

    # Make prediction
    try:
        prediction = model.predict(df)[0]
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}",
        ) from e

    # Get feature contributions
    feature_contributions = []
    if explainer is not None:
        try:
            preprocessor = model.named_steps["preprocessor"]
            X_transformed = preprocessor.transform(df)
            shap_values = explainer.shap_values(X_transformed)

            feature_names = list(preprocessor.get_feature_names_out())
            shap_df = pd.DataFrame(
                {
                    "feature": feature_names,
                    "contribution": shap_values[0],
                }
            )
            shap_df["abs_contribution"] = np.abs(shap_df["contribution"])
            shap_df = shap_df.sort_values("abs_contribution", ascending=False).head(10)

            feature_contributions = [
                {
                    "feature": row["feature"],
                    "contribution": round(float(row["contribution"]), 0),
                    "direction": "increases" if row["contribution"] > 0 else "decreases",
                }
                for _, row in shap_df.iterrows()
            ]
        except Exception as e:
            print(f"SHAP explanation failed: {e}")
            # Fall back to feature importance
            importance_df = get_feature_importance(model, top_n=10)
            feature_contributions = [
                {
                    "feature": row["feature"],
                    "importance": round(float(row["importance"]), 4),
                    "direction": "varies",
                }
                for _, row in importance_df.iterrows()
            ]

    return PredictionWithExplanation(
        predicted_price=round(prediction, 0),
        predicted_price_per_m2=round(prediction / apartment.squareMeters, 0),
        confidence_note="Prediction based on synthetic training data. For reference only.",
        input_summary={
            "city": apartment.city,
            "size_m2": apartment.squareMeters,
            "rooms": apartment.rooms,
            "floor": f"{apartment.floor}/{apartment.floorCount}",
            "build_year": apartment.buildYear,
            "centre_distance_km": apartment.centreDistance,
        },
        feature_contributions=feature_contributions,
    )


@app.get("/feature-importance", tags=["Model Info"])
async def get_model_feature_importance() -> dict[str, Any]:
    """Get overall feature importance from the model."""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded.",
        )

    importance_df = get_feature_importance(model, top_n=20)
    return {
        "features": importance_df.to_dict(orient="records"),
    }


def main() -> None:
    """Run the API server."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "poland_housing.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_debug,
    )


if __name__ == "__main__":
    main()
