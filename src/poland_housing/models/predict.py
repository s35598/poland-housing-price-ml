"""Model prediction utilities."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from poland_housing.config import get_settings
from poland_housing.features.engineering import create_features


def load_model(path: str | Path | None = None) -> Any:
    """Load trained model from disk.

    Args:
        path: Path to model file. Uses default if None.

    Returns:
        Trained sklearn Pipeline.

    Raises:
        FileNotFoundError: If model file doesn't exist.
    """
    if path is None:
        settings = get_settings()
        path = settings.model_path

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Run 'make train' to train a model first."
        )

    return joblib.load(path)


def predict(
    model: Any,
    data: pd.DataFrame | dict[str, Any],
) -> np.ndarray:
    """Make predictions using the trained model.

    Args:
        model: Trained sklearn Pipeline.
        data: Input data as DataFrame or dictionary.

    Returns:
        Array of predicted prices.
    """
    if isinstance(data, dict):
        data = pd.DataFrame([data])

    # Create features
    data = create_features(data)

    # Predict
    predictions = model.predict(data)

    return predictions


def predict_single(
    model: Any,
    city: str,
    building_type: str,
    square_meters: float,
    rooms: int,
    floor: int,
    floor_count: int,
    build_year: int,
    centre_distance: float,
    poi_count: int = 10,
    ownership: str = "full",
    condition: str = "good",
    has_parking: bool = False,
    has_balcony: bool = True,
    has_elevator: bool = True,
    has_security: bool = False,
    has_storage: bool = False,
    **poi_distances: float,
) -> dict[str, Any]:
    """Make a prediction for a single apartment.

    Args:
        model: Trained model.
        city: City name.
        building_type: Type of building.
        square_meters: Apartment size.
        rooms: Number of rooms.
        floor: Floor number.
        floor_count: Total floors in building.
        build_year: Year building was constructed.
        centre_distance: Distance from city centre in km.
        poi_count: Number of POIs nearby.
        ownership: Ownership type.
        condition: Apartment condition.
        has_parking: Has parking space.
        has_balcony: Has balcony.
        has_elevator: Has elevator.
        has_security: Has security.
        has_storage: Has storage room.
        **poi_distances: POI distance values.

    Returns:
        Dictionary with prediction and metadata.
    """
    # Default POI distances if not provided
    default_poi_distances = {
        "schoolDistance": 0.5,
        "clinicDistance": 0.8,
        "postOfficeDistance": 0.4,
        "kindergartenDistance": 0.6,
        "restaurantDistance": 0.3,
        "collegeDistance": 1.5,
        "pharmacyDistance": 0.4,
    }
    default_poi_distances.update(poi_distances)

    data = {
        "city": city,
        "type": building_type,
        "squareMeters": square_meters,
        "rooms": rooms,
        "floor": floor,
        "floorCount": floor_count,
        "buildYear": build_year,
        "centreDistance": centre_distance,
        "poiCount": poi_count,
        "ownership": ownership,
        "condition": condition,
        "hasParkingSpace": has_parking,
        "hasBalcony": has_balcony,
        "hasElevator": has_elevator,
        "hasSecurity": has_security,
        "hasStorageRoom": has_storage,
        **default_poi_distances,
    }

    prediction = predict(model, data)
    predicted_price = float(prediction[0])

    return {
        "predicted_price": predicted_price,
        "predicted_price_per_m2": predicted_price / square_meters,
        "input": data,
    }


def get_feature_importance(model: Any, top_n: int = 15) -> pd.DataFrame:
    """Get feature importance from trained model.

    Args:
        model: Trained sklearn Pipeline.
        top_n: Number of top features to return.

    Returns:
        DataFrame with feature importances.
    """
    # Extract model from pipeline
    if hasattr(model, "named_steps"):
        regressor = model.named_steps.get("model")
        preprocessor = model.named_steps.get("preprocessor")
    else:
        regressor = model
        preprocessor = None

    # Get feature names
    if preprocessor is not None:
        try:
            feature_names = list(preprocessor.get_feature_names_out())
        except Exception:
            feature_names = [f"feature_{i}" for i in range(100)]
    else:
        feature_names = [f"feature_{i}" for i in range(100)]

    # Get importance values
    if hasattr(regressor, "feature_importances_"):
        importances = regressor.feature_importances_
    elif hasattr(regressor, "coef_"):
        importances = np.abs(regressor.coef_)
    else:
        return pd.DataFrame({"feature": [], "importance": []})

    # Create DataFrame
    n_features = min(len(feature_names), len(importances))
    importance_df = pd.DataFrame(
        {
            "feature": feature_names[:n_features],
            "importance": importances[:n_features],
        }
    )

    # Sort and return top N
    importance_df = importance_df.sort_values("importance", ascending=False)
    return importance_df.head(top_n).reset_index(drop=True)
