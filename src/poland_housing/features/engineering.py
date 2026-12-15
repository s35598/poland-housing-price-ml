"""Feature engineering for the housing price prediction model."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from poland_housing.config import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional features from raw data.

    Args:
        df: Raw apartment data.

    Returns:
        DataFrame with additional engineered features.
    """
    df = df.copy()

    # Price per square meter (if price exists, for training data)
    if "price" in df.columns:
        df["pricePerMeter"] = df["price"] / df["squareMeters"]

    # Age of the building
    current_year = 2024
    df["buildingAge"] = current_year - df["buildYear"]

    # Floor ratio (how high in the building)
    df["floorRatio"] = df["floor"] / df["floorCount"].replace(0, 1)

    # Total POI accessibility score (inverse of average distance)
    poi_distance_cols = [
        "schoolDistance",
        "clinicDistance",
        "postOfficeDistance",
        "kindergartenDistance",
        "restaurantDistance",
        "collegeDistance",
        "pharmacyDistance",
    ]
    existing_poi_cols = [col for col in poi_distance_cols if col in df.columns]
    if existing_poi_cols:
        df["avgPoiDistance"] = df[existing_poi_cols].mean(axis=1)
        df["poiAccessibilityScore"] = 1 / (1 + df["avgPoiDistance"])

    # Room density (rooms per square meter)
    df["roomDensity"] = df["rooms"] / df["squareMeters"]

    # Amenity count
    amenity_cols = [col for col in BINARY_FEATURES if col in df.columns]
    df["amenityCount"] = df[amenity_cols].sum(axis=1)

    # Is new construction
    df["isNewConstruction"] = (df["buildYear"] >= 2020).astype(int)

    # City premium category (based on average prices)
    premium_cities = ["Warszawa", "Krakow", "Gdansk", "Wroclaw"]
    df["isPremiumCity"] = df["city"].isin(premium_cities).astype(int)

    # Size category
    df["sizeCategory"] = pd.cut(
        df["squareMeters"],
        bins=[0, 35, 50, 75, 100, float("inf")],
        labels=["studio", "small", "medium", "large", "xlarge"],
    )

    return df


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    binary_features: list[str] | None = None,
) -> ColumnTransformer:
    """Build a sklearn ColumnTransformer for preprocessing.

    Args:
        numeric_features: List of numeric feature names. Uses defaults if None.
        categorical_features: List of categorical feature names. Uses defaults if None.
        binary_features: List of binary feature names. Uses defaults if None.

    Returns:
        ColumnTransformer for preprocessing pipeline.
    """
    if numeric_features is None:
        numeric_features = NUMERIC_FEATURES.copy()
        # Add engineered numeric features
        numeric_features.extend(
            [
                "buildingAge",
                "floorRatio",
                "avgPoiDistance",
                "poiAccessibilityScore",
                "roomDensity",
                "amenityCount",
            ]
        )

    if categorical_features is None:
        categorical_features = CATEGORICAL_FEATURES.copy()
        categorical_features.append("sizeCategory")

    if binary_features is None:
        binary_features = BINARY_FEATURES.copy()
        binary_features.extend(["isNewConstruction", "isPremiumCity"])

    # Remove any features that might not exist
    numeric_features = [f for f in numeric_features if f not in ["pricePerMeter"]]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
            ("bin", "passthrough", binary_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor


def get_feature_names(
    preprocessor: ColumnTransformer,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    binary_features: list[str] | None = None,
) -> list[str]:
    """Get feature names from fitted preprocessor.

    Args:
        preprocessor: Fitted ColumnTransformer.
        numeric_features: List of numeric features.
        categorical_features: List of categorical features.
        binary_features: List of binary features.

    Returns:
        List of feature names after transformation.
    """
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        # Fallback if get_feature_names_out fails
        feature_names: list[str] = []

        if numeric_features:
            feature_names.extend(numeric_features)

        if categorical_features:
            cat_transformer = preprocessor.named_transformers_.get("cat")
            if cat_transformer and hasattr(cat_transformer, "get_feature_names_out"):
                cat_names = cat_transformer.get_feature_names_out(categorical_features)
                feature_names.extend(cat_names)

        if binary_features:
            feature_names.extend(binary_features)

        return feature_names


def prepare_training_data(
    df: pd.DataFrame,
    target_col: str = "price",
) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare data for training.

    Args:
        df: DataFrame with features and target.
        target_col: Name of the target column.

    Returns:
        Tuple of (features DataFrame, target Series).
    """
    df = create_features(df)

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in data")

    y = df[target_col]
    X = df.drop(columns=[target_col, "pricePerMeter"], errors="ignore")

    # Remove non-feature columns
    cols_to_drop = ["latitude", "longitude"]
    X = X.drop(columns=[c for c in cols_to_drop if c in X.columns])

    return X, y
