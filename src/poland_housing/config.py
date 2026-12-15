"""Configuration management for the Poland Housing project."""

import os
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict
from pydantic_settings import BaseSettings


def _get_project_root() -> Path:
    """Find the project root directory."""
    # Try to find root by looking for pyproject.toml
    current = Path(__file__).resolve().parent
    for _ in range(5):
        if (current / "pyproject.toml").exists():
            return current
        current = current.parent

    # Fall back to CWD if pyproject.toml not found
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").exists():
        return cwd

    # Last resort: use parent of src
    return Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = ConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths - computed dynamically
    @property
    def project_root(self) -> Path:
        return _get_project_root()

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def models_dir(self) -> Path:
        return self.project_root / "models"

    # Data settings - computed dynamically
    @property
    def raw_data_path(self) -> Path:
        return self.data_dir / "raw" / "apartments.csv"

    @property
    def processed_data_path(self) -> Path:
        return self.data_dir / "processed" / "apartments_processed.csv"

    @property
    def sample_data_path(self) -> Path:
        return self.data_dir / "sample" / "apartments_sample.csv"

    # Model settings - computed dynamically
    @property
    def model_path(self) -> Path:
        return self.models_dir / "model.joblib"

    @property
    def preprocessor_path(self) -> Path:
        return self.models_dir / "preprocessor.joblib"
    model_type: Literal["lightgbm", "xgboost", "random_forest", "linear"] = "lightgbm"

    # Training settings
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5

    # MLflow settings
    mlflow_tracking_uri: str = "mlruns"
    mlflow_experiment_name: str = "poland_housing_prices"

    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_debug: bool = False

    # Streamlit settings
    streamlit_port: int = 8501


def get_settings() -> Settings:
    """Get application settings."""
    return Settings()


# Feature configuration
NUMERIC_FEATURES = [
    "squareMeters",
    "rooms",
    "floor",
    "floorCount",
    "buildYear",
    "centreDistance",
    "poiCount",
    "schoolDistance",
    "clinicDistance",
    "postOfficeDistance",
    "kindergartenDistance",
    "restaurantDistance",
    "collegeDistance",
    "pharmacyDistance",
]

CATEGORICAL_FEATURES = [
    "city",
    "type",
    "ownership",
    "condition",
]

BINARY_FEATURES = [
    "hasParkingSpace",
    "hasBalcony",
    "hasElevator",
    "hasSecurity",
    "hasStorageRoom",
]

TARGET = "price"

# City information for synthetic data generation
POLISH_CITIES = {
    "Warszawa": {"population": 1_793_579, "avg_price_sqm": 16_000, "lat": 52.2297, "lon": 21.0122},
    "Krakow": {"population": 779_115, "avg_price_sqm": 14_500, "lat": 50.0647, "lon": 19.9450},
    "Wroclaw": {"population": 672_929, "avg_price_sqm": 12_500, "lat": 51.1079, "lon": 17.0385},
    "Lodz": {"population": 672_185, "avg_price_sqm": 8_500, "lat": 51.7592, "lon": 19.4560},
    "Poznan": {"population": 534_813, "avg_price_sqm": 11_500, "lat": 52.4064, "lon": 16.9252},
    "Gdansk": {"population": 470_907, "avg_price_sqm": 13_500, "lat": 54.3520, "lon": 18.6466},
    "Szczecin": {"population": 401_907, "avg_price_sqm": 9_000, "lat": 53.4285, "lon": 14.5528},
    "Bydgoszcz": {"population": 348_190, "avg_price_sqm": 7_500, "lat": 53.1235, "lon": 18.0084},
    "Lublin": {"population": 339_784, "avg_price_sqm": 9_500, "lat": 51.2465, "lon": 22.5684},
    "Katowice": {"population": 292_774, "avg_price_sqm": 8_000, "lat": 50.2649, "lon": 19.0238},
    "Bialystok": {"population": 297_288, "avg_price_sqm": 8_500, "lat": 53.1325, "lon": 23.1688},
    "Czestochowa": {"population": 217_179, "avg_price_sqm": 6_500, "lat": 50.8118, "lon": 19.1203},
}

BUILDING_TYPES = ["apartmentBuilding", "blockOfFlats", "tenement", "skyscraper", "house"]
OWNERSHIP_TYPES = ["cooperative", "full", "share"]
CONDITION_TYPES = ["premium", "good", "low", "developer"]
