"""Data loading utilities."""

from pathlib import Path

import pandas as pd

from poland_housing.config import get_settings


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the main dataset.

    Args:
        path: Path to the CSV file. If None, uses the default from settings.

    Returns:
        DataFrame with apartment data.
    """
    if path is None:
        settings = get_settings()
        path = settings.raw_data_path

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found at {path}. Run 'make data' to generate the dataset."
        )

    df = pd.read_csv(path)
    return _process_dtypes(df)


def load_sample_data() -> pd.DataFrame:
    """Load the sample dataset for testing.

    Returns:
        DataFrame with sample apartment data.
    """
    settings = get_settings()
    return load_data(settings.sample_data_path)


def load_processed_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load processed dataset.

    Args:
        path: Path to the processed CSV file.

    Returns:
        DataFrame with processed apartment data.
    """
    if path is None:
        settings = get_settings()
        path = settings.processed_data_path

    return pd.read_csv(path)


def _process_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure correct data types after loading."""
    bool_columns = [
        "hasParkingSpace",
        "hasBalcony",
        "hasElevator",
        "hasSecurity",
        "hasStorageRoom",
    ]

    for col in bool_columns:
        if col in df.columns:
            df[col] = df[col].astype(bool)

    return df
