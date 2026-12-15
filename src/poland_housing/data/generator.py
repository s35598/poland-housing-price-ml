"""Synthetic dataset generator for Polish apartment prices.

This module generates realistic synthetic data based on actual Polish real estate
market statistics. The generated data mirrors patterns found in real datasets
from sources like Otodom.pl and official Polish Real Estate Price Register (RCN).

IMPORTANT: This is SYNTHETIC data for educational and demonstration purposes.
Real market analysis should use actual transaction data.
"""

import numpy as np
import pandas as pd

from poland_housing.config import (
    BINARY_FEATURES,
    BUILDING_TYPES,
    CONDITION_TYPES,
    NUMERIC_FEATURES,
    OWNERSHIP_TYPES,
    POLISH_CITIES,
)


def generate_synthetic_dataset(
    n_samples: int = 25000,
    random_state: int = 42,
    warsaw_ratio: float = 0.35,
) -> pd.DataFrame:
    """Generate a synthetic dataset of Polish apartment listings.

    The generator creates realistic data by:
    1. Using actual average prices per m² from Polish market data
    2. Applying realistic correlations (e.g., price vs distance to centre)
    3. Adding appropriate noise and variation
    4. Maintaining realistic feature distributions

    Args:
        n_samples: Number of samples to generate.
        random_state: Random seed for reproducibility.
        warsaw_ratio: Proportion of samples from Warsaw (default 35%).

    Returns:
        DataFrame with apartment listing features and prices.
    """
    rng = np.random.default_rng(random_state)

    # Calculate city sample sizes (Warsaw gets higher weight)
    cities = list(POLISH_CITIES.keys())
    city_weights = np.array([POLISH_CITIES[c]["population"] for c in cities])
    city_weights = city_weights / city_weights.sum()

    # Adjust for Warsaw focus
    warsaw_idx = cities.index("Warszawa")
    city_weights = city_weights * (1 - warsaw_ratio) / (1 - city_weights[warsaw_idx])
    city_weights[warsaw_idx] = warsaw_ratio

    city_samples = rng.choice(cities, size=n_samples, p=city_weights)

    # Initialize data storage
    data: dict[str, list] = {col: [] for col in _get_all_columns()}

    for i in range(n_samples):
        city = city_samples[i]
        city_info = POLISH_CITIES[city]
        record = _generate_apartment(city, city_info, rng)
        for key, value in record.items():
            data[key].append(value)

    df = pd.DataFrame(data)

    # Add derived features
    df["pricePerMeter"] = df["price"] / df["squareMeters"]

    # Ensure data types
    df = _set_dtypes(df)

    return df


def _get_all_columns() -> list[str]:
    """Get all column names for the dataset."""
    return (
        ["city", "type", "ownership", "condition"]
        + NUMERIC_FEATURES
        + BINARY_FEATURES
        + ["latitude", "longitude", "price"]
    )


def _generate_apartment(
    city: str,
    city_info: dict,
    rng: np.random.Generator,
) -> dict:
    """Generate a single apartment record."""
    # Base price per m² for the city with some variation
    base_price_sqm = city_info["avg_price_sqm"]

    # Building type affects price
    building_type = rng.choice(
        BUILDING_TYPES,
        p=[0.35, 0.30, 0.15, 0.05, 0.15],
    )
    type_multiplier = {
        "apartmentBuilding": 1.1,
        "blockOfFlats": 0.95,
        "tenement": 1.0,
        "skyscraper": 1.2,
        "house": 1.15,
    }[building_type]

    # Apartment size (realistic distribution)
    # Smaller apartments are more common
    size_category = rng.choice(["small", "medium", "large"], p=[0.4, 0.45, 0.15])
    if size_category == "small":
        square_meters = rng.uniform(25, 45)
    elif size_category == "medium":
        square_meters = rng.uniform(45, 75)
    else:
        square_meters = rng.uniform(75, 150)

    # Rooms based on size
    if square_meters < 35:
        rooms = rng.choice([1, 2], p=[0.7, 0.3])
    elif square_meters < 50:
        rooms = rng.choice([1, 2, 3], p=[0.2, 0.6, 0.2])
    elif square_meters < 75:
        rooms = rng.choice([2, 3, 4], p=[0.3, 0.5, 0.2])
    else:
        rooms = rng.choice([3, 4, 5, 6], p=[0.3, 0.4, 0.2, 0.1])

    # Floor information
    floor_count = int(
        rng.choice([4, 5, 6, 8, 10, 12, 15, 20], p=[0.2, 0.2, 0.15, 0.15, 0.1, 0.1, 0.05, 0.05])
    )
    if building_type == "house":
        floor_count = rng.choice([1, 2, 3], p=[0.3, 0.5, 0.2])
        floor = rng.integers(0, floor_count + 1)
    else:
        floor = rng.integers(0, floor_count + 1)

    # Build year (affects price)
    build_year = int(
        rng.choice(
            [1960, 1970, 1980, 1990, 2000, 2010, 2015, 2020, 2023],
            p=[0.05, 0.1, 0.15, 0.1, 0.1, 0.15, 0.15, 0.15, 0.05],
        )
        + rng.integers(-3, 4)
    )
    build_year = max(1920, min(2024, build_year))

    # Year multiplier (newer = more expensive)
    year_multiplier = 0.85 + 0.15 * (build_year - 1960) / (2024 - 1960)

    # Distance to centre (affects price significantly)
    centre_distance = rng.exponential(scale=5.0)
    centre_distance = min(centre_distance, 25.0)  # Cap at 25 km
    distance_multiplier = 1.0 - 0.015 * centre_distance  # ~1.5% drop per km

    # POI counts and distances
    poi_count = int(rng.poisson(lam=8) + rng.integers(0, 5))
    poi_count = min(poi_count, 25)

    # POI distances (closer to centre = more POIs nearby)
    base_poi_distance = 0.5 + centre_distance * 0.1
    school_distance = max(0.1, rng.exponential(base_poi_distance))
    clinic_distance = max(0.1, rng.exponential(base_poi_distance * 1.2))
    post_office_distance = max(0.1, rng.exponential(base_poi_distance * 0.8))
    kindergarten_distance = max(0.1, rng.exponential(base_poi_distance))
    restaurant_distance = max(0.1, rng.exponential(base_poi_distance * 0.5))
    college_distance = max(0.1, rng.exponential(base_poi_distance * 2))
    pharmacy_distance = max(0.1, rng.exponential(base_poi_distance * 0.7))

    # Ownership and condition
    ownership = rng.choice(OWNERSHIP_TYPES, p=[0.25, 0.65, 0.10])
    condition = rng.choice(CONDITION_TYPES, p=[0.15, 0.50, 0.15, 0.20])

    ownership_multiplier = {"cooperative": 0.95, "full": 1.0, "share": 0.85}[ownership]
    condition_multiplier = {"premium": 1.2, "good": 1.0, "low": 0.75, "developer": 1.1}[condition]

    # Binary features
    has_parking = rng.random() < (0.4 if floor_count > 6 else 0.25)
    has_balcony = rng.random() < 0.7
    has_elevator = floor_count > 4 or (floor_count > 2 and rng.random() < 0.3)
    has_security = rng.random() < (
        0.3 if building_type in ["apartmentBuilding", "skyscraper"] else 0.1
    )
    has_storage = rng.random() < 0.5

    # Feature multipliers for binary features
    feature_premium = (
        0.03 * has_parking
        + 0.02 * has_balcony
        + 0.02 * has_elevator
        + 0.02 * has_security
        + 0.01 * has_storage
    )

    # Calculate final price per m²
    price_per_sqm = (
        base_price_sqm
        * type_multiplier
        * year_multiplier
        * distance_multiplier
        * ownership_multiplier
        * condition_multiplier
        * (1 + feature_premium)
    )

    # Add random noise (±15%)
    price_per_sqm *= 1 + rng.normal(0, 0.08)
    price_per_sqm = max(price_per_sqm, base_price_sqm * 0.4)  # Floor at 40% of base

    # Total price
    price = price_per_sqm * square_meters

    # Coordinates (slight variation around city center)
    lat = city_info["lat"] + rng.normal(0, 0.05) * (1 + centre_distance * 0.1)
    lon = city_info["lon"] + rng.normal(0, 0.05) * (1 + centre_distance * 0.1)

    return {
        "city": city,
        "type": building_type,
        "squareMeters": round(square_meters, 2),
        "rooms": int(rooms),
        "floor": int(floor),
        "floorCount": int(floor_count),
        "buildYear": int(build_year),
        "latitude": round(lat, 6),
        "longitude": round(lon, 6),
        "centreDistance": round(centre_distance, 2),
        "poiCount": int(poi_count),
        "schoolDistance": round(school_distance, 3),
        "clinicDistance": round(clinic_distance, 3),
        "postOfficeDistance": round(post_office_distance, 3),
        "kindergartenDistance": round(kindergarten_distance, 3),
        "restaurantDistance": round(restaurant_distance, 3),
        "collegeDistance": round(college_distance, 3),
        "pharmacyDistance": round(pharmacy_distance, 3),
        "ownership": ownership,
        "condition": condition,
        "hasParkingSpace": has_parking,
        "hasBalcony": has_balcony,
        "hasElevator": has_elevator,
        "hasSecurity": has_security,
        "hasStorageRoom": has_storage,
        "price": round(price, 0),
    }


def _set_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Set appropriate data types for all columns."""
    int_columns = ["rooms", "floor", "floorCount", "buildYear", "poiCount", "price"]
    for col in int_columns:
        if col in df.columns:
            df[col] = df[col].astype(int)

    bool_columns = BINARY_FEATURES
    for col in bool_columns:
        if col in df.columns:
            df[col] = df[col].astype(bool)

    return df


def save_dataset(df: pd.DataFrame, path: str) -> None:
    """Save dataset to CSV."""
    df.to_csv(path, index=False)
    print(f"Dataset saved to {path} ({len(df)} rows)")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    # Generate and save dataset
    output_dir = Path(__file__).parent.parent.parent.parent / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 25000

    print(f"Generating {n_samples} synthetic apartment listings...")
    df = generate_synthetic_dataset(n_samples=n_samples)

    output_path = output_dir / "apartments.csv"
    save_dataset(df, str(output_path))

    # Also create a small sample for testing
    sample_dir = Path(__file__).parent.parent.parent.parent / "data" / "sample"
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample = df.sample(n=500, random_state=42)
    save_dataset(sample, str(sample_dir / "apartments_sample.csv"))

    print("\nDataset statistics:")
    print(f"  Total samples: {len(df)}")
    print(f"  Cities: {df['city'].nunique()}")
    print(f"  Price range: {df['price'].min():,.0f} - {df['price'].max():,.0f} PLN")
    print(f"  Median price: {df['price'].median():,.0f} PLN")
    print(
        f"  Warsaw samples: {len(df[df['city'] == 'Warszawa'])} ({len(df[df['city'] == 'Warszawa']) / len(df) * 100:.1f}%)"
    )
