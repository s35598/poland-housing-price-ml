"""Tests for feature engineering."""

import pandas as pd
import pytest

from poland_housing.features.engineering import (
    build_preprocessor,
    create_features,
    prepare_training_data,
)


@pytest.fixture
def sample_apartment_data() -> pd.DataFrame:
    """Create sample apartment data for testing."""
    return pd.DataFrame(
        {
            "city": ["Warszawa", "Krakow", "Gdansk"],
            "type": ["apartmentBuilding", "blockOfFlats", "tenement"],
            "squareMeters": [55.0, 45.0, 70.0],
            "rooms": [2, 1, 3],
            "floor": [3, 5, 2],
            "floorCount": [10, 8, 5],
            "buildYear": [2015, 1990, 2020],
            "centreDistance": [5.0, 3.0, 8.0],
            "poiCount": [10, 15, 5],
            "schoolDistance": [0.5, 0.3, 1.0],
            "clinicDistance": [0.8, 0.5, 1.2],
            "postOfficeDistance": [0.4, 0.2, 0.8],
            "kindergartenDistance": [0.6, 0.4, 0.9],
            "restaurantDistance": [0.3, 0.1, 0.5],
            "collegeDistance": [1.5, 0.8, 2.0],
            "pharmacyDistance": [0.4, 0.2, 0.7],
            "ownership": ["full", "cooperative", "full"],
            "condition": ["good", "low", "premium"],
            "hasParkingSpace": [True, False, True],
            "hasBalcony": [True, True, False],
            "hasElevator": [True, True, False],
            "hasSecurity": [False, False, True],
            "hasStorageRoom": [True, False, True],
            "price": [850000, 450000, 1200000],
        }
    )


class TestCreateFeatures:
    """Tests for create_features function."""

    def test_creates_building_age(self, sample_apartment_data: pd.DataFrame) -> None:
        """Test that building age is calculated correctly."""
        result = create_features(sample_apartment_data)
        assert "buildingAge" in result.columns
        # For 2015 building, age should be 9 (assuming current year is 2024)
        expected_age = 2024 - 2015
        assert result.loc[0, "buildingAge"] == expected_age

    def test_creates_floor_ratio(self, sample_apartment_data: pd.DataFrame) -> None:
        """Test that floor ratio is calculated correctly."""
        result = create_features(sample_apartment_data)
        assert "floorRatio" in result.columns
        # First row: floor 3 / 10 floors = 0.3
        assert result.loc[0, "floorRatio"] == pytest.approx(0.3)

    def test_creates_poi_accessibility_score(self, sample_apartment_data: pd.DataFrame) -> None:
        """Test that POI accessibility score is created."""
        result = create_features(sample_apartment_data)
        assert "avgPoiDistance" in result.columns
        assert "poiAccessibilityScore" in result.columns
        # Score should be between 0 and 1
        assert all(result["poiAccessibilityScore"] > 0)
        assert all(result["poiAccessibilityScore"] <= 1)

    def test_creates_room_density(self, sample_apartment_data: pd.DataFrame) -> None:
        """Test that room density is calculated."""
        result = create_features(sample_apartment_data)
        assert "roomDensity" in result.columns
        # First row: 2 rooms / 55 m² ≈ 0.036
        assert result.loc[0, "roomDensity"] == pytest.approx(2 / 55)

    def test_creates_amenity_count(self, sample_apartment_data: pd.DataFrame) -> None:
        """Test that amenity count is calculated."""
        result = create_features(sample_apartment_data)
        assert "amenityCount" in result.columns
        # First row: parking, balcony, elevator, storage = 4 amenities
        assert result.loc[0, "amenityCount"] == 4

    def test_creates_is_new_construction(self, sample_apartment_data: pd.DataFrame) -> None:
        """Test that new construction flag is created."""
        result = create_features(sample_apartment_data)
        assert "isNewConstruction" in result.columns
        # 2020 should be new, 2015 and 1990 should not
        assert result.loc[2, "isNewConstruction"] == 1
        assert result.loc[0, "isNewConstruction"] == 0
        assert result.loc[1, "isNewConstruction"] == 0

    def test_creates_premium_city_flag(self, sample_apartment_data: pd.DataFrame) -> None:
        """Test that premium city flag is created."""
        result = create_features(sample_apartment_data)
        assert "isPremiumCity" in result.columns
        # Warszawa, Krakow, Gdansk are all premium cities
        assert all(result["isPremiumCity"] == 1)

    def test_creates_size_category(self, sample_apartment_data: pd.DataFrame) -> None:
        """Test that size category is created."""
        result = create_features(sample_apartment_data)
        assert "sizeCategory" in result.columns
        # 55m² is medium, 45m² is small, 70m² is medium
        assert result.loc[0, "sizeCategory"] == "medium"
        assert result.loc[1, "sizeCategory"] == "small"
        assert result.loc[2, "sizeCategory"] == "medium"


class TestBuildPreprocessor:
    """Tests for build_preprocessor function."""

    def test_creates_column_transformer(self) -> None:
        """Test that a ColumnTransformer is created."""
        from sklearn.compose import ColumnTransformer

        preprocessor = build_preprocessor()
        assert isinstance(preprocessor, ColumnTransformer)

    def test_has_expected_transformers(self) -> None:
        """Test that preprocessor has expected transformers."""
        preprocessor = build_preprocessor()
        transformer_names = [name for name, _, _ in preprocessor.transformers]
        assert "num" in transformer_names
        assert "cat" in transformer_names
        assert "bin" in transformer_names

    def test_fits_on_data(self, sample_apartment_data: pd.DataFrame) -> None:
        """Test that preprocessor can fit on data."""
        df = create_features(sample_apartment_data)
        preprocessor = build_preprocessor()
        # Should not raise
        preprocessor.fit(df)

    def test_transforms_data(self, sample_apartment_data: pd.DataFrame) -> None:
        """Test that preprocessor can transform data."""
        df = create_features(sample_apartment_data)
        preprocessor = build_preprocessor()
        preprocessor.fit(df)
        result = preprocessor.transform(df)
        assert result.shape[0] == len(df)
        assert result.shape[1] > 0


class TestPrepareTrainingData:
    """Tests for prepare_training_data function."""

    def test_returns_features_and_target(self, sample_apartment_data: pd.DataFrame) -> None:
        """Test that function returns X and y."""
        X, y = prepare_training_data(sample_apartment_data)
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert len(X) == len(y)

    def test_excludes_target_from_features(self, sample_apartment_data: pd.DataFrame) -> None:
        """Test that target column is not in features."""
        X, y = prepare_training_data(sample_apartment_data)
        assert "price" not in X.columns

    def test_excludes_lat_lon(self, sample_apartment_data: pd.DataFrame) -> None:
        """Test that latitude and longitude are excluded."""
        # Add lat/lon to test data
        sample_apartment_data["latitude"] = [52.23, 50.06, 54.35]
        sample_apartment_data["longitude"] = [21.01, 19.95, 18.65]

        X, y = prepare_training_data(sample_apartment_data)
        assert "latitude" not in X.columns
        assert "longitude" not in X.columns

    def test_raises_on_missing_target(self, sample_apartment_data: pd.DataFrame) -> None:
        """Test that error is raised if target column is missing."""
        df_no_target = sample_apartment_data.drop(columns=["price"])
        with pytest.raises(ValueError, match="Target column"):
            prepare_training_data(df_no_target)
