"""Tests for model training."""

import numpy as np
import pandas as pd
import pytest

from poland_housing.models.train import calculate_metrics, get_model, train_model


@pytest.fixture
def sample_training_data() -> pd.DataFrame:
    """Create sample data for training tests."""
    np.random.seed(42)
    n = 100

    return pd.DataFrame(
        {
            "city": np.random.choice(["Warszawa", "Krakow", "Gdansk"], n),
            "type": np.random.choice(["apartmentBuilding", "blockOfFlats"], n),
            "squareMeters": np.random.uniform(30, 100, n),
            "rooms": np.random.randint(1, 5, n),
            "floor": np.random.randint(0, 10, n),
            "floorCount": np.random.randint(5, 15, n),
            "buildYear": np.random.randint(1980, 2024, n),
            "centreDistance": np.random.uniform(0, 15, n),
            "poiCount": np.random.randint(0, 20, n),
            "schoolDistance": np.random.uniform(0.1, 2, n),
            "clinicDistance": np.random.uniform(0.1, 2, n),
            "postOfficeDistance": np.random.uniform(0.1, 2, n),
            "kindergartenDistance": np.random.uniform(0.1, 2, n),
            "restaurantDistance": np.random.uniform(0.1, 2, n),
            "collegeDistance": np.random.uniform(0.1, 3, n),
            "pharmacyDistance": np.random.uniform(0.1, 2, n),
            "ownership": np.random.choice(["full", "cooperative", "share"], n),
            "condition": np.random.choice(["good", "premium", "low", "developer"], n),
            "hasParkingSpace": np.random.choice([True, False], n),
            "hasBalcony": np.random.choice([True, False], n),
            "hasElevator": np.random.choice([True, False], n),
            "hasSecurity": np.random.choice([True, False], n),
            "hasStorageRoom": np.random.choice([True, False], n),
            "price": np.random.uniform(300000, 1500000, n),
        }
    )


class TestCalculateMetrics:
    """Tests for calculate_metrics function."""

    def test_returns_all_metrics(self) -> None:
        """Test that all expected metrics are returned."""
        y_true = np.array([100, 200, 300, 400, 500])
        y_pred = np.array([110, 190, 310, 390, 510])

        metrics = calculate_metrics(y_true, y_pred)

        assert "mae" in metrics
        assert "rmse" in metrics
        assert "r2" in metrics
        assert "mape" in metrics

    def test_perfect_prediction(self) -> None:
        """Test metrics for perfect predictions."""
        y_true = np.array([100, 200, 300])
        y_pred = np.array([100, 200, 300])

        metrics = calculate_metrics(y_true, y_pred)

        assert metrics["mae"] == 0
        assert metrics["rmse"] == 0
        assert metrics["r2"] == 1.0
        assert metrics["mape"] == 0

    def test_mae_calculation(self) -> None:
        """Test MAE calculation."""
        y_true = np.array([100, 200, 300])
        y_pred = np.array([110, 210, 310])  # All off by 10

        metrics = calculate_metrics(y_true, y_pred)

        assert metrics["mae"] == pytest.approx(10.0)

    def test_handles_zero_values(self) -> None:
        """Test that MAPE handles zero values gracefully."""
        y_true = np.array([0, 100, 200])  # Contains zero
        y_pred = np.array([10, 110, 210])

        # Should not raise
        metrics = calculate_metrics(y_true, y_pred)
        assert "mape" in metrics


class TestGetModel:
    """Tests for get_model function."""

    def test_returns_lightgbm(self) -> None:
        """Test LightGBM model creation."""
        model = get_model("lightgbm")
        assert model is not None
        assert hasattr(model, "fit")
        assert hasattr(model, "predict")

    def test_returns_xgboost(self) -> None:
        """Test XGBoost model creation."""
        model = get_model("xgboost")
        assert model is not None
        assert hasattr(model, "fit")
        assert hasattr(model, "predict")

    def test_returns_random_forest(self) -> None:
        """Test Random Forest model creation."""
        model = get_model("random_forest")
        assert model is not None
        assert hasattr(model, "fit")
        assert hasattr(model, "predict")

    def test_returns_linear(self) -> None:
        """Test Linear model creation."""
        model = get_model("linear")
        assert model is not None
        assert hasattr(model, "fit")
        assert hasattr(model, "predict")

    def test_raises_on_unknown_type(self) -> None:
        """Test that unknown model type raises error."""
        with pytest.raises(ValueError, match="Unknown model type"):
            get_model("unknown_model")

    def test_accepts_custom_params(self) -> None:
        """Test that custom parameters are passed to model."""
        model = get_model("random_forest", n_estimators=50, max_depth=5)
        assert model.n_estimators == 50
        assert model.max_depth == 5


class TestTrainModel:
    """Tests for train_model function."""

    def test_returns_pipeline_and_results(self, sample_training_data: pd.DataFrame) -> None:
        """Test that training returns pipeline and results."""
        pipeline, results = train_model(
            sample_training_data,
            model_type="linear",
            track_with_mlflow=False,
        )

        assert pipeline is not None
        assert hasattr(pipeline, "predict")
        assert isinstance(results, dict)

    def test_results_contain_metrics(self, sample_training_data: pd.DataFrame) -> None:
        """Test that results contain expected metrics."""
        _, results = train_model(
            sample_training_data,
            model_type="linear",
            track_with_mlflow=False,
        )

        assert "model_type" in results
        assert "train_metrics" in results
        assert "test_metrics" in results
        assert "cv_mae_mean" in results
        assert "cv_mae_std" in results

    def test_pipeline_can_predict(self, sample_training_data: pd.DataFrame) -> None:
        """Test that trained pipeline can make predictions."""
        pipeline, _ = train_model(
            sample_training_data,
            model_type="linear",
            track_with_mlflow=False,
        )

        # Use a few rows for prediction
        from poland_housing.features.engineering import create_features

        X_test = create_features(sample_training_data.head(5))
        X_test = X_test.drop(columns=["price", "pricePerMeter"], errors="ignore")

        predictions = pipeline.predict(X_test)

        assert len(predictions) == 5
        assert all(pred > 0 for pred in predictions)

    @pytest.mark.parametrize("model_type", ["linear", "random_forest"])
    def test_different_model_types(
        self,
        sample_training_data: pd.DataFrame,
        model_type: str,
    ) -> None:
        """Test training with different model types."""
        pipeline, results = train_model(
            sample_training_data,
            model_type=model_type,
            track_with_mlflow=False,
        )

        assert results["model_type"] == model_type
        assert results["test_metrics"]["mae"] > 0
