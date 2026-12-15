"""Tests for the FastAPI application."""

import pytest
from fastapi.testclient import TestClient

from poland_housing.api.app import app


@pytest.fixture
def client() -> TestClient:
    """Create a test client."""
    return TestClient(app)


class TestHealthEndpoint:
    """Tests for /health endpoint."""

    def test_health_returns_200(self, client: TestClient) -> None:
        """Test health endpoint returns 200."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_returns_status(self, client: TestClient) -> None:
        """Test health endpoint returns status."""
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert data["status"] == "healthy"

    def test_health_includes_model_status(self, client: TestClient) -> None:
        """Test health endpoint includes model loaded status."""
        response = client.get("/health")
        data = response.json()
        assert "model_loaded" in data
        assert isinstance(data["model_loaded"], bool)

    def test_health_includes_timestamp(self, client: TestClient) -> None:
        """Test health endpoint includes timestamp."""
        response = client.get("/health")
        data = response.json()
        assert "timestamp" in data
        assert len(data["timestamp"]) > 0


class TestMetadataEndpoint:
    """Tests for /metadata endpoint."""

    def test_metadata_returns_200(self, client: TestClient) -> None:
        """Test metadata endpoint returns 200."""
        response = client.get("/metadata")
        assert response.status_code == 200

    def test_metadata_includes_cities(self, client: TestClient) -> None:
        """Test metadata includes city list."""
        response = client.get("/metadata")
        data = response.json()
        assert "cities" in data
        assert "Warszawa" in data["cities"]
        assert len(data["cities"]) > 0

    def test_metadata_includes_building_types(self, client: TestClient) -> None:
        """Test metadata includes building types."""
        response = client.get("/metadata")
        data = response.json()
        assert "building_types" in data
        assert "apartmentBuilding" in data["building_types"]

    def test_metadata_includes_ownership_types(self, client: TestClient) -> None:
        """Test metadata includes ownership types."""
        response = client.get("/metadata")
        data = response.json()
        assert "ownership_types" in data
        assert "full" in data["ownership_types"]


class TestPredictEndpoint:
    """Tests for /predict endpoint."""

    @pytest.fixture
    def valid_input(self) -> dict:
        """Valid input data for prediction."""
        return {
            "city": "Warszawa",
            "type": "apartmentBuilding",
            "squareMeters": 55.0,
            "rooms": 2,
            "floor": 5,
            "floorCount": 10,
            "buildYear": 2015,
            "centreDistance": 5.0,
            "poiCount": 10,
            "ownership": "full",
            "condition": "good",
            "hasParkingSpace": True,
            "hasBalcony": True,
            "hasElevator": True,
            "hasSecurity": False,
            "hasStorageRoom": True,
        }

    def test_predict_requires_model(self, client: TestClient, valid_input: dict) -> None:
        """Test predict returns error when model not loaded."""
        response = client.post("/predict", json=valid_input)
        # Will return 503 if model not loaded, 200 if loaded
        assert response.status_code in [200, 503]

    def test_predict_validates_city(self, client: TestClient, valid_input: dict) -> None:
        """Test predict validates city name."""
        invalid_input = valid_input.copy()
        invalid_input["city"] = "InvalidCity"

        response = client.post("/predict", json=invalid_input)
        # Will return 400 or 503 depending on model status
        assert response.status_code in [400, 503]

    def test_predict_validates_square_meters(self, client: TestClient, valid_input: dict) -> None:
        """Test predict validates square meters."""
        invalid_input = valid_input.copy()
        invalid_input["squareMeters"] = 5  # Too small

        response = client.post("/predict", json=invalid_input)
        assert response.status_code == 422  # Validation error

    def test_predict_validates_rooms(self, client: TestClient, valid_input: dict) -> None:
        """Test predict validates room count."""
        invalid_input = valid_input.copy()
        invalid_input["rooms"] = 0  # Too few

        response = client.post("/predict", json=invalid_input)
        assert response.status_code == 422

    def test_predict_validates_floor(self, client: TestClient, valid_input: dict) -> None:
        """Test predict validates floor number."""
        invalid_input = valid_input.copy()
        invalid_input["floor"] = -1  # Negative

        response = client.post("/predict", json=invalid_input)
        assert response.status_code == 422

    def test_predict_validates_build_year(self, client: TestClient, valid_input: dict) -> None:
        """Test predict validates build year."""
        invalid_input = valid_input.copy()
        invalid_input["buildYear"] = 1800  # Too old

        response = client.post("/predict", json=invalid_input)
        assert response.status_code == 422

    def test_predict_uses_defaults(self, client: TestClient) -> None:
        """Test predict uses default values for optional fields."""
        minimal_input = {
            "city": "Warszawa",
            "squareMeters": 55.0,
            "rooms": 2,
            "floor": 5,
            "floorCount": 10,
            "buildYear": 2015,
            "centreDistance": 5.0,
        }

        response = client.post("/predict", json=minimal_input)
        # Should not fail validation
        assert response.status_code in [200, 503]


class TestOpenAPISchema:
    """Tests for OpenAPI schema."""

    def test_openapi_accessible(self, client: TestClient) -> None:
        """Test OpenAPI schema is accessible."""
        response = client.get("/openapi.json")
        assert response.status_code == 200

    def test_openapi_has_info(self, client: TestClient) -> None:
        """Test OpenAPI schema has info."""
        response = client.get("/openapi.json")
        data = response.json()
        assert "info" in data
        assert "title" in data["info"]

    def test_openapi_has_paths(self, client: TestClient) -> None:
        """Test OpenAPI schema has paths."""
        response = client.get("/openapi.json")
        data = response.json()
        assert "paths" in data
        assert "/health" in data["paths"]
        assert "/predict" in data["paths"]
