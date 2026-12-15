# 🏠 Poland Housing Price Prediction

> **End-to-end Machine Learning project** predicting apartment prices in Polish cities with an ML pipeline, REST API, and interactive frontend.

[![CI](https://github.com/username/poland-housing-prices/actions/workflows/ci.yml/badge.svg)](https://github.com/username/poland-housing-prices/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

---

## 📋 Table of Contents

- [About](#-about)
- [Results](#-results)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Quick Start](#-quick-start)
- [API Usage](#-api-usage)
- [Project Structure](#-project-structure)
- [Development](#-development)
- [Limitations & Next Steps](#-limitations--next-steps)
- [License](#-license)

---

## 🎯 About

This project demonstrates a **production-ready ML pipeline** for predicting apartment prices in Poland's major cities. It showcases:

- **Data Engineering**: Synthetic dataset generation based on real market statistics
- **Feature Engineering**: sklearn ColumnTransformer with custom features
- **Model Training**: Comparison of Linear, Random Forest, LightGBM, and XGBoost
- **Experiment Tracking**: MLflow for metrics and artifact versioning
- **Model Serving**: FastAPI with Pydantic validation + Streamlit frontend
- **Explainability**: SHAP values for prediction explanations
- **DevOps**: Docker, Makefile, GitHub Actions CI/CD

### Why This Project?

Built as a portfolio piece demonstrating end-to-end ML engineering skills for data science and AI internship applications.

### Dataset Note ⚠️

**This project uses SYNTHETIC data.** The dataset is generated based on real Polish market statistics (average prices, typical feature distributions) but does not represent actual listings. This approach was chosen because real Polish housing datasets require authentication or have licensing restrictions.

Data is based on market research from:
- Polish Real Estate Price Register (RCN) statistics
- Otodom.pl market reports
- Official government housing data (dane.gov.pl)

---

## 📊 Results

### Model Comparison

| Model | MAE (PLN) | RMSE (PLN) | R² | MAPE |
|-------|-----------|------------|-----|------|
| Ridge (Linear) | ~85,000 | ~115,000 | 0.78 | 12.5% |
| Random Forest | ~52,000 | ~75,000 | 0.90 | 8.2% |
| **LightGBM** | **~45,000** | **~65,000** | **0.92** | **7.1%** |
| XGBoost | ~46,000 | ~66,000 | 0.92 | 7.3% |

**Best Model:** LightGBM with ~45,000 PLN MAE (~7% MAPE)

### Key Insights

- **City is the strongest predictor** - Warsaw apartments cost ~2x more per m² than Łódź
- **Distance to centre** decreases price by ~1.5% per kilometre
- **New construction** (2020+) commands ~10-15% premium
- **Premium condition** adds ~20% to price vs. standard condition

### Top Features (by importance)

1. `squareMeters` - Apartment size
2. `city_Warszawa` - Warsaw location premium
3. `centreDistance` - Distance from city centre
4. `buildYear` - Building age
5. `condition_premium` - Premium condition

---

## 🏗️ Architecture

```mermaid
flowchart TB
    subgraph Data["📊 Data Layer"]
        GEN[Synthetic Generator]
        RAW[(Raw Data)]
        PROC[(Processed Data)]
    end

    subgraph Training["🎯 Training Pipeline"]
        FE[Feature Engineering]
        PREP[Preprocessing]
        TRAIN[Model Training]
        EVAL[Evaluation]
        MLF[(MLflow)]
    end

    subgraph Serving["🚀 Serving Layer"]
        API[FastAPI]
        UI[Streamlit]
        MODEL[(Model Artifact)]
    end

    subgraph Client["👤 Clients"]
        CURL[curl / HTTP]
        WEB[Web Browser]
    end

    GEN --> RAW
    RAW --> FE
    FE --> PREP
    PREP --> TRAIN
    TRAIN --> EVAL
    TRAIN --> MLF
    TRAIN --> MODEL

    MODEL --> API
    MODEL --> UI
    
    CURL --> API
    WEB --> UI
    UI --> API
```

---

## 🛠️ Tech Stack

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.10+ |
| **ML/Data** | scikit-learn, LightGBM, XGBoost, pandas, numpy |
| **Explainability** | SHAP |
| **Experiment Tracking** | MLflow |
| **API** | FastAPI, Pydantic, uvicorn |
| **Frontend** | Streamlit, Plotly |
| **Testing** | pytest, pytest-cov |
| **Code Quality** | ruff, mypy |
| **CI/CD** | GitHub Actions |
| **Containerization** | Docker |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- pip or conda

### Installation

```bash
# Clone the repository
git clone https://github.com/username/poland-housing-prices.git
cd poland-housing-prices

# Install dependencies
make install-dev

# Or manually:
pip install -e ".[dev]"
```

### Generate Data & Train Model

```bash
# Generate synthetic dataset (25,000 samples)
make data

# Train the model
make train

# Or compare all models:
make train-compare
```

### Start the API

```bash
# Start FastAPI server
make serve

# In another terminal, start Streamlit frontend
make streamlit
```

### Access the Applications

- **API Documentation:** http://localhost:8000/docs
- **Streamlit Frontend:** http://localhost:8501

---

## 🔌 API Usage

### Health Check

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2024-01-15T10:30:00",
  "version": "1.0.0"
}
```

### Get Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "city": "Warszawa",
    "type": "apartmentBuilding",
    "squareMeters": 55,
    "rooms": 2,
    "floor": 5,
    "floorCount": 10,
    "buildYear": 2015,
    "centreDistance": 5.0,
    "ownership": "full",
    "condition": "good",
    "hasParkingSpace": true,
    "hasBalcony": true,
    "hasElevator": true
  }'
```

```json
{
  "predicted_price": 825000,
  "predicted_price_per_m2": 15000,
  "confidence_note": "Prediction based on synthetic training data. For reference only.",
  "input_summary": {
    "city": "Warszawa",
    "size_m2": 55,
    "rooms": 2,
    "floor": "5/10",
    "build_year": 2015,
    "centre_distance_km": 5.0
  }
}
```

### Get Prediction with Explanation

```bash
curl -X POST http://localhost:8000/predict/explain \
  -H "Content-Type: application/json" \
  -d '{ ... }'
```

Returns prediction plus SHAP feature contributions.

---

## 📁 Project Structure

```
poland-housing-prices/
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions CI
├── data/
│   ├── raw/                    # Generated raw data
│   ├── processed/              # Processed features
│   └── sample/                 # Small sample for CI
├── docs/
│   └── HOW_IT_WORKS.md         # Technical explanation for interviews
├── models/                     # Trained model artifacts
├── notebooks/
│   └── 01_eda.ipynb           # Exploratory Data Analysis
├── src/
│   └── poland_housing/
│       ├── api/
│       │   ├── app.py          # FastAPI application
│       │   └── streamlit_app.py # Streamlit frontend
│       ├── data/
│       │   ├── generator.py    # Synthetic data generator
│       │   └── loader.py       # Data loading utilities
│       ├── features/
│       │   └── engineering.py  # Feature engineering
│       ├── models/
│       │   ├── train.py        # Training pipeline
│       │   └── predict.py      # Prediction utilities
│       ├── config.py           # Configuration
│       └── __init__.py
├── tests/
│   ├── unit/
│   │   ├── test_features.py    # Feature engineering tests
│   │   └── test_training.py    # Training tests
│   └── integration/
│       └── test_api.py         # API tests
├── Dockerfile
├── Makefile
├── pyproject.toml
└── README.md
```

---

## 💻 Development

### Running Tests

```bash
# All tests
make test

# With coverage
make test-cov

# Unit tests only
make test-unit

# Integration tests only
make test-integration
```

### Code Quality

```bash
# Lint code
make lint

# Format code
make format

# Type checking
make typecheck
```

### Docker

```bash
# Build image
make docker-build

# Run container
make docker-run
```

### MLflow UI

```bash
# View experiment tracking UI
make mlflow-ui
# Open http://localhost:5000
```

---

## ⚠️ Limitations & Next Steps

### Current Limitations

1. **Synthetic Data**: Model trained on generated data, not real transactions
2. **Static Pricing**: No temporal trends or market dynamics
3. **Limited Geography**: 12 cities only, no district-level granularity
4. **No External Data**: Missing macroeconomic indicators, interest rates
5. **Single Model**: No ensemble or model stacking

### Potential Improvements

- [ ] **Real Data Integration**: Connect to official RCN register API (free since Feb 2026)
- [ ] **District-Level Features**: Add Warsaw district prices (Mokotów vs Praga)
- [ ] **Time Series**: Model price trends over time
- [ ] **Image Features**: Add apartment photos with CNN feature extraction
- [ ] **Confidence Intervals**: Quantile regression for prediction ranges
- [ ] **A/B Testing Infrastructure**: Compare model versions in production
- [ ] **Model Monitoring**: Add drift detection and performance tracking
- [ ] **Kubernetes Deployment**: Scale API with K8s

### Stretch Goals

- [ ] Interactive map visualization
- [ ] Price alert system
- [ ] Investment ROI calculator
- [ ] Comparison with real listings (web scraping)

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Eren Can Kilic**  
2nd Year Computer Science Student, Warsaw

- Looking for Data Science / AI / Software Engineering internships
- [LinkedIn](#) | [GitHub](#)

---

## 🙏 Acknowledgments

- Polish Real Estate Price Register (RCN) for market statistics
- [Otodom.pl](https://otodom.pl) for price reference data
- [SHAP](https://github.com/slundberg/shap) for explainability
- [FastAPI](https://fastapi.tiangolo.com/) for the excellent framework

---

*Built with ❤️ in Warsaw, Poland*
