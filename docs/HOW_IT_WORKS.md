# How It Works: Poland Housing Price Prediction

> A guide to understanding the ML pipeline, written for interview preparation.

## Table of Contents
1. [The Problem](#the-problem)
2. [Data Pipeline](#data-pipeline)
3. [Train/Test Split](#traintest-split)
4. [Feature Engineering](#feature-engineering)
5. [Cross-Validation](#cross-validation)
6. [Model Selection](#model-selection)
7. [Why Gradient Boosting?](#why-gradient-boosting)
8. [Evaluation Metrics](#evaluation-metrics)
9. [SHAP Explanations](#shap-explanations)
10. [Model Serving](#model-serving)

---

## The Problem

**Goal:** Predict apartment prices in Polish cities based on features like location, size, condition, and amenities.

**Why it matters:** 
- Helps buyers estimate fair market value
- Assists sellers in pricing decisions
- Demonstrates end-to-end ML skills

**Input:** Apartment features (city, size, rooms, floor, year built, etc.)  
**Output:** Predicted price in PLN (Polish Złoty)

---

## Data Pipeline

### Data Flow
```
Raw Data → Feature Engineering → Preprocessing → Model → Predictions
```

### Our Dataset
- **25,000** synthetic apartment listings
- **12** major Polish cities (35% from Warsaw)
- Features: location, size, building info, amenities, distances to POIs

### Why Synthetic Data?
Real Polish housing data requires authentication or has licensing restrictions. We generate realistic synthetic data based on actual market statistics:
- Average prices per m² by city
- Realistic feature distributions
- Proper correlations (e.g., price drops with distance from centre)

---

## Train/Test Split

### What It Is
We divide our data into two parts:
- **Training set (80%)**: Used to teach the model patterns
- **Test set (20%)**: Held back to evaluate performance on "unseen" data

### Why We Do It
If we evaluated on training data, we'd just measure memorization, not generalization. The test set simulates how the model will perform on new apartments it hasn't seen.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,  # 20% for testing
    random_state=42  # For reproducibility
)
```

### Key Point for Interviews
> "We use train/test split because we need to evaluate how well our model generalizes to new data. Training metrics alone would overestimate performance."

---

## Feature Engineering

### What We Create

1. **Building Age** = `2024 - buildYear`
   - Newer buildings typically cost more

2. **Floor Ratio** = `floor / floorCount`
   - Position in building (top floor vs ground floor)

3. **POI Accessibility Score** = `1 / (1 + avgPoiDistance)`
   - How walkable is the neighbourhood?

4. **Room Density** = `rooms / squareMeters`
   - Layout efficiency indicator

5. **Amenity Count** = sum of all boolean amenity features
   - Total "extras" the apartment has

6. **Is New Construction** = 1 if `buildYear >= 2020`
   - Binary flag for very new buildings

7. **Is Premium City** = 1 if city is Warsaw, Krakow, Gdansk, or Wroclaw
   - Captures the tier-1 city premium

### Preprocessing Pipeline
```python
ColumnTransformer([
    ("num", StandardScaler(), numeric_features),     # Normalize numbers
    ("cat", OneHotEncoder(), categorical_features),  # Encode categories
    ("bin", "passthrough", binary_features),         # Keep as-is
])
```

### Key Point for Interviews
> "Feature engineering transforms raw data into forms that better capture the underlying patterns. For example, 'building age' is more intuitive than 'build year' because it directly relates to depreciation/appreciation."

---

## Cross-Validation

### What It Is
Instead of one train/test split, we do 5 different splits and average the results.

```
Fold 1: [Test] [Train] [Train] [Train] [Train]
Fold 2: [Train] [Test] [Train] [Train] [Train]
Fold 3: [Train] [Train] [Test] [Train] [Train]
Fold 4: [Train] [Train] [Train] [Test] [Train]
Fold 5: [Train] [Train] [Train] [Train] [Test]
```

### Why We Do It
- More robust performance estimate
- Reduces variance from a "lucky" or "unlucky" split
- Uses all data for both training and testing

### Our Approach: 5-Fold CV
```python
cv_scores = cross_val_score(
    pipeline, X, y,
    cv=5,  # 5 folds
    scoring="neg_mean_absolute_error"
)
```

### Key Point for Interviews
> "Cross-validation gives us a more reliable estimate of model performance by testing on different subsets. The CV MAE with standard deviation tells us both the expected error and how stable that estimate is."

---

## Model Selection

### Models We Compare

| Model | Description | Pros | Cons |
|-------|-------------|------|------|
| **Ridge** (Linear) | Linear with L2 regularization | Fast, interpretable | Can't capture non-linear patterns |
| **Random Forest** | Ensemble of decision trees | Robust, handles non-linearity | Can be slow, less accurate than boosting |
| **LightGBM** | Gradient boosting (histogram-based) | Fast, accurate, handles missing values | Harder to interpret |
| **XGBoost** | Gradient boosting (original) | Very accurate, well-established | Slower than LightGBM |

### How We Choose
1. Train each model with same train/test split
2. Compare test set metrics (MAE, RMSE, R², MAPE)
3. Consider cross-validation scores
4. Select best performer (usually LightGBM or XGBoost)

### Key Point for Interviews
> "We compare multiple model families to find the best fit. Linear models serve as a baseline, while gradient boosting methods typically achieve the best accuracy for tabular data like housing prices."

---

## Why Gradient Boosting?

### How It Works
1. Train a weak learner (shallow tree) on the data
2. Calculate errors (residuals)
3. Train next tree to predict those errors
4. Combine predictions: each tree corrects the previous ones
5. Repeat for N iterations

```
Prediction = Tree₁ + Tree₂ + Tree₃ + ... + TreeN
```

### Why It's Great for Housing Prices

1. **Handles Non-Linear Relationships**
   - Price vs distance isn't perfectly linear
   - Different cities have different price sensitivities

2. **Captures Feature Interactions**
   - A parking spot in Warsaw worth more than in smaller cities
   - Floor matters more in tall buildings

3. **Robust to Outliers**
   - Some luxury penthouses exist; boosting handles them

4. **Works Well with Mixed Features**
   - Numeric (size, distance)
   - Categorical (city, condition)
   - Binary (amenities)

### LightGBM Specifics
- Uses histogram-based splitting (faster)
- Grows trees leaf-wise (more accurate)
- Native support for categorical features

### Key Point for Interviews
> "Gradient boosting builds an ensemble where each tree learns from the mistakes of the previous ones. This iterative error correction makes it very powerful for structured/tabular data."

---

## Evaluation Metrics

### MAE (Mean Absolute Error)
```
MAE = average of |actual - predicted|
```
- **Interpretation:** "On average, we're off by X PLN"
- **Why use it:** Easy to understand, in original units

### RMSE (Root Mean Squared Error)
```
RMSE = sqrt(average of (actual - predicted)²)
```
- **Interpretation:** Similar to MAE but penalizes large errors more
- **Why use it:** Standard metric, sensitive to outliers

### R² (Coefficient of Determination)
```
R² = 1 - (residual variance / total variance)
```
- **Interpretation:** "Model explains X% of price variation"
- **Why use it:** Normalized metric (0-1 scale)
- **Target:** > 0.8 is good, > 0.9 is excellent

### MAPE (Mean Absolute Percentage Error)
```
MAPE = average of |actual - predicted| / actual × 100%
```
- **Interpretation:** "On average, we're off by X%"
- **Why use it:** Scale-independent, intuitive

### Our Results (Example)
| Metric | Value | Interpretation |
|--------|-------|----------------|
| MAE | 45,000 PLN | Average error of 45k PLN |
| RMSE | 65,000 PLN | Larger errors penalized |
| R² | 0.92 | Explains 92% of variance |
| MAPE | 7.5% | Average 7.5% off |

### Key Point for Interviews
> "We use multiple metrics because each tells a different story. MAE is interpretable, R² shows overall fit, and MAPE gives percentage context. Together they provide a complete picture."

---

## SHAP Explanations

### What Is SHAP?
SHAP (SHapley Additive exPlanations) explains why the model made a specific prediction.

### How It Works
Based on game theory: "How much does each feature contribute to pushing the prediction away from the average?"

```
Prediction = Base Value + Feature₁ Contribution + Feature₂ Contribution + ...
```

### Example
For a 55m² apartment in Warsaw:
```
Base prediction: 600,000 PLN (dataset average)
+ City is Warsaw: +150,000 PLN
+ 55m² size: +20,000 PLN
+ 3km from centre: +50,000 PLN
+ Built in 2020: +30,000 PLN
- No parking: -15,000 PLN
= Final: 835,000 PLN
```

### Why It Matters
1. **Builds Trust:** Users understand why the prediction was made
2. **Debugging:** Find if model uses features incorrectly
3. **Domain Validation:** Check if important features are influential

### In Our API
```python
POST /predict/explain
# Returns:
{
  "predicted_price": 835000,
  "feature_contributions": [
    {"feature": "city_Warszawa", "contribution": 150000, "direction": "increases"},
    {"feature": "centreDistance", "contribution": -50000, "direction": "decreases"},
    ...
  ]
}
```

### Key Point for Interviews
> "SHAP gives us interpretability. For each prediction, we can show which features pushed the price up or down and by how much. This is crucial for building user trust in ML systems."

---

## Model Serving

### Architecture
```
                    ┌─────────────────┐
                    │   Streamlit UI  │
                    │   (Frontend)    │
                    └────────┬────────┘
                             │ HTTP
                             ▼
┌────────────┐      ┌─────────────────┐      ┌─────────────┐
│   Client   │─────▶│    FastAPI      │─────▶│   Model     │
│  (curl)    │ POST │   (REST API)    │      │  Pipeline   │
└────────────┘      └─────────────────┘      └─────────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │   Response      │
                    │  (JSON + SHAP)  │
                    └─────────────────┘
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Check if API and model are running |
| `/metadata` | GET | Get available cities, conditions, etc. |
| `/predict` | POST | Get price prediction |
| `/predict/explain` | POST | Prediction + SHAP explanation |

### Request Example
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "city": "Warszawa",
    "squareMeters": 55,
    "rooms": 2,
    "floor": 5,
    "floorCount": 10,
    "buildYear": 2015,
    "centreDistance": 5.0
  }'
```

### Response
```json
{
  "predicted_price": 825000,
  "predicted_price_per_m2": 15000,
  "confidence_note": "Prediction based on synthetic data",
  "input_summary": {
    "city": "Warszawa",
    "size_m2": 55,
    "rooms": 2
  }
}
```

### Why This Architecture?
1. **Separation of Concerns:** Model logic separate from web logic
2. **Scalability:** Can deploy multiple API instances
3. **Testing:** Easy to test API without UI
4. **Flexibility:** Different frontends (web, mobile) can use same API

### Key Point for Interviews
> "We serve the model through a REST API so it can be consumed by any client. The /health endpoint enables monitoring and load balancers, while Pydantic provides automatic input validation."

---

## Summary: What You Should Be Able to Explain

1. **Why train/test split?** → Measure generalization, not memorization
2. **Why cross-validation?** → More robust performance estimate
3. **Why gradient boosting?** → Best for tabular data, handles non-linearity
4. **What's LightGBM?** → Fast histogram-based gradient boosting
5. **What's MAE vs RMSE?** → MAE is average error, RMSE penalizes large errors
6. **What's R²?** → Fraction of variance explained (0-1)
7. **What's SHAP?** → Game-theory-based feature contribution explanations
8. **Why REST API?** → Decoupled, scalable, testable model serving

---

*Good luck with your interviews! 🚀*
