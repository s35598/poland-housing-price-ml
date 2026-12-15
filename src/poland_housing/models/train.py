"""Model training and evaluation."""

import json
import warnings
from pathlib import Path
from typing import Any, Literal

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from poland_housing.config import TARGET, get_settings
from poland_housing.features.engineering import (
    build_preprocessor,
    prepare_training_data,
)

warnings.filterwarnings("ignore", category=UserWarning)


def get_model(
    model_type: Literal["lightgbm", "xgboost", "random_forest", "linear"],
    **kwargs: Any,
) -> Any:
    """Get a model instance by type.

    Args:
        model_type: Type of model to create.
        **kwargs: Additional model parameters.

    Returns:
        Model instance.
    """
    if model_type == "lightgbm":
        from lightgbm import LGBMRegressor

        default_params = {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 8,
            "num_leaves": 31,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "verbose": -1,
            "n_jobs": -1,
        }
        default_params.update(kwargs)
        return LGBMRegressor(**default_params)

    elif model_type == "xgboost":
        from xgboost import XGBRegressor

        default_params = {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 8,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
        }
        default_params.update(kwargs)
        return XGBRegressor(**default_params)

    elif model_type == "random_forest":
        default_params = {
            "n_estimators": 200,
            "max_depth": 15,
            "min_samples_split": 10,
            "min_samples_leaf": 4,
            "random_state": 42,
            "n_jobs": -1,
        }
        default_params.update(kwargs)
        return RandomForestRegressor(**default_params)

    elif model_type == "linear":
        default_params = {"alpha": 1.0, "random_state": 42}
        default_params.update(kwargs)
        return Ridge(**default_params)

    else:
        raise ValueError(f"Unknown model type: {model_type}")


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate regression metrics.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        Dictionary of metrics.
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    # MAPE (Mean Absolute Percentage Error)
    # Avoid division by zero
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape": float(mape),
    }


def train_model(
    df: pd.DataFrame,
    model_type: Literal["lightgbm", "xgboost", "random_forest", "linear"] = "lightgbm",
    test_size: float = 0.2,
    cv_folds: int = 5,
    track_with_mlflow: bool = True,
    **model_kwargs: Any,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train a model on the housing data.

    Args:
        df: DataFrame with apartment data.
        model_type: Type of model to train.
        test_size: Fraction of data to use for testing.
        cv_folds: Number of cross-validation folds.
        track_with_mlflow: Whether to log to MLflow.
        **model_kwargs: Additional model parameters.

    Returns:
        Tuple of (trained pipeline, results dictionary).
    """
    settings = get_settings()

    # Prepare data
    X, y = prepare_training_data(df, TARGET)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=settings.random_state
    )

    # Build preprocessing pipeline
    preprocessor = build_preprocessor()

    # Get model
    model = get_model(model_type, **model_kwargs)

    # Create full pipeline
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    # Setup MLflow
    if track_with_mlflow:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment_name)

    # Train
    with mlflow.start_run(run_name=f"{model_type}_run") if track_with_mlflow else _nullcontext():
        # Fit pipeline
        pipeline.fit(X_train, y_train)

        # Predictions
        y_train_pred = pipeline.predict(X_train)
        y_test_pred = pipeline.predict(X_test)

        # Calculate metrics
        train_metrics = calculate_metrics(y_train.values, y_train_pred)
        test_metrics = calculate_metrics(y_test.values, y_test_pred)

        # Cross-validation
        cv_scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=cv_folds,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        cv_mae = -cv_scores.mean()
        cv_mae_std = cv_scores.std()

        results = {
            "model_type": model_type,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "cv_mae_mean": float(cv_mae),
            "cv_mae_std": float(cv_mae_std),
        }

        # Log to MLflow
        if track_with_mlflow:
            mlflow.log_params(
                {
                    "model_type": model_type,
                    "test_size": test_size,
                    "cv_folds": cv_folds,
                }
            )

            for name, value in test_metrics.items():
                mlflow.log_metric(f"test_{name}", value)
            for name, value in train_metrics.items():
                mlflow.log_metric(f"train_{name}", value)

            mlflow.log_metric("cv_mae_mean", cv_mae)
            mlflow.log_metric("cv_mae_std", cv_mae_std)

            mlflow.sklearn.log_model(pipeline, "model")

    return pipeline, results


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Evaluate a trained model.

    Args:
        pipeline: Trained pipeline.
        X_test: Test features.
        y_test: Test target.

    Returns:
        Dictionary of metrics.
    """
    y_pred = pipeline.predict(X_test)
    return calculate_metrics(y_test.values, y_pred)


def save_model(pipeline: Pipeline, path: str | Path | None = None) -> Path:
    """Save trained model to disk.

    Args:
        pipeline: Trained pipeline.
        path: Path to save to. Uses default if None.

    Returns:
        Path where model was saved.
    """
    if path is None:
        settings = get_settings()
        path = settings.model_path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, path)
    print(f"Model saved to {path}")

    return path


def save_results(results: dict[str, Any], path: str | Path) -> None:
    """Save training results to JSON.

    Args:
        results: Results dictionary.
        path: Path to save to.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        json.dump(results, f, indent=2)


def compare_models(df: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
    """Compare multiple model types.

    Args:
        df: Training data.
        **kwargs: Additional parameters for train_model.

    Returns:
        DataFrame with comparison results.
    """
    model_types = ["linear", "random_forest", "lightgbm", "xgboost"]
    results_list = []

    for model_type in model_types:
        print(f"\nTraining {model_type}...")
        try:
            _, results = train_model(df, model_type=model_type, **kwargs)
            results_list.append(
                {
                    "model": model_type,
                    "mae": results["test_metrics"]["mae"],
                    "rmse": results["test_metrics"]["rmse"],
                    "r2": results["test_metrics"]["r2"],
                    "mape": results["test_metrics"]["mape"],
                    "cv_mae": results["cv_mae_mean"],
                    "cv_mae_std": results["cv_mae_std"],
                }
            )
        except Exception as e:
            print(f"Error training {model_type}: {e}")

    return pd.DataFrame(results_list)


class _nullcontext:
    """Context manager that does nothing (for Python < 3.10 compatibility)."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def main() -> None:
    """Main training script."""
    import argparse

    from poland_housing.data.loader import load_data

    parser = argparse.ArgumentParser(description="Train housing price model")
    parser.add_argument(
        "--model-type",
        choices=["lightgbm", "xgboost", "random_forest", "linear"],
        default="lightgbm",
        help="Type of model to train",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare all model types",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow tracking",
    )
    args = parser.parse_args()

    settings = get_settings()

    # Load data
    print("Loading data...")
    df = load_data()
    print(f"Loaded {len(df)} samples")

    if args.compare:
        print("\nComparing models...")
        comparison = compare_models(df, track_with_mlflow=not args.no_mlflow)
        print("\n" + "=" * 60)
        print("MODEL COMPARISON RESULTS")
        print("=" * 60)
        print(comparison.to_string(index=False))

        # Save comparison
        comparison.to_csv(settings.models_dir / "comparison.csv", index=False)
        print(f"\nComparison saved to {settings.models_dir / 'comparison.csv'}")

        # Train best model
        best_model = comparison.loc[comparison["mae"].idxmin(), "model"]
        print(f"\nBest model: {best_model}")
        args.model_type = best_model

    # Train final model
    print(f"\nTraining {args.model_type} model...")
    pipeline, results = train_model(
        df,
        model_type=args.model_type,
        track_with_mlflow=not args.no_mlflow,
    )

    # Save model
    model_path = save_model(pipeline)

    # Save results
    results_path = settings.models_dir / "results.json"
    save_results(results, results_path)

    print("\n" + "=" * 60)
    print("TRAINING RESULTS")
    print("=" * 60)
    print(f"Model type: {results['model_type']}")
    print(f"Train samples: {results['train_samples']}")
    print(f"Test samples: {results['test_samples']}")
    print("\nTest Metrics:")
    for name, value in results["test_metrics"].items():
        if name == "mape":
            print(f"  {name.upper()}: {value:.2f}%")
        elif name == "r2":
            print(f"  R²: {value:.4f}")
        else:
            print(f"  {name.upper()}: {value:,.0f} PLN")
    print(f"\nCV MAE: {results['cv_mae_mean']:,.0f} ± {results['cv_mae_std']:,.0f} PLN")
    print(f"\nModel saved to: {model_path}")
    print(f"Results saved to: {results_path}")


if __name__ == "__main__":
    main()
