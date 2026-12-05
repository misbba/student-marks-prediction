"""Model evaluation script for Student Marks Prediction.

Loads the pre-trained Linear Regression model (models/linear_regression_model.joblib)
and the held-out test set (results/test_data.csv), computes regression metrics
with scikit-learn, saves actual vs. predicted marks to results/predictions.csv,
and plots actual vs. predicted values to results/charts/actual_vs_predicted.png.
"""

from pathlib import Path
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)

FEATURE_COLUMNS = [
    "study_hours",
    "attendance",
    "previous_marks",
    "sleep_hours",
    "assignments_completed",
]
TARGET_COLUMN = "final_marks"


def load_artifacts(model_path: Path, test_data_path: Path) -> tuple[object, pd.DataFrame]:
    """Load the saved model and held-out test dataset."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}")
    if not test_data_path.exists():
        raise FileNotFoundError(f"Held-out test dataset not found at {test_data_path}")

    model = joblib.load(model_path)
    test_df = pd.read_csv(test_data_path)
    return model, test_df


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate standard regression evaluation metrics using scikit-learn."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mean_squared_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def save_predictions(
    y_true: pd.Series,
    y_pred: np.ndarray,
    output_path: Path,
) -> pd.DataFrame:
    """Save actual and predicted final marks to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_df = pd.DataFrame(
        {
            "actual_final_marks": y_true.values,
            "predicted_final_marks": np.round(y_pred, 4),
        }
    )
    predictions_df.to_csv(output_path, index=False)
    return predictions_df


def plot_actual_vs_predicted(
    y_true: pd.Series,
    y_pred: np.ndarray,
    r2: float,
    output_path: Path,
) -> None:
    """Create and save the actual vs. predicted scatter plot with y=x reference line."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    min_val = min(float(y_true.min()), float(y_pred.min()))
    max_val = max(float(y_true.max()), float(y_pred.max()))
    margin = (max_val - min_val) * 0.05
    line_bounds = [min_val - margin, max_val + margin]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        y_true,
        y_pred,
        color="#4C72B0",
        alpha=0.8,
        edgecolors="white",
        linewidth=0.6,
        s=55,
        label="Test Samples (n = 60)",
    )
    ax.plot(
        line_bounds,
        line_bounds,
        color="#C44E52",
        linestyle="--",
        linewidth=2.0,
        label="Perfect Prediction (y = x)",
    )

    ax.set_xlim(line_bounds)
    ax.set_ylim(line_bounds)
    ax.set_title(
        f"Actual vs. Predicted Final Marks (R² = {r2:.4f})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Actual Final Marks", fontsize=11)
    ax.set_ylabel("Predicted Final Marks", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def print_interpretation(metrics: dict[str, float], n_samples: int) -> None:
    """Print a concise interpretation grounded strictly in calculated metrics."""
    print("\nInterpretation:")
    print(
        f"  - On the {n_samples} held-out test records, predictions deviate from actual "
        f"final marks by {metrics['mae']:.2f} marks on average (MAE), with an RMSE of "
        f"{metrics['rmse']:.2f} marks."
    )
    print(
        f"  - The R² score of {metrics['r2']:.4f} indicates that the Linear Regression model "
        f"explains {metrics['r2'] * 100:.2f}% of the variance in final_marks on the test set."
    )


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    model_path = project_root / "models" / "linear_regression_model.joblib"
    test_data_path = project_root / "results" / "test_data.csv"
    predictions_path = project_root / "results" / "predictions.csv"
    chart_path = project_root / "results" / "charts" / "actual_vs_predicted.png"

    model, test_df = load_artifacts(model_path, test_data_path)

    missing_cols = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in test_df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns in test data: {missing_cols}")

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]

    y_pred = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)

    save_predictions(y_test, y_pred, predictions_path)
    plot_actual_vs_predicted(y_test, y_pred, metrics["r2"], chart_path)

    print("=" * 60)
    print("LINEAR REGRESSION MODEL EVALUATION")
    print("=" * 60)
    print(f"Test sample count:            {len(test_df)}")
    print(f"Mean Absolute Error (MAE):    {metrics['mae']:.4f}")
    print(f"Mean Squared Error (MSE):     {metrics['mse']:.4f}")
    print(f"Root Mean Squared Error (RMSE): {metrics['rmse']:.4f}")
    print(f"R² Score:                     {metrics['r2']:.4f}")

    print_interpretation(metrics, len(test_df))

    print("\nSaved evaluation outputs:")
    print(f"  - Predictions CSV: {predictions_path} (exists={predictions_path.exists()}, size={predictions_path.stat().st_size} bytes)")
    print(f"  - Evaluation chart: {chart_path} (exists={chart_path.exists()}, size={chart_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
