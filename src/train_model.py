"""Model training script for Student Marks Prediction.

Loads data/student_data.csv, performs a reproducible 80/20 train/test split
(random_state=42), fits a Scikit-learn LinearRegression model strictly on the
training set, saves the trained model to models/linear_regression_model.joblib,
and stores the held-out test split in results/test_data.csv for evaluation.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = [
    "study_hours",
    "attendance",
    "previous_marks",
    "sleep_hours",
    "assignments_completed",
]
TARGET_COLUMN = "final_marks"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data(data_path: Path) -> pd.DataFrame:
    """Load the dataset from CSV without modifying the source file."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    return pd.read_csv(data_path)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictor features (X) and target variable (y)."""
    missing_cols = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def train_linear_regression(X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
    """Fit a Linear Regression model strictly on training data."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def save_test_split(X_test: pd.DataFrame, y_test: pd.Series, output_path: Path) -> None:
    """Save the held-out test features and actual target values for evaluation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test
    test_df.to_csv(output_path, index=False)


def save_and_verify_model(model: LinearRegression, model_path: Path) -> None:
    """Persist the trained model with joblib and verify it reloads identically."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    loaded_model = joblib.load(model_path)
    if not isinstance(loaded_model, LinearRegression):
        raise TypeError(f"Loaded artifact is {type(loaded_model)}, expected LinearRegression.")

    if not np.isclose(loaded_model.intercept_, model.intercept_):
        raise ValueError("Reloaded model intercept does not match trained model.")
    if not np.allclose(loaded_model.coef_, model.coef_):
        raise ValueError("Reloaded model coefficients do not match trained model.")

    print("\nModel save & reload verification:")
    print(f"  - Model path: {model_path}")
    print(f"  - File exists: {model_path.exists()}")
    print(f"  - File size: {model_path.stat().st_size} bytes")
    print(f"  - Reloaded model type: {type(loaded_model).__name__}")
    print("  - Parameters verified identical after reload: True")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "student_data.csv"
    model_path = project_root / "models" / "linear_regression_model.joblib"
    test_data_path = project_root / "results" / "test_data.csv"

    df = load_data(data_path)
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    model = train_linear_regression(X_train, y_train)
    save_test_split(X_test, y_test, test_data_path)

    print("=" * 60)
    print("LINEAR REGRESSION TRAINING SUMMARY")
    print("=" * 60)
    print(f"Training sample count: {len(X_train)}")
    print(f"Testing sample count:  {len(X_test)}")
    print(f"Model intercept:       {model.intercept_:.6f}")
    print("\nModel coefficients:")
    for feature, coef in zip(FEATURE_COLUMNS, model.coef_):
        print(f"  - {feature:<24} {coef:.6f}")

    print(f"\nSaved held-out test split to: {test_data_path} ({len(X_test)} rows)")
    save_and_verify_model(model, model_path)


if __name__ == "__main__":
    main()
