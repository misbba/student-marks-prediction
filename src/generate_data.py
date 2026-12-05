"""Synthetic dataset generator for the Student Marks Prediction project.

NOTE: This script generates purely synthetic sample data for educational and
demonstration purposes. None of the records represent real students.
"""

from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_RECORDS = 300

COLUMN_BOUNDS = {
    "study_hours": (0.0, 10.0),
    "attendance": (0.0, 100.0),
    "previous_marks": (0.0, 100.0),
    "sleep_hours": (0.0, 12.0),
    "assignments_completed": (0.0, 100.0),
    "final_marks": (0.0, 100.0),
}


def generate_synthetic_student_data(
    n_records: int = N_RECORDS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a reproducible synthetic student performance dataset.

    Predictors are generated independently of the target variable to prevent
    data leakage. `final_marks` is then computed strictly from the predictors
    plus Gaussian noise and bounded to [0, 100].
    """
    rng = np.random.default_rng(seed)

    study_hours = np.clip(rng.normal(loc=5.0, scale=2.1, size=n_records), 0.0, 10.0)
    previous_marks = np.clip(rng.normal(loc=66.0, scale=14.0, size=n_records), 0.0, 100.0)
    sleep_hours = np.clip(rng.normal(loc=7.0, scale=1.2, size=n_records), 0.0, 12.0)

    # Attendance and assignment completion correlate sensibly with study habits
    attendance = np.clip(
        56.0 + 3.2 * study_hours + rng.normal(loc=0.0, scale=10.5, size=n_records),
        0.0,
        100.0,
    )
    assignments_completed = np.clip(
        42.0
        + 3.0 * study_hours
        + 0.25 * attendance
        + rng.normal(loc=0.0, scale=9.0, size=n_records),
        0.0,
        100.0,
    )

    # Target variable derived solely from predictors + random exam-day variation
    noise = rng.normal(loc=0.0, scale=4.0, size=n_records)
    final_marks = np.clip(
        4.0
        + 2.8 * study_hours
        + 0.14 * attendance
        + 0.38 * previous_marks
        + 0.14 * assignments_completed
        + 0.45 * sleep_hours
        + noise,
        0.0,
        100.0,
    )

    df = pd.DataFrame(
        {
            "study_hours": np.round(study_hours, 2),
            "attendance": np.round(attendance, 2),
            "previous_marks": np.round(previous_marks, 2),
            "sleep_hours": np.round(sleep_hours, 2),
            "assignments_completed": np.round(assignments_completed, 2),
            "final_marks": np.round(final_marks, 2),
        }
    )

    validate_dataset(df, expected_rows=n_records)
    return df


def validate_dataset(df: pd.DataFrame, expected_rows: int = N_RECORDS) -> None:
    """Verify row count, schema, absence of nulls/duplicates, and value bounds."""
    if df.shape != (expected_rows, len(COLUMN_BOUNDS)):
        raise ValueError(
            f"Unexpected dataset shape {df.shape}; expected ({expected_rows}, {len(COLUMN_BOUNDS)})."
        )
    if df.isna().any().any():
        raise ValueError("Generated dataset contains missing values.")
    if df.duplicated().any():
        raise ValueError("Generated dataset contains duplicate records.")

    for col, (low, high) in COLUMN_BOUNDS.items():
        if not df[col].between(low, high).all():
            raise ValueError(f"Column '{col}' has values outside [{low}, {high}].")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    output_path = project_root / "data" / "student_data.csv"

    df = generate_synthetic_student_data()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print("NOTE: Synthetic sample dataset generated (not real student records).")
    print(f"Saved dataset to: {output_path}\n")
    print(f"Dataset shape: {df.shape}")
    print(f"Column names: {df.columns.tolist()}\n")
    print("First 5 rows:")
    print(df.head().to_string(index=False), "\n")
    print("Basic statistics:")
    print(df.describe().round(2).to_string())


if __name__ == "__main__":
    main()
