"""Data cleaning verification and Exploratory Data Analysis (EDA) for Student Marks Prediction.

Reads data/student_data.csv without modifying it, runs data quality checks,
saves Matplotlib visualizations to results/charts/, and prints EDA observations.
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLUMN_BOUNDS = {
    "study_hours": (0.0, 10.0),
    "attendance": (0.0, 100.0),
    "previous_marks": (0.0, 100.0),
    "sleep_hours": (0.0, 12.0),
    "assignments_completed": (0.0, 100.0),
    "final_marks": (0.0, 100.0),
}


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Load the student dataset from CSV."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    return pd.read_csv(data_path)


def run_quality_checks(df: pd.DataFrame) -> dict:
    """Perform data quality checks without mutating the source dataset."""
    missing_counts = df.isna().sum()
    duplicate_count = int(df.duplicated().sum())

    invalid_counts = {}
    for col, (low, high) in COLUMN_BOUNDS.items():
        if col in df.columns:
            out_of_bounds = int((~df[col].between(low, high)).sum())
            invalid_counts[col] = out_of_bounds

    print("=" * 60)
    print("DATA QUALITY CHECKS")
    print("=" * 60)
    print(f"Dataset shape: {df.shape}")
    print("\nMissing values per column:")
    print(missing_counts.to_string())
    print(f"\nTotal missing values: {int(missing_counts.sum())}")
    print(f"Duplicate records: {duplicate_count}")

    print("\nInvalid / out-of-range values per column:")
    for col, count in invalid_counts.items():
        low, high = COLUMN_BOUNDS[col]
        print(f"  - {col} [{low}, {high}]: {count}")

    print("\nDataset info:")
    df.info()

    print("\nSummary statistics (describe):")
    print(df.describe().round(2).to_string())

    return {
        "total_missing": int(missing_counts.sum()),
        "duplicates": duplicate_count,
        "total_invalid": sum(invalid_counts.values()),
    }


def plot_marks_distribution(df: pd.DataFrame, output_path: Path) -> None:
    """Plot and save the distribution of final_marks."""
    marks = df["final_marks"]
    mean_val = marks.mean()
    median_val = marks.median()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(marks, bins=20, color="#4C72B0", edgecolor="white", alpha=0.88)
    ax.axvline(mean_val, color="#C44E52", linestyle="--", linewidth=1.8, label=f"Mean: {mean_val:.2f}")
    ax.axvline(median_val, color="#55A868", linestyle="-.", linewidth=1.8, label=f"Median: {median_val:.2f}")

    ax.set_title("Distribution of Final Marks", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Final Marks (0-100)", fontsize=11)
    ax.set_ylabel("Number of Students", fontsize=11)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """Plot and save a scatter chart for two numerical columns."""
    r_val = df[x_col].corr(df[y_col])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(
        df[x_col],
        df[y_col],
        color="#4C72B0",
        alpha=0.72,
        edgecolors="white",
        linewidth=0.5,
        s=45,
    )
    ax.set_title(f"{title} (r = {r_val:.2f})", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(corr: pd.DataFrame, output_path: Path) -> None:
    """Plot and save a Matplotlib correlation heatmap with annotated values."""
    cols = corr.columns.tolist()
    values = corr.values

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson Correlation (r)", fontsize=10)

    ax.set_xticks(np.arange(len(cols)))
    ax.set_yticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, rotation=35, ha="right", fontsize=10)
    ax.set_yticklabels(cols, fontsize=10)
    ax.set_title("Correlation Heatmap of Numerical Features", fontsize=13, fontweight="bold", pad=12)

    for i in range(len(cols)):
        for j in range(len(cols)):
            val = values[i, j]
            text_color = "white" if abs(val) >= 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def print_observations(df: pd.DataFrame, corr: pd.DataFrame) -> None:
    """Print clear, data-backed observations from the EDA."""
    target_corr = corr["final_marks"].drop("final_marks").sort_values(ascending=False)
    marks = df["final_marks"]

    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS OBSERVATIONS")
    print("=" * 60)
    print("Correlation with final_marks (ranked strongest to weakest):")
    for feature, r_val in target_corr.items():
        if abs(r_val) >= 0.6:
            strength = "strong positive"
        elif abs(r_val) >= 0.35:
            strength = "moderate positive"
        elif abs(r_val) >= 0.15:
            strength = "weak positive"
        else:
            strength = "very weak / negligible"
        print(f"  - {feature}: r = {r_val:.3f} ({strength} linear relationship)")

    print("\nKey takeaways:")
    print(
        f"  1. Final marks are approximately bell-shaped around a mean of {marks.mean():.2f} "
        f"(median {marks.median():.2f}, std {marks.std():.2f}), spanning {marks.min():.2f} to {marks.max():.2f}."
    )
    top_feature = target_corr.index[0]
    second_feature = target_corr.index[1]
    print(
        f"  2. '{top_feature}' (r = {target_corr.iloc[0]:.3f}) and '{second_feature}' "
        f"(r = {target_corr.iloc[1]:.3f}) show the strongest linear associations with final_marks."
    )
    print(
        f"  3. Study habits also align across predictors: study_hours correlates with "
        f"assignments_completed (r = {corr.loc['study_hours', 'assignments_completed']:.3f}) "
        f"and attendance (r = {corr.loc['study_hours', 'attendance']:.3f})."
    )
    print(
        f"  4. 'sleep_hours' shows minimal linear correlation with final_marks "
        f"(r = {corr.loc['sleep_hours', 'final_marks']:.3f}), indicating weak direct linear impact on its own."
    )


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "student_data.csv"
    charts_dir = project_root / "results" / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(data_path)
    run_quality_checks(df)

    corr = df.corr(numeric_only=True)

    chart_outputs = []

    dist_path = charts_dir / "marks_distribution.png"
    plot_marks_distribution(df, dist_path)
    chart_outputs.append(dist_path)

    scatter_specs = [
        (
            "study_hours",
            "Study Hours vs Final Marks",
            "Study Hours per Day (0-10)",
            "Final Marks (0-100)",
            "study_hours_vs_marks.png",
        ),
        (
            "attendance",
            "Attendance vs Final Marks",
            "Attendance (%)",
            "Final Marks (0-100)",
            "attendance_vs_marks.png",
        ),
        (
            "previous_marks",
            "Previous Marks vs Final Marks",
            "Previous Marks (0-100)",
            "Final Marks (0-100)",
            "previous_marks_vs_marks.png",
        ),
    ]

    for x_col, title, xlabel, ylabel, filename in scatter_specs:
        out_path = charts_dir / filename
        plot_scatter(df, x_col, "final_marks", title, xlabel, ylabel, out_path)
        chart_outputs.append(out_path)

    heatmap_path = charts_dir / "correlation_heatmap.png"
    plot_correlation_heatmap(corr, heatmap_path)
    chart_outputs.append(heatmap_path)

    print_observations(df, corr)

    print("\nGenerated charts:")
    for path in chart_outputs:
        print(f"  - {path} (exists={path.exists()}, size={path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
