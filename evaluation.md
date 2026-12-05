# Model Evaluation & Verification Report

> **Synthetic Data Disclaimer:** All dataset records in `data/student_data.csv` are **purely synthetic sample data** generated via `src/generate_data.py` (`RANDOM_SEED = 42`) for educational and modeling demonstration. They do not represent real students, and model predictions do not guarantee actual examination results.

---

## 1. Dataset & Train-Test Split

- **Source Dataset:** `data/student_data.csv` (`300` records, `6` numerical columns, `float64`)
- **Data Quality Verification (`src/eda.py`):**
  - Missing values: `0` across all columns
  - Duplicate records: `0`
  - Out-of-range / invalid values: `0`
- **Features (`X`):** `study_hours`, `attendance`, `previous_marks`, `sleep_hours`, `assignments_completed`
- **Target (`y`):** `final_marks`
- **Split Strategy (`src/train_model.py`):**
  - `80%` training split: `240` samples
  - `20%` held-out testing split: `60` samples (`random_state=42`)
  - Held-out test split persisted to `results/test_data.csv` (`60` rows) for reproducible, leakage-free evaluation.
  - The model was fitted strictly on the `240` training samples.

---

## 2. Model Algorithm & Learned Parameters

- **Algorithm:** Scikit-learn `LinearRegression`
- **Saved Artifact:** `models/linear_regression_model.joblib` (`1,023` bytes)
- **Intercept:** `1.834610`

| Feature | Learned Coefficient |
| --- | ---: |
| `study_hours` | `2.751923` |
| `attendance` | `0.179279` |
| `previous_marks` | `0.381575` |
| `sleep_hours` | `0.428574` |
| `assignments_completed` | `0.130882` |

---

## 3. Held-Out Test Set Metrics

Computed with `scikit-learn` (`src/evaluate_model.py`) across the `60` unseen test records in `results/test_data.csv`:

| Metric | Value |
| --- | ---: |
| **Test R² Score** | `0.8341` |
| **Mean Absolute Error (MAE)** | `3.1511` |
| **Root Mean Squared Error (RMSE)** | `3.9332` |
| **Mean Squared Error (MSE)** | `15.4698` |

- **Saved Predictions:** `results/predictions.csv` (`61` lines: header `actual_final_marks,predicted_final_marks` + `60` test predictions).

---

## 4. Actual vs. Predicted Evaluation Chart

Generated directly by `src/evaluate_model.py` on the `60` held-out test records (`results/charts/actual_vs_predicted.png`):

![Actual vs. Predicted Final Marks](results/charts/actual_vs_predicted.png)

---

## 5. Evaluation Observations

- **Average Prediction Error:** Across the `60` held-out test records, predicted scores deviate from actual `final_marks` by `3.15` marks on average (`MAE = 3.1511`), with an `RMSE` of `3.9332` marks.
- **Explained Variance:** An $R^2$ score of `0.8341` shows that the linear combination of the five tracked features explains `83.41%` of the variance in `final_marks` on the unseen test split.
- **Residual Alignment:** Points cluster closely along the $y = x$ reference diagonal across the ~40–95 marks span without severe systematic bias.

---

## 6. Prediction Boundary Handling

Because an unconstrained linear regression hyperplane can exceed `[0, 100]` at extreme feature combinations (for example, setting all five sliders to their maximum values `10.0, 100.0, 100.0, 12.0, 100.0` yields a raw output of `103.6704`), `app.py` applies explicit output bounding:

- Raw prediction is computed via `model.predict(input_df)` using the exact training feature order.
- If `raw_prediction < 0.0` or `raw_prediction > 100.0`, the UI displays a **Bounds Applied** notice reporting both the raw model output and the bounded `[0, 100]` value (`np.clip(raw_prediction, 0.0, 100.0)`).

---

## 7. Verified Application & Pipeline Test Results

The following checks were genuinely executed and observed during development:

| Check | Scope | Observed Result |
| --- | --- | --- |
| Dataset generation (`src/generate_data.py`) | `300` rows, `6` columns, fixed seed `42` | Passed (`0` nulls, `0` duplicates, all values within bounds) |
| Data quality & EDA (`src/eda.py`) | Full dataset & 5 Matplotlib charts | Passed (`300` rows verified; all 5 PNG charts generated in `results/charts/`) |
| Model training & reload (`src/train_model.py`) | `240` train / `60` test split, `joblib` dump/load | Passed (reloaded `LinearRegression` parameters verified identical) |
| Model evaluation (`src/evaluate_model.py`) | `60` held-out records | Passed (`R² = 0.8341`, `MAE = 3.1511`, `RMSE = 3.9332`, `MSE = 15.4698`) |
| Streamlit `AppTest` (`app.py`) | Default inputs (`5.0, 75.0, 68.0, 7.0, 75.0`) | Passed (`67.80`, `Moderate` badge, dynamic driver explanation rendered) |
| Streamlit `AppTest` (`app.py`) | Higher-performance inputs (`study_hours=9.0`, `previous_marks=90.0`) | Passed (status updated to `On Track`, explanation text updated dynamically) |
| Streamlit `AppTest` (`app.py`) | Maximum slider inputs (`10.0, 100.0, 100.0, 12.0, 100.0`) | Passed (raw `103.67` flagged with `Bounds Applied` and clamped to `100.00`) |
| Live Browser & HTTP Probe (`http://127.0.0.1:8501`) | Edge headless render + DOM/CSS inspection | Passed (`HTTP 200 OK`, logo `1024×682` aspect preserved, `0` raw HTML code blocks, `0` duplicate `<h1>` tags) |

> **Input Testing Scope Note:** All five user inputs in `app.py` are implemented as bounded `st.slider` widgets (`0–10`, `0–100`, `0–100`, `0–12`, `0–100`), which enforce numeric ranges at the UI level; therefore, empty or non-numeric text inputs are not supported by the interface and were not tested.

---

## 8. Limitations & Disclaimer

1. **Synthetic Sample Data:** The dataset (`300` records) is synthetically generated and does not reflect real-world institutional grading distributions.
2. **Linearity Assumption:** `LinearRegression` assumes additive linear contributions and does not capture diminishing returns or non-linear interactions (such as burnout from excessive study or cognitive fatigue from severe sleep deprivation).
3. **Unobserved Factors:** Important real-world variables—such as exam difficulty, prior subject foundation, teaching quality, stress, or health—are outside the five tracked features.
4. **Advisory Use Only:** Predictions are approximate statistical estimates and do not guarantee actual examination performance.
