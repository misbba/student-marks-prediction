<p align="center">
  <img src="assets/logo.png" alt="Student Marks Prediction Banner" width="760" />
</p>

# Student Marks Prediction

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-2D6A4F?style=flat-square&logo=python&logoColor=white" alt="Python 3" />
  <img src="https://img.shields.io/badge/Scikit--learn-Linear%20Regression-3A6B54?style=flat-square&logo=scikit-learn&logoColor=white" alt="Scikit-learn" />
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-C86D51?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Test%20R%C2%B2-0.8341-2D6A4F?style=flat-square" alt="Test R2 Score 0.8341" />
  <img src="https://img.shields.io/badge/Test%20MAE-3.1511-5C6860?style=flat-square" alt="Test MAE 3.1511" />
</p>

> **Synthetic Data & Academic Disclaimer:** All records in `data/student_data.csv` are **purely synthetic sample data** generated programmatically for educational and modeling purposes—they do **not** represent real student records. Predicted scores are statistical estimates produced by a Linear Regression model and do **not** guarantee actual examination results.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Internship Context](#internship-context)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [Technologies Used](#technologies-used)
- [Project Architecture & Workflow](#project-architecture--workflow)
- [Dataset Description](#dataset-description)
- [Data Generation and Preprocessing](#data-generation-and-preprocessing)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Machine Learning Model – Linear Regression](#machine-learning-model--linear-regression)
- [Model Training and Testing](#model-training-and-testing)
- [Model Evaluation](#model-evaluation)
- [Application Screenshots](#application-screenshots)
- [Prediction Process and Sample Output](#prediction-process-and-sample-output)
- [Project Folder Structure](#project-folder-structure)
- [Installation and Setup](#installation-and-setup)
- [Running the Application in IntelliJ IDEA](#running-the-application-in-intellij-idea)
- [Live Deployment](#live-deployment)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [Learning Outcomes & Skills Applied](#learning-outcomes--skills-applied)
- [Author & Project Credits](#author--project-credits)

---

## Project Overview

**Student Marks Prediction** is a structured end-to-end machine learning project implemented in Python 3. It covers reproducible synthetic dataset creation, data quality verification, Exploratory Data Analysis (EDA) with Matplotlib, leakage-free Scikit-learn `LinearRegression` training, held-out test evaluation, and an interactive Streamlit web application styled with a custom **Botanical Academic – Warm Parchment & Forest Green** theme.

---

## Internship Context

- **Organization:** Skillinf

---

## Problem Statement

Students and educators often want to understand how measurable academic habits—daily study hours, class attendance, prior assessment scores, sleep duration, and assignment completion—relate to final examination performance. The task is to model this quantitative relationship using Linear Regression, evaluate its predictive accuracy on unseen test data, and expose the trained model through a clear, interpretable web interface without leaking target information or retraining at inference time.

---

## Project Objectives

1. Organize the project into modular directories separating data, source scripts, trained artifacts, evaluation outputs, and UI code.
2. Generate a clean, reproducible synthetic dataset of `300` student records with zero missing values or duplicates.
3. Validate data integrity and uncover feature-target relationships through EDA visualizations.
4. Train a Scikit-learn `LinearRegression` model strictly on an `80%` training split (`240` records) and evaluate generalization on the remaining `20%` (`60` records).
5. Build a portable Streamlit application (`app.py`) that loads the saved `.joblib` model, displays bounded `[0, 100]` predictions with driver explanations, and presents evaluation charts and model limitations transparently.

---

## Key Features

- **Reproducible Data Pipeline (`src/generate_data.py`):** Uses a fixed NumPy seed (`RANDOM_SEED = 42`) and validates row counts, nulls, duplicates, and domain bounds.
- **Automated Data Quality & EDA (`src/eda.py`):** Verifies schema and bounds without modifying the source CSV and exports five Matplotlib visualizations to `results/charts/`.
- **Leakage-Free Training & Serialization (`src/train_model.py`):** Fits solely on `240` training rows, saves the `60`-row test split (`results/test_data.csv`), and verifies exact parameter parity after `joblib.load()`.
- **Held-Out Evaluation (`src/evaluate_model.py`):** Computes `R²`, `MAE`, `RMSE`, and `MSE`, saves test predictions (`results/predictions.csv`), and renders `results/charts/actual_vs_predicted.png`.
- **Interactive Streamlit Dashboard (`app.py`):**
  - Custom Botanical Academic theme (`#F5F4EF`, `#FAF9F5`, `#1E2621`, `#5C6860`, `#2D6A4F`, `#3A6B54`, `#D8E8DF`, `#C86D51`).
  - Five bounded input sliders (`0–10`, `0–100`, `0–100`, `0–12`, `0–100`) passed in exact training column order.
  - Explicit `[0, 100]` output bounding notice when raw linear predictions exceed `0–100`.
  - Status badges (`On Track`, `Moderate`, `Attention Needed`), cohort-relative feature contribution explanation, Project Information card, embedded Actual vs. Predicted plot, and Model Insights & Field Notes.

---

## Technologies Used

| Category | Tools & Libraries |
| --- | --- |
| **Language** | Python 3 |
| **Data & Numerical Computing** | Pandas, NumPy |
| **Machine Learning & Metrics** | Scikit-learn (`LinearRegression`, `train_test_split`, `sklearn.metrics`) |
| **Model Persistence** | Joblib |
| **Visualization** | Matplotlib |
| **Web Interface** | Streamlit |
| **IDE & Version Control** | IntelliJ IDEA (with shared Run Configuration), Git & GitHub |

---

## Project Architecture & Workflow

```text
src/generate_data.py  ──▶  data/student_data.csv (300 rows, 6 cols)
                                  │
        ┌─────────────────────────┴──────────────────────────┐
        ▼                                                    ▼
   src/eda.py                                       src/train_model.py
   └─▶ results/charts/*.png (5 EDA plots)           ├─▶ models/linear_regression_model.joblib (240 train rows)
                                                    └─▶ results/test_data.csv (60 held-out test rows)
                                                               │
                                                               ▼
                                                    src/evaluate_model.py
                                                    ├─▶ results/predictions.csv
                                                    └─▶ results/charts/actual_vs_predicted.png
                                                               │
                                                               ▼
                                                            app.py
                                                    (Streamlit inference & evaluation UI)
```

---

## Dataset Description

- **File:** `data/student_data.csv`
- **Size:** `300` records, `6` numerical columns (`float64`)
- **Origin:** Purely **synthetic sample data** generated by `src/generate_data.py` with `RANDOM_SEED = 42`
- **Quality Verification (`src/eda.py`):** `0` missing values, `0` duplicate records, `0` out-of-range values

### Dataset Features and Target

| Column | Role | Allowed Range | Mean | Std Dev | Min | Max |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `study_hours` | Feature | `0.0 – 10.0` hrs/day | `4.91` | `1.93` | `0.00` | `10.00` |
| `attendance` | Feature | `0.0 – 100.0` % | `72.10` | `11.98` | `34.15` | `100.00` |
| `previous_marks` | Feature | `0.0 – 100.0` | `65.83` | `14.22` | `24.50` | `100.00` |
| `sleep_hours` | Feature | `0.0 – 12.0` hrs/day | `6.91` | `1.22` | `3.79` | `10.81` |
| `assignments_completed` | Feature | `0.0 – 100.0` % | `74.53` | `11.92` | `43.20` | `100.00` |
| `final_marks` | **Target** | `0.0 – 100.0` | `65.81` | `10.16` | `33.66` | `94.26` |

---

## Data Generation and Preprocessing

1. **Leakage-Free Synthetic Generation (`src/generate_data.py`):**
   - Predictor features (`study_hours`, `previous_marks`, `sleep_hours`, `attendance`, `assignments_completed`) are sampled first using `np.random.default_rng(42)`, with realistic positive correlations between `study_hours`, `attendance`, and `assignments_completed`.
   - The target `final_marks` is then computed linearly from the predictors plus zero-mean Gaussian exam variation (`scale=4.0`), clipped to `[0.0, 100.0]`, and rounded to two decimal places.
2. **Validation Guardrails:**
   - `validate_dataset()` enforces exact shape `(300, 6)`, zero nulls, zero duplicates, and strict compliance with `COLUMN_BOUNDS`.
   - `src/eda.py` re-verifies all quality checks in read-only mode without altering `data/student_data.csv`.

---

## Exploratory Data Analysis

Running `src/eda.py` computed the Pearson correlation matrix across all `300` records and exported five Matplotlib charts under `results/charts/`:

- **Correlations with `final_marks`:**
  - `study_hours`: $r = 0.718$ (strong positive linear relationship)
  - `assignments_completed`: $r = 0.551$ (moderate positive)
  - `previous_marks`: $r = 0.538$ (moderate positive)
  - `attendance`: $r = 0.493$ (moderate positive)
  - `sleep_hours`: $r = -0.068$ (very weak / negligible direct linear correlation)
- **Cross-Feature Relationships:** `study_hours` correlates positively with `assignments_completed` ($r = 0.591$) and `attendance` ($r = 0.527$).

| Distribution of Final Marks | Correlation Heatmap |
| :---: | :---: |
| ![Distribution of Final Marks](results/charts/marks_distribution.png) | ![Correlation Heatmap](results/charts/correlation_heatmap.png) |

| Study Hours vs. Final Marks | Attendance vs. Final Marks | Previous Marks vs. Final Marks |
| :---: | :---: | :---: |
| ![Study Hours vs. Final Marks](results/charts/study_hours_vs_marks.png) | ![Attendance vs. Final Marks](results/charts/attendance_vs_marks.png) | ![Previous Marks vs. Final Marks](results/charts/previous_marks_vs_marks.png) |

---

## Machine Learning Model – Linear Regression

The project uses Scikit-learn's Ordinary Least Squares `LinearRegression` model, modeling `final_marks` as:

$$\hat{y} = \beta_0 + \beta_1(\text{study\_hours}) + \beta_2(\text{attendance}) + \beta_3(\text{previous\_marks}) + \beta_4(\text{sleep\_hours}) + \beta_5(\text{assignments\_completed})$$

**Learned Parameters (`models/linear_regression_model.joblib`):**

- **Intercept ($\beta_0$):** `1.834610`

| Feature | Coefficient |
| --- | ---: |
| `study_hours` | `2.751923` |
| `attendance` | `0.179279` |
| `previous_marks` | `0.381575` |
| `sleep_hours` | `0.428574` |
| `assignments_completed` | `0.130882` |

---

## Model Training and Testing

In `src/train_model.py`:

- **Train / Test Split:** `80%` training (`240` samples) and `20%` testing (`60` samples) via `train_test_split(..., test_size=0.2, random_state=42)`.
- **Strict Fit Isolation:** `model.fit(X_train, y_train)` executes exclusively on the `240` training rows.
- **Test Split Persistence:** The `60` held-out rows (`X_test` + `y_test`) are saved to `results/test_data.csv`.
- **Serialization Verification:** `save_and_verify_model()` dumps the fitted estimator to `models/linear_regression_model.joblib` (`1,023` bytes), reloads it with `joblib.load()`, and verifies exact equality of `intercept_` and `coef_`.

---

## Model Evaluation

`src/evaluate_model.py` loads `models/linear_regression_model.joblib` and evaluates it on the `60` held-out test records in `results/test_data.csv` (see [evaluation.md](evaluation.md) for the complete evaluation and test log):

| Metric | Verified Value |
| --- | ---: |
| **Test R² Score** | `0.8341` |
| **Test MAE** | `3.1511` |
| **Test RMSE** | `3.9332` |
| **Test MSE** | `15.4698` |

- **Saved Predictions:** `results/predictions.csv` (`60` actual vs. predicted pairs).
- **Evaluation Observation:** Predictions deviate from actual `final_marks` by `3.15` marks on average (`MAE = 3.1511`), and the model explains `83.41%` of the variance in `final_marks` on the unseen test split.

![Actual vs. Predicted Final Marks](results/charts/actual_vs_predicted.png)

---

## Application Screenshots

All screenshots below were captured directly from the live running Streamlit application (`http://127.0.0.1:8501`):

### Application Home Page & Logo Banner
![Application Home Page](screenshots/01_home_page.png)

### Student Input Sliders & Prediction Result with Explanation
| Student Habit & Academic Inputs | Predicted Final Marks & Explanation |
| :---: | :---: |
| ![Student Input Controls](screenshots/02_input_controls.png) | ![Prediction Result and Explanation](screenshots/03_prediction_result.png) |

### Project Information & Evaluation Chart
| Project Information Card | Actual vs. Predicted Evaluation Chart |
| :---: | :---: |
| ![Project Information](screenshots/04_project_information.png) | ![Actual vs. Predicted Chart](screenshots/05_evaluation_chart.png) |

### Model Insights & Field Notes
![Model Insights and Field Notes](screenshots/06_model_insights.png)

---

## Prediction Process and Sample Output

1. The user adjusts the five sliders in `app.py` and clicks **Predict Final Marks**.
2. Inputs are assembled into a single-row Pandas `DataFrame` in exact training column order (`study_hours`, `attendance`, `previous_marks`, `sleep_hours`, `assignments_completed`).
3. `model.predict(input_df)` returns the raw linear estimate.
4. If the raw output falls outside `[0.0, 100.0]`, `app.py` flags it with a **Bounds Applied** notice and clamps the displayed score to `[0, 100]` (`np.clip`).
5. `classify_status()` assigns a status badge (`On Track` for $\ge 75$, `Moderate` for $50\text{–}74.99$, `Attention Needed` for $< 50$), and `build_prediction_explanation()` identifies the top two feature drivers relative to dataset averages.

**Observed Sample Output (Default Inputs):**
- **Inputs:** `study_hours = 5.0`, `attendance = 75.0`, `previous_marks = 68.0`, `sleep_hours = 7.0`, `assignments_completed = 75.0`
- **Predicted Score:** `67.80 / 100` (`Moderate`)
- **Explanation:** *"This forecast places the student in the **Moderate** band. Relative to the cohort average, the strongest drivers for this prediction are Previous Marks (+0.83 marks above dataset average) and Attendance Percentage (+0.52 marks above dataset average)."*

**Observed Boundary Handling Example (Maximum Inputs):**
- **Inputs:** `study_hours = 10.0`, `attendance = 100.0`, `previous_marks = 100.0`, `sleep_hours = 12.0`, `assignments_completed = 100.0`
- **Raw Output:** `103.67` $\rightarrow$ **Bounded Output:** `100.00` (with explicit **Bounds Applied** banner).

---

## Project Folder Structure

```text
student-marks-prediction/
├── .idea/
│   └── runConfigurations/
│       └── Student_Marks_Prediction.xml   # Shared IntelliJ IDEA Run Configuration
├── assets/
│   └── logo.png                           # Project header banner logo
├── data/
│   └── student_data.csv                   # Synthetic 300-record dataset
├── models/
│   └── linear_regression_model.joblib     # Serialized Scikit-learn LinearRegression model
├── notebooks/                             # Empty directory reserved for exploratory notebooks
├── results/
│   ├── charts/
│   │   ├── actual_vs_predicted.png        # Held-out actual vs. predicted scatter plot
│   │   ├── attendance_vs_marks.png        # EDA scatter plot
│   │   ├── correlation_heatmap.png        # EDA Pearson correlation heatmap
│   │   ├── marks_distribution.png         # EDA distribution histogram of final_marks
│   │   ├── previous_marks_vs_marks.png    # EDA scatter plot
│   │   └── study_hours_vs_marks.png       # EDA scatter plot
│   ├── predictions.csv                    # 60 held-out actual vs. predicted values
│   └── test_data.csv                      # 60 held-out test records from train/test split
├── screenshots/
│   ├── 01_home_page.png                   # Home page with banner and description
│   ├── 02_input_controls.png              # Five input sliders and Predict button
│   ├── 03_prediction_result.png           # Prediction score, badge, and explanation box
│   ├── 04_project_information.png         # Project metadata and test metrics card
│   ├── 05_evaluation_chart.png            # Interactive evaluation plot inside app
│   └── 06_model_insights.png              # Model Insights & Field Notes card
├── src/
│   ├── generate_data.py                   # Generates data/student_data.csv (seed=42)
│   ├── eda.py                             # Runs data quality checks & exports EDA charts
│   ├── train_model.py                     # Splits data, trains LinearRegression, saves model
│   └── evaluate_model.py                  # Evaluates saved model & exports metrics/plot
├── .gitignore                             # Excludes Python caches, venvs, and local IDE state
├── app.py                                 # Streamlit web application entry point
├── evaluation.md                          # Detailed evaluation and test verification report
├── README.md                              # Project documentation
└── requirements.txt                       # Python dependencies for local & cloud execution
```

---

## Installation and Setup

1. Clone or open the project directory (`student-marks-prediction/`).
2. *(Recommended)* Create and activate a Python 3 virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
3. Install dependencies from `requirements.txt`:
   ```powershell
   pip install -r requirements.txt
   ```
4. *(Optional — artifacts already exist)* Re-run the pipeline scripts from the project root if needed:
   ```powershell
   python src/generate_data.py
   python src/eda.py
   python src/train_model.py
   python src/evaluate_model.py
   ```
5. Launch the Streamlit application locally:
   ```powershell
   python -m streamlit run app.py
   ```

---

## Running the Application in IntelliJ IDEA

1. Open `student-marks-prediction` in **IntelliJ IDEA**.
2. Verify the Python interpreter under **File > Project Structure... > Project > SDK** (pointing to your Python 3 interpreter, e.g., `C:\Program Files\Python313\python.exe`).
3. Select the shared Run Configuration **Student Marks Prediction** from the top-right **Run Configurations** menu (defined in `.idea/runConfigurations/Student_Marks_Prediction.xml` with module `streamlit`, parameters `run app.py`, and working directory `$PROJECT_DIR$`).
4. Click **Run** (`Shift + F10`) to start Streamlit directly and open the local URL printed in the Run console (typically `http://localhost:8501`).

---

## Live Deployment

- **Current Status:** **Not yet deployed** (no GitHub repository or Streamlit Community Cloud app has been published yet).
- **Live Application URL:** `[Pending Deployment — Add Streamlit Community Cloud URL here after deployment]`

### Readiness Verified

- `requirements.txt` includes all required runtime packages (`pandas`, `numpy`, `scikit-learn`, `joblib`, `matplotlib`, `streamlit`).
- `app.py` uses `Path(__file__).resolve().parent` for all asset, model, and evaluation file paths—zero hardcoded local machine paths.
- Matplotlib runs with `matplotlib.use("Agg")` for headless Linux container compatibility on Streamlit Community Cloud.
- `.gitignore` keeps caches and user-specific IDE files out of Git while tracking `app.py`, `requirements.txt`, `assets/logo.png`, `models/linear_regression_model.joblib`, `data/student_data.csv`, `results/`, and `screenshots/`.

### Steps to Deploy on GitHub & Streamlit Community Cloud

1. **Initialize Git and Push to GitHub** (from the project root):
   ```powershell
   git init
   git add .
   git commit -m "Add Student Marks Prediction project and documentation"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo-name>.git
   git push -u origin main
   ```
2. **Deploy on Streamlit Community Cloud:**
   - Sign in to [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
   - Click **New app**.
   - Select your repository (`<your-username>/<your-repo-name>`), branch (`main`), and main file path (`app.py`).
   - Click **Deploy!** and wait for dependency installation from `requirements.txt`.
3. Once the live app URL is assigned, replace the placeholder above with the deployed URL.

---

## Limitations and Future Improvements

### Limitations

- **Synthetic Data Scope:** Trained on `300` synthetic records rather than real institutional student cohorts.
- **Linearity Assumption:** Linear Regression models additive effects and cannot capture diminishing returns or non-linear interactions (e.g., severe sleep deprivation or burnout).
- **Omitted Real-World Variables:** Factors such as exam difficulty, subject complexity, teaching quality, and personal health are outside the five tracked features.
- **Unbounded Linear Hyperplane:** Raw predictions can exceed `[0, 100]` at extreme combinations, requiring explicit UI clipping.

### Future Improvements

- Evaluate on real, anonymized educational datasets where available.
- Benchmark regularized (`Ridge`, `Lasso`) and non-linear (`RandomForestRegressor`, `GradientBoostingRegressor`) models against the Linear Regression baseline.
- Add automated `pytest` suites covering data schema validation, model inference, and UI state transitions in CI.

---

## Learning Outcomes & Skills Applied

Skills genuinely demonstrated in this codebase:

- **Python 3** — Modular script design, type annotations, `pathlib` cross-platform path handling.
- **Pandas & NumPy** — Synthetic data generation with fixed seeds, DataFrame validation, descriptive statistics, and feature-target separation.
- **Scikit-learn & Linear Regression** — Train/test splitting (`random_state=42`), fitting `LinearRegression`, and evaluating `R²`, `MAE`, `RMSE`, and `MSE`.
- **Joblib** — Model serialization and parameter verification on reload.
- **Data Cleaning & Validation** — Programmatic checks for missing values, duplicates, and domain bounds.
- **Exploratory Data Analysis & Visualization (Matplotlib)** — Distribution histograms, scatter plots, Pearson correlation heatmaps, and Actual vs. Predicted diagnostic charts.
- **Streamlit** — Custom CSS theming, caching (`@st.cache_resource`, `@st.cache_data`), session state, bounded input sliders, and interactive inference UX.
- **Git & GitHub / IDE Workflow** — Deployment preparation (`.gitignore`, portable paths, `requirements.txt`) and shared IntelliJ IDEA Run Configuration setup.

---

## Author & Project Credits

- **Project:** Student Marks Prediction (Machine Learning & Streamlit Web Application)
- **Dataset & Model Notice:** All dataset rows are synthetic sample data generated for educational demonstration; predictions are advisory estimates only and do not guarantee actual examination results.
