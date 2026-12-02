# Credit Risk Assessment — Loan Default Prediction

> An end-to-end machine learning project: from raw lending data and exploratory analysis, through a calibrated XGBoost model, to a FastAPI service with a custom HTML/CSS/JS interface.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-model-EC6B23)
![scikit--learn](https://img.shields.io/badge/scikit--learn-pipelines-F7931E?logo=scikitlearn&logoColor=white)
![Frontend](https://img.shields.io/badge/Frontend-HTML%20%7C%20CSS%20%7C%20JS-a3e635)

![Application screenshot](docs/screenshots/ui-borderline.png)

---

## Table of contents

1. [Overview](#1-overview)
2. [Project story (STAR framework)](#2-project-story-star-framework)
3. [Resume bullets (Google XYZ formula)](#3-resume-bullets-google-xyz-formula)
4. [Results at a glance](#4-results-at-a-glance)
5. [Project structure](#5-project-structure)
6. [Dataset and data dictionary](#6-dataset-and-data-dictionary)
7. [Exploratory data analysis: key findings](#7-exploratory-data-analysis-key-findings)
8. [Data cleaning](#8-data-cleaning)
9. [Modelling approach](#9-modelling-approach)
10. [Model performance](#10-model-performance)
11. [Model interpretation](#11-model-interpretation)
12. [API reference](#12-api-reference)
13. [Web interface](#13-web-interface)
14. [Getting started](#14-getting-started)
15. [Deployment with Docker](#15-deployment-with-docker)
16. [Limitations and responsible use](#16-limitations-and-responsible-use)
17. [Roadmap](#17-roadmap)
18. [Author and license](#18-author-and-license)

---

## 1. Overview

**Business problem.** A lender wants to estimate, at the time of a loan application, how likely the applicant is to **default**, so that high-risk applications can be reviewed more carefully or priced differently.

**Solution.** A binary classifier trained on about 31,500 historical loans. It outputs a **calibrated probability of default** and a **Low Risk / High Risk** decision using a threshold tuned for the best precision/recall balance. The model is served through a REST API and a browser interface.

| | |
|---|---|
| **Task** | Binary classification (supervised) |
| **Target** | `loan_status` — `1` = defaulted, `0` = repaid |
| **Inputs** | 11 applicant, loan and credit-history features |
| **Model** | XGBoost inside a scikit-learn pipeline, sigmoid-calibrated |
| **Class balance** | 21.6% defaults / 78.4% repaid (imbalanced) |
| **Serving** | FastAPI (`POST /predict`) + static HTML/CSS/JS front end |

---

## 2. Project story (STAR framework)

The whole project on one page: **S**ituation, **T**ask, **A**ction, **R**esult. Each step links to the section holding the detailed evidence.

### S — Situation

- Lenders lose money when borrowers default. In this dataset of 32,581 historical loans, roughly **1 in 5 loans defaulted** (21.6% after cleaning).
- The data is **imbalanced**: a rule that always says "repaid" is about 78% accurate yet catches zero defaulters, so accuracy alone would hide a useless model.
- The raw data was **messy**: 165 duplicate rows, impossible values (ages up to 144, 123 years of employment), 3,116 missing interest rates and 895 missing employment lengths.
- A lender needs a consistent, data-driven risk estimate at application time, not case-by-case judgement.

### T — Task

Own the project end to end, as a data analyst and ML engineer would:

1. **Understand** what drives default (exploratory analysis).
2. **Predict** the probability that an applicant defaults, with success measured by ROC-AUC and PR-AUC on unseen loans, an explicit precision/recall trade-off, and **calibrated** probabilities (a predicted 30% should mean about 30%).
3. **Deliver** the model so a non-technical person can use it: a REST API and a web interface.
4. **Document** it so anyone can reproduce and critique it.

### A — Action

| # | What I did | Why | Details |
|---|---|---|---|
| 1 | Profiled the data and measured default rate by every feature, plus correlations | Find the real drivers before modelling | [Section 7](#7-exploratory-data-analysis-key-findings) |
| 2 | Cleaned the data: removed 165 duplicates, 5 invalid ages and 889 rows failing the employment check, leaving 31,522 loans | Impossible values distort the model | [Section 8](#8-data-cleaning) |
| 3 | Built leak-free scikit-learn pipelines (imputation, scaling, one-hot encoding) on a stratified 80/20 split (25,217 train / 6,305 test) | Preprocessing fitted on training data only prevents leakage | [Section 9](#9-modelling-approach) |
| 4 | Handled imbalance with class weights (`scale_pos_weight` about 3.63) and judged models by precision, recall, F1 and PR-AUC | Accuracy is misleading at 22% positives | [Section 9](#9-modelling-approach) |
| 5 | Benchmarked logistic regression against XGBoost with 5-fold cross-validation | A simple baseline shows what the complex model earns | [Section 10](#10-model-performance) |
| 6 | Tuned XGBoost: 150 random-search candidates x 5 folds, optimising average precision | Average precision suits an imbalanced target | [Section 9](#9-modelling-approach) |
| 7 | Calibrated probabilities (sigmoid, 5-fold) and chose the F1-optimal threshold (0.589) | The app shows a probability, so it must be trustworthy | [Section 10](#10-model-performance) |
| 8 | Interpreted and stress-tested the model: permutation importance, SHAP, and a test with the lender-assigned fields removed | Check what the model relies on and whether it leaks | [Section 11](#11-model-interpretation) |
| 9 | Shipped it: FastAPI `POST /predict`, an HTML/CSS/JS interface with automatic loan-to-income, validation and out-of-range warnings, and a Dockerfile | A model nobody can use delivers no value | [Sections 12](#12-api-reference), [13](#13-web-interface), [15](#15-deployment-with-docker) |
| 10 | Reviewed my own work and logged the weaknesses I found (test-set threshold, missing-value filter, lender-assigned inputs) | Honest limits make results credible | [Sections 16](#16-limitations-and-responsible-use), [17](#17-roadmap) |

### R — Result

| Outcome | Evidence |
|---|---|
| Final model reaches **ROC-AUC 0.952** and **PR-AUC 0.909** on 6,305 unseen loans | [Section 4](#4-results-at-a-glance) |
| At the chosen threshold: **94.1% precision, 75.6% recall, F1 0.838** | [Section 10](#10-model-performance) |
| XGBoost beat the logistic-regression baseline: precision **0.55 to 0.79** at similar recall (5-fold CV) | [Section 10.1](#10-model-performance) |
| Probabilities are well calibrated (Brier score 0.053) | [Section 10](#10-model-performance) |
| **Business insight:** default rate jumps from 22% to **69%** once a loan exceeds about 30% of income, and from 20% to **59%** between grade C and grade D | [Section 7](#7-exploratory-data-analysis-key-findings) |
| A working API and web interface, containerised with Docker | [Sections 12](#12-api-reference) to [15](#15-deployment-with-docker) |
| Stress test: without the two lender-assigned inputs, ROC-AUC only falls from 0.952 to 0.908 | [Section 11](#11-model-interpretation) |

**What I would improve** (full list in the [Roadmap](#17-roadmap)): choose the threshold on training data instead of the test set, keep the rows with missing employment length instead of dropping them, and retrain an application-time model without lender-assigned fields.

---

## 3. Resume bullets (Google XYZ formula)

Google's recruiting guidance recommends this structure for every resume bullet:

> **Accomplished [X], as measured by [Y], by doing [Z].**

**X** is the outcome, **Y** is a number that proves it, and **Z** is the method. The bullets below use only figures from this project's [results](#4-results-at-a-glance). Pick three or four for a resume.

1. **Built** an end-to-end loan-default prediction system that scores applicants with **ROC-AUC 0.95 and F1 0.84 on 6,305 unseen loans**, by designing leak-free scikit-learn pipelines, tuning 150 XGBoost candidates with 5-fold cross-validation and calibrating the output probabilities.
2. **Raised** default-detection precision from **0.55 to 0.79** (5-fold CV, similar recall) over a logistic-regression baseline, by moving to class-weighted XGBoost for a 22%-positive imbalanced target.
3. **Identified** that default rates jump from **22% to 69%** when a loan exceeds 30% of income, across **31,522 cleaned loans**, by profiling default rate for every feature and turning the findings into rule-based risk flags in the interface.
4. **Delivered** a REST API and responsive web interface returning a calibrated default probability (**Brier score 0.053**) and a Low/High decision in one request, by building a FastAPI service, a vanilla HTML/CSS/JS front end with input validation, and a Docker image.
5. **Validated** model robustness, showing ROC-AUC only drops from **0.95 to 0.91** without lender-assigned fields (grade, interest rate), by running a feature-ablation study to check for leakage.
6. **Cleaned** a raw dataset of **32,581 loans** to 31,522 reliable records, by removing duplicates, impossible ages and employment lengths, and handling missing values inside the pipeline.

**How bullet 1 maps to the formula**

| Part | Content |
|---|---|
| **X** (accomplished) | Built an end-to-end loan-default prediction system |
| **Y** (measured by) | ROC-AUC 0.95 and F1 0.84 on 6,305 unseen loans |
| **Z** (by doing) | Leak-free pipelines, 150-candidate XGBoost tuning with 5-fold CV, probability calibration |

**Short versions** (one line, for ATS-friendly resumes and LinkedIn):

- Credit Risk ML System: XGBoost + FastAPI + HTML/CSS/JS; ROC-AUC 0.95, F1 0.84 on 6,305 held-out loans.
- Credit Risk ML System: calibrated probabilities (Brier 0.053), SHAP explanations, Dockerised API.

**Rules for keeping these bullets honest**

- **Do not claim business impact** (money saved, losses reduced). The project never measured it, and an interviewer will ask how you know.
- **Say "built" or "delivered", not "deployed to production".** It runs locally and in Docker, but it is not a live service with real users.
- **Lead with ROC-AUC** rather than precision or recall. The threshold was selected on the test set, so threshold-dependent metrics are slightly optimistic (see [Limitations](#16-limitations-and-responsible-use)). Be ready to say so if asked.

### 60-second interview answer (STAR script)

> "Lenders lose money on defaults, and in my dataset about one in five of 32,000 loans defaulted, which made plain accuracy misleading *(Situation)*. My task was to build a system that estimates default probability at application time and that a non-technical user could actually use *(Task)*. I analysed the data, finding that default risk jumps sharply once a loan passes 30% of income, then cleaned it, built leak-free pipelines, and compared logistic regression with a tuned, calibrated XGBoost model. I picked the decision threshold from the precision-recall curve and shipped it as a FastAPI service with a web interface *(Action)*. The final model reaches 0.95 ROC-AUC on unseen loans. I also tested what happens without the lender-assigned fields, and it still scores 0.91, and I documented the limitations I found, such as choosing the threshold on the test set *(Result)*."

---

## 4. Results at a glance

Evaluated on a held-out test set of **6,305 loans** (1,362 defaults) that the model never saw during training or hyper-parameter tuning (the decision threshold was chosen on it; see the note in section 10.3).

| Metric | Value |
|---|---|
| ROC-AUC | **0.952** |
| PR-AUC (average precision) | **0.909** |
| Precision (defaults flagged correctly) | **94.1%** |
| Recall (defaults caught) | **75.6%** |
| F1-score | **0.838** |
| Accuracy | 93.7% |
| Brier score (probability quality, lower is better) | 0.053 |

Decision threshold: **0.589**. See [Model performance](#10-model-performance) for the confusion matrix, the model comparison and an honest note on how the threshold was chosen.

---

## 5. Project structure

```text
credit-risk-assessment/
├── main.py                      # FastAPI app: loads the model, exposes POST /predict, serves the UI
├── credit_risk_model.pkl        # Trained, calibrated XGBoost pipeline (joblib)
├── best_threshold.pkl           # Decision threshold (joblib, float)
├── Credit_Risk.ipynb            # Full workflow: EDA -> cleaning -> modelling -> evaluation -> export
├── credit_risk_dataset.csv      # Raw dataset (32,581 rows)
├── static/                      # Front end, served by FastAPI at "/"
│   ├── index.html
│   ├── style.css
│   └── script.js
├── docs/
│   └── screenshots/             # Images used in this README
├── requirements.txt             # Runtime dependencies
├── requirements-notebook.txt    # Extra packages to re-run the notebook
├── Dockerfile
└── README.md
```

> `main.py` loads both `.pkl` files and the `static/` folder using relative paths, so start the server **from the project root**.

---

## 6. Dataset and data dictionary

The dataset contains **32,581 loan records and 12 columns**. Each row is one loan with the borrower's profile and whether the loan ended in default.

| Column | Type | Role | Description | Observed range / values |
|---|---|---|---|---|
| `person_age` | int | Input | Applicant age in years | 20 – 94 (after cleaning) |
| `person_income` | int | Input | Annual income (USD) | 4,000 – 2,039,784; median 56,000 |
| `person_home_ownership` | category | Input | Housing situation | `RENT`, `MORTGAGE`, `OWN`, `OTHER` |
| `person_emp_length` | float | Input | Years in current employment | 0 – 41 |
| `loan_intent` | category | Input | Purpose of the loan | `EDUCATION`, `MEDICAL`, `VENTURE`, `PERSONAL`, `DEBTCONSOLIDATION`, `HOMEIMPROVEMENT` |
| `loan_grade` | category | Input | Lender-assigned grade, A (best) to G (worst) | `A` – `G` |
| `loan_amnt` | int | Input | Loan amount (USD) | 500 – 35,000; median 8,000 |
| `loan_int_rate` | float | Input | Interest rate (%) | 5.42 – 23.22 |
| `loan_percent_income` | float | Input | Loan amount ÷ annual income | 0.00 – 0.83 |
| `cb_person_default_on_file` | category | Input | Previous default recorded at the credit bureau | `Y`, `N` |
| `cb_person_cred_hist_length` | int | Input | Length of credit history in years | 2 – 30 |
| **`loan_status`** | int | **Target** | **1 = default, 0 = repaid** | 21.6% ones |

**Missing values (raw data):** `loan_int_rate` has 3,116 missing values (9.6%) and `person_emp_length` has 895 (2.7%). All other columns are complete.

---

## 7. Exploratory data analysis: key findings

All default rates below are computed on the cleaned data (31,522 loans, overall default rate **21.6%**).

### 7.1 The target is imbalanced

About 1 in 5 loans defaults. A model that always predicts "repaid" would be 78% accurate and useless, so **accuracy is not a suitable headline metric**. This project uses precision, recall, F1, PR-AUC and class weighting instead.

### 7.2 What separates defaulters from non-defaulters

| Feature | Segment | Default rate |
|---|---|---|
| **Loan grade** | A / B / C | 9.6% / 16.0% / 20.3% |
| | D / E / F / G | 58.8% / 64.2% / 70.3% / 98.4% (G has only 64 loans) |
| **Loan as % of income** | up to 10% | 11.7% |
| | 20 – 30% | 21.7% |
| | **30 – 40%** | **69.0%** |
| | above 40% | 74.8% |
| **Interest rate** | up to 8% | 8.9% |
| | 12 – 14% | 20.8% |
| | **14 – 16%** | **47.0%** |
| | above 16% | 62.6% |
| **Home ownership** | Own / Mortgage | 6.9% / 12.5% |
| | Rent / Other | 31.1% / 31.1% |
| **Annual income** | up to $25k | 51.6% |
| | $60k – $80k | 15.8% |
| | above $80k | 9.4% |
| **Loan purpose** | Venture / Education | 14.7% / 17.0% |
| | Debt consolidation | 28.4% |
| **Previous default on file** | No / Yes | 18.1% / 37.6% |
| **Employment length** | 1 year or less / over 10 years | 27.9% / 16.2% |

### 7.3 Patterns worth noting

- **Risk is not linear, it has cliffs.** Default rates jump sharply once the loan exceeds roughly 30% of income, once the rate passes about 14%, and from grade C to grade D (20% to 59%). This is why a tree-based model beats logistic regression here.
- **Correlation with the target** (Pearson): `loan_percent_income` +0.38, `loan_int_rate` +0.34, `loan_amnt` +0.11, `person_income` −0.17, `person_emp_length` −0.09. Age and credit-history length are almost uncorrelated with default.
- **Features are related to each other.** `loan_percent_income` is exactly `loan_amnt ÷ person_income`, and `loan_int_rate` rises with `loan_grade` (mean 7.4% for grade A to 20.3% for grade G).
- **Missing interest rates are spread evenly across grades** (about 8–11% missing in every grade), so they are handled with median imputation inside the pipeline.
- **Outliers in the raw data:** ages up to 144, employment length up to 123 years, and incomes up to $6 million. The age and employment-length errors are removed during cleaning.

---

## 8. Data cleaning

| Step | Rule | Rows removed | Rows remaining |
|---|---|---|---|
| Start | Raw file | — | 32,581 |
| 1 | Drop exact duplicate rows | 165 | 32,416 |
| 2 | Keep ages 18 – 99 | 5 | 32,411 |
| 3 | Keep rows where employment length ≤ age | 889 | **31,522** |
| 4 | Keep loan amount > 0 | 0 | 31,522 |

**Heads-up on step 3.** In pandas, comparing a missing value (`NaN`) with a number evaluates to `False`, so this filter also silently removes every row with a missing employment length. Of the 889 rows dropped, **887 were missing values, not impossible values**. Those rows had a notably higher default rate (31.7% against 21.9% overall), so removing them slightly changes the population the model learns from. See the [Roadmap](#17-roadmap) for the one-line fix.

---

## 9. Modelling approach

```text
raw CSV -> cleaning -> stratified 80/20 split -> preprocessing pipeline -> XGBoost
        -> hyper-parameter search -> probability calibration -> threshold selection -> export (.pkl)
```

1. **Split.** 80/20 stratified split with `random_state=42`: 25,217 training rows (5,445 defaults) and 6,305 test rows (1,362 defaults). Stratification keeps the default rate identical in both.
2. **Preprocessing** (`ColumnTransformer`, fitted on training data only, so there is no leakage):
   - Numeric: median imputation (plus standard scaling for logistic regression only).
   - Categorical: constant imputation (`"Missing"`) then one-hot encoding with `handle_unknown="ignore"`.
3. **Class imbalance.** Handled with class weights instead of resampling: `class_weight="balanced"` for logistic regression and `scale_pos_weight ≈ 3.63` (negatives ÷ positives) for XGBoost.
4. **Baseline.** Logistic regression, as a simple benchmark to beat.
5. **Validation.** 5-fold stratified cross-validation on the training set (ROC-AUC, accuracy, precision, recall, F1).
6. **Tuning.** `RandomizedSearchCV` with 150 candidates and 5-fold CV, optimising **average precision** (the right objective for an imbalanced target).
7. **Calibration.** `CalibratedClassifierCV` (sigmoid / Platt scaling, 5 folds) so that a predicted 30% really means roughly a 30% default rate.
8. **Threshold.** The cut-off that maximises F1 on the precision-recall curve: **0.589**.

**Final XGBoost settings** (from the tuned estimator inside the saved model): `n_estimators=532`, `max_depth=4`, `learning_rate≈0.14`, `subsample≈0.95`, `colsample_bytree≈0.90`, `min_child_weight=8`, `gamma≈0.19`.

---

## 10. Model performance

### 10.1 Model comparison

| Model | Evaluation | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 5-fold CV | 0.871 | 0.545 | 0.778 | 0.641 |
| XGBoost (baseline settings) | 5-fold CV | 0.939 | 0.791 | 0.786 | 0.788 |
| Logistic regression | Test set, threshold 0.5 | — | 0.56 | 0.79 | 0.65 |
| XGBoost, tuned | Test set, threshold 0.5 | — | 0.79 | 0.81 | 0.80 |
| **Final: tuned + calibrated, threshold 0.589** | **Test set** | **0.952** | **0.941** | **0.756** | **0.838** |

XGBoost improves F1 from 0.65 to roughly 0.80+ over logistic regression, confirming that the non-linear patterns in section 7 matter.

### 10.2 Final model: confusion matrix (test set, threshold 0.589)

|  | Predicted: repaid | Predicted: default |
|---|---|---|
| **Actual: repaid** | 4,878 (TN) | 65 (FP) |
| **Actual: default** | 332 (FN) | 1,030 (TP) |

### 10.3 Choosing a threshold is a business decision

The F1-optimal threshold favours precision: it rarely rejects a good applicant (65 false alarms) but **misses about 24% of real defaulters** (332 of 1,362). A lender who loses more money on a missed default than on a declined good customer should lower the threshold:

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.30 | 0.799 | 0.817 | 0.808 |
| 0.40 | 0.855 | 0.793 | 0.823 |
| 0.50 | 0.907 | 0.767 | 0.831 |
| **0.589 (deployed)** | **0.940** | **0.756** | **0.838** |
| 0.70 | 0.961 | 0.738 | 0.835 |

> **Methodology note.** The threshold was selected on the same test set it is evaluated on, so the headline precision, recall and F1 are slightly optimistic. ROC-AUC and PR-AUC do not depend on the threshold. The model also fits the training set better than the test set (ROC-AUC 0.988 vs 0.952), a mild overfitting gap. A cleaner protocol would select the threshold on out-of-fold training predictions and touch the test set only once (see [Roadmap](#17-roadmap)).

---

## 11. Model interpretation

**Permutation importance** on the test set (drop in average precision when a feature is shuffled; higher means the model relies on it more):

| Rank | Feature | Importance |
|---|---|---|
| 1 | `loan_percent_income` | 0.259 |
| 2 | `person_home_ownership` | 0.197 |
| 3 | `person_income` | 0.180 |
| 4 | `loan_grade` | 0.089 |
| 5 | `loan_intent` | 0.077 |
| 6 | `loan_int_rate` | 0.037 |
| 7 | `loan_amnt` | 0.030 |
| 8 | `person_emp_length` | 0.019 |
| 9 | `person_age` | 0.010 |
| 10–11 | `cb_person_default_on_file`, `cb_person_cred_hist_length` | < 0.001 |

**Reading this table:**

- **Affordability dominates**: loan-to-income, income and housing status carry most of the signal.
- `cb_person_default_on_file` looks important in isolation (37.6% vs 18.1% default rate) but adds almost nothing once `loan_grade` is known, because the lender's grade already reflects it. Importance scores for correlated features (`loan_amnt`, `person_income`, `loan_percent_income`) are also shared between them.
- The notebook additionally provides **SHAP** global and per-applicant (waterfall) explanations.

**Sensitivity check — how much does the model depend on lender-assigned columns?** Re-fitting with the final hyper-parameters:

| Features used | ROC-AUC | PR-AUC |
|---|---|---|
| All 11 inputs | 0.952 | 0.908 |
| Without `loan_grade` and `loan_int_rate` | 0.908 | 0.823 |

The model degrades but remains strong without them, so it is not simply re-reading the lender's grade. Still, see [Limitations](#16-limitations-and-responsible-use).

---

## 12. API reference

Base URL (local): `http://127.0.0.1:8000` — interactive Swagger docs at **`/docs`**.

### `POST /predict`

Scores a single loan application.

**Request body (JSON)** — all 11 fields are required:

| Field | Type | Allowed values / notes |
|---|---|---|
| `person_age` | integer | Age in years |
| `person_income` | number | Annual income |
| `person_home_ownership` | string | `RENT`, `MORTGAGE`, `OWN`, `OTHER` |
| `person_emp_length` | number | Years employed |
| `loan_intent` | string | `EDUCATION`, `MEDICAL`, `VENTURE`, `PERSONAL`, `DEBTCONSOLIDATION`, `HOMEIMPROVEMENT` |
| `loan_grade` | string | `A` – `G` |
| `loan_amnt` | number | Loan amount |
| `loan_int_rate` | number | Percent, e.g. `12.53` |
| `loan_percent_income` | number | Must equal `loan_amnt / person_income` (e.g. `0.27`) |
| `cb_person_default_on_file` | string | `Y` or `N` |
| `cb_person_cred_hist_length` | integer | Years |

**Example**

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "person_age": 26,
        "person_income": 73000,
        "person_home_ownership": "RENT",
        "person_emp_length": 3,
        "loan_intent": "PERSONAL",
        "loan_grade": "B",
        "loan_amnt": 20000,
        "loan_int_rate": 12.53,
        "loan_percent_income": 0.27,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 2
      }'
```

**Response**

```json
{
  "default_probability": 0.6285,
  "default_prediction": 1,
  "threshold": 0.5894,
  "Result": "High Risk"
}
```

| Field | Meaning |
|---|---|
| `default_probability` | Calibrated probability (0 – 1) that the loan defaults |
| `default_prediction` | `1` if probability ≥ threshold, else `0` |
| `threshold` | Cut-off used for the decision |
| `Result` | `"High Risk"` or `"Low Risk"` |

**Errors.** Missing fields or wrong types return **HTTP 422** with a per-field explanation (standard FastAPI/Pydantic validation).

> **Important:** `loan_percent_income` is a derived field. The model reacts strongly to it, and an inconsistent value (for example a $30,000 loan on $30,000 income sent as `0.05`) produces a misleading score. The web interface calculates it automatically; API clients must do the same.

---

## 13. Web interface

A dependency-free front end (plain **HTML, CSS and JavaScript**, no build step) in `static/`, served by FastAPI at `/`. The visual style is adapted from a Uiverse.io card (see [credits](#18-author-and-license)): dark card, lime accent, soft glow, animated pulse marker.

**Features**

- Grouped form: Applicant, Loan, Credit history, with the correct control for every field (dropdowns for categories, a Yes/No toggle, numeric inputs with units).
- **Loan-to-income is computed automatically** from loan amount and income, so users can't submit an inconsistent value.
- **Client-side validation** with inline messages (required fields, whole numbers, age 18 – 100, employment length not above age, and so on).
- **Out-of-range warning**: values outside the range the model was trained on show an amber notice that the prediction is less reliable.
- **Result card**: probability, threshold, distance from the cut-off, a Low/High badge, and a pulsing marker that moves along the risk curve and turns red for High Risk.
- **Dataset risk flags**: short, plain-language flags drawn from the EDA in section 7 (clearly labelled as data patterns, not model explanations).
- One-click **example applicants** (low risk, borderline, high risk), a collapsible raw request/response panel, loading and error states, and a responsive mobile layout.

| Low risk | High risk |
|---|---|
| ![Low risk result](docs/screenshots/ui-low-risk.png) | ![High risk result](docs/screenshots/ui-high-risk.png) |

---

## 14. Getting started

### Prerequisites

- Python 3.11+ (tested on 3.12)
- `pip`

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Run the application

```bash
uvicorn main:app --reload
```

Then open:

| URL | What |
|---|---|
| http://127.0.0.1:8000 | Web interface |
| http://127.0.0.1:8000/docs | Interactive API docs (Swagger) |

### Re-run the notebook (optional)

```bash
pip install -r requirements-notebook.txt
jupyter notebook Credit_Risk.ipynb
```

### Tested with

Python 3.12 · scikit-learn 1.9.1 · XGBoost 3.4.1 · FastAPI 0.165 · Pydantic 2.14 · pandas 3.0 · NumPy 2.5.

> **Pickle compatibility.** `.pkl` files are tied to the library versions that created them. The saved model was created with **scikit-learn 1.9.1**, so keep that version pinned. If you retrain the model in a different environment, replace both `.pkl` files together and update `requirements.txt` from `pip freeze`.

### Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `FileNotFoundError: credit_risk_model.pkl` | Start `uvicorn` from the project root, where the `.pkl` files live. |
| `RuntimeError: Directory 'static' does not exist` | The `static/` folder must sit next to `main.py`. |
| Page loads but "Couldn't reach the API" | The server isn't running, or you opened `index.html` from disk on a different port. Use `?api=http://127.0.0.1:8000` or open the served page. |
| `InconsistentVersionWarning` on startup | scikit-learn version differs from the pinned one. Reinstall from `requirements.txt`. |

---

## 15. Deployment with Docker

```bash
docker build -t credit-risk-app .
docker run -p 8000:8000 credit-risk-app
```

The image contains only what the service needs: `main.py`, the two `.pkl` files and `static/`. Open http://localhost:8000.

**Before exposing this publicly**, restrict CORS (`allow_origins=["*"]` in `main.py` is fine for local use only), put the service behind HTTPS, and add request logging and monitoring.

---

## 16. Limitations and responsible use

This is an **educational portfolio project**, not a production credit-decisioning system.

1. **Some inputs are not known at application time.** `loan_grade` and `loan_int_rate` are produced by the lender's own underwriting, usually *after* assessing the applicant. In the dataset they are very predictive (grades D–G default 59 – 98% of the time). Section 11 shows the model remains useful without them (ROC-AUC 0.908), but a true application-time scorecard should be trained without these two fields.
2. **Threshold chosen on the test set**, so reported precision/recall/F1 are mildly optimistic (section 10).
3. **Recall of 75.6%** means roughly 1 in 4 defaulters is not flagged at the deployed threshold. Pick the threshold from real business costs.
4. **Training population is narrow**: mostly ages 20 – 40, loan amounts up to $35,000, and a single lender's historical data. The interface warns when inputs fall outside this range, but accuracy for other populations is unknown.
5. **Data cleaning removed 887 loans with missing employment length** (section 8), a group with above-average default rates.
6. **Fairness has not been audited.** The model uses age and housing status. In real lending, using such attributes is regulated and requires bias testing and explainability to applicants.
7. **No drift monitoring or retraining pipeline** is included.
8. **Small segments are unreliable**: grade G (64 loans) and `OTHER` home ownership (106 loans) are too small for confident conclusions.

---

## 17. Roadmap

- [ ] Fix the cleaning filter so missing employment length is kept and imputed: `df[df.person_emp_length.isna() | (df.person_emp_length <= df.person_age)]`
- [ ] Choose the threshold on out-of-fold training predictions (`cross_val_predict`) and report the test set only once
- [ ] Evaluate the *deployed* model (calibrated + threshold) in the notebook, and run error analysis on it
- [ ] Add Pydantic field constraints and enum validation to `main.py`; replace deprecated `.dict()` with `.model_dump()`
- [ ] Add `/health` endpoint, structured logging and unit tests (`pytest` + FastAPI `TestClient`)
- [ ] Train and compare an application-time model without `loan_grade` and `loan_int_rate`
- [ ] Add per-applicant SHAP explanations to the API response and UI
- [ ] Fairness analysis across age and housing groups
- [ ] CI pipeline (lint, tests, Docker build) and model versioning

---

## 18. Author and license

**Author:** `<Your Name>` — [LinkedIn](https://www.linkedin.com/in/<your-handle>) · [GitHub](https://github.com/<your-username>)

**License:** MIT (add a `LICENSE` file to the repository).

**Credits**

- Interface card design adapted from *clever-panther-6* on [Uiverse.io](https://uiverse.io/Gidarx/clever-panther-6) by **Gidarx** — MIT License, Copyright (c) Gidarx.
- Built with [FastAPI](https://fastapi.tiangolo.com/), [scikit-learn](https://scikit-learn.org/), [XGBoost](https://xgboost.readthedocs.io/), [pandas](https://pandas.pydata.org/) and [SHAP](https://shap.readthedocs.io/).