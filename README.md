<div align="center">

# 💎 DepositPulse AI — Bank Term Deposit Predictor

**A sleek, glassmorphic Streamlit application powered by XGBoost to predict whether a bank client will subscribe to a term deposit.**

[![Live App](https://img.shields.io/badge/Live%20Demo-depositiq.streamlit.app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://depositiq.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-22D3EE?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-StandardScaler-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![ROC-AUC](https://img.shields.io/badge/Test%20ROC--AUC-0.845-10B981?style=for-the-badge)](#model-performance)
[![Recall](https://img.shields.io/badge/Subscriber%20Recall-75%25-6366F1?style=for-the-badge)](#model-performance)

🚀 **Try it live:** [**DepositPulse AI · Term Deposit Predictor**](https://depositiq.streamlit.app/)

[Live Demo](https://depositiq.streamlit.app/) • [Features](#-features) • [Screenshots](#-screenshots) • [File Structure](#-file-structure) • [Pipeline](#%EF%B8%8F-ml-pipeline) • [Model Performance](#-model-performance) • [Quickstart](#-quickstart)

</div>

---

## ✨ Features

- **🎯 Live Single-Client Predictor**
  - Clean 3-card Bento input layout (**Client Profile & Banking**, **Current Campaign Call**, **Previous Campaign History**) with plain-English field descriptions.
  - Predicts **only on explicit button click** (`🔮 Predict Subscription`) — preventing premature or stale outputs when adjusting inputs.
  - Displays a custom **SVG Circular Propensity Gauge**, clear action verdict (`Contact Client` vs `Do Not Focus`), and an interactive **Call Duration What-If Curve** (Altair).
  - Collapsible sidebar with 4 instant sample client presets (`Likely Subscriber`, `Repeat Champion`, `Borderline Call`, `Cold Lead`).
- **📂 Batch CSV Scoring**
  - Upload a client CSV or test immediately with **250 sample rows** from `Bank Marketing Dataset.csv`.
  - Ranks leads from highest to lowest subscription probability, displays batch KPIs and distribution charts, filters by `All Leads` / `Likely Yes` / `Likely No`, and exports `scored_bank_leads.csv`.
- **🧩 Simple Utility Layer (`model_utility.py`)**
  - Lightweight 4-function module (`load_artifacts`, `prepare_features`, `predict_client`, `predict_batch`).
  - Automatic fallback loader that extracts the embedded UBJSON `Model` payload if `joblib.load()` hits a cross-version `XGBoostError`.
- **🛡️ Built-in Input & Export Safety**
  - Validates uploaded CSV structure cleanly, coerces non-numeric values safely before scaling, and neutralizes spreadsheet formula prefixes (`=`, `+`, `-`, `@`, `\t`, `\r`) in exported CSV text columns.

---

## 📸 Screenshots

### 🎯 Live Predictor — Ready State
Dark glassmorphic 3-card form with collapsed sidebar and plain-English field descriptions before clicking **Predict Subscription**.

<p align="center">
  <img src="assets/live-predictor.png" alt="Live Predictor Ready State" width="100%" />
</p>

### 🔮 Prediction Verdict & What-If Curve
Triggered on button click: displays the circular SVG propensity gauge (`89.7%`), **Contact Client** verdict badge, and interactive **Call Duration What-If Curve**.

<p align="center">
  <img src="assets/prediction-result.png" alt="Prediction Verdict and Call Duration Curve" width="100%" />
</p>

### 📂 Batch CSV Scoring
Bulk lead scoring KPIs, probability distribution histogram, top job segments chart, filterable outreach queue, and formula-safe CSV export.

<p align="center">
  <img src="assets/batch-scoring.png" alt="Batch CSV Scoring" width="100%" />
</p>

---

## 📁 File Structure

```text
14 ML/
├── .streamlit/
│   └── config.toml                # Dark obsidian & electric-cyan theme configuration
├── assets/
│   ├── live-predictor.png         # Initial Live Predictor view screenshot
│   ├── prediction-result.png      # Prediction gauge & What-If curve screenshot
│   └── batch-scoring.png          # Batch CSV scoring view screenshot
├── app.py                         # DepositPulse AI Streamlit web application
├── model_utility.py               # Simple model/encoder/scaler loading & inference module
├── best_xgb_model.pkl             # Trained XGBClassifier champion model
├── encoder.pkl                    # Binary, multi-class & 41 training feature definitions
├── scaler.pkl                     # Fitted StandardScaler (41 features)
├── Bank Marketing Dataset.csv     # Training/evaluation dataset (45,211 records, 17 columns)
├── Untitled1.ipynb                # EDA, statistical feature selection & model benchmarking notebook
├── requirements.txt               # Python package dependencies
├── packages.txt                   # Linux OpenMP dependency (libgomp1) for XGBoost on Cloud
├── .gitignore                     # Excludes __pycache__, virtualenvs, and local secrets
├── LICENSE                        # MIT License
└── README.md                      # Repository documentation
```

| File | Purpose |
| :--- | :--- |
| `app.py` | Trendy dark-mode Streamlit interface with Live Predictor and Batch Scoring tabs |
| `model_utility.py` | Minimal Python API to load `.pkl` artifacts, preprocess inputs, and run single/batch predictions |
| `best_xgb_model.pkl` | XGBoost classifier trained with class imbalance weighting (`scale_pos_weight ≈ 4.70`) |
| `encoder.pkl` | Stores `binary_cols`, `multi_class_cols`, and exact `training_columns` (`41` features) |
| `scaler.pkl` | Standardizes encoded features prior to inference |
| `.streamlit/config.toml` | Configures dark base palette (`#070B14` background, `#22D3EE` primary accent) |
| `Untitled1.ipynb` | Full data exploration, Chi-Square & Mann-Whitney U tests, SMOTE/class-weight experiments, and export |

---

## ⚙️ ML Pipeline

```mermaid
flowchart LR
    A["Raw Client Data\n(15 Input Features)"] --> B["Drop Unused\n(age, y)"]
    B --> C["Binary Mapping\n(yes → 1, no → 0)"]
    C --> D["One-Hot Encoding\n& Column Alignment (41)"]
    D --> E["StandardScaler\n(scaler.pkl)"]
    E --> F["XGBClassifier\n(best_xgb_model.pkl)"]
    F --> G["Probability & Decision\n(0.0–1.0 · yes/no)"]
```

- **Feature Selection (`Untitled1.ipynb`):** Chi-Square tests confirmed all 9 categorical features (`p < 0.05`), while Mann-Whitney U testing dropped `age` (`p = 0.9519 >= 0.05`), leaving **15 predictive input fields** expanded to **41 scaled features**.
- **Class Imbalance Handling:** The dataset contains `37,281` non-subscribers (`82.46%`) and `7,930` subscribers (`17.54%`). Using `scale_pos_weight` in XGBoost boosted minority-class recall to **75%**.

---

## 📊 Model Performance

Evaluated on a stratified **20% holdout test split (`9,043` records)** in `Untitled1.ipynb`:

| Model | Accuracy | Class `1` Precision | Class `1` Recall | Class `1` F1 | ROC-AUC | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest (SMOTE) | 83.82% | 0.54 | 0.50 | 0.52 | — | Experiment |
| Random Forest Tuned (SMOTE) | 83.85% | 0.54 | 0.51 | 0.52 | — | Experiment |
| Random Forest (`class_weight={0:1, 1:20}`) | 84.74% | 0.62 | 0.35 | 0.44 | — | Experiment |
| Balanced Random Forest | 81.00% | 0.47 | 0.68 | 0.55 | 0.8379 | Experiment |
| **XGBoost (`scale_pos_weight`)** | **78.00%** | **0.42** | **0.75** | **0.54** | **0.8450** | **✅ Deployed** |

> **Final Deployed Model:** Out of all tested models, **only `XGBoost (scale_pos_weight)`** is saved (`best_xgb_model.pkl`), used in `model_utility.py`, and deployed in the Streamlit app (`app.py`) — chosen for achieving the highest **ROC-AUC (`0.8450`)** and **subscriber recall (`75%`)**.

<details>
<summary><strong>Holdout Test Confusion Matrix (XGBoost Champion — Deployed)</strong></summary>

| | Predicted: No (`0`) | Predicted: Yes (`1`) |
| :--- | :---: | :---: |
| **Actual: No (`0`)** | `5,840` (True Negative) | `1,617` (False Positive) |
| **Actual: Yes (`1`)** | `393` (False Negative) | `1,193` (True Positive) |

</details>

---

## 🚀 Quickstart

> **🌐 Live Deployment:** Access the hosted app directly at [**DepositPulse AI · Term Deposit Predictor**](https://depositiq.streamlit.app/).

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the Streamlit App

```bash
streamlit run app.py
```

The app will launch at `http://localhost:8501`.

### 3. Deploy on Streamlit Community Cloud

1. Push the latest commit (including `.streamlit/config.toml`, `requirements.txt`, `packages.txt`, `app.py`, `model_utility.py`, and `.pkl`/`.csv` files) to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io/) and click **Create app**.
3. Select your repository, branch (`main`), and set **Main file path** to `app.py`.
4. Under **Advanced settings**, choose **Python `3.12`** or **`3.13`**, then click **Deploy**.

### 4. Use `model_utility.py` Directly in Python

```python
import model_utility as mu

model, encoder, scaler = mu.load_artifacts()

client = {
    "job": "management",
    "marital": "single",
    "education": "tertiary",
    "default": "no",
    "balance": 2500,
    "housing": "no",
    "loan": "no",
    "contact": "cellular",
    "day": 15,
    "month": "oct",
    "duration": 600,
    "campaign": 1,
    "pdays": -1,
    "previous": 0,
    "poutcome": "unknown",
}

prediction, probability = mu.predict_client(client, model, encoder, scaler)
print(f"Prediction: {prediction} | Probability: {probability:.2%}")
# Prediction: 1 | Probability: 89.68%
```

---

## 📦 Tech Stack

- **Frontend:** Streamlit, Custom Glassmorphic CSS, SVG Gauge, Altair
- **ML & Preprocessing:** XGBoost, scikit-learn, pandas, NumPy, joblib

---

## 📄 License

Distributed under the [MIT License](LICENSE).
