# Patient Disease Risk Predictor

An end-to-end machine learning system that predicts **diabetes risk level**
(Low / Medium / High) from patient clinical parameters, with a Streamlit web UI
and SHAP-based explainability.

---

## Project Structure

```
patient-risk-predictor/
│
├── data/
│   └── diabetes.csv              ← download from Kaggle (link below)
│
├── src/
│   ├── config.py                 ← all paths, constants, hyperparameters
│   ├── data_preprocessing.py     ← load, clean, feature engineer, split
│   ├── model_training.py         ← build pipelines, CV, save best model
│   ├── evaluation.py             ← metrics, confusion matrix, reports
│   ├── prediction.py             ← predict_patient() API
│   └── visualization.py         ← heatmap, ROC, SHAP, feature importance
│
├── models/
│   └── best_model.joblib         ← auto-generated after training
│
├── report/                       ← all .png plots saved here automatically
│
├── app.py                        ← Streamlit web UI
├── train.py                      ← one-command training script
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone / download the project

```bash
git clone https://github.com/troilus05s/patient-risk-predictor.git
cd patient-risk-predictor
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Go to: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database

Download `diabetes.csv` and place it in the `data/` folder.

### 4. Train the models

```bash
python train.py
```

This will:
- Load and preprocess the dataset
- Train Logistic Regression, Random Forest, and XGBoost
- Run 5-fold cross-validation
- Select the best model by ROC-AUC
- Save the fitted pipeline to `models/best_model.joblib`
- Generate all visualisation plots in `report/`

### 5. Launch the web UI

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 📊 Models Used

| Model | Role | Key Advantage |
|---|---|---|
| Logistic Regression | Baseline | Interpretable, fast, L2 regularised |
| Random Forest | Ensemble | Non-linear, robust, built-in feature importance |
| XGBoost | Best performer | State-of-the-art on tabular data, handles imbalance |

---

## 🎯 Evaluation Metrics

- **Accuracy** — overall correctness
- **Precision** — of predicted diabetics, how many were actually diabetic
- **Recall** — of actual diabetics, how many did we catch (critical in medicine)
- **F1 Score** — harmonic mean of precision and recall
- **ROC-AUC** — ranking quality across all decision thresholds (primary metric)
- **SHAP** — per-feature, per-patient explanation of predictions

---

## 🔮 Risk Thresholds

| Probability | Risk Level |
|---|---|
| < 35% | 🟢 Low |
| 35% – 65% | 🟡 Medium |
| > 65% | 🔴 High |

---

## 📦 Dataset

**PIMA Indians Diabetes Dataset** (UCI Machine Learning Repository)
- 768 patients, 8 clinical features, binary outcome
- Source: National Institute of Diabetes and Digestive and Kidney Diseases
- Kaggle: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database

---

## ⚠️ Disclaimer

This project is built for **educational purposes**. It is not a clinical tool
and must not be used as a substitute for professional medical diagnosis.

---

## 🎓 Academic Info

- **Type**: Mini / Final Year ML Project
- **Domain**: Healthcare / Predictive Analytics
- **Tech Stack**: Python · scikit-learn · XGBoost · SHAP · Streamlit · pandas
