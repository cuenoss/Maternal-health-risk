# Maternal Health Risk Prediction

## 1. Problem

This project explores classifying maternal health risk as **low**, **mid**, or **high** using six measurements: age, systolic and diastolic blood pressure, blood sugar, body temperature, and heart rate. The goal is to compare models while prioritizing recall for the high-risk class, where missed cases matter most.

## 2. Dataset

The [Maternal Health Risk dataset](https://archive.ics.uci.edu/dataset/863/maternal+health+risk) is from the UCI Machine Learning Repository (CC BY 4.0). It contains records collected at hospitals and clinics in rural Bangladesh using an IoT-based monitoring system.

The CSV snapshot used in this project contains **1,014 rows**, six numeric features, a three-class `RiskLevel` target, and no missing values. (The UCI page currently lists 1,013 instances.) Measurements are in years (`Age`), mmHg (`SystolicBP`, `DiastolicBP`), mmol/L (`BS`), degrees Fahrenheit (`BodyTemp`), and bpm (`HeartRate`).

## 3. EDA findings

- The raw class distribution is imbalanced: low risk is about 52%, high risk 25%, and mid risk 24%.
- Cleaning removed **562 duplicate rows** and **one row with heart rate below 30 bpm**, leaving **451 rows**.
- Blood sugar and blood pressure tend to increase across risk classes. Mid-risk measurements overlap with both low and high risk.
- Age and blood sugar are right-skewed. Body temperature is 98°F for at least three quarters of records, so it has little variation for most patients.
- These patterns suggest modest predictive performance: the classes are not cleanly separated by these six measurements alone.

## 4. Model comparison

Scores are means ± standard deviations from 5-fold stratified cross-validation on the training split. The tuned rows are the best grid-search candidates, selected by high-risk recall.

| Model | Macro F1 | Macro recall | High-risk recall |
|---|---:|---:|---:|
| Majority-class baseline | 0.227 ± 0.002 | 0.333 ± 0.000 | 0.000 ± 0.000 |
| Logistic regression | 0.530 ± 0.034 | 0.553 ± 0.031 | 0.617 ± 0.071 |
| Random forest (baseline) | 0.585 ± 0.030 | 0.599 ± 0.035 | 0.762 ± 0.115 |
| Gradient boosting (baseline) | 0.617 ± 0.012 | 0.625 ± 0.019 | 0.751 ± 0.104 |
| Random forest (tuned) | 0.640 ± 0.044 | 0.658 ± 0.033 | **0.865 ± 0.030** |
| Gradient boosting (tuned) | **0.642 ± 0.028** | 0.649 ± 0.028 | 0.808 ± 0.068 |

The tuned random forest was selected: its macro F1 is close to the tuned gradient-boosting model, while its cross-validated high-risk recall is higher. Grid-search scores are best-selected estimates and may be optimistic; the held-out test results below provide a separate evaluation.

## 5. Final test results

The tuned random forest was evaluated once on a stratified, held-out test set of **91 records** (20% of the cleaned data; `random_state=42`).

| Metric | Score |
|---|---:|
| Accuracy | 0.648 |
| Macro F1 | 0.605 |
| Macro recall | 0.598 |

| Risk class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| High risk | 0.762 | 0.696 | 0.727 | 23 |
| Low risk | 0.692 | 0.766 | 0.727 | 47 |
| Mid risk | 0.389 | 0.333 | 0.359 | 21 |

**32 of 91 test records were misclassified.** In particular, 5 of 23 high-risk records were predicted as low risk, and 11 of 21 mid-risk records were predicted as low risk.

## 6. Feature importance

Permutation importance measures the drop in high-risk recall when each feature is shuffled on the held-out test set (30 repeats; seed 42). Larger positive values indicate a larger observed contribution in this test set.

| Feature | Drop in high-risk recall |
|---|---:|
| Systolic blood pressure | 0.128 |
| Blood sugar | 0.116 |
| Body temperature | 0.071 |
| Age | 0.000 |
| Diastolic blood pressure | -0.010 |
| Heart rate | -0.014 |

The near-zero or negative values do not prove a feature is universally unimportant; these estimates are noisy on a small test set. Diastolic and systolic pressure are also correlated.

## 7. Limitations

- **Small dataset:** only 451 records remained after cleaning; the 91-record test set makes metrics uncertain.
- **Single population:** the data come from rural Bangladesh and may not generalize to other populations or clinical settings.
- **Limited inputs:** six measurements omit medical history and other information. Some high-risk cases have otherwise unremarkable values.
- **Class confusion:** mid risk is difficult to identify and is often predicted as low risk.
- **Not a medical tool:** this is an educational project, not a medical device. It must not be used for diagnosis, treatment, or clinical decisions.

## 8. Architecture

```text
Maternal Health Risk Data Set.csv
              │
              ▼
       train_model.py ──► models/maternal_risk_model.joblib
                          models/model_metadata.json
                                  │
                                  ▼
                     FastAPI loads model at startup
                       ├── /health
                       ├── /predict
                       └── / serves the UI in static/
```

The browser UI is plain HTML, CSS, and JavaScript. It sends validated measurements to the FastAPI `/predict` endpoint, which returns the predicted class and per-class probabilities. GitHub Actions retrains the model and runs the API tests on pushes and pull requests. The Docker image also trains the model during its build.

## 9. How to run

### With Docker

```powershell
docker build -t maternal-health-risk .
docker run --rm -p 8000:8000 -e PORT=8000 maternal-health-risk
```

Open the UI at <http://localhost:8000> or the interactive API documentation at <http://localhost:8000/docs>. The container binds to the host-provided `PORT` (default `8000`).

### With Python

```powershell
python -m pip install -r requirements.txt
python train_model.py
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Run the tests with:

```powershell
python -m pytest -q
```

## 10. Live demo

[Open the Maternal Health Risk demo](https://maternal-health-risk-e2op.onrender.com/) · [API docs](https://maternal-health-risk-e2op.onrender.com/docs) · [Health check](https://maternal-health-risk-e2op.onrender.com/health)

Verified on 2026-12-17: the health endpoint returned `{"status":"ok"}` and a sample prediction returned a risk class with probabilities for all three classes.
