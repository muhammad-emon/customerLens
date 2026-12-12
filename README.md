---
title: CustomerLens
emoji: 📈
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# CustomerLens — Explainable Multi-Paradigm Telecom Churn Retention, Fair-Tariff Auditing & Subscriber Segmentation

An end-to-end Machine Learning framework and deployed SaaS Web Application built on the **IBM Telco Customer Churn** dataset (`7,043` subscribers × `21` columns), benchmarking **15 algorithms implemented entirely from scratch in NumPy** (`5` Classification, `5` Regression, and `5` Unsupervised Clustering) under a zero-leakage **80% Train (`5,634`) / 20% Holdout Test (`1,409`)** split with **ROC-AUC** and **Dual SHAP Explainable AI**.

---

## Winning From-Scratch Production Models
1. **Churn Classification (`Churn`):** From-Scratch **Random Forest** (`60` CART trees, validation-tuned threshold `t* = 0.38`, `Accuracy = 79.06%`, `F1 = 0.6299`, `ROC-AUC = 0.8455`) + Global & Single-Customer **SHAP**.
2. **Fair-Tariff Billing Regression (`MonthlyCharges $`):** From-Scratch **Ridge Regression** (`α = 0.5`, `MAE = $0.81`, `RMSE = $1.06`, `R² = 0.9987`) + Analytical Itemized Billing **SHAP**.
3. **Unsupervised Subscriber Segmentation:** From-Scratch **K-Means++** (`K = 4`, `Train Silhouette = 0.4744`, `Holdout Silhouette = 0.4606`, `Davies-Bouldin = 0.7040`), isolating a *New High-Spend Fiber* persona exhibiting `48.40%` post-hoc churn.

---

## Repository Structure
| Path | Description |
|---|---|
| `notebooks/CustomerLens_v2.ipynb` | Complete step-by-step Kaggle & Jupyter notebook (Steps 0–5: Audit, Preprocessing, 15 From-Scratch Models, ROC-AUC, Dual SHAP & Packaging) |
| `src/` | Modular Python pipeline (`preprocess.py`, `scratch_classifiers.py`, `scratch_regressors.py`, `scratch_clusterers.py`, `train_final_models.py`, `predict.py`) |
| `app_web/` | Business-friendly FastAPI + Interactive Web Application (Customer Risk Triage, Fair-Price Audit, Retention Offer ROI Simulator & Bulk CSV Queue) |
| `deploy_hf_static/` | 100%-free serverless Static Web App bundle (runs all 3 models + live dual SHAP client-side in ~1 ms) |
| `models/` | Serialized winning models (`*.joblib`), `metadata.json`, and `414 KB` offline `mobile_model_bundle.json` |
| `figures/` | All 300-DPI diagnostic & benchmark visualizations (Seaborn confusion matrices, ROC curves, SHAP waterfalls, regression residuals, K-Means personas) |
| `report_ieee/` | IEEE Conference Report (`main.tex`, BUBT cover page, Overleaf `.zip` package, and compiled `CustomerLens_IEEE_Report.pdf`) |
| `WEB_APP_EXPLAINER_GUIDE.md` | Non-technical product & deployment guide + `sample_bulk_customers_test.csv` for bulk CRM testing |

---

## Run the Web Application Locally
Double-click `run_webapp.bat` on Windows, or run:
```bash
pip install -r requirements.txt
python -m uvicorn app_web.main:app --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000`.

## Free Cloud Deployment
- **Hugging Face Spaces (`$0` Static SDK):** Create a new Space (`SDK = Static`) and upload the `3` files inside `deploy_hf_static/`.
- **Render.com (`$0` Free Python Service):** Connect this GitHub repository via **New → Blueprint** (`render.yaml` configures everything automatically).

---

## Team Members (BUBT — Dept. of CSE, Intake 53, Section 04)
- **Tasnin Adiba Orny** (`20245103002`)
- **Md. Khademul Islam** (`20245103126`)
- **Halima Afroz Barna** (`20245103138`)
- **Main Uddin** (`20245103140`)
- **Md Emon Hossain** (`20245103161`)

**Supervised By:** Md. Ashiqur Rahman, *Assistant Professor, Department of Computer Science and Engineering, BUBT*
