# CustomerLens v2 — Faculty-Aligned Master Plan

*Created: 2026-12-12 | Based directly on faculty feedback (Requirements 1–7)*

---

## 1. Why a Clean Rebuild (v2) Is the Right Strategy

Starting the coding fresh in a clean **v2 structure** (while moving v1 files safely into an `archive_v1/` backup folder) is strongly recommended because:

1. **Matches the Faculty's Exact Rubric Order:** Version 1 was organized around an 8-stage cross-validation log with no web app and no IEEE report. Version 2 will mirror the faculty's exact 1 → 7 flow so your supervisor can grade every item effortlessly.
2. **Full Side-by-Side Test Comparison + Seaborn ("cborn") Visuals:** Version 1 only ran the 3 winners on the 20% test set. The faculty wants **every candidate algorithm** in Classification, Regression, and Clustering evaluated side-by-side on an **80% / 20% train-test split**, compared in summary tables, and visualized with **Seaborn (`seaborn`)** charts (confusion matrix heatmaps, ROC curves, metric bar plots, residual plots, and cluster profile heatmaps).
3. **App + 6-Page IEEE Paper Integration:** Building the v2 scripts so they automatically export **high-resolution (300 DPI) publication figures** and clean `.joblib` pipelines makes both the **Web App (Step 6)** and the **max 6-page IEEE Report (Step 7)** seamless and 100% consistent.

---

## 2. Planned v2 Repository Structure

```text
ML project/
  archive_v1/                      # Safe backup of all v1 notebooks, src, models, and docs
  data/
    WA_Fn-UseC_-Telco-Customer-Churn.csv
  notebooks/
    CustomerLens_v2_Analysis.ipynb # Clean notebook structured strictly in Faculty Steps 1 -> 5
    CustomerLens_v2_Kaggle.ipynb   # Single-file Kaggle edition of v2 (optional one-click run)
  src/
    preprocess.py                  # Step 1 & 2: Full from-scratch + leak-safe preprocessing & 80/20 split
    scratch_classifiers.py         # 5 full from-scratch Classification algorithms
    scratch_regressors.py          # 5 full from-scratch Regression algorithms
    scratch_clusterers.py          # 5 full from-scratch Clustering algorithms
    train_final_models.py          # Step 5: Trains & exports the 3 winning models + mobile JSON bundle
    explain_shap.py                # Generates global & local SHAP plots for Classification & Regression
    predict.py                     # Unified inference + per-customer SHAP explanation engine
  models/                          # Saved final winning models (.joblib, metadata.json, mobile_model_bundle.json)
  figures/                         # Auto-saved 300-DPI Seaborn/ROC/SHAP figures for IEEE paper & App
  app_web/                         # Step 6A: FastAPI REST Backend + Modern Interactive Web Dashboard
  app_android/                     # Step 6B (Optional Bonus): Native Android App (Kotlin / Jetpack Compose)
  report_ieee/                     # Step 7: Overleaf IEEEtran LaTeX project (main.tex + figures/ + ready-to-upload .zip)
  MASTER_PLAN_V2.md                # This master plan (editable as faculty feedback evolves)
  WORK_TRACKER_LOG.md              # Live progress log, decisions, and changelog
  requirements.txt
  README.md
```

---

## 2.5 Feature Selection, Column-Dropping Rules & Target Columns

From the `21` raw columns in `WA_Fn-UseC_-Telco-Customer-Churn.csv`, every task uses a strictly defined target and leak-free feature set:

### A. Column-Dropping Decisions (Backed by Statistical Evidence)
1. **Drop Globally (`2` raw columns removed in Step 1 → `19` columns remain):**
   - `customerID`: Unique identifier (`7,043` unique strings); zero generalizable signal.
   - `gender`: Statistically independent of `Churn` (`26.92%` Female vs. `26.16%` Male, $\chi^2 = 0.48, p = 0.4866$) and has near-zero pricing weight (`$0.03`) in `MonthlyCharges` regression. Dropping it removes distance noise for KNN and simplifies the Web App input form.
2. **Keep Globally (`PhoneService` trap avoided):**
   - Although `PhoneService` alone shows weak direct `Churn` separation ($p = 0.3388$), it contributes **`+$20.02/month`** to `MonthlyCharges` and must be retained.
3. **Drop After One-Hot Encoding (`7` exact-duplicate dummy columns):**
   - Drop `MultipleLines_No phone service` (`100%` duplicate of `1 - PhoneService`) and the six `*_No internet service` columns (`100%` duplicates of `InternetService_No`) to eliminate exact multicollinearity and prevent **SHAP** from splitting credit across 7 identical bars.

### B. Target Columns & Input Features by Task

| Task | Learning Type | Target Column (`y`) | Raw Columns Dropped for This Task | Final Raw Inputs (`X`) |
|---|---|---|---|---|
| **1. Classification** | Supervised (Binary) | **`Churn`** (`Yes = 1`, `No = 0`) | `customerID`, `gender`, `Churn` (target) | **`18` raw features** (`15` categorical/binary + `tenure`, `MonthlyCharges`, `TotalCharges`) |
| **2. Regression** | Supervised (Continuous) | **`MonthlyCharges`** (`$` USD, `18.25–118.75`) | `customerID`, `gender`, `MonthlyCharges` (target), `TotalCharges` *(leaks `tenure × MonthlyCharges`)*, `Churn` *(target label)* | **`16` raw features** (all subscribed services, contract, payment, demographics, & `tenure`; `tenure` only for Simple/Polynomial baselines) |
| **3. Clustering** | Unsupervised (No `y`) | **None** *(outputs `Cluster` segment ID & persona; `Churn` checked only post-hoc)* | `customerID`, `gender`, `Churn`, and non-continuous categorical columns | **`3` scaled continuous features**: `tenure`, `MonthlyCharges`, `TotalCharges` |

---

## 3. Step-by-Step Technical Plan (Mapped 1-to-1 to Faculty Instructions)

### Phase 0: Archive v1 & Confirm Scope
- Move existing v1 deliverables (`notebooks/`, `src/`, `models/`, `docs/`) into `archive_v1/` so zero prior work is lost.
- Confirm the final list of algorithms to include in v2 (see **Section 5: Open Decisions** below).

---

### Phase 0.5: Dataset Mount Verification & Initial Dataset Audit (Before Preprocessing)
Right after mounting/connecting `WA_Fn-UseC_-Telco-Customer-Churn.csv` (works seamlessly both locally and on Kaggle), run a dedicated **Initial Dataset Verification & Audit** section before changing a single value:
1. **Connection & Mount Check:** Confirm file path exists, print file size, load CSV, and display `df.head()` / `df.tail()`.
2. **Shape & Column Inventory:** Print exact row count (`7,043`), column count (`21`), column names, and data types (`df.info()` — numeric vs. text/categorical counts).
3. **Null & Hidden-Blank Column Check:**
   - Check standard `NaN`/null counts per column (`df.isnull().sum()`) and verify whether any column is completely empty/null.
   - Check whitespace-only blank strings per column (`" "`), catching the `11` hidden blanks in `TotalCharges` (`tenure = 0`).
4. **Duplicate Rows & Duplicate Columns Check:**
   - **Duplicate rows:** `df.duplicated().sum()` and duplicate `customerID` check.
   - **Duplicate columns:** Check duplicate column names (`df.columns.duplicated().sum()`) and identical-value columns (`df.T.duplicated().sum()`).
5. **Initial Descriptive Summary & Target Balance:**
   - Numeric (`df.describe()`) and categorical (`df.describe(include='all')` / unique counts) summaries, plus an initial Seaborn `Churn` distribution countplot (`sns.countplot`).

---

### Phase 1: Dataset Preprocessing (Faculty Requirement 1)
- **Raw Data Inspection, Global Feature Dropping & Cleaning:**
  - Load `WA_Fn-UseC_-Telco-Customer-Churn.csv` (`7,043` rows, `21` columns).
  - Verify `0` duplicate rows, run Chi-square feature check confirming `gender` is noise ($p = 0.4866$), and drop **`customerID` and `gender`** globally (`19` columns remain).
  - Convert `TotalCharges` from text to `float64` (`pd.to_numeric(..., errors='coerce')`), exposing the `11` blank entries (`tenure = 0`).
- **Outlier & Distribution Check (Seaborn Visuals):**
  - Run the $1.5 \times \text{IQR}$ check on `tenure`, `MonthlyCharges`, and `TotalCharges` and generate **Seaborn boxplots & distribution plots** (`sns.boxplot`, `sns.histplot`).
- **Encoding & Scaling Pipeline Design (Zero Data Leakage):**
  - Binary label encoding (`0/1`) for the remaining `5` binary features (`SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`).
  - Multi-category encoding: collinearity-free One-Hot Encoding (dropping `first` + removing the `7` exact-duplicate `'No phone/internet service'` indicators) on service, contract, and payment columns.
  - Statistical transformers (`SimpleImputer(strategy='median')` for `TotalCharges` and `StandardScaler()` for numeric features) configured inside a leak-free preprocessor so statistics are **fitted strictly on the 80% training split** and applied to the 20% test split.

---

### Phase 2 & Phase 3: 80/20 Split & Classification Comparison (Faculty Requirements 2 & 3)
- **80/20 Train/Test Split:**
  - Stratified 80% train (`5,634` rows) / 20% test (`1,409` rows) split on `Churn` (`random_state=42`), preserving the `73.46%` No / `26.54%` Yes balance in both sets.
- **Confirmed Classification Candidates (`5` Full From-Scratch Algorithms):**
  1. **Logistic Regression** *(From scratch: Sigmoid + Cross-Entropy Gradient Descent, Lab 5)*
  2. **K-Nearest Neighbours — KNN** *(From scratch: Vectorised Euclidean distance + neighbor voting, tuned odd $K$, Lab 3)*
  3. **Gaussian Naive Bayes** *(From scratch: Class priors + Gaussian mean/variance log-likelihoods, Mid-Syllabus)*
  4. **Decision Tree Classifier (CART)** *(From scratch: Recursive Gini-impurity splitting)*
  5. **Random Forest Classifier** *(From scratch: Bootstrap bagging + random feature subspaces of scratch CART trees)*
- **Side-by-Side Evaluation Metrics Table (on 20% Test Set):**
  - `Accuracy`, `Precision (Churn=1)`, `Recall (Churn=1)`, `F1-Score (Churn=1)`, `ROC-AUC`, and `Train Time (s)`.
- **Graphical Comparisons (using `seaborn` / `matplotlib`):**
  1. **Seaborn Confusion Matrix Grid (`sns.heatmap`):** Side-by-side annotated heatmaps (`TN, FP, FN, TP`) for every classification algorithm.
  2. **Seaborn Grouped Metric Bar Chart (`sns.barplot`):** Side-by-side comparison of `Accuracy`, `Precision`, `Recall`, `F1-Score`, and `ROC-AUC` across all classifiers.
  3. **Overlaid ROC Curves (`Mandatory Faculty Requirement`):** All classifiers plotted on one ROC chart (`True Positive Rate` vs. `False Positive Rate` + random `0.50` diagonal baseline) with each model's `AUC` score in the legend.
  4. **SHAP Explainability (`Mandatory Faculty Requirement` — `shap` library):**
     - **Global SHAP Summary (Beeswarm & Bar Plot):** Ranks which features drive `Churn` most across the test set and whether high/low values increase or decrease churn risk.
     - **Local SHAP Waterfall Plot:** Explains an individual high-risk vs. low-risk customer's exact churn prediction step-by-step.

---

### Phase 4A: 80/20 Split & Regression Comparison (Faculty Requirement 4 — Regression)
- **Task & Clean Feature Rule:**
  - Target: `MonthlyCharges` (`$`). Exclude `TotalCharges` (`≈ tenure × MonthlyCharges`) and `Churn` to prevent target leakage.
  - Same **80% Train (`5,634` rows) / 20% Test (`1,409` rows)** split (`random_state=42`).
- **Confirmed Regression Candidates (`5` Full From-Scratch Algorithms):**
  1. **Simple Linear Regression** *(From scratch: Closed-form Ordinary Least Squares on `tenure` only, Lab 4)*
  2. **Polynomial Regression** *(From scratch: Degree-2/3 polynomial basis expansion on `tenure` + OLS, Lab 4)*
  3. **Multiple Linear Regression (OLS)** *(From scratch: Matrix Normal Equation / Pseudoinverse on all `16` clean features, Lab 4)*
  4. **Ridge Regression (L2 Regularized)** *(From scratch: Closed-form $(X^\top X + \alpha I)^{-1} X^\top y$ on all clean features)*
  5. **Decision Tree Regressor (CART)** *(From scratch: Recursive MSE variance-reduction splitting on all clean features — adds a non-linear multi-feature comparison!)*
- **Side-by-Side Evaluation Metrics Table (on 20% Test Set):**
  - `MAE ($)`, `MSE ($²)`, `RMSE ($)`, `R² Score`, and `Train Time (s)`.
- **Graphical Comparisons (`seaborn` / `matplotlib`):**
  1. **Metric Comparison Bar Chart (`sns.barplot`):** `RMSE`, `MAE`, and `R²` across all regression models.
  2. **Actual vs. Predicted Scatter Plots (`sns.scatterplot` + 1:1 line):** Side-by-side visual fit on the 20% test set.
  3. **Residual Analysis Plots (`sns.histplot` / `sns.residplot`):** Error distribution around `$0` for each model.

---

### Phase 4B: 80/20 Split & Clustering Comparison (Faculty Requirement 4 — Clustering)
- **80/20 Split Protocol for Unsupervised Clustering:**
  - Fit/discover clusters on the **80% training split (`5,634` rows)** using scaled `tenure`, `MonthlyCharges`, and `TotalCharges` (`Churn` excluded), and evaluate both **training cluster quality** and **20% test-set generalisation (`1,409` rows)** where methods support new-point assignment!
- **Confirmed Clustering Candidates (`5` Full From-Scratch Algorithms):**
  1. **Simple Cluster-Seeking** *(From scratch: Sequential distance threshold $T$ + nearest-centre assignment, Lab 7)*
  2. **Maximum Distance / Maximin** *(From scratch: Farthest-first max-min centre discovery, Lab 7)*
  3. **K-Means Clustering** *(From scratch: K-Means++ initialization + iterative Lloyd centroid updates, Syllabus + Lab 8)*
  4. **DBSCAN** *(From scratch: Vectorised $\varepsilon$-neighbourhood core/border/noise flood-fill, Lab 8)*
  5. **Hierarchical Agglomerative Clustering** *(From scratch: Bottom-up linkage distance matrix merges + dendrogram visualization, Lab 9)*
- **Side-by-Side Evaluation Metrics Table:**
  - `# Clusters Found`, `Silhouette Score (↑)`, `Davies-Bouldin Index (↓)`, `Calinski-Harabasz Index (↑)`, `Train Time (s)`, `Noise / Min-Max Cluster Size`, and `Assigns Unseen Test Customers? (Yes/No)`.
- **Graphical Comparisons (`seaborn` / `matplotlib`):**
  1. **Clustering Metric Comparison Bar Chart:** `Silhouette Score` and `Davies-Bouldin Index` side-by-side.
  2. **2D Cluster Visualization Grid (`sns.scatterplot`):** Side-by-side customer segments across methods (`tenure` vs. `MonthlyCharges` / PCA view).
  3. **Seaborn Cluster Profile Heatmap (`sns.heatmap`):** Standardized mean `tenure`, `MonthlyCharges`, `TotalCharges`, and post-hoc `Churn %` per segment for the winning clustering model.

---

### Phase 5: Winner Selection, Final Model Training & SHAP Packaging (Faculty Requirement 5)
- Select the **single best algorithm** from Classification, Regression, and Clustering using the documented metric tables and visual evidence from Phases 3 & 4.
- Train the unified final project pipeline cleanly, compute **SHAP global & local explanations** (`shap.Explainer` / `LinearExplainer`) for the winning Churn Classifier and Monthly Charge Regressor, and export production artifacts (`models/*.joblib` + `models/metadata.json`) and `src/predict.py`.

---

### Phase 6: Web Application + Android-Ready Architecture (Faculty Requirement 6)
To power **both** the **Web App** and an optional **Android Mobile App** from one unified model engine:
- **Backend & Web App (`app_web/`):** Build a **FastAPI REST API + Modern Interactive HTML/CSS/JS Web Dashboard**:
  - Exposes clean JSON endpoints (`POST /api/predict`, `GET /api/comparison`, `GET /api/health`) that **both** the Web browser UI and an Android app can call directly!
  - Also exports `models/mobile_model_bundle.json` (exact scaler parameters, encoding maps, cluster centres, model weights, and SHAP baseline parameters) so a companion **Android App (`app_android/`)** can even run **100% offline on a phone** during a classroom faculty demo without needing Wi-Fi!
- **Core App Screens / Tabs:**
  1. **Live Single-Customer Analyzer (+ Live SHAP Waterfall Chart):** Displays Customer Segment persona, Churn Risk `%` + retention advice, Expected Monthly Charge `$` vs. actual bill, and *"Why This Prediction?"* SHAP factor bars.
  2. **Batch CSV Analyzer (Web):** Upload multiple customers and export scored CSV.
  3. **Model Comparison & XAI Gallery:** Interactive view of our 15-algorithm tables, Seaborn Confusion Matrices, **ROC Curves**, and **Global SHAP Beeswarm** plots.

---

### Phase 7: IEEE Format Report — Maximum 6 Pages (Faculty Requirement 7)
Author a strict **$\le 6$-page two-column IEEE conference paper** (`\documentclass[conference]{IEEEtran}`, ready for Overleaf + compiled PDF) structured to the faculty's exact specification:

| IEEE Section | Planned Page Budget | Exact Contents (Per Faculty Rubric 7.1–7.7) |
|---|---|---|
| **Title, Authors & Abstract (7.2)** | ~0.4 page | Concise summary of the whole paper: what CustomerLens is, the gap in existing single-task telecom studies, how our unified leak-free pipeline + web app is built, and the exact winning metrics across Classification, Regression, and Clustering. |
| **I. Introduction (7.3)** | ~0.7 page | Telecom customer retention & pricing motivation, limitations of isolated ML models, research objectives, and 4 bulleted contributions of CustomerLens. |
| **II. Literature Review (7.4)** | ~0.9 page | Review of **real, verifiable published papers** on Telco churn prediction and customer segmentation, a compact **Literature Gap Comparison Table** (showing gaps such as single-task focus, black-box predictions without **SHAP** explainability, lack of billing regression, or no deployed app), and how CustomerLens addresses those gaps. |
| **III. Methodology (7.1)** | ~1.3 pages | System architecture diagram (Preprocess → 80/20 Split → 3-Task Evaluation → Best Models + **SHAP** → Web App), dataset summary, preprocessing mathematics, candidate algorithms, and evaluation + **ROC-AUC / SHAP** formulation. |
| **IV. Results and Analysis (7.5)** | ~2.1 pages | **Written + Graphical analysis** for Classification, Regression, and Clustering: compact IEEE comparison tables (`booktabs`) + high-DPI multi-panel Seaborn/SHAP figures (Confusion Matrix heatmaps, **Overlaid ROC Curves**, **SHAP Beeswarm & Waterfall plots**, Regression Residuals, and Cluster Profile plots). |
| **V. Conclusion & VI. Future Work (7.6, 7.7)** | ~0.6 page | **Conclusion:** Summary of winning algorithms, **SHAP** key churn drivers, and deployed Web App utility. **Future Work:** Real-time telecom usage logs, counterfactual retention offers, cost-sensitive ROI optimization, and mobile app expansion. |
| **References** | *(included in 6p)* | 8–12 real IEEE-formatted scholarly citations (`[1]–[12]`). |
| **Total** | **$\le 6.0$ pages** | Verified to stay strictly within the 6-page ceiling. |

---

## 4. All Core Design Decisions — LOCKED & CONFIRMED

1. **[CONFIRMED] 5 Algorithms per Category (`15` Total):**
   - *Classification (`5`):* Logistic Regression, KNN, Gaussian Naive Bayes, Decision Tree (CART), Random Forest.
   - *Regression (`5`):* Simple Linear (`tenure`), Polynomial (`tenure`), Multiple Linear (OLS), Ridge (L2), Decision Tree Regressor.
   - *Clustering (`5`):* Simple Cluster-Seeking, Maximin, K-Means, DBSCAN, Hierarchical Agglomerative.
2. **[CONFIRMED] Full From-Scratch Implementation:** Every one of the `15` algorithms (plus preprocessing & evaluation metrics) implemented **from scratch** in clean, documented NumPy/Python with `.fit()` / `.predict()` / `.predict_proba()` interfaces (and parity-checked against `scikit-learn`).
3. **[CONFIRMED] Web App + Android-Ready Architecture (Step 6):** **FastAPI REST Backend + Modern Interactive Web Dashboard** (`app_web/`), paired with REST JSON endpoints + an offline `mobile_model_bundle.json` so a companion **Android App** (`app_android/`, Kotlin / Jetpack Compose) can work both online and 100% offline during faculty demos.
4. **[CONFIRMED] IEEE Report Format (Step 7):** Overleaf-ready **IEEE LaTeX (`\documentclass[conference]{IEEEtran}`)** in English, strictly **$\le 6$ pages**, packaged together with all 300-DPI Seaborn/ROC/SHAP figures into a single `.zip` for one-click Overleaf upload.
5. **[CONFIRMED] Strict One-Step-Per-Cell Notebook Structure:** Never bundle multiple steps into one large cell. **Every individual step**—each initial audit check (`head`, `shape/info`, `nulls`, `duplicates`, `describe`), each preprocessing action (dropping columns, type conversion, IQR boxplots, encoding, imputation/scaling), each 80/20 split, **each of the 15 from-scratch algorithms**, each comparison table, and each Seaborn / ROC / SHAP chart—must live in its **own separate, dedicated notebook cell** with a short, simple markdown caption right above it.
