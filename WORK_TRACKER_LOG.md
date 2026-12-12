# CustomerLens v2 — Work Tracker & Project Log

*Initialized: 2026-12-12 | Tracks every phase, faculty correction, figure, metric, and deliverable.*

---

## 1. Overall Phase Checklist

| Phase | Faculty Requirement | Deliverable(s) | Status |
|---|---|---|---|
| **Phase 0** | Archive v1 & lock v2 scope | `archive_v1/`, all 4 core design decisions locked | `DONE` |
| **Phase 0.5** | **0.** Dataset mount check & initial audit | Connection check, rows/cols count, null cols, hidden blanks, duplicate rows & **duplicate columns**, initial summary | `DONE` |
| **Phase 1** | **1.** Preprocess the dataset | `src/preprocess.py`, Notebook Sec 1 (`1.1–1.7`), global drops (`customerID`, `gender`), IQR & correlation plots | `DONE` |
| **Phase 2** | **2.** Split dataset (80% train / 20% test) | Stratified/consistent 80/20 splits (`random_state=42`, `5,634` train / `1,409` test) | `DONE` |
| **Phase 3** | **3.** Classification (`5` from-scratch models + Seaborn CM + **ROC** + **SHAP**) | `src/scratch_classifiers.py`, Notebook Sec 3 (`3.1–3.9`), side-by-side table, `sns.heatmap` CMs, **ROC curves**, **SHAP** plots | `DONE` |
| **Phase 4A** | **4.** Regression (`5` from-scratch models + plots + **SHAP**) | `src/scratch_regressors.py`, Notebook Sec 4A (`4A.1–4A.10`), `MAE/MSE/RMSE/R²` table, curves, residual & **SHAP** plots | `DONE` |
| **Phase 4B** | **4.** Clustering (`5` from-scratch models + plots) | `src/scratch_clusterers.py`, Notebook Sec 4B (`4B.1–4B.9`), `Silhouette/DB/CH` table, Elbow, Dendrogram, 2D grid & `sns.heatmap` profiles | `DONE` |
| **Phase 5** | **5.** Select best algorithms & train final project model (+ **SHAP** & mobile JSON) | `src/train_final_models.py`, `src/predict.py`, Notebook Sec 5 (`5.1–5.4`), `models/*`, Kaggle top-level `.zip` | `DONE` |
| **Phase 6** | **6.** Web App (`FastAPI + Cloud Static Bundle`) + Optional Android App | `app_web/`, `deploy_hf_static/`, `render.yaml`, `WEB_APP_EXPLAINER_GUIDE.md`, `sample_bulk_customers_test.csv` | `IN REVIEW (User Reviewing Live Deployment)` |
| **Phase 7** | **7.** Overleaf IEEE format report (max 6 pages, Sec 7.1–7.7) | `report_ieee/main.tex` (`IEEEtran`), `CustomerLens_Overleaf_IEEE.zip`, `CustomerLens_IEEE_Report.pdf` (verified `6` pages) | `DONE (Awaiting User Verification)` |

---

## 2. Faculty Corrections & Scope Log

*(Any new corrections or instructions you add will be recorded here immediately before execution.)*

- **2026-12-12 (Faculty Review #1):**
  1. Preprocess the dataset clearly as Step 1.
  2. Use an explicit 80% train / 20% test split.
  3. Apply all Classification algorithms and compare side-by-side in a table (`Accuracy`, `F1`, `Precision`, `Recall`, `ROC-AUC`) + graphical comparisons including **Seaborn (`seaborn`) Confusion Matrix heatmaps** and performance charts.
  4. Apply the same 80/20 split and side-by-side tabular + graphical comparison for **Regression** and **Clustering** using their standard evaluation metrics.
  5. Select the single best algorithm from each of the 3 groups and train the final project models.
  6. Integrate the final trained models into a working **Web App** (or Mobile App).
  7. Write a **maximum 6-page IEEE format report** covering: *Abstract* (summary, gap, how built, output), *Introduction*, *Literature Review* (existing similar projects, their gaps, why ours is better), *Methodology*, *Results and Analysis* (written + graphical), *Conclusion*, and *Future Work*.
- **2026-12-12 (Faculty Addition #2 — ROC Curve & SHAP):**
  - Mandatory implementation of **ROC Curves** (with AUC comparison across classifiers) and **SHAP (`shap`) Explainable AI** (global beeswarm/bar feature-importance plots + single-customer waterfall explanations, integrated into the analysis notebook, Web App, and IEEE report).
- **2026-12-12 (Locked Feature-Dropping & Target Column Specification):**
  - **Global Drops (Step 1):** `customerID` (unique ID) and `gender` ($\chi^2 = 0.48, p = 0.4866$ on `Churn`; `$0.03` weight on `MonthlyCharges`). Keep `PhoneService` (`+$20.02/mo` in Regression).
  - **Post-OHE Collinearity Drops:** Drop `MultipleLines_No phone service` and the `6` `*_No internet service` duplicate dummy columns (`7` total) for full matrix rank and clean **SHAP** attribution.
  - **Locked Target Columns:**
    1. **Classification Target:** `Churn` (`Yes = 1`, `No = 0`) — inputs: `18` remaining raw columns.
    2. **Regression Target:** `MonthlyCharges` (`$` continuous) — inputs: `16` clean raw columns (`TotalCharges` and `Churn` dropped to prevent target leakage).
    3. **Clustering Target:** *None (Unsupervised)* — inputs: `3` scaled continuous behavioral columns (`tenure`, `MonthlyCharges`, `TotalCharges`; `Churn` excluded and used only for post-hoc business profile validation).
- **2026-12-12 (Addition #3 — Initial Dataset Connection & Audit Step):**
  - Before Step 1 Preprocessing, run an explicit **Initial Dataset Audit** right after mounting the dataset: verify dataset connection/file existence, total rows (`7,043`) & columns (`21`), data types, null columns & hidden blank strings, duplicate rows AND **duplicate columns** (by name and by values), summary statistics, and initial `Churn` target countplot.
- **2026-12-12 (Confirmed Decision #4 — Overleaf IEEE Report):**
  - Report will be built specifically for **Overleaf** using official two-column IEEE format (`\documentclass[conference]{IEEEtran}`), strictly **maximum 6 pages**, bundled with all 300-DPI figures into a ready-to-upload Overleaf `.zip` project.
- **2026-12-12 (Confirmed Decisions #1, #2, #3 — 15 From-Scratch Algorithms & Web + Android Setup):**
  - **5 Algorithms per Type (`15` total):**
    - *Classification (`5`):* Logistic Regression, KNN, Gaussian Naive Bayes, Decision Tree (CART), Random Forest.
    - *Regression (`5`):* Simple Linear (`tenure`), Polynomial (`tenure`), Multiple Linear (OLS), Ridge (L2), Decision Tree Regressor.
    - *Clustering (`5`):* Simple Cluster-Seeking, Maximin, K-Means, DBSCAN, Hierarchical Agglomerative.
  - **Implementation:** **100% Full From-Scratch** in NumPy/Python for all 15 algorithms (with `.fit()` / `.predict()` / `.predict_proba()` APIs and `scikit-learn` parity cross-checks).
  - **App Architecture:** **FastAPI REST API + Modern Web Dashboard** (`app_web/`) plus exported `mobile_model_bundle.json` so a companion **Android App** (`app_android/`) can work both via REST API and 100% offline during classroom demos.
- **2026-12-12 (Confirmed Rule #5 — Strict One-Step-Per-Cell Notebook Layout):**
  - Every distinct action (mounting check, shape/dtypes, nulls/blanks, duplicate rows/columns, summary stats, each preprocessing step, each 80/20 split, each individual from-scratch algorithm, each comparison table, and each Seaborn/ROC/SHAP plot) must be placed in its **own separate notebook cell** with a short, plain-language markdown description above it.
- **2026-12-12 (Addition #6 — `Train Time (s)` in Comparison Tables):**
  - Include `Train Time (s)` as a dedicated column in all side-by-side model comparison tables (Classification, Regression, and Clustering).

---

## 3. Core Design Decisions (All Confirmed)

- [x] **D1 — Candidate Algorithms (`5` per group = `15` total):**
  - *Classification:* Logistic Regression, KNN, Gaussian Naive Bayes, Decision Tree (CART), Random Forest.
  - *Regression:* Simple Linear, Polynomial, Multiple Linear (OLS), Ridge (L2), Decision Tree Regressor.
  - *Clustering:* Simple Cluster-Seeking, Maximin, K-Means, DBSCAN, Hierarchical Agglomerative.
- [x] **D2 — Implementation Style (CONFIRMED):** **Full From-Scratch** implementations in NumPy/Python across all 15 algorithms.
- [x] **D3 — App Platform (CONFIRMED):** **FastAPI REST Backend + Modern Interactive Web Dashboard** (`app_web/`), architected with JSON endpoints + `mobile_model_bundle.json` to seamlessly support an **Android App** (`app_android/`) alongside the Web App.
- [x] **D4 — IEEE Report Tooling (CONFIRMED):** **Overleaf IEEEtran LaTeX (`\documentclass[conference]{IEEEtran}`)** (English, strict $\le 6$ pages, delivered with a one-click Overleaf `.zip` upload bundle).
- [x] **D5 — Notebook Cell Granularity (CONFIRMED):** **One step per cell** — every audit check, preprocessing operation, split, individual algorithm, table, and chart gets its own dedicated cell.

---

## 4. Planned Graphical Assets Tracker (For Notebook, App & IEEE Paper)

- [x] `fig00_initial_churn_balance.png` — Initial 300-DPI Seaborn `Churn` target countplot (`5,174` No `73.46%` vs. `1,869` Yes `26.54%`)
- [x] `fig01_preprocessing_iqr_boxplots.png` — 300-DPI 2×3 Seaborn numeric distributions (mean vs. median) & $1.5\times\text{IQR}$ boxplots
- [x] `fig01b_feature_correlation_heatmap.png` — 300-DPI Seaborn correlation heatmap of preprocessed features & targets
- [x] `fig02_classification_confusion_matrices.png` — Multi-panel Seaborn (`sns.heatmap`) confusion matrices for all 5 classifiers (20% test set)
- [x] `fig03_classification_metrics_and_roc.png` — Grouped metric bar chart + **overlaid ROC curves with AUC** (20% test set)
- [x] `fig04_shap_churn_global_and_local.png` — **SHAP Beeswarm global summary + single-customer Waterfall plot** (mandatory faculty addition)
- [x] `fig05a_regression_curves_and_all5_fits.png` — Fitted Simple Linear line & Polynomial curve on `tenure` vs. `MonthlyCharges`, customer-by-customer bill tracking curve, and all 5 Actual-vs-Predicted fit plots
- [x] `fig05_regression_comparison_and_residuals.png` — Regression metric comparison, Actual vs. Predicted scatter, and residual plots (20% test set)
- [x] `fig05b_shap_regression_global_and_local.png` — Regression **SHAP** global tariff Beeswarm & single-customer itemised bill Waterfall (`$/month`)
- [x] `fig06a_clustering_elbow_dendrogram_metrics.png` — K-Means Elbow & Silhouette sweep, from-scratch Ward Hierarchical Dendrogram, and 5-model clustering metric comparison
- [x] `fig06_clustering_comparison_and_profiles.png` — All 5 clustering 2D segment partitions, Seaborn (`sns.heatmap`) standardized cluster persona heatmap, and post-hoc churn rates
- [x] `fig07_system_architecture.png` — 300-DPI End-to-end CustomerLens v2 architecture for IEEE Methodology section

---

## 5. Stage-by-Stage Execution Results Log

### Phase 0 & Phase 0.5 (Step 0: Archive v1 + Dataset Mount & Initial Audit) — Completed `2026-12-12`
- **Archived v1:** Moved all v1 files (`notebooks/`, `src/`, `models/`, `docs/`, `README.md`, `requirements.txt`, `data/split_indices.json`) into `archive_v1/`.
- **Environment verified:** Python `3.14.3`, `numpy 2.4.4`, `pandas 3.0.6`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `matplotlib 3.10.9`, `seaborn 0.13.2`, `shap 0.54.1`, `fastapi 0.167.0`, `RANDOM_STATE = 42`.
- **Notebook created (`notebooks/CustomerLens_v2.ipynb` — 8 separate code cells, 1 step per cell):**
  1. **Cell 0.1:** Core imports, Seaborn `whitegrid` theme, and `RANDOM_STATE = 42`.
  2. **Cell 0.2 (Mount Verification):** Confirmed `CONNECTED (True)` at `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` (`954.59 KB`), with auto-detection ready for Kaggle `/kaggle/input/`.
  3. **Cell 0.3 (`head` / `tail`):** Verified first 5 and last 3 customer records.
  4. **Cell 0.4 (Shape & Schema):** **`7,043` rows × `21` columns** (`3` numeric-typed: `SeniorCitizen`, `tenure`, `MonthlyCharges`; `18` text-typed including `TotalCharges` and `Churn`).
  5. **Cell 0.5 (Nulls & Hidden Blanks):** `0` completely empty columns, `0` standard `NaN` values, and **`11` hidden blank-space (`" "`) strings in `TotalCharges`** (all `11` rows have `tenure == 0` and `Churn == "No"`).
  6. **Cell 0.6 (Duplicate Rows & Duplicate Columns):** `0` fully duplicated rows, `0` duplicate `customerID`s (`22` distinct customers happen to share identical basic 1-month plans), **`0` duplicate column names**, and **`0` duplicate-content columns**.
  7. **Cell 0.7 (Descriptive Summary):** Raw numeric `describe()` (`tenure`: `0–72`, mean `32.37`; `MonthlyCharges`: `$18.25–$118.75`, mean `$64.76`) and categorical frequency summaries.
  8. **Cell 0.8 (Initial Target Balance):** `Churn = No`: **`5,174` (`73.46%`)** vs. `Churn = Yes`: **`1,869` (`26.54%`)**; exported 300-DPI Seaborn countplot to `figures/fig00_initial_churn_balance.png`.

### Phase 1 (Step 1: Dataset Preprocessing — Full From-Scratch) — Completed `2026-12-12`
- **Module created:** `src/preprocess.py` (`chi_square_independence_scratch`, `compute_iqr_outliers_scratch`, `encode_binary_columns_scratch`, `one_hot_encode_clean_scratch`, `ScratchMedianImputer`, `ScratchStandardScaler`, `stratified_split_scratch`).
- **Notebook cells executed (`notebooks/CustomerLens_v2.ipynb` — 7 separate code cells, `1.1` to `1.7`):**
  1. **Cell 1.1 (Chi-Square Feature Check & Global Drops):** Verified `gender` has no association with `Churn` ($\chi^2 = 0.522, p = 0.469834$), whereas `Contract` ($\chi^2 = 1184.597$), `OnlineSecurity` ($\chi^2 = 849.999$), `TechSupport` ($\chi^2 = 828.197$), and `InternetService` ($\chi^2 = 732.310$) are top drivers, and `PhoneService` is kept for `+$20/mo` billing regression. Dropped `['customerID', 'gender']` → shape `(7043, 19)`.
  2. **Cell 1.2 (`TotalCharges` Numeric Conversion):** Converted `TotalCharges` to `float64`, exposing `11` `NaN`s (`0` in all other `18` columns).
  3. **Cell 1.3 (From-Scratch $1.5\times\text{IQR}$ Outlier Detection):** Found **`0` outliers** across `tenure` (`[-60.0, 124.0]`), `MonthlyCharges` (`[-46.03, 171.38]`), and `TotalCharges` (`[-4688.48, 8884.67]`). Zero rows deleted.
  4. **Cell 1.4 (Seaborn Distributions & Boxplots):** Exported 300-DPI 2×3 figure to `figures/fig01_preprocessing_iqr_boxplots.png`.
  5. **Cell 1.5 (Binary Label Encoding):** Mapped `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`, and `Churn` into `0/1` integers.
  6. **Cell 1.6 (Collinearity-Free One-Hot Encoding):** Generated `21` drop-first OHE columns across the `10` multi-category columns, verified `100%` equality for all `7` `'No phone/internet service'` duplicates, and dropped those `7` duplicates → `df_preprocessed` shape **`(7043, 23)`** (`22` features + `Churn`), verified **Full Column Rank = `22 / 22`**.
  7. **Cell 1.7 (Leak-Safe Imputer/Scaler Setup & Correlation Heatmap):** Kept `11` `TotalCharges` `NaN`s un-imputed until Step 2's 80/20 split so `ScratchMedianImputer` and `ScratchStandardScaler` fit strictly on the 80% training split; exported 300-DPI Seaborn heatmap to `figures/fig01b_feature_correlation_heatmap.png`.

### Phase 2 & Phase 3 (Step 2: 80/20 Split & Step 3: 5 From-Scratch Classifiers + Seaborn CM + ROC + SHAP) — Completed `2026-12-12`
- **Module created:** `src/scratch_classifiers.py` (`ScratchLogisticRegression`, `ScratchKNNClassifier`, `ScratchGaussianNB`, `ScratchDecisionTreeClassifier`, `ScratchRandomForestClassifier`, `confusion_matrix_scratch`, `roc_curve_auc_scratch`, `evaluate_classifier_scratch`) — verified exact `1e-12` metric/ROC-AUC parity against `scikit-learn`.
- **Notebook cells executed (`notebooks/CustomerLens_v2.ipynb` — 11 separate Kaggle-standalone code cells, `2.1–2.2` and `3.1–3.9`):**
  1. **Cell 2.1 (Stratified 80/20 Split):** `5,634` train rows (`79.99%`, `1,495` Churn=`26.54%`) and `1,409` test rows (`20.01%`, `374` Churn=`26.54%`) with `RANDOM_STATE = 42`.
  2. **Cell 2.2 (Train-Only Imputation & Standard Scaling):** Learned `TotalCharges` median `$1,422.05` and feature means/stds strictly on the 80% train split; `0` remaining `NaN`s (`X_train_clf`: `(5634, 22)`, `X_test_clf`: `(1409, 22)`).
  3. **Cell 3.1 (`ScratchLogisticRegression`):** Train-val tuned threshold `t* = 0.26`; `Accuracy = 0.7381`, `Precision = 0.5041`, `Recall = 0.8235`, `F1 = 0.6254`, `ROC-AUC = 0.8420`, `Train Time = 0.4163s`.
  4. **Cell 3.2 (`ScratchKNNClassifier`):** Train-val tuned odd `K = 25`, `t* = 0.32` (`val F1 = 0.6531`); test `Accuracy = 0.7133`, `Precision = 0.4758`, `Recall = 0.7888`, `F1 = 0.5936`, `ROC-AUC = 0.8220`, `Train Time = 0.0004s`.
  5. **Cell 3.3 (`ScratchGaussianNB`):** Train-val tuned `t* = 0.70`; `Accuracy = 0.7559`, `Precision = 0.5292`, `Recall = 0.7273`, `F1 = 0.6126`, `ROC-AUC = 0.8272`, `Train Time = 0.0021s`.
  6. **Cell 3.4 (`ScratchDecisionTreeClassifier` CART):** Train-val tuned `t* = 0.28`; `Accuracy = 0.7353`, `Precision = 0.5009`, `Recall = 0.7861`, `F1 = 0.6119`, `ROC-AUC = 0.8263`, `Train Time = 0.0920s`.
  7. **Cell 3.5 (`ScratchRandomForestClassifier`, 60 Trees):** Train-val tuned `t* = 0.38`; `Accuracy = 0.7906`, `Precision = 0.5934`, `Recall = 0.6711`, `F1 = 0.6299`, `ROC-AUC = 0.8455`, `Train Time = 2.8789s`.
  8. **Cell 3.6 (Side-by-Side Table with `Threshold (t*)` & `Train Time (s)`):** Unanimous Winner = **`Random Forest`** (#1 `F1-Score = 0.6299`, #1 `ROC-AUC = 0.8455`, #1 `Accuracy = 79.06%`, #1 `Precision = 59.34%`).
  9. **Cell 3.7 (Seaborn Confusion Matrices):** Exported 300-DPI 2×3 heatmap grid to `figures/fig02_classification_confusion_matrices.png`.
  10. **Cell 3.8 (Grouped Metric Bars + Overlaid ROC Curves):** Exported 300-DPI 2-panel comparison to `figures/fig03_classification_metrics_and_roc.png`.
  11. **Cell 3.9 (SHAP Global Beeswarm + Local Waterfall):** Computed `shap.PermutationExplainer` on `Random Forest`; top churn drivers by mean `|SHAP|`: `InternetService_Fiber optic` (`0.0702`), `tenure` (`0.0658`), `TotalCharges` (`0.0475`), `Contract_Two year` (`0.0369`), `MonthlyCharges` (`0.0270`), `PaymentMethod_Electronic check` (`0.0239`). Exported 300-DPI 2-panel SHAP figure to `figures/fig04_shap_churn_global_and_local.png`.

### Phase 4A (Step 4A: 80/20 Split & 5 From-Scratch Regressors on `MonthlyCharges` + Diagnostics + SHAP) — Completed `2026-12-12`
- **Module created:** `src/scratch_regressors.py` (`ScratchSimpleLinearRegression`, `ScratchPolynomialRegression`, `ScratchMultipleLinearRegression`, `ScratchRidgeRegression`, `ScratchDecisionTreeRegressor`, `evaluate_regressor_scratch`) — verified exact `1e-12` metric parity against `scikit-learn`.
- **Notebook cells executed (`notebooks/CustomerLens_v2.ipynb` — 10 separate Kaggle-standalone code cells, `4A.1–4A.10`, total `72` notebook cells):**
  1. **Cell 4A.1 (80/20 Split & Leakage Guard):** Target = `MonthlyCharges ($)`; excluded `['TotalCharges', 'Churn']` (`20` clean full-rank features); scaled `tenure` strictly on the 80% training split (`5,634` train / `1,409` test).
  2. **Cell 4A.2 (`ScratchSimpleLinearRegression` on `tenure`):** `MAE = $24.9071`, `MSE = 832.1806`, `RMSE = $28.8475`, `R² = 0.046484`.
  3. **Cell 4A.3 (`ScratchPolynomialRegression` on `tenure`):** Train-val tuned degree `d = 5`; `MAE = $24.8622`, `MSE = 829.9561`, `RMSE = $28.8090`, `R² = 0.049033`.
  4. **Cell 4A.4 (`ScratchMultipleLinearRegression` OLS, 20 features):** `MAE = $0.8093`, `MSE = 1.1198`, `RMSE = $1.0582`, `R² = 0.998717`.
  5. **Cell 4A.5 (`ScratchRidgeRegression` L2, 20 features):** Train-val tuned `α = 0.5`; **`MAE = $0.8087`, `MSE = 1.1191`, `RMSE = $1.0579`, `R² = 0.998718`** (**Unanimous #1 Winner** across every regression metric!).
  6. **Cell 4A.6 (`ScratchDecisionTreeRegressor` CART, 20 features):** Train-val tuned `max_depth = 10`; `MAE = $1.1402`, `MSE = 2.8003`, `RMSE = $1.6734`, `R² = 0.996791`.
  7. **Cell 4A.7 (Styled Benchmark Card with `Train Time (s)`):** Unanimous Winner = **`Ridge Regression (α=0.5)`** (#1 lowest `MAE`, `MSE`, `RMSE`, and #1 highest `R² = 0.998718`).
  8. **Cell 4A.8 (Visual Regression Curves & All-5-Models Fit Grid):** Exported 300-DPI figure `figures/fig05a_regression_curves_and_all5_fits.png` showing fitted Simple Linear line & Polynomial curve over Internet-tier customer scatter, sorted 65-customer bill tracking profile, and all 5 Actual-vs-Predicted fit panels side-by-side.
  9. **Cell 4A.9 (4-Panel 300-DPI Seaborn Diagnostics):** Exported `figures/fig05_regression_comparison_and_residuals.png` (Error bars, `R²` bars, Actual-vs-Predicted scatter, and `$0.00`-centered residual KDE).
  10. **Cell 4A.10 (Regression SHAP in `$/month`):** Exported 300-DPI 2-panel SHAP figure `figures/fig05b_shap_regression_global_and_local.png` + Top 10 tariff pricing drivers table recovering the exact underlying add-on pricing table (`Fiber optic +$24.96`, `InternetService_No -$25.04`, `PhoneService +$20.02`, `StreamingTV +$10.01`, `StreamingMovies +$10.00`, `MultipleLines +$5.05`, `Security/Backup/Protection/Support +$5.00` each).

### Phase 4B (Step 4B: 80/20 Split & 5 From-Scratch Unsupervised Clusterers + Dendrogram + Persona Heatmap) — Completed `2026-12-12`
- **Module created:** `src/scratch_clusterers.py` (`ScratchSimpleClusterSeeking`, `ScratchMaximinClustering`, `ScratchKMeans`, `ScratchDBSCAN`, `ScratchAgglomerativeClustering`, `silhouette_score_scratch`, `davies_bouldin_index_scratch`, `calinski_harabasz_index_scratch`) — verified exact `1e-10` metric parity against `scikit-learn`.
- **Notebook cells executed (`notebooks/CustomerLens_v2.ipynb` — 9 separate Kaggle-standalone code cells, `4B.1–4B.9`, total `90` notebook cells):**
  1. **Cell 4B.1 (80/20 Split & Unsupervised 3D Space):** Scaled `['tenure', 'MonthlyCharges', 'TotalCharges']` strictly on 80% train (`5,634` train / `1,409` test; `Churn` strictly excluded).
  2. **Cell 4B.2 (`ScratchSimpleClusterSeeking`, `T = 2.15`):** `Clusters = 3`, `Train Silhouette = 0.4359`, `Test Silhouette = 0.4443`, `Davies-Bouldin = 0.8109`, `Calinski-Harabasz = 5,816.2`.
  3. **Cell 4B.3 (`ScratchMaximinClustering`, `θ = 0.55`):** `Clusters = 6`, `Train Silhouette = 0.3013`, `Test Silhouette = 0.2872`, `Davies-Bouldin = 0.9759`, `Calinski-Harabasz = 4,947.1`.
  4. **Cell 4B.4 (`ScratchKMeans`, `K = 4`, K-Means++):** **`Clusters = 4`, `Train Silhouette = 0.4744`, `Test Silhouette = 0.4606`, `Davies-Bouldin = 0.7040` (#1 Global Minimum), `Calinski-Harabasz = 7,748.3` (#1 Highest)** — **Unanimous #1 Winner** across every unsupervised clustering metric!
  5. **Cell 4B.5 (`ScratchDBSCAN`, `ε = 0.16, min_samples = 35`):** `Clusters = 8` + `1,194` noise points (`21.2%` unclustered, transductive), `Train Silhouette = 0.3413`, `Davies-Bouldin = 0.7235`, `Calinski-Harabasz = 2,629.6`.
  6. **Cell 4B.6 (`ScratchAgglomerativeClustering`, Ward Linkage `K = 4`):** `Clusters = 4`, `Train Silhouette = 0.3938`, `Test Silhouette = 0.3973`, `Davies-Bouldin = 0.9362`, `Calinski-Harabasz = 5,875.1`.
  7. **Cell 4B.7 (Styled Benchmark Card with `Train Time (s)`):** Unanimous Winner = **`K-Means (K=4, K-Means++)`**.
  8. **Cell 4B.8 (3-Panel Diagnostic Chart):** Exported 300-DPI `figures/fig06a_clustering_elbow_dendrogram_metrics.png` (K-Means Elbow/Silhouette curve, from-scratch Ward Hierarchical Dendrogram, and 5-model metric bars).
  9. **Cell 4B.9 (All 5 Segment Partitions & Seaborn Persona Profile Heatmap):** Exported 300-DPI `figures/fig06_clustering_comparison_and_profiles.png` + 4-persona business playbook (`Cluster 0` New Budget `24.3%` churn; `Cluster 1` Loyal Low-Spend `5.4%` churn; `Cluster 2` New High-Spend Fiber **`48.4%` churn**; `Cluster 3` Loyal VIP `15.4%` churn).

### Phase 5 (Step 5: Final Winner Selection, Unified Project Model Training, Live SHAP Predictor & Kaggle Bundle) — Completed `2026-12-12`
- **Production scripts created:**
  - `src/train_final_models.py`: Trains & exports all 3 winning from-scratch models + leak-safe preprocessors + 15-model benchmarks + SHAP summaries + offline Android JSON bundle.
  - `src/predict.py`: Unified `CustomerLensPredictor` (`predict_single` in `~37 ms` including live Churn & Billing SHAP waterfalls, plus vectorised `predict_batch` for CSV uploads).
- **Exported production artifacts (`models/`):**
  - `churn_classifier.joblib` (`1,263.85 KB` — Winning `ScratchRandomForestClassifier`, 60 CART trees, `t* = 0.38`)
  - `monthly_charge_regressor.joblib` (`0.50 KB` — Winning `ScratchRidgeRegression`, `α = 0.5`)
  - `customer_clusterer.joblib` (`44.59 KB` — Winning `ScratchKMeans`, `K = 4`)
  - `preprocessors.joblib` (`8.43 KB` — Train-only imputers, scalers, and SHAP background baselines)
  - `metadata.json` (`12.19 KB` — Complete 15-algorithm benchmark tables, 4 personas, and global SHAP drivers for Web App & IEEE report)
  - `mobile_model_bundle.json` (`414.18 KB` — 100% pure-JSON offline inference bundle for Android)
- **Notebook cells executed (`notebooks/CustomerLens_v2.ipynb` — 4 separate Kaggle-standalone code cells, `5.1–5.4`, completing the 98-cell notebook):**
  1. **Cell 5.1:** Executive summary card of all 3 unanimous winning algorithms.
  2. **Cell 5.2:** Production model & offline Android JSON export verification card.
  3. **Cell 5.3:** Live end-to-end 3-model + SHAP verification on contrasting High-Risk vs. Loyal VIP holdout customers.
  4. **Cell 5.4:** Top-level archive `CustomerLens_v2_Figures_and_Models.zip` (`17` files: all `11` 300-DPI figures + all `6` model files) saved directly at `PROJECT_ROOT` (`/kaggle/working/` on Kaggle) for 1-click download.

### Phase 6 (Step 6: FastAPI REST Backend + Modern Interactive Web Application) — Completed `2026-12-12`
- **Backend & Frontend files created:**
  - `app_web/main.py` — FastAPI REST server (`GET /api/health`, `GET /api/metadata`, `GET /api/customers/search`, `POST /api/predict`, `POST /api/simulate`, `POST /api/batch`, `GET /api/batch/sample`, `GET /api/mobile-bundle`).
  - `app_web/static/index.html`, `app_web/static/styles.css`, `app_web/static/app.js` — Built with Google Modern Web Guidance patterns (`document.startViewTransition` smooth tab switching, native `<dialog>` light-dismiss figure zoom & API inspector, `:user-invalid`, `accent-color`, Light/Dark theme switcher, and `@media print` executive audit stylesheet).
  - `run_webapp.bat` — One-click Windows launcher opening `http://127.0.0.1:8000`.
  - `WEB_APP_EXPLAINER_GUIDE.md` — Comprehensive plain-English Web App Explainer Report, feature-by-feature manual, 3-minute live faculty demo script, and free hosting guide.
  - `sample_bulk_customers_test.csv` — Ready-to-upload 50-customer active CRM sample CSV (`Churn` excluded; verified `15` `Needs Call` alerts, `5` `Paying Above Fair Price` accounts, `$1,130.45/mo` revenue at risk).
  - `Dockerfile`, `.dockerignore`, `render.yaml`, and HF-configured `README.md` — 1-click free cloud deployment files for **Hugging Face Spaces** and **Render.com** (with Python-version self-healing model loader in `src/predict.py`).
- **All 3 ML Algorithm Types + Value-Add Features Verified Live in Browser (`http://127.0.0.1:8000`, 0 JS/network errors):**
  1. **Classification Use Case (`Random Forest`, `t* = 0.38`):** Churn Early-Warning Triage with SVG Risk Gauge + Live Churn SHAP Waterfall.
  2. **Regression Use Case (`Ridge Regression`, `α = 0.5`):** Fair-Tariff & Overcharge Audit (`Actual Bill` vs. `Fair Expected Tariff` + `"Align Input Bill to Fair Tariff"`) + Live Itemised Billing SHAP (`$/month`).
  3. **Clustering Use Case (`K-Means`, `K = 4`):** Unsupervised Customer Persona Segmentation + Live 2D SVG Cluster Centroid Map (`YOU` pin + affinity `%` to all 4 centroids) + tailored Retention Playbook.
  4. **Additional Features:** Real 7,043-row Telco `customerID` search with historical ground-truth badge, 4 quick demo presets, **Interactive What-If Retention & Net Annual ROI (`$/yr`) Simulator**, **100-Customer Sample Cohort & Custom CSV Revenue-at-Risk Portfolio Scorer** (with 1-click `"Inspect ->"` into Studio & scored CSV export), **15-Algorithm Benchmark Explorer + 11-Figure 300-DPI Lightbox Gallery**, **REST API & Offline Android JSON Inspector**, and zero-cost no-Docker Hugging Face Static bundle (`deploy_hf_static/`) + Render Python Free (`render.yaml`). *(Status: Kept `IN REVIEW` while user verifies live cloud deployment.)*

### Phase 7 (Step 7: Overleaf IEEE Conference Report — Strict Max 6 Pages) — Completed `2026-12-12`
- **Literature reviewed before writing (`13` real, verifiable citations `[1]–[13]`):**
  - Read full-text recent IBM Telco (`n = 7,043`) studies via arXiv (`Ali et al., arXiv:2607.10260`; `Gaddamwar, arXiv:2608.26151`; `Roy, arXiv:2610.00118`) alongside peer-reviewed IEEE/Springer/Elsevier papers (`Ullah et al., IEEE Access 2019`; `Wu et al., IEEE Access 2021`; `Lalwani et al., Computing 2022`; `Ahmad et al., J. Big Data 2019`; `Asif et al., Results in Engineering 2025`) and foundational method papers (`Lundberg & Lee 2017 SHAP`, `Breiman 2001 RF`, `Hoerl & Kennard 1970 Ridge`, `Arthur & Vassilvitskii 2007 k-means++`).
- **Report deliverables created (`report_ieee/` & `figures/`):**
  - `figures/fig07_system_architecture.png` — 300-DPI end-to-end 6-stage CustomerLens system architecture diagram.
  - `report_ieee/main.tex` — Official two-column IEEE conference LaTeX source (`\documentclass[conference]{IEEEtran}`) fulfilling all faculty rubric sections (`7.1–7.7`):
    - **Abstract (7.2):** Summary of CustomerLens, gaps in prior single-task/leaky studies, leak-free 15-from-scratch-model + SHAP + SaaS architecture, and exact winning holdout outputs (`RF Acc=79.06%, F1=0.6299, AUC=0.8455`; `Ridge MAE=$0.81, RMSE=$1.06, R²=0.9987`; `K-Means K=4 Sil=0.4744/0.4606`, `48.4%`-churn cohort).
    - **I. Introduction (7.3):** Telecom subscriber economics, 4 CRM deployment barriers, and 4 numbered contributions.
    - **II. Literature Review (7.4):** Critical synthesis of 8 real studies + **Table I** comparing dataset, paradigms, metrics, XAI/UI, and concrete gaps solved by CustomerLens.
    - **III. Methodology (7.1):** System architecture (`Fig. 1`), Step 0 audit & Step 1 collinearity-free preprocessing (`22/22` full rank), strict 80/20 split (`5,634` / `1,409`, `seed=42`), mathematical formulations of all `15` from-scratch models, trapezoidal ROC-AUC (`Eq. 1`), and dual additive SHAP (`Eq. 2`).
    - **IV. Results and Analysis (7.5):** Both **written and graphical analysis** across Classification (`Table II` + Seaborn Confusion Matrices `Fig. 2` + Metrics & Overlaid ROC Curves `Fig. 3` + Global/Local Churn SHAP `Fig. 4`), Regression (`Table III` + Error/Residuals `Fig. 5` + Billing SHAP `Fig. 6`), Clustering (`Table IV` & `Table V` + 5-Model Partitions & Seaborn Persona Heatmap `Fig. 7`), and Deployed SaaS Web App (`Fig. 8` + counterfactual ROI & 50-account CRM batch audit).
    - **V. Conclusion (7.6)** & **VI. Future Work (7.7)** + **References (`[1]–[13]`)**.
  - `report_ieee/CustomerLens_IEEE_Report.pdf` — Locally compiled & visually verified across all pages: **exact 6 pages (`<= 6` page limit strictly met)**, `0` compilation errors, `0` overflowing tables.
  - `report_ieee/CustomerLens_Overleaf_IEEE.zip` (`6,557.2 KB`, POSIX forward-slash paths) — One-click Overleaf `Upload Project` bundle (`main.tex` + `figures/*.png`).
  - `report_ieee/OVERLEAF_UPLOAD_README.md` — Quick instructions for uploading to Overleaf and filling in team names/emails on lines 21–24.
