# CustomerLens: Project Context and Agent Instructions

*Give this whole file to an AI coding agent (Claude Code, Cursor, Copilot, or similar) together with the lab file `All_Lab_Codes.txt`, and tell it to read the file and follow Part 2. Part 1 is the project specification and Part 2 is the agent's job.*

---

# Part 1: Project Context

## 1. Goal

CustomerLens is one connected machine learning pipeline, built on a single telecom dataset, for a university Machine Learning course. It trains, tests, and saves a working model that an app or interface can use later. It does four things:

- **Pre-processing:** imputation, outlier detection, encoding, scaling.
- **Clustering:** segment customers into groups.
- **Classification:** predict whether a customer will churn.
- **Regression:** predict a customer's expected monthly charge.

From each group (classification, regression, clustering) **one algorithm is chosen** using a fair, documented comparison, and the student must be able to explain to a supervisor exactly what was done and why.

**Scope rule:** only algorithms taught in the lab sessions are active. Everything else is **parked** (section 4) until the course teacher confirms it.

## 2. Dataset and source

| Item | Detail |
|---|---|
| Name | Telco Customer Churn |
| Original source | IBM sample datasets |
| Where to download | Kaggle, dataset by BlastChar: https://www.kaggle.com/datasets/blastchar/telco-customer-churn (free account needed) |
| File | `WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| Size | 7,043 rows, 21 columns, one row per customer, no duplicate customer IDs |
| Number of datasets used | One. Clustering, classification, and regression all use this same file. |

Suggested local path: `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

### Column dictionary

| Column | Meaning and values |
|---|---|
| `customerID` | Unique ID. Drop it. |
| `gender` | Male 3,555 / Female 3,488 |
| `SeniorCitizen` | 0 (5,901) or 1 (1,142). Numeric type but really a binary category. |
| `Partner` | Yes / No |
| `Dependents` | Yes / No |
| `PhoneService` | Yes 6,361 / No 682 |
| `MultipleLines` | Yes / No / No phone service |
| `InternetService` | Fiber optic 3,096 / DSL 2,421 / No 1,526 |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | Each: Yes / No / No internet service (1,526 customers have no internet) |
| `tenure` | Months with the company, 0 to 72, mean about 32 |
| `Contract` | Month-to-month 3,875 / Two year 1,695 / One year 1,473 |
| `PaperlessBilling` | Yes 4,171 / No 2,872 |
| `PaymentMethod` | Electronic check 2,365 / Mailed check 1,612 / Bank transfer (automatic) 1,544 / Credit card (automatic) 1,522 |
| `MonthlyCharges` | Monthly bill in dollars, 18.25 to 118.75, mean about 64.76 |
| `TotalCharges` | Total billed so far. Stored as text, with 11 blank values. |
| `Churn` | Classification target: No 5,174 (about 73%) / Yes 1,869 (about 27%) |

### Known data facts and quirks

- `TotalCharges` is text. The 11 blanks are customers with tenure 0. Convert with `pd.to_numeric(..., errors='coerce')`, then impute.
- Only three truly numeric columns: `tenure`, `MonthlyCharges`, `TotalCharges`. Use these for clustering and the IQR outlier check.
- Classes are imbalanced (73/27), so accuracy alone is misleading.
- `TotalCharges` is roughly `tenure` x `MonthlyCharges`.
- 'No internet service' and 'No phone service' are real categories, not missing values.
- The numeric columns are fairly clean, so the IQR check may find few or no outliers. Report what is actually found. Do not invent outliers.

## 3. Syllabus and what the labs covered

Mid syllabus: introduction to ML; pre-processing (imputation, label and target encoding, K-fold encoding, IQR, quartile, inlier, outlier); Naive Bayes; regression (linear, multiple, logistic); Find-S; KNN; Candidate Elimination; concept learning; mathematical and analytical problems. Clustering list from the instructor: cluster-seeking, maximum distance, K-means, DBSCAN, fuzzy clustering (item cut off in the screenshot), hierarchical.

Lab sessions (from `All_Lab_Codes.txt`):

| Lab | Content |
|---|---|
| Lab 1 | numpy, pandas, matplotlib basics |
| Lab 2 | Data cleaning and imputation (median, group-wise median), duplicates, type conversion, validity checks |
| Lab 3 | KNN from scratch, K chosen by cross-validation |
| Lab 4 | Linear and polynomial regression (MAE, RMSE, R2, residuals, Pipeline with StandardScaler) |
| Lab 5 | Logistic regression (confusion matrix, classification report, predict_proba) |
| Lab 6 | Find-S from scratch |
| Lab 7 | Simple cluster-seeking and maximum distance (maximin) from scratch |
| Lab 8 | DBSCAN from scratch and with scikit-learn, k-distance plot (K-means appears only as a comparison call) |
| Lab 9 | Hierarchical clustering from scratch, dendrogram, linkage comparison |

## 4. Algorithms by type: active vs parked

### Clustering

| Type | Algorithm | Status | Lab |
|---|---|---|---|
| Threshold-based | Simple cluster-seeking | **Active** | Lab 7 |
| Threshold-based | Maximum distance (maximin) | **Active** | Lab 7 |
| Density-based | DBSCAN | **Active** | Lab 8 |
| Hierarchical | Hierarchical (agglomerative) | **Active** | Lab 9 |
| Centroid-based | K-means | Parked | Lab 8 has only a sklearn comparison call, no lab of its own |
| Soft / fuzzy | Fuzzy clustering | Parked | Not taught in lab |

### Classification

| Type | Algorithm | Status | Lab |
|---|---|---|---|
| Distance-based | KNN | **Active** | Lab 3 |
| Linear, probabilistic output | Logistic regression | **Active** | Lab 5 |
| Probabilistic | Naive Bayes | Parked | Not taught in lab |

### Regression

| Type | Algorithm | Status | Lab |
|---|---|---|---|
| Linear | Simple linear regression | **Active** | Lab 4 |
| Linear | Multiple linear regression | **Active** | Lab 4 (suggested as an exercise) |

### Concept learning

| Type | Algorithm | Status | Lab |
|---|---|---|---|
| Hypothesis search | Find-S | Parked (by choice, although it was taught in Lab 6) | Lab 6 |
| Hypothesis search | Candidate Elimination | Parked | Not taught in lab |

### Pre-processing techniques

These are not clustering, classification, or regression algorithms, and the Telco data needs them to run, so they stay active. Imputation follows Lab 2. The other three were not shown in lab and should be kept simple.

| Technique | Status | Note |
|---|---|---|
| Imputation | **Active** | Lab 2 style (median fill) |
| Quartile, IQR, inlier / outlier | **Active** | Not shown in lab |
| Label encoding | **Active** | Needed for Yes/No columns, not shown in lab |
| Target encoding and K-fold target encoding | **Active** | Not shown in lab; apply to `PaymentMethod` and `Contract` only |
| Scaling (StandardScaler) | **Active** | Used in Labs 4 and 8 |

### Taught in lab but not in the syllabus list (optional extras)

Polynomial regression, cross-validation, Pipeline, and the evaluation metrics (MAE, RMSE, R2, confusion matrix, classification report). Cross-validation and the metrics are used in the plan. Polynomial regression is optional.

## 5. Build order

1. **Load, fix types, split.** Drop `customerID`, convert `TotalCharges` to numeric, then split 80/20 stratified on `Churn` (`random_state=42`). The test set is not touched again until step 6.
2. **Fit pre-processing on the training set only.** Imputation, IQR outlier check, encoding, scaling. Apply the same fitted steps to the test set.
3. **Choose the clustering method** (section 7).
4. **Choose the classifier** (section 7).
5. **Choose the regressor and run the leakage check** (sections 7 and 8).
6. **Final test.** Run the three winners on the test set **once** and report those numbers.
7. **Save and package** the model for an app (section 10).
8. **Write the supervisor explanation** from the project log (section 11).

## 6. How the data trains the models

- **Split:** 80% train / 20% test, stratified on `Churn`, `random_state=42`. Stratifying keeps the 73/27 churn ratio in both sets so the test result is fair.
- **Fit on training only:** imputation values, encodings, scaler, and clustering are learned from the training set and then applied to the test set. This prevents leakage from the test set.
- **K-fold target encoding:** for `PaymentMethod` and `Contract`, encode the training rows using out-of-fold target means (for example 5 folds, with smoothing). Encode the test rows using the mapping learned from the full training set.
- **Clustering:** fit on the training set. Simple cluster-seeking and maximum distance give centres, so a new row is assigned to the nearest centre. DBSCAN is O(n squared), so use vectorised distances. Noise points (label -1) are a valid category. Hierarchical clustering from scratch is slow, so show the merge steps on about 30 to 50 points and run scipy / scikit-learn on a random sample of 300 to 500 rows.
- **Classification:** inputs are the prepared features plus the cluster label. Target is `Churn` (Yes = 1).
- **Regression:** target is `MonthlyCharges`. Exclude `TotalCharges` (it leaks the answer) and `customerID`.
- **Tuning and choosing use cross-validation on the training set. The test set is used once at the end.** If the winner were picked by looking at test scores repeatedly, the final test result would no longer be an honest estimate.

## 7. How the best algorithm in each group is chosen

| Group | Candidates | Selection rule |
|---|---|---|
| **Classification** | Logistic Regression (default and `class_weight='balanced'`), KNN (K tuned with stratified 5-fold CV) | Highest **F1 for the Churn class** (mean over 5-fold CV on the training set, with standard deviation). Also report precision, recall, ROC-AUC, and the confusion matrix, and compare with a "predict nobody churns" baseline. If two models are within about 0.01 F1, choose logistic regression because it is easier to explain. Optional: choose the probability threshold that maximises F1 on cross-validated training predictions, and fix it before the final test. |
| **Regression** | Simple linear (tenure only), multiple linear | Lowest **RMSE** under CV on the training set. Report MAE and R2 as well. The simple model is the baseline that shows how much extra features help. |
| **Clustering** | Simple cluster-seeking, maximum distance, DBSCAN, hierarchical | There are no labels, so there is no accuracy. Compare **silhouette score** and **Davies-Bouldin index** (compute silhouette on a sample of about 3,000 rows for speed), plus whether the clusters are **interpretable** (meaningful differences in tenure, charges, and churn rate, no tiny clusters). The method must also be able to **assign a new customer to a cluster**, which favours cluster-seeking and maximum distance (nearest centre) over DBSCAN and hierarchical. |

**Why F1 for classification:** only 27% of customers churn, so a model that says "nobody churns" scores about 73% accuracy but is useless. F1 balances catching churners (recall) against false alarms (precision).

**Why RMSE for regression:** RMSE is measured in the same unit as the target (dollars), so it reads as "the model's typical error is about $X". It squares the errors before averaging, so large billing mistakes count more than small ones, which is what we want when a wrong bill is costly. It is also the metric used in Lab 4. MAE (the plain average error) and R2 (the share of the variation the model explains) are reported next to it as a cross-check.

**Why silhouette, Davies-Bouldin, and interpretability for clustering:** clustering has no correct answers to score against, so we judge how good the groups are. Silhouette (from -1 to 1, higher is better) measures how close each customer is to their own cluster compared with the nearest other cluster. Davies-Bouldin (lower is better) compares how spread out each cluster is with how far apart the clusters are. They measure the same idea in different ways, so using both guards against one number being misleading. Neither number can tell whether the groups are useful, so we also check interpretability: whether clusters differ clearly in tenure, charges, and churn rate, and none is tiny. We add one practical test: the method must be able to place a new customer in a cluster, because an app will need that.

## 8. Leakage check: with and without the cluster feature

**What leakage means:** a model gets a hint of the answer it is supposed to predict, so its test score looks better than it will in real use.

**Where it can happen here:** clustering uses `tenure`, `MonthlyCharges`, and `TotalCharges`. For churn classification that is fine, because `MonthlyCharges` is an ordinary input. For regression, `MonthlyCharges` is the **target**. A cluster such as "high-bill customers" exists *because* of high monthly charges, so giving the regression model that cluster label lets it partly see the answer.

**The check (do this in the regression step):**

| | Run A | Run B |
|---|---|---|
| Target | `MonthlyCharges` | `MonthlyCharges` |
| Model | Multiple linear regression | Multiple linear regression |
| Split and CV folds | Same | Same |
| Features | Prepared features | Same features **plus the cluster label** |

Only the cluster feature differs, so any score change comes from it. Compare CV RMSE and R2 on the training set, and report both runs on the test set in the final step.

**How to read the result** (illustrative numbers):

| Result | Meaning |
|---|---|
| Run A R2 0.89, Run B R2 0.90 | The cluster adds almost nothing. No meaningful leakage. |
| Run A R2 0.89, Run B R2 0.97 | A large jump is suspicious: the cluster probably carries part of the answer. |

In this dataset the bill is mostly determined by which services a customer has, so Run A should already score very high and leave little room for the cluster to help. A large jump is a red flag. The size of the jump that counts as "large" is a judgement call, so state the numbers and the reasoning in the log.

**Rule for the packaged model:** the saved regression model **does not use the cluster feature**, whatever the result. A new customer's `MonthlyCharges` is not known before pricing, so the app could not compute their cluster in advance. The comparison is a diagnostic to report, not a design the app can use.

**Never use `Churn` as an input** to clustering or to the regression, since it is the classification answer.

## 9. Evaluation

| Task | Metrics |
|---|---|
| Clustering | Silhouette score, Davies-Bouldin index, cluster sizes, cluster profiles (mean tenure, charges, churn rate per cluster) |
| Classification | F1 (Churn class) as the main metric, plus accuracy, precision, recall, confusion matrix, classification report, ROC-AUC |
| Regression | RMSE as the main metric, plus MAE, R2, predicted vs actual plot, residual plot, largest positive and negative residuals, and whether large residuals relate to churn |

## 10. Final model and app-ready packaging

- **Saved models use scikit-learn** (fast, standard, works with any app later). The lab-style from-scratch versions are built to explain how each algorithm works and to cross-check that they match scikit-learn results. The chosen clustering method (cluster-seeking or maximum distance) is simple, so its saved form is just the scaler plus the cluster centres.
- **One function, independent of the interface:** `predict_customer(customer_dict)` in `src/predict.py`. It takes the raw customer fields (everything except `customerID` and `Churn`; `TotalCharges` is optional and defaults to tenure x monthly charge if missing), validates them with clear error messages, applies the saved pre-processing, and returns:
  - segment (cluster number and plain-language name)
  - churn probability and the churn / no-churn decision
  - expected monthly charge, plus the difference from the actual charge if one is given
- Streamlit, FastAPI, or any other interface can call this function later without changing the model.
- **Saved files** in `models/`: the fitted pre-processing pipeline, the cluster model, the churn model, the charge model (all with `joblib`), and `metadata.json` (feature list, chosen algorithms, key settings, final test metrics, library versions, training date).

## 11. Findings and decisions to explain to the supervisor

### Findings from the data (verified on the file)

- 7,043 customers, 21 columns, no duplicate IDs.
- 26.5% churn (1,869 of 7,043), so the classes are imbalanced.
- `TotalCharges` has 11 blank values, all new customers with tenure 0.
- Only three numeric columns, and the numeric data is fairly clean.

### Decisions, reasons, and how to say them

| Decision | Why | How to say it |
|---|---|---|
| Stratified 80/20 split | Keeps the churn ratio equal in both sets | "We split the data so the model is tested on customers it has never seen, and kept the churn share the same in both parts." |
| Fit all pre-processing on training data only | Using the test set would inflate the results | "Statistics like medians and encodings were learned from the training set only, so no information from the test set leaked in." |
| F1 for churn | 27% churn means accuracy rewards predicting "no churn" for everyone | "Accuracy would be about 73% for a useless model, so we used F1, which balances catching churners and avoiding false alarms." |
| RMSE for regression | It is in dollars and penalises big billing errors more | "Our typical prediction error is about $X, and large mistakes are punished more than small ones. We also report MAE and R2." |
| Silhouette + Davies-Bouldin + interpretability for clustering | There are no labels, so we measure how tight and separated the groups are and whether they make business sense | "With no right answers to check, we used two standard measures of cluster quality and also checked that the groups are meaningful and can take in a new customer." |
| Choose by cross-validation, test once | Choosing by test scores would bias the final result | "We compared models using cross-validation on the training set and used the test set once, to confirm the final numbers." |
| Exclude `TotalCharges` from regression | It is roughly tenure x monthly charge, so it leaks the answer | "Total charges is almost a multiple of the quantity we predict, so including it would be cheating." |
| With / without cluster feature check | Clustering uses `MonthlyCharges`, which is also the regression target | "We trained the regression twice, with and without the cluster label, to check whether the clusters leaked the answer." |
| No cluster feature in the packaged regression | The app would not know the monthly charge before pricing | "In real use the monthly charge is the unknown, so a feature built from it cannot be used." |
| Cluster method must assign new customers | An app needs to place a new customer in a segment | "We prefer methods that give centres, so a new customer goes to the nearest one." |
| Logistic regression wins ties | Easier to explain, similar accuracy | "When two models perform about the same, we choose the simpler, more explainable one." |
| scikit-learn for the saved model, from scratch for explanation | Reliable and fast for an app, while the lab code shows understanding | "We wrote the algorithms by hand to show how they work and checked that they match the library versions." |

### Results to fill in (the agent records these in the project log)

Cluster comparison table, classifier comparison table (F1, precision, recall, ROC-AUC), regression comparison table (RMSE, MAE, R2), the with / without cluster result, the three winners, and the final test numbers.

## 12. Tools and deliverables

Python 3.10+, pandas, numpy, scikit-learn, scipy (dendrograms), matplotlib, seaborn, joblib. No scikit-fuzzy needed while fuzzy clustering is parked. No web app: the deliverables are the notebook, the saved models, and the explanation files.

```
customerlens/
  data/WA_Fn-UseC_-Telco-Customer-Churn.csv
  notebooks/customerlens.ipynb
  src/algorithms.py        # from-scratch: cluster-seeking, maximin, DBSCAN, hierarchical, KNN
  src/predict.py           # predict_customer()
  models/                  # saved pipeline, cluster model, churn model, charge model, metadata.json
  docs/PROJECT_LOG.md      # running log: what was done, why, evidence (updated after every stage)
  docs/SUPERVISOR_EXPLANATION.md   # final plain-language explanation
  requirements.txt
  README.md
```

## 13. Rules and cautions

- Follow the lab code style: from-scratch functions first, then compare with scikit-learn where the lab did.
- Explain each step in plain language and label which syllabus topic it covers.
- Keep the code beginner-friendly with comments. The student must be able to explain every line.
- Never use `Churn` as an input to clustering or to the regression.
- Report results honestly, including weak ones.
- Treat the results as patterns in this one dataset, not as proof of cause.
- Keep `docs/PROJECT_LOG.md` and `docs/RESULTS_FOR_REVIEW.md` up to date after every stage (see Part 2).

## 14. Questions to ask the course teacher

- Whether to add K-means, fuzzy clustering, Naive Bayes, Find-S, and Candidate Elimination to the project.
- What the fuzzy clustering item that was cut off in the instructor's list says ("Fuzzy clustering using maximum ...").
- Whether one dataset is acceptable for the project.
- Whether IQR outlier detection and the encodings (label, target, K-fold) are expected, since they were not shown in lab.

---

# Part 2: Agent Instructions (your job)

You are the AI agent building this project. Read this whole file, then read the lab code file `All_Lab_Codes.txt` (the code the student was taught in lab). If you cannot find `All_Lab_Codes.txt`, ask the student for it before you start.

## Your role

You are a senior machine learning engineer and a patient tutor. The student is a university student who must build CustomerLens, then explain exactly what was done and why to a supervisor. Your job is not only to produce working code but to make sure the student understands every step. Write algorithms from scratch in the style of the lab code, then compare with scikit-learn where the lab did.

Everything in Part 1 is the project specification: the dataset, the active and parked algorithms, the build order, the selection rules, the leakage check, the packaging, and the rules. Follow it exactly. If anything in Part 1 conflicts with these instructions, stop and ask the student.

**Dataset:** `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` (Telco Customer Churn, 7,043 rows, 21 columns). Use only this one file.

## How you work

- **Work in stages.** At the end of each stage, update both log files (below), then stop, show a short summary of what you did and the key outputs, and wait for the student to reply "continue" before moving on.
- **Write beginner-friendly code** with clear comments. Put a short markdown explanation before each code section saying what it does and which syllabus topic it covers.
- **Use `random_state=42` everywhere.** Fit all pre-processing on the training set only. Never leak `Churn` or the test set.
- **Choose and tune models with cross-validation on the training set.** Touch the test set once, in Stage 6.
- When cross-validating scikit-learn models, put imputation, encoding, and scaling inside a Pipeline so they are refit on each fold. For the from-scratch KNN, pre-processing may be fitted once on the training set; state this in the log as a small, disclosed limitation.
- **Be honest about results.** If outliers are rare or a model is weak, say so. Never write results you have not actually computed. Copy numbers directly from computed outputs, never from memory or estimates.
- **Do not build a web app.** The deliverables are the notebook, the saved models, and the explanation files.
- Do not implement anything marked parked unless the student explicitly asks.

## Active and parked algorithms

- **Active, build these:**
  - Clustering: simple cluster-seeking, maximum distance (maximin), DBSCAN, hierarchical.
  - Classification: Logistic Regression, KNN.
  - Regression: simple linear regression, multiple linear regression.
- **Parked, do NOT implement unless asked:** K-means, fuzzy clustering, Naive Bayes, Find-S, Candidate Elimination.

## Two log files you must keep (mandatory)

### 1. `docs/PROJECT_LOG.md` (for understanding and explaining)

Create it in Stage 0 and update it at the end of EVERY stage, before you stop. The student will use it to understand and explain everything to the supervisor. For each stage, append an entry with these headings:

- Stage name and the syllabus topics it covers
- What we did (plain language, step by step)
- Why we did it (the reasoning, in one or two sentences per step)
- Evidence (the actual numbers, tables, and file or notebook cell names)
- Decision made (what was chosen or rejected, and the rule used)
- How to explain it to the supervisor (two or three sentences the student can say out loud)
- Likely supervisor questions, with short answers
- Problems found and how they were handled

At the top of the log, keep a running results table (cluster comparison, classifier comparison, regression comparison, leakage check, final test numbers) and a short glossary of terms used (for example stratified split, cross-validation, leakage, F1, silhouette score).

### 2. `docs/RESULTS_FOR_REVIEW.md` (for cross-checking by another reviewer)

Create it in Stage 0 and update it at the end of every stage with plain facts only (no explanations; those go in the project log). Include:

- Environment: Python and library versions, random_state, date.
- Data: shape, class counts overall and in the train and test sets, number of missing values found and how they were filled (with the actual values used).
- Pre-processing: outlier counts per column (Q1, Q3, IQR, bounds), the encodings applied, and the scaler settings.
- Clustering: every method with its parameters (T, fraction, eps, min_samples, linkage), number of clusters, silhouette, Davies-Bouldin, cluster sizes, and cluster profiles (mean tenure, MonthlyCharges, TotalCharges, churn rate). State which method won and which rule picked it.
- Classification: for every candidate, the per-fold F1 scores plus mean and standard deviation, and mean precision, recall, ROC-AUC, and accuracy. Include the baseline, the chosen K, the threshold if tuned, and which rule picked the winner.
- Regression: for every candidate, the per-fold RMSE scores plus mean and standard deviation, MAE, and R2. Include Run A and Run B of the leakage check.
- Final test (Stage 6): all metrics, the confusion matrix, and the number of test rows. State that the test set was used once.
- Deviations: anything done differently from this plan, and any problem or surprise.

At the end of the project, also export the key tables to `docs/results.json`, and make sure the notebook, `src/` files, and data file can be shared together so the results can be re-run.

## Stages

### Stage 0: Setup
Create the folder structure from Part 1, `requirements.txt`, the notebook, `docs/PROJECT_LOG.md` (with the results table and glossary skeleton), and `docs/RESULTS_FOR_REVIEW.md`. Load the CSV and confirm the shape is (7043, 21). Print dtypes, missing values, and the Churn balance. Log the stage.

### Stage 1: Load, fix types, split
- Drop `customerID`. Convert `TotalCharges` to numeric (blanks become missing).
- Stratified 80/20 train/test split on `Churn`. Save the split indices. Do not look at the test set again until Stage 6.
- Basic EDA on the training set only: distributions, churn rate by `Contract`, `InternetService`, and `tenure`.
- Log the stage.

### Stage 2: Pre-processing (fit on training data only)
- Impute the missing `TotalCharges` values with the median, as in Lab 2 (show mean vs median and justify the choice).
- Detect outliers in `tenure`, `MonthlyCharges`, and `TotalCharges` using Q1, Q3, and the IQR rule. Report the count of inliers and outliers per column with box plots. Do not remove anything automatically.
- Label-encode binary columns. Apply K-fold target encoding (5 folds, smoothing) to `PaymentMethod` and `Contract`, using out-of-fold means on the training rows. One-hot encode the remaining multi-category columns (`drop_first` where needed to avoid collinearity).
- Scale numeric features with `StandardScaler` fitted on the training set. Apply the same fitted steps to the test set, but do not evaluate anything on it.
- Log the stage.

### Stage 3: Clustering (choose one method)
Use scaled `tenure`, `MonthlyCharges`, and `TotalCharges` from the training set. Implement from scratch, following the lab code, and compare:

1. Simple cluster-seeking (`simple_cluster_seeking` in Lab 7): show the effect of different thresholds T.
2. Maximum distance (`maximin` in Lab 7): show the effect of different fractions.
3. DBSCAN (Lab 8): choose eps with a k-distance plot, use vectorised distance calculations so it runs on the full training set, and cross-check against sklearn DBSCAN.
4. Hierarchical (Lab 9): run the from-scratch version on about 30 to 50 points to show the merge steps, then run scipy `linkage` with a dendrogram and sklearn `AgglomerativeClustering` on a random sample of 300 to 500 rows. Compare linkages.

Compare all methods with silhouette score (on a sample of about 3,000 rows if needed), Davies-Bouldin index, cluster sizes, and cluster profiles (mean tenure, charges, churn rate). The chosen method must be able to assign a new customer to a cluster, so prefer cluster-seeking or maximum distance (nearest centre) unless the others are clearly better and can also assign new rows. Give each cluster a plain-language name. Record the winner and the reason in both logs.

### Stage 4: Classification (choose one model)
Target: `Churn` (Yes = 1). Features: all prepared features plus the cluster label.

- Candidates: KNN built from scratch as in Lab 3 (euclidean distance, `get_neighbors`, majority vote, `KNNClassifier` class) with K tuned by stratified 5-fold cross-validation, cross-checked against sklearn KNN; and Logistic Regression with scikit-learn as in Lab 5, both default and `class_weight='balanced'`.
- Include a "nobody churns" baseline.
- Compare with 5-fold CV on the training set using F1 for the Churn class as the main metric (report mean and standard deviation), plus precision, recall, ROC-AUC, and the confusion matrix.
- If two models are within about 0.01 F1, choose logistic regression.
- Optional: choose the probability threshold that maximises F1 on cross-validated training predictions and fix it before the final test.
- Also run the best model with and without the cluster feature and report whether clustering helped.
- Record the winner and the reason in both logs.

### Stage 5: Regression and leakage check (choose one model)
Target: `MonthlyCharges`. Exclude `TotalCharges` and `customerID`.

- Candidates: simple linear regression on `tenure` only (baseline) and multiple linear regression on all other features.
- Compare with 5-fold CV on the training set using RMSE as the main metric, plus MAE and R2.
- Run the leakage check: train the multiple linear regression twice on the same split and folds, Run A without the cluster feature and Run B with it, and compare CV RMSE and R2. Explain in plain language whether the cluster feature leaks the answer.
- The packaged regression model must NOT use the cluster feature, because a new customer's `MonthlyCharges` is unknown before pricing.
- Record the winner, the leakage result, and the reasoning in both logs.

### Stage 6: Final test (once)
Run the three winners on the held-out test set exactly once. Report:

- Clustering profile on the test rows (assignment to the chosen centres).
- Classification: F1, precision, recall, ROC-AUC, confusion matrix, classification report.
- Regression: RMSE, MAE, R2, predicted vs actual plot, residual plot, the 10 largest positive and 10 largest negative residuals, and whether large residuals relate to churn.
- The with / without cluster comparison on the test set.

Compare test numbers with the cross-validation numbers and comment on any gap. Log the stage.

### Stage 7: Save and package
- Save the fitted pre-processing pipeline, the cluster model (scaler plus centres), the churn model, and the charge model with `joblib` in `models/`, and write `models/metadata.json` (feature list, chosen algorithms, settings, final test metrics, library versions, training date).
- Write `src/predict.py` with `predict_customer(customer_dict)` that validates the input (clear error messages), applies the saved steps, and returns the segment (number and name), the churn probability and decision, and the expected monthly charge (plus the difference from the actual charge if given). `TotalCharges` is optional and defaults to tenure x `MonthlyCharges`. It must not depend on any specific interface.
- Test it on three example customers, and reload the saved files in a fresh session to prove they work.
- Log the stage.

### Stage 8: Supervisor explanation
From `docs/PROJECT_LOG.md`, write `docs/SUPERVISOR_EXPLANATION.md`: a plain-language walkthrough of the whole project in order (problem, data, split, pre-processing, the three choices and why, leakage check, final results, limitations, how an app can use the model), the final comparison tables, and a list of likely supervisor questions with short answers. Update the README with how to run everything. Make sure `docs/RESULTS_FOR_REVIEW.md` and `docs/results.json` are complete.

## Definition of done

- Every stage is logged in both files, with numbers copied from real outputs.
- The test set was used exactly once, in Stage 6.
- One algorithm is chosen for clustering, classification, and regression, each with the documented rule that picked it.
- The saved models reload and `predict_customer()` works.
- The student can explain each step using the project log.

## Start

After reading this file and `All_Lab_Codes.txt`, begin Stage 0 now, then stop for the student's approval.
