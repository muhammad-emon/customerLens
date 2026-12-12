"""
Step 5 — Final Winner Selection, Unified Model Training & Artifact Export (`src/train_final_models.py`).

Trains all 15 from-scratch candidate algorithms on the locked 80% training split,
verifies the 3 unanimous category winners on the 20% holdout test split:
    1. Classification Winner : ScratchRandomForestClassifier (60 CART trees, t* = 0.38)
    2. Regression Winner     : ScratchRidgeRegression (L2 alpha = 0.5)
    3. Clustering Winner     : ScratchKMeans (K = 4, K-Means++ seeding)

Exports production artifacts into `models/`:
    - models/preprocessors.joblib
    - models/churn_classifier.joblib
    - models/monthly_charge_regressor.joblib
    - models/customer_clusterer.joblib
    - models/metadata.json            (full 15-model benchmarks, SHAP summaries & personas)
    - models/mobile_model_bundle.json (100% pure JSON offline bundle for Android app)
"""

import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import shap

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocess import (
    BINARY_MAPS,
    CONTINUOUS_NUMERIC_COLS,
    GLOBAL_DROP_COLS,
    MULTI_CATEGORY_SPECS,
    REDUNDANT_OHE_COLS,
    ScratchMedianImputer,
    ScratchStandardScaler,
    encode_binary_columns_scratch,
    one_hot_encode_clean_scratch,
    stratified_split_scratch,
)
from src.scratch_classifiers import (
    ScratchDecisionTreeClassifier,
    ScratchGaussianNB,
    ScratchKNNClassifier,
    ScratchLogisticRegression,
    ScratchRandomForestClassifier,
    evaluate_classifier_scratch,
    tune_f1_threshold_scratch,
)
from src.scratch_regressors import (
    ScratchDecisionTreeRegressor,
    ScratchMultipleLinearRegression,
    ScratchPolynomialRegression,
    ScratchRidgeRegression,
    ScratchSimpleLinearRegression,
    evaluate_regressor_scratch,
)
from src.scratch_clusterers import (
    ScratchAgglomerativeClustering,
    ScratchDBSCAN,
    ScratchKMeans,
    ScratchMaximinClustering,
    ScratchSimpleClusterSeeking,
    evaluate_clusterer_scratch,
    silhouette_score_scratch,
)

RANDOM_STATE = 42


def train_and_export_all():
    data_path = os.path.join(PROJECT_ROOT, "data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    models_dir = os.path.join(PROJECT_ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)

    raw_df = pd.read_csv(data_path)
    df1 = raw_df.drop(columns=GLOBAL_DROP_COLS).copy()
    df1["TotalCharges"] = pd.to_numeric(df1["TotalCharges"], errors="coerce")
    df_bin = encode_binary_columns_scratch(df1)
    df_prep, _, _, _ = one_hot_encode_clean_scratch(df_bin, drop_redundant=True)

    train_raw, test_raw, train_idx, test_idx = stratified_split_scratch(
        df_prep, stratify_col="Churn", test_ratio=0.20, random_state=RANDOM_STATE
    )

    # ==========================================================================
    # 1. CLASSIFICATION BENCHMARK & WINNING RANDOM FOREST
    # ==========================================================================
    clf_imputer = ScratchMedianImputer(cols=["TotalCharges"]).fit(train_raw)
    tr_imp = clf_imputer.transform(train_raw)
    te_imp = clf_imputer.transform(test_raw)

    clf_scaler = ScratchStandardScaler(cols=CONTINUOUS_NUMERIC_COLS).fit(tr_imp)
    tr_clf_df = clf_scaler.transform(tr_imp)
    te_clf_df = clf_scaler.transform(te_imp)

    clf_feature_cols = [c for c in tr_clf_df.columns if c != "Churn"]
    X_tr_clf = tr_clf_df[clf_feature_cols].to_numpy(float)
    y_tr_clf = tr_clf_df["Churn"].to_numpy(int)
    X_te_clf = te_clf_df[clf_feature_cols].to_numpy(float)
    y_te_clf = te_clf_df["Churn"].to_numpy(int)

    sub_tr, sub_va, _, _ = stratified_split_scratch(tr_clf_df, stratify_col="Churn", test_ratio=0.20, random_state=RANDOM_STATE)
    X_str, y_str = sub_tr[clf_feature_cols].to_numpy(float), sub_tr["Churn"].to_numpy(int)
    X_sva, y_sva = sub_va[clf_feature_cols].to_numpy(float), sub_va["Churn"].to_numpy(int)

    # KNN odd-K + threshold tuning on internal train-val
    best_k, best_kf1, knn_t = 25, -1.0, 0.32
    for kc in [5, 9, 15, 19, 25, 31]:
        kv = ScratchKNNClassifier(k=kc).fit(X_str, y_str)
        ct, cf = tune_f1_threshold_scratch(y_sva, kv.predict_proba_pos(X_sva))
        if cf > best_kf1:
            best_kf1, best_k, knn_t = cf, kc, ct

    clf_specs = [
        ("Logistic Regression", ScratchLogisticRegression, dict(lr=0.25, n_iters=2500, l2_reg=0.1)),
        (f"KNN (K={best_k})", ScratchKNNClassifier, dict(k=best_k)),
        ("Gaussian Naive Bayes", ScratchGaussianNB, dict(var_smoothing=1e-6)),
        ("Decision Tree (CART)", ScratchDecisionTreeClassifier, dict(max_depth=6, min_samples_split=20, min_samples_leaf=10, random_state=RANDOM_STATE)),
        ("Random Forest", ScratchRandomForestClassifier, dict(n_estimators=60, max_depth=8, min_samples_split=16, min_samples_leaf=8, max_features="sqrt", random_state=RANDOM_STATE)),
    ]

    clf_bench = []
    clf_models = {}
    for name, cls, kw in clf_specs:
        if name.startswith("KNN"):
            opt_t = knn_t
        else:
            mv = cls(**kw).fit(X_str, y_str)
            opt_t, _ = tune_f1_threshold_scratch(y_sva, mv.predict_proba_pos(X_sva))
        t0 = time.perf_counter()
        mdl = cls(**kw, threshold=opt_t).fit(X_tr_clf, y_tr_clf)
        tr_s = time.perf_counter() - t0
        res = evaluate_classifier_scratch(y_te_clf, mdl.predict(X_te_clf), mdl.predict_proba_pos(X_te_clf), name)
        clf_models[name] = mdl
        clf_bench.append({
            "Algorithm": name,
            "Threshold": round(opt_t, 2),
            "Accuracy": round(res["Accuracy"], 4),
            "Precision": round(res["Precision"], 4),
            "Recall": round(res["Recall"], 4),
            "F1_Score": round(res["F1_Score"], 4),
            "ROC_AUC": round(res["ROC_AUC"], 4),
            "Train_Time_s": round(tr_s, 4),
            "TN": res["TN"], "FP": res["FP"], "FN": res["FN"], "TP": res["TP"],
        })

    clf_bench.sort(key=lambda r: (r["F1_Score"], r["ROC_AUC"]), reverse=True)
    for idx, row in enumerate(clf_bench, 1):
        row["Rank"] = idx
    best_clf_name = clf_bench[0]["Algorithm"]
    best_clf = clf_models[best_clf_name]

    # Global SHAP summary for winning classifier
    X_bg_clf = pd.DataFrame(X_tr_clf[:40], columns=clf_feature_cols)
    X_exp_clf = pd.DataFrame(X_te_clf[:200], columns=clf_feature_cols)
    clf_explainer = shap.PermutationExplainer(best_clf.predict_proba_pos, X_bg_clf, seed=RANDOM_STATE)
    clf_sv = clf_explainer(X_exp_clf, max_evals=2 * len(clf_feature_cols) + 1, silent=True)
    clf_shap_summary = sorted(
        [
            {"feature": f, "mean_abs_shap": round(float(v), 5)}
            for f, v in zip(clf_feature_cols, np.abs(clf_sv.values).mean(axis=0))
        ],
        key=lambda d: d["mean_abs_shap"],
        reverse=True,
    )

    # ==========================================================================
    # 2. REGRESSION BENCHMARK & WINNING RIDGE REGRESSION
    # ==========================================================================
    reg_excluded = ["MonthlyCharges", "TotalCharges", "Churn"]
    reg_feature_cols = ["tenure"] + [c for c in train_raw.columns if c not in reg_excluded and c != "tenure"]

    reg_scaler = ScratchStandardScaler(cols=["tenure"]).fit(train_raw)
    tr_reg_df = reg_scaler.transform(train_raw)
    te_reg_df = reg_scaler.transform(test_raw)

    X_tr_reg = tr_reg_df[reg_feature_cols].to_numpy(float)
    y_tr_reg = tr_reg_df["MonthlyCharges"].to_numpy(float)
    X_te_reg = te_reg_df[reg_feature_cols].to_numpy(float)
    y_te_reg = te_reg_df["MonthlyCharges"].to_numpy(float)

    reg_specs = [
        ("Simple Linear (tenure)", ScratchSimpleLinearRegression(feature_idx=0)),
        ("Polynomial (tenure, d=5)", ScratchPolynomialRegression(degree=5, feature_idx=0)),
        ("Multiple Linear (OLS)", ScratchMultipleLinearRegression()),
        ("Ridge Regression (α=0.5)", ScratchRidgeRegression(alpha=0.5)),
        ("Decision Tree Regressor (d=10)", ScratchDecisionTreeRegressor(max_depth=10, min_samples_split=10, min_samples_leaf=4, random_state=RANDOM_STATE)),
    ]

    reg_bench = []
    reg_models = {}
    for name, mdl in reg_specs:
        t0 = time.perf_counter()
        mdl.fit(X_tr_reg, y_tr_reg)
        tr_s = time.perf_counter() - t0
        res = evaluate_regressor_scratch(y_te_reg, mdl.predict(X_te_reg), name)
        reg_models[name] = mdl
        reg_bench.append({
            "Algorithm": name,
            "MAE": round(res["MAE"], 4),
            "MSE": round(res["MSE"], 4),
            "RMSE": round(res["RMSE"], 4),
            "R2": round(res["R2"], 6),
            "Train_Time_s": round(tr_s, 4),
        })

    reg_bench.sort(key=lambda r: (r["RMSE"], r["MAE"]))
    for idx, row in enumerate(reg_bench, 1):
        row["Rank"] = idx
    best_reg_name = reg_bench[0]["Algorithm"]
    best_reg = reg_models[best_reg_name]
    reg_train_feature_means = np.mean(X_tr_reg, axis=0)
    reg_base_value = float(best_reg.intercept_ + reg_train_feature_means @ best_reg.coef_)

    # Exact analytical linear SHAP on test set for Ridge Regression: phi_ij = w_j * (x_ij - mean_j)
    reg_shap_mat = (X_te_reg - reg_train_feature_means[None, :]) * best_reg.coef_[None, :]
    reg_shap_summary = sorted(
        [
            {
                "feature": f,
                "mean_abs_shap_usd": round(float(ms), 4),
                "ridge_weight_usd": round(float(w), 4),
            }
            for f, ms, w in zip(reg_feature_cols, np.abs(reg_shap_mat).mean(axis=0), best_reg.coef_)
        ],
        key=lambda d: d["mean_abs_shap_usd"],
        reverse=True,
    )

    # ==========================================================================
    # 3. CLUSTERING BENCHMARK & WINNING K-MEANS (K = 4)
    # ==========================================================================
    clu_feature_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    clu_imputer = ScratchMedianImputer(cols=["TotalCharges"]).fit(train_raw)
    tr_clu_imp = clu_imputer.transform(train_raw)
    te_clu_imp = clu_imputer.transform(test_raw)

    clu_scaler = ScratchStandardScaler(cols=clu_feature_cols).fit(tr_clu_imp)
    X_tr_clu = clu_scaler.transform(tr_clu_imp)[clu_feature_cols].to_numpy(float)
    X_te_clu = clu_scaler.transform(te_clu_imp)[clu_feature_cols].to_numpy(float)

    clu_specs = [
        ("Simple Cluster-Seeking (T=2.15)", ScratchSimpleClusterSeeking(threshold=2.15), True),
        ("Maximin Distance (θ=0.55)", ScratchMaximinClustering(theta=0.55), True),
        ("K-Means (K=4, K-Means++)", ScratchKMeans(n_clusters=4, n_init=10, random_state=RANDOM_STATE), True),
        ("DBSCAN (ε=0.16, min=35)", ScratchDBSCAN(eps=0.16, min_samples=35), False),
        ("Hierarchical Ward (K=4)", ScratchAgglomerativeClustering(n_clusters=4, max_hierarchy_samples=900, random_state=RANDOM_STATE), True),
    ]

    clu_bench = []
    clu_models = {}
    for name, mdl, sup_new in clu_specs:
        t0 = time.perf_counter()
        mdl.fit(X_tr_clu)
        tr_s = time.perf_counter() - t0
        res = evaluate_clusterer_scratch(X_tr_clu, mdl.labels_, name, supports_new=sup_new)
        te_sil = round(silhouette_score_scratch(X_te_clu, mdl.predict(X_te_clu)), 4) if sup_new else None
        clu_models[name] = mdl
        clu_bench.append({
            "Algorithm": name,
            "Clusters": res["Clusters"],
            "Train_Silhouette": round(res["Silhouette"], 4),
            "Test_Silhouette": te_sil,
            "Davies_Bouldin": round(res["Davies_Bouldin"], 4),
            "Calinski_Harabasz": round(res["Calinski_Harabasz"], 1),
            "Noise_Points": res["Noise_Points"],
            "Size_Range": res["Min_Max_Size"],
            "Assigns_Unseen": res["Assigns_Unseen"],
            "Train_Time_s": round(tr_s, 4),
        })

    clu_bench.sort(key=lambda r: (r["Train_Silhouette"], r["Calinski_Harabasz"]), reverse=True)
    for idx, row in enumerate(clu_bench, 1):
        row["Rank"] = idx
    best_clu_name = clu_bench[0]["Algorithm"]
    best_clu = clu_models[best_clu_name]

    # Build 4 Persona Profiles for Winning K-Means
    personas = []
    win_lbl = best_clu.labels_
    for cid in sorted(np.unique(win_lbl)):
        mc_mask = win_lbl == cid
        m_ten = float(tr_clu_imp.loc[mc_mask, "tenure"].mean())
        m_mc = float(tr_clu_imp.loc[mc_mask, "MonthlyCharges"].mean())
        m_tc = float(tr_clu_imp.loc[mc_mask, "TotalCharges"].mean())
        ch_pct = 100.0 * float(tr_clu_imp.loc[mc_mask, "Churn"].mean())

        if m_ten < 25 and m_mc < 50:
            p_name = "New Budget / Entry Users"
            action = "Smooth onboarding check-in & low-cost bundle trial"
        elif m_ten < 25 and m_mc >= 50:
            p_name = "New High-Spend Fiber (High Risk)"
            action = "Priority 1-year contract discount + complimentary TechSupport/OnlineSecurity"
        elif m_ten >= 25 and m_mc < 55:
            p_name = "Loyal Low-Spend Basic/Phone"
            action = "Maintain satisfaction; gentle streaming add-on promotion"
        else:
            p_name = "Loyal High-Value VIP Subscribers"
            action = "VIP appreciation perks & 2-year renewal loyalty reward"

        personas.append({
            "cluster_id": int(cid),
            "persona_name": p_name,
            "train_customers": int(np.sum(mc_mask)),
            "share_pct": round(100.0 * float(np.mean(mc_mask)), 1),
            "mean_tenure_months": round(m_ten, 1),
            "mean_monthly_charges_usd": round(m_mc, 2),
            "mean_total_charges_usd": round(m_tc, 2),
            "post_hoc_churn_pct": round(ch_pct, 2),
            "recommended_action": action,
        })

    # ==========================================================================
    # 4. SAVE PRODUCTION .JOBLIB ARTIFACTS
    # ==========================================================================
    preprocessors_bundle = {
        "clf_imputer": clf_imputer,
        "clf_scaler": clf_scaler,
        "clf_feature_cols": clf_feature_cols,
        "clf_shap_background": X_tr_clf[:40],
        "reg_scaler": reg_scaler,
        "reg_feature_cols": reg_feature_cols,
        "reg_train_feature_means": reg_train_feature_means,
        "reg_base_value": reg_base_value,
        "clu_imputer": clu_imputer,
        "clu_scaler": clu_scaler,
        "clu_feature_cols": clu_feature_cols,
    }

    joblib.dump(preprocessors_bundle, os.path.join(models_dir, "preprocessors.joblib"))
    joblib.dump(best_clf, os.path.join(models_dir, "churn_classifier.joblib"))
    joblib.dump(best_reg, os.path.join(models_dir, "monthly_charge_regressor.joblib"))
    joblib.dump(best_clu, os.path.join(models_dir, "customer_clusterer.joblib"))

    # ==========================================================================
    # 5. SAVE METADATA.JSON (FOR WEB APP DASHBOARD & IEEE REPORT)
    # ==========================================================================
    metadata = {
        "project": "CustomerLens v2",
        "random_state": RANDOM_STATE,
        "dataset": {
            "total_rows": int(len(raw_df)),
            "raw_columns": int(raw_df.shape[1]),
            "preprocessed_columns": int(df_prep.shape[1]),
            "train_rows": int(len(train_raw)),
            "test_rows": int(len(test_raw)),
            "churn_no_count": int((raw_df["Churn"] == "No").sum()),
            "churn_yes_count": int((raw_df["Churn"] == "Yes").sum()),
            "churn_yes_pct": round(100.0 * float((raw_df["Churn"] == "Yes").mean()), 2),
        },
        "winners": {
            "classification": clf_bench[0],
            "regression": reg_bench[0],
            "clustering": clu_bench[0],
        },
        "benchmarks": {
            "classification": clf_bench,
            "regression": reg_bench,
            "clustering": clu_bench,
        },
        "personas": personas,
        "global_shap": {
            "classification_top_drivers": clf_shap_summary[:12],
            "regression_top_drivers": reg_shap_summary[:12],
        },
        "figures": [
            {"file": "fig00_initial_churn_balance.png", "title": "Step 0: Initial Churn Target Distribution"},
            {"file": "fig01_preprocessing_iqr_boxplots.png", "title": "Step 1: Continuous Feature Distributions & 1.5xIQR Boxplots"},
            {"file": "fig01b_feature_correlation_heatmap.png", "title": "Step 1: Preprocessed Feature Correlation Heatmap"},
            {"file": "fig02_classification_confusion_matrices.png", "title": "Step 3: Seaborn Confusion Matrices Across All 5 Classifiers"},
            {"file": "fig03_classification_metrics_and_roc.png", "title": "Step 3: Classification Metrics & Overlaid ROC Curves"},
            {"file": "fig04_shap_churn_global_and_local.png", "title": "Step 3: Churn SHAP Global Beeswarm & Local Waterfall"},
            {"file": "fig05a_regression_curves_and_all5_fits.png", "title": "Step 4A: Fitted Regression Curves, Bill Tracking & All 5 Fits"},
            {"file": "fig05_regression_comparison_and_residuals.png", "title": "Step 4A: Regression Error Comparison & Residual Diagnostics"},
            {"file": "fig05b_shap_regression_global_and_local.png", "title": "Step 4A: Billing SHAP Beeswarm & Single-Customer Waterfall"},
            {"file": "fig06a_clustering_elbow_dendrogram_metrics.png", "title": "Step 4B: K-Means Elbow, Ward Dendrogram & Clustering Metrics"},
            {"file": "fig06_clustering_comparison_and_profiles.png", "title": "Step 4B: All 5 Clustering Partitions & Persona Heatmap"},
        ],
    }

    with open(os.path.join(models_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # ==========================================================================
    # 6. SAVE MOBILE_MODEL_BUNDLE.JSON (100% OFFLINE ANDROID INFERENCE BUNDLE)
    # ==========================================================================
    serialized_trees = [
        {
            "depth": int(t.depth_),
            "feat": t.feat_arr_.tolist(),
            "thresh": [round(float(x), 6) for x in t.thresh_arr_],
            "left": t.left_arr_.tolist(),
            "right": t.right_arr_.tolist(),
            "prob": [round(float(p), 6) for p in t.prob_arr_],
        }
        for t in best_clf.trees_
    ]

    mobile_bundle = {
        "bundle_version": "2.0",
        "global_drop_cols": GLOBAL_DROP_COLS,
        "binary_maps": {k: {str(mk): int(mv) for mk, mv in v.items()} for k, v in BINARY_MAPS.items()},
        "multi_category_specs": MULTI_CATEGORY_SPECS,
        "redundant_ohe_cols": REDUNDANT_OHE_COLS,
        "classification": {
            "algorithm": best_clf_name,
            "threshold": float(best_clf.threshold),
            "feature_cols": clf_feature_cols,
            "total_charges_median": float(clf_imputer.medians_["TotalCharges"]),
            "scaler_means": clf_scaler.means_,
            "scaler_stds": clf_scaler.stds_,
            "trees": serialized_trees,
        },
        "regression": {
            "algorithm": best_reg_name,
            "feature_cols": reg_feature_cols,
            "tenure_mean": float(reg_scaler.means_["tenure"]),
            "tenure_std": float(reg_scaler.stds_["tenure"]),
            "intercept": float(best_reg.intercept_),
            "coef": [round(float(w), 6) for w in best_reg.coef_],
            "train_feature_means": [round(float(m), 6) for m in reg_train_feature_means],
            "shap_base_value_usd": round(reg_base_value, 4),
        },
        "clustering": {
            "algorithm": best_clu_name,
            "feature_cols": clu_feature_cols,
            "total_charges_median": float(clu_imputer.medians_["TotalCharges"]),
            "scaler_means": clu_scaler.means_,
            "scaler_stds": clu_scaler.stds_,
            "centroids_scaled": best_clu.centroids_.tolist(),
            "personas": personas,
        },
    }

    with open(os.path.join(models_dir, "mobile_model_bundle.json"), "w", encoding="utf-8") as f:
        json.dump(mobile_bundle, f)

    print("===== STEP 5 ARTIFACT EXPORT SUMMARY =====")
    for fname in os.listdir(models_dir):
        sz_kb = os.path.getsize(os.path.join(models_dir, fname)) / 1024.0
        print(f"  {fname:32s} : {sz_kb:8.2f} KB")
    return metadata


if __name__ == "__main__":
    train_and_export_all()
