"""
Unified Live Single-Customer & Batch CSV Inference + SHAP Engine (`src/predict.py`).

Loads the 3 winning from-scratch CustomerLens v2 models from `models/`:
    1. Classification : ScratchRandomForestClassifier (60 CART Trees, t* = 0.38)
    2. Regression     : ScratchRidgeRegression (L2 alpha = 0.5)
    3. Clustering     : ScratchKMeans (K = 4, K-Means++ seeding)

Provides:
    - CustomerLensPredictor.predict_single(customer_dict, include_shap=True)
    - CustomerLensPredictor.predict_batch(raw_df)
"""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import shap

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocess import (
    GLOBAL_DROP_COLS,
    encode_binary_columns_scratch,
    one_hot_encode_clean_scratch,
)

FEATURE_DISPLAY_NAMES = {
    "tenure": "Tenure (Months)",
    "MonthlyCharges": "Monthly Charges ($)",
    "TotalCharges": "Total Charges ($)",
    "SeniorCitizen": "Senior Citizen",
    "Partner": "Has Partner",
    "Dependents": "Has Dependents",
    "PhoneService": "Phone Service",
    "PaperlessBilling": "Paperless Billing",
    "MultipleLines_Yes": "Multiple Lines: Yes",
    "InternetService_Fiber optic": "Internet: Fiber Optic",
    "InternetService_No": "Internet: None",
    "OnlineSecurity_Yes": "Online Security: Yes",
    "OnlineBackup_Yes": "Online Backup: Yes",
    "DeviceProtection_Yes": "Device Protection: Yes",
    "TechSupport_Yes": "Tech Support: Yes",
    "StreamingTV_Yes": "Streaming TV: Yes",
    "StreamingMovies_Yes": "Streaming Movies: Yes",
    "Contract_One year": "Contract: One Year",
    "Contract_Two year": "Contract: Two Year",
    "PaymentMethod_Credit card (automatic)": "Payment: Credit Card (Auto)",
    "PaymentMethod_Electronic check": "Payment: Electronic Check",
    "PaymentMethod_Mailed check": "Payment: Mailed Check",
}

DEFAULT_CUSTOMER_TEMPLATE = {
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 80.50,
    "TotalCharges": 241.50,
}


class CustomerLensPredictor:
    """End-to-end 3-model + live SHAP predictor for Web App, CLI, and Batch CSV scoring."""

    def __init__(self, models_dir=None):
        self.models_dir = models_dir or os.path.join(PROJECT_ROOT, "models")
        try:
            self.preprocessors = joblib.load(os.path.join(self.models_dir, "preprocessors.joblib"))
            self.clf_model = joblib.load(os.path.join(self.models_dir, "churn_classifier.joblib"))
            self.reg_model = joblib.load(os.path.join(self.models_dir, "monthly_charge_regressor.joblib"))
            self.clu_model = joblib.load(os.path.join(self.models_dir, "customer_clusterer.joblib"))
        except Exception:
            # Self-heal across different cloud Python/NumPy versions on first container boot
            from src.train_final_models import train_and_export_all
            train_and_export_all()
            self.preprocessors = joblib.load(os.path.join(self.models_dir, "preprocessors.joblib"))
            self.clf_model = joblib.load(os.path.join(self.models_dir, "churn_classifier.joblib"))
            self.reg_model = joblib.load(os.path.join(self.models_dir, "monthly_charge_regressor.joblib"))
            self.clu_model = joblib.load(os.path.join(self.models_dir, "customer_clusterer.joblib"))

        with open(os.path.join(self.models_dir, "metadata.json"), "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.personas_by_id = {int(p["cluster_id"]): p for p in self.metadata["personas"]}

        bg_df = pd.DataFrame(
            self.preprocessors["clf_shap_background"],
            columns=self.preprocessors["clf_feature_cols"],
        )
        self.clf_explainer = shap.PermutationExplainer(
            self.clf_model.predict_proba_pos, bg_df, seed=42
        )

    def _prepare_clean_df(self, df_in):
        df = df_in.copy()
        for drop_c in GLOBAL_DROP_COLS + ["Churn"]:
            if drop_c in df.columns:
                df = df.drop(columns=[drop_c])

        # Normalize SeniorCitizen flexibly ("Yes"/"No" or 0/1)
        if "SeniorCitizen" in df.columns:
            df["SeniorCitizen"] = df["SeniorCitizen"].replace({"Yes": 1, "No": 0, True: 1, False: 0})
            df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0.0)
        df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0)

        if "TotalCharges" not in df.columns:
            df["TotalCharges"] = np.where(df["tenure"] > 0, df["tenure"] * df["MonthlyCharges"], np.nan)
        else:
            tc_num = pd.to_numeric(df["TotalCharges"], errors="coerce")
            # If user left TotalCharges blank or <0 and tenure > 0, estimate tenure * MonthlyCharges
            est = np.where(df["tenure"] > 0, df["tenure"] * df["MonthlyCharges"], np.nan)
            df["TotalCharges"] = np.where(tc_num.isna(), est, tc_num)

        df_bin = encode_binary_columns_scratch(df)
        df_enc, _, _, _ = one_hot_encode_clean_scratch(df_bin, drop_redundant=True)
        return df_enc

    def predict_single(self, customer_dict, include_shap=True):
        merged = dict(DEFAULT_CUSTOMER_TEMPLATE)
        merged.update({k: v for k, v in customer_dict.items() if v is not None and v != ""})
        raw_one_df = pd.DataFrame([merged])
        enc_df = self._prepare_clean_df(raw_one_df)

        # 1. Classification (Churn Risk + Live SHAP)
        clf_imp = self.preprocessors["clf_imputer"].transform(enc_df)
        clf_sc = self.preprocessors["clf_scaler"].transform(clf_imp)
        clf_cols = self.preprocessors["clf_feature_cols"]
        X_clf = clf_sc[clf_cols].to_numpy(dtype=float)

        churn_prob = float(self.clf_model.predict_proba_pos(X_clf)[0])
        threshold = float(self.clf_model.threshold)
        churn_pred = "Yes" if churn_prob >= threshold else "No"
        if churn_prob >= max(threshold + 0.15, 0.55):
            risk_tier = "High Risk"
        elif churn_prob >= threshold:
            risk_tier = "Moderate-High Risk"
        elif churn_prob >= 0.22:
            risk_tier = "Moderate-Low Risk"
        else:
            risk_tier = "Low Risk"

        churn_shap_factors = []
        churn_base_val = 0.2654
        if include_shap:
            sv = self.clf_explainer(
                pd.DataFrame(X_clf, columns=clf_cols),
                max_evals=2 * len(clf_cols) + 1,
                silent=True,
            )
            churn_base_val = float(np.atleast_1d(sv.base_values)[0])
            unscaled_vals = clf_imp[clf_cols].iloc[0]
            for f_name, s_val in zip(clf_cols, sv.values[0]):
                churn_shap_factors.append({
                    "feature": f_name,
                    "display_name": FEATURE_DISPLAY_NAMES.get(f_name, f_name),
                    "feature_value": round(float(unscaled_vals[f_name]), 2),
                    "shap_impact": round(float(s_val), 4),
                })
            churn_shap_factors.sort(key=lambda d: abs(d["shap_impact"]), reverse=True)

        # 2. Regression (Expected Monthly Bill $ + Exact Analytical Linear SHAP)
        reg_sc = self.preprocessors["reg_scaler"].transform(enc_df)
        reg_cols = self.preprocessors["reg_feature_cols"]
        X_reg = reg_sc[reg_cols].to_numpy(dtype=float)

        expected_bill = float(self.reg_model.predict(X_reg)[0])
        actual_bill = float(enc_df["MonthlyCharges"].iloc[0])
        bill_delta = actual_bill - expected_bill
        if bill_delta > 2.50:
            pricing_status = f"Paying +${bill_delta:.2f}/mo above standard tariff"
        elif bill_delta < -2.50:
            pricing_status = f"Receiving ${abs(bill_delta):.2f}/mo discount below standard tariff"
        else:
            pricing_status = "Aligned with standard plan tariff"

        reg_means = self.preprocessors["reg_train_feature_means"]
        reg_phi = (X_reg[0] - reg_means) * self.reg_model.coef_
        unscaled_reg = enc_df[reg_cols].iloc[0]
        billing_shap_factors = sorted(
            [
                {
                    "feature": f_name,
                    "display_name": FEATURE_DISPLAY_NAMES.get(f_name, f_name),
                    "feature_value": round(float(unscaled_reg[f_name]), 2),
                    "shap_usd": round(float(p_val), 4),
                }
                for f_name, p_val in zip(reg_cols, reg_phi)
            ],
            key=lambda d: abs(d["shap_usd"]),
            reverse=True,
        )

        # 3. Clustering (K-Means K = 4 Customer Persona)
        clu_imp = self.preprocessors["clu_imputer"].transform(enc_df)
        clu_sc = self.preprocessors["clu_scaler"].transform(clu_imp)
        clu_cols = self.preprocessors["clu_feature_cols"]
        X_clu = clu_sc[clu_cols].to_numpy(dtype=float)

        cluster_id = int(self.clu_model.predict(X_clu)[0])
        persona_info = self.personas_by_id[cluster_id]

        return {
            "churn": {
                "algorithm": self.metadata["winners"]["classification"]["Algorithm"],
                "probability": round(churn_prob, 4),
                "probability_pct": round(churn_prob * 100.0, 2),
                "threshold": round(threshold, 2),
                "threshold_pct": round(threshold * 100.0, 1),
                "prediction": churn_pred,
                "risk_tier": risk_tier,
                "shap_base_value": round(churn_base_val, 4),
                "top_shap_factors": churn_shap_factors[:10],
            },
            "billing": {
                "algorithm": self.metadata["winners"]["regression"]["Algorithm"],
                "expected_monthly_usd": round(expected_bill, 2),
                "actual_monthly_usd": round(actual_bill, 2),
                "delta_usd": round(bill_delta, 2),
                "pricing_status": pricing_status,
                "shap_base_value_usd": round(float(self.preprocessors["reg_base_value"]), 2),
                "top_shap_factors_usd": billing_shap_factors[:10],
            },
            "segment": {
                "algorithm": self.metadata["winners"]["clustering"]["Algorithm"],
                "cluster_id": cluster_id,
                "persona_name": persona_info["persona_name"],
                "segment_avg_churn_pct": persona_info["post_hoc_churn_pct"],
                "recommended_action": persona_info["recommended_action"],
            },
        }

    def predict_batch(self, raw_df):
        enc_df = self._prepare_clean_df(raw_df)

        clf_imp = self.preprocessors["clf_imputer"].transform(enc_df)
        clf_sc = self.preprocessors["clf_scaler"].transform(clf_imp)
        X_clf = clf_sc[self.preprocessors["clf_feature_cols"]].to_numpy(dtype=float)
        probs = self.clf_model.predict_proba_pos(X_clf)
        thresh = float(self.clf_model.threshold)
        preds = np.where(probs >= thresh, "Yes", "No")
        tiers = np.where(
            probs >= max(thresh + 0.15, 0.55),
            "High Risk",
            np.where(probs >= thresh, "Moderate-High Risk", np.where(probs >= 0.22, "Moderate-Low Risk", "Low Risk")),
        )

        reg_sc = self.preprocessors["reg_scaler"].transform(enc_df)
        X_reg = reg_sc[self.preprocessors["reg_feature_cols"]].to_numpy(dtype=float)
        exp_bills = self.reg_model.predict(X_reg)
        act_bills = enc_df["MonthlyCharges"].to_numpy(dtype=float)

        clu_imp = self.preprocessors["clu_imputer"].transform(enc_df)
        clu_sc = self.preprocessors["clu_scaler"].transform(clu_imp)
        X_clu = clu_sc[self.preprocessors["clu_feature_cols"]].to_numpy(dtype=float)
        c_ids = self.clu_model.predict(X_clu)

        out = pd.DataFrame()
        if "customerID" in raw_df.columns:
            out["customerID"] = raw_df["customerID"].values
        out["tenure"] = enc_df["tenure"].values
        out["Actual_MonthlyCharges_USD"] = np.round(act_bills, 2)
        out["Expected_MonthlyCharges_USD"] = np.round(exp_bills, 2)
        out["Billing_Delta_USD"] = np.round(act_bills - exp_bills, 2)
        out["Churn_Probability_Pct"] = np.round(probs * 100.0, 2)
        out["Churn_Prediction"] = preds
        out["Risk_Tier"] = tiers
        out["Cluster_ID"] = c_ids
        out["Customer_Persona"] = [self.personas_by_id[int(c)]["persona_name"] for c in c_ids]
        out["Recommended_Action"] = [self.personas_by_id[int(c)]["recommended_action"] for c in c_ids]
        return out
