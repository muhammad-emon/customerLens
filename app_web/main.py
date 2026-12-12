"""
CustomerLens v2 — FastAPI REST Backend & Web Application Server (`app_web/main.py`).

Integrates all 3 winning from-scratch Machine Learning models:
    1. Classification : ScratchRandomForestClassifier (60 CART Trees, t* = 0.38) + Live SHAP
    2. Regression     : ScratchRidgeRegression (L2 alpha = 0.5) + Live Billing SHAP
    3. Clustering     : ScratchKMeans (K = 4, K-Means++ Personas) + Centroid Distance Map

Value-Add Endpoints:
    - GET  /api/health            : Health & loaded artifact check
    - GET  /api/metadata          : 15-model benchmarks, personas, global SHAP, figures & presets
    - GET  /api/customers/search  : Real 7,043-row Telco customer lookup by customerID
    - POST /api/predict           : Live 3-model + dual SHAP + 2D cluster map coordinates
    - POST /api/simulate          : What-If Retention Strategy & ROI Counterfactual Simulator
    - POST /api/batch             : Batch CSV upload scoring + Portfolio Revenue-at-Risk analytics
    - GET  /api/batch/sample      : 1-click 100-customer sample cohort batch demo
    - GET  /api/mobile-bundle     : Offline Android pure-JSON model bundle
"""

import io
import os
import sys
import time
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.predict import CustomerLensPredictor, DEFAULT_CUSTOMER_TEMPLATE

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DATA_CSV_PATH = os.path.join(PROJECT_ROOT, "data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")

os.makedirs(STATIC_DIR, exist_ok=True)

app = FastAPI(
    title="CustomerLens v2 — Unified Telecom ML Intelligence Platform",
    version="2.0.0",
    description="Unified Classification (Churn + SHAP), Regression (Tariff Audit + SHAP), and Clustering (K-Means Personas) REST API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if os.path.isdir(FIGURES_DIR):
    app.mount("/figures", StaticFiles(directory=FIGURES_DIR), name="figures")

predictor = CustomerLensPredictor(models_dir=MODELS_DIR)
raw_dataset_df = pd.read_csv(DATA_CSV_PATH)
raw_dataset_df["TotalCharges_num"] = pd.to_numeric(raw_dataset_df["TotalCharges"], errors="coerce")

PRESET_PROFILES = [
    {
        "id": "high_risk_fiber",
        "label": "High-Risk Fiber Newcomer",
        "tag": "Churn Triage Demo",
        "customer": {
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 2,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 94.40,
            "TotalCharges": 188.80,
        },
    },
    {
        "id": "overpaying_streamer",
        "label": "Overpaying Legacy Plan",
        "tag": "Tariff Audit Demo",
        "customer": {
            "SeniorCitizen": 1,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 14,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "DSL",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 64.50,
            "TotalCharges": 903.00,
        },
    },
    {
        "id": "loyal_vip",
        "label": "Loyal 2-Year VIP Bundle",
        "tag": "VIP Retention Demo",
        "customer": {
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "Yes",
            "tenure": 68,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Two year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Credit card (automatic)",
            "MonthlyCharges": 114.80,
            "TotalCharges": 7806.40,
        },
    },
    {
        "id": "budget_entry",
        "label": "New Budget Phone-Only",
        "tag": "Upsell Segment Demo",
        "customer": {
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 5,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "No",
            "OnlineSecurity": "No internet service",
            "OnlineBackup": "No internet service",
            "DeviceProtection": "No internet service",
            "TechSupport": "No internet service",
            "StreamingTV": "No internet service",
            "StreamingMovies": "No internet service",
            "Contract": "One year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Mailed check",
            "MonthlyCharges": 20.15,
            "TotalCharges": 100.75,
        },
    },
]


class CustomerPayload(BaseModel):
    customer: Dict[str, Any]
    include_shap: bool = True


class SimulationPayload(BaseModel):
    customer: Dict[str, Any]
    modified_customer: Optional[Dict[str, Any]] = None


def _compute_cluster_map_geometry(customer_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Compute unscaled centroid coordinates and Euclidean distances for the live 2D Cluster Map."""
    clu_scaler = predictor.preprocessors["clu_scaler"]
    clu_imputer = predictor.preprocessors["clu_imputer"]
    cent_scaled = predictor.clu_model.centroids_

    tenure = float(customer_dict.get("tenure", 0) or 0)
    monthly = float(customer_dict.get("MonthlyCharges", 0) or 0)
    raw_tc = customer_dict.get("TotalCharges", None)
    if raw_tc is None or str(raw_tc).strip() == "":
        total = tenure * monthly if tenure > 0 else float(clu_imputer.medians_["TotalCharges"])
    else:
        try:
            total = float(raw_tc)
        except ValueError:
            total = tenure * monthly if tenure > 0 else float(clu_imputer.medians_["TotalCharges"])

    z_vec = np.array([
        (tenure - clu_scaler.means_["tenure"]) / clu_scaler.stds_["tenure"],
        (monthly - clu_scaler.means_["MonthlyCharges"]) / clu_scaler.stds_["MonthlyCharges"],
        (total - clu_scaler.means_["TotalCharges"]) / clu_scaler.stds_["TotalCharges"],
    ])

    dists = np.linalg.norm(cent_scaled - z_vec[None, :], axis=1)
    # Soft inverse-distance affinity % across the 4 clusters
    inv_d = 1.0 / (dists + 0.15)
    affinities = 100.0 * inv_d / np.sum(inv_d)

    centroids_info = []
    for cid in range(cent_scaled.shape[0]):
        p_meta = predictor.personas_by_id[cid]
        c_ten = cent_scaled[cid, 0] * clu_scaler.stds_["tenure"] + clu_scaler.means_["tenure"]
        c_mc = cent_scaled[cid, 1] * clu_scaler.stds_["MonthlyCharges"] + clu_scaler.means_["MonthlyCharges"]
        c_tc = cent_scaled[cid, 2] * clu_scaler.stds_["TotalCharges"] + clu_scaler.means_["TotalCharges"]
        centroids_info.append({
            "cluster_id": cid,
            "persona_name": p_meta["persona_name"],
            "post_hoc_churn_pct": p_meta["post_hoc_churn_pct"],
            "tenure_months": round(float(c_ten), 1),
            "monthly_usd": round(float(c_mc), 2),
            "total_usd": round(float(c_tc), 2),
            "euclidean_distance_z": round(float(dists[cid]), 3),
            "affinity_pct": round(float(affinities[cid]), 1),
        })

    return {
        "customer_point": {
            "tenure_months": round(tenure, 1),
            "monthly_usd": round(monthly, 2),
            "total_usd": round(total, 2),
        },
        "centroids": centroids_info,
    }


@app.get("/")
def serve_index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.isfile(index_path):
        return JSONResponse({"message": "UI initializing..."}, status_code=200)
    return FileResponse(index_path)


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "project": predictor.metadata["project"],
        "models_loaded": {
            "classification": predictor.metadata["winners"]["classification"]["Algorithm"],
            "regression": predictor.metadata["winners"]["regression"]["Algorithm"],
            "clustering": predictor.metadata["winners"]["clustering"]["Algorithm"],
        },
        "total_reference_customers": int(len(raw_dataset_df)),
    }


@app.get("/api/metadata")
def get_metadata():
    payload = dict(predictor.metadata)
    payload["presets"] = PRESET_PROFILES
    payload["default_customer"] = DEFAULT_CUSTOMER_TEMPLATE
    return payload


@app.get("/api/customers/search")
def search_customers(q: str = Query("", max_length=40), limit: int = Query(12, ge=1, le=50)):
    q_clean = q.strip().upper()
    if q_clean:
        matches = raw_dataset_df[raw_dataset_df["customerID"].str.upper().str.contains(q_clean, regex=False)].head(limit)
    else:
        matches = raw_dataset_df.head(limit)

    records = []
    for _, row in matches.iterrows():
        tc_val = float(row["TotalCharges_num"]) if pd.notna(row["TotalCharges_num"]) else 0.0
        records.append({
            "customerID": str(row["customerID"]),
            "actual_churn": str(row["Churn"]),
            "summary": f"{row['Contract']} | {row['InternetService']} | {int(row['tenure'])} mo | ${float(row['MonthlyCharges']):.2f}/mo",
            "customer": {
                "SeniorCitizen": int(row["SeniorCitizen"]),
                "Partner": str(row["Partner"]),
                "Dependents": str(row["Dependents"]),
                "tenure": int(row["tenure"]),
                "PhoneService": str(row["PhoneService"]),
                "MultipleLines": str(row["MultipleLines"]),
                "InternetService": str(row["InternetService"]),
                "OnlineSecurity": str(row["OnlineSecurity"]),
                "OnlineBackup": str(row["OnlineBackup"]),
                "DeviceProtection": str(row["DeviceProtection"]),
                "TechSupport": str(row["TechSupport"]),
                "StreamingTV": str(row["StreamingTV"]),
                "StreamingMovies": str(row["StreamingMovies"]),
                "Contract": str(row["Contract"]),
                "PaperlessBilling": str(row["PaperlessBilling"]),
                "PaymentMethod": str(row["PaymentMethod"]),
                "MonthlyCharges": float(row["MonthlyCharges"]),
                "TotalCharges": tc_val,
            },
        })
    return {"count": len(records), "results": records}


@app.post("/api/predict")
def predict_customer(payload: CustomerPayload):
    t0 = time.perf_counter()
    merged = dict(DEFAULT_CUSTOMER_TEMPLATE)
    merged.update({k: v for k, v in payload.customer.items() if v is not None and v != ""})

    result = predictor.predict_single(merged, include_shap=payload.include_shap)
    result["segment"]["map_geometry"] = _compute_cluster_map_geometry(merged)
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return result


@app.post("/api/simulate")
def simulate_retention_strategies(payload: SimulationPayload):
    """
    Evaluate automated retention playbooks (plus an optional custom What-If scenario)
    to show exact Churn Risk drop and Net Annual Revenue Saved ($/yr).
    """
    t0 = time.perf_counter()
    base_cust = dict(DEFAULT_CUSTOMER_TEMPLATE)
    base_cust.update({k: v for k, v in payload.customer.items() if v is not None and v != ""})

    base_res = predictor.predict_single(base_cust, include_shap=False)
    base_prob = base_res["churn"]["probability"]
    base_bill = float(base_cust["MonthlyCharges"])
    has_internet = base_cust.get("InternetService") != "No"

    scenarios = [
        (
            "1-Year Contract + Auto-Pay Upgrade",
            "Migrate Month-to-month / Electronic check to 1-Year Contract + Credit Card Auto-Pay ($5/mo loyalty credit)",
            {
                "Contract": "One year" if base_cust.get("Contract") == "Month-to-month" else base_cust.get("Contract"),
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": round(max(18.25, base_bill - 5.0), 2),
            },
            60.0,  # annual promo cost $5 * 12
        ),
        (
            "2-Year VIP Contract Lock-In",
            "Upgrade to 2-Year Contract with $8/mo loyalty discount",
            {
                "Contract": "Two year",
                "MonthlyCharges": round(max(18.25, base_bill - 8.0), 2),
            },
            96.0,
        ),
    ]

    if has_internet:
        scenarios.append((
            "Free Security + TechSupport Value Bundle",
            "Add complimentary OnlineSecurity & TechSupport without raising MonthlyCharges",
            {
                "OnlineSecurity": "Yes",
                "TechSupport": "Yes",
            },
            36.0,  # internal support provisioning cost/yr
        ))
        scenarios.append((
            "Full Retention Rescue Package (1-Yr + Support + Auto-Pay)",
            "Combine 1-Year Contract, Auto-Pay, complimentary TechSupport & OnlineSecurity, and Fair-Tariff alignment",
            {
                "Contract": "One year" if base_cust.get("Contract") == "Month-to-month" else base_cust.get("Contract"),
                "PaymentMethod": "Bank transfer (automatic)",
                "OnlineSecurity": "Yes",
                "TechSupport": "Yes",
                "MonthlyCharges": round(min(base_bill, base_res["billing"]["expected_monthly_usd"]), 2),
            },
            72.0,
        ))

    if payload.modified_customer:
        custom_changes = {k: v for k, v in payload.modified_customer.items() if v is not None and v != ""}
        new_bill = float(custom_changes.get("MonthlyCharges", base_bill))
        annual_discount_cost = max(0.0, (base_bill - new_bill) * 12.0)
        scenarios.insert(
            0,
            (
                "Your Custom What-If Scenario",
                "User-configured interactive retention / plan modification",
                custom_changes,
                round(annual_discount_cost, 2),
            ),
        )

    evaluated = []
    for title, desc, patch, annual_cost in scenarios:
        cand = dict(base_cust)
        cand.update(patch)
        # Re-estimate TotalCharges consistently if MonthlyCharges changed
        cand["TotalCharges"] = round(float(cand["tenure"]) * float(cand["MonthlyCharges"]), 2)
        sim_res = predictor.predict_single(cand, include_shap=False)
        new_prob = sim_res["churn"]["probability"]
        risk_drop_pct = round((base_prob - new_prob) * 100.0, 2)
        # Expected annual revenue saved = (risk reduction) * (12 * new_monthly_bill) - promo_cost
        gross_saved = max(0.0, (base_prob - new_prob)) * 12.0 * float(cand["MonthlyCharges"])
        net_roi_usd = round(gross_saved - annual_cost, 2)

        evaluated.append({
            "strategy_name": title,
            "description": desc,
            "before_churn_pct": round(base_prob * 100.0, 2),
            "after_churn_pct": sim_res["churn"]["probability_pct"],
            "risk_change_pct": round(-risk_drop_pct, 2),
            "new_prediction": sim_res["churn"]["prediction"],
            "new_risk_tier": sim_res["churn"]["risk_tier"],
            "new_monthly_bill_usd": round(float(cand["MonthlyCharges"]), 2),
            "new_expected_tariff_usd": sim_res["billing"]["expected_monthly_usd"],
            "new_persona": sim_res["segment"]["persona_name"],
            "annual_offer_cost_usd": round(annual_cost, 2),
            "estimated_net_annual_value_usd": net_roi_usd,
        })

    # Keep custom scenario first if present, sort remaining by largest risk reduction
    if payload.modified_customer and evaluated:
        custom_first = [evaluated[0]]
        rest = sorted(evaluated[1:], key=lambda d: (d["after_churn_pct"], -d["estimated_net_annual_value_usd"]))
        evaluated = custom_first + rest
    else:
        evaluated.sort(key=lambda d: (d["after_churn_pct"], -d["estimated_net_annual_value_usd"]))

    return {
        "baseline_churn_pct": round(base_prob * 100.0, 2),
        "threshold_pct": base_res["churn"]["threshold_pct"],
        "strategies": evaluated,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _summarize_scored_batch(scored_df: pd.DataFrame, raw_subset: pd.DataFrame) -> Dict[str, Any]:
    flagged = scored_df["Churn_Prediction"] == "Yes"
    overpaying = scored_df["Billing_Delta_USD"] > 2.50
    monthly_at_risk = float(scored_df.loc[flagged, "Actual_MonthlyCharges_USD"].sum())

    persona_counts = (
        scored_df.groupby(["Cluster_ID", "Customer_Persona"], as_index=False)
        .agg(
            customers=("Churn_Prediction", "count"),
            flagged_churners=("Churn_Prediction", lambda s: int((s == "Yes").sum())),
            avg_churn_prob_pct=("Churn_Probability_Pct", "mean"),
            avg_monthly_usd=("Actual_MonthlyCharges_USD", "mean"),
        )
        .sort_values("Cluster_ID")
    )
    persona_breakdown = [
        {
            "cluster_id": int(r["Cluster_ID"]),
            "persona_name": str(r["Customer_Persona"]),
            "customers": int(r["customers"]),
            "flagged_churners": int(r["flagged_churners"]),
            "avg_churn_prob_pct": round(float(r["avg_churn_prob_pct"]), 1),
            "avg_monthly_usd": round(float(r["avg_monthly_usd"]), 2),
        }
        for _, r in persona_counts.iterrows()
    ]

    csv_buf = io.StringIO()
    scored_df.to_csv(csv_buf, index=False)

    # Attach raw dict for up to 200 preview rows so clicking a row can load it into Live Analyzer!
    preview_rows = scored_df.head(200).to_dict(orient="records")
    raw_preview = raw_subset.head(200).fillna("").to_dict(orient="records")
    for idx, p_row in enumerate(preview_rows):
        if idx < len(raw_preview):
            p_row["_raw_customer"] = raw_preview[idx]

    return {
        "summary": {
            "total_customers": int(len(scored_df)),
            "flagged_churners": int(flagged.sum()),
            "flagged_churn_rate_pct": round(100.0 * float(flagged.mean()), 2) if len(scored_df) else 0.0,
            "avg_churn_probability_pct": round(float(scored_df["Churn_Probability_Pct"].mean()), 2) if len(scored_df) else 0.0,
            "monthly_revenue_at_risk_usd": round(monthly_at_risk, 2),
            "annual_revenue_at_risk_usd": round(monthly_at_risk * 12.0, 2),
            "overpaying_customers": int(overpaying.sum()),
        },
        "persona_breakdown": persona_breakdown,
        "rows": preview_rows,
        "csv_content": csv_buf.getvalue(),
    }


@app.post("/api/batch")
async def score_batch_csv(file: UploadFile = File(...)):
    t0 = time.perf_counter()
    try:
        raw_bytes = await file.read()
        df_uploaded = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV file: {exc}") from exc

    if df_uploaded.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains 0 rows.")

    required_min = {"tenure", "MonthlyCharges", "Contract", "InternetService"}
    missing = sorted(list(required_min - set(df_uploaded.columns)))
    if missing:
        raise HTTPException(status_code=400, detail=f"CSV missing required Telco columns: {missing}")

    scored_df = predictor.predict_batch(df_uploaded)
    resp = _summarize_scored_batch(scored_df, df_uploaded)
    resp["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return resp


@app.get("/api/batch/sample")
def score_sample_cohort(size: int = Query(100, ge=10, le=500)):
    t0 = time.perf_counter()
    sample_df = raw_dataset_df.drop(columns=["TotalCharges_num"]).sample(n=size, random_state=42).reset_index(drop=True)
    scored_df = predictor.predict_batch(sample_df)
    resp = _summarize_scored_batch(scored_df, sample_df)
    resp["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return resp


@app.get("/api/mobile-bundle")
def download_mobile_bundle():
    bundle_path = os.path.join(MODELS_DIR, "mobile_model_bundle.json")
    if not os.path.isfile(bundle_path):
        raise HTTPException(status_code=404, detail="mobile_model_bundle.json not found.")
    return FileResponse(bundle_path, media_type="application/json", filename="mobile_model_bundle.json")
