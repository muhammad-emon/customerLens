"""
Full From-Scratch Preprocessing Module for CustomerLens v2 (`src/preprocess.py`).

Implements every preprocessing step from scratch using NumPy / Pandas:
    1. Chi-square independence test for categorical feature relevance
    2. Global dropping of non-predictive columns (`customerID`, `gender`)
    3. `TotalCharges` text-to-numeric conversion
    4. Quartile & 1.5 x IQR outlier detection from scratch
    5. Binary label encoding (0 / 1)
    6. Collinearity-free One-Hot Encoding from scratch (removing the 7 exact
       duplicate 'No phone/internet service' indicators for full matrix rank)
    7. ScratchMedianImputer & ScratchStandardScaler (fitted strictly on 80%
       train splits so zero test statistics ever leak)
    8. Stratified 80/20 train-test split from scratch (`stratified_split_scratch`)
"""

import numpy as np
import pandas as pd
from scipy.special import gammaincc


GLOBAL_DROP_COLS = ["customerID", "gender"]
CONTINUOUS_NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

BINARY_MAPS = {
    "SeniorCitizen": {0: 0, 1: 1, "0": 0, "1": 1},
    "Partner": {"No": 0, "Yes": 1},
    "Dependents": {"No": 0, "Yes": 1},
    "PhoneService": {"No": 0, "Yes": 1},
    "PaperlessBilling": {"No": 0, "Yes": 1},
}

# Fixed domain category ordering (first category in each list is dropped as reference)
MULTI_CATEGORY_SPECS = {
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}

# Exact cross-column duplicate dummies:
# - MultipleLines_No phone service == (1 - PhoneService) for 100% of rows
# - Each *_No internet service == InternetService_No for 100% of rows
REDUNDANT_OHE_COLS = [
    "MultipleLines_No phone service",
    "OnlineSecurity_No internet service",
    "OnlineBackup_No internet service",
    "DeviceProtection_No internet service",
    "TechSupport_No internet service",
    "StreamingTV_No internet service",
    "StreamingMovies_No internet service",
]


def chi_square_independence_scratch(feature_series, target_series):
    """
    Compute Pearson's Chi-square statistic, degrees of freedom, and p-value
    from scratch using observed vs. expected contingency counts.
    """
    cats = sorted(feature_series.dropna().unique().tolist(), key=str)
    targets = sorted(target_series.dropna().unique().tolist(), key=str)

    observed = np.zeros((len(cats), len(targets)), dtype=float)
    for i, c_val in enumerate(cats):
        for j, t_val in enumerate(targets):
            observed[i, j] = float(np.sum((feature_series == c_val) & (target_series == t_val)))

    row_sums = observed.sum(axis=1, keepdims=True)
    col_sums = observed.sum(axis=0, keepdims=True)
    total = float(observed.sum())
    expected = (row_sums @ col_sums) / total

    chi2_stat = float(np.sum(((observed - expected) ** 2) / expected))
    dof = int((len(cats) - 1) * (len(targets) - 1))
    # Upper regularized incomplete gamma gives exact chi-square survival p-value
    p_val = float(gammaincc(dof / 2.0, chi2_stat / 2.0))
    return chi2_stat, dof, p_val


def percentile_linear_scratch(values, q):
    """
    Compute the q-th percentile (0 <= q <= 100) of a 1D numeric array from scratch
    using standard linear interpolation (matching numpy's default method='linear').
    """
    sorted_v = np.sort(np.asarray(values, dtype=float))
    n = len(sorted_v)
    pos = (q / 100.0) * (n - 1)
    low_i = int(np.floor(pos))
    high_i = int(np.ceil(pos))
    weight = pos - low_i
    return float(sorted_v[low_i] * (1.0 - weight) + sorted_v[high_i] * weight)


def compute_iqr_outliers_scratch(df, cols=CONTINUOUS_NUMERIC_COLS):
    """
    Compute Q1 (25%), Median (50%), Q3 (75%), IQR, 1.5xIQR fences, and
    inlier/outlier counts completely from scratch. Does not delete rows.
    """
    rows = []
    for col in cols:
        clean_vals = df[col].dropna().to_numpy(dtype=float)
        q1 = percentile_linear_scratch(clean_vals, 25.0)
        q2 = percentile_linear_scratch(clean_vals, 50.0)
        q3 = percentile_linear_scratch(clean_vals, 75.0)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers_mask = (clean_vals < lower) | (clean_vals > upper)
        n_out = int(np.sum(outliers_mask))
        n_in = int(len(clean_vals) - n_out)
        rows.append({
            "Column": col,
            "Checked_Rows": int(len(clean_vals)),
            "Q1 (25%)": round(q1, 4),
            "Median (50%)": round(q2, 4),
            "Q3 (75%)": round(q3, 4),
            "IQR": round(iqr, 4),
            "Lower_Fence": round(lower, 4),
            "Upper_Fence": round(upper, 4),
            "Min_Observed": round(float(np.min(clean_vals)), 4),
            "Max_Observed": round(float(np.max(clean_vals)), 4),
            "Inliers": n_in,
            "Outliers": n_out,
        })
    return pd.DataFrame(rows)


def encode_binary_columns_scratch(df):
    """Encode binary categorical columns (and Churn if present) into 0/1 from scratch."""
    out = df.copy()
    for col, mapping in BINARY_MAPS.items():
        if col in out.columns:
            out[col] = out[col].map(mapping).astype(int)
    if "Churn" in out.columns and out["Churn"].dtype != int and out["Churn"].dtype != np.int64:
        out["Churn"] = out["Churn"].map({"No": 0, "Yes": 1}).astype(int)
    return out


def one_hot_encode_clean_scratch(df, drop_redundant=True):
    """
    One-hot encode multi-category columns from scratch using drop-first reference
    categories, and optionally remove the 7 exact cross-column duplicate
    'No phone/internet service' dummy indicators.
    """
    out = df.copy()
    generated_cols = []
    for col, categories in MULTI_CATEGORY_SPECS.items():
        if col not in out.columns:
            continue
        # Drop categories[0] as reference level (drop_first)
        for cat in categories[1:]:
            dummy_name = f"{col}_{cat}"
            out[dummy_name] = (out[col] == cat).astype(int)
            generated_cols.append(dummy_name)
        out = out.drop(columns=[col])

    dropped_dups = []
    if drop_redundant:
        for r_col in REDUNDANT_OHE_COLS:
            if r_col in out.columns:
                out = out.drop(columns=[r_col])
                dropped_dups.append(r_col)

    kept_ohe_cols = [c for c in generated_cols if c not in dropped_dups]
    return out, generated_cols, dropped_dups, kept_ohe_cols


class ScratchMedianImputer:
    """
    From-scratch Median Imputer.
    Learns column medians strictly on the training split in `fit()`, then fills
    missing NaN entries in `transform()`.
    """

    def __init__(self, cols=None):
        self.cols = cols
        self.medians_ = {}

    def fit(self, df):
        target_cols = self.cols if self.cols is not None else list(df.columns)
        self.medians_ = {}
        for col in target_cols:
            vals = df[col].dropna().to_numpy(dtype=float)
            self.medians_[col] = percentile_linear_scratch(vals, 50.0)
        return self

    def transform(self, df):
        out = df.copy()
        for col, med_val in self.medians_.items():
            if col in out.columns:
                arr = out[col].to_numpy(dtype=float, copy=True)
                arr[np.isnan(arr)] = med_val
                out[col] = arr
        return out

    def fit_transform(self, df):
        return self.fit(df).transform(df)


class ScratchStandardScaler:
    """
    From-scratch StandardScaler: z = (x - mean) / std.
    Learns population mean and standard deviation strictly on the 80% training
    split in `fit()`, and standardises any DataFrame in `transform()`.
    """

    def __init__(self, cols=None):
        self.cols = cols
        self.means_ = {}
        self.stds_ = {}

    def fit(self, df):
        target_cols = self.cols if self.cols is not None else list(df.columns)
        self.means_ = {}
        self.stds_ = {}
        for col in target_cols:
            vals = df[col].to_numpy(dtype=float)
            mu = float(np.mean(vals))
            sigma = float(np.sqrt(np.mean((vals - mu) ** 2)))
            self.means_[col] = mu
            self.stds_[col] = sigma if sigma > 0.0 else 1.0
        return self

    def transform(self, df):
        out = df.copy()
        for col in self.means_:
            if col in out.columns:
                vals = out[col].to_numpy(dtype=float)
                out[col] = (vals - self.means_[col]) / self.stds_[col]
        return out

    def inverse_transform_array(self, arr, cols=None):
        use_cols = cols if cols is not None else list(self.means_.keys())
        arr_np = np.asarray(arr, dtype=float).copy()
        for idx, col in enumerate(use_cols):
            arr_np[:, idx] = arr_np[:, idx] * self.stds_[col] + self.means_[col]
        return arr_np

    def fit_transform(self, df):
        return self.fit(df).transform(df)


def stratified_split_scratch(df, stratify_col="Churn", test_ratio=0.20, random_state=42):
    """
    From-scratch Stratified Train/Test Split (80% train / 20% test).
    Preserves exact class proportions of `stratify_col` in both splits.
    """
    rng = np.random.default_rng(random_state)
    train_indices = []
    test_indices = []

    classes = sorted(df[stratify_col].unique().tolist())
    for cls in classes:
        cls_idx = np.where(df[stratify_col].to_numpy() == cls)[0].copy()
        rng.shuffle(cls_idx)
        n_test_cls = int(np.round(len(cls_idx) * test_ratio))
        test_indices.extend(cls_idx[:n_test_cls].tolist())
        train_indices.extend(cls_idx[n_test_cls:].tolist())

    # Shuffle combined indices deterministically so classes are interleaved
    train_indices = np.array(train_indices, dtype=int)
    test_indices = np.array(test_indices, dtype=int)
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    train_split = df.iloc[train_indices].reset_index(drop=True)
    test_split = df.iloc[test_indices].reset_index(drop=True)
    return train_split, test_split, train_indices.tolist(), test_indices.tolist()
