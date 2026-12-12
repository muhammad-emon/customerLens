"""
Full From-Scratch Regression Algorithms & Evaluation Metrics (`src/scratch_regressors.py`).

Target: `MonthlyCharges` ($ continuous).
Leakage Rule: `TotalCharges` (~ tenure * MonthlyCharges) and `Churn` MUST be excluded.

Implements all 5 required regression models and evaluation metrics from scratch in NumPy:
    1. ScratchSimpleLinearRegression    — Closed-form 1D OLS on `tenure`
    2. ScratchPolynomialRegression      — Degree-d polynomial basis expansion on `tenure` + OLS
    3. ScratchMultipleLinearRegression  — Matrix Normal Equation / SVD Pseudoinverse on all 20 clean features
    4. ScratchRidgeRegression           — Closed-form L2-regularised linear system (X^T X + alpha I_0)^-1 X^T y
    5. ScratchDecisionTreeRegressor     — Exact Vectorised CART MSE / Variance-Reduction Tree Regressor

Plus from-scratch evaluation metrics:
    - evaluate_regressor_scratch(y_true, y_pred, model_name="") -> MAE, MSE, RMSE, R^2
"""

import numpy as np


# ==============================================================================
# 1. FROM-SCRATCH REGRESSION METRICS (MAE, MSE, RMSE, R^2)
# ==============================================================================

def evaluate_regressor_scratch(y_true, y_pred, model_name="Model"):
    """Compute MAE ($), MSE ($^2), RMSE ($), and R^2 Score completely from scratch."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    residuals = yt - yp

    mae = float(np.mean(np.abs(residuals)))
    mse = float(np.mean(residuals ** 2))
    rmse = float(np.sqrt(mse))

    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0.0 else 0.0

    return {
        "Model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "y_pred": yp,
        "residuals": residuals,
    }


# ==============================================================================
# 2. MODEL 1: FROM-SCRATCH SIMPLE LINEAR REGRESSION (1 FEATURE: TENURE)
# ==============================================================================

class ScratchSimpleLinearRegression:
    """
    From-scratch Simple Linear Regression y = beta_0 + beta_1 * x on a single feature
    (column `feature_idx`, defaulting to 0 for `tenure`).
    """

    def __init__(self, feature_idx=0):
        self.feature_idx = int(feature_idx)
        self.slope_ = 0.0
        self.intercept_ = 0.0

    def fit(self, X, y):
        X_np = np.asarray(X, dtype=float)
        x = X_np[:, self.feature_idx] if X_np.ndim == 2 else X_np
        y_np = np.asarray(y, dtype=float)

        x_mean = float(np.mean(x))
        y_mean = float(np.mean(y_np))
        denom = float(np.sum((x - x_mean) ** 2))
        self.slope_ = float(np.sum((x - x_mean) * (y_np - y_mean)) / denom) if denom > 0.0 else 0.0
        self.intercept_ = y_mean - self.slope_ * x_mean
        return self

    def predict(self, X):
        X_np = np.asarray(X, dtype=float)
        x = X_np[:, self.feature_idx] if X_np.ndim == 2 else X_np
        return self.intercept_ + self.slope_ * x


# ==============================================================================
# 3. MODEL 2: FROM-SCRATCH POLYNOMIAL REGRESSION (DEGREE-D ON TENURE)
# ==============================================================================

class ScratchPolynomialRegression:
    """
    From-scratch Polynomial Regression y = w_0 + w_1 x + w_2 x^2 + ... + w_d x^d
    on a single feature (`tenure`) solved via SVD pseudoinverse least squares.
    """

    def __init__(self, degree=3, feature_idx=0):
        self.degree = int(degree)
        self.feature_idx = int(feature_idx)
        self.weights_ = None

    def _design_matrix(self, X):
        X_np = np.asarray(X, dtype=float)
        x = X_np[:, self.feature_idx] if X_np.ndim == 2 else X_np
        return np.column_stack([x ** p for p in range(self.degree + 1)])

    def fit(self, X, y):
        Phi = self._design_matrix(X)
        y_np = np.asarray(y, dtype=float)
        self.weights_ = np.linalg.pinv(Phi) @ y_np
        return self

    def predict(self, X):
        Phi = self._design_matrix(X)
        return Phi @ self.weights_


# ==============================================================================
# 4. MODEL 3: FROM-SCRATCH MULTIPLE LINEAR REGRESSION (OLS)
# ==============================================================================

class ScratchMultipleLinearRegression:
    """
    From-scratch Multiple Linear Regression (Ordinary Least Squares) across all clean
    features using exact Moore-Penrose pseudoinverse w_aug = X_aug^+ y.
    """

    def __init__(self):
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X, y):
        X_np = np.asarray(X, dtype=float)
        y_np = np.asarray(y, dtype=float)
        X_aug = np.column_stack([np.ones(X_np.shape[0], dtype=float), X_np])
        w_aug = np.linalg.pinv(X_aug) @ y_np
        self.intercept_ = float(w_aug[0])
        self.coef_ = w_aug[1:]
        return self

    def predict(self, X):
        X_np = np.asarray(X, dtype=float)
        return X_np @ self.coef_ + self.intercept_


# ==============================================================================
# 5. MODEL 4: FROM-SCRATCH RIDGE REGRESSION (L2 REGULARISED)
# ==============================================================================

class ScratchRidgeRegression:
    """
    From-scratch Ridge Regression minimizing ||X w + b - y||_2^2 + alpha ||w||_2^2
    via closed-form linear system (X_aug^T X_aug + alpha I_0) w_aug = X_aug^T y,
    where the intercept term (index 0) is unpenalised.
    """

    def __init__(self, alpha=1.0):
        self.alpha = float(alpha)
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X, y):
        X_np = np.asarray(X, dtype=float)
        y_np = np.asarray(y, dtype=float)
        X_aug = np.column_stack([np.ones(X_np.shape[0], dtype=float), X_np])

        reg_mat = np.eye(X_aug.shape[1], dtype=float) * self.alpha
        reg_mat[0, 0] = 0.0  # Do not penalise bias intercept

        A = X_aug.T @ X_aug + reg_mat
        b = X_aug.T @ y_np
        w_aug = np.linalg.solve(A, b)
        self.intercept_ = float(w_aug[0])
        self.coef_ = w_aug[1:]
        return self

    def predict(self, X):
        X_np = np.asarray(X, dtype=float)
        return X_np @ self.coef_ + self.intercept_


# ==============================================================================
# 6. MODEL 5: FROM-SCRATCH DECISION TREE REGRESSOR (CART - MSE REDUCTION)
# ==============================================================================

class _CARTRegNode:
    __slots__ = ("value", "n_samples", "feature", "threshold", "left", "right")

    def __init__(self, value, n_samples, feature=None, threshold=None, left=None, right=None):
        self.value = float(value)
        self.n_samples = int(n_samples)
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right


class ScratchDecisionTreeRegressor:
    """
    From-scratch CART Decision Tree Regressor using exact vectorised Sum-of-Squared-Errors
    (SSE / MSE variance) reduction, compiled to flat NumPy arrays for fast inference.
    """

    def __init__(self, max_depth=10, min_samples_split=12, min_samples_leaf=5, random_state=42):
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.random_state = int(random_state)
        self.root_ = None
        self.n_features_ = 0

    def _best_split(self, X, y):
        m = y.size
        total_sum = float(np.sum(y))
        total_sq = float(np.sum(y ** 2))
        parent_sse = total_sq - (total_sum ** 2) / m
        if parent_sse <= 1e-10:
            return None, None

        best_sse = parent_sse
        best_feat = None
        best_thresh = None

        left_n_all = np.arange(1, m, dtype=float)
        right_n_all = m - left_n_all
        leaf_ok = (left_n_all >= self.min_samples_leaf) & (right_n_all >= self.min_samples_leaf)

        for feat in range(self.n_features_):
            x_col = X[:, feat]
            order = np.argsort(x_col, kind="mergesort")
            xs = x_col[order]
            ys = y[order]

            valid = (xs[:-1] < xs[1:]) & leaf_ok
            if not np.any(valid):
                continue

            left_sum = np.cumsum(ys, dtype=float)[:-1][valid]
            left_n = left_n_all[valid]
            right_sum = total_sum - left_sum
            right_n = right_n_all[valid]

            # Child SSE = total_sq - left_sum^2 / left_n - right_sum^2 / right_n
            cand_sse = total_sq - (left_sum ** 2) / left_n - (right_sum ** 2) / right_n
            min_idx = int(np.argmin(cand_sse))
            if float(cand_sse[min_idx]) < best_sse - 1e-10:
                best_sse = float(cand_sse[min_idx])
                best_feat = int(feat)
                sp = np.flatnonzero(valid)[min_idx]
                best_thresh = 0.5 * float(xs[sp] + xs[sp + 1])

        return best_feat, best_thresh

    def _build(self, X, y, depth):
        m = y.size
        mean_val = float(np.mean(y)) if m > 0 else 0.0
        if (self.max_depth is not None and depth >= self.max_depth) or m < self.min_samples_split:
            return _CARTRegNode(mean_val, m)

        feat, thresh = self._best_split(X, y)
        if feat is None:
            return _CARTRegNode(mean_val, m)

        mask = X[:, feat] <= thresh
        return _CARTRegNode(
            mean_val,
            m,
            feat,
            thresh,
            self._build(X[mask], y[mask], depth + 1),
            self._build(X[~mask], y[~mask], depth + 1),
        )

    def _compile_arrays(self):
        feats, threshs, lefts, rights, vals = [], [], [], [], []

        def _visit(node, depth):
            idx = len(vals)
            vals.append(node.value)
            if node.feature is None:
                feats.append(-1); threshs.append(0.0); lefts.append(idx); rights.append(idx)
                return idx, depth
            feats.append(node.feature); threshs.append(node.threshold); lefts.append(0); rights.append(0)
            li, ld = _visit(node.left, depth + 1)
            ri, rd = _visit(node.right, depth + 1)
            lefts[idx], rights[idx] = li, ri
            return idx, max(ld, rd)

        _, max_d = _visit(self.root_, 0)
        self.depth_ = int(max_d)
        self.feat_arr_ = np.array(feats, dtype=int)
        self.thresh_arr_ = np.array(threshs, dtype=float)
        self.left_arr_ = np.array(lefts, dtype=int)
        self.right_arr_ = np.array(rights, dtype=int)
        self.val_arr_ = np.array(vals, dtype=float)

    def fit(self, X, y):
        X_np = np.asarray(X, dtype=float)
        y_np = np.asarray(y, dtype=float)
        self.n_features_ = X_np.shape[1]
        self.root_ = self._build(X_np, y_np, 0)
        self._compile_arrays()
        return self

    def predict(self, X):
        X_np = np.asarray(X, dtype=float)
        idx = np.zeros(X_np.shape[0], dtype=int)
        row_ids = np.arange(X_np.shape[0])
        for _ in range(self.depth_):
            f = self.feat_arr_[idx]
            active = f >= 0
            if not np.any(active):
                break
            go_left = X_np[row_ids, np.maximum(f, 0)] <= self.thresh_arr_[idx]
            idx = np.where(active, np.where(go_left, self.left_arr_[idx], self.right_arr_[idx]), idx)
        return self.val_arr_[idx]
