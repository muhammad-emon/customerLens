"""
Full From-Scratch Classification Algorithms & Evaluation Metrics (`src/scratch_classifiers.py`).

Implements all 5 required classification models and evaluation metrics from scratch in NumPy:
    1. ScratchLogisticRegression       — Sigmoid + L2 Binary Cross-Entropy Gradient Descent
    2. ScratchKNNClassifier            — Vectorised Euclidean Distance + K-Neighbour Voting
    3. ScratchGaussianNB               — Class Priors + Gaussian Log-Likelihoods (Log-Sum-Exp)
    4. ScratchDecisionTreeClassifier   — Exact Vectorised CART Gini-Impurity Recursive Tree
    5. ScratchRandomForestClassifier   — Bootstrap Bagging + Node-Level Random Feature Subspaces

Plus from-scratch evaluation utilities:
    - confusion_matrix_scratch(y_true, y_pred)
    - roc_curve_auc_scratch(y_true, y_prob)
    - evaluate_classifier_scratch(y_true, y_pred, y_prob, model_name="")
"""

import numpy as np


# ==============================================================================
# 1. FROM-SCRATCH CLASSIFICATION METRICS & ROC-AUC
# ==============================================================================

def confusion_matrix_scratch(y_true, y_pred):
    """Compute 2x2 binary confusion matrix [[TN, FP], [FN, TP]] from scratch."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tp = int(np.sum((yt == 1) & (yp == 1)))
    return np.array([[tn, fp], [fn, tp]], dtype=int)


def roc_curve_auc_scratch(y_true, y_prob):
    """
    Compute exact ROC curve points (FPR, TPR, thresholds) and Trapezoidal AUC
    completely from scratch, properly handling tied probability scores.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)

    desc_order = np.argsort(-yp, kind="mergesort")
    yt_sorted = yt[desc_order]
    yp_sorted = yp[desc_order]

    # Indices where distinct probability score thresholds end
    distinct_idx = np.where(np.diff(yp_sorted) != 0)[0]
    threshold_ends = np.r_[distinct_idx, yt_sorted.size - 1]

    tps = np.cumsum(yt_sorted)[threshold_ends]
    fps = (1 + threshold_ends) - tps

    tps = np.r_[0.0, tps]
    fps = np.r_[0.0, fps]
    thresholds = np.r_[yp_sorted[0] + 1.0, yp_sorted[threshold_ends]]

    total_pos = tps[-1] if tps[-1] > 0 else 1.0
    total_neg = fps[-1] if fps[-1] > 0 else 1.0
    tpr = tps / total_pos
    fpr = fps / total_neg

    # Exact trapezoidal integration for ROC-AUC
    auc_val = float(np.sum(0.5 * (tpr[1:] + tpr[:-1]) * (fpr[1:] - fpr[:-1])))
    return fpr, tpr, thresholds, auc_val


def evaluate_classifier_scratch(y_true, y_pred, y_prob, model_name="Model"):
    """Compute Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix from scratch."""
    cm = confusion_matrix_scratch(y_true, y_pred)
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    total = max(tn + fp + fn + tp, 1)

    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr, tpr, _, roc_auc = roc_curve_auc_scratch(y_true, y_prob)

    return {
        "Model": model_name,
        "Accuracy": float(accuracy),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1_Score": float(f1),
        "ROC_AUC": float(roc_auc),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "cm": cm,
        "fpr": fpr,
        "tpr": tpr,
    }


def tune_f1_threshold_scratch(y_val, y_val_prob, low=0.25, high=0.70, steps=91):
    """
    Find the probability decision threshold t* in [low, high] that maximizes F1-Score
    on an internal training-validation split (zero test leakage).
    """
    best_t = 0.50
    best_f1 = -1.0
    yv = np.asarray(y_val, dtype=int)
    yp = np.asarray(y_val_prob, dtype=float)
    for cand_t in np.linspace(low, high, steps):
        preds = (yp >= cand_t).astype(int)
        tp = int(np.sum((yv == 1) & (preds == 1)))
        fp = int(np.sum((yv == 0) & (preds == 1)))
        fn = int(np.sum((yv == 1) & (preds == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(np.round(cand_t, 2))
    return best_t, float(best_f1)


# ==============================================================================
# 2. MODEL 1: FROM-SCRATCH LOGISTIC REGRESSION
# ==============================================================================

class ScratchLogisticRegression:
    """
    From-scratch Binary Logistic Regression optimized via Batch Gradient Descent
    on L2-regularised Binary Cross-Entropy loss.
    """

    def __init__(self, lr=0.25, n_iters=2500, l2_reg=0.1, threshold=0.5):
        self.lr = float(lr)
        self.n_iters = int(n_iters)
        self.l2_reg = float(l2_reg)
        self.threshold = float(threshold)
        self.coef_ = None
        self.intercept_ = 0.0
        self.loss_history_ = []

    @staticmethod
    def _sigmoid(z):
        z_clipped = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def fit(self, X, y):
        X_np = np.asarray(X, dtype=float)
        y_np = np.asarray(y, dtype=float)
        n_samples, n_features = X_np.shape

        self.coef_ = np.zeros(n_features, dtype=float)
        self.intercept_ = 0.0
        self.loss_history_ = []

        for it in range(self.n_iters):
            logits = X_np @ self.coef_ + self.intercept_
            probs = self._sigmoid(logits)

            err = probs - y_np
            grad_w = (X_np.T @ err + self.l2_reg * self.coef_) / n_samples
            grad_b = float(np.mean(err))

            self.coef_ -= self.lr * grad_w
            self.intercept_ -= self.lr * grad_b

            if it % 250 == 0 or it == self.n_iters - 1:
                eps = 1e-12
                bce = -np.mean(y_np * np.log(probs + eps) + (1.0 - y_np) * np.log(1.0 - probs + eps))
                reg_term = 0.5 * self.l2_reg * float(np.sum(self.coef_ ** 2)) / n_samples
                self.loss_history_.append(float(bce + reg_term))
        return self

    def decision_function(self, X):
        X_np = np.asarray(X, dtype=float)
        return X_np @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        p1 = self._sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - p1, p1])

    def predict_proba_pos(self, X):
        return self.predict_proba(X)[:, 1]

    def predict(self, X):
        return (self.predict_proba_pos(X) >= self.threshold).astype(int)


# ==============================================================================
# 3. MODEL 2: FROM-SCRATCH K-NEAREST NEIGHBOURS (KNN)
# ==============================================================================

class ScratchKNNClassifier:
    """
    From-scratch K-Nearest Neighbours Classifier using vectorised pairwise
    Euclidean distance ||a - b||_2 and K-neighbour class probability voting.
    """

    def __init__(self, k=19, threshold=0.5):
        self.k = int(k)
        self.threshold = float(threshold)
        self.X_train_ = None
        self.y_train_ = None

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float).copy()
        self.y_train_ = np.asarray(y, dtype=int).copy()
        return self

    def predict_proba(self, X, batch_size=512):
        X_np = np.asarray(X, dtype=float)
        n_query = X_np.shape[0]
        p1 = np.zeros(n_query, dtype=float)
        train_sq = np.sum(self.X_train_ ** 2, axis=1)

        for start in range(0, n_query, batch_size):
            end = min(start + batch_size, n_query)
            Xb = X_np[start:end]
            xb_sq = np.sum(Xb ** 2, axis=1, keepdims=True)
            # Vectorised squared Euclidean distance: ||x||^2 + ||t||^2 - 2 x.t
            dists_sq = np.maximum(xb_sq + train_sq[None, :] - 2.0 * (Xb @ self.X_train_.T), 0.0)
            nn_idx = np.argpartition(dists_sq, kth=self.k - 1, axis=1)[:, :self.k]
            p1[start:end] = np.mean(self.y_train_[nn_idx], axis=1)

        return np.column_stack([1.0 - p1, p1])

    def predict_proba_pos(self, X):
        return self.predict_proba(X)[:, 1]

    def predict(self, X):
        return (self.predict_proba_pos(X) >= self.threshold).astype(int)


# ==============================================================================
# 4. MODEL 3: FROM-SCRATCH GAUSSIAN NAIVE BAYES
# ==============================================================================

class ScratchGaussianNB:
    """
    From-scratch Gaussian Naive Bayes Classifier using class priors, per-feature
    Gaussian log-likelihoods, and numerically stable log-sum-exp normalization.
    """

    def __init__(self, var_smoothing=1e-6, threshold=0.5):
        self.var_smoothing = float(var_smoothing)
        self.threshold = float(threshold)
        self.classes_ = None
        self.log_priors_ = None
        self.means_ = None
        self.vars_ = None

    def fit(self, X, y):
        X_np = np.asarray(X, dtype=float)
        y_np = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y_np)
        n_classes = len(self.classes_)
        n_features = X_np.shape[1]

        self.log_priors_ = np.zeros(n_classes, dtype=float)
        self.means_ = np.zeros((n_classes, n_features), dtype=float)
        self.vars_ = np.zeros((n_classes, n_features), dtype=float)
        eps = self.var_smoothing * float(np.max(np.var(X_np, axis=0)) + 1e-12)

        for idx, cls in enumerate(self.classes_):
            X_c = X_np[y_np == cls]
            self.log_priors_[idx] = np.log(X_c.shape[0] / X_np.shape[0])
            self.means_[idx] = np.mean(X_c, axis=0)
            self.vars_[idx] = np.var(X_c, axis=0) + eps
        return self

    def predict_proba(self, X):
        X_np = np.asarray(X, dtype=float)
        log_probs = np.zeros((X_np.shape[0], len(self.classes_)), dtype=float)

        for idx in range(len(self.classes_)):
            mu = self.means_[idx]
            var = self.vars_[idx]
            log_likelihood = -0.5 * np.sum(np.log(2.0 * np.pi * var) + ((X_np - mu) ** 2) / var, axis=1)
            log_probs[:, idx] = self.log_priors_[idx] + log_likelihood

        # Log-sum-exp posterior normalization
        max_lp = np.max(log_probs, axis=1, keepdims=True)
        exp_lp = np.exp(log_probs - max_lp)
        return exp_lp / np.sum(exp_lp, axis=1, keepdims=True)

    def predict_proba_pos(self, X):
        return self.predict_proba(X)[:, 1]

    def predict(self, X):
        return (self.predict_proba_pos(X) >= self.threshold).astype(int)


# ==============================================================================
# 5. MODEL 4: FROM-SCRATCH DECISION TREE CLASSIFIER (CART - GINI IMPURITY)
# ==============================================================================

class _CARTNode:
    __slots__ = ("feature", "threshold", "left", "right", "prob_pos", "n_samples")

    def __init__(self, prob_pos, n_samples, feature=None, threshold=None, left=None, right=None):
        self.prob_pos = float(prob_pos)
        self.n_samples = int(n_samples)
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right


class ScratchDecisionTreeClassifier:
    """
    From-scratch CART Decision Tree Classifier using exact vectorised Gini-impurity
    reduction across candidate feature midpoints.
    """

    def __init__(self, max_depth=6, min_samples_split=20, min_samples_leaf=10, max_features=None, threshold=0.5, random_state=42):
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.threshold = float(threshold)
        self.random_state = random_state
        self.root_ = None
        self.n_features_ = 0
        self._rng = None

    @staticmethod
    def _gini_binary(pos_count, total_count):
        if total_count <= 0:
            return 0.0
        p = pos_count / total_count
        return 1.0 - p * p - (1.0 - p) * (1.0 - p)

    def _select_feature_subset(self):
        if self.max_features is None:
            return np.arange(self.n_features_)
        if self.max_features == "sqrt":
            k = max(1, int(np.sqrt(self.n_features_)))
        elif isinstance(self.max_features, int):
            k = min(self.n_features_, max(1, self.max_features))
        else:
            k = self.n_features_
        return self._rng.choice(self.n_features_, size=k, replace=False)

    def _best_split(self, X, y):
        m = y.size
        total_pos = float(np.sum(y))
        parent_gini = self._gini_binary(total_pos, m)
        if parent_gini <= 1e-12:
            return None, None

        best_gini = parent_gini
        best_feat = None
        best_thresh = None
        min_leaf = self.min_samples_leaf

        feat_indices = self._select_feature_subset()
        left_n_all = np.arange(1, m, dtype=float)
        right_n_all = m - left_n_all
        leaf_valid = (left_n_all >= min_leaf) & (right_n_all >= min_leaf)

        for feat in feat_indices:
            x_col = X[:, feat]
            order = np.argsort(x_col, kind="mergesort")
            xs = x_col[order]
            ys = y[order]

            valid = (xs[:-1] < xs[1:]) & leaf_valid
            if not np.any(valid):
                continue

            left_pos = np.cumsum(ys, dtype=float)[:-1][valid]
            left_n = left_n_all[valid]
            right_pos = total_pos - left_pos
            right_n = right_n_all[valid]

            p_l = left_pos / left_n
            p_r = right_pos / right_n
            gini_l = 1.0 - p_l * p_l - (1.0 - p_l) ** 2
            gini_r = 1.0 - p_r * p_r - (1.0 - p_r) ** 2
            weighted_gini = (left_n * gini_l + right_n * gini_r) / m

            min_idx = int(np.argmin(weighted_gini))
            cand_gini = float(weighted_gini[min_idx])
            if cand_gini < best_gini - 1e-12:
                best_gini = cand_gini
                best_feat = int(feat)
                valid_positions = np.flatnonzero(valid)
                split_pos = valid_positions[min_idx]
                best_thresh = 0.5 * float(xs[split_pos] + xs[split_pos + 1])

        return best_feat, best_thresh

    def _build_tree(self, X, y, depth):
        m = y.size
        prob_pos = float(np.mean(y)) if m > 0 else 0.0

        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or m < self.min_samples_split
            or prob_pos <= 0.0
            or prob_pos >= 1.0
        ):
            return _CARTNode(prob_pos=prob_pos, n_samples=m)

        feat, thresh = self._best_split(X, y)
        if feat is None:
            return _CARTNode(prob_pos=prob_pos, n_samples=m)

        left_mask = X[:, feat] <= thresh
        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[~left_mask], y[~left_mask], depth + 1)
        return _CARTNode(
            prob_pos=prob_pos,
            n_samples=m,
            feature=feat,
            threshold=thresh,
            left=left_child,
            right=right_child,
        )

    def _compile_arrays(self):
        """Compile fitted tree nodes into flat NumPy arrays for fast vectorised inference."""
        feats, threshs, lefts, rights, probs = [], [], [], [], []

        def _visit(node, depth):
            idx = len(probs)
            probs.append(node.prob_pos)
            if node.feature is None:
                feats.append(-1)
                threshs.append(0.0)
                lefts.append(idx)
                rights.append(idx)
                return idx, depth
            feats.append(node.feature)
            threshs.append(node.threshold)
            lefts.append(0)
            rights.append(0)
            l_idx, l_dep = _visit(node.left, depth + 1)
            r_idx, r_dep = _visit(node.right, depth + 1)
            lefts[idx] = l_idx
            rights[idx] = r_idx
            return idx, max(l_dep, r_dep)

        _, max_d = _visit(self.root_, 0)
        self.depth_ = int(max_d)
        self.feat_arr_ = np.array(feats, dtype=int)
        self.thresh_arr_ = np.array(threshs, dtype=float)
        self.left_arr_ = np.array(lefts, dtype=int)
        self.right_arr_ = np.array(rights, dtype=int)
        self.prob_arr_ = np.array(probs, dtype=float)

    def fit(self, X, y):
        X_np = np.asarray(X, dtype=float)
        y_np = np.asarray(y, dtype=int)
        self.n_features_ = X_np.shape[1]
        self._rng = np.random.default_rng(self.random_state)
        self.root_ = self._build_tree(X_np, y_np, depth=0)
        self._compile_arrays()
        return self

    def predict_proba_pos(self, X):
        X_np = np.asarray(X, dtype=float)
        idx = np.zeros(X_np.shape[0], dtype=int)
        for _ in range(self.depth_):
            f = self.feat_arr_[idx]
            active = f >= 0
            if not np.any(active):
                break
            vals = X_np[np.arange(X_np.shape[0]), np.maximum(f, 0)]
            go_left = vals <= self.thresh_arr_[idx]
            next_idx = np.where(go_left, self.left_arr_[idx], self.right_arr_[idx])
            idx = np.where(active, next_idx, idx)
        return self.prob_arr_[idx]

    def predict_proba(self, X):
        p1 = self.predict_proba_pos(X)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba_pos(X) >= self.threshold).astype(int)

    def count_leaves(self, node=None):
        node = self.root_ if node is None else node
        if node.feature is None:
            return 1
        return self.count_leaves(node.left) + self.count_leaves(node.right)


# ==============================================================================
# 6. MODEL 5: FROM-SCRATCH RANDOM FOREST CLASSIFIER
# ==============================================================================

class ScratchRandomForestClassifier:
    """
    From-scratch Random Forest Classifier combining bootstrap aggregation (bagging)
    and node-level random feature subspaces ('sqrt') over ScratchDecisionTreeClassifier.
    """

    def __init__(
        self,
        n_estimators=60,
        max_depth=8,
        min_samples_split=16,
        min_samples_leaf=8,
        max_features="sqrt",
        threshold=0.5,
        random_state=42,
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.threshold = float(threshold)
        self.random_state = int(random_state)
        self.trees_ = []

    def fit(self, X, y):
        X_np = np.asarray(X, dtype=float)
        y_np = np.asarray(y, dtype=int)
        n_samples = X_np.shape[0]
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []

        for t_idx in range(self.n_estimators):
            boot_idx = rng.integers(0, n_samples, size=n_samples)
            tree_seed = int(rng.integers(0, 1_000_000_000))
            tree = ScratchDecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=tree_seed,
            )
            tree.fit(X_np[boot_idx], y_np[boot_idx])
            self.trees_.append(tree)
        return self

    def predict_proba(self, X):
        X_np = np.asarray(X, dtype=float)
        p1_sum = np.zeros(X_np.shape[0], dtype=float)
        for tree in self.trees_:
            p1_sum += tree.predict_proba_pos(X_np)
        p1 = p1_sum / max(len(self.trees_), 1)
        return np.column_stack([1.0 - p1, p1])

    def predict_proba_pos(self, X):
        return self.predict_proba(X)[:, 1]

    def predict(self, X):
        return (self.predict_proba_pos(X) >= self.threshold).astype(int)
