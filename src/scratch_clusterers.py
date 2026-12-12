"""
Full From-Scratch Clustering Algorithms & Evaluation Metrics (`src/scratch_clusterers.py`).

Feature Space: Scaled `tenure`, `MonthlyCharges`, `TotalCharges` (`Churn` strictly excluded).

Implements all 5 required clustering algorithms and unsupervised evaluation indices from scratch in NumPy:
    1. ScratchSimpleClusterSeeking     — Sequential distance-threshold T cluster discovery (Lab 7)
    2. ScratchMaximinClustering        — Farthest-first Maximum-Distance / Maximin centre discovery (Lab 7)
    3. ScratchKMeans                   — K-Means++ seeding + iterative Lloyd centroid updates (Lab 8)
    4. ScratchDBSCAN                   — Vectorised eps-neighbourhood core/border/noise BFS flood-fill (Lab 8)
    5. ScratchAgglomerativeClustering  — Bottom-up Lance-Williams Ward Hierarchical Clustering + Linkage Tree (Lab 9)

Plus from-scratch unsupervised clustering metrics:
    - silhouette_score_scratch(X, labels)
    - davies_bouldin_index_scratch(X, labels)
    - calinski_harabasz_index_scratch(X, labels)
    - evaluate_clusterer_scratch(X, labels, model_name="", supports_new=True)
"""

from collections import deque
import numpy as np


# ==============================================================================
# 1. FROM-SCRATCH UNSUPERVISED CLUSTERING METRICS
# ==============================================================================

def _pairwise_euclidean(A, B=None):
    A_np = np.asarray(A, dtype=float)
    B_np = A_np if B is None else np.asarray(B, dtype=float)
    a_sq = np.sum(A_np ** 2, axis=1, keepdims=True)
    b_sq = np.sum(B_np ** 2, axis=1, keepdims=True).T
    d_sq = np.maximum(a_sq + b_sq - 2.0 * (A_np @ B_np.T), 0.0)
    if B is None:
        np.fill_diagonal(d_sq, 0.0)
    return np.sqrt(d_sq)


def silhouette_score_scratch(X, labels):
    """
    Compute exact mean Silhouette Coefficient in [-1, 1] from scratch.
    Points labeled -1 (DBSCAN noise) are excluded from cluster cohesion/separation.
    """
    X_np = np.asarray(X, dtype=float)
    lbl = np.asarray(labels, dtype=int)
    valid_mask = lbl >= 0
    X_v = X_np[valid_mask]
    lbl_v = lbl[valid_mask]

    uniq = np.unique(lbl_v)
    if len(uniq) < 2 or len(X_v) <= len(uniq):
        return 0.0

    D = _pairwise_euclidean(X_v)
    n = len(X_v)
    a = np.zeros(n, dtype=float)
    b = np.full(n, np.inf, dtype=float)

    cluster_masks = {c: (lbl_v == c) for c in uniq}
    cluster_sizes = {c: int(np.sum(m)) for c, m in cluster_masks.items()}

    for c in uniq:
        m_c = cluster_masks[c]
        size_c = cluster_sizes[c]
        if size_c > 1:
            a[m_c] = np.sum(D[np.ix_(m_c, m_c)], axis=1) / (size_c - 1)
        else:
            a[m_c] = 0.0

        for c_other in uniq:
            if c_other == c:
                continue
            m_o = cluster_masks[c_other]
            mean_dist_other = np.mean(D[np.ix_(m_c, m_o)], axis=1)
            b[m_c] = np.minimum(b[m_c], mean_dist_other)

    denom = np.maximum(a, b)
    s = np.where(denom > 0.0, (b - a) / denom, 0.0)
    # Singleton clusters get silhouette 0 by convention
    for c in uniq:
        if cluster_sizes[c] == 1:
            s[cluster_masks[c]] = 0.0
    return float(np.mean(s))


def davies_bouldin_index_scratch(X, labels):
    """Compute exact Davies-Bouldin Index (lower is better) from scratch."""
    X_np = np.asarray(X, dtype=float)
    lbl = np.asarray(labels, dtype=int)
    valid_mask = lbl >= 0
    X_v = X_np[valid_mask]
    lbl_v = lbl[valid_mask]

    uniq = np.unique(lbl_v)
    k = len(uniq)
    if k < 2:
        return np.inf

    centroids = np.zeros((k, X_v.shape[1]), dtype=float)
    scatters = np.zeros(k, dtype=float)
    for idx, c in enumerate(uniq):
        pts = X_v[lbl_v == c]
        mu = np.mean(pts, axis=0)
        centroids[idx] = mu
        scatters[idx] = float(np.mean(np.linalg.norm(pts - mu, axis=1)))

    M = _pairwise_euclidean(centroids)
    np.fill_diagonal(M, np.inf)
    R = (scatters[:, None] + scatters[None, :]) / M
    return float(np.mean(np.max(R, axis=1)))


def calinski_harabasz_index_scratch(X, labels):
    """Compute exact Calinski-Harabasz Variance Ratio Criterion (higher is better) from scratch."""
    X_np = np.asarray(X, dtype=float)
    lbl = np.asarray(labels, dtype=int)
    valid_mask = lbl >= 0
    X_v = X_np[valid_mask]
    lbl_v = lbl[valid_mask]

    uniq = np.unique(lbl_v)
    k = len(uniq)
    n = len(X_v)
    if k < 2 or n <= k:
        return 0.0

    global_mean = np.mean(X_v, axis=0)
    between_disp = 0.0
    within_disp = 0.0

    for c in uniq:
        pts = X_v[lbl_v == c]
        mu = np.mean(pts, axis=0)
        between_disp += len(pts) * float(np.sum((mu - global_mean) ** 2))
        within_disp += float(np.sum((pts - mu) ** 2))

    if within_disp <= 1e-12:
        return 0.0
    return float((between_disp / (k - 1)) / (within_disp / (n - k)))


def evaluate_clusterer_scratch(X, labels, model_name="Model", supports_new=True):
    lbl = np.asarray(labels, dtype=int)
    noise_count = int(np.sum(lbl == -1))
    valid_lbl = lbl[lbl >= 0]
    uniq, counts = np.unique(valid_lbl, return_counts=True)
    n_clusters = int(len(uniq))

    sil = silhouette_score_scratch(X, lbl)
    dbi = davies_bouldin_index_scratch(X, lbl)
    chi = calinski_harabasz_index_scratch(X, lbl)

    min_sz = int(np.min(counts)) if len(counts) else 0
    max_sz = int(np.max(counts)) if len(counts) else 0

    return {
        "Model": model_name,
        "Clusters": n_clusters,
        "Silhouette": sil,
        "Davies_Bouldin": dbi,
        "Calinski_Harabasz": chi,
        "Noise_Points": noise_count,
        "Min_Max_Size": f"{min_sz:,} – {max_sz:,}",
        "Assigns_Unseen": "Yes (Centroid)" if supports_new else "No (Transductive)",
        "labels": lbl,
    }


# ==============================================================================
# 2. MODEL 1: FROM-SCRATCH SIMPLE CLUSTER-SEEKING (THRESHOLD T)
# ==============================================================================

class ScratchSimpleClusterSeeking:
    """
    From-scratch Simple Cluster-Seeking Algorithm (Sequential Distance Threshold T):
    Scans points sequentially; whenever a point lies farther than threshold T from all
    existing cluster centres, it spawns a new centre (followed by 1 centroid refinement pass).
    """

    def __init__(self, threshold=2.2, max_clusters=12):
        self.threshold = float(threshold)
        self.max_clusters = int(max_clusters)
        self.centroids_ = None
        self.labels_ = None

    def fit(self, X):
        X_np = np.asarray(X, dtype=float)
        centres = [X_np[0].copy()]

        for i in range(1, X_np.shape[0]):
            c_arr = np.asarray(centres)
            dists = np.linalg.norm(c_arr - X_np[i], axis=1)
            if float(np.min(dists)) > self.threshold and len(centres) < self.max_clusters:
                centres.append(X_np[i].copy())

        self.centroids_ = np.asarray(centres, dtype=float)
        self.labels_ = self.predict(X_np)
        return self

    def predict(self, X):
        D = _pairwise_euclidean(X, self.centroids_)
        return np.argmin(D, axis=1).astype(int)


# ==============================================================================
# 3. MODEL 2: FROM-SCRATCH MAXIMUM-DISTANCE / MAXIMIN CLUSTERING
# ==============================================================================

class ScratchMaximinClustering:
    """
    From-scratch Maximin (Maximum-Minimum Distance) Clustering Algorithm:
    Selects c_1 (point farthest from global mean), c_2 (point farthest from c_1), and
    iteratively adds the point maximizing min_m ||x - c_m||_2 while that distance exceeds
    theta * average_inter_centre_distance.
    """

    def __init__(self, theta=0.52, max_clusters=10):
        self.theta = float(theta)
        self.max_clusters = int(max_clusters)
        self.centroids_ = None
        self.labels_ = None

    def fit(self, X):
        X_np = np.asarray(X, dtype=float)
        idx1 = int(np.argmax(np.linalg.norm(X_np - np.mean(X_np, axis=0), axis=1)))
        c1 = X_np[idx1]
        d_c1 = np.linalg.norm(X_np - c1, axis=1)
        idx2 = int(np.argmax(d_c1))
        centres = [c1.copy(), X_np[idx2].copy()]

        min_dists = np.minimum(d_c1, np.linalg.norm(X_np - centres[1], axis=1))

        while len(centres) < self.max_clusters:
            cand_idx = int(np.argmax(min_dists))
            max_min_d = float(min_dists[cand_idx])

            c_arr = np.asarray(centres)
            pair_D = _pairwise_euclidean(c_arr)
            iu = np.triu_indices(len(centres), k=1)
            avg_centre_dist = float(np.mean(pair_D[iu]))

            if max_min_d > self.theta * avg_centre_dist:
                new_c = X_np[cand_idx].copy()
                centres.append(new_c)
                min_dists = np.minimum(min_dists, np.linalg.norm(X_np - new_c, axis=1))
            else:
                break

        self.centroids_ = np.asarray(centres, dtype=float)
        self.labels_ = self.predict(X_np)
        return self

    def predict(self, X):
        D = _pairwise_euclidean(X, self.centroids_)
        return np.argmin(D, axis=1).astype(int)


# ==============================================================================
# 4. MODEL 3: FROM-SCRATCH K-MEANS (K-MEANS++ SEEDING + LLOYD UPDATES)
# ==============================================================================

class ScratchKMeans:
    """
    From-scratch K-Means Clustering using K-Means++ D^2 probabilistic seeding,
    multi-start inertia selection (`n_init`), and iterative Lloyd centroid updates.
    """

    def __init__(self, n_clusters=4, max_iter=300, tol=1e-6, n_init=10, random_state=42):
        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.n_init = int(n_init)
        self.random_state = int(random_state)
        self.centroids_ = None
        self.labels_ = None
        self.inertia_ = np.inf

    def _init_kmeans_plusplus(self, X_np, rng):
        n_samples, n_features = X_np.shape
        centres = np.zeros((self.n_clusters, n_features), dtype=float)
        first_idx = int(rng.integers(0, n_samples))
        centres[0] = X_np[first_idx]

        closest_dist_sq = np.sum((X_np - centres[0]) ** 2, axis=1)
        for c_id in range(1, self.n_clusters):
            total_d = float(np.sum(closest_dist_sq))
            if total_d <= 1e-12:
                next_idx = int(rng.integers(0, n_samples))
            else:
                probs = closest_dist_sq / total_d
                next_idx = int(rng.choice(n_samples, p=probs))
            centres[c_id] = X_np[next_idx]
            new_dist_sq = np.sum((X_np - centres[c_id]) ** 2, axis=1)
            closest_dist_sq = np.minimum(closest_dist_sq, new_dist_sq)
        return centres

    def fit(self, X):
        X_np = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)

        best_inertia = np.inf
        best_centres = None
        best_labels = None

        for _ in range(self.n_init):
            centres = self._init_kmeans_plusplus(X_np, rng)
            for _ in range(self.max_iter):
                D = _pairwise_euclidean(X_np, centres)
                labels = np.argmin(D, axis=1)
                new_centres = centres.copy()
                for k in range(self.n_clusters):
                    pts = X_np[labels == k]
                    if len(pts) > 0:
                        new_centres[k] = np.mean(pts, axis=0)
                    else:
                        new_centres[k] = X_np[int(rng.integers(0, len(X_np)))]
                shift = float(np.max(np.linalg.norm(new_centres - centres, axis=1)))
                centres = new_centres
                if shift <= self.tol:
                    break

            D_final = _pairwise_euclidean(X_np, centres)
            labels = np.argmin(D_final, axis=1)
            inertia = float(np.sum(np.min(D_final ** 2, axis=1)))
            if inertia < best_inertia:
                best_inertia = inertia
                best_centres = centres.copy()
                best_labels = labels.copy()

        # Order cluster IDs deterministically by ascending mean MonthlyCharges (col 1) then tenure (col 0)
        order = np.lexsort((best_centres[:, 0], best_centres[:, 1]))
        remap = np.zeros_like(order)
        remap[order] = np.arange(self.n_clusters)
        self.centroids_ = best_centres[order]
        self.labels_ = remap[best_labels].astype(int)
        self.inertia_ = best_inertia
        return self

    def predict(self, X):
        D = _pairwise_euclidean(X, self.centroids_)
        return np.argmin(D, axis=1).astype(int)


# ==============================================================================
# 5. MODEL 4: FROM-SCRATCH DBSCAN (DENSITY-BASED BFS FLOOD-FILL)
# ==============================================================================

class ScratchDBSCAN:
    """
    From-scratch DBSCAN using vectorised epsilon-neighbourhood search and
    breadth-first connected-component expansion (noise labeled -1).
    """

    def __init__(self, eps=0.36, min_samples=18):
        self.eps = float(eps)
        self.min_samples = int(min_samples)
        self.labels_ = None

    def fit(self, X):
        X_np = np.asarray(X, dtype=float)
        n = X_np.shape[0]
        D = _pairwise_euclidean(X_np)
        neighbors = [np.flatnonzero(D[i] <= self.eps) for i in range(n)]
        is_core = np.array([len(nb) >= self.min_samples for nb in neighbors], dtype=bool)

        labels = np.full(n, -1, dtype=int)
        visited = np.zeros(n, dtype=bool)
        cluster_id = 0

        for i in range(n):
            if visited[i] or not is_core[i]:
                continue
            visited[i] = True
            labels[i] = cluster_id
            queue = deque(neighbors[i].tolist())

            while queue:
                curr = queue.popleft()
                if not visited[curr]:
                    visited[curr] = True
                    if is_core[curr]:
                        queue.extend(neighbors[curr].tolist())
                if labels[curr] == -1:
                    labels[curr] = cluster_id

            cluster_id += 1

        self.labels_ = labels
        return self


# ==============================================================================
# 6. MODEL 5: FROM-SCRATCH HIERARCHICAL AGGLOMERATIVE CLUSTERING (WARD LINKAGE)
# ==============================================================================

class ScratchAgglomerativeClustering:
    """
    From-scratch Bottom-Up Hierarchical Agglomerative Clustering using exact
    Lance-Williams Ward Minimum-Variance linkage updates and recording a full
    SciPy-compatible (m-1, 4) linkage matrix `linkage_matrix_` for dendrogram plotting.
    """

    def __init__(self, n_clusters=4, max_hierarchy_samples=1000, random_state=42):
        self.n_clusters = int(n_clusters)
        self.max_hierarchy_samples = int(max_hierarchy_samples)
        self.random_state = int(random_state)
        self.linkage_matrix_ = None
        self.centroids_ = None
        self.labels_ = None

    def fit(self, X):
        X_np = np.asarray(X, dtype=float)
        n_total = X_np.shape[0]
        rng = np.random.default_rng(self.random_state)

        if n_total > self.max_hierarchy_samples:
            sub_idx = np.sort(rng.choice(n_total, size=self.max_hierarchy_samples, replace=False))
            X_sub = X_np[sub_idx]
        else:
            X_sub = X_np.copy()

        m = X_sub.shape[0]
        # Initial Ward squared dissimilarity between singletons i and j: ||x_i - x_j||^2
        diff = X_sub[:, None, :] - X_sub[None, :, :]
        D_sq = np.sum(diff ** 2, axis=2)
        np.fill_diagonal(D_sq, np.inf)

        sizes = np.ones(m, dtype=float)
        node_ids = np.arange(m, dtype=int)
        active = np.ones(m, dtype=bool)
        members = [[i] for i in range(m)]
        linkage_rows = np.zeros((m - 1, 4), dtype=float)
        saved_clusters = None

        for step in range(m - 1):
            flat_min = int(np.argmin(D_sq))
            i, j = divmod(flat_min, m)
            if i > j:
                i, j = j, i

            ward_dist = float(np.sqrt(max(D_sq[i, j], 0.0)))
            ni, nj = sizes[i], sizes[j]
            n_new = ni + nj

            linkage_rows[step] = [node_ids[i], node_ids[j], ward_dist, n_new]

            # Exact Lance-Williams Ward update for distances from merged cluster (i U j) to all active k
            act_k = np.flatnonzero(active)
            act_k = act_k[(act_k != i) & (act_k != j)]
            if act_k.size > 0:
                nk = sizes[act_k]
                d_ik = D_sq[i, act_k]
                d_jk = D_sq[j, act_k]
                d_ij = D_sq[i, j]
                d_new = ((ni + nk) * d_ik + (nj + nk) * d_jk - nk * d_ij) / (n_new + nk)
                D_sq[i, act_k] = d_new
                D_sq[act_k, i] = d_new

            # Deactivate j into i
            active[j] = False
            D_sq[j, :] = np.inf
            D_sq[:, j] = np.inf
            sizes[i] = n_new
            node_ids[i] = m + step
            members[i].extend(members[j])
            members[j] = []

            if (m - 1 - step) == self.n_clusters:
                saved_clusters = [members[idx] for idx in np.flatnonzero(active)]

        self.linkage_matrix_ = linkage_rows
        if saved_clusters is None:
            saved_clusters = [list(range(m))]

        centres = np.array([np.mean(X_sub[idxs], axis=0) for idxs in saved_clusters], dtype=float)
        order = np.lexsort((centres[:, 0], centres[:, 1]))
        self.centroids_ = centres[order]
        self.labels_ = self.predict(X_np)
        return self

    def predict(self, X):
        D = _pairwise_euclidean(X, self.centroids_)
        return np.argmin(D, axis=1).astype(int)
