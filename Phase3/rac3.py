"""
rac3.py - RAC3: Reliability-Adaptive Cross-view Consensus Clustering  (Phase 3)
================================================================================
Input : V views of the SAME n patients (e.g. structural MRI + risk profile, or
        acoustic + linguistic speech embeddings).
Output: one weighted consensus similarity graph + patient clusters.

Algorithm (Tasks 12-18)
  1. One similarity graph per view: self-tuning Gaussian kernel (Zelnik-Manor & Perona 2004)
     W_ij = exp(-d_ij^2 / (sigma_i sigma_j)),  sigma_i = distance to the k-th neighbour,
     plus a sparse kNN kernel K that keeps only each patient's k nearest neighbours.
  2. Consensus graph S = sum_v w_v P_v   (equal weights at the start).
  3. Reliability of each view = chance-corrected agreement with the consensus of the OTHER views:
       F_{-v} = spectral embedding of the consensus without v (leave-one-out; all views if only 2)
       e_v    = tr(F_{-v}^T L_v F_{-v}) / c,   e_v^null = same with permuted rows of F (chance)
       a_v    = 1 - e_v / e_v^null    (~0 for a flat/noisy graph, > 0 if v supports the others)
  4. Iterative refinement: w_v ~ a_v, mixed 10% with uniform, damped 0.5; consensus re-estimated; repeat until
     ||S_t - S_{t-1}||_F/||S_{t-1}||_F < tol and max|w_t - w_{t-1}| < tol.
     (Optional, OFF: kNN-stability prior; SNF-style diffusion. Both are ablations.)
  5. Spectral clustering of the final consensus graph (number of clusters: fixed or eigengap).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.cluster import KMeans, SpectralClustering, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score, silhouette_score,
                             davies_bouldin_score, pairwise_distances)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


# =====================================================================================
# 0. View preprocessing
# =====================================================================================
def prepare_view(X, max_dim=50, var_keep=0.95, seed=0):
    """Standardise; if the view is high-dimensional (e.g. 768-d speech), reduce with PCA
    (keeps 95% variance, at most max_dim components). Unsupervised -> no label leakage."""
    Z = StandardScaler().fit_transform(np.asarray(X, dtype=np.float64))
    if Z.shape[1] > max_dim:
        p = PCA(n_components=min(max_dim, Z.shape[0] - 1), random_state=seed).fit(Z)
        n = int(np.searchsorted(np.cumsum(p.explained_variance_ratio_), var_keep) + 1)
        Z = p.transform(Z)[:, : max(2, min(n, max_dim))]
        Z = StandardScaler().fit_transform(Z)
    return Z


def joint_space(views):
    """Common feature space used to compute Silhouette / Davies-Bouldin for EVERY method:
    concatenation of the prepared views, each scaled by 1/sqrt(dim) so every view counts equally."""
    return np.hstack([V / np.sqrt(V.shape[1]) for V in views])


# =====================================================================================
# 1. Similarity graphs  (Tasks 12-14)
# =====================================================================================
def affinity_graph(Z, k=10, metric="euclidean"):
    """Self-tuning Gaussian affinity W (dense) + sparse kNN kernel K (row-normalised)."""
    D = pairwise_distances(Z, metric=metric)
    n = len(D); k = min(k, n - 1)
    order = np.argsort(D, axis=1)
    sigma = D[np.arange(n), order[:, k]] + 1e-12
    W = np.exp(-(D ** 2) / (sigma[:, None] * sigma[None, :]))
    np.fill_diagonal(W, 0.0)
    mask = np.zeros_like(W, dtype=bool)
    rows = np.repeat(np.arange(n), k)
    mask[rows, order[:, 1:k + 1].ravel()] = True
    Kn = np.where(mask, W, 0.0)
    Kn = Kn / (Kn.sum(1, keepdims=True) + 1e-12)
    return W, Kn, D


def full_kernel(W):
    """SNF-style normalisation: P_ij = W_ij / (2 sum_{k!=i} W_ik), P_ii = 1/2, then symmetrised."""
    P = W / (2 * (W.sum(1, keepdims=True) + 1e-12))
    np.fill_diagonal(P, 0.5)
    return (P + P.T) / 2


def knn_graph_sym(W, k):
    """Symmetric kNN affinity (for plotting / single-view spectral)."""
    n = len(W); idx = np.argsort(-W, axis=1)[:, :k]
    M = np.zeros_like(W); M[np.repeat(np.arange(n), k), idx.ravel()] = W[np.repeat(np.arange(n), k), idx.ravel()]
    return np.maximum(M, M.T)


def norm_laplacian(S):
    S = (S + S.T) / 2; np.fill_diagonal(S, 0)
    d = S.sum(1); dinv = 1 / np.sqrt(d + 1e-12)
    return np.eye(len(S)) - dinv[:, None] * S * dinv[None, :]


def spectral_embedding(S, c):
    """Top-c eigenvectors of the normalised affinity (= smallest of L_sym), row-normalised."""
    L = norm_laplacian(S)
    vals, vecs = eigh(L, subset_by_index=[0, min(c, len(S) - 1)])
    F = vecs[:, :c]
    return F, vals


def eigengap_k(S, k_min=2, k_max=8):
    """Choose number of clusters by the largest eigengap of L_sym."""
    L = norm_laplacian(S)
    vals = eigh(L, eigvals_only=True, subset_by_index=[0, min(k_max + 1, len(S) - 1)])
    gaps = np.diff(vals)
    ks = np.arange(1, len(vals))
    cand = [(gaps[i - 1], i) for i in ks if k_min <= i <= k_max]
    return max(cand)[1], vals


# =====================================================================================
# 2. Reliability  (Task 15)
# =====================================================================================
def knn_stability(Z, k=10, n_boot=10, frac=0.8, metric="euclidean", seed=0):
    """How stable is each patient's neighbourhood when 20% of the features are dropped?
    Mean Jaccard overlap of kNN sets (1 = perfectly stable, 0 = random)."""
    rng = np.random.default_rng(seed)
    def knn(M):
        return np.argsort(pairwise_distances(M, metric=metric), 1)[:, 1:k + 1]
    base = knn(Z); d = Z.shape[1]; vals = []
    if d < 3:
        return 1.0
    for _ in range(n_boot):
        cols = rng.choice(d, max(2, int(round(frac * d))), replace=False)
        nb = knn(Z[:, cols])
        inter = np.array([len(set(a) & set(b)) for a, b in zip(base, nb)])
        vals.append(np.mean(inter / (2 * k - inter)))
    return float(np.mean(vals))


def clusterability(S, c):
    """Relative eigengap at c: (lambda_{c+1} - lambda_c) / lambda_{c+1}. Higher = clearer cluster structure."""
    L = norm_laplacian(S)
    vals = eigh(L, eigvals_only=True, subset_by_index=[0, min(c + 1, len(S) - 1)])
    return float(max((vals[c] - vals[c - 1]) / (vals[c] + 1e-12), 1e-6))


# =====================================================================================
# 3. RAC3
# =====================================================================================
class RAC3:
    """Reliability-Adaptive Cross-view Consensus Clustering.

    Reliability of view v = chance-corrected agreement  a_v = 1 - e_v / e_v^null
        e_v      = tr(F^T L_v F)/c, F = spectral embedding of the consensus of the OTHER views
                   (leave-one-out, >= 3 views) or of the full consensus (2 views)
        e_v^null = same quantity with the rows of F randomly permuted (chance level)
      -> a flat / noisy graph scores ~0 however "agreeable" it looks; a view that supports the
         structure found by the others scores > 0.
    Weights: w_v ~ r0_v * a_v  (r0 = 1 unless use_prior), mixed with uniform (mix=0.1) and damped
    (0.5); iterate to convergence.

    use_prior        : multiply by kNN-stability prior (default OFF - it did not detect corrupted views)
    use_reliability  : adaptive updates (False = fixed equal weights)
    reliability_mode : "loo" (default, used when >= 3 views) | "self" (AMGL-style)
    weight_mode      : "excess" (default, w ~ a_v) | "sqrt" (AMGL: w ~ 1/sqrt(e_v), not chance-corrected)
    use_refinement   : add SNF-style kNN diffusion with restart (default OFF - washes out weak structure)
    """

    def __init__(self, n_clusters=2, k=10, n_iter=30, tol=1e-4, damping=0.5,
                 use_prior=False, use_reliability=True, use_refinement=False,
                 reliability_mode="loo", weight_mode="excess", restart=0.5, n_perm=5, mix=0.1,
                 metrics=None, random_state=0):
        self.c, self.k, self.n_iter, self.tol, self.a = n_clusters, k, n_iter, tol, damping
        self.use_prior, self.use_rel, self.use_ref = use_prior, use_reliability, use_refinement
        self.rel_mode, self.w_mode, self.beta, self.n_perm = reliability_mode, weight_mode, restart, n_perm
        self.mix = mix   # uniform mixing: w <- (1-mix) w + mix/V, stops early winner-take-all feedback
        self.metrics, self.rs = metrics, random_state

    def _scores(self, P, w):
        """Returns (e, e_null) per view."""
        V = len(P); rng = np.random.default_rng(self.rs); e = np.zeros(V); e0 = np.zeros(V)
        Ls = [norm_laplacian(p) for p in P]
        for v in range(V):
            # leave-one-out needs >= 3 views: with 2, "the others" is one single view and the
            # measure becomes a symmetric pairwise comparison that favours the simpler view.
            o = [u for u in range(V) if u != v] if (self.rel_mode == "loo" and V >= 3) else list(range(V))
            wo = w[o] / w[o].sum()
            F, _ = spectral_embedding(sum(wo[i] * P[u] for i, u in enumerate(o)), self.c)
            e[v] = np.trace(F.T @ Ls[v] @ F) / self.c
            e0[v] = np.mean([np.trace(F[p].T @ Ls[v] @ F[p]) / self.c
                             for p in (rng.permutation(len(F)) for _ in range(self.n_perm))])
        return e, e0

    def _weights(self, e, e0):
        if self.w_mode == "sqrt":
            w = self.r0 / np.sqrt(e + 1e-12)
        else:
            w = self.r0 * np.maximum(1 - e / e0, 1e-6)
        w = w / w.sum()
        return (1 - self.mix) * w + self.mix / len(w)

    def fit(self, views, names=None):
        V = len(views); self.names = list(names or [f"view{i}" for i in range(V)])
        mets = self.metrics or ["euclidean"] * V
        assert len(mets) == V and len(self.names) == V, "one name and one metric per view, please"
        self.W, self.K, self.P0 = [], [], []
        for Z, m in zip(views, mets):
            W, Kn, _ = affinity_graph(Z, self.k, m)
            self.W.append(W); self.K.append(Kn); self.P0.append(full_kernel(W))
        # ---- Task 15: intrinsic reliability (prior) + diagnostics
        self.stability = np.array([knn_stability(Z, self.k, metric=m, seed=self.rs) for Z, m in zip(views, mets)])
        self.clusterab = np.array([clusterability(P, self.c) for P in self.P0])   # reported only
        self.r0 = self.stability / self.stability.sum() if self.use_prior else np.full(V, 1 / V)
        w = self.r0.copy(); P = [p.copy() for p in self.P0]
        S = sum(wi * pi for wi, pi in zip(w, P))
        self.e_, self.e0_ = self._scores(P, w)
        self.history = [{"iter": 0, **{f"w_{n}": wi for n, wi in zip(self.names, w)}, "delta_S": np.nan,
                         "delta_w": np.nan}]
        # ---- Tasks 16-17: consensus graph + iterative refinement
        for t in range(1, self.n_iter + 1):
            if self.use_ref and V > 1:      # optional SNF-style diffusion with restart
                newP = []
                for v in range(V):
                    o = [u for u in range(V) if u != v]; wo = w[o] / w[o].sum()
                    M = sum(wo[i] * P[u] for i, u in enumerate(o))
                    Pv = self.K[v] @ M @ self.K[v].T
                    newP.append(self.beta * full_kernel(Pv + Pv.T) + (1 - self.beta) * self.P0[v])
                P = newP
            self.e_, self.e0_ = self._scores(P, w)
            if self.use_rel and V > 1:
                w_next = self.a * w + (1 - self.a) * self._weights(self.e_, self.e0_)
            else:
                w_next = w
            S_new = sum(wi * pi for wi, pi in zip(w_next, P))
            dS = np.linalg.norm(S_new - S) / (np.linalg.norm(S) + 1e-12); dw = np.abs(w_next - w).max()
            w, S = w_next, S_new
            self.history.append({"iter": t, **{f"w_{n}": wi for n, wi in zip(self.names, w)},
                                 "delta_S": dS, "delta_w": dw})
            if (dS < self.tol and dw < self.tol) or (not self.use_ref and not self.use_rel):
                break
        self.weights_, self.S_, self.P_ = w, S, P
        self.n_iter_ = len(self.history) - 1
        return self

    def cluster(self, n_clusters=None):
        return spectral_on_graph(self.S_, n_clusters or self.c, self.rs)

    def fit_predict(self, views, names=None):
        return self.fit(views, names).cluster()

    def reliability_table(self):
        return pd.DataFrame({"view": self.names, "kNN stability": self.stability,
                             "clusterability (eigengap)": self.clusterab, "prior r0": self.r0,
                             "disagreement e": self.e_, "chance level e_null": self.e0_,
                             "excess agreement a (high=good)": 1 - self.e_ / self.e0_,
                             "final weight": self.weights_}).set_index("view")


# =====================================================================================
# 4. Baselines (Task 19)
# =====================================================================================
def spectral_on_graph(S, c, seed=0):
    A = (S + S.T) / 2; np.fill_diagonal(A, 0)
    return SpectralClustering(c, affinity="precomputed", assign_labels="kmeans", n_init=20,
                              random_state=seed).fit_predict(A)


def run_baselines(views, names, c, k=10, metrics=None, seed=0):
    """Returns {method: labels}. All feature-space methods use the same joint space."""
    Z = joint_space(views); out = {}
    out["K-Means (concat)"] = KMeans(c, n_init=20, random_state=seed).fit_predict(Z)
    cov = "full" if Z.shape[1] <= 30 else "diag"
    out["GMM (concat)"] = GaussianMixture(c, covariance_type=cov, n_init=5, random_state=seed).fit(Z).predict(Z)
    out["Agglomerative-Ward (concat)"] = AgglomerativeClustering(c, linkage="ward").fit_predict(Z)
    out["Spectral (concat)"] = SpectralClustering(c, affinity="nearest_neighbors", n_neighbors=k, n_init=20,
                                                  random_state=seed).fit_predict(Z)
    mets = metrics or ["euclidean"] * len(views)
    for Zv, n, m in zip(views, names, mets):
        W, _, _ = affinity_graph(Zv, k, m)
        out[f"Spectral ({n} only)"] = spectral_on_graph(full_kernel(W), c, seed)
    if len(views) > 1:
        Ws = [full_kernel(affinity_graph(Zv, k, m)[0]) for Zv, m in zip(views, mets)]
        out["Average graph + Spectral"] = spectral_on_graph(sum(Ws) / len(Ws), c, seed)
        out["SNF (Wang 2014)"] = RAC3(c, k, n_iter=20, use_prior=False, use_reliability=False, use_refinement=True,
                                      restart=1.0, tol=0, metrics=metrics, random_state=seed).fit_predict(views, names)
        out["AMGL-style auto-weight"] = RAC3(c, k, reliability_mode="self", weight_mode="sqrt",
                                             metrics=metrics, random_state=seed).fit_predict(views, names)
    return out


# =====================================================================================
# 5. Evaluation (Task 19)
# =====================================================================================
def evaluate(labels, Z_joint, y_true=None):
    r = {"n_clusters": int(len(np.unique(labels)))}
    if r["n_clusters"] > 1:
        r["Silhouette"] = silhouette_score(Z_joint, labels)
        r["Davies-Bouldin"] = davies_bouldin_score(Z_joint, labels)
    else:
        r["Silhouette"] = r["Davies-Bouldin"] = np.nan
    if y_true is not None:
        r["ARI"] = adjusted_rand_score(y_true, labels)
        r["NMI"] = normalized_mutual_info_score(y_true, labels)
        ct = pd.crosstab(labels, y_true); r["Purity"] = ct.max(1).sum() / len(labels)
    sizes = np.bincount(labels); r["smallest_cluster_%"] = 100 * sizes.min() / sizes.sum()
    return r


def subsample_stability(fn, views, y, n_runs=10, frac=0.9, seed=0):
    """Run a clustering function on random 90% subsamples. Returns list of evaluate() dicts."""
    rng = np.random.default_rng(seed); n = len(views[0]); res = []
    for b in range(n_runs):
        idx = np.sort(rng.choice(n, int(frac * n), replace=False))
        vs = [v[idx] for v in views]
        lab = fn(vs, b)
        res.append(evaluate(lab, joint_space(vs), None if y is None else y[idx]))
    return res


def mean_std(rows, keys=("Silhouette", "Davies-Bouldin", "ARI", "NMI", "Purity")):
    df = pd.DataFrame(rows)
    return {k: f"{df[k].mean():.3f} ± {df[k].std():.3f}" for k in keys if k in df}


# =====================================================================================
# 6. Demo data
# =====================================================================================
def make_demo_views(n=166, seed=0):
    """Synthetic 'speech' views of the same people: 4 individually informative views of different
    strength + 1 pure-noise view (to check that reliability weighting finds the noise view)."""
    rng = np.random.default_rng(seed); y = (rng.random(n) < 0.52).astype(int)
    def view(d, strength):
        X = rng.normal(size=(n, d)); X[:, :20] += strength * y[:, None]; return X
    return [view(768, 1.6), view(768, 1.2), view(384, 1.4), view(384, 1.0), view(768, 0.0)], y


# =====================================================================================
# 7. Cluster analysis helpers (Task 18)
# =====================================================================================
def cluster_profile(labels, meta, numeric=(), categorical=()):
    """Per-cluster profile + test of difference between clusters
    (Kruskal-Wallis for numeric, chi-square for categorical). meta is NOT used for clustering."""
    from scipy.stats import kruskal, chi2_contingency
    m = meta.copy(); m["cluster"] = labels
    rows, tests = {}, {}
    for c in sorted(m.cluster.unique()):
        g = m[m.cluster == c]; r = {"n": len(g)}
        for col in numeric:
            r[f"{col} (mean)"] = g[col].mean()
        for col in categorical:
            for lvl in sorted(m[col].dropna().unique()):
                r[f"{col}={lvl} (%)"] = 100 * (g[col] == lvl).mean()
        rows[f"cluster {c}"] = r
    for col in numeric:
        groups = [m.loc[m.cluster == c, col].dropna() for c in sorted(m.cluster.unique())]
        tests[col] = kruskal(*groups).pvalue if all(len(g) > 1 for g in groups) else np.nan
    for col in categorical:
        ct = pd.crosstab(m.cluster, m[col])
        tests[col] = chi2_contingency(ct)[1] if ct.shape[1] > 1 else np.nan
    return pd.DataFrame(rows).T, pd.Series(tests, name="p-value")
