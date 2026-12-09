# Phase 3 — RAC3 code, cell by cell, for Kaggle

**How to use:** Kaggle → *Create → New Notebook*. Settings: **Internet ON** (GPU not needed). *Add Input* → the **output of your Phase-1 speech notebook** (it contains `emb_cache/*.npy` and `phase1_fixed_speech/speech_oof_predictions.csv`).
Then for every **Cell N**: click **+ Code**, paste, run (Shift+Enter), check the output. *(Markdown)* blocks are optional notes.

Cell 1 is long: it is the whole RAC3 library and simply saves `rac3.py`. Paste it in one go.

Total run time on Kaggle CPU: about 4 minutes.


> *(Markdown)* # Phase 3 — RAC3: Reliability-Adaptive Cross-view Consensus Clustering (Tasks 12 → 19)
> 
> **Important design note: read this before writing the chapter.**
> A consensus graph needs **the same patients in every graph**. OASIS-3 (MRI) and ADReSSo (speech) contain **different people**, so one MRI graph and one speech graph cannot be fused patient-by-patient. That was the Phase-1 pairing error. RAC3 is therefore run as a **multi-view** method **inside each cohort**, on views of the same people:
> 
> | Cohort | Patients | Views (same people) |
> |---|---|---|
> | **MRI branch** (OASIS-3) | 930 (674 CN, 256 AD), one baseline visit each | ① structural (cortex, grey, white matter, hippocampus ÷ ICV) ② risk profile (age, education, APOE-ε4). Sex is a demographic confounder, so it is used only to describe clusters. |
> | **Speech branch** (ADReSSo) | 166 (79 CN, 87 AD) | ① WavLM ② HuBERT ③ Wav2Vec 2.0 ④ DistilHuBERT (acoustic) ⑤ Whisper+MiniLM (linguistic) |
> 
> The code is general: if you ever get a dataset with MRI **and** speech from the same people, pass both as views and nothing else changes.
> **Labels (CN/AD) and MMSE/CDR are never used for clustering**, only afterwards for ARI/NMI and for describing the clusters.
> 
> **Kaggle:** CPU is fine. Internet ON. *Add Input* → the output of your Phase-1 **speech** notebook (it has `emb_cache/*.npy` and `phase1_fixed_speech/speech_oof_predictions.csv`). Without it the speech part runs on synthetic demo data.


> *(Markdown)* ## 0. Write the RAC3 library


### Cell 1

```python
%%writefile rac3.py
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
```


### Cell 2

```python
import os, glob, json, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import importlib, rac3 as R; importlib.reload(R)
from sklearn.manifold import TSNE
warnings.filterwarnings("ignore"); sns.set_theme(style="whitegrid")

SEED, K_NN, N_STAB = 42, 10, 10        # kNN size of the graphs, number of subsample runs for stability
OUT = "phase3_rac3"; os.makedirs(OUT, exist_ok=True)
MRI_URL = "https://raw.githubusercontent.com/himanshu1729ch/Detecting-Early-Alzheimer-Classification-Healthcare/main/MMSE%20Dataset.csv"
```


> *(Markdown)* ## Task 12 — RAC3 architecture
> 1. **Per-view similarity graph**: self-tuning Gaussian kernel $W_{ij}=\exp(-d_{ij}^2/\sigma_i\sigma_j)$, $\sigma_i$ = distance to the 10th neighbour; sparse kNN kernel $K$.
> 2. **Consensus graph** $S=\sum_v w_v P_v$ (equal weights at the start).
> 3. **Reliability** of view $v$ = *chance-corrected* agreement with the consensus of the **other** views: $F_{-v}$ = spectral embedding of that consensus, $e_v=\mathrm{tr}(F_{-v}^\top L_v F_{-v})/c$, $e_v^{null}$ = the same with randomly permuted rows of $F$, and $a_v = 1-e_v/e_v^{null}$. A flat or noisy graph gets $a_v\approx 0$. With only 2 views, the full consensus is used (self-agreement).
> 4. **Iterative refinement**: $w_v\propto a_v$, mixed 10% with uniform (avoids early winner-take-all), damped by 0.5; consensus re-estimated; repeat until $S$ and $w$ stop changing.
> 5. **Spectral clustering** of the final $S$.
> 
> *Design notes for the thesis (from tests during development):*
> * SNF-style kNN diffusion (Wang et al. 2014) as a refinement step washed out weak-but-consistent structure (synthetic test: ARI 0.99 → 0.13), so it is **off** and appears only as a baseline and an ablation.
> * A kNN-stability prior did not detect corrupted views (stability even rose under noise), so it is **off** and is an ablation.
> * Raw agreement $e_v$ without the chance correction rewarded flat, uninformative graphs; this is why $a_v$ uses $e_v^{null}$.


> *(Markdown)* ## Data — MRI cohort (one baseline visit per patient)
> Same label rules as corrected Phase 1. The earliest visit (lowest age) is the baseline. MMSE/CDR are kept **only** in `meta` for describing clusters afterwards.


### Cell 3

```python
raw = pd.read_csv(MRI_URL)
def diagnosis_label(dx1):
    d = str(dx1).strip().lower()
    if d in ("cognitively normal", "no dementia"): return "CN"
    if d in ("ad dementia", "dat") or d.startswith("ad dem"): return "AD"
    return None
raw["diagnosis"] = raw.dx1.map(diagnosis_label)
mri = (raw.dropna(subset=["diagnosis"]).sort_values("Age", na_position="last")
          .groupby("Subject").first().reset_index())
icv = mri.IntraCranialVol
mri_struct = pd.DataFrame({"cortex/ICV": mri.CortexVol / icv, "grey/ICV": mri.TotalGrayVol / icv,
                           "whitematter/ICV": mri.CorticalWhiteMatterVol / icv,
                           "hippocampus/ICV": mri.TOTAL_HIPPOCAMPUS_VOLUME / icv})
apoe4 = pd.to_numeric(mri.apoe, errors="coerce").map(lambda g: np.nan if pd.isna(g) else str(int(g)).count("4"))
mri_risk = pd.DataFrame({"age": mri.Age, "education": mri.Education, "APOE_e4": apoe4})
# missing values -> median (unsupervised, no labels involved)
mri_struct, mri_risk = mri_struct.fillna(mri_struct.median()), mri_risk.fillna(mri_risk.median())
mri_meta = pd.DataFrame({"diagnosis": mri.diagnosis, "MMSE": mri.mmse, "CDR": mri.cdr, "age": mri_risk.age,
                         "APOE_e4_carrier": (apoe4 >= 1).map({True: "yes", False: "no"}),
                         "sex": mri["M/F"], "hippocampus/ICV x1000": 1000 * mri_struct["hippocampus/ICV"]})
y_mri = (mri.diagnosis == "AD").astype(int).values
MRI_VIEWS = [R.prepare_view(mri_struct.values), R.prepare_view(mri_risk.values)]
MRI_NAMES, MRI_METRICS = ["MRI-structural", "Risk-profile"], ["euclidean", "euclidean"]
print(len(mri), "patients", mri.diagnosis.value_counts().to_dict(), "| view dims:", [v.shape[1] for v in MRI_VIEWS])
```


> *(Markdown)* ## Data — Speech cohort (embeddings cached by your Phase-1 speech notebook)
> Row order of `emb_cache/*.npy` = order of `speech_oof_predictions.csv` (same 166 speakers). The code checks this.


### Cell 4

```python
def find_one(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True) + glob.glob(f"**/{pattern}", recursive=True)
    return hits[0] if hits else None

SP_FILES = {"WavLM": "WavLM.npy", "HuBERT": "HuBERT.npy", "Wav2Vec 2.0": "Wav2Vec_2.0.npy",
            "DistilHuBERT": "DistilHuBERT.npy", "Whisper+MiniLM (text)": "Whisper_+_MiniLM.npy"}
oof = find_one("speech_oof_predictions.csv")
paths = {n: find_one(f) for n, f in SP_FILES.items()}
SPEECH_DEMO = oof is None or any(p is None for p in paths.values())
if SPEECH_DEMO:
    print("⚠️ Phase-1 speech outputs not found -> SYNTHETIC demo data (results meaningless). Add the speech notebook output as input.")
    raw_views, y_sp = R.make_demo_views(166, SEED); sp_meta = pd.DataFrame({"diagnosis": np.where(y_sp == 1, "AD", "CN")})
else:
    o = pd.read_csv(oof); raw_views = [np.load(paths[n]) for n in SP_FILES]
    assert all(len(v) == len(o) for v in raw_views), "embedding rows do not match the speaker list"
    y_sp = o.y_true_AD.values.astype(int)
    sp_meta = pd.DataFrame({"speaker": o.speaker, "diagnosis": np.where(y_sp == 1, "AD", "CN")})
    tr = find_one("transcripts.csv")
    if tr is not None:
        t = pd.read_csv(tr).set_index("speaker").text.fillna("")
        sp_meta["words"] = sp_meta.speaker.map(lambda s: len(str(t.get(s, "")).split()))
    mm = [p for p in glob.glob("/kaggle/input/**/*mmse*.csv", recursive=True)]
    if mm:   # ADReSSo ships MMSE scores - used ONLY to describe clusters afterwards
        m = pd.read_csv(mm[0]); idc = [c for c in m.columns if "fname" in c.lower() or "id" in c.lower()][0]
        sp_meta["MMSE"] = sp_meta.speaker.map(m.set_index(m[idc].astype(str).str.strip())["mmse"])
SP_NAMES = list(SP_FILES) if not SPEECH_DEMO else ["demo-1", "demo-2", "demo-3", "demo-4", "demo-noise"]
SP_VIEWS = [R.prepare_view(v) for v in raw_views]; SP_METRICS = ["cosine"] * len(SP_VIEWS)
print(len(y_sp), "speakers", sp_meta.diagnosis.value_counts().to_dict(), "| PCA dims per view:", [v.shape[1] for v in SP_VIEWS])
```


> *(Markdown)* ## Tasks 13 + 14 — Similarity graphs (one per view)
> Heatmaps are **sorted by diagnosis only for display**: a visible block structure means the graph carries diagnostic information.


### Cell 5

```python
def show_graphs(views, names, metrics, y, title, fname):
    fig, axes = plt.subplots(1, len(views), figsize=(3.6 * len(views), 3.5)); axes = np.atleast_1d(axes)
    order = np.argsort(y, kind="stable"); stats = []
    for ax, Z, n, m in zip(axes, views, names, metrics):
        W, Kn, _ = R.affinity_graph(Z, K_NN, m); G = R.knn_graph_sym(W, K_NN)
        from scipy.sparse.csgraph import connected_components
        stats.append({"view": n, "dims": Z.shape[1], "edges": int((G > 0).sum() / 2),
                      "density_%": 100 * (G > 0).mean(), "connected_components": connected_components(G > 0)[0]})
        ax.imshow(G[np.ix_(order, order)] ** 0.5, cmap="viridis", aspect="auto")
        ax.axhline((y == 0).sum(), c="w", lw=1); ax.axvline((y == 0).sum(), c="w", lw=1)
        ax.set_title(n, fontsize=9, fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{title} — kNN similarity graphs (sorted CN | AD, display only)", fontweight="bold")
    plt.tight_layout(); plt.savefig(f"{OUT}/{fname}", dpi=300); plt.show()
    return pd.DataFrame(stats).set_index("view")

display(show_graphs(MRI_VIEWS, MRI_NAMES, MRI_METRICS, y_mri, "MRI", "fig_task13_mri_graphs.png"))
display(show_graphs(SP_VIEWS, SP_NAMES, SP_METRICS, y_sp, "Speech", "fig_task14_speech_graphs.png"))
```


> *(Markdown)* ## Tasks 15 → 17 — Reliability, consensus graph, iterative refinement
> `reliability_table()` shows, per view: kNN stability and clusterability (reported only), disagreement $e_v$, chance level $e_v^{null}$, excess agreement $a_v$ (high = reliable) and the final adaptive weight.


### Cell 6

```python
COHORTS = {"MRI": (MRI_VIEWS, MRI_NAMES, MRI_METRICS, y_mri, mri_meta),
           "Speech": (SP_VIEWS, SP_NAMES, SP_METRICS, y_sp, sp_meta)}
MODELS = {}
for cname, (views, names, mets, y, meta) in COHORTS.items():
    m = R.RAC3(n_clusters=2, k=K_NN, metrics=mets, random_state=SEED).fit(views, names); MODELS[cname] = m
    print(f"\n===== {cname}: converged after {m.n_iter_} iterations =====")
    rt = m.reliability_table(); display(rt.round(4)); rt.to_csv(f"{OUT}/table_task15_reliability_{cname}.csv")

fig, axes = plt.subplots(2, 2, figsize=(12, 7))
for col, (cname, m) in enumerate(MODELS.items()):
    h = pd.DataFrame(m.history)
    for n in m.names: axes[0, col].plot(h.iter, h[f"w_{n}"], marker="o", ms=3, label=n)
    axes[0, col].set_title(f"{cname}: adaptive modality weights (Task 15/17)", fontweight="bold"); axes[0, col].legend(fontsize=7)
    axes[0, col].set_xlabel("iteration"); axes[0, col].set_ylabel("weight")
    axes[1, col].semilogy(h.iter[1:], h.delta_S[1:], marker="o", ms=3)
    axes[1, col].axhline(m.tol, ls="--", c="gray"); axes[1, col].set_title(f"{cname}: convergence ‖ΔS‖/‖S‖ (Task 17)", fontweight="bold")
    axes[1, col].set_xlabel("iteration")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_task17_weights_convergence.png", dpi=300); plt.show()
```


> *(Markdown)* ### Task 16 — Weighted consensus graph (initial vs refined)


### Cell 7

```python
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
for i, (cname, m) in enumerate(MODELS.items()):
    y = COHORTS[cname][3]; o = np.argsort(y, kind="stable")
    S0 = sum(w * p for w, p in zip(m.r0, m.P0))
    for j, (S, lab) in enumerate([(S0, "initial consensus"), (m.S_, "refined consensus")]):
        ax = axes[2 * i + j]; A = S.copy(); np.fill_diagonal(A, 0)
        ax.imshow(A[np.ix_(o, o)] ** 0.5, cmap="magma", aspect="auto"); ax.axhline((y == 0).sum(), c="c", lw=1); ax.axvline((y == 0).sum(), c="c", lw=1)
        ax.set_title(f"{cname}: {lab}", fontsize=9, fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.savefig(f"{OUT}/fig_task16_consensus_graphs.png", dpi=300); plt.show()
```


> *(Markdown)* ## Task 18 — Patient clustering
> * Number of clusters for **discovery** = largest eigengap of the consensus graph.
> * For **evaluation** against diagnosis we also use c = 2 (CN/AD).
> * Cluster profiles use MMSE, CDR, APOE etc. **after** clustering, to describe what each group is.


### Cell 8

```python
LABELS = {}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
for ax, (cname, m) in zip(axes, MODELS.items()):
    kstar, vals = R.eigengap_k(m.S_, 2, 8)
    ax.plot(np.arange(1, len(vals) + 1), vals, "o-"); ax.axvline(kstar + 0.5, ls="--", c="r")
    ax.set_title(f"{cname}: eigenvalues of L (eigengap → k={kstar})", fontweight="bold"); ax.set_xlabel("index")
    LABELS[(cname, 2)] = m.cluster(2); LABELS[(cname, "eigengap")] = m.cluster(kstar)
    print(f"{cname}: eigengap suggests k = {kstar}")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_task18_eigengap.png", dpi=300); plt.show()

for cname, (views, names, mets, y, meta) in COHORTS.items():
    for key in [2, "eigengap"]:
        lab = LABELS[(cname, key)]
        num = [c for c in meta.columns if c not in ("diagnosis", "speaker", "sex", "APOE_e4_carrier") and pd.api.types.is_numeric_dtype(meta[c])]
        cat = [c for c in ("diagnosis", "sex", "APOE_e4_carrier") if c in meta.columns]
        prof, p = R.cluster_profile(lab, meta, num, cat)
        print(f"\n===== {cname} clusters (k={len(np.unique(lab))}) ====="); display(prof.round(2)); display(p.to_frame().T.round(4))
        prof.to_csv(f"{OUT}/table_task18_profile_{cname}_k{len(np.unique(lab))}.csv")
```


### Cell 9

```python
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for row, (cname, m) in enumerate(MODELS.items()):
    F, _ = R.spectral_embedding(m.S_, 6)
    E = TSNE(2, perplexity=min(30, len(F) // 4), random_state=SEED, init="pca").fit_transform(F)
    meta = COHORTS[cname][4]
    sns.scatterplot(x=E[:, 0], y=E[:, 1], hue=LABELS[(cname, 2)], palette="Set1", s=18, ax=axes[row, 0])
    axes[row, 0].set_title(f"{cname}: RAC3 clusters (k=2)", fontweight="bold")
    sns.scatterplot(x=E[:, 0], y=E[:, 1], hue=meta.diagnosis, palette={"CN": "#2b8cbe", "AD": "#e34a33"}, s=18, ax=axes[row, 1])
    axes[row, 1].set_title(f"{cname}: true diagnosis (not used)", fontweight="bold")
for a in axes.ravel(): a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(f"{OUT}/fig_task18_tsne_clusters.png", dpi=300); plt.show()
```


> *(Markdown)* ## Task 19 — Unsupervised evaluation: RAC3 vs baselines
> * **Silhouette ↑ / Davies-Bouldin ↓** are computed in the same joint feature space for every method (fair).
> * **ARI / NMI / Purity** compare clusters with the clinical diagnosis (CN/AD), k = 2.
> * Baselines: K-Means, GMM, Agglomerative (Ward), Spectral on concatenated features, spectral on each single view, average-graph spectral, SNF (Wang 2014), AMGL-style auto-weighted graphs (Nie 2016).


### Cell 10

```python
KEYS = ["Silhouette", "Davies-Bouldin", "ARI", "NMI", "Purity", "smallest_cluster_%"]
MAIN = {}
for cname, (views, names, mets, y, meta) in COHORTS.items():
    Z = R.joint_space(views); rows = {"RAC3 (ours)": R.evaluate(LABELS[(cname, 2)], Z, y)}
    for b, lab in R.run_baselines(views, names, 2, K_NN, mets, SEED).items(): rows[b] = R.evaluate(lab, Z, y)
    t = pd.DataFrame(rows).T[KEYS].astype(float); MAIN[cname] = t
    print(f"\n===== {cname} ====="); display(t.round(3).style.highlight_max(subset=["Silhouette", "ARI", "NMI"], color="#c7e9c0")
                                         .highlight_min(subset=["Davies-Bouldin"], color="#c7e9c0"))
    t.to_csv(f"{OUT}/table_task19_main_{cname}.csv")
    with open(f"{OUT}/table_task19_main_{cname}.tex", "w") as f: f.write(t.round(3).to_latex())
```


> *(Markdown)* ### Stability: mean ± std over 10 random 90% subsamples (a single number can be luck)


### Cell 11

```python
from sklearn.cluster import KMeans, AgglomerativeClustering
STAB = {}
for cname, (views, names, mets, y, meta) in COHORTS.items():
    fns = {"RAC3 (ours)": lambda vs, s: R.RAC3(2, K_NN, metrics=mets, random_state=s).fit_predict(vs, names),
           "SNF": lambda vs, s: R.RAC3(2, K_NN, n_iter=20, use_prior=False, use_reliability=False, use_refinement=True, restart=1.0, tol=0, metrics=mets, random_state=s).fit_predict(vs, names),
           "K-Means (concat)": lambda vs, s: KMeans(2, n_init=20, random_state=s).fit_predict(R.joint_space(vs)),
           "Agglomerative (concat)": lambda vs, s: AgglomerativeClustering(2, linkage="ward").fit_predict(R.joint_space(vs))}
    STAB[cname] = pd.DataFrame({n: R.mean_std(R.subsample_stability(f, views, y, N_STAB, 0.9, SEED)) for n, f in fns.items()}).T
    print(f"\n===== {cname} ====="); display(STAB[cname]); STAB[cname].to_csv(f"{OUT}/table_task19_stability_{cname}.csv")
```


> *(Markdown)* ### Ablation study
> Each row removes one RAC3 component (and leave-one-view-out = "without MRI-structural / without speech view X").


### Cell 12

```python
ABL = {}
for cname, (views, names, mets, y, meta) in COHORTS.items():
    Z = R.joint_space(views); rows = {}
    cfgs = {"Full RAC3": {}, "w/o reliability weighting (equal weights)": {"use_reliability": False},
            "w/o chance correction (AMGL 1/sqrt e)": {"weight_mode": "sqrt"},
            "self-agreement instead of leave-one-out": {"reliability_mode": "self"},
            "w/o uniform mixing (mix = 0)": {"mix": 0.0},
            "+ kNN-stability prior": {"use_prior": True},
            "+ SNF diffusion refinement (restart 0.5)": {"use_refinement": True},
            "single iteration": {"n_iter": 1}}
    for n, kw in cfgs.items():
        rows[n] = R.evaluate(R.RAC3(2, K_NN, metrics=mets, random_state=SEED, **kw).fit_predict(views, names), Z, y)
    for i, vn in enumerate(names):
        keep = [j for j in range(len(views)) if j != i]
        if not keep: continue
        vs = [views[j] for j in keep]
        lab = R.RAC3(2, K_NN, metrics=[mets[j] for j in keep], random_state=SEED).fit_predict(vs, [names[j] for j in keep])
        rows[f"w/o {vn}"] = R.evaluate(lab, Z, y)
    ABL[cname] = pd.DataFrame(rows).T[KEYS[:-1]].astype(float)
    print(f"\n===== {cname} ====="); display(ABL[cname].round(3)); ABL[cname].to_csv(f"{OUT}/table_task19_ablation_{cname}.csv")
    with open(f"{OUT}/table_task19_ablation_{cname}.tex", "w") as f: f.write(ABL[cname].round(3).to_latex())
```


> *(Markdown)* ### Robustness: what happens when one view becomes unreliable?
> We add Gaussian noise of increasing strength to the **best** view. A good reliability mechanism lowers that view's weight automatically. We compare RAC3 with equal-weight SNF.


### Cell 13

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 4)); ROB = {}
rng = np.random.default_rng(SEED)
for ax, (cname, (views, names, mets, y, meta)) in zip(axes, COHORTS.items()):
    v0 = int(np.argmax(MODELS[cname].weights_)); rows = []
    for s in [0, 0.5, 1, 2, 4]:
        vs = [v.copy() for v in views]; vs[v0] = vs[v0] + rng.normal(0, s, vs[v0].shape)
        m = R.RAC3(2, K_NN, metrics=mets, random_state=SEED).fit(vs, names)
        snf = R.RAC3(2, K_NN, n_iter=20, use_prior=False, use_reliability=False, use_refinement=True, restart=1.0, tol=0, metrics=mets, random_state=SEED).fit_predict(vs, names)
        rows.append({"noise_sd": s, "RAC3 ARI": R.evaluate(m.cluster(), R.joint_space(views), y)["ARI"],
                     "SNF ARI": R.evaluate(snf, R.joint_space(views), y)["ARI"], f"weight of {names[v0]}": m.weights_[v0]})
    ROB[cname] = pd.DataFrame(rows).set_index("noise_sd"); display(ROB[cname].round(3))
    ROB[cname].to_csv(f"{OUT}/table_task19_robustness_{cname}.csv")
    ROB[cname][["RAC3 ARI", "SNF ARI"]].plot(ax=ax, marker="o"); ax2 = ax.twinx()
    ROB[cname].iloc[:, 2].plot(ax=ax2, c="gray", ls="--", marker="s"); ax2.set_ylabel(f"weight of noisy view ({names[v0]})")
    ax.set_title(f"{cname}: noise added to {names[v0]}", fontweight="bold"); ax.set_ylabel("ARI")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_task19_robustness.png", dpi=300); plt.show()
```


> *(Markdown)* ### Sensitivity to the graph size k


### Cell 14

```python
SENS = {}
for cname, (views, names, mets, y, meta) in COHORTS.items():
    Z = R.joint_space(views)
    SENS[cname] = pd.DataFrame({k: R.evaluate(R.RAC3(2, k, metrics=mets, random_state=SEED).fit_predict(views, names), Z, y)
                                for k in [5, 7, 10, 15, 20]}).T[["Silhouette", "Davies-Bouldin", "ARI", "NMI"]].astype(float)
    SENS[cname].index.name = "k"; print(f"\n===== {cname} ====="); display(SENS[cname].round(3))
    SENS[cname].to_csv(f"{OUT}/table_task19_k_sensitivity_{cname}.csv")
```


> *(Markdown)* ## Save everything


### Cell 15

```python
for cname, m in MODELS.items():
    np.save(f"{OUT}/consensus_graph_{cname}.npy", m.S_.astype(np.float32))
    pd.DataFrame(m.history).to_csv(f"{OUT}/refinement_history_{cname}.csv", index=False)
    meta = COHORTS[cname][4].copy(); meta["cluster_k2"] = LABELS[(cname, 2)]; meta["cluster_eigengap"] = LABELS[(cname, "eigengap")]
    meta.to_csv(f"{OUT}/cluster_assignments_{cname}.csv", index=False)
json.dump({"seed": SEED, "k_nn": K_NN, "speech_demo_data": bool(SPEECH_DEMO), "mri_patients": int(len(y_mri)),
           "speech_speakers": int(len(y_sp)), "mri_views": MRI_NAMES, "speech_views": SP_NAMES}, open(f"{OUT}/run_info.json", "w"), indent=1)
print(sorted(os.listdir(OUT)))
```


---
## What each cell should show (check as you go)
| Cell | Expected output |
|---|---|
| 3 | `930 patients {'CN': 674, 'AD': 256}` |
| 4 | `166 speakers {'AD': 87, 'CN': 79}` and PCA dims per view. If you see **"SYNTHETIC demo data"**, the Phase-1 speech output is not attached. |
| 5 | Graph statistics: every view should have `connected_components = 1` |
| 6 | Reliability tables + weights/convergence figure |
| 7 | Initial vs refined consensus-graph heatmaps |
| 8 | Eigengap choice of k + cluster profiles with p-values |
| 9 | t-SNE: RAC3 clusters vs true diagnosis |
| 10 | Main table: RAC3 vs 11 baselines |
| 11–14 | Stability, ablation, robustness, k-sensitivity tables |
| 15 | List of files saved in `phase3_rac3/` |

## Common errors
| Error | Fix |
|---|---|
| `URLError` in Cell 3 | Settings → Internet **ON** |
| "SYNTHETIC demo data" in Cell 4 | *Add Input* → your Phase-1 speech notebook (the version that ran with `DEMO_MODE = False`) |
| `embedding rows do not match the speaker list` | The `.npy` files and the CSV come from different runs; use one notebook version for both |
