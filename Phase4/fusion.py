"""
fusion.py - Phase 4: Late Fusion (Tasks 20-23)
===============================================
Works for any set of "base models" that each give an out-of-fold probability for the
SAME patients. Two levels are supported:
  * binary   (CN vs AD)        : one probability per model  -> columns p_AD_<model>
  * multiclass (CN/AD/bvFTD...) : one probability per class  -> columns p_<class> per model file

Leakage rules followed everywhere:
  * base predictions must be OUT-OF-FOLD (Phase 1 notebooks already save them that way)
  * calibration is CROSS-FITTED (calibrator for a patient is fitted on other patients)
  * fusion weights / meta-classifier are chosen INSIDE the outer training folds only
  * all splits are grouped by patient
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score, log_loss, precision_score,
                             recall_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import StratifiedGroupKFold

EPS = 1e-6


# =====================================================================================
# Task 20 - prepare predictions: class alignment + calibration
# =====================================================================================
def align_classes(df, classes, prefix="p_"):
    """Return an (n x C) probability matrix with columns in the order `classes`.
    Classes a model does not know get probability 0; rows are renormalised."""
    P = np.column_stack([df[f"{prefix}{c}"].values if f"{prefix}{c}" in df else np.zeros(len(df)) for c in classes])
    return P / np.clip(P.sum(1, keepdims=True), EPS, None)


def _platt(p_tr, y_tr):
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(np.clip(p_tr, EPS, 1 - EPS))[:, None], y_tr)
    return lambda p: lr.predict_proba(logit(np.clip(p, EPS, 1 - EPS))[:, None])[:, 1]


def _isotonic(p_tr, y_tr):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(p_tr, y_tr)
    return iso.predict


def cross_fit_calibrate(p, y, groups, method="platt", n_splits=5, seed=0):
    """Binary calibration, cross-fitted: every patient's calibrated value comes from a calibrator
    trained on the other folds. method: 'platt' | 'isotonic' | 'none'."""
    if method == "none":
        return np.clip(p, EPS, 1 - EPS)
    out = np.zeros(len(p))
    for tr, te in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(p, y, groups):
        f = (_platt if method == "platt" else _isotonic)(p[tr], y[tr])
        out[te] = f(p[te])
    return np.clip(out, EPS, 1 - EPS)


def temperature_scale(P, y, groups, n_splits=5, seed=0):
    """Multiclass calibration (temperature scaling, Guo et al. 2017), cross-fitted."""
    L = np.log(np.clip(P, EPS, 1)); out = np.zeros_like(P)
    for tr, te in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(P, y, groups):
        nll = lambda t: log_loss(y[tr], softmax(L[tr] / t[0], 1), labels=np.arange(P.shape[1]))
        T = minimize(nll, [1.0], bounds=[(0.05, 20)]).x[0]
        out[te] = softmax(L[te] / T, 1)
    return out


def ece(y, p, n_bins=10):
    """Expected calibration error (binary)."""
    bins = np.linspace(0, 1, n_bins + 1); idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1); e = 0
    for b in range(n_bins):
        m = idx == b
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


# =====================================================================================
# Metrics
# =====================================================================================
def binary_metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return {"Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, average="macro", zero_division=0),
            "Recall": recall_score(y, pred, average="macro", zero_division=0),
            "Macro-F1": f1_score(y, pred, average="macro", zero_division=0),
            "AUC": roc_auc_score(y, p), "Brier": brier_score_loss(y, p), "ECE": ece(y, p),
            "LogLoss": log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])}


def summarize(rows, keys=("Accuracy", "Precision", "Recall", "Macro-F1", "AUC", "Brier", "ECE")):
    d = pd.DataFrame(rows)
    return pd.Series({k: f"{d[k].mean():.4f} ± {d[k].std():.4f}" for k in keys if k in d})


# =====================================================================================
# Task 21 - weighted-average late fusion
# =====================================================================================
def fit_simplex_weights(L, y, equal=False, n_restarts=5, seed=0):
    """Logit-space weighted average + recalibration:  p = sigmoid(a + b * sum_m w_m * L_m)
    with w >= 0, sum(w) = 1 (softmax parameterisation). Minimises training log-loss.
    Returns (w, a, b)."""
    rng = np.random.default_rng(seed); M = L.shape[1]
    def unpack(z):
        w = np.full(M, 1 / M) if equal else softmax(z[:M])
        return w, z[-2], np.exp(z[-1])
    def loss(z):
        w, a, b = unpack(z)
        return log_loss(y, np.clip(expit(a + b * (L @ w)), EPS, 1 - EPS), labels=[0, 1])
    best = None
    for r in range(1 if equal else n_restarts):
        z0 = np.concatenate([np.zeros(M) if r == 0 else rng.normal(0, 1, M), [0.0, 0.0]])
        res = minimize(loss, z0, method="L-BFGS-B")
        if best is None or res.fun < best.fun: best = res
    return unpack(best.x)


class WeightedAverageFusion:
    """Weighted average of calibrated LOGITS (logarithmic opinion pool) with a 2-parameter recalibration:
         s(x) = sum_m w_m logit(p_m(x)),  w_m >= 0, sum w_m = 1
         p_fused(x) = sigmoid(a + b s(x))
       w, a, b are chosen on the training folds only. equal=True fixes w_m = 1/M (only a, b fitted).
       (Averaging raw probabilities with log-loss-tuned weights tends to put all weight on the single
        sharpest model; averaging logits keeps the complementary models.)"""
    def __init__(self, equal=False): self.equal = equal
    def fit(self, P, y):
        self.w_, self.a_, self.b_ = fit_simplex_weights(logit(np.clip(P, EPS, 1 - EPS)), y, self.equal); return self
    def predict_proba(self, P):
        return np.clip(expit(self.a_ + self.b_ * (logit(np.clip(P, EPS, 1 - EPS)) @ self.w_)), EPS, 1 - EPS)


# =====================================================================================
# Task 22 - stacking (logistic-regression meta-classifier on out-of-fold logits)
# =====================================================================================
class StackingFusion:
    def __init__(self, Cs=(0.01, 0.1, 1.0, 10.0), seed=0): self.Cs, self.seed = Cs, seed
    def _X(self, P): return logit(np.clip(P, EPS, 1 - EPS))
    def fit(self, P, y, groups=None):
        X = self._X(P); best, bestC = np.inf, self.Cs[0]
        inner = StratifiedGroupKFold(3, shuffle=True, random_state=self.seed)
        g = groups if groups is not None else np.arange(len(y))
        for C in self.Cs:                                   # inner CV picks C (no test data involved)
            ll = []
            for tr, va in inner.split(X, y, g):
                m = LogisticRegression(C=C, max_iter=2000).fit(X[tr], y[tr])
                ll.append(log_loss(y[va], m.predict_proba(X[va])[:, 1], labels=[0, 1]))
            if np.mean(ll) < best: best, bestC = np.mean(ll), C
        self.C_ = bestC
        self.m_ = LogisticRegression(C=bestC, max_iter=2000).fit(X, y); return self
    def predict_proba(self, P): return self.m_.predict_proba(self._X(P))[:, 1]
    @property
    def coef_(self): return self.m_.coef_[0]


# =====================================================================================
# Nested evaluation of a fusion method
# =====================================================================================
def evaluate_fusion(P, y, groups, make_model, n_splits=5, n_repeats=3, seed=42, names=None):
    """Outer StratifiedGroupKFold (repeated). The fusion model is fit on the outer-train part only.
    Returns (per-fold metric rows, mean OOF fused probabilities, list of fitted weights/coefs)."""
    rows, oof, params = [], np.zeros((n_repeats, len(y))), []
    for r in range(n_repeats):
        for k, (tr, te) in enumerate(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed + r).split(P, y, groups)):
            m = make_model()
            m.fit(P[tr], y[tr], groups[tr]) if isinstance(m, StackingFusion) else m.fit(P[tr], y[tr])
            p = m.predict_proba(P[te]); oof[r, te] = p
            rows.append({"Repeat": r, "Fold": k, **binary_metrics(y[te], p)})
            params.append(getattr(m, "w_", None) if hasattr(m, "w_") else m.coef_)
    return rows, oof.mean(0), params


def evaluate_single(p, y, groups, n_splits=5, n_repeats=3, seed=42):
    """Per-fold metrics of one (already out-of-fold) model on the same folds as the fusion."""
    rows = []
    for r in range(n_repeats):
        for k, (tr, te) in enumerate(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed + r).split(p, y, groups)):
            rows.append({"Repeat": r, "Fold": k, **binary_metrics(y[te], p[te])})
    return rows


# =====================================================================================
# Task 23 - missing-modality handling
# =====================================================================================
class MissingModalityFusion:
    """One fusion model per availability pattern of modality GROUPS.
    groups_of_columns: {"acoustic": [col indices], "linguistic": [col indices], ...}
    At prediction time each patient is routed to the model trained on exactly the modalities
    he/she has. Every pattern model is trained on the same training patients (inputs restricted)."""
    def __init__(self, groups_of_columns, base="stacking"):
        self.G = groups_of_columns; self.base = base
    def _cols(self, pattern): return sorted(c for g in pattern for c in self.G[g])
    def fit(self, P, y, groups=None):
        from itertools import combinations
        names = list(self.G); self.models_ = {}
        for r in range(1, len(names) + 1):
            for pat in combinations(names, r):
                m = StackingFusion() if self.base == "stacking" else WeightedAverageFusion()
                cols = self._cols(pat)
                m.fit(P[:, cols], y, groups) if self.base == "stacking" else m.fit(P[:, cols], y)
                self.models_[frozenset(pat)] = (cols, m)
        return self
    def predict_proba(self, P, available):
        """available: list (one entry per patient) of sets of modality names present."""
        out = np.zeros(len(P))
        for i, av in enumerate(available):
            cols, m = self.models_[frozenset(av)]
            out[i] = m.predict_proba(P[i:i + 1, cols])[0]
        return out


# =====================================================================================
# Multiclass helpers (for Phase-2 ZSL scores, CN/AD/bvFTD)
# =====================================================================================
def multiclass_metrics(y, P, classes):
    pred = P.argmax(1)
    r = {"Accuracy": accuracy_score(y, pred),
         "Macro-F1": f1_score(y, pred, average="macro", labels=range(len(classes)), zero_division=0),
         "LogLoss": log_loss(y, np.clip(P, EPS, 1), labels=range(len(classes)))}
    for i, c in enumerate(classes):
        m = y == i
        if m.any(): r[f"acc_{c}"] = float((pred[m] == i).mean())
    return r
