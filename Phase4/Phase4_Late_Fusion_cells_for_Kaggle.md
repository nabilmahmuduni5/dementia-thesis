# Phase 4 — Late Fusion: code, cell by cell, for Kaggle

**Kaggle setup:** New Notebook → Settings: Internet ON (CPU is enough). *Add Input* → (1) the output of your **Phase-1 MRI** notebook, (2) the output of your **Phase-1 speech** notebook. Run time about 1–5 minutes.
For each **Cell N**: **+ Code**, paste, Shift+Enter, check the output. *(Markdown)* blocks are optional notes. Cell 1 is the whole fusion library; paste it in one go.


> *(Markdown)* # Phase 4 — Late Fusion (Tasks 20 → 23)
> 
> **Two changes to the work plan, needed because of the data (state both in the thesis):**
> 1. **MRI + Speech fusion cannot be computed for real patients.** OASIS-3 and ADReSSo have different people, so no patient has both an MRI score and a speech score. Pairing different people was the Phase-1 error. The code checks the patient IDs and fuses across modalities **only if shared patients exist**.
> 2. **Late fusion is done where the same patients have several predictions:**
>    * **Speech (166 speakers):** acoustic models (WavLM, HuBERT, Wav2Vec 2.0, DistilHuBERT) + linguistic model (Whisper+MiniLM) are real late fusion of two modalities on the same people.
>    * **MRI (930 patients):** fusion of the 5 MRI models (ensemble).
>    * **ZSL scores (Phase 2)** plug into the last section automatically once Phase 2 has run on real data.
> 
> **Inputs (Kaggle → *Add Input*):** the outputs of your Phase-1 **MRI** notebook (`mri_oof_predictions.csv`) and Phase-1 **speech** notebook (`speech_oof_predictions.csv`). Optional: Phase-2 outputs with `mri_zsl_scores.csv` / `speech_zsl_scores.csv`.
> CPU is enough; about 5 minutes.


> *(Markdown)* ## 0. Write the fusion library


### Cell 1

```python
%%writefile fusion.py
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
```


### Cell 2

```python
import os, glob, json, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.calibration import calibration_curve
import importlib, fusion as F; importlib.reload(F)
warnings.filterwarnings("ignore"); sns.set_theme(style="whitegrid")
SEED, N_SPLITS, N_REPEATS = 42, 5, 3
OUT = "phase4_fusion"; os.makedirs(OUT, exist_ok=True)

def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True) + glob.glob(f"**/{name}", recursive=True)
    return hits[0] if hits else None
```


> *(Markdown)* ## Task 20 — Prepare modality predictions
> * **Collect** the out-of-fold probabilities saved in Phase 1 (every probability was made by a model that never saw that patient).
> * **Align class order**: every model is converted to the same class order `[CN, AD]` (and `[CN, AD, bvFTD]` for ZSL).
> * **Calibrate**: Platt scaling, **cross-fitted**: the calibrator for a patient is trained on the other folds. Platt is used instead of isotonic because isotonic overfits small sets (166 speakers); both are reported.


### Cell 3

```python
CLASSES = ["CN", "AD"]
mri_f, sp_f = find("mri_oof_predictions.csv"), find("speech_oof_predictions.csv")
assert mri_f, "mri_oof_predictions.csv not found - add your Phase-1 MRI notebook output as input"
mri = pd.read_csv(mri_f)
MRI_MODELS = [c for c in mri.columns if c.startswith("p_AD_") and "sanity" not in c]
y_m, g_m = mri.y_true_AD.values.astype(int), mri.Subject.astype(str).values

SPEECH_DEMO = sp_f is None
if SPEECH_DEMO:
    print("⚠️ speech_oof_predictions.csv not found -> SYNTHETIC speech predictions (results meaningless)")
    rng = np.random.default_rng(SEED); n = 166; ys = (rng.random(n) < 0.524).astype(int)
    fake = lambda a: 1 / (1 + np.exp(-(a * (2 * ys - 1) + rng.normal(0, 1.3, n))))
    sp = pd.DataFrame({"speaker": [f"demo{i:03d}" for i in range(n)], "y_true_AD": ys,
                       **{f"p_AD_{m}": fake(a) for m, a in [("Wav2Vec 2.0", .8), ("HuBERT", 1.0), ("WavLM", 1.1),
                                                           ("DistilHuBERT", 1.0), ("Whisper + MiniLM", .7)]}})
else:
    sp = pd.read_csv(sp_f)
ACOUSTIC = [c for c in ["p_AD_WavLM", "p_AD_HuBERT", "p_AD_Wav2Vec 2.0", "p_AD_DistilHuBERT"] if c in sp]
LINGUISTIC = [c for c in ["p_AD_Whisper + MiniLM"] if c in sp]
EARLY = [c for c in sp.columns if c.startswith("p_AD_Fusion")]          # Phase-1 early fusion (concatenation)
SP_MODELS = ACOUSTIC + LINGUISTIC
y_s, g_s = sp.y_true_AD.values.astype(int), sp.speaker.astype(str).values
print(f"MRI: {len(mri)} visits / {len(set(g_m))} patients, models: {[c[5:] for c in MRI_MODELS]}")
print(f"Speech: {len(sp)} speakers, acoustic: {[c[5:] for c in ACOUSTIC]}, linguistic: {[c[5:] for c in LINGUISTIC]}")

# class-order alignment: binary p_AD -> [p_CN, p_AD] matrix per model (same order for every model)
def as_matrix(p): return np.column_stack([1 - p, p])
assert all(np.allclose(as_matrix(mri[c].values).sum(1), 1) for c in MRI_MODELS)

shared = set(g_m) & set(g_s)
print("\nPatients with BOTH MRI and speech:", len(shared), "-> cross-modal fusion", "possible" if shared else "NOT possible (different cohorts)")
```


### Cell 4

```python
def calibrate_table(df, models, y, g):
    rows, CAL = [], {}
    for c in models:
        raw = np.clip(df[c].values, F.EPS, 1 - F.EPS)
        for meth in ["none", "platt", "isotonic"]:
            p = F.cross_fit_calibrate(raw, y, g, meth, seed=SEED)
            m = F.binary_metrics(y, p); rows.append({"model": c[5:], "calibration": meth, **{k: m[k] for k in ["AUC", "Brier", "ECE", "LogLoss"]}})
            if meth == "platt": CAL[c] = p
    return pd.DataFrame(rows), np.column_stack([CAL[c] for c in models])

cal_m, P_m = calibrate_table(mri, MRI_MODELS, y_m, g_m)
cal_s, P_s = calibrate_table(sp, SP_MODELS, y_s, g_s)
E_s = np.column_stack([F.cross_fit_calibrate(np.clip(sp[c].values, F.EPS, 1 - F.EPS), y_s, g_s, "platt", seed=SEED) for c in EARLY]) if EARLY else None
for nm, t in [("MRI", cal_m), ("Speech", cal_s)]:
    print(f"\n===== {nm}: calibration (cross-fitted) ====="); display(t.pivot(index="model", columns="calibration", values=["ECE", "Brier"]).round(4))
    t.to_csv(f"{OUT}/table_task20_calibration_{nm}.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (nm, df, models, P, y) in zip(axes, [("MRI", mri, MRI_MODELS, P_m, y_m), ("Speech", sp, SP_MODELS, P_s, y_s)]):
    for i, c in enumerate(models[:5]):
        fr, mp = calibration_curve(y, np.clip(df[c].values, 0, 1), n_bins=8, strategy="quantile")
        l, = ax.plot(mp, fr, "o--", alpha=.5, ms=3)
        fr, mp = calibration_curve(y, P[:, i], n_bins=8, strategy="quantile")
        ax.plot(mp, fr, "o-", color=l.get_color(), ms=4, label=c[5:])
    ax.plot([0, 1], [0, 1], c="gray", lw=1); ax.set_xlabel("predicted P(AD)"); ax.set_ylabel("observed fraction AD")
    ax.set_title(f"{nm}: reliability diagram (dashed raw, solid Platt)", fontweight="bold"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_task20_reliability_diagrams.png", dpi=300); plt.show()
```


> *(Markdown)* ## Task 21 — Weighted-average late fusion
> **Fusion formula** (weighted average of calibrated logits, $\ell_m=\mathrm{logit}\,\tilde p_m$):
> $$s(x)=\sum_{m=1}^{M} w_m\,\ell_m(x),\qquad w_m\ge 0,\ \sum_m w_m=1,\qquad \hat p(\text{AD}\mid x)=\sigma\big(a+b\,s(x)\big)$$
> $$(w^\*,a^\*,b^\*) = \arg\min\ -\frac{1}{|T|}\sum_{i\in T}\big[y_i\log\hat p_i+(1-y_i)\log(1-\hat p_i)\big]$$
> Averaging logits (a logarithmic opinion pool) rather than raw probabilities was chosen because log-loss-tuned weights on raw probabilities tend to give all the weight to the single sharpest model.
> The weights are learned **only on the training part** of each outer fold (5-fold × 3 repeats, grouped by patient) and applied to the held-out fold. An equal-weight average is the reference.


### Cell 5

```python
RES, OOF, PARAMS = {}, {}, {}
def run(tag, P, y, g, maker):
    rows, oof, par = F.evaluate_fusion(P, y, g, maker, N_SPLITS, N_REPEATS, SEED)
    RES[tag], OOF[tag], PARAMS[tag] = rows, oof, par

for cohort, P, y, g, models in [("MRI", P_m, y_m, g_m, MRI_MODELS), ("Speech", P_s, y_s, g_s, SP_MODELS)]:
    for i, c in enumerate(models):
        RES[(cohort, f"single: {c[5:]}")] = F.evaluate_single(P[:, i], y, g, N_SPLITS, N_REPEATS, SEED); OOF[(cohort, f"single: {c[5:]}")] = P[:, i]
    run((cohort, "late fusion: equal-weight average"), P, y, g, lambda: F.WeightedAverageFusion(equal=True))
    run((cohort, "late fusion: weighted average"), P, y, g, F.WeightedAverageFusion)
if E_s is not None:
    for i, c in enumerate(EARLY):
        RES[("Speech", f"early fusion (Phase 1): {c[5:]}")] = F.evaluate_single(E_s[:, i], y_s, g_s, N_SPLITS, N_REPEATS, SEED); OOF[("Speech", f"early fusion (Phase 1): {c[5:]}")] = E_s[:, i]

for cohort, models in [("MRI", MRI_MODELS), ("Speech", SP_MODELS)]:
    W = np.array(PARAMS[(cohort, "late fusion: weighted average")])
    wt = pd.DataFrame({"mean weight": W.mean(0), "std": W.std(0)}, index=[c[5:] for c in models])
    print(f"\n===== {cohort}: learned fusion weights (mean ± std over {len(W)} outer folds) ====="); display(wt.round(3))
    wt.to_csv(f"{OUT}/table_task21_weights_{cohort}.csv")
```


> *(Markdown)* ## Task 22 — Stacking-based late fusion
> * **Out-of-fold predictions**: the Phase-1 probabilities are already out-of-fold, then calibrated by cross-fitting (Task 20).
> * **Meta-classifier**: logistic regression on the logits $\mathrm{logit}(\tilde p_m)$; its regularisation $C$ is chosen by an inner grouped 3-fold CV **inside** each outer training fold.


### Cell 6

```python
for cohort, P, y, g, models in [("MRI", P_m, y_m, g_m, MRI_MODELS), ("Speech", P_s, y_s, g_s, SP_MODELS)]:
    run((cohort, "late fusion: stacking (LR meta)"), P, y, g, lambda: F.StackingFusion(seed=SEED))
    C = np.array(PARAMS[(cohort, "late fusion: stacking (LR meta)")])
    ct = pd.DataFrame({"mean coef": C.mean(0), "std": C.std(0)}, index=[c[5:] for c in models])
    print(f"\n===== {cohort}: meta-classifier coefficients ====="); display(ct.round(3)); ct.to_csv(f"{OUT}/table_task22_stacking_coefs_{cohort}.csv")
```


> *(Markdown)* ## Task 23 — Missing-modality handling
> One fusion model per **availability pattern** (stacking), all trained on the same training patients; each test patient is routed to the model for the modalities he/she has.
> * **Speech**: acoustic-only, linguistic-only, acoustic + linguistic (real, same speakers).
> * **Random missingness**: in every test fold, the linguistic modality is removed for 0–100% of patients (e.g. transcription failed).
> * **MRI-only / Speech-only / MRI + Speech** across cohorts: MRI-only and speech-only are the cohort results; MRI + Speech is evaluated **only if shared patients exist** (checked in Task 20).


### Cell 7

```python
from sklearn.model_selection import StratifiedGroupKFold
GROUPS = {"acoustic": list(range(len(ACOUSTIC))), "linguistic": list(range(len(ACOUSTIC), len(SP_MODELS)))}
pattern_rows, miss_rows = [], []
rng = np.random.default_rng(SEED)
for r in range(N_REPEATS):
    for k, (tr, te) in enumerate(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=SEED + r).split(P_s, y_s, g_s)):
        mm = F.MissingModalityFusion(GROUPS, base="stacking").fit(P_s[tr], y_s[tr], g_s[tr])
        for pat in [{"acoustic"}, {"linguistic"}, {"acoustic", "linguistic"}]:
            p = mm.predict_proba(P_s[te], [pat] * len(te))
            pattern_rows.append({"pattern": " + ".join(sorted(pat)), **F.binary_metrics(y_s[te], p)})
        for rate in [0, 0.25, 0.5, 0.75, 1.0]:
            drop = rng.random(len(te)) < rate
            av = [{"acoustic"} if d else {"acoustic", "linguistic"} for d in drop]
            miss_rows.append({"missing_linguistic_%": int(rate * 100), **F.binary_metrics(y_s[te], mm.predict_proba(P_s[te], av))})
pat_tab = pd.DataFrame(pattern_rows).groupby("pattern").apply(F.summarize)
print("===== Speech: prediction by available modality ====="); display(pat_tab); pat_tab.to_csv(f"{OUT}/table_task23_modality_patterns.csv")
miss_tab = pd.DataFrame(miss_rows).groupby("missing_linguistic_%")[["AUC", "Macro-F1", "Accuracy"]].agg(["mean", "std"])
print("\n===== Speech: robustness to missing linguistic modality ====="); display(miss_tab.round(4)); miss_tab.to_csv(f"{OUT}/table_task23_missing_rate.csv")

fig, ax = plt.subplots(figsize=(5.5, 4))
mt = pd.DataFrame(miss_rows).groupby("missing_linguistic_%")
for met in ["AUC", "Macro-F1"]:
    ax.errorbar(mt[met].mean().index, mt[met].mean(), yerr=mt[met].std(), marker="o", capsize=3, label=met)
ax.set_xlabel("% test speakers without linguistic modality"); ax.set_ylabel("score"); ax.legend()
ax.set_title("Missing-modality robustness (speech)", fontweight="bold")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_task23_missing_modality.png", dpi=300); plt.show()

cross = pd.DataFrame([
    {"scenario": "MRI-only", "cohort": "OASIS-3", "n": len(set(g_m)), "status": "evaluated (MRI fusion above)"},
    {"scenario": "Speech-only", "cohort": "ADReSSo", "n": len(g_s), "status": "evaluated (speech fusion above)"},
    {"scenario": "MRI + Speech", "cohort": "paired", "n": len(shared),
     "status": "evaluated" if shared else "not evaluable: no patient has both modalities"}])
display(cross); cross.to_csv(f"{OUT}/table_task23_cross_modal_scenarios.csv", index=False)
```


> *(Markdown)* ## Results — all methods (mean ± std over 15 outer test folds)


### Cell 8

```python
KEYS = ["Accuracy", "Precision", "Recall", "Macro-F1", "AUC", "Brier", "ECE"]
tabs = {}
for cohort in ["MRI", "Speech"]:
    t = pd.DataFrame({name: F.summarize(rows, KEYS) for (c, name), rows in RES.items() if c == cohort}).T
    tabs[cohort] = t; print(f"\n===== {cohort} ====="); display(t)
    t.to_csv(f"{OUT}/table_phase4_results_{cohort}.csv")
    with open(f"{OUT}/table_phase4_results_{cohort}.tex", "w") as f: f.write(t.to_latex())

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, (cohort, y) in zip(axes, [("MRI", y_m), ("Speech", y_s)]):
    keys = [k for k in OOF if k[0] == cohort]
    singles = sorted([k for k in keys if k[1].startswith("single")], key=lambda k: -roc_auc_score(y, OOF[k]))[:1]
    for k in singles + [k for k in keys if not k[1].startswith("single")]:
        fpr, tpr, _ = roc_curve(y, OOF[k]); ax.plot(fpr, tpr, lw=2 if "late" in k[1] else 1.2,
                                                    ls="-" if "late" in k[1] else "--", label=f"{k[1]} ({roc_auc_score(y, OOF[k]):.3f})")
    ax.plot([0, 1], [0, 1], c="gray", lw=1); ax.legend(fontsize=7, loc="lower right")
    ax.set_title(f"{cohort}: best single model vs fusion", fontweight="bold"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_phase4_roc.png", dpi=300); plt.show()
```


> *(Markdown)* ## ZSL scores from Phase 2 (runs automatically when the files exist)
> Expected format (one row per test patient and seed/fold): `id, seed, y_true, p_CN, p_AD, p_bvFTD`. The export cells are in the guide (`Phase2_export_cells.md`).
> Steps: align classes → temperature scaling (cross-fitted) → per-modality results → fusion **only for shared IDs**.


### Cell 9

```python
ZSL_CLASSES = ["CN", "AD", "bvFTD"]
zsl = {nm: find(f) for nm, f in [("MRI-ZSL", "mri_zsl_scores.csv"), ("Speech-ZSL", "speech_zsl_scores.csv")]}
if not any(zsl.values()):
    print("No Phase-2 ZSL score files found -> section skipped. Run Phase 2 on real data + the export cells, then rerun.")
else:
    Z = {}
    for nm, f in zsl.items():
        if f is None: continue
        d = pd.read_csv(f); cls = [c for c in ZSL_CLASSES if f"p_{c}" in d] + [c[2:] for c in d.columns if c.startswith("p_") and c[2:] not in ZSL_CLASSES]
        P = F.align_classes(d, cls); y = d.y_true.map({c: i for i, c in enumerate(cls)}).values
        Pc = F.temperature_scale(P, y, d.id.astype(str).values, seed=SEED)
        Z[nm] = (d, cls, Pc); r0, r1 = F.multiclass_metrics(y, P, cls), F.multiclass_metrics(y, Pc, cls)
        print(f"{nm}: classes {cls} | raw logloss {r0['LogLoss']:.3f} -> calibrated {r1['LogLoss']:.3f} |", {k: round(v, 3) for k, v in r1.items()})
    if len(Z) == 2:
        ids = set(Z["MRI-ZSL"][0].id.astype(str)) & set(Z["Speech-ZSL"][0].id.astype(str))
        print("shared ZSL patients:", len(ids), "->", "fuse with the Task 21/22 code" if ids else "no cross-modal ZSL fusion possible")
```


### Cell 10

```python
json.dump({"speech_demo": bool(SPEECH_DEMO), "mri_visits": int(len(mri)), "mri_patients": int(len(set(g_m))),
           "speakers": int(len(sp)), "shared_patients": int(len(shared)), "cv": f"{N_SPLITS}-fold x {N_REPEATS}, grouped",
           "calibration": "Platt, cross-fitted"}, open(f"{OUT}/run_info.json", "w"), indent=1)
print(sorted(os.listdir(OUT)))
```


---
## What each cell should show
| Cell | Expected |
|---|---|
| 3 | `MRI: 1852 visits / 930 patients` and `Speech: 166 speakers`, then **`Patients with BOTH MRI and speech: 0`**. If you see "SYNTHETIC speech predictions", the Phase-1 speech output is not attached. |
| 4 | Calibration tables: ECE should drop after Platt for most models + reliability diagram |
| 5 | Learned weights (sum to 1) |
| 6 | Stacking coefficients |
| 7 | Speech by modality pattern, missing-rate table, cross-modal scenario table |
| 8 | Final results tables (MRI, Speech) + ROC figure |
| 9 | "No Phase-2 ZSL score files found" until Phase 2 runs on real data |

---
## Add these cells to your Phase 2 notebooks (so ZSL scores reach Phase 4)

**Phase2_02_MRI_CSPA_ZSL — add at the very end, run after the main results:**
```python
rows = []
for s in range(N_SEEDS):
    _, m, o = Z.run_mri_experiment(df, SEEN, UNSEEN, seed=s, return_model=True)
    te = o["test_idx"]; P = m.predict_proba(o["X"][te])
    for i, idx in enumerate(te):
        rows.append({"id": df.subject_id.values[idx], "seed": s, "y_true": o["y"][idx],
                     **{f"p_{c}": P[i, j] for j, c in enumerate(m.classes)}})
pd.DataFrame(rows).to_csv(f"{OUT}/mri_zsl_scores.csv", index=False)
print("saved", len(rows), "rows ->", f"{OUT}/mri_zsl_scores.csv")
```

**Phase2_03_Speech_CSPA_ZSL — add at the very end:**
```python
from sklearn.model_selection import StratifiedKFold
rows = []
seen_idx = np.where(np.isin(y_all, SEEN))[0]; unseen_idx = np.where(np.isin(y_all, UNSEEN))[0]
for f, (tr, te) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(seen_idx, y_all[seen_idx])):
    tr, te = seen_idx[tr], seen_idx[te]
    rng = np.random.default_rng(f); tr = rng.permutation(tr); va, tr = tr[: len(tr) // 5], tr[len(tr) // 5:]
    m = Z.CSPAZSL(SEEN, UNSEEN, Z.CSPAConfig(seed=f, hidden=(256, 64), dropout=0.5, use_instance_attributes=False,
                                             use_measured_imaging=False))
    m.fit(X_all[tr], y_all[tr], None, X_all[va], y_all[va], None, verbose=False); m.calibrate(X_all[va], y_all[va])
    test = np.concatenate([te, unseen_idx]); P = m.predict_proba(X_all[test])
    for i, idx in enumerate(test):
        rows.append({"id": ids[idx], "seed": f, "y_true": y_all[idx], **{f"p_{c}": P[i, j] for j, c in enumerate(m.classes)}})
pd.DataFrame(rows).to_csv(f"{OUT}/speech_zsl_scores.csv", index=False)
print("saved", len(rows), "rows")
```
Then add the Phase 2 outputs as input to this Phase 4 notebook and rerun; Cell 9 picks the files up automatically.
