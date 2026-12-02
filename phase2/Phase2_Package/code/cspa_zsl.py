"""
cspa_zsl.py  -  Clinical Semantic Prototype Alignment Zero-Shot Learning (CSPA-ZSL)
==================================================================================
Phase 2 of the thesis "Classification of dementia subtypes and exploring links
between psychosis and frontotemporal dementia using hybrid machine learning models".

Idea in one line:
    Learn (on SEEN classes CN + AD only) a network that maps a patient's MRI / speech
    embedding to a vector of CLINICAL ATTRIBUTES (memory loss, disinhibition, frontal
    atrophy, psychosis, ...). An UNSEEN class (bvFTD) is then recognised by comparing the
    predicted attribute vector with the bvFTD attribute PROTOTYPE taken from the
    literature - no bvFTD patient is ever used for training.

Contents
    1. Clinical semantic attribute matrix (Task 6)
    2. Site harmonisation (W-scores) + imaging-derived attributes
    3. Projection network (Task 7)
    4. Custom loss: attribute + prototype-alignment + semantic-margin ranking (Task 8)
    5. CSPA-ZSL model: training, calibration, zero-shot prediction (Tasks 9-10)
    6. ZSL baselines: DAP, ESZSL, SAE, ALE (Task 11)
    7. Metrics for (generalised) zero-shot evaluation (Task 11)
    8. Plot helpers
    9. Synthetic demo data (to test the pipeline before real data arrives)
"""
from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import solve_sylvester
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler

# =====================================================================================
# 1. CLINICAL SEMANTIC ATTRIBUTE MATRIX  (Task 6)
# =====================================================================================
# Each value = approximate probability that a patient of that class shows the attribute
# at a mild-to-moderate stage. They are LITERATURE-INFORMED PRIORS, not measured values.
# You must (a) cite the sources below in the thesis, (b) ideally have your supervisor /
# a clinician review them, and (c) run the prototype-perturbation robustness test.

ATTRIBUTES = [
    # ---- clinical / cognitive-behavioural (UDS B9 clinician judgement or NPI-Q) ----
    "memory_impairment",          # episodic memory decline
    "executive_dysfunction",      # judgement / problem solving / planning
    "language_impairment",
    "visuospatial_impairment",
    "apathy",
    "disinhibition",
    "personality_social_change",  # loss of empathy, socially inappropriate behaviour
    "psychosis",                  # delusions and/or hallucinations  (thesis psychosis link)
    # ---- neuroanatomical (computed from MRI W-scores) ----
    "hippocampal_mtl_atrophy",    # hippocampus, amygdala, entorhinal, parahippocampal
    "frontal_atrophy",            # dorsolateral, medial and orbital frontal cortex
    "anterior_temporal_atrophy",  # temporal pole, inferior/middle temporal, fusiform
    "insula_acc_atrophy",         # insula + anterior cingulate (salience network)
    "parietal_atrophy",           # precuneus, posterior cingulate, parietal cortex
]
CLINICAL_ATTRS = ATTRIBUTES[:8]
IMAGING_ATTRS = ATTRIBUTES[8:]

PROTOTYPES = {
    #            mem   exe   lang  visu  apa   disin pers  psyc  hipp  front antT  insACC pariet
    "CN":      [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.02, 0.07, 0.07, 0.07, 0.07, 0.07],
    "AD":      [0.95, 0.60, 0.50, 0.45, 0.50, 0.15, 0.30, 0.30, 0.85, 0.30, 0.50, 0.25, 0.65],
    "bvFTD":   [0.35, 0.85, 0.35, 0.10, 0.85, 0.85, 0.90, 0.25, 0.40, 0.85, 0.70, 0.80, 0.15],
    # optional extra classes (extension experiments)
    "MCI":     [0.70, 0.25, 0.15, 0.10, 0.25, 0.08, 0.10, 0.05, 0.50, 0.10, 0.30, 0.10, 0.25],
    "svPPA":   [0.30, 0.30, 0.95, 0.05, 0.40, 0.40, 0.50, 0.05, 0.50, 0.30, 0.95, 0.50, 0.10],
    "nfvPPA":  [0.15, 0.50, 0.95, 0.10, 0.30, 0.15, 0.20, 0.05, 0.15, 0.75, 0.20, 0.70, 0.15],
}

PROTOTYPE_SOURCES = {
    "CN": "Imaging attributes: by construction ~7% of controls fall below W=-1.5.",
    "AD": "McKhann et al. 2011 (NIA-AA core clinical criteria); Jack et al. 2018 (A/T/N); "
          "Ropacki & Jeste 2005 (psychosis ~41% in AD); Zhao et al. 2016 (apathy ~49%).",
    "bvFTD": "Rascovsky et al. 2011 (international bvFTD criteria: disinhibition, apathy, "
             "loss of empathy, executive dysfunction with relative sparing of memory and "
             "visuospatial function; frontal and/or anterior temporal atrophy); Seeley et al. "
             "2008 (insula / ACC); Devenney et al. 2017 (psychotic features in 34% of FTD).",
    "MCI": "Albert et al. 2011 (NIA-AA MCI criteria).",
    "svPPA": "Gorno-Tempini et al. 2011 (PPA classification).",
    "nfvPPA": "Gorno-Tempini et al. 2011 (PPA classification).",
}


def attribute_matrix(classes, attributes=None) -> np.ndarray:
    """Return the (n_classes x n_attributes) prototype matrix for the given classes."""
    idx = [ATTRIBUTES.index(a) for a in (attributes or ATTRIBUTES)]
    return np.array([[PROTOTYPES[c][i] for i in idx] for c in classes], dtype=np.float32)


def attribute_table(classes=("CN", "AD", "bvFTD")) -> pd.DataFrame:
    """Pretty table for the thesis (Table: Clinical Semantic Attribute Matrix)."""
    return pd.DataFrame(attribute_matrix(classes), index=list(classes), columns=ATTRIBUTES).T


def perturb_prototypes(P: np.ndarray, noise: float, rng) -> np.ndarray:
    """Add uniform noise in [-noise, +noise] and clip to [0.01, 0.99] (robustness test)."""
    return np.clip(P + rng.uniform(-noise, noise, size=P.shape), 0.01, 0.99).astype(np.float32)


# =====================================================================================
# 2. SITE HARMONISATION (W-scores) + IMAGING-DERIVED ATTRIBUTES
# =====================================================================================
# Different datasets (OASIS-3 vs NIFD) come from different scanners. If we do nothing,
# the network can learn "NIFD scanner = bvFTD". W-scores remove this: for every site,
# a linear model  volume ~ age + sex + ICV  is fitted on that site's REFERENCE controls only,
# and every subject is expressed as  W = (observed - expected) / residual_SD.
# A W-score of -2 means "2 SD smaller than a healthy person of the same age/sex/head size
# scanned at the same site".

REGION_GROUPS = {
    "hippocampal_mtl_atrophy": ["hippocampus", "amygdala", "entorhinal", "parahippocampal"],
    "frontal_atrophy": ["superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal",
                        "parsopercularis", "parstriangularis", "parsorbitalis",
                        "lateralorbitofrontal", "medialorbitofrontal", "frontalpole"],
    "anterior_temporal_atrophy": ["temporalpole", "inferiortemporal", "middletemporal", "fusiform"],
    "insula_acc_atrophy": ["insula", "rostralanteriorcingulate", "caudalanteriorcingulate"],
    "parietal_atrophy": ["precuneus", "posteriorcingulate", "isthmuscingulate",
                         "inferiorparietal", "superiorparietal", "supramarginal"],
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def find_region_columns(columns, keyword) -> list:
    """Find all columns whose normalised name contains the keyword (works for SynthSeg
    'ctx-lh-superiorfrontal', FreeSurfer 'lh_superiorfrontal_volume', 'Left-Hippocampus')."""
    k = _norm(keyword)
    out = []
    for c in columns:
        n = _norm(c)
        if k in n:
            # avoid 'frontal' matching 'superiorfrontal' when we only want exact families
            out.append(c)
    return out


def wscore_harmonize(df, region_cols, site_col="site", ref_mask=None,
                     covariates=("age", "sex_male", "icv")) -> pd.DataFrame:
    """Compute site-specific W-scores.

    df        : one row per subject (baseline scan only!)
    ref_mask  : boolean array - which rows are REFERENCE controls (CN used only to fit the
                normative model). Use TRAIN-set CN for OASIS and a held-out half of NIFD CN.
    Returns a copy of df where region_cols are replaced by W-scores.
    """
    out = df.copy()
    ref_mask = np.asarray(ref_mask, dtype=bool)
    cov = [c for c in covariates if c in df.columns]
    for site in df[site_col].unique():
        s = (df[site_col] == site).values
        r = s & ref_mask
        if r.sum() < max(10, len(cov) + 3):
            raise ValueError(f"Site {site}: only {r.sum()} reference controls - need >= 10.")
        Xc = df.loc[r, cov].values.astype(float)
        Xs = df.loc[s, cov].values.astype(float)
        for col in region_cols:
            yv = df.loc[r, col].values.astype(float)
            lm = LinearRegression().fit(Xc, yv)
            sd = np.std(yv - lm.predict(Xc), ddof=len(cov) + 1) + 1e-8
            out.loc[s, col] = (df.loc[s, col].values - lm.predict(Xs)) / sd
    return out


def imaging_attributes(df_w, region_cols, threshold=-1.5, softness=0.5) -> pd.DataFrame:
    """Turn W-scores into soft 0-1 atrophy attributes:  a = sigmoid((threshold - W_group)/softness)
    where W_group = mean W-score of the regions in that group."""
    res = {}
    for attr, keys in REGION_GROUPS.items():
        cols = sorted({c for k in keys for c in find_region_columns(region_cols, k)})
        if not cols:
            res[attr] = np.full(len(df_w), np.nan)
            continue
        wg = df_w[cols].mean(axis=1).values
        res[attr] = 1.0 / (1.0 + np.exp(-(threshold - wg) / softness))
    return pd.DataFrame(res, index=df_w.index)


# =====================================================================================
# 3. PROJECTION NETWORK  (Task 7)
# =====================================================================================
class ProjectionNet(nn.Module):
    """Maps an embedding x (MRI W-scores or speech embedding) into the clinical semantic
    space: f(x) in [0,1]^K  (one probability per clinical attribute)."""

    def __init__(self, in_dim, n_attr, hidden=(128, 64), dropout=0.3, linear_skip=True):
        super().__init__()
        # linear skip path: lets attributes extrapolate to unseen classes (a deep net with
        # saturating layers tends to output a constant for attributes that never vary in seen data)
        self.skip = nn.Linear(in_dim, n_attr) if linear_skip else None
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_attr)

    def forward(self, x):
        z = self.head(self.body(x))
        if self.skip is not None:
            z = z + self.skip(x)
        return torch.sigmoid(z)


def prototype_scores(a_pred, P, tau=0.5):
    """Compatibility score between predicted attributes (n x K) and prototypes (C x K):
    s_c = -||a - P_c||^2 / (K * tau)    (higher = more similar)."""
    d2 = torch.cdist(a_pred, P, p=2) ** 2
    return -d2 / (a_pred.shape[1] * tau)


# =====================================================================================
# 4. CUSTOM LOSS  (Task 8)
# =====================================================================================
class CSPALoss(nn.Module):
    """L = w_attr * L_attr + w_align * L_align + w_rank * L_rank

    L_attr  : masked BCE between predicted and instance-level attributes (where known).
    L_align : Prototype Alignment Loss - softmax cross-entropy over prototype similarities
              (pulls f(x) to its own class prototype, pushes it from the others).
    L_rank  : Semantic-margin Ranking Loss - hinge that requires the true class to beat every
              other class by a margin proportional to how clinically different they are:
              sum_c max(0, m * ||P_y - P_c||^2/K + s_c - s_y).
    Negatives may include UNSEEN prototypes (their attributes are known from literature;
    no unseen patients are used) - this reduces the bias towards seen classes in GZSL.
    """

    def __init__(self, P_train, w_attr=1.0, w_align=1.0, w_rank=1.0, margin=1.0, tau=0.5,
                 class_weights=None):
        super().__init__()
        self.register_buffer("P", torch.as_tensor(P_train, dtype=torch.float32))
        K = self.P.shape[1]
        self.register_buffer("M", margin * torch.cdist(self.P, self.P) ** 2 / K / tau)
        self.w_attr, self.w_align, self.w_rank, self.tau = w_attr, w_align, w_rank, tau
        cw = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32)
        self.register_buffer("cw", cw if cw is not None else torch.ones(self.P.shape[0]))

    def forward(self, a_pred, y, a_true=None, a_mask=None):
        s = prototype_scores(a_pred, self.P, self.tau)
        w = self.cw[y]
        parts = {}
        # --- attribute loss (instance level; falls back to class prototype as soft target)
        target = self.P[y] if a_true is None else torch.where(a_mask, a_true, self.P[y])
        bce = F.binary_cross_entropy(a_pred.clamp(1e-6, 1 - 1e-6), target, reduction="none")
        parts["attr"] = (bce.mean(1) * w).sum() / w.sum()
        # --- prototype alignment loss
        parts["align"] = (F.cross_entropy(s, y, reduction="none") * w).sum() / w.sum()
        # --- semantic-margin ranking loss
        s_true = s.gather(1, y[:, None])
        hinge = F.relu(self.M[y] + s - s_true)
        hinge = hinge.masked_fill(F.one_hot(y, s.shape[1]).bool(), 0.0)
        parts["rank"] = (hinge.sum(1) * w).sum() / w.sum()
        total = (self.w_attr * parts["attr"] + self.w_align * parts["align"]
                 + self.w_rank * parts["rank"])
        return total, {k: float(v.detach()) for k, v in parts.items()}


# =====================================================================================
# 5. CSPA-ZSL MODEL  (Tasks 9-10)
# =====================================================================================
@dataclass
class CSPAConfig:
    hidden: tuple = (128, 64)
    dropout: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-3
    epochs: int = 300
    batch_size: int = 64
    patience: int = 30
    tau: float = 0.5
    margin: float = 1.0
    w_attr: float = 1.0
    w_align: float = 1.0
    w_rank: float = 1.0
    use_unseen_negatives: bool = True
    use_instance_attributes: bool = True
    use_measured_imaging: bool = True     # imaging attributes computed from W-scores, not learned
    linear_skip: bool = True
    attr_threshold: float = -1.5
    attr_softness: float = 0.5
    class_balanced: bool = True
    target_false_novelty: float = 0.05   # calibration: max % of seen val predicted as unseen
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class CSPAZSL:
    """Usage:
        model = CSPAZSL(seen=["CN","AD"], unseen=["bvFTD"], cfg=CSPAConfig())
        model.fit(X_tr, y_tr, A_tr, X_val, y_val, A_val)   # y = class NAMES, seen only
        model.calibrate(X_val, y_val)                       # sets gamma (seen data only)
        y_pred = model.predict(X_test)                      # any of seen + unseen
    """

    def __init__(self, seen, unseen, cfg: CSPAConfig = None, prototypes: np.ndarray = None,
                 attributes=None, measured_groups: dict = None):
        """measured_groups: {attribute_name: [column indices of X]} - attributes that are a fixed
        function of the input (mean W-score of a region group -> soft atrophy probability)."""
        self.cfg = cfg or CSPAConfig()
        self.measured_groups = {k: list(map(int, v)) for k, v in (measured_groups or {}).items() if v}
        self.seen, self.unseen = list(seen), list(unseen)
        self.classes = self.seen + self.unseen
        self.attributes = list(attributes or ATTRIBUTES)
        self.P = (attribute_matrix(self.classes, self.attributes) if prototypes is None
                  else np.asarray(prototypes, dtype=np.float32))
        self.gamma = 0.0
        self.scaler = StandardScaler()
        self.history = []

    # -------------------------------------------------------------------------------
    def _t(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.cfg.device)

    def _measured(self, X_raw):
        """Returns (values n x K, mask K) for the measured attributes (zeros where not measured)."""
        K = len(self.attributes)
        vals = np.zeros((len(X_raw), K), np.float32); mask = np.zeros(K, bool)
        if self.cfg.use_measured_imaging:
            for a, cols in self.measured_groups.items():
                k = self.attributes.index(a)
                wg = np.asarray(X_raw, np.float32)[:, cols].mean(1)
                vals[:, k] = 1 / (1 + np.exp(-(self.cfg.attr_threshold - wg) / self.cfg.attr_softness))
                mask[k] = True
        return self._t(vals), torch.as_tensor(mask, device=self.cfg.device)

    def _forward(self, Xs, Mv, Mm):
        a = self.net(Xs)
        return torch.where(Mm[None, :], Mv, a)

    def _prep_attr(self, A, n):
        if A is None or not self.cfg.use_instance_attributes:
            return None, None
        A = np.asarray(A, dtype=np.float32)
        mask = ~np.isnan(A)
        return self._t(np.nan_to_num(A)), torch.as_tensor(mask, device=self.cfg.device)

    def fit(self, X, y, A=None, X_val=None, y_val=None, A_val=None, verbose=True):
        cfg = self.cfg
        torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
        X_raw = np.asarray(X, dtype=np.float32)
        X = self.scaler.fit_transform(X_raw)
        Mtr, Mmask = self._measured(X_raw)
        yi = np.array([self.classes.index(c) for c in y])
        assert all(c in self.seen for c in set(y)), "Training labels must be SEEN classes only!"
        n_train_cls = len(self.classes) if cfg.use_unseen_negatives else len(self.seen)
        P_train = self.P[:n_train_cls]
        counts = np.bincount(yi, minlength=n_train_cls).astype(float)
        cw = np.where(counts > 0, counts.sum() / (len(self.seen) * np.maximum(counts, 1)), 0.0)
        if not cfg.class_balanced:
            cw = (counts > 0).astype(float)

        self.net = ProjectionNet(X.shape[1], len(self.attributes), cfg.hidden, cfg.dropout,
                                 cfg.linear_skip).to(cfg.device)
        self.loss_fn = CSPALoss(P_train, cfg.w_attr, cfg.w_align, cfg.w_rank, cfg.margin, cfg.tau,
                                cw).to(cfg.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        Xt, yt = self._t(X), torch.as_tensor(yi, device=cfg.device)
        At, Mt = self._prep_attr(A, len(X))
        if X_val is not None:
            Xv = self._t(self.scaler.transform(np.asarray(X_val, dtype=np.float32)))
            Mval, _ = self._measured(X_val)
            yv = torch.as_tensor([self.classes.index(c) for c in y_val], device=cfg.device)
            Av, Mv = self._prep_attr(A_val, len(X_val))

        best, best_state, bad = np.inf, None, 0
        n = len(Xt)
        for ep in range(cfg.epochs):
            self.net.train()
            perm = torch.randperm(n, device=cfg.device)
            tot, parts_sum = 0.0, {"attr": 0, "align": 0, "rank": 0}
            for i in range(0, n, cfg.batch_size):
                b = perm[i:i + cfg.batch_size]
                a_pred = self._forward(Xt[b], Mtr[b], Mmask)
                loss, parts = self.loss_fn(a_pred, yt[b],
                                           None if At is None else At[b],
                                           None if Mt is None else Mt[b])
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss.detach()) * len(b)
                for k in parts: parts_sum[k] += parts[k] * len(b)
            rec = {"epoch": ep + 1, "train_loss": tot / n, **{f"train_{k}": v / n for k, v in parts_sum.items()}}
            if X_val is not None:
                self.net.eval()
                with torch.no_grad():
                    vl, vparts = self.loss_fn(self._forward(Xv, Mval, Mmask), yv, Av, Mv)
                rec.update({"val_loss": float(vl), **{f"val_{k}": v for k, v in vparts.items()}})
                if float(vl) < best - 1e-4:
                    best, best_state, bad = float(vl), copy.deepcopy(self.net.state_dict()), 0
                else:
                    bad += 1
            self.history.append(rec)
            if verbose and (ep % 25 == 0 or ep == cfg.epochs - 1):
                msg = f"epoch {ep+1:3d} | train {rec['train_loss']:.4f}"
                if X_val is not None: msg += f" | val {rec['val_loss']:.4f}"
                print(msg)
            if X_val is not None and bad >= cfg.patience:
                if verbose: print(f"early stop at epoch {ep+1} (best val {best:.4f})")
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    # -------------------------------------------------------------------------------
    def predict_attributes(self, X) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            Xs = self._t(self.scaler.transform(np.asarray(X, dtype=np.float32)))
            Mv, Mm = self._measured(X)
            return self._forward(Xs, Mv, Mm).cpu().numpy()

    def scores(self, X, calibrated=True) -> np.ndarray:
        a = torch.as_tensor(self.predict_attributes(X))
        s = prototype_scores(a, torch.as_tensor(self.P), self.cfg.tau).numpy()
        if calibrated and self.unseen:
            s[:, len(self.seen):] += self.gamma
        return s

    def predict_proba(self, X, calibrated=True):
        s = self.scores(X, calibrated)
        e = np.exp(s - s.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def predict(self, X, calibrated=True):
        return np.array(self.classes)[self.scores(X, calibrated).argmax(1)]

    def calibrate(self, X_val, y_val=None, target=None):
        """Calibrated stacking (Chao et al., 2016) tuned WITHOUT unseen data:
        choose the largest gamma such that at most `target` of SEEN validation samples
        are predicted as an unseen class."""
        self.gamma = calibrate_gamma(self.scores(X_val, calibrated=False), len(self.seen),
                                     target if target is not None else self.cfg.target_false_novelty)
        return self.gamma

    # -------------------------------------------------------------------------------
    def save(self, path):
        os.makedirs(path, exist_ok=True)
        torch.save(self.net.state_dict(), os.path.join(path, "projection_net.pt"))
        meta = {"seen": self.seen, "unseen": self.unseen, "attributes": self.attributes,
                "P": self.P.tolist(), "gamma": float(self.gamma), "measured_groups": self.measured_groups, "in_dim": int(self.scaler.n_features_in_),
                "scaler_mean": self.scaler.mean_.tolist(), "scaler_scale": self.scaler.scale_.tolist(),
                "cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self.cfg).items()}}
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, path, device=None):
        with open(os.path.join(path, "meta.json")) as f:
            m = json.load(f)
        c = m["cfg"]; c["hidden"] = tuple(c["hidden"])
        if device: c["device"] = device
        elif not torch.cuda.is_available(): c["device"] = "cpu"
        obj = cls(m["seen"], m["unseen"], CSPAConfig(**c), np.array(m["P"], np.float32), m["attributes"],
                  m.get("measured_groups"))
        obj.gamma = m["gamma"]
        obj.scaler.mean_ = np.array(m["scaler_mean"]); obj.scaler.scale_ = np.array(m["scaler_scale"])
        obj.scaler.n_features_in_ = m["in_dim"]; obj.scaler.var_ = obj.scaler.scale_ ** 2
        obj.net = ProjectionNet(m["in_dim"], len(m["attributes"]), obj.cfg.hidden, obj.cfg.dropout,
                                obj.cfg.linear_skip).to(obj.cfg.device)
        obj.net.load_state_dict(torch.load(os.path.join(path, "projection_net.pt"), map_location=obj.cfg.device))
        return obj


def calibrate_gamma(raw_scores, n_seen, target=0.05):
    """Largest gamma (bonus added to unseen scores) so that <= target of seen samples flip to unseen."""
    if raw_scores.shape[1] == n_seen:
        return 0.0
    margin = raw_scores[:, :n_seen].max(1) - raw_scores[:, n_seen:].max(1)  # >0 -> seen wins
    return float(np.quantile(margin, target))


# =====================================================================================
# 6. ZSL BASELINES  (Task 11)  - all share the same interface:  fit(X, y, A) / scores(X)
# =====================================================================================
class _BaseZSL:
    name = "base"

    def __init__(self, seen, unseen, prototypes=None, attributes=None):
        self.seen, self.unseen = list(seen), list(unseen)
        self.classes = self.seen + self.unseen
        self.attributes = list(attributes or ATTRIBUTES)
        self.P = (attribute_matrix(self.classes, self.attributes) if prototypes is None
                  else np.asarray(prototypes, np.float32))
        self.gamma = 0.0
        self.scaler = StandardScaler()

    def _inst_attr(self, y, A):
        Py = self.P[[self.classes.index(c) for c in y]]
        if A is None:
            return Py
        A = np.asarray(A, dtype=np.float32)
        return np.where(np.isnan(A), Py, A)

    def scores(self, X, calibrated=True):
        s = self._raw(self.scaler.transform(np.asarray(X, np.float32)))
        if calibrated and self.unseen:
            s = s.copy(); s[:, len(self.seen):] += self.gamma
        return s

    def predict(self, X, calibrated=True):
        return np.array(self.classes)[self.scores(X, calibrated).argmax(1)]

    def calibrate(self, X_val, y_val=None, target=0.05):
        self.gamma = calibrate_gamma(self.scores(X_val, False), len(self.seen), target)
        return self.gamma


class DAP(_BaseZSL):
    """Direct Attribute Prediction (Lampert et al., 2009/2014): one probabilistic classifier
    per attribute; class score = sum_k log p(a_k)^P_ck (1-p(a_k))^(1-P_ck)."""
    name = "DAP"

    def fit(self, X, y, A=None):
        X = self.scaler.fit_transform(np.asarray(X, np.float32))
        T = self._inst_attr(y, A)
        self.models = []
        for k in range(T.shape[1]):
            t = (T[:, k] >= 0.5).astype(int)
            if t.min() == t.max():
                self.models.append(float(T[:, k].mean()))
            else:
                self.models.append(LogisticRegression(C=0.5, max_iter=2000,
                                                      class_weight="balanced").fit(X, t))
        return self

    def _raw(self, X):
        p = np.column_stack([np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1]
                             for m in self.models])
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p) @ self.P.T + np.log(1 - p) @ (1 - self.P).T


class ESZSL(_BaseZSL):
    """Embarrassingly Simple ZSL (Romera-Paredes & Torr, 2015), closed form:
    V = (X^T X + g I)^-1 X^T Y S^T (S S^T + l I)^-1 ;  score = x V S."""
    name = "ESZSL"

    def __init__(self, *a, gamma_reg=1.0, lambda_reg=1.0, **k):
        super().__init__(*a, **k); self.g, self.l = gamma_reg, lambda_reg

    def fit(self, X, y, A=None):
        X = self.scaler.fit_transform(np.asarray(X, np.float32))
        S = self.P[: len(self.seen)].T                      # K x Cs
        Y = -np.ones((len(X), len(self.seen)))
        Y[np.arange(len(X)), [self.seen.index(c) for c in y]] = 1
        d, K = X.shape[1], S.shape[0]
        self.V = (np.linalg.inv(X.T @ X + self.g * np.eye(d)) @ X.T @ Y @ S.T
                  @ np.linalg.inv(S @ S.T + self.l * np.eye(K)))
        return self

    def _raw(self, X):
        return X @ self.V @ self.P.T


class SAE(_BaseZSL):
    """Semantic AutoEncoder (Kodirov et al., 2017): solve  S S^T W + lam W X X^T = (1+lam) S X^T
    (Sylvester equation). Prediction in semantic space: a = W x ; score = cosine(a, P_c)."""
    name = "SAE"

    def __init__(self, *a, lam=1.0, **k):
        super().__init__(*a, **k); self.lam = lam

    def fit(self, X, y, A=None):
        X = self.scaler.fit_transform(np.asarray(X, np.float32)).T     # d x n
        S = self._inst_attr(y, A).T                                     # K x n
        self.W = solve_sylvester(S @ S.T, self.lam * X @ X.T, (1 + self.lam) * S @ X.T)
        return self

    def _raw(self, X):
        a = X @ self.W.T
        a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
        P = self.P / (np.linalg.norm(self.P, axis=1, keepdims=True) + 1e-8)
        return a @ P.T


class ALE(_BaseZSL):
    """Attribute Label Embedding (Akata et al., 2016) / DeViSE-style bilinear compatibility
    F(x,c) = x^T W P_c trained with a ranking hinge loss (no projection network, no
    instance attributes, no semantic margin) - the closest 'classic' relative of CSPA-ZSL."""
    name = "ALE"

    def __init__(self, *a, epochs=200, lr=1e-2, wd=1e-3, seed=42, **k):
        super().__init__(*a, **k); self.epochs, self.lr, self.wd, self.seed = epochs, lr, wd, seed

    def fit(self, X, y, A=None):
        torch.manual_seed(self.seed)
        X = torch.as_tensor(self.scaler.fit_transform(np.asarray(X, np.float32)))
        yi = torch.as_tensor([self.seen.index(c) for c in y])
        Ps = torch.as_tensor(self.P[: len(self.seen)])
        W = torch.zeros(X.shape[1], Ps.shape[1], requires_grad=True)
        opt = torch.optim.Adam([W], lr=self.lr, weight_decay=self.wd)
        for _ in range(self.epochs):
            s = X @ W @ Ps.T
            st = s.gather(1, yi[:, None])
            loss = F.relu(1.0 + s - st).masked_fill(F.one_hot(yi, s.shape[1]).bool(), 0).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        self.W = W.detach().numpy()
        return self

    def _raw(self, X):
        return X @ self.W @ self.P.T


class MeasuredOnly(_BaseZSL):
    """Reference rule with NO learning: compare only the measured imaging attributes
    (W-score atrophy) with the imaging part of each prototype. Shows what the learned
    clinical attributes add on top of simple atrophy thresholds."""
    name = "MeasuredOnly"

    def __init__(self, *a, measured_groups=None, threshold=-1.5, softness=0.5, tau=0.5, **k):
        super().__init__(*a, **k)
        self.mg, self.thr, self.soft, self.tau = measured_groups or {}, threshold, softness, tau

    def fit(self, X, y, A=None):
        self.scaler.fit(np.asarray(X, np.float32)); self.scaler.mean_[:] = 0; self.scaler.scale_[:] = 1
        return self

    def _raw(self, X):
        ks = [self.attributes.index(a) for a in self.mg]
        a = np.column_stack([1 / (1 + np.exp(-(self.thr - X[:, c].mean(1)) / self.soft)) for c in self.mg.values()])
        d2 = ((a[:, None, :] - self.P[None][:, :, ks]) ** 2).sum(-1)
        return -d2 / (len(ks) * self.tau)


BASELINES = {"DAP": DAP, "ESZSL": ESZSL, "SAE": SAE, "ALE": ALE, "MeasuredOnly": MeasuredOnly}


# =====================================================================================
# 7. METRICS  (Task 11)
# =====================================================================================
def gzsl_report(y_true, y_pred, classes, seen, unseen, scores=None) -> dict:
    """Accuracy, macro precision / recall / F1, per-class accuracy, seen accuracy S,
    unseen accuracy U, harmonic mean H = 2SU/(S+U) (Xian et al., 2018), confusion matrix,
    and novelty AUROC (unseen-vs-seen, from scores)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    present = [c for c in classes if c in set(y_true)]
    per_cls = {c: float((y_pred[y_true == c] == c).mean()) for c in present}
    S = np.mean([per_cls[c] for c in seen if c in per_cls]) if any(c in per_cls for c in seen) else np.nan
    U = np.mean([per_cls[c] for c in unseen if c in per_cls]) if any(c in per_cls for c in unseen) else np.nan
    H = 2 * S * U / (S + U) if (S + U) > 0 else 0.0
    rep = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": float(np.mean(list(per_cls.values()))),
        "macro_precision": precision_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
        "acc_seen_S": float(S), "acc_unseen_U": float(U), "harmonic_H": float(H),
        **{f"acc_{c}": v for c, v in per_cls.items()},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes),
    }
    if scores is not None and unseen and any(c in set(y_true) for c in unseen):
        n_seen = len(seen)
        nov = scores[:, n_seen:].max(1) - scores[:, :n_seen].max(1)
        is_unseen = np.isin(y_true, unseen).astype(int)
        rep["novelty_auroc"] = roc_auc_score(is_unseen, nov)
        # unseen-vs-CN only (clinically: can we tell bvFTD from healthy?)
        if "CN" in seen:
            m = np.isin(y_true, unseen + ["CN"])
            rep["auroc_unseen_vs_CN"] = roc_auc_score(is_unseen[m], nov[m])
    return rep


def seen_unseen_curve(raw_scores, y_true, classes, seen, unseen, n=200):
    """Sweep the calibration bonus gamma and record (seen acc S, unseen acc U).
    AUSUC = area under this curve (Chao et al., 2016) - a calibration-free GZSL metric."""
    y_true = np.asarray(y_true); ns = len(seen)
    margin = raw_scores[:, :ns].max(1) - raw_scores[:, ns:].max(1)
    gammas = np.concatenate([[-1e9], np.quantile(margin, np.linspace(0, 1, n)), [1e9]])
    Ss, Us = [], []
    for g in gammas:
        s = raw_scores.copy(); s[:, ns:] += g
        p = np.array(classes)[s.argmax(1)]
        Ss.append(np.mean([(p[y_true == c] == c).mean() for c in seen if (y_true == c).any()]))
        Us.append(np.mean([(p[y_true == c] == c).mean() for c in unseen if (y_true == c).any()]))
    Ss, Us = np.array(Ss), np.array(Us)
    o = np.argsort(Us)
    return Ss[o], Us[o], float(np.trapezoid(Ss[o], Us[o]) if hasattr(np, "trapezoid") else np.trapz(Ss[o], Us[o]))


def summarize_runs(reports: list, keys=None) -> pd.DataFrame:
    """Mean +- std over seeds for the scalar metrics."""
    keys = keys or [k for k, v in reports[0].items() if np.isscalar(v)]
    df = pd.DataFrame([{k: r.get(k, np.nan) for k in keys} for r in reports])
    return pd.DataFrame({"mean": df.mean(), "std": df.std()})


def fmt_mean_std(summary: pd.DataFrame, digits=3) -> pd.Series:
    return summary.apply(lambda r: f"{r['mean']:.{digits}f} ± {r['std']:.{digits}f}", axis=1)


# =====================================================================================
# 8. PLOT HELPERS
# =====================================================================================
def plot_attribute_matrix(classes=("CN", "AD", "bvFTD"), ax=None, title="Clinical semantic attribute matrix"):
    import matplotlib.pyplot as plt, seaborn as sns
    ax = ax or plt.subplots(figsize=(6, 6))[1]
    sns.heatmap(attribute_table(classes), annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax, cbar=False)
    ax.set_title(title, fontweight="bold"); return ax


def plot_confusion(cm, classes, ax=None, title="Confusion matrix"):
    import matplotlib.pyplot as plt, seaborn as sns
    ax = ax or plt.subplots(figsize=(4.5, 4))[1]
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontweight="bold"); return ax


def plot_predicted_profiles(A_pred, y_true, classes, attributes=None, ax=None, title="Mean predicted attributes vs prototypes"):
    """Heatmap: rows = attributes; columns = (class prototype, mean predicted) for each class."""
    import matplotlib.pyplot as plt, seaborn as sns
    attributes = attributes or ATTRIBUTES
    cols, data = [], []
    for c in classes:
        if c not in set(y_true):
            continue
        cols += [f"{c}\nprototype", f"{c}\npredicted"]
        data += [attribute_matrix([c], attributes)[0], A_pred[np.asarray(y_true) == c].mean(0)]
    ax = ax or plt.subplots(figsize=(1.3 * len(cols) + 2, 6))[1]
    sns.heatmap(pd.DataFrame(np.array(data).T, index=attributes, columns=cols), annot=True, fmt=".2f",
                cmap="RdYlBu_r", vmin=0, vmax=1, ax=ax, cbar=False)
    ax.set_title(title, fontweight="bold"); return ax


def plot_history(history, ax=None):
    import matplotlib.pyplot as plt
    h = pd.DataFrame(history)
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    for c in [c for c in h.columns if c != "epoch"]:
        ax.plot(h["epoch"], h[c], label=c, lw=1.5, ls="-" if c.startswith("train") else "--")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.legend(fontsize=7); ax.set_title("Loss behaviour", fontweight="bold")
    return ax


# =====================================================================================
# 9. SYNTHETIC DEMO DATA  (lets you run every cell before the real data arrives)
# =====================================================================================
DEMO_REGIONS = (
    ["left hippocampus", "right hippocampus", "left amygdala", "right amygdala",
     "left lateral ventricle", "right lateral ventricle", "left thalamus", "right thalamus",
     "left putamen", "right putamen", "left caudate", "right caudate"]
    + [f"ctx-{h}-{r}" for h in ("lh", "rh") for r in
       ["entorhinal", "parahippocampal", "superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal",
        "parsopercularis", "parstriangularis", "parsorbitalis", "lateralorbitofrontal", "medialorbitofrontal",
        "frontalpole", "temporalpole", "inferiortemporal", "middletemporal", "superiortemporal", "fusiform",
        "insula", "rostralanteriorcingulate", "caudalanteriorcingulate", "posteriorcingulate",
        "isthmuscingulate", "precuneus", "inferiorparietal", "superiorparietal", "supramarginal",
        "lateraloccipital", "lingual", "precentral", "postcentral"]])


def _demo_atrophy(region, dx):
    r = region.lower()
    eff = {"AD": {"hippocampus": .20, "amygdala": .15, "entorhinal": .18, "parahippocampal": .12, "precuneus": .08,
                  "posteriorcingulate": .07, "inferiorparietal": .08, "isthmuscingulate": .07, "middletemporal": .07,
                  "inferiortemporal": .07, "fusiform": .05, "temporalpole": .05, "ventricle": -.30},
           "bvFTD": {"superiorfrontal": .14, "rostralmiddlefrontal": .12, "caudalmiddlefrontal": .08, "orbitofrontal": .16,
                     "frontalpole": .12, "pars": .10, "insula": .16, "anteriorcingulate": .17, "temporalpole": .14,
                     "inferiortemporal": .07, "middletemporal": .06, "amygdala": .10, "hippocampus": .07,
                     "caudate": .07, "ventricle": -.30}}
    for k, v in eff.get(dx, {}).items():
        if k in r:
            return v
    return 0.0


def make_demo_mri_dataset(seed=0, n=None) -> pd.DataFrame:
    """Synthetic table in exactly the format produced by the data-preparation notebook:
    subject_id, site, diagnosis, age, sex_male, icv, <region volumes...>, attr_<clinical...>"""
    rng = np.random.default_rng(seed)
    n = n or {("OASIS3", "CN"): 400, ("OASIS3", "AD"): 220, ("NIFD", "CN"): 120, ("NIFD", "bvFTD"): 70}
    base = {r: rng.uniform(1500, 12000) for r in DEMO_REGIONS}
    site_gain = {"OASIS3": {r: 1.0 for r in DEMO_REGIONS},
                 "NIFD": {r: rng.uniform(0.9, 1.1) for r in DEMO_REGIONS}}   # scanner effect
    rows, sid = [], 0
    for (site, dx), cnt in n.items():
        for _ in range(cnt):
            sid += 1
            age = rng.normal(73 if dx == "AD" else 62 if dx == "bvFTD" else 68, 7)
            male = int(rng.random() < (0.65 if dx == "bvFTD" else 0.45))
            icv = rng.normal(1.55e6 if male else 1.38e6, 0.1e6)
            sev = rng.uniform(0.5, 1.5) if dx != "CN" else 0.0
            row = {"subject_id": f"{site}_{sid:04d}", "site": site, "diagnosis": dx, "age": age,
                   "sex_male": male, "icv": icv}
            for r in DEMO_REGIONS:
                v = base[r] * (icv / 1.45e6) * (1 - 0.004 * (age - 68)) * site_gain[site][r]
                v *= (1 - sev * _demo_atrophy(r, dx)) * rng.normal(1, 0.06)
                row[r] = v
            P = PROTOTYPES[dx]
            for a, p in zip(CLINICAL_ATTRS, P[:8]):
                val = float(rng.random() < min(0.98, p * (0.7 + 0.3 * sev) if dx != "CN" else p))
                row[f"attr_{a}"] = val if rng.random() > 0.1 else np.nan       # 10% missing
            rows.append(row)
    return pd.DataFrame(rows)


def make_demo_speech_dataset(seed=0, dim=1152) -> pd.DataFrame:
    """Synthetic speech embeddings (e.g. DistilHuBERT 768 + MiniLM 384 = 1152 dims)."""
    rng = np.random.default_rng(seed)
    n = {"CN": 79, "AD": 87, "MCI": 40}
    W = rng.normal(0, 1, (len(ATTRIBUTES), dim)) / np.sqrt(len(ATTRIBUTES))
    rows = []
    for dx, cnt in n.items():
        for i in range(cnt):
            a = np.clip(np.array(PROTOTYPES[dx]) + rng.normal(0, 0.2, len(ATTRIBUTES)), 0, 1)
            emb = a @ W + rng.normal(0, 1.0, dim)
            rows.append({"speaker_id": f"{dx}_{i:03d}", "diagnosis": dx, "embedding": emb.astype(np.float32)})
    return pd.DataFrame(rows)


# =====================================================================================
# 10. EXPERIMENT PROTOCOL HELPERS (used by the notebooks)
# =====================================================================================
META_COLS = {"subject_id", "site", "diagnosis", "age", "sex_male", "icv", "dx_note", "scan_id"}


def region_columns(df):
    return [c for c in df.columns if c not in META_COLS and not c.startswith("attr_")]


def make_mri_split(df, seen, unseen, seed=0, test_size=0.2, val_size=0.2, train_site="OASIS3",
                   ref_fraction=0.5):
    """Patient-level split (one row = one patient).
    train/val/test : seen-class patients of the training site (stratified)
    nifd_ref       : half of the OTHER sites' CN - used ONLY to fit the W-score model
    test           : + other half of other-site CN + ALL unseen-class patients
    """
    from sklearn.model_selection import train_test_split
    split = pd.Series("unused", index=df.index)
    src = df[(df.site == train_site) & df.diagnosis.isin(seen)]
    tr, te = train_test_split(src.index, test_size=test_size, stratify=src.diagnosis, random_state=seed)
    tr, va = train_test_split(tr, test_size=val_size / (1 - test_size), stratify=src.loc[tr, "diagnosis"],
                              random_state=seed)
    split[tr], split[va], split[te] = "train", "val", "test"
    for site in df.site.unique():
        if site == train_site:
            continue
        cn = df[(df.site == site) & (df.diagnosis == "CN")].index
        if len(cn) >= 4:
            ref, tst = train_test_split(cn, train_size=ref_fraction, random_state=seed)
            split[ref], split[tst] = "site_ref", "test"
        other_seen = df[(df.site == site) & df.diagnosis.isin([c for c in seen if c != "CN"])].index
        split[other_seen] = "test"
    split[df.diagnosis.isin(unseen)] = "test"
    return split


def prepare_mri_features(df, split, harmonize=True, attr_threshold=-1.5):
    """Returns X (W-scored regions), A (instance attributes, NaN = unknown), region names."""
    regions = region_columns(df)
    cov = [c for c in ("age", "sex_male", "icv") if c in df.columns and df[c].notna().all()]
    ref = split.isin(["train", "site_ref"]) & (df.diagnosis == "CN")
    dw = wscore_harmonize(df, regions, ref_mask=ref.values, covariates=cov)
    img = imaging_attributes(dw, regions, threshold=attr_threshold)
    if harmonize:
        Xdf = dw[regions]
    else:  # ablation: plain z-score using training statistics only (no site correction)
        mu, sd = df.loc[split == "train", regions].mean(), df.loc[split == "train", regions].std() + 1e-8
        Xdf = (df[regions] - mu) / sd
    clin = pd.DataFrame({a: df[f"attr_{a}"] if f"attr_{a}" in df.columns else np.nan for a in CLINICAL_ATTRS},
                        index=df.index)
    A = pd.concat([clin, img], axis=1)[ATTRIBUTES]
    return Xdf.values.astype(np.float32), A.values.astype(np.float32), regions


def measured_groups_for(regions):
    """{imaging attribute: column indices} for the regions present in the data."""
    return {a: sorted({regions.index(c) for k in keys for c in find_region_columns(regions, k)})
            for a, keys in REGION_GROUPS.items()}


def run_mri_experiment(df, seen, unseen, seed=0, model="CSPA", cfg_kw=None, harmonize=True,
                       prototypes=None, return_model=False):
    split = make_mri_split(df, seen, unseen, seed=seed)
    X, A, regions = prepare_mri_features(df, split, harmonize=harmonize)
    y = df.diagnosis.values
    tr, va, te = (split == "train").values, (split == "val").values, (split == "test").values
    if model == "CSPA":
        m = CSPAZSL(seen, unseen, CSPAConfig(seed=seed, **(cfg_kw or {})), prototypes=prototypes,
                    measured_groups=measured_groups_for(regions) if harmonize else None)
        m.fit(X[tr], y[tr], A[tr], X[va], y[va], A[va], verbose=False)
    else:
        extra = {"measured_groups": measured_groups_for(regions)} if model == "MeasuredOnly" else {}
        m = BASELINES[model](seen, unseen, prototypes=prototypes, **extra).fit(X[tr], y[tr], A[tr])
    m.calibrate(X[va], y[va])
    raw = m.scores(X[te], calibrated=False)
    s = m.scores(X[te]); p = np.array(m.classes)[s.argmax(1)]
    rep = gzsl_report(y[te], p, m.classes, seen, unseen, s)
    rep["AUSUC"] = seen_unseen_curve(raw, y[te], m.classes, seen, unseen)[2]
    if return_model:
        return rep, m, dict(X=X, A=A, y=y, split=split, test_idx=np.where(te)[0], pred=p, scores=s, raw=raw)
    return rep
