"""Train the two-stage triage stack and export `models/hoard_triage.bin`.

Layer A: signed FNV-1a hashed char n-grams + segment tokens -> quantized i8 linear (8 KB).
Model 1: compact LightGBM over pure route + slug + OS (80 trees, depth 5).
Model 2: compact LightGBM fusing calibrated p_route + catalog + disk features (70 trees, depth 5).

Splits are strictly grouped by game slug, with out-of-fold stacking between stages.
"""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from features import (
    DISK_FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    FULL_FEATURE_NAMES,
    MODEL_BUILD_ID,
    NUM_HASH_BUCKETS,
    ROUTE_FEATURE_NAMES,
    canonicalize_path,
    extract_hashed_text_features,
    extract_route_tabular_features,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("HOARD_AI_DATA_DIR", str(ROOT_DIR / "data")))
MODEL_DIR = Path(os.environ.get("HOARD_AI_MODEL_DIR", str(ROOT_DIR / "models")))


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    if isinstance(x, (int, float)):
        if x >= 0:
            z = math.exp(-x)
            return 1.0 / (1.0 + z)
        z = math.exp(x)
        return z / (1.0 + z)
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def build_hash_matrix(df: pd.DataFrame) -> Tuple[csr_matrix, List[Any]]:
    indptr = [0]
    indices: List[int] = []
    data: List[float] = []
    cps = []
    for raw_p, src in zip(df["raw_path"].tolist(), df["source"].tolist()):
        strip_f = not str(src).startswith("prod_") and not str(src).startswith("real_")
        cp = canonicalize_path(str(raw_p), strip_template_files=strip_f)
        cps.append(cp)
        feats = extract_hashed_text_features(cp)
        for k, v in feats.items():
            indices.append(k)
            data.append(v)
        indptr.append(len(indices))
    X = csr_matrix((np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)), shape=(len(df), NUM_HASH_BUCKETS))
    return X, cps


def quantize_linear_weights(w: np.ndarray, b: float) -> Tuple[np.ndarray, float, float]:
    max_abs = float(np.max(np.abs(w))) if w.size else 1.0
    scale = max_abs / 127.0 if max_abs > 0 else 1.0
    w_q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return w_q, scale, float(b)


def predict_quantized_linear(X: csr_matrix, w_q: np.ndarray, scale: float, bias: float) -> np.ndarray:
    w_deq = w_q.astype(np.float32) * np.float32(scale)
    logits = X.dot(w_deq) + np.float32(bias)
    return sigmoid(logits).astype(np.float32)


def fit_text_model(X: csr_matrix, y: np.ndarray, sample_weight: np.ndarray) -> Tuple[np.ndarray, float, float]:
    clf = LogisticRegression(
        l1_ratio=0.0,
        max_iter=300,
        solver="lbfgs",
        class_weight="balanced",
    )
    clf.fit(X, y, sample_weight=sample_weight)
    return quantize_linear_weights(clf.coef_[0], float(clf.intercept_[0]))


def compute_oof_text_probs(
    X: csr_matrix,
    y: np.ndarray,
    groups: np.ndarray,
    sample_weight: np.ndarray,
    n_splits: int = 5,
) -> np.ndarray:
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.zeros(len(y), dtype=np.float32)
    for tr_idx, va_idx in gkf.split(X, y, groups):
        w_q, sc, b = fit_text_model(X[tr_idx], y[tr_idx], sample_weight[tr_idx])
        oof[va_idx] = predict_quantized_linear(X[va_idx], w_q, sc, b)
    return oof


def build_route_matrix(df: pd.DataFrame, cps: List[Any], p_text: np.ndarray) -> np.ndarray:
    rows = []
    for i, (_, r) in enumerate(df.iterrows()):
        feats = extract_route_tabular_features(
            cp=cps[i],
            p_text=float(p_text[i]),
            os_kind=int(r["os_kind"]),
            slug=str(r["slug"]) if pd.notna(r["slug"]) else None,
            catalog_confidence=float(r["catalog_confidence"]) if pd.notna(r["catalog_confidence"]) else float("nan"),
            is_catalog_exact=float(r["is_catalog_exact"]) if pd.notna(r["is_catalog_exact"]) else float("nan"),
            source_kind=float(r["source_kind"]) if pd.notna(r["source_kind"]) else float("nan"),
            num_candidates=float(r["num_candidates"]) if pd.notna(r["num_candidates"]) else float("nan"),
            candidate_rank=float(r["candidate_rank"]) if pd.notna(r["candidate_rank"]) else float("nan"),
        )
        rows.append(feats)
    return np.asarray(rows, dtype=np.float32)


def fit_platt(raw_scores: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    lr = LogisticRegression(max_iter=200)
    lr.fit(raw_scores.reshape(-1, 1), y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def compute_conformal_thresholds(
    probs: np.ndarray,
    y: np.ndarray,
    alpha_fp: float = 0.025,
    alpha_fn: float = 0.025,
) -> Tuple[float, float]:
    """Class-conditional (Mondrian) split conformal thresholds for 3-way Track / Review / Reject."""
    neg_probs = np.sort(probs[y == 0])
    pos_probs = np.sort(probs[y == 1])

    n0 = len(neg_probs)
    n1 = len(pos_probs)
    # Conformal finite-sample quantile for negatives (false positive bound on TRACK)
    q_hi_level = min(1.0, math.ceil((n0 + 1) * (1.0 - alpha_fp)) / max(1, n0))
    tau_track = float(np.quantile(neg_probs, q_hi_level, method="higher")) if n0 else 0.85

    # Conformal finite-sample quantile for positives (false negative bound on REJECT)
    q_lo_level = max(0.0, math.floor((n1 + 1) * alpha_fn) / max(1, n1))
    tau_reject = float(np.quantile(pos_probs, q_lo_level, method="lower")) if n1 else 0.15

    # Keep sensible conservative bounds (never silently reject high-prob saves, never blindly track borderline ones)
    tau_track = max(0.75, min(0.95, tau_track))
    tau_reject = max(0.04, min(0.22, tau_reject))
    if tau_reject >= tau_track:
        tau_reject = 0.20
        tau_track = 0.80
    return tau_reject, tau_track


def evaluate_three_way(probs: np.ndarray, y: np.ndarray, tau_reject: float, tau_track: float) -> Dict[str, Any]:
    pred_track = probs >= tau_track
    pred_reject = probs <= tau_reject
    pred_review = (~pred_track) & (~pred_reject)

    tp_track = int(np.sum(pred_track & (y == 1)))
    fp_track = int(np.sum(pred_track & (y == 0)))
    tn_reject = int(np.sum(pred_reject & (y == 0)))
    fn_reject = int(np.sum(pred_reject & (y == 1)))

    n = len(y)
    return {
        "n": int(n),
        "roc_auc": round(float(roc_auc_score(y, probs)), 5),
        "pr_auc": round(float(average_precision_score(y, probs)), 5),
        "brier": round(float(brier_score_loss(y, probs)), 5),
        "tau_reject": round(tau_reject, 4),
        "tau_track": round(tau_track, 4),
        "track_pct": round(100.0 * float(np.mean(pred_track)), 2),
        "track_precision": round(100.0 * tp_track / max(1, tp_track + fp_track), 2),
        "track_fp": fp_track,
        "track_tp": tp_track,
        "reject_pct": round(100.0 * float(np.mean(pred_reject)), 2),
        "reject_precision": round(100.0 * tn_reject / max(1, tn_reject + fn_reject), 2),
        "reject_fn": fn_reject,
        "reject_tn": tn_reject,
        "review_pct": round(100.0 * float(np.mean(pred_review)), 2),
        "review_pos": int(np.sum(pred_review & (y == 1))),
        "review_neg": int(np.sum(pred_review & (y == 0))),
    }


def flatten_lgb_booster(booster: lgb.Booster) -> Tuple[List[int], List[Tuple[int, int, int, int, float]]]:
    """Flatten a LightGBM booster into compact 12-byte nodes (feature:u8, flags:u8, left:u16, right:u16, value:f32).

    Node indices `left` and `right` are relative to the start of each tree so each tree can have up to 65535 nodes.
    """
    dump = booster.dump_model()
    tree_offsets: List[int] = []
    all_nodes: List[Tuple[int, int, int, int, float]] = []

    for tree_info in dump["tree_info"]:
        tree_offsets.append(len(all_nodes))
        local_nodes: List[Tuple[int, int, int, int, float]] = []

        def _visit(node: Dict[str, Any]) -> int:
            idx = len(local_nodes)
            if "leaf_value" in node:
                local_nodes.append((255, 0, 0, 0, float(node["leaf_value"])))
                return idx
            # Reserve slot before recursing
            local_nodes.append((0, 0, 0, 0, 0.0))
            assert node.get("decision_type", "<=") == "<=", f"Unsupported decision_type: {node.get('decision_type')}"
            feat = int(node["split_feature"])
            assert 0 <= feat < 255, f"Feature index out of u8 range: {feat}"
            default_left = 1 if node.get("default_left", True) else 0
            raw_thresh = float(node["threshold"])
            # LightGBM can emit ~1e308 as a sentinel split separating all finite values from NaN.
            # Clamp to f32 finite range so packing to f32 preserves exact `x <= thresh` for all finite f32s.
            thresh = max(-3.4e38, min(3.4e38, raw_thresh))
            left_idx = _visit(node["left_child"])
            right_idx = _visit(node["right_child"])
            local_nodes[idx] = (feat, default_left, left_idx, right_idx, thresh)
            return idx

        _visit(tree_info["tree_structure"])
        all_nodes.extend(local_nodes)

    return tree_offsets, all_nodes


def eval_flat_trees_py(
    tree_offsets: List[int],
    all_nodes: List[Tuple[int, int, int, int, float]],
    X: np.ndarray,
) -> np.ndarray:
    """Reference evaluator matching our Rust implementation bit-for-bit."""
    out = np.zeros(len(X), dtype=np.float64)
    for row_i in range(len(X)):
        feats = X[row_i]
        acc = 0.0
        for base in tree_offsets:
            idx = 0
            while True:
                feat, flags, left, right, val = all_nodes[base + idx]
                if feat == 255:
                    acc += val
                    break
                x_v = float(feats[feat])
                if math.isnan(x_v):
                    idx = left if (flags & 1) else right
                elif x_v <= val:
                    idx = left
                else:
                    idx = right
        out[row_i] = acc
    return out


def write_binary_model(
    path: Path,
    w_q: np.ndarray,
    text_scale: float,
    text_bias: float,
    route_platt: Tuple[float, float],
    route_taus: Tuple[float, float],
    full_platt: Tuple[float, float],
    full_taus: Tuple[float, float],
    route_flat: Tuple[List[int], List[Tuple[int, int, int, int, float]]],
    full_flat: Tuple[List[int], List[Tuple[int, int, int, int, float]]],
) -> int:
    r_offs, r_nodes = route_flat
    f_offs, f_nodes = full_flat

    buf = bytearray()
    # Versioned header ready for runtime model downloads from a public repo:
    #   magic(4s) format_version(I) schema_version(I) build_id(I)
    #   route_feat_cnt(H) full_feat_cnt(H) num_buckets(I)
    #   text_scale(f) text_bias(f)
    #   route_a(f) route_b(f) route_tau_rej(f) route_tau_trk(f)
    #   full_a(f) full_b(f) full_tau_rej(f) full_tau_trk(f)
    #   r_trees(I) r_nodes(I) f_trees(I) f_nodes(I)
    buf += struct.pack(
        "<4sIIIHHIffffffffffIIII",
        b"HTRG",
        1,
        FEATURE_SCHEMA_VERSION,
        MODEL_BUILD_ID,
        len(ROUTE_FEATURE_NAMES),
        len(FULL_FEATURE_NAMES),
        len(w_q),
        float(text_scale),
        float(text_bias),
        float(route_platt[0]),
        float(route_platt[1]),
        float(route_taus[0]),
        float(route_taus[1]),
        float(full_platt[0]),
        float(full_platt[1]),
        float(full_taus[0]),
        float(full_taus[1]),
        len(r_offs),
        len(r_nodes),
        len(f_offs),
        len(f_nodes),
    )
    buf += w_q.astype("<i1").tobytes()
    for o in r_offs:
        buf += struct.pack("<I", o)
    for feat, flags, left, right, val in r_nodes:
        buf += struct.pack("<BBHHHf", feat, flags, left, right, 0, float(val))
    for o in f_offs:
        buf += struct.pack("<I", o)
    for feat, flags, left, right, val in f_nodes:
        buf += struct.pack("<BBHHHf", feat, flags, left, right, 0, float(val))

    path.write_bytes(bytes(buf))
    return len(buf)


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("1/6 Loading datasets...")
    df_route = pd.read_parquet(DATA_DIR / "route_dataset.parquet")
    df_disk = pd.read_parquet(DATA_DIR / "disk_dataset.parquet")

    # Strict Group split by `slug` so zero games leak between Train / Calibration / Test
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_idx, tmp_idx = next(gss1.split(df_route, df_route["label"], df_route["slug"]))
    df_tr = df_route.iloc[tr_idx].reset_index(drop=True)
    df_tmp = df_route.iloc[tmp_idx].reset_index(drop=True)

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=43)
    ca_idx, te_idx = next(gss2.split(df_tmp, df_tmp["label"], df_tmp["slug"]))
    df_ca = df_tmp.iloc[ca_idx].reset_index(drop=True)
    df_te = df_tmp.iloc[te_idx].reset_index(drop=True)

    tr_slugs = set(df_tr["slug"])
    ca_slugs = set(df_ca["slug"])
    te_slugs = set(df_te["slug"])
    assert tr_slugs.isdisjoint(ca_slugs) and tr_slugs.isdisjoint(te_slugs) and ca_slugs.isdisjoint(te_slugs)
    print(f"    Route split (zero slug overlap): train={len(df_tr)}, calib={len(df_ca)}, test={len(df_te)}")

    print("2/6 Training Layer A (FNV-1a Hashed Char N-grams + Segment Tokens -> Quantized Linear, 8 KB)...")
    X_hash_tr, cps_tr = build_hash_matrix(df_tr)
    X_hash_ca, cps_ca = build_hash_matrix(df_ca)
    X_hash_te, cps_te = build_hash_matrix(df_te)

    y_tr = df_tr["label"].to_numpy(dtype=np.int32)
    y_ca = df_ca["label"].to_numpy(dtype=np.int32)
    y_te = df_te["label"].to_numpy(dtype=np.int32)
    w_tr = df_tr["weight"].to_numpy(dtype=np.float32)

    p_text_tr_oof = compute_oof_text_probs(X_hash_tr, y_tr, df_tr["slug"].to_numpy(), w_tr, n_splits=5)
    w_q, text_scale, text_bias = fit_text_model(X_hash_tr, y_tr, w_tr)
    p_text_ca = predict_quantized_linear(X_hash_ca, w_q, text_scale, text_bias)
    p_text_te = predict_quantized_linear(X_hash_te, w_q, text_scale, text_bias)
    print(f"    Layer A standalone Test ROC-AUC: {roc_auc_score(y_te, p_text_te):.5f} | PR-AUC: {average_precision_score(y_te, p_text_te):.5f}")

    # Model 1 is strictly pure route + slug + OS (columns 0..24); catalog_confidence / is_catalog_exact
    # belong to Model 2 where both positives and hard negatives carry balanced Low/Medium/High values.
    def _build_pure_route_matrix(df: pd.DataFrame, cps: List[Any], p_text: np.ndarray) -> np.ndarray:
        X_full_r = build_route_matrix(df, cps, p_text)
        X_full_r[:, 24:29] = np.nan
        return X_full_r

    print("3/6 Training Model 1 (Compact LightGBM: Pure Route + Slug + OS, 80 trees, depth 5)...")
    X_r_tr = _build_pure_route_matrix(df_tr, cps_tr, p_text_tr_oof)
    X_r_ca = _build_pure_route_matrix(df_ca, cps_ca, p_text_ca)
    X_r_te = _build_pure_route_matrix(df_te, cps_te, p_text_te)

    lgb_route = lgb.LGBMClassifier(
        n_estimators=80,
        max_depth=5,
        num_leaves=24,
        learning_rate=0.08,
        min_child_samples=30,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_route.fit(X_r_tr, y_tr, sample_weight=w_tr)

    raw_r_ca = lgb_route.predict(X_r_ca, raw_score=True)
    raw_r_te = lgb_route.predict(X_r_te, raw_score=True)
    r_platt = fit_platt(raw_r_ca, y_ca)
    p_r_ca = sigmoid(r_platt[0] * raw_r_ca + r_platt[1])
    p_r_te = sigmoid(r_platt[0] * raw_r_te + r_platt[1])
    r_taus = compute_conformal_thresholds(p_r_ca, y_ca, alpha_fp=0.02, alpha_fn=0.01)

    m1_test_all = evaluate_three_way(p_r_te, y_te, r_taus[0], r_taus[1])
    real_mask_te = (df_te["is_real"] == 1).to_numpy()
    m1_test_real = evaluate_three_way(p_r_te[real_mask_te], y_te[real_mask_te], r_taus[0], r_taus[1])
    prod_mask_te = df_te["source"].str.startswith("prod_").to_numpy()
    m1_test_prod = evaluate_three_way(p_r_te[prod_mask_te], y_te[prod_mask_te], r_taus[0], r_taus[1]) if prod_mask_te.sum() > 20 else {}

    print("    Model 1 (Test ALL): ", m1_test_all)
    print("    Model 1 (Test REAL):", m1_test_real)
    print("    Model 1 (Test PROD):", m1_test_prod)

    print("4/6 Training Model 2 (Compact LightGBM: Route + Catalog + Disk, 70 trees, depth 5)...")
    # Align the disk dataset to the same slug split.
    # Any local real_local_linux_neg slugs not in the route split get assigned deterministically.
    extra_slugs = sorted(set(df_disk["slug"]) - tr_slugs - ca_slugs - te_slugs)
    for idx_s, s in enumerate(extra_slugs):
        if idx_s % 10 < 7:
            tr_slugs.add(s)
        elif idx_s % 10 < 8:
            ca_slugs.add(s)
        else:
            te_slugs.add(s)

    df_d_tr = df_disk[df_disk["slug"].isin(tr_slugs)].reset_index(drop=True)
    df_d_ca = df_disk[df_disk["slug"].isin(ca_slugs)].reset_index(drop=True)
    df_d_te = df_disk[df_disk["slug"].isin(te_slugs)].reset_index(drop=True)

    def _build_full_matrix(df_d: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        Xh, cps_d = build_hash_matrix(df_d)
        pt = predict_quantized_linear(Xh, w_q, text_scale, text_bias)
        Xr_with_cat = build_route_matrix(df_d, cps_d, pt)
        Xr_pure = Xr_with_cat.copy()
        Xr_pure[:, 24:29] = np.nan
        raw_r = lgb_route.predict(Xr_pure, raw_score=True)
        pr = sigmoid(r_platt[0] * raw_r + r_platt[1]).astype(np.float32)
        disk_cols = df_d[DISK_FEATURE_NAMES].to_numpy(dtype=np.float32)
        Xf = np.hstack([pr.reshape(-1, 1), Xr_with_cat[:, 1:], disk_cols]).astype(np.float32)
        return Xf, pr

    # Compute out-of-fold pure p_route on df_d_tr so Model 2 sees unseen-game route scores.
    Xh_d_tr, cps_d_tr = build_hash_matrix(df_d_tr)
    pt_d_tr = predict_quantized_linear(Xh_d_tr, w_q, text_scale, text_bias)
    Xr_d_tr = build_route_matrix(df_d_tr, cps_d_tr, pt_d_tr)
    Xr_d_tr_pure = Xr_d_tr.copy()
    Xr_d_tr_pure[:, 24:29] = np.nan

    gkf = GroupKFold(n_splits=5)
    pr_d_tr_oof = np.zeros(len(df_d_tr), dtype=np.float32)
    y_d_tr = df_d_tr["label"].to_numpy(dtype=np.int32)
    w_d_tr = df_d_tr["weight"].to_numpy(dtype=np.float32)
    for f_tr, f_va in gkf.split(Xr_d_tr_pure, y_d_tr, df_d_tr["slug"]):
        sub_m1 = lgb.LGBMClassifier(
            n_estimators=60, max_depth=5, num_leaves=20, learning_rate=0.08,
            min_child_samples=30, subsample=0.85, colsample_bytree=0.85,
            reg_lambda=2.0, class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1,
        )
        sub_m1.fit(Xr_d_tr_pure[f_tr], y_d_tr[f_tr], sample_weight=w_d_tr[f_tr])
        raw_va = sub_m1.predict(Xr_d_tr_pure[f_va], raw_score=True)
        pr_d_tr_oof[f_va] = sigmoid(r_platt[0] * raw_va + r_platt[1])

    X_f_tr = np.hstack([
        pr_d_tr_oof.reshape(-1, 1),
        Xr_d_tr[:, 1:],
        df_d_tr[DISK_FEATURE_NAMES].to_numpy(dtype=np.float32),
    ]).astype(np.float32)

    X_f_ca, _ = _build_full_matrix(df_d_ca)
    X_f_te, _ = _build_full_matrix(df_d_te)
    y_d_ca = df_d_ca["label"].to_numpy(dtype=np.int32)
    y_d_te = df_d_te["label"].to_numpy(dtype=np.int32)

    lgb_full = lgb.LGBMClassifier(
        n_estimators=70,
        max_depth=5,
        num_leaves=24,
        learning_rate=0.08,
        min_child_samples=25,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_full.fit(X_f_tr, y_d_tr, sample_weight=w_d_tr)

    raw_f_ca = lgb_full.predict(X_f_ca, raw_score=True)
    raw_f_te = lgb_full.predict(X_f_te, raw_score=True)
    f_platt = fit_platt(raw_f_ca, y_d_ca)
    p_f_ca = sigmoid(f_platt[0] * raw_f_ca + f_platt[1])
    p_f_te = sigmoid(f_platt[0] * raw_f_te + f_platt[1])
    f_taus = compute_conformal_thresholds(p_f_ca, y_d_ca, alpha_fp=0.015, alpha_fn=0.01)

    m2_test_all = evaluate_three_way(p_f_te, y_d_te, f_taus[0], f_taus[1])
    print("    Model 2 (Test Full):", m2_test_all)

    # Top feature importances
    r_imp = sorted(zip(ROUTE_FEATURE_NAMES, lgb_route.booster_.feature_importance(importance_type="gain").tolist()), key=lambda x: -x[1])[:12]
    f_imp = sorted(zip(FULL_FEATURE_NAMES, lgb_full.booster_.feature_importance(importance_type="gain").tolist()), key=lambda x: -x[1])[:15]

    print("5/6 Flattening trees and verifying Python flat-evaluator parity...")
    r_flat = flatten_lgb_booster(lgb_route.booster_)
    f_flat = flatten_lgb_booster(lgb_full.booster_)

    check_n = min(1000, len(X_r_te))
    flat_r_raw = eval_flat_trees_py(r_flat[0], r_flat[1], X_r_te[:check_n])
    max_diff_r = float(np.max(np.abs(flat_r_raw - raw_r_te[:check_n])))
    check_f = min(1000, len(X_f_te))
    flat_f_raw = eval_flat_trees_py(f_flat[0], f_flat[1], X_f_te[:check_f])
    max_diff_f = float(np.max(np.abs(flat_f_raw - raw_f_te[:check_f])))
    print(f"    Flat-tree parity max|diff|: Model1={max_diff_r:.2e}, Model2={max_diff_f:.2e}")
    assert max_diff_r < 1e-4 and max_diff_f < 1e-4

    print("6/6 Exporting binary model (`models/hoard_triage.bin`) + Rust parity fixtures...")
    bin_path = MODEL_DIR / "hoard_triage.bin"
    size_bytes = write_binary_model(
        bin_path, w_q, text_scale, text_bias,
        r_platt, r_taus, f_platt, f_taus,
        r_flat, f_flat,
    )
    print(f"    Exported {bin_path} ({size_bytes:,} bytes = {size_bytes / 1024:.2f} KB)")

    # Save 200 parity test cases (raw path + slug + os + disk features -> expected p_text, p_route, p_full)
    fixtures = []
    for i in range(min(200, len(df_d_te))):
        row = df_d_te.iloc[i]
        raw_p = str(row["raw_path"])
        src = str(row["source"])
        strip_f = not src.startswith("prod_") and not src.startswith("real_")
        cp = canonicalize_path(raw_p, strip_template_files=strip_f)
        # Re-run exact inference from canonical string (note: Rust parses raw_path directly without strip_template_files
        # unless asked, so feed canonical_str as raw_path in fixture to test the full pipeline identically)
        cp_clean = canonicalize_path(cp.canonical_str)
        feats_h = extract_hashed_text_features(cp_clean)
        w_deq = w_q.astype(np.float32) * np.float32(text_scale)
        logit_t = sum(v * float(w_deq[k]) for k, v in feats_h.items()) + text_bias
        pt_i = float(sigmoid(logit_t))
        xr_i = np.asarray([extract_route_tabular_features(
            cp=cp_clean, p_text=pt_i, os_kind=int(row["os_kind"]),
            slug=str(row["slug"]),
            catalog_confidence=float(row["catalog_confidence"]) if pd.notna(row["catalog_confidence"]) else float("nan"),
            is_catalog_exact=float(row["is_catalog_exact"]) if pd.notna(row["is_catalog_exact"]) else float("nan"),
        )], dtype=np.float32)
        xr_i_pure = xr_i.copy()
        xr_i_pure[:, 24:29] = np.nan
        raw_ri = float(eval_flat_trees_py(r_flat[0], r_flat[1], xr_i_pure)[0])
        pr_i = float(sigmoid(r_platt[0] * raw_ri + r_platt[1]))
        disk_vec = [float(row[c]) for c in DISK_FEATURE_NAMES]
        xf_i = np.asarray([[pr_i] + xr_i[0, 1:].tolist() + disk_vec], dtype=np.float32)
        raw_fi = float(eval_flat_trees_py(f_flat[0], f_flat[1], xf_i)[0])
        pf_i = float(sigmoid(f_platt[0] * raw_fi + f_platt[1]))

        fixtures.append({
            "path": cp.canonical_str,
            "slug": str(row["slug"]),
            "os_kind": int(row["os_kind"]),
            "catalog_confidence": None if pd.isna(row["catalog_confidence"]) else float(row["catalog_confidence"]),
            "is_catalog_exact": None if pd.isna(row["is_catalog_exact"]) else float(row["is_catalog_exact"]),
            "disk": [None if math.isnan(x) else x for x in disk_vec],
            "expected_p_text": pt_i,
            "expected_p_route": pr_i,
            "expected_p_full": pf_i,
        })

    with open(MODEL_DIR / "parity_fixtures.json", "w") as f:
        json.dump(fixtures, f, indent=2)

    report = {
        "model_size_bytes": size_bytes,
        "model_size_kb": round(size_bytes / 1024.0, 2),
        "route_nodes": len(r_flat[1]),
        "full_nodes": len(f_flat[1]),
        "layer_a_test_roc_auc": round(float(roc_auc_score(y_te, p_text_te)), 5),
        "model_1_test_all": m1_test_all,
        "model_1_test_real": m1_test_real,
        "model_1_test_prod": m1_test_prod,
        "model_2_test_full": m2_test_all,
        "top_features_model_1": [(k, round(v, 1)) for k, v in r_imp],
        "top_features_model_2": [(k, round(v, 1)) for k, v in f_imp],
    }
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved metrics to models/metrics.json")


if __name__ == "__main__":
    main()
