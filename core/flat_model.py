"""Shared inference and export primitives matching `rust/src/model.rs` bit-for-bit.

Provides signed FNV-1a feature hashing, quantized i8 linear scoring, 12-byte
FlatNode tree flattening/packing/evaluation, Platt calibration, and Mondrian
class-conditional conformal thresholds for all models in `hoard-ai-triage`.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import lightgbm as lgb
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression


# ---- fnv-1a hashing

def fnv1a_32(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def signed_hash_tokens(tokens: Iterable[str], num_buckets: int) -> Dict[int, float]:
    """L2-normalized signed FNV-1a hashing identical to `rust/src/features.rs`."""
    counts: Dict[int, float] = {}
    for tok in tokens:
        h = fnv1a_32(tok.encode("utf-8"))
        idx = h % num_buckets
        sign = 1.0 if ((h >> 31) & 1) == 0 else -1.0
        counts[idx] = counts.get(idx, 0.0) + sign
    if not counts:
        return counts
    norm = math.sqrt(sum(v * v for v in counts.values()))
    if norm > 0.0:
        inv = 1.0 / norm
        for k in list(counts.keys()):
            counts[k] *= inv
    return counts


def char_ngrams(text: str, prefix: str, ns: Sequence[int] = (3, 4)) -> List[str]:
    padded = f"^{text}$"
    out: List[str] = []
    for n in ns:
        if len(padded) < n:
            continue
        for i in range(len(padded) - n + 1):
            out.append(f"{prefix}{padded[i:i + n]}")
    return out


# ---- quantized linear text layer

def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    if isinstance(x, (int, float)):
        if x >= 0.0:
            return 1.0 / (1.0 + math.exp(-x))
        z = math.exp(x)
        return z / (1.0 + z)
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def quantize_linear_weights(w: np.ndarray, b: float) -> Tuple[np.ndarray, float, float]:
    max_abs = float(np.max(np.abs(w))) if w.size else 1.0
    scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
    w_q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return w_q, float(scale), float(b)


def predict_quantized_linear(
    X: csr_matrix,
    w_q: np.ndarray,
    scale: float,
    bias: float,
) -> np.ndarray:
    w_deq = w_q.astype(np.float32) * np.float32(scale)
    logits = X.dot(w_deq) + np.float32(bias)
    return sigmoid(logits).astype(np.float32)


def predict_quantized_linear_sparse(
    sparse_feats: Dict[int, float],
    w_q: np.ndarray,
    scale: float,
    bias: float,
) -> float:
    dot = 0.0
    n = len(w_q)
    for idx, val in sparse_feats.items():
        if idx < n:
            w = float(np.float32(int(w_q[idx])) * np.float32(scale))
            dot += float(val) * w
    return float(sigmoid(dot + float(bias)))


def fit_quantized_text_layer(
    X: csr_matrix,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    c_reg: float = 1.0,
) -> Tuple[np.ndarray, float, float]:
    clf = LogisticRegression(
        max_iter=300,
        solver="lbfgs",
        class_weight="balanced",
    )
    if c_reg != 1.0:
        clf.set_params(C=c_reg)
    clf.fit(X, y, sample_weight=sample_weight)
    return quantize_linear_weights(clf.coef_[0], float(clf.intercept_[0]))


# ---- flat 12-byte decision trees

FlatNode = Tuple[int, int, int, int, float]
NODE_STRUCT = struct.Struct("<BBHHHf")


@dataclass
class FlatEnsemble:
    tree_offsets: List[int]
    nodes: List[FlatNode]

    def predict_one(self, features: Sequence[float]) -> float:
        acc = 0.0
        nodes = self.nodes
        for base in self.tree_offsets:
            idx = 0
            while True:
                feat, flags, left, right, val = nodes[base + idx]
                if feat == 255:
                    acc += val
                    break
                x = float(features[feat])
                if math.isnan(x):
                    idx = left if (flags & 1) else right
                elif x <= val:
                    idx = left
                else:
                    idx = right
        return acc

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros(len(X), dtype=np.float64)
        for i in range(len(X)):
            out[i] = self.predict_one(X[i])
        return out

    def to_bytes(self) -> bytes:
        buf = bytearray()
        for off in self.tree_offsets:
            buf.extend(struct.pack("<I", off))
        for feat, flags, left, right, val in self.nodes:
            buf.extend(NODE_STRUCT.pack(feat, flags, left, right, 0, float(val)))
        return bytes(buf)

    @classmethod
    def from_bytes(
        cls,
        raw: bytes,
        offset: int,
        num_trees: int,
        num_nodes: int,
    ) -> Tuple["FlatEnsemble", int]:
        tree_offsets: List[int] = []
        for _ in range(num_trees):
            (off,) = struct.unpack_from("<I", raw, offset)
            offset += 4
            tree_offsets.append(off)
        nodes: List[FlatNode] = []
        for _ in range(num_nodes):
            feat, flags, left, right, _pad, val = NODE_STRUCT.unpack_from(raw, offset)
            offset += NODE_STRUCT.size
            nodes.append((feat, flags, left, right, val))
        return cls(tree_offsets=tree_offsets, nodes=nodes), offset

    def memory_bytes(self) -> int:
        return len(self.tree_offsets) * 4 + len(self.nodes) * NODE_STRUCT.size


def flatten_lgb_booster(booster: lgb.Booster) -> FlatEnsemble:
    """Flatten a LightGBM booster into cache-friendly 12-byte nodes."""
    dump = booster.dump_model()
    tree_offsets: List[int] = []
    all_nodes: List[FlatNode] = []

    for tree_info in dump["tree_info"]:
        tree_offsets.append(len(all_nodes))
        local_nodes: List[FlatNode] = []

        def _visit(node: dict) -> int:
            idx = len(local_nodes)
            if "leaf_value" in node:
                local_nodes.append((255, 0, 0, 0, float(np.float32(node["leaf_value"]))))
                return idx
            local_nodes.append((0, 0, 0, 0, 0.0))
            if node.get("decision_type", "<=") != "<=":
                raise ValueError(f"unsupported split type: {node.get('decision_type')}")
            feat = int(node["split_feature"])
            if not (0 <= feat < 255):
                raise ValueError(f"feature index out of u8 range: {feat}")
            default_left = 1 if node.get("default_left", True) else 0
            raw_thresh = float(node["threshold"])
            # Clamp LightGBM sentinel thresholds (~1e308) to finite f32 range.
            thresh = float(np.float32(max(-3.4e38, min(3.4e38, raw_thresh))))
            left_idx = _visit(node["left_child"])
            right_idx = _visit(node["right_child"])
            local_nodes[idx] = (feat, default_left, left_idx, right_idx, thresh)
            return idx

        _visit(tree_info["tree_structure"])
        all_nodes.extend(local_nodes)

    return FlatEnsemble(tree_offsets=tree_offsets, nodes=all_nodes)


def flatten_multiclass_lgb(booster: lgb.Booster, num_classes: int) -> List[FlatEnsemble]:
    """Split a multiclass LightGBM booster into one FlatEnsemble per class."""
    dump = booster.dump_model()
    trees = dump["tree_info"]
    per_class: List[List[dict]] = [[] for _ in range(num_classes)]
    for i, t in enumerate(trees):
        per_class[i % num_classes].append(t)

    ensembles: List[FlatEnsemble] = []
    for class_trees in per_class:
        tree_offsets: List[int] = []
        all_nodes: List[FlatNode] = []
        for tree_info in class_trees:
            tree_offsets.append(len(all_nodes))
            local_nodes: List[FlatNode] = []

            def _visit(node: dict) -> int:
                idx = len(local_nodes)
                if "leaf_value" in node:
                    local_nodes.append((255, 0, 0, 0, float(np.float32(node["leaf_value"]))))
                    return idx
                local_nodes.append((0, 0, 0, 0, 0.0))
                feat = int(node["split_feature"])
                default_left = 1 if node.get("default_left", True) else 0
                raw_thresh = float(node["threshold"])
                thresh = float(np.float32(max(-3.4e38, min(3.4e38, raw_thresh))))
                left_idx = _visit(node["left_child"])
                right_idx = _visit(node["right_child"])
                local_nodes[idx] = (feat, default_left, left_idx, right_idx, thresh)
                return idx

            _visit(tree_info["tree_structure"])
            all_nodes.extend(local_nodes)
        ensembles.append(FlatEnsemble(tree_offsets=tree_offsets, nodes=all_nodes))
    return ensembles


# ---- calibration and conformal thresholds

def fit_platt(raw_scores: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    lr = LogisticRegression(max_iter=200)
    lr.fit(raw_scores.reshape(-1, 1), y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def compute_conformal_thresholds(
    probs: np.ndarray,
    y: np.ndarray,
    alpha_fp: float = 0.015,
    alpha_fn: float = 0.025,
    lo_bounds: Tuple[float, float] = (0.04, 0.15),
    hi_bounds: Tuple[float, float] = (0.75, 0.96),
) -> Tuple[float, float]:
    """Mondrian split conformal thresholds for 3-way decisions."""
    neg_probs = np.sort(probs[y == 0])
    pos_probs = np.sort(probs[y == 1])
    n0 = len(neg_probs)
    n1 = len(pos_probs)

    q_hi = min(1.0, math.ceil((n0 + 1) * (1.0 - alpha_fp)) / max(1, n0))
    tau_hi = float(np.quantile(neg_probs, q_hi, method="higher")) if n0 else hi_bounds[0]

    q_lo = max(0.0, math.floor((n1 + 1) * alpha_fn) / max(1, n1))
    tau_lo = float(np.quantile(pos_probs, q_lo, method="lower")) if n1 else lo_bounds[1]

    tau_hi = max(hi_bounds[0], min(hi_bounds[1], tau_hi))
    tau_lo = max(lo_bounds[0], min(lo_bounds[1], tau_lo))
    if tau_lo >= tau_hi:
        tau_lo, tau_hi = 0.20, 0.80
    return tau_lo, tau_hi
