"""Retrain the last head of the saves model on real folders, with a layer that reads file names.

The text layer, the route head and the descend head come from a format 2 model
(`train_and_export.py`) and stay as they are. The last head is trained again with one more
input, the mark a small linear layer gives to the names of the folder's files, and the
result is written as format 3, schema 5.

    train_names.py BASE.bin OUT.bin --build 202612302 --data DIR [--rules rules.json]

DIR is private and never committed:

    rows.npz      every row the base model learned from. `F` is 72 columns: 32 of the route,
                  20 of the folder as walked and the same 20 after opening its files. `pr` is
                  the route probability from heads that did not see the row; `y`, `w`, `src`
                  and, for the oldest rows, `detail` say what it is and where it came from.
    folders.npz   real folders: `F`, `pr`, `fold` (the group of machines it belongs to) and
                  `kind`: save, junk, quiet (junk nobody confirmed), above (holds a save's
                  folder and more), near or doubtful. The last two teach nothing.
    folders.json  the files of each, two levels down: [[path, size], ...]
"""
from __future__ import annotations

import argparse
import json
import re
import struct
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression

import names
import rules
from features import NAMES_SCHEMA_VERSION
from model_file import HEADER, HEADER_BYTES, MAX_BYTES, SavesModel

from core.flat_model import flatten_lgb_booster

GROUPS = 6
NAME_PLACES = 4096

# Worth of each source against the base model's own weights. The made-up machines are kept
# low: they taught the head their own habits.
WORTH = {"old_disk": 5.0, "street": 0.3, "sim": 0.3, "answered": 0.0}
MADE_UP = ("street", "sim")
KEEP_MADE_UP = 0.4
# A real folder against the median row that already had an answer.
REAL = 100.0
QUIET = 0.4
OLD_AGAIN = 0.3

# The marks: at most this share of the junk is taken for a save, and at least asked about.
TAKEN = 0.04
ASKED = 0.20
SHOWN = 0.15

# Not a save, but full of save names all the same: a copy, a folder above, another game's.
READS_LIKE_A_SAVE = (
    "synth_wrong_slug",
    "synth_backup_mirror",
    "synth_parent_container",
    "synth_studio_container",
    "synth_unreal_saved",
    "synth_install_dir",
    "prod_repointed_from",
    "prod_tracked_mirror",
    "prod_manual_overridden",
)

# Kept by somebody, but holding only settings or what the launcher leaves behind.
_BARE = re.compile(
    r"(?!.*save)(remotecache\.vdf|steam_autocloud\.vdf|\.yuzu_save_size|containers\.index|"
    r"donotdelete\.txt|desktop\.ini|puid\.txt|user\.gls|"
    r"[^/]*(setting|option|config|prefs|preference)[^/]*)$"
)


def logit(p: float) -> float:
    return np.log(p / (1 - p))


def is_bare(files: List[names.File]) -> bool:
    own = [f[0].lower().rsplit("/", 1)[-1] for f in files if not f[0].endswith("/")]
    return 0 < len(own) <= 3 and all(_BARE.match(n) for n in own)


def head_view(F: np.ndarray, pr: np.ndarray, opened: bool) -> np.ndarray:
    """The 52 inputs of the last head, with or without what opening the files adds."""
    disk = F[:, 52:72] if opened else F[:, 32:52]
    return np.hstack([pr.reshape(-1, 1), F[:, 1:32], disk]).astype(np.float32)


def balance(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    w = w.astype(np.float64).copy()
    yes, no = w[y == 1].sum(), w[y == 0].sum()
    w[y == 1] *= (yes + no) / 2 / yes
    w[y == 0] *= (yes + no) / 2 / no
    return w / w.mean()


class NamesLayer:
    def __init__(self, T, y: np.ndarray, w: np.ndarray):
        fit = LogisticRegression(C=0.3, max_iter=300, class_weight="balanced").fit(T, y, sample_weight=w)
        self.weights, self.scale = names.quantise(fit.coef_[0])
        self.bias = float(fit.intercept_[0])

    def marks(self, T) -> np.ndarray:
        # 32 bits on purpose: the last digit moves where the trees cut, and with it the model.
        return np.asarray(T @ (self.weights * np.float32(self.scale))).ravel() + np.float32(self.bias)


class Rows:
    """What the base model learned from, weighed for this head."""

    def __init__(self, path: Path, seed: int):
        z = np.load(path)
        src, w = z["src"], z["w"].astype(np.float64)
        for name, worth in WORTH.items():
            w[src == name] *= worth
        made_up = np.isin(src, MADE_UP)
        rng = np.random.default_rng(seed)
        use = (w > 0) & ~(made_up & (rng.random(len(w)) > KEEP_MADE_UP))
        w[made_up] /= KEEP_MADE_UP
        answered = z["w"][(src == "answered") & (z["w"] > 0)]
        self.unit = float(np.median(answered) * REAL)
        old = src[use] == "old_disk"
        F, pr, y, w = z["F"][use], z["pr"][use], z["y"][use], w[use]
        X = np.vstack([head_view(F, pr, opened) for opened in (False, True)])
        X = np.hstack([X, np.full((len(X), 1), np.nan, np.float32)])
        y, w, old = np.tile(y, 2), np.tile(w / 2, 2), np.tile(old, 2)
        # The oldest rows again, this time with a mark drawn for the names they never had.
        self.plain = len(y)
        self.X = np.vstack([X, X[old]])
        self.y = np.concatenate([y, y[old]])
        self.w = np.concatenate([w, w[old] * OLD_AGAIN])
        like = np.isin(z["detail"][use], READS_LIKE_A_SAVE)
        self.reads_like_a_save = (y[old] == 1) | np.tile(like, 2)[old]

    def with_marks(self, saves: np.ndarray, junk: np.ndarray, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        n = len(self.reads_like_a_save)
        X = self.X.copy()
        X[self.plain :, -1] = np.where(self.reads_like_a_save, rng.choice(saves, n), rng.choice(junk, n))
        return X


class Folders:
    def __init__(self, data: Path):
        z = np.load(data / "folders.npz")
        files = json.loads((data / "folders.json").read_text())
        kind = z["kind"]
        self.kind, self.fold = kind, z["fold"]
        self.y = (kind == "save").astype(np.int8)
        bare = np.array([k == "save" and is_bare(f) for k, f in zip(kind, files)])
        self.use = np.isin(kind, ("save", "junk", "quiet", "above")) & ~bare
        self.w = np.where(kind == "quiet", QUIET, 1.0)
        self.names = names.table(files, NAME_PLACES)
        self.unread = np.diff(self.names.indptr) == 0
        pr = z["pr"].astype(np.float32)
        self.views = [head_view(z["F"], pr, opened) for opened in (False, True)]

    def layer(self, at: np.ndarray) -> NamesLayer:
        return NamesLayer(self.names[at], self.y[at], self.w[at])


def train_head(folders: Folders, rows: Rows, at: np.ndarray, seed: int):
    """One head from the folders `at`. Each learns from a mark given by a layer that did not
    see its machines; its own layer's marks would look surer than they are on a new PC."""
    teaches_names = at & (folders.kind != "above")
    layer = folders.layer(teaches_names)
    marks = layer.marks(folders.names)
    for group in np.unique(folders.fold[at]):
        own = at & (folders.fold == group)
        marks[own] = folders.layer(teaches_names & (folders.fold != group)).marks(folders.names[own])
    marks = np.where(folders.unread, np.nan, marks).astype(np.float32)

    read = at & np.isfinite(marks)
    X_old = rows.with_marks(marks[read & (folders.kind == "save")], marks[read & (folders.kind == "junk")], seed + 1)
    views = [np.hstack([v, marks.reshape(-1, 1)]) for v in folders.views]
    X = np.vstack([X_old] + [v[at] for v in views])
    y = np.concatenate([rows.y, folders.y[at], folders.y[at]])
    w = np.concatenate([rows.w] + [folders.w[at] * rows.unit / 2] * 2)
    head = lgb.LGBMClassifier(
        n_estimators=98, max_depth=7, num_leaves=28, learning_rate=0.12, min_child_samples=30,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.8, reg_lambda=3.0, max_bin=127,
        random_state=seed, n_jobs=3, verbose=-1,
    ).fit(X, y, sample_weight=balance(y, w))
    return head, layer, views[1]


def draw_marks(folders: Folders, rows: Rows, seed: int) -> Tuple[float, float]:
    """The scores above which a folder is taken and asked about, on machines each head did not see."""
    score = np.full(len(folders.y), np.nan)
    for first in range(0, GROUPS, 2):
        out = np.isin(folders.fold, (first, first + 1))
        head, _, view = train_head(folders, rows, folders.use & ~out, seed)
        score[out] = head.predict_proba(view[out], raw_score=True)
    taken, asked = np.quantile(score[folders.kind == "junk"], [1 - TAKEN, 1 - ASKED])
    return float(taken), float(min(asked, taken - 0.3))


def write_model(raw: bytes, head, layer: NamesLayer, taken: float, asked: float, build: int, rules: bytes) -> bytes:
    base = SavesModel(raw)
    if base.format != 2:
        raise SystemExit("the base has to be a format 2 model")
    h = list(struct.unpack_from(HEADER, raw))
    # The app has its marks fixed, so the head's scores are moved to where they fall.
    slope = (logit(base.full_marks[1]) - logit(SHOWN)) / (taken - asked)
    trees = flatten_lgb_booster(head.booster_)
    h[1:4] = 3, NAMES_SCHEMA_VERSION, build
    h[5] += 1
    h[13:15] = float(slope), float(logit(SHOWN) - slope * asked)
    h[22:24] = len(trees.tree_offsets), len(trees.nodes)
    out = struct.pack(HEADER, *h) + raw[HEADER_BYTES : base.starts[1]] + trees.to_bytes() + raw[base.starts[2] :]
    out += struct.pack("<Iff", len(layer.weights), layer.scale, layer.bias) + layer.weights.tobytes()
    if rules:
        out += b"RULE" + struct.pack("<I", len(rules)) + rules
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--build", type=int, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--rules", type=Path)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rules.check_build(args.build, datetime.now())
    extra = rules.pack(json.loads(args.rules.read_text())) if args.rules else b""
    folders, rows = Folders(args.data), Rows(args.data / "rows.npz", args.seed)
    taken, asked = draw_marks(folders, rows, args.seed)
    # Nobody is left out of the last one, so nothing measured on these folders is an exam.
    head, layer, _ = train_head(folders, rows, folders.use, args.seed)
    model = write_model(args.base.read_bytes(), head, layer, taken, asked, args.build, extra)
    if len(model) > MAX_BYTES:
        raise SystemExit(f"{len(model)} bytes, over the {MAX_BYTES} a Hoard takes: fewer trees or fewer rules")
    args.out.write_bytes(model)
    print(f"{args.out}: {len(model)} bytes, {int(folders.use.sum())} folders, marks {taken:.2f} and {asked:.2f}")


if __name__ == "__main__":
    main()
