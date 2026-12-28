"""Train the writer head: (program, folder) pairs from the public Ludusavi manifest.

Right pairs are a game's executable and its own save folder. Wrong ones cross games:
one at random, and two that share a word of the title (Fallout 3 and Fallout 4), which
is where names alone mislead. Split by game, 70/15/15, no game in two parts.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import struct
import sys
from multiprocessing import Pool
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.flat_model import fit_platt, flatten_lgb_booster, fnv1a_32, sigmoid  # noqa: E402
from writer.features import FEATURE_NAMES, pair_features  # noqa: E402

MAGIC, SCHEMA, BUILD_ID = b"HWRT", 1, 202612231
PLACES = {
    "<winAppData>": r"C:\Users\ana\AppData\Roaming",
    "<winLocalAppDataLow>": r"C:\Users\ana\AppData\LocalLow",
    "<winLocalAppData>": r"C:\Users\ana\AppData\Local",
    "<winDocuments>": r"C:\Users\ana\Documents",
    "<home>": r"C:\Users\ana",
}


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def read_manifest(path: Path):
    out, cur, sec, item = [], None, None, None

    def close():
        if cur and cur["exe"] and cur["dir"] and cur["inst"]:
            out.append(cur)

    for line in open(path, encoding="utf-8"):
        if re.match(r"^\S.*:\s*(\{\})?$", line):
            close()
            title = line.rstrip().removesuffix("{}").rstrip().rstrip(":").strip("\"'")
            cur, sec = {"title": title, "exe": [], "dir": [], "inst": []}, None
            continue
        if m := re.match(r"^  (\w+):", line):
            sec = m[1]
            continue
        if m := re.match(r'^    "?(\S.*?)"?:\s*(\{\})?$', line):
            item = m[1]
            if sec == "launch" and item.lower().endswith(".exe"):
                cur["exe"].append(item.replace("<base>/", "").replace("/", "\\"))
            elif sec == "installDir":
                cur["inst"].append(item)
            continue
        if sec == "files" and re.match(r"^\s+- save", line) and item.startswith(tuple(PLACES)):
            p = item
            for k, v in PLACES.items():
                p = p.replace(k, v)
            p = re.sub(r"<[^>]+>", "76561198000000000", p).split("*")[0].replace("/", "\\").rstrip("\\")
            if re.search(r"\.\w{2,5}$", p):
                p = p.rsplit("\\", 1)[0]
            # Paths of other systems under <home> are not a Windows program's.
            if p.count("\\") > 3 and "\\Library\\" not in p and p not in cur["dir"]:
                cur["dir"].append(p)
    close()
    return out


def program_path(g, rnd) -> str:
    root = rnd.choice([
        r"C:\Program Files (x86)\Steam\steamapps\common", r"D:\SteamLibrary\steamapps\common",
        r"C:\Games", r"C:\GOG Games", r"C:\Users\ana\Downloads",
    ])
    inst, exe = g["inst"][0], rnd.choice(g["exe"])
    roll = rnd.random()
    if roll < 0.12:
        inst = re.sub(r"[^\w]+", ".", g["title"]).strip(".") + rnd.choice([".v1.0.2", "-2.0.0", ".Build.1182", ""])
    elif roll < 0.18:
        inst = "Nueva carpeta"
    return f"{root}\\{inst}\\{exe}"


def build_pairs(games, seed: int):
    rnd = random.Random(seed)
    rnd.shuffle(games)
    kin, owners = {}, {}
    for i, g in enumerate(games):
        for w in {w for w in re.split(r"[^a-z0-9]+", g["title"].lower()) if len(w) >= 5}:
            kin.setdefault(w, []).append(i)
        for d in g["dir"]:
            owners.setdefault(d.lower(), set()).add(g["title"])
    rows = []

    def add(p, g, folder, kind):
        if kind != "own" and p["title"] in owners[folder.lower()]:
            return
        rows.append({
            "exe": program_path(p, rnd), "title": p["title"] if rnd.random() < 0.6 else None,
            "dir": folder, "kind": kind, "of": g["title"],
            "fold": fnv1a_32(slug(g["title"]).encode()) % 100,
        })

    for i, g in enumerate(games):
        d = rnd.choice(g["dir"])
        add(g, g, d, "own")
        add(games[(i + 137) % len(games)], g, d, "other")
        near = {j for w in re.split(r"[^a-z0-9]+", g["title"].lower()) if 0 < len(kin.get(w, [])) < 40 for j in kin[w]} - {i}
        for j in rnd.sample(sorted(near), min(2, len(near))):
            add(games[j], g, d, "saga")
    return rows


def features_of(r):
    return pair_features(r["exe"], r["title"], r["dir"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True, help="Ludusavi's manifest.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "hoard_writer.bin")
    ap.add_argument("--fixtures", type=Path, default=ROOT / "models" / "writer_parity_fixtures.json")
    a = ap.parse_args()

    rows = build_pairs(read_manifest(a.manifest), 11)
    with Pool(6) as pool:
        X = np.array(pool.map(features_of, rows, chunksize=250), dtype=np.float32)
    kind = np.array([r["kind"] for r in rows])
    fold = np.array([r["fold"] for r in rows])
    y = (kind == "own").astype(int)
    tr, ca, te = fold < 70, (fold >= 70) & (fold < 85), fold >= 85
    booster = lgb.train(
        dict(objective="binary", num_leaves=15, learning_rate=0.05, min_data_in_leaf=40,
             feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0,
             verbosity=-1, num_threads=4, seed=1, deterministic=True),
        lgb.Dataset(X[tr], y[tr], feature_name=FEATURE_NAMES), 180,
    )
    ens = flatten_lgb_booster(booster)
    raw = booster.predict(X, raw_score=True)
    pa, pb = fit_platt(raw[ca], y[ca])
    p = sigmoid(pa * raw + pb)

    def rates(tau, part):
        return {k: round(100 * float(np.mean(p[part & (kind == k)] >= tau)), 2) for k in ("own", "other", "saga")}

    # Fits: one stranger in 200 at most on the calibration games.
    taus = np.unique(np.round(p[ca], 4))
    fits = next(float(t) for t in taus if rates(t, ca)["other"] <= 0.5)
    foreign = float(np.quantile(p[ca & (y == 1)], 0.05))
    metrics = {
        "build_id": BUILD_ID, "pairs": len(rows), "tau_fits": fits, "tau_foreign": foreign,
        "test_accepts_at_fits": rates(fits, te), "test_accepts_at_foreign": rates(foreign, te),
        "gain": dict(zip(FEATURE_NAMES, booster.feature_importance("gain").round().tolist())),
    }
    blob = struct.pack("<4sIIffffII", MAGIC, SCHEMA, BUILD_ID, pa, pb, fits, foreign,
                       len(ens.tree_offsets), len(ens.nodes)) + ens.to_bytes()
    a.out.write_bytes(blob)
    metrics["bytes"] = len(blob)
    (a.out.parent / "writer_metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    held = [i for i in np.flatnonzero(te)]
    random.Random(3).shuffle(held)
    a.fixtures.write_text(json.dumps([
        {**{k: rows[i][k] for k in ("exe", "title", "dir", "kind", "of")},
         "x": [None if np.isnan(v) else round(float(v), 6) for v in X[i]],
         "p": float(sigmoid(pa * ens.predict_one(X[i]) + pb))} for i in held
    ], ensure_ascii=False))
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
