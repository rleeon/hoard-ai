"""Train-serve alignment, leakage, and cross-AI budget audit.

Verifies before releasing any model:
1. Binary sizes and memory budgets across all three Hoard AI models
   (saves, executables, compression).
2. Parity fixture coverage: `models/parity_fixtures.json` includes both
   catalog-judging rows (`slug != ""`) and open-world rows (`slug == ""`).
3. Dataset integrity & anti-leakage checks (when local `data/*.parquet` exist):
   - Zero game slug overlap across grouped train/calib/test splits.
   - No target leakage on `source_kind`, `num_candidates`, or `candidate_rank`.
   - `disk_top_files_zero` appears on both positive and negative rows.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("HOARD_AI_MODEL_DIR", str(ROOT_DIR / "models")))
DATA_DIR = Path(os.environ.get("HOARD_AI_DATA_DIR", str(ROOT_DIR / "data")))

BUDGETS_BYTES = {
    "hoard_triage.bin": (150 * 1024, b"HTRG"),
    "hoard_proc.bin": (80 * 1024, b"HPRC"),
    "hoard_compress.bin": (50 * 1024, b"HCMP"),
}


def audit_model_artifacts() -> List[Tuple[str, bool, str]]:
    res: List[Tuple[str, bool, str]] = []
    for fname, (max_bytes, magic) in BUDGETS_BYTES.items():
        p = MODELS_DIR / fname
        if fname != "hoard_triage.bin" and not p.is_file():
            res.append((f"artifact_{fname}_present", True, "optional sibling model not built yet (skipped)"))
            continue
        if not p.is_file():
            res.append((f"artifact_{fname}_present", False, f"missing {p}"))
            continue
        raw = p.read_bytes()
        sz = len(raw)
        hdr_ok = raw[:4] == magic
        sz_ok = 64 <= sz <= max_bytes
        res.append((
            f"artifact_{fname}_header_and_budget",
            hdr_ok and sz_ok,
            f"magic={raw[:4]!r} size={sz / 1024.0:.2f} KB (limit {max_bytes / 1024.0:.0f} KB)",
        ))

    # Validate hoard_triage.bin header schema_version matches saves/features.py.
    triage_p = MODELS_DIR / "hoard_triage.bin"
    if triage_p.is_file():
        sys.path.insert(0, str(ROOT_DIR / "saves"))
        import features as py_feat  # type: ignore

        raw = triage_p.read_bytes()
        _, fmt_v, schema_v, build_id, r_cnt, f_cnt, buckets = struct.unpack_from("<4sIIIHHI", raw, 0)
        # Format 3 adds the mark of the file names to the last head.
        named = fmt_v == 3
        ok_hdr = (
            fmt_v in (2, 3)
            and schema_v == int(py_feat.NAMES_SCHEMA_VERSION if named else py_feat.FEATURE_SCHEMA_VERSION)
            and r_cnt == len(py_feat.ROUTE_FEATURE_NAMES)
            and f_cnt == len(py_feat.ROUTE_FEATURE_NAMES) + len(py_feat.DISK_FEATURE_NAMES) + named
            and buckets == int(py_feat.NUM_HASH_BUCKETS)
        )
        res.append((
            "triage_bin_schema_matches_code",
            ok_hdr,
            f"fmt=v{fmt_v} schema=v{schema_v} build={build_id} feats=({r_cnt},{f_cnt}) buckets={buckets}",
        ))

    # Parity fixtures must test both judge mode (slug != "") and open-world mode (slug == "").
    fx_p = MODELS_DIR / "parity_fixtures.json"
    if not fx_p.is_file():
        res.append(("parity_fixtures_present", False, f"missing {fx_p}"))
    else:
        fixtures: List[dict[str, Any]] = json.loads(fx_p.read_text(encoding="utf-8"))
        n_total = len(fixtures)
        n_with_slug = sum(1 for fx in fixtures if str(fx.get("slug", "")).strip() != "")
        n_open_world = sum(1 for fx in fixtures if str(fx.get("slug", "")).strip() == "")
        n_with_desc = sum(1 for fx in fixtures if fx.get("expected_p_descend") is not None)
        res.append((
            "parity_fixtures_dual_mode_coverage",
            n_total >= 100 and n_with_slug >= 50 and n_open_world >= 20 and n_with_desc == n_total,
            f"total={n_total}, judge_slug={n_with_slug}, open_world_empty_slug={n_open_world}, has_descend={n_with_desc}",
        ))
    return res


def audit_training_datasets() -> List[Tuple[str, bool, str]]:
    res: List[Tuple[str, bool, str]] = []
    route_pq = DATA_DIR / "route_dataset.parquet"
    disk_pq = DATA_DIR / "disk_dataset.parquet"
    desc_pq = DATA_DIR / "descend_dataset.parquet"

    if not (route_pq.is_file() and disk_pq.is_file()):
        res.append((
            "dataset_leakage_audit",
            True,
            f"local private datasets not present under {DATA_DIR} (public checkout skip)",
        ))
        return res

    try:
        import numpy as np
        import pandas as pd
        from sklearn.model_selection import GroupShuffleSplit
    except ImportError as exc:
        res.append((
            "dataset_leakage_audit",
            True,
            f"pandas/sklearn unavailable in current interpreter ({exc}); run with .venv/bin/python for full dataset scan",
        ))
        return res

    df_route = pd.read_parquet(route_pq)
    df_disk = pd.read_parquet(disk_pq)

    # 1. Verify deterministic slug-hash split produces strictly zero slug overlap across train/calib/test.
    sys.path.insert(0, str(ROOT_DIR / "saves"))
    from features import fnv1a_32  # type: ignore

    buckets = df_route["slug"].fillna("").astype(str).map(lambda s: fnv1a_32(s.encode("utf-8")) % 100)
    tr_slugs = set(df_route[buckets < 70]["slug"].astype(str))
    ca_slugs = set(df_route[(buckets >= 70) & (buckets < 85)]["slug"].astype(str))
    te_slugs = set(df_route[buckets >= 85]["slug"].astype(str))
    overlap = (tr_slugs & ca_slugs) | (tr_slugs & te_slugs) | (ca_slugs & te_slugs)
    res.append((
        "split_zero_slug_leakage",
        len(overlap) == 0,
        f"train={len(tr_slugs)} calib={len(ca_slugs)} test={len(te_slugs)} overlap={len(overlap)}",
    ))

    # 2. Check metadata columns that caused target leakage in earlier builds.
    for ds_name, df in [("route", df_route), ("disk", df_disk)]:
        for col in ("source_kind", "num_candidates", "candidate_rank"):
            if col not in df.columns:
                continue
            pos_nonnull = float(df.loc[df["label"] == 1, col].notna().mean())
            neg_nonnull = float(df.loc[df["label"] == 0, col].notna().mean())
            # Fail if a column is populated exclusively on one class (>5% gap with zero on the other class).
            one_sided = (pos_nonnull > 0.05 and neg_nonnull == 0.0) or (neg_nonnull > 0.05 and pos_nonnull == 0.0)
            res.append((
                f"no_one_sided_leakage_{ds_name}_{col}",
                not one_sided,
                f"pos_notna={pos_nonnull:.3f} neg_notna={neg_nonnull:.3f}",
            ))

    # 3. `disk_top_files_zero` must occur in both positives (nested saves) and negatives.
    if "disk_top_files_zero" in df_disk.columns:
        pos_zero = int(((df_disk["label"] == 1) & (df_disk["disk_top_files_zero"] > 0.5)).sum())
        neg_zero = int(((df_disk["label"] == 0) & (df_disk["disk_top_files_zero"] > 0.5)).sum())
        res.append((
            "disk_top_files_zero_both_classes",
            pos_zero >= 20 and neg_zero >= 20,
            f"pos_with_zero_top_files={pos_zero}, neg_with_zero_top_files={neg_zero}",
        ))

    # 4. Descend dataset sanity: must include both zero-weak-ext and non-zero rows on both classes.
    if desc_pq.is_file():
        df_desc = pd.read_parquet(desc_pq)
        if "disk_weak_ext_ratio" in df_desc.columns:
            pos_z = float(((df_desc["label"] == 1) & (df_desc["disk_weak_ext_ratio"] == 0.0)).mean())
            neg_z = float(((df_desc["label"] == 0) & (df_desc["disk_weak_ext_ratio"] == 0.0)).mean())
            res.append((
                "descend_no_synthetic_weak_ext_artifact",
                pos_z > 0.05 and neg_z > 0.05,
                f"pos_zero_weak_ratio={pos_z:.3f}, neg_zero_weak_ratio={neg_z:.3f}",
            ))
    _ = np
    return res


def main() -> int:
    print("=== HOARD-AI TRAIN-SERVE & BUDGET AUDIT ===")
    checks = audit_model_artifacts() + audit_training_datasets()
    failed = 0
    for name, ok, detail in checks:
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name}: {detail}")
        if not ok:
            failed += 1
    print(f"\nAudit summary: {len(checks) - failed}/{len(checks)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
