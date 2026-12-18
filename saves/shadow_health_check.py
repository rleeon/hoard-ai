"""Release & shadow health-check alarm gate for Hoard AI models.

Enforces numeric quality and operational alarms before promoting any model:
1. Offline release metrics gate on `models/metrics.json` (plus `proc_metrics.json`
   and `compress_metrics.json` when present).
2. Live or saved `hoard-triage explore --json` operational gate (`--explore-live`
   or `--explore-json <file>`): 100% live-save recall, low review noise, and
   explorer wall-time faster than hoardd.
3. Shadow telemetry log audit (`--shadow-log <file>`): flags silent rejects on
   live/high-confidence paths or excessive review ratios before promoting a model
   from shadow mode to active mode.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("HOARD_AI_MODEL_DIR", str(ROOT_DIR / "models")))
_DEFAULT_BIN = ROOT_DIR / "rust" / "target" / "release" / ("hoard-triage.exe" if os.name == "nt" else "hoard-triage")
BIN = os.environ.get("HOARD_TRIAGE_BIN", str(_DEFAULT_BIN))


def check_offline_metrics() -> List[Tuple[str, bool, str]]:
    res: List[Tuple[str, bool, str]] = []
    m_path = MODELS_DIR / "metrics.json"
    if not m_path.is_file():
        return [("metrics_json_present", False, f"missing {m_path}")]

    m: Dict[str, Any] = json.loads(m_path.read_text(encoding="utf-8"))
    size_kb = float(m.get("model_size_kb", 9999.0))
    res.append(("triage_size_budget", size_kb <= 150.0, f"{size_kb:.2f} KB (limit <= 150 KB)"))

    la_auc = float(m.get("layer_a_test_roc_auc", 0.0))
    res.append(("triage_layer_a_roc_auc", la_auc >= 0.88, f"{la_auc:.5f} (floor >= 0.88)"))

    m1_all = m.get("model_1_test_all", {})
    m1_auc = float(m1_all.get("roc_auc", 0.0))
    res.append(("triage_m1_all_roc_auc", m1_auc >= 0.95, f"{m1_auc:.5f} (floor >= 0.95)"))

    m1_real = m.get("model_1_test_real", {})
    if m1_real:
        r_pr = float(m1_real.get("pr_auc", 0.0))
        res.append(("triage_m1_real_pr_auc", r_pr >= 0.98, f"{r_pr:.5f} (floor >= 0.98)"))

    m1_prod = m.get("model_1_test_prod", {})
    if m1_prod:
        p_pr = float(m1_prod.get("pr_auc", 0.0))
        res.append(("triage_m1_prod_pr_auc", p_pr >= 0.90, f"{p_pr:.5f} (floor >= 0.90)"))

    m2 = m.get("model_2_test_full", {})
    m2_auc = float(m2.get("roc_auc", 0.0))
    m2_brier = float(m2.get("brier", 1.0))
    m2_rej_p = float(m2.get("reject_precision", 0.0))
    m2_trk_p = float(m2.get("track_precision", 0.0))
    res.append(("triage_m2_full_roc_auc", m2_auc >= 0.980, f"{m2_auc:.5f} (floor >= 0.980)"))
    res.append(("triage_m2_full_brier", m2_brier <= 0.050, f"{m2_brier:.5f} (limit <= 0.050)"))
    res.append(("triage_m2_reject_precision", m2_rej_p >= 99.0, f"{m2_rej_p:.2f}% (floor >= 99.0%)"))
    res.append(("triage_m2_track_precision", m2_trk_p >= 97.5, f"{m2_trk_p:.2f}% (floor >= 97.5%)"))

    m3 = m.get("model_3_test_descend", {})
    if m3:
        m3_auc = float(m3.get("roc_auc", 0.0))
        m3_rec = float(m3.get("ancestor_recall", 0.0))
        m3_spc = float(m3.get("stop_specificity", 0.0))
        res.append(("triage_m3_descend_roc_auc", m3_auc >= 0.985, f"{m3_auc:.5f} (floor >= 0.985)"))
        res.append(("triage_m3_ancestor_recall", m3_rec >= 96.0, f"{m3_rec:.2f}% (floor >= 96.0%)"))
        res.append(("triage_m3_stop_specificity", m3_spc >= 95.0, f"{m3_spc:.2f}% (floor >= 95.0%)"))

    # Sibling model 2: executables classifier (if present).
    pm_path = MODELS_DIR / "proc_metrics.json"
    if pm_path.is_file():
        pm = json.loads(pm_path.read_text(encoding="utf-8"))
        res.append(("proc_size_budget", float(pm.get("binary_kb", 999.0)) <= 80.0, f"{pm.get('binary_kb')} KB (<= 80 KB)"))
        res.append(("proc_roc_auc", float(pm.get("test_roc_auc", 0.0)) >= 0.980, f"{pm.get('test_roc_auc')} (>= 0.980)"))
        res.append(("proc_game_precision", float(pm.get("game_precision", 0.0)) >= 98.0, f"{pm.get('game_precision')}% (>= 98.0%)"))
        res.append(("proc_non_game_precision", float(pm.get("non_game_precision", 0.0)) >= 98.0, f"{pm.get('non_game_precision')}% (>= 98.0%)"))
        res.append(("proc_roundtrip_parity", float(pm.get("roundtrip_max_diff", 1.0)) <= 1e-4, f"{pm.get('roundtrip_max_diff'):.2e} (<= 1e-4)"))

    # Sibling model 3: compression advisor (if present).
    cm_path = MODELS_DIR / "compress_metrics.json"
    if cm_path.is_file():
        cm = json.loads(cm_path.read_text(encoding="utf-8"))
        res.append(("compress_size_budget", float(cm.get("binary_kb", 999.0)) <= 50.0, f"{cm.get('binary_kb')} KB (<= 50 KB)"))
        res.append(("compress_macro_f1", float(cm.get("test_macro_f1", 0.0)) >= 0.90, f"{cm.get('test_macro_f1')} (>= 0.90)"))
        res.append(("compress_roundtrip_parity", float(cm.get("roundtrip_max_diff", 1.0)) <= 1e-4, f"{cm.get('roundtrip_max_diff'):.2e} (<= 1e-4)"))

    return res


def check_explore_report(rep: Dict[str, Any]) -> List[Tuple[str, bool, str]]:
    res: List[Tuple[str, bool, str]] = []
    visited = max(1, int(rep.get("visited_total", 0)))
    n_tracks = len(rep.get("tracks", []))
    n_reviews = len(rep.get("reviews", []))
    rev_pct = 100.0 * n_reviews / visited
    wall_ms = float(rep.get("explore_wall_ms", 0.0))

    res.append((
        "explore_review_noise_alarm",
        n_reviews <= 20 or rev_pct <= 4.0,
        f"REVIEW={n_reviews} ({rev_pct:.2f}% of {visited} visited; TRACK={n_tracks})",
    ))

    hc = rep.get("hoardd_compare")
    if isinstance(hc, dict):
        live_tot = int(hc.get("live_total", 0))
        live_fnd = int(hc.get("live_found", 0))
        if live_tot > 0:
            res.append((
                "explore_live_save_recall_100pct",
                live_fnd == live_tot,
                f"{live_fnd}/{live_tot} live saves found (TRACK={hc.get('live_track')})",
            ))

        extra_rev = int(hc.get("extra_reviews_count", 0))
        res.append((
            "explore_extra_reviews_cap",
            extra_rev <= 15,
            f"extra_reviews={extra_rev} (limit <= 15)",
        ))

        found_tot = int(hc.get("hit_track", 0)) + int(hc.get("hit_review", 0))
        slug_ok = int(hc.get("slug_exact_match", 0))
        if found_tot > 0:
            slug_pct = 100.0 * slug_ok / found_tot
            res.append((
                "explore_slug_accuracy",
                slug_pct >= 95.0,
                f"{slug_ok}/{found_tot} ({slug_pct:.1f}%, floor >= 95.0%)",
            ))

        hoardd_ms = int(hc.get("hoardd_ms", 0))
        if hoardd_ms > 0:
            speedup = hoardd_ms / max(0.1, wall_ms)
            res.append((
                "explore_faster_than_hoardd",
                wall_ms < hoardd_ms,
                f"ai={wall_ms:.1f} ms vs hoardd={hoardd_ms} ms ({speedup:.1f}x faster)",
            ))
    return res


def check_shadow_log(path: Path) -> List[Tuple[str, bool, str]]:
    if not path.is_file():
        return [("shadow_log_present", False, f"missing {path}")]

    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return [("shadow_log_nonempty", False, f"empty shadow log {path}")]

    rows: List[Dict[str, Any]] = []
    if raw.startswith("{") and "\n" not in raw or (raw.startswith("{") and raw.endswith("}")):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                if isinstance(obj.get("entries"), list):
                    rows = [r for r in obj["entries"] if isinstance(r, dict)]
                elif isinstance(obj.get("records"), dict):
                    rows = [r for r in obj["records"].values() if isinstance(r, dict)]
                else:
                    rows = [v for v in obj.values() if isinstance(v, dict)]
        except json.JSONDecodeError:
            rows = []
    if not rows:
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    rows.append(item)
            except json.JSONDecodeError:
                continue

    if not rows:
        return [("shadow_log_parseable", False, f"could not parse JSON/JSONL records from {path}")]

    total = len(rows)
    decisions = [str(r.get("ai_decision") or r.get("decision") or "").upper() for r in rows]
    n_review = sum(1 for d in decisions if d == "REVIEW")
    n_reject = sum(1 for d in decisions if d == "REJECT")
    n_track = sum(1 for d in decisions if d == "TRACK")

    high_tot = 0
    high_silent_rej = 0
    live_rej = 0
    for r, dec in zip(rows, decisions):
        conf = str(r.get("hoard_confidence") or r.get("confidence") or "").lower()
        guard = r.get("hard_guard")
        is_live = bool(r.get("is_live")) or int(r.get("last_version_num") or 0) > 0
        if conf == "high":
            high_tot += 1
            if dec == "REJECT" and not guard:
                high_silent_rej += 1
        if is_live and dec == "REJECT":
            live_rej += 1

    rev_pct = 100.0 * n_review / max(1, total)
    res: List[Tuple[str, bool, str]] = [
        (
            "shadow_review_ratio",
            rev_pct <= 25.0,
            f"n={total} TRACK={n_track} REVIEW={n_review} ({rev_pct:.1f}%, limit <= 25%) REJECT={n_reject}",
        ),
        (
            "shadow_zero_live_save_rejects",
            live_rej == 0,
            f"live_rejected={live_rej}",
        ),
    ]
    if high_tot > 0:
        hsr_pct = 100.0 * high_silent_rej / high_tot
        res.append((
            "shadow_high_conf_silent_rejects",
            hsr_pct <= 2.0,
            f"{high_silent_rej}/{high_tot} ({hsr_pct:.2f}%, limit <= 2.0%)",
        ))
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Hoard AI release and shadow health-check gate.")
    ap.add_argument("--explore-live", action="store_true", help="Run hoard-triage explore --json on this machine and gate it.")
    ap.add_argument("--explore-json", type=Path, default=None, help="Gate a previously saved explore --json report.")
    ap.add_argument("--shadow-log", type=Path, default=None, help="Audit a shadow telemetry JSONL or ai-triage-seen.json file.")
    args = ap.parse_args()

    checks = check_offline_metrics()

    if args.explore_live:
        if not Path(BIN).is_file():
            checks.append(("explore_live_binary", False, f"missing {BIN}"))
        else:
            proc = subprocess.run([BIN, "explore", "--json"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
            rep = json.loads(proc.stdout)
            checks.extend(check_explore_report(rep))
    elif args.explore_json is not None:
        rep = json.loads(args.explore_json.read_text(encoding="utf-8"))
        checks.extend(check_explore_report(rep))

    if args.shadow_log is not None:
        checks.extend(check_shadow_log(args.shadow_log))

    print("=== HOARD-AI HEALTH CHECK & ALARM GATE ===")
    failed = 0
    for name, ok, detail in checks:
        tag = "PASS" if ok else "ALARM"
        print(f"  [{tag}] {name}: {detail}")
        if not ok:
            failed += 1
    print(f"\nHealth gate summary: {len(checks) - failed}/{len(checks)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
