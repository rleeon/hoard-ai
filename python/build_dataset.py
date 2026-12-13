"""Build training datasets from local catalogs, wiki dumps, and telemetry.

Reads external inputs from environment variables (or default local cache paths)
and writes parquet + gzipped CSV files into `<repo>/data/`.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sqlite3
import sys
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
PCGW_SQLITE = os.environ.get("HOARD_PCGW_SQLITE", str(Path.home() / "hoard/.local/pcgw/data/pcgw.sqlite"))
PCGW_CODE_DIR = os.environ.get("HOARD_PCGW_CODE", str(Path.home() / "hoard/.local/pcgw"))
LUDUSAVI_JSON = os.environ.get("HOARD_LUDUSAVI_JSON", str(Path.home() / ".cache/hoard/ludusavi-catalog.json"))
OUT_DIR = Path(os.environ.get("HOARD_AI_DATA_DIR", str(ROOT_DIR / "data")))

if Path(PCGW_CODE_DIR).is_dir():
    sys.path.insert(0, PCGW_CODE_DIR)
    from pcgw import wikitext  # type: ignore
else:
    wikitext = None

from features import (
    OS_LINUX,
    OS_MACOS,
    OS_UNKNOWN,
    OS_WINDOWS,
    ROOT_APPDATA,
    ROOT_DOCUMENTS,
    ROOT_GAMEDIR,
    ROOT_HOME,
    ROOT_LOCALAPPDATA,
    ROOT_LOCALLOW,
    ROOT_MYGAMES,
    ROOT_PROGFILES,
    ROOT_SAVEDGAMES,
    ROOT_SYSTEM_TEMP,
    ROOT_USER_MEDIA,
    ROOT_XDGCONFIG,
    ROOT_XDGDATA,
    CanonicalPath,
    canonicalize_path,
    ends_with_backup_suffix,
    is_cache_or_neg_dir,
    is_dangerous_root_canon,
    is_emulator_root_canon,
    is_suspicious_slug,
    is_wrapper_root_canon,
    slug_path_overlap,
)

STRONG_EXTS = {
    "sav", "save", "sl2", "ess", "dsav", "fos", "f4se", "skse",
    "rpgsave", "rvdata2", "rvdata", "rxdata", "rmmzsave", "lsd", "ksd",
    "es3", "lsv", "sfs", "fmf", "sol",
    "eu4", "ck3", "hoi4", "v3", "wld", "plr",
    "srm", "mcr", "mcd", "ps2", "gci", "dsv", "eep", "fla", "sra", "mpk", "vmu",
}
WEAK_EXTS = {
    "dat", "bin", "profile", "db", "sqlite", "sqlite3", "data", "bytes",
    "gam", "sv", "state", "craft", "mca", "persistent",
}
NOISY_EXTS = {"json", "xml", "ini", "cfg", "log", "txt"}
IMAGE_EXTS = {"png", "jpg", "jpeg", "bmp", "gif", "webp"}
PAYLOAD_EXTS = {"exe", "dll", "so", "dylib", "pak", "pak2", "ucas", "utoc", "msi", "cab", "pdb"}
JUNK_EXTS = {
    "tmp", "temp", "bak", "old", "dmp", "mdmp", "crash", "cache", "lock", "lck",
    "vdf", "manifest", "url", "lnk", "bat", "cmd", "sh", "ps1", "reg", "db-wal", "db-shm",
}
INSTALL_MARKERS = {
    "unityplayer.dll", "unityplayer.so", "unitycrashhandler64.exe",
    "steam_api.dll", "steam_api64.dll", "libsteam_api.so", "unins000.exe",
}


def os_to_int(s: Optional[str]) -> int:
    if not s:
        return OS_UNKNOWN
    low = s.strip().lower()
    if "win" in low:
        return OS_WINDOWS
    if "lin" in low or "steam" in low:
        return OS_LINUX
    if "mac" in low or "osx" in low or "os x" in low:
        return OS_MACOS
    return OS_UNKNOWN


def slugify_title(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return s or "unknown"


def parse_because_signals(because: Optional[str]) -> Dict[str, float]:
    """Extract real signals logged in Hoard's `ranked_choice.because` field."""
    out: Dict[str, float] = {
        "catalog_confidence": float("nan"),
        "is_catalog_exact": float("nan"),
        "disk_is_empty": float("nan"),
        "disk_has_strong_rotating": float("nan"),
        "disk_noisy_only": float("nan"),
        "correlation_hits": float("nan"),
    }
    if not because:
        return out
    low = because.lower()
    if "catalogue's exact folder" in low:
        out["is_catalog_exact"] = 1.0
        out["catalog_confidence"] = 1.0
        out["disk_is_empty"] = 0.0
    elif low.startswith("empty:"):
        out["disk_is_empty"] = 1.0
        out["catalog_confidence"] = 0.0
    elif "below the save-like floor" in low:
        out["catalog_confidence"] = 0.0
    else:
        m = re.search(r"score\s+(\d+\.\d+)", low)
        if m:
            sc = float(m.group(1))
            if sc >= 0.60:
                out["catalog_confidence"] = 1.0
            elif sc >= 0.35:
                out["catalog_confidence"] = 0.5
            else:
                out["catalog_confidence"] = 0.0
    if "strong save ext" in low or "homogeneous recent save set" in low or "save-like archive content" in low:
        out["disk_has_strong_rotating"] = 1.0
        out["disk_is_empty"] = 0.0
    if "noisy ext only" in low:
        out["disk_noisy_only"] = 1.0
    if "process correlation" in low:
        out["correlation_hits"] = math.log1p(3.0)
    return out


def load_prod_rows(con: sqlite3.Connection, known_save_canons: Set[str]) -> List[Dict[str, Any]]:
    """Extract deduplicated positive and hard-negative examples from production observations.

    Around 39% of `untracked` rows are valid catalog save paths that users untracked for
    quota or personal preference rather than detection errors. Only treat `untracked` and
    `no_snapshots` as route negatives when they are not known valid saves and show a real
    error signal (slug mismatch, cache, backup mirror, install dir, wrapper, emulator root,
    or dangerous root). `repointed_from`, `tracked_mirror`, `rejected_root`, and
    `manual_overridden` are always hard negatives.
    """
    if wikitext is None:
        return []
    cur = con.cursor()
    neg_keys: Set[Tuple[str, str]] = set()
    neg_records: Dict[Tuple[str, str], Dict[str, Any]] = {}
    pos_candidates: Dict[Tuple[str, str], Dict[str, Any]] = {}

    rows = cur.execute(
        'SELECT user_key, device_os, verdict, slug, path, "to", chosen, because, reason FROM observations'
    ).fetchall()

    # Pass 1: collect strong human/system contradictions & explicit corrections first
    for user_key, dev_os, verdict, slug, path, to_path, chosen, because, reason in rows:
        slug_clean = (slug or "").strip().lower()
        os_i = os_to_int(dev_os)

        if verdict == "repointed":
            if path:
                cp_bad = canonicalize_path(path)
                key = (cp_bad.canonical_str, slug_clean)
                neg_keys.add(key)
                rec = neg_records.setdefault(key, {
                    "raw_path": path, "canonical_path": cp_bad.canonical_str, "slug": slug_clean,
                    "os_kind": os_i, "label": 0, "source": "prod_repointed_from",
                    "users": set(), "because": because, "weight": 3.0,
                })
                rec["users"].add(user_key)
            if to_path:
                cp_good = canonicalize_path(to_path)
                if not is_dangerous_root_canon(cp_good) and cp_good.root_kind != ROOT_USER_MEDIA:
                    key = (cp_good.canonical_str, slug_clean)
                    rec = pos_candidates.setdefault(key, {
                        "raw_path": to_path, "canonical_path": cp_good.canonical_str, "slug": slug_clean,
                        "os_kind": os_i, "label": 1, "source": "prod_repointed_to",
                        "users": set(), "because": None, "weight": 2.5,
                    })
                    rec["users"].add(user_key)

        elif verdict in ("tracked_mirror", "rejected_root"):
            target_p = path or chosen
            if not target_p:
                continue
            cp = canonicalize_path(target_p)
            key = (cp.canonical_str, slug_clean)
            neg_keys.add(key)
            rec = neg_records.setdefault(key, {
                "raw_path": target_p, "canonical_path": cp.canonical_str, "slug": slug_clean,
                "os_kind": os_i, "label": 0, "source": f"prod_{verdict}",
                "users": set(), "because": because, "weight": 3.0,
            })
            rec["users"].add(user_key)

        elif verdict in ("untracked", "no_snapshots"):
            target_p = path or chosen
            if not target_p:
                continue
            cp = canonicalize_path(target_p)
            # Filter out user quota-cleanup untracks of valid official save folders
            is_known_save = cp.canonical_str in known_save_canons
            leaf = cp.segments[-1] if cp.segments else ""
            raw_leaf = cp.raw_segments[-1] if cp.raw_segments else ""
            overlap = slug_path_overlap(slug_clean, cp.segments, cp.root_kind)
            looks_bad = (
                is_dangerous_root_canon(cp)
                or is_wrapper_root_canon(cp)
                or is_emulator_root_canon(cp)
                or is_suspicious_slug(slug_clean) == 1.0
                or cp.root_kind == ROOT_USER_MEDIA
                or is_cache_or_neg_dir(leaf)
                or leaf.endswith("_data")
                or leaf == "saved"
                or (raw_leaf and ends_with_backup_suffix(raw_leaf))
                or (not math.isnan(overlap) and overlap == 0.0 and not is_known_save)
            )
            if is_known_save and not looks_bad:
                continue
            if not looks_bad:
                continue
            key = (cp.canonical_str, slug_clean)
            neg_keys.add(key)
            rec = neg_records.setdefault(key, {
                "raw_path": target_p, "canonical_path": cp.canonical_str, "slug": slug_clean,
                "os_kind": os_i, "label": 0, "source": f"prod_{verdict}_fp",
                "users": set(), "because": because, "weight": 2.4,
            })
            rec["users"].add(user_key)

    # Pass 2: collect positives (`manual_path`, clean `manual_added`, uncontradicted `ranked_choice`)
    for user_key, dev_os, verdict, slug, path, to_path, chosen, because, reason in rows:
        slug_clean = (slug or "").strip().lower()
        os_i = os_to_int(dev_os)

        if verdict in ("manual_path", "manual_added"):
            # When the user overrides a suggested path (`path` -> `to`), `path` is a negative.
            if verdict == "manual_added" and path:
                cp_sug = canonicalize_path(path)
                key_bad = (cp_sug.canonical_str, slug_clean)
                neg_keys.add(key_bad)
                rec = neg_records.setdefault(key_bad, {
                    "raw_path": path, "canonical_path": cp_sug.canonical_str, "slug": slug_clean,
                    "os_kind": os_i, "label": 0, "source": "prod_manual_overridden",
                    "users": set(), "because": None, "weight": 2.0,
                })
                rec["users"].add(user_key)
            if not to_path:
                continue
            cp = canonicalize_path(to_path)
            # Filter obvious user mistakes seen in manual_added (e.g. /home/<u>/wine, /home/<u>/tmp, Videos, bare root)
            if (
                is_dangerous_root_canon(cp)
                or cp.root_kind in (ROOT_SYSTEM_TEMP, ROOT_USER_MEDIA)
                or is_suspicious_slug(slug_clean) == 1.0
                or is_wrapper_root_canon(cp)
                or (cp.segments and is_cache_or_neg_dir(cp.segments[-1]))
            ):
                continue
            key = (cp.canonical_str, slug_clean)
            if key in neg_keys:
                continue
            rec = pos_candidates.setdefault(key, {
                "raw_path": to_path, "canonical_path": cp.canonical_str, "slug": slug_clean,
                "os_kind": os_i, "label": 1, "source": f"prod_{verdict}",
                "users": set(), "because": None, "weight": 2.0,
            })
            rec["users"].add(user_key)

        elif verdict == "ranked_choice":
            if not chosen:
                continue
            cp = canonicalize_path(chosen)
            key = (cp.canonical_str, slug_clean)
            if key in neg_keys:
                continue
            # Skip obvious noise / empty folders / suspicious slugs in passive ranked_choice
            b_low = (because or "").lower()
            if b_low.startswith("empty:") or is_dangerous_root_canon(cp) or is_suspicious_slug(slug_clean) == 1.0:
                continue
            if cp.segments and ends_with_backup_suffix(cp.raw_segments[-1]):
                continue
            rec = pos_candidates.setdefault(key, {
                "raw_path": chosen, "canonical_path": cp.canonical_str, "slug": slug_clean,
                "os_kind": os_i, "label": 1, "source": "prod_ranked_choice",
                "users": set(), "because": because, "weight": 1.4,
            })
            rec["users"].add(user_key)
            if because and not rec.get("because"):
                rec["because"] = because

    out: List[Dict[str, Any]] = []
    for rec in neg_records.values():
        n_u = len(rec["users"])
        rec["num_users"] = n_u
        del rec["users"]
        rec["weight"] = min(4.0, rec["weight"] * (1.0 + 0.25 * math.log1p(n_u)))
        out.append(rec)

    for key, rec in pos_candidates.items():
        if key in neg_keys:
            continue
        n_u = len(rec["users"])
        # For passive ranked_choice with low/floor score, require >= 2 distinct users or strong evidence
        if rec["source"] == "prod_ranked_choice":
            b_low = (rec.get("because") or "").lower()
            if "below the save-like floor" in b_low and n_u < 2:
                continue
        rec["num_users"] = n_u
        del rec["users"]
        rec["weight"] = min(3.0, rec["weight"] * (1.0 + 0.2 * math.log1p(n_u)))
        out.append(rec)

    return out


def load_ludusavi_rows() -> Tuple[List[Dict[str, Any]], Set[str]]:
    """Extract canonical directory paths from Ludusavi catalog (~22k games)."""
    with open(LUDUSAVI_JSON) as f:
        cat = json.load(f)

    save_canon_set: Set[str] = set()
    rows: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str, int]] = set()

    for g in cat:
        slug = (g.get("slug") or "").strip().lower()
        if not slug:
            continue
        for os_key, plist in g.get("paths", {}).items():
            os_i = os_to_int(os_key)
            for p_obj in plist:
                raw_p = p_obj.get("path", "")
                if not raw_p:
                    continue
                tags = set(p_obj.get("tags", []))
                if "save" not in tags:
                    continue
                cp = canonicalize_path(raw_p, strip_template_files=True)
                if not cp.segments or is_dangerous_root_canon(cp):
                    continue
                save_canon_set.add(cp.canonical_str)
                k = (cp.canonical_str, slug, os_i)
                if k in seen:
                    continue
                seen.add(k)
                rows.append({
                    "raw_path": raw_p,
                    "canonical_path": cp.canonical_str,
                    "slug": slug,
                    "os_kind": os_i,
                    "label": 1,
                    "source": "ludusavi_save",
                    "because": None,
                    "weight": 1.0,
                    "num_users": 0,
                })
    return rows, save_canon_set


def load_pcgw_rows(con: sqlite3.Connection, known_save_canons: Set[str]) -> List[Dict[str, Any]]:
    """Extract real PCGamingWiki save paths AND config-only hard negatives from 2,869 pages."""
    if wikitext is None:
        return []
    cur = con.cursor()
    rows_out: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str, int]] = set()

    for title, wz in cur.execute("SELECT title, wikitext_z FROM pcgw_revisions"):
        slug = slugify_title(title)
        try:
            txt = zlib.decompress(wz).decode("utf-8", errors="replace")
        except Exception:
            continue
        parsed = wikitext.parse_rows(txt)
        page_save_dirs: Set[str] = set()
        page_saves: List[Tuple[str, int, CanonicalPath]] = []
        page_configs: List[Tuple[str, int, CanonicalPath]] = []

        for r in parsed:
            os_i = os_to_int(r.platform)
            for cell in r.cells:
                cell = cell.strip()
                if not cell or cell in ("-", "N/A", "?") or "HKCU" in cell.upper() or "HKLM" in cell.upper():
                    continue
                cp = canonicalize_path(cell, strip_template_files=True)
                if not cp.segments or is_dangerous_root_canon(cp):
                    continue
                if r.kind == "saves":
                    page_save_dirs.add(cp.canonical_str)
                    page_saves.append((cell, os_i, cp))
                elif r.kind == "config":
                    page_configs.append((cell, os_i, cp))

        for raw_p, os_i, cp in page_saves:
            k = (cp.canonical_str, slug, os_i)
            if k in seen:
                continue
            seen.add(k)
            rows_out.append({
                "raw_path": raw_p, "canonical_path": cp.canonical_str, "slug": slug,
                "os_kind": os_i, "label": 1, "source": "pcgw_save",
                "because": None, "weight": 1.2, "num_users": 0,
            })

        # Config-only directories: never in saves for this page and not a known catalog save dir.
        for raw_p, os_i, cp in page_configs:
            if cp.canonical_str in page_save_dirs or cp.canonical_str in known_save_canons:
                continue
            # Skip ancestors of a save dir, except Unreal `Saved` which is a frequent false positive.
            if any(sd.startswith(cp.canonical_str + "/") for sd in page_save_dirs):
                if cp.segments[-1] != "saved":
                    continue
            k = (cp.canonical_str, slug, os_i)
            if k in seen:
                continue
            seen.add(k)
            rows_out.append({
                "raw_path": raw_p, "canonical_path": cp.canonical_str, "slug": slug,
                "os_kind": os_i, "label": 0, "source": "pcgw_config_only",
                "because": None, "weight": 1.8, "num_users": 0,
            })

    return rows_out


def generate_hard_negative_routes(
    pos_rows: List[Dict[str, Any]],
    known_save_canons: Set[str],
    rng: random.Random,
    target_count: int = 18000,
) -> List[Dict[str, Any]]:
    """Synthesize realistic hard-negative routes directly mirroring real Hoard failure families."""
    neg_rows: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str]] = set()

    cache_names = [
        "Config", "Config/WindowsNoEditor", "Config/WindowsClient", "Logs",
        "Crashes", "CrashDumps", "CrashReportClient", "ShaderCache",
        "DX12Cache", "GPUCache", "WebCache", "Cache", "Temp", "Screenshots",
        "Mods", "Workshop", "Replays", "Recordings", "Telemetry", "Analytics",
        "DerivedDataCache", "PipelineCache", "Settings", "Saved/Config/WindowsNoEditor",
        "Saved/Logs", "Saved/Crashes", "Saved/WebCache", "Saved/PersistentDownloadDir",
    ]
    backup_suffixes = ["Backup", "Backups", "_bak", "-bak", "_old", "Old", "_backup", ".backup"]
    install_tails = [
        "Binaries/Win64", "Engine/Binaries/Win64", "Content/Paks",
        "Game_Data", "Game_Data/Managed", "StreamingAssets", "_CommonRedist",
        "MonoBleedingEdge", "Movies", "Sound",
    ]
    dangerous_paths = [
        ("C:\\Users\\<user>", OS_WINDOWS),
        ("C:\\Users\\<user>\\Documents", OS_WINDOWS),
        ("C:\\Users\\<user>\\Documents\\My Games", OS_WINDOWS),
        ("C:\\Users\\<user>\\Saved Games", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\LocalLow", OS_WINDOWS),
        ("C:\\Users\\<user>\\Desktop", OS_WINDOWS),
        ("C:\\Users\\<user>\\Downloads", OS_WINDOWS),
        ("C:\\Users\\<user>\\Videos", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\GSE Saves", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\GSE Saves\\settings", OS_WINDOWS),
        ("C:\\Users\\Public\\Documents\\Steam\\CODEX", OS_WINDOWS),
        ("C:\\Users\\Public\\Documents\\Steam\\RUNE", OS_WINDOWS),
        ("C:\\Program Files (x86)\\Steam\\steamapps\\common", OS_WINDOWS),
        ("C:\\Windows\\Temp\\GameTmp", OS_WINDOWS),
        ("/home/<user>", OS_LINUX),
        ("/home/<user>/.local/share", OS_LINUX),
        ("/home/<user>/.config", OS_LINUX),
        ("/home/<user>/.steam/steam/steamapps/compatdata/123456/pfx", OS_LINUX),
        ("/home/<user>/.steam/steam/steamapps/compatdata/123456", OS_LINUX),
        ("/home/<user>/wine", OS_LINUX),
        ("/home/<user>/.local/share/rpcs3/dev_hdd0/savedata", OS_LINUX),
        ("/home/<user>/.local/share/Vita3K/ux0/user", OS_LINUX),
        ("C:\\Program Files\\Windows Defender", OS_WINDOWS),
        ("C:\\Program Files\\Internet Explorer", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Temp\\wbasdk", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Microsoft\\Edge\\User Data", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Google\\Chrome\\User Data", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\NVIDIA\\DXCache", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\AMD", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\NVIDIA", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\NVIDIA Corporation", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\BraveSoftware", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Syncthing", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\NuGet", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\pnpm", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\tauri", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\NetBeans", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Packages", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Programs", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\VirtualStore", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Microsoft", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Google", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Steam", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\EpicGamesLauncher", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Ubisoft Game Launcher", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Riot Games", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\BattlEye", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Discord", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Hoard", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\dev.hoard.desktop", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\com.example.desktop", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\obsidian-updater", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\AMDInstallManager", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\.dartServer", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Tailscale", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Claude", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\OpenAI", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\D3DSCache", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\Discord\\Cache", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\Code\\Cache", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\Spotify", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\RenPy", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\Godot", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\LocalLow\\DefaultCompany", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\Goldberg UplayEmu Saves", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\.minecraft\\libraries", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\.minecraft\\resourcepacks", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\.minecraft\\shaderpacks", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\.minecraft\\stats", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\obsidian\\WebStorage", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\Vortex\\loot_prelude", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\Vortex\\metadb", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\OP Auto Clicker\\aclib", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\claude-code-router", OS_WINDOWS),
    ]

    sample_pos = list(pos_rows)
    rng.shuffle(sample_pos)

    def _push(raw_p: str, slug: str, os_i: int, src: str, weight: float = 1.0) -> None:
        cp = canonicalize_path(raw_p, strip_template_files=True)
        if cp.canonical_str in known_save_canons and src != "synth_wrong_slug":
            return
        k = (cp.canonical_str, slug)
        if k in seen:
            return
        seen.add(k)
        neg_rows.append({
            "raw_path": raw_p,
            "canonical_path": cp.canonical_str,
            "slug": slug,
            "os_kind": os_i,
            "label": 0,
            "source": src,
            "because": None,
            "weight": weight,
            "num_users": 0,
        })

    # 1. Dangerous & non-game roots with various slugs
    for raw_p, os_i in dangerous_paths:
        for _ in range(8):
            g = rng.choice(sample_pos)
            slug = rng.choice([g["slug"], "settings", "wine", "123", "wbasdk", "dev-hdd0", "b1"])
            _push(raw_p, slug, os_i, "synth_dangerous_or_nongame", 1.5)

    # 2. Mutate real game paths into hard negatives (sibling cache/config, backup mirror, Unreal Saved, install dir, wrong slug)
    n_pos = len(sample_pos)
    for idx, row in enumerate(sample_pos):
        if len(neg_rows) >= target_count:
            break
        cp = canonicalize_path(row["raw_path"], strip_template_files=True)
        if not cp.segments:
            continue
        slug = row["slug"]
        os_i = row["os_kind"]
        raw_clean = row["canonical_path"]
        mode = idx % 6

        if mode in (0, 1):
            # Replace leaf (or append) with config/cache/logs/mods/screenshots
            base_segs = cp.segments[:-1] if len(cp.segments) >= 2 else cp.segments
            junk = rng.choice(cache_names)
            mut = raw_clean.split("/")[0] + "/" + "/".join(base_segs + [junk])
            _push(mut, slug, os_i, "synth_sibling_junk", 1.1)

        elif mode == 2:
            # Backup mirror of real save (Wukong / NobodyT-bak / Profiles.backup shape)
            suf = rng.choice(backup_suffixes)
            leaf = cp.raw_segments[-1] if cp.raw_segments else "Saves"
            if leaf.startswith("<"):
                leaf = "SaveGames"
                base_segs = cp.segments[:-1]
            else:
                base_segs = cp.segments[:-1]
            mut = raw_clean.split("/")[0] + "/" + "/".join(base_segs + [leaf + suf])
            _push(mut, slug, os_i, "synth_backup_mirror", 1.3)

        elif mode == 3:
            # Unreal `Saved` container without `SaveGames`
            base_segs = cp.segments[:1] if cp.segments else [slug]
            mut = "<localappdata>/" + "/".join(base_segs + ["Saved"])
            _push(mut, slug, OS_WINDOWS, "synth_unreal_saved", 1.2)

        elif mode == 4:
            # Game install / engine directory (`<gamedir>/<game>/...`)
            game_dir = cp.segments[0] if cp.segments else slug
            tail = rng.choice(install_tails).replace("Game_Data", f"{game_dir}_Data")
            mut = f"<gamedir>/{game_dir}/{tail}"
            _push(mut, slug, os_i, "synth_install_dir", 1.1)

        elif mode == 5:
            # Wrong-game attribution: pair the path with a different game's slug.
            other = sample_pos[(idx + 137) % n_pos]
            if other["slug"] != slug:
                _push(row["raw_path"], other["slug"], os_i, "synth_wrong_slug", 0.9)

    return neg_rows


def scan_real_local_dir(dir_path: Path) -> Optional[Dict[str, float]]:
    """Scan a real directory on disk with the exact same cheap budget as Hoard."""
    if not dir_path.is_dir():
        return None
    files = 0
    subdirs = 0
    strong = 0
    strong_sub = 0
    weak = 0
    noisy = 0
    images = 0
    payload = 0
    sizes: List[int] = []
    newest_mtime = 0.0
    unknown_recent: Counter[str] = Counter()
    child_dirs_lower: Set[str] = set()
    child_files_lower: Set[str] = set()
    now = time.time()
    recent_cutoff = now - 180 * 86400

    try:
        entries = list(os.scandir(dir_path))
    except OSError:
        return None

    budget = 1024
    for e in entries[:budget]:
        try:
            is_link = e.is_symlink()
            if is_link:
                continue
            if e.is_dir(follow_symlinks=False):
                subdirs += 1
                child_dirs_lower.add(e.name.lower())
                # 1-2 levels down for strong saves
                try:
                    sub_b = 256
                    for se in os.scandir(e.path):
                        if sub_b <= 0:
                            break
                        sub_b -= 1
                        if se.is_file(follow_symlinks=False):
                            ext = se.name.rsplit(".", 1)[-1].lower() if "." in se.name else ""
                            if ext in STRONG_EXTS:
                                strong_sub += 1
                except OSError:
                    pass
            elif e.is_file(follow_symlinks=False):
                files += 1
                low_name = e.name.lower()
                child_files_lower.add(low_name)
                st = e.stat(follow_symlinks=False)
                sizes.append(st.st_size)
                if st.st_mtime > newest_mtime:
                    newest_mtime = st.st_mtime
                ext = low_name.rsplit(".", 1)[-1] if "." in low_name else ""
                if ext in STRONG_EXTS:
                    strong += 1
                elif ext in WEAK_EXTS:
                    weak += 1
                elif ext in NOISY_EXTS:
                    noisy += 1
                elif ext in IMAGE_EXTS:
                    images += 1
                elif ext in PAYLOAD_EXTS:
                    payload += 1
                elif ext and st.st_mtime >= recent_cutoff:
                    unknown_recent[ext] += 1
        except OSError:
            continue

    total_bytes = sum(sizes)
    med_bytes = float(np.median(sizes)) if sizes else 0.0
    is_empty = 1.0 if (files == 0 and subdirs == 0) else 0.0
    strong_total = strong + strong_sub
    unk_dom = max(unknown_recent.values(), default=0)
    has_strong_rot = 1.0 if (strong_total >= 3 or unk_dom >= 3) else 0.0
    noisy_only = 1.0 if (files > 0 and noisy == files and strong_total == 0 and weak == 0) else 0.0
    images_only = 1.0 if (files > 0 and images == files and strong_total == 0) else 0.0

    # Install / prefix heuristics matching junkdirs.rs
    has_install = 0.0
    if "drive_c" in child_dirs_lower and ("dosdevices" in child_dirs_lower or "system.reg" in child_files_lower):
        has_install = 1.0
    if any(m in child_files_lower for m in INSTALL_MARKERS):
        has_install = 1.0
    if any(d.endswith("_data") for d in child_dirs_lower):
        has_install = 1.0
    if payload >= 2:
        has_install = 1.0

    leaf_low = dir_path.name.lower()
    unreal_no_saves = 0.0
    if leaf_low == "saved" and ("config" in child_dirs_lower or "logs" in child_dirs_lower):
        if "savegames" not in child_dirs_lower:
            unreal_no_saves = 1.0

    has_better_sibling = 0.0
    if any(d in ("mods", "workshop", "shadercache", "dx12cache") for d in child_dirs_lower):
        has_better_sibling = 1.0
    if ends_with_backup_suffix(dir_path.name) and dir_path.parent.is_dir():
        try:
            for sib in os.scandir(dir_path.parent):
                if sib.is_dir() and sib.name != dir_path.name and not ends_with_backup_suffix(sib.name):
                    if dir_path.name.lower().startswith(sib.name.lower()[:4]):
                        has_better_sibling = 1.0
                        break
        except OSError:
            pass

    age_days = max(0.0, (now - newest_mtime) / 86400.0) if newest_mtime > 0 else 999.0

    return {
        "disk_exists": 1.0,
        "disk_is_empty": is_empty,
        "disk_log_files": math.log1p(files),
        "disk_log_subdirs": math.log1p(subdirs),
        "disk_log_total_bytes": math.log1p(total_bytes),
        "disk_log_median_bytes": math.log1p(med_bytes),
        "disk_strong_ext_ratio": strong_total / max(1, files + strong_sub),
        "disk_has_strong_rotating": has_strong_rot,
        "disk_weak_ext_ratio": weak / max(1, files),
        "disk_noisy_only": noisy_only,
        "disk_images_only": images_only,
        "disk_has_payload_or_install": has_install,
        "disk_newest_age_days": math.log1p(age_days),
        "disk_unreal_saved_no_savegames": unreal_no_saves,
        "disk_has_better_sibling": has_better_sibling,
        "correlation_hits": 0.0,
        "disk_has_save_subdir": 0.0,
    }


def synthesize_disk_profile(label: int, source: str, cp: CanonicalPath, rng: random.Random) -> Dict[str, float]:
    """Generate realistic, overlapping disk-feature vectors matching observed folders.

    Keeps genuine overlap between positives and negatives: real saves often contain only
    `.dat`/`.json` or proprietary extensions, while negatives (wrong-game attribution,
    backup mirrors, parent containers, generic app folders) can hold `.dat`/`.json`/`.sav` too.
    """
    leaf = cp.segments[-1] if cp.segments else ""

    def _save_like_disk() -> Dict[str, float]:
        arch = rng.random()
        if arch < 0.36:
            # Classic .sav/.sl2 saves: span tiny (1-30 KB) up to large RPG folders (180+ saves).
            if rng.random() < 0.30:
                files = rng.randint(1, 12)
                subdirs = rng.randint(0, 3)
                med_b = rng.uniform(500, 18_000)
            elif rng.random() < 0.30:
                files = rng.randint(30, 180)
                subdirs = rng.randint(0, 6)
                med_b = rng.uniform(20_000, 12_000_000)
            else:
                files = rng.randint(2, 45)
                subdirs = rng.randint(0, 4)
                med_b = rng.uniform(5_000, 5_000_000)
            strong_ratio = rng.uniform(0.3, 1.0)
            has_rot = 1.0 if files >= 3 else 0.0
            weak_ratio = rng.uniform(0.0, 0.25)
            noisy_only = 0.0
        elif arch < 0.58:
            # .dat/.bin/.profile or mixed extensions (including monolith and many-small-file shapes)
            if rng.random() < 0.15:
                # Swarm (Minecraft/Terraria chunks)
                files = rng.randint(80, 500)
                subdirs = rng.randint(2, 20)
                med_b = rng.uniform(1_000, 32_000)
            else:
                files = rng.randint(1, 60)
                subdirs = rng.randint(0, 8)
                med_b = rng.uniform(1_500, 10_000_000)
            strong_ratio = 0.0
            has_rot = 1.0 if (files >= 3 and rng.random() < 0.45) else 0.0
            weak_ratio = rng.uniform(0.1, 0.9)
            noisy_only = 0.0
        elif arch < 0.72:
            # JSON / XML / INI / TXT indie saves
            files = rng.randint(1, 30)
            subdirs = rng.randint(0, 4)
            strong_ratio = 0.0
            has_rot = 0.0
            weak_ratio = rng.uniform(0.0, 0.15)
            noisy_only = 1.0 if weak_ratio < 0.01 else 0.0
            med_b = rng.uniform(1_000, 500_000)
        elif arch < 0.90:
            # Proprietary unknown ext or .zip archives (Factorio, Planet S, Cell to Singularity, emulators)
            files = rng.randint(3, 180) if rng.random() < 0.35 else rng.randint(1, 35)
            subdirs = rng.randint(0, 8)
            strong_ratio = 0.0
            has_rot = 1.0 if (files >= 3 and rng.random() < 0.75) else 0.0
            weak_ratio = 0.0
            noisy_only = 0.0
            med_b = rng.uniform(2_000, 20_000_000)
        else:
            # Nested slots / subdirs or Monolith single huge save
            if rng.random() < 0.25:
                files = 1
                subdirs = rng.randint(0, 1)
                strong_ratio = 1.0
                has_rot = 0.0
                weak_ratio = 0.0
                med_b = rng.uniform(20_000_000, 700_000_000)
            else:
                files = rng.randint(2, 60)
                subdirs = rng.randint(1, 20)
                strong_ratio = rng.uniform(0.2, 1.0) if rng.random() < 0.65 else 0.0
                has_rot = 1.0 if (strong_ratio > 0 or files >= 3) else 0.0
                weak_ratio = rng.uniform(0.0, 0.3) if strong_ratio == 0 else 0.0
                med_b = rng.uniform(4_000, 10_000_000)
            noisy_only = 0.0

        total_b = med_b * max(1, files)
        age_d = rng.uniform(0.01, 180.0) if rng.random() < 0.80 else rng.uniform(180.0, 1200.0)
        corr = math.log1p(rng.randint(1, 500)) if rng.random() < 0.25 else 0.0
        has_sib = 1.0 if rng.random() < 0.04 else 0.0
        return {
            "disk_exists": 1.0,
            "disk_is_empty": 0.0,
            "disk_log_files": math.log1p(files),
            "disk_log_subdirs": math.log1p(subdirs),
            "disk_log_total_bytes": math.log1p(total_b),
            "disk_log_median_bytes": math.log1p(med_b),
            "disk_strong_ext_ratio": strong_ratio,
            "disk_has_strong_rotating": has_rot,
            "disk_weak_ext_ratio": weak_ratio,
            "disk_noisy_only": noisy_only,
            "disk_images_only": 0.0,
            "disk_has_payload_or_install": 0.0,
            "disk_newest_age_days": math.log1p(age_d),
            "disk_unreal_saved_no_savegames": 0.0,
            "disk_has_better_sibling": has_sib,
            "correlation_hits": corr,
            "disk_has_save_subdir": 0.0,
        }

    if label == 1:
        return _save_like_disk()

    # Label == 0: negatives with realistic overlap against positives.
    if "wrong_slug" in source or ("untracked" in source and rng.random() < 0.45):
        # Wrong-game attribution: the directory itself looks like a real save on disk.
        return _save_like_disk()

    if "mirror" in source or (cp.raw_segments and ends_with_backup_suffix(cp.raw_segments[-1])):
        files = rng.randint(4, 80)
        subdirs = rng.randint(2, 40)
        med_b = rng.uniform(20_000, 4_000_000)
        return {
            "disk_exists": 1.0,
            "disk_is_empty": 0.0,
            "disk_log_files": math.log1p(files),
            "disk_log_subdirs": math.log1p(subdirs),
            "disk_log_total_bytes": math.log1p(med_b * (files + subdirs * 2)),
            "disk_log_median_bytes": math.log1p(med_b),
            "disk_strong_ext_ratio": rng.uniform(0.3, 1.0),
            "disk_has_strong_rotating": 1.0,
            "disk_weak_ext_ratio": rng.uniform(0.0, 0.2),
            "disk_noisy_only": 0.0,
            "disk_images_only": 0.0,
            "disk_has_payload_or_install": 0.0,
            "disk_newest_age_days": math.log1p(rng.uniform(0.01, 30.0)),
            "disk_unreal_saved_no_savegames": 0.0,
            "disk_has_better_sibling": 1.0 if rng.random() < 0.85 else 0.0,
            "correlation_hits": math.log1p(rng.randint(1, 20)) if rng.random() < 0.45 else 0.0,
            "disk_has_save_subdir": 0.0,
        }

    if "unreal_saved" in source or leaf == "saved":
        files = rng.randint(0, 20)
        subdirs = rng.randint(2, 8)
        med_b = rng.uniform(1_000, 800_000)
        # Sometimes `Saved/` does contain SaveGames (repointed parent case), giving strong_sub > 0.
        has_nested = rng.random() < 0.35
        return {
            "disk_exists": 1.0,
            "disk_is_empty": 0.0,
            "disk_log_files": math.log1p(files),
            "disk_log_subdirs": math.log1p(subdirs),
            "disk_log_total_bytes": math.log1p(med_b * max(1, files + subdirs * 5)),
            "disk_log_median_bytes": math.log1p(med_b),
            "disk_strong_ext_ratio": rng.uniform(0.1, 0.5) if has_nested else 0.0,
            "disk_has_strong_rotating": 1.0 if has_nested else 0.0,
            "disk_weak_ext_ratio": rng.uniform(0.0, 0.2),
            "disk_noisy_only": 1.0 if (not has_nested and rng.random() < 0.55) else 0.0,
            "disk_images_only": 0.0,
            "disk_has_payload_or_install": 0.0,
            "disk_newest_age_days": math.log1p(rng.uniform(0.1, 90.0)),
            "disk_unreal_saved_no_savegames": 0.0 if has_nested else 1.0,
            "disk_has_better_sibling": 1.0 if rng.random() < 0.4 else 0.0,
            "correlation_hits": math.log1p(rng.randint(1, 5)) if has_nested else 0.0,
            "disk_has_save_subdir": 1.0 if has_nested else 0.0,
        }

    if "parent_container" in source:
        # Game container folder (`My Games/Fallout4`, `AppData/Local/HumanitZ`) holding a `Saves/` child.
        files = rng.randint(3, 50)
        subdirs = rng.randint(1, 5)
        med_b = rng.uniform(2_000, 3_000_000)
        return {
            "disk_exists": 1.0,
            "disk_is_empty": 0.0,
            "disk_log_files": math.log1p(files),
            "disk_log_subdirs": math.log1p(subdirs),
            "disk_log_total_bytes": math.log1p(med_b * files),
            "disk_log_median_bytes": math.log1p(med_b),
            "disk_strong_ext_ratio": rng.uniform(0.2, 0.8),
            "disk_has_strong_rotating": 1.0 if rng.random() < 0.6 else 0.0,
            "disk_weak_ext_ratio": rng.uniform(0.0, 0.2),
            "disk_noisy_only": 0.0,
            "disk_images_only": 0.0,
            "disk_has_payload_or_install": 0.0,
            "disk_newest_age_days": math.log1p(rng.uniform(0.1, 90.0)),
            "disk_unreal_saved_no_savegames": 0.0,
            "disk_has_better_sibling": 0.0,
            "correlation_hits": 0.0,
            "disk_has_save_subdir": 1.0,
        }

    if "install" in source or leaf.endswith("_data") or leaf in ("binaries", "win64", "paks", "content", "engine"):
        files = rng.randint(10, 500)
        subdirs = rng.randint(2, 40)
        med_b = rng.uniform(100_000, 80_000_000)
        return {
            "disk_exists": 1.0,
            "disk_is_empty": 0.0,
            "disk_log_files": math.log1p(files),
            "disk_log_subdirs": math.log1p(subdirs),
            "disk_log_total_bytes": math.log1p(med_b * files),
            "disk_log_median_bytes": math.log1p(med_b),
            "disk_strong_ext_ratio": 0.0,
            "disk_has_strong_rotating": 0.0,
            "disk_weak_ext_ratio": rng.uniform(0.0, 0.2),
            "disk_noisy_only": 0.0,
            "disk_images_only": 0.0,
            "disk_has_payload_or_install": 1.0 if rng.random() < 0.85 else 0.0,
            "disk_newest_age_days": math.log1p(rng.uniform(1.0, 365.0)),
            "disk_unreal_saved_no_savegames": 0.0,
            "disk_has_better_sibling": 1.0 if rng.random() < 0.3 else 0.0,
            "correlation_hits": 0.0,
            "disk_has_save_subdir": 0.0,
        }

    if "emucloud_stub" in source:
        files = rng.randint(1, 6)
        med_b = rng.uniform(10, 180)
        return {
            "disk_exists": 1.0,
            "disk_is_empty": 0.0,
            "disk_log_files": math.log1p(files),
            "disk_log_subdirs": math.log1p(rng.randint(0, 2)),
            "disk_log_total_bytes": math.log1p(med_b * files),
            "disk_log_median_bytes": math.log1p(med_b),
            "disk_strong_ext_ratio": 0.0,
            "disk_has_strong_rotating": 0.0,
            "disk_weak_ext_ratio": 0.0,
            "disk_noisy_only": 1.0,
            "disk_images_only": 0.0,
            "disk_has_payload_or_install": 0.0,
            "disk_newest_age_days": math.log1p(rng.uniform(0.1, 180.0)),
            "disk_unreal_saved_no_savegames": 0.0,
            "disk_has_better_sibling": 0.0,
            "correlation_hits": 0.0,
            "disk_has_save_subdir": 0.0,
        }

    if "no_snapshots" in source or (rng.random() < 0.10):
        return {
            "disk_exists": 1.0,
            "disk_is_empty": 1.0,
            "disk_log_files": 0.0,
            "disk_log_subdirs": 0.0,
            "disk_log_total_bytes": 0.0,
            "disk_log_median_bytes": 0.0,
            "disk_strong_ext_ratio": 0.0,
            "disk_has_strong_rotating": 0.0,
            "disk_weak_ext_ratio": 0.0,
            "disk_noisy_only": 0.0,
            "disk_images_only": 0.0,
            "disk_has_payload_or_install": 0.0,
            "disk_newest_age_days": math.log1p(999.0),
            "disk_unreal_saved_no_savegames": 0.0,
            "disk_has_better_sibling": 0.0,
            "correlation_hits": 0.0,
            "disk_has_save_subdir": 0.0,
        }

    if "screenshot" in leaf or "picture" in leaf:
        files = rng.randint(2, 150)
        med_b = rng.uniform(150_000, 4_000_000)
        return {
            "disk_exists": 1.0,
            "disk_is_empty": 0.0,
            "disk_log_files": math.log1p(files),
            "disk_log_subdirs": 0.0,
            "disk_log_total_bytes": math.log1p(med_b * files),
            "disk_log_median_bytes": math.log1p(med_b),
            "disk_strong_ext_ratio": 0.0,
            "disk_has_strong_rotating": 0.0,
            "disk_weak_ext_ratio": 0.0,
            "disk_noisy_only": 0.0,
            "disk_images_only": 1.0,
            "disk_has_payload_or_install": 0.0,
            "disk_newest_age_days": math.log1p(rng.uniform(0.1, 180.0)),
            "disk_unreal_saved_no_savegames": 0.0,
            "disk_has_better_sibling": 0.0,
            "correlation_hits": 0.0,
            "disk_has_save_subdir": 0.0,
        }

    if "config" in source or "config" in leaf or "settings" in leaf or "log" in leaf:
        files = rng.randint(1, 20)
        subdirs = rng.randint(0, 3)
        med_b = rng.uniform(300, 150_000)
        weak_r = rng.uniform(0.0, 0.3) if rng.random() < 0.25 else 0.0
        return {
            "disk_exists": 1.0,
            "disk_is_empty": 0.0,
            "disk_log_files": math.log1p(files),
            "disk_log_subdirs": math.log1p(subdirs),
            "disk_log_total_bytes": math.log1p(med_b * files),
            "disk_log_median_bytes": math.log1p(med_b),
            "disk_strong_ext_ratio": 0.0,
            "disk_has_strong_rotating": 0.0,
            "disk_weak_ext_ratio": weak_r,
            "disk_noisy_only": 1.0 if weak_r == 0.0 else 0.0,
            "disk_images_only": 0.0,
            "disk_has_payload_or_install": 0.0,
            "disk_newest_age_days": math.log1p(rng.uniform(0.05, 180.0)),
            "disk_unreal_saved_no_savegames": 0.0,
            "disk_has_better_sibling": 0.0,
            "correlation_hits": math.log1p(rng.randint(1, 4)) if rng.random() < 0.15 else 0.0,
            "disk_has_save_subdir": 0.0,
        }

    # Generic cache / shader / mods / non-game OS app folder
    files = rng.randint(2, 250)
    subdirs = rng.randint(0, 18)
    med_b = rng.uniform(1_000, 12_000_000)
    return {
        "disk_exists": 1.0,
        "disk_is_empty": 0.0,
        "disk_log_files": math.log1p(files),
        "disk_log_subdirs": math.log1p(subdirs),
        "disk_log_total_bytes": math.log1p(med_b * files),
        "disk_log_median_bytes": math.log1p(med_b),
        "disk_strong_ext_ratio": 0.0,
        "disk_has_strong_rotating": 0.0,
        "disk_weak_ext_ratio": rng.uniform(0.0, 0.4),
        "disk_noisy_only": 1.0 if rng.random() < 0.15 else 0.0,
        "disk_images_only": 0.0,
        "disk_has_payload_or_install": 1.0 if ("dangerous" in source and rng.random() < 0.35) else 0.0,
        "disk_newest_age_days": math.log1p(rng.uniform(0.1, 240.0)),
        "disk_unreal_saved_no_savegames": 0.0,
        "disk_has_better_sibling": 1.0 if ("mods" in leaf or "cache" in leaf) else 0.0,
        "correlation_hits": 0.0,
        "disk_has_save_subdir": 0.0,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    print("1/4 Loading Ludusavi catalog...")
    ludu_rows, ludu_canon_set = load_ludusavi_rows()
    print(f"    Ludusavi save rows: {len(ludu_rows)}")

    print("2/4 Loading production telemetry + PCGW revisions from SQLite (read-only)...")
    con = sqlite3.connect(f"file:{PCGW_SQLITE}?mode=ro", uri=True)
    prod_rows = load_prod_rows(con, ludu_canon_set)
    pcgw_rows = load_pcgw_rows(con, ludu_canon_set)
    con.close()
    print(f"    Prod rows (cleaned unique): {len(prod_rows)} (pos={sum(r['label']==1 for r in prod_rows)}, neg={sum(r['label']==0 for r in prod_rows)})")
    print(f"    PCGW rows: {len(pcgw_rows)} (pos={sum(r['label']==1 for r in pcgw_rows)}, neg={sum(r['label']==0 for r in pcgw_rows)})")

    # Combine real rows, giving precedence to prod > pcgw > ludusavi on duplicate (canonical_path, slug)
    merged: Dict[Tuple[str, str], Dict[str, Any]] = {}
    all_pos_canons: Set[str] = set(ludu_canon_set)
    for bucket in (ludu_rows, pcgw_rows, prod_rows):
        for r in bucket:
            if r["label"] == 1:
                all_pos_canons.add(r["canonical_path"])
            k = (r["canonical_path"], r["slug"])
            merged[k] = r

    real_rows = list(merged.values())
    pos_real = [r for r in real_rows if r["label"] == 1]
    neg_real = [r for r in real_rows if r["label"] == 0]
    print(f"    Merged real rows: {len(real_rows)} (pos={len(pos_real)}, neg={len(neg_real)})")

    print("3/4 Synthesizing hard-negative routes + positive emucloud/Unreal-codename variants...")
    target_synth = max(12000, min(22000, len(pos_real) // 2))
    synth_negs = generate_hard_negative_routes(pos_real, all_pos_canons, rng, target_count=target_synth)

    # Positive structural variants often underrepresented in Ludusavi templates:
    # (a) Steam-emulator wrapper `<wrapper>/<appid>/remote` saves (`<emucloud>/<numid>/remote`)
    # (b) Unreal internal project codenames (`FactoryGame`, `ShooterGame`, `OakGame`, `TSLGame`, `b1`)
    #     under `Saved/SaveGames` whose folder name intentionally does not match the store slug.
    synth_pos_variants: List[Dict[str, Any]] = []
    wrappers = ["GSE Saves", "Goldberg SteamEmu Saves", "RUNE", "CODEX", "TENOKE", "OnlineFix"]
    ue_codenames = ["FactoryGame", "ShooterGame", "OakGame", "TSLGame", "ProjectX", "ClientGame", "GameApp", "UEGame", "B1", "KuroGame"]
    pos_sample_for_aug = list(pos_real)
    rng.shuffle(pos_sample_for_aug)
    for i, r in enumerate(pos_sample_for_aug[:1200]):
        slug = r["slug"]
        if i < 600:
            w = rng.choice(wrappers)
            appid = str(rng.randint(100000, 3999999))
            tail = rng.choice(["remote", "remote/win64_save", "remote/saves"])
            raw_p = f"C:\\Users\\<user>\\AppData\\Roaming\\{w}\\{appid}\\{tail}"
            cp = canonicalize_path(raw_p)
            synth_pos_variants.append({
                "raw_path": raw_p, "canonical_path": cp.canonical_str, "slug": slug,
                "os_kind": OS_WINDOWS, "label": 1, "source": "synth_emucloud_pos",
                "because": None, "weight": 1.2, "num_users": 0,
            })
        else:
            code = rng.choice(ue_codenames)
            tail = rng.choice(["Saved/SaveGames", "Saved/SaveGames/<uid>", "Saved/STEAM/SaveGames"])
            raw_p = f"C:\\Users\\<user>\\AppData\\Local\\{code}\\{tail}"
            cp = canonicalize_path(raw_p)
            synth_pos_variants.append({
                "raw_path": raw_p, "canonical_path": cp.canonical_str, "slug": slug,
                "os_kind": OS_WINDOWS, "label": 1, "source": "synth_unreal_codename_pos",
                "because": None, "weight": 1.2, "num_users": 0,
            })

    # (c) Real Emulator title save folders across all major Hoard emulators (RPCS3, PCSX2, Dolphin,
    #     DuckStation, PPSSPP, Ryujinx, yuzu, Cemu, Vita3K, RetroArch, Citra, Flycast, mGBA, melonDS)
    emu_templates = [
        ("C:\\Users\\<user>\\AppData\\Roaming\\RPCS3\\dev_hdd0\\home\\00000001\\savedata\\BLUS30443-AUTOSAVE", "rpcs3-demon-souls", OS_WINDOWS),
        ("/home/<user>/.config/rpcs3/dev_hdd0/home/00000001/savedata/NPUB31136-DATA00", "rpcs3-persona-5", OS_LINUX),
        ("C:\\Users\\<user>\\Documents\\PCSX2\\memcards", "pcsx2-memcards", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\DuckStation\\memcards", "duckstation-memcards", OS_WINDOWS),
        ("C:\\Users\\<user>\\Documents\\PPSSPP\\PSP\\SAVEDATA\\ULUS10041DATA00", "ppsspp-monster-hunter", OS_WINDOWS),
        ("C:\\Users\\<user>\\Documents\\Dolphin Emulator\\GC\\USA\\Card A", "dolphin-melee", OS_WINDOWS),
        ("C:\\Users\\<user>\\Documents\\Dolphin Emulator\\Wii\\title\\00010000\\524d4745\\data", "dolphin-mario-galaxy", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\Ryujinx\\bis\\user\\save\\0000000000000001\\0", "ryujinx-zelda-totk", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\yuzu\\nand\\user\\save\\0000000000000000\\0000000000000001\\01007EF00011E000", "yuzu-zelda-botw", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\Cemu\\mlc01\\usr\\save\\00050000\\101c9500\\user\\80000001", "cemu-botw", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\Vita3K\\ux0\\user\\00\\savedata\\PCSA00017", "vita3k-gravity-rush", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\RetroArch\\saves", "retroarch-saves", OS_WINDOWS),
        ("/home/<user>/.config/retroarch/saves", "retroarch-saves-linux", OS_LINUX),
        ("C:\\Users\\<user>\\AppData\\Roaming\\Citra\\sdmc\\Nintendo 3DS\\00000000000000000000000000000000\\00000000000000000000000000000000\\title\\00040000\\00030800\\data\\00000001", "citra-mario-3d-land", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\Flycast\\data", "flycast-dreamcast", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\mGBA\\saves", "mgba-saves", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\melonDS\\saves", "melonds-saves", OS_WINDOWS),
        # (d) Engine-specific & Unicode / OneDrive real save paths (Ren'Py, Godot, RPG Maker, CJK, localized Docs)
        ("C:\\Users\\<user>\\AppData\\Roaming\\RenPy\\DDLC-1454445547", "doki-doki-renpy", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\Godot\\app_userdata\\Brotato", "brotato", OS_WINDOWS),
        ("/home/<user>/.local/share/godot/app_userdata/Dome Keeper", "dome-keeper", OS_LINUX),
        ("C:\\SteamLibrary\\steamapps\\common\\OMORI\\www\\save", "omori-rpgmaker", OS_WINDOWS),
        ("C:\\Users\\<user>\\OneDrive\\Documents\\My Games\\Skyrim Special Edition\\Saves", "skyrim-onedrive", OS_WINDOWS),
        ("C:\\Users\\<user>\\OneDrive\\Documentos\\Paradox Interactive\\Crusader Kings III\\save games", "ck3-onedrive-es", OS_WINDOWS),
        ("C:\\Users\\<user>\\Documents\\龍が如く\\セーブ", "yakuza-jp-cjk", OS_WINDOWS),
        ("C:\\Users\\<user>\\Documents\\Mis Juegos\\Expedición 33\\partidas", "expedicion-33-es", OS_WINDOWS),
        ("C:\\Users\\<user>\\Documents\\Meine Spiele\\Gothic\\Spielstaende", "gothic-de", OS_WINDOWS),
    ]
    for raw_p, slug_e, os_e in emu_templates:
        cp = canonicalize_path(raw_p)
        for rep in range(12):
            synth_pos_variants.append({
                "raw_path": raw_p, "canonical_path": cp.canonical_str, "slug": f"{slug_e}-{rep}",
                "os_kind": os_e, "label": 1, "source": "synth_emu_engine_pos",
                "because": None, "weight": 1.3, "num_users": 0,
            })

    # (e) Negative parent containers that have a `Saves/` child inside (`My Games/Game` when `My Games/Game/Saves` exists)
    for i, r in enumerate(pos_sample_for_aug[1500:2100]):
        cp = canonicalize_path(r["raw_path"], strip_template_files=True)
        if len(cp.segments) >= 2 and cp.segments[-1] in ("saves", "save", "savegames", "save games"):
            parent_str = cp.canonical_path if hasattr(cp, "canonical_path") else cp.canonical_str.rsplit("/", 1)[0]
            synth_negs.append({
                "raw_path": parent_str, "canonical_path": parent_str, "slug": r["slug"],
                "os_kind": r["os_kind"], "label": 0, "source": "synth_parent_container",
                "because": None, "weight": 1.1, "num_users": 0,
            })

    # Also add stub `<emucloud>/<numid>` negatives (0.1 KB empty/stub wrapper folders like GSE Saves\1426450)
    for i, r in enumerate(pos_sample_for_aug[1200:1500]):
        appid = str(rng.randint(100000, 3999999))
        raw_p = f"C:\\Users\\<user>\\AppData\\Roaming\\GSE Saves\\{appid}"
        cp = canonicalize_path(raw_p)
        synth_negs.append({
            "raw_path": raw_p, "canonical_path": cp.canonical_str, "slug": r["slug"],
            "os_kind": OS_WINDOWS, "label": 0, "source": "synth_emucloud_stub",
            "because": None, "weight": 1.0, "num_users": 0,
        })

    print(f"    Synthetic hard-negative routes: {len(synth_negs)}, positive variants: {len(synth_pos_variants)}")

    all_route_rows = real_rows + synth_pos_variants + synth_negs
    # Enrich each row with parsed `because` signals where available
    for r in all_route_rows:
        sig = parse_because_signals(r.get("because"))
        # Leave catalog_confidence as NaN when absent from telemetry so Model 1 cannot leak source.
        r["catalog_confidence"] = sig["catalog_confidence"]
        r["is_catalog_exact"] = sig["is_catalog_exact"]
        r["source_kind"] = float("nan")
        r["num_candidates"] = float("nan")
        r["candidate_rank"] = float("nan")
        r["is_real"] = 0 if r["source"].startswith("synth_") else 1

    df_route = pd.DataFrame(all_route_rows)
    df_route.to_parquet(OUT_DIR / "route_dataset.parquet", index=False)
    df_route.to_csv(OUT_DIR / "route_dataset.csv.gz", index=False, compression="gzip")

    print("4/4 Building Model 2 dataset (route + disk evidence)...")
    # Sample a balanced subset (up to 30k rows: all real prod + real pcgw_config + balanced ludusavi + hard negs)
    # and attach realistic disk profiles + real local Linux scans
    disk_rows: List[Dict[str, Any]] = []
    # Include all prod rows + all pcgw_config + sample of ludusavi & synth_negs
    prod_and_pcgw_neg = [r for r in all_route_rows if r["source"].startswith("prod_") or r["source"] == "pcgw_config_only"]
    other_pos = [r for r in all_route_rows if r["label"] == 1 and not r["source"].startswith("prod_")]
    other_neg = [r for r in all_route_rows if r["label"] == 0 and not r["source"].startswith("prod_") and r["source"] != "pcgw_config_only"]
    rng.shuffle(other_pos)
    rng.shuffle(other_neg)
    selected_for_disk = prod_and_pcgw_neg + other_pos[:14000] + other_neg[:12000]

    for r in selected_for_disk:
        cp = canonicalize_path(r["raw_path"], strip_template_files=(not r["source"].startswith("prod_")))
        dp = synthesize_disk_profile(r["label"], r["source"], cp, rng)
        # Assign realistic pipeline confidence distributions, including hard cases:
        # high-confidence negatives (mirrors, wrong folders) and medium/low-confidence real saves.
        if r["label"] == 1:
            conf = rng.choices([1.0, 0.5, 0.0], weights=[0.50, 0.35, 0.15])[0]
            cat_ex = 1.0 if (conf >= 0.5 and rng.random() < 0.55) else 0.0
        else:
            conf = rng.choices([1.0, 0.5, 0.0], weights=[0.20, 0.35, 0.45])[0]
            cat_ex = 1.0 if (conf >= 0.5 and rng.random() < 0.15) else 0.0

        # Honor observed signals from `because` when present.
        sig = parse_because_signals(r.get("because"))
        if not math.isnan(sig["catalog_confidence"]):
            conf = sig["catalog_confidence"]
        if not math.isnan(sig["is_catalog_exact"]):
            cat_ex = sig["is_catalog_exact"]
        if not math.isnan(sig["disk_is_empty"]) and sig["disk_is_empty"] == 1.0:
            dp["disk_is_empty"] = 1.0
            dp["disk_log_files"] = 0.0
            dp["disk_log_total_bytes"] = 0.0
            dp["disk_strong_ext_ratio"] = 0.0
            dp["disk_has_strong_rotating"] = 0.0
        if not math.isnan(sig["correlation_hits"]):
            dp["correlation_hits"] = sig["correlation_hits"]

        row_d = dict(r)
        row_d["catalog_confidence"] = conf
        row_d["is_catalog_exact"] = cat_ex
        row_d.update(dp)
        disk_rows.append(row_d)

    # Also scan real local non-save system/config/cache dirs on this Linux machine as genuine real-disk negatives
    local_neg_candidates = [
        Path.home() / ".config",
        Path.home() / ".cache",
        Path.home() / ".local/share/hoard",
    ]
    real_local_added = 0
    for base in local_neg_candidates:
        if not base.is_dir():
            continue
        try:
            for e in list(os.scandir(base))[:40]:
                if e.is_dir(follow_symlinks=False):
                    dp = scan_real_local_dir(Path(e.path))
                    if dp is None:
                        continue
                    cp = canonicalize_path(e.path)
                    disk_rows.append({
                        "raw_path": e.path,
                        "canonical_path": cp.canonical_str,
                        "slug": slugify_title(e.name),
                        "os_kind": OS_LINUX,
                        "label": 0,
                        "source": "real_local_linux_neg",
                        "because": None,
                        "weight": 1.5,
                        "num_users": 1,
                        "is_real": 1,
                        "catalog_confidence": rng.choice([0.0, 0.5]),
                        "is_catalog_exact": 0.0,
                        "source_kind": 6.0,
                        "num_candidates": 1.0,
                        "candidate_rank": 0.0,
                        **dp,
                    })
                    real_local_added += 1
        except OSError:
            pass

    df_disk = pd.DataFrame(disk_rows)
    df_disk.to_parquet(OUT_DIR / "disk_dataset.parquet", index=False)
    df_disk.to_csv(OUT_DIR / "disk_dataset.csv.gz", index=False, compression="gzip")

    stats = {
        "route_total": int(len(df_route)),
        "route_pos": int((df_route["label"] == 1).sum()),
        "route_neg": int((df_route["label"] == 0).sum()),
        "route_unique_slugs": int(df_route["slug"].nunique()),
        "route_by_source": df_route["source"].value_counts().to_dict(),
        "disk_total": int(len(df_disk)),
        "disk_pos": int((df_disk["label"] == 1).sum()),
        "disk_neg": int((df_disk["label"] == 0).sum()),
        "real_local_neg_scanned": real_local_added,
    }
    with open(OUT_DIR / "dataset_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("Dataset build complete:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
