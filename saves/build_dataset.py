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
PAYLOAD_EXTS = {
    "exe", "dll", "so", "dylib", "pak", "pak2", "ucas", "utoc", "msi", "cab", "pdb",
    "rpa", "vpk", "bsa", "ba2", "pck",
}
JUNK_EXTS = {
    "tmp", "temp", "bak", "old", "dmp", "mdmp", "crash", "cache", "lock", "lck",
    "vdf", "manifest", "url", "lnk", "bat", "cmd", "sh", "ps1", "reg", "db-wal", "db-shm",
    "dxil", "dxbc", "pso", "spv",
}
DEV_CODE_EXTS = {
    "rs", "py", "pyc", "pyo", "whl", "js", "mjs", "cjs", "ts", "tsx", "jsx",
    "c", "cc", "cpp", "cxx", "h", "hh", "hpp", "go", "java", "class", "jar",
    "cs", "swift", "kt", "rb", "php", "md", "rst", "toml", "yaml", "yml",
    "css", "scss", "html", "htm", "svg", "wasm", "woff", "woff2", "ttf", "otf",
    "eot", "pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "o", "a", "lib",
    "obj", "so", "dll", "dylib", "exe", "pdb", "cmake", "gradle", "sln",
    "csproj", "vcxproj",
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
    # A Mac game ships as a bundle; its data, and a visual novel's own `characters`, live there.
    mac_install_tails = [
        "Game.app/Contents/MacOS", "Game.app/Contents/Resources", "Game.app/Contents/Frameworks",
        "Game.app/Contents/Resources/Data/Managed", "Game.app/Contents/Resources/Data/StreamingAssets",
        "Game.app/Contents/PlugIns", "characters", "game/cache", "lib/py3-mac-universal",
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
        ("C:\\Users\\<user>\\AppData\\Local\\Microsoft\\GameDVR", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Microsoft\\VisualStudio\\18.0_9a4d47ad\\Search\\Index", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\LocalLow\\uTorrent.WebView2\\EBWebView\\Subresource Filter\\Unindexed Rules\\2026.12.11.3", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\Packages\\MicrosoftWindows.Client.CBS_cw5n1h2txyewy\\LocalState\\EBWebView\\Subresource Filter\\Unindexed Rules\\2026.12.11.3", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Roaming\\OpenSave.exe", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\DevTool\\terminal\\0.1.75.0\\serve", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\DevTool\\terminal\\0.1.75.0\\data", OS_WINDOWS),
        ("C:\\Users\\<user>\\AppData\\Local\\DevTool\\terminal\\0.1.75.0\\third_party\\pypkg", OS_WINDOWS),
        ("C:\\Users\\<user>\\Documents\\MyProject\\src", OS_WINDOWS),
        ("C:\\Users\\<user>\\Documents\\CodeRepo\\cmd\\app", OS_WINDOWS),
        ("C:\\Users\\<user>\\Documents\\gui\\imgui\\examples\\libs\\glfw", OS_WINDOWS),
        ("C:\\Program Files (x86)\\Steam\\steamapps\\common\\SomeGame\\D3D12", OS_WINDOWS),
        ("/home/<user>/.local/share/heronite/tools/dxvk", OS_LINUX),
        ("/home/<user>/.local/share/heronite/tools/dxvk-nvapi", OS_LINUX),
        ("/home/<user>/.local/share/heronite/tools/vkd3d", OS_LINUX),
        ("/home/<user>/.local/share/heronite/tools/bin", OS_LINUX),
        ("/home/<user>/.local/share/lutris/runtime/p7zip", OS_LINUX),
        ("/home/<user>/.local/share/lutris/runtime/dxvk-nvapi/v0.9.0", OS_LINUX),
        ("/home/<user>/.local/share/lutris/runtime/vkd3d/v2.14", OS_LINUX),
        ("/home/<user>/.local/share/lutris/runtime/innoextract-1.9-linux/bin", OS_LINUX),
        ("/home/<user>/.local/share/opentui/tree-sitter/languages", OS_LINUX),
        ("/home/<user>/.local/share/node/include/node", OS_LINUX),
        ("/home/<user>/.local/share/node/bin", OS_LINUX),
        ("/home/<user>/.config/gnome-profiles", OS_LINUX),
        ("/home/<user>/.config/libreoffice/4/user", OS_LINUX),
        ("/home/<user>/.config/opencode", OS_LINUX),
        ("/home/<user>/.config/gtk-4.0", OS_LINUX),
        ("/home/<user>/.config/google-chrome/WasmTtsEngine/20260528.1", OS_LINUX),
        ("/home/<user>/.config/google-chrome/PKIMetadata", OS_LINUX),
        ("/home/<user>/.config/tigervnc", OS_LINUX),
        ("/home/<user>/.config/transmission", OS_LINUX),
        # macOS: the same families, at the places a Mac keeps them.
        ("/Users/<user>", OS_MACOS),
        ("/Users/<user>/Documents", OS_MACOS),
        ("/Users/<user>/Desktop", OS_MACOS),
        ("/Users/<user>/Downloads", OS_MACOS),
        ("/Users/<user>/Library", OS_MACOS),
        ("/Users/<user>/Library/Application Support", OS_MACOS),
        ("/Users/<user>/Library/Caches", OS_MACOS),
        ("/Users/<user>/Library/Containers", OS_MACOS),
        ("/Users/<user>/Library/Preferences", OS_MACOS),
        ("/Users/<user>/Library/Group Containers/group.com.apple.notes", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Steam", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Steam/steamapps/common", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Steam/userdata", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Godot", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Godot/app_userdata", OS_MACOS),
        ("/Users/<user>/Library/RenPy", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Google/Chrome/Default", OS_MACOS),
        ("/Users/<user>/Library/Application Support/BraveSoftware/Brave-Browser/Default", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Firefox/Profiles", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Code/User", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Claude", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Codex", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Codex/segmentation_platform", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Codex/executor-plugins", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Cursor/User/workspaceStorage", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Slack/Service Worker", OS_MACOS),
        ("/Users/<user>/Library/Application Support/discord/Crashpad", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Epic", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Epic/EpicGamesLauncher", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Battle.net", OS_MACOS),
        ("/Users/<user>/Library/Application Support/CrossOver/Bottles", OS_MACOS),
        ("/Users/<user>/Library/Application Support/com.apple.sharedfilelist", OS_MACOS),
        ("/Applications/Steam.app/Contents/MacOS", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Steam/steamapps/common/SomeGame/SomeGame.app/Contents/Resources/Data", OS_MACOS),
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
            if os_i == OS_MACOS:
                mut = "/Users/<user>/Library/Application Support/Epic/" + "/".join(base_segs + ["Saved"])
                _push(mut, slug, OS_MACOS, "synth_unreal_saved", 1.2)
            else:
                mut = "<localappdata>/" + "/".join(base_segs + ["Saved"])
                _push(mut, slug, OS_WINDOWS, "synth_unreal_saved", 1.2)

        elif mode == 4:
            # Game install / engine directory (`<gamedir>/<game>/...`)
            game_dir = cp.segments[0] if cp.segments else slug
            if os_i == OS_MACOS:
                tail = rng.choice(mac_install_tails).replace("Game.app", f"{game_dir}.app")
            else:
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
    dev_code = 0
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
                            if ext in DEV_CODE_EXTS:
                                dev_code += 1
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
                if ext in DEV_CODE_EXTS:
                    dev_code += 1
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
                elif ext and ext not in DEV_CODE_EXTS and st.st_mtime >= recent_cutoff:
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
        "disk_top_files_zero": 1.0 if (files == 0 and subdirs >= 1) else 0.0,
        "disk_peek_signal": float("nan"),
        "disk_dev_code_ratio": min(1.0, dev_code / max(1, files + strong_sub)),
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
        # Simulate on-demand file peek on ~30% of saves. +1 needs a save-only format (GVAS,
        # Paradox/Factorio zip entries, `<SaveGame>` XML), which JSON/text and opaque saves rarely
        # have; those read as 0 (save vocabulary or plain binary).
        peek_sig = float("nan")
        if rng.random() < 0.30:
            p_hard = 0.55 if arch < 0.36 else 0.25 if arch < 0.58 else 0.15 if arch < 0.72 else 0.55 if arch < 0.90 else 0.45
            peek_sig = 1.0 if rng.random() < p_hard else 0.0
        # Real save folders like Minecraft/saves, REPO/saves, Cyberpunk 2077 store saves inside
        # slot/world subdirectories with zero top-level files.
        top_zero = 1.0 if (
            subdirs >= 1
            and ((arch >= 0.90 and rng.random() < 0.65) or (arch < 0.58 and rng.random() < 0.22))
        ) else 0.0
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
            "disk_top_files_zero": top_zero,
            "disk_peek_signal": peek_sig,
            "disk_dev_code_ratio": 0.0,
        }

    if label == 1:
        if source == "synth_contrastive_game_pos":
            # Contrastive positive for game-like names (e.g. Athena, Everything, Warp, Edge):
            # strong save evidence on disk must rescue real games even when the name overlaps an app.
            files = rng.randint(3, 40)
            subdirs = rng.randint(0, 4)
            med_b = rng.uniform(8_000, 4_000_000)
            strong_r = rng.uniform(0.45, 1.0)
            return {
                "disk_exists": 1.0,
                "disk_is_empty": 0.0,
                "disk_log_files": math.log1p(files),
                "disk_log_subdirs": math.log1p(subdirs),
                "disk_log_total_bytes": math.log1p(med_b * files),
                "disk_log_median_bytes": math.log1p(med_b),
                "disk_strong_ext_ratio": strong_r,
                "disk_has_strong_rotating": 1.0 if files >= 3 else 0.0,
                "disk_weak_ext_ratio": rng.uniform(0.0, 0.15) if strong_r < 0.9 else 0.0,
                "disk_noisy_only": 0.0,
                "disk_images_only": 0.0,
                "disk_has_payload_or_install": 0.0,
                "disk_newest_age_days": math.log1p(rng.uniform(0.01, 120.0)),
                "disk_unreal_saved_no_savegames": 0.0,
                "disk_has_better_sibling": 0.0,
                "correlation_hits": math.log1p(rng.randint(1, 50)) if rng.random() < 0.35 else 0.0,
                "disk_has_save_subdir": 0.0,
                "disk_top_files_zero": 1.0 if (subdirs >= 1 and rng.random() < 0.20) else 0.0,
                "disk_peek_signal": 1.0 if rng.random() < 0.35 else float("nan"),
                "disk_dev_code_ratio": 0.0,
            }
        if source == "synth_engine_userdata_pos" and rng.random() < 0.5:
            # Small engines write a slot as a few hundred bytes to a few KB of JSON or text
            # (Godot `user://`, LOVE). Kept to engine folders: the same shape anywhere else is
            # mostly app config, and teaching it globally doubled false TRACKs.
            prof = _save_like_disk()
            files = rng.randint(1, 12)
            med_b = rng.uniform(150, 8_000)
            weak_r = rng.uniform(0.0, 0.15)
            prof.update({
                "disk_log_files": math.log1p(files),
                "disk_log_subdirs": math.log1p(rng.randint(0, 2)),
                "disk_log_total_bytes": math.log1p(med_b * files),
                "disk_log_median_bytes": math.log1p(med_b),
                "disk_strong_ext_ratio": 0.0,
                "disk_has_strong_rotating": 0.0,
                "disk_weak_ext_ratio": weak_r,
                "disk_noisy_only": 1.0 if weak_r < 0.01 else 0.0,
                "disk_top_files_zero": 0.0,
                "disk_peek_signal": 0.0 if rng.random() < 0.35 else float("nan"),
            })
            return prof
        if source == "synth_launcher_id_pos":
            prof = _save_like_disk()
            if rng.random() < 0.70:
                prof["disk_peek_signal"] = 1.0
            return prof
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
            "disk_top_files_zero": 0.0,
            "disk_peek_signal": float("nan"),
            "disk_dev_code_ratio": 0.0,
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
            "disk_top_files_zero": 1.0 if files == 0 else 0.0,
            "disk_peek_signal": -1.0 if (not has_nested and rng.random() < 0.35) else float("nan"),
            "disk_dev_code_ratio": 0.0,
        }

    if "studio_container" in source:
        # Studio folder: nothing at the top, one or more game folders below whose files the
        # scan sees one and two levels down (`Guerrilla Games\<game>\UserHashDB.bin`).
        sub_files = rng.randint(1, 120)
        has_sub_strong = rng.random() < 0.45
        strong_r = rng.uniform(0.1, 0.7) if has_sub_strong else 0.0
        return {
            "disk_exists": 1.0,
            "disk_is_empty": 0.0,
            "disk_log_files": math.log1p(sub_files),
            "disk_log_subdirs": math.log1p(rng.randint(1, 8)),
            "disk_log_total_bytes": math.log1p(sub_files * rng.uniform(500, 4_000_000)),
            "disk_log_median_bytes": math.log1p(rng.uniform(16, 2_000_000)),
            "disk_strong_ext_ratio": strong_r,
            "disk_has_strong_rotating": 1.0 if (has_sub_strong and sub_files >= 3 and rng.random() < 0.7) else 0.0,
            "disk_weak_ext_ratio": rng.uniform(0.0, 0.7) if rng.random() < 0.6 else 0.0,
            "disk_noisy_only": 1.0 if (not has_sub_strong and rng.random() < 0.15) else 0.0,
            "disk_images_only": 0.0,
            "disk_has_payload_or_install": 0.0,
            "disk_newest_age_days": math.log1p(rng.uniform(0.1, 400.0)),
            "disk_unreal_saved_no_savegames": 0.0,
            "disk_has_better_sibling": 0.0,
            "correlation_hits": 0.0,
            "disk_has_save_subdir": 0.0,
            "disk_top_files_zero": 1.0 if rng.random() < 0.9 else 0.0,
            "disk_peek_signal": float("nan"),
            "disk_dev_code_ratio": 0.0,
        }

    if "game_content_neg" in source:
        # Shipped content: maps, music, data tables. Written at install or update time, no
        # executables of its own, often only text, images or audio.
        files = rng.randint(2, 400)
        noisy_only = 1.0 if rng.random() < 0.25 else 0.0
        images_only = 1.0 if (not noisy_only and rng.random() < 0.15) else 0.0
        return {
            "disk_exists": 1.0,
            "disk_is_empty": 0.0,
            "disk_log_files": math.log1p(files),
            "disk_log_subdirs": math.log1p(rng.randint(0, 20)),
            "disk_log_total_bytes": math.log1p(files * rng.uniform(2_000, 20_000_000)),
            "disk_log_median_bytes": math.log1p(rng.uniform(1_000, 20_000_000)),
            "disk_strong_ext_ratio": rng.uniform(0.01, 0.1) if rng.random() < 0.05 else 0.0,
            "disk_has_strong_rotating": 0.0,
            "disk_weak_ext_ratio": rng.uniform(0.0, 0.5) if not (noisy_only or images_only) else 0.0,
            "disk_noisy_only": noisy_only,
            "disk_images_only": images_only,
            "disk_has_payload_or_install": 1.0 if rng.random() < 0.10 else 0.0,
            "disk_newest_age_days": math.log1p(rng.uniform(7.0, 900.0)),
            "disk_unreal_saved_no_savegames": 0.0,
            "disk_has_better_sibling": 0.0,
            "correlation_hits": 0.0,
            "disk_has_save_subdir": 0.0,
            "disk_top_files_zero": 1.0 if rng.random() < 0.15 else 0.0,
            "disk_peek_signal": -1.0 if rng.random() < 0.25 else float("nan"),
            "disk_dev_code_ratio": 0.0,
        }

    if "parent_container" in source:
        # Game container folder (`My Games/Fallout4`, `AppData/Local/HumanitZ`) holding a `Saves/` child.
        top_zero = rng.random() < 0.55
        files = 0 if top_zero else rng.randint(1, 15)
        subdirs = rng.randint(1, 5)
        med_b = rng.uniform(2_000, 3_000_000)
        return {
            "disk_exists": 1.0,
            "disk_is_empty": 0.0,
            "disk_log_files": math.log1p(files if not top_zero else rng.randint(3, 50)),
            "disk_log_subdirs": math.log1p(subdirs),
            "disk_log_total_bytes": math.log1p(med_b * max(1, files)),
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
            "disk_top_files_zero": 1.0 if top_zero else 0.0,
            "disk_peek_signal": float("nan"),
            "disk_dev_code_ratio": 0.0,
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
            "disk_top_files_zero": 0.0,
            "disk_peek_signal": float("nan"),
            "disk_dev_code_ratio": rng.uniform(0.3, 0.9) if rng.random() < 0.6 else 0.0,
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
            "disk_top_files_zero": 0.0,
            "disk_peek_signal": -1.0 if rng.random() < 0.3 else float("nan"),
            "disk_dev_code_ratio": 0.0,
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
            "disk_top_files_zero": 0.0,
            "disk_peek_signal": float("nan"),
            "disk_dev_code_ratio": 0.0,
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
            "disk_top_files_zero": 0.0,
            "disk_peek_signal": float("nan"),
            "disk_dev_code_ratio": 0.0,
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
            "disk_top_files_zero": 0.0,
            "disk_peek_signal": -1.0 if rng.random() < 0.45 else float("nan"),
            "disk_dev_code_ratio": 0.0,
        }

    # Generic unlisted desktop/utility app, known commercial brand, or contrastive app negative
    # (depth-1 or depth-2 under AppData/XDG/Documents with app/cache/db/config files and no save ext).
    if any(k in source for k in (
        "unlisted_app_neg", "known_brand_neg", "contrastive_app_neg", "macos_app_neg",
        "electron_app_neg", "engine_editor_neg", "launcher_listing_neg",
    )):
        shape_r = rng.random()
        if shape_r < 0.32:
            # Vendor/app folder holding only a Cache/ or CacheData/ child with shader/junk/blob files
            # (`top_files == 0`, e.g. AMD/Cache/*.dxil, Athena/CacheData/*.bin).
            files = rng.randint(4, 80)
            subdirs = rng.randint(1, 4)
            med_b = rng.uniform(2_000, 1_200_000)
            is_shader_junk = rng.random() < 0.55
            weak_r = 0.0 if is_shader_junk else rng.uniform(0.15, 0.90)
            noisy = 1.0 if is_shader_junk else 0.0
            top_zero = 1.0
            peek_neg = -1.0 if rng.random() < 0.25 else (0.0 if rng.random() < 0.25 else float("nan"))
            dev_r = 0.0
        elif shape_r < 0.72:
            # Generic desktop/Electron/utility app data (json/ini/log/db/sqlite, mixed files).
            files = rng.randint(1, 90)
            subdirs = rng.randint(0, 8)
            med_b = rng.uniform(300, 2_500_000)
            weak_r = rng.uniform(0.05, 0.55) if rng.random() < 0.45 else 0.0
            noisy = 1.0 if (weak_r == 0.0 and rng.random() < 0.55) else 0.0
            top_zero = 1.0 if (subdirs >= 1 and rng.random() < 0.20) else 0.0
            peek_neg = -1.0 if rng.random() < 0.30 else (0.0 if rng.random() < 0.20 else float("nan"))
            dev_r = rng.uniform(0.1, 0.6) if rng.random() < 0.30 else 0.0
        else:
            # Heavy desktop/dev/browser app directory with binaries/assets/code/databases.
            files = rng.randint(10, 220)
            subdirs = rng.randint(1, 12)
            med_b = rng.uniform(1_000, 15_000_000)
            weak_r = rng.uniform(0.0, 0.45) if rng.random() < 0.50 else 0.0
            noisy = 1.0 if (weak_r == 0.0 and rng.random() < 0.35) else 0.0
            top_zero = 1.0 if rng.random() < 0.15 else 0.0
            peek_neg = -1.0 if rng.random() < 0.35 else (0.0 if rng.random() < 0.25 else float("nan"))
            dev_r = rng.uniform(0.3, 0.95) if rng.random() < 0.45 else 0.0
        # The peek is not infallible: an app shipping a GVAS asset or a game-named manifest reads +1.
        if rng.random() < 0.03:
            peek_neg = 1.0
        if "launcher_listing_neg" in source and rng.random() < 0.35:
            peek_neg = -1.0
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
            "disk_noisy_only": noisy,
            "disk_images_only": 0.0,
            "disk_has_payload_or_install": 0.0,
            "disk_newest_age_days": math.log1p(rng.uniform(0.1, 300.0)),
            "disk_unreal_saved_no_savegames": 0.0,
            "disk_has_better_sibling": 0.0,
            "correlation_hits": 0.0,
            "disk_has_save_subdir": 0.0,
            "disk_top_files_zero": top_zero,
            "disk_peek_signal": peek_neg,
            "disk_dev_code_ratio": dev_r,
        }

    # Generic cache / shader / mods / non-game OS or developer app folder
    is_dev_neg = "dev" in source or "code" in source or "nongame" in source
    files = rng.randint(2, 250)
    subdirs = rng.randint(0, 18)
    med_b = rng.uniform(1_000, 12_000_000)
    dev_ratio = rng.uniform(0.45, 1.0) if (is_dev_neg and rng.random() < 0.55) else 0.0
    peek_neg = -1.0 if (is_dev_neg and rng.random() < 0.35) else (0.0 if rng.random() < 0.15 else float("nan"))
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
        "disk_top_files_zero": 1.0 if (subdirs >= 1 and rng.random() < 0.20) else 0.0,
        "disk_peek_signal": peek_neg,
        "disk_dev_code_ratio": dev_ratio,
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
        # (e) macOS emulators and engines (`~/Library/Application Support/<emulator>/...`)
        ("/Users/<user>/Library/Application Support/RetroArch/saves", "retroarch-saves-mac", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Dolphin/GC/USA/Card A", "dolphin-melee-mac", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Dolphin/Wii/title/00010000/524d4745/data", "dolphin-galaxy-mac", OS_MACOS),
        ("/Users/<user>/Documents/PPSSPP/PSP/SAVEDATA/ULUS10041DATA00", "ppsspp-mac", OS_MACOS),
        ("/Users/<user>/Library/Application Support/rpcs3/dev_hdd0/home/00000001/savedata/BLUS30443-AUTOSAVE", "rpcs3-mac", OS_MACOS),
        ("/Users/<user>/Library/Application Support/PCSX2/memcards", "pcsx2-mac", OS_MACOS),
        ("/Users/<user>/Library/Application Support/DuckStation/memcards", "duckstation-mac", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Ryujinx/bis/user/save/0000000000000001/0", "ryujinx-mac", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Cemu/mlc01/usr/save/00050000/101c9500/user/80000001", "cemu-mac", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Vita3K/Vita3K/ux0/user/00/savedata/PCSA00017", "vita3k-mac", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Azahar/sdmc/Nintendo 3DS/00000000000000000000000000000000/00000000000000000000000000000000/title/00040000/00030800/data/00000001", "azahar-mac", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Flycast/data", "flycast-mac", OS_MACOS),
        ("/Users/<user>/Library/Application Support/mGBA/saves", "mgba-mac", OS_MACOS),
        ("/Users/<user>/Library/Application Support/melonDS/saves", "melonds-mac", OS_MACOS),
        ("/Users/<user>/Library/Application Support/OpenEmu/Save States/Nintendo (SNES)/Super Metroid", "openemu-mac", OS_MACOS),
        ("/Users/<user>/Library/Application Support/Godot/app_userdata/Brotato", "brotato-mac", OS_MACOS),
        ("/Users/<user>/Library/RenPy/DDLC-1454445547", "doki-doki-renpy-mac", OS_MACOS),
        ("/Users/<user>/Library/Application Support/LOVE/balatro", "balatro-love-mac", OS_MACOS),
    ]
    for raw_p, slug_e, os_e in emu_templates:
        cp = canonicalize_path(raw_p)
        for rep in range(12):
            synth_pos_variants.append({
                "raw_path": raw_p, "canonical_path": cp.canonical_str, "slug": f"{slug_e}-{rep}",
                "os_kind": os_e, "label": 1, "source": "synth_emu_engine_pos",
                "because": None, "weight": 1.3, "num_users": 0,
            })

    # (d2) Unlisted games under an engine's shared user-data folder (Godot, Ren'Py, LOVE) plus
    #      Unity and Unreal on macOS. Mostly macOS: the first real Mac run showed it had none.
    studios = ["Pixel Forge", "Moon Studio", "IndieCo", "Tiny Owl", "Red Fox Games", "Lumen", "Kettle Games", "Northbound"]
    for i, r in enumerate(pos_sample_for_aug[2100:2500]):
        title = r["slug"].replace("-", " ").title()
        os_e = OS_MACOS if i % 5 < 3 else (OS_WINDOWS if i % 5 == 3 else OS_LINUX)
        kind = i % 6
        tail_s = rng.choice(["", "/saves", "/saves", "/save"])
        if os_e == OS_MACOS:
            app_sup = "/Users/<user>/Library/Application Support"
            raw_e = [
                f"{app_sup}/Godot/app_userdata/{title}{tail_s}",
                f"/Users/<user>/Library/RenPy/{title.replace(' ', '')}-{rng.randint(1_000_000_000, 1_999_999_999)}",
                f"{app_sup}/LOVE/{title.lower().replace(' ', '')}{tail_s}",
                f"{app_sup}/{rng.choice(studios)}/{title}",
                f"{app_sup}/Epic/{title.replace(' ', '')}/Saved/SaveGames",
                f"/Users/<user>/Library/Containers/com.{r['slug'].replace('-', '')}.game/Data/Library/Application Support/{title}{tail_s}",
            ][kind]
        elif os_e == OS_WINDOWS:
            raw_e = [
                f"C:\\Users\\<user>\\AppData\\Roaming\\Godot\\app_userdata\\{title}{tail_s.replace('/', chr(92))}",
                f"C:\\Users\\<user>\\AppData\\Roaming\\RenPy\\{title.replace(' ', '')}-{rng.randint(1_000_000_000, 1_999_999_999)}",
                f"C:\\Users\\<user>\\AppData\\Roaming\\LOVE\\{title.lower().replace(' ', '')}",
                f"C:\\Users\\<user>\\AppData\\LocalLow\\{rng.choice(studios)}\\{title}",
                f"C:\\Users\\<user>\\AppData\\Local\\{title.replace(' ', '')}\\Saved\\SaveGames",
                f"C:\\Users\\<user>\\AppData\\Roaming\\Godot\\app_userdata\\{title}",
            ][kind]
        else:
            raw_e = [
                f"/home/<user>/.local/share/godot/app_userdata/{title}{tail_s}",
                f"/home/<user>/.renpy/{title.replace(' ', '')}-{rng.randint(1_000_000_000, 1_999_999_999)}",
                f"/home/<user>/.local/share/love/{title.lower().replace(' ', '')}",
                f"/home/<user>/.config/unity3d/{rng.choice(studios)}/{title}",
                f"/home/<user>/.local/share/godot/app_userdata/{title}",
                f"/home/<user>/.local/share/godot/app_userdata/{title}/saves",
            ][kind]
        cp = canonicalize_path(raw_e)
        synth_pos_variants.append({
            "raw_path": raw_e, "canonical_path": cp.canonical_str, "slug": r["slug"],
            "os_kind": os_e, "label": 1, "source": "synth_engine_userdata_pos",
            "because": None, "weight": 1.3, "num_users": 0,
        })

    # (d3) A launcher keeping each game's saves under an opaque id (`<launcher>/183496491694/saves`)
    #      named only by a file inside. The id folder itself is a container, and the launcher's
    #      library, cache and manifests are listings, never one game's save.
    launchers = ["GameHubX", "PlayDeck", "ArcadeBox", "LaunchPadPro", "GameVault", "PixelLauncher", "Nebula Games", "OpenGames"]
    for i, r in enumerate(pos_sample_for_aug[2500:2900]):
        os_l = (OS_MACOS, OS_WINDOWS, OS_LINUX)[i % 3]
        lname = rng.choice(launchers)
        gid = str(rng.randint(10**7, 10**13)) if rng.random() < 0.6 else "%016x" % rng.getrandbits(64)
        leaf_l = rng.choice(["saves", "save", "SaveData", "savegames"])
        if os_l == OS_MACOS:
            base_l = f"/Users/<user>/Library/Application Support/{lname}"
            sep = "/"
        elif os_l == OS_WINDOWS:
            base_l = f"C:\\Users\\<user>\\AppData\\{rng.choice(['Roaming', 'Local'])}\\{lname}"
            sep = "\\"
        else:
            base_l = f"/home/<user>/.local/share/{lname.lower().replace(' ', '-')}"
            sep = "/"
        mid = sep.join(["games", gid]) if rng.random() < 0.3 else gid
        for raw_l, lab, src in (
            (sep.join([base_l, mid, leaf_l]), 1, "synth_launcher_id_pos"),
            (sep.join([base_l, mid]), 0, "synth_parent_container"),
            (sep.join([base_l, rng.choice(["library", "manifests", "logs", "covers", "cache"])]), 0, "synth_launcher_listing_neg"),
            (sep.join([base_l, "cache", gid]), 0, "synth_launcher_listing_neg"),
        ):
            cp = canonicalize_path(raw_l)
            (synth_pos_variants if lab == 1 else synth_negs).append({
                "raw_path": raw_l, "canonical_path": cp.canonical_str, "slug": r["slug"],
                "os_kind": os_l, "label": lab, "source": src,
                "because": None, "weight": 1.3, "num_users": 0,
            })

    # (d4) Godot's editor data beside the games' `app_userdata`.
    godot_bases = [
        ("C:\\Users\\<user>\\AppData\\Roaming\\Godot", OS_WINDOWS),
        ("/home/<user>/.local/share/godot", OS_LINUX),
        ("/home/<user>/.config/godot", OS_LINUX),
        ("/Users/<user>/Library/Application Support/Godot", OS_MACOS),
    ]
    godot_editor_tails = [
        "feature_profiles", "script_templates", "script_templates/Node", "export_templates",
        "export_templates/4.3.stable", "projects", "text_editor_themes", "editor_layouts",
    ]
    for base_g, os_g in godot_bases:
        for tail_g in godot_editor_tails:
            raw_g = base_g + ("\\" + tail_g.replace("/", chr(92)) if os_g == OS_WINDOWS else "/" + tail_g)
            cp = canonicalize_path(raw_g)
            for rep_g in range(4):
                synth_negs.append({
                    "raw_path": raw_g, "canonical_path": cp.canonical_str, "slug": f"godot-editor-{rep_g}",
                    "os_kind": os_g, "label": 0, "source": "synth_engine_editor_neg",
                    "because": None, "weight": 1.5, "num_users": 0,
                })

    # (d5) Electron/Chromium desktop apps (AI assistants, editors, chat) on all three systems:
    #      their browser-engine internals and plugin trees read like data, and a Mac run TRACKed
    #      one (`Codex/segmentation_platform`).
    electron_apps = [
        "Codex", "Claude", "ChatGPT", "Cursor", "Code", "Windsurf", "Slack", "discord", "Notion",
        "Obsidian", "Figma", "Spotify", "Signal", "WhatsApp", "Microsoft Teams", "Postman",
        "LM Studio", "Ollama", "Zed", "Warp", "Linear", "Perplexity", "Loom", "Beeper",
    ]
    electron_tails = [
        "segmentation_platform", "Crashpad", "Crashpad/completed", "Session Storage",
        "Local Storage/leveldb", "IndexedDB/https_app.example.com_0.indexeddb.leveldb",
        "blob_storage/{uuid}", "Shared Dictionary/cache", "DawnGraphiteCache", "DawnWebGPUCache",
        "GPUCache", "Code Cache/js", "Service Worker/CacheStorage", "shared_proto_db", "Network",
        "WebStorage", "executor-plugins/{plugin}/{hash}", "executor-plugins/{plugin}",
        "plugins/{plugin}", "extensions/{plugin}-1.4.2", "sessions/{hash}", "logs", "models",
        "User/workspaceStorage/{hash}", "User/globalStorage", "Partitions/{plugin}", "Cookies",
    ]
    plugins = ["unified-computer-use", "browser-tools", "git-helper", "python-runner", "web-search", "file-indexer"]
    for idx_e in range(1500):
        app_e = rng.choice(electron_apps)
        tail_e = rng.choice(electron_tails).format(
            uuid="%08x-%04x-%04x" % (rng.getrandbits(32), rng.getrandbits(16), rng.getrandbits(16)),
            plugin=rng.choice(plugins),
            hash="%016x" % rng.getrandbits(64),
        )
        bucket_e = idx_e % 4
        if bucket_e <= 1:
            raw_e = f"/Users/<user>/Library/Application Support/{app_e}/{tail_e}"
            os_e = OS_MACOS
        elif bucket_e == 2:
            raw_e = f"C:\\Users\\<user>\\AppData\\Roaming\\{app_e}\\{tail_e.replace('/', chr(92))}"
            os_e = OS_WINDOWS
        else:
            raw_e = f"/home/<user>/.config/{app_e}/{tail_e}"
            os_e = OS_LINUX
        cp = canonicalize_path(raw_e)
        synth_negs.append({
            "raw_path": raw_e, "canonical_path": cp.canonical_str, "slug": slugify_title(app_e),
            "os_kind": os_e, "label": 0, "source": "synth_electron_app_neg",
            "because": None, "weight": 1.5, "num_users": 0,
        })

    # (d5b) Ren'Py keeps each game's saves in `<engine dir>\<Title>-<build id>`. Teaching that a
    #      studio folder is no game moved Doki Doki's `.renpy\DDLC-1454445547` from 0.90 to
    #      0.84, under the bar, on a real Linux laptop: more of them keep the shape learnt.
    for i, r in enumerate(pos_sample_for_aug[5300:5900]):
        name_r = r["slug"].replace("-", " ").title().replace(" ", "")
        build_r = rng.randint(1_000_000_000, 1_999_999_999)
        raw_r, os_r = [
            (f"/home/<user>/.renpy/{name_r}-{build_r}", OS_LINUX),
            (f"C:\\Users\\<user>\\AppData\\Roaming\\RenPy\\{name_r}-{build_r}", OS_WINDOWS),
            (f"/Users/<user>/Library/RenPy/{name_r}-{build_r}", OS_MACOS),
            (f"/home/<user>/.steam/steam/steamapps/compatdata/{rng.randint(200_000, 3_999_999)}/pfx/drive_c/users/steamuser/AppData/Roaming/RenPy/{name_r}-{build_r}", OS_LINUX),
        ][i % 4]
        cp = canonicalize_path(raw_r)
        synth_pos_variants.append({
            "raw_path": raw_r, "canonical_path": cp.canonical_str, "slug": r["slug"],
            "os_kind": os_r, "label": 1, "source": "synth_engine_userdata_pos",
            "because": None, "weight": 1.3, "num_users": 0,
        })

    # (d6) Studio and publisher folders holding one or more games (`Saved Games\Guerrilla Games`
    #      with both Horizons inside). The studio folder is a place to walk into, never a game.
    #      Most names are made up so the shape is learnt, not a list: next year's studio is not
    #      in any list today.
    real_studios = [
        "Ubisoft", "Guerrilla Games", "Rockstar Games", "Paradox Interactive", "CD Projekt Red",
        "Bethesda Softworks", "Saber", "Frontier Developments", "Kwalee", "Firaxis Games",
        "Bandai Namco", "Square Enix", "Capcom", "FromSoftware", "Remedy", "Larian Studios",
        "Klei", "Re-Logic", "Ninja Theory", "Avalanche Studios", "IO Interactive", "Codemasters",
        "Electronic Arts", "Activision", "2K Games", "Gearbox", "Obsidian", "Arkane Studios",
        "Supergiant Games", "Team Cherry", "Glimmerlight Games", "LandCrab", "Saber Interactive",
        "Focus Entertainment", "Devolver Digital", "Coffee Stain", "Hello Games", "Mojang Studios",
        "Warhorse Studios", "4A Games", "GSC Game World", "Haemimont Games", "Mohawk Games",
        "Wube Software", "Keen Software House", "Studio Wildcard", "Behaviour Interactive",
        "Techland", "People Can Fly", "Kojima Productions", "Sega", "Konami", "Atlus",
    ]
    studio_heads = [
        "Tidewater", "Nordlight", "Blue Heron", "Iron Lantern", "Copper Fox", "Quiet Harbor", "Ember",
        "Starfall", "Hollow Pine", "Glass Owl", "Red Kite", "Silver Birch", "Tin Moth", "Wild Orchard",
        "Paper Crane", "North Gate", "Crescent", "Driftwood", "Obsidian Bay", "Brass Beetle", "Cold Spring",
        "Amber Road", "Lantern Fish", "Mossy Stone", "Grey Wolf", "Velvet Sky", "Sunken Bell", "Pale Moon",
        "Twin Rivers", "High Meadow", "Last Light", "Small Planet", "Long Shadow", "Salt Flats", "Kestrel",
    ]
    studio_tails = [
        "Games", "Studios", "Interactive", "Entertainment", "Softworks", "Digital", "Labs",
        "Productions", "Works", "Game Studio", "Studio", "",
    ]
    syllables = ["vor", "kes", "mi", "ran", "tal", "zu", "bri", "on", "dal", "fen", "lo", "qua", "rix", "sel", "tor", "ula"]

    def _studio_name() -> str:
        roll = rng.random()
        if roll < 0.30:
            return rng.choice(real_studios)
        if roll < 0.70:
            return f"{rng.choice(studio_heads)} {rng.choice(studio_tails)}".strip()
        word = "".join(rng.choice(syllables) for _ in range(rng.randint(2, 3))).title()
        return f"{word} {rng.choice(studio_tails)}".strip()

    for i, r in enumerate(pos_sample_for_aug[2900:4100]):
        studio = _studio_name()
        title = r["slug"].replace("-", " ").title()
        os_s = (OS_WINDOWS, OS_WINDOWS, OS_LINUX, OS_MACOS)[i % 4]
        if os_s == OS_WINDOWS:
            base_s = rng.choice([
                "C:\\Users\\<user>\\Saved Games", "C:\\Users\\<user>\\Documents",
                "C:\\Users\\<user>\\Documents\\My Games", "C:\\Users\\<user>\\AppData\\Local",
                "C:\\Users\\<user>\\AppData\\Roaming", "C:\\Users\\<user>\\AppData\\LocalLow",
            ])
            sep_s = "\\"
        elif os_s == OS_LINUX:
            base_s = rng.choice(["/home/<user>/.local/share", "/home/<user>/.config/unity3d", "/home/<user>/.config"])
            sep_s = "/"
        else:
            base_s = rng.choice(["/Users/<user>/Library/Application Support", "/Users/<user>/Documents"])
            sep_s = "/"
        studio_dir = sep_s.join([base_s, studio])
        game_dir = sep_s.join([studio_dir, title])
        save_leaf = rng.choice(["Saves", "saves", "SaveGames", "save games", "Save"])
        for raw_s, lab, src in (
            (studio_dir, 0, "synth_studio_container"),
            (game_dir if i % 2 == 0 else sep_s.join([game_dir, save_leaf]), 1, "synth_studio_game_pos"),
        ):
            cp = canonicalize_path(raw_s)
            (synth_pos_variants if lab == 1 else synth_negs).append({
                "raw_path": raw_s, "canonical_path": cp.canonical_str, "slug": r["slug"],
                "os_kind": os_s, "label": lab, "source": src,
                "because": None, "weight": 1.3, "num_users": 0,
            })

    # (d7) What a game ships inside its install folder: maps, data, soundtracks, DLC content.
    #      A real PC listed ten `Maps` folders of one GOG install and Factorio's `data` and
    #      `_Soundtrack` as saves to review. Leaves never carry save words, so a real
    #      `<install>/saves` keeps its own examples.
    content_roots = [
        ("C:\\GOG Games", OS_WINDOWS), ("C:\\Games", OS_WINDOWS), ("D:\\Games", OS_WINDOWS),
        ("C:\\Program Files (x86)\\Steam\\steamapps\\common", OS_WINDOWS),
        ("C:\\Program Files\\Epic Games", OS_WINDOWS), ("D:\\SteamLibrary\\steamapps\\common", OS_WINDOWS),
        ("/home/<user>/.steam/steam/steamapps/common", OS_LINUX), ("/home/<user>/Games", OS_LINUX),
        ("/home/<user>/GOG Games", OS_LINUX),
    ]
    content_tails = [
        "Maps", "data", "Data/Maps", "_Soundtrack", "Soundtrack", "OST", "Music", "DLC_1/Maps",
        "DLC/{dlc}/Maps", "{dlc}/{dlc}/Maps", "Reference/Maps", "Reference/Maps/Hidden", "Localization",
        "lang", "Fonts", "Videos", "Movies", "Textures", "Shaders", "Audio", "Sounds", "Levels",
        "Tutorials", "Manual", "Extras", "Artbook", "Wallpapers", "Support", "{dlc}",
    ]
    dlc_names = ["Europa", "Interdimensional", "BluesScenarios", "Expansion1", "SeasonPass", "FrontierPack", "DLC_Io"]
    for i, r in enumerate(pos_sample_for_aug[4100:5300]):
        root_c, os_c = rng.choice(content_roots)
        title = r["slug"].replace("-", " ").title()
        tail_c = rng.choice(content_tails).format(dlc=rng.choice(dlc_names))
        sep_c = "\\" if os_c == OS_WINDOWS else "/"
        raw_c = sep_c.join([root_c, title, tail_c.replace("/", sep_c)])
        cp = canonicalize_path(raw_c)
        synth_negs.append({
            "raw_path": raw_c, "canonical_path": cp.canonical_str, "slug": r["slug"],
            "os_kind": os_c, "label": 0, "source": "synth_game_content_neg",
            "because": None, "weight": 1.2, "num_users": 0,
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

    # (f) Synthetic Windows & Linux desktop/developer/code/WebView2 negatives so the model
    # generalizes to non-game software trees without needing every app name hardcoded.
    dev_apps = [
        "CodeTool", "DevSuite", "AppClient", "SyncTool", "TerminalApp", "WebRunner",
        "NoteApp", "MediaHelper", "DriverSuite", "BuildAgent", "CloudDrive", "ChatDesktop",
        "BrowserApp", "PackageMgr", "RuntimeKit", "EditorPro",
    ]
    dev_tails_win = [
        "terminal/0.1.75.0/serve",
        "terminal/0.1.75.0/data",
        "terminal/0.1.75.0/third_party/pypkg",
        "EBWebView/Subresource Filter/Unindexed Rules/2026.12.11.3",
        "EBWebView/Subresource Filter/Indexed Rules/2026.12.11.3",
        "Search/Index",
        "runtime/dxvk/v2.4",
        "runtime/vkd3d/v2.14",
        "tools/bin",
        "include/node",
    ]
    dev_tails_docs = [
        "src", "cmd/app", "examples/libs/glfw", "imgui", "build/release", "target/debug",
    ]
    for idx_d in range(1200):
        app = rng.choice(dev_apps) + str(idx_d % 40)
        if idx_d >= 900:
            if idx_d < 1050:
                tail = rng.choice(dev_tails_win)
                raw_p = f"/Users/<user>/Library/Application Support/{app}/{tail}"
            else:
                tail = rng.choice(dev_tails_docs)
                raw_p = f"/Users/<user>/Documents/{app}/{tail}"
            os_i = OS_MACOS
        elif idx_d < 450:
            tail = rng.choice(dev_tails_win)
            base_r = rng.choice(["AppData\\Local", "AppData\\LocalLow", "AppData\\Roaming"])
            raw_p = f"C:\\Users\\<user>\\{base_r}\\{app}\\{tail.replace('/', chr(92))}"
            os_i = OS_WINDOWS
        elif idx_d < 700:
            tail = rng.choice(dev_tails_docs)
            raw_p = f"C:\\Users\\<user>\\Documents\\{app}\\{tail.replace('/', chr(92))}"
            os_i = OS_WINDOWS
        else:
            tail = rng.choice(dev_tails_win)
            base_r = rng.choice([".local/share", ".config"])
            raw_p = f"/home/<user>/{base_r}/{app.lower()}/{tail}"
            os_i = OS_LINUX
        cp = canonicalize_path(raw_p)
        synth_negs.append({
            "raw_path": raw_p, "canonical_path": cp.canonical_str, "slug": slugify_title(app),
            "os_kind": os_i, "label": 0, "source": "synth_dev_code_neg",
            "because": None, "weight": 1.6, "num_users": 0,
        })

    # (g) Generic depth-1 unlisted desktop/utility app folders across XDG/AppData/Documents.
    # Teaches Models 1 & 2 not to auto-TRACK an unlisted `<root>/<app>` folder lacking save evidence.
    util_prefixes = [
        "sys", "desk", "net", "clip", "mail", "note", "font", "icon", "theme", "panel",
        "tray", "audio", "vid", "cam", "pdf", "doc", "sync", "cloud", "key", "pass",
        "term", "shell", "mux", "mon", "stat", "log", "backup", "file", "arc", "img",
        "web", "proxy", "vpn", "ssh", "rdp", "vnc", "chat", "call", "meet", "cal",
        "task", "todo", "pom", "clock", "calc", "map", "feed", "rss", "book", "read",
    ]
    util_suffixes = [
        "ctl", "mon", "d", "ui", "app", "tool", "mgr", "hub", "box", "kit",
        "pad", "bar", "top", "view", "edit", "sync", "desk", "link", "cast", "drop",
        "note", "pass", "mail", "term", "fm", "wm", "dm", "conf", "rc", "svc",
    ]
    for idx_u in range(3500):
        name_u = f"{rng.choice(util_prefixes)}{rng.choice(['', '-', '_'])}{rng.choice(util_suffixes)}{idx_u % 29}"
        sub_tail = "" if (idx_u % 4 != 3) else "/" + rng.choice(["data", "state", "profiles", "db", "certificates", "sources", "workspace"])
        bucket = idx_u % 8
        if bucket == 6:
            raw_p = f"/Users/<user>/Library/Application Support/{name_u}{sub_tail}"
            os_i = OS_MACOS
        elif bucket == 7:
            vendor = f"com.{rng.choice(util_prefixes)}soft.{name_u.replace('-', '').replace('_', '')}"
            raw_p = rng.choice([
                f"/Users/<user>/Library/Application Support/{vendor}{sub_tail}",
                f"/Users/<user>/Library/Containers/{vendor}/Data/Library/Application Support/{name_u}{sub_tail}",
            ])
            os_i = OS_MACOS
        elif bucket == 0:
            raw_p = f"/home/<user>/.config/{name_u}{sub_tail}"
            os_i = OS_LINUX
        elif bucket == 1:
            raw_p = f"/home/<user>/.local/share/{name_u}{sub_tail}"
            os_i = OS_LINUX
        elif bucket == 2:
            raw_p = f"C:\\Users\\<user>\\AppData\\Local\\{name_u}{sub_tail.replace('/', chr(92))}"
            os_i = OS_WINDOWS
        elif bucket == 3:
            raw_p = f"C:\\Users\\<user>\\AppData\\Roaming\\{name_u}{sub_tail.replace('/', chr(92))}"
            os_i = OS_WINDOWS
        elif bucket == 4:
            raw_p = f"C:\\Users\\<user>\\AppData\\LocalLow\\{name_u}{sub_tail.replace('/', chr(92))}"
            os_i = OS_WINDOWS
        else:
            raw_p = f"C:\\Users\\<user>\\Documents\\{name_u}{sub_tail.replace('/', chr(92))}"
            os_i = OS_WINDOWS
        cp = canonicalize_path(raw_p)
        synth_negs.append({
            "raw_path": raw_p, "canonical_path": cp.canonical_str, "slug": slugify_title(name_u),
            "os_kind": os_i, "label": 0, "source": "synth_unlisted_app_neg",
            "because": None, "weight": 1.35, "num_users": 0,
        })

    # (h) Commercial/OS/desktop/driver/browser/dev brand negatives learned into model weights
    # instead of hardcoded blacklists in Rust (keeps `hoard_triage.bin` independent of `hoardd`).
    known_nongame_brands = [
        "AMD", "NVIDIA", "NVIDIA Corporation", "Intel", "Microsoft", "Google", "Google Chrome",
        "Chrome", "BraveSoftware", "Mozilla", "Firefox", "Waterfox", "LibreWolf", "Vivaldi",
        "Chromium", "CEF", "Thunderbird", "Discord", "Spotify", "Slack", "Telegram", "Teams",
        "WhatsApp", "OBS Studio", "Overwolf", "Syncthing", "Tailscale", "OneDrive", "Dropbox",
        "iCloud", "rclone", "MEGAsync", "Nextcloud", "qBittorrent", "uTorrent", "Transmission",
        "NuGet", "pnpm", "npm", "yarn", "uv", "pip", "cargo", "rustup", "Tauri", "NetBeans",
        "JetBrains", "VSCode", "VisualStudio", "CMakeTools", "Kotlin", "OpenAI", "Claude",
        "AnthropicClaude", "claude-code-router", "Windsurf", "Postman", "DBeaver", "GitKraken",
        "Hoard", "Steam", "EA Desktop", "GOG.com", "Battle.net", "Riot Games", "BattlEye",
        "EasyAntiCheat", "UnrealEngine", "Stardock", "ByteDance", "Speech", "TelemetryLogs",
        "Obsidian", "Vortex", "CurseForge", "NexusMods", "ModOrganizer", "ModOrganizer2",
        "AutoHotkey", "VirtualBox", "VMware", "Wireshark", "Blender Foundation", "Audacity",
        "HandBrake", "PowerToys", "ShareX", "Flameshot", "Elgato", "Corsair", "LogiOptionsPlus",
        "SteelSeries", "ArmouryCrate", "RivaTuner", "Playnite", "PrismLauncher", "MultiMC",
        "Modrinth", "ATLauncher", "Parsec", "ZeroTier", "WireGuard", "OpenVPN", "ProtonVPN",
        "NordVPN", "Mullvad", "Bitwarden", "1Password", "KeePass", "KeePassXC", "VeraCrypt",
        "Adobe", "Autodesk", "LibreOffice", "gtk-2.0", "gtk-3.0", "gtk-4.0", "gnome",
        "gnome-shell", "gnome-profiles", "gnome-remote-desktop", "nautilus", "pipewire",
        "ibus", "fcitx", "mesa", "tigervnc", "baloo", "akonadi", "kwallet", "okular", "kate",
        "konsole", "GIMP", "Inkscape", "VLC", "mpv", "flatpak", "snap", "lutris", "heronite",
        "heroic", "bottles", "protonup-qt", "winetricks", "gamemode", "mangohud", "OpenSave",
        "opencode", "opentui", "node", "nvm", "pyenv", "conda", "Docker", "Docker Desktop",
        "podman", "WinGet", "Squirrel", "Chocolatey", "Scoop", "MSYS2", "GitHub", "Cursor",
        "Zed", "Antigravity", "Gemini", "nvim", "neovim", "kitty", "alacritty", "wezterm",
        "Notion", "Figma", "UnityHub", "7-Zip", "WinRAR", "Voidtools", "Notepad++",
        "Sublime Text", "FileZilla", "PuTTY", "WinSCP", "HWiNFO", "CPU-Z", "GPU-Z",
        "Afterburner", "RTSS", "iCUE", "LGHUB", "Razer", "Synapse", "btop", "neofetch",
        "fastfetch", "xfce4", "Thunar", "remmina", "byobu", "Odoo", "grilo-plugins",
        "BitTorrentHelper", "OP Auto Clicker", "PyGPT", "Publishers",
    ]
    brand_tails = ["", "/Cache", "/Data", "/User Data", "/Config", "/Logs", "/Profiles", "/certificates", "/sources"]
    for brand in known_nongame_brands:
        b_slug = slugify_title(brand)
        # Emit depth-1 and depth-2 paths across Windows, Linux, and macOS so Layer A learns each brand cleanly.
        samples_b = [
            (f"C:\\Users\\<user>\\AppData\\Local\\{brand}", OS_WINDOWS),
            (f"C:\\Users\\<user>\\AppData\\Roaming\\{brand}", OS_WINDOWS),
            (f"C:\\Users\\<user>\\AppData\\LocalLow\\{brand}", OS_WINDOWS),
            (f"/home/<user>/.config/{brand.lower()}", OS_LINUX),
            (f"/home/<user>/.local/share/{brand.lower()}", OS_LINUX),
            (f"/Users/<user>/Library/Application Support/{brand}", OS_MACOS),
        ]
        for base_b, os_b in samples_b:
            cp = canonicalize_path(base_b)
            synth_negs.append({
                "raw_path": base_b, "canonical_path": cp.canonical_str, "slug": b_slug,
                "os_kind": os_b, "label": 0, "source": "synth_known_brand_neg",
                "because": None, "weight": 1.5, "num_users": 0,
            })
        for _ in range(4):
            base_b, os_b = rng.choice(samples_b)
            tail_b = rng.choice(brand_tails[1:])
            full_b = base_b + (tail_b.replace("/", "\\") if os_b == OS_WINDOWS else tail_b.lower())
            cp = canonicalize_path(full_b)
            synth_negs.append({
                "raw_path": full_b, "canonical_path": cp.canonical_str, "slug": b_slug,
                "os_kind": os_b, "label": 0, "source": "synth_known_brand_neg",
                "because": None, "weight": 1.3, "num_users": 0,
            })

    # (i) Contrastive game-like-named apps vs real games with the EXACT same name
    # (e.g. Athena, Everything, Warp, Edge, Origin, Vanguard, Eclipse, Evolution, Strata, Sunshine).
    # Forces the model to rely on save structure & disk evidence rather than blindly banning or tracking names.
    ambiguous_game_app_names = [
        "Athena", "FreeToken", "Everything", "Warp", "Edge", "Origin", "Vanguard",
        "Eclipse", "Evolution", "Strata", "Sunshine", "Horizon", "Apex", "Nova",
        "Pulse", "Spark", "Prism", "Atlas", "Titan", "Helios", "Valkyrie",
        "Phoenix", "Catalyst", "Vector", "Matrix", "Nexus", "Zenith", "Chronos",
        "Aether", "Onyx", "Code", "Opera", "Zoom", "Pub", "Comms", "Embody",
    ]
    for amb in ambiguous_game_app_names:
        a_slug = slugify_title(amb)
        # App-shaped negatives (no save files, depth-1 or app subdirs)
        neg_variants_a = [
            (f"C:\\Users\\<user>\\AppData\\Local\\{amb}", OS_WINDOWS),
            (f"C:\\Users\\<user>\\AppData\\Roaming\\{amb}", OS_WINDOWS),
            (f"C:\\Users\\<user>\\AppData\\Local\\{amb}\\CacheData", OS_WINDOWS),
            (f"C:\\Users\\<user>\\AppData\\Local\\{amb}\\data", OS_WINDOWS),
            (f"C:\\Users\\<user>\\AppData\\Local\\{amb}\\User Data", OS_WINDOWS),
            (f"C:\\Users\\<user>\\Documents\\{amb}", OS_WINDOWS),
            (f"/home/<user>/.config/{amb.lower()}", OS_LINUX),
            (f"/home/<user>/.local/share/{amb.lower()}", OS_LINUX),
            (f"/home/<user>/.local/share/{amb.lower()}/data", OS_LINUX),
            (f"/Users/<user>/Library/Application Support/{amb}", OS_MACOS),
        ]
        for raw_a, os_a in neg_variants_a:
            cp = canonicalize_path(raw_a)
            synth_negs.append({
                "raw_path": raw_a, "canonical_path": cp.canonical_str, "slug": f"contrast-app-{a_slug}",
                "os_kind": os_a, "label": 0, "source": "synth_contrastive_app_neg",
                "because": None, "weight": 1.6, "num_users": 0,
            })
        # Real-game positives with the exact same name (save subdirs or strong save files on disk)
        pos_variants_a = [
            (f"C:\\Users\\<user>\\AppData\\Local\\{amb}\\Saves", OS_WINDOWS),
            (f"C:\\Users\\<user>\\AppData\\Local\\{amb}\\Saved\\SaveGames", OS_WINDOWS),
            (f"C:\\Users\\<user>\\AppData\\LocalLow\\IndieStudio\\{amb}\\Saves", OS_WINDOWS),
            (f"C:\\Users\\<user>\\AppData\\LocalLow\\IndieStudio\\{amb}", OS_WINDOWS),
            (f"C:\\Users\\<user>\\AppData\\Roaming\\{amb}\\saves", OS_WINDOWS),
            (f"C:\\Users\\<user>\\Documents\\My Games\\{amb}\\Saves", OS_WINDOWS),
            (f"C:\\Users\\<user>\\Saved Games\\{amb}", OS_WINDOWS),
            (f"C:\\Users\\<user>\\AppData\\Local\\{amb}", OS_WINDOWS),
            (f"/home/<user>/.local/share/{amb.lower()}/saves", OS_LINUX),
            (f"/home/<user>/.config/{amb.lower()}/saves", OS_LINUX),
            (f"/Users/<user>/Library/Application Support/{amb}/Saves", OS_MACOS),
            (f"/Users/<user>/Library/Containers/com.indie.{a_slug}/Data/Library/Application Support/{amb}/Saves", OS_MACOS),
        ]
        for raw_a, os_a in pos_variants_a:
            cp = canonicalize_path(raw_a)
            synth_pos_variants.append({
                "raw_path": raw_a, "canonical_path": cp.canonical_str, "slug": f"contrast-game-{a_slug}",
                "os_kind": os_a, "label": 1, "source": "synth_contrastive_game_pos",
                "because": None, "weight": 1.4, "num_users": 0,
            })

    # (j) macOS-specific OS/desktop apps (Library/Application Support & Library/Caches) vs
    #     macOS native/sandboxed game saves so the model differentiates macOS cleanly.
    macos_only_apps = [
        "Raycast", "Alfred", "iTerm2", "Homebrew", "Arc", "Bartender", "Rectangle",
        "Stats", "Karabiner-Elements", "LinearMouse", "Maccy", "Amethyst", "OrbStack",
        "TablePlus", "Transmit", "Pixelmator", "Sketch", "Xcode", "CleanShot", "Shottr",
        "BetterTouchTool", "BetterDisplay", "Hidden Bar", "Ice", "Proxyman", "Insomnia",
        "MobileSync", "CloudDocs", "AddressBook", "CrashReporter", "CallHistoryDB",
        "Dock", "Knowledge", "FileProvider", "SyncServices", "HomeKit", "Spotlight",
        "com.apple.TCC", "com.apple.Safari", "com.apple.sharedfilelist", "com.apple.bird",
        "Codex", "Claude", "ChatGPT", "Cursor", "Code", "Slack", "discord", "zoom.us",
        "Microsoft Teams", "Notion", "Obsidian", "Figma", "Spotify", "Google", "Firefox",
        "BraveSoftware", "Signal", "WhatsApp", "1Password", "Docker", "JetBrains", "Postman",
        "Warp", "Zed", "LM Studio", "Ollama", "Telegram Desktop", "Microsoft", "Adobe", "Mozilla",
        "Battle.net", "GOG.com", "Keka", "The Unarchiver", "AppCleaner", "Magnet", "Hammerspoon",
        "Logi", "Elgato", "Tailscale", "Syncthing", "VLC", "IINA", "Transmission", "Sublime Text",
    ]
    macos_app_tails = ["", "/Backup", "/Data", "/Cache", "/Logs", "/Extensions", "/Plugins", "/State"]
    for mapp in macos_only_apps:
        mslug = slugify_title(mapp)
        base_m = f"/Users/<user>/Library/Application Support/{mapp}"
        for tail_m in [macos_app_tails[0]] + rng.sample(macos_app_tails[1:], 2):
            raw_m = base_m + tail_m
            cp = canonicalize_path(raw_m)
            synth_negs.append({
                "raw_path": raw_m, "canonical_path": cp.canonical_str, "slug": f"mac-app-{mslug}",
                "os_kind": OS_MACOS, "label": 0, "source": "synth_macos_app_neg",
                "because": None, "weight": 1.5, "num_users": 0,
            })
        # Also sample macOS Library/Caches & Library/Saved Application State negatives.
        for sys_base in (
            f"/Users/<user>/Library/Caches/{mapp}",
            f"/Users/<user>/Library/Saved Application State/com.vendor.{mslug}.savedState",
        ):
            cp = canonicalize_path(sys_base)
            synth_negs.append({
                "raw_path": sys_base, "canonical_path": cp.canonical_str, "slug": f"mac-app-{mslug}",
                "os_kind": OS_MACOS, "label": 0, "source": "synth_macos_app_neg",
                "because": None, "weight": 1.3, "num_users": 0,
            })

    # macOS sandboxed and native game save positives (App Support, Containers, Documents, Steam).
    for r in pos_sample_for_aug[:350]:
        slug = r["slug"]
        title_dir = slug.replace("-", " ").title()
        choice = rng.random()
        if choice < 0.45:
            raw_m = f"/Users/<user>/Library/Application Support/{title_dir}/Saves"
        elif choice < 0.70:
            raw_m = f"/Users/<user>/Library/Containers/com.studio.{slug.replace('-', '')}/Data/Library/Application Support/{title_dir}/Saves"
        elif choice < 0.88:
            raw_m = f"/Users/<user>/Documents/{title_dir}/save games"
        else:
            appid = str(rng.randint(100000, 3999999))
            raw_m = f"/Users/<user>/Library/Application Support/Steam/userdata/12345678/{appid}/remote"
        cp = canonicalize_path(raw_m)
        synth_pos_variants.append({
            "raw_path": raw_m, "canonical_path": cp.canonical_str, "slug": slug,
            "os_kind": OS_MACOS, "label": 1, "source": "synth_macos_game_pos",
            "because": None, "weight": 1.3, "num_users": 0,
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

    print("4/5 Building Model 2 dataset (route + disk evidence, with catalog dropout)...")
    # Sample a balanced subset (all real prod + real pcgw_config + balanced ludusavi + hard negs)
    # and attach realistic disk profiles + real local Linux scans.
    disk_rows: List[Dict[str, Any]] = []
    prod_and_pcgw_neg = [r for r in all_route_rows if r["source"].startswith("prod_") or r["source"] == "pcgw_config_only"]
    priority_sources = {
        "synth_known_brand_neg", "synth_contrastive_app_neg", "synth_contrastive_game_pos",
        "synth_unlisted_app_neg", "synth_dev_code_neg", "synth_macos_app_neg", "synth_macos_game_pos",
        "synth_electron_app_neg", "synth_engine_editor_neg", "synth_engine_userdata_pos",
        "synth_launcher_id_pos", "synth_launcher_listing_neg",
    }
    priority_rows = [r for r in all_route_rows if r["source"] in priority_sources]
    other_pos = [r for r in all_route_rows if r["label"] == 1 and not r["source"].startswith("prod_") and r["source"] not in priority_sources]
    other_neg = [r for r in all_route_rows if r["label"] == 0 and not r["source"].startswith("prod_") and r["source"] != "pcgw_config_only" and r["source"] not in priority_sources]
    rng.shuffle(other_pos)
    rng.shuffle(other_neg)
    selected_for_disk = prod_and_pcgw_neg + priority_rows + other_pos[:16500] + other_neg[:12500]

    for r in selected_for_disk:
        cp = canonicalize_path(r["raw_path"], strip_template_files=(not r["source"].startswith("prod_")))
        dp = synthesize_disk_profile(r["label"], r["source"], cp, rng)
        # 40% catalog-dropout: simulate autonomous explorer / unlisted games with no prior catalog confidence.
        # Unlisted/brand/contrastive app negatives always have no catalog hit (`cat_ex = 0`, `conf = NaN` or `0.0`).
        # Contrastive game positives are mostly unlisted (`conf = NaN`, `cat_ex = 0`) so strong disk signals rescue them.
        if r["source"] in (
            "synth_unlisted_app_neg", "synth_known_brand_neg", "synth_contrastive_app_neg", "synth_macos_app_neg",
            "synth_electron_app_neg", "synth_engine_editor_neg", "synth_launcher_listing_neg",
        ):
            conf = float("nan") if rng.random() < 0.85 else 0.0
            cat_ex = 0.0
        elif r["source"] == "synth_launcher_id_pos":
            # Named by the peek, never by a catalog template: the explorer passes no confidence.
            conf = float("nan")
            cat_ex = 0.0
        elif r["source"] in ("synth_contrastive_game_pos", "synth_macos_game_pos", "synth_engine_userdata_pos"):
            if rng.random() < 0.70:
                conf = float("nan")
                cat_ex = 0.0
            else:
                conf = rng.choice([0.5, 1.0])
                cat_ex = 1.0 if rng.random() < 0.5 else 0.0
        elif rng.random() < 0.40:
            conf = float("nan")
            cat_ex = 0.0 if rng.random() < 0.70 else float("nan")
        elif r["label"] == 1:
            conf = rng.choices([1.0, 0.5, 0.0], weights=[0.45, 0.38, 0.17])[0]
            cat_ex = 1.0 if (conf >= 0.5 and rng.random() < 0.50) else 0.0
        else:
            conf = rng.choices([1.0, 0.5, 0.0], weights=[0.20, 0.35, 0.45])[0]
            cat_ex = 1.0 if (conf >= 0.5 and rng.random() < 0.12) else 0.0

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

    # Scan real local non-save desktop/dev/config/cache dirs on this Linux machine (BFS depth 1..3),
    # skipping real game directories so genuine saves are never mislabeled, with an equal per-base budget.
    skip_game_top = {"openttd", "steam", "saved games", "retroarch", "rpcs3", "dolphin-emu", "pcsx2", "ppsspp", "duckstation", "ryujinx", "yuzu", "cemu", "citra-emu", "mgba", "melonds"}
    local_neg_bases = [
        (Path.home() / ".config", 160),
        (Path.home() / ".local/share", 200),
        (Path.home() / ".cache", 120),
    ]
    real_local_added = 0
    real_local_neg_rows: List[Dict[str, Any]] = []

    for base, base_cap in local_neg_bases:
        if not base.is_dir():
            continue
        base_added = 0
        queue: List[Tuple[Path, int, str]] = [(base, 1, "")]
        q_idx = 0
        while q_idx < len(queue) and base_added < base_cap:
            cur_dir, depth, top_slug = queue[q_idx]
            q_idx += 1
            if depth > 3:
                continue
            try:
                entries = list(os.scandir(cur_dir))
            except OSError:
                continue
            cap = 120 if depth == 1 else 16
            for e in entries[:cap]:
                if base_added >= base_cap:
                    break
                try:
                    if e.is_symlink() or not e.is_dir(follow_symlinks=False):
                        continue
                    low = e.name.lower()
                    if depth == 1 and (low in skip_game_top or low.startswith(".")):
                        continue
                    if low in (".git", "node_modules", ".venv", "__pycache__"):
                        continue
                    cur_slug = slugify_title(e.name) if depth == 1 else top_slug
                    dp = scan_real_local_dir(Path(e.path))
                    if dp is None:
                        continue
                    cp = canonicalize_path(e.path)
                    row_neg = {
                        "raw_path": e.path,
                        "canonical_path": cp.canonical_str,
                        "slug": f"local-neg-{cur_slug}",
                        "os_kind": OS_LINUX,
                        "label": 0,
                        "source": "real_local_linux_neg",
                        "because": None,
                        "weight": 1.6,
                        "num_users": 1,
                        "is_real": 1,
                        "catalog_confidence": float("nan") if rng.random() < 0.75 else rng.choice([0.0, 0.5]),
                        "is_catalog_exact": 0.0,
                        "source_kind": float("nan"),
                        "num_candidates": float("nan"),
                        "candidate_rank": float("nan"),
                        **dp,
                    }
                    disk_rows.append(row_neg)
                    real_local_neg_rows.append(row_neg)
                    base_added += 1
                    real_local_added += 1
                    if depth < 3:
                        queue.append((Path(e.path), depth + 1, cur_slug))
                except OSError:
                    continue

    df_disk = pd.DataFrame(disk_rows)
    df_disk.to_parquet(OUT_DIR / "disk_dataset.parquet", index=False)
    df_disk.to_csv(OUT_DIR / "disk_dataset.csv.gz", index=False, compression="gzip")

    print("5/5 Building Model 3 dataset (explorer DESCEND head: true save ancestors vs stops)...")
    # Positive (y_descend = 1): real ancestor/container directories of known save paths.
    # Negative (y_descend = 0): leaf saves (already arrived), non-game desktop/dev apps, dead-end junk.
    descend_rows: List[Dict[str, Any]] = []
    seen_anc: Set[Tuple[str, str]] = set()
    save_leaf_names = {"save", "saves", "savegame", "savegames", "save games", "savedata", "remote"}

    pos_for_anc = list(pos_real) + synth_pos_variants
    rng.shuffle(pos_for_anc)
    for r in pos_for_anc[:14000]:
        cp = canonicalize_path(r["raw_path"], strip_template_files=(not r["source"].startswith("prod_")))
        if len(cp.segments) < 2:
            continue
        root_tok = cp.canonical_str.split("/")[0]
        # Walk every proper ancestor under the root (`depth 1 .. len-1`)
        for end in range(1, len(cp.segments)):
            anc_segs = cp.segments[:end]
            anc_str = root_tok + "/" + "/".join(anc_segs)
            key = (anc_str, r["slug"])
            if key in seen_anc:
                continue
            seen_anc.add(key)
            cp_anc = canonicalize_path(anc_str)
            if is_dangerous_root_canon(cp_anc):
                continue
            dist = len(cp.segments) - end
            next_seg = cp.segments[end]
            next_is_save = (next_seg in save_leaf_names) or (next_seg == "saved" and end + 1 < len(cp.segments))
            top_zero = rng.random() < (0.85 if dist >= 2 else 0.55)
            subdirs = rng.randint(1, 6) if dist == 1 else rng.randint(1, 10)
            # Mirror `scan_disk_features` faithfully:
            # Pure studio/wrapper containers (`top_zero`) often have 0 files even 1 level down
            # (leaving `eff_files=0`, `med_bytes=0`, `total_bytes=0`, `age=999`), or only child logs/saves.
            if top_zero and rng.random() < 0.45:
                eff_files = 0
                total_b = 0.0
                med_b = 0.0
                strong_r = 0.0
                has_rot = 0.0
                weak_r = 0.0
                noisy_o = 0.0
                age_d = 999.0
            else:
                files = 0 if top_zero else rng.randint(1, 15)
                sub_files = rng.randint(1, 45) if (top_zero or rng.random() < 0.6) else 0
                eff_files = max(1, files + sub_files)
                med_b = rng.uniform(200, 1_500_000)
                total_b = med_b * eff_files
                has_sub_strong = (dist == 1 and next_is_save and rng.random() < 0.50) or (dist == 2 and rng.random() < 0.20)
                strong_r = rng.uniform(0.10, 0.80) if has_sub_strong else 0.0
                has_rot = 1.0 if (has_sub_strong and rng.random() < 0.60) else 0.0
                weak_r = rng.uniform(0.05, 0.45) if (strong_r == 0.0 and rng.random() < 0.30) else 0.0
                noisy_o = 1.0 if (strong_r == 0.0 and weak_r == 0.0 and rng.random() < 0.45) else 0.0
                age_d = rng.uniform(0.05, 365.0)
            descend_rows.append({
                "raw_path": anc_str,
                "canonical_path": cp_anc.canonical_str,
                "slug": r["slug"],
                "os_kind": r["os_kind"],
                "label": 1,
                "source": "descend_true_ancestor",
                "because": None,
                "weight": 1.3 if dist == 1 else 1.1,
                "num_users": 0,
                "is_real": 1,
                "catalog_confidence": float("nan") if rng.random() < 0.80 else rng.choice([0.0, 0.5]),
                "is_catalog_exact": 0.0,
                "source_kind": float("nan"),
                "num_candidates": float("nan"),
                "candidate_rank": float("nan"),
                "disk_exists": 1.0,
                "disk_is_empty": 0.0,
                "disk_log_files": math.log1p(eff_files),
                "disk_log_subdirs": math.log1p(subdirs),
                "disk_log_total_bytes": math.log1p(total_b),
                "disk_log_median_bytes": math.log1p(med_b),
                "disk_strong_ext_ratio": strong_r,
                "disk_has_strong_rotating": has_rot,
                "disk_weak_ext_ratio": weak_r,
                "disk_noisy_only": noisy_o,
                "disk_images_only": 0.0,
                "disk_has_payload_or_install": 0.0,
                "disk_newest_age_days": math.log1p(age_d),
                "disk_unreal_saved_no_savegames": 0.0,
                "disk_has_better_sibling": 0.0,
                "correlation_hits": 0.0,
                "disk_has_save_subdir": 1.0 if (dist == 1 and next_is_save) else 0.0,
                "disk_top_files_zero": 1.0 if top_zero else 0.0,
                "disk_peek_signal": float("nan"),
                "disk_dev_code_ratio": 0.0,
            })
            if len(descend_rows) >= 15000:
                break
        if len(descend_rows) >= 15000:
            break

    # Studio folders are always walked into. Taught on their own, past the cap above, because
    # teaching Model 2 that a studio is not a game pulled `p_descend` down with it: a Unity
    # `LocalLow\<studio>` fell from 0.26 to 0.16 and its game inside went unseen.
    for r in synth_negs:
        if r["source"] != "synth_studio_container":
            continue
        cp_s = canonicalize_path(r["raw_path"])
        row = {
            "raw_path": r["raw_path"],
            "canonical_path": cp_s.canonical_str,
            "slug": r["slug"],
            "os_kind": r["os_kind"],
            "label": 1,
            "source": "descend_studio_container",
            "because": None,
            "weight": 1.4,
            "num_users": 0,
            "is_real": 1,
            "catalog_confidence": float("nan"),
            "is_catalog_exact": 0.0,
            "source_kind": float("nan"),
            "num_candidates": float("nan"),
            "candidate_rank": float("nan"),
        }
        row.update(synthesize_disk_profile(0, "synth_studio_container", cp_s, rng))
        descend_rows.append(row)

    # Negatives for DESCEND (`label = 0`), normalized to explorer-like catalog_confidence mix:
    # (a) Leaf save folders (already at the destination, stop descending!)
    leaf_saves = [
        dict(
            r,
            label=0,
            source="descend_stop_leaf_save",
            weight=1.0,
            catalog_confidence=(float("nan") if rng.random() < 0.75 else r["catalog_confidence"]),
        )
        for r in disk_rows
        if r["label"] == 1
    ][:6000]
    # (b) Non-game desktop / dev / cache / junk folders (do NOT waste time descending into them!)
    stop_negs = [
        dict(
            r,
            label=0,
            source="descend_stop_neg",
            weight=1.5 if any(k in r["source"] for k in ("dev", "local", "unlisted", "brand", "contrastive")) else 1.1,
            catalog_confidence=(float("nan") if rng.random() < 0.80 else r["catalog_confidence"]),
        )
        for r in disk_rows
        if r["label"] == 0
        and r["source"] not in ("synth_parent_container", "synth_studio_container")
        and "unreal_saved" not in r["source"]
    ][:11000]
    # Ensure all real local Linux non-game dirs are included as descend=0 negatives.
    real_local_stop = [dict(r, label=0, source="descend_stop_real_local", weight=2.0) for r in real_local_neg_rows]
    descend_rows.extend(leaf_saves)
    descend_rows.extend(stop_negs)
    descend_rows.extend(real_local_stop)

    df_descend = pd.DataFrame(descend_rows)
    df_descend.to_parquet(OUT_DIR / "descend_dataset.parquet", index=False)

    stats = {
        "route_total": int(len(df_route)),
        "route_pos": int((df_route["label"] == 1).sum()),
        "route_neg": int((df_route["label"] == 0).sum()),
        "route_unique_slugs": int(df_route["slug"].nunique()),
        "route_by_source": df_route["source"].value_counts().to_dict(),
        "disk_total": int(len(df_disk)),
        "disk_pos": int((df_disk["label"] == 1).sum()),
        "disk_neg": int((df_disk["label"] == 0).sum()),
        "descend_total": int(len(df_descend)),
        "descend_pos": int((df_descend["label"] == 1).sum()),
        "descend_neg": int((df_descend["label"] == 0).sum()),
        "real_local_neg_scanned": real_local_added,
    }
    with open(OUT_DIR / "dataset_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("Dataset build complete:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
