"""Architectural and behavioral invariants test suite for Hoard's saves triage AI.

Catches regressions before users see them:
1. Static audit: no commercial app brand blacklist in Rust/Python feature extractors,
   and exact lockstep schema/dimension constants between Python and Rust.
2. Contrastive game-vs-app checks: apps sharing names with real games (Athena,
   Everything, Warp, Vanguard) must be separated by structure + disk evidence, not
   by hardcoded name bans.
3. Hard structural safety guards: parent-with-save-subdir even under --catalog-exact,
   empty-folder discrimination, OS internals (Microsoft/Windows), emulator multi-game
   roots (Cemu/mlc01/usr/save), Steam internal appids (7/760), macOS .app bundles,
   and code repositories.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_BIN = ROOT_DIR / "rust" / "target" / "release" / ("hoard-triage.exe" if os.name == "nt" else "hoard-triage")
BIN = os.environ.get("HOARD_TRIAGE_BIN", str(_DEFAULT_BIN))

# Commercial desktop apps that belong strictly in training data, never in Rust/Python hard lists.
FORBIDDEN_BRAND_LITERALS = [
    "discord",
    "spotify",
    "tailscale",
    "warp",
    "athena",
    "freetoken",
    "everything",
    "stremio",
    "obsidian",
    "vortex",
    "pygpt",
    "gitkraken",
    "antigravity",
    "heronite",
    "opautoclicker",
    "bittorrent",
    "telegram",
    "slack",
    "notion",
    "postman",
    "firefox",
    "brave",
    "vscode",
    "windsurf",
    "claudecoderouter",
]


def _strip_rust_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def _strip_py_comments(src: str) -> str:
    out_lines = []
    for line in src.splitlines():
        if line.lstrip().startswith("#"):
            continue
        out_lines.append(line)
    return "\n".join(out_lines)


def check_static_invariants() -> List[Tuple[str, bool, str]]:
    results: List[Tuple[str, bool, str]] = []
    rs_path = ROOT_DIR / "rust" / "src" / "features.rs"
    py_path = ROOT_DIR / "saves" / "features.py"
    rs_src = rs_path.read_text(encoding="utf-8")
    py_src = py_path.read_text(encoding="utf-8")

    # 1. No hardcoded brand blacklist in feature extractors.
    rs_code = _strip_rust_comments(rs_src).lower()
    py_code = _strip_py_comments(py_src).lower()
    rs_hits = [b for b in FORBIDDEN_BRAND_LITERALS if f'"{b}"' in rs_code]
    py_hits = [b for b in FORBIDDEN_BRAND_LITERALS if f'"{b}"' in py_code or f"'{b}'" in py_code]
    results.append((
        "static_no_brand_blacklist_rust",
        len(rs_hits) == 0,
        "clean" if not rs_hits else f"found brand literals in features.rs: {rs_hits}",
    ))
    results.append((
        "static_no_brand_blacklist_python",
        len(py_hits) == 0,
        "clean" if not py_hits else f"found brand literals in features.py: {py_hits}",
    ))

    # 2. Schema and dimension constants match 1:1 between Python and Rust.
    def _grab_int(text: str, pat: str) -> Optional[int]:
        m = re.search(pat, text)
        return int(m.group(1)) if m else None

    pairs = [
        ("FEATURE_SCHEMA_VERSION", r"FEATURE_SCHEMA_VERSION\s*=\s*(\d+)", r"FEATURE_SCHEMA_VERSION:\s*u32\s*=\s*(\d+)"),
        ("NAMES_SCHEMA_VERSION", r"NAMES_SCHEMA_VERSION\s*=\s*(\d+)", r"NAMES_SCHEMA_VERSION:\s*u32\s*=\s*(\d+)"),
        ("NUM_HASH_BUCKETS", r"NUM_HASH_BUCKETS\s*=\s*(\d+)", r"NUM_HASH_BUCKETS:\s*usize\s*=\s*(\d+)"),
        ("ROUTE_FEATURE_COUNT", r"ROUTE_FEATURE_COUNT\s*=\s*(\d+)|len\(ROUTE_FEATURE_NAMES\)", r"ROUTE_FEATURE_COUNT:\s*usize\s*=\s*(\d+)"),
        ("DISK_FEATURE_COUNT", r"DISK_FEATURE_COUNT\s*=\s*(\d+)|len\(DISK_FEATURE_NAMES\)", r"DISK_FEATURE_COUNT:\s*usize\s*=\s*(\d+)"),
    ]
    py_ns: Dict[str, object] = {}
    sys.path.insert(0, str(ROOT_DIR / "saves"))
    import features as py_feat  # type: ignore

    py_vals = {
        "FEATURE_SCHEMA_VERSION": int(py_feat.FEATURE_SCHEMA_VERSION),
        "NAMES_SCHEMA_VERSION": int(py_feat.NAMES_SCHEMA_VERSION),
        "NUM_HASH_BUCKETS": int(py_feat.NUM_HASH_BUCKETS),
        "ROUTE_FEATURE_COUNT": len(py_feat.ROUTE_FEATURE_NAMES),
        "DISK_FEATURE_COUNT": len(py_feat.DISK_FEATURE_NAMES),
    }
    for name, _, rs_pat in pairs:
        rv = _grab_int(rs_src, rs_pat)
        pv = py_vals[name]
        results.append((
            f"static_const_match_{name.lower()}",
            rv == pv,
            f"py={pv} rs={rv}",
        ))
    _ = py_ns
    return results


def mkfile(p: Path, payload: bytes = b"\x00" * 4096) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(payload)


def eval_dir(
    disk_path: Path,
    virtual_path: str,
    os_arg: str = "win",
    slug: Optional[str] = None,
    confidence: Optional[str] = None,
    catalog_exact: bool = False,
) -> Dict[str, object]:
    cmd = [BIN, "eval", str(disk_path), "--virtual-path", virtual_path, "--os", os_arg]
    if slug:
        cmd.extend(["--slug", slug])
    if confidence:
        cmd.extend(["--confidence", confidence])
    if catalog_exact:
        cmd.append("--catalog-exact")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    out = proc.stdout

    def _grab(pat: str) -> Optional[str]:
        m = re.search(pat, out)
        return m.group(1).strip() if m else None

    return {
        "decision": _grab(r"Decision:\s+(\S+)") or "UNKNOWN",
        "explorer": _grab(r"Explorer:\s+(\S+)") or "UNKNOWN",
        "p_route": float(_grab(r"p_route:\s+([0-9.]+)") or -1.0),
        "p_full": float(_grab(r"p_full:\s+([0-9.]+)") or -1.0),
        "p_descend": float(_grab(r"p_descend:\s+([0-9.]+)") or -1.0),
        "guard": _grab(r"Hard guard:\s+(\S+)"),
    }


def run_behavioral_invariants() -> List[Tuple[str, bool, str]]:
    results: List[Tuple[str, bool, str]] = []
    tmp = Path(tempfile.mkdtemp(prefix="hoard_invariants_"))
    try:
        # ---- contrastive game-vs-app checks (same brand/name, different disk structure)
        contrastive_names = ["Athena", "Everything", "Warp", "Vanguard"]
        for name in contrastive_names:
            app_dir = tmp / f"app_{name}"
            mkfile(app_dir / "settings.json", b'{"theme":"dark","telemetry":false}')
            mkfile(app_dir / "app.log", b"2026-12-14 INFO startup complete\n" * 40)
            mkfile(app_dir / "config.ini", b"[general]\nupdate_check=true\n")
            r_app = eval_dir(app_dir, f"C:\\Users\\Alice\\AppData\\Local\\{name}", os_arg="win")
            results.append((
                f"contrastive_app_not_track_{name.lower()}",
                r_app["decision"] != "TRACK",
                f"dec={r_app['decision']} p_full={r_app['p_full']:.3f} guard={r_app['guard']}",
            ))

            game_dir = tmp / f"game_{name}" / "Saves"
            for i in range(4):
                mkfile(game_dir / f"slot{i}.sav", b"GVAS" + b"\x00" * 16_384)
            r_game = eval_dir(
                game_dir,
                f"C:\\Users\\Alice\\AppData\\Local\\{name}\\Saves",
                os_arg="win",
                slug=name.lower(),
            )
            results.append((
                f"contrastive_game_track_{name.lower()}",
                r_game["decision"] == "TRACK",
                f"dec={r_game['decision']} p_full={r_game['p_full']:.3f} guard={r_game['guard']}",
            ))

        # ---- parent with populated save subdir MUST NOT TRACK even with --catalog-exact
        stellaris = tmp / "stellaris_parent"
        mkfile(stellaris / "settings.txt", b'language="l_english"\n')
        mkfile(stellaris / "dlc_load.json", b'{"disabled_dlcs":[]}')
        mkfile(stellaris / "save games" / "ironman" / "ironman.sav", b"PK\x03\x04" + b"\x00" * 32_768)
        r_par = eval_dir(
            stellaris,
            r"C:\Users\Alice\Documents\Paradox Interactive\Stellaris",
            os_arg="win",
            slug="stellaris",
            confidence="high",
            catalog_exact=True,
        )
        results.append((
            "parent_save_subdir_overrides_catalog_exact",
            r_par["decision"] != "TRACK" and r_par["explorer"] == "DESCEND",
            f"dec={r_par['decision']} exp={r_par['explorer']} guard={r_par['guard']}",
        ))

        # High-score parent (own .sav files + catalog_exact) MUST still be blocked by has_more_specific_save_subdir.
        high_par = tmp / "high_parent"
        for i in range(4):
            mkfile(high_par / f"profile_{i}.sav", b"GVAS" + b"\x00" * 16_384)
            mkfile(high_par / "Saves" / f"slot_{i}.sav", b"GVAS" + b"\x00" * 16_384)
        r_hpar = eval_dir(
            high_par,
            r"C:\Users\Alice\AppData\Local\MyStudio\BigGame",
            os_arg="win",
            slug="big-game",
            confidence="high",
            catalog_exact=True,
        )
        results.append((
            "parent_high_score_blocked_by_save_subdir_guard",
            r_hpar["decision"] != "TRACK" and r_hpar["explorer"] == "DESCEND",
            f"dec={r_hpar['decision']} exp={r_hpar['explorer']} p_full={r_hpar['p_full']:.3f} guard={r_hpar['guard']}",
        ))

        # ---- empty folder discrimination
        empty_junk = tmp / "empty_themes"
        empty_junk.mkdir()
        r_ej = eval_dir(empty_junk, r"C:\Users\Alice\AppData\Local\SomeApp\Themes", os_arg="win")
        results.append((
            "empty_nonsave_dir_reject",
            r_ej["decision"] == "REJECT" and r_ej["guard"] == "empty_non_save_dir",
            f"dec={r_ej['decision']} guard={r_ej['guard']}",
        ))

        empty_save = tmp / "empty_saves"
        empty_save.mkdir()
        r_es = eval_dir(empty_save, r"C:\Users\Alice\AppData\Local\IndieGame\Saves", os_arg="win", slug="indie-game")
        results.append((
            "empty_save_named_dir_wait",
            r_es["decision"] == "REVIEW" and r_es["guard"] == "empty_folder_wait",
            f"dec={r_es['decision']} guard={r_es['guard']}",
        ))

        empty_cat = tmp / "empty_cat_exact"
        empty_cat.mkdir()
        r_ec = eval_dir(
            empty_cat,
            r"C:\Users\Alice\AppData\Local\CustomGame\Data",
            os_arg="win",
            slug="custom-game",
            catalog_exact=True,
        )
        results.append((
            "empty_catalog_exact_dir_wait",
            r_ec["decision"] == "REVIEW" and r_ec["guard"] == "empty_folder_wait",
            f"dec={r_ec['decision']} guard={r_ec['guard']}",
        ))

        # ---- OS internal Microsoft/Windows guard
        ms_win = tmp / "ms_windows"
        mkfile(ms_win / "Themes" / "cached.dat", b"\x00" * 4096)
        mkfile(ms_win / "StartMenu.xml", b"<start/>")
        r_ms = eval_dir(ms_win, r"C:\Users\Alice\AppData\Roaming\Microsoft\Windows", os_arg="win")
        results.append((
            "os_internal_microsoft_windows_reject",
            r_ms["decision"] == "REJECT" and r_ms["guard"] == "os_internal_dir",
            f"dec={r_ms['decision']} guard={r_ms['guard']}",
        ))

        # ---- Cemu multi-game save root vs leaf title save
        cemu_root = tmp / "cemu_save_root"
        cemu_leaf = cemu_root / "00050000" / "101c9400" / "user" / "80000001"
        mkfile(cemu_leaf / "game_data.sav", b"BY\x00\x01" + b"\x00" * 16_384)
        mkfile(cemu_root / "00050000" / "101c9500" / "user" / "80000001" / "slot0.sav", b"\x00" * 8192)
        r_cemu_root = eval_dir(cemu_root, r"C:\Users\Alice\AppData\Roaming\Cemu\mlc01\usr\save", os_arg="win")
        results.append((
            "emulator_cemu_root_descend_not_track",
            r_cemu_root["decision"] != "TRACK" and r_cemu_root["guard"] == "emulator_container_root",
            f"dec={r_cemu_root['decision']} exp={r_cemu_root['explorer']} guard={r_cemu_root['guard']}",
        ))
        r_cemu_leaf = eval_dir(
            cemu_leaf,
            r"C:\Users\Alice\AppData\Roaming\Cemu\mlc01\usr\save\00050000\101c9400\user\80000001",
            os_arg="win",
            slug="zelda-botw",
        )
        results.append((
            "emulator_cemu_leaf_not_reject",
            r_cemu_leaf["decision"] in ("TRACK", "REVIEW"),
            f"dec={r_cemu_leaf['decision']} p_full={r_cemu_leaf['p_full']:.3f}",
        ))

        # ---- Steam internal appids (7 = Steam Client, 760 = Screenshots)
        for aid in ("7", "760"):
            st_dir = tmp / f"steam_{aid}"
            mkfile(st_dir / "sharedconfig.vdf", b'"UserRoamingConfigStore" {}')
            mkfile(st_dir / "config.bin", b"\x00" * 4096)
            r_st = eval_dir(st_dir, f"C:\\Program Files (x86)\\Steam\\userdata\\12345678\\{aid}\\remote", os_arg="win")
            results.append((
                f"steam_internal_appid_{aid}_reject",
                r_st["decision"] == "REJECT" and r_st["guard"] == "steam_internal_appid",
                f"dec={r_st['decision']} guard={r_st['guard']}",
            ))

        # ---- macOS .app bundle inside cross-platform install dir
        mac_app = tmp / "ddlc_app_res"
        mkfile(mac_app / "Info.plist", b"<plist/>")
        mkfile(mac_app / "icon.icns", b"\x00" * 8192)
        r_mac = eval_dir(
            mac_app,
            r"C:\Program Files (x86)\Steam\steamapps\common\Doki Doki Literature Club\DDLC.app\Contents\Resources",
            os_arg="win",
        )
        results.append((
            "macos_app_bundle_reject",
            r_mac["decision"] == "REJECT" and r_mac["guard"] == "install_or_prefix_folder",
            f"dec={r_mac['decision']} guard={r_mac['guard']}",
        ))

        # ---- Browser WebView embedded dir
        wv = tmp / "webview"
        mkfile(wv / "Cache_Data" / "data_0", b"\x00" * 8192)
        mkfile(wv / "Preferences", b'{"browser":{}}')
        r_wv = eval_dir(wv, r"C:\Users\Alice\AppData\Local\SomeTool\EBWebView\Default", os_arg="win")
        results.append((
            "embedded_webview_reject",
            r_wv["decision"] == "REJECT",
            f"dec={r_wv['decision']} guard={r_wv['guard']}",
        ))

        # ---- Source-code repository in Documents
        repo = tmp / "code_repo"
        mkfile(repo / ".git" / "HEAD", b"ref: refs/heads/main\n")
        mkfile(repo / "Cargo.toml", b'[package]\nname = "demo"\n')
        mkfile(repo / "src" / "main.rs", b"fn main() {}\n")
        r_repo = eval_dir(repo, r"C:\Users\Alice\Documents\demo-app", os_arg="win")
        results.append((
            "source_code_repo_reject",
            r_repo["decision"] == "REJECT",
            f"dec={r_repo['decision']} guard={r_repo['guard']}",
        ))

        # ---- OS-specific internal guards (macOS + Linux native)
        mac_tcc = tmp / "mac_tcc"
        mkfile(mac_tcc / "TCC.db", b"SQLite format 3\x00" + b"\x00" * 4096)
        r_tcc = eval_dir(mac_tcc, "/Users/Alice/Library/Application Support/com.apple.TCC", os_arg="mac")
        results.append((
            "macos_com_apple_internal_reject",
            r_tcc["decision"] == "REJECT" and r_tcc["guard"] == "os_internal_dir",
            f"dec={r_tcc['decision']} guard={r_tcc['guard']}",
        ))

        mac_ms = tmp / "mac_mobilesync"
        mkfile(mac_ms / "Manifest.db", b"SQLite format 3\x00" + b"\x00" * 4096)
        r_mms = eval_dir(mac_ms, "/Users/Alice/Library/Application Support/MobileSync/Backup", os_arg="mac")
        results.append((
            "macos_mobilesync_internal_reject",
            r_mms["decision"] == "REJECT" and r_mms["guard"] == "os_internal_dir",
            f"dec={r_mms['decision']} guard={r_mms['guard']}",
        ))

        mac_sas = tmp / "mac_saved_state"
        mkfile(mac_sas / "windows.plist", b"<plist/>")
        r_sas = eval_dir(mac_sas, "/Users/Alice/Library/Saved Application State/com.vendor.app.savedState", os_arg="mac")
        results.append((
            "macos_saved_app_state_reject",
            r_sas["decision"] == "REJECT",
            f"dec={r_sas['decision']} guard={r_sas['guard']}",
        ))

        mac_sb = tmp / "mac_sandbox_game"
        for i in range(4):
            mkfile(mac_sb / f"slot{i}.sav", b"GVAS" + b"\x00" * 16_384)
        r_msb = eval_dir(
            mac_sb,
            "/Users/Alice/Library/Containers/com.indie.starforge/Data/Library/Application Support/StarForge/Saves",
            os_arg="mac",
            slug="starforge",
        )
        results.append((
            "macos_sandboxed_container_game_track",
            r_msb["decision"] == "TRACK",
            f"dec={r_msb['decision']} p_full={r_msb['p_full']:.3f}",
        ))

        lin_pw = tmp / "linux_pipewire"
        mkfile(lin_pw / "pipewire.conf", b"context.properties = {}\n")
        r_pw = eval_dir(lin_pw, "/home/alice/.config/pipewire", os_arg="linux")
        results.append((
            "linux_native_pipewire_internal_reject",
            r_pw["decision"] == "REJECT" and r_pw["guard"] == "os_internal_dir",
            f"dec={r_pw['decision']} guard={r_pw['guard']}",
        ))

    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return results


def main() -> int:
    if not Path(BIN).is_file():
        print(f"ERROR: compiled binary not found at {BIN}")
        return 1

    print("=== HOARD-AI INVARIANTS SUITE ===")
    all_res = check_static_invariants() + run_behavioral_invariants()
    failed = 0
    for name, ok, detail in all_res:
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name}: {detail}")
        if not ok:
            failed += 1
    print(f"\nInvariants summary: {len(all_res) - failed}/{len(all_res)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
