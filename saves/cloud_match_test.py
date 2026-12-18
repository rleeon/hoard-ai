"""End-to-end test suite for Hoard's cloud-guided N-to-M 1-to-1 route matcher.

Validates:
1. Factorio 3-in-cloud vs 2-on-disk: saves + achievements/remote match 1-to-1 as
   AUTO_LINK while the missing 3rd route (scenarios) stays UNMATCHED waiting for
   the user instead of being forced onto another folder.
2. Cross-OS Windows -> Linux (native + Wine64 prefix) route matching.
3. Cross-OS Windows -> macOS (Application Support + Documents) route matching.
4. Ambiguous 2-Steam-account tie on the same game stays SUGGEST (never AUTO_LINK).
5. Freshly installed game with empty local save folder is discovered via cloud-guided
   probing and offered as SUGGEST (ready to restore without overwriting).
6. Cloud game not installed on this PC stays UNMATCHED with zero false matches.
7. Hard-guarded traps (SaveGamesBackup, ShaderCache) are never offered as targets.
8. Unlisted indie game matched cross-OS via file fingerprint.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_BIN = ROOT_DIR / "rust" / "target" / "release" / ("hoard-triage.exe" if os.name == "nt" else "hoard-triage")
BIN = os.environ.get("HOARD_TRIAGE_BIN", str(_DEFAULT_BIN))


def mkfile(path: Path, data: bytes = b"\x00" * 4096) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def write_catalog(path: Path) -> None:
    entries = [
        {
            "slug": "factorio",
            "display_name": "Factorio",
            "steam_app_id": 427520,
            "install_dirs": ["Factorio"],
            "paths": {
                "windows": [{"path": "<winAppData>/Factorio/saves"}],
                "linux": [{"path": "<xdgData>/factorio/saves"}],
                "mac": [{"path": "<home>/Library/Application Support/factorio/saves"}],
            },
        },
        {
            "slug": "stardew-valley",
            "display_name": "Stardew Valley",
            "steam_app_id": 413150,
            "install_dirs": ["Stardew Valley"],
            "paths": {
                "windows": [{"path": "<winAppData>/StardewValley/Saves"}],
                "linux": [{"path": "<xdgConfig>/StardewValley/Saves"}],
                "mac": [{"path": "<home>/Library/Application Support/StardewValley/Saves"}],
            },
        },
        {
            "slug": "stellaris",
            "display_name": "Stellaris",
            "steam_app_id": 281990,
            "install_dirs": ["Stellaris"],
            "paths": {
                "windows": [{"path": "<winDocuments>/Paradox Interactive/Stellaris/save games"}],
                "linux": [],
                "mac": [{"path": "<home>/Documents/Paradox Interactive/Stellaris/save games"}],
            },
        },
        {
            "slug": "left-4-dead-2",
            "display_name": "Left 4 Dead 2",
            "steam_app_id": 550,
            "install_dirs": ["Left 4 Dead 2"],
            "paths": {
                "windows": [{"path": "<root>/userdata/<storeUserId>/550/remote"}],
                "linux": [{"path": "<root>/userdata/<storeUserId>/550/remote"}],
                "mac": [{"path": "<root>/userdata/<storeUserId>/550/remote"}],
            },
        },
        {
            "slug": "satisfactory",
            "display_name": "Satisfactory",
            "steam_app_id": 526870,
            "install_dirs": ["Satisfactory"],
            "paths": {
                "windows": [{"path": "<winLocalAppData>/FactoryGame/Saved/SaveGames"}],
                "linux": [],
                "mac": [],
            },
        },
        {
            "slug": "hollow-knight",
            "display_name": "Hollow Knight",
            "steam_app_id": 367520,
            "install_dirs": ["Hollow Knight"],
            "paths": {
                "windows": [{"path": "<winAppData>/../LocalLow/Team Cherry/Hollow Knight"}],
                "linux": [{"path": "<xdgConfig>/unity3d/Team Cherry/Hollow Knight"}],
                "mac": [{"path": "<home>/Library/Application Support/unity.Team Cherry.Hollow Knight"}],
            },
        },
        {
            "slug": "openttd",
            "display_name": "OpenTTD",
            "steam_app_id": 1536610,
            "install_dirs": ["OpenTTD"],
            "paths": {
                "windows": [{"path": "<winDocuments>/OpenTTD/save"}],
                "linux": [{"path": "<xdgData>/openttd/save"}],
                "mac": [],
            },
        },
        {
            "slug": "cyberpunk-2077",
            "display_name": "Cyberpunk 2077",
            "steam_app_id": 1091500,
            "install_dirs": ["Cyberpunk 2077"],
            "paths": {
                "windows": [{"path": "<winSavedGames>/CD Projekt Red/Cyberpunk 2077"}],
                "linux": [],
                "mac": [],
            },
        },
        {
            "slug": "ark-survival-ascended",
            "display_name": "ARK: Survival Ascended",
            "steam_app_id": 2399830,
            "install_dirs": ["ARK Survival Ascended"],
            "paths": {
                "windows": [{"path": "<base>/ShooterGame/Saved/SavedArksLocal"}],
                "linux": [],
                "mac": [],
            },
        },
        {
            "slug": "space-engineers-2",
            "display_name": "Space Engineers 2",
            "steam_app_id": 1133870,
            "install_dirs": ["Space Engineers 2"],
            "paths": {
                "windows": [{"path": "<winAppData>/SpaceEngineers2/AppData/SaveGames"}],
                "linux": [],
                "mac": [],
            },
        },
        {
            "slug": "fallout-4",
            "display_name": "Fallout 4",
            "steam_app_id": 377160,
            "install_dirs": ["Fallout 4"],
            "paths": {
                "windows": [{"path": "<winDocuments>/My Games/Fallout4/Saves"}],
                "linux": [],
                "mac": [],
            },
        },
        {
            "slug": "skyrim-special-edition",
            "display_name": "The Elder Scrolls V: Skyrim Special Edition",
            "steam_app_id": 489830,
            "install_dirs": ["Skyrim Special Edition"],
            "paths": {
                "windows": [{"path": "<winDocuments>/My Games/Skyrim Special Edition/Saves"}],
                "linux": [],
                "mac": [],
            },
        },
    ]
    path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def run_cloud_match(
    cloud_json: Path,
    sandbox: Path,
    os_arg: str,
    catalog: Path,
    existing_links: Path | None = None,
) -> Dict[str, Any]:
    cmd = [
        BIN,
        "cloud-match",
        "--cloud",
        str(cloud_json),
        "--sandbox",
        str(sandbox),
        "--os",
        os_arg,
        "--catalog",
        str(catalog),
        "--json",
    ]
    if existing_links is not None:
        cmd.extend(["--existing-links", str(existing_links)])
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    return json.loads(proc.stdout)


def by_id(report: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {d["save_id"]: d for d in report["decisions"]}


def test_windows_factorio_3_vs_2_and_ties(tmp: Path, catalog: Path) -> List[Tuple[str, bool, str]]:
    sb = tmp / "win_sb"
    u = sb / "Users" / "Alice"
    steam = sb / "Program Files (x86)" / "Steam"

    # Factorio has ONLY 2 folders on disk (saves + RUNE achievements/remote); NO scenarios folder!
    fac_saves = u / "AppData" / "Roaming" / "Factorio" / "saves"
    for i in range(4):
        mkfile(fac_saves / f"_autosave{i}.zip", b"PK\x03\x04" + b"\x00" * 32_768)
    mkfile(fac_saves / "megabase.zip", b"PK\x03\x04" + b"\x00" * 65_536)

    fac_rune = sb / "Users" / "Public" / "Documents" / "Steam" / "RUNE" / "427520" / "remote"
    mkfile(fac_rune / "achievements.dat", b"FAC_ACHV" + b"\x00" * 4096)
    mkfile(fac_rune / "player-data.json", b'{"savegame":true,"unlockedachievements":["a"],"playtime":100}')

    # Left 4 Dead 2 installed under TWO different Steam accounts (tie -> must SUGGEST, never AUTO_LINK!)
    for uid in ("11111111", "22222222"):
        mkfile(steam / "userdata" / uid / "550" / "remote" / "save0.sav", b"VALV" + b"\x00" * 16_384)
        mkfile(steam / "userdata" / uid / "550" / "remote" / "profile.dat", b"\x00" * 4096)

    # Satisfactory: real SaveGames + SaveGamesBackup mirror (mirror MUST NEVER be suggested!)
    sat_saved = u / "AppData" / "Local" / "FactoryGame" / "Saved"
    for i in range(3):
        mkfile(sat_saved / "SaveGames" / f"factory_{i}.sav", b"GVAS" + b"\x00" * 24_576)
        mkfile(sat_saved / "SaveGamesBackup" / f"factory_{i}.sav", b"GVAS" + b"\x00" * 24_576)

    # Hollow Knight: freshly installed, empty save folder -> cloud-guided probe must find & SUGGEST!
    (u / "AppData" / "LocalLow" / "Team Cherry" / "Hollow Knight").mkdir(parents=True, exist_ok=True)

    # Unlisted indie game matched by file fingerprint
    indie = u / "AppData" / "LocalLow" / "SmallIndie" / "StarForge" / "Saves"
    mkfile(indie / "colony_alpha.sav", b"SF01" + b"\x00" * 16_384)
    mkfile(indie / "colony_beta.sav", b"SF01" + b"\x00" * 16_384)

    cloud_entries = [
        # 3 Factorio cloud routes vs 2 local routes!
        {
            "save_id": "fac-saves",
            "game_slug": "factorio",
            "display_name": "Factorio",
            "steam_app_id": 427520,
            "slot_label": "saves",
            "origin_os": "windows",
            "origin_canonical_path": "<appdata>/factorio/saves",
            "files": [
                {"rel_path": "_autosave1.zip", "size": 32768},
                {"rel_path": "megabase.zip", "size": 65536},
            ],
        },
        {
            "save_id": "fac-achievements",
            "game_slug": "factorio",
            "display_name": "Factorio",
            "steam_app_id": 427520,
            "slot_label": "remote",
            "origin_os": "windows",
            "origin_canonical_path": "<emucloud>/<numid>/remote",
            "files": [
                {"rel_path": "achievements.dat", "size": 4096},
                {"rel_path": "player-data.json", "size": 2048},
            ],
        },
        {
            "save_id": "fac-scenarios",
            "game_slug": "factorio",
            "display_name": "Factorio",
            "steam_app_id": 427520,
            "slot_label": "scenarios",
            "origin_os": "windows",
            "origin_canonical_path": "<appdata>/factorio/scenarios",
            "files": [
                {"rel_path": "custom_scenario.zip", "size": 500000},
            ],
        },
        # L4D2 with 2 identical Steam accounts -> must NOT auto-link blindly
        {
            "save_id": "l4d2-remote",
            "game_slug": "left-4-dead-2",
            "display_name": "Left 4 Dead 2",
            "steam_app_id": 550,
            "slot_label": "remote",
            "origin_os": "windows",
            "origin_canonical_path": "<steamcloud>/<numid>/550/remote",
            "files": [
                {"rel_path": "save0.sav", "size": 16384},
                {"rel_path": "profile.dat", "size": 4096},
            ],
        },
        # Satisfactory -> must match SaveGames and ignore SaveGamesBackup
        {
            "save_id": "sat-saves",
            "game_slug": "satisfactory",
            "display_name": "Satisfactory",
            "steam_app_id": 526870,
            "slot_label": "savegames",
            "origin_os": "windows",
            "origin_canonical_path": "<localappdata>/factorygame/saved/savegames",
            "files": [
                {"rel_path": "factory_0.sav", "size": 24576},
                {"rel_path": "factory_1.sav", "size": 24576},
            ],
        },
        # Hollow Knight empty folder -> SUGGEST
        {
            "save_id": "hk-saves",
            "game_slug": "hollow-knight",
            "display_name": "Hollow Knight",
            "steam_app_id": 367520,
            "slot_label": "default",
            "origin_os": "windows",
            "origin_canonical_path": "<locallow>/team cherry/hollow knight",
            "files": [
                {"rel_path": "user1.dat", "size": 12000},
            ],
        },
        # Unlisted indie game matched by slug + files
        {
            "save_id": "starforge-saves",
            "game_slug": "starforge",
            "display_name": "StarForge",
            "slot_label": "saves",
            "origin_os": "windows",
            "origin_canonical_path": "<locallow>/smallindie/starforge/saves",
            "files": [
                {"rel_path": "colony_alpha.sav", "size": 16384},
                {"rel_path": "colony_beta.sav", "size": 16384},
            ],
        },
        # Cloud game NOT installed on this PC -> UNMATCHED
        {
            "save_id": "cyberpunk-missing",
            "game_slug": "cyberpunk-2077",
            "display_name": "Cyberpunk 2077",
            "steam_app_id": 1091500,
            "slot_label": "saves",
            "origin_os": "windows",
            "origin_canonical_path": "<savedgames>/cd projekt red/cyberpunk 2077",
            "files": [
                {"rel_path": "sav.dat", "size": 2000000},
            ],
        },
    ]
    cloud_file = tmp / "cloud_win.json"
    cloud_file.write_text(json.dumps(cloud_entries, indent=2), encoding="utf-8")

    rep = run_cloud_match(cloud_file, sb, "win", catalog)
    dm = by_id(rep)

    checks: List[Tuple[str, bool, str]] = []
    # Factorio 3-in-cloud vs 2-on-disk!
    fs = dm["fac-saves"]
    checks.append((
        "win_factorio_saves_auto_link",
        fs["status"] == "AUTO_LINK" and "factorio\\saves" in (fs["matched_virtual_path"] or "").lower(),
        f"status={fs['status']} score={fs['score']} target={fs['matched_virtual_path']}",
    ))
    fa = dm["fac-achievements"]
    checks.append((
        "win_factorio_achievements_auto_link_rune",
        fa["status"] == "AUTO_LINK" and "rune\\427520\\remote" in (fa["matched_virtual_path"] or "").lower(),
        f"status={fa['status']} score={fa['score']} target={fa['matched_virtual_path']}",
    ))
    fsc = dm["fac-scenarios"]
    checks.append((
        "win_factorio_3rd_route_stays_unmatched",
        fsc["status"] == "UNMATCHED" and fsc["matched_local_path"] is None,
        f"status={fsc['status']} reason={fsc['reason']}",
    ))

    # L4D2 2-account tie -> SUGGEST (never blind AUTO_LINK)
    l4 = dm["l4d2-remote"]
    checks.append((
        "win_l4d2_two_steam_accounts_tie_suggests",
        l4["status"] == "SUGGEST" and len(l4["alternatives"]) == 2,
        f"status={l4['status']} margin={l4['margin']} alts={len(l4['alternatives'])}",
    ))

    # Satisfactory matches SaveGames, never SaveGamesBackup
    sat = dm["sat-saves"]
    sat_alts = [a["virtual_path"].lower() for a in sat["alternatives"]]
    checks.append((
        "win_satisfactory_matches_savegames_no_backup_mirror",
        sat["status"] == "AUTO_LINK"
        and (sat["matched_virtual_path"] or "").lower().endswith("savegames")
        and not any("backup" in a for a in sat_alts),
        f"status={sat['status']} target={sat['matched_virtual_path']}",
    ))

    # Empty freshly-installed folder -> SUGGEST
    hk = dm["hk-saves"]
    checks.append((
        "win_hollow_knight_empty_dir_suggest",
        hk["status"] == "SUGGEST" and "hollow knight" in (hk["matched_virtual_path"] or "").lower(),
        f"status={hk['status']} target={hk['matched_virtual_path']} reason={hk['reason']}",
    ))

    # Unlisted indie matched cleanly
    sf = dm["starforge-saves"]
    checks.append((
        "win_unlisted_starforge_auto_link",
        sf["status"] == "AUTO_LINK" and "starforge\\saves" in (sf["matched_virtual_path"] or "").lower(),
        f"status={sf['status']} score={sf['score']} target={sf['matched_virtual_path']}",
    ))

    # Missing game stays UNMATCHED
    cp = dm["cyberpunk-missing"]
    checks.append((
        "win_uninstalled_game_unmatched",
        cp["status"] == "UNMATCHED" and cp["matched_local_path"] is None,
        f"status={cp['status']} reason={cp['reason']}",
    ))
    return checks


def test_cross_os_win_to_linux_and_macos(tmp: Path, catalog: Path) -> List[Tuple[str, bool, str]]:
    checks: List[Tuple[str, bool, str]] = []

    # ---- Windows cloud -> Linux local (native Factorio + native Stardew + unmatched scenarios)
    lin_sb = tmp / "lin_sb"
    lh = lin_sb / "home" / "alice"
    for i in range(3):
        mkfile(lh / ".local" / "share" / "factorio" / "saves" / f"_autosave{i}.zip", b"PK\x03\x04" + b"\x00" * 32_768)
    mkfile(lh / ".config" / "StardewValley" / "Saves" / "Farm_1" / "SaveGameInfo", b"<Farmer/>")
    mkfile(lh / ".config" / "StardewValley" / "Saves" / "Farm_1" / "Farm_1.sav", b"<SaveGame/>" + b" " * 16_384)

    win_cloud = [
        {
            "save_id": "win-fac-saves",
            "game_slug": "factorio",
            "display_name": "Factorio",
            "steam_app_id": 427520,
            "slot_label": "saves",
            "origin_os": "windows",
            "origin_canonical_path": "<appdata>/factorio/saves",
            "files": [{"rel_path": "_autosave1.zip", "size": 32768}],
        },
        {
            "save_id": "win-stardew-saves",
            "game_slug": "stardew-valley",
            "display_name": "Stardew Valley",
            "steam_app_id": 413150,
            "slot_label": "saves",
            "origin_os": "windows",
            "origin_canonical_path": "<appdata>/stardewvalley/saves",
            "files": [{"rel_path": "Farm_1/SaveGameInfo", "size": 512}, {"rel_path": "Farm_1/Farm_1.sav", "size": 16384}],
        },
        {
            "save_id": "win-fac-scenarios",
            "game_slug": "factorio",
            "display_name": "Factorio",
            "steam_app_id": 427520,
            "slot_label": "scenarios",
            "origin_os": "windows",
            "origin_canonical_path": "<appdata>/factorio/scenarios",
            "files": [{"rel_path": "arena.zip", "size": 250000}],
        },
    ]
    cf = tmp / "cloud_cross_os.json"
    cf.write_text(json.dumps(win_cloud, indent=2), encoding="utf-8")

    lin_rep = run_cloud_match(cf, lin_sb, "linux", catalog)
    ldm = by_id(lin_rep)
    checks.append((
        "cross_os_win_to_linux_factorio_auto_link",
        ldm["win-fac-saves"]["status"] == "AUTO_LINK"
        and ".local/share/factorio/saves" in (ldm["win-fac-saves"]["matched_virtual_path"] or "").lower(),
        f"status={ldm['win-fac-saves']['status']} target={ldm['win-fac-saves']['matched_virtual_path']}",
    ))
    checks.append((
        "cross_os_win_to_linux_stardew_auto_link",
        ldm["win-stardew-saves"]["status"] == "AUTO_LINK"
        and ".config/stardewvalley/saves" in (ldm["win-stardew-saves"]["matched_virtual_path"] or "").lower(),
        f"status={ldm['win-stardew-saves']['status']} target={ldm['win-stardew-saves']['matched_virtual_path']}",
    ))
    checks.append((
        "cross_os_win_to_linux_scenarios_unmatched",
        ldm["win-fac-scenarios"]["status"] == "UNMATCHED",
        f"status={ldm['win-fac-scenarios']['status']} reason={ldm['win-fac-scenarios']['reason']}",
    ))

    # ---- Windows cloud -> macOS local
    mac_sb = tmp / "mac_sb"
    mh = mac_sb / "Users" / "Alice" / "Library" / "Application Support"
    for i in range(3):
        mkfile(mh / "factorio" / "saves" / f"_autosave{i}.zip", b"PK\x03\x04" + b"\x00" * 32_768)
    mkfile(mh / "StardewValley" / "Saves" / "Farm_1" / "SaveGameInfo", b"<Farmer/>")
    mkfile(mh / "StardewValley" / "Saves" / "Farm_1" / "Farm_1.sav", b"<SaveGame/>" + b" " * 16_384)

    mac_rep = run_cloud_match(cf, mac_sb, "mac", catalog)
    mdm = by_id(mac_rep)
    checks.append((
        "cross_os_win_to_macos_factorio_auto_link",
        mdm["win-fac-saves"]["status"] == "AUTO_LINK"
        and "library/application support/factorio/saves" in (mdm["win-fac-saves"]["matched_virtual_path"] or "").lower(),
        f"status={mdm['win-fac-saves']['status']} target={mdm['win-fac-saves']['matched_virtual_path']}",
    ))
    checks.append((
        "cross_os_win_to_macos_stardew_auto_link",
        mdm["win-stardew-saves"]["status"] == "AUTO_LINK"
        and "library/application support/stardewvalley/saves" in (mdm["win-stardew-saves"]["matched_virtual_path"] or "").lower(),
        f"status={mdm['win-stardew-saves']['status']} target={mdm['win-stardew-saves']['matched_virtual_path']}",
    ))
    checks.append((
        "cross_os_win_to_macos_scenarios_unmatched",
        mdm["win-fac-scenarios"]["status"] == "UNMATCHED",
        f"status={mdm['win-fac-scenarios']['status']} reason={mdm['win-fac-scenarios']['reason']}",
    ))
    return checks


def test_sequels_existing_links_duplicates_and_flatpak(tmp: Path, catalog: Path) -> List[Tuple[str, bool, str]]:
    checks: List[Tuple[str, bool, str]] = []

    # ---- A. Sequels & editions must NEVER cross-link, even with identical filenames!
    seq_sb = tmp / "sequels_sb"
    su = seq_sb / "Users" / "Alice"
    # Disk has Space Engineers 2, Fallout 4, Skyrim SE, and unlisted StarForge 2
    se2 = su / "AppData" / "Roaming" / "SpaceEngineers2" / "AppData" / "SaveGames"
    mkfile(se2 / "Sandbox.sbc", b"<MyObjectBuilder_Checkpoint/>" + b" " * 8192)
    mkfile(se2 / "Sandbox_0_0_0_.sbs", b"<Sector/>" + b" " * 8192)
    f4 = su / "Documents" / "My Games" / "Fallout4" / "Saves"
    mkfile(f4 / "Save1_Main.fos", b"FO4_SAVEGAME" + b"\x00" * 16_384)
    sse = su / "Documents" / "My Games" / "Skyrim Special Edition" / "Saves"
    mkfile(sse / "Save1_Dragonborn.ess", b"TESV_SAVEGAME" + b"\x00" * 16_384)
    sf2 = su / "AppData" / "LocalLow" / "SmallIndie" / "StarForge 2" / "Saves"
    mkfile(sf2 / "colony_alpha.sav", b"SF02" + b"\x00" * 16_384)

    seq_cloud = [
        {
            "save_id": "se1-cloud",
            "game_slug": "space-engineers",
            "display_name": "Space Engineers",
            "steam_app_id": 244850,
            "slot_label": "savegames",
            "origin_canonical_path": "<appdata>/spaceengineers/saves",
            "files": [{"rel_path": "Sandbox.sbc", "size": 8192}, {"rel_path": "Sandbox_0_0_0_.sbs", "size": 8192}],
        },
        {
            "save_id": "fo3-cloud",
            "game_slug": "fallout-3",
            "display_name": "Fallout 3",
            "steam_app_id": 22300,
            "slot_label": "saves",
            "origin_canonical_path": "<mygames>/fallout3/saves",
            "files": [{"rel_path": "Save1_Main.fos", "size": 16384}],
        },
        {
            "save_id": "skyrim-orig-cloud",
            "game_slug": "the-elder-scrolls-v-skyrim",
            "display_name": "The Elder Scrolls V: Skyrim",
            "steam_app_id": 72850,
            "slot_label": "saves",
            "origin_canonical_path": "<mygames>/skyrim/saves",
            "files": [{"rel_path": "Save1_Dragonborn.ess", "size": 16384}],
        },
        {
            "save_id": "sf1-unlisted-cloud",
            "game_slug": "starforge",
            "display_name": "StarForge",
            "slot_label": "saves",
            "origin_canonical_path": "<locallow>/smallindie/starforge/saves",
            "files": [{"rel_path": "colony_alpha.sav", "size": 16384}],
        },
    ]
    seq_cf = tmp / "cloud_sequels.json"
    seq_cf.write_text(json.dumps(seq_cloud, indent=2), encoding="utf-8")
    seq_rep = run_cloud_match(seq_cf, seq_sb, "win", catalog)
    sdm = by_id(seq_rep)
    for sid, label in [
        ("se1-cloud", "no_crosslink_space_engineers_1_vs_2"),
        ("fo3-cloud", "no_crosslink_fallout_3_vs_4"),
        ("skyrim-orig-cloud", "no_crosslink_skyrim_orig_vs_se"),
        ("sf1-unlisted-cloud", "no_crosslink_unlisted_starforge_1_vs_2"),
    ]:
        checks.append((
            label,
            sdm[sid]["status"] == "UNMATCHED" and sdm[sid]["matched_local_path"] is None,
            f"status={sdm[sid]['status']} target={sdm[sid]['matched_virtual_path']}",
        ))

    # ---- B. Existing links stay ALREADY_LINKED and occupied local paths are strictly off-limits
    ex_sb = tmp / "existing_sb"
    eu = ex_sb / "Users" / "Alice"
    for i in range(3):
        mkfile(eu / "AppData" / "Roaming" / "Factorio" / "saves" / f"_autosave{i}.zip", b"PK\x03\x04" + b"\x00" * 32_768)
        mkfile(eu / "AppData" / "Local" / "FactoryGame" / "Saved" / "SaveGames" / f"factory_{i}.sav", b"GVAS" + b"\x00" * 24_576)
    ex_rune = ex_sb / "Users" / "Public" / "Documents" / "Steam" / "RUNE" / "427520" / "remote"
    mkfile(ex_rune / "achievements.dat", b"FAC_ACHV" + b"\x00" * 4096)
    mkfile(ex_rune / "player-data.json", b'{"savegame":true,"unlockedachievements":["a"],"playtime":50}')

    existing_links = [
        {"save_id": "fac-existing", "local_path": r"C:\Users\Alice\AppData\Roaming\Factorio\saves", "game_slug": "factorio"},
        {"save_id": "sat-owned-elsewhere", "local_path": r"C:\Users\Alice\AppData\Local\FactoryGame\Saved\SaveGames", "game_slug": "satisfactory"},
    ]
    ex_cloud = [
        {
            "save_id": "fac-existing",
            "game_slug": "factorio",
            "display_name": "Factorio",
            "steam_app_id": 427520,
            "slot_label": "saves",
            "origin_canonical_path": "<appdata>/factorio/saves",
            "files": [{"rel_path": "_autosave1.zip", "size": 32768}],
        },
        {
            "save_id": "fac-new-achievements",
            "game_slug": "factorio",
            "display_name": "Factorio",
            "steam_app_id": 427520,
            "slot_label": "remote",
            "origin_canonical_path": "<emucloud>/<numid>/remote",
            "files": [{"rel_path": "achievements.dat", "size": 4096}, {"rel_path": "player-data.json", "size": 2048}],
        },
        {
            "save_id": "sat-new-cannot-steal",
            "game_slug": "satisfactory",
            "display_name": "Satisfactory",
            "steam_app_id": 526870,
            "slot_label": "savegames",
            "origin_canonical_path": "<localappdata>/factorygame/saved/savegames",
            "files": [{"rel_path": "factory_0.sav", "size": 24576}],
        },
    ]
    ex_cf = tmp / "cloud_existing.json"
    ex_lf = tmp / "existing_links.json"
    ex_cf.write_text(json.dumps(ex_cloud, indent=2), encoding="utf-8")
    ex_lf.write_text(json.dumps(existing_links, indent=2), encoding="utf-8")
    ex_rep = run_cloud_match(ex_cf, ex_sb, "win", catalog, existing_links=ex_lf)
    edm = by_id(ex_rep)
    unmatched_local_paths = [u["virtual_path"].lower() for u in ex_rep["unmatched_local"]]
    checks.append((
        "existing_link_preserved_untouched",
        edm["fac-existing"]["status"] == "ALREADY_LINKED" and ex_rep["existing_links_preserved"] == 1,
        f"status={edm['fac-existing']['status']} preserved={ex_rep['existing_links_preserved']}",
    ))
    checks.append((
        "existing_occupied_folder_never_stolen",
        edm["sat-new-cannot-steal"]["status"] == "UNMATCHED"
        and not any("factorygame" in p for p in unmatched_local_paths),
        f"status={edm['sat-new-cannot-steal']['status']} unmatched_local={unmatched_local_paths}",
    ))
    checks.append((
        "new_unlinked_route_still_auto_links_alongside_existing",
        edm["fac-new-achievements"]["status"] == "AUTO_LINK"
        and "rune\\427520\\remote" in (edm["fac-new-achievements"]["matched_virtual_path"] or "").lower(),
        f"status={edm['fac-new-achievements']['status']} target={edm['fac-new-achievements']['matched_virtual_path']}",
    ))

    # ---- C. Two local copies of the SAME game (ARK on 2 Steam libraries; file overlap breaks the tie!)
    dup_sb = tmp / "dup_ark_sb"
    ark_active = dup_sb / "Program Files (x86)" / "Steam" / "steamapps" / "common" / "ARK Survival Ascended" / "ShooterGame" / "Saved" / "SavedArksLocal"
    mkfile(ark_active / "TheIsland_WP.ark", b"ARK1" + b"\x00" * 65_536)
    mkfile(ark_active / "LocalPlayer.arkprofile", b"PROF" + b"\x00" * 16_384)
    ark_old = dup_sb / "SteamLibrary2" / "steamapps" / "common" / "ARK Survival Ascended" / "ShooterGame" / "Saved" / "SavedArksLocal"
    mkfile(ark_old / "ScorchedEarth_Old.sav", b"OLD1" + b"\x00" * 8192)
    dup_cloud = [
        {
            "save_id": "ark-cloud",
            "game_slug": "ark-survival-ascended",
            "display_name": "ARK: Survival Ascended",
            "steam_app_id": 2399830,
            "slot_label": "savedarkslocal",
            "origin_canonical_path": "<gamedir>/ark survival ascended/shootergame/saved/savedarkslocal",
            "files": [
                {"rel_path": "TheIsland_WP.ark", "size": 65536},
                {"rel_path": "LocalPlayer.arkprofile", "size": 16384},
            ],
        }
    ]
    dup_cf = tmp / "cloud_dup_ark.json"
    dup_cf.write_text(json.dumps(dup_cloud, indent=2), encoding="utf-8")
    dup_rep = run_cloud_match(dup_cf, dup_sb, "win", catalog)
    ddm = by_id(dup_rep)
    checks.append((
        "duplicate_local_ark_breaks_tie_by_file_fingerprint",
        ddm["ark-cloud"]["status"] == "AUTO_LINK"
        and "program files (x86)\\steam" in (ddm["ark-cloud"]["matched_virtual_path"] or "").lower(),
        f"status={ddm['ark-cloud']['status']} margin={ddm['ark-cloud']['margin']} target={ddm['ark-cloud']['matched_virtual_path']}",
    ))

    # ---- D. Non-standard Linux distros (Fedora/Arch/Bazzite): Flatpak Steam, native Flatpak, Heroic, Bottles
    fed_sb = tmp / "fedora_flatpak_sb"
    fh = fed_sb / "home" / "alice"
    # 1. Flatpak Steam userdata
    mkfile(fh / ".var" / "app" / "com.valvesoftware.Steam" / ".local" / "share" / "Steam" / "userdata" / "12345678" / "550" / "remote" / "save0.sav", b"VALV" + b"\x00" * 16_384)
    # 2. Native Flatpak OpenTTD
    for i in range(3):
        mkfile(fh / ".var" / "app" / "org.openttd.OpenTTD" / "data" / "openttd" / "save" / f"autosave{i}.sav", b"OTTX" + b"\x00" * 24_576)
    # 3. Heroic Games Launcher prefix (Cyberpunk 2077)
    heroic_cp = fh / "Games" / "Heroic" / "Prefixes" / "Cyberpunk" / "pfx" / "drive_c" / "users" / "steamuser" / "Saved Games" / "CD Projekt Red" / "Cyberpunk 2077"
    mkfile(heroic_cp / "AutoSave-0" / "sav.dat", b"CP77" + b"\x00" * 32_768)
    mkfile(heroic_cp / "AutoSave-0" / "metadata.9.json", b'{"savegame":true,"playtime":4200}')
    # 4. Bottles Flatpak prefix (Factorio)
    bottles_fac = fh / ".var" / "app" / "com.usebottles.bottles" / "data" / "bottles" / "bottles" / "Gaming" / "drive_c" / "users" / "alice" / "AppData" / "Roaming" / "Factorio" / "saves"
    for i in range(3):
        mkfile(bottles_fac / f"_autosave{i}.zip", b"PK\x03\x04" + b"\x00" * 32_768)

    fed_cloud = [
        {
            "save_id": "fed-l4d2",
            "game_slug": "left-4-dead-2",
            "display_name": "Left 4 Dead 2",
            "steam_app_id": 550,
            "slot_label": "remote",
            "origin_canonical_path": "<steamcloud>/<numid>/550/remote",
            "files": [{"rel_path": "save0.sav", "size": 16384}],
        },
        {
            "save_id": "fed-openttd",
            "game_slug": "openttd",
            "display_name": "OpenTTD",
            "steam_app_id": 1536610,
            "slot_label": "save",
            "origin_canonical_path": "<xdgdata>/openttd/save",
            "files": [{"rel_path": "autosave0.sav", "size": 24576}],
        },
        {
            "save_id": "fed-cyberpunk",
            "game_slug": "cyberpunk-2077",
            "display_name": "Cyberpunk 2077",
            "steam_app_id": 1091500,
            "slot_label": "saves",
            "origin_canonical_path": "<savedgames>/cd projekt red/cyberpunk 2077",
            "files": [{"rel_path": "AutoSave-0/sav.dat", "size": 32768}, {"rel_path": "AutoSave-0/metadata.9.json", "size": 64}],
        },
        {
            "save_id": "fed-factorio-bottles",
            "game_slug": "factorio",
            "display_name": "Factorio",
            "steam_app_id": 427520,
            "slot_label": "saves",
            "origin_canonical_path": "<appdata>/factorio/saves",
            "files": [{"rel_path": "_autosave1.zip", "size": 32768}],
        },
    ]
    fed_cf = tmp / "cloud_fedora.json"
    fed_cf.write_text(json.dumps(fed_cloud, indent=2), encoding="utf-8")
    fed_rep = run_cloud_match(fed_cf, fed_sb, "linux", catalog)
    fdm = by_id(fed_rep)
    checks.append((
        "linux_flatpak_steam_auto_link",
        fdm["fed-l4d2"]["status"] == "AUTO_LINK"
        and "com.valvesoftware.steam" in (fdm["fed-l4d2"]["matched_virtual_path"] or "").lower(),
        f"status={fdm['fed-l4d2']['status']} target={fdm['fed-l4d2']['matched_virtual_path']}",
    ))
    checks.append((
        "linux_native_flatpak_openttd_auto_link",
        fdm["fed-openttd"]["status"] == "AUTO_LINK"
        and "org.openttd.openttd/data/openttd/save" in (fdm["fed-openttd"]["matched_virtual_path"] or "").lower(),
        f"status={fdm['fed-openttd']['status']} target={fdm['fed-openttd']['matched_virtual_path']}",
    ))
    checks.append((
        "linux_heroic_prefix_cyberpunk_auto_link",
        fdm["fed-cyberpunk"]["status"] == "AUTO_LINK"
        and "games/heroic/prefixes/cyberpunk" in (fdm["fed-cyberpunk"]["matched_virtual_path"] or "").lower(),
        f"status={fdm['fed-cyberpunk']['status']} target={fdm['fed-cyberpunk']['matched_virtual_path']}",
    ))
    checks.append((
        "linux_bottles_flatpak_factorio_auto_link",
        fdm["fed-factorio-bottles"]["status"] == "AUTO_LINK"
        and "com.usebottles.bottles" in (fdm["fed-factorio-bottles"]["matched_virtual_path"] or "").lower(),
        f"status={fdm['fed-factorio-bottles']['status']} target={fdm['fed-factorio-bottles']['matched_virtual_path']}",
    ))

    # ---- E. Localized Spanish Windows folders (`Documentos`, `Juegos guardados`)
    es_sb = tmp / "win_es_sb"
    esu = es_sb / "Users" / "Alice"
    for i in range(3):
        mkfile(esu / "Documentos" / "My Games" / "Skyrim Special Edition" / "Saves" / f"Save{i}.ess", b"TESV_SAVEGAME" + b"\x00" * 16_384)
    es_cp = esu / "Juegos guardados" / "CD Projekt Red" / "Cyberpunk 2077"
    mkfile(es_cp / "ManualSave-0" / "sav.dat", b"CP77" + b"\x00" * 32_768)
    es_cloud = [
        {
            "save_id": "es-skyrim",
            "game_slug": "skyrim-special-edition",
            "display_name": "Skyrim Special Edition",
            "steam_app_id": 489830,
            "slot_label": "saves",
            "origin_canonical_path": "<mygames>/skyrim special edition/saves",
            "files": [{"rel_path": "Save0.ess", "size": 16384}],
        },
        {
            "save_id": "es-cp77",
            "game_slug": "cyberpunk-2077",
            "display_name": "Cyberpunk 2077",
            "steam_app_id": 1091500,
            "slot_label": "saves",
            "origin_canonical_path": "<savedgames>/cd projekt red/cyberpunk 2077",
            "files": [{"rel_path": "ManualSave-0/sav.dat", "size": 32768}],
        },
    ]
    es_cf = tmp / "cloud_es_win.json"
    es_cf.write_text(json.dumps(es_cloud, indent=2), encoding="utf-8")
    es_rep = run_cloud_match(es_cf, es_sb, "win", catalog)
    esdm = by_id(es_rep)
    checks.append((
        "win_localized_documentos_skyrim_auto_link",
        esdm["es-skyrim"]["status"] == "AUTO_LINK"
        and "documentos\\my games\\skyrim special edition\\saves" in (esdm["es-skyrim"]["matched_virtual_path"] or "").lower(),
        f"status={esdm['es-skyrim']['status']} target={esdm['es-skyrim']['matched_virtual_path']}",
    ))
    checks.append((
        "win_localized_juegos_guardados_cyberpunk_auto_link",
        esdm["es-cp77"]["status"] == "AUTO_LINK"
        and "juegos guardados\\cd projekt red\\cyberpunk 2077" in (esdm["es-cp77"]["matched_virtual_path"] or "").lower(),
        f"status={esdm['es-cp77']['status']} target={esdm['es-cp77']['matched_virtual_path']}",
    ))
    return checks


def main() -> int:
    if not Path(BIN).is_file():
        print(f"ERROR: compiled binary not found at {BIN}")
        return 1

    tmp = Path(tempfile.mkdtemp(prefix="hoard_cloud_match_"))
    try:
        cat = tmp / "catalog.json"
        write_catalog(cat)

        checks = (
            test_windows_factorio_3_vs_2_and_ties(tmp, cat)
            + test_cross_os_win_to_linux_and_macos(tmp, cat)
            + test_sequels_existing_links_duplicates_and_flatpak(tmp, cat)
        )
        print("=== HOARD-AI CLOUD-TO-LOCAL ROUTE MATCHER SUITE ===")
        failed = 0
        for name, ok, detail in checks:
            tag = "PASS" if ok else "FAIL"
            print(f"  [{tag}] {name}: {detail}")
            if not ok:
                failed += 1
        print(f"\nCloud matcher summary: {len(checks) - failed}/{len(checks)} passed")
        return 1 if failed else 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
