"""End-to-end synthetic PC explorer regression test (Windows + Linux).

Constructs complete synthetic Windows and Linux filesystems containing realistic
game saves alongside real-world false-positive traps (UWP Helium, Microsoft/Vault,
Microsoft/Windows, EasyAntiCheat, game-named desktop apps, WebView caches, code
repos, install-dir shaders/editors/BepInEx, Steam internal appids 7/760 and `ac/`,
macOS `.app` bundles, Cemu multi-game root, ELF binaries, Python scripts, empty
junk dirs, backup mirrors, and broad catalog parent directories).

Runs the compiled `hoard-triage explore --sandbox <dir> --os <os> --json` binary
and asserts:
- 100% expected game recall
- 0 false TRACKs
- 0 false REVIEWs
- 0 parent directory leaks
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


def write_synth_catalog(path: Path) -> None:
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
            "slug": "stellaris",
            "display_name": "Stellaris",
            "steam_app_id": 281990,
            "install_dirs": ["Stellaris"],
            "paths": {
                # Broad parent template like Ludusavi uses; explorer must still prefer `save games`.
                "windows": [
                    {"path": "<winDocuments>/Paradox Interactive/Stellaris"},
                    {"path": "<winDocuments>/Paradox Interactive/Stellaris/save games"},
                ],
                "linux": [],
                "mac": [
                    {"path": "<home>/Documents/Paradox Interactive/Stellaris"},
                    {"path": "<home>/Documents/Paradox Interactive/Stellaris/save games"},
                ],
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
            "slug": "doki-doki-literature-club",
            "display_name": "Doki Doki Literature Club",
            "steam_app_id": 698780,
            "install_dirs": ["Doki Doki Literature Club"],
            "paths": {
                "windows": [{"path": "<base>/game/saves"}],
                "linux": [{"path": "<base>/game/saves"}],
                "mac": [{"path": "<base>/game/saves"}],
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
        {
            "slug": "hollow-knight",
            "display_name": "Hollow Knight",
            "steam_app_id": 367520,
            "install_dirs": ["Hollow Knight"],
            "paths": {
                "windows": [{"path": "<winAppData>/../LocalLow/Team Cherry/Hollow Knight"}],
                "linux": [{"path": "<xdgConfig>/unity3d/Team Cherry/Hollow Knight"}],
                "mac": [],
            },
        },
        {
            "slug": "war-selection",
            "display_name": "War Selection",
            "steam_app_id": 1022450,
            "install_dirs": ["War Selection"],
            "paths": {"windows": [], "linux": [], "mac": []},
        },
        {
            "slug": "r-e-p-o",
            "display_name": "R.E.P.O.",
            "steam_app_id": 3241660,
            "install_dirs": ["REPO"],
            "paths": {
                "windows": [{"path": "<winAppData>/../LocalLow/semiwork/REPO/saves"}],
                "linux": [],
                "mac": [],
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
            "slug": "planet-s",
            "display_name": "Planet S",
            "steam_app_id": 1948430,
            "install_dirs": ["Planet S"],
            "paths": {
                "windows": [],
                "linux": [{"path": "<xdgData>/Planet S/saves"}],
                "mac": [],
            },
        },
    ]
    path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def run_explore(sandbox: Path, os_arg: str, catalog: Path) -> Dict[str, Any]:
    cmd = [
        BIN,
        "explore",
        "--sandbox",
        str(sandbox),
        "--os",
        os_arg,
        "--catalog",
        str(catalog),
        "--json",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    return json.loads(proc.stdout)


def build_windows_sandbox(root: Path) -> None:
    u = root / "Users" / "Alice"
    steam = root / "Program Files (x86)" / "Steam"

    # ---- real games
    # 1. Factorio
    fac = u / "AppData" / "Roaming" / "Factorio" / "saves"
    for i in range(5):
        mkfile(fac / f"_autosave{i}.zip", b"PK\x03\x04" + b"\x00" * 65_536)
    mkfile(u / "AppData" / "Roaming" / "Factorio" / "player-data.json", b'{"tutorials":{}}')
    mkfile(u / "AppData" / "Roaming" / "Factorio" / "mods" / "mod-list.json", b'{"mods":[]}')

    # 2. Satisfactory (+ SaveGamesBackup mirror + Config/Logs siblings)
    sat_saved = u / "AppData" / "Local" / "FactoryGame" / "Saved"
    for i in range(4):
        mkfile(sat_saved / "SaveGames" / f"session_{i}.sav", b"GVAS" + b"\x00" * 32_768)
        mkfile(sat_saved / "SaveGamesBackup" / f"session_{i}.sav", b"GVAS" + b"\x00" * 32_768)
    mkfile(sat_saved / "Config" / "Windows" / "GameUserSettings.ini", b"[/Script/Engine.GameUserSettings]\n")
    mkfile(sat_saved / "Logs" / "FactoryGame.log", b"LogInit: Startup\n" * 40)

    # 3. Stellaris (broad catalog parent + dedicated save games subdir)
    stel = u / "Documents" / "Paradox Interactive" / "Stellaris"
    mkfile(stel / "settings.txt", b'language="l_english"\n')
    mkfile(stel / "dlc_load.json", b'{"disabled_dlcs":[]}')
    mkfile(stel / "save games" / "empire1" / "ironman.sav", b"PK\x03\x04" + b"\x00" * 40_960)
    mkfile(stel / "save games" / "empire2" / "autosave_2250.sav", b"PK\x03\x04" + b"\x00" * 40_960)

    # 4. Left 4 Dead 2 (3-digit appid 550 + Steam Auto-Cloud `ac/` mirror trap)
    l4d = steam / "userdata" / "12345678" / "550"
    mkfile(l4d / "remote" / "save0.sav", b"VALV" + b"\x00" * 24_576)
    mkfile(l4d / "remote" / "profile.dat", b"\x00" * 8192)
    mkfile(l4d / "ac" / "WinAppDataLocal" / "mirror.sav", b"VALV" + b"\x00" * 24_576)

    # 5. Doki Doki Literature Club (install dir + .rpa + DDLC.app + lib + renpy traps)
    ddlc = steam / "steamapps" / "common" / "Doki Doki Literature Club"
    mkfile(ddlc / "DDLC.exe", b"MZ" + b"\x00" * 16_384)
    mkfile(ddlc / "game" / "scripts.rpa", b"RPA-3.0 " + b"\x00" * 16_384)
    mkfile(ddlc / "game" / "saves" / "1-1-LT1.save", b"PK\x03\x04" + b"\x00" * 16_384)
    mkfile(ddlc / "game" / "saves" / "1-2-LT1.save", b"PK\x03\x04" + b"\x00" * 16_384)
    mkfile(ddlc / "game" / "saves" / "persistent", b"\x80\x02" + b"\x00" * 8192)
    mkfile(ddlc / "DDLC.app" / "Contents" / "Resources" / "Info.plist", b"<plist/>")
    mkfile(ddlc / "lib" / "windows-i686" / "python27.dll", b"MZ" + b"\x00" * 8192)
    mkfile(ddlc / "renpy" / "common" / "00start.rpy", b"init:\n    pass\n")

    # 6. Stardew Valley
    sv = u / "AppData" / "Roaming" / "StardewValley" / "Saves"
    mkfile(sv / "Farm_123456" / "SaveGameInfo", b"<Farmer><name>Alice</name></Farmer>")
    mkfile(sv / "Farm_123456" / "Farm_123456.sav", b"<SaveGame/>" + b" " * 16_384)

    # 7. Skyrim Special Edition
    sky = u / "Documents" / "My Games" / "Skyrim Special Edition" / "Saves"
    for i in range(4):
        mkfile(sky / f"Save{i}.ess", b"TESV_SAVEGAME" + b"\x00" * 32_768)

    # 8. Unlisted indie game (no catalog entry!)
    indie = u / "AppData" / "LocalLow" / "SmallIndie" / "StarForge"
    mkfile(indie / "Player.log", b"Mono path[0] = 'StarForge_Data/Managed'\n")
    for i in range(3):
        mkfile(indie / "Saves" / f"world_{i}.sav", b"SF01" + b"\x00" * 16_384)

    # 9. Empty catalog-exact folder (expected REVIEW [empty_folder_wait])
    (u / "AppData" / "LocalLow" / "Team Cherry" / "Hollow Knight").mkdir(parents=True, exist_ok=True)

    # 10. Unity game with Player.log + opaque binary saves (peek must NOT demote due to Player.log)
    unity_bin = u / "AppData" / "LocalLow" / "Computer Lunch" / "Cell to Singularity"
    mkfile(unity_bin / "Player.log", b"Mono path[0] = 'Cell_Data/Managed'\n[INFO] Unity init\n" * 20)
    mkfile(unity_bin / "Player-prev.log", b"Mono path[0] = 'Cell_Data/Managed'\n" * 10)
    mkfile(unity_bin / "GameSave0.dat", bytes(range(256)) * 64)
    mkfile(unity_bin / "GameSave1.dat", bytes(range(256)) * 64)

    # ---- real-world traps (must produce 0 TRACK and 0 REVIEW)
    # Highrise bundled libphonenumber Apache-licensed XML containing "World" & "character" in comments
    hr_phone = u / "AppData" / "LocalLow" / "Pocket Worlds" / "Highrise" / "phonenumbers"
    apache_xml = (
        b"<!-- Copyright (C) 2009 The Libphonenumber Authors\n"
        b"     Licensed under the Apache License, Version 2.0\n"
        b"     Note: 001 represents World in UN M.49; character position rules in phonemetadata.proto -->\n"
        b"<phoneNumberMetadata><territories><territory id='001'/></territories></phoneNumberMetadata>\n"
    )
    for idx in range(4):
        mkfile(hr_phone / f"PhoneNumberMetadata_{idx}.xml", apache_xml * 10)
    # War Selection\gen: install subdir with 18 logs/caches/locks + report-context.json + 3 tiny .storage
    ws_gen = steam / "steamapps" / "common" / "War Selection" / "gen"
    for idx in range(10):
        mkfile(ws_gen / f"session_{idx}.log", b"2026-12-14 [INFO] engine tick\n[WARN] net lag\n" * 20)
    for idx in range(5):
        mkfile(ws_gen / f"debug_{idx}.txt", b"[INFO] shader compile ok\nresolution=1920x1080\n" * 15)
    for idx in range(3):
        mkfile(ws_gen / f"temp_{idx}.cache", b"\x00" * 1024)
        mkfile(ws_gen / f"st_7656119{idx}.storage", b"\x01\x02\x03\x04" * 128)
    mkfile(ws_gen / "report-context.json", b'{"crash":false,"adapter":"DX12","windowWidth":1920}')
    # Stray Linux .wine64 dir on a Windows machine must never be scanned by Windows explorer
    mkfile(u / ".wine64" / "drive_c" / "users" / "alice" / "AppData" / "Roaming" / "FakeWineGame" / "saves" / "s0.sav", b"GVAS" + b"\x00" * 8192)
    # UWP Packages without SystemAppData\wgs
    mkfile(
        u / "AppData" / "Local" / "Packages" / "Microsoft.WindowsStore_8wekyb3d8bbwe" / "SystemAppData" / "Helium" / "User.dat",
        b"\x00" * 16_384,
    )
    # Microsoft\Vault and Microsoft\Windows
    mkfile(u / "AppData" / "Local" / "Microsoft" / "Vault" / "4BF4C442" / "Policy.vpol", b"\x00" * 4096)
    mkfile(u / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Themes" / "cached.dat", b"\x00" * 8192)
    mkfile(u / "AppData" / "Roaming" / "Microsoft" / "Windows" / "StartMenu.xml", b"<start/>")
    # EasyAntiCheat nested hex dirs
    mkfile(
        u / "AppData" / "Roaming" / "EasyAntiCheat" / "a1b2c3d4e5f60718" / "9f8e7d6c5b4a3210" / "anticheat.bin",
        b"\x00" * 8192,
    )
    # Stremio server & Java deployment
    mkfile(u / "AppData" / "Roaming" / "stremio-server" / "stremio-cache" / "blob.dat", b"\x00" * 8192)
    mkfile(u / "AppData" / "Roaming" / "stremio-server" / "server-settings.json", b'{"port":11470}')
    mkfile(u / "AppData" / "LocalLow" / "Sun" / "Java" / "Deployment" / "security" / "trusted.certs", b"\x00" * 4096)
    # Game-named desktop apps (brand-free check!)
    for app_name in ("Athena", "FreeToken", "Strata"):
        ad = u / "AppData" / "Local" / app_name
        mkfile(ad / "settings.json", b'{"theme":"dark","autoUpdate":true}')
        mkfile(ad / "app.log", b"2026-12-14 INFO ready\n" * 30)
        mkfile(ad / "state.ini", b"[ui]\nwidth=1280\n")
    # Embedded WebView2 cache
    mkfile(u / "AppData" / "Local" / "SomeDesktopTool" / "EBWebView" / "Default" / "Cache_Data" / "f_0001", b"\x00" * 8192)
    # Code repo and user docs in Documents (dangerous root)
    repo = u / "Documents" / "flutter-project"
    mkfile(repo / ".git" / "HEAD", b"ref: refs/heads/main\n")
    mkfile(repo / "pubspec.yaml", b"name: demo_app\n")
    mkfile(repo / "lib" / "main.dart", b"void main() {}\n")
    mkfile(u / "Documents" / "work-notes" / "report.pdf", b"%PDF-1.7\n" + b"\x00" * 8192)
    mkfile(u / "Documents" / "work-notes" / "budget.xlsx", b"PK\x03\x04" + b"\x00" * 4096)
    # Steam internal appids 7 and 760
    mkfile(steam / "userdata" / "12345678" / "7" / "remote" / "sharedconfig.vdf", b'"UserRoamingConfigStore" {}')
    mkfile(steam / "userdata" / "12345678" / "760" / "remote" / "screenshots.vdf", b'"Screenshots" {}')
    # Game install subtrees: War Selection AssetEditor/Shaders/Setup/Editor + REPO BepInEx/REPO_Data
    ws = steam / "steamapps" / "common" / "War Selection"
    mkfile(ws / "AssetEditor" / "Shaders" / "main.hlsl", b"float4 main() : SV_TARGET { return 0; }\n")
    mkfile(ws / "Setup" / "install.cfg", b"lang=en\n")
    mkfile(ws / "editor" / "assets" / "fonts" / "arial.ttf", b"\x00" * 8192)
    repo_game = steam / "steamapps" / "common" / "REPO"
    mkfile(repo_game / "BepInEx" / "plugins" / "mod.dll", b"MZ" + b"\x00" * 8192)
    mkfile(repo_game / "REPO_Data" / "level0", b"\x00" * 16_384)
    # Cemu multi-game save root (root itself must NOT leak; leaf title save may appear)
    cemu_save = u / "AppData" / "Roaming" / "Cemu" / "mlc01" / "usr" / "save"
    mkfile(cemu_save / "00050000" / "101c9400" / "user" / "80000001" / "game_data.sav", b"BY\x00\x01" + b"\x00" * 16_384)
    # Empty non-save folder
    (u / "AppData" / "Local" / "EmptyTool" / "Themes").mkdir(parents=True, exist_ok=True)


def build_linux_sandbox(root: Path) -> None:
    h = root / "home" / "alice"
    steam = h / ".steam" / "steam"

    # ---- real games
    # 1. Planet S native (+ Setup & editor/assets/fonts traps)
    ps = h / ".local" / "share" / "Planet S"
    for i in range(4):
        mkfile(ps / "saves" / f"galaxy_{i}.sav", b"PLS1" + b"\x00" * 24_576)
    mkfile(ps / "Setup" / "config.ini", b"[setup]\nlang=en\n")
    mkfile(ps / "editor" / "assets" / "fonts" / "ui.ttf", b"\x00" * 8192)

    # 2. Factorio inside Wine64 prefix
    wfac = h / ".wine64" / "drive_c" / "users" / "alice" / "AppData" / "Roaming" / "Factorio" / "saves"
    for i in range(4):
        mkfile(wfac / f"_autosave{i}.zip", b"PK\x03\x04" + b"\x00" * 40_960)

    # 3. REPO inside Proton compatdata (+ Microsoft/Windows trap inside the same prefix!)
    pfx_u = steam / "steamapps" / "compatdata" / "3241660" / "pfx" / "drive_c" / "users" / "steamuser"
    for i in range(3):
        mkfile(pfx_u / "AppData" / "LocalLow" / "semiwork" / "REPO" / "saves" / f"slot{i}.es3", b'{"save":1}' + b" " * 8192)
    mkfile(pfx_u / "AppData" / "Local" / "Microsoft" / "Windows" / "Caches" / "cversions.2.db", b"\x00" * 8192)

    # 4. OpenTTD native + 5. Flatpak Steam L4D2 + 6. Heroic prefix game + GNOME Flatpak trap
    ot = h / ".local" / "share" / "openttd" / "save"
    for i in range(3):
        mkfile(ot / f"autosave{i}.sav", b"OTTX" + b"\x00" * 24_576)
    fp_steam = h / ".var" / "app" / "com.valvesoftware.Steam" / ".local" / "share" / "Steam"
    mkfile(fp_steam / "userdata" / "12345678" / "550" / "remote" / "save0.sav", b"VALV" + b"\x00" * 16_384)
    heroic_sky = h / "Games" / "Heroic" / "Prefixes" / "Skyrim" / "pfx" / "drive_c" / "users" / "steamuser" / "Documents" / "My Games" / "Skyrim Special Edition" / "Saves"
    for i in range(3):
        mkfile(heroic_sky / f"Save{i}.ess", b"TESV_SAVEGAME" + b"\x00" * 24_576)
    # Non-game Flatpak app trap (org.gnome.* must stay ignored)
    mkfile(h / ".var" / "app" / "org.gnome.Calculator" / "data" / "history.json", b'{"entries":[1,2,3]}')

    # ---- real-world Linux traps (must produce 0 TRACK and 0 REVIEW)
    # Extensionless ELF binaries and Python scripts inside a game root (forces peek to run)
    elf_dir = h / "Saved Games" / "ToolBinaryDir"
    mkfile(elf_dir / "helper_daemon", b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 16_384)
    mkfile(elf_dir / "worker_cli", b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 16_384)
    py_dir = h / "Saved Games" / "ScriptTools"
    mkfile(py_dir / "wkliquid.py", b"#!/usr/bin/env python3\nimport os\ndef main():\n    return 0\n" * 20)
    mkfile(py_dir / "helper.py", b"import sys\nprint('ok')\n" * 20)
    # Empty config junk dirs
    (h / ".config" / "nano").mkdir(parents=True, exist_ok=True)
    (h / ".config" / "htop").mkdir(parents=True, exist_ok=True)
    # Editor config & GPUCache
    mkfile(h / ".config" / "Code" / "User" / "settings.json", b'{"editor.fontSize":14}')
    mkfile(h / ".config" / "Code" / "GPUCache" / "data_0", b"\x00" * 8192)
    # Trash & Steam internal appid 7
    mkfile(h / ".local" / "share" / "Trash" / "files" / "deleted.dat", b"\x00" * 8192)
    mkfile(steam / "userdata" / "12345678" / "7" / "remote" / "sharedconfig.vdf", b'"UserRoamingConfigStore" {}')
    # Media player / terminal / desktop configs containing words like "player", "chapter", "position"
    mkfile(h / ".config" / "vlc" / "vlcrc", b"[core]\n# video player chapter position\nfullscreen=0\n" * 20)
    mkfile(h / ".config" / "btop" / "btop.conf", b"color_theme = \"Default\"\n# graph position world\n" * 20)
    mkfile(h / ".config" / "pipewire" / "pipewire.conf", b"context.properties = { default.clock.rate = 48000 }\n")
    mkfile(h / ".local" / "share" / "hoard" / "detection.json", b'{"games":[{"found_paths":["/a"],"savegame":true,"playtime":10}]}')


def build_macos_sandbox(root: Path) -> None:
    u = root / "Users" / "Alice"
    app_sup = u / "Library" / "Application Support"
    steam = app_sup / "Steam"

    # ---- real macOS games
    # 1. Factorio native macOS
    fac = app_sup / "factorio" / "saves"
    for i in range(4):
        mkfile(fac / f"_autosave{i}.zip", b"PK\x03\x04" + b"\x00" * 40_960)

    # 2. Stardew Valley native macOS
    sv = app_sup / "StardewValley" / "Saves"
    mkfile(sv / "Farm_99" / "SaveGameInfo", b"<Farmer><name>Alice</name></Farmer>")
    mkfile(sv / "Farm_99" / "Farm_99.sav", b"<SaveGame/>" + b" " * 16_384)

    # 3. Stellaris on macOS (broad catalog parent + dedicated save games child)
    stel = u / "Documents" / "Paradox Interactive" / "Stellaris"
    mkfile(stel / "settings.txt", b'language="l_english"\n')
    mkfile(stel / "save games" / "empire1" / "ironman.sav", b"PK\x03\x04" + b"\x00" * 32_768)

    # 4. Steam Cloud Left 4 Dead 2 (appid 550) + Auto-Cloud `ac/` trap
    l4d = steam / "userdata" / "12345678" / "550"
    mkfile(l4d / "remote" / "save0.sav", b"VALV" + b"\x00" * 24_576)
    mkfile(l4d / "ac" / "MacAppSupport" / "mirror.sav", b"VALV" + b"\x00" * 24_576)

    # 5. Doki Doki Literature Club under macOS Steam (+ DDLC.app trap)
    ddlc = steam / "steamapps" / "common" / "Doki Doki Literature Club"
    mkfile(ddlc / "game" / "scripts.rpa", b"RPA-3.0 " + b"\x00" * 16_384)
    mkfile(ddlc / "game" / "saves" / "1-1-LT1.save", b"PK\x03\x04" + b"\x00" * 16_384)
    mkfile(ddlc / "game" / "saves" / "persistent", b"\x80\x02" + b"\x00" * 8192)
    mkfile(ddlc / "DDLC.app" / "Contents" / "Resources" / "Info.plist", b"<plist/>")

    # 6. Sandboxed Mac App Store game under Library/Containers/<bundle>/Data/Library/Application Support
    sb_game = u / "Library" / "Containers" / "com.indie.starforge" / "Data" / "Library" / "Application Support" / "StarForge" / "Saves"
    for i in range(3):
        mkfile(sb_game / f"slot_{i}.sav", b"GVAS" + b"\x00" * 16_384)

    # 7. Unlisted indie Unity game on macOS
    vq = app_sup / "SmallIndie" / "VoxelQuest"
    mkfile(vq / "Player.log", b"Mono path[0] = 'VoxelQuest.app/Contents/Resources/Data/Managed'\n")
    for i in range(3):
        mkfile(vq / "Saves" / f"world_{i}.sav", b"VQ01" + b"\x00" * 16_384)

    # 8. Godot game user data, as found on a real Mac (15-12-2026): JSON slots under `saves`.
    gd = app_sup / "Godot" / "app_userdata" / "Juego Godot"
    for i in range(1, 4):
        mkfile(gd / "saves" / f"slot_{i}.json", b'{"level": 3, "player": {"hp": 10, "gold": 250}, "playtime": 5321, "inventory": ['
               + b", ".join(b'{"item": "potion", "qty": 2}' for _ in range(40)) + b"]}")
    mkfile(gd / "settings.cfg", b"[audio]\nmaster=0.8\n")

    # 9. Launcher keeping a game's saves under an opaque id, named only by a file inside:
    # the case the content peek exists for.
    mapped = app_sup / "GameHubX" / "183496491694" / "saves"
    mkfile(mapped / "txt.txt", b"183496491694=Xbox Hollow Knight\n")
    mkfile(mapped / "user1.dat", b"\x00\x13\x37" + b"\x00" * 8192)

    # ---- real-world macOS traps (must produce 0 TRACK and 0 REVIEW)
    # Chromium internals of an Electron app: the SQLite schema has a `profile_id` column and
    # was TRACKed as a save on a real Mac.
    ukm = app_sup / "Codex" / "segmentation_platform"
    mkfile(ukm / "ukm_db", b"SQLite format 3\x00" + b"\x00" * 80
           + b"CREATE TABLE metrics(id INTEGER PRIMARY KEY,profile_id INTEGER,event_id INTEGER,metric_hash TEXT)" + b"\x00" * 4096)
    mkfile(ukm / "ukm_db-wal", b"\x37\x7f\x06\x82" + b"\x00" * 8192)
    plug = app_sup / "Codex" / "executor-plugins" / "unified-computer-use" / "9f2c4e1ab7d03e55"
    mkfile(plug / "manifest.json", b'{"name": "unified-computer-use", "version": "1.4.2", "description": "Computer use executor", "main": "index.js"}')
    mkfile(plug / "state.json", b'{"checkpoint": "2026-12-14T10:00:00Z", "profile": "default", "session": 4}')
    mkfile(plug / "index.js", b"module.exports = function run(ctx) { return ctx.exec(); };\n")
    # Godot editor data next to the games' user data.
    mkfile(app_sup / "Godot" / "editor_settings-4.3.tres", b'[gd_resource type="EditorSettings" format=3]\n')
    (app_sup / "Godot" / "feature_profiles").mkdir(parents=True, exist_ok=True)
    mkfile(app_sup / "Godot" / "script_templates" / "Node" / "default.gd", b"extends Node\nfunc _ready():\n\tpass\n")
    # A launcher's library cache naming several catalog games: a listing, not a save.
    lib = app_sup / "GameHubX" / "library"
    mkfile(lib / "games.json", b'[{"name": "Hollow Knight", "appid": 367520}, {"name": "Stardew Valley", "appid": 413150}, {"name": "Factorio", "appid": 427520}]')
    mkfile(lib / "covers.json", b'{"updated": "2026-12-14", "count": 3}')
    # Doki Doki Literature Club's own character files inside the install tree.
    for ch in ("monika", "sayori", "natsuki", "yuri"):
        mkfile(ddlc / "characters" / f"{ch}.chr", b"\x89\x50\x4e\x47" + b"\x00" * 16_384)
    mkfile(app_sup / "com.apple.TCC" / "TCC.db", b"SQLite format 3\x00" + b"\x00" * 4096)
    mkfile(app_sup / "MobileSync" / "Backup" / "device01" / "Manifest.db", b"SQLite format 3\x00" + b"\x00" * 8192)
    mkfile(app_sup / "AddressBook" / "AddressBook-v22.abcddb", b"SQLite format 3\x00" + b"\x00" * 8192)
    mkfile(app_sup / "CrashReporter" / "crash_01.plist", b"<plist/>")
    mkfile(app_sup / "CloudDocs" / "session" / "db" / "client.db", b"SQLite format 3\x00" + b"\x00" * 8192)
    mkfile(app_sup / "Dock" / "desktoppicture.db", b"SQLite format 3\x00" + b"\x00" * 4096)
    # macOS desktop apps (Athena contrastive + Raycast)
    for mapp in ("Athena", "Raycast"):
        mkfile(app_sup / mapp / "settings.json", b'{"theme":"dark","telemetry":false}')
        mkfile(app_sup / mapp / "app.log", b"2026-12-15 [INFO] launch\n" * 20)
    # Apple sandbox container (`com.apple.Safari`) + Library/Caches + Saved Application State
    mkfile(u / "Library" / "Containers" / "com.apple.Safari" / "Data" / "Library" / "Application Support" / "Bookmarks" / "data.dat", b"\x00" * 8192)
    mkfile(u / "Library" / "Caches" / "com.vendor.tool" / "cache.db", b"\x00" * 8192)
    mkfile(u / "Library" / "Saved Application State" / "com.vendor.tool.savedState" / "windows.plist", b"<plist/>")
    # Extensionless Mach-O 64-bit binaries inside a game root (caught by peek!)
    macho_dir = u / "Saved Games" / "MachOBinaryDir"
    mkfile(macho_dir / "helper_tool", b"\xcf\xfa\xed\xfe" + b"\x00" * 16_384)
    mkfile(macho_dir / "daemon_bin", b"\xcf\xfa\xed\xfe" + b"\x00" * 16_384)
    # Swift code repository in Documents
    swift_repo = u / "Documents" / "swift-project"
    mkfile(swift_repo / ".git" / "HEAD", b"ref: refs/heads/main\n")
    mkfile(swift_repo / "Package.swift", b"// swift-tools-version:5.9\nimport PackageDescription\n")
    mkfile(swift_repo / "Sources" / "main.swift", b"print(\"hello\")\n")
    # Steam internal appid 7 on macOS
    mkfile(steam / "userdata" / "12345678" / "7" / "remote" / "sharedconfig.vdf", b'"UserRoamingConfigStore" {}')
    # Stray Linux .wine64 dir on macOS must never be scanned by macOS explorer
    mkfile(u / ".wine64" / "drive_c" / "users" / "alice" / "AppData" / "Roaming" / "FakeWineGame" / "saves" / "s0.sav", b"GVAS" + b"\x00" * 8192)


def verify_windows(report: Dict[str, Any]) -> List[Tuple[str, bool, str]]:
    checks: List[Tuple[str, bool, str]] = []
    tracks = report["tracks"]
    reviews = report["reviews"]
    all_findings = tracks + reviews

    def _norm(f: Dict[str, Any]) -> str:
        return f["virtual_path"].replace("\\", "/").lower()

    track_paths = [_norm(f) for f in tracks]
    review_paths = [_norm(f) for f in reviews]
    all_paths = [_norm(f) for f in all_findings]

    expected_tracks = [
        ("win_track_factorio", "appdata/roaming/factorio/saves"),
        ("win_track_satisfactory", "appdata/local/factorygame/saved/savegames"),
        ("win_track_stellaris", "documents/paradox interactive/stellaris/save games"),
        ("win_track_l4d2_appid550", "steam/userdata/12345678/550/remote"),
        ("win_track_ddlc_saves", "steamapps/common/doki doki literature club/game/saves"),
        ("win_track_stardew", "appdata/roaming/stardewvalley/saves"),
        ("win_track_skyrim", "documents/my games/skyrim special edition/saves"),
        ("win_track_unlisted_starforge", "appdata/locallow/smallindie/starforge/saves"),
        ("win_track_unity_player_log_not_demoted", "appdata/locallow/computer lunch/cell to singularity"),
    ]
    for name, needle in expected_tracks:
        hit = any(needle in p for p in track_paths)
        checks.append((name, hit, "found in TRACK" if hit else f"MISSING (tracks={track_paths})"))

    # Empty catalog-exact folder must surface as REVIEW [empty_folder_wait], never TRACK.
    hk_rev = any(
        "team cherry/hollow knight" in _norm(f) and f["hard_guard"] == "empty_folder_wait"
        for f in reviews
    )
    checks.append((
        "win_review_empty_catalog_hollow_knight",
        hk_rev,
        "found REVIEW [empty_folder_wait]" if hk_rev else f"MISSING (reviews={review_paths})",
    ))

    # Zero parent leaks (neither TRACK nor REVIEW).
    forbidden_parents = [
        "documents/paradox interactive/stellaris",
        "appdata/local/factorygame/saved",
        "appdata/local/factorygame",
        "appdata/roaming/cemu/mlc01/usr/save",
        "steamapps/common/doki doki literature club/game",
    ]
    leaked_parents = [p for p in all_paths if any(p.endswith(fp) for fp in forbidden_parents)]
    checks.append((
        "win_zero_parent_leaks",
        len(leaked_parents) == 0,
        "clean" if not leaked_parents else f"LEAKED PARENTS: {leaked_parents}",
    ))

    # Zero false TRACKs or false REVIEWs on any trap directory.
    allowed_substrings = [
        "factorio/saves",
        "factorygame/saved/savegames",
        "paradox interactive/stellaris/save games",
        "userdata/12345678/550/remote",
        "doki doki literature club/game/saves",
        "stardewvalley/saves",
        "skyrim special edition/saves",
        "smallindie/starforge/saves",
        "computer lunch/cell to singularity",
        "team cherry/hollow knight",
        # Cemu leaf title save (deep inside mlc01/usr/save) is a genuine game save.
        "cemu/mlc01/usr/save/00050000/101c9400",
    ]
    unexpected_tracks = [p for p in track_paths if not any(a in p for a in allowed_substrings)]
    unexpected_reviews = [p for p in review_paths if not any(a in p for a in allowed_substrings)]
    checks.append((
        "win_zero_false_tracks",
        len(unexpected_tracks) == 0,
        "0 false TRACK" if not unexpected_tracks else f"FALSE TRACKS: {unexpected_tracks}",
    ))
    checks.append((
        "win_zero_false_reviews",
        len(unexpected_reviews) == 0,
        "0 false REVIEW" if not unexpected_reviews else f"FALSE REVIEWS: {unexpected_reviews}",
    ))
    return checks


def verify_linux(report: Dict[str, Any]) -> List[Tuple[str, bool, str]]:
    checks: List[Tuple[str, bool, str]] = []
    tracks = report["tracks"]
    reviews = report["reviews"]

    def _norm(f: Dict[str, Any]) -> str:
        return f["virtual_path"].replace("\\", "/").lower()

    track_paths = [_norm(f) for f in tracks]
    review_paths = [_norm(f) for f in reviews]

    expected_tracks = [
        ("linux_track_planet_s", ".local/share/planet s/saves"),
        ("linux_track_wine_factorio", ".wine64/drive_c/users/alice/appdata/roaming/factorio/saves"),
        ("linux_track_proton_repo", "compatdata/3241660/pfx/drive_c/users/steamuser/appdata/locallow/semiwork/repo/saves"),
        ("linux_track_openttd", ".local/share/openttd/save"),
        ("linux_track_flatpak_steam_l4d2", "com.valvesoftware.steam/.local/share/steam/userdata/12345678/550/remote"),
        ("linux_track_heroic_skyrim", "games/heroic/prefixes/skyrim/pfx/drive_c/users/steamuser/documents/my games/skyrim special edition/saves"),
    ]
    for name, needle in expected_tracks:
        hit = any(needle in p for p in track_paths)
        checks.append((name, hit, "found in TRACK" if hit else f"MISSING (tracks={track_paths})"))

    allowed_substrings = [
        "planet s/saves",
        "factorio/saves",
        "semiwork/repo/saves",
        "openttd/save",
        "550/remote",
        "skyrim special edition/saves",
    ]
    unexpected_tracks = [p for p in track_paths if not any(a in p for a in allowed_substrings)]
    unexpected_reviews = [p for p in review_paths if not any(a in p for a in allowed_substrings)]
    checks.append((
        "linux_zero_false_tracks",
        len(unexpected_tracks) == 0,
        "0 false TRACK" if not unexpected_tracks else f"FALSE TRACKS: {unexpected_tracks}",
    ))
    checks.append((
        "linux_zero_false_reviews",
        len(unexpected_reviews) == 0,
        "0 false REVIEW" if not unexpected_reviews else f"FALSE REVIEWS: {unexpected_reviews}",
    ))
    return checks


def verify_macos(report: Dict[str, Any]) -> List[Tuple[str, bool, str]]:
    checks: List[Tuple[str, bool, str]] = []
    tracks = report["tracks"]
    reviews = report["reviews"]
    all_findings = tracks + reviews

    def _norm(f: Dict[str, Any]) -> str:
        return f["virtual_path"].replace("\\", "/").lower()

    track_paths = [_norm(f) for f in tracks]
    review_paths = [_norm(f) for f in reviews]
    all_paths = [_norm(f) for f in all_findings]

    expected_tracks = [
        ("mac_track_factorio", "library/application support/factorio/saves"),
        ("mac_track_stardew", "library/application support/stardewvalley/saves"),
        ("mac_track_stellaris", "documents/paradox interactive/stellaris/save games"),
        ("mac_track_l4d2_appid550", "library/application support/steam/userdata/12345678/550/remote"),
        ("mac_track_ddlc_saves", "steamapps/common/doki doki literature club/game/saves"),
        ("mac_track_sandbox_container_starforge", "library/containers/com.indie.starforge/data/library/application support/starforge/saves"),
        ("mac_track_unlisted_voxelquest", "library/application support/smallindie/voxelquest/saves"),
        ("mac_track_launcher_id_mapped", "library/application support/gamehubx/183496491694/saves"),
    ]
    for name, needle in expected_tracks:
        hit = any(needle in p for p in track_paths)
        checks.append((name, hit, "found in TRACK" if hit else f"MISSING (tracks={track_paths})"))

    # A few KB of JSON slots in an unlisted Godot game may be TRACK or REVIEW, never missed.
    godot_hit = any(p.endswith("godot/app_userdata/juego godot/saves") for p in all_paths)
    checks.append((
        "mac_listed_godot_user_saves",
        godot_hit,
        "listed" if godot_hit else f"MISSING (findings={all_paths})",
    ))
    mapped = [f for f in tracks if _norm(f).endswith("gamehubx/183496491694/saves")]
    checks.append((
        "mac_launcher_id_names_the_game",
        bool(mapped) and mapped[0]["slug"] == "hollow-knight",
        f"slug={mapped[0]['slug'] if mapped else None}",
    ))
    ddlc_chars = [p for p in track_paths if p.endswith("doki doki literature club/characters")]
    checks.append((
        "mac_ddlc_characters_not_track",
        not ddlc_chars,
        "not TRACK" if not ddlc_chars else "TRACKED the install's character files",
    ))

    forbidden_parents = [
        "documents/paradox interactive/stellaris",
        "steamapps/common/doki doki literature club/game",
    ]
    leaked_parents = [p for p in all_paths if any(p.endswith(fp) for fp in forbidden_parents)]
    checks.append((
        "mac_zero_parent_leaks",
        len(leaked_parents) == 0,
        "clean" if not leaked_parents else f"LEAKED PARENTS: {leaked_parents}",
    ))

    allowed_substrings = [
        "factorio/saves",
        "stardewvalley/saves",
        "paradox interactive/stellaris/save games",
        "userdata/12345678/550/remote",
        "doki doki literature club/game/saves",
        "starforge/saves",
        "voxelquest/saves",
        "juego godot/saves",
        "gamehubx/183496491694/saves",
    ]
    # Asking about the install's character files is fine; keeping them is not.
    review_ok = allowed_substrings + ["doki doki literature club/characters"]
    unexpected_tracks = [p for p in track_paths if not any(a in p for a in allowed_substrings)]
    unexpected_reviews = [p for p in review_paths if not any(a in p for a in review_ok)]
    checks.append((
        "mac_zero_false_tracks",
        len(unexpected_tracks) == 0,
        "0 false TRACK" if not unexpected_tracks else f"FALSE TRACKS: {unexpected_tracks}",
    ))
    checks.append((
        "mac_zero_false_reviews",
        len(unexpected_reviews) == 0,
        "0 false REVIEW" if not unexpected_reviews else f"FALSE REVIEWS: {unexpected_reviews}",
    ))
    return checks


def main() -> int:
    if not Path(BIN).is_file():
        print(f"ERROR: compiled binary not found at {BIN}")
        return 1

    tmp = Path(tempfile.mkdtemp(prefix="hoard_synth_pc_"))
    try:
        cat_path = tmp / "synth_catalog.json"
        write_synth_catalog(cat_path)

        win_sb = tmp / "win_pc"
        lin_sb = tmp / "linux_pc"
        mac_sb = tmp / "mac_pc"
        build_windows_sandbox(win_sb)
        build_linux_sandbox(lin_sb)
        build_macos_sandbox(mac_sb)

        win_rep = run_explore(win_sb, "win", cat_path)
        lin_rep = run_explore(lin_sb, "linux", cat_path)
        mac_rep = run_explore(mac_sb, "mac", cat_path)

        print("=== HOARD-AI SYNTHETIC PC END-TO-END TEST (WIN + LINUX + MACOS) ===")
        print(
            f"  Windows sandbox: {win_rep['visited_total']} dirs in {win_rep['explore_wall_ms']:.1f} ms "
            f"(TRACK={len(win_rep['tracks'])}, REVIEW={len(win_rep['reviews'])}, peeked={win_rep['files_peeked']}f)"
        )
        print(
            f"  Linux sandbox:   {lin_rep['visited_total']} dirs in {lin_rep['explore_wall_ms']:.1f} ms "
            f"(TRACK={len(lin_rep['tracks'])}, REVIEW={len(lin_rep['reviews'])}, peeked={lin_rep['files_peeked']}f)"
        )
        print(
            f"  macOS sandbox:   {mac_rep['visited_total']} dirs in {mac_rep['explore_wall_ms']:.1f} ms "
            f"(TRACK={len(mac_rep['tracks'])}, REVIEW={len(mac_rep['reviews'])}, peeked={mac_rep['files_peeked']}f)"
        )

        checks = verify_windows(win_rep) + verify_linux(lin_rep) + verify_macos(mac_rep)
        failed = 0
        for name, ok, detail in checks:
            tag = "PASS" if ok else "FAIL"
            print(f"  [{tag}] {name}: {detail}")
            if not ok:
                failed += 1
        print(f"\nSynthetic PC summary: {len(checks) - failed}/{len(checks)} passed")
        return 1 if failed else 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
