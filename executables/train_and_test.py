"""Train, export, stress-test, and live-audit the executable classifier prototype.

Writes generated experimental binary and metrics under `data/experiments/`
(gitignored) so the tracked tree stays clean of unverified binaries and local
process snapshots.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.flat_model import (
    compute_conformal_thresholds,
    fit_platt,
    fit_quantized_text_layer,
    flatten_lgb_booster,
    predict_quantized_linear,
    sigmoid,
)
from executables.features import (
    OS_LINUX,
    OS_MACOS,
    OS_WINDOWS,
    PROC_BUILD_ID,
    PROC_HASH_BUCKETS,
    PROC_SCHEMA_VERSION,
    TABULAR_FEATURE_NAMES,
    ExeDirContext,
    ProcessInput,
    extract_proc_tabular_features,
    extract_proc_text_features,
    scan_exe_dir,
)
from executables.model import ProcModel
from executables.shapes import add_structural_families

LUDUSAVI_JSON = Path(
    os.environ.get("HOARD_LUDUSAVI_JSON", str(Path.home() / ".cache/hoard/ludusavi-catalog.json"))
)
MODEL_DIR = ROOT_DIR / "models"
OUT_DIR = MODEL_DIR

EMULATOR_EXES = [
    ("retroarch", "retroarch.exe", "retroarch"),
    ("dolphin", "Dolphin.exe", "dolphin-emu"),
    ("pcsx2", "pcsx2-qt.exe", "pcsx2-qt"),
    ("rpcs3", "rpcs3.exe", "rpcs3"),
    ("ryujinx", "Ryujinx.exe", "Ryujinx"),
    ("yuzu", "yuzu.exe", "yuzu"),
    ("cemu", "Cemu.exe", "Cemu"),
    ("ppsspp", "PPSSPPWindows64.exe", "PPSSPPSDL"),
    ("duckstation", "duckstation-qt-x64-ReleaseLTCG.exe", "duckstation-qt"),
    ("mgba", "mGBA.exe", "mgba-qt"),
    ("melonds", "melonDS.exe", "melonDS"),
    ("xemu", "xemu.exe", "xemu"),
    ("flycast", "flycast.exe", "flycast"),
    ("azahar", "azahar.exe", "azahar"),
    ("eden", "eden.exe", "eden"),
    ("shadps4", "shadPS4.exe", "shadps4"),
]

# Non-game families live ONLY in training data (brand-free model code).
NONGAME_FAMILIES: List[Tuple[str, str, str, int, str, str, Tuple[float, float], Tuple[float, float]]] = [
    # (group, proc, exe_path, os, parent, dir_kind, cpu_range, mem_range)
    ("browser-chrome", "chrome.exe", "C:/Program Files/Google/Chrome/Application/chrome.exe", OS_WINDOWS, "explorer.exe", "electron", (1.0, 45.0), (180.0, 2200.0)),
    ("browser-chrome", "chrome", "/opt/google/chrome/chrome", OS_LINUX, "gnome-shell", "electron", (1.0, 55.0), (200.0, 2400.0)),
    ("browser-chromium", "chromium", "/usr/lib/chromium/chromium", OS_LINUX, "gnome-shell", "electron", (1.0, 40.0), (180.0, 1800.0)),
    ("browser-brave", "brave.exe", "C:/Program Files/BraveSoftware/Brave-Browser/Application/brave.exe", OS_WINDOWS, "explorer.exe", "electron", (1.0, 40.0), (150.0, 1900.0)),
    ("browser-brave", "brave", "/opt/brave.com/brave/brave", OS_LINUX, "systemd", "electron", (1.0, 45.0), (150.0, 2100.0)),
    ("browser-edge", "msedge.exe", "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", OS_WINDOWS, "explorer.exe", "electron", (0.5, 35.0), (140.0, 1500.0)),
    ("browser-firefox", "firefox.exe", "C:/Program Files/Mozilla Firefox/firefox.exe", OS_WINDOWS, "explorer.exe", "electron", (1.0, 50.0), (250.0, 2600.0)),
    ("browser-firefox", "firefox", "/usr/lib/firefox/firefox", OS_LINUX, "gnome-shell", "electron", (1.0, 45.0), (250.0, 2400.0)),
    ("browser-comet", "comet.exe", "C:/Users/user/AppData/Local/Programs/Comet/comet.exe", OS_WINDOWS, "explorer.exe", "electron", (2.0, 50.0), (180.0, 1400.0)),
    ("webview", "msedgewebview2.exe", "C:/Program Files (x86)/Microsoft/EdgeWebView/Application/msedgewebview2.exe", OS_WINDOWS, "explorer.exe", "electron", (0.2, 20.0), (60.0, 500.0)),
    ("webview", "WebKitWebProces", "/usr/lib/x86_64-linux-gnu/webkit2gtk-4.1/WebKitWebProcess", OS_LINUX, "hoard-desktop", "plain", (0.5, 45.0), (80.0, 900.0)),
    ("webview", "QtWebEngineProc", "/usr/lib/qt6/libexec/QtWebEngineProcess", OS_LINUX, "python3", "plain", (0.5, 30.0), (70.0, 600.0)),
    ("webview", "CefSharp.BrowserSubprocess.exe", "C:/Program Files/Vendor/App/CefSharp.BrowserSubprocess.exe", OS_WINDOWS, "app.exe", "electron", (0.2, 25.0), (60.0, 400.0)),
    ("ide-vscode", "Code.exe", "C:/Users/user/AppData/Local/Programs/Microsoft VS Code/Code.exe", OS_WINDOWS, "explorer.exe", "electron", (2.0, 60.0), (300.0, 2200.0)),
    ("ide-vscode", "code", "/usr/share/code/code", OS_LINUX, "gnome-shell", "electron", (2.0, 55.0), (300.0, 2000.0)),
    ("ide-cursor", "Cursor.exe", "C:/Users/user/AppData/Local/Programs/cursor/Cursor.exe", OS_WINDOWS, "explorer.exe", "electron", (2.0, 65.0), (350.0, 2400.0)),
    ("ide-cursor", "cursor", "/opt/cursor/cursor", OS_LINUX, "gnome-shell", "electron", (2.0, 65.0), (350.0, 2200.0)),
    ("ide-windsurf", "Windsurf.exe", "C:/Users/user/AppData/Local/Programs/Windsurf/Windsurf.exe", OS_WINDOWS, "explorer.exe", "electron", (2.0, 60.0), (350.0, 2000.0)),
    ("ide-zed", "zed", "/home/user/.local/bin/zed", OS_LINUX, "gnome-shell", "dev", (2.0, 50.0), (200.0, 1400.0)),
    ("ide-vs", "devenv.exe", "C:/Program Files/Microsoft Visual Studio/2022/Community/Common7/IDE/devenv.exe", OS_WINDOWS, "explorer.exe", "dev", (5.0, 75.0), (600.0, 3500.0)),
    ("ai-agy", "agy", "/home/user/.local/bin/agy", OS_LINUX, "bash", "dev", (15.0, 95.0), (150.0, 1600.0)),
    ("ai-agy", "agy", "/home/user/.antigravity/bin/agy", OS_LINUX, "zsh", "dev", (15.0, 95.0), (150.0, 1600.0)),
    ("ai-agy", "agy.exe", "C:/Users/user/AppData/Local/Programs/Antigravity/agy.exe", OS_WINDOWS, "pwsh.exe", "electron", (10.0, 85.0), (180.0, 1500.0)),
    ("ai-claude", "claude", "/home/user/.local/bin/claude", OS_LINUX, "bash", "dev", (5.0, 75.0), (120.0, 900.0)),
    ("ai-claude", "Claude.exe", "C:/Users/user/AppData/Local/Programs/Claude/Claude.exe", OS_WINDOWS, "explorer.exe", "electron", (1.0, 35.0), (180.0, 900.0)),
    ("ai-opencode", "opencode", "/home/user/.local/bin/opencode", OS_LINUX, "bash", "dev", (5.0, 80.0), (100.0, 900.0)),
    ("ai-ollama", "ollama", "/usr/local/bin/ollama", OS_LINUX, "systemd", "plain", (10.0, 95.0), (500.0, 6000.0)),
    ("ai-ollama", "ollama.exe", "C:/Users/user/AppData/Local/Programs/Ollama/ollama.exe", OS_WINDOWS, "explorer.exe", "plain", (10.0, 95.0), (500.0, 6000.0)),
    ("ai-lmstudio", "LM Studio.exe", "C:/Users/user/AppData/Local/Programs/LM Studio/LM Studio.exe", OS_WINDOWS, "explorer.exe", "electron", (5.0, 90.0), (400.0, 5000.0)),
    ("ai-llamabench", "llama-bench", "/home/user/llama.cpp/build/bin/llama-bench", OS_LINUX, "bash", "dev", (40.0, 99.0), (500.0, 5000.0)),
    ("ai-chatgpt", "ChatGPT.exe", "C:/Users/user/AppData/Local/Programs/ChatGPT/ChatGPT.exe", OS_WINDOWS, "explorer.exe", "electron", (1.0, 30.0), (180.0, 900.0)),
    ("chat-discord", "Discord.exe", "C:/Users/user/AppData/Local/Discord/app-1.0.9165/Discord.exe", OS_WINDOWS, "explorer.exe", "electron", (0.5, 25.0), (200.0, 1200.0)),
    ("chat-discord", "Discord", "/opt/discord/Discord", OS_LINUX, "gnome-shell", "electron", (0.5, 25.0), (200.0, 1100.0)),
    ("chat-slack", "slack.exe", "C:/Users/user/AppData/Local/slack/app-4.38/slack.exe", OS_WINDOWS, "explorer.exe", "electron", (0.5, 20.0), (180.0, 900.0)),
    ("notes-obsidian", "Obsidian.exe", "C:/Users/user/AppData/Local/Programs/obsidian/Obsidian.exe", OS_WINDOWS, "explorer.exe", "electron", (0.5, 20.0), (150.0, 800.0)),
    ("notes-notion", "Notion.exe", "C:/Users/user/AppData/Local/Programs/Notion/Notion.exe", OS_WINDOWS, "explorer.exe", "electron", (0.5, 20.0), (180.0, 900.0)),
    ("chat-whatsapp", "whatsapp-for-linux", "/snap/whatsapp-for-linux/60/usr/bin/whatsapp-for-linux", OS_LINUX, "systemd", "plain", (0.5, 20.0), (100.0, 500.0)),
    ("dev-rustc", "rustc", "/home/user/.rustup/toolchains/stable/bin/rustc", OS_LINUX, "cargo", "dev", (50.0, 99.0), (150.0, 2500.0)),
    ("dev-rustc", "rustc.exe", "C:/Users/user/.rustup/toolchains/stable/bin/rustc.exe", OS_WINDOWS, "cargo.exe", "dev", (50.0, 99.0), (150.0, 2500.0)),
    ("dev-cargo", "cargo", "/home/user/.cargo/bin/cargo", OS_LINUX, "bash", "dev", (10.0, 80.0), (60.0, 800.0)),
    ("dev-cc1plus", "cc1plus", "/usr/libexec/gcc/x86_64-linux-gnu/13/cc1plus", OS_LINUX, "make", "dev", (60.0, 99.0), (150.0, 1800.0)),
    ("dev-node", "node", "/home/user/.nvm/versions/node/v22.0.0/bin/node", OS_LINUX, "bash", "dev", (5.0, 85.0), (100.0, 1500.0)),
    ("dev-node", "node.exe", "C:/Program Files/nodejs/node.exe", OS_WINDOWS, "pwsh.exe", "dev", (5.0, 85.0), (100.0, 1500.0)),
    ("dev-docker", "dockerd", "/usr/bin/dockerd", OS_LINUX, "systemd", "plain", (0.5, 30.0), (100.0, 800.0)),
    ("sync-onedrive", "OneDrive.exe", "C:/Users/user/AppData/Local/Microsoft/OneDrive/OneDrive.exe", OS_WINDOWS, "explorer.exe", "plain", (0.5, 25.0), (80.0, 400.0)),
    ("sync-dropbox", "Dropbox.exe", "C:/Program Files (x86)/Dropbox/Client/Dropbox.exe", OS_WINDOWS, "explorer.exe", "plain", (0.5, 25.0), (100.0, 500.0)),
    ("sync-syncthing", "syncthing", "/usr/bin/syncthing", OS_LINUX, "systemd", "plain", (0.5, 35.0), (60.0, 400.0)),
    ("sync-nextcloud", "nextcloud.exe", "C:/Program Files/Nextcloud/nextcloud.exe", OS_WINDOWS, "explorer.exe", "plain", (0.5, 20.0), (80.0, 350.0)),
    ("launcher-steam", "steam.exe", "C:/Program Files (x86)/Steam/steam.exe", OS_WINDOWS, "explorer.exe", "electron", (1.0, 30.0), (200.0, 900.0)),
    ("launcher-steam", "steamwebhelper.exe", "C:/Program Files (x86)/Steam/bin/cef/cef.win7x64/steamwebhelper.exe", OS_WINDOWS, "steam.exe", "electron", (1.0, 35.0), (150.0, 1100.0)),
    ("launcher-steam", "steam", "/home/user/.local/share/Steam/ubuntu12_32/steam", OS_LINUX, "systemd", "plain", (1.0, 30.0), (200.0, 800.0)),
    ("launcher-steam", "steamwebhelper", "/home/user/.local/share/Steam/ubuntu12_64/steamwebhelper", OS_LINUX, "steam", "electron", (1.0, 35.0), (150.0, 1100.0)),
    ("launcher-epic", "EpicGamesLauncher.exe", "C:/Program Files (x86)/Epic Games/Launcher/Portal/Binaries/Win64/EpicGamesLauncher.exe", OS_WINDOWS, "explorer.exe", "electron", (1.0, 35.0), (200.0, 1000.0)),
    ("launcher-gog", "GalaxyClient.exe", "C:/Program Files (x86)/GOG Galaxy/GalaxyClient.exe", OS_WINDOWS, "explorer.exe", "electron", (0.5, 25.0), (120.0, 700.0)),
    ("launcher-ea", "EADesktop.exe", "C:/Program Files/Electronic Arts/EA Desktop/EA Desktop/EADesktop.exe", OS_WINDOWS, "explorer.exe", "electron", (0.5, 25.0), (140.0, 700.0)),
    ("launcher-ubisoft", "upc.exe", "C:/Program Files (x86)/Ubisoft/Ubisoft Game Launcher/upc.exe", OS_WINDOWS, "explorer.exe", "electron", (0.5, 25.0), (120.0, 650.0)),
    ("launcher-ubisoft", "UbisoftGameLauncher.exe", "C:/Program Files (x86)/Ubisoft/Ubisoft Game Launcher/UbisoftGameLauncher.exe", OS_WINDOWS, "steam.exe", "plain", (0.5, 20.0), (80.0, 400.0)),
    ("launcher-playnite", "Playnite.DesktopApp.exe", "C:/Users/user/AppData/Local/Playnite/Playnite.DesktopApp.exe", OS_WINDOWS, "explorer.exe", "plain", (1.0, 35.0), (150.0, 900.0)),
    ("launcher-bnet", "Battle.net.exe", "C:/Program Files (x86)/Battle.net/Battle.net.exe", OS_WINDOWS, "explorer.exe", "electron", (0.5, 25.0), (150.0, 800.0)),
    ("capture-obs", "obs64.exe", "C:/Program Files/obs-studio/bin/64bit/obs64.exe", OS_WINDOWS, "explorer.exe", "plain", (10.0, 75.0), (300.0, 1800.0)),
    ("capture-obs", "obs", "/usr/bin/obs", OS_LINUX, "gnome-shell", "plain", (10.0, 75.0), (300.0, 1600.0)),
    ("overlay-rtss", "RTSS.exe", "C:/Program Files (x86)/RivaTuner Statistics Server/RTSS.exe", OS_WINDOWS, "explorer.exe", "plain", (0.5, 15.0), (30.0, 150.0)),
    ("overlay-afterburner", "MSIAfterburner.exe", "C:/Program Files (x86)/MSI Afterburner/MSIAfterburner.exe", OS_WINDOWS, "explorer.exe", "plain", (0.5, 20.0), (40.0, 200.0)),
    ("overlay-nvidia", "NVIDIA Overlay.exe", "C:/Program Files/NVIDIA Corporation/NVIDIA App/CEF/NVIDIA Overlay.exe", OS_WINDOWS, "nvcontainer.exe", "electron", (0.5, 25.0), (100.0, 500.0)),
    ("overlay-amd", "AMDRSServ.exe", "C:/Program Files/AMD/CNext/CNext/AMDRSServ.exe", OS_WINDOWS, "services.exe", "plain", (0.5, 25.0), (80.0, 400.0)),
    ("overlay-amd", "cncmd.exe", "C:/Program Files/AMD/CNext/CNext/cncmd.exe", OS_WINDOWS, "services.exe", "plain", (0.5, 25.0), (50.0, 250.0)),
    ("util-topaz", "Topaz Video AI.exe", "C:/Program Files/Topaz Labs LLC/Topaz Video AI/Topaz Video AI.exe", OS_WINDOWS, "explorer.exe", "plain", (30.0, 99.0), (800.0, 6000.0)),
    ("util-winrar", "WinRAR.exe", "C:/Program Files/WinRAR/WinRAR.exe", OS_WINDOWS, "explorer.exe", "plain", (10.0, 80.0), (30.0, 300.0)),
    ("util-ahk", "AutoHotkey64.exe", "C:/Program Files/AutoHotkey/v2/AutoHotkey64.exe", OS_WINDOWS, "explorer.exe", "plain", (0.2, 15.0), (15.0, 80.0)),
    ("util-word", "WINWORD.EXE", "C:/Program Files/Microsoft Office/root/Office16/WINWORD.EXE", OS_WINDOWS, "explorer.exe", "plain", (1.0, 35.0), (180.0, 900.0)),
    ("util-nxopt", "NX Optimizer.exe", "C:/Users/user/Downloads/NX Optimizer/NX Optimizer.exe", OS_WINDOWS, "explorer.exe", "plain", (5.0, 45.0), (60.0, 350.0)),
    ("util-hoard", "hoardd", "/home/user/.local/bin/hoardd", OS_LINUX, "systemd", "plain", (0.2, 20.0), (40.0, 180.0)),
    ("util-hoard", "hoard-desktop", "/home/user/.local/bin/hoard-desktop", OS_LINUX, "gnome-shell", "plain", (0.5, 30.0), (80.0, 350.0)),
    ("util-hoard", "hoardd.exe", "C:/Users/user/AppData/Local/Hoard/hoardd.exe", OS_WINDOWS, "explorer.exe", "plain", (0.2, 20.0), (40.0, 180.0)),
    ("sys-win", "svchost.exe", "C:/Windows/System32/svchost.exe", OS_WINDOWS, "services.exe", "plain", (0.2, 30.0), (20.0, 300.0)),
    ("sys-win", "RuntimeBroker.exe", "C:/Windows/System32/RuntimeBroker.exe", OS_WINDOWS, "svchost.exe", "plain", (0.2, 20.0), (20.0, 150.0)),
    ("sys-win", "dwm.exe", "C:/Windows/System32/dwm.exe", OS_WINDOWS, "winlogon.exe", "plain", (1.0, 30.0), (80.0, 400.0)),
    ("sys-linux", "systemd-journald", "/usr/lib/systemd/systemd-journald", OS_LINUX, "systemd", "plain", (0.2, 20.0), (20.0, 150.0)),
    ("sys-linux", "pipewire", "/usr/bin/pipewire", OS_LINUX, "systemd", "plain", (0.5, 15.0), (15.0, 100.0)),
    ("sys-linux", "gnome-shell", "/usr/bin/gnome-shell", OS_LINUX, "systemd", "plain", (1.0, 35.0), (200.0, 800.0)),
    ("sys-linux", "Xwayland", "/usr/bin/Xwayland", OS_LINUX, "gnome-shell", "plain", (1.0, 30.0), (80.0, 400.0)),
    ("sys-linux", "udisksd", "/usr/libexec/udisks2/udisksd", OS_LINUX, "systemd", "plain", (0.2, 15.0), (15.0, 80.0)),
    ("sys-linux", "unattended-upgr", "/usr/bin/python3.12", OS_LINUX, "systemd", "plain", (5.0, 50.0), (40.0, 200.0)),
    # Contrastive non-game apps whose names resemble games.
    ("app-athena", "athena", "/home/user/.local/bin/athena", OS_LINUX, "bash", "dev", (10.0, 75.0), (120.0, 800.0)),
    ("app-everything", "Everything.exe", "C:/Program Files/Everything/Everything.exe", OS_WINDOWS, "explorer.exe", "plain", (0.5, 25.0), (40.0, 250.0)),
    ("app-warp", "warp-terminal", "/opt/warpdotdev/warp-terminal/warp", OS_LINUX, "gnome-shell", "plain", (1.0, 35.0), (150.0, 700.0)),
    ("app-vanguard", "vgc.exe", "C:/Program Files/Riot Vanguard/vgc.exe", OS_WINDOWS, "services.exe", "plain", (0.5, 15.0), (30.0, 150.0)),
    ("app-vanguard", "vgtray.exe", "C:/Program Files/Riot Vanguard/vgtray.exe", OS_WINDOWS, "explorer.exe", "plain", (0.2, 10.0), (20.0, 100.0)),
    ("app-sunshine", "sunshine.exe", "C:/Program Files/Sunshine/sunshine.exe", OS_WINDOWS, "services.exe", "plain", (5.0, 55.0), (80.0, 400.0)),
    ("app-strata", "strata", "/home/user/.local/bin/strata", OS_LINUX, "bash", "dev", (10.0, 70.0), (100.0, 600.0)),
]

# Helpers that live INSIDE real game folders (the hardest false positives).
IN_GAME_HELPER_EXES = [
    ("UnityCrashHandler64.exe", "unity"),
    ("UnityCrashHandler32.exe", "unity"),
    ("CrashReportClient.exe", "unreal"),
    ("UE4PrereqSetup_x64.exe", "unreal"),
    ("UEPrereqSetup_x64.exe", "unreal"),
    ("REDprelauncher.exe", "game_sdk"),
    ("LariLauncher.exe", "game_sdk"),
    ("Launcher.exe", "game_sdk"),
    ("GameLauncher.exe", "game_sdk"),
    ("BethesdaNetLauncher.exe", "game_sdk"),
    ("RockstarErrorHandler.exe", "game_sdk"),
    ("EasyAntiCheat_EOS.exe", "game_sdk"),
    ("EasyAntiCheat_Setup.exe", "game_sdk"),
    ("BEService.exe", "game_sdk"),
    ("BEService_x64.exe", "game_sdk"),
    ("BugSplatHD64.exe", "game_sdk"),
    ("crashpad_handler.exe", "game_sdk"),
    ("QtWebEngineProcess.exe", "electron"),
    ("CefSharp.BrowserSubprocess.exe", "electron"),
    ("ModManager.exe", "game_sdk"),
    ("ConfigTool.exe", "game_sdk"),
    ("Settings.exe", "game_sdk"),
    ("Updater.exe", "game_sdk"),
    ("AutoUpdater.exe", "game_sdk"),
    ("DXSETUP.exe", "plain"),
    ("vc_redist.x64.exe", "plain"),
    ("unins000.exe", "game_sdk"),
    ("steamerrorreporter.exe", "plain"),
    ("GameOverlayUI.exe", "plain"),
    ("achievements.exe", "game_sdk"),
    ("generate_emu_config.exe", "game_sdk"),
]

# Contrastive real games whose executable names collide with tools/browsers/apps.
TRAP_REAL_GAMES = [
    ("chrome", "Chrome.exe", "C:/SteamLibrary/steamapps/common/Chrome/Chrome.exe", "game_sdk"),
    ("leviathan-the-cargo", "cargo.exe", "C:/SteamLibrary/steamapps/common/Leviathan The Cargo/cargo.exe", "unity"),
    ("codename-panzers", "codename.exe", "C:/GOG Games/Codename Panzers/codename.exe", "game_archives"),
    ("steam-marines", "Steam Marines.exe", "C:/SteamLibrary/steamapps/common/Steam Marines/Steam Marines.exe", "game_sdk"),
    ("the-waylanders", "Waylanders.exe", "C:/SteamLibrary/steamapps/common/The Waylanders/Waylanders.exe", "unreal"),
    ("hoarding-simulator", "HoardingSimulator.exe", "C:/Games/HoardingSimulator/HoardingSimulator.exe", "unity"),
    ("setup-simulator", "Setup Simulator.exe", "D:/Games/Setup Simulator/Setup Simulator.exe", "unity"),
    ("precursor", "Precursor.exe", "C:/Games/Precursor/Precursor.exe", "game_archives"),
    ("comet-striker", "CometStriker.exe", "C:/SteamLibrary/steamapps/common/CometStriker/CometStriker.exe", "unity"),
    ("athena-crisis", "Athena.exe", "C:/SteamLibrary/steamapps/common/Athena Crisis/Athena.exe", "game_sdk"),
    ("everything-game", "Everything.exe", "C:/SteamLibrary/steamapps/common/Everything/Everything.exe", "unity"),
    ("warp-game", "Warp.exe", "D:/Games/Warp/Warp.exe", "unreal"),
    ("super-web-kittens", "SuperWebKittens.exe", "C:/Games/Super Web Kittens/SuperWebKittens.exe", "unity"),
]


def _make_dir_ctx(kind: str, rng: random.Random) -> ExeDirContext:
    if kind == "unity":
        return ExeDirContext(
            has_unity=True,
            has_game_sdk=rng.random() < 0.7,
            has_game_archives=rng.random() < 0.5,
            dll_so_count=rng.randint(4, 22),
            exe_sibling_count=rng.randint(1, 3),
            has_save_subdir=rng.random() < 0.25,
        )
    if kind == "unreal":
        return ExeDirContext(
            has_unreal=True,
            has_game_sdk=rng.random() < 0.8,
            has_game_archives=True,
            dll_so_count=rng.randint(8, 35),
            exe_sibling_count=rng.randint(1, 4),
            has_save_subdir=rng.random() < 0.3,
        )
    if kind == "game_sdk":
        return ExeDirContext(
            has_game_sdk=True,
            has_game_archives=rng.random() < 0.6,
            dll_so_count=rng.randint(5, 30),
            exe_sibling_count=rng.randint(1, 4),
            has_save_subdir=rng.random() < 0.3,
        )
    if kind == "game_archives":
        return ExeDirContext(
            has_game_archives=True,
            has_game_sdk=rng.random() < 0.35,
            dll_so_count=rng.randint(2, 12),
            exe_sibling_count=rng.randint(1, 3),
            has_save_subdir=rng.random() < 0.35,
        )
    if kind == "electron":
        return ExeDirContext(
            has_electron_browser=True,
            dll_so_count=rng.randint(8, 28),
            exe_sibling_count=rng.randint(1, 5),
        )
    if kind == "dev":
        return ExeDirContext(
            has_dev_toolchain=True,
            dll_so_count=rng.randint(0, 10),
            exe_sibling_count=rng.randint(1, 15),
        )
    return ExeDirContext(
        dll_so_count=rng.randint(0, 6),
        exe_sibling_count=rng.randint(1, 3),
    )


def load_ludusavi_launch_exes(max_games: int = 9000, seed: int = 42) -> List[Tuple[str, str, str]]:
    """Return `(slug, display_name, exe_basename)` triples from local Ludusavi catalog."""
    if not LUDUSAVI_JSON.is_file():
        return []
    raw = json.loads(LUDUSAVI_JSON.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    items: List[Tuple[str, str, str]] = []
    for entry in raw:
        exes = entry.get("launch_exes") or []
        if not exes:
            continue
        slug = str(entry.get("slug") or "")
        title = str(entry.get("display_name") or slug)
        if not slug:
            continue
        # Keep up to 2 distinct exes per game to prevent multi-variant titles dominating.
        seen = set()
        for e in exes:
            base = str(e).replace("\\", "/").rsplit("/", 1)[-1].strip()
            if not base or base.lower() in seen:
                continue
            seen.add(base.lower())
            # Exclude obvious bundled helpers/installers that occasionally appear in community manifests.
            low = base.lower()
            if any(bad in low for bad in ("unins0", "vcredist", "dxsetup", "crashhandler", "crashreport")):
                continue
            items.append((slug, title, base))
            if len(seen) >= 2:
                break
    rng.shuffle(items)
    return items[:max_games]


# Names the agent never takes from the catalogue: they run games without being one.
# Mirror of `RUNTIME_EXES` in `hoard-manifest/src/ludusavi.rs`.
RUNTIME_EXES = {
    "steam", "steam.exe", "steam.sh", "java", "java.exe", "javaw", "javaw.exe", "mono",
    "mono.exe", "electron", "electron.exe", "node", "node.exe", "python", "python3",
    "python.exe", "wine", "wine64", "cmd.exe",
}


def exe_leaf(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1].strip().lower()


def load_unique_catalog_exes() -> set:
    """Executable names the agent's `find_by_exe` resolves: claimed by exactly one game."""
    if not LUDUSAVI_JSON.is_file():
        return set()
    owners: dict = {x: 2 for x in RUNTIME_EXES}
    for entry in json.loads(LUDUSAVI_JSON.read_text(encoding="utf-8")):
        for e in {exe_leaf(str(x)) for x in entry.get("launch_exes") or []}:
            if e and "<" not in e and len(e) >= 3:
                owners[e] = owners.get(e, 0) + 1
    return {e for e, n in owners.items() if n == 1}


def build_synthetic_dataset(seed: int = 42) -> Tuple[List[ProcessInput], np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    samples: List[ProcessInput] = []
    labels: List[int] = []
    groups: List[str] = []

    launch_items = load_ludusavi_launch_exes(max_games=7500, seed=seed)
    print(f"Loaded {len(launch_items)} Ludusavi launch_exes entries")

    # ---- positives: real games across Steam, GOG, Epic, Proton, portable folders
    for slug, title, base in launch_items:
        folder = re.sub(r'[<>:"/\\|?*]+', "", title).strip() or slug
        is_linux_bin = base.lower().endswith((".x86_64", ".x86", ".sh")) or "." not in base
        roll = rng.random()
        nested_sub = ""
        if "win64-shipping" in base.lower():
            nested_sub = "Binaries/Win64/"
        elif rng.random() < 0.25:
            nested_sub = rng.choice([
                "bin/x64/",
                "bin/",
                "Game/",
                "lib/windows-i686/",
                "lib/py3-windows-x86_64/",
                "lib/linux-x86_64/",
                "Binaries/Win64/",
            ])

        if roll < 0.42:
            os_kind = OS_WINDOWS
            root = rng.choice([
                "C:/Program Files (x86)/Steam/steamapps/common",
                "D:/SteamLibrary/steamapps/common",
                "E:/Steam/steamapps/common",
            ])
            exe_path = f"{root}/{folder}/{nested_sub}{base}"
            parent = rng.choice(["steam.exe", "explorer.exe", "GameLauncher.exe"])
            wine = False
            in_steam = 1.0 if rng.random() > 0.35 else 0.0
        elif roll < 0.62:
            os_kind = OS_LINUX
            exe_path = f"/home/user/.steam/steam/steamapps/common/{folder}/{nested_sub}{base}"
            wine = not is_linux_bin
            parent = rng.choice(["reaper", "proton", "steam", "pressure-vessel"])
            in_steam = 1.0 if rng.random() > 0.35 else 0.0
        elif roll < 0.84:
            os_kind = OS_WINDOWS
            root = rng.choice([
                "C:/Games",
                "D:/Games",
                "C:/GOG Games",
                "C:/Program Files/Epic Games",
                "D:/Juegos",
                "C:/XboxGames",
            ])
            exe_path = f"{root}/{folder}/{nested_sub}{base}"
            parent = rng.choice(["explorer.exe", "GalaxyClient.exe", "EpicGamesLauncher.exe", "Playnite.DesktopApp.exe"])
            wine = False
            in_steam = 0.0
        elif roll < 0.94:
            os_kind = OS_LINUX
            root = rng.choice([
                "/home/user/Games",
                "/home/user/Games/Heroic",
                "/home/user/.wine/drive_c/Games",
                "/home/user/Downloads",
            ])
            exe_path = f"{root}/{folder}/{base}"
            wine = base.lower().endswith(".exe")
            parent = rng.choice(["heroic", "lutris", "wine64-preloader", "bash", "gnome-shell"])
            in_steam = 0.0
        else:
            os_kind = OS_MACOS
            exe_path = f"/Applications/{folder}.app/Contents/MacOS/{base}"
            parent = rng.choice(["launchd", "steam_osx"])
            wine = False
            in_steam = 0.0

        proc_name = base
        if os_kind == OS_LINUX and rng.random() < 0.35 and len(base) > 15:
            proc_name = base[:15]

        # Catalog dropout (45%) forces the model to generalize to brand-new/unlisted games.
        in_cat = 1.0 if rng.random() > 0.45 else 0.0
        dir_kind = (
            "unreal" if "shipping" in base.lower()
            else rng.choices(["unity", "unreal", "game_sdk", "game_archives", "plain"], weights=[30, 15, 30, 18, 7])[0]
        )
        # Include lightweight 2D/indie/VN games (60-500 MB RAM), shell launchers (.sh ~2-20 KB),
        # Unity/Ren'Py stubs (150 KB - 2.5 MB), and large monolithic game binaries.
        cpu = rng.uniform(0.0, 2.0) if rng.random() < 0.15 else rng.uniform(8.0, 95.0)
        mem = rng.uniform(60.0, 500.0) if rng.random() < 0.30 else rng.uniform(500.0, 6500.0)
        age = rng.uniform(180.0, 80000.0)
        if base.lower().endswith(".sh"):
            exe_size = rng.uniform(800.0, 25000.0)
        elif rng.random() < 0.35:
            exe_size = rng.uniform(1.5e5, 2.5e6)
        else:
            exe_size = rng.uniform(2.5e6, 2.5e8)

        samples.append(ProcessInput(
            proc_name=proc_name,
            exe_path=exe_path,
            parent_name=parent,
            os_kind=os_kind,
            cpu_pct=cpu,
            mem_mb=mem,
            age_after_boot_secs=age,
            is_wine_or_proton=wine,
            exe_size_bytes=exe_size,
            in_ludusavi_launch=in_cat,
            in_emulator_list=0.0,
            in_steam_index=in_steam,
            dir_ctx=_make_dir_ctx(dir_kind, rng),
        ))
        labels.append(1)
        groups.append(f"game:{slug}")

    # Emulators (always positive).
    for emu_id, win_exe, lin_exe in EMULATOR_EXES:
        for _ in range(18):
            if rng.random() < 0.55:
                os_kind = OS_WINDOWS
                base = win_exe
                exe_path = f"C:/Emulation/{emu_id}/{base}"
                parent = rng.choice(["explorer.exe", "Playnite.DesktopApp.exe"])
            else:
                os_kind = OS_LINUX
                base = lin_exe
                exe_path = f"/home/user/Applications/{emu_id}/{base}"
                parent = rng.choice(["gnome-shell", "steam", "bash"])
            samples.append(ProcessInput(
                proc_name=base[:15] if (os_kind == OS_LINUX and rng.random() < 0.3) else base,
                exe_path=exe_path,
                parent_name=parent,
                os_kind=os_kind,
                cpu_pct=rng.uniform(10.0, 90.0),
                mem_mb=rng.uniform(150.0, 3200.0),
                age_after_boot_secs=rng.uniform(200.0, 50000.0),
                exe_size_bytes=rng.uniform(5e6, 9e7),
                in_ludusavi_launch=0.0,
                in_emulator_list=1.0,
                in_steam_index=0.0,
                dir_ctx=_make_dir_ctx("game_sdk", rng),
            ))
            labels.append(1)
            groups.append(f"emu:{emu_id}")

    # Contrastive trap games (placed in both train and held-out splits via slug grouping).
    for slug, base, exe_path, dir_kind in TRAP_REAL_GAMES:
        for _ in range(12):
            samples.append(ProcessInput(
                proc_name=base,
                exe_path=exe_path,
                parent_name=rng.choice(["steam.exe", "explorer.exe", "GalaxyClient.exe"]),
                os_kind=OS_WINDOWS,
                cpu_pct=rng.uniform(15.0, 85.0),
                mem_mb=rng.uniform(250.0, 2800.0),
                age_after_boot_secs=rng.uniform(300.0, 40000.0),
                exe_size_bytes=rng.uniform(3e6, 8e7),
                in_ludusavi_launch=0.0,  # force context-driven classification
                in_emulator_list=0.0,
                in_steam_index=1.0 if "steamapps/common" in exe_path else 0.0,
                dir_ctx=_make_dir_ctx(dir_kind, rng),
            ))
            labels.append(1)
            groups.append(f"trapgame:{slug}")

    # ---- negatives: OS, launchers, browsers, IDEs, AI tools, sync daemons
    for grp, proc, exe_path, os_kind, parent, dir_kind, (c0, c1), (m0, m1) in NONGAME_FAMILIES:
        for _ in range(55):
            autostart = rng.random() < 0.35
            age = rng.uniform(0.0, 115.0) if autostart else rng.uniform(130.0, 80000.0)
            cpu = rng.uniform(c0, c1) if rng.random() < 0.75 else rng.uniform(0.0, 1.5)
            # Overlap RAM and binary sizes with games (modern Electron/AI/Rust binaries reach 150-700 MB).
            mem = rng.uniform(max(40.0, m0), max(m1, 3500.0))
            par = parent if rng.random() < 0.8 else rng.choice(["systemd", "explorer.exe", "bash", "gnome-shell"])
            dir_k = dir_kind if rng.random() < 0.85 else "plain"
            samples.append(ProcessInput(
                proc_name=proc,
                exe_path=exe_path,
                parent_name=par,
                os_kind=os_kind,
                cpu_pct=cpu,
                mem_mb=mem,
                age_after_boot_secs=age,
                is_wine_or_proton=False,
                exe_size_bytes=rng.uniform(1e5, 6.5e8),
                in_ludusavi_launch=0.0,
                in_emulator_list=0.0,
                in_steam_index=0.0,
                dir_ctx=_make_dir_ctx(dir_k, rng),
            ))
            labels.append(0)
            groups.append(f"neg:{grp}")

    # ---- diverse synthetic unseen desktop/CLI/Electron apps (forces structural generalization)
    app_stems = [
        "nebula", "pulse", "kestrel", "prism", "quartz", "lumen", "zenith", "vector",
        "atlas", "nova", "cobalt", "amber", "slate", "meridian", "beacon", "vertex",
        "orbit", "cipher", "forge", "anvil", "relay", "nexus", "flux", "helix",
        "solstice", "aurora", "cascade", "summit", "horizon", "glacier", "canyon", "delta",
        "matrix", "kronos", "aegis", "halcyon", "velvet", "cobalt", "onyx", "zephyr",
        "scribe", "ledger", "canvas", "studio", "draft", "pocket", "vault", "bridge",
        "runner", "cli", "proxy", "router", "sync", "viewer", "reader", "player",
        "editor", "notes", "mail", "chat", "meet", "drive", "cloud", "desk",
        "coder", "build", "lint", "bench", "serve", "watch", "daemon", "agent",
    ]
    for idx_app in range(220):
        stem = f"{rng.choice(app_stems)}{rng.choice(['', 'app', 'cli', 'desk', 'notes', 'sync', 'code', 'hub', 'kit'])}"
        grp = f"synthapp:{idx_app}:{stem}"
        for _ in range(18):
            style = rng.choice(["win_localprog", "win_progfiles", "lin_localbin", "lin_opt", "lin_dotdir", "lin_snap", "lin_cache"])
            if style == "win_localprog":
                os_kind = OS_WINDOWS
                base = f"{stem.capitalize()}.exe"
                exe_path = f"C:/Users/user/AppData/Local/Programs/{stem.capitalize()}/{base}"
                parent = rng.choice(["explorer.exe", "pwsh.exe"])
                dir_k = rng.choice(["electron", "plain", "dev"])
            elif style == "win_progfiles":
                os_kind = OS_WINDOWS
                base = f"{stem.capitalize()}.exe"
                exe_path = f"C:/Program Files/{stem.capitalize()}/{base}"
                parent = rng.choice(["explorer.exe", "services.exe"])
                dir_k = rng.choice(["electron", "plain"])
            elif style == "lin_localbin":
                os_kind = OS_LINUX
                base = stem
                exe_path = f"/home/user/.local/bin/{base}"
                parent = rng.choice(["bash", "zsh", "systemd", "tmux"])
                dir_k = rng.choice(["plain", "dev"])
            elif style == "lin_opt":
                os_kind = OS_LINUX
                base = stem
                exe_path = f"/opt/{stem}/{base}"
                parent = rng.choice(["gnome-shell", "systemd", "bash"])
                dir_k = rng.choice(["electron", "plain"])
            elif style == "lin_dotdir":
                os_kind = OS_LINUX
                base = stem
                exe_path = f"/home/user/.{stem}/bin/{base}"
                parent = rng.choice(["bash", "zsh", "node", "systemd"])
                dir_k = rng.choice(["plain", "dev"])
            elif style == "lin_snap":
                os_kind = OS_LINUX
                base = f"{stem}-desktop"
                exe_path = f"/snap/{stem}-desktop/12/{base}"
                parent = "systemd"
                dir_k = rng.choice(["electron", "plain"])
            else:
                os_kind = OS_LINUX
                base = f"{stem}-desktop"
                exe_path = f"/home/user/.cache/{stem}/dev/{base}"
                parent = rng.choice(["bash", "gnome-shell", "systemd"])
                dir_k = "plain"

            dc = _make_dir_ctx(dir_k, rng)
            if dir_k == "plain" and rng.random() < 0.6:
                dc = ExeDirContext(dll_so_count=0, exe_sibling_count=0)
            samples.append(ProcessInput(
                proc_name=base[:15] if (os_kind == OS_LINUX and len(base) > 15) else base,
                exe_path=exe_path,
                parent_name=parent,
                os_kind=os_kind,
                cpu_pct=rng.uniform(0.0, 95.0),
                mem_mb=rng.uniform(40.0, 3500.0),
                age_after_boot_secs=rng.uniform(5.0, 60000.0),
                exe_size_bytes=rng.uniform(2e5, 6.8e8),
                in_ludusavi_launch=0.0,
                in_emulator_list=0.0,
                in_steam_index=0.0,
                dir_ctx=dc,
            ))
            labels.append(0)
            groups.append(grp)

    # ---- hard negatives: helpers/launchers/crash handlers INSIDE real game folders
    helper_games = launch_items[:1800] if launch_items else [("demo-game", "Demo Game", "demo.exe")] * 200
    for i in range(2800):
        slug, title, _ = helper_games[i % len(helper_games)]
        folder = re.sub(r'[<>:"/\\|?*]+', "", title).strip() or slug
        helper_exe, dir_kind = rng.choice(IN_GAME_HELPER_EXES)
        if rng.random() < 0.65:
            os_kind = OS_WINDOWS
            root = rng.choice([
                "C:/Program Files (x86)/Steam/steamapps/common",
                "D:/SteamLibrary/steamapps/common",
                "C:/Games",
            ])
            exe_path = f"{root}/{folder}/{helper_exe}"
            parent = rng.choice(["steam.exe", "explorer.exe", f"{slug}.exe"])
            wine = False
        else:
            os_kind = OS_LINUX
            exe_path = f"/home/user/.steam/steam/steamapps/common/{folder}/{helper_exe}"
            parent = rng.choice(["reaper", "proton", "wine64-preloader"])
            wine = helper_exe.lower().endswith(".exe")

        # Their real sizes: a crash handler or an achievements helper is a few MB and
        # idles; an Electron launcher is the heavy end. Drawn like a game's, the only
        # thing left to tell them apart was the name, and a name out of training
        # (`achievements.exe`) scored 0.994 as a game.
        heavy_helper = dir_kind == "electron" or "launcher" in helper_exe.lower()
        samples.append(ProcessInput(
            proc_name=helper_exe[:15] if (os_kind == OS_LINUX and rng.random() < 0.4) else helper_exe,
            exe_path=exe_path,
            parent_name=parent,
            os_kind=os_kind,
            cpu_pct=rng.uniform(0.0, 8.0) if rng.random() < 0.7 else rng.uniform(8.0, 45.0),
            mem_mb=rng.uniform(40.0, 900.0) if heavy_helper else rng.uniform(4.0, 260.0),
            age_after_boot_secs=rng.uniform(200.0, 50000.0),
            is_wine_or_proton=wine,
            exe_size_bytes=math.exp(rng.uniform(math.log(5e4), math.log(1.5e8 if heavy_helper else 3e7))),
            in_ludusavi_launch=0.0,
            in_emulator_list=0.0,
            in_steam_index=1.0 if "steamapps/common" in exe_path else 0.0,
            dir_ctx=_make_dir_ctx(dir_kind, rng),
        ))
        labels.append(0)
        groups.append(f"helper:{helper_exe.lower()}")

    # ---- hard negatives: Steam tools and Wine builtins
    steam_tools = [
        ("srt-logger", "/home/user/.steam/steam/steamapps/common/SteamLinuxRuntime_soldier/pressure-vessel/bin/srt-logger"),
        ("pv-bwrap", "/home/user/.steam/steam/steamapps/common/SteamLinuxRuntime_sniper/pressure-vessel/bin/pv-bwrap"),
        ("xalia.exe", "/home/user/.steam/steam/steamapps/common/Proton - Experimental/files/share/xalia/xalia.exe"),
        ("winedevice.exe", "/home/user/.steam/steam/steamapps/common/Proton 11.0/files/lib/wine/x86_64-windows/winedevice.exe"),
        ("services.exe", "/home/user/.steam/steam/steamapps/common/Proton - Experimental/files/lib/wine/x86_64-windows/services.exe"),
        ("plugplay.exe", "/home/user/.steam/steam/steamapps/common/Proton - Experimental/files/lib/wine/x86_64-windows/plugplay.exe"),
        ("conhost.exe", "/home/user/.steam/steam/steamapps/common/Proton - Experimental/files/lib/wine/x86_64-windows/conhost.exe"),
        ("wineserver", "/home/user/.steam/steam/steamapps/common/Proton - Experimental/files/bin/wineserver"),
    ]
    for pname, epath in steam_tools:
        for _ in range(30):
            samples.append(ProcessInput(
                proc_name=pname,
                exe_path=epath,
                parent_name="reaper",
                os_kind=OS_LINUX,
                cpu_pct=rng.uniform(0.5, 40.0),
                mem_mb=rng.uniform(20.0, 250.0),
                age_after_boot_secs=rng.uniform(200.0, 40000.0),
                is_wine_or_proton=pname.endswith(".exe"),
                exe_size_bytes=rng.uniform(5e4, 8e6),
                in_ludusavi_launch=0.0,
                in_emulator_list=0.0,
                in_steam_index=0.0,
                dir_ctx=_make_dir_ctx("plain", rng),
            ))
            labels.append(0)
            groups.append(f"steamtool:{pname}")

    add_structural_families(rng, launch_items, samples, labels, groups)

    # ---- the catalogue flag as the agent sets it
    # The agent sets `in_ludusavi_launch` from the executable's name alone, so a
    # program named like a game carries it too: Brave's `brave.exe` is also the
    # launch name of "Brave: The Video Game", and the model called the browser a
    # game at p=0.972 on a Windows PC (Dec 2026). Negatives built with the flag
    # forced off had taught it that the flag means a game.
    unique = load_unique_catalog_exes()
    flagged = 0
    for s, y in zip(samples, labels):
        if y == 0 and s.in_ludusavi_launch == 0.0 and exe_leaf(s.exe_path or s.proc_name) in unique:
            s.in_ludusavi_launch = 1.0
            flagged += 1
    print(f"Negatives whose name the catalogue also gives a game: {flagged}")

    return samples, np.asarray(labels, dtype=np.int32), np.asarray(groups)


def build_text_csr(samples: Sequence[ProcessInput]) -> csr_matrix:
    indptr = [0]
    indices: List[int] = []
    data: List[float] = []
    for s in samples:
        feats = extract_proc_text_features(s)
        for k, v in feats.items():
            indices.append(k)
            data.append(v)
        indptr.append(len(indices))
    return csr_matrix(
        (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
        shape=(len(samples), PROC_HASH_BUCKETS),
    )


def build_tabular_matrix(samples: Sequence[ProcessInput], p_text: np.ndarray) -> np.ndarray:
    rows = [extract_proc_tabular_features(s, float(p_text[i])) for i, s in enumerate(samples)]
    return np.asarray(rows, dtype=np.float32)


ALWAYS_TRAIN_GROUPS = ("neg:", "helper:", "steamtool:", "heavy:", "emu:", "trapgame:")


def train_model() -> Tuple[ProcModel, dict]:
    samples, y, groups = build_synthetic_dataset(seed=42)
    X_text = build_text_csr(samples)

    # Grouped 70 / 15 / 15 split: zero games or app families shared across splits.
    #
    # The programs named in the lists (OS, launchers, browsers, helpers, Steam tools,
    # heavy apps, emulators, trap games) always train. The shipped model is the train
    # split's, so a named program drawn for the exam was one the users' model never
    # learned: the Epic launcher or `achievements.exe`, depending on the draw. The
    # exam is on what has to generalize, unseen games and the made-up families.
    always_train = np.array([str(g).startswith(ALWAYS_TRAIN_GROUPS) for g in groups])
    pinned = np.flatnonzero(always_train)
    free = np.flatnonzero(~always_train)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_rel, hold_rel = next(gss1.split(X_text[free], y[free], groups[free]))
    tr_idx = np.sort(np.concatenate([free[tr_rel], pinned]))
    hold_idx = free[hold_rel]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=43)
    cal_rel, te_rel = next(gss2.split(X_text[hold_idx], y[hold_idx], groups[hold_idx]))
    cal_idx = hold_idx[cal_rel]
    te_idx = hold_idx[te_rel]

    # Out-of-fold Layer A probabilities on train split.
    gkf = GroupKFold(n_splits=5)
    oof_p_text = np.zeros(len(tr_idx), dtype=np.float32)
    for f_tr, f_va in gkf.split(X_text[tr_idx], y[tr_idx], groups[tr_idx]):
        wq, sc, b = fit_quantized_text_layer(X_text[tr_idx[f_tr]], y[tr_idx[f_tr]], c_reg=1.0)
        oof_p_text[f_va] = predict_quantized_linear(X_text[tr_idx[f_va]], wq, sc, b)

    text_w, text_scale, text_bias = fit_quantized_text_layer(X_text[tr_idx], y[tr_idx], c_reg=1.0)
    cal_p_text = predict_quantized_linear(X_text[cal_idx], text_w, text_scale, text_bias)
    te_p_text = predict_quantized_linear(X_text[te_idx], text_w, text_scale, text_bias)

    X_tr = build_tabular_matrix([samples[i] for i in tr_idx], oof_p_text)
    X_cal = build_tabular_matrix([samples[i] for i in cal_idx], cal_p_text)
    X_te = build_tabular_matrix([samples[i] for i in te_idx], te_p_text)

    dtrain = lgb.Dataset(X_tr, label=y[tr_idx], feature_name=TABULAR_FEATURE_NAMES)
    dval = lgb.Dataset(X_cal, label=y[cal_idx], reference=dtrain)
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.08,
        "num_leaves": 19,
        "max_depth": 5,
        "min_data_in_leaf": 25,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l2": 2.0,
        "is_unbalance": True,
        "verbose": -1,
        "seed": 42,
    }
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=55,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(12, verbose=False)],
    )
    ensemble = flatten_lgb_booster(booster)

    raw_cal = ensemble.predict_batch(X_cal)
    platt_a, platt_b = fit_platt(raw_cal, y[cal_idx])
    cal_probs = sigmoid(platt_a * raw_cal + platt_b)
    tau_non_game, tau_game = compute_conformal_thresholds(
        cal_probs,
        y[cal_idx],
        alpha_fp=0.005,
        alpha_fn=0.015,
        lo_bounds=(0.05, 0.18),
        hi_bounds=(0.88, 0.97),
    )

    raw_te = ensemble.predict_batch(X_te)
    te_probs = sigmoid(platt_a * raw_te + platt_b)

    model = ProcModel(
        schema_version=PROC_SCHEMA_VERSION,
        build_id=PROC_BUILD_ID,
        text_weights=text_w,
        text_scale=text_scale,
        text_bias=text_bias,
        platt_a=platt_a,
        platt_b=platt_b,
        tau_non_game=tau_non_game,
        tau_game=tau_game,
        ensemble=ensemble,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = OUT_DIR / "hoard_proc.bin"
    raw_bytes = model.to_bytes()
    bin_path.write_bytes(raw_bytes)
    reloaded = ProcModel.from_bytes(bin_path.read_bytes())

    # Verify exact binary round-trip parity.
    max_diff = 0.0
    for i in te_idx[:200]:
        _, p1 = model.predict_raw(samples[i])
        _, p2 = reloaded.predict_raw(samples[i])
        max_diff = max(max_diff, abs(p1 - p2))

    # Measure pure-Python inference latency (Rust will be ~30-50x faster).
    t0 = time.perf_counter()
    for i in te_idx[:500]:
        reloaded.classify(samples[i])
    py_us = (time.perf_counter() - t0) * 1e6 / min(500, len(te_idx))

    pred_game = te_probs >= tau_game
    pred_non = te_probs <= tau_non_game
    pred_unc = (~pred_game) & (~pred_non)
    tp = int(np.sum(pred_game & (y[te_idx] == 1)))
    fp = int(np.sum(pred_game & (y[te_idx] == 0)))
    tn = int(np.sum(pred_non & (y[te_idx] == 0)))
    fn = int(np.sum(pred_non & (y[te_idx] == 1)))

    imp = sorted(
        zip(TABULAR_FEATURE_NAMES, booster.feature_importance(importance_type="gain")),
        key=lambda kv: kv[1],
        reverse=True,
    )

    metrics = {
        "binary_bytes": len(raw_bytes),
        "binary_kb": round(len(raw_bytes) / 1024.0, 2),
        "num_trees": len(ensemble.tree_offsets),
        "num_nodes": len(ensemble.nodes),
        "roundtrip_max_diff": max_diff,
        "py_latency_us": round(py_us, 1),
        "layer_a_test_roc_auc": round(float(roc_auc_score(y[te_idx], te_p_text)), 5),
        "test_n": int(len(te_idx)),
        "test_roc_auc": round(float(roc_auc_score(y[te_idx], te_probs)), 5),
        "test_pr_auc": round(float(average_precision_score(y[te_idx], te_probs)), 5),
        "test_brier": round(float(brier_score_loss(y[te_idx], te_probs)), 5),
        "tau_non_game": round(tau_non_game, 4),
        "tau_game": round(tau_game, 4),
        "game_precision": round(100.0 * tp / max(1, tp + fp), 2),
        "game_fp": fp,
        "game_tp": tp,
        "non_game_precision": round(100.0 * tn / max(1, tn + fn), 2),
        "non_game_fn": fn,
        "non_game_tn": tn,
        "uncertain_pct": round(100.0 * float(np.mean(pred_unc)), 2),
        "top_features": [[k, round(float(v), 1)] for k, v in imp[:10]],
    }
    # Export 200 synthetic parity fixtures (zero private paths) for Python <-> Rust verification.
    fixtures = []
    for idx in te_idx[:200]:
        s = samples[idx]
        res = reloaded.classify(s)
        dc = s.dir_ctx
        fixtures.append({
            "proc_name": s.proc_name,
            "exe_path": s.exe_path,
            "parent_name": s.parent_name,
            "os_kind": s.os_kind,
            "cpu_pct": round(float(s.cpu_pct), 4),
            "mem_mb": round(float(s.mem_mb), 4),
            "age_after_boot_secs": None if math.isnan(s.age_after_boot_secs) else round(float(s.age_after_boot_secs), 4),
            "is_wine_or_proton": s.is_wine_or_proton,
            "is_thread": s.is_thread,
            "exe_size_bytes": None if math.isnan(s.exe_size_bytes) else round(float(s.exe_size_bytes), 2),
            "in_ludusavi_launch": None if math.isnan(s.in_ludusavi_launch) else float(s.in_ludusavi_launch),
            "in_emulator_list": float(s.in_emulator_list),
            "in_steam_index": float(s.in_steam_index),
            "dir_ctx": None if dc is None else {
                "has_unity": dc.has_unity,
                "has_unreal": dc.has_unreal,
                "has_game_sdk": dc.has_game_sdk,
                "has_game_archives": dc.has_game_archives,
                "has_electron_browser": dc.has_electron_browser,
                "has_dev_toolchain": dc.has_dev_toolchain,
                "dll_so_count": dc.dll_so_count,
                "exe_sibling_count": dc.exe_sibling_count,
                "has_save_subdir": dc.has_save_subdir,
            },
            "expected_p_text": round(float(res.p_text), 7),
            "expected_p_game": round(float(res.p_game), 7),
            "expected_decision": res.decision,
            "expected_guard": res.hard_guard,
        })
    (OUT_DIR / "proc_parity_fixtures.json").write_text(json.dumps(fixtures, indent=2), encoding="utf-8")

    (OUT_DIR / "proc_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return reloaded, metrics


# ---- adversarial stress suite

def run_stress_suite(model: ProcModel) -> Tuple[int, int, List[str]]:
    cases: List[Tuple[str, ProcessInput, Sequence[str]]] = [
        # Real games (including unseen / zero-catalog indies and trap names)
        ("unseen_unity_indie_no_catalog", ProcessInput(
            proc_name="StarlightDrifter.exe",
            exe_path="D:/Games/Starlight Drifter/StarlightDrifter.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=48.0, mem_mb=950.0,
            age_after_boot_secs=3600.0, exe_size_bytes=12e6, in_ludusavi_launch=0.0,
            dir_ctx=ExeDirContext(has_unity=True, has_game_sdk=True, dll_so_count=8, exe_sibling_count=2),
        ), ("GAME",)),
        ("unreal_shipping_steam", ProcessInput(
            proc_name="ProjectZero-Win64-Shipping.exe",
            exe_path="C:/SteamLibrary/steamapps/common/ProjectZero/ProjectZero/Binaries/Win64/ProjectZero-Win64-Shipping.exe",
            parent_name="steam.exe", os_kind=OS_WINDOWS, cpu_pct=65.0, mem_mb=3200.0,
            age_after_boot_secs=5400.0, exe_size_bytes=95e6, in_ludusavi_launch=0.0, in_steam_index=1.0,
            dir_ctx=ExeDirContext(has_unreal=True, has_game_sdk=True, has_game_archives=True, dll_so_count=18),
        ), ("GAME",)),
        ("proton_linux_15char_cut", ProcessInput(
            proc_name="hollow_knight.x",
            exe_path="/home/user/.steam/steam/steamapps/common/Hollow Knight/hollow_knight.x86_64",
            parent_name="reaper", os_kind=OS_LINUX, cpu_pct=35.0, mem_mb=1200.0,
            age_after_boot_secs=2000.0, exe_size_bytes=28e6, in_ludusavi_launch=1.0, in_steam_index=1.0,
            dir_ctx=ExeDirContext(has_unity=True, has_game_sdk=True, dll_so_count=7),
        ), ("GAME",)),
        ("trap_game_chrome_in_steam", ProcessInput(
            proc_name="Chrome.exe",
            exe_path="C:/SteamLibrary/steamapps/common/Chrome/Chrome.exe",
            parent_name="steam.exe", os_kind=OS_WINDOWS, cpu_pct=42.0, mem_mb=850.0,
            age_after_boot_secs=2400.0, exe_size_bytes=16e6, in_ludusavi_launch=0.0, in_steam_index=1.0,
            dir_ctx=ExeDirContext(has_game_sdk=True, has_game_archives=True, dll_so_count=11),
        ), ("GAME",)),
        ("trap_game_cargo_in_steam", ProcessInput(
            proc_name="cargo.exe",
            exe_path="C:/SteamLibrary/steamapps/common/Leviathan The Cargo/cargo.exe",
            parent_name="steam.exe", os_kind=OS_WINDOWS, cpu_pct=38.0, mem_mb=720.0,
            age_after_boot_secs=2400.0, exe_size_bytes=14e6, in_ludusavi_launch=0.0, in_steam_index=1.0,
            dir_ctx=ExeDirContext(has_unity=True, has_game_sdk=True, dll_so_count=9),
        ), ("GAME",)),
        ("trap_game_athena_unlisted", ProcessInput(
            proc_name="Athena.exe",
            exe_path="D:/Games/Athena Crisis/Athena.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=45.0, mem_mb=900.0,
            age_after_boot_secs=1900.0, exe_size_bytes=22e6, in_ludusavi_launch=0.0,
            dir_ctx=ExeDirContext(has_unity=True, has_game_sdk=True, dll_so_count=10),
        ), ("GAME",)),
        ("emulator_ryujinx", ProcessInput(
            proc_name="Ryujinx.exe",
            exe_path="C:/Emulation/ryujinx/Ryujinx.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=70.0, mem_mb=2400.0,
            age_after_boot_secs=1500.0, exe_size_bytes=40e6, in_emulator_list=1.0,
            dir_ctx=ExeDirContext(has_game_sdk=True, dll_so_count=14),
        ), ("GAME",)),
        # Hard non-games with high CPU (must NEVER become GAME)
        ("agy_high_cpu_61pct", ProcessInput(
            proc_name="agy",
            exe_path="/home/user/.local/bin/agy",
            parent_name="bash", os_kind=OS_LINUX, cpu_pct=61.8, mem_mb=420.0,
            age_after_boot_secs=4000.0, exe_size_bytes=35e6, in_ludusavi_launch=0.0,
            dir_ctx=ExeDirContext(has_dev_toolchain=True, dll_so_count=2, exe_sibling_count=12),
        ), ("NON_GAME",)),
        ("unseen_ai_cli_brand_new_name", ProcessInput(
            proc_name="novacoder",
            exe_path="/home/user/.local/bin/novacoder",
            parent_name="zsh", os_kind=OS_LINUX, cpu_pct=74.0, mem_mb=610.0,
            age_after_boot_secs=3000.0, exe_size_bytes=24e6, in_ludusavi_launch=0.0,
            dir_ctx=ExeDirContext(has_dev_toolchain=True, dll_so_count=1, exe_sibling_count=8),
        ), ("NON_GAME",)),
        ("unseen_electron_app_high_cpu", ProcessInput(
            proc_name="NebulaNotes.exe",
            exe_path="C:/Users/user/AppData/Local/Programs/NebulaNotes/NebulaNotes.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=52.0, mem_mb=850.0,
            age_after_boot_secs=4500.0, exe_size_bytes=120e6, in_ludusavi_launch=0.0,
            dir_ctx=ExeDirContext(has_electron_browser=True, dll_so_count=15, exe_sibling_count=3),
        ), ("NON_GAME",)),
        ("browser_chrome_high_cpu", ProcessInput(
            proc_name="chrome.exe",
            exe_path="C:/Program Files/Google/Chrome/Application/chrome.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=55.0, mem_mb=1800.0,
            age_after_boot_secs=4500.0, exe_size_bytes=3e6, in_ludusavi_launch=0.0,
            dir_ctx=ExeDirContext(has_electron_browser=True, dll_so_count=12),
        ), ("NON_GAME",)),
        # Named like a game in the catalogue, as the agent sees them once it has
        # loaded it: Brave's folder as read on the Windows PC (2 executables, the
        # libraries one level down), and an app the training never saw.
        ("brave_named_like_a_game", ProcessInput(
            proc_name="brave.exe",
            exe_path="C:/Program Files/BraveSoftware/Brave-Browser/Application/brave.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=57.0, mem_mb=400.0,
            age_after_boot_secs=1519.0, exe_size_bytes=3.1e6, in_ludusavi_launch=1.0,
            dir_ctx=ExeDirContext(dll_so_count=0, exe_sibling_count=2),
        ), ("NON_GAME",)),
        ("brave_child_named_like_a_game", ProcessInput(
            proc_name="brave.exe",
            exe_path="C:/Program Files/BraveSoftware/Brave-Browser/Application/brave.exe",
            parent_name="brave.exe", os_kind=OS_WINDOWS, cpu_pct=26.0, mem_mb=1500.0,
            age_after_boot_secs=5000.0, exe_size_bytes=3.1e6, in_ludusavi_launch=1.0,
            dir_ctx=ExeDirContext(dll_so_count=0, exe_sibling_count=2),
        ), ("NON_GAME",)),
        ("chrome_named_like_a_game", ProcessInput(
            proc_name="chrome.exe",
            exe_path="C:/Program Files/Google/Chrome/Application/chrome.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=55.0, mem_mb=1800.0,
            age_after_boot_secs=4500.0, exe_size_bytes=3e6, in_ludusavi_launch=1.0,
            dir_ctx=ExeDirContext(dll_so_count=0, exe_sibling_count=3),
        ), ("NON_GAME",)),
        ("unseen_app_named_like_a_game", ProcessInput(
            proc_name="Cormorant.exe",
            exe_path="C:/Users/user/AppData/Local/Tidewater/Cormorant/Application/Cormorant.exe",
            parent_name="Cormorant.exe", os_kind=OS_WINDOWS, cpu_pct=40.0, mem_mb=900.0,
            age_after_boot_secs=3000.0, exe_size_bytes=2.4e6, in_ludusavi_launch=1.0,
            dir_ctx=ExeDirContext(dll_so_count=1, exe_sibling_count=2),
        ), ("NON_GAME", "UNCERTAIN")),
        ("catalog_game_in_program_files", ProcessInput(
            proc_name="FarCry5.exe",
            exe_path="C:/Program Files (x86)/Ubisoft/Ubisoft Game Launcher/games/Far Cry 5/bin/FarCry5.exe",
            parent_name="upc.exe", os_kind=OS_WINDOWS, cpu_pct=70.0, mem_mb=4200.0,
            age_after_boot_secs=3000.0, exe_size_bytes=2.1e8, in_ludusavi_launch=1.0,
            dir_ctx=ExeDirContext(has_game_sdk=True, has_game_archives=True, dll_so_count=24, exe_sibling_count=2),
        ), ("GAME",)),
        ("catalog_game_plain_folder", ProcessInput(
            proc_name="Celeste.exe",
            exe_path="D:/Games/Celeste/Celeste.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=30.0, mem_mb=350.0,
            age_after_boot_secs=3000.0, exe_size_bytes=1.9e6, in_ludusavi_launch=1.0,
            dir_ctx=ExeDirContext(dll_so_count=9, exe_sibling_count=1),
        ), ("GAME",)),
        ("compiler_rustc_98pct", ProcessInput(
            proc_name="rustc",
            exe_path="/home/user/.rustup/toolchains/stable/bin/rustc",
            parent_name="cargo", os_kind=OS_LINUX, cpu_pct=98.0, mem_mb=1400.0,
            age_after_boot_secs=3600.0, exe_size_bytes=12e6, in_ludusavi_launch=0.0,
            dir_ctx=ExeDirContext(has_dev_toolchain=True, dll_so_count=5, exe_sibling_count=8),
        ), ("NON_GAME",)),
        ("obs_streaming_high_cpu", ProcessInput(
            proc_name="obs64.exe",
            exe_path="C:/Program Files/obs-studio/bin/64bit/obs64.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=48.0, mem_mb=900.0,
            age_after_boot_secs=3600.0, exe_size_bytes=5e6, in_ludusavi_launch=0.0,
            dir_ctx=ExeDirContext(dll_so_count=20, exe_sibling_count=2),
        ), ("NON_GAME",)),
        ("discord_chat_client", ProcessInput(
            proc_name="Discord.exe",
            exe_path="C:/Users/user/AppData/Local/Discord/app-1.0.9165/Discord.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=18.0, mem_mb=550.0,
            age_after_boot_secs=90.0, exe_size_bytes=140e6, in_ludusavi_launch=0.0,
            dir_ctx=ExeDirContext(has_electron_browser=True, dll_so_count=14),
        ), ("NON_GAME",)),
        ("ubisoft_launcher_in_prefix", ProcessInput(
            proc_name="UbisoftGameLauncher.exe",
            exe_path="C:/Program Files (x86)/Ubisoft/Ubisoft Game Launcher/UbisoftGameLauncher.exe",
            parent_name="steam.exe", os_kind=OS_WINDOWS, cpu_pct=12.0, mem_mb=220.0,
            age_after_boot_secs=3600.0, exe_size_bytes=6e6, in_ludusavi_launch=0.0,
            dir_ctx=ExeDirContext(dll_so_count=10),
        ), ("NON_GAME",)),
        # In-game-folder helpers (must NOT be classified as GAME)
        ("unity_crash_handler_in_game_dir", ProcessInput(
            proc_name="UnityCrashHandler64.exe",
            exe_path="D:/SteamLibrary/steamapps/common/Hollow Knight/UnityCrashHandler64.exe",
            parent_name="hollow_knight.exe", os_kind=OS_WINDOWS, cpu_pct=18.0, mem_mb=120.0,
            age_after_boot_secs=3600.0, exe_size_bytes=1.2e6, in_ludusavi_launch=0.0, in_steam_index=1.0,
            dir_ctx=ExeDirContext(has_unity=True, has_game_sdk=True, dll_so_count=8),
        ), ("NON_GAME",)),
        ("unreal_crash_report_client", ProcessInput(
            proc_name="CrashReportClient.exe",
            exe_path="D:/SteamLibrary/steamapps/common/Palworld/Engine/Binaries/Win64/CrashReportClient.exe",
            parent_name="Palworld-Win64-Shipping.exe", os_kind=OS_WINDOWS, cpu_pct=22.0, mem_mb=140.0,
            age_after_boot_secs=3600.0, exe_size_bytes=4e6, in_ludusavi_launch=0.0, in_steam_index=1.0,
            dir_ctx=ExeDirContext(has_unreal=True, has_game_sdk=True, dll_so_count=12),
        ), ("NON_GAME",)),
        ("anticheat_eac_in_game_dir", ProcessInput(
            proc_name="EasyAntiCheat_EOS.exe",
            exe_path="D:/SteamLibrary/steamapps/common/Elden Ring/Game/EasyAntiCheat/EasyAntiCheat_EOS.exe",
            parent_name="steam.exe", os_kind=OS_WINDOWS, cpu_pct=10.0, mem_mb=90.0,
            age_after_boot_secs=3600.0, exe_size_bytes=2e6, in_ludusavi_launch=0.0, in_steam_index=1.0,
            dir_ctx=ExeDirContext(has_game_sdk=True, dll_so_count=5),
        ), ("NON_GAME",)),
        ("game_prelauncher_in_game_dir", ProcessInput(
            proc_name="REDprelauncher.exe",
            exe_path="D:/SteamLibrary/steamapps/common/Cyberpunk 2077/REDprelauncher.exe",
            parent_name="steam.exe", os_kind=OS_WINDOWS, cpu_pct=14.0, mem_mb=210.0,
            age_after_boot_secs=3600.0, exe_size_bytes=8e6, in_ludusavi_launch=0.0, in_steam_index=1.0,
            dir_ctx=ExeDirContext(has_game_sdk=True, dll_so_count=14),
        ), ("NON_GAME",)),
        ("uninstaller_in_game_dir", ProcessInput(
            proc_name="unins000.exe",
            exe_path="D:/Games/Elden Ring/unins000.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=25.0, mem_mb=60.0,
            age_after_boot_secs=3600.0, exe_size_bytes=3e6, in_ludusavi_launch=0.0,
            dir_ctx=ExeDirContext(has_game_sdk=True, dll_so_count=10),
        ), ("NON_GAME",)),
        ("steam_tool_proton_xalia", ProcessInput(
            proc_name="xalia.exe",
            exe_path="/home/user/.steam/steam/steamapps/common/Proton - Experimental/files/share/xalia/xalia.exe",
            parent_name="reaper", os_kind=OS_LINUX, cpu_pct=15.0, mem_mb=80.0,
            age_after_boot_secs=3600.0, is_wine_or_proton=True, exe_size_bytes=2e6,
            dir_ctx=ExeDirContext(dll_so_count=4),
        ), ("NON_GAME",)),
        ("wine_builtin_winedevice", ProcessInput(
            proc_name="winedevice.exe",
            exe_path="/home/user/.steam/steam/steamapps/common/Proton 11.0/files/lib/wine/x86_64-windows/winedevice.exe",
            parent_name="services.exe", os_kind=OS_LINUX, cpu_pct=12.0, mem_mb=50.0,
            age_after_boot_secs=3600.0, is_wine_or_proton=True, exe_size_bytes=2e5,
            dir_ctx=ExeDirContext(dll_so_count=40),
        ), ("NON_GAME",)),
        ("kernel_thread_guard", ProcessInput(
            proc_name="kworker/u16:2",
            exe_path=None,
            os_kind=OS_LINUX, cpu_pct=45.0, is_thread=True,
        ), ("NON_GAME",)),
        # System interpreter stays UNCERTAIN (never auto-GAME, waits for Saves AI bridge!)
        ("java_minecraft_waits_for_bridge", ProcessInput(
            proc_name="java",
            exe_path="/usr/lib/jvm/java-21-openjdk/bin/java",
            parent_name="PrismLauncher", os_kind=OS_LINUX, cpu_pct=42.0, mem_mb=2400.0,
            age_after_boot_secs=3600.0, exe_size_bytes=5e4, in_ludusavi_launch=0.0,
            dir_ctx=ExeDirContext(dll_so_count=2),
        ), ("UNCERTAIN",)),
        ("nested_cyberpunk_bin_x64", ProcessInput(
            proc_name="Cyberpunk2077.exe",
            exe_path="D:/SteamLibrary/steamapps/common/Cyberpunk 2077/bin/x64/Cyberpunk2077.exe",
            parent_name="steam.exe", os_kind=OS_WINDOWS, cpu_pct=75.0, mem_mb=5200.0,
            age_after_boot_secs=4000.0, exe_size_bytes=64e6, in_ludusavi_launch=0.0, in_steam_index=1.0,
            dir_ctx=ExeDirContext(has_game_sdk=True, has_game_archives=True, dll_so_count=24),
        ), ("GAME",)),
        ("nested_elden_ring_game_subdir", ProcessInput(
            proc_name="eldenring.exe",
            exe_path="C:/SteamLibrary/steamapps/common/ELDEN RING/Game/eldenring.exe",
            parent_name="steam.exe", os_kind=OS_WINDOWS, cpu_pct=68.0, mem_mb=4800.0,
            age_after_boot_secs=5000.0, exe_size_bytes=92e6, in_ludusavi_launch=0.0, in_steam_index=1.0,
            dir_ctx=ExeDirContext(has_game_sdk=True, has_game_archives=True, dll_so_count=15),
        ), ("GAME",)),
        ("native_linux_shell_game_wrapper", ProcessInput(
            proc_name="StardewValley.s",
            exe_path="/home/user/.steam/steam/steamapps/common/Stardew Valley/StardewValley.sh",
            parent_name="reaper", os_kind=OS_LINUX, cpu_pct=20.0, mem_mb=380.0,
            age_after_boot_secs=2400.0, exe_size_bytes=2400.0, in_ludusavi_launch=0.0, in_steam_index=1.0,
            dir_ctx=ExeDirContext(has_game_sdk=True, has_save_subdir=True, dll_so_count=12),
        ), ("GAME",)),
        ("macos_app_bundle_game", ProcessInput(
            proc_name="Balatro",
            exe_path="/Applications/Balatro.app/Contents/MacOS/Balatro",
            parent_name="steam_osx", os_kind=OS_MACOS, cpu_pct=35.0, mem_mb=420.0,
            age_after_boot_secs=3200.0, exe_size_bytes=18e6, in_ludusavi_launch=0.0,
            dir_ctx=ExeDirContext(has_game_sdk=True, has_game_archives=True, dll_so_count=6),
        ), ("GAME",)),
        ("linker_ld_lld_95pct_cpu", ProcessInput(
            proc_name="ld.lld",
            exe_path="/usr/bin/ld.lld",
            parent_name="rustc", os_kind=OS_LINUX, cpu_pct=95.0, mem_mb=2800.0,
            age_after_boot_secs=3600.0, exe_size_bytes=85e6,
            dir_ctx=ExeDirContext(has_dev_toolchain=True, dll_so_count=3),
        ), ("NON_GAME",)),
        ("epic_launcher_high_cpu", ProcessInput(
            proc_name="EpicGamesLauncher.exe",
            exe_path="C:/Program Files (x86)/Epic Games/Launcher/Portal/Binaries/Win64/EpicGamesLauncher.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=38.0, mem_mb=920.0,
            age_after_boot_secs=3600.0, exe_size_bytes=32e6,
            dir_ctx=ExeDirContext(has_electron_browser=True, dll_so_count=20),
        ), ("NON_GAME",)),
        ("gog_witcher3_bin_x64", ProcessInput(
            proc_name="witcher3.exe",
            exe_path="C:/GOG Games/The Witcher 3 Wild Hunt/bin/x64/witcher3.exe",
            parent_name="GalaxyClient.exe", os_kind=OS_WINDOWS, cpu_pct=72.0, mem_mb=4100.0,
            age_after_boot_secs=6000.0, exe_size_bytes=55e6, in_ludusavi_launch=0.0,
            dir_ctx=ExeDirContext(has_game_sdk=True, has_game_archives=True, dll_so_count=18),
        ), ("GAME",)),
        ("opencode_ai_cli_dotdir", ProcessInput(
            proc_name="opencode",
            exe_path="/home/user/.opencode/bin/opencode",
            parent_name="bash", os_kind=OS_LINUX, cpu_pct=82.0, mem_mb=540.0,
            age_after_boot_secs=3600.0, exe_size_bytes=250e6,
            dir_ctx=ExeDirContext(has_dev_toolchain=True, dll_so_count=0),
        ), ("NON_GAME",)),
        ("bg3_lari_launcher_in_steam", ProcessInput(
            proc_name="LariLauncher.exe",
            exe_path="D:/SteamLibrary/steamapps/common/Baldurs Gate 3/Launcher/LariLauncher.exe",
            parent_name="steam.exe", os_kind=OS_WINDOWS, cpu_pct=18.0, mem_mb=320.0,
            age_after_boot_secs=3600.0, exe_size_bytes=12e6, in_steam_index=1.0,
            dir_ctx=ExeDirContext(has_electron_browser=True, has_game_sdk=True, dll_so_count=14),
        ), ("NON_GAME",)),
        ("system_python3_idle_non_game", ProcessInput(
            proc_name="python3",
            exe_path="/usr/bin/python3.12",
            parent_name="systemd", os_kind=OS_LINUX, cpu_pct=1.0, mem_mb=90.0,
            age_after_boot_secs=100.0, exe_size_bytes=6e6,
            dir_ctx=ExeDirContext(dll_so_count=1),
        ), ("NON_GAME",)),
        # ---- never in training by name: the shape alone has to carry them (Dec 2026)
        ("unseen_msvc_vctip", ProcessInput(
            proc_name="vctip.exe",
            exe_path="C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/MSVC/14.50.35717/bin/Hostx64/x64/vctip.exe",
            parent_name="link.exe", os_kind=OS_WINDOWS, cpu_pct=12.0, mem_mb=22.0,
            age_after_boot_secs=9000.0, exe_size_bytes=4.1e5,
            dir_ctx=ExeDirContext(dll_so_count=45, exe_sibling_count=20),
        ), ("NON_GAME",)),
        ("unseen_msvc_vctip_lone_parent", ProcessInput(
            proc_name="vctip.exe",
            exe_path="C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/MSVC/14.50.35717/bin/Hostx64/x64/vctip.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=30.0, mem_mb=40.0,
            age_after_boot_secs=9000.0, exe_size_bytes=4.1e5,
            dir_ctx=ExeDirContext(dll_so_count=45, exe_sibling_count=20),
        ), ("NON_GAME", "UNCERTAIN")),
        ("unseen_msvc_pdb_server", ProcessInput(
            proc_name="mspdbsrv.exe",
            exe_path="C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/MSVC/14.50.35717/bin/Hostx64/x64/mspdbsrv.exe",
            parent_name="cl.exe", os_kind=OS_WINDOWS, cpu_pct=8.0, mem_mb=60.0,
            age_after_boot_secs=9000.0, exe_size_bytes=6.0e5,
            dir_ctx=ExeDirContext(dll_so_count=45, exe_sibling_count=20),
        ), ("NON_GAME",)),
        ("unseen_made_up_sdk_helper", ProcessInput(
            proc_name="zorbcc-tip.exe",
            exe_path="C:/Program Files/Zorb Labs/Zorb SDK/3.2.1/bin/Hostx64/x64/zorbcc-tip.exe",
            parent_name="zorb.exe", os_kind=OS_WINDOWS, cpu_pct=55.0, mem_mb=120.0,
            age_after_boot_secs=7000.0, exe_size_bytes=2.0e6,
            dir_ctx=ExeDirContext(dll_so_count=30, exe_sibling_count=35),
        ), ("NON_GAME",)),
        ("unseen_gcc_lto_wrapper", ProcessInput(
            proc_name="lto-wrapper",
            exe_path="/usr/lib/gcc/x86_64-linux-gnu/14/lto-wrapper",
            parent_name="gcc", os_kind=OS_LINUX, cpu_pct=40.0, mem_mb=30.0,
            age_after_boot_secs=7000.0, exe_size_bytes=1.2e6,
            dir_ctx=ExeDirContext(dll_so_count=6, exe_sibling_count=12),
        ), ("NON_GAME",)),
        ("unseen_mac_swift_frontend", ProcessInput(
            proc_name="swift-frontend",
            exe_path="/Library/Developer/CommandLineTools/usr/bin/swift-frontend",
            parent_name="swift-build", os_kind=OS_MACOS, cpu_pct=97.0, mem_mb=800.0,
            age_after_boot_secs=7000.0, exe_size_bytes=1.4e8,
            dir_ctx=ExeDirContext(dll_so_count=3, exe_sibling_count=120),
        ), ("NON_GAME",)),
        ("unseen_app_gpu_helper", ProcessInput(
            proc_name="Inkwell Helper (GPU).exe",
            exe_path="C:/Users/user/AppData/Local/Programs/Inkwell/Inkwell Helper (GPU).exe",
            parent_name="Inkwell.exe", os_kind=OS_WINDOWS, cpu_pct=35.0, mem_mb=400.0,
            age_after_boot_secs=7000.0, exe_size_bytes=1.5e8,
            dir_ctx=ExeDirContext(has_electron_browser=True, dll_so_count=12, exe_sibling_count=3),
        ), ("NON_GAME",)),
        ("unseen_installer_in_temp", ProcessInput(
            proc_name="TallowWriterSetup.tmp",
            exe_path="C:/Users/user/AppData/Local/Temp/is-3K2D1.tmp/TallowWriterSetup.tmp",
            parent_name="TallowWriterSetup.exe", os_kind=OS_WINDOWS, cpu_pct=25.0, mem_mb=30.0,
            age_after_boot_secs=7000.0, exe_size_bytes=3.2e6,
            dir_ctx=ExeDirContext(dll_so_count=0, exe_sibling_count=1),
        ), ("NON_GAME",)),
        ("unseen_redist_inside_a_game", ProcessInput(
            proc_name="VC_redist.x64.exe",
            exe_path="C:/SteamLibrary/steamapps/common/Moonward Rising/_CommonRedist/vcredist/2022/VC_redist.x64.exe",
            parent_name="steam.exe", os_kind=OS_WINDOWS, cpu_pct=20.0, mem_mb=25.0,
            age_after_boot_secs=7000.0, exe_size_bytes=2.5e7, in_steam_index=1.0,
            dir_ctx=ExeDirContext(dll_so_count=0, exe_sibling_count=2),
        ), ("NON_GAME",)),
        ("unseen_render_worker", ProcessInput(
            proc_name="FrameforgeRender.exe",
            exe_path="C:/Program Files/Frameforge/FrameforgeRender.exe",
            parent_name="Frameforge.exe", os_kind=OS_WINDOWS, cpu_pct=98.0, mem_mb=6000.0,
            age_after_boot_secs=7000.0, exe_size_bytes=4e7,
            dir_ctx=ExeDirContext(dll_so_count=40, exe_sibling_count=4),
        ), ("NON_GAME", "UNCERTAIN")),
        # ---- and games kept in the same kind of places
        ("factorio_bin_x64_outside_steam", ProcessInput(
            proc_name="factorio.exe",
            exe_path="C:/Games/Factorio/bin/x64/factorio.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=35.0, mem_mb=900.0,
            age_after_boot_secs=7000.0, exe_size_bytes=3.5e7,
            dir_ctx=ExeDirContext(dll_so_count=1, exe_sibling_count=1),
        ), ("GAME",)),
        ("unseen_indie_bin_x64", ProcessInput(
            proc_name="Moonward.exe",
            exe_path="D:/Juegos/Moonward/bin/x64/Moonward.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=45.0, mem_mb=1400.0,
            age_after_boot_secs=7000.0, exe_size_bytes=6e7,
            dir_ctx=ExeDirContext(has_game_sdk=True, dll_so_count=14, exe_sibling_count=2),
        ), ("GAME",)),
        ("source2_style_many_libraries", ProcessInput(
            proc_name="deadlock.exe",
            exe_path="C:/SteamLibrary/steamapps/common/Deadlock/game/bin/win64/deadlock.exe",
            parent_name="steam.exe", os_kind=OS_WINDOWS, cpu_pct=70.0, mem_mb=4500.0,
            age_after_boot_secs=7000.0, exe_size_bytes=1.2e6, in_steam_index=1.0,
            dir_ctx=ExeDirContext(has_game_sdk=True, has_game_archives=True, dll_so_count=110, exe_sibling_count=3),
        ), ("GAME",)),
    ]

    passed = 0
    failures: List[str] = []
    for label, inp, allowed in cases:
        res = model.classify(inp)
        if res.decision in allowed:
            passed += 1
        else:
            failures.append(
                f"FAIL {label}: got {res.decision} (p_text={res.p_text:.3f}, p_game={res.p_game:.3f}, guard={res.hard_guard}), expected {allowed}"
            )
    return passed, len(cases), failures


# ---- live read-only /proc audit + on-disk Steam binaries check

def _read_linux_live_processes() -> List[ProcessInput]:
    """Read-only snapshot of live Linux processes using only stat/status/comm/exe (no cmdline/env)."""
    comm_by_pid: Dict[int, str] = {}
    ppid_by_pid: Dict[int, int] = {}
    rss_by_pid: Dict[int, float] = {}
    exe_by_pid: Dict[int, Optional[str]] = {}
    dir_cache: Dict[str, Optional[ExeDirContext]] = {}

    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        pdir = Path(entry.path)
        try:
            comm = (pdir / "comm").read_text(encoding="utf-8", errors="ignore").strip()
            comm_by_pid[pid] = comm
        except OSError:
            continue
        try:
            stat_txt = (pdir / "stat").read_text(encoding="utf-8", errors="ignore")
            rparen = stat_txt.rfind(")")
            if rparen != -1:
                fields = stat_txt[rparen + 2:].split()
                if len(fields) >= 2:
                    ppid_by_pid[pid] = int(fields[1])
        except OSError:
            pass
        try:
            for line in (pdir / "status").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        rss_by_pid[pid] = int(parts[1]) / 1024.0
                    break
        except OSError:
            pass
        try:
            exe = os.readlink(pdir / "exe")
            if exe.endswith(" (deleted)"):
                exe = exe[:-10]
            exe_by_pid[pid] = exe
        except OSError:
            exe_by_pid[pid] = None

    procs: List[ProcessInput] = []
    for pid, comm in comm_by_pid.items():
        exe = exe_by_pid.get(pid)
        par_pid = ppid_by_pid.get(pid)
        par_name = comm_by_pid.get(par_pid) if par_pid is not None else None
        exe_size = float("nan")
        dctx = None
        if exe:
            try:
                exe_size = float(os.path.getsize(exe))
            except OSError:
                pass
            parent_dir = str(Path(exe).parent)
            if parent_dir not in dir_cache:
                dir_cache[parent_dir] = scan_exe_dir(exe)
            dctx = dir_cache[parent_dir]
        procs.append(ProcessInput(
            proc_name=comm,
            exe_path=exe,
            parent_name=par_name,
            os_kind=OS_LINUX,
            cpu_pct=0.0,
            mem_mb=rss_by_pid.get(pid, 0.0),
            age_after_boot_secs=3600.0,
            exe_size_bytes=exe_size,
            in_ludusavi_launch=0.0,
            in_emulator_list=0.0,
            in_steam_index=0.0,
            dir_ctx=dctx,
        ))
    return procs


def _probe_local_steam_binaries(model: ProcModel) -> List[Tuple[str, str, float, Optional[str]]]:
    """Read-only probe on real executables sitting in local steamapps/common (games vs Proton/runtimes)."""
    common = Path.home() / ".steam/steam/steamapps/common"
    if not common.is_dir():
        return []
    candidates = [
        ("Doki Doki Literature Club/lib/windows-i686/DDLC.exe", True, 1.0, "reaper"),
        ("Doki Doki Literature Club/DDLC.sh", False, 1.0, "reaper"),
        ("Planet S/PlanetS.exe", True, 1.0, "reaper"),
        ("Proton - Experimental/files/bin/wineserver", False, 0.0, "reaper"),
        ("Proton - Experimental/files/lib/wine/x86_64-windows/winedevice.exe", True, 0.0, "services.exe"),
        ("SteamLinuxRuntime/run", False, 0.0, "steam"),
    ]
    out: List[Tuple[str, str, float, Optional[str]]] = []
    for rel, wine, in_steam, par in candidates:
        p = common / rel
        if not p.is_file():
            continue
        inp = ProcessInput(
            proc_name=p.name,
            exe_path=str(p),
            parent_name=par,
            os_kind=OS_LINUX,
            cpu_pct=32.0,
            mem_mb=650.0,
            age_after_boot_secs=3600.0,
            is_wine_or_proton=wine,
            exe_size_bytes=float(p.stat().st_size),
            in_ludusavi_launch=0.0,  # test generalization without catalog crutch
            in_steam_index=in_steam,
            dir_ctx=scan_exe_dir(str(p)),
        )
        res = model.classify(inp)
        out.append((rel, res.decision, res.p_game, res.hard_guard))
    return out


def main() -> int:
    print("---- Training executables classifier (HPRC v1) ----")
    model, metrics = train_model()
    print(f"Model size: {metrics['binary_kb']} KB ({metrics['num_trees']} trees, {metrics['num_nodes']} nodes)")
    print(
        f"Test ROC-AUC={metrics['test_roc_auc']} | PR-AUC={metrics['test_pr_auc']} | "
        f"Brier={metrics['test_brier']} | LayerA AUC={metrics['layer_a_test_roc_auc']}"
    )
    print(
        f"Thresholds: NON_GAME<={metrics['tau_non_game']} | GAME>={metrics['tau_game']} | "
        f"GAME prec={metrics['game_precision']}% (FP={metrics['game_fp']}/{metrics['game_tp'] + metrics['game_fp']}) | "
        f"NON_GAME prec={metrics['non_game_precision']}% (FN={metrics['non_game_fn']}) | "
        f"UNCERTAIN={metrics['uncertain_pct']}%"
    )
    print(f"Binary round-trip max diff: {metrics['roundtrip_max_diff']:.2e} | Python latency: {metrics['py_latency_us']} us/proc")
    print("Top features:", ", ".join(f"{k}={v}" for k, v in metrics["top_features"][:7]))

    print("\n---- Adversarial stress suite ----")
    passed, total, failures = run_stress_suite(model)
    print(f"Stress suite: {passed}/{total} passed")
    for f in failures:
        print(" ", f)

    print("\n---- Live read-only /proc audit (this machine right now) ----")
    live = _read_linux_live_processes()
    counts = {"GAME": 0, "UNCERTAIN": 0, "NON_GAME": 0}
    flagged: List[Tuple[str, str, float, Optional[str]]] = []
    seen_names = set()
    for p in live:
        res = model.classify(p)
        counts[res.decision] += 1
        if res.decision != "NON_GAME":
            key = (p.proc_name, res.decision)
            if key not in seen_names:
                seen_names.add(key)
                flagged.append((p.proc_name, res.decision, res.p_game, res.hard_guard))
    print(f"Live /proc scanned: {len(live)} processes -> GAME={counts['GAME']}, UNCERTAIN={counts['UNCERTAIN']}, NON_GAME={counts['NON_GAME']}")
    for pname, dec, pg, guard in flagged[:15]:
        print(f"  [{dec}] {pname} (p_game={pg:.3f}, guard={guard})")

    print("\n---- On-disk real Steam binaries (no catalog lookup) ----")
    for rel, dec, pg, guard in _probe_local_steam_binaries(model):
        print(f"  [{dec}] {rel} (p_game={pg:.3f}, guard={guard})")

    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
