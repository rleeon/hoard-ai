"""Brand-free feature extraction for game executable/process classification.

Mirrors the privacy contract of `hoard-agent/src/process_image.rs`: inspects only
process name, executable path, parent process name, coarse resource counters,
and level-1 sibling filenames in the executable's directory. Never reads process
memory, command line arguments, or environment variables.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from core.flat_model import char_ngrams, signed_hash_tokens

PROC_SCHEMA_VERSION = 1
PROC_BUILD_ID = 202612172
PROC_HASH_BUCKETS = 8192

OS_UNKNOWN = 0
OS_WINDOWS = 1
OS_LINUX = 2
OS_MACOS = 3

# ---- structural path zones (brand-free invariants)

ZONE_UNKNOWN = 0
ZONE_STEAM_GAME = 1
ZONE_STEAM_TOOL = 2
ZONE_GAME_LIBRARY = 3       # dedicated games library (/Games, Epic Games, GOG, Heroic, Lutris)
ZONE_WINE_PREFIX_GAME = 4   # Wine/Proton prefix drive_c outside Windows/system dirs
ZONE_WINE_BUILTIN = 5       # Wine's own lib/wine/*-windows builtins
ZONE_OS_SYSTEM = 6          # /usr, /bin, /sbin, /lib, /run, C:/Windows, /System
ZONE_USER_APPS = 7          # LocalAppData/Programs, /opt, ~/.local/bin, ~/.cargo, /snap, flatpak
ZONE_PROGRAM_FILES = 8      # C:/Program Files*, /Applications
ZONE_USER_MEDIA = 9         # Downloads, Desktop, Temp, Documents

# Structural suffixes/tokens that indicate helper/plumbing binaries rather than the game itself.
HELPER_EXACT_TOKENS = {
    "setup", "installer", "install", "uninstall", "uninstaller", "updater", "update",
    "launcher", "prelauncher", "bootstrapper", "crashhandler", "crashreporter",
    "crashreportclient", "errorreporter", "bugreport", "bugsplat", "minidump",
    "anticheat", "easyanticheat", "battleye", "beservice", "beclient", "vgc",
    "helper", "webhelper", "webview", "cefprocess", "subprocess", "service",
    "daemon", "agent", "broker", "worker", "host", "watchdog", "monitor", "tray",
    "overlay", "config", "configurator", "settings", "redist", "vcredist",
    "dxsetup", "prereq", "modmanager", "optimizer",
}

HELPER_SUB_TOKENS = (
    "crashhandler", "crashreport", "errorreport", "errorhandler", "bugreport", "bugsplat",
    "anticheat", "battleye", "webhelper", "webview", "qtwebengine", "cefsharp",
    "prelauncher", "launcher", "bootstrapper", "unins0", "vcredist", "dxsetup", "prereq",
    "updater", "installer", "uninstall", "helper", "overlay", "service", "daemon",
    "configtool", "modmanager",
)

GAME_LAUNCHER_PARENTS = {
    "steam", "steam.exe", "reaper", "proton", "wine", "wine64",
    "wine-preloader", "wine64-preloader", "pressure-vessel", "pv-bwrap", "srt-bwrap",
    "heroic", "lutris", "bottles", "legendary", "epicgameslauncher",
    "epicgameslauncher.exe", "galaxyclient", "galaxyclient.exe",
    "eadesktop", "eadesktop.exe", "upc", "upc.exe", "ubisoftgamelauncher",
    "battle.net", "battle.net.exe", "playnite.desktopapp", "playnite.fullscreenapp",
    "gamemoderun", "gamescope", "mangohud", "faugus-launcher", "umu-run",
}

SHELL_OR_DEV_PARENTS = {
    "systemd", "init", "launchd", "services.exe", "svchost.exe", "wininit.exe",
    "bash", "zsh", "fish", "sh", "dash", "tmux", "screen", "sshd", "pwsh",
    "powershell.exe", "cmd.exe", "wt.exe", "conhost.exe", "cargo", "make", "ninja",
    "cmake", "node", "npm", "pnpm", "python", "python3", "code", "code.exe",
    "cursor", "windsurf", "zed", "devenv.exe", "agy", "claude", "antigravity",
    "gnome-shell", "plasmashell", "kwin_wayland", "sway", "hyprland",
}

INTERPRETER_BASENAMES = {
    "java", "java.exe", "javaw", "javaw.exe",
    "python", "python.exe", "python3", "pythonw.exe",
}

STEAM_TOOL_PREFIXES = (
    "proton - ", "proton hotfix", "proton easyanticheat", "proton battleye",
    "steamlinuxruntime", "steamworks shared", "steam controller configs", "steamvr",
)

STEAM_CLIENT_SEGMENTS = (
    "/steamrt64/", "/ubuntu12_32/", "/ubuntu12_64/", "/compatibilitytools.d/",
)

# Level-1 directory marker sets (brand-free engine and runtime signatures).
UNITY_MARKERS = {
    "unityplayer.dll", "unityplayer.so", "gameassembly.dll", "gameassembly.so",
    "unitycrashhandler64.exe", "unitycrashhandler32.exe", "monobleedingedge",
}
UNREAL_MARKERS = {
    "engine", "ue4prereqsetup_x64.exe", "ueprereqsetup_x64.exe",
    "tbbmalloc.dll", "apexframework_x64.dll", "oo2core_8_win64.dll", "oo2core_9_win64.dll",
}
GAME_SDK_PREFIXES = (
    "steam_api", "libsteam_api", "eossdk", "galaxy64", "galaxy.dll",
    "fmod", "libfmod", "bink2", "binkw", "physx", "nvngx_dlss", "xess",
    "d3dcompiler", "xinput", "sdl2", "libsdl2", "sdl3", "libsdl3",
    "openal", "libopenal", "allegro", "sfm", "renpy",
)
GAME_ARCHIVE_EXTS = {
    "pak", "pck", "rpa", "bsa", "ba2", "vpk", "wad", "pk3", "esm", "esp",
    "assets", "ress", "bundle", "forge", "bif", "mpq", "arc", "ucas", "utoc",
    "cpk", "xp3", "rgss3a", "rgssad", "npa", "gpk", "upk", "uasset",
}
ELECTRON_BROWSER_MARKERS = {
    "icudtl.dat", "v8_context_snapshot.bin", "snapshot_blob.bin",
    "chrome_100_percent.pak", "chrome_200_percent.pak", "resources.pak",
    "libcef.so", "libcef.dll", "libelectron.so", "webview2loader.dll",
    "app.asar", "chrome-sandbox", "vk_swiftshader_icd.json",
    "libxul.so", "xul.dll", "omni.ja", "libgkcodecs.so", "dependentlibs.list",
}
DEV_TOOLCHAIN_MARKERS = {
    "node_modules", "cargo.toml", "package.json", "pyproject.toml",
    "site-packages", "libllvm", "libclang", "rustc", "cargo", "gcc", "clang",
    "go.mod", "makefile", "cmakelists.txt", "tsconfig.json",
}
SAVE_SUBDIR_NAMES = {
    "save", "saves", "savegame", "savegames", "savedata", "saved",
    "userdata", "profiles", "game",
}

TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

TABULAR_FEATURE_NAMES = [
    "p_text",
    "os_kind",
    "path_zone",
    "is_wine_or_proton",
    "name_has_win64_shipping",
    "name_has_arch_suffix",
    "name_has_helper_token",
    "name_is_installer",
    "name_is_15char_cut",
    "name_len",
    "name_matches_parent_dir",
    "exe_depth",
    "log_exe_size",
    "parent_is_game_launcher",
    "parent_is_shell_or_dev",
    "parent_is_explorer",
    "cpu_log",
    "mem_log",
    "log_age_after_boot",
    "is_autostart_window",
    "dir_has_unity",
    "dir_has_unreal",
    "dir_has_game_sdk",
    "dir_has_game_archives",
    "dir_has_electron_browser",
    "dir_has_dev_toolchain",
    "dir_log_dll_so",
    "dir_log_exe_siblings",
    "dir_has_save_subdir",
    "in_ludusavi_launch",
    "in_emulator_list",
    "in_steam_index",
]
TABULAR_FEATURE_COUNT = len(TABULAR_FEATURE_NAMES)


@dataclass
class ExeDirContext:
    has_unity: bool = False
    has_unreal: bool = False
    has_game_sdk: bool = False
    has_game_archives: bool = False
    has_electron_browser: bool = False
    has_dev_toolchain: bool = False
    dll_so_count: int = 0
    exe_sibling_count: int = 0
    has_save_subdir: bool = False


@dataclass
class ProcessInput:
    proc_name: str
    exe_path: Optional[str] = None
    parent_name: Optional[str] = None
    os_kind: int = OS_LINUX
    cpu_pct: float = 0.0
    mem_mb: float = 0.0
    age_after_boot_secs: float = float("nan")
    is_wine_or_proton: bool = False
    is_thread: bool = False
    exe_size_bytes: float = float("nan")
    in_ludusavi_launch: float = float("nan")
    in_emulator_list: float = 0.0
    in_steam_index: float = 0.0
    dir_ctx: Optional[ExeDirContext] = None


# ---- structural path classification

def _norm_path(path: str) -> str:
    return path.strip().replace("\\", "/")


def _is_steam_tool_folder(folder_low: str) -> bool:
    if any(folder_low.startswith(p) for p in STEAM_TOOL_PREFIXES):
        return True
    if folder_low.startswith("proton ") and len(folder_low) > 7 and folder_low[7].isdigit():
        return True
    return False


def classify_path_zone(exe_path: Optional[str]) -> Tuple[int, List[str]]:
    if not exe_path:
        return ZONE_UNKNOWN, []
    norm = _norm_path(exe_path)
    low = norm.lower()
    segs = [s for s in norm.split("/") if s]
    low_segs = [s.lower() for s in segs]

    if any(seg in low for seg in STEAM_CLIENT_SEGMENTS):
        return ZONE_STEAM_TOOL, segs
    if "/steamapps/common/" in low:
        rest = low.split("/steamapps/common/", 1)[1]
        if "/" in rest:
            folder = rest.split("/", 1)[0]
            if _is_steam_tool_folder(folder):
                return ZONE_STEAM_TOOL, segs
            return ZONE_STEAM_GAME, segs
        return ZONE_STEAM_TOOL, segs

    if any(p in low for p in ("/lib/wine/", "/lib32/wine/", "/lib64/wine/")):
        return ZONE_WINE_BUILTIN, segs
    for a, b in zip(low_segs, low_segs[1:]):
        if a == "wine" and b.endswith("-windows"):
            return ZONE_WINE_BUILTIN, segs

    if ":/windows/" in low or "/drive_c/windows/" in low:
        return ZONE_OS_SYSTEM, segs
    if low.startswith(("/usr/", "/lib/", "/lib64/", "/lib32/", "/bin/", "/sbin/", "/run/", "/system/")):
        return ZONE_OS_SYSTEM, segs

    if "/drive_c/" in low or "/compatdata/" in low:
        return ZONE_WINE_PREFIX_GAME, segs

    if any(tok in low for tok in (
        "/epic games/", "/gog galaxy/games/", "/gog games/", "/xboxgames/",
        "/heroic/", "/lutris/", "/bottles/", "/games/", "/juegos/",
        "/itch/", "/ryujinx/", "/emulation/", "/roms/",
    )):
        return ZONE_GAME_LIBRARY, segs

    if any(tok in low for tok in (
        "/appdata/local/programs/", "/appdata/roaming/", "/appdata/local/",
        "/.local/bin/", "/.local/share/", "/.cache/", "/.config/",
        "/.cargo/", "/.rustup/", "/.nvm/", "/.pyenv/", "/.bun/", "/.nix-profile/",
        "/.vscode", "/.antigravity", "/.gemini/", "/.claude/", "/.opencode/",
        "/snap/", "/var/lib/flatpak/", "/opt/", "/node_modules/", "/target/release/",
        "/target/debug/", "/.venv/", "/venv/",
    )):
        return ZONE_USER_APPS, segs

    # Generic hidden dot-directories under home (`~/.foo/bin/...`) outside Steam/Wine/Lutris.
    if "/home/" in low and any(
        s.startswith(".") and s not in {".steam", ".wine", ".playonlinux"}
        for s in low_segs[2:-1]
    ):
        return ZONE_USER_APPS, segs

    if any(tok in low for tok in ("/downloads/", "/desktop/", "/temp/", "/tmp/", "/documents/")):
        return ZONE_USER_MEDIA, segs

    if ":/program files/" in low or ":/program files (x86)/" in low or low.startswith("/applications/"):
        return ZONE_PROGRAM_FILES, segs

    return ZONE_UNKNOWN, segs


def is_interpreter_basename(name: str) -> bool:
    low = name.strip().lower()
    if low in INTERPRETER_BASENAMES:
        return True
    if low.startswith("python3.") or low.startswith("python2."):
        return True
    return False


def is_installer_basename(name: str) -> bool:
    low = name.strip().lower()
    stem = low[:-4] if low.endswith(".exe") else low
    if stem.startswith("unins"):
        return True
    parts = [p for p in TOKEN_SPLIT_RE.split(stem) if p]
    if not parts:
        return False
    return parts[-1] in {"setup", "installer", "install", "uninstall", "uninstaller"}


def has_helper_token(name: str) -> bool:
    low = name.strip().lower()
    stem = low[:-4] if low.endswith(".exe") else low
    if any(sub in stem for sub in HELPER_SUB_TOKENS):
        return True
    parts = [p for p in TOKEN_SPLIT_RE.split(stem) if p]
    return any(p in HELPER_EXACT_TOKENS for p in parts)


def _basename_from_path(path: Optional[str]) -> str:
    if not path:
        return ""
    norm = _norm_path(path)
    return norm.rsplit("/", 1)[-1]


def _stem(name: str) -> str:
    low = name.strip().lower()
    for suf in (".exe", ".x86_64", ".x86", ".bin", ".sh", ".appimage", ".app"):
        if low.endswith(suf):
            return low[:-len(suf)]
    return low


# ---- level-1 executable directory scan (cached by caller in runtime)

def scan_exe_dir(exe_path: str) -> Optional[ExeDirContext]:
    """Read only level-1 entries of the executable's parent directory (plus one level up for Unreal/Unity)."""
    p = Path(exe_path)
    parent = p.parent
    if not parent.is_dir():
        return None

    ctx = ExeDirContext()
    dirs_to_peek = [parent]
    # Unreal puts shipping binaries under `<Game>/Binaries/Win64/`; Ren'Py under `<Game>/lib/windows-i686/`.
    p_low = parent.name.lower()
    if p_low in {
        "win64", "win32", "linux", "linux64", "x64", "x86", "bin", "binaries",
        "windows-i686", "windows-x86_64", "py2-windows-i686", "py3-windows-x86_64",
        "linux-x86_64", "py3-linux-x86_64",
    }:
        if parent.parent.is_dir():
            dirs_to_peek.append(parent.parent)
        if parent.parent.parent.is_dir() and parent.parent.name.lower() in {"binaries", "lib"}:
            dirs_to_peek.append(parent.parent.parent)

    for idx, d in enumerate(dirs_to_peek):
        try:
            with os.scandir(d) as it:
                for count, entry in enumerate(it):
                    if count >= 250:
                        break
                    name_low = entry.name.lower()
                    is_dir = entry.is_dir(follow_symlinks=False)
                    if is_dir:
                        if name_low.endswith("_data") or name_low in {"monobleedingedge", "il2cpp_data"}:
                            ctx.has_unity = True
                        if name_low in {"engine", "paks"}:
                            ctx.has_unreal = True
                        if name_low in DEV_TOOLCHAIN_MARKERS:
                            ctx.has_dev_toolchain = True
                        if name_low in SAVE_SUBDIR_NAMES:
                            ctx.has_save_subdir = True
                        if name_low == "resources":
                            if (Path(entry.path) / "app.asar").exists():
                                ctx.has_electron_browser = True
                        continue

                    if name_low in UNITY_MARKERS:
                        ctx.has_unity = True
                    if name_low in UNREAL_MARKERS:
                        ctx.has_unreal = True
                    if any(name_low.startswith(pref) for pref in GAME_SDK_PREFIXES):
                        ctx.has_game_sdk = True
                    if name_low in ELECTRON_BROWSER_MARKERS:
                        ctx.has_electron_browser = True
                    if name_low in DEV_TOOLCHAIN_MARKERS or name_low.startswith(("libllvm", "libclang")):
                        ctx.has_dev_toolchain = True

                    ext = name_low.rsplit(".", 1)[-1] if "." in name_low else ""
                    # Chromium/Electron ship `resources.pak` / `chrome_100_percent.pak`; never confuse with game paks.
                    is_browser_pak = (
                        ext == "pak"
                        and (
                            name_low in ELECTRON_BROWSER_MARKERS
                            or "chrome" in name_low
                            or "resources" in name_low
                            or "brave" in name_low
                            or "edge" in name_low
                            or "cef" in name_low
                            or "headless" in name_low
                        )
                    )
                    if ext in GAME_ARCHIVE_EXTS and not is_browser_pak:
                        ctx.has_game_archives = True
                    if idx == 0:
                        if ext in {"dll", "so", "dylib"} or ".so." in name_low:
                            ctx.dll_so_count += 1
                        if ext in {"exe", "x86_64", "bin"}:
                            ctx.exe_sibling_count += 1
        except OSError:
            continue

    if ctx.has_electron_browser and not (ctx.has_unity or ctx.has_unreal or ctx.has_game_sdk):
        # Browser/Electron bundles often include `.pak` resource packs; suppress false archive hits.
        ctx.has_game_archives = False

    return ctx


# ---- feature extraction (Layer A + Tabular)

def extract_proc_text_features(inp: ProcessInput) -> Dict[int, float]:
    """Signed FNV-1a text features over process name, exe basename, parent dirs, and parent process."""
    tokens: List[str] = []
    proc_low = inp.proc_name.strip().lower()
    base = _basename_from_path(inp.exe_path).lower()
    _, segs = classify_path_zone(inp.exe_path)
    low_segs = [s.lower() for s in segs]

    if proc_low:
        tokens.append(f"p={proc_low}")
        p_stem = _stem(proc_low)
        tokens.append(f"ps={p_stem}")
        for w in TOKEN_SPLIT_RE.split(p_stem):
            if len(w) >= 2:
                tokens.append(f"pw={w}")
        tokens.extend(char_ngrams(p_stem[:32], "pg:"))

    if base:
        tokens.append(f"b={base}")
        b_stem = _stem(base)
        tokens.append(f"bs={b_stem}")
        for w in TOKEN_SPLIT_RE.split(b_stem):
            if len(w) >= 2:
                tokens.append(f"bw={w}")
        if b_stem != _stem(proc_low):
            tokens.extend(char_ngrams(b_stem[:32], "bg:"))

    # Immediate and grandparent directory names (never user home name).
    dir_segs = low_segs[:-1] if base and low_segs else low_segs
    if dir_segs:
        parent_dir = dir_segs[-1]
        if parent_dir not in {"users", "home"}:
            tokens.append(f"d1={parent_dir}")
            for w in TOKEN_SPLIT_RE.split(parent_dir):
                if len(w) >= 2:
                    tokens.append(f"d1w={w}")
            tokens.extend(char_ngrams(parent_dir[:24], "d1g:", ns=(3,)))
    if len(dir_segs) >= 2:
        gp_dir = dir_segs[-2]
        if gp_dir not in {"users", "home"}:
            tokens.append(f"d2={gp_dir}")
            for w in TOKEN_SPLIT_RE.split(gp_dir):
                if len(w) >= 2:
                    tokens.append(f"d2w={w}")

    if inp.parent_name:
        par = inp.parent_name.strip().lower()
        if par:
            tokens.append(f"par={par}")
            tokens.append(f"pars={_stem(par)}")

    return signed_hash_tokens(tokens, PROC_HASH_BUCKETS)


def extract_proc_tabular_features(inp: ProcessInput, p_text: float) -> List[float]:
    zone, segs = classify_path_zone(inp.exe_path)
    proc_low = inp.proc_name.strip().lower()
    base = _basename_from_path(inp.exe_path).lower() or proc_low
    b_stem = _stem(base)
    p_stem = _stem(proc_low)

    low_segs = [s.lower() for s in segs]
    dir_segs = low_segs[:-1] if low_segs else []

    # Name overlap with parent/grandparent folder (very high for games: Hollow Knight/hollow_knight.exe).
    name_words = {w for w in TOKEN_SPLIT_RE.split(b_stem) if len(w) >= 3}
    dir_words = set()
    for d in dir_segs[-2:]:
        dir_words.update(w for w in TOKEN_SPLIT_RE.split(d) if len(w) >= 3)
    overlap = 0.0
    if name_words and dir_words:
        if name_words & dir_words:
            overlap = len(name_words & dir_words) / float(len(name_words))
        else:
            joined_dir = "".join(TOKEN_SPLIT_RE.split("".join(dir_segs[-2:])))
            joined_name = "".join(TOKEN_SPLIT_RE.split(b_stem))
            if len(joined_name) >= 4 and (joined_name in joined_dir or joined_dir.startswith(joined_name[:6])):
                overlap = 0.8

    par_low = (inp.parent_name or "").strip().lower()
    par_stem = _stem(par_low)
    par_is_launcher = 1.0 if (par_low in GAME_LAUNCHER_PARENTS or par_stem in GAME_LAUNCHER_PARENTS) else 0.0
    par_is_shell_dev = 1.0 if (par_low in SHELL_OR_DEV_PARENTS or par_stem in SHELL_OR_DEV_PARENTS) else 0.0
    par_is_explorer = 1.0 if par_low in {"explorer.exe", "explorer"} else 0.0

    age = inp.age_after_boot_secs
    log_age = math.log1p(max(0.0, age)) if not math.isnan(age) else float("nan")
    autostart = (1.0 if age < 120.0 else 0.0) if not math.isnan(age) else float("nan")

    log_exe_size = (
        math.log1p(max(0.0, inp.exe_size_bytes))
        if not math.isnan(inp.exe_size_bytes)
        else float("nan")
    )

    dc = inp.dir_ctx
    if dc is None:
        dir_vals = [float("nan")] * 9
    else:
        dir_vals = [
            1.0 if dc.has_unity else 0.0,
            1.0 if dc.has_unreal else 0.0,
            1.0 if dc.has_game_sdk else 0.0,
            1.0 if dc.has_game_archives else 0.0,
            1.0 if dc.has_electron_browser else 0.0,
            1.0 if dc.has_dev_toolchain else 0.0,
            math.log1p(max(0, dc.dll_so_count)),
            math.log1p(max(0, dc.exe_sibling_count)),
            1.0 if dc.has_save_subdir else 0.0,
        ]

    has_shipping = 1.0 if ("win64-shipping" in base or "win32-shipping" in base or "linux-shipping" in base) else 0.0
    has_arch = 1.0 if any(s in base for s in (".x86_64", "_x64", "-x64", "_win64", "_dx12", "_dx11", "vulkan")) else 0.0
    helper_flag = 1.0 if (has_helper_token(base) or has_helper_token(proc_low)) else 0.0
    installer_flag = 1.0 if (is_installer_basename(base) or is_installer_basename(proc_low)) else 0.0
    cut_15 = 1.0 if (inp.os_kind == OS_LINUX and len(proc_low) == 15) else 0.0

    return [
        float(p_text),
        float(inp.os_kind),
        float(zone),
        1.0 if inp.is_wine_or_proton else 0.0,
        has_shipping,
        has_arch,
        helper_flag,
        installer_flag,
        cut_15,
        float(min(64, len(p_stem))),
        float(overlap),
        float(min(16, len(segs))),
        log_exe_size,
        par_is_launcher,
        par_is_shell_dev,
        par_is_explorer,
        math.log1p(max(0.0, inp.cpu_pct)),
        math.log1p(max(0.0, inp.mem_mb)),
        log_age,
        autostart,
        *dir_vals,
        float(inp.in_ludusavi_launch),
        float(inp.in_emulator_list),
        float(inp.in_steam_index),
    ]
