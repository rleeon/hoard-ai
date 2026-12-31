"""Path normalization, FNV-1a feature hashing, and tabular feature extraction.

Kept in lockstep with `rust/src/features.rs`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

NUM_HASH_BUCKETS = 16384
FEATURE_SCHEMA_VERSION = 4
# The same features plus the mark of the file names (`names.py`), last in the full vector.
NAMES_SCHEMA_VERSION = 5
MODEL_BUILD_ID = 202612301

# ---- canonical root kinds (indices must match rust/src/features.rs)
ROOT_UNKNOWN = 0
ROOT_LOCALAPPDATA = 1
ROOT_APPDATA = 2
ROOT_LOCALLOW = 3
ROOT_MYGAMES = 4
ROOT_DOCUMENTS = 5
ROOT_SAVEDGAMES = 6
ROOT_PUBLICDOCS = 7
ROOT_PROGRAMDATA = 8
ROOT_STEAMCLOUD = 9
ROOT_GAMEDIR = 10
ROOT_PROGFILES = 11
ROOT_XDGDATA = 12
ROOT_XDGCONFIG = 13
ROOT_MACAPPSUPPORT = 14
ROOT_HOME = 15
ROOT_SYSTEM_TEMP = 16
ROOT_USER_MEDIA = 17  # Desktop / Downloads / Videos / Music / Pictures
ROOT_EMUCLOUD = 18    # Steam-emulator wrapper `<wrapper>/<appid>/remote` (GSE Saves, RUNE, CODEX, ...)

ROOT_NAMES = {
    ROOT_UNKNOWN: "<other>",
    ROOT_LOCALAPPDATA: "<localappdata>",
    ROOT_APPDATA: "<appdata>",
    ROOT_LOCALLOW: "<locallow>",
    ROOT_MYGAMES: "<mygames>",
    ROOT_DOCUMENTS: "<documents>",
    ROOT_SAVEDGAMES: "<savedgames>",
    ROOT_PUBLICDOCS: "<publicdocs>",
    ROOT_PROGRAMDATA: "<programdata>",
    ROOT_STEAMCLOUD: "<steamcloud>",
    ROOT_GAMEDIR: "<gamedir>",
    ROOT_PROGFILES: "<progfiles>",
    ROOT_XDGDATA: "<xdgdata>",
    ROOT_XDGCONFIG: "<xdgconfig>",
    ROOT_MACAPPSUPPORT: "<macappsupport>",
    ROOT_HOME: "<home>",
    ROOT_SYSTEM_TEMP: "<sys>",
    ROOT_USER_MEDIA: "<media>",
    ROOT_EMUCLOUD: "<emucloud>",
}

OS_UNKNOWN = 0
OS_WINDOWS = 1
OS_LINUX = 2
OS_MACOS = 3

SAVE_EXACT_VOCAB = {
    "save", "saves", "savegame", "savegames", "save games", "save_games",
    "savedata", "save data", "save_data", "savefile", "savefiles",
    "autosave", "autosaves", "quicksave", "quicksaves", "remote",
    "sauvegarde", "sauvegardes", "speichern", "spielstand", "spielstaende",
    "partida", "partidas", "guardado", "guardados", "salvataggi", "salvataggio",
    "сохранения", "セーブ", "存档",
}

SAVE_SUB_TOKENS = ("save", "slot", "profile", "remote", "savedata", "partida", "sauvegarde", "spielstand")

NEG_EXACT_VOCAB = {
    "config", "configs", "configuration", "settings", "setting", "preferences", "prefs",
    "cache", "caches", "cacheddata", "shadercache", "shadercachedb", "shaders",
    "shadercompiler", "dx12cache", "dxcache", "d3dcache", "d3dscache", "dxil", "dxbc",
    "pipelinecache", "psocache", "derivedatacache", "ddc", "gpucache", "glcache",
    "vulkancache", "nvidiacache", "webcache", "mediacache", "code cache",
    "temp", "tmp", "logs", "log", "crashes", "crashdumps", "crashpad", "crashreports",
    "telemetry", "analytics", "screenshots", "screenshot", "videos", "replays",
    "recordings", "mods", "mod", "modding", "workshop", "addons", "addon", "plugins",
    "redist", "_commonredist", "directx", "vcredist", "dotnet", "support",
    "binaries", "engine", "content", "paks", "assets", "movies", "audio", "sound",
    "uninstall", "installer", "setup", "updates", "patch", "patches", "downloads",
    "minimap", "minimaps", "thumbnails", "thumbs", "portraits", "avatars", "icons",
    "persistentdownloaddir", "crashreportclient", "shaderprecomp", "webdata",
    "libraries", "resourcepacks", "shaderpacks", "texturepacks", "datapacks",
    "versions", "webstorage", "localstorage", "sessionstorage", "blobstorage",
    "indexeddb", "serviceworker", "lootprelude", "metadb", "aclib", "f4se", "skse",
}

# Brand-free OS and browser internal directory names (not commercial apps; app names live in training data).
OS_STRUCTURAL_DIRS = {
    "trash", "keyrings", "fonts", "icons", "icc", "fontconfig",
    "gvfs", "gvfsmetadata", "dconf", "systemd", "virtualstore",
    "connecteddevicesplatform", "peerdistrepub", "placeholdertilelogofolder",
    "gamedvr", "localstorage", "mediakeys", "kservices5", "kio", "addressbook",
    "packages", "programs", "userdata",
}

# Unambiguous OS/browser/runtime internal segments anywhere in a path (brand-free structural invariants).
NONGAME_ANYWHERE_SEGS = {
    "ebwebview", "subresourcefilter", "unindexedrules", "indexedrules",
    "wasmttsengine", "pkimetadata", "gamedvr",
    "microsoftwindowsclientcbs", "dxvk", "dxvknvapi", "vkd3d", "treesitter",
    "localstorage", "mediakeys", "codecache", "gpucache", "indexeddb",
    "serviceworker", "trash", "addressbook",
    # Chromium/Electron profile internals: every desktop app built on a browser engine
    # carries them, and `segmentation_platform/ukm_db` was TRACKed on a real Mac (15-12-2026).
    "segmentationplatform", "crashpad", "sessionstorage", "blobstorage", "shareddictionary",
    "dawncache", "dawngraphitecache", "dawnwebgpucache", "graphitedawncache", "grshadercache",
    "sharedprotodb", "optimizationguidepredictionmodels", "localextensionsettings",
}

DEV_RUNTIME_SEGS = {
    "runtime", "runtimes", "dxvk", "dxvknvapi", "vkd3d", "dgvoodoo2", "p7zip",
    "innoextract", "ebwebview", "webview2", "subresourcefilter", "unindexedrules",
    "indexedrules", "wasmttsengine", "pkimetadata", "treesitter", "thirdparty",
    "sitepackages", "nodemodules", "include", "bin", "sbin", "libexec", "tools",
    "terminal", "serve", "gamedvr", "d3d12", "d3d11", "src",
    "cmd", "pkg", "dist", "target", "cmake", "imgui", "glfw", "search", "index",
}

NONGAME_APP_SUFFIXES = (
    "updater", "installer", "launcher", "sdk", "installmanager", "helper", "cli", "webview2",
)

EMULATOR_SAVE_PARENTS = {
    "rpcs3", "pcsx2", "duckstation", "shadps4", "vita3k", "ppsspp", "dolphin-emu",
    "cemu", "ryujinx", "yuzu", "eden", "suyu", "citron", "sudachi", "citra-emu",
    "azahar", "xemu", "flycast", "retroarch", "mgba", "melonds", "project64",
}

BACKUP_SUFFIXES_UNBOUNDED = ("backup", "backups", "bak")
BACKUP_SUFFIXES_BOUNDED = ("old",)

UNITY_OR_ENGINE_DIR_EXACT = {
    "managed", "streamingassets", "paks", "binaries", "win64", "win32",
    "linux64", "engine", "content", "il2cpp_data", "monobleedingedge",
}

WRAPPER_CONTAINERS = {
    "gse saves", "goldberg steamemu saves", "goldberg uplayemu saves", "uplayemu",
    "smartsteamemu", "skidrow", "flt", "ali", "codex", "rune", "tenoke", "empress",
    "onlinefix", "cpy_saves", "3dmgame", "rld!", "steamemu",
}

EMULATOR_ROOT_TAILS = {
    ("rpcs3",),
    ("rpcs3", "dev_hdd0"),
    ("rpcs3", "dev_hdd0", "savedata"),
    ("dev_hdd0", "savedata"),
    ("pcsx2",),
    ("duckstation",),
    ("shadps4",),
    ("vita3k",),
    ("vita3k", "ux0", "user"),
    ("ux0", "user"),
    ("ppsspp",),
    ("ppsspp", "memstick", "psp", "savedata"),
    ("dolphin-emu",),
    ("dolphin emulator",),
    ("dolphin-emu", "gc"),
    ("dolphin-emu", "wii"),
    ("dolphin emulator", "gc"),
    ("dolphin emulator", "wii"),
    ("cemu",),
    ("ryujinx",),
    ("ryujinx", "bis"),
    ("ryujinx", "bis", "user", "save"),
    ("yuzu",),
    ("yuzu", "nand"),
    ("yuzu", "nand", "user", "save"),
    ("citra",),
    ("citra-emu",),
    ("citra-emu", "sdmc"),
    ("azahar",),
    ("xemu",),
    ("flycast",),
    ("retroarch",),
    ("mgba",),
    ("melonds",),
    ("project64",),
}

SUSPICIOUS_SLUGS = {
    "settings", "config", "cache", "temp", "tmp", "logs", "log", "data",
    "saved", "save", "saves", "backup", "backups", "wine", "pfx", "drive-c",
    "dev-hdd0", "ux0", "steamemu", "codex", "rune", "tenoke", "gse", "gse-saves",
    "wbasdk", "naninoveldata", "dialogic", "b1", "game", "games", "bin",
    "binaries", "windows", "users", "appdata", "documents", "desktop",
    "downloads", "videos", "music", "pictures", "steam", "common", "defaultcompany",
}

DOCUMENTS_LOCALIZED = {
    "documents", "my documents", "documentos", "dokumente", "documenti",
    "documenten", "dokumenty", "mes documents", "документы", "dokumentumok",
    "dokumenter", "asiakirjat", "belgeler",
}

SAVED_GAMES_LOCALIZED = {
    "saved games", "juegos guardados", "gespeicherte spiele", "parties enregistrées",
    "partite salvate", "opgeslagen spellen", "zapisane gry",
}

MEDIA_FOLDERS = {"desktop", "downloads", "videos", "music", "pictures", "onedrive"}

# File extensions that indicate a template path points to a file rather than a directory
TEMPLATE_FILE_EXTS = {
    "sav", "save", "sl2", "ess", "dsav", "dat", "bin", "profile", "json", "xml",
    "ini", "cfg", "txt", "log", "db", "sqlite", "sqlite3", "zip", "gz", "tar",
    "bak", "old", "vdf", "reg", "plist", "yaml", "yml", "toml", "csv", "lua",
    "sol", "rpgsave", "rvdata", "rvdata2", "rxdata", "rpyc", "persistent",
    "srm", "mcr", "mcd", "ps2", "gci", "raw", "dsv", "eep", "fla", "sra",
    "mpk", "state", "slot", "usr", "plr", "chr", "wld", "map", "world",
    "png", "jpg", "jpeg", "bmp", "webp", "exe", "dll", "pak", "so", "dylib",
}

UUID_RE = re.compile(r"^\{?[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\}?$", re.I)
HEX32_RE = re.compile(r"^[0-9a-f]{16,64}$", re.I)
STEAM64_RE = re.compile(r"^7656119\d{10}$")
DRIVE_RE = re.compile(r"^[a-z]:$", re.I)
PURE_NUM_RE = re.compile(r"^\d{5,}$")


def fnv1a_32(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def normalize_sep_name(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch not in (" ", "_", "-", "."))


def ends_with_backup_suffix(name: str) -> bool:
    lower = name.lower()
    for suf in BACKUP_SUFFIXES_UNBOUNDED:
        if lower.endswith(suf):
            return True
    for suf in BACKUP_SUFFIXES_BOUNDED:
        if lower.endswith(suf):
            head_len = len(name) - len(suf)
            if head_len == 0:
                return True
            prev = name[head_len - 1]
            if prev in (" ", "_", "-", "."):
                return True
            if prev.islower() and name[head_len].isupper():
                return True
    return False


def is_cache_or_neg_dir(name: str) -> bool:
    norm = normalize_sep_name(name)
    if not norm:
        return False
    if norm in NEG_EXACT_VOCAB or name.lower() in NEG_EXACT_VOCAB:
        return True
    if norm.endswith("cache") or norm.endswith("crashdumps") or norm.endswith("crashpad"):
        return True
    return False


def _clean_template_placeholders(raw: str) -> str:
    """Map Ludusavi (`<winAppData>`) and PCGW (`{{p|appdata}}`) placeholders into uniform slash paths."""
    s = raw.strip().replace("\\", "/")
    # Collapse escaped spaces from Ludusavi mac paths like "Application/ Support"
    s = s.replace("Application/ Support", "Application Support")

    # PCGW {{p|...}} placeholders
    def _pcgw_repl(m: re.Match[str]) -> str:
        inner = m.group(1).strip().lower().replace("\\", "/")
        mapping = {
            "appdata": "<appdata>",
            "localappdata": "<localappdata>",
            "userprofile/appdata/locallow": "<locallow>",
            "localappdatalow": "<locallow>",
            "userprofile/documents": "<documents>",
            "documents": "<documents>",
            "savedgames": "<savedgames>",
            "userprofile/saved games": "<savedgames>",
            "userprofile": "<home>",
            "programdata": "<programdata>",
            "allusersprofile": "<programdata>",
            "public": "<public>",
            "steam": "<steam>",
            "steamlibrary": "<steam>",
            "uplay": "<uplay>",
            "ubisoftconnect": "<uplay>",
            "game": "<gamedir>",
            "linuxhome": "<home>",
            "xdgdatahome": "<xdgdata>",
            "xdgconfighome": "<xdgconfig>",
            "osxhome": "<home>",
            "programfiles": "<progfiles>",
            "windir": "<sys>",
            "temp": "<sys>",
            "uid": "<uid>",
            "username": "<user>",
        }
        return mapping.get(inner, f"<{inner}>")

    s = re.sub(r"\{\{\s*p\s*\|\s*([^}]+?)\s*\}\}", _pcgw_repl, s, flags=re.I)

    # Ludusavi <...> placeholders
    ludusavi_map = {
        "<winlocalappdatalow>": "<locallow>",
        "<winlocalappdata>": "<localappdata>",
        "<winappdata>": "<appdata>",
        "<windocuments>": "<documents>",
        "<winsavedgames>": "<savedgames>",
        "<winpublic>": "<public>",
        "<winprogramdata>": "<programdata>",
        "<windir>": "<sys>",
        "<xdgdata>": "<xdgdata>",
        "<xdgconfig>": "<xdgconfig>",
        "<xdgstate>": "<xdgdata>",
        "<home>": "<home>",
        "<base>": "<gamedir>",
        "<root>": "<gamedir>",
        "<game>": "<gamedir>",
        "<storeuserid>": "<uid>",
        "<osusername>": "<user>",
        "<steamid64>": "<uid>",
        "<steamid3>": "<uid>",
    }
    low = s.lower()
    for k, v in ludusavi_map.items():
        if k in low:
            s = re.sub(re.escape(k), v, s, flags=re.I)
            low = s.lower()
    return s


def strip_file_or_glob(segs: List[str]) -> List[str]:
    """Strip trailing wildcard globs or obvious file names so templates match real directories."""
    out = list(segs)
    while out:
        last = out[-1]
        if "*" in last or "?" in last:
            out.pop()
            continue
        low = last.lower()
        if "." in low and not low.startswith("."):
            _, ext = low.rsplit(".", 1)
            if ext in TEMPLATE_FILE_EXTS and len(out) > 1:
                out.pop()
                continue
        break
    return out


@dataclass
class CanonicalPath:
    root_kind: int
    segments: List[str]      # normalized lowercase segments after root
    raw_segments: List[str]  # original-case segments after root (for camelCase backup boundary)
    is_wine_prefix: bool
    canonical_str: str


def canonicalize_path(raw_path: str, strip_template_files: bool = False) -> CanonicalPath:
    """Convert any Windows/Linux/macOS/Proton/Ludusavi/PCGW path into a single canonical form."""
    s = _clean_template_placeholders(raw_path)
    raw_parts = [p for p in s.split("/") if p and p != "."]
    if strip_template_files:
        raw_parts = strip_file_or_glob(raw_parts)
    low_parts = [p.lower() for p in raw_parts]

    is_wine = False
    # Detect Wine / Proton prefixes and strip up to drive_c (unless the path is the prefix root itself)
    if "drive_c" in low_parts:
        is_wine = True
        idx = len(low_parts) - 1 - low_parts[::-1].index("drive_c")
        if idx < len(low_parts) - 1:
            raw_parts = raw_parts[idx + 1:]
            low_parts = low_parts[idx + 1:]
        else:
            return CanonicalPath(ROOT_SYSTEM_TEMP, ["drive_c"], ["drive_c"], True, "<sys>/drive_c")
    elif low_parts and low_parts[-1] in ("pfx", "compatdata", "wine"):
        is_wine = True
    elif "compatdata" in low_parts:
        is_wine = True

    # Strip Windows drive letter (C:, D:, ...)
    if low_parts and DRIVE_RE.match(low_parts[0]):
        raw_parts = raw_parts[1:]
        low_parts = low_parts[1:]

    root_kind = ROOT_UNKNOWN
    rest_raw = raw_parts
    rest_low = low_parts

    # 1. Explicit placeholder root
    if rest_low:
        first = rest_low[0]
        if first == "<locallow>":
            root_kind, rest_raw, rest_low = ROOT_LOCALLOW, rest_raw[1:], rest_low[1:]
        elif first == "<localappdata>":
            root_kind, rest_raw, rest_low = ROOT_LOCALAPPDATA, rest_raw[1:], rest_low[1:]
        elif first == "<appdata>":
            root_kind, rest_raw, rest_low = ROOT_APPDATA, rest_raw[1:], rest_low[1:]
        elif first == "<savedgames>":
            root_kind, rest_raw, rest_low = ROOT_SAVEDGAMES, rest_raw[1:], rest_low[1:]
        elif first == "<mygames>":
            root_kind, rest_raw, rest_low = ROOT_MYGAMES, rest_raw[1:], rest_low[1:]
        elif first == "<documents>":
            if len(rest_low) >= 2 and rest_low[1] == "my games":
                root_kind, rest_raw, rest_low = ROOT_MYGAMES, rest_raw[2:], rest_low[2:]
            else:
                root_kind, rest_raw, rest_low = ROOT_DOCUMENTS, rest_raw[1:], rest_low[1:]
        elif first == "<publicdocs>":
            root_kind, rest_raw, rest_low = ROOT_PUBLICDOCS, rest_raw[1:], rest_low[1:]
        elif first == "<public>":
            if len(rest_low) >= 2 and rest_low[1] in DOCUMENTS_LOCALIZED:
                root_kind, rest_raw, rest_low = ROOT_PUBLICDOCS, rest_raw[2:], rest_low[2:]
            else:
                root_kind, rest_raw, rest_low = ROOT_PUBLICDOCS, rest_raw[1:], rest_low[1:]
        elif first == "<programdata>":
            root_kind, rest_raw, rest_low = ROOT_PROGRAMDATA, rest_raw[1:], rest_low[1:]
        elif first == "<steamcloud>":
            root_kind, rest_raw, rest_low = ROOT_STEAMCLOUD, rest_raw[1:], rest_low[1:]
        elif first == "<gamedir>":
            root_kind, rest_raw, rest_low = ROOT_GAMEDIR, rest_raw[1:], rest_low[1:]
        elif first == "<progfiles>":
            root_kind, rest_raw, rest_low = ROOT_PROGFILES, rest_raw[1:], rest_low[1:]
        elif first == "<xdgdata>":
            root_kind, rest_raw, rest_low = ROOT_XDGDATA, rest_raw[1:], rest_low[1:]
        elif first == "<xdgconfig>":
            root_kind, rest_raw, rest_low = ROOT_XDGCONFIG, rest_raw[1:], rest_low[1:]
        elif first == "<macappsupport>":
            root_kind, rest_raw, rest_low = ROOT_MACAPPSUPPORT, rest_raw[1:], rest_low[1:]
        elif first == "<sys>":
            root_kind, rest_raw, rest_low = ROOT_SYSTEM_TEMP, rest_raw[1:], rest_low[1:]
        elif first == "<media>":
            root_kind, rest_raw, rest_low = ROOT_USER_MEDIA, rest_raw[1:], rest_low[1:]
        elif first == "<emucloud>":
            root_kind, rest_raw, rest_low = ROOT_EMUCLOUD, rest_raw[1:], rest_low[1:]
        elif first == "<other>":
            root_kind, rest_raw, rest_low = ROOT_UNKNOWN, rest_raw[1:], rest_low[1:]
        elif first == "<steam>":
            if len(rest_low) >= 2 and rest_low[1] == "userdata":
                root_kind, rest_raw, rest_low = ROOT_STEAMCLOUD, rest_raw[2:], rest_low[2:]
            elif len(rest_low) >= 3 and rest_low[1] == "steamapps" and rest_low[2] == "common":
                root_kind, rest_raw, rest_low = ROOT_GAMEDIR, rest_raw[3:], rest_low[3:]
            else:
                root_kind, rest_raw, rest_low = ROOT_GAMEDIR, rest_raw[1:], rest_low[1:]
        elif first == "<home>":
            rest_raw, rest_low = rest_raw[1:], rest_low[1:]
            root_kind = ROOT_HOME

    # 2. Real OS paths (Windows Users/<u|Public>/..., Linux /home/<u>/..., macOS /Users/<u>/...)
    if root_kind == ROOT_UNKNOWN and rest_low:
        if rest_low[0] == "windows" or rest_low[0] in ("etc", "usr", "var", "tmp", "proc", "sys"):
            root_kind = ROOT_SYSTEM_TEMP
            rest_raw, rest_low = rest_raw[1:], rest_low[1:]
        elif rest_low[0] in ("program files", "program files (x86)"):
            root_kind = ROOT_PROGFILES
            rest_raw, rest_low = rest_raw[1:], rest_low[1:]
        elif rest_low[0] == "programdata":
            root_kind = ROOT_PROGRAMDATA
            rest_raw, rest_low = rest_raw[1:], rest_low[1:]
        elif rest_low[0] == "users" and len(rest_low) >= 2:
            if rest_low[1] == "public":
                rest_raw, rest_low = rest_raw[2:], rest_low[2:]
                if rest_low and rest_low[0] in DOCUMENTS_LOCALIZED:
                    rest_raw, rest_low = rest_raw[1:], rest_low[1:]
                root_kind = ROOT_PUBLICDOCS
            else:
                rest_raw, rest_low = rest_raw[2:], rest_low[2:]
                root_kind = ROOT_HOME
        elif rest_low[0] == "home" and len(rest_low) >= 2:
            rest_raw, rest_low = rest_raw[2:], rest_low[2:]
            root_kind = ROOT_HOME

    # Refine inside <home> (Windows profile, Linux home, macOS home)
    if root_kind == ROOT_HOME and rest_low:
        # Unwrap OneDrive wrapper if present before Documents/Desktop
        if rest_low[0] == "onedrive" and len(rest_low) >= 2:
            rest_raw, rest_low = rest_raw[1:], rest_low[1:]
        if rest_low[0] == "appdata" and len(rest_low) >= 2:
            tier = rest_low[1]
            if tier == "local":
                root_kind, rest_raw, rest_low = ROOT_LOCALAPPDATA, rest_raw[2:], rest_low[2:]
            elif tier == "roaming":
                root_kind, rest_raw, rest_low = ROOT_APPDATA, rest_raw[2:], rest_low[2:]
            elif tier == "locallow":
                root_kind, rest_raw, rest_low = ROOT_LOCALLOW, rest_raw[2:], rest_low[2:]
        elif rest_low[0] in SAVED_GAMES_LOCALIZED:
            root_kind, rest_raw, rest_low = ROOT_SAVEDGAMES, rest_raw[1:], rest_low[1:]
        elif rest_low[0] in DOCUMENTS_LOCALIZED:
            if len(rest_low) >= 2 and rest_low[1] == "my games":
                root_kind, rest_raw, rest_low = ROOT_MYGAMES, rest_raw[2:], rest_low[2:]
            else:
                root_kind, rest_raw, rest_low = ROOT_DOCUMENTS, rest_raw[1:], rest_low[1:]
        elif rest_low[0] == ".local" and len(rest_low) >= 2 and rest_low[1] == "share":
            root_kind, rest_raw, rest_low = ROOT_XDGDATA, rest_raw[2:], rest_low[2:]
        elif rest_low[0] == ".config":
            root_kind, rest_raw, rest_low = ROOT_XDGCONFIG, rest_raw[1:], rest_low[1:]
        elif (
            rest_low[0] == ".var"
            and len(rest_low) >= 5
            and rest_low[1] == "app"
            and not rest_low[2].startswith(("org.gnome.", "org.kde.", "org.freedesktop."))
            and rest_low[3] in ("data", "config")
        ):
            root_kind = ROOT_XDGDATA if rest_low[3] == "data" else ROOT_XDGCONFIG
            rest_raw, rest_low = rest_raw[4:], rest_low[4:]
        elif rest_low[0] == "library" and len(rest_low) >= 2 and rest_low[1] == "application support":
            root_kind, rest_raw, rest_low = ROOT_MACAPPSUPPORT, rest_raw[2:], rest_low[2:]
        elif (
            rest_low[0] == "library"
            and len(rest_low) >= 6
            and rest_low[1] == "containers"
            and not rest_low[2].startswith("com.apple.")
            and rest_low[3] == "data"
            and rest_low[4] == "library"
            and rest_low[5] == "application support"
        ):
            root_kind, rest_raw, rest_low = ROOT_MACAPPSUPPORT, rest_raw[6:], rest_low[6:]
        elif rest_low[0] == "library" and len(rest_low) >= 2 and rest_low[1] in (
            "caches",
            "saved application state",
            "logs",
            "keychains",
        ):
            root_kind, rest_raw, rest_low = ROOT_SYSTEM_TEMP, rest_raw[1:], rest_low[1:]
        elif rest_low[0] in MEDIA_FOLDERS:
            root_kind = ROOT_USER_MEDIA

    # Detect steamapps/common or steam/userdata anywhere in the remaining path
    for i in range(len(rest_low)):
        if rest_low[i] == "steamapps" and i + 1 < len(rest_low) and rest_low[i + 1] == "common":
            root_kind = ROOT_GAMEDIR
            rest_raw = rest_raw[i + 2:]
            rest_low = rest_low[i + 2:]
            break
        if rest_low[i] == "userdata" and i + 2 < len(rest_low) and (
            rest_low[i + 1].isdigit() or rest_low[i + 1] in ("<uid>", "<numid>", "<steamid>", "<steamid64>", "<steamid3>", "*")
        ):
            root_kind = ROOT_STEAMCLOUD
            rest_raw = rest_raw[i + 1:]
            rest_low = rest_low[i + 1:]
            break

    # Detect Steam-emulator / wrapper per-AppID save folders (`GSE Saves/<appid>/...`, `RUNE/<appid>/...`)
    # and promote them to `<emucloud>/<numid>/...`, while leaving bare wrappers & `wrapper/settings` intact
    # so they stay caught by `is_wrapper_root_canon`.
    if root_kind not in (ROOT_STEAMCLOUD, ROOT_EMUCLOUD):
        for i in range(len(rest_low)):
            if rest_low[i] in WRAPPER_CONTAINERS and i + 1 < len(rest_low):
                nxt = rest_low[i + 1]
                if nxt.isdigit() or nxt in ("<numid>", "<uid>", "*"):
                    root_kind = ROOT_EMUCLOUD
                    rest_raw = rest_raw[i + 1:]
                    rest_low = rest_low[i + 1:]
                    break

    # Normalize dynamic ID segments (<uid>, <guid>, <numid>)
    norm_segs: List[str] = []
    for seg in rest_low:
        if seg in ("<uid>", "<steamid>", "<steamid64>", "<steamid3>", "<storeuserid>", "*"):
            norm_segs.append("<uid>")
        elif STEAM64_RE.match(seg):
            norm_segs.append("<uid>")
        elif UUID_RE.match(seg) or HEX32_RE.match(seg):
            norm_segs.append("<guid>")
        elif PURE_NUM_RE.match(seg):
            norm_segs.append("<numid>")
        elif seg in ("<user>", "<osusername>"):
            norm_segs.append("<user>")
        else:
            norm_segs.append(seg)

    root_tok = ROOT_NAMES[root_kind]
    canonical_str = root_tok + ("/" + "/".join(norm_segs) if norm_segs else "")
    return CanonicalPath(
        root_kind=root_kind,
        segments=norm_segs,
        raw_segments=rest_raw,
        is_wine_prefix=is_wine,
        canonical_str=canonical_str,
    )


def extract_hashed_text_features(cp: CanonicalPath) -> Dict[int, float]:
    """Compute signed, L2-normalized FNV-1a hashed char n-grams + segment tokens.

    Mirrored 1:1 in `rust/src/features.rs`.
    """
    counts: Dict[int, float] = {}

    def _add(token: str, weight: float = 1.0) -> None:
        h = fnv1a_32(token.encode("utf-8"))
        idx = h & (NUM_HASH_BUCKETS - 1)
        sign = 1.0 if ((h >> 13) & 1) == 0 else -1.0
        counts[idx] = counts.get(idx, 0.0) + sign * weight

    root_tok = ROOT_NAMES[cp.root_kind]
    _add(f"R:{root_tok}", 2.0)
    if cp.is_wine_prefix:
        _add("F:wine", 1.0)

    n = len(cp.segments)
    for i, seg in enumerate(cp.segments):
        is_leaf = (i == n - 1)
        is_parent = (i == n - 2)
        _add(f"S:{seg}", 1.5 if is_leaf else 1.0)
        if is_leaf:
            _add(f"L:{seg}", 2.5)
        elif is_parent:
            _add(f"P:{seg}", 1.5)
        # Word-split tokens inside segment
        for w in re.split(r"[^a-z0-9<>]+", seg):
            if len(w) >= 2:
                _add(f"W:{w}", 1.5 if is_leaf else 0.8)
                if is_leaf:
                    _add(f"LW:{w}", 2.0)
        # Char n-grams (3..5) over bounded segment
        bounded = f"^{seg}$"
        blen = len(bounded)
        ng_weight = 1.0 if is_leaf else 0.5
        for ng in (3, 4, 5):
            if blen >= ng:
                for start in range(blen - ng + 1):
                    _add(f"C{ng}:{bounded[start:start + ng]}", ng_weight)

    # Bigrams of consecutive segments (crucial for e.g. `saved/savegames` vs `saved/config`)
    if n >= 1:
        _add(f"B:{root_tok}/{cp.segments[0]}", 1.5)
    for i in range(n - 1):
        _add(f"B:{cp.segments[i]}/{cp.segments[i + 1]}", 2.0 if i == n - 2 else 1.0)

    # L2 normalize
    norm_sq = sum(v * v for v in counts.values())
    if norm_sq > 0.0:
        inv = 1.0 / math.sqrt(norm_sq)
        for k in list(counts.keys()):
            counts[k] *= inv
    return counts


def _slug_tokens(slug: str) -> List[str]:
    return [t for t in re.split(r"[^a-z0-9]+", slug.lower()) if len(t) >= 3]


def _path_tokens(segs: List[str]) -> List[str]:
    out: List[str] = []
    for seg in segs:
        if seg.startswith("<") and seg.endswith(">"):
            continue
        for t in re.split(r"[^a-z0-9]+", seg.lower()):
            if len(t) >= 3:
                out.append(t)
    return out


GENERIC_PATH_SEGS = {
    "saved", "saves", "save", "savegame", "savegames", "savedata", "remote",
    "games", "game", "steam", "local", "roaming", "locallow", "appdata",
    "documents", "mygames", "savedgames", "config", "cache", "backup",
    "backups", "profile", "profiles", "players", "storage", "users", "user",
    "common", "steamapps", "windows", "linux", "macos", "public", "default",
    "data", "files", "slots", "slot", "autosave", "steamcloud", "win64",
}


def slug_path_overlap(slug: Optional[str], segs: List[str], root_kind: int = ROOT_UNKNOWN) -> float:
    if not slug:
        return float("nan")
    # Numeric AppID clouds (Steam Cloud & Steam-emu wrappers) do not contain game titles by design
    if root_kind in (ROOT_STEAMCLOUD, ROOT_EMUCLOUD):
        return float("nan")
    s_concat = normalize_sep_name(slug)
    clean_segs = [normalize_sep_name(s) for s in segs if not (s.startswith("<") and s.endswith(">"))]
    p_concat = " ".join(clean_segs)
    if len(s_concat) >= 4 and s_concat in p_concat:
        return 1.0
    # Reverse substring for acronym/shortened folder names (e.g. `Stalker2` inside `stalker2heartofchornobyl`,
    # `Astro` inside `astroneer`, `FalloutNV` / `Fallout3`, `Offworld` inside `offworldtradingcompany`)
    for seg_n in clean_segs:
        if len(seg_n) >= 5 and seg_n not in GENERIC_PATH_SEGS and seg_n in s_concat:
            return 1.0
    s_toks = set(_slug_tokens(slug))
    if not s_toks:
        return 0.0
    p_toks = set(_path_tokens(segs))
    if not p_toks:
        return 0.0
    hits = 0
    for st in s_toks:
        if st in p_toks or any(st in pt or pt in st for pt in p_toks if len(pt) >= 4):
            hits += 1
    return hits / len(s_toks)


def is_suspicious_slug(slug: Optional[str]) -> float:
    if not slug:
        return float("nan")
    s = slug.strip().lower()
    if len(s) <= 2 or s.isdigit():
        return 1.0
    if s in SUSPICIOUS_SLUGS:
        return 1.0
    return 0.0


LIBRARY_ROOT_NAMES = {
    "games", "juegos", "steamlibrary", "steamapps", "common", "epic games",
    "gog games", "xboxgames", "repacks", "emulators", "roms", "appdata", "users",
    "userdata", "compatdata", "pfx", "drive_c", "wine", ".local", ".var",
}


def is_dangerous_root_canon(cp: CanonicalPath) -> bool:
    if cp.root_kind == ROOT_SYSTEM_TEMP:
        return True
    if not cp.segments:
        return cp.root_kind in (
            ROOT_UNKNOWN, ROOT_LOCALAPPDATA, ROOT_APPDATA, ROOT_LOCALLOW, ROOT_MYGAMES,
            ROOT_DOCUMENTS, ROOT_SAVEDGAMES, ROOT_PUBLICDOCS, ROOT_PROGRAMDATA,
            ROOT_PROGFILES, ROOT_XDGDATA, ROOT_XDGCONFIG, ROOT_MACAPPSUPPORT,
            ROOT_HOME, ROOT_USER_MEDIA, ROOT_GAMEDIR, ROOT_STEAMCLOUD,
        )
    leaf = cp.segments[-1]
    if leaf in ("pfx", "compatdata", "drive_c", "wine", "steamapps", "common"):
        return True
    # Bare `compatdata/<appid>` or `userdata/<uid>`
    if len(cp.segments) >= 2 and cp.segments[-2] == "compatdata":
        return True
    if cp.root_kind == ROOT_STEAMCLOUD and len(cp.segments) <= 1:
        return True
    # Bare drive/top-level library folders (`D:\Games`, `C:\SteamLibrary`, `/home/u/Games`, `/home/u/.var/app`)
    if len(cp.segments) == 1 and leaf in LIBRARY_ROOT_NAMES:
        return True
    if cp.root_kind == ROOT_HOME and cp.segments in (["onedrive"], [".local"], [".var"], [".var", "app"], [".steam"], ["games"]):
        return True
    if cp.root_kind == ROOT_LOCALAPPDATA and len(cp.segments) == 1 and cp.segments[0] in (
        "programs", "packages", "user data", "virtualstore", "temp",
    ):
        return True
    if cp.root_kind == ROOT_APPDATA and (
        (len(cp.segments) == 1 and cp.segments[0] in ("renpy", "godot", "love"))
        or cp.segments == ["godot", "app_userdata"]
    ):
        return True
    if cp.root_kind == ROOT_LOCALLOW and len(cp.segments) == 1 and cp.segments[0] == "defaultcompany":
        return True
    if cp.root_kind == ROOT_XDGDATA and (
        (len(cp.segments) == 1 and cp.segments[0] in ("renpy", "godot", "love"))
        or cp.segments == ["godot", "app_userdata"]
    ):
        return True
    if is_engine_userdata_root(cp):
        return True
    if cp.root_kind == ROOT_USER_MEDIA and len(cp.segments) <= 1:
        return True
    return False


def is_nongame_app_dir(cp: CanonicalPath) -> bool:
    """Detect brand-free structural OS/browser/package/updater non-game directories.

    Commercial app and vendor names live in the training dataset rather than static blacklists.
    """
    if not cp.segments:
        return False
    leaf = cp.segments[-1]
    norm = normalize_sep_name(leaf)
    if not norm:
        return False
    if norm in OS_STRUCTURAL_DIRS:
        if len(cp.segments) <= 2 or cp.root_kind in (ROOT_LOCALAPPDATA, ROOT_APPDATA, ROOT_XDGCONFIG, ROOT_XDGDATA):
            return True
    # Reverse-DNS app identifiers (`dev.hoard.desktop`, `com.freetoken.desktop`, `org.mozilla.firefox`)
    if leaf.startswith(("com.", "dev.", "org.", "net.", "io.")) and leaf.count(".") >= 2:
        return True
    # Scoped npm/electron/dot-tool folders (`@opencode-aidesktop-updater`, `.dartServer`, `.npm`)
    if leaf.startswith("@") or leaf.startswith(".dart") or leaf.startswith(".npm") or leaf.startswith(".cache"):
        return True
    if cp.root_kind in (ROOT_XDGDATA, ROOT_XDGCONFIG, ROOT_LOCALAPPDATA, ROOT_APPDATA):
        if leaf.endswith((".py", ".sh", ".js", ".ts", ".rb", ".pl", ".exe")):
            return True
    if any(norm.endswith(suf) for suf in NONGAME_APP_SUFFIXES) and len(cp.segments) <= 2:
        return True
    # Unambiguous OS/browser/runtime internal directories anywhere in the path.
    for seg in cp.segments:
        sn = normalize_sep_name(seg)
        if sn in NONGAME_ANYWHERE_SEGS or sn.endswith("webview2"):
            return True
    return False


def is_version_segment(seg: str) -> bool:
    """Detect software/runtime version segments like `0.1.75.0`, `v0.9.0`, `v2.14`, `2026.12.11.3`, `18.0_9a4d47ad`."""
    s = seg.strip().lower()
    if not s or len(s) > 24 or " " in s or s.startswith("<"):
        return False
    starts_v = len(s) >= 2 and s[0] == "v" and s[1].isdigit()
    body = s[1:] if starts_v else s
    has_hash_tail = False
    if "_" in body:
        head, tail = body.split("_", 1)
        if len(tail) >= 6 and all(c in "0123456789abcdef" for c in tail):
            body = head
            has_hash_tail = True
        else:
            return False
    parts = body.split(".")
    if len(parts) < 2 or not all(p and p.isdigit() for p in parts):
        return False
    return len(parts) >= 3 or starts_v or has_hash_tail


def is_dev_or_runtime_path(cp: CanonicalPath) -> bool:
    for seg in cp.segments:
        if is_version_segment(seg):
            return True
        if normalize_sep_name(seg) in DEV_RUNTIME_SEGS:
            return True
    return False


def effective_dangerous_zone(cp: CanonicalPath, explicit: float = float("nan")) -> float:
    if not math.isnan(explicit):
        return 1.0 if explicit > 0.5 else 0.0
    if cp.root_kind in (
        ROOT_GAMEDIR, ROOT_PROGFILES, ROOT_DOCUMENTS, ROOT_HOME, ROOT_USER_MEDIA, ROOT_SYSTEM_TEMP,
    ):
        return 1.0
    return 0.0


def is_engine_userdata_root(cp: CanonicalPath) -> bool:
    """The folder an engine keeps every game's user data under (Godot, Ren'Py, LOVE)."""
    if cp.root_kind in (ROOT_APPDATA, ROOT_XDGDATA, ROOT_MACAPPSUPPORT):
        if cp.segments in (["renpy"], ["godot"], ["love"], ["godot", "app_userdata"]):
            return True
    return cp.root_kind == ROOT_HOME and cp.segments in (["library", "renpy"], [".renpy"])


def is_wrapper_root_canon(cp: CanonicalPath) -> bool:
    if not cp.segments:
        return False
    leaf = cp.segments[-1]
    if leaf in WRAPPER_CONTAINERS:
        return True
    if len(cp.segments) >= 2 and cp.segments[-2] in WRAPPER_CONTAINERS and leaf in ("settings", "config", "cache", "logs"):
        return True
    return False


def is_emulator_root_canon(cp: CanonicalPath) -> bool:
    n = len(cp.segments)
    for tail in EMULATOR_ROOT_TAILS:
        k = len(tail)
        if n >= k and tuple(cp.segments[n - k:]) == tail:
            return True
    return False


# ---- feature layout

ROUTE_FEATURE_NAMES = [
    "p_text",
    "root_kind",
    "is_wine_prefix",
    "os_kind",
    "depth",
    "path_len",
    "leaf_len",
    "leaf_is_id",
    "has_id_in_path",
    "leaf_save_exact",
    "leaf_save_sub",
    "any_save_seg",
    "leaf_neg_exact",
    "any_neg_seg",
    "leaf_backup_suffix",
    "any_backup_seg",
    "leaf_is_unreal_saved",
    "leaf_is_engine_dir",
    "is_wrapper_root",
    "is_emulator_root",
    "is_dangerous_root",
    "slug_path_overlap",
    "slug_len",
    "slug_is_suspicious",
    "catalog_confidence",
    "is_catalog_exact",
    "source_kind",
    "num_candidates",
    "candidate_rank",
    "is_nongame_app_dir",
    "in_dangerous_zone",
    "is_dev_or_runtime_seg",
]

DISK_FEATURE_NAMES = [
    "disk_exists",
    "disk_is_empty",
    "disk_log_files",
    "disk_log_subdirs",
    "disk_log_total_bytes",
    "disk_log_median_bytes",
    "disk_strong_ext_ratio",
    "disk_has_strong_rotating",
    "disk_weak_ext_ratio",
    "disk_noisy_only",
    "disk_images_only",
    "disk_has_payload_or_install",
    "disk_newest_age_days",
    "disk_unreal_saved_no_savegames",
    "disk_has_better_sibling",
    "correlation_hits",
    "disk_has_save_subdir",
    "disk_top_files_zero",
    "disk_peek_signal",
    "disk_dev_code_ratio",
]

FULL_FEATURE_NAMES = ["p_route"] + ROUTE_FEATURE_NAMES[1:] + DISK_FEATURE_NAMES


def extract_route_tabular_features(
    cp: CanonicalPath,
    p_text: float,
    os_kind: int = OS_UNKNOWN,
    slug: Optional[str] = None,
    catalog_confidence: float = float("nan"),
    is_catalog_exact: float = float("nan"),
    source_kind: float = float("nan"),
    num_candidates: float = float("nan"),
    candidate_rank: float = float("nan"),
    in_dangerous_zone: float = float("nan"),
) -> List[float]:
    segs = cp.segments
    raw_segs = cp.raw_segments
    leaf = segs[-1] if segs else ""
    raw_leaf = raw_segs[-1] if raw_segs else ""

    leaf_norm = normalize_sep_name(leaf)
    leaf_is_id = 1.0 if leaf in ("<uid>", "<guid>", "<numid>") else 0.0
    has_id_in_path = 1.0 if any(s in ("<uid>", "<guid>", "<numid>") for s in segs) else 0.0

    leaf_save_exact = 1.0 if (leaf in SAVE_EXACT_VOCAB or leaf_norm in SAVE_EXACT_VOCAB) else 0.0
    leaf_save_sub = 1.0 if any(tok in leaf_norm for tok in SAVE_SUB_TOKENS) else 0.0
    any_save_seg = 1.0 if any(
        (s in SAVE_EXACT_VOCAB or any(tok in normalize_sep_name(s) for tok in SAVE_SUB_TOKENS))
        for s in segs
    ) else 0.0

    leaf_neg_exact = 1.0 if is_cache_or_neg_dir(leaf) else 0.0
    any_neg_seg = 1.0 if any(is_cache_or_neg_dir(s) for s in segs) else 0.0

    leaf_backup_suffix = 1.0 if (raw_leaf and ends_with_backup_suffix(raw_leaf)) else 0.0
    any_backup_seg = 1.0 if any(ends_with_backup_suffix(rs) for rs in raw_segs) else 0.0

    leaf_is_unreal_saved = 1.0 if leaf == "saved" else 0.0
    leaf_is_engine_dir = 1.0 if (leaf.endswith("_data") or leaf in UNITY_OR_ENGINE_DIR_EXACT) else 0.0

    wrap = 1.0 if is_wrapper_root_canon(cp) else 0.0
    emu = 1.0 if is_emulator_root_canon(cp) else 0.0
    danger = 1.0 if is_dangerous_root_canon(cp) else 0.0
    nongame = 1.0 if is_nongame_app_dir(cp) else 0.0
    danger_zone = effective_dangerous_zone(cp, in_dangerous_zone)
    dev_rt = 1.0 if is_dev_or_runtime_path(cp) else 0.0

    overlap = slug_path_overlap(slug, segs, cp.root_kind)
    s_len = float(len(slug)) if slug else float("nan")
    s_susp = is_suspicious_slug(slug)

    return [
        float(p_text),
        float(cp.root_kind),
        1.0 if cp.is_wine_prefix else 0.0,
        float(os_kind),
        float(len(segs)),
        float(len(cp.canonical_str)),
        float(len(leaf)),
        leaf_is_id,
        has_id_in_path,
        leaf_save_exact,
        leaf_save_sub,
        any_save_seg,
        leaf_neg_exact,
        any_neg_seg,
        leaf_backup_suffix,
        any_backup_seg,
        leaf_is_unreal_saved,
        leaf_is_engine_dir,
        wrap,
        emu,
        danger,
        overlap,
        s_len,
        s_susp,
        float(catalog_confidence),
        float(is_catalog_exact),
        float(source_kind),
        float(num_candidates),
        float(candidate_rank),
        nongame,
        danger_zone,
        dev_rt,
    ]
