"""Did this program write this folder? What the writer head reads of a pair.

Mirrored 1:1 by `ai/writer/features.rs` in Hoard: only the program's path, its
catalogue title when there is one, and the folder's path. No file is opened.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Set

from saves.features import canonicalize_path

FEATURE_NAMES = [
    "dice", "lcs_rel", "lcs_len", "cover_dir", "cover_prog", "acronym", "numbers",
    "rel_exe", "rel_folder", "rel_title", "agree", "n_segs",
]

# Folders every install or save path has; they say nothing of which game it is.
GENERIC = {
    "saved", "saves", "save", "savegame", "savegames", "savedata", "remote", "games",
    "game", "steam", "local", "roaming", "locallow", "appdata", "documents", "mygames",
    "savedgames", "config", "cache", "backup", "backups", "profile", "profiles",
    "players", "storage", "users", "user", "common", "steamapps", "steamlibrary",
    "windows", "linux", "macos", "public", "default", "data", "files", "slots", "slot",
    "autosave", "steamcloud", "win64", "win32", "x64", "x86", "bin", "bin64", "binaries",
    "programfiles", "programfilesx86", "goggames", "epicgames", "gog", "epic",
    "downloads", "desktop", "home", "drivec", "launcher", "build", "release", "retail",
    "content", "resources", "app", "opt", "usr", "mnt", "media", "run", "library",
    "applicationsupport", "packages", "localcache", "systemappdata", "wgs", "settings",
}
# Pieces of an executable's name that describe the build.
BUILD = {
    "win64", "win32", "winx64", "x64", "x86", "64", "32", "64bit", "32bit", "shipping",
    "linux", "dx11", "dx12", "dx9", "vulkan", "release", "retail", "final", "client",
}
FILLER = {
    "the", "of", "and", "a", "an", "to", "in", "edition", "game", "launcher", "demo",
    "deluxe", "definitive", "remastered", "complete", "goty", "hd", "year", "version",
}
ROMAN = {
    "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6", "vii": "7", "viii": "8",
    "ix": "9", "xi": "11", "xii": "12", "xiii": "13",
}
EXE_EXT = (".exe", ".x86_64", ".x86", ".x64", ".sh", ".appimage", ".bin")


def squash(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalnum())


def words(s: str) -> List[str]:
    """`SpaceEngineers2` -> space, engineers, 2."""
    out: List[str] = []
    cur = ""
    n = len(s)
    for i, c in enumerate(s):
        if not c.isalnum():
            if cur:
                out.append(cur.lower())
            cur = ""
            continue
        if cur:
            p = s[i - 1]
            low_next = i + 1 < n and s[i + 1].islower()
            if (
                (c.isupper() and (p.islower() or ((p.isupper() or p.isdigit()) and low_next)))
                or (c.isdigit() and p.islower())
                or (c.isalpha() and p.isdigit() and not c.isupper())
            ):
                out.append(cur.lower())
                cur = ""
        cur += c
    if cur:
        out.append(cur.lower())
    return out


def numbers(ws: Sequence[str]) -> Set[str]:
    out: Set[str] = set()
    for w in ws:
        if w in ROMAN:
            out.add(ROMAN[w])
        elif w.isascii() and w.isdigit() and len(w) <= 4:
            out.add(w.lstrip("0") or "0")
    return out


def grams(s: str) -> Set[str]:
    return {s[i : i + 3] for i in range(len(s) - 2)}


def common_run(a: str, b: str) -> int:
    best = 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def exe_stem(file: str) -> str:
    low = file.lower()
    for ext in EXE_EXT:
        if low.endswith(ext):
            file = file[: len(file) - len(ext)]
            break
    parts = [p for p in re.split(r"[-_ .]+", file) if p]
    kept = [p for p in parts if p.lower() not in BUILD]
    return " ".join(kept or parts)


def program_ids(exe: str) -> List[str]:
    """The executable's name first, then up to three folders above it, nearest first."""
    parts = [p for p in re.split(r"[\\/]+", exe) if p]
    if not parts:
        return []
    out = [exe_stem(parts[-1])]
    for i in range(len(parts) - 2, -1, -1):
        p = parts[i]
        if len(out) == 4:
            break
        k = squash(p)
        owner = i > 0 and parts[i - 1].lower() in ("users", "home")
        if len(k) < 2 or k in GENERIC or p.endswith(":") or owner or k.isdigit():
            continue
        out.append(p)
    return out


def folder_segments(folder: str) -> List[str]:
    out = []
    for s in canonicalize_path(folder).raw_segments:
        k = squash(s)
        if s.startswith("<") or not k or k in GENERIC or (k.isdigit() and len(k) >= 5):
            continue
        out.append(s)
    return out


def compare(pid: str, seg: str) -> List[float]:
    a, b = squash(pid), squash(seg)
    aw, bw = words(pid), words(seg)
    sig = [w for w in aw if w not in FILLER]
    ga, gb = grams(a), grams(b)
    dice = 2.0 * len(ga & gb) / max(1, len(ga) + len(gb))
    run = common_run(a, b)
    short = min(len(a), len(b))
    rel = run / short if short >= 3 else 0.0
    cover_dir = sum(1 for w in bw if w in aw or (len(w) >= 4 and w in a)) / max(1, len(bw))
    cover_prog = sum(1 for w in sig if w in bw or (len(w) >= 4 and w in b)) / max(1, len(sig))
    acronym = 0.0
    for ws in (aw, sig):
        ini = "".join(w if w.isdigit() else w[0] for w in ws)
        if len(ini) >= 2 and len(b) >= 2 and (
            b == ini
            or (len(b) >= 3 and ini.startswith(b))
            or (len(ini) >= 3 and b.startswith(ini))
        ):
            acronym = 1.0
    na, nb = numbers(aw), numbers(bw)
    if not na and not nb:
        num = 0.0
    elif na == nb:
        num = 1.0
    elif na and nb:
        num = -1.0
    else:
        num = -0.5
    return [dice, rel, float(min(run, 20)), cover_dir, cover_prog, acronym, num]


def rank(c: Sequence[float]) -> float:
    return c[0] + c[1] + c[5] + 0.25 * c[6] + 0.01 * c[2]


def pair_features(exe: str, title: Optional[str], folder: str) -> List[float]:
    segs = folder_segments(folder)
    ids = program_ids(exe)
    best = [0.0] * 7
    top = float("-inf")
    rel = [0.0, 0.0, float("nan")]
    agree = 0
    named = [(0 if i == 0 else 1, p) for i, p in enumerate(ids)]
    if title:
        named.append((2, title))
        rel[2] = 0.0
    for kind, pid in named:
        near = 0.0
        for s in segs:
            c = compare(pid, s)
            near = max(near, c[1], c[5])
            if rank(c) > top:
                top, best = rank(c), c
        rel[kind] = max(rel[kind], near)
        agree += near >= 0.8
    return best + rel + [float(agree), float(min(len(segs), 6))]
