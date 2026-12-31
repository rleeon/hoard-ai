"""The rules a saves model carries besides its weights, and the number that dates it.

A Hoard passes over what it does not understand, so that a model for a newer one still runs
there. That also means a slip in a rule goes unnoticed on every machine: here it is an error.

    rules.py show MODEL.bin
    rules.py put MODEL.bin rules.json OUT.bin --build 202701151

`put` takes a trained model and changes only what it is told: the rules and the build.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from channel import check_build
from model_file import MAX_BYTES, SavesModel

# ---- the words Hoard knows, from 2.0.1 on (`ai_triage/rules.rs`)
MARKS = {"sure": (0.9, 1.0), "ask": (0.25, 1.0), "faint": (0.02, 1.0)}
LIMITS = {
    "visits": (1_000, 20_000),
    "listed": (1_000, 20_000),
    "games": (500, 10_000),
    "top": (87, 2_000),
    "deep": (24, 1_000),
}
OFF = {
    "dated_copy",
    "install_data",
    "kept_by_the_store",
    "peek_game_identity",
    "peek_negative_content",
    "save_among_game_files",
    "save_words_only",
    "steams_own",
    "unity_game",
}
SYSTEMS = {"windows", "linux", "macos"}
HOLDS = {"saves", "one_game", "listed", "games", "known_games", "prefixes"}
ROOTS = {
    "<other>", "<localappdata>", "<appdata>", "<locallow>", "<mygames>", "<documents>",
    "<savedgames>", "<publicdocs>", "<programdata>", "<steamcloud>", "<gamedir>", "<progfiles>",
    "<xdgdata>", "<xdgconfig>", "<macappsupport>", "<home>", "<sys>", "<media>", "<emucloud>",
}  # fmt: skip
STARTS = {
    "<home>", "<drive>", "<steam>", "<appdata>", "<localappdata>", "<locallow>", "<documents>",
    "<savedgames>", "<programdata>", "<progfiles>",
}  # fmt: skip


class BadRules(ValueError):
    pass


def _only(what: str, given, known) -> None:
    odd = sorted(set(given) - set(known))
    if odd:
        raise BadRules(f"{what}: {', '.join(odd)} is not a word Hoard knows")


def _split(text: str) -> Tuple[str, List[str]]:
    m = re.fullmatch(r"(<[a-z]+>)(?:/(.*))?", text.replace("\\", "/"))
    if not m:
        raise BadRules(f"{text}: it has to start at a root, like <home>/")
    return m[1], [s for s in (m[2] or "").split("/") if s]


def _says_something(step: str) -> bool:
    return bool(step.strip("*?"))


def check(rules: Dict) -> None:
    _only("the rules", rules, ("marks", "limits", "places", "skip", "ask", "off"))
    for part, known in (("marks", MARKS), ("limits", LIMITS)):
        _only(part, rules.get(part, {}), known)
        for name, v in rules.get(part, {}).items():
            low, high = known[name]
            if not low <= v <= high:
                raise BadRules(f"{part}.{name} is {v}, and Hoard holds it between {low} and {high}")
    for place in rules.get("places", []):
        _only("a place", place, ("at", "os", "holds", "called"))
        root, steps = _split(place["at"])
        _only(place["at"], [root], STARTS)
        _only(place["at"], place.get("os", []), SYSTEMS)
        _only(place["at"], [place.get("holds", "saves")], HOLDS)
        _only(place["at"], [place["called"]] if "called" in place else [], ROOTS)
        if "called" in place and place.get("holds") == "one_game":
            raise BadRules(f"{place['at']}: `called` names what is around the saves of many games")
        if any(s in (".", "..", "**") for s in steps) or (steps and not _says_something(steps[0])):
            raise BadRules(f"{place['at']}: a whole root by another name")
    for part in ("skip", "ask"):
        for text in rules.get(part, []):
            root, steps = _split(text)
            _only(text, [root], ROOTS | {"<any>"})
            if not any(_says_something(s) for s in steps):
                raise BadRules(f"{text}: everything under a root")
    _only("off", rules.get("off", []), OFF)


def pack(rules: Dict) -> bytes:
    check(rules)
    return json.dumps(rules, separators=(",", ":"), ensure_ascii=False).encode()


# ---- the file

def put(raw: bytes, rules: Dict, build: int) -> bytes:
    model = SavesModel(raw)
    if model.format != 3:
        raise SystemExit("only a format 3 saves model carries rules")
    kept = [(n, b) for n, b in model.sections if n != b"RULE"]
    if rules:
        kept.append((b"RULE", pack(rules)))
    out = bytearray(raw[: model.weights_end])
    struct.pack_into("<I", out, 12, build)
    for name, body in kept:
        out += name + struct.pack("<I", len(body)) + body
    if len(out) > MAX_BYTES:
        raise SystemExit(f"{len(out) - MAX_BYTES} bytes over the {MAX_BYTES} a Hoard takes")
    return bytes(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show")
    s.add_argument("model", type=Path)
    p = sub.add_parser("put")
    p.add_argument("model", type=Path)
    p.add_argument("rules", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--build", type=int, required=True)
    args = ap.parse_args()
    raw = args.model.read_bytes()
    if args.cmd == "show":
        model = SavesModel(raw)
        for name, body in model.sections:
            print(name.decode("latin-1"), json.dumps(json.loads(body), indent=2) if name == b"RULE" else len(body))
        print(f"schema {model.schema}, build {model.build}, {MAX_BYTES - len(raw)} bytes left")
        return
    check_build(args.build, datetime.now())
    try:
        out = put(raw, json.loads(args.rules.read_text()), args.build)
    except BadRules as e:
        raise SystemExit(str(e))
    args.out.write_bytes(out)
    print(f"{args.out}: {len(out)} bytes, {MAX_BYTES - len(out)} left")


if __name__ == "__main__":
    main()
