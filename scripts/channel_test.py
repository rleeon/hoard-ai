#!/usr/bin/env python3
"""What must never reach the channel: a build that is not a date, one that goes back
without meaning to, two models for the same Hoards, a rule nobody would read."""
import json
import os
import struct
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "saves")]

import channel

PASSED = 0


def ok(what: str, cond: bool, detail: str = "") -> None:
    global PASSED
    if not cond:
        raise SystemExit(f"[FAIL] {what} {detail}")
    PASSED += 1


def run(script: str, *args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], capture_output=True, text=True)


def refused(what: str, r: subprocess.CompletedProcess, words: str) -> None:
    ok(what, r.returncode != 0 and words in r.stderr, r.stdout + r.stderr)


def model(schema: int, build: int, more: bytes = b"") -> bytes:
    return b"HTRG" + struct.pack("<III", 3, schema, build) + more


def builds() -> None:
    now = datetime(2026, 12, 31)
    for good in (202612301, 202612319, 202701011, 202601010):
        channel.check_build(good, now)
    for bad in (2026123010, 20261230, 202613011, 202612321, 202701021, 202512311, 0, 4294967295):
        try:
            channel.check_build(bad, now)
        except SystemExit:
            ok("bad build", True)
        else:
            ok("bad build", False, str(bad))


def channel_file(tmp: Path) -> None:
    def entries(*models) -> Path:
        paths = []
        for i, raw in enumerate(models):
            paths.append(tmp / f"m{i}.bin")
            paths[-1].write_bytes(raw)
        r = run("scripts/channel.py", "models", "vtest", tmp / "out", *paths)
        (tmp / "entries.json").write_text(r.stdout)
        return r

    ch = tmp / "channel.json"
    put = lambda *more: run("scripts/channel.py", "set", ch, "--models", tmp / "entries.json", *more)
    held = lambda: [(m["schema"], m["build"]) for m in json.loads(ch.read_text())["saves"]["models"]]

    entries(model(4, 202612301), model(5, 202612302))
    ok("first", put().returncode == 0)
    ok("both", held() == [(4, 202612301), (5, 202612302)])
    # A new one for some Hoards leaves the others with theirs.
    entries(model(5, 202612311))
    ok("newer", put().returncode == 0)
    ok("the other stays", held() == [(4, 202612301), (5, 202612311)])
    ok("again", put().returncode == 0)
    before = ch.read_bytes()
    entries(model(5, 202612311, b"other"))
    refused("same number, other bytes", put(), "already out")
    entries(model(5, 202612302))
    refused("older", put(), "older than")
    ok("a refusal writes nothing", ch.read_bytes() == before)
    ok("back on purpose", put("--back").returncode == 0)
    ok("went back", held() == [(4, 202612301), (5, 202612302)])
    refused("two for one schema", entries(model(5, 202612301), model(5, 202612302)), "would not know which")
    refused("a digit too many", entries(model(5, 2026123010)), "is not a date")


def rules_in_a_model(tmp: Path) -> None:
    import rules
    from model_file import SavesModel

    source = ROOT / "models/hoard_triage.bin"
    raw = source.read_bytes()
    plain = SavesModel(raw)
    said = {
        "marks": {"ask": 0.4},
        "places": [{"at": "<home>/Juegos/*/partidas", "os": ["linux"]}, {"at": "<drive>/Giochi", "holds": "games"}],
        "skip": ["<appdata>/SomeLauncher/logs/**"],
        "ask": ["<any>/Some Studio/*/Profiles"],
        "off": ["dated_copy"],
    }
    put = lambda r, build=202612311: rules.put(raw, r, build)
    got = SavesModel(put(said))
    ok("only what it is told", got.build == 202612311 and [n for n, _ in got.sections] == [b"RULE"])
    ok("same weights", put({}, plain.build)[: plain.weights_end] == raw[: plain.weights_end])
    ok("read back", json.loads(got.sections[0][1]) == said)
    again = SavesModel(rules.put(put(said), {"marks": {"ask": 0.45}}, 202612312))
    ok("replaced, not piled up", [json.loads(b) for _, b in again.sections] == [{"marks": {"ask": 0.45}}])
    for what, bad in {
        "unknown part": {"place": []},
        "unknown mark": {"marks": {"asks": 0.4}},
        "mark out of bounds": {"marks": {"ask": 0.1}},
        "unknown word in a place": {"places": [{"at": "<home>/x", "hold": "games"}]},
        "unknown kind of place": {"places": [{"at": "<home>/x", "holds": "stuff"}]},
        "a name for one game": {"places": [{"at": "<home>/x", "holds": "one_game", "called": "<appdata>"}]},
        "unknown system": {"places": [{"at": "<home>/x", "os": ["win"]}]},
        "no root": {"places": [{"at": "/home/x"}]},
        "root with no place to start": {"places": [{"at": "<gamedir>/x"}]},
        "whole home": {"places": [{"at": "<home>/*"}]},
        "climbs": {"places": [{"at": "<home>/a/../.."}]},
        "skips a root": {"skip": ["<appdata>/**"]},
        "guard that stays": {"off": ["dangerous_root"]},
    }.items():
        try:
            put(bad)
        except rules.BadRules:
            ok(what, True)
        else:
            ok(what, False)
    try:
        put({"skip": [f"<appdata>/Launcher {i}/logs" for i in range(40)]})
    except SystemExit as e:
        ok("too big", "over the" in str(e))
    else:
        ok("too big", False)
    # What this tool writes, the Rust reader takes.
    written = tmp / "ruled.bin"
    written.write_bytes(put(said))
    tool = Path(os.environ.get("HOARD_TRIAGE_BIN", ROOT / "rust/target/release/hoard-triage"))
    r = subprocess.run([tool, "parity", ROOT / "models/parity_fixtures.json", "--model", written], capture_output=True, text=True)
    ok("rust reads it, same scores", "PARITY OK" in r.stdout, r.stdout + r.stderr)


def main() -> None:
    with tempfile.TemporaryDirectory() as t:
        builds()
        channel_file(Path(t))
        rules_in_a_model(Path(t))
    print(f"OK: {PASSED} publishing checks")


if __name__ == "__main__":
    main()
