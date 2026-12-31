#!/usr/bin/env python3
"""Builds and edits channel/channel.json, the signed file Hoard reads to know how
often to check, what mode each model runs in and which model builds to hold.

  channel.py models <tag> <out_dir> <model.bin>...
      Copies each model to its release name (<kind>-s<schema>-b<build>.bin) in
      out_dir and prints the channel entries for them, sha256 included.
  channel.py set <channel.json> [--every MIN] [--saves-mode off|judge|detector]
                 [--percent 0-100|all] [--process on|off] [--compress on|off]
                 [--models entries.json [--back]]
      Edits the channel in place. Entries replace the ones of the same schema and
      keep the others, so Hoards built for an older schema keep their model. One
      older than what the channel holds is refused unless it is on purpose: --back.
"""
import argparse
import hashlib
import json
import shutil
import struct
import sys
from datetime import datetime, timedelta
from pathlib import Path

KINDS = {b"HTRG": "saves", b"HPRC": "process", b"HCMP": "compress"}
FORMAT = 1


def check_build(build: int, now: datetime):
    """A build is a date and the turn of that day, 202612302, so the later one is the
    larger number. One with a digit too many would be newer than every model to come, and
    no Hoard would leave it."""
    try:
        day = datetime.strptime(str(build)[:8], "%Y%m%d") if len(str(build)) == 9 else None
    except ValueError:
        day = None
    # A day of grace: whoever builds it and the machine that checks can be on other dates.
    if day is None or not datetime(2026, 1, 1) <= day <= now + timedelta(days=1):
        raise SystemExit(f"build {build} is not a date and a turn, like {now:%Y%m%d}1")


def check_step(kind: str, held, new, back: bool):
    """`held` is what the channel has for that schema."""
    if new["build"] == held["build"] and new["sha256"] != held["sha256"]:
        raise SystemExit(f"{kind}: build {new['build']} is already out with other bytes; give it the next number")
    if new["build"] < held["build"] and not back:
        raise SystemExit(f"{kind}: build {new['build']} is older than {held['build']}; --back if that is what you want")


def header(raw: bytes):
    magic = raw[:4]
    if magic not in KINDS or len(raw) < 16:
        raise SystemExit(f"not a Hoard model (magic {magic!r})")
    _fmt, schema, build = struct.unpack_from("<III", raw, 4)
    return KINDS[magic], schema, build


def cmd_models(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    entries = {"saves": [], "process": [], "compress": []}
    for p in args.bins:
        raw = Path(p).read_bytes()
        kind, schema, build = header(raw)
        check_build(build, datetime.now())
        if any(m["schema"] == schema for m in entries[kind]):
            raise SystemExit(f"two {kind} models of schema {schema}: a Hoard would not know which")
        name = f"{kind}-s{schema}-b{build}.bin"
        shutil.copyfile(p, out / name)
        entries[kind].append({
            "schema": schema,
            "build": build,
            "tag": args.tag,
            "file": name,
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
    json.dump(entries, sys.stdout, indent=2)
    print()


def cmd_set(args):
    path = Path(args.channel)
    ch = json.loads(path.read_text()) if path.exists() else {}
    ch["format"] = FORMAT
    ch.setdefault("saves", {"mode": "judge", "models": []})
    ch.setdefault("process", {"enabled": True, "models": []})
    ch.setdefault("compress", {"enabled": True, "models": []})
    if args.every is not None:
        if not 15 <= args.every <= 7 * 24 * 60:
            raise SystemExit("--every is in minutes, between 15 and 10080")
        ch["check_every_minutes"] = args.every
    if args.saves_mode:
        ch["saves"]["mode"] = args.saves_mode
    if args.percent is not None:
        if args.percent == "all":
            ch["saves"].pop("percent", None)
        else:
            pct = int(args.percent)
            if not 0 <= pct <= 100:
                raise SystemExit("--percent is 0-100 or all")
            ch["saves"]["percent"] = pct
    if args.process:
        ch["process"]["enabled"] = args.process == "on"
    if args.compress:
        ch["compress"]["enabled"] = args.compress == "on"
    if args.models:
        new = json.loads(Path(args.models).read_text())
        for kind in ("saves", "process", "compress"):
            for m in new.get(kind, []):
                check_build(m["build"], datetime.now())
                for held in ch[kind].get("models", []):
                    if held["schema"] == m["schema"]:
                        check_step(kind, held, m, args.back)
                kept = [o for o in ch[kind].get("models", []) if o["schema"] != m["schema"]]
                ch[kind]["models"] = sorted(kept + [m], key=lambda o: o["schema"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ch, indent=2) + "\n")
    print(path.read_text())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("models")
    m.add_argument("tag")
    m.add_argument("out_dir")
    m.add_argument("bins", nargs="+")
    m.set_defaults(func=cmd_models)
    s = sub.add_parser("set")
    s.add_argument("channel")
    s.add_argument("--every", type=int)
    s.add_argument("--saves-mode", choices=["off", "judge", "detector"])
    s.add_argument("--percent")
    s.add_argument("--process", choices=["on", "off"])
    s.add_argument("--compress", choices=["on", "off"])
    s.add_argument("--models")
    s.add_argument("--back", action="store_true")
    s.set_defaults(func=cmd_set)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
