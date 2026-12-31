"""Write again what `parity_fixtures.json` expects, for a model that was retrained.

    refresh_fixtures.py MODEL.bin parity_fixtures.json

The folders stay the same. For a model that reads file names, two of every three get a
made-up list of files, so the layer and the head behind it are checked together.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from model_file import SavesModel

STEMS = ["save", "slot", "world", "profile", "Player", "config", "autosave", "options", "crash", "セーブ", "data_backup"]
ENDINGS = [".sav", ".dat", ".json", "", ".log", ".ini", ".save", ".png", ".bak", ".db"]
ABOVE = ["", "", "slot_1/", "76561198000000001/", "Saves/", "94f078e7d8354e7a/logs/"]


def made_up(i: int):
    pick = lambda pool, k: pool[(i * 7 + k * 5 + i * k) % len(pool)]
    return [
        [f"{pick(ABOVE, k)}{pick(STEMS, k)}{(i * k) % 13 or ''}{pick(ENDINGS, k + i)}", (i * 7919 + k * 104729) % 3_000_000 * (k % 4 > 0)]
        for k in range(1 + i % 9)
    ]


def main() -> None:
    model, path = SavesModel(Path(sys.argv[1]).read_bytes()), Path(sys.argv[2])
    out = []
    for i, fixture in enumerate(json.loads(path.read_text())):
        fixture.pop("files", None)
        if model.names is not None and i % 3:
            fixture["files"] = made_up(i)
        out.append({**fixture, **model.judge(fixture)})
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"{path}: {len(out)} folders for build {model.build}")


if __name__ == "__main__":
    main()
