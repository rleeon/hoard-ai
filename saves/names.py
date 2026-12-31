"""What the names of a folder's files say about it, as pieces for a linear layer.

Kept in lockstep with `rust/src/names.rs` and with Hoard's own copy: a piece hashed one
place off is a model reading words it never learned.
"""
from __future__ import annotations

import collections
import math
import re
import zlib
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix

# Places the pieces are hashed into. A layer may hold fewer weights and fold them.
PLACES = 1 << 15

_LONG_ID = re.compile(r"[0-9a-f]{8,}")
_NUMBER = re.compile(r"\d+")
_WORD = re.compile(r"[a-z]+|#+")

File = Sequence  # (path below the folder, size, ...); a folder ends in "/"


def shape(path: str) -> str:
    """Lower case, with every number and every long id turned into `#`."""
    low = path.lower().replace("<steamid>", "#").replace("<user>", "u")
    return _NUMBER.sub("#", _LONG_ID.sub("#", low))


def pieces(path: str, size: float) -> List[str]:
    """The pieces one file gives: extension, words, runs of four letters, folders above, size."""
    folder, _, name = shape(path).rpartition("/")
    stem, dot, ext = name.rpartition(".")
    stem, ext = stem or ext, ext[:8] if dot else "-"
    words = _WORD.findall(stem)
    # How deep the file sits tells the save's folder from the one that holds it.
    level = f"l{min(path.count('/'), 2)}"
    letters = "^" + re.sub(r"[^a-z#]", "_", stem)[:20] + "$"
    step = 0 if size < 1 else int(math.log2(size) // 2)
    return [
        f"e:{ext}",
        f"n:{name[:24]}",
        *(f"w:{w}" for w in words[:5]),
        *(f"x:{ext}:{w}" for w in words[:3]),
        *(f"g:{letters[i:i + 4]}" for i in range(len(letters) - 3)),
        *(f"d:{d}" for d in folder.split("/")[-2:] if d),
        f"{level}:{ext}",
        level,
        *(f"{level}:{w}" for w in words[:2]),
        f"s:{step}",
        f"z:{ext}:{step}",
    ]


def bag(files: Iterable[File]) -> Dict[int, float]:
    """Place of each piece -> root of the share of the files that carry it."""
    real = [(f[0], f[1]) for f in files if not f[0].endswith("/")]
    count: collections.Counter = collections.Counter()
    # Counted by place, not by word: two words in one place are one word to the app too.
    for path, size in real:
        count.update({zlib.crc32(p.encode()) % PLACES for p in pieces(path, size)})
    return {place: math.sqrt(k / len(real)) for place, k in count.items()}


def table(folders: Iterable[Iterable[File]], places: int) -> csr_matrix:
    """One row per folder, folded into `places` columns."""
    at: List[int] = []
    share: List[float] = []
    ends = [0]
    for files in folders:
        # In the order they were met: the sums are of 32 bits, and another order is another
        # last digit and another model, as good but not the one that was examined.
        for place, part in bag(files).items():
            at.append(place % places)
            share.append(part)
        ends.append(len(at))
    return csr_matrix(
        (np.array(share, np.float32), np.array(at), np.array(ends)),
        shape=(len(ends) - 1, places),
    )


def quantise(weights: np.ndarray) -> Tuple[np.ndarray, float]:
    """One byte per weight. The scale leaves the few largest out, so the rest keep detail."""
    scale = float(np.quantile(np.abs(weights), 0.9995) / 127)
    return np.clip(np.round(weights / scale), -127, 127).astype(np.int8), scale
