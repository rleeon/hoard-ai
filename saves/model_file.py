"""The saves model as a file: what is where, and the scores it gives, for the tools here.

`rust/src/model.rs` reads the same bytes; `parity_fixtures.json` keeps the two together.
"""
from __future__ import annotations

import math
import struct
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import names
from core.flat_model import FlatEnsemble, sigmoid
from features import canonicalize_path, extract_hashed_text_features, extract_route_tabular_features

MAX_BYTES = 150 * 1024
# magic, format, schema, build, inputs of the route and last heads, text places, text scale
# and bias, then scale, shift, low and high mark of the route and last heads, scale, shift
# and mark of the descend head, and trees and nodes of the three.
HEADER = "<4sIIIHHIfffffffffffffIIIIII"
HEADER_BYTES = struct.calcsize(HEADER)


class SavesModel:
    def __init__(self, raw: bytes):
        h = struct.unpack_from(HEADER, raw)
        if h[0] != b"HTRG" or h[1] not in (2, 3):
            raise ValueError("not a saves model of format 2 or 3")
        self.format, self.schema, self.build = h[1:4]
        self.text_scale, self.text_bias = h[7:9]
        self.route, self.route_marks, self.full, self.full_marks = h[9:11], h[11:13], h[13:15], h[15:17]
        self.descend, self.descend_mark = h[17:19], h[19]
        self.text = np.frombuffer(raw, np.int8, h[6], HEADER_BYTES)
        at = HEADER_BYTES + h[6]
        self.trees: List[FlatEnsemble] = []
        # Where each head's trees start; the last one is where they all end.
        self.starts = [at]
        for trees, nodes in (h[20:22], h[22:24], h[24:26]):
            ensemble, at = FlatEnsemble.from_bytes(raw, at, trees, nodes)
            self.trees.append(ensemble)
            self.starts.append(at)
        self.names: Optional[Tuple[np.ndarray, float, float]] = None
        if self.format == 3:
            count, scale, bias = struct.unpack_from("<Iff", raw, at)
            self.names = np.frombuffer(raw, np.int8, count, at + 12), scale, bias
            at += 12 + count
        self.weights_end = at
        self.sections: List[Tuple[bytes, bytes]] = []
        while self.format == 3 and at < len(raw):
            name, size = struct.unpack_from("<4sI", raw, at)
            body = raw[at + 8 : at + 8 + size]
            if len(body) != size:
                raise ValueError("the model is cut short")
            self.sections.append((name, body))
            at += 8 + size
        if at != len(raw):
            raise ValueError("unexpected bytes at the end of the model")

    def mark(self, files: List[names.File]) -> float:
        if self.names is None or not files:
            return math.nan
        weights, scale, bias = self.names
        total = sum(v * float(weights[place % len(weights)]) for place, v in names.bag(files).items())
        return float(np.float32(total * scale + bias))

    def head(self, which: int, x: np.ndarray, platt: Tuple[float, float]) -> float:
        return float(sigmoid(platt[0] * self.trees[which].predict_one(x[0]) + platt[1]))

    def judge(self, fixture: dict) -> dict:
        """The scores of one parity fixture, the way Hoard would give them."""
        number = lambda v: math.nan if v is None else float(v)
        cp = canonicalize_path(canonicalize_path(fixture["path"]).canonical_str)
        weights = self.text.astype(np.float32) * np.float32(self.text_scale)
        said = sum(v * float(weights[k]) for k, v in extract_hashed_text_features(cp).items())
        text = float(sigmoid(said + self.text_bias))
        x = np.asarray([extract_route_tabular_features(
            cp=cp, p_text=text, os_kind=fixture["os_kind"], slug=fixture["slug"] or None,
            catalog_confidence=number(fixture["catalog_confidence"]),
            is_catalog_exact=number(fixture["is_catalog_exact"]),
        )], np.float32)
        blind = x.copy()
        blind[:, 24:29] = np.nan
        route = self.head(0, blind, self.route)
        files = fixture.get("files") or []
        full = [route, *x[0, 1:].tolist(), *(number(v) for v in fixture["disk"]), self.mark(files)]
        full = np.asarray([full], np.float32)
        return {
            "expected_p_text": text,
            "expected_p_route": route,
            "expected_p_full": self.head(1, full, self.full),
            "expected_p_descend": self.head(2, full, self.descend),
        }
