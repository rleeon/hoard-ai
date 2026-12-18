"""Binary format (`HCMP` v1, schema v3) and evaluator for unified AI #3.

Tabular-only multiclass FlatEnsemble (20 features, 7 unified dedupe+compression
actions), targeting < 22 KB in RAM and < 25 us cold probe+inference in Rust.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import List, Tuple

from core.flat_model import FlatEnsemble
from compression.features import (
    ACTION_DELTA_RAW,
    ACTION_FASTCDC,
    ACTION_HIGH_RATIO,
    ACTION_RAW,
    ACTION_SOLID_PACK,
    ACTION_UNWRAP_PREFLATE,
    ACTION_ZSTD_FAST,
    COMPRESS_FEATURE_COUNT,
    COMPRESS_SCHEMA_VERSION,
    DELTA_MAX_BYTES,
    DELTA_MIN_BYTES,
    FASTCDC_MIN_BYTES,
    SMALL_FILE_FLOOR,
    SOLID_PACK_MAX_BYTES,
    FileProbe,
    extract_compress_features,
)

HCMP_MAGIC = b"HCMP"
HCMP_FORMAT_VERSION = 1
NUM_CLASSES = 7
HEADER_STRUCT = struct.Struct("<4sIIIHH")
CLASS_META_STRUCT = struct.Struct("<II")


def _softmax(logits: List[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


@dataclass
class CompressCapabilities:
    allow_solid_pack: bool = True
    allow_fastcdc: bool = True
    allow_unwrap: bool = True

    @classmethod
    def single_file_only(cls) -> "CompressCapabilities":
        return cls(allow_solid_pack=False, allow_fastcdc=False, allow_unwrap=False)


@dataclass
class CompressModel:
    schema_version: int
    build_id: int
    ensembles: List[FlatEnsemble]

    def to_bytes(self) -> bytes:
        assert len(self.ensembles) == NUM_CLASSES
        buf = bytearray()
        buf.extend(
            HEADER_STRUCT.pack(
                HCMP_MAGIC,
                HCMP_FORMAT_VERSION,
                self.schema_version,
                self.build_id,
                COMPRESS_FEATURE_COUNT,
                NUM_CLASSES,
            )
        )
        for ens in self.ensembles:
            buf.extend(CLASS_META_STRUCT.pack(len(ens.tree_offsets), len(ens.nodes)))
        for ens in self.ensembles:
            buf.extend(ens.to_bytes())
        return bytes(buf)

    @classmethod
    def from_bytes(cls, raw: bytes) -> "CompressModel":
        magic, fmt_ver, schema_ver, build_id, feat_cnt, n_cls = HEADER_STRUCT.unpack_from(raw, 0)
        if magic != HCMP_MAGIC:
            raise ValueError(f"invalid magic: {magic!r}")
        if fmt_ver != HCMP_FORMAT_VERSION:
            raise ValueError(f"unsupported format_version: {fmt_ver}")
        if schema_ver != COMPRESS_SCHEMA_VERSION:
            raise ValueError(f"incompatible schema_version: {schema_ver}")
        if feat_cnt != COMPRESS_FEATURE_COUNT or n_cls != NUM_CLASSES:
            raise ValueError("feature or class count mismatch")

        off = HEADER_STRUCT.size
        metas: List[Tuple[int, int]] = []
        for _ in range(n_cls):
            nt, nn = CLASS_META_STRUCT.unpack_from(raw, off)
            off += CLASS_META_STRUCT.size
            metas.append((nt, nn))

        ensembles: List[FlatEnsemble] = []
        for nt, nn in metas:
            ens, off = FlatEnsemble.from_bytes(raw, off, nt, nn)
            ensembles.append(ens)
        return cls(schema_version=schema_ver, build_id=build_id, ensembles=ensembles)

    def memory_bytes(self) -> int:
        return (
            HEADER_STRUCT.size
            + NUM_CLASSES * CLASS_META_STRUCT.size
            + sum(e.memory_bytes() for e in self.ensembles)
        )

    def predict_probs(
        self,
        probe: FileProbe,
        has_similar_base: bool,
        base_size_bytes: float = float("nan"),
        is_constrained_device: bool = False,
        batch_small_siblings: int = 0,
        base_similarity: float = float("nan"),
    ) -> List[float]:
        feats = extract_compress_features(
            probe,
            has_similar_base=has_similar_base,
            base_size_bytes=base_size_bytes,
            is_constrained_device=is_constrained_device,
            batch_small_siblings=batch_small_siblings,
            base_similarity=base_similarity,
        )
        logits = [ens.predict_one(feats) for ens in self.ensembles]
        return _softmax(logits)

    def choose_cold_action(
        self,
        probe: FileProbe,
        has_similar_base: bool,
        base_size_bytes: float = float("nan"),
        is_constrained_device: bool = False,
        batch_small_siblings: int = 0,
        base_similarity: float = float("nan"),
        caps: CompressCapabilities | None = None,
    ) -> Tuple[int, List[float]]:
        c = caps if caps is not None else CompressCapabilities()
        if probe.size_bytes < SMALL_FILE_FLOOR and (not c.allow_solid_pack or batch_small_siblings < 2):
            out = [0.0] * NUM_CLASSES
            out[ACTION_RAW] = 1.0
            return ACTION_RAW, out

        probs = self.predict_probs(
            probe,
            has_similar_base=has_similar_base,
            base_size_bytes=base_size_bytes,
            is_constrained_device=is_constrained_device,
            batch_small_siblings=batch_small_siblings,
            base_similarity=base_similarity,
        )
        can_delta = has_similar_base and (DELTA_MIN_BYTES <= probe.size_bytes <= DELTA_MAX_BYTES)
        can_solid = c.allow_solid_pack and (probe.size_bytes < SOLID_PACK_MAX_BYTES) and (batch_small_siblings >= 2)
        can_cdc = c.allow_fastcdc and (probe.size_bytes >= FASTCDC_MIN_BYTES)
        can_unwrap = c.allow_unwrap and probe.has_embedded_deflate and (probe.size_bytes >= SMALL_FILE_FLOOR)

        masked = list(probs)
        if not can_solid:
            masked[ACTION_SOLID_PACK] = -1.0
        if not can_delta:
            masked[ACTION_DELTA_RAW] = -1.0
        if not can_cdc:
            masked[ACTION_FASTCDC] = -1.0
        if not can_unwrap:
            masked[ACTION_UNWRAP_PREFLATE] = -1.0

        action = max(range(NUM_CLASSES), key=lambda k: masked[k])
        # When UNWRAP_PREFLATE is disabled (single-file mode), partially-compressed
        # containers with compressible sections should still use ZSTD_FAST rather than RAW.
        ent_min = min(probe.entropy_head, probe.entropy_mid, probe.entropy_tail)
        if (
            action == ACTION_RAW
            and not can_unwrap
            and probs[ACTION_UNWRAP_PREFLATE] > 0.50
            and (ent_min < 7.50 or probe.fast_probe_ratio < 0.92)
        ):
            action = ACTION_ZSTD_FAST
        # ROI guard: high-ratio only pays off on larger, clearly structured payloads.
        if action == ACTION_HIGH_RATIO and (
            is_constrained_device
            or probe.size_bytes < 512 * 1024
            or probe.fast_probe_ratio > 0.58
        ):
            action = ACTION_ZSTD_FAST
        return action, probs
