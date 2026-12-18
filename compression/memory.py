"""Standalone bounded local recipe memory for AI #3 (Unified Compression + Dedupe).

Keys recipes by `(save_id, ext, magic_kind, ent_bucket, size_class)` so mixed
formats sharing one extension (e.g. compressible and pre-compressed blobs under
the same extension, or small vs multi-megabyte files) never collide or thrash
each other's assigned strategy.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from compression.features import (
    ACTION_DELTA_RAW,
    ACTION_FASTCDC,
    ACTION_HIGH_RATIO,
    ACTION_RAW,
    ACTION_SOLID_PACK,
    ACTION_UNWRAP_PREFLATE,
    ACTION_ZSTD_FAST,
    DELTA_MAX_BYTES,
    DELTA_MIN_BYTES,
    FASTCDC_MIN_BYTES,
    MAGIC_ZIP,
    SMALL_FILE_FLOOR,
    SOLID_PACK_MAX_BYTES,
    size_class,
)

MAX_RECIPES = 1024
RECHECK_EVERY_N = 20
FAILURES_BEFORE_COOLDOWN = 2
COOLDOWN_UPLOADS = 20


@dataclass
class CompressionRecipe:
    assigned_action: int = ACTION_ZSTD_FAST
    verified: bool = False
    cycles_since_check: int = 0
    deflate_hint_raw_level: Optional[int] = None
    deflate_hint_raw_mem: Optional[int] = None
    deflate_hint_zlib_level: Optional[int] = None
    deflate_hint_zlib_mem: Optional[int] = None
    ewma_zstd_ratio: float = 1.0
    ewma_patch_ratio: float = 1.0
    raw_failures: int = 0
    patch_failures: int = 0
    inflate_failures: int = 0
    inflate_cooldown: int = 0
    patch_cooldown: int = 0
    zstd_cooldown: int = 0
    last_size_bytes: int = 0
    runs: int = 0
    updated_at: float = 0.0

    def hint_raw(self) -> Optional[Tuple[int, int]]:
        if self.deflate_hint_raw_level is not None and self.deflate_hint_raw_mem is not None:
            return (self.deflate_hint_raw_level, self.deflate_hint_raw_mem)
        return None

    def hint_zlib(self) -> Optional[Tuple[int, int]]:
        if self.deflate_hint_zlib_level is not None and self.deflate_hint_zlib_mem is not None:
            return (self.deflate_hint_zlib_level, self.deflate_hint_zlib_mem)
        return None


@dataclass
class AssignedLookup:
    action: Optional[int]
    hint_raw: Optional[Tuple[int, int]]
    hint_zlib: Optional[Tuple[int, int]]
    needs_cold_probe: bool
    reason: str


class CompressionMemory:
    def __init__(
        self,
        max_entries: int = MAX_RECIPES,
        recheck_every: int = RECHECK_EVERY_N,
    ) -> None:
        self.max_entries = max_entries
        self.recheck_every = recheck_every
        self.recipes: Dict[str, CompressionRecipe] = {}

    @staticmethod
    def make_key(
        save_id: str,
        ext: str,
        magic_kind: int,
        ent_bucket: int,
        size_bytes: int,
    ) -> str:
        e = ext.lower().lstrip(".") or "_"
        sc = size_class(size_bytes)
        return f"{save_id}|{e}|m{int(magic_kind)}|e{int(ent_bucket)}|s{sc}"

    @staticmethod
    def patch_worthwhile(patch_bytes: int, plain_bytes: int, raw_bytes: int) -> bool:
        """Size-aware delta bar: demand 50% under 10 MiB, 35% for 10-50 MiB, 25% above 50 MiB."""
        if plain_bytes <= 0 or patch_bytes >= plain_bytes:
            return False
        if raw_bytes >= 50 * 1024 * 1024:
            return patch_bytes * 100 < plain_bytes * 75
        if raw_bytes >= 10 * 1024 * 1024:
            return patch_bytes * 100 < plain_bytes * 65
        return patch_bytes * 2 < plain_bytes

    def _evict_if_needed(self) -> None:
        if len(self.recipes) <= self.max_entries:
            return
        oldest = sorted(self.recipes.items(), key=lambda kv: kv[1].updated_at)
        for k, _ in oldest[: len(self.recipes) - self.max_entries]:
            del self.recipes[k]

    def _size_drifted(self, rec: CompressionRecipe, size_bytes: int) -> bool:
        if rec.last_size_bytes <= 0 or size_bytes <= 0:
            return False
        ratio = max(size_bytes / rec.last_size_bytes, rec.last_size_bytes / size_bytes)
        return ratio >= 4.0

    def lookup_assigned(
        self,
        save_id: str,
        ext: str,
        magic_kind: int,
        ent_bucket: int,
        size_bytes: int,
        has_similar_base: bool,
        is_constrained_device: bool = False,
        allow_solid_pack: bool = False,
        allow_fastcdc: bool = False,
        allow_unwrap: bool = False,
    ) -> AssignedLookup:
        if size_bytes < SMALL_FILE_FLOOR and not allow_solid_pack:
            return AssignedLookup(ACTION_RAW, None, None, False, "short_circuit_lt_16k")

        key = self.make_key(save_id, ext, magic_kind, ent_bucket, size_bytes)
        rec = self.recipes.get(key)
        if rec is None or not rec.verified:
            return AssignedLookup(None, None, None, True, "unassigned_cold")

        if self._size_drifted(rec, size_bytes):
            rec.verified = False
            rec.cycles_since_check = 0
            rec.inflate_cooldown = 0
            rec.patch_cooldown = 0
            rec.zstd_cooldown = 0
            rec.inflate_failures = 0
            rec.patch_failures = 0
            rec.raw_failures = 0
            return AssignedLookup(None, rec.hint_raw(), rec.hint_zlib(), True, "size_drift_recheck")

        can_delta = has_similar_base and (DELTA_MIN_BYTES <= size_bytes <= DELTA_MAX_BYTES)
        if (
            can_delta
            and rec.assigned_action not in (ACTION_DELTA_RAW, ACTION_UNWRAP_PREFLATE, ACTION_FASTCDC)
            and rec.patch_cooldown == 0
            and rec.inflate_cooldown == 0
            and rec.patch_failures == 0
            and rec.inflate_failures == 0
        ):
            return AssignedLookup(None, rec.hint_raw(), rec.hint_zlib(), True, "first_base_available")

        if rec.cycles_since_check >= self.recheck_every:
            rec.cycles_since_check = 0
            return AssignedLookup(None, rec.hint_raw(), rec.hint_zlib(), True, "periodic_recheck")

        rec.cycles_since_check += 1
        act = rec.assigned_action
        if act == ACTION_DELTA_RAW and not can_delta:
            act = ACTION_RAW if rec.zstd_cooldown > 0 else ACTION_ZSTD_FAST
        if act == ACTION_UNWRAP_PREFLATE and not allow_unwrap:
            act = ACTION_RAW if rec.zstd_cooldown > 0 else ACTION_ZSTD_FAST
        if act == ACTION_FASTCDC and (not allow_fastcdc or size_bytes < FASTCDC_MIN_BYTES):
            act = ACTION_RAW if rec.zstd_cooldown > 0 else ACTION_ZSTD_FAST
        if act == ACTION_SOLID_PACK and (not allow_solid_pack or size_bytes >= SOLID_PACK_MAX_BYTES):
            act = ACTION_RAW if size_bytes < SMALL_FILE_FLOOR else ACTION_ZSTD_FAST
        if is_constrained_device and act == ACTION_HIGH_RATIO:
            act = ACTION_ZSTD_FAST
        return AssignedLookup(act, rec.hint_raw(), rec.hint_zlib(), False, "assigned_fast_path")

    def refine_cold_with_memory(
        self,
        save_id: str,
        ext: str,
        magic_kind: int,
        ent_bucket: int,
        size_bytes: int,
        cold_action: int,
        has_similar_base: bool,
        is_constrained_device: bool = False,
    ) -> Tuple[int, Optional[Tuple[int, int]], Optional[Tuple[int, int]], str]:
        key = self.make_key(save_id, ext, magic_kind, ent_bucket, size_bytes)
        rec = self.recipes.get(key)
        if rec is None:
            return cold_action, None, None, "cold_model"

        if rec.inflate_cooldown > 0:
            rec.inflate_cooldown -= 1
        if rec.patch_cooldown > 0:
            rec.patch_cooldown -= 1
        if rec.zstd_cooldown > 0:
            rec.zstd_cooldown -= 1

        action = cold_action
        if action == ACTION_UNWRAP_PREFLATE and rec.inflate_cooldown > 0:
            action = ACTION_DELTA_RAW if (has_similar_base and rec.patch_cooldown == 0) else (
                ACTION_RAW if rec.zstd_cooldown > 0 else ACTION_ZSTD_FAST
            )
            return action, None, None, "cooldown_skip_unwrap"

        if action == ACTION_DELTA_RAW and rec.patch_cooldown > 0:
            action = ACTION_RAW if rec.zstd_cooldown > 0 else (
                ACTION_HIGH_RATIO if (not is_constrained_device and rec.ewma_zstd_ratio < 0.50)
                else ACTION_ZSTD_FAST
            )
            return action, None, None, "cooldown_skip_delta"

        if action in (ACTION_ZSTD_FAST, ACTION_HIGH_RATIO) and rec.zstd_cooldown > 0:
            return ACTION_RAW, None, None, "cooldown_skip_zstd"

        return action, rec.hint_raw(), rec.hint_zlib(), "cold_with_hints"

    def should_keep_base(
        self,
        save_id: str,
        ext: str,
        magic_kind: int,
        ent_bucket: int,
        size_bytes: int,
    ) -> bool:
        rec = self.recipes.get(self.make_key(save_id, ext, magic_kind, ent_bucket, size_bytes))
        if rec is None:
            return True
        if magic_kind == MAGIC_ZIP:
            if rec.inflate_cooldown > 0 or (
                rec.verified and rec.assigned_action == ACTION_RAW and rec.inflate_failures > 0
            ):
                return False
            return True
        if rec.patch_cooldown > 0 or (
            rec.verified and rec.assigned_action == ACTION_RAW and rec.patch_failures > 0
        ):
            return False
        return True

    def should_refresh_keyframe(
        self,
        save_id: str,
        ext: str,
        magic_kind: int,
        ent_bucket: int,
        size_bytes: int,
    ) -> bool:
        rec = self.recipes.get(self.make_key(save_id, ext, magic_kind, ent_bucket, size_bytes))
        if rec is None or rec.runs < 3:
            return False
        return (
            rec.assigned_action in (ACTION_DELTA_RAW, ACTION_UNWRAP_PREFLATE)
            and rec.ewma_patch_ratio > 0.38
        )

    def record_outcome(
        self,
        save_id: str,
        ext: str,
        magic_kind: int,
        ent_bucket: int,
        size_bytes: int,
        attempted_action: int,
        succeeded_action: int,
        ratio: float,
        hint_raw: Optional[Tuple[int, int]] = None,
        hint_zlib: Optional[Tuple[int, int]] = None,
    ) -> None:
        key = self.make_key(save_id, ext, magic_kind, ent_bucket, size_bytes)
        rec = self.recipes.get(key)
        if rec is None:
            rec = CompressionRecipe()
            self.recipes[key] = rec

        rec.runs += 1
        rec.last_size_bytes = size_bytes
        rec.updated_at = time.time()

        alpha = 0.4
        if attempted_action == ACTION_UNWRAP_PREFLATE:
            if succeeded_action == ACTION_UNWRAP_PREFLATE:
                rec.inflate_failures = 0
                rec.inflate_cooldown = 0
                rec.assigned_action = ACTION_UNWRAP_PREFLATE
                rec.verified = True
                rec.ewma_patch_ratio = ratio if rec.runs == 1 else (alpha * ratio + (1 - alpha) * rec.ewma_patch_ratio)
                if hint_raw is not None:
                    rec.deflate_hint_raw_level, rec.deflate_hint_raw_mem = hint_raw
                if hint_zlib is not None:
                    rec.deflate_hint_zlib_level, rec.deflate_hint_zlib_mem = hint_zlib
            else:
                rec.inflate_failures += 1
                if rec.inflate_failures >= FAILURES_BEFORE_COOLDOWN:
                    rec.inflate_cooldown = COOLDOWN_UPLOADS
                    rec.assigned_action = succeeded_action
                    rec.verified = True

        elif attempted_action == ACTION_DELTA_RAW:
            if succeeded_action == ACTION_DELTA_RAW:
                rec.patch_failures = 0
                rec.patch_cooldown = 0
                rec.assigned_action = ACTION_DELTA_RAW
                rec.verified = True
                rec.ewma_patch_ratio = ratio if rec.runs == 1 else (alpha * ratio + (1 - alpha) * rec.ewma_patch_ratio)
            else:
                rec.patch_failures += 1
                if rec.patch_failures >= FAILURES_BEFORE_COOLDOWN:
                    rec.patch_cooldown = COOLDOWN_UPLOADS
                    rec.assigned_action = succeeded_action
                    rec.verified = True

        if succeeded_action in (ACTION_ZSTD_FAST, ACTION_HIGH_RATIO, ACTION_SOLID_PACK, ACTION_FASTCDC):
            rec.raw_failures = 0
            rec.zstd_cooldown = 0
            rec.assigned_action = succeeded_action
            rec.verified = True
            rec.ewma_zstd_ratio = ratio if rec.runs == 1 else (alpha * ratio + (1 - alpha) * rec.ewma_zstd_ratio)
        elif succeeded_action == ACTION_RAW:
            if attempted_action in (ACTION_ZSTD_FAST, ACTION_HIGH_RATIO):
                rec.raw_failures += 1
                rec.ewma_zstd_ratio = ratio if rec.runs == 1 else (alpha * ratio + (1 - alpha) * rec.ewma_zstd_ratio)
                if rec.raw_failures >= FAILURES_BEFORE_COOLDOWN:
                    rec.zstd_cooldown = COOLDOWN_UPLOADS
                    rec.assigned_action = ACTION_RAW
                    rec.verified = True
            elif attempted_action == ACTION_RAW:
                rec.assigned_action = ACTION_RAW
                rec.verified = True

        self._evict_if_needed()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: asdict(v) for k, v in self.recipes.items()}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CompressionMemory":
        mem = cls()
        if not path.is_file():
            return mem
        raw = json.loads(path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            mem.recipes[k] = CompressionRecipe(**v)
        return mem
