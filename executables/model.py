"""Binary format (`HPRC` v1) and pure-Python reference evaluator for executable triage.

Uses the exact 12-byte FlatNode layout and quantized i8 linear layer shared with
`rust/src/model.rs`, keeping the model well under 80 KB in RAM.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Optional

import numpy as np

from core.flat_model import (
    FlatEnsemble,
    predict_quantized_linear_sparse,
    sigmoid,
)
from executables.features import (
    PROC_HASH_BUCKETS,
    PROC_SCHEMA_VERSION,
    TABULAR_FEATURE_COUNT,
    ZONE_GAME_LIBRARY,
    ZONE_OS_SYSTEM,
    ZONE_STEAM_GAME,
    ZONE_STEAM_TOOL,
    ZONE_WINE_BUILTIN,
    ZONE_WINE_PREFIX_GAME,
    ProcessInput,
    classify_path_zone,
    extract_proc_tabular_features,
    extract_proc_text_features,
    has_helper_token,
    is_installer_basename,
    is_interpreter_basename,
)

HPRC_MAGIC = b"HPRC"
HPRC_FORMAT_VERSION = 1
HEADER_STRUCT = struct.Struct("<4sIIIHH I ffffff II")


@dataclass
class ProcDecision:
    decision: str                # "GAME" | "UNCERTAIN" | "NON_GAME"
    p_text: float
    p_game: float
    hard_guard: Optional[str] = None
    role_hint: Optional[str] = None  # "game_helper" | "installer" | "steam_or_wine_tool" | "os_or_app"


@dataclass
class ProcModel:
    schema_version: int
    build_id: int
    text_weights: np.ndarray     # int8[PROC_HASH_BUCKETS]
    text_scale: float
    text_bias: float
    platt_a: float
    platt_b: float
    tau_non_game: float
    tau_game: float
    ensemble: FlatEnsemble

    def to_bytes(self) -> bytes:
        assert len(self.text_weights) == PROC_HASH_BUCKETS
        header = HEADER_STRUCT.pack(
            HPRC_MAGIC,
            HPRC_FORMAT_VERSION,
            self.schema_version,
            self.build_id,
            TABULAR_FEATURE_COUNT,
            0,
            len(self.text_weights),
            float(self.text_scale),
            float(self.text_bias),
            float(self.platt_a),
            float(self.platt_b),
            float(self.tau_non_game),
            float(self.tau_game),
            len(self.ensemble.tree_offsets),
            len(self.ensemble.nodes),
        )
        return header + self.text_weights.astype(np.int8).tobytes() + self.ensemble.to_bytes()

    @classmethod
    def from_bytes(cls, raw: bytes) -> "ProcModel":
        (
            magic,
            fmt_ver,
            schema_ver,
            build_id,
            feat_cnt,
            _reserved,
            num_buckets,
            text_scale,
            text_bias,
            platt_a,
            platt_b,
            tau_non_game,
            tau_game,
            num_trees,
            num_nodes,
        ) = HEADER_STRUCT.unpack_from(raw, 0)
        if magic != HPRC_MAGIC:
            raise ValueError(f"invalid magic: {magic!r}")
        if fmt_ver != HPRC_FORMAT_VERSION:
            raise ValueError(f"unsupported format_version: {fmt_ver}")
        if schema_ver != PROC_SCHEMA_VERSION:
            raise ValueError(f"incompatible schema_version: {schema_ver}")
        if feat_cnt != TABULAR_FEATURE_COUNT or num_buckets != PROC_HASH_BUCKETS:
            raise ValueError("feature or hash bucket count mismatch")
        off = HEADER_STRUCT.size
        text_weights = np.frombuffer(raw, dtype=np.int8, count=num_buckets, offset=off).copy()
        off += num_buckets
        ensemble, off = FlatEnsemble.from_bytes(raw, off, num_trees, num_nodes)
        return cls(
            schema_version=schema_ver,
            build_id=build_id,
            text_weights=text_weights,
            text_scale=text_scale,
            text_bias=text_bias,
            platt_a=platt_a,
            platt_b=platt_b,
            tau_non_game=tau_non_game,
            tau_game=tau_game,
            ensemble=ensemble,
        )

    def memory_bytes(self) -> int:
        return HEADER_STRUCT.size + len(self.text_weights) + self.ensemble.memory_bytes()

    def predict_raw(self, inp: ProcessInput) -> tuple[float, float]:
        sparse = extract_proc_text_features(inp)
        p_text = predict_quantized_linear_sparse(
            sparse, self.text_weights, self.text_scale, self.text_bias
        )
        tab = extract_proc_tabular_features(inp, p_text)
        raw = self.ensemble.predict_one(tab)
        p_game = float(sigmoid(self.platt_a * raw + self.platt_b))
        return p_text, p_game

    def classify(self, inp: ProcessInput) -> ProcDecision:
        p_text, p_game = self.predict_raw(inp)

        # ---- brand-free structural guards
        if inp.is_thread:
            return ProcDecision("NON_GAME", p_text, p_game, "kernel_or_user_thread", "os_or_app")
        if not inp.exe_path:
            return ProcDecision("NON_GAME", p_text, p_game, "missing_exe_path", "os_or_app")

        zone, _ = classify_path_zone(inp.exe_path)
        if zone == ZONE_WINE_BUILTIN:
            return ProcDecision("NON_GAME", p_text, p_game, "wine_builtin", "steam_or_wine_tool")
        if zone == ZONE_STEAM_TOOL:
            return ProcDecision("NON_GAME", p_text, p_game, "steam_runtime_tool", "steam_or_wine_tool")

        base = inp.exe_path.replace("\\", "/").rsplit("/", 1)[-1]
        if is_installer_basename(base) or is_installer_basename(inp.proc_name):
            return ProcDecision("NON_GAME", p_text, p_game, "installer_or_uninstaller", "installer")

        if zone == ZONE_OS_SYSTEM:
            # System interpreters (java/python) stay UNCERTAIN when busy so the Saves AI
            # bridge can confirm Minecraft or script-based games on actual save writes,
            # while never firing standalone false alerts.
            if is_interpreter_basename(base) and inp.cpu_pct >= 5.0:
                return ProcDecision("UNCERTAIN", p_text, min(p_game, 0.45), "system_interpreter_wait_save", "interpreter")
            return ProcDecision("NON_GAME", p_text, p_game, "os_system_binary", "os_or_app")

        # ---- calibrated 3-way conformal bands
        if p_game >= self.tau_game:
            return ProcDecision("GAME", p_text, p_game, None, "game")
        if p_game <= self.tau_non_game:
            in_game_zone = zone in (ZONE_STEAM_GAME, ZONE_GAME_LIBRARY, ZONE_WINE_PREFIX_GAME)
            role = "game_helper" if (in_game_zone or has_helper_token(base)) else "os_or_app"
            return ProcDecision("NON_GAME", p_text, p_game, None, role)
        return ProcDecision("UNCERTAIN", p_text, p_game, None, None)
