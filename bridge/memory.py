"""Unified bounded local memory and bidirectional Saves <-> Executables bridge.

Weights in `.bin` models stay immutable on disk; this store holds only bounded
per-machine facts (user overrides, mtime-invalidated caches, proc<->save links
with hysteresis and phantom-session self-healing, and compression recipes).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from executables.model import ProcDecision

MAX_SAVE_CACHE = 4096
MAX_PROC_CACHE = 1024
MAX_LINKS = 512
ATTRIBUTION_SWITCH_STREAK = 3
PHANTOM_SESSION_STRIKES = 2
NEGATIVE_WRITE_STRIKES_CAP = 2


@dataclass
class SaveEvalResult:
    """Parsed decision from the pure-Rust `hoard-triage` v4 binary."""
    path: str
    decision: str                # "TRACK" | "REVIEW" | "REJECT"
    p_route: float
    p_full: Optional[float]
    hard_guard: Optional[str] = None


@dataclass
class SaveMemoryEntry:
    user_override: Optional[str] = None   # "TRACK" | "REJECT"
    cached_build_id: int = 0
    cached_mtime: float = 0.0
    cached_entries: int = 0
    cached_decision: str = ""
    cached_p_full: float = 0.0
    updated_at: float = 0.0


@dataclass
class ProcMemoryEntry:
    user_override: Optional[str] = None   # "GAME" | "NON_GAME"
    exe_mtime: float = 0.0
    dir_mtime: float = 0.0
    cached_p_game: float = 0.0
    confirmed_by_save_dir: Optional[str] = None
    negative_write_strikes: int = 0
    suppressed: bool = False
    updated_at: float = 0.0


@dataclass
class ProcSaveLink:
    save_dir: str
    exe_path: str
    proc_name: str
    p_game: float
    p_save: float
    evidence_source: str                  # "mutual_strong" | "proc_promoted_save" | "save_promoted_proc"
    write_hits: int = 1
    confirmed_sessions: int = 1
    challenger_exe: Optional[str] = None
    challenger_name: Optional[str] = None
    challenger_streak: int = 0
    phantom_strikes: int = 0
    updated_at: float = 0.0


@dataclass
class HandshakeOutcome:
    effective_save_decision: str
    effective_proc_decision: str
    link_status: str                      # "linked" | "blocked_hard_guard" | "blocked_non_game" | "anti_loop_hold" | "struck_down"
    save_promoted: bool = False
    proc_confirmed: bool = False
    guided_search_dir: Optional[str] = None
    guided_tokens: List[str] = field(default_factory=list)


class BridgeMemory:
    def __init__(self) -> None:
        self.saves: Dict[str, SaveMemoryEntry] = {}
        self.procs: Dict[str, ProcMemoryEntry] = {}
        self.links: Dict[str, ProcSaveLink] = {}

    # ---- save cache with build_id + mtime invalidation

    def get_cached_save(
        self,
        save_dir: str,
        build_id: int,
        dir_mtime: float,
        entry_count: int,
    ) -> Optional[Tuple[str, float]]:
        entry = self.saves.get(save_dir)
        if entry is None:
            return None
        if entry.user_override is not None:
            return entry.user_override, 1.0 if entry.user_override == "TRACK" else 0.0
        if (
            entry.cached_build_id == build_id
            and abs(entry.cached_mtime - dir_mtime) < 1e-6
            and entry.cached_entries == entry_count
            and entry.cached_decision
        ):
            return entry.cached_decision, entry.cached_p_full
        return None

    def put_cached_save(
        self,
        save_dir: str,
        build_id: int,
        dir_mtime: float,
        entry_count: int,
        decision: str,
        p_full: float,
    ) -> None:
        entry = self.saves.setdefault(save_dir, SaveMemoryEntry())
        entry.cached_build_id = build_id
        entry.cached_mtime = dir_mtime
        entry.cached_entries = entry_count
        entry.cached_decision = decision
        entry.cached_p_full = p_full
        entry.updated_at = time.time()
        self._evict(self.saves, MAX_SAVE_CACHE)

    def set_save_user_override(self, save_dir: str, decision: str) -> None:
        entry = self.saves.setdefault(save_dir, SaveMemoryEntry())
        entry.user_override = decision
        entry.updated_at = time.time()

    def set_proc_user_override(self, exe_path: str, decision: str) -> None:
        entry = self.procs.setdefault(exe_path, ProcMemoryEntry())
        entry.user_override = decision
        entry.updated_at = time.time()

    # ---- guided discovery (Executables AI -> Saves AI)

    def guided_discovery_for_game(self, exe_path: str, proc_dec: ProcDecision) -> Tuple[Optional[str], List[str]]:
        if proc_dec.decision != "GAME":
            return None, []
        p = Path(exe_path.replace("\\", "/"))
        install_dir = str(p.parent)
        # Walk up past common binary subdirs (Binaries/Win64, lib/windows-i686).
        if p.parent.name.lower() in {"win64", "win32", "linux64", "windows-i686", "bin"}:
            install_dir = str(p.parent.parent)
            if p.parent.parent.name.lower() in {"binaries", "lib"}:
                install_dir = str(p.parent.parent.parent)
        folder_name = Path(install_dir).name
        stem = p.stem
        tokens = [t.lower() for t in {folder_name, stem} if len(t) >= 3]
        return install_dir, sorted(tokens)

    # ---- bidirectional handshake on observed directory write

    def on_write_observed(
        self,
        save_eval: SaveEvalResult,
        proc_name: str,
        exe_path: str,
        proc_dec: ProcDecision,
    ) -> HandshakeOutcome:
        """Fuse independent verdicts from Saves AI and Executables AI without circular feedback."""
        save_entry = self.saves.get(save_eval.path)
        proc_entry = self.procs.get(exe_path)

        eff_save = save_entry.user_override if (save_entry and save_entry.user_override) else save_eval.decision
        eff_proc = proc_entry.user_override if (proc_entry and proc_entry.user_override) else proc_dec.decision
        if proc_entry and proc_entry.suppressed and eff_proc == "UNCERTAIN":
            eff_proc = "NON_GAME"

        p_save = save_eval.p_full if save_eval.p_full is not None else save_eval.p_route

        # Guard 1: a hard-guarded REJECT folder is NEVER promoted by any process.
        if eff_save == "REJECT":
            if eff_proc == "UNCERTAIN":
                pe = self.procs.setdefault(exe_path, ProcMemoryEntry())
                pe.negative_write_strikes += 1
                pe.updated_at = time.time()
                if pe.negative_write_strikes >= NEGATIVE_WRITE_STRIKES_CAP:
                    pe.suppressed = True
                    eff_proc = "NON_GAME"
                self._evict(self.procs, MAX_PROC_CACHE)
                return HandshakeOutcome(eff_save, eff_proc, "struck_down")
            return HandshakeOutcome(eff_save, eff_proc, "blocked_hard_guard")

        # Guard 2: a confirmed NON_GAME process (sync daemon, crash handler, OS) NEVER links.
        if eff_proc == "NON_GAME":
            return HandshakeOutcome(eff_save, eff_proc, "blocked_non_game")

        # Guard 3 (anti-loop invariant): two doubts NEVER promote each other!
        if eff_save == "REVIEW" and eff_proc == "UNCERTAIN":
            return HandshakeOutcome(eff_save, eff_proc, "anti_loop_hold")

        # Case A: strong GAME process + REVIEW save -> record link; promote save after 2 hits.
        if eff_proc == "GAME" and eff_save == "REVIEW":
            link = self._record_link(
                save_eval.path, exe_path, proc_name, proc_dec.p_game, p_save, "proc_promoted_save"
            )
            promoted = link.write_hits >= 2
            guide_dir, guide_toks = self.guided_discovery_for_game(exe_path, proc_dec)
            return HandshakeOutcome(
                effective_save_decision="TRACK" if promoted else "REVIEW",
                effective_proc_decision="GAME",
                link_status="linked",
                save_promoted=promoted,
                guided_search_dir=guide_dir,
                guided_tokens=guide_toks,
            )

        # Case B: strong TRACK save + UNCERTAIN process -> confirm process via save write!
        if eff_save == "TRACK" and eff_proc == "UNCERTAIN":
            self._record_link(
                save_eval.path, exe_path, proc_name, proc_dec.p_game, p_save, "save_promoted_proc"
            )
            pe = self.procs.setdefault(exe_path, ProcMemoryEntry())
            pe.confirmed_by_save_dir = save_eval.path
            pe.negative_write_strikes = 0
            pe.suppressed = False
            pe.updated_at = time.time()
            self._evict(self.procs, MAX_PROC_CACHE)
            return HandshakeOutcome(
                effective_save_decision="TRACK",
                effective_proc_decision="GAME",
                link_status="linked",
                proc_confirmed=True,
            )

        # Case C: both strong (TRACK + GAME) -> mutual reinforcement.
        self._record_link(
            save_eval.path, exe_path, proc_name, proc_dec.p_game, p_save, "mutual_strong"
        )
        guide_dir, guide_toks = self.guided_discovery_for_game(exe_path, proc_dec)
        return HandshakeOutcome(
            effective_save_decision="TRACK",
            effective_proc_decision="GAME",
            link_status="linked",
            guided_search_dir=guide_dir,
            guided_tokens=guide_toks,
        )

    def _record_link(
        self,
        save_dir: str,
        exe_path: str,
        proc_name: str,
        p_game: float,
        p_save: float,
        evidence_source: str,
    ) -> ProcSaveLink:
        now = time.time()
        existing = self.links.get(save_dir)
        if existing is None:
            link = ProcSaveLink(
                save_dir=save_dir,
                exe_path=exe_path,
                proc_name=proc_name,
                p_game=p_game,
                p_save=p_save,
                evidence_source=evidence_source,
                write_hits=1,
                updated_at=now,
            )
            self.links[save_dir] = link
            self._evict(self.links, MAX_LINKS)
            return link

        # Any real write clears phantom strikes (same self-healing rule as correlation.rs).
        existing.phantom_strikes = 0
        existing.updated_at = now
        if existing.exe_path == exe_path:
            existing.write_hits += 1
            existing.p_game = max(existing.p_game, p_game)
            existing.p_save = max(existing.p_save, p_save)
            existing.challenger_exe = None
            existing.challenger_name = None
            existing.challenger_streak = 0
            return existing

        # Hysteresis: a different executable must win ATTRIBUTION_SWITCH_STREAK ticks before stealing the link.
        if existing.challenger_exe == exe_path:
            existing.challenger_streak += 1
        else:
            existing.challenger_exe = exe_path
            existing.challenger_name = proc_name
            existing.challenger_streak = 1

        if existing.challenger_streak >= ATTRIBUTION_SWITCH_STREAK:
            existing.exe_path = exe_path
            existing.proc_name = proc_name
            existing.p_game = p_game
            existing.evidence_source = evidence_source
            existing.write_hits = 1
            existing.challenger_exe = None
            existing.challenger_name = None
            existing.challenger_streak = 0
        return existing

    def record_phantom_session(self, save_dir: str) -> Optional[bool]:
        """Return True if the link was auto-pruned after PHANTOM_SESSION_STRIKES sessions without writes."""
        link = self.links.get(save_dir)
        if link is None:
            return None
        link.phantom_strikes += 1
        if link.phantom_strikes >= PHANTOM_SESSION_STRIKES:
            del self.links[save_dir]
            return True
        return False

    @staticmethod
    def _evict(store: dict, cap: int) -> None:
        if len(store) <= cap:
            return
        oldest = sorted(store.items(), key=lambda kv: kv[1].updated_at)
        for k, _ in oldest[: len(store) - cap]:
            del store[k]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "saves": {k: asdict(v) for k, v in self.saves.items()},
            "procs": {k: asdict(v) for k, v in self.procs.items()},
            "links": {k: asdict(v) for k, v in self.links.items()},
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BridgeMemory":
        mem = cls()
        if not path.is_file():
            return mem
        raw = json.loads(path.read_text(encoding="utf-8"))
        for k, v in raw.get("saves", {}).items():
            mem.saves[k] = SaveMemoryEntry(**v)
        for k, v in raw.get("procs", {}).items():
            mem.procs[k] = ProcMemoryEntry(**v)
        for k, v in raw.get("links", {}).items():
            mem.links[k] = ProcSaveLink(**v)
        return mem
