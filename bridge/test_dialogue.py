"""End-to-end test of the Saves AI <-> Executables AI bidirectional bridge.

Invokes the real compiled Rust `hoard-triage` v4 binary alongside the trained
`hoard_proc.bin` executable classifier and validates bidirectional promotion,
hard-guard safety, anti-loop invariants, hysteresis, phantom self-healing, and
mtime/build_id cache invalidation.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from bridge.memory import BridgeMemory, SaveEvalResult
from executables.features import OS_LINUX, OS_WINDOWS, ExeDirContext, ProcessInput, scan_exe_dir
from executables.model import ProcDecision, ProcModel

HOARD_TRIAGE_BIN = ROOT_DIR / "rust" / "target" / "release" / "hoard-triage"
PROC_MODEL_BIN = ROOT_DIR / "models" / "hoard_proc.bin"


def eval_save_with_rust_v4(
    folder: Path,
    slug: str = "",
    os_flag: str = "linux",
    catalog_exact: bool = False,
) -> SaveEvalResult:
    cmd = [str(HOARD_TRIAGE_BIN), "eval", str(folder), "--os", os_flag]
    if slug:
        cmd.extend(["--slug", slug])
    if catalog_exact:
        cmd.append("--catalog-exact")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    out = proc.stdout

    def _grab(pattern: str) -> Optional[str]:
        m = re.search(pattern, out)
        return m.group(1).strip() if m else None

    decision = _grab(r"Decision:\s+(\S+)") or "REVIEW"
    p_route = float(_grab(r"p_route:\s+([0-9.]+)") or 0.5)
    p_full_s = _grab(r"p_full:\s+([0-9.]+)")
    p_full = float(p_full_s) if p_full_s is not None else None
    guard = _grab(r"Hard guard:\s+(\S+)")
    return SaveEvalResult(
        path=str(folder),
        decision=decision,
        p_route=p_route,
        p_full=p_full,
        hard_guard=guard,
    )


def main() -> int:
    if not HOARD_TRIAGE_BIN.is_file():
        print(f"ERROR: missing compiled Rust CLI at {HOARD_TRIAGE_BIN}")
        return 1
    if not PROC_MODEL_BIN.is_file():
        print(f"ERROR: missing trained executable model at {PROC_MODEL_BIN}; run executables/train_and_test.py first")
        return 1

    proc_model = ProcModel.from_bytes(PROC_MODEL_BIN.read_bytes())
    passed = 0
    total = 0

    def check(name: str, cond: bool, detail: str) -> None:
        nonlocal passed, total
        total += 1
        status = "PASS" if cond else "FAIL"
        print(f"  [{status}] {name}: {detail}")
        if cond:
            passed += 1

    # Use a temporary sandbox under data/experiments (inside $HOME, never /tmp which is a dangerous_sync_root).
    tmp = ROOT_DIR / "data" / "experiments" / "_bridge_sandbox"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        mem = BridgeMemory()

        # ---- 1. Executables AI (GAME) promotes ambiguous REVIEW save folder
        ambig_dir = tmp / "StarlightDrifter" / "UserData"
        ambig_dir.mkdir(parents=True)
        (ambig_dir / "slot0.dat").write_bytes(b"SD01" + b"\x00" * 4096)
        (ambig_dir / "meta.json").write_text('{"chapter": 2}', encoding="utf-8")
        save_res = eval_save_with_rust_v4(ambig_dir, slug="starlight-drifter", os_flag="linux")

        game_proc = ProcessInput(
            proc_name="StarlightDrifter.exe",
            exe_path="D:/Games/Starlight Drifter/StarlightDrifter.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=45.0, mem_mb=950.0,
            age_after_boot_secs=3600.0, exe_size_bytes=12e6, in_ludusavi_launch=0.0,
            dir_ctx=ExeDirContext(has_unity=True, has_game_sdk=True, dll_so_count=8),
        )
        p_dec = proc_model.classify(game_proc)
        h1 = mem.on_write_observed(save_res, game_proc.proc_name, game_proc.exe_path or "", p_dec)
        h2 = mem.on_write_observed(save_res, game_proc.proc_name, game_proc.exe_path or "", p_dec)
        check(
            "1_game_promotes_review_save",
            p_dec.decision == "GAME" and save_res.decision == "REVIEW" and h1.effective_save_decision == "REVIEW" and h2.effective_save_decision == "TRACK" and h2.save_promoted,
            f"v4={save_res.decision}(p={save_res.p_full}) + proc={p_dec.decision}(p={p_dec.p_game:.3f}) -> hit1={h1.effective_save_decision}, hit2={h2.effective_save_decision}",
        )

        # ---- 2. GAME process NEVER overrides hard-guarded REJECT (e.g., ShaderCache)
        cache_dir = tmp / "StarlightDrifter" / "ShaderCache"
        cache_dir.mkdir(parents=True)
        (cache_dir / "pso.cache").write_bytes(b"\xff" * 4096)
        cache_res = eval_save_with_rust_v4(cache_dir, slug="starlight-drifter", os_flag="linux")
        hc = mem.on_write_observed(cache_res, game_proc.proc_name, game_proc.exe_path or "", p_dec)
        check(
            "2_game_never_overrides_reject_cache",
            cache_res.decision == "REJECT" and hc.effective_save_decision == "REJECT" and hc.link_status == "blocked_hard_guard",
            f"v4={cache_res.decision}(guard={cache_res.hard_guard}) -> status={hc.link_status}",
        )

        # ---- 3. Guided discovery from portable GAME exe
        guide_dir, guide_toks = mem.guided_discovery_for_game(
            "D:/Games/VoidRunner/VoidRunner/Binaries/Win64/VoidRunner-Win64-Shipping.exe",
            p_dec,
        )
        check(
            "3_guided_discovery_strips_binaries_subdir",
            guide_dir == "D:/Games/VoidRunner/VoidRunner" and "voidrunner" in guide_toks,
            f"dir={guide_dir}, tokens={guide_toks}",
        )

        # ---- 4. Saves AI (TRACK) confirms UNCERTAIN `java` (Minecraft)
        mc_saves = tmp / ".minecraft" / "saves"
        mc_world = mc_saves / "MyWorld"
        mc_world.mkdir(parents=True)
        (mc_world / "level.dat").write_bytes(b"\x1f\x8b\x08\x00" + b"\x00" * 2048)
        (mc_world / "level.dat_old").write_bytes(b"\x1f\x8b\x08\x00" + b"\x00" * 2048)
        (mc_saves / "slot1.sav").write_bytes(b"GVAS" + b"\x00" * 4096)
        mc_res = eval_save_with_rust_v4(mc_saves, slug="minecraft", os_flag="linux", catalog_exact=True)
        java_proc = ProcessInput(
            proc_name="java",
            exe_path="/usr/lib/jvm/java-21-openjdk/bin/java",
            parent_name="PrismLauncher", os_kind=OS_LINUX, cpu_pct=42.0, mem_mb=2400.0,
            age_after_boot_secs=3600.0, exe_size_bytes=5e4,
            dir_ctx=ExeDirContext(dll_so_count=2),
        )
        j_dec = proc_model.classify(java_proc)
        hj = mem.on_write_observed(mc_res, java_proc.proc_name, java_proc.exe_path or "", j_dec)
        # Asking about the right folder is as good as taking it. Until the person answers
        # nothing may be confirmed, and their yes has to end on that same folder.
        mc_asked = mc_res.decision == "REVIEW"
        mc_held = not mc_asked or (hj.link_status == "anti_loop_hold" and mc_res.path not in mem.links)
        if mc_asked:
            mem.set_save_user_override(mc_res.path, "TRACK")
            hj = mem.on_write_observed(mc_res, java_proc.proc_name, java_proc.exe_path or "", j_dec)
        java_entry = mem.procs.get(java_proc.exe_path or "")
        mc_right = java_entry is not None and java_entry.confirmed_by_save_dir == str(mc_saves)
        check(
            "4_track_save_confirms_uncertain_java",
            mc_res.decision in ("TRACK", "REVIEW") and mc_held and mc_right and j_dec.decision == "UNCERTAIN" and hj.effective_proc_decision == "GAME" and hj.proc_confirmed,
            f"v4={mc_res.decision}(p={mc_res.p_full}, asked={mc_asked}) + java={j_dec.decision}(guard={j_dec.hard_guard}) -> confirmed={hj.proc_confirmed}, right_folder={mc_right}",
        )

        # ---- 5. Saves AI (TRACK) confirms UNCERTAIN or GAME DDLC.exe (unlisted/no-catalog case)
        ddlc_saves = tmp / "Doki Doki Literature Club" / "game" / "saves"
        ddlc_saves.mkdir(parents=True)
        (ddlc_saves / "1-1-LT1.save").write_bytes(b"PK\x03\x04" + b"\x00" * 8192)
        (ddlc_saves / "1-2-LT1.save").write_bytes(b"PK\x03\x04" + b"\x00" * 8192)
        (ddlc_saves / "persistent").write_bytes(b"\x80\x02" + b"\x00" * 4096)
        ddlc_res = eval_save_with_rust_v4(
            ddlc_saves, slug="doki-doki-literature-club", os_flag="linux", catalog_exact=True
        )
        real_ddlc_exe = Path.home() / ".steam/steam/steamapps/common/Doki Doki Literature Club/lib/windows-i686/DDLC.exe"
        ddlc_dctx = scan_exe_dir(str(real_ddlc_exe)) if real_ddlc_exe.is_file() else ExeDirContext(has_game_sdk=True, has_save_subdir=True, dll_so_count=19, exe_sibling_count=6)
        ddlc_proc = ProcessInput(
            proc_name="DDLC.exe",
            exe_path="/home/user/.steam/steam/steamapps/common/Doki Doki Literature Club/lib/windows-i686/DDLC.exe",
            parent_name="reaper", os_kind=OS_LINUX, cpu_pct=28.0, mem_mb=420.0,
            age_after_boot_secs=3600.0, is_wine_or_proton=True, exe_size_bytes=387584.0,
            in_ludusavi_launch=0.0, in_steam_index=1.0,
            dir_ctx=ddlc_dctx,
        )
        d_dec = proc_model.classify(ddlc_proc)
        hd = mem.on_write_observed(ddlc_res, ddlc_proc.proc_name, ddlc_proc.exe_path or "", d_dec)
        check(
            "5_track_save_confirms_ddlc_exe",
            ddlc_res.decision == "TRACK" and d_dec.decision in ("UNCERTAIN", "GAME") and hd.effective_proc_decision == "GAME",
            f"v4={ddlc_res.decision}(p={ddlc_res.p_full}) + DDLC.exe={d_dec.decision}(p={d_dec.p_game:.3f}) -> eff_proc={hd.effective_proc_decision}",
        )

        # ---- 6. TRACK save NEVER promotes a NON_GAME sync client
        onedrive = ProcessInput(
            proc_name="OneDrive.exe",
            exe_path="C:/Users/user/AppData/Local/Microsoft/OneDrive/OneDrive.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=12.0, mem_mb=220.0,
            age_after_boot_secs=60.0, exe_size_bytes=4e6,
            dir_ctx=ExeDirContext(dll_so_count=4),
        )
        od_dec = proc_model.classify(onedrive)
        ho = mem.on_write_observed(mc_res, onedrive.proc_name, onedrive.exe_path or "", od_dec)
        check(
            "6_track_save_never_promotes_nongame",
            od_dec.decision == "NON_GAME" and ho.effective_proc_decision == "NON_GAME" and ho.link_status == "blocked_non_game",
            f"OneDrive={od_dec.decision}(p={od_dec.p_game:.3f}) -> status={ho.link_status}",
        )

        # ---- 7. Negative write strikes suppress a noisy UNCERTAIN process writing only to REJECT caches
        noisy_unc = ProcDecision("UNCERTAIN", 0.48, 0.52, None)
        s1 = mem.on_write_observed(cache_res, "mystery_tool", "/tmp/mystery_tool", noisy_unc)
        s2 = mem.on_write_observed(cache_res, "mystery_tool", "/tmp/mystery_tool", noisy_unc)
        check(
            "7_reject_writes_suppress_uncertain_tool",
            s1.effective_proc_decision == "UNCERTAIN" and s2.effective_proc_decision == "NON_GAME" and s2.link_status == "struck_down",
            f"strike1={s1.effective_proc_decision}, strike2={s2.effective_proc_decision} (suppressed={mem.procs['/tmp/mystery_tool'].suppressed})",
        )

        # ---- 8. Anti-loop invariant: UNCERTAIN process + REVIEW folder NEVER promote each other
        loop_unc = ProcDecision("UNCERTAIN", 0.50, 0.55, None)
        outcomes = [
            mem.on_write_observed(save_res, "unknown_bin", "/tmp/unknown_bin", loop_unc)
            for _ in range(5)
        ]
        check(
            "8_anti_loop_two_doubts_never_promote",
            all(o.link_status == "anti_loop_hold" and o.effective_save_decision == "REVIEW" and o.effective_proc_decision == "UNCERTAIN" for o in outcomes),
            f"after 5 writes: save={outcomes[-1].effective_save_decision}, proc={outcomes[-1].effective_proc_decision}, status={outcomes[-1].link_status}",
        )

        # ---- 9. Hysteresis (3-tick switch), phantom self-heal (2 strikes), cache invalidation, JSON round-trip
        other_game = ProcessInput(
            proc_name="OtherGame.exe",
            exe_path="D:/Games/OtherGame/OtherGame.exe",
            parent_name="explorer.exe", os_kind=OS_WINDOWS, cpu_pct=50.0, mem_mb=1200.0,
            age_after_boot_secs=3600.0, exe_size_bytes=20e6,
            dir_ctx=ExeDirContext(has_unity=True, has_game_sdk=True, dll_so_count=10),
        )
        og_dec = proc_model.classify(other_game)
        mem.on_write_observed(save_res, other_game.proc_name, other_game.exe_path or "", og_dec)
        mem.on_write_observed(save_res, other_game.proc_name, other_game.exe_path or "", og_dec)
        still_old = mem.links[save_res.path].proc_name == game_proc.proc_name
        mem.on_write_observed(save_res, other_game.proc_name, other_game.exe_path or "", og_dec)
        switched = mem.links[save_res.path].proc_name == other_game.proc_name
        p1 = mem.record_phantom_session(save_res.path)
        p2 = mem.record_phantom_session(save_res.path)
        dropped = save_res.path not in mem.links
        mem.put_cached_save(save_res.path, build_id=202612142, dir_mtime=100.0, entry_count=2, decision="REJECT", p_full=0.02)
        hit_same = mem.get_cached_save(save_res.path, 202612142, 100.0, 2) is not None
        miss_mtime = mem.get_cached_save(save_res.path, 202612142, 101.0, 2) is None
        miss_build = mem.get_cached_save(save_res.path, 202612143, 100.0, 2) is None
        mem_path = tmp / "bridge_memory.json"
        mem.save(mem_path)
        reloaded = BridgeMemory.load(mem_path)
        rt_ok = (
            mc_res.path in reloaded.links
            and reloaded.procs.get("/tmp/mystery_tool", None) is not None
            and reloaded.procs["/tmp/mystery_tool"].suppressed
        )
        check(
            "9_hysteresis_phantom_heal_cache_roundtrip",
            still_old and switched and p1 is False and p2 is True and dropped and hit_same and miss_mtime and miss_build and rt_ok,
            f"hysteresis={still_old and switched}, phantom_drop={dropped}, cache_inv={hit_same and miss_mtime and miss_build}, json_rt={rt_ok}",
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\nBridge test suite: {passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
