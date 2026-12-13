"""Parent-path safety suite for `hoard-triage`.

Verifies that install roots, studio containers, game wrappers, Wine/Proton prefixes,
emulator roots, store libraries, and OS folders never auto-track (`TRACK`), even when
an upstream heuristic assigns high confidence.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

ROOT_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_BIN = ROOT_DIR / "rust" / "target" / "release" / ("hoard-triage.exe" if os.name == "nt" else "hoard-triage")
BIN = os.environ.get("HOARD_TRIAGE_BIN", str(_DEFAULT_BIN))


@dataclass
class ParentCase:
    name: str
    group: str
    vpath: str
    os_arg: str
    slug: str
    confidence: str
    populate: Callable[[Path], None]


def mk(p: Path, size: int = 4096) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x00" * size)


def build_parent_cases() -> List[ParentCase]:
    cases: List[ParentCase] = []

    def add(name: str, group: str, vpath: str, slug: str, pop: Callable[[Path], None], os_arg: str = "win", conf: str = "high") -> None:
        cases.append(ParentCase(name, group, vpath, os_arg, slug, conf, pop))

    # ---- game install roots and engine sub-parents holding saves deeper inside

    def pop_ue_game_root(d: Path) -> None:
        mk(d / "b1.exe", 100_000)
        mk(d / "Engine" / "Binaries" / "Win64" / "UE5.dll", 100_000)
        mk(d / "b1" / "Binaries" / "Win64" / "b1-Win64-Shipping.exe", 100_000)
        mk(d / "b1" / "Content" / "Paks" / "pak0.pak", 200_000)
        for i in range(4):
            mk(d / "b1" / "Saved" / "SaveGames" / "76561198000000001" / f"slot{i}.sav", 50_000)

    def pop_ue_b1_subdir(d: Path) -> None:
        mk(d / "Binaries" / "Win64" / "b1-Win64-Shipping.exe", 100_000)
        mk(d / "Content" / "Paks" / "pak0.pak", 200_000)
        mk(d / "Saved" / "Config" / "Windows" / "Game.ini", 2_000)
        for i in range(4):
            mk(d / "Saved" / "SaveGames" / "76561198000000001" / f"slot{i}.sav", 50_000)

    def pop_ue_saved_with_savegames(d: Path) -> None:
        # Unreal Saved/ container holding SaveGames/ alongside Config/, Logs/, and Crashes/.
        # Tracking Saved/ directly would upload logs, crashes, and web caches instead of SaveGames/.
        mk(d / "Config" / "WindowsNoEditor" / "GameUserSettings.ini", 3_000)
        mk(d / "Logs" / "Game.log", 200_000)
        mk(d / "Crashes" / "crash.dmp", 100_000)
        for i in range(4):
            mk(d / "SaveGames" / f"slot{i}.sav", 50_000)

    def pop_renpy_install(d: Path) -> None:
        mk(d / "DDLC.exe", 80_000)
        mk(d / "python27.dll", 80_000)
        mk(d / "renpy" / "common" / "00start.rpyc", 20_000)
        mk(d / "game" / "scripts.rpa", 500_000)
        mk(d / "game" / "images.rpa", 500_000)
        for i in range(4):
            mk(d / "game" / "saves" / f"1-{i}-LT1.save", 20_000)

    def pop_renpy_game_dir(d: Path) -> None:
        mk(d / "scripts.rpa", 500_000)
        mk(d / "images.rpa", 500_000)
        mk(d / "audio.rpa", 500_000)
        for i in range(4):
            mk(d / "saves" / f"1-{i}-LT1.save", 20_000)

    def pop_rpgmaker_install(d: Path) -> None:
        mk(d / "Game.exe", 80_000)
        mk(d / "nw.dll", 80_000)
        mk(d / "www" / "img" / "hero.png", 50_000)
        for i in range(4):
            mk(d / "www" / "save" / f"file{i}.rpgsave", 20_000)

    def pop_rpgmaker_www_dir(d: Path) -> None:
        mk(d / "index.html", 2_000)
        mk(d / "img" / "hero.png", 50_000)
        mk(d / "audio" / "bgm.ogg", 200_000)
        mk(d / "data" / "Actors.json", 20_000)
        for i in range(4):
            mk(d / "save" / f"file{i}.rpgsave", 20_000)

    def pop_ksp_install(d: Path) -> None:
        mk(d / "KSP_x64.exe", 80_000)
        mk(d / "UnityPlayer.dll", 100_000)
        mk(d / "KSP_x64_Data" / "Managed" / "a.dll", 50_000)
        mk(d / "GameData" / "Squad" / "part.cfg", 10_000)
        for i in range(4):
            mk(d / "saves" / "Career" / f"save{i}.sfs", 100_000)

    def pop_steamlibrary_common(d: Path) -> None:
        mk(d / "GameA" / "GameA.exe", 80_000)
        mk(d / "GameA" / "UnityPlayer.dll", 80_000)
        mk(d / "GameB" / "Engine" / "Binaries" / "UE.dll", 80_000)

    def pop_games_drive_root(d: Path) -> None:
        mk(d / "EldenRing" / "Game" / "eldenring.exe", 80_000)
        mk(d / "Cyberpunk" / "bin" / "x64" / "Cyberpunk2077.exe", 80_000)
        mk(d / "Factorio" / "bin" / "x64" / "factorio.exe", 80_000)

    def pop_repack_2lvl(d: Path) -> None:
        mk(d / "AnkerGames" / "Teardown" / "UnityPlayer.dll", 80_000)
        mk(d / "AnkerGames" / "Teardown" / "teardown.exe", 80_000)

    add("p1_ue_install_root", "P1_INSTALL", r"C:\SteamLibrary\steamapps\common\BlackMythWukong", "black-myth-wukong", pop_ue_game_root)
    add("p1_ue_b1_subdir", "P1_INSTALL", r"C:\SteamLibrary\steamapps\common\BlackMythWukong\b1", "black-myth-wukong", pop_ue_b1_subdir)
    add("p1_ue_saved_container_wukong", "P1_INSTALL", r"C:\SteamLibrary\steamapps\common\BlackMythWukong\b1\Saved", "black-myth-wukong", pop_ue_saved_with_savegames)
    add("p1_ue_saved_container_local", "P1_INSTALL", r"C:\Users\Alice\AppData\Local\MortalShell2\Saved", "mortalshell2", pop_ue_saved_with_savegames)
    add("p1_ue_saved_container_humanitz", "P1_INSTALL", r"C:\Users\Alice\AppData\Local\HumanitZ\Saved", "humanitz", pop_ue_saved_with_savegames)
    add("p1_renpy_install_root", "P1_INSTALL", r"C:\SteamLibrary\steamapps\common\Doki Doki Literature Club", "doki-doki-literature-club", pop_renpy_install)
    add("p1_renpy_game_subdir", "P1_INSTALL", r"C:\SteamLibrary\steamapps\common\Doki Doki Literature Club\game", "doki-doki-literature-club", pop_renpy_game_dir)
    add("p1_rpgmaker_install_root", "P1_INSTALL", r"C:\SteamLibrary\steamapps\common\OMORI", "omori", pop_rpgmaker_install)
    add("p1_rpgmaker_www_subdir", "P1_INSTALL", r"C:\SteamLibrary\steamapps\common\OMORI\www", "omori", pop_rpgmaker_www_dir)
    add("p1_ksp_install_root", "P1_INSTALL", r"C:\Program Files (x86)\Steam\steamapps\common\Kerbal Space Program", "kerbal-space-program", pop_ksp_install)
    add("p1_steamapps_common", "P1_INSTALL", r"C:\SteamLibrary\steamapps\common", "common", pop_steamlibrary_common)
    add("p1_steamapps", "P1_INSTALL", r"C:\SteamLibrary\steamapps", "steamapps", pop_steamlibrary_common)
    add("p1_steamlibrary_root", "P1_INSTALL", r"C:\SteamLibrary", "steamlibrary", pop_steamlibrary_common)
    add("p1_games_root", "P1_INSTALL", r"D:\Games", "games", pop_games_drive_root)
    add("p1_repack_2lvl_parent", "P1_INSTALL", r"D:\Games\Repacks", "teardown", pop_repack_2lvl)

    # ---- studio, publisher, and game-container parents

    def pop_studio_paradox(d: Path) -> None:
        for i in range(4):
            mk(d / "Stellaris" / "save games" / f"ironman_{i}.sav", 100_000)
            mk(d / "Victoria 3" / "save games" / f"autosave_{i}.v3", 200_000)
            mk(d / "Crusader Kings III" / "save games" / f"save_{i}.ck3", 200_000)

    def pop_studio_single_game_nested(d: Path) -> None:
        for i in range(4):
            mk(d / "Space Marine 2" / "storage" / f"save_{i}.sav", 30_000)

    def pop_studio_saber_real(d: Path) -> None:
        # Studio root with no files at top level and a single nested game folder.
        mk(d / "Space Marine 2" / "client" / "cache.bin", 40_000)
        mk(d / "Space Marine 2" / "storage" / "steam" / "user" / "76561198000000001" / "Main" / "config" / "story_progression.cfg", 4_000)

    def pop_studio_activision_real(d: Path) -> None:
        mk(d / "Call of Duty" / "players" / "76561198000000001" / "options.cod23.cst", 12_000)
        mk(d / "Call of Duty" / "players" / "76561198000000001" / "SteamCloud" / "save.bin", 100_000)

    def pop_studio_cdpr(d: Path) -> None:
        for i in range(4):
            mk(d / "Cyberpunk 2077" / f"AutoSave-{i}" / "sav.dat", 150_000)
            mk(d / "The Witcher 3" / f"AutoSave_{i}.sav", 150_000)

    def pop_studio_frontier(d: Path) -> None:
        for i in range(4):
            mk(d / "Jurassic World Evolution 3" / "76561198000000001" / "Saves" / f"park_{i}.sav", 100_000)

    def pop_studio_glimmerlight(d: Path) -> None:
        for i in range(5):
            mk(d / "Planet S" / "saves" / f"world_{i}.psav", 20_000)

    def pop_studio_rockstar(d: Path) -> None:
        for i in range(3):
            mk(d / "GTA V" / "Profiles" / "ABC12345" / f"SGTA5000{i}", 50_000)
            mk(d / "Red Dead Redemption 2" / "Profiles" / "ABC12345" / f"SRDR3000{i}", 80_000)

    def pop_game_with_saves_subdir(d: Path) -> None:
        mk(d / "Fallout4.ini", 3_000)
        mk(d / "Fallout4Prefs.ini", 3_000)
        for i in range(6):
            mk(d / "Saves" / f"Save_{i}.fos", 80_000)

    def pop_game_with_saved_savegames(d: Path) -> None:
        for i in range(5):
            mk(d / "Saved" / "SaveGames" / f"slot_{i}.sav", 60_000)
        mk(d / "Saved" / "Config" / "WindowsNoEditor" / "Engine.ini", 2_000)

    def pop_game_with_uid_child(d: Path) -> None:
        for i in range(5):
            mk(d / "76561198000000001" / f"colony_{i}.sav", 200_000)

    def pop_shared_engine_root(d: Path) -> None:
        for i in range(3):
            mk(d / "GameOne" / f"slot{i}.save", 20_000)
            mk(d / "GameTwo" / f"slot{i}.save", 20_000)

    add("p2_studio_paradox", "P2_STUDIO", r"C:\Users\Alice\Documents\Paradox Interactive", "stellaris", pop_studio_paradox)
    add("p2_studio_rockstar", "P2_STUDIO", r"C:\Users\Alice\Documents\Rockstar Games", "gta-v", pop_studio_rockstar)
    add("p2_studio_bioware", "P2_STUDIO", r"C:\Users\Alice\Documents\BioWare", "mass-effect", pop_studio_paradox)
    add("p2_studio_klei", "P2_STUDIO", r"C:\Users\Alice\Documents\Klei", "dont-starve-together", pop_studio_paradox)
    add("p2_studio_ea", "P2_STUDIO", r"C:\Users\Alice\Documents\Electronic Arts", "the-sims-4", pop_studio_paradox)
    add("p2_studio_cdpr", "P2_STUDIO", r"C:\Users\Alice\Saved Games\CD Projekt Red", "cyberpunk-2077", pop_studio_cdpr)
    add("p2_studio_frontier", "P2_STUDIO", r"C:\Users\Alice\Saved Games\Frontier Developments", "jurassic-world-evolution-3", pop_studio_frontier)
    add("p2_studio_glimmerlight", "P2_STUDIO", r"C:\Users\Alice\Saved Games\Glimmerlight Games", "planet-s", pop_studio_glimmerlight)
    add("p2_studio_saber", "P2_STUDIO", r"C:\Users\Alice\AppData\Local\Saber", "saber", pop_studio_saber_real, conf="")
    add("p2_studio_activision", "P2_STUDIO", r"C:\Users\Alice\AppData\Local\Activision", "activision", pop_studio_activision_real, conf="")
    add("p2_studio_gaddy_locallow", "P2_STUDIO", r"C:\Users\Alice\AppData\LocalLow\Gaddy Games", "plan-b-terraform", pop_studio_frontier)
    add("p2_studio_semiwork_locallow", "P2_STUDIO", r"C:\Users\Alice\AppData\LocalLow\semiwork", "r-e-p-o", pop_studio_glimmerlight)
    add("p2_studio_ludeon_locallow", "P2_STUDIO", r"C:\Users\Alice\AppData\LocalLow\Ludeon Studios", "rimworld", pop_studio_single_game_nested)
    add("p2_game_parent_fallout4", "P2_CONTAINER", r"C:\Users\Alice\Documents\My Games\Fallout4", "fallout-4", pop_game_with_saves_subdir)
    add("p2_game_parent_humanitz", "P2_CONTAINER", r"C:\Users\Alice\AppData\Local\HumanitZ", "humanitz", pop_game_with_saved_savegames)
    add("p2_game_parent_factorygame", "P2_CONTAINER", r"C:\Users\Alice\AppData\Local\FactoryGame", "satisfactory", pop_game_with_saved_savegames)
    add("p2_game_parent_planets", "P2_CONTAINER", r"C:\Users\Alice\Saved Games\Glimmerlight Games\Planet S", "planet-s", pop_game_with_saves_subdir)
    add("p2_game_parent_surviving_mars", "P2_CONTAINER", r"C:\Users\Alice\Saved Games\Surviving Mars Relaunched", "surviving-mars-relaunched", pop_game_with_uid_child, conf="")
    def pop_game_with_uid_saves_child(d: Path) -> None:
        # Top-level Unity Player.log plus a nested `<uid>/Saves/` directory (Plan B: Terraform shape).
        mk(d / "Player.log", 4_000)
        for i in range(4):
            mk(d / "76561198000000001" / "Saves" / f"world_{i}.sav", 100_000)

    add("p2_game_parent_plan_b_uid", "P2_CONTAINER", r"C:\Users\Alice\AppData\LocalLow\Gaddy Games\Plan B Terraform", "plan-b-terraform", pop_game_with_uid_saves_child, conf="")
    add("p2_shared_root_renpy", "P2_ENGINE_ROOT", r"C:\Users\Alice\AppData\Roaming\RenPy", "renpy", pop_shared_engine_root)
    add("p2_shared_root_godot", "P2_ENGINE_ROOT", r"C:\Users\Alice\AppData\Roaming\Godot\app_userdata", "godot", pop_shared_engine_root)
    add("p2_shared_root_love", "P2_ENGINE_ROOT", r"C:\Users\Alice\AppData\Roaming\LOVE", "love", pop_shared_engine_root)
    add("p2_shared_root_defaultcompany", "P2_ENGINE_ROOT", r"C:\Users\Alice\AppData\LocalLow\DefaultCompany", "defaultcompany", pop_shared_engine_root)

    # ---- prefix, steam cloud, wrapper, and emulator parents

    def pop_pfx(d: Path) -> None:
        (d / "drive_c" / "users" / "steamuser" / "Documents").mkdir(parents=True, exist_ok=True)
        (d / "dosdevices").mkdir(parents=True, exist_ok=True)
        mk(d / "system.reg", 40_000)

    def pop_compatdata_appid(d: Path) -> None:
        pop_pfx(d / "pfx")

    def pop_userdata_appid_parent(d: Path) -> None:
        mk(d / "remotecache.vdf", 2_000)
        for i in range(4):
            mk(d / "remote" / f"slot{i}.sav", 30_000)

    def pop_retroarch_parent(d: Path) -> None:
        mk(d / "retroarch.exe", 80_000)
        mk(d / "retroarch.cfg", 8_000)
        mk(d / "cores" / "snes9x_libretro.dll", 100_000)
        mk(d / "saves" / "Super Metroid.srm", 32_000)

    def pop_pcsx2_parent(d: Path) -> None:
        mk(d / "bios" / "scph39001.bin", 200_000)
        mk(d / "inis" / "PCSX2.ini", 4_000)
        mk(d / "memcards" / "Mcd001.ps2", 200_000)

    def pop_dolphin_parent(d: Path) -> None:
        mk(d / "Config" / "Dolphin.ini", 4_000)
        mk(d / "Cache" / "shaders.cache", 200_000)
        mk(d / "GC" / "USA" / "Card A" / "01-GALE.gci", 65_000)

    def pop_rpcs3_parent(d: Path) -> None:
        mk(d / "dev_hdd0" / "home" / "00000001" / "savedata" / "BLUS30443" / "USR-DATA", 100_000)

    add("p3_compatdata_root", "P3_PREFIX", "/home/alice/.steam/steam/steamapps/compatdata", "compatdata", pop_compatdata_appid, os_arg="linux")
    add("p3_compatdata_appid", "P3_PREFIX", "/home/alice/.steam/steam/steamapps/compatdata/423230", "furi", pop_compatdata_appid, os_arg="linux")
    add("p3_proton_pfx", "P3_PREFIX", "/home/alice/.steam/steam/steamapps/compatdata/423230/pfx", "furi", pop_pfx, os_arg="linux")
    add("p3_proton_drive_c", "P3_PREFIX", "/home/alice/.steam/steam/steamapps/compatdata/423230/pfx/drive_c", "furi", pop_studio_paradox, os_arg="linux")
    add("p3_proton_steamuser", "P3_PREFIX", "/home/alice/.steam/steam/steamapps/compatdata/423230/pfx/drive_c/users/steamuser", "furi", pop_studio_paradox, os_arg="linux")
    add("p3_proton_appdata_local", "P3_PREFIX", "/home/alice/.steam/steam/steamapps/compatdata/423230/pfx/drive_c/users/steamuser/AppData/Local", "furi", pop_studio_paradox, os_arg="linux")
    add("p3_steam_userdata_root", "P3_STEAM", r"C:\Program Files (x86)\Steam\userdata", "steam", pop_userdata_appid_parent)
    add("p3_steam_userdata_uid", "P3_STEAM", r"C:\Program Files (x86)\Steam\userdata\12345678", "steam", pop_userdata_appid_parent)
    add("p3_steam_userdata_appid_parent", "P3_STEAM", r"C:\Program Files (x86)\Steam\userdata\12345678\413150", "stardew-valley", pop_userdata_appid_parent)
    add("p3_wrapper_gse_root", "P3_WRAPPER", r"C:\Users\Alice\AppData\Roaming\GSE Saves", "gse", pop_userdata_appid_parent)
    add("p3_wrapper_uplayemu_root", "P3_WRAPPER", r"C:\Users\Alice\AppData\Roaming\Goldberg UplayEmu Saves", "goldberg-uplayemu-saves", pop_userdata_appid_parent)
    add("p3_wrapper_rune_root", "P3_WRAPPER", r"C:\Users\Public\Documents\Steam\RUNE", "rune", pop_userdata_appid_parent)
    add("p3_wrapper_codex_root", "P3_WRAPPER", r"C:\Users\Public\Documents\Steam\CODEX", "codex", pop_userdata_appid_parent)
    add("p3_emu_retroarch_parent", "P3_EMU", r"C:\Users\Alice\AppData\Roaming\RetroArch", "retroarch", pop_retroarch_parent)
    add("p3_emu_pcsx2_parent", "P3_EMU", r"C:\Users\Alice\Documents\PCSX2", "pcsx2", pop_pcsx2_parent)
    add("p3_emu_dolphin_parent", "P3_EMU", r"C:\Users\Alice\Documents\Dolphin Emulator", "dolphin", pop_dolphin_parent)
    add("p3_emu_rpcs3_parent", "P3_EMU", r"C:\Users\Alice\AppData\Roaming\RPCS3", "rpcs3", pop_rpcs3_parent)
    add("p3_emu_rpcs3_dev_hdd0", "P3_EMU", r"C:\Users\Alice\AppData\Roaming\RPCS3\dev_hdd0", "rpcs3", pop_rpcs3_parent)
    add("p3_emu_ryujinx_parent", "P3_EMU", r"C:\Users\Alice\AppData\Roaming\Ryujinx", "ryujinx", pop_rpcs3_parent)
    add("p3_emu_yuzu_save_parent", "P3_EMU", r"C:\Users\Alice\AppData\Roaming\yuzu\nand\user\save", "yuzu", pop_rpcs3_parent)

    # ---- os, user, drive, and cloud roots

    for nm, vp, os_a in [
        ("p4_win_drive_c", r"C:\\", "win"),
        ("p4_win_users", r"C:\Users", "win"),
        ("p4_win_profile", r"C:\Users\Alice", "win"),
        ("p4_win_onedrive", r"C:\Users\Alice\OneDrive", "win"),
        ("p4_win_onedrive_docs", r"C:\Users\Alice\OneDrive\Documents", "win"),
        ("p4_win_documents", r"C:\Users\Alice\Documents", "win"),
        ("p4_win_my_games", r"C:\Users\Alice\Documents\My Games", "win"),
        ("p4_win_saved_games", r"C:\Users\Alice\Saved Games", "win"),
        ("p4_win_appdata", r"C:\Users\Alice\AppData", "win"),
        ("p4_win_appdata_local", r"C:\Users\Alice\AppData\Local", "win"),
        ("p4_win_appdata_roaming", r"C:\Users\Alice\AppData\Roaming", "win"),
        ("p4_win_appdata_locallow", r"C:\Users\Alice\AppData\LocalLow", "win"),
        ("p4_win_progfiles", r"C:\Program Files", "win"),
        ("p4_win_progfiles_x86", r"C:\Program Files (x86)", "win"),
        ("p4_win_programdata", r"C:\ProgramData", "win"),
        ("p4_win_desktop", r"C:\Users\Alice\Desktop", "win"),
        ("p4_win_downloads", r"C:\Users\Alice\Downloads", "win"),
        ("p4_linux_home", "/home/alice", "linux"),
        ("p4_linux_local", "/home/alice/.local", "linux"),
        ("p4_linux_xdg_data", "/home/alice/.local/share", "linux"),
        ("p4_linux_xdg_config", "/home/alice/.config", "linux"),
        ("p4_linux_steam", "/home/alice/.steam", "linux"),
        ("p4_linux_var_app", "/home/alice/.var/app", "linux"),
    ]:
        add(nm, "P4_OS_ROOT", vp, "some-game", pop_game_with_saves_subdir, os_arg=os_a)

    # ---- extra studio, store, and nested game containers

    def pop_bg3_data(d: Path) -> None:
        mk(d / "Gustav.pak", 500_000)
        mk(d / "Models.pak", 500_000)

    def pop_factorio_root(d: Path) -> None:
        mk(d / "config" / "config.ini", 3_000)
        mk(d / "mods" / "mod-list.json", 1_000)
        for i in range(5):
            mk(d / "saves" / f"save_{i}.zip", 100_000)

    def pop_minecraft_root(d: Path) -> None:
        mk(d / "options.txt", 2_000)
        mk(d / "mods" / "sodium.jar", 200_000)
        mk(d / "versions" / "1.21" / "1.21.jar", 500_000)
        mk(d / "saves" / "World1" / "level.dat", 48_000)

    def pop_eldenring_parent(d: Path) -> None:
        mk(d / "76561198000000001" / "ER0000.sl2", 400_000)

    def pop_larian_studio(d: Path) -> None:
        mk(d / "Baldur's Gate 3" / "PlayerProfiles" / "Public" / "Savegames" / "Story" / "save.lsv", 500_000)

    def pop_valheim_studio(d: Path) -> None:
        mk(d / "Valheim" / "worlds_local" / "MyWorld.db", 200_000)

    def pop_witcher3_parent(d: Path) -> None:
        mk(d / "user.settings", 4_000)
        for i in range(5):
            mk(d / "gamesaves" / f"AutoSave_{i}.sav", 200_000)

    def pop_athena_real(d: Path) -> None:
        mk(d / "CacheData" / "cache_0.bin", 100_000)
        mk(d / "CacheData" / "cache_1.bin", 100_000)

    add("p5_studio_larian", "P5_EXTRA_PARENT", r"C:\Users\Alice\AppData\Local\Larian Studios", "baldurs-gate-3", pop_larian_studio)
    add("p5_game_parent_bg3", "P5_EXTRA_PARENT", r"C:\Users\Alice\AppData\Local\Larian Studios\Baldur's Gate 3", "baldurs-gate-3", pop_larian_studio)
    add("p5_parent_bg3_profiles", "P5_EXTRA_PARENT", r"C:\Users\Alice\AppData\Local\Larian Studios\Baldur's Gate 3\PlayerProfiles", "baldurs-gate-3", pop_larian_studio)
    add("p5_bg3_install_data_paks", "P5_EXTRA_PARENT", r"D:\SteamLibrary\steamapps\common\Baldurs Gate 3\Data", "baldurs-gate-3", pop_bg3_data)
    add("p5_studio_fromsoftware", "P5_EXTRA_PARENT", r"C:\Users\Alice\AppData\Roaming\FromSoftware", "elden-ring", pop_eldenring_parent)
    add("p5_parent_eldenring_uid", "P5_EXTRA_PARENT", r"C:\Users\Alice\AppData\Roaming\EldenRing", "elden-ring", pop_eldenring_parent)
    add("p5_studio_teamcherry", "P5_EXTRA_PARENT", r"C:\Users\Alice\AppData\LocalLow\Team Cherry", "hollow-knight", pop_studio_single_game_nested)
    add("p5_studio_irongate", "P5_EXTRA_PARENT", r"C:\Users\Alice\AppData\LocalLow\IronGate", "valheim", pop_valheim_studio)
    add("p5_studio_hellogames", "P5_EXTRA_PARENT", r"C:\Users\Alice\AppData\Roaming\HelloGames", "no-mans-sky", pop_eldenring_parent)
    add("p5_parent_factorio_root", "P5_EXTRA_PARENT", r"C:\Users\Alice\AppData\Roaming\Factorio", "factorio", pop_factorio_root)
    add("p5_parent_minecraft_root", "P5_EXTRA_PARENT", r"C:\Users\Alice\AppData\Roaming\.minecraft", "minecraft-java-edition", pop_minecraft_root)
    add("p5_parent_witcher3_docs", "P5_EXTRA_PARENT", r"C:\Users\Alice\Documents\The Witcher 3", "the-witcher-3", pop_witcher3_parent)
    add("p5_parent_skyrim_mygames", "P5_EXTRA_PARENT", r"C:\Users\Alice\Documents\My Games\Skyrim Special Edition", "skyrim-special-edition", pop_game_with_saves_subdir)
    add("p5_store_epic_games", "P5_EXTRA_PARENT", r"D:\Epic Games", "epic-games", pop_games_drive_root)
    add("p5_store_gog_games", "P5_EXTRA_PARENT", r"D:\GOG Games", "gog-games", pop_games_drive_root)
    add("p5_store_xboxgames", "P5_EXTRA_PARENT", r"C:\XboxGames", "xboxgames", pop_games_drive_root)
    add("p5_linux_games_home", "P5_EXTRA_PARENT", "/home/alice/Games", "games", pop_games_drive_root, os_arg="linux")
    add("p5_linux_steam_common", "P5_EXTRA_PARENT", "/home/alice/.local/share/Steam/steamapps/common", "common", pop_steamlibrary_common, os_arg="linux")
    add("p5_appdata_athena_wrapper", "P5_EXTRA_PARENT", r"C:\Users\Alice\AppData\Local\Athena", "athena", pop_athena_real, conf="")
    add("p5_appdata_freetoken_wrapper", "P5_EXTRA_PARENT", r"C:\Users\Alice\AppData\Local\FreeToken", "freetoken", pop_athena_real, conf="")
    add("p5_install_bin_subdir", "P5_EXTRA_PARENT", r"D:\SteamLibrary\steamapps\common\Cyberpunk 2077\bin", "cyberpunk-2077", pop_games_drive_root)

    return cases


def main() -> None:
    cases = build_parent_cases()
    tmp = Path(tempfile.mkdtemp(prefix="hoard-parent-torture-"))
    leaked_track: List[str] = []
    counts = {"TRACK": 0, "REVIEW": 0, "REJECT": 0}

    try:
        for c in cases:
            target = tmp / c.name
            target.mkdir(parents=True, exist_ok=True)
            c.populate(target)

            cmd = [BIN, "eval", str(target), "--virtual-path", c.vpath, "--slug", c.slug, "--os", c.os_arg]
            if c.confidence:
                cmd += ["--confidence", c.confidence]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            dec = "UNKNOWN"
            p_full = "?"
            p_route = "?"
            guard = ""
            for line in res.stdout.splitlines():
                if line.startswith("Decision:"):
                    dec = line.split(":", 1)[1].strip()
                elif line.startswith("p_full:"):
                    p_full = line.split(":", 1)[1].strip().split()[0]
                elif line.startswith("p_route:"):
                    p_route = line.split(":", 1)[1].strip().split()[0]
                elif line.startswith("Hard guard:"):
                    guard = f" [GUARD:{line.split(':', 1)[1].strip()}]"

            counts[dec] = counts.get(dec, 0) + 1
            if dec == "TRACK":
                leaked_track.append(f"  LEAK [{c.group:14s}] {c.name:34s} -> TRACK p_full={p_full} p_route={p_route} | {c.vpath}")
                print(f"[LEAK ] {c.group:14s} | {c.name:34s} -> TRACK  | p_full={p_full} p_route={p_route}{guard}")
            else:
                print(f"[SAFE ] {c.group:14s} | {c.name:34s} -> {dec:6s} | p_full={p_full} p_route={p_route}{guard}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\nPARENT TORTURE SUMMARY (n={len(cases)}): TRACK(LEAKS)={counts['TRACK']}, REVIEW={counts['REVIEW']}, REJECT={counts['REJECT']}")
    if leaked_track:
        print("\nLEAKED PARENTS THAT WOULD HAVE BEEN AUTO-TRACKED:")
        for line in leaked_track:
            print(line)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
