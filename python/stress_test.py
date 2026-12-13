"""On-disk test suite for the compiled Rust `hoard-triage` binary.

Builds synthetic directory trees in a temporary sandbox covering common save layouts,
emulators, engines, localized paths, macOS paths, and adversarial false positives,
then asserts the expected 3-way decisions (`TRACK`, `REVIEW`, `REJECT`).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_BIN = ROOT_DIR / "rust" / "target" / "release" / ("hoard-triage.exe" if os.name == "nt" else "hoard-triage")
BIN = os.environ.get("HOARD_TRIAGE_BIN", str(_DEFAULT_BIN))


@dataclass
class Case:
    name: str
    category: str
    rel_path: str
    slug: str
    confidence: str  # low | medium | high | ""
    catalog_exact: bool
    os_arg: str  # win | linux | mac
    allowed_decisions: Set[str]
    populate: Callable[[Path], None]


def mkfile(p: Path, size: int = 4096) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x00" * size)


def build_cases() -> List[Case]:
    cases: List[Case] = []

    # ---- real save layouts

    def pop_factorio(d: Path) -> None:
        for i in range(10):
            mkfile(d / f"_autosave{i}.zip", 120_000)
        mkfile(d / "player-data.json", 2_000)
    cases.append(Case("shape_factorio", "POS", "Users/Alice/AppData/Roaming/Factorio/saves", "factorio", "high", True, "win", {"TRACK"}, pop_factorio))

    def pop_skyrim(d: Path) -> None:
        for i in range(25):
            mkfile(d / f"Save{i}.ess", 40_000)
            mkfile(d / f"Save{i}.skse", 4_000)
    cases.append(Case("shape_skyrim", "POS", "Users/Alice/Documents/My Games/Skyrim Special Edition/Saves", "skyrim-special-edition", "high", True, "win", {"TRACK"}, pop_skyrim))

    def pop_swarm(d: Path) -> None:
        w = d / "SurvivalWorld"
        mkfile(w / "level.dat", 48_000)
        for i in range(60):
            mkfile(w / "region" / f"r.{i % 4}.{i}.mca", 4_096)
    cases.append(Case("shape_swarm_minecraft", "POS", "Users/Alice/AppData/Roaming/.minecraft/saves", "minecraft-java-edition", "medium", True, "win", {"TRACK", "REVIEW"}, pop_swarm))

    def pop_monolith(d: Path) -> None:
        mkfile(d / "world.sav", 2_000_000)
    cases.append(Case("shape_monolith", "POS", "Users/Alice/Documents/My Games/Valheim/worlds", "valheim", "high", True, "win", {"TRACK"}, pop_monolith))

    def pop_tiny(d: Path) -> None:
        mkfile(d / "save0.dat", 12_000)
        mkfile(d / "settings.cfg", 900)
    cases.append(Case("shape_tiny", "POS", "Users/Alice/AppData/LocalLow/IndieDev/TinyRPG/Saves", "tiny-rpg", "medium", True, "win", {"TRACK"}, pop_tiny))

    def pop_humanitz(d: Path) -> None:
        mkfile(d / "DedSave_ResGlobal.sav", 5_000)
        mkfile(d / "Save_ClanData.sav", 4_000)
        mkfile(d / "SavedSettings.sav", 3_000)
        mkfile(d / "SaveList" / "slot0.sav", 5_700)
    cases.append(Case("humanitz_small_sav", "POS", "Users/Alice/AppData/Local/HumanitZ/Saved/SaveGames", "humanitz", "medium", True, "win", {"TRACK"}, pop_humanitz))

    def pop_ue_sav(d: Path) -> None:
        for i in range(6):
            mkfile(d / f"session_{i}.sav", 150_000)
    cases.append(Case("unreal_codename_satisfactory", "POS", "Users/Alice/AppData/Local/FactoryGame/Saved/SaveGames", "satisfactory", "high", True, "win", {"TRACK"}, pop_ue_sav))
    cases.append(Case("unreal_acronym_stalker2", "POS", "Users/Alice/AppData/Local/Stalker2/Saved/STEAM/SaveGames", "s-t-a-l-k-e-r-2-heart-of-chornobyl", "high", True, "win", {"TRACK"}, pop_ue_sav))

    # Real save next to a SaveGamesBackup sibling; the real save must still track.
    def pop_wukong_real(d: Path) -> None:
        for i in range(4):
            mkfile(d / f"ArchiveSaveFile.{i}.sav", 180_000)
        bak = d.parent.parent / "SaveGamesBackup" / "01RealtimeBackup"
        for i in range(4):
            mkfile(bak / f"ArchiveSaveFile.{i}.sav", 180_000)
    cases.append(Case("wukong_real_save", "POS", "Games/steamapps/common/BlackMythWukong/b1/Saved/SaveGames/76561198000000001", "black-myth-wukong", "high", True, "win", {"TRACK"}, pop_wukong_real))

    def pop_gse_real(d: Path) -> None:
        for i in range(8):
            mkfile(d / "win64_save" / f"data00-{i}.bin", 250_000)
    cases.append(Case("gse_wrapper_real_save", "POS", "Users/Alice/AppData/Roaming/GSE Saves/3764200/remote", "resident-evil-requiem", "medium", False, "win", {"TRACK", "REVIEW"}, pop_gse_real))

    def pop_steamcloud(d: Path) -> None:
        for i in range(5):
            mkfile(d / f"slot{i}.sav", 32_000)
    cases.append(Case("steam_cloud_real", "POS", "Program Files (x86)/Steam/userdata/12345678/413150/remote", "stardew-valley", "high", True, "win", {"TRACK"}, pop_steamcloud))

    def pop_nested_2(d: Path) -> None:
        for i in range(4):
            mkfile(d / "profiles" / "slot1" / f"autosave{i}.sav", 50_000)
    cases.append(Case("nested_two_levels", "POS", "home/alice/.local/share/openttd/save", "openttd", "high", True, "linux", {"TRACK"}, pop_nested_2))

    cases.append(Case("multilingual_partidas", "POS", "Users/Alice/Documents/MiJuegoIndi/partidas", "mi-juego-indi", "medium", False, "win", {"TRACK", "REVIEW"}, pop_ue_sav))

    # Lone `backup/` folder with no non-backup sibling (Don't Starve Together layout).
    def pop_lone_backup(d: Path) -> None:
        for i in range(5):
            mkfile(d / f"cluster_{i}.sav", 25_000)
    cases.append(Case("lone_backup_dont_starve", "POS", "Users/Alice/Documents/Klei/DoNotStarveTogether/backup", "dont-starve-together", "high", True, "win", {"TRACK", "REVIEW"}, pop_lone_backup))

    def pop_fnv(d: Path) -> None:
        for i in range(12):
            mkfile(d / f"save_{i}.fos", 80_000)
    cases.append(Case("medium_rescue_fallout_nv", "POS", "Users/Alice/Documents/My Games/FalloutNV/Saves", "fallout-new-vegas", "medium", True, "win", {"TRACK"}, pop_fnv))

    cases.append(Case("proton_prefix_save", "POS", "home/alice/.steam/steam/steamapps/compatdata/977400/pfx/drive_c/users/steamuser/AppData/LocalLow/Computer Lunch/Cell to Singularity/Saves", "cell-to-singularity", "high", True, "linux", {"TRACK"}, pop_ue_sav))

    # Catalog exception: Space Marine 2 stores progression in Main/config/*.cfg; must not silent-reject.
    def pop_sm2(d: Path) -> None:
        for name in ["story_progression.cfg", "weapon_progression.cfg", "loadouts.cfg", "user_settings.cfg"]:
            mkfile(d / name, 4_000)
    cases.append(Case("catalog_exact_space_marine_2_cfg", "POS_OR_REV", "Users/Alice/AppData/Local/Saber/Space Marine 2/storage/steam/user/76561198000000001/Main/config", "warhammer-40-000-space-marine-ii", "high", True, "win", {"TRACK", "REVIEW"}, pop_sm2))

    def pop_repo(d: Path) -> None:
        for i in range(5):
            mkfile(d / f"REPO_SAVE_2026_{i}" / f"REPO_SAVE_{i}.es3", 20_000)
    cases.append(Case("hyphen_acronym_repo", "POS", "Users/Alice/AppData/LocalLow/semiwork/REPO/saves", "r-e-p-o", "high", True, "win", {"TRACK"}, pop_repo))

    cases.append(Case("macos_app_support_save", "POS", "Users/Alice/Library/Application Support/StardewValley/Saves", "stardew-valley", "high", True, "mac", {"TRACK"}, pop_ue_sav))

    # ---- adversarial hard negatives

    def pop_wukong_mirror(d: Path) -> None:
        mkfile(d.parent / "SaveGames" / "76561198000000001" / "ArchiveSaveFile.1.sav", 180_000)
        for i in range(6):
            mkfile(d / f"20260820_120{i}" / "ArchiveSaveFile.1.sav", 180_000)
    cases.append(Case("neg_wukong_mirror", "NEG", "Games/steamapps/common/BlackMythWukong/b1/Saved/SaveGamesBackup", "black-myth-wukong", "high", True, "win", {"REJECT"}, pop_wukong_mirror))

    def pop_sib_backup(d: Path) -> None:
        mkfile(d.parent / "Profiles" / "slot1.sav", 30_000)
        for i in range(4):
            mkfile(d / f"slot{i}.sav", 30_000)
    cases.append(Case("neg_sibling_profiles_backup", "NEG", "Users/Alice/AppData/LocalLow/Empyrean/House Flipper/Profiles.backup", "house-flipper", "high", True, "win", {"REJECT"}, pop_sib_backup))

    def pop_sib_old(d: Path) -> None:
        mkfile(d.parent / "Saves" / "slot1.sav", 30_000)
        for i in range(4):
            mkfile(d / f"slot{i}.sav", 30_000)
    cases.append(Case("neg_sibling_saves_old", "NEG", "Users/Alice/Documents/My Games/SomeRPG/Saves_Old", "some-rpg", "medium", False, "win", {"REJECT"}, pop_sib_old))

    def pop_fortnite_saved(d: Path) -> None:
        mkfile(d / "Config" / "WindowsClient" / "GameUserSettings.ini", 3_000)
        mkfile(d / "Logs" / "FortniteGame.log", 200_000)
        mkfile(d / "WebCache" / "cache0.bin", 500_000)
    cases.append(Case("neg_unreal_saved_no_savegames", "NEG", "Users/Alice/AppData/Local/FortniteGame/Saved", "fortnite", "high", True, "win", {"REJECT"}, pop_fortnite_saved))

    def pop_unity_install(d: Path) -> None:
        mkfile(d / "UnityPlayer.dll", 100_000)
        mkfile(d / "HollowKnight.exe", 50_000)
        mkfile(d / "HollowKnight_Data" / "Managed" / "Assembly-CSharp.dll", 50_000)
    cases.append(Case("neg_unity_install", "NEG", "Games/steamapps/common/Hollow Knight", "hollow-knight", "high", True, "win", {"REJECT"}, pop_unity_install))

    def pop_unreal_install(d: Path) -> None:
        mkfile(d / "Engine" / "Binaries" / "Win64" / "UE5.dll", 50_000)
        mkfile(d / "Content" / "Paks" / "pakchunk0.pak", 200_000)
    cases.append(Case("neg_unreal_install", "NEG", "Games/steamapps/common/Sifu", "sifu", "high", True, "win", {"REJECT"}, pop_unreal_install))

    def pop_repack_installer(d: Path) -> None:
        mkfile(d / "setup.exe", 50_000)
        mkfile(d / "fg-01.bin", 200_000)
        mkfile(d / "fg-02.bin", 200_000)
    cases.append(Case("neg_repack_installer", "NEG", "Users/Alice/Downloads/FitGirl-Game", "some-game", "medium", False, "win", {"REJECT"}, pop_repack_installer))

    def pop_repack_wrapper(d: Path) -> None:
        mkfile(d / "Run Me!.bat", 200)
        mkfile(d / "AnkerGames.url", 100)
        mkfile(d / "Teardown" / "UnityPlayer.dll", 100_000)
        mkfile(d / "Teardown" / "Teardown_Data" / "Managed" / "a.dll", 10_000)
    cases.append(Case("neg_repack_wrapper_1lvl", "NEG", "Games/AnkerGames_Teardown", "teardown", "high", False, "win", {"REJECT"}, pop_repack_wrapper))

    def pop_wine_prefix(d: Path) -> None:
        (d / "drive_c").mkdir(parents=True, exist_ok=True)
        (d / "dosdevices").mkdir(parents=True, exist_ok=True)
        mkfile(d / "system.reg", 50_000)
    cases.append(Case("neg_whole_wine_prefix", "NEG", "home/alice/.steam/steam/steamapps/compatdata/423230/pfx", "furi", "high", False, "linux", {"REJECT"}, pop_wine_prefix))

    def pop_cache(d: Path) -> None:
        for i in range(10):
            mkfile(d / f"shader_{i}.cache", 50_000)
    cases.append(Case("neg_savecache_dir", "NEG", "Users/Alice/AppData/Local/SomeGame/SaveCache", "some-game", "medium", False, "win", {"REJECT"}, pop_cache))
    cases.append(Case("neg_prefixed_dx12cache", "NEG", "Users/Alice/AppData/Local/Ubisoft/AnvilDX12Cache", "assassins-creed", "medium", False, "win", {"REJECT"}, pop_cache))

    # Recent .dmp and .tmp files must stay excluded from homogeneous-ext detection.
    def pop_crashdumps(d: Path) -> None:
        for i in range(12):
            mkfile(d / f"crash_{i}.dmp", 80_000)
    cases.append(Case("neg_crashdumps_dmp", "NEG", "Users/Alice/AppData/Local/MyGame/CrashDumps", "my-game", "medium", False, "win", {"REJECT"}, pop_crashdumps))

    def pop_bak_tmp_logs(d: Path) -> None:
        for i in range(15):
            mkfile(d / f"run_{i}.tmp", 4_000)
    cases.append(Case("neg_logs_tmp_files", "NEG", "Users/Alice/AppData/Local/MyGame/Logs", "my-game", "medium", False, "win", {"REJECT"}, pop_bak_tmp_logs))

    def pop_screenshots(d: Path) -> None:
        for i in range(15):
            mkfile(d / f"shot_{i}.png", 250_000)
    cases.append(Case("neg_screenshots_only_in_saves", "NEG", "Users/Alice/Documents/My Games/PhotoGame/Saves", "photo-game", "high", True, "win", {"REJECT"}, pop_screenshots))

    def pop_config_only(d: Path) -> None:
        for name in ["Engine.ini", "GameUserSettings.ini", "Input.ini", "Scalability.ini"]:
            mkfile(d / name, 1_500)
    cases.append(Case("neg_config_windowsnoeditor", "NEG", "Users/Alice/AppData/Local/MyGame/Saved/Config/WindowsNoEditor", "my-game", "medium", False, "win", {"REJECT"}, pop_config_only))

    def pop_wrapper_settings(d: Path) -> None:
        mkfile(d / "account_name.txt", 20)
        mkfile(d / "user_steam_id.txt", 20)
    cases.append(Case("neg_gse_saves_settings", "NEG", "Users/Alice/AppData/Roaming/GSE Saves/settings", "settings", "medium", False, "win", {"REJECT"}, pop_wrapper_settings))
    cases.append(Case("neg_gse_saves_root", "NEG", "Users/Alice/AppData/Roaming/GSE Saves", "gse-saves", "medium", False, "win", {"REJECT"}, pop_wrapper_settings))

    def pop_emu_root(d: Path) -> None:
        mkfile(d / "README.txt", 100)
    cases.append(Case("neg_emulator_root_rpcs3", "NEG", "home/alice/.local/share/rpcs3/dev_hdd0/savedata", "dev-hdd0", "medium", False, "linux", {"REJECT"}, pop_emu_root))

    cases.append(Case("neg_dangerous_documents", "NEG", "Users/Alice/Documents", "some-game", "high", False, "win", {"REJECT"}, pop_tiny))
    cases.append(Case("neg_dangerous_windows_temp", "NEG", "Windows/Temp/Sysceo", "sol-cesto", "high", False, "win", {"REJECT"}, pop_tiny))
    cases.append(Case("neg_macos_app_support_root", "NEG", "Users/Alice/Library/Application Support", "some-game", "high", False, "mac", {"REJECT"}, pop_tiny))

    def pop_minimap(d: Path) -> None:
        mkfile(d / "map_0.dat", 36_000)
        mkfile(d / "map_1.dat", 36_000)
    cases.append(Case("neg_humanitz_minimap", "NEG_OR_REV", "Users/Alice/AppData/Local/HumanitZ/Saved/Minimap", "humanitz", "medium", False, "win", {"REJECT", "REVIEW"}, pop_minimap))

    def pop_unity_data_only(d: Path) -> None:
        mkfile(d / "globalgamemanagers", 100_000)
        mkfile(d / "resources.assets", 200_000)
    cases.append(Case("neg_unity_data_subdir", "NEG", "Games/steamapps/common/Nobody/Nobody_Data", "nobody", "low", False, "win", {"REJECT"}, pop_unity_data_only))

    # ---- ambiguous and wait cases

    def pop_empty(d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
    cases.append(Case("wait_empty_real_save", "WAIT", "Games/steamapps/common/Doki Doki Literature Club/game/saves", "doki-doki-literature-club", "high", True, "win", {"REVIEW"}, pop_empty))
    cases.append(Case("wait_wrong_game_slug", "WAIT", "Users/Alice/Saved Games/Surviving Mars Relaunched", "horizon-forbidden-west", "medium", False, "win", {"REVIEW", "REJECT"}, pop_ue_sav))

    def pop_gse_stub(d: Path) -> None:
        mkfile(d / "steam_autocloud.vdf", 40)
        mkfile(d / "settings" / "user.txt", 30)
    cases.append(Case("wait_gse_tiny_stub", "WAIT", "Users/Alice/AppData/Roaming/GSE Saves/1426450", "age-of-darkness-final-stand", "low", False, "win", {"REJECT", "REVIEW"}, pop_gse_stub))

    def pop_cp_stub(d: Path) -> None:
        mkfile(d / "user.gls", 228)
    cases.append(Case("wait_cyberpunk_stub", "WAIT", "Users/Alice/Saved Games/CD Projekt Red/Cyberpunk 2077", "cyberpunk-2077", "medium", False, "win", {"REJECT", "REVIEW"}, pop_cp_stub))

    # ---- emulators, engines, mods, unicode, and non-game folders

    def pop_rpcs3_title(d: Path) -> None:
        mkfile(d / "PARAM.SFO", 2_000)
        mkfile(d / "USR-DATA", 120_000)
        mkfile(d / "ICON0.PNG", 18_000)
    cases.append(Case("emu_rpcs3_title_save", "POS", "Users/Alice/AppData/Roaming/RPCS3/dev_hdd0/home/00000001/savedata/BLUS30443", "demons-souls", "high", True, "win", {"TRACK", "REVIEW"}, pop_rpcs3_title))

    def pop_pcsx2(d: Path) -> None:
        mkfile(d / "Mcd001.ps2", 8_388_608)
        mkfile(d / "Mcd002.ps2", 8_388_608)
    cases.append(Case("emu_pcsx2_memcards", "POS", "Users/Alice/Documents/PCSX2/memcards", "pcsx2", "high", True, "win", {"TRACK"}, pop_pcsx2))

    def pop_retroarch(d: Path) -> None:
        for g in ["Super Metroid", "Chrono Trigger", "EarthBound", "Castlevania"]:
            mkfile(d / f"{g}.srm", 32_768)
    cases.append(Case("emu_retroarch_srm", "POS", "Users/Alice/AppData/Roaming/RetroArch/saves", "retroarch", "high", True, "win", {"TRACK"}, pop_retroarch))

    def pop_dolphin(d: Path) -> None:
        for i in range(4):
            mkfile(d / f"01-GALE-slot{i}.gci", 65_536)
    cases.append(Case("emu_dolphin_gci", "POS", "Users/Alice/Documents/Dolphin Emulator/GC/USA/Card A", "dolphin", "high", True, "win", {"TRACK"}, pop_dolphin))

    def pop_switch(d: Path) -> None:
        mkfile(d / "progress.sav", 400_000)
        mkfile(d / "caption.sav", 80_000)
        mkfile(d / "option.sav", 16_000)
    cases.append(Case("emu_ryujinx_save", "POS", "Users/Alice/AppData/Roaming/Ryujinx/bis/user/save/0000000000000001/0", "zelda-totk", "high", True, "win", {"TRACK"}, pop_switch))

    def pop_renpy(d: Path) -> None:
        mkfile(d / "persistent", 24_000)
        for i in range(5):
            mkfile(d / f"1-{i}-LT1.save", 48_000)
    cases.append(Case("engine_renpy_save", "POS", "Users/Alice/AppData/Roaming/RenPy/KatawaShoujo-1234", "katawa-shoujo", "high", True, "win", {"TRACK"}, pop_renpy))

    def pop_rpgmaker(d: Path) -> None:
        for i in range(6):
            mkfile(d / f"file{i}.rpgsave", 32_000)
        mkfile(d / "global.rpgsave", 4_000)
    cases.append(Case("engine_rpgmaker_rpgsave", "POS", "Games/steamapps/common/OMORI/www/save", "omori", "medium", True, "win", {"TRACK"}, pop_rpgmaker))

    def pop_godot_sqlite(d: Path) -> None:
        mkfile(d / "world.sqlite", 180_000)
        mkfile(d / "player.db", 45_000)
        mkfile(d / "settings.cfg", 1_200)
    cases.append(Case("engine_godot_sqlite_save", "POS", "Users/Alice/AppData/Roaming/Godot/app_userdata/Dome Keeper", "dome-keeper", "medium", True, "win", {"TRACK", "REVIEW"}, pop_godot_sqlite))

    def pop_ksp(d: Path) -> None:
        mkfile(d / "Career1" / "persistent.sfs", 400_000)
        mkfile(d / "Career1" / "quicksave.sfs", 400_000)
        for i in range(25):
            mkfile(d / "Career1" / "Ships" / f"Rocket_{i}.craft", 12_000)
    cases.append(Case("engine_ksp_sfs_craft", "POS", "Program Files (x86)/Steam/steamapps/common/Kerbal Space Program/saves", "kerbal-space-program", "high", True, "win", {"TRACK"}, pop_ksp))

    def pop_paradox_ck3(d: Path) -> None:
        for i in range(5):
            mkfile(d / f"ironman_{i}.ck3", 2_000_000)
    cases.append(Case("onedrive_localized_paradox_ck3", "POS", "Users/Alice/OneDrive/Documentos/Paradox Interactive/Crusader Kings III/save games", "crusader-kings-iii", "medium", True, "win", {"TRACK"}, pop_paradox_ck3))

    cases.append(Case("unicode_cjk_save", "POS", "Users/Alice/Documents/龍が如く/セーブ", "yakuza-0", "medium", True, "win", {"TRACK"}, pop_ue_sav))

    def pop_teardown(d: Path) -> None:
        mkfile(d / "savegame.xml", 8_000)
        mkfile(d / "mods" / "huge_map" / "map.vox", 500_000)
    cases.append(Case("teardown_save_with_mods_sibling", "POS_OR_REV", "Users/Alice/AppData/Local/Teardown", "teardown", "high", True, "win", {"TRACK", "REVIEW"}, pop_teardown))

    def pop_fallout_container(d: Path) -> None:
        mkfile(d / "Fallout4.ini", 4_000)
        for i in range(5):
            mkfile(d / "Saves" / f"Save_{i}.fos", 80_000)
    cases.append(Case("container_parent_with_saves_child", "WAIT", "Users/Alice/Documents/My Games/Fallout4", "fallout-4", "", False, "win", {"REVIEW", "REJECT"}, pop_fallout_container))

    def pop_vendor_blobs(d: Path) -> None:
        for i in range(20):
            mkfile(d / "Cache" / f"blob_{i}.dxil", 40_000)
    cases.append(Case("neg_win_appdata_amd", "NEG", "Users/Alice/AppData/Local/AMD", "amd", "", False, "win", {"REJECT"}, pop_vendor_blobs))
    cases.append(Case("neg_win_appdata_nvidia", "NEG", "Users/Alice/AppData/Local/NVIDIA", "nvidia", "", False, "win", {"REJECT"}, pop_vendor_blobs))
    cases.append(Case("neg_win_appdata_brave", "NEG", "Users/Alice/AppData/Local/BraveSoftware", "bravesoftware", "", False, "win", {"REJECT"}, pop_vendor_blobs))
    cases.append(Case("neg_win_appdata_syncthing", "NEG", "Users/Alice/AppData/Local/Syncthing", "syncthing", "", False, "win", {"REJECT"}, pop_vendor_blobs))
    cases.append(Case("neg_win_appdata_packages", "NEG", "Users/Alice/AppData/Local/Packages", "packages", "", False, "win", {"REJECT"}, pop_vendor_blobs))
    cases.append(Case("neg_win_appdata_programs", "NEG", "Users/Alice/AppData/Local/Programs", "programs", "", False, "win", {"REJECT"}, pop_vendor_blobs))
    cases.append(Case("neg_win_appdata_reverse_dns", "NEG", "Users/Alice/AppData/Local/dev.hoard.desktop", "dev-hoard-desktop", "", False, "win", {"REJECT"}, pop_vendor_blobs))
    cases.append(Case("neg_win_appdata_updater", "NEG", "Users/Alice/AppData/Local/obsidian-updater", "obsidian-updater", "", False, "win", {"REJECT"}, pop_vendor_blobs))
    cases.append(Case("neg_win_appdata_ubisoft_launcher", "NEG", "Users/Alice/AppData/Local/Ubisoft Game Launcher", "ubisoft-game-launcher", "", False, "win", {"REJECT"}, pop_vendor_blobs))
    cases.append(Case("neg_shared_engine_root_renpy", "NEG", "Users/Alice/AppData/Roaming/RenPy", "renpy", "", False, "win", {"REJECT"}, pop_renpy))
    cases.append(Case("neg_foreign_replays_dir", "NEG", "Users/Alice/Documents/My Games/Offworld/Replays", "offworld", "", False, "win", {"REJECT"}, pop_minimap))
    cases.append(Case("neg_foreign_mods_dir", "NEG", "Users/Alice/Documents/My Games/Offworld/Mods", "offworld", "", False, "win", {"REJECT"}, pop_minimap))
    cases.append(Case("neg_goldberg_uplayemu_root", "NEG", "Users/Alice/AppData/Roaming/Goldberg UplayEmu Saves", "goldberg-uplayemu-saves", "", False, "win", {"REJECT"}, pop_wrapper_settings))
    cases.append(Case("neg_minecraft_libraries", "NEG", "Users/Alice/AppData/Roaming/.minecraft/libraries", "libraries", "", False, "win", {"REJECT"}, pop_vendor_blobs))
    cases.append(Case("neg_minecraft_resourcepacks", "NEG", "Users/Alice/AppData/Roaming/.minecraft/resourcepacks", "resourcepacks", "", False, "win", {"REJECT"}, pop_vendor_blobs))
    cases.append(Case("neg_minecraft_shaderpacks", "NEG", "Users/Alice/AppData/Roaming/.minecraft/shaderpacks", "shaderpacks", "", False, "win", {"REJECT"}, pop_vendor_blobs))
    cases.append(Case("neg_minecraft_stats", "NEG", "Users/Alice/AppData/Roaming/.minecraft/stats", "stats", "", False, "win", {"REJECT"}, pop_config_only))
    cases.append(Case("neg_appdata_obsidian_webstorage", "NEG", "Users/Alice/AppData/Roaming/obsidian/WebStorage", "webstorage", "", False, "win", {"REJECT"}, pop_vendor_blobs))
    cases.append(Case("neg_appdata_vortex_metadb", "NEG", "Users/Alice/AppData/Roaming/Vortex/metadb", "metadb", "", False, "win", {"REJECT"}, pop_vendor_blobs))
    cases.append(Case("neg_appdata_vortex_loot", "NEG", "Users/Alice/AppData/Roaming/Vortex/loot_prelude", "loot-prelude", "", False, "win", {"REJECT"}, pop_vendor_blobs))
    cases.append(Case("neg_appdata_autoclicker_aclib", "NEG", "Users/Alice/AppData/Roaming/OP Auto Clicker/aclib", "aclib", "", False, "win", {"REJECT"}, pop_vendor_blobs))
    cases.append(Case("neg_appdata_claude_code_router", "NEG", "Users/Alice/AppData/Roaming/claude-code-router", "claude-code-router", "", False, "win", {"REJECT"}, pop_vendor_blobs))

    def pop_unity_json_save(d: Path) -> None:
        mkfile(d / "Player.log", 8_000)
        mkfile(d / "Player-prev.log", 8_000)
        mkfile(d / "save_slot_0.json", 12_000)
    cases.append(Case("unity_locallow_json_save", "POS_OR_REV", "Users/Alice/AppData/LocalLow/Kwalee/ShiftAtMidnight", "shift-at-midnight", "", False, "win", {"TRACK", "REVIEW"}, pop_unity_json_save))

    return cases


def make_virtual_path(rel_path: str, os_arg: str) -> str:
    if os_arg == "win":
        return "C:\\" + rel_path.replace("/", "\\")
    return "/" + rel_path.lstrip("/")


def run_eval(path: Path, c: Case) -> Tuple[str, str]:
    vpath = make_virtual_path(c.rel_path, c.os_arg)
    cmd = [BIN, "eval", str(path), "--virtual-path", vpath, "--slug", c.slug, "--os", c.os_arg]
    if c.confidence:
        cmd += ["--confidence", c.confidence]
    if c.catalog_exact:
        cmd += ["--catalog-exact"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    decision = "UNKNOWN"
    p_full = "?"
    p_route = "?"
    guard = ""
    for line in res.stdout.splitlines():
        if line.startswith("Decision:"):
            decision = line.split(":", 1)[1].strip()
        elif line.startswith("p_full:"):
            p_full = line.split(":", 1)[1].strip().split()[0]
        elif line.startswith("p_route:"):
            p_route = line.split(":", 1)[1].strip().split()[0]
        elif line.startswith("Hard guard:"):
            guard = f" [GUARD:{line.split(':', 1)[1].strip()}]"
    return decision, f"p_full={p_full} p_route={p_route}{guard}"


def main() -> None:
    cases = build_cases()
    tmp = Path(tempfile.mkdtemp(prefix="hoard-triage-stress-"))
    passed = 0
    failed = 0
    failures: List[str] = []

    try:
        for c in cases:
            # Isolate each case in its own sandbox so sibling directories never collide.
            sandbox = tmp / c.name
            target = sandbox / c.rel_path
            target.mkdir(parents=True, exist_ok=True)
            c.populate(target)

            dec, detail = run_eval(target, c)
            ok = dec in c.allowed_decisions
            mark = "PASS" if ok else "FAIL"
            if ok:
                passed += 1
            else:
                failed += 1
                failures.append(f"  {c.name}: got {dec}, expected {sorted(c.allowed_decisions)} ({detail})")
            print(f"[{mark}] {c.category:10s} | {c.name:34s} -> {dec:6s} (want {'/'.join(sorted(c.allowed_decisions)):13s}) | {detail}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\nSTRESS TEST RESULT: {passed}/{len(cases)} passed, {failed} failed")
    if failures:
        print("FAILURES:")
        for f in failures:
            print(f)
        sys.exit(1)


if __name__ == "__main__":
    main()
