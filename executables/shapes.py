"""Shapes of what is not a game, taught by structure rather than by name.

A model trained on names answers for names. On a Windows PC in Dec 2026 it called
Visual Studio's `vctip.exe` a game at p=0.958: its folder
(`MSVC/14.50.35717/bin/Hostx64/x64`, 20 executables and 45 libraries) was like nothing
in the training data, whose tool folders held at most 15, and its `bin/x64` path has
the shape of Factorio's. The families here put made-up names on real layouts (a
versioned toolchain tree, an app's sidecars, an installer in a temp folder, a heavy
workload that is not play), so the next program nobody listed lands in one of them.

`vctip` and `mspdbsrv` are kept out on purpose: the stress suite checks them as
programs the model has never seen.
"""

from __future__ import annotations

import math
import random
from typing import List, Sequence, Tuple

from executables.features import ExeDirContext, ProcessInput, OS_LINUX, OS_MACOS, OS_WINDOWS

# Real toolchain programs; their siblings in the same folders are the held-out test.
TOOL_NAMES = [
    "cl", "link", "lib", "ml64", "rc", "mt", "cvtres", "nmake", "msbuild", "csc",
    "vbcscompiler", "dotnet", "cc1", "cc1plus", "collect2", "ld", "as", "ar", "gcc",
    "clang", "lld", "rustc", "cargo", "rust-analyzer", "clippy-driver", "rustfmt", "go",
    "gopls", "javac", "kotlin-daemon", "gradle", "node", "esbuild", "tsc", "python3", "pip",
    "pytest", "git", "git-remote-https", "ssh", "gpg-agent", "perl", "make", "ninja",
    "cmake", "ctest", "meson", "protoc", "bazel", "dumpbin", "editbin", "undname", "pgomgr",
    "bscmake", "ifc", "llvm-symbolizer", "xdcmake", "pgosweep", "vcperf",
]
SYLLABLES_A = ["x", "z", "q", "k", "v", "m", "n", "r", "t", "p", "br", "gl", "dr", "st"]
SYLLABLES_B = ["ar", "or", "ix", "en", "ul", "em", "op", "ak", "yr", "os"]
TOOL_SUFFIXES = [
    "cc", "ld", "srv", "tip", "host", "dump", "gen", "pp", "mk", "sym", "opt", "cfg",
    "sync", "fmt", "lint", "pack", "prof", "trace", "cmf", "c", "as", "link",
]
TOOL_TAILS = ["", "", "", "-server", "-daemon", "-worker", "-agent", "-helper", "-driver", "-cli", "d"]
BUILD_PARENTS_WIN = [
    "cargo.exe", "rustc.exe", "link.exe", "cl.exe", "msbuild.exe", "devenv.exe",
    "cmake.exe", "ninja.exe", "node.exe", "python.exe", "dotnet.exe", "go.exe",
    "pwsh.exe", "powershell.exe", "cmd.exe", "conhost.exe", "Code.exe", "git.exe", "bash.exe",
]
BUILD_PARENTS_UNIX = [
    "cargo", "rustc", "make", "ninja", "cmake", "gcc", "clang", "node", "python3",
    "java", "gradle", "go", "bash", "zsh", "sh", "fish", "code", "git", "meson",
]
VENDOR_STEMS = [
    "Nimbus", "Orchid", "Basalt", "Kestrel", "Lattice", "Quill", "Tessel", "Ferrite",
    "Halyard", "Marlin", "Pylon", "Sorrel", "Juniper", "Corvid", "Argent", "Vesper",
]
PRODUCT_WORDS = ["SDK", "Toolkit", "Build Tools", "Compiler", "Runtime", "Kits", "Toolchain", "Platform Tools"]
APP_STEMS = [
    "Quillpad", "Nebula", "Lumen", "Prism", "Cobalt", "Meridian", "Beacon", "Vertex",
    "Orbit", "Cipher", "Relay", "Helix", "Cascade", "Summit", "Glacier", "Zephyr",
    "Scribe", "Ledger", "Canvas", "Pocket", "Vault", "Tandem", "Mosaic", "Fathom",
]
SIDECAR_SUFFIXES = [
    "Helper", " Helper (GPU)", " Helper (Renderer)", " Helper (Plugin)", "CrashHandler",
    "_crashpad_handler", "CrashReporter", "Updater", "Update", "-updater", "Telemetry",
    "-telemetry", "Service", "Svc", "Tray", "Agent", "Broker", "Notifier", "Host",
    "Monitor", "Daemon", "Worker", "Tip", "Feedback", "Reporter", "Elevate",
]
HEAVY_WORKLOADS = [
    # (proc, exe_path, os, parent)
    ("ffmpeg.exe", "C:/Program Files/ffmpeg/bin/ffmpeg.exe", OS_WINDOWS, "pwsh.exe"),
    ("HandBrakeCLI.exe", "C:/Program Files/HandBrake/HandBrakeCLI.exe", OS_WINDOWS, "HandBrake.exe"),
    ("blender.exe", "C:/Program Files/Blender Foundation/Blender 4.3/blender.exe", OS_WINDOWS, "explorer.exe"),
    ("Resolve.exe", "C:/Program Files/Blackmagic Design/DaVinci Resolve/Resolve.exe", OS_WINDOWS, "explorer.exe"),
    ("Adobe Premiere Pro.exe", "C:/Program Files/Adobe/Adobe Premiere Pro 2026/Adobe Premiere Pro.exe", OS_WINDOWS, "explorer.exe"),
    ("AfterFX.exe", "C:/Program Files/Adobe/Adobe After Effects 2026/Support Files/AfterFX.exe", OS_WINDOWS, "explorer.exe"),
    ("Photoshop.exe", "C:/Program Files/Adobe/Adobe Photoshop 2026/Photoshop.exe", OS_WINDOWS, "explorer.exe"),
    ("krita.exe", "C:/Program Files/Krita (x64)/bin/krita.exe", OS_WINDOWS, "explorer.exe"),
    ("VirtualBoxVM.exe", "C:/Program Files/Oracle/VirtualBox/VirtualBoxVM.exe", OS_WINDOWS, "VBoxSVC.exe"),
    ("vmware-vmx.exe", "C:/Program Files (x86)/VMware/VMware Workstation/x64/vmware-vmx.exe", OS_WINDOWS, "vmware.exe"),
    ("qemu-system-x86_64.exe", "C:/Program Files/qemu/qemu-system-x86_64.exe", OS_WINDOWS, "pwsh.exe"),
    ("com.docker.backend.exe", "C:/Program Files/Docker/Docker/resources/com.docker.backend.exe", OS_WINDOWS, "Docker Desktop.exe"),
    ("Cinebench.exe", "C:/Users/user/Downloads/Cinebench2024/Cinebench.exe", OS_WINDOWS, "explorer.exe"),
    ("prime95.exe", "C:/Users/user/Downloads/p95v3019b20/prime95.exe", OS_WINDOWS, "explorer.exe"),
    ("xmrig.exe", "C:/Users/user/xmrig-6.22/xmrig.exe", OS_WINDOWS, "cmd.exe"),
    ("MsMpEng.exe", "C:/ProgramData/Microsoft/Windows Defender/Platform/4.18.25010.11-0/MsMpEng.exe", OS_WINDOWS, "services.exe"),
    ("TiWorker.exe", "C:/Windows/WinSxS/amd64_microsoft-windows-servicingstack_31bf3856ad364e35_10.0.26100.2894_none_9c2fa5f7d1b7c9a1/TiWorker.exe", OS_WINDOWS, "svchost.exe"),
    ("7zG.exe", "C:/Program Files/7-Zip/7zG.exe", OS_WINDOWS, "explorer.exe"),
    ("qbittorrent.exe", "C:/Program Files/qBittorrent/qbittorrent.exe", OS_WINDOWS, "explorer.exe"),
    ("ffmpeg", "/usr/bin/ffmpeg", OS_LINUX, "bash"),
    ("blender", "/opt/blender-4.3/blender", OS_LINUX, "gnome-shell"),
    ("kdenlive", "/usr/bin/kdenlive", OS_LINUX, "plasmashell"),
    ("qemu-system-x86", "/usr/bin/qemu-system-x86_64", OS_LINUX, "libvirtd"),
    ("VirtualBoxVM", "/usr/lib/virtualbox/VirtualBoxVM", OS_LINUX, "VBoxSVC"),
    ("stress-ng", "/usr/bin/stress-ng", OS_LINUX, "bash"),
    ("HandBrakeCLI", "/usr/bin/HandBrakeCLI", OS_LINUX, "ghb"),
    ("transmission-gt", "/usr/bin/transmission-gtk", OS_LINUX, "gnome-shell"),
    ("ffmpeg", "/opt/homebrew/Cellar/ffmpeg/7.1/bin/ffmpeg", OS_MACOS, "zsh"),
    ("Blender", "/Applications/Blender.app/Contents/MacOS/Blender", OS_MACOS, "launchd"),
]
COMPANION_CHORES = [
    "Config", "ConfigTool", "Setup", "Settings", "Options", "VideoSettings", "Launcher",
    "CrashSender", "ErrorReporter", "BugReporter", "Patcher", "Updater", "Repair",
    "Editor", "ModTool", "ModLauncher", "Benchmark", "DedicatedServer", "Server",
    "Uninstall", "Register", "Activation", "Prereq", "Overlay", "Helper", "Selector",
    "Splash", "Converter", "Viewer", "Stats", "Trophies", "Unlocker", "LicenseCheck",
]
HEAVY_STEMS = ["render", "encode", "convert", "transcode", "train", "infer", "mine", "bench", "vm", "bake", "export", "index"]


def _rand_version(rng: random.Random) -> str:
    style = rng.random()
    if style < 0.3:
        return f"{rng.randint(10, 19)}.{rng.randint(0, 60)}.{rng.randint(10000, 40000)}"
    if style < 0.5:
        return f"10.0.{rng.randint(17000, 27000)}.0"
    if style < 0.7:
        return f"{rng.randint(1, 4)}.{rng.randint(0, 90)}.{rng.randint(0, 9)}"
    if style < 0.85:
        return f"{rng.randint(2019, 2027)}.{rng.randint(1, 4)}"
    return f"v{rng.randint(1, 30)}"


def _tool_name(rng: random.Random) -> str:
    if rng.random() < 0.45:
        return rng.choice(TOOL_NAMES)
    stem = rng.choice(SYLLABLES_A) + rng.choice(SYLLABLES_B)
    return stem + rng.choice(TOOL_SUFFIXES) + rng.choice(TOOL_TAILS)


def _log_uniform_int(rng: random.Random, lo: int, hi: int) -> int:
    return int(round(math.exp(rng.uniform(math.log(lo), math.log(hi)))))


def _toolbox_path(rng: random.Random, tool: str) -> Tuple[int, str, str]:
    """`(os, exe_path, proc_name)` for a program kept in a versioned toolchain tree."""
    vendor = rng.choice(VENDOR_STEMS)
    product = rng.choice(PRODUCT_WORDS)
    ver = _rand_version(rng)
    roll = rng.random()
    if roll < 0.55:
        arch = rng.choice(["x64", "x86", "arm64"])
        exe = f"{tool}.exe"
        shape = rng.randrange(7)
        if shape == 0:
            path = f"C:/Program Files/{vendor} {product}/{ver}/bin/Host{arch}/{arch}/{exe}"
        elif shape == 1:
            path = f"C:/Program Files (x86)/{vendor} Kits/{rng.randint(8, 11)}/bin/{ver}/{arch}/{exe}"
        elif shape == 2:
            path = f"C:/Program Files/{vendor}/usr/bin/{exe}"
        elif shape == 3:
            path = f"C:/{vendor.lower()}/{ver}/bin/{exe}"
        elif shape == 4:
            path = f"C:/Users/user/scoop/apps/{vendor.lower()}/{ver}/bin/{exe}"
        elif shape == 5:
            path = f"C:/Users/user/.{vendor.lower()}/toolchains/{ver}-x86_64-pc-windows-msvc/bin/{exe}"
        else:
            path = f"C:/Program Files/{vendor} {product}/{ver}/tools/{arch}/{exe}"
        return OS_WINDOWS, path, exe
    if roll < 0.88:
        shape = rng.randrange(6)
        if shape == 0:
            path = f"/usr/bin/{tool}"
        elif shape == 1:
            path = f"/usr/lib/{vendor.lower()}/{ver}/bin/{tool}"
        elif shape == 2:
            path = f"/usr/libexec/{vendor.lower()}/{tool}"
        elif shape == 3:
            path = f"/opt/{vendor.lower()}-{product.lower().replace(' ', '-')}/{ver}/bin/{tool}"
        elif shape == 4:
            path = f"/home/user/.{vendor.lower()}/toolchains/{ver}-x86_64-unknown-linux-gnu/bin/{tool}"
        else:
            path = f"/usr/lib/gcc/x86_64-linux-gnu/{rng.randint(9, 15)}/{tool}"
        return OS_LINUX, path, tool[:15]
    shape = rng.randrange(3)
    if shape == 0:
        path = f"/Library/Developer/CommandLineTools/usr/bin/{tool}"
    elif shape == 1:
        path = f"/opt/homebrew/Cellar/{vendor.lower()}/{ver}/bin/{tool}"
    else:
        path = f"/Applications/{vendor}.app/Contents/Developer/usr/bin/{tool}"
    return OS_MACOS, path, tool


def add_structural_families(
    rng: random.Random,
    launch_items: Sequence[Tuple[str, str, str]],
    samples: List[ProcessInput],
    labels: List[int],
    groups: List[str],
) -> None:
    def push(inp: ProcessInput, label: int, group: str) -> None:
        samples.append(inp)
        labels.append(label)
        groups.append(group)

    # ---- toolbox: a program among many in a versioned toolchain tree, run by a build
    for i in range(3200):
        tool = _tool_name(rng)
        os_kind, path, proc = _toolbox_path(rng, tool)
        crowded = rng.random() < 0.8
        siblings = _log_uniform_int(rng, 10, 250) if crowded else rng.randint(1, 6)
        build_parent = rng.random() < 0.85
        if os_kind == OS_WINDOWS:
            parent = rng.choice(BUILD_PARENTS_WIN) if build_parent else rng.choice(["explorer.exe", "services.exe"])
        else:
            parent = rng.choice(BUILD_PARENTS_UNIX) if build_parent else rng.choice(["systemd", "launchd", "gnome-shell"])
        push(ProcessInput(
            proc_name=proc,
            exe_path=path,
            parent_name=parent,
            os_kind=os_kind,
            cpu_pct=rng.uniform(0.0, 99.0),
            mem_mb=rng.uniform(3.0, 2500.0),
            age_after_boot_secs=rng.uniform(130.0, 80000.0),
            exe_size_bytes=rng.uniform(2e4, 8e7),
            in_ludusavi_launch=0.0,
            in_emulator_list=0.0,
            in_steam_index=0.0,
            dir_ctx=ExeDirContext(
                has_dev_toolchain=rng.random() < 0.4,
                dll_so_count=rng.randint(0, 90),
                exe_sibling_count=siblings,
            ),
        ), 0, f"toolbox:{i % 400}")

    # ---- sidecars: the helper, updater, crash reporter or service of any app
    for i in range(1800):
        app = rng.choice(APP_STEMS) + rng.choice(["", "", "Pro", "Studio", "Desk", "Sync", "Hub"])
        side = f"{app}{rng.choice(SIDECAR_SUFFIXES)}"
        roll = rng.random()
        if roll < 0.55:
            os_kind = OS_WINDOWS
            proc = f"{side}.exe"
            path = rng.choice([
                f"C:/Program Files/{app}/{proc}",
                f"C:/Users/user/AppData/Local/{app}/app-{_rand_version(rng)}/{proc}",
                f"C:/Program Files (x86)/Common Files/{rng.choice(VENDOR_STEMS)}/{app}/{proc}",
                f"C:/Users/user/AppData/Local/Programs/{app}/resources/{proc}",
            ])
            parent = f"{app}.exe" if rng.random() < 0.7 else rng.choice(["services.exe", "explorer.exe", "svchost.exe"])
        elif roll < 0.85:
            os_kind = OS_LINUX
            stem = side.lower().replace(" ", "-").replace("(", "").replace(")", "")
            proc = stem[:15]
            path = rng.choice([
                f"/opt/{app.lower()}/{stem}",
                f"/usr/lib/{app.lower()}/{stem}",
                f"/home/user/.local/share/{app.lower()}/bin/{stem}",
            ])
            parent = app.lower() if rng.random() < 0.7 else "systemd"
        else:
            os_kind = OS_MACOS
            proc = side
            path = f"/Applications/{app}.app/Contents/Frameworks/{side}.app/Contents/MacOS/{side}"
            parent = app if rng.random() < 0.7 else "launchd"
        kind_roll = rng.random()
        if kind_roll < 0.45:
            dc = ExeDirContext(has_electron_browser=True, dll_so_count=rng.randint(6, 30), exe_sibling_count=rng.randint(1, 6))
        else:
            dc = ExeDirContext(dll_so_count=rng.randint(0, 25), exe_sibling_count=rng.randint(1, 8))
        push(ProcessInput(
            proc_name=proc,
            exe_path=path,
            parent_name=parent,
            os_kind=os_kind,
            cpu_pct=rng.uniform(0.0, 60.0),
            mem_mb=rng.uniform(5.0, 1200.0),
            age_after_boot_secs=rng.uniform(5.0, 80000.0),
            exe_size_bytes=rng.uniform(5e4, 2e8),
            in_ludusavi_launch=0.0,
            in_emulator_list=0.0,
            in_steam_index=0.0,
            dir_ctx=dc,
        ), 0, f"sidecar:{i % 300}")

    # ---- installers: setup and update steps in temp, downloads, caches, redist folders
    games = [g for g in launch_items[:1500]] or [("demo-game", "Demo Game", "demo.exe")]
    for i in range(1400):
        app = rng.choice(APP_STEMS)
        ver = _rand_version(rng)
        roll = rng.random()
        in_game = False
        if roll < 0.6:
            os_kind = OS_WINDOWS
            name = rng.choice([
                f"{app}Setup.exe", f"{app}-{ver}-setup.exe", f"{app.lower()}_installer.exe",
                "setup.exe", "install.exe", "unins000.exe", f"{app}Setup.tmp", f"{app}Update.exe",
                "VC_redist.x64.exe", "dxsetup.exe", "DXSETUP.exe", "oalinst.exe", "dotNetFx48_Full_setup.exe",
            ])
            where = rng.random()
            if where < 0.3:
                path = f"C:/Users/user/AppData/Local/Temp/is-{rng.randint(10000, 99999)}.tmp/{name}"
                parent = rng.choice(["explorer.exe", f"{app}Setup.exe"])
            elif where < 0.5:
                path = f"C:/Users/user/Downloads/{name}"
                parent = rng.choice(["explorer.exe", "msedge.exe", "chrome.exe"])
            elif where < 0.65:
                path = f"C:/ProgramData/Package Cache/{{{rng.getrandbits(32):08X}-{rng.getrandbits(16):04X}}}/{name}"
                parent = rng.choice(["msiexec.exe", "explorer.exe"])
            elif where < 0.8:
                path = f"C:/Program Files (x86)/Common Files/{rng.choice(VENDOR_STEMS)}/{app} Update/{name}"
                parent = rng.choice(["services.exe", "svchost.exe", "explorer.exe"])
            else:
                slug, title, _ = rng.choice(games)
                folder = "".join(c for c in title if c not in '<>:"/\\|?*').strip() or slug
                sub = rng.choice(["_CommonRedist/vcredist/2022", "_CommonRedist/DirectX/Jun2010", "Redist", "_Installer", "redist/dotnet"])
                path = f"C:/SteamLibrary/steamapps/common/{folder}/{sub}/{name}"
                parent = "steam.exe"
                in_game = True
        else:
            os_kind = OS_LINUX
            name = rng.choice([f"{app.lower()}-installer", f"{app.lower()}-{ver}-installer.run", "install.sh", "setup", f"{app.lower()}-update"])
            path = rng.choice([
                f"/tmp/{app.lower()}-{rng.randint(1000, 9999)}/{name}",
                f"/home/user/Downloads/{name}",
                f"/var/cache/{app.lower()}/{name}",
            ])
            parent = rng.choice(["bash", "sh", "pkexec", "gnome-shell"])
        push(ProcessInput(
            proc_name=name[:15] if os_kind == OS_LINUX else name,
            exe_path=path,
            parent_name=parent,
            os_kind=os_kind,
            cpu_pct=rng.uniform(0.0, 80.0),
            mem_mb=rng.uniform(4.0, 600.0),
            age_after_boot_secs=rng.uniform(130.0, 80000.0),
            exe_size_bytes=rng.uniform(5e4, 2e8),
            in_ludusavi_launch=0.0,
            in_emulator_list=0.0,
            in_steam_index=1.0 if in_game and rng.random() < 0.5 else 0.0,
            dir_ctx=ExeDirContext(
                has_game_sdk=in_game and rng.random() < 0.3,
                dll_so_count=rng.randint(0, 8),
                exe_sibling_count=rng.randint(1, 6),
            ),
        ), 0, f"installer:{i % 250}")

    # ---- heavy work that is not play: media, 3D, VMs, benchmarks, mining, indexing
    for proc, path, os_kind, parent in HEAVY_WORKLOADS:
        for _ in range(30):
            push(ProcessInput(
                proc_name=proc[:15] if os_kind == OS_LINUX else proc,
                exe_path=path,
                parent_name=parent if rng.random() < 0.8 else rng.choice(["explorer.exe", "bash", "systemd"]),
                os_kind=os_kind,
                cpu_pct=rng.uniform(25.0, 99.0),
                mem_mb=rng.uniform(150.0, 12000.0),
                age_after_boot_secs=rng.uniform(130.0, 80000.0),
                exe_size_bytes=rng.uniform(2e5, 3e8),
                in_ludusavi_launch=0.0,
                in_emulator_list=0.0,
                in_steam_index=0.0,
                dir_ctx=ExeDirContext(dll_so_count=rng.randint(0, 60), exe_sibling_count=rng.randint(1, 12)),
            ), 0, f"heavy:{proc.lower()}")
    for i in range(600):
        app = rng.choice(APP_STEMS)
        stem = rng.choice(HEAVY_STEMS)
        win = rng.random() < 0.6
        proc = f"{app}{stem.capitalize()}.exe" if win else f"{app.lower()}-{stem}"[:15]
        path = (
            f"C:/Program Files/{app}/{proc}" if win else f"/opt/{app.lower()}/bin/{app.lower()}-{stem}"
        )
        push(ProcessInput(
            proc_name=proc,
            exe_path=path,
            parent_name=(f"{app}.exe" if win else app.lower()) if rng.random() < 0.6 else rng.choice(["explorer.exe", "bash"]),
            os_kind=OS_WINDOWS if win else OS_LINUX,
            cpu_pct=rng.uniform(25.0, 99.0),
            mem_mb=rng.uniform(150.0, 12000.0),
            age_after_boot_secs=rng.uniform(130.0, 80000.0),
            exe_size_bytes=rng.uniform(2e5, 3e8),
            in_ludusavi_launch=0.0,
            in_emulator_list=0.0,
            in_steam_index=0.0,
            dir_ctx=ExeDirContext(dll_so_count=rng.randint(0, 60), exe_sibling_count=rng.randint(1, 10)),
        ), 0, f"heavysynth:{i % 120}")

    # ---- companions: the small programs that ship next to a game and are not it.
    # Taught as a shape (a light, idle executable beside the game's own, started by
    # Steam or by the game, named for a chore) because a list of names only covers
    # the names: `achievements.exe` out of training scored 0.944 as a game.
    for i in range(2200):
        slug, title, base = rng.choice(games)
        folder = "".join(c for c in title if c not in '<>:"/\\|?*').strip() or slug
        stem = base.rsplit(".", 1)[0]
        chore = rng.choice(COMPANION_CHORES)
        name = rng.choice([chore, f"{stem}{chore}", f"{stem}_{chore}", f"{chore}{rng.choice(['', '64', '_x64', 'Tool'])}"])
        exe = f"{name}.exe"
        sub = rng.choice(["", "", "", "bin/", "Tools/", "Launcher/", "Engine/Binaries/Win64/", "redist/"])
        root = rng.choice(["C:/Program Files (x86)/Steam/steamapps/common", "D:/SteamLibrary/steamapps/common", "C:/Games", "C:/GOG Games"])
        push(ProcessInput(
            proc_name=exe,
            exe_path=f"{root}/{folder}/{sub}{exe}",
            parent_name=rng.choice(["steam.exe", "explorer.exe", base if base.lower().endswith(".exe") else f"{base}.exe"]),
            os_kind=OS_WINDOWS,
            cpu_pct=rng.uniform(0.0, 6.0) if rng.random() < 0.7 else rng.uniform(6.0, 40.0),
            mem_mb=rng.uniform(4.0, 250.0),
            age_after_boot_secs=rng.uniform(130.0, 80000.0),
            exe_size_bytes=rng.uniform(2e4, 8e6),
            in_ludusavi_launch=0.0,
            in_emulator_list=0.0,
            in_steam_index=1.0 if "steamapps" in root and rng.random() < 0.5 else 0.0,
            dir_ctx=ExeDirContext(
                has_unity=rng.random() < 0.2,
                has_game_sdk=rng.random() < 0.6,
                has_game_archives=rng.random() < 0.4,
                dll_so_count=rng.randint(0, 30),
                exe_sibling_count=rng.randint(2, 6),
            ),
        ), 0, f"companion:{chore.lower()}")

    # ---- namesakes: an app whose executable has a game's name
    # The catalogue matches on the file name alone, and with tens of thousands of
    # games one is always called like some browser, chat or editor. What gives the
    # app away is where it lives and what sits beside it, never the name.
    for i in range(1500):
        _slug, _title, base = launch_items[rng.randrange(len(launch_items))]
        stem = base.rsplit(".", 1)[0] if "." in base else base
        app = rng.choice(APP_STEMS) + rng.choice(["", " Browser", " Desktop", " Studio", " Player", " Connect"])
        vendor = rng.choice(VENDOR_STEMS) + rng.choice([" Software", " Labs", " Inc", "", " Systems"])
        roll = rng.random()
        if roll < 0.62:
            os_kind = OS_WINDOWS
            proc = f"{stem}.exe"
            path = rng.choice([
                f"C:/Program Files/{vendor}/{app}/Application/{proc}",
                f"C:/Program Files (x86)/{vendor}/{app}/Application/{proc}",
                f"C:/Users/user/AppData/Local/{vendor}/{app}/Application/{proc}",
                f"C:/Users/user/AppData/Local/Programs/{app}/{proc}",
                f"C:/Users/user/AppData/Local/{app}/app-{_rand_version(rng)}/{proc}",
                f"C:/Program Files/WindowsApps/{vendor.split()[0]}.{app.replace(' ', '')}_{_rand_version(rng)}_x64__8wekyb3d8bbwe/{proc}",
            ])
            parent = rng.choice([proc, proc, "explorer.exe", "svchost.exe", "sihost.exe", "RuntimeBroker.exe"])
        elif roll < 0.85:
            os_kind = OS_LINUX
            proc = stem.lower()[:15]
            low = app.lower().replace(" ", "-")
            path = rng.choice([
                f"/opt/{low}/{stem.lower()}",
                f"/usr/lib/{low}/{stem.lower()}",
                f"/usr/share/{low}/{stem.lower()}",
                f"/var/lib/flatpak/app/com.{vendor.split()[0].lower()}.{app.replace(' ', '')}/x86_64/stable/active/files/{low}/{stem.lower()}",
                f"/snap/{low}/{rng.randint(10, 400)}/{stem.lower()}",
            ])
            parent = rng.choice([proc, proc, "systemd", "gnome-shell", "plasmashell", "kwin_wayland"])
        else:
            os_kind = OS_MACOS
            proc = stem
            path = f"/Applications/{app}.app/Contents/MacOS/{stem}"
            parent = rng.choice([proc, "launchd", "launchd"])
        electron = rng.random() < 0.55
        push(ProcessInput(
            proc_name=proc,
            exe_path=path,
            parent_name=parent,
            os_kind=os_kind,
            cpu_pct=rng.uniform(0.0, 1.5) if rng.random() < 0.3 else rng.uniform(5.0, 99.0),
            mem_mb=rng.uniform(20.0, 4000.0),
            age_after_boot_secs=rng.uniform(0.0, 115.0) if rng.random() < 0.3 else rng.uniform(130.0, 80000.0),
            exe_size_bytes=rng.uniform(5e5, 4e8),
            in_ludusavi_launch=1.0 if rng.random() < 0.85 else float("nan"),
            in_emulator_list=0.0,
            in_steam_index=0.0,
            dir_ctx=ExeDirContext(
                has_electron_browser=electron,
                dll_so_count=rng.randint(6, 60) if electron and rng.random() < 0.6 else rng.randint(0, 6),
                exe_sibling_count=rng.randint(1, 6),
            ),
        ), 0, f"namesake:{i % 300}")

    # ---- and what a game looks like in those same places: `bin/x64`, `Binaries/Win64`,
    # many libraries next to few executables, started by a person or a launcher.
    for i, (slug, title, base) in enumerate(launch_items[:1800]):
        folder = "".join(c for c in title if c not in '<>:"/\\|?*').strip() or slug
        sub = rng.choice(["bin/x64", "bin/win64", "x64", "bin", "Binaries/Win64", "game/bin/win64", "Win64"])
        root = rng.choice(["C:/Games", "D:/Games", "D:/Juegos", "C:/GOG Games", "C:/SteamLibrary/steamapps/common", "E:/Steam/steamapps/common"])
        exe = base if base.lower().endswith(".exe") else f"{base}.exe"
        dll_heavy = rng.random() < 0.3
        push(ProcessInput(
            proc_name=exe,
            exe_path=f"{root}/{folder}/{sub}/{exe}",
            parent_name=rng.choice(["explorer.exe", "steam.exe", "GalaxyClient.exe", "EpicGamesLauncher.exe", "Playnite.DesktopApp.exe"]),
            os_kind=OS_WINDOWS,
            cpu_pct=rng.uniform(0.0, 2.0) if rng.random() < 0.15 else rng.uniform(8.0, 95.0),
            mem_mb=rng.uniform(60.0, 500.0) if rng.random() < 0.3 else rng.uniform(500.0, 8000.0),
            age_after_boot_secs=rng.uniform(180.0, 80000.0),
            exe_size_bytes=rng.uniform(1.5e5, 2.5e8),
            in_ludusavi_launch=1.0 if rng.random() > 0.5 else 0.0,
            in_emulator_list=0.0,
            in_steam_index=1.0 if "steamapps" in root and rng.random() > 0.35 else 0.0,
            dir_ctx=ExeDirContext(
                has_unity=rng.random() < 0.2,
                has_unreal=sub.lower().startswith("binaries"),
                has_game_sdk=rng.random() < 0.6,
                has_game_archives=rng.random() < 0.4,
                dll_so_count=rng.randint(20, 140) if dll_heavy else rng.randint(1, 30),
                exe_sibling_count=rng.randint(1, 8),
                has_save_subdir=rng.random() < 0.15,
            ),
        ), 1, f"game:{slug}")
