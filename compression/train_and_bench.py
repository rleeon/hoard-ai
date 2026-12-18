"""Train unified generic AI #3 (`hoard_compress.bin`, `HCMP` v1, schema v3).

Trained purely over generic file structures (text, zero-free and zero-heavy
structured binaries, mixed header+body composites, pre-compressed media/crypto,
ZIP / embedded-ZIP / GZIP / ZLIB / chunked-zlib containers, small-file batches,
SimHash delta pairs, and large FastCDC blobs) with real `zstd` ground-truth
validation so the model generalizes to arbitrary files rather than specific games.
"""

from __future__ import annotations

import io
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.flat_model import flatten_multiclass_lgb
from compression.features import (
    ACTION_DELTA_RAW,
    ACTION_FASTCDC,
    ACTION_HIGH_RATIO,
    ACTION_NAMES,
    ACTION_RAW,
    ACTION_SOLID_PACK,
    ACTION_UNWRAP_PREFLATE,
    ACTION_ZSTD_FAST,
    COMPRESS_BUILD_ID,
    COMPRESS_FEATURE_NAMES,
    COMPRESS_SCHEMA_VERSION,
    FASTCDC_MIN_BYTES,
    KNOWN_COMPRESSED_EXTS,
    MAGIC_ARCHIVE_OTHER,
    MAGIC_GZIP,
    MAGIC_IMAGE,
    MAGIC_MEDIA,
    MAGIC_SQLITE,
    MAGIC_TEXT,
    MAGIC_UNKNOWN,
    MAGIC_UNREAL_GVAS,
    MAGIC_ZIP,
    MAGIC_ZLIB,
    MAGIC_ZSTD,
    SMALL_FILE_FLOOR,
    FileProbe,
    detect_magic_kind,
    entropy_bucket,
    entropy_bucket_from_value,
    extract_compress_features,
    probe_bytes,
)
from compression.memory import CompressionMemory
from compression.model import NUM_CLASSES, CompressCapabilities, CompressModel

MODEL_DIR = ROOT_DIR / "models"
DEFLATE_LEVELS = (6, 9, 1, 5, 4, 3, 2, 7, 8)


# ---- real zstd helpers

def zstd_compress_bytes(data: bytes, level: int = 3) -> Tuple[bytes, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["zstd", f"-{level}", "-q", "-c", "--no-progress"],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return proc.stdout, dt_ms


def zstd_patch_bytes(base_path: Path, new_data: bytes, level: int = 3) -> Tuple[bytes, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            "zstd",
            f"-{level}",
            "--long=27",
            f"--patch-from={base_path}",
            f"--stream-size={len(new_data)}",
            "-q",
            "-c",
            "--no-progress",
        ],
        input=new_data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return proc.stdout, dt_ms


def _make_zip_with_deflate(
    name: str,
    payload: bytes,
    level: int,
    mem: int,
    strategy: int = zlib.Z_DEFAULT_STRATEGY,
    prefix: bytes = b"",
) -> bytes:
    c = zlib.compressobj(level, zlib.DEFLATED, -15, mem, strategy)
    comp = c.compress(payload) + c.flush(zlib.Z_FINISH)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    fn = name.encode("utf-8")
    local_hdr = struct.pack(
        "<4sHHHHHIIIHH",
        b"PK\x03\x04", 20, 0, 8, 0, 0, crc, len(comp), len(payload), len(fn), 0,
    ) + fn
    cd_offset = len(local_hdr) + len(comp)
    cd_hdr = struct.pack(
        "<4sHHHHHHIIIHHHHHII",
        b"PK\x01\x02", 20, 20, 0, 8, 0, 0, crc, len(comp), len(payload),
        len(fn), 0, 0, 0, 0, 0, 0,
    ) + fn
    eocd = struct.pack("<4sHHHHIIH", b"PK\x05\x06", 0, 0, 1, 1, len(cd_hdr), cd_offset, 0)
    return prefix + local_hdr + comp + cd_hdr + eocd


# ---- generic synthetic byte generators (real codec measured anchors + full-spectrum coverage)

def _gen_real_byte_samples(seed: int = 101) -> List[Tuple[str, str, bytes]]:
    """Build diverse generic file payloads and probe them through the exact byte feature pipeline."""
    rng = random.Random(seed)
    out: List[Tuple[str, str, bytes]] = []

    # 1. Zero-free UTF-8 JSON / XML / logs / CSV (zero_ratio = 0.0)
    for k in range(25):
        rows = [
            f'{{"id":{i},"v":{rng.randint(1,9999)},"k":"tok_{i % (8 + k)}","s":"{chr(65 + (i % 26)) * 4}"}}\n'
            for i in range(450 + k * 25)
        ]
        out.append((f"real_text:{k}", rng.choice(["json", "xml", "txt", "csv", "log", ""]), "".join(rows).encode()))

    # 2. Zero-free and low-zero packed binary structs (explicitly prevents zero_ratio shortcuts)
    for k in range(30):
        buf = bytearray()
        mask = 0x3F if k % 3 == 0 else (0xFF if k % 3 == 1 else 0xFFF)
        for i in range(9000):
            # Mix non-zero ASCII/binary bytes so zero_ratio stays near 0.0..0.04
            a = 0x11111111 + ((i * 7 + k) & mask)
            b = 0x41424344 + (i % (17 + k))
            buf.extend(struct.pack("<II", a, b))
        out.append((f"real_bin_nozero:{k}", rng.choice(["bin", "dat", "bak", "sav", ""]), bytes(buf)))

    # 3. High-entropy header (e.g. uncompressed RGB bitmap or noisy metadata) + structured binary body
    for k in range(25):
        head_noise = bytes(rng.randrange(1, 255) for _ in range(16384))
        body = bytearray()
        for i in range(12000):
            body.extend(struct.pack("<III", 0x01010101 + (i // 4), (i * 13) & 0x3FF, 0x2020 + (i % 64)))
        out.append((f"real_mixed_head:{k}", rng.choice(["fos", "bak", "sav", "bin", "dat"]), head_noise + bytes(body)))

    # 4. Moderately noisy binary (entropy 6.2..7.4, still 15-40% compressible)
    for k in range(25):
        vocab = [rng.randrange(1, 255) for _ in range(32 + (k * 4) % 96)]
        pat = bytes(rng.choice(vocab) for _ in range(128))
        buf = bytearray()
        for _ in range(512):
            if rng.random() < 0.65:
                buf.extend(pat)
            else:
                buf.extend(rng.randbytes(128))
        out.append((f"real_modbin:{k}", rng.choice(["bin", "dat", "db", ""]), bytes(buf)))

    # 5. Truly incompressible random/encrypted/media blobs (no deflate headers)
    for k in range(25):
        raw = bytearray(rng.randbytes(48 * 1024))
        # Ensure first 64 bytes don't accidentally hit a canonical zlib pair
        raw[0:4] = b"\xde\xad\xbe\xef"
        out.append((f"real_incomp:{k}", rng.choice(["bin", "dat", "jpg", "zst", ""]), bytes(raw)))

    # 6. Deflate containers: standard ZIP, prefix-header embedded ZIP, raw ZLIB, framed chunked ZLIB
    for k in range(20):
        txt = (f"record_{k}_{{val=12345,state=active,coords=(10,20,30)}}\n" * 1600).encode()
        if k % 4 == 0:
            z = _make_zip_with_deflate("payload.dat", txt, level=6, mem=8)
            out.append((f"real_zip:{k}", "zip", z))
        elif k % 4 == 1:
            prefix = f"HDR01{k:04d}meta={{version=1,ts=1700000000}}\n".encode()
            z = _make_zip_with_deflate("state", txt, level=6, mem=8, prefix=prefix)
            out.append((f"real_embzip:{k}", "v3", z))
        elif k % 4 == 2:
            z = zlib.compress(txt, level=6)
            out.append((f"real_zlib:{k}", "dat", z))
        else:
            # Sector-framed zlib chunks (header + BE length + type 2 + zlib)
            chunk = zlib.compress(txt[:16384], level=6)
            hdr = bytes(4096)
            frame = struct.pack(">IB", len(chunk) + 1, 2) + chunk
            out.append((f"real_chunkzlib:{k}", "mca", hdr + frame * 3))

    return out


def build_compress_training_data(seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    X_rows: List[List[float]] = []
    y_rows: List[int] = []
    groups: List[str] = []

    def add_probe(
        grp: str,
        probe: FileProbe,
        has_base: bool,
        base_ratio: float,
        constrained: bool,
        small_siblings: int,
        base_sim: float,
        label: int,
    ) -> None:
        base_sz = probe.size_bytes / max(0.1, base_ratio) if has_base else float("nan")
        X_rows.append(
            extract_compress_features(
                probe,
                has_similar_base=has_base,
                base_size_bytes=base_sz,
                is_constrained_device=constrained,
                batch_small_siblings=small_siblings,
                base_similarity=base_sim if has_base else float("nan"),
            )
        )
        y_rows.append(label)
        groups.append(grp)

    def make_synth(
        size: int,
        ext: str,
        magic: int,
        eh: float,
        em: float,
        et: float,
        ascii_r: float,
        zero_r: float,
        uniq_min: float,
        fast_r: float,
        emb_deflate: bool,
    ) -> FileProbe:
        return FileProbe(
            size_bytes=size,
            ext=ext,
            magic4_hex="00000000",
            magic_kind=magic,
            ent_bucket=entropy_bucket_from_value(eh),
            has_embedded_deflate=emb_deflate,
            entropy_head=eh,
            entropy_mid=em,
            entropy_tail=et,
            ascii_ratio_mean=ascii_r,
            zero_ratio_mean=zero_r,
            unique_bytes_min=uniq_min,
            fast_probe_ratio=fast_r,
        )

    # Part A: Real byte buffers measured with actual `zstd -3` and `zstd -4`.
    real_samples = _gen_real_byte_samples(seed=seed + 59)
    for grp, ext, data in real_samples:
        p = probe_bytes(data, ext=ext)
        z3, _ = zstd_compress_bytes(data, 3)
        z4, _ = zstd_compress_bytes(data, 4)
        z3_wins = (len(z3) + len(z3) // 20) < len(data)
        z4_extra = z3_wins and (len(z4) * 100 < len(z3) * 97)

        for rep in range(6):
            constrained = rng.random() < 0.20
            sz_scale = int(10 ** rng.uniform(4.4, 7.2))
            p_var = FileProbe(**{**p.__dict__, "size_bytes": sz_scale})
            if p_var.has_embedded_deflate:
                add_probe(grp, p_var, rng.random() < 0.6, rng.uniform(0.85, 1.15), constrained, 0, rng.uniform(0.3, 0.9), ACTION_UNWRAP_PREFLATE)
            elif not z3_wins:
                add_probe(grp, p_var, rng.random() < 0.5, rng.uniform(0.85, 1.15), constrained, 0, rng.uniform(0.0, 0.2), ACTION_RAW)
            else:
                lbl = ACTION_HIGH_RATIO if (not constrained and sz_scale >= 512 * 1024 and (z4_extra or p_var.fast_probe_ratio < 0.45)) else ACTION_ZSTD_FAST
                add_probe(grp, p_var, False, 1.0, constrained, 0, float("nan"), lbl)

    # Part B: Full-spectrum generic structural coverage across all 7 classes with zero feature-correlation holes.
    generic_exts = ["dat", "bin", "sav", "bak", "json", "xml", "db", "txt", "log", "cfg", ""]
    comp_exts = list(KNOWN_COMPRESSED_EXTS)

    for i in range(900):
        constrained = rng.random() < 0.22
        base_r = rng.uniform(0.75, 1.30)

        # 0. Tiny isolated files (< 16 KiB, no small sibling batch) -> RAW
        sz0 = rng.randint(64, 16000)
        p0 = make_synth(
            sz0, rng.choice(generic_exts), rng.choice([MAGIC_TEXT, MAGIC_UNKNOWN]),
            rng.uniform(1.5, 7.9), rng.uniform(1.5, 7.9), rng.uniform(1.5, 7.9),
            rng.uniform(0.0, 1.0), rng.uniform(0.0, 0.6), rng.uniform(0.05, 1.0),
            rng.uniform(0.15, 1.02), False,
        )
        add_probe(f"tiny_raw:{i}", p0, False, 1.0, constrained, rng.randint(0, 1), float("nan"), ACTION_RAW)

        # 1. Small batch files (< 128 KiB, >= 2 small siblings, compressible or moderate) -> SOLID_PACK
        sz1 = rng.randint(256, 125 * 1024)
        eh1 = rng.uniform(1.5, 7.3)
        em1 = rng.uniform(1.5, 7.2)
        et1 = rng.uniform(1.5, 7.3)
        p1 = make_synth(
            sz1, rng.choice(generic_exts), rng.choice([MAGIC_TEXT, MAGIC_UNKNOWN, MAGIC_SQLITE, MAGIC_UNREAL_GVAS]),
            eh1, em1, et1,
            rng.uniform(0.0, 1.0), rng.uniform(0.0, 0.55), rng.uniform(0.06, 0.92),
            rng.uniform(0.12, 0.90), False,
        )
        add_probe(f"solid:{i}", p1, False, 1.0, constrained, rng.randint(2, 200), float("nan"), ACTION_SOLID_PACK)

        # 2. Incompressible high-entropy blobs WITHOUT embedded deflate (media/encrypted/zstd/lz4/random) -> RAW
        sz2 = int(10 ** rng.uniform(4.3, 7.6))
        m2 = rng.choice([MAGIC_UNKNOWN, MAGIC_ZSTD, MAGIC_IMAGE, MAGIC_MEDIA, MAGIC_ARCHIVE_OTHER])
        p2 = make_synth(
            sz2, rng.choice(generic_exts + comp_exts), m2,
            rng.uniform(7.68, 8.0), rng.uniform(7.68, 8.0), rng.uniform(7.65, 8.0),
            rng.uniform(0.15, 0.42), rng.uniform(0.0, 0.02), rng.uniform(0.92, 1.0),
            rng.uniform(0.94, 1.05), False,
        )
        has_b2 = rng.random() < 0.45
        add_probe(f"incomp_raw:{i}", p2, has_b2, base_r, constrained, rng.randint(0, 20), rng.uniform(0.0, 0.15), ACTION_RAW)

        # 3. Standalone ZSTD_FAST: moderate compressibility (ratio 0.50..0.92) OR < 512 KiB OR constrained device
        # Explicitly covers zero_ratio from 0.00 to 0.60, unique_bytes_min up to 0.98, AND
        # generic header-structured + compressed-body files (low head entropy + high mid/tail entropy).
        sz3 = int(10 ** rng.uniform(4.25, 7.6))
        r3 = rng.random()
        if r3 < 0.35:
            # Moderate binary or noisy binary (including zero-free structs!)
            eh3 = rng.uniform(4.5, 7.65)
            em3 = rng.uniform(3.0, 7.35)
            et3 = rng.uniform(3.5, 7.45)
            lz3 = rng.uniform(0.55, 0.91)
        elif r3 < 0.60:
            # Structured header (eh < 6.3) followed by high-entropy packed body (em/et 7.4..8.0)
            eh3 = rng.uniform(2.5, 6.25)
            em3 = rng.uniform(7.4, 7.99)
            et3 = rng.uniform(7.2, 7.99)
            lz3 = rng.uniform(0.68, 0.95)
        else:
            # Highly compressible but small (< 512 KiB) or constrained device
            sz3 = rng.randint(16 * 1024, 500 * 1024) if not constrained else int(10 ** rng.uniform(4.3, 7.2))
            eh3 = rng.uniform(1.0, 7.4)
            em3 = rng.uniform(1.0, 6.2)
            et3 = rng.uniform(1.0, 6.4)
            lz3 = rng.uniform(0.10, 0.72)
        p3 = make_synth(
            sz3, rng.choice(generic_exts), rng.choice([MAGIC_UNKNOWN, MAGIC_TEXT, MAGIC_SQLITE, MAGIC_UNREAL_GVAS]),
            eh3, em3, et3,
            rng.uniform(0.0, 0.99), rng.uniform(0.0, 0.60), rng.uniform(0.08, 0.98),
            lz3, False,
        )
        add_probe(f"zstd_fast:{i}", p3, False, 1.0, constrained, rng.randint(0, 1), float("nan"), ACTION_ZSTD_FAST)

        # 4. Standalone HIGH_RATIO: >= 512 KiB, NOT constrained, clearly structured (fast_probe_ratio < 0.54)
        # Includes high-entropy head + compressible body (thumbnail+save) and zero-free JSON/XML/binary!
        sz4 = int(10 ** rng.uniform(5.72, 7.5))
        if rng.random() < 0.30:
            # High-entropy header (RGB/PNG thumbnail) + structured body
            eh4 = rng.uniform(6.5, 7.98)
            em4 = rng.uniform(1.2, 5.4)
            et4 = rng.uniform(1.5, 6.2)
        else:
            eh4 = rng.uniform(0.5, 6.2)
            em4 = rng.uniform(0.8, 5.6)
            et4 = rng.uniform(0.8, 6.0)
        p4 = make_synth(
            sz4, rng.choice(generic_exts), rng.choice([MAGIC_UNKNOWN, MAGIC_TEXT, MAGIC_SQLITE, MAGIC_UNREAL_GVAS]),
            eh4, em4, et4,
            rng.uniform(0.0, 0.99), rng.uniform(0.0, 0.55), rng.uniform(0.05, 0.95),
            rng.uniform(0.08, 0.52), False,
        )
        add_probe(f"high_ratio:{i}", p4, False, 1.0, False, 0, float("nan"), ACTION_HIGH_RATIO)

        # 5. DELTA_RAW: >= 16 KiB with similar base (SimHash sim >= 0.45) and NOT embedded deflate
        sz5 = int(10 ** rng.uniform(4.25, 7.4))
        p5 = make_synth(
            sz5, rng.choice(generic_exts), rng.choice([MAGIC_UNKNOWN, MAGIC_TEXT, MAGIC_SQLITE, MAGIC_UNREAL_GVAS]),
            rng.uniform(1.0, 7.5), rng.uniform(1.0, 7.4), rng.uniform(1.0, 7.5),
            rng.uniform(0.0, 0.99), rng.uniform(0.0, 0.60), rng.uniform(0.08, 0.98),
            rng.uniform(0.12, 0.92), False,
        )
        add_probe(f"delta_raw:{i}", p5, True, rng.uniform(0.75, 1.30), constrained, 0, rng.uniform(0.48, 0.99), ACTION_DELTA_RAW)

        # 6. FASTCDC: >= 512 KiB large binary/container with partial block reuse (moderate similarity 0.12..0.44
        # or large multi-MB shifting blob with a base where global delta is weak)
        sz6 = int(10 ** rng.uniform(5.72, 7.8))
        has_b6 = rng.random() < 0.85
        p6 = make_synth(
            sz6, rng.choice(generic_exts), rng.choice([MAGIC_UNKNOWN, MAGIC_SQLITE, MAGIC_UNREAL_GVAS]),
            rng.uniform(3.5, 7.85), rng.uniform(3.5, 7.85), rng.uniform(3.5, 7.85),
            rng.uniform(0.0, 0.55), rng.uniform(0.0, 0.45), rng.uniform(0.25, 0.99),
            rng.uniform(0.45, 0.99), False,
        )
        add_probe(f"fastcdc:{i}", p6, has_b6, rng.uniform(0.55, 1.85), constrained, 0, rng.uniform(0.12, 0.43), ACTION_FASTCDC)

        # 7. UNWRAP_PREFLATE: >= 16 KiB with embedded deflate (ZIP, prefix-ZIP, GZIP, ZLIB, chunked-zlib)
        sz7 = int(10 ** rng.uniform(4.3, 7.6))
        m7 = rng.choice([MAGIC_ZIP, MAGIC_GZIP, MAGIC_ZLIB, MAGIC_UNKNOWN, MAGIC_IMAGE])
        has_b7 = rng.random() < 0.65
        p7 = make_synth(
            sz7, rng.choice(["zip", "gz", "sav", "v3", "mca", "a7s", "dat", "png", "bin"]), m7,
            rng.uniform(0.2, 7.99), rng.uniform(4.5, 8.0), rng.uniform(1.0, 8.0),
            rng.uniform(0.05, 0.55), rng.uniform(0.0, 0.40), rng.uniform(0.20, 1.0),
            rng.uniform(0.60, 1.05), True,
        )
        add_probe(f"unwrap:{i}", p7, has_b7, base_r, constrained, 0, rng.uniform(0.0, 0.95), ACTION_UNWRAP_PREFLATE)

    return np.asarray(X_rows, dtype=np.float32), np.asarray(y_rows, dtype=np.int32), np.asarray(groups)


def _assert_invariants(model: CompressModel) -> None:
    """Hard behavioral invariants catching synthetic shortcuts before export."""
    single = CompressCapabilities.single_file_only()
    full = CompressCapabilities()

    # 1. Zero-free structured binary (e.g. Fallout 3 .bak with RGB head and 0% zeros) MUST compress, never RAW.
    p_nozero = FileProbe(
        size_bytes=4_150_000, ext="bak", magic4_hex="464f3353", magic_kind=MAGIC_UNKNOWN,
        ent_bucket=1, has_embedded_deflate=False,
        entropy_head=6.90, entropy_mid=4.27, entropy_tail=5.82,
        ascii_ratio_mean=0.22, zero_ratio_mean=0.002, unique_bytes_min=0.95, fast_probe_ratio=0.72,
    )
    a_nz, _ = model.choose_cold_action(p_nozero, False, caps=single)
    assert a_nz in (ACTION_ZSTD_FAST, ACTION_HIGH_RATIO), f"zero-free binary misclassified as {ACTION_NAMES[a_nz]}"

    # 2. High-entropy encrypted/random non-deflate file MUST be RAW.
    p_rand = FileProbe(
        size_bytes=4_000_000, ext="sav", magic4_hex="deadbeef", magic_kind=MAGIC_UNKNOWN,
        ent_bucket=2, has_embedded_deflate=False,
        entropy_head=7.96, entropy_mid=7.97, entropy_tail=7.96,
        ascii_ratio_mean=0.35, zero_ratio_mean=0.004, unique_bytes_min=0.99, fast_probe_ratio=1.01,
    )
    a_r, _ = model.choose_cold_action(p_rand, False, caps=full)
    assert a_r == ACTION_RAW, f"random blob misclassified as {ACTION_NAMES[a_r]}"

    # 3. Embedded ZIP -> UNWRAP_PREFLATE in full mode, RAW in single-file mode.
    p_zip = FileProbe(
        size_bytes=18_000_000, ext="v3", magic4_hex="53415630", magic_kind=MAGIC_ZIP,
        ent_bucket=2, has_embedded_deflate=True,
        entropy_head=7.70, entropy_mid=7.96, entropy_tail=7.95,
        ascii_ratio_mean=0.36, zero_ratio_mean=0.004, unique_bytes_min=0.98, fast_probe_ratio=1.00,
    )
    a_zf, _ = model.choose_cold_action(p_zip, True, 18_000_000.0, base_similarity=0.5, caps=full)
    a_zs, _ = model.choose_cold_action(p_zip, False, caps=single)
    assert a_zf == ACTION_UNWRAP_PREFLATE, f"embedded zip full mode got {ACTION_NAMES[a_zf]}"
    assert a_zs == ACTION_RAW, f"embedded zip single mode got {ACTION_NAMES[a_zs]}"

    # 4. Small batch file (< 128 KiB, 20 siblings) -> SOLID_PACK in full mode.
    p_sm = FileProbe(
        size_bytes=24_000, ext="json", magic4_hex="7b226964", magic_kind=MAGIC_TEXT,
        ent_bucket=0, has_embedded_deflate=False,
        entropy_head=4.2, entropy_mid=4.1, entropy_tail=4.3,
        ascii_ratio_mean=0.98, zero_ratio_mean=0.0, unique_bytes_min=0.20, fast_probe_ratio=0.32,
    )
    a_sm, _ = model.choose_cold_action(p_sm, False, batch_small_siblings=20, caps=full)
    assert a_sm == ACTION_SOLID_PACK, f"small batch got {ACTION_NAMES[a_sm]}"

    # 5. Similar base (>= 16 KiB, sim=0.80) -> DELTA_RAW.
    p_dl = FileProbe(
        size_bytes=120_000, ext="dat", magic4_hex="47564153", magic_kind=MAGIC_UNREAL_GVAS,
        ent_bucket=0, has_embedded_deflate=False,
        entropy_head=4.8, entropy_mid=5.1, entropy_tail=4.9,
        ascii_ratio_mean=0.35, zero_ratio_mean=0.18, unique_bytes_min=0.45, fast_probe_ratio=0.58,
    )
    a_dl, _ = model.choose_cold_action(p_dl, True, 118_000.0, base_similarity=0.80, caps=full)
    assert a_dl == ACTION_DELTA_RAW, f"similar base got {ACTION_NAMES[a_dl]}"

    # 6. Large shifting blob (>= 512 KiB, moderate sim=0.28) -> FASTCDC.
    p_cdc = FileProbe(
        size_bytes=6_000_000, ext="bin", magic4_hex="01020304", magic_kind=MAGIC_UNKNOWN,
        ent_bucket=1, has_embedded_deflate=False,
        entropy_head=6.9, entropy_mid=7.1, entropy_tail=7.0,
        ascii_ratio_mean=0.25, zero_ratio_mean=0.08, unique_bytes_min=0.80, fast_probe_ratio=0.85,
    )
    a_cdc, _ = model.choose_cold_action(p_cdc, True, 5_900_000.0, base_similarity=0.28, caps=full)
    assert a_cdc == ACTION_FASTCDC, f"large shifting blob got {ACTION_NAMES[a_cdc]}"

    # 7. Structured header + packed body (generic metadata prefix + compressed body) -> ZSTD_FAST in single-file mode.
    p_hdrbody = FileProbe(
        size_bytes=50_000_000, ext="dat", magic4_hex="53415630", magic_kind=MAGIC_TEXT,
        ent_bucket=0, has_embedded_deflate=False,
        entropy_head=5.1, entropy_mid=7.88, entropy_tail=7.92,
        ascii_ratio_mean=0.55, zero_ratio_mean=0.01, unique_bytes_min=0.35, fast_probe_ratio=0.88,
    )
    a_hb, _ = model.choose_cold_action(p_hdrbody, False, caps=single)
    assert a_hb == ACTION_ZSTD_FAST, f"header+packed-body got {ACTION_NAMES[a_hb]}"


def train_compress_model() -> Tuple[CompressModel, dict]:
    X, y, groups = build_compress_training_data(seed=42)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, te_idx = next(gss.split(X, y, groups))

    dtrain = lgb.Dataset(X[tr_idx], label=y[tr_idx], feature_name=COMPRESS_FEATURE_NAMES)
    dval = lgb.Dataset(X[te_idx], label=y[te_idx], reference=dtrain)
    params = {
        "objective": "multiclass",
        "num_class": NUM_CLASSES,
        "metric": "multi_logloss",
        "learning_rate": 0.12,
        "num_leaves": 13,
        "max_depth": 4,
        "min_data_in_leaf": 20,
        "lambda_l2": 1.5,
        "verbose": -1,
        "seed": 42,
    }
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=22,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(6, verbose=False)],
    )
    ensembles = flatten_multiclass_lgb(booster, NUM_CLASSES)
    model = CompressModel(
        schema_version=COMPRESS_SCHEMA_VERSION,
        build_id=COMPRESS_BUILD_ID,
        ensembles=ensembles,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = MODEL_DIR / "hoard_compress.bin"
    raw = model.to_bytes()
    bin_path.write_bytes(raw)
    reloaded = CompressModel.from_bytes(bin_path.read_bytes())

    _assert_invariants(reloaded)

    preds = []
    max_diff = 0.0
    for i in te_idx:
        row = X[i]
        l1 = [e.predict_one(row) for e in model.ensembles]
        l2 = [e.predict_one(row) for e in reloaded.ensembles]
        max_diff = max(max_diff, max(abs(a - b) for a, b in zip(l1, l2)))
        preds.append(int(np.argmax(l2)))
    preds_arr = np.asarray(preds)

    # Export 200 parity fixtures (160 vector + 40 end-to-end raw-byte probes across full & single-file modes).
    fixtures = []
    rng_f = random.Random(77)
    for idx in te_idx[:160]:
        row = X[idx]
        l2 = [e.predict_one(row) for e in reloaded.ensembles]
        m = max(l2)
        exps = [math.exp(v - m) for v in l2]
        s_exp = sum(exps)
        probs = [v / s_exp for v in exps]
        fixtures.append({
            "kind": "vector",
            "features": [None if math.isnan(float(v)) else round(float(v), 6) for v in row],
            "expected_probs": [round(float(p), 7) for p in probs],
            "expected_action": int(np.argmax(probs)),
        })

    emb_zip_hdr = b"SAV01039meta={ts=1}\n" + b"PK\x03\x04\x14\x00\x00\x00\x08\x00" + rng_f.randbytes(16_000)
    chunk_zlib = bytes(4096) + struct.pack(">IB", 4096, 2) + b"\x78\x9c\xed\x55" + rng_f.randbytes(12_000)
    nozero_bin = b"FO3SAVEG" + bytes(rng_f.randrange(1, 255) for _ in range(4096)) + (b"ABCD1234EFGH5678" * 700)
    byte_samples = [
        ("json", b'{"hp":100,"mana":50,"inventory":["sword","shield"]}' * 400, False, 600_000, 0, float("nan"), True),
        ("json", b'{"hp":100,"mana":50,"inventory":["sword","shield"]}' * 80, False, 24_000, 15, float("nan"), True),
        ("sav", b"GVAS\x02\x00\x00\x00" + (b"\x00\x00\x00\x01player_slot_001" * 900), True, 2 << 20, 0, 0.82, True),
        ("sav", b"\xde\xad\xbe\xef" + rng_f.randbytes(20_000), True, 2 << 20, 0, 0.05, True),
        ("zip", b"PK\x03\x04\x14\x00\x00\x00\x08\x00" + rng_f.randbytes(20_000), True, 4 << 20, 0, 0.60, True),
        ("v3", emb_zip_hdr, True, 18 << 20, 0, 0.55, True),
        ("mca", chunk_zlib, False, 2 << 20, 0, float("nan"), True),
        ("bak", nozero_bin, False, 4 << 20, 0, float("nan"), False),
        ("bin", b"\x11\x22\x33\x44" + (rng_f.randbytes(64) * 300), True, 6 << 20, 0, 0.28, True),
        ("sav", b"\x89PNG\r\n\x1a\n" + rng_f.randbytes(4096) + (b'{"slot":1,"quest":"main","done":true}\n' * 600), False, 800_000, 0, float("nan"), False),
    ]
    for b_i in range(40):
        ext, raw_s, has_b, sz_ov, sibs, bsim, full_caps = byte_samples[b_i % len(byte_samples)]
        n = len(raw_s)
        sample_3w = raw_s if n <= 12288 else (raw_s[:4096] + raw_s[(n - 4096) // 2: (n - 4096) // 2 + 4096] + raw_s[-4096:])
        p = probe_bytes(sample_3w, ext=ext)
        p.size_bytes = sz_ov
        constrained = (b_i % 5 == 0)
        caps = CompressCapabilities() if full_caps else CompressCapabilities.single_file_only()
        act, probs = reloaded.choose_cold_action(
            p,
            has_similar_base=has_b,
            base_size_bytes=float(sz_ov) if has_b else float("nan"),
            is_constrained_device=constrained,
            batch_small_siblings=sibs,
            base_similarity=bsim,
            caps=caps,
        )
        fixtures.append({
            "kind": "bytes",
            "ext": ext,
            "sample_hex": sample_3w.hex(),
            "size_bytes": sz_ov,
            "has_similar_base": has_b,
            "base_size_bytes": float(sz_ov) if has_b else None,
            "is_constrained_device": constrained,
            "batch_small_siblings": sibs,
            "base_similarity": None if math.isnan(bsim) else round(bsim, 4),
            "full_caps": full_caps,
            "expected_fast_ratio": round(float(p.fast_probe_ratio), 7),
            "expected_entropy_head": round(float(p.entropy_head), 7),
            "expected_embedded_deflate": bool(p.has_embedded_deflate),
            "expected_probs": [round(float(x), 7) for x in probs],
            "expected_action": int(act),
        })

    (MODEL_DIR / "compress_parity_fixtures.json").write_text(json.dumps(fixtures, indent=2), encoding="utf-8")

    metrics = {
        "schema_version": COMPRESS_SCHEMA_VERSION,
        "build_id": COMPRESS_BUILD_ID,
        "num_features": len(COMPRESS_FEATURE_NAMES),
        "num_classes": NUM_CLASSES,
        "binary_bytes": len(raw),
        "binary_kb": round(len(raw) / 1024.0, 2),
        "total_trees": sum(len(e.tree_offsets) for e in reloaded.ensembles),
        "total_nodes": sum(len(e.nodes) for e in reloaded.ensembles),
        "roundtrip_max_diff": max_diff,
        "test_accuracy": round(float(accuracy_score(y[te_idx], preds_arr)), 4),
        "test_macro_f1": round(float(f1_score(y[te_idx], preds_arr, average="macro")), 4),
    }
    (MODEL_DIR / "compress_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return reloaded, metrics


def main() -> int:
    print("---- Training unified generic AI #3 (HCMP v1, schema v3, 20 features, 7 classes) ----")
    _, metrics = train_compress_model()
    print(
        f"Model size: {metrics['binary_kb']} KB ({metrics['total_trees']} trees, {metrics['total_nodes']} nodes) | "
        f"Test acc={metrics['test_accuracy'] * 100:.2f}% | Macro-F1={metrics['test_macro_f1']:.4f} | "
        f"Round-trip diff={metrics['roundtrip_max_diff']:.2e}"
    )
    print("All behavioral invariants PASSED (zero-free binary, random blob, embedded ZIP, solid-pack, delta, FastCDC).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
