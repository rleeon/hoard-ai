"""Single-pass multi-window byte probe for standalone compression and dedupe selection.

Reads at most 3 x 4 KiB windows (head, middle, tail) so in `hoard-agent` these
statistics ride on top of the existing hash read pass with zero extra file opens.
Kept in 1:1 lockstep with `rust/src/compress_features.rs`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

COMPRESS_SCHEMA_VERSION = 3
COMPRESS_BUILD_ID = 202612162

WINDOW_BYTES = 4096
SMALL_FILE_FLOOR = 16 * 1024
SOLID_PACK_MAX_BYTES = 128 * 1024
DELTA_MIN_BYTES = 16 * 1024
DELTA_MAX_BYTES = 512 << 20
FASTCDC_MIN_BYTES = 512 * 1024

# Magic byte categories (structural, zero game-specific names).
MAGIC_UNKNOWN = 0
MAGIC_ZIP = 1
MAGIC_GZIP = 2
MAGIC_ZSTD = 3
MAGIC_ZLIB = 4
MAGIC_ARCHIVE_OTHER = 5   # xz, bz2, 7z, rar, lz4
MAGIC_IMAGE = 6           # png, jpg, webp, gif
MAGIC_MEDIA = 7           # mp3, ogg, mp4, webm, bk2
MAGIC_SQLITE = 8
MAGIC_UNREAL_GVAS = 9
MAGIC_TEXT = 10

KNOWN_COMPRESSED_EXTS = {
    "zst", "gz", "bz2", "xz", "zip", "7z", "rar",
    "png", "jpg", "jpeg", "webp", "gif",
    "mp3", "ogg", "opus", "mp4", "webm", "bk2",
}

# Unified AI #3 dedupe + compression action space (7 classes).
ACTION_RAW = 0
ACTION_SOLID_PACK = 1       # Pack < 128 KiB batch files sorted by (ext, ent_bucket)
ACTION_ZSTD_FAST = 2        # Standalone zstd level 3
ACTION_HIGH_RATIO = 3       # Standalone zstd-4 (balanced) or zstd-12/LZMA2/Brotli (archive)
ACTION_DELTA_RAW = 4        # SimHash cross-slot / cross-version delta (>= 16 KiB)
ACTION_FASTCDC = 5          # Sub-file FastCDC 32 KiB chunk dedupe (>= 512 KiB)
ACTION_UNWRAP_PREFLATE = 6  # Bit-exact preflate unwrap -> delta / FastCDC / high-ratio

ACTION_NAMES = {
    ACTION_RAW: "RAW",
    ACTION_SOLID_PACK: "SOLID_PACK",
    ACTION_ZSTD_FAST: "ZSTD_FAST",
    ACTION_HIGH_RATIO: "HIGH_RATIO",
    ACTION_DELTA_RAW: "DELTA_RAW",
    ACTION_FASTCDC: "FASTCDC",
    ACTION_UNWRAP_PREFLATE: "UNWRAP_PREFLATE",
}

COMPRESS_FEATURE_NAMES = [
    "log_size_bytes",
    "is_lt_16k",
    "in_delta_size_range",
    "has_similar_base",
    "log_size_ratio_vs_base",
    "magic_kind",
    "ext_known_compressed",
    "entropy_head",
    "entropy_mid",
    "entropy_tail",
    "entropy_min",
    "entropy_spread",
    "ascii_ratio_mean",
    "zero_ratio_mean",
    "unique_bytes_min",
    "fast_probe_ratio",
    "is_constrained_device",
    "has_embedded_deflate",
    "batch_small_siblings",
    "base_similarity",
]
COMPRESS_FEATURE_COUNT = len(COMPRESS_FEATURE_NAMES)


@dataclass
class FileProbe:
    size_bytes: int
    ext: str
    magic4_hex: str
    magic_kind: int
    ent_bucket: int
    has_embedded_deflate: bool
    entropy_head: float
    entropy_mid: float
    entropy_tail: float
    ascii_ratio_mean: float
    zero_ratio_mean: float
    unique_bytes_min: float
    fast_probe_ratio: float


# ---- byte statistics

def shannon_entropy(chunk: bytes) -> float:
    n = len(chunk)
    if n == 0:
        return 0.0
    counts = [0] * 256
    for b in chunk:
        counts[b] += 1
    ent = 0.0
    inv = 1.0 / n
    for c in counts:
        if c:
            p = c * inv
            ent -= p * math.log2(p)
    return ent


def entropy_bucket_from_value(ent: float) -> int:
    if ent < 6.4:
        return 0
    if ent < 7.55:
        return 1
    return 2


def entropy_bucket(head: bytes) -> int:
    return entropy_bucket_from_value(shannon_entropy(head))


def size_class(size_bytes: int) -> int:
    if size_bytes < 256 * 1024:
        return 0
    if size_bytes < 2 * 1024 * 1024:
        return 1
    if size_bytes < 32 * 1024 * 1024:
        return 2
    return 3


def _ascii_ratio(chunk: bytes) -> float:
    if not chunk:
        return 0.0
    printable = sum(1 for b in chunk if (32 <= b <= 126) or b in (9, 10, 13))
    return printable / len(chunk)


def _zero_ratio(chunk: bytes) -> float:
    if not chunk:
        return 0.0
    return chunk.count(0) / len(chunk)


def _unique_ratio(chunk: bytes) -> float:
    if not chunk:
        return 0.0
    return len(set(chunk)) / 256.0


def _is_zlib_header(b0: int, b1: int) -> bool:
    return (b0 & 0x0F) == 8 and (b0 >> 4) <= 7 and (b1 & 0x20) == 0 and (((b0 << 8) | b1) % 31 == 0)


def _is_canonical_zlib_pair(b0: int, b1: int) -> bool:
    return b0 == 0x78 and b1 in (0x01, 0x5E, 0x9C, 0xDA)


def detect_magic_kind(head: bytes) -> int:
    if len(head) < 4:
        return MAGIC_UNKNOWN
    if head.startswith(b"PK\x03\x04"):
        return MAGIC_ZIP
    if head.startswith(b"\x1f\x8b"):
        return MAGIC_GZIP
    if head.startswith(b"\x28\xb5\x2f\xfd"):
        return MAGIC_ZSTD
    if _is_zlib_header(head[0], head[1]):
        return MAGIC_ZLIB
    if (
        head.startswith(b"\xfd7zXZ\x00")
        or head.startswith(b"BZh")
        or head.startswith(b"7z\xbc\xaf\x27\x1c")
        or head.startswith(b"Rar!")
        or head.startswith(b"\x04\x22\x4d\x18")
    ):
        return MAGIC_ARCHIVE_OTHER
    if (
        head.startswith(b"\x89PNG\r\n\x1a\n")
        or head.startswith(b"\xff\xd8\xff")
        or head.startswith(b"GIF8")
        or (len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP")
    ):
        return MAGIC_IMAGE
    if (
        head.startswith(b"OggS")
        or head.startswith(b"ID3")
        or head.startswith(b"KB2")
        or head.startswith(b"BIK")
        or head.startswith(b"\x1a\x45\xdf\xa3")
        or (len(head) >= 8 and head[4:8] == b"ftyp")
    ):
        return MAGIC_MEDIA
    if head.startswith(b"SQLite format 3\x00"):
        return MAGIC_SQLITE
    if head.startswith(b"GVAS"):
        return MAGIC_UNREAL_GVAS
    # Prefix-header embedded ZIP (e.g. text metadata followed by PK\x03\x04 within first 4 KiB).
    if b"PK\x03\x04" in head[1:]:
        return MAGIC_ZIP
    if _ascii_ratio(head[:256]) >= 0.90:
        return MAGIC_TEXT
    return MAGIC_UNKNOWN


def memory_magic_tag(head: bytes, magic_kind: int) -> int:
    """Distinguishes custom 4-byte binary headers in CompressionMemory without changing model features."""
    if magic_kind != MAGIC_UNKNOWN or len(head) < 4:
        return magic_kind
    b = head[:4]
    printable = sum(1 for c in b if 32 <= c <= 126)
    if printable >= 3 and b not in (b"\x00\x00\x00\x00", b"\xff\xff\xff\xff"):
        h = 2_166_136_261
        for x in b:
            h ^= x
            h = (h * 16_777_619) & 0xFFFFFFFF
        return 32 + (h % 224)
    return MAGIC_UNKNOWN


def detect_embedded_deflate(head: bytes, mid: bytes, tail: bytes, magic_kind: int) -> bool:
    if magic_kind in (MAGIC_ZIP, MAGIC_GZIP, MAGIC_ZLIB):
        return True
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if b"PK\x03\x04" in head:
        return True
    # Framed zlib stream within the first 64 bytes of the file header.
    head_lim = min(64, max(0, len(head) - 4))
    for i in range(head_lim):
        if _is_canonical_zlib_pair(head[i], head[i + 1]):
            b2 = head[i + 2]
            if (b2 & 0x06) != 0x06 and (b2 != 0 or head[i + 3] != 0):
                return True
    # Sector-framed zlib chunks (4-byte BE length + type 2 + canonical zlib header) in any window.
    for w in (head, mid, tail):
        if len(w) >= 8:
            for i in range(len(w) - 7):
                if w[i + 4] == 2 and _is_canonical_zlib_pair(w[i + 5], w[i + 6]):
                    clen = (w[i] << 24) | (w[i + 1] << 16) | (w[i + 2] << 8) | w[i + 3]
                    if 16 <= clen <= 1_048_576 and (w[i + 7] & 0x06) != 0x06:
                        return True
    return False


def lz_fast_ratio(sample: bytes) -> float:
    """Zero-dependency 4-byte hash LZ compressibility estimate, bit-identical to Rust."""
    n = len(sample)
    if n < 16:
        return 1.0
    ht = [-1] * 4096
    literals = 0
    matches = 0
    i = 0
    limit = n - 4
    while i <= limit:
        v = (
            sample[i]
            | (sample[i + 1] << 8)
            | (sample[i + 2] << 16)
            | (sample[i + 3] << 24)
        )
        h = ((v * 2654435761) & 0xFFFFFFFF) >> 20
        prev = ht[h]
        ht[h] = i
        if (
            prev >= 0
            and (i - prev) <= 65535
            and sample[prev] == sample[i]
            and sample[prev + 1] == sample[i + 1]
            and sample[prev + 2] == sample[i + 2]
            and sample[prev + 3] == sample[i + 3]
        ):
            mlen = 4
            max_len = min(258, n - i)
            while mlen < max_len and sample[prev + mlen] == sample[i + mlen]:
                mlen += 1
            matches += 1
            i += mlen
        else:
            literals += 1
            i += 1
    literals += n - i
    est = literals + matches * 3
    return min(1.05, est / float(n))


def probe_windows(
    head: bytes,
    mid: bytes,
    tail: bytes,
    sample: bytes,
    size_bytes: int,
    ext: str = "",
) -> FileProbe:
    eh = shannon_entropy(head)
    em = shannon_entropy(mid)
    et = shannon_entropy(tail)
    ascii_m = (_ascii_ratio(head) + _ascii_ratio(mid) + _ascii_ratio(tail)) / 3.0
    zero_m = (_zero_ratio(head) + _zero_ratio(mid) + _zero_ratio(tail)) / 3.0
    uniq_min = min(_unique_ratio(head), _unique_ratio(mid), _unique_ratio(tail))
    fast_ratio = lz_fast_ratio(sample) if sample else 1.0
    magic4 = head[:4].hex() if len(head) >= 4 else head.hex()
    mk = detect_magic_kind(head)
    emb = detect_embedded_deflate(head, mid, tail, mk)
    return FileProbe(
        size_bytes=size_bytes,
        ext=ext.lower().lstrip("."),
        magic4_hex=magic4,
        magic_kind=mk,
        ent_bucket=entropy_bucket_from_value(eh),
        has_embedded_deflate=emb,
        entropy_head=eh,
        entropy_mid=em,
        entropy_tail=et,
        ascii_ratio_mean=ascii_m,
        zero_ratio_mean=zero_m,
        unique_bytes_min=uniq_min,
        fast_probe_ratio=fast_ratio,
    )


def probe_bytes(data: bytes, ext: str = "") -> FileProbe:
    n = len(data)
    head = data[:WINDOW_BYTES]
    if n <= WINDOW_BYTES:
        mid = head
        tail = head
        sample = head
    elif n <= WINDOW_BYTES * 2:
        tail = data[-WINDOW_BYTES:]
        mid = head
        sample = head + tail
    else:
        mid_off = (n - WINDOW_BYTES) // 2
        mid = data[mid_off: mid_off + WINDOW_BYTES]
        tail = data[-WINDOW_BYTES:]
        sample = head + mid + tail
    return probe_windows(head, mid, tail, sample, n, ext)


def read_head_sig(path: Path) -> Tuple[int, int]:
    """Single 4 KiB read returning `(magic_kind, ent_bucket)` for fast assigned-memory lookups."""
    with path.open("rb") as f:
        head = f.read(WINDOW_BYTES)
    return detect_magic_kind(head), entropy_bucket(head)


def probe_file(path: Path) -> FileProbe:
    size = path.stat().st_size
    ext = path.suffix.lower().lstrip(".")
    with path.open("rb") as f:
        head = f.read(WINDOW_BYTES)
        if size <= WINDOW_BYTES:
            mid = head
            tail = head
            sample = head
        elif size <= WINDOW_BYTES * 2:
            f.seek(max(0, size - WINDOW_BYTES))
            tail = f.read(WINDOW_BYTES)
            mid = head
            sample = head + tail
        else:
            f.seek((size - WINDOW_BYTES) // 2)
            mid = f.read(WINDOW_BYTES)
            f.seek(size - WINDOW_BYTES)
            tail = f.read(WINDOW_BYTES)
            sample = head + mid + tail
    return probe_windows(head, mid, tail, sample, size, ext)


def extract_compress_features(
    probe: FileProbe,
    has_similar_base: bool,
    base_size_bytes: float = float("nan"),
    is_constrained_device: bool = False,
    batch_small_siblings: int = 0,
    base_similarity: float = float("nan"),
) -> List[float]:
    in_delta_range = 1.0 if (DELTA_MIN_BYTES <= probe.size_bytes <= DELTA_MAX_BYTES) else 0.0
    if has_similar_base and base_size_bytes > 0 and not math.isnan(base_size_bytes):
        size_ratio = math.log1p(probe.size_bytes / base_size_bytes)
    else:
        size_ratio = float("nan")
    sim_val = base_similarity if (has_similar_base and not math.isnan(base_similarity)) else float("nan")
    ent_min = min(probe.entropy_head, probe.entropy_mid, probe.entropy_tail)
    ent_max = max(probe.entropy_head, probe.entropy_mid, probe.entropy_tail)
    return [
        math.log1p(max(0, probe.size_bytes)),
        1.0 if probe.size_bytes < SMALL_FILE_FLOOR else 0.0,
        in_delta_range,
        1.0 if has_similar_base else 0.0,
        size_ratio,
        float(probe.magic_kind),
        1.0 if probe.ext in KNOWN_COMPRESSED_EXTS else 0.0,
        probe.entropy_head,
        probe.entropy_mid,
        probe.entropy_tail,
        ent_min,
        ent_max - ent_min,
        probe.ascii_ratio_mean,
        probe.zero_ratio_mean,
        probe.unique_bytes_min,
        probe.fast_probe_ratio,
        1.0 if is_constrained_device else 0.0,
        1.0 if probe.has_embedded_deflate else 0.0,
        math.log1p(max(0, batch_small_siblings)),
        sim_val,
    ]
