# geo_pkg/bridge.py
from __future__ import annotations

import ctypes
import os
import platform
import struct
from pathlib import Path
from typing import Tuple

import numpy as np


def _library_filename() -> str:
    system = platform.system().lower()
    if system == "windows":
        return "geo_core.dll"
    if system == "darwin":
        return "geo_core.dylib"
    return "geo_core.so"


def _resolve_geo_core_lib() -> Path:
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent
    lib_name = _library_filename()

    env_override = os.environ.get("GEO_CORE_LIB")
    candidates: list[Path] = []
    if env_override:
        candidates.append(Path(env_override))

    candidates.extend([
        pkg_dir / lib_name,
        repo_root / "build" / lib_name,
        repo_root / lib_name,
        Path("build") / lib_name,
        Path(lib_name),
    ])

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    checked = ", ".join(str(p) for p in candidates[:4])
    raise FileNotFoundError(
        f"Missing {lib_name} (checked: {checked}). Run build\\build_c.bat in CMD first."
    )


_LIB_PATH = _resolve_geo_core_lib()
_LIB = ctypes.CDLL(str(_LIB_PATH))

# GEO_API uint64_t geo_morton3d(uint32_t x, uint32_t y, uint32_t z)
_LIB.geo_morton3d.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
_LIB.geo_morton3d.restype = ctypes.c_uint64

# GEO_API const char* geo_zstd_version(void)
_LIB.geo_zstd_version.argtypes = []
_LIB.geo_zstd_version.restype = ctypes.c_char_p

# GEO_API size_t geo_encode_tile(const double* xyz, const uint8_t* rgb, size_t n_pts,
#                                uint64_t morton_code, uint8_t lod_level, uint8_t child_mask,
#                                float geometric_error, int zstd_level,
#                                uint8_t* out_buf, size_t out_cap)
_LIB.geo_encode_tile.argtypes = [
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.c_uint64,
    ctypes.c_uint8,
    ctypes.c_uint8,
    ctypes.c_float,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
]
_LIB.geo_encode_tile.restype = ctypes.c_size_t

# GEO_API size_t geo_decode_tile(const uint8_t* in_buf, size_t in_len,
#                                double* out_xyz, uint8_t* out_rgb, size_t max_pts)
_LIB.geo_decode_tile.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
]
_LIB.geo_decode_tile.restype = ctypes.c_size_t

_STREAM_HEADER_STRUCT = struct.Struct("<4sI")
_STREAM_ENTRY_STRUCT = struct.Struct("<QId")


def zstd_version() -> str:
    raw = _LIB.geo_zstd_version()
    return raw.decode("utf-8", errors="replace") if raw else "unknown"


def morton3d(x: int, y: int, z: int) -> int:
    return int(
        _LIB.geo_morton3d(
            ctypes.c_uint32(max(0, int(x))),
            ctypes.c_uint32(max(0, int(y))),
            ctypes.c_uint32(max(0, int(z))),
        )
    )


def encode_tile_c(
    xyz: np.ndarray,
    rgb: np.ndarray | None,
    morton_code: int,
    lod_level: int = 0,
    child_mask: int = 0,
    geometric_error: float = 0.0,
    zstd_level: int = 3,
) -> bytes:
    pts = np.ascontiguousarray(xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"xyz must have shape (N, 3), got {pts.shape}")
    n_pts = int(pts.shape[0])

    rgb_ptr = None
    if rgb is not None:
        cols = np.ascontiguousarray(rgb, dtype=np.uint8)
        if cols.shape != (n_pts, 3):
            raise ValueError(f"rgb must have shape ({n_pts}, 3), got {cols.shape}")
        rgb_ptr = cols.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    xyz_ptr = pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    capacity = max(65536, n_pts * 64 + 4096)

    for _ in range(4):
        out_buf = (ctypes.c_uint8 * capacity)()
        written = int(
            _LIB.geo_encode_tile(
                xyz_ptr,
                rgb_ptr,
                ctypes.c_size_t(n_pts),
                ctypes.c_uint64(int(morton_code)),
                ctypes.c_uint8(int(lod_level)),
                ctypes.c_uint8(int(child_mask)),
                ctypes.c_float(float(geometric_error)),
                ctypes.c_int(int(zstd_level)),
                out_buf,
                ctypes.c_size_t(capacity),
            )
        )
        if written > 0:
            return bytes(out_buf[:written])
        capacity *= 2

    raise RuntimeError(f"geo_encode_tile failed (n_pts={n_pts}, last_cap={capacity // 2})")


def decode_tile_c(blob: bytes, max_pts: int = 262144) -> Tuple[np.ndarray, np.ndarray | None]:
    raw = np.frombuffer(blob, dtype=np.uint8)
    if raw.size == 0:
        return np.empty((0, 3), dtype=np.float64), None

    buf_ptr = raw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    out_xyz = np.empty((max_pts, 3), dtype=np.float64)
    out_rgb = np.empty((max_pts, 3), dtype=np.uint8)

    count = int(
        _LIB.geo_decode_tile(
            buf_ptr,
            ctypes.c_size_t(raw.size),
            out_xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(max_pts),
        )
    )
    if count <= 0:
        raise RuntimeError("geo_decode_tile failed (returned 0 points)")

    count = min(count, max_pts)
    xyz = np.ascontiguousarray(out_xyz[:count], dtype=np.float64)
    rgb = np.ascontiguousarray(out_rgb[:count], dtype=np.uint8)
    if np.all(rgb == 0):
        return xyz, None
    return xyz, rgb


def stream_append_tile(
    stream_path: str | Path,
    blob: bytes,
    morton_code: int,
    geometric_error: float = 0.0,
) -> int:
    stream_file = Path(stream_path)
    idx_file = Path(f"{stream_file}.idx")
    stream_file.parent.mkdir(parents=True, exist_ok=True)

    if not stream_file.exists():
        with stream_file.open("wb") as f:
            f.write(_STREAM_HEADER_STRUCT.pack(b"GST1", 1))

    offset = stream_file.stat().st_size
    blob_bytes = bytes(blob)
    with stream_file.open("ab") as f:
        f.write(blob_bytes)

    with idx_file.open("ab") as f:
        f.write(
            _STREAM_ENTRY_STRUCT.pack(
                int(morton_code),
                len(blob_bytes),
                float(geometric_error),
            )
        )
    return offset


def read_stream_index(stream_path: str | Path) -> list[tuple[int, int, float]]:
    idx_file = Path(f"{stream_path}.idx")
    if not idx_file.exists():
        return []
    data = idx_file.read_bytes()
    stride = _STREAM_ENTRY_STRUCT.size
    return [
        _STREAM_ENTRY_STRUCT.unpack_from(data, i)
        for i in range(0, len(data) - stride + 1, stride)
    ]


def stream_read_all(stream_path: str | Path) -> list[bytes]:
    stream_file = Path(stream_path)
    idx_file = Path(f"{stream_file}.idx")
    if not stream_file.exists() or not idx_file.exists():
        return []

    entries = read_stream_index(stream_file)
    blobs: list[bytes] = []
    with stream_file.open("rb") as f:
        header = f.read(_STREAM_HEADER_STRUCT.size)
        if len(header) == _STREAM_HEADER_STRUCT.size:
            magic, _ = _STREAM_HEADER_STRUCT.unpack(header)
            if magic != b"GST1":
                f.seek(0)
        for _, length, _ in entries:
            chunk = f.read(length)
            if len(chunk) != length:
                break
            blobs.append(chunk)
    return blobs


def stream_read_tile(stream_path: str | Path, index: int = 0) -> bytes:
    blobs = stream_read_all(stream_path)
    if not blobs or index < 0 or index >= len(blobs):
        raise IndexError(f"Tile index {index} out of range (count={len(blobs)})")
    return blobs[index]