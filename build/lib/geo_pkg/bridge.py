# geo_pkg/bridge.py (DLL path lookup helper)
from pathlib import Path
import ctypes

def _load_geo_core() -> ctypes.CDLL:
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "build" / "geo_core.dll",
        here.parent / "geo_core.dll",
        here / "geo_core.dll",
        Path("build/geo_core.dll"),
        Path("geo_core.dll"),
    ]
    for cand in candidates:
        if cand.exists():
            return ctypes.CDLL(str(cand))
    raise FileNotFoundError("Could not locate geo_core.dll in build/ or project root")
# bridge.py
import ctypes
from pathlib import Path
import numpy as np

_LIB_PATH = Path(__file__).resolve().parent / "geo_core.dll"
if not _LIB_PATH.exists():
    raise FileNotFoundError(f"Missing {_LIB_PATH}. Run build_c.bat in CMD first.")

_lib = ctypes.CDLL(str(_LIB_PATH))

_lib.geo_zstd_version.argtypes = []
_lib.geo_zstd_version.restype = ctypes.c_char_p

_lib.geo_morton3d.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
_lib.geo_morton3d.restype = ctypes.c_uint64

_lib.geo_encode_tile.argtypes = [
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
_lib.geo_encode_tile.restype = ctypes.c_size_t

_lib.geo_decode_tile.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
]
_lib.geo_decode_tile.restype = ctypes.c_size_t

_lib.geo_stream_append_tile.argtypes = [
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.c_uint64,
    ctypes.c_float,
]
_lib.geo_stream_append_tile.restype = ctypes.c_int

_lib.geo_stream_read_tile.argtypes = [
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
]
_lib.geo_stream_read_tile.restype = ctypes.c_size_t

_IDX_DTYPE = np.dtype([
    ("morton_code", "<u8"),
    ("file_offset", "<u8"),
    ("byte_len", "<u4"),
    ("geometric_error", "<f4"),
])


def zstd_version() -> str:
    ver = _lib.geo_zstd_version()
    return ver.decode("utf-8", errors="replace") if ver else "unknown"


def morton3d(x: int, y: int, z: int) -> int:
    return int(_lib.geo_morton3d(int(x), int(y), int(z)))


def encode_tile_c(
    xyz: np.ndarray,
    rgb: np.ndarray | None,
    morton_code: int,
    lod_level: int = 0,
    child_mask: int = 0,
    geometric_error: float = 0.1,
    zstd_level: int = 3,
) -> bytes:
    xyz_c = np.ascontiguousarray(xyz, dtype=np.float64)
    if xyz_c.ndim != 2 or xyz_c.shape[1] != 3 or xyz_c.shape[0] == 0:
        raise ValueError("xyz must be a non-empty (N, 3) array")

    n_pts = int(xyz_c.shape[0])
    if rgb is not None:
        rgb_c = np.ascontiguousarray(rgb, dtype=np.uint8)
        if rgb_c.shape != (n_pts, 3):
            raise ValueError("rgb must have shape (N, 3) matching xyz")
        rgb_ptr = rgb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        raw_bytes = n_pts * 8
    else:
        rgb_ptr = None
        raw_bytes = n_pts * 6

    out_cap = 64 + raw_bytes + (raw_bytes // 4) + 256
    out_buf = np.empty(out_cap, dtype=np.uint8)

    written = _lib.geo_encode_tile(
        xyz_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        rgb_ptr,
        n_pts,
        int(morton_code),
        int(lod_level),
        int(child_mask),
        float(geometric_error),
        int(zstd_level),
        out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_cap,
    )
    if written == 0:
        raise RuntimeError("geo_encode_tile failed")
    return bytes(out_buf[:written].tobytes())


def decode_tile_c(blob: bytes, max_pts: int = 262144) -> tuple[np.ndarray, np.ndarray | None]:
    if not blob:
        raise ValueError("blob is empty")
    in_arr = np.frombuffer(blob, dtype=np.uint8)
    has_rgb = bool(in_arr[6] & 2) if len(in_arr) >= 8 else False

    out_xyz = np.empty((max_pts, 3), dtype=np.float64)
    out_rgb = np.empty((max_pts, 3), dtype=np.uint8) if has_rgb else None
    rgb_ptr = out_rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if out_rgb is not None else None

    n_pts = _lib.geo_decode_tile(
        in_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        len(in_arr),
        out_xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        rgb_ptr,
        int(max_pts),
    )
    if n_pts == 0:
        raise RuntimeError("geo_decode_tile failed")
    return out_xyz[:n_pts], (out_rgb[:n_pts] if out_rgb is not None else None)


def stream_append_tile(
    stream_path: str | Path,
    blob: bytes,
    morton_code: int,
    geometric_error: float = 0.1,
) -> None:
    p_str = str(Path(stream_path).resolve()).encode("utf-8")
    arr = np.frombuffer(blob, dtype=np.uint8)
    ok = _lib.geo_stream_append_tile(
        p_str,
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        len(arr),
        int(morton_code),
        float(geometric_error),
    )
    if ok != 1:
        raise RuntimeError(f"geo_stream_append_tile failed for {stream_path}")


def stream_read_tile(stream_path: str | Path, file_offset: int, byte_len: int) -> bytes:
    p_str = str(Path(stream_path).resolve()).encode("utf-8")
    out_buf = np.empty(int(byte_len), dtype=np.uint8)
    got = _lib.geo_stream_read_tile(
        p_str,
        int(file_offset),
        int(byte_len),
        out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        len(out_buf),
    )
    if got != int(byte_len):
        raise RuntimeError(f"geo_stream_read_tile read {got}/{byte_len} bytes from {stream_path}")
    return bytes(out_buf[:got].tobytes())


def read_stream_index(stream_path: str | Path) -> list[dict]:
    idx_path = Path(f"{Path(stream_path).resolve()}.idx")
    if not idx_path.exists():
        return []
    raw = idx_path.read_bytes()
    if not raw:
        return []
    recs = np.frombuffer(raw, dtype=_IDX_DTYPE)
    return [
        {
            "morton_code": int(r["morton_code"]),
            "file_offset": int(r["file_offset"]),
            "byte_len": int(r["byte_len"]),
            "geometric_error": float(r["geometric_error"]),
        }
        for r in recs
    ]