
from pathlib import Path
import sys
from colorama import Fore
import time

ROOT_DIR = Path(__file__).resolve().parent
PKG_DIR = ROOT_DIR / "geo_pkg"
DATA_DIR = ROOT_DIR / "data"
OUT_DIR = ROOT_DIR / "outputs"

for p in (str(ROOT_DIR), str(PKG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
# main.py
from pathlib import Path
import math
import numpy as np

from bridge import (
    zstd_version,
    morton3d,
    encode_tile_c,
    decode_tile_c,
    stream_append_tile,
    stream_read_tile,
    read_stream_index,
)
from gl_viewer import _iceland_terrain_xyz, _compute_normals_and_ao, _compute_diffuse_and_water, run_viewer
from lidar_feed import iter_live_lidar_batches, fetch_usgs_3dep_metadata


def _prompt_mode() -> str:
    time.sleep(1)
    print(Fore.MAGENTA + "\n=== geo_stream mode ===")
    time.sleep(1)
    print(Fore.WHITE + "1) normal   - Standard grid + Zstd tile + GIF & OpenGL viewer")
    print(Fore.WHITE + "2) advanced - Live LiDAR feed + Zstd stream + GIF & OpenGL viewer")
    time.sleep(1)
    while True:
        choice = input(Fore.WHITE + "Choose mode [normal/advanced] (default: advanced): ").strip().lower()
        if choice in ("", "2", "advanced", "adv", "a"):
            return "advanced"
        if choice in ("1", "normal", "norm", "n"):
            return "normal"
        print(Fore.RED + "Please enter 'normal' or 'advanced'.")


def _prompt_lidar_source() -> str | None:
    time.sleep(1)
    print(Fore.WHITE + "\n[LiDAR Live Feed] Leave blank for live simulated USGS/3DEP-style scan feed,")
    time.sleep(1)
    print(Fore.GREEN + "\n[you should consider playing minecraft...]")
    time.sleep(1.5)
    print(Fore.WHITE + "or enter path to a local .las/.laz/.xyz/.csv/.npy LiDAR file:")
    time.sleep(1)
    src = input(Fore.WHITE + "LiDAR source path (blank = live stream): ").strip().strip('"')
    time.sleep(1)
    return src if src else None


def _render_terrain_gif(
    xyz: np.ndarray,
    gif_path: Path,
    res: int | None = None,
    frames: int = 24,
    size: int = 512,
    advanced: bool = True,
    rgb: np.ndarray | None = None,
) -> Path | None:
    try:
        from PIL import Image
    except ImportError:
        print(Fore.RED + "[geo_stream] Pillow not installed ('pip install pillow'); skipping GIF export.")
        return None

    pts = np.asarray(xyz, dtype=np.float32)
    if len(pts) == 0:
        return None

    if rgb is not None and len(rgb) == len(pts):
        cols = np.asarray(rgb, dtype=np.float32) / 255.0
        water = np.zeros(len(pts), dtype=np.float32)
    elif res is not None and res * res == len(pts):
        normals, ao = _compute_normals_and_ao(pts.astype(np.float64), res, res)
        cols, water = _compute_diffuse_and_water(pts.astype(np.float64), normals, ao)
    else:
        y = pts[:, 1]
        y_min, y_max = float(np.min(y)), float(np.max(y))
        h = np.clip((y - y_min) / max(y_max - y_min, 1e-5), 0.0, 1.0)
        r = np.clip(0.28 + 0.65 * h, 0.0, 1.0)
        g = np.clip(0.45 + 0.35 * np.sin(h * math.pi * 0.85), 0.0, 1.0)
        b = np.clip(0.22 + 0.72 * (h ** 1.6), 0.0, 1.0)
        cols = np.column_stack([r, g, b]).astype(np.float32)
        water = np.zeros(len(pts), dtype=np.float32)

    x_min, x_max = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
    y_min, y_max = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
    z_min, z_max = float(np.min(pts[:, 2])), float(np.max(pts[:, 2]))

    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    cz = 0.5 * (z_min + z_max)
    span = max(x_max - x_min, z_max - z_min, 1e-3)

    stride = max(1, len(pts) // (12000 if advanced else 4500))
    p_sub = pts[::stride] - np.array([cx, cy, cz], dtype=np.float32)
    c_sub = cols[::stride]
    w_sub = water[::stride]

    sky_r = np.linspace(92, 198, size, dtype=np.uint8)[:, None]
    sky_g = np.linspace(158, 224, size, dtype=np.uint8)[:, None]
    sky_b = np.linspace(224, 242, size, dtype=np.uint8)[:, None]
    base_sky = np.zeros((size, size, 3), dtype=np.uint8)
    base_sky[:, :, 0] = sky_r
    base_sky[:, :, 1] = sky_g
    base_sky[:, :, 2] = sky_b

    pil_frames = []
    for f_idx in range(frames):
        ang = (2.0 * math.pi * f_idx) / max(frames, 1)
        ca, sa = math.cos(ang), math.sin(ang)

        rx = p_sub[:, 0] * ca + p_sub[:, 2] * sa
        rz = -p_sub[:, 0] * sa + p_sub[:, 2] * ca
        ry = p_sub[:, 1]

        tilt = 0.42
        ct, st = math.cos(tilt), math.sin(tilt)
        py = ry * ct - rz * st
        pz = ry * st + rz * ct

        scale = (size * 0.68) / span
        u = np.clip(((rx * scale) + size * 0.5).astype(np.int32), 0, size - 1)
        v = np.clip(((size * 0.56) - (py * scale)).astype(np.int32), 0, size - 1)

        order = np.argsort(pz)
        u_s, v_s = u[order], v[order]
        rgb_s = np.clip(c_sub[order] * 255.0, 0, 255).astype(np.uint8)
        if advanced:
            w_s = w_sub[order]
            water_tint = np.array([64, 138, 166], dtype=np.float32)
            rgb_s = np.clip(
                rgb_s.astype(np.float32) * (1.0 - 0.65 * w_s[:, None]) + water_tint * (0.65 * w_s[:, None]),
                0,
                255,
            ).astype(np.uint8)

        canvas = base_sky.copy()
        dot_r = 2 if advanced else 1
        for px, py_i, col in zip(u_s, v_s, rgb_s):
            x0, x1 = max(0, int(px) - dot_r), min(size, int(px) + dot_r + 1)
            y0, y1 = max(0, int(py_i) - dot_r), min(size, int(py_i) + dot_r + 1)
            canvas[y0:y1, x0:x1] = col

        pil_frames.append(Image.fromarray(canvas, mode="RGB"))

    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=65,
        loop=0,
    )
    return gif_path


def _reset_stream_files(stream_path: Path) -> None:
    if stream_path.exists():
        stream_path.unlink()
    idx_path = Path(f"{stream_path}.idx")
    if idx_path.exists():
        idx_path.unlink()


def run_normal_pipeline(stream_path: Path, gif_path: Path):
    res = 128
    span = 140.0
    _reset_stream_files(stream_path)

    xyz = _iceland_terrain_xyz(res=res, span=span)
    m_code = morton3d(0, 0, 0)
    blob = encode_tile_c(xyz, None, m_code, lod_level=0, child_mask=0, geometric_error=0.25, zstd_level=1)
    stream_append_tile(stream_path, blob, m_code, geometric_error=0.25)

    entries = read_stream_index(stream_path)
    read_blob = stream_read_tile(stream_path, entries[0]["file_offset"], entries[0]["byte_len"])
    decoded_xyz, decoded_rgb = decode_tile_c(read_blob, max_pts=res * res + 4096)

    print(f"[normal] Zstd {zstd_version()} | {res}x{res} ({len(decoded_xyz)} pts) -> {stream_path}")
    _render_terrain_gif(decoded_xyz, gif_path, res=res, frames=18, size=420, advanced=False, rgb=decoded_rgb)
    print(f"[normal] GIF saved -> {gif_path.resolve()}")
    return [read_blob], None, res, span


def run_advanced_lidar_pipeline(stream_path: Path, gif_path: Path):
    span = 150.0
    _reset_stream_files(stream_path)
    source = _prompt_lidar_source()

    meta = fetch_usgs_3dep_metadata(-105.35, 39.95, -105.20, 40.05)
    if meta and "total" in meta:
        print(f"[advanced] USGS 3DEP open catalog matches in sample bbox: {meta['total']}")
    else:
        print("[advanced] Using live local/simulated LiDAR stream (offline-safe)")

    blobs: list[bytes] = []
    all_xyz = []
    all_rgb = []

    stream_iter = iter_live_lidar_batches(
        source_path=source,
        batches=3,
        points_per_batch=8000,
        target_span=span,
        delay_sec=0.02,
    )
    for b_idx, b_xyz, b_rgb in stream_iter:
        m_code = morton3d(b_idx, 0, 1)
        blob = encode_tile_c(b_xyz, b_rgb, m_code, lod_level=0, child_mask=0, geometric_error=0.1, zstd_level=3)
        stream_append_tile(stream_path, blob, m_code, geometric_error=0.1)
        blobs.append(blob)
        all_xyz.append(b_xyz)
        if b_rgb is not None:
            all_rgb.append(b_rgb)
        print(f"[advanced] Streamed initial batch {b_idx + 1}: {len(b_xyz)} pts -> {len(blob)} B")

    merged_xyz = np.vstack(all_xyz)
    merged_rgb = np.vstack(all_rgb) if len(all_rgb) == len(all_xyz) else None
    _render_terrain_gif(merged_xyz, gif_path, res=None, frames=24, size=512, advanced=True, rgb=merged_rgb)
    print(f"[advanced] GIF saved -> {gif_path.resolve()}")

    # Additional live LiDAR generator that feeds straight into the open OpenGL viewer
    live_gl_stream = iter_live_lidar_batches(
        source_path=source,
        batches=3,
        points_per_batch=8000,
        target_span=span,
        delay_sec=0.08,
    )
    return blobs, live_gl_stream, 224, span


def main() -> None:
    mode = _prompt_mode()
    stream_path = Path("geo_world.gstream")
    gif_path = Path("lidar_terrain.gif")

    if mode == "advanced":
        blobs, live_stream, res, span = run_advanced_lidar_pipeline(stream_path, gif_path)
    else:
        blobs, live_stream, res, span = run_normal_pipeline(stream_path, gif_path)

    ans = input("Launch OpenGL viewer now (with live LiDAR connected)? [Y/n]: ").strip().lower()
    if ans in ("", "y", "yes"):
        run_viewer(
            res=res,
            span=span,
            blobs=blobs,
            lidar_stream=live_stream,
            stream_path=str(stream_path),
        )


if __name__ == "__main__":
    main()
