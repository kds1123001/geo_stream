# lidar_feed.py
from pathlib import Path
import json
import math
import time
import urllib.request
import urllib.error
import numpy as np


def _normalize_xyz(xyz: np.ndarray, target_span: float = 150.0) -> np.ndarray:
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
        raise ValueError("LiDAR points must be a non-empty (N, 3) array")

    finite = np.all(np.isfinite(arr), axis=1)
    arr = arr[finite]
    if len(arr) == 0:
        raise ValueError("No finite LiDAR points found")

    mins = np.min(arr, axis=0)
    maxs = np.max(arr, axis=0)
    dx = max(float(maxs[0] - mins[0]), 1e-5)
    dz = max(float(maxs[2] - mins[2]), 1e-5)
    dy = max(float(maxs[1] - mins[1]), 1e-5)

    cx = 0.5 * (mins[0] + maxs[0])
    cz = 0.5 * (mins[2] + maxs[2])

    scale_xz = target_span / max(dx, dz)
    out = np.empty_like(arr, dtype=np.float64)
    out[:, 0] = (arr[:, 0] - cx) * scale_xz
    out[:, 2] = (arr[:, 2] - cz) * scale_xz
    relief_scale = min(scale_xz, 36.0 / dy)
    out[:, 1] = (arr[:, 1] - mins[1]) * relief_scale
    return out


def points_to_regular_grid(
    xyz: np.ndarray,
    grid_res: int = 96,
    span: float = 150.0,
    fill_passes: int = 18,
) -> np.ndarray:
    """Converts irregular (N, 3) LiDAR points onto a regular (grid_res*grid_res, 3) heightfield."""
    pts = np.asarray(xyz, dtype=np.float64)
    xs = np.linspace(-span * 0.5, span * 0.5, grid_res, dtype=np.float64)
    zs = np.linspace(-span * 0.5, span * 0.5, grid_res, dtype=np.float64)
    xx, zz = np.meshgrid(xs, zs)

    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        yy = np.zeros_like(xx)
        return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) == 0:
        yy = np.zeros_like(xx)
        return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    u = np.clip(((pts[:, 0] + span * 0.5) / max(span, 1e-6)) * (grid_res - 1), 0.0, grid_res - 1.0 - 1e-6)
    v = np.clip(((pts[:, 2] + span * 0.5) / max(span, 1e-6)) * (grid_res - 1), 0.0, grid_res - 1.0 - 1e-6)

    iu = u.astype(np.int32)
    iv = v.astype(np.int32)
    fu = u - iu
    fv = v - iv

    height_sum = np.zeros((grid_res, grid_res), dtype=np.float64)
    weight_sum = np.zeros((grid_res, grid_res), dtype=np.float64)

    corners = [
        (iu, iv, (1.0 - fu) * (1.0 - fv)),
        (np.minimum(iu + 1, grid_res - 1), iv, fu * (1.0 - fv)),
        (iu, np.minimum(iv + 1, grid_res - 1), (1.0 - fu) * fv),
        (np.minimum(iu + 1, grid_res - 1), np.minimum(iv + 1, grid_res - 1), fu * fv),
    ]
    y_vals = pts[:, 1]
    for ci, cj, w in corners:
        np.add.at(height_sum, (cj, ci), y_vals * w)
        np.add.at(weight_sum, (cj, ci), w)

    known = weight_sum > 1e-9
    grid_y = np.zeros((grid_res, grid_res), dtype=np.float64)
    grid_y[known] = height_sum[known] / weight_sum[known]

    baseline_y = float(np.median(grid_y[known])) if np.any(known) else 0.0
    filled = grid_y.copy()
    filled[~known] = baseline_y
    mask = known.copy()

    for _ in range(fill_passes):
        acc = np.zeros_like(filled)
        cnt = np.zeros_like(filled)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            r0, r1 = max(0, -dr), min(grid_res, grid_res - dr)
            c0, c1 = max(0, -dc), min(grid_res, grid_res - dc)
            src_m = mask[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
            src_v = filled[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
            acc[r0:r1, c0:c1] += np.where(src_m, src_v, 0.0)
            cnt[r0:r1, c0:c1] += np.where(src_m, 1.0, 0.0)

        has_neighbor = cnt > 0.0
        update_cells = (~mask) & has_neighbor
        if np.any(update_cells):
            filled[update_cells] = acc[update_cells] / cnt[update_cells]
            mask[update_cells] = True
        else:
            smooth_acc = filled.copy()
            smooth_cnt = np.ones_like(filled)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                r0, r1 = max(0, -dr), min(grid_res, grid_res - dr)
                c0, c1 = max(0, -dc), min(grid_res, grid_res - dc)
                smooth_acc[r0:r1, c0:c1] += filled[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
                smooth_cnt[r0:r1, c0:c1] += 1.0
            filled = smooth_acc / smooth_cnt

    return np.column_stack([xx.ravel(), filled.ravel(), zz.ravel()])


def load_lidar_file(path: str | Path, max_points: int = 80000, target_span: float = 150.0) -> tuple[np.ndarray, np.ndarray | None]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"LiDAR file not found: {p}")

    ext = p.suffix.lower()
    if ext in (".las", ".laz"):
        try:
            import laspy
        except ImportError as exc:
            raise RuntimeError("Install 'laspy' (and 'lazrs' for .laz) to read .las/.laz files: pip install laspy lazrs") from exc

        with laspy.open(str(p)) as reader:
            pts_list = []
            rgb_list = []
            total = 0
            for chunk in reader.chunk_iterator(max_points):
                take = min(len(chunk), max_points - total)
                if take <= 0:
                    break
                x = np.asarray(chunk.x[:take], dtype=np.float64)
                y = np.asarray(chunk.z[:take], dtype=np.float64)
                z = np.asarray(chunk.y[:take], dtype=np.float64)
                pts_list.append(np.column_stack([x, y, z]))
                if hasattr(chunk, "red") and hasattr(chunk, "green") and hasattr(chunk, "blue"):
                    r = np.clip(np.asarray(chunk.red[:take], dtype=np.float64) / 256.0, 0, 255).astype(np.uint8)
                    g = np.clip(np.asarray(chunk.green[:take], dtype=np.float64) / 256.0, 0, 255).astype(np.uint8)
                    b = np.clip(np.asarray(chunk.blue[:take], dtype=np.float64) / 256.0, 0, 255).astype(np.uint8)
                    rgb_list.append(np.column_stack([r, g, b]))
                total += take
                if total >= max_points:
                    break

        xyz = _normalize_xyz(np.vstack(pts_list), target_span=target_span)
        rgb = np.vstack(rgb_list)[: len(xyz)] if rgb_list else None
        return xyz, rgb

    if ext == ".npy":
        arr = np.load(str(p))
        if arr.shape[1] >= 6:
            return _normalize_xyz(arr[:max_points, :3], target_span=target_span), np.clip(arr[:max_points, 3:6], 0, 255).astype(np.uint8)
        return _normalize_xyz(arr[:max_points, :3], target_span=target_span), None

    raw = np.loadtxt(str(p), delimiter="," if ext == ".csv" else None, max_rows=max_points)
    if raw.ndim == 1:
        raw = raw[None, :]
    rgb = np.clip(raw[:, 3:6], 0, 255).astype(np.uint8) if raw.shape[1] >= 6 else None
    xyz = _normalize_xyz(raw[:, :3], target_span=target_span)
    return xyz, rgb


def fetch_usgs_3dep_metadata(xmin: float, ymin: float, xmax: float, ymax: float, timeout: float = 5.0) -> dict | None:
    url = (
        "https://tnmaccess.nationalmap.gov/api/v1/products?"
        f"datasets=Lidar%20Point%20Cloud%20(LPC)&bbox={xmin},{ymin},{xmax},{ymax}&max=3&outputFormat=JSON"
    )
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None


def _distinct_live_scan_batch(
    batch_idx: int,
    points_per_batch: int,
    target_span: float,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Generates a distinct plateau/mesa + stepped terrace scan so blank input is visibly different."""
    rng = np.random.default_rng(seed + batch_idx * 37)
    u = rng.uniform(-0.5, 0.5, size=points_per_batch) * target_span
    v = rng.uniform(-0.5, 0.5, size=points_per_batch) * target_span

    # Stepped mesas & twin buttes instead of smooth alpine cones
    mesa1 = 22.0 * np.clip(1.0 - np.hypot((u + 28.0) * 0.024, (v + 14.0) * 0.024), 0.0, 1.0)
    mesa1 = np.floor(mesa1 / 4.5) * 4.5 + np.clip((mesa1 % 4.5) * 1.4, 0.0, 4.5)

    butte2 = 16.0 * np.exp(-(((u - 30.0) ** 2 * 0.0032) + ((v - 18.0) ** 2 * 0.0032)))
    canyon_cut = -9.0 * np.exp(-((((u * 0.7 - v * 0.7) - 6.0) ** 2) / (2.0 * 7.5 ** 2)))
    terraces = 2.4 * np.sin(u * 0.09) * np.sin(v * 0.09) + rng.normal(0.0, 0.22, size=points_per_batch)

    elev = (mesa1 + butte2 + canyon_cut + terraces).astype(np.float64)
    xyz = np.column_stack([u, elev, v])

    # Distinct sandstone / canyon / high-plateau RGB palette
    h = np.clip((elev - np.min(elev)) / max(float(np.max(elev) - np.min(elev)), 1e-5), 0.0, 1.0)
    r = np.clip(155 + 85 * h, 0, 255).astype(np.uint8)
    g = np.clip(95 + 75 * np.sin(h * math.pi * 0.7), 0, 255).astype(np.uint8)
    b = np.clip(68 + 115 * (h ** 1.4), 0, 255).astype(np.uint8)
    rgb = np.column_stack([r, g, b])
    return xyz, rgb


def iter_live_lidar_batches(
    source_path: str | None = None,
    batches: int = 4,
    points_per_batch: int = 8000,
    target_span: float = 150.0,
    delay_sec: float = 0.05,
):
    if source_path:
        xyz_all, rgb_all = load_lidar_file(source_path, max_points=batches * points_per_batch, target_span=target_span)
        n = len(xyz_all)
        step = max(1, math.ceil(n / max(batches, 1)))
        for b in range(batches):
            s = b * step
            e = min(n, s + step)
            if s >= n:
                break
            if delay_sec > 0:
                time.sleep(delay_sec)
            yield b, xyz_all[s:e], (rgb_all[s:e] if rgb_all is not None else None)
        return

    for b in range(batches):
        if delay_sec > 0:
            time.sleep(delay_sec)
        xyz, rgb = _distinct_live_scan_batch(b, points_per_batch=points_per_batch, target_span=target_span)
        yield b, xyz, rgb