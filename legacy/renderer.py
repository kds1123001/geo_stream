# filepath: geo_stream/renderer.py
from __future__ import annotations

import math
import time
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np

from octree import SpatialNode
from tile_format import decode_tile


class LRUTileCache:
    """Bounded CPU/GPU staging cache tracking hits, misses, and evictions."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self.used_bytes = 0
        self.entries: OrderedDict[int, Tuple[np.ndarray, int]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, node_id: int) -> Optional[np.ndarray]:
        if node_id in self.entries:
            self.entries.move_to_end(node_id)
            self.hits += 1
            return self.entries[node_id][0]
        self.misses += 1
        return None

    def put(self, node_id: int, data: np.ndarray) -> None:
        size = data.nbytes
        while self.used_bytes + size > self.max_bytes and self.entries:
            _, (_, evicted_size) = self.entries.popitem(last=False)
            self.used_bytes -= evicted_size
            self.evictions += 1
        if size <= self.max_bytes:
            self.entries[node_id] = (data, size)
            self.used_bytes += size


class StreamRendererSimulator:
    """Simulates a 60 FPS out-of-core render loop with SSE pruning and upload budgets."""

    def __init__(
        self,
        root: SpatialNode,
        shard_bytes: bytes,
        cache_budget_bytes: int = 16 * 1024 * 1024,
        upload_budget_bytes_per_frame: int = 4 * 1024 * 1024,
        sse_threshold: float = 2.5,
    ):
        self.root = root
        self.shard = shard_bytes
        self.cache = LRUTileCache(cache_budget_bytes)
        self.upload_budget = upload_budget_bytes_per_frame
        self.sse_threshold = sse_threshold

    def compute_sse(
        self, node: SpatialNode, cam_pos: np.ndarray, viewport_h: float, fov_rad: float
    ) -> float:
        dist = max(float(np.linalg.norm(node.center - cam_pos)) - node.radius, 1e-3)
        return (node.geometric_error * viewport_h) / (2.0 * dist * math.tan(fov_rad * 0.5))

    def select_visible_tiles(
        self,
        node: SpatialNode,
        cam_pos: np.ndarray,
        cam_dir: np.ndarray,
        viewport_h: float,
        fov_rad: float,
        out: List[SpatialNode],
    ) -> None:
        to_node = node.center - cam_pos
        dist = float(np.linalg.norm(to_node))
        if dist > node.radius and float(np.dot(to_node / dist, cam_dir)) < math.cos(fov_rad * 0.85):
            return

        sse = self.compute_sse(node, cam_pos, viewport_h, fov_rad)
        if sse > self.sse_threshold and node.children:
            for child in node.children:
                self.select_visible_tiles(child, cam_pos, cam_dir, viewport_h, fov_rad, out)
        else:
            out.append(node)

    def render_frame(
        self,
        cam_pos: np.ndarray,
        cam_dir: np.ndarray,
        viewport_h: float = 1080.0,
        fov_deg: float = 60.0,
    ) -> Dict[str, float]:
        t0 = time.perf_counter()
        cam_dir = cam_dir / np.linalg.norm(cam_dir)
        selected: List[SpatialNode] = []
        self.select_visible_tiles(
            self.root, cam_pos, cam_dir, viewport_h, math.radians(fov_deg), selected
        )

        uploaded_bytes = 0
        rendered_points = 0
        for node in selected:
            pts = self.cache.get(node.node_id)
            if pts is None:
                if uploaded_bytes >= self.upload_budget:
                    continue
                raw_chunk = self.shard[node.byte_offset : node.byte_offset + node.byte_length]
                _, pts, _ = decode_tile(raw_chunk)
                self.cache.put(node.node_id, pts)
                uploaded_bytes += pts.nbytes
            rendered_points += len(pts)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "frame_ms": elapsed_ms,
            "selected_tiles": len(selected),
            "rendered_points": rendered_points,
            "uploaded_kb": uploaded_bytes / 1024.0,
        }