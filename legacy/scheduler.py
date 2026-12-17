from __future__ import annotations

import heapq
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from bridge import decode_tile_c
from octree import SpatialNode


@dataclass(order=True)
class DecodeTask:
    neg_sse: float
    node_id: int = field(compare=False)
    node: SpatialNode = field(compare=False)


class LRUTileCache:
    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self.used_bytes = 0
        self.entries: OrderedDict[int, Tuple[np.ndarray, np.ndarray, int]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, node_id: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if node_id in self.entries:
            self.entries.move_to_end(node_id)
            self.hits += 1
            xyz, rgb, _ = self.entries[node_id]
            return xyz, rgb
        self.misses += 1
        return None

    def put(self, node_id: int, xyz: np.ndarray, rgb: np.ndarray) -> None:
        size = xyz.nbytes + rgb.nbytes
        while self.used_bytes + size > self.max_bytes and self.entries:
            _, (_, _, evicted_size) = self.entries.popitem(last=False)
            self.used_bytes -= evicted_size
            self.evictions += 1
        if size <= self.max_bytes:
            self.entries[node_id] = (xyz, rgb, size)
            self.used_bytes += size


class HeapSchedulerRenderer:
    def __init__(
        self,
        root: SpatialNode,
        shard_bytes: bytes,
        cache_budget_bytes: int = 32 * 1024 * 1024,
        frame_budget_ms: float = 8.0,
        sse_threshold: float = 2.8,
    ):
        self.root = root
        self.shard = shard_bytes
        self.cache = LRUTileCache(cache_budget_bytes)
        self.frame_budget_ms = frame_budget_ms
        self.sse_threshold = sse_threshold
        self._heap: List[DecodeTask] = []

    def compute_sse(
        self, node: SpatialNode, cam_pos: np.ndarray, viewport_h: float, fov_rad: float
    ) -> float:
        dist = max(float(np.linalg.norm(node.center - cam_pos)) - node.radius, 1e-3)
        return (node.geometric_error * viewport_h) / (2.0 * dist * math.tan(fov_rad * 0.5))

    def _select_tiles(
        self,
        node: SpatialNode,
        cam_pos: np.ndarray,
        cam_dir: np.ndarray,
        viewport_h: float,
        fov_rad: float,
        out: List[Tuple[SpatialNode, float]],
    ) -> None:
        to_node = node.center - cam_pos
        dist = float(np.linalg.norm(to_node))
        if dist > node.radius and float(np.dot(to_node / dist, cam_dir)) < math.cos(fov_rad * 0.9):
            return

        sse = self.compute_sse(node, cam_pos, viewport_h, fov_rad)
        if sse > self.sse_threshold and node.children:
            for child in node.children:
                self._select_tiles(child, cam_pos, cam_dir, viewport_h, fov_rad, out)
        else:
            out.append((node, sse))

    def step_frame(
        self,
        cam_pos: np.ndarray,
        cam_dir: np.ndarray,
        viewport_h: float = 1080.0,
        fov_deg: float = 60.0,
    ) -> Dict[str, object]:
        t_start = time.perf_counter()
        cam_dir = cam_dir / np.linalg.norm(cam_dir)

        selected: List[Tuple[SpatialNode, float]] = []
        self._select_tiles(
            self.root, cam_pos, cam_dir, viewport_h, math.radians(fov_deg), selected
        )

        self._heap.clear()
        rendered_tiles: List[Tuple[SpatialNode, np.ndarray, np.ndarray]] = []
        for node, sse in selected:
            cached = self.cache.get(node.node_id)
            if cached is not None:
                rendered_tiles.append((node, cached[0], cached[1]))
            else:
                heapq.heappush(self._heap, DecodeTask(-sse, node.node_id, node))

        decoded_now = 0
        while self._heap:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            if elapsed_ms >= self.frame_budget_ms and decoded_now > 0:
                break
            task = heapq.heappop(self._heap)
            chunk = self.shard[task.node.byte_offset : task.node.byte_offset + task.node.byte_length]
            xyz, rgb = decode_tile_c(chunk)
            self.cache.put(task.node_id, xyz, rgb)
            rendered_tiles.append((task.node, xyz, rgb))
            decoded_now += 1

        frame_ms = (time.perf_counter() - t_start) * 1000.0
        total_req = max(1, self.cache.hits + self.cache.misses)
        return {
            "frame_ms": frame_ms,
            "hit_rate": (self.cache.hits / total_req) * 100.0,
            "decoded_now": decoded_now,
            "deferred": len(self._heap),
            "tiles": rendered_tiles,
        }