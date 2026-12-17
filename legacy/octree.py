from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from bridge import encode_tile_c, morton3d


@dataclass
class SpatialNode:
    node_id: int
    morton: int
    lod: int
    bmin: np.ndarray
    bmax: np.ndarray
    center: np.ndarray
    radius: float
    geometric_error: float
    byte_offset: int
    byte_length: int
    children: List[SpatialNode] = field(default_factory=list)


class OutOfCoreOctreeBuilder:
    def __init__(self, max_pts_per_tile: int = 2048, max_depth: int = 5, zstd_level: int = 3):
        self.max_pts_per_tile = max_pts_per_tile
        self.max_depth = max_depth
        self.zstd_level = zstd_level
        self._next_id = 0
        self._shard = bytearray()

    def build(
        self, points: np.ndarray, colors: Optional[np.ndarray] = None
    ) -> Tuple[SpatialNode, bytes]:
        bmin = points.min(axis=0)
        bmax = points.max(axis=0)
        root = self._subdivide(points, colors, bmin, bmax, depth=0, grid_pos=(0, 0, 0))
        return root, bytes(self._shard)

    def _subdivide(
        self,
        pts: np.ndarray,
        cols: Optional[np.ndarray],
        bmin: np.ndarray,
        bmax: np.ndarray,
        depth: int,
        grid_pos: Tuple[int, int, int],
    ) -> SpatialNode:
        center = (bmin + bmax) * 0.5
        radius = float(np.linalg.norm(bmax - center))
        m_code = morton3d(*grid_pos)
        node_id = self._next_id
        self._next_id += 1

        is_leaf = len(pts) <= self.max_pts_per_tile or depth >= self.max_depth
        if is_leaf:
            rep_pts, rep_cols = pts, cols
            geom_err = radius * 0.015
        else:
            stride = max(1, len(pts) // self.max_pts_per_tile)
            rep_pts = pts[::stride]
            rep_cols = cols[::stride] if cols is not None else None
            geom_err = radius * (0.30 / (1.0 + depth * 0.45))

        children: List[SpatialNode] = []
        child_mask = 0
        if not is_leaf:
            mid = (bmin + bmax) * 0.5
            for octant in range(8):
                dx = 1 if (octant & 1) else 0
                dy = 1 if (octant & 2) else 0
                dz = 1 if (octant & 4) else 0
                mask = (
                    ((pts[:, 0] >= mid[0]) if dx else (pts[:, 0] < mid[0]))
                    & ((pts[:, 1] >= mid[1]) if dy else (pts[:, 1] < mid[1]))
                    & ((pts[:, 2] >= mid[2]) if dz else (pts[:, 2] < mid[2]))
                )
                if not np.any(mask):
                    continue
                child_mask |= 1 << octant
                cbmin = np.array([
                    mid[0] if dx else bmin[0],
                    mid[1] if dy else bmin[1],
                    mid[2] if dz else bmin[2],
                ])
                cbmax = np.array([
                    bmax[0] if dx else mid[0],
                    bmax[1] if dy else mid[1],
                    bmax[2] if dz else mid[2],
                ])
                cpos = (grid_pos[0] * 2 + dx, grid_pos[1] * 2 + dy, grid_pos[2] * 2 + dz)
                children.append(
                    self._subdivide(
                        pts[mask],
                        cols[mask] if cols is not None else None,
                        cbmin, cbmax, depth + 1, cpos,
                    )
                )

        blob = encode_tile_c(
            rep_pts, rep_cols, m_code, depth, child_mask, geom_err, self.zstd_level
        )
        offset = len(self._shard)
        self._shard.extend(blob)

        return SpatialNode(
            node_id=node_id,
            morton=m_code,
            lod=depth,
            bmin=bmin.copy(),
            bmax=bmax.copy(),
            center=center,
            radius=radius,
            geometric_error=geom_err,
            byte_offset=offset,
            byte_length=len(blob),
            children=children,
        )