# filepath: geo_stream/tile_format.py
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

# 64-byte header: <4sHHQB BH f 3d 3f I
HEADER_FORMAT = "<4sHHQBBHf3d3fI"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
assert HEADER_SIZE == 64, f"Header must be 64 bytes, got {HEADER_SIZE}"

MAGIC = b"GTL1"
VERSION = 1
FLAG_COMPRESSED = 1 << 0
FLAG_HAS_RGB = 1 << 1


def morton3d(x: int, y: int, z: int) -> int:
    """Interleave lowest 21 bits of x, y, z into a 63-bit Z-order Morton key."""
    def split_by_3(a: int) -> int:
        a &= 0x1FFFFF
        a = (a | a << 32) & 0x1F00000000FFFF
        a = (a | a << 16) & 0x1F0000FF0000FF
        a = (a | a << 8) & 0x100F00F00F00F00F
        a = (a | a << 4) & 0x10C30C30C30C30C3
        a = (a | a << 2) & 0x1249249249249249
        return a

    return split_by_3(x) | (split_by_3(y) << 1) | (split_by_3(z) << 2)


@dataclass
class TileHeader:
    magic: bytes
    version: int
    flags: int
    morton_code: int
    lod_level: int
    child_mask: int
    geometric_error: float
    origin: Tuple[float, float, float]
    scale: Tuple[float, float, float]
    payload_size: int

    def pack(self) -> bytes:
        return struct.pack(
            HEADER_FORMAT,
            self.magic,
            self.version,
            self.flags,
            self.morton_code,
            self.lod_level,
            self.child_mask,
            0,  # reserved
            self.geometric_error,
            self.origin[0], self.origin[1], self.origin[2],
            self.scale[0], self.scale[1], self.scale[2],
            self.payload_size,
        )

    @staticmethod
    def unpack(buf: bytes) -> TileHeader:
        unpacked = struct.unpack(HEADER_FORMAT, buf[:HEADER_SIZE])
        return TileHeader(
            magic=unpacked[0],
            version=unpacked[1],
            flags=unpacked[2],
            morton_code=unpacked[3],
            lod_level=unpacked[4],
            child_mask=unpacked[5],
            geometric_error=unpacked[7],
            origin=(unpacked[8], unpacked[9], unpacked[10]),
            scale=(unpacked[11], unpacked[12], unpacked[13]),
            payload_size=unpacked[14],
        )


def encode_tile(
    points: np.ndarray,
    colors: Optional[np.ndarray],
    morton_code: int,
    lod_level: int,
    child_mask: int,
    geometric_error: float,
) -> bytes:
    """Quantize float64 XYZ (+ optional RGB) relative to tile origin and compress."""
    if len(points) == 0:
        raise ValueError("Cannot encode empty point tile")

    origin = points.min(axis=0).astype(np.float64)
    extent = np.maximum(points.max(axis=0) - origin, 1e-6).astype(np.float64)
    scale = (extent / 65535.0).astype(np.float32)

    q_xyz = np.clip(
        np.round((points - origin) / scale.astype(np.float64)), 0, 65535
    ).astype(np.uint16)
    raw_payload = q_xyz.tobytes()

    flags = FLAG_COMPRESSED
    if colors is not None:
        flags |= FLAG_HAS_RGB
        r = (colors[:, 0].astype(np.uint16) >> 3) << 11
        g = (colors[:, 1].astype(np.uint16) >> 2) << 5
        b = (colors[:, 2].astype(np.uint16) >> 3)
        rgb565 = (r | g | b).astype(np.uint16)
        raw_payload += rgb565.tobytes()

    compressed = zlib.compress(raw_payload, level=6)

    header = TileHeader(
        magic=MAGIC,
        version=VERSION,
        flags=flags,
        morton_code=morton_code,
        lod_level=lod_level,
        child_mask=child_mask,
        geometric_error=float(geometric_error),
        origin=(float(origin[0]), float(origin[1]), float(origin[2])),
        scale=(float(scale[0]), float(scale[1]), float(scale[2])),
        payload_size=len(compressed),
    )
    return header.pack() + compressed


def decode_tile(blob: bytes) -> Tuple[TileHeader, np.ndarray, Optional[np.ndarray]]:
    """Decode binary .gtile chunk back to float64 world-space XYZ and RGB."""
    header = TileHeader.unpack(blob)
    if header.magic != MAGIC:
        raise ValueError(f"Invalid tile magic: {header.magic!r}")

    payload = blob[HEADER_SIZE : HEADER_SIZE + header.payload_size]
    raw = zlib.decompress(payload) if (header.flags & FLAG_COMPRESSED) else payload

    has_rgb = bool(header.flags & FLAG_HAS_RGB)
    stride_bytes = 8 if has_rgb else 6
    n_pts = len(raw) // stride_bytes

    q_xyz = np.frombuffer(raw, dtype=np.uint16, count=n_pts * 3).reshape((n_pts, 3))
    origin = np.array(header.origin, dtype=np.float64)
    scale = np.array(header.scale, dtype=np.float64)
    xyz = origin + q_xyz.astype(np.float64) * scale

    rgb = None
    if has_rgb:
        rgb565 = np.frombuffer(raw, dtype=np.uint16, count=n_pts, offset=n_pts * 6)
        r = ((rgb565 >> 11) & 0x1F) << 3
        g = ((rgb565 >> 5) & 0x3F) << 2
        b = (rgb565 & 0x1F) << 3
        rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)

    return header, xyz, rgb