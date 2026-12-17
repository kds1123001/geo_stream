from __future__ import annotations

import math
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon, Rectangle
import numpy as np

from scheduler import HeapSchedulerRenderer


def generate_animation_gif(
    renderer: HeapSchedulerRenderer,
    output_path: str = "geo_stream_demo.gif",
    num_frames: int = 45,
) -> None:
    fig, (ax_map, ax_perf) = plt.subplots(1, 2, figsize=(12, 5.5), dpi=100)
    fig.patch.set_facecolor("#0f1419")
    for ax in (ax_map, ax_perf):
        ax.set_facecolor("#161d26")
        ax.tick_params(colors="#cbd5e1")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    lod_colors = ["#38bdf8", "#4ade80", "#facc15", "#fb923c", "#f43f5e", "#c084fc"]
    frame_times: List[float] = []
    hit_rates: List[float] = []

    bmin = renderer.root.bmin
    bmax = renderer.root.bmax

    def update(frame_idx: int):
        ax_map.clear()
        ax_perf.clear()
        ax_map.set_facecolor("#161d26")
        ax_perf.set_facecolor("#161d26")

        t = frame_idx / float(num_frames)
        angle = t * 2.0 * math.pi
        center = (bmin + bmax) * 0.5
        span = (bmax - bmin) * 0.5
        cam_pos = np.array([
            center[0] + math.cos(angle) * span[0] * 0.72,
            center[1] + math.sin(angle) * span[1] * 0.72,
            bmax[2] + 180.0,
        ])
        cam_dir = np.array([
            center[0] - cam_pos[0],
            center[1] - cam_pos[1],
            -120.0,
        ])

        stats = renderer.step_frame(cam_pos, cam_dir, viewport_h=1080.0, fov_deg=60.0)
        frame_times.append(stats["frame_ms"])
        hit_rates.append(stats["hit_rate"])

        for node, xyz, _ in stats["tiles"]:
            col = lod_colors[min(node.lod, len(lod_colors) - 1)]
            rect = Rectangle(
                (node.bmin[0], node.bmin[1]),
                node.bmax[0] - node.bmin[0],
                node.bmax[1] - node.bmin[1],
                linewidth=0.9,
                edgecolor=col,
                facecolor="none",
                alpha=0.8,
            )
            ax_map.add_patch(rect)
            sub = xyz[::max(1, len(xyz) // 180)]
            ax_map.scatter(sub[:, 0], sub[:, 1], s=1.5, c=col, alpha=0.45)

        dir_xy = cam_dir[:2] / np.linalg.norm(cam_dir[:2])
        fov_half = math.radians(30.0)
        cone_len = span[0] * 1.15
        left = np.array([
            dir_xy[0] * math.cos(fov_half) - dir_xy[1] * math.sin(fov_half),
            dir_xy[0] * math.sin(fov_half) + dir_xy[1] * math.cos(fov_half),
        ])
        right = np.array([
            dir_xy[0] * math.cos(-fov_half) - dir_xy[1] * math.sin(-fov_half),
            dir_xy[0] * math.sin(-fov_half) + dir_xy[1] * math.cos(-fov_half),
        ])
        frustum = Polygon(
            [cam_pos[:2], cam_pos[:2] + left * cone_len, cam_pos[:2] + right * cone_len],
            closed=True,
            facecolor="#e2e8f0",
            edgecolor="#ffffff",
            alpha=0.12,
            linewidth=1.2,
        )
        ax_map.add_patch(frustum)
        ax_map.scatter([cam_pos[0]], [cam_pos[1]], c="#ffffff", s=45, zorder=10)

        ax_map.set_xlim(bmin[0] - 200, bmax[0] + 200)
        ax_map.set_ylim(bmin[1] - 200, bmax[1] + 200)
        ax_map.set_title(
            f"LOD Stream Frame {frame_idx + 1}/{num_frames} | Tiles: {len(stats['tiles'])} | Deferred: {stats['deferred']}",
            color="#f8fafc", fontsize=10,
        )
        ax_map.set_xlabel("X (meters)", color="#94a3b8")
        ax_map.set_ylabel("Y (meters)", color="#94a3b8")

        xs = np.arange(len(frame_times))
        ax_perf.plot(xs, frame_times, color="#38bdf8", linewidth=1.8, label="Frame time (ms)")
        ax_perf.axhline(16.67, color="#f43f5e", linestyle="--", linewidth=1.2, label="60 FPS limit (16.67 ms)")
        ax_perf.set_ylim(0, max(20.0, max(frame_times) * 1.25))
        ax_perf.set_xlim(0, num_frames)
        ax_perf.set_xlabel("Frame", color="#94a3b8")
        ax_perf.set_ylabel("Time (ms)", color="#38bdf8")
        ax_perf.set_title(
            f"Heapq Scheduler | Cache Hit: {stats['hit_rate']:.1f}% | Decoded: {stats['decoded_now']}",
            color="#f8fafc", fontsize=10,
        )
        ax_perf.legend(loc="upper right", facecolor="#0f1419", edgecolor="#334155", labelcolor="#e2e8f0")

    anim = FuncAnimation(fig, update, frames=num_frames, interval=110)
    anim.save(output_path, writer=PillowWriter(fps=10))
    plt.close(fig)
    print(f"Saved animated visualization to {output_path}")