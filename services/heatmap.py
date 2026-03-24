"""
services/heatmap.py
────────────────────
Accumulates per-worker position grids and renders smooth heatmap images.
Keeps all numpy / OpenCV / matplotlib work isolated in this service.
"""

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from config.settings import HeatmapConfig
from models.worker import WorkerStats


class HeatmapBuilder:
    """
    Two responsibilities:
      1. Accumulate — record a (cx, cy) hit for each worker each frame.
      2. Render     — convert accumulated grids into BGR images.

    All rendering is lazy: grids are only smoothed at render time, so you
    can keep calling update() cheaply during the main processing loop.
    """

    def __init__(self, frame_shape: Tuple[int, ...], cfg: HeatmapConfig):
        self.cfg = cfg
        self.h, self.w = frame_shape[:2]
        # Per-worker accumulation grids  (float32, same size as video frame)
        self._grids: Dict[int, np.ndarray] = defaultdict(
            lambda: np.zeros((self.h, self.w), np.float32)
        )
        # Raw position history  wid -> [(cx, cy, timestamp), ...]
        self._positions: Dict[int, List[Tuple[int, int, float]]] = defaultdict(list)
        self.frame_count: int = 0

    # ── Data ingestion ────────────────────────────────────────────────────────

    def update(self, worker_positions: Dict[int, Tuple[int, int]], timestamp: float) -> None:
        """Record one sampled frame's worth of positions."""
        self.frame_count += 1
        for wid, (cx, cy) in worker_positions.items():
            if 0 <= cx < self.w and 0 <= cy < self.h:
                self._grids[wid][cy, cx] += 1.0
                self._positions[wid].append((cx, cy, timestamp))

    # ── Statistics ────────────────────────────────────────────────────────────

    def compute_stats(self) -> Dict[int, WorkerStats]:
        """Return a WorkerStats dataclass for every tracked worker."""
        total_hits = sum(float(g.sum()) for g in self._grids.values())
        stats: Dict[int, WorkerStats] = {}

        for wid, grid in self._grids.items():
            positions = self._positions[wid]
            hits = float(grid.sum())

            xs = [p[0] for p in positions]
            ys = [p[1] for p in positions]

            dist = sum(
                ((positions[i][0] - positions[i-1][0])**2 +
                 (positions[i][1] - positions[i-1][1])**2) ** 0.5
                for i in range(1, len(positions))
            )

            cells = {(p[0] // self.cfg.cell_size, p[1] // self.cfg.cell_size)
                     for p in positions}

            stats[wid] = WorkerStats(
                worker_id=wid,
                color=self.worker_color(wid),
                frames_active=len(positions),
                workload_pct=round(100 * hits / total_hits, 1) if total_hits else 0.0,
                travel_dist_px=round(dist, 1),
                coverage_cells=len(cells),
                center_x=round(float(np.mean(xs)), 1) if xs else 0.0,
                center_y=round(float(np.mean(ys)), 1) if ys else 0.0,
            )
        return stats

    # ── Rendering ─────────────────────────────────────────────────────────────

    def render_combined(self, background: Optional[np.ndarray] = None,
                        alpha: Optional[float] = None) -> np.ndarray:
        """All workers summed into one heatmap."""
        a = alpha if alpha is not None else self.cfg.overlay_alpha
        combined = (sum(self._grids.values())
                    if self._grids else np.zeros((self.h, self.w), np.float32))
        return self._render(combined, background, a, self.cfg.colormap_combined)

    def render_individual(self, wid: int, background: Optional[np.ndarray] = None,
                          alpha: Optional[float] = None) -> np.ndarray:
        """Heatmap for a single worker."""
        a = alpha if alpha is not None else self.cfg.individual_alpha
        grid = self._grids.get(wid, np.zeros((self.h, self.w), np.float32))
        return self._render(grid, background, a, self.cfg.colormap_individual)

    def render_idle_zones(self, background: Optional[np.ndarray] = None) -> np.ndarray:
        """Highlight floor areas with little-to-no worker activity in blue."""
        combined = (sum(self._grids.values())
                    if self._grids else np.zeros((self.h, self.w), np.float32))
        smooth = self._smooth(combined)
        norm = smooth / (smooth.max() + 1e-9)

        bg = background.copy() if background is not None else np.zeros((self.h, self.w, 3), np.uint8)
        idle_mask = (norm < self.cfg.idle_threshold).astype(np.float32)
        tint = np.full_like(bg, self.cfg.idle_tint_bgr, dtype=np.uint8)
        mask_3c = np.stack([idle_mask] * 3, axis=-1)
        s = self.cfg.idle_tint_strength
        return (bg * (1 - mask_3c * s) + tint * mask_3c * s).astype(np.uint8)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def worker_color(self, wid: int) -> str:
        return self.cfg.worker_colors[wid % len(self.cfg.worker_colors)]

    def worker_color_bgr(self, wid: int) -> Tuple[int, int, int]:
        rgb = mcolors.to_rgb(self.worker_color(wid))
        return tuple(int(c * 255) for c in reversed(rgb))

    def _smooth(self, grid: np.ndarray) -> np.ndarray:
        return gaussian_filter(grid, sigma=self.cfg.gaussian_sigma)

    def _render(self, grid: np.ndarray, background: Optional[np.ndarray],
                alpha: float, cmap: str) -> np.ndarray:
        smooth = self._smooth(grid)
        norm = smooth / (smooth.max() + 1e-9)

        cmap_fn = plt.get_cmap(cmap)
        heat_rgba = (cmap_fn(norm) * 255).astype(np.uint8)
        heat_bgr = cv2.cvtColor(heat_rgba[:, :, :3], cv2.COLOR_RGB2BGR)

        mask = (norm > 0.05).astype(np.float32)
        mask_3c = np.stack([mask] * 3, axis=-1)

        bg = (background.copy()
              if background is not None
              else np.zeros((self.h, self.w, 3), np.uint8))

        return (bg * (1 - mask_3c * alpha) + heat_bgr * mask_3c * alpha).astype(np.uint8)
