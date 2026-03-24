"""
services/reporter.py
─────────────────────
Saves all output artefacts:
  - Per-worker and combined heatmap images
  - Idle zone image
  - Comparison bar charts
  - JSON report
"""

import json
from pathlib import Path
from typing import Dict, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np

from config.settings import OutputConfig
from models.worker import VideoMeta, WorkerStats
from services.heatmap import HeatmapBuilder


class Reporter:
    """Converts processed data into files on disk."""

    def __init__(self, cfg: OutputConfig, heatmap: HeatmapBuilder):
        self.cfg = cfg
        self.heatmap = heatmap

    # ── Master save ───────────────────────────────────────────────────────────

    def save_all(
        self,
        stats: Dict[int, WorkerStats],
        video_meta: VideoMeta,
        background: Optional[np.ndarray],
        frames_processed: int,
    ) -> None:
        output_dir = Path(self.cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(video_meta.path).stem

        self._save_combined(stats, background, output_dir, stem)
        self._save_individual(stats, background, output_dir, stem)
        self._save_idle_zones(background, output_dir, stem)
        self._save_charts(stats, output_dir, stem)
        self._save_json(stats, video_meta, frames_processed, output_dir, stem)

    # ── Individual savers ─────────────────────────────────────────────────────

    def _save_combined(self, stats, bg, output_dir, stem):
        img = self.heatmap.render_combined(bg)
        self._draw_legend(img, stats)
        path = output_dir / f"{stem}_heatmap_combined.jpg"
        self._write_jpg(img, path)
        print(f"  Saved → {path}")

    def _save_individual(self, stats, bg, output_dir, stem):
        for wid, s in sorted(stats.items()):
            img = self.heatmap.render_individual(wid, bg)
            label = (f"Worker {wid}  |  {s.workload_pct}% workload  |  "
                     f"{int(s.travel_dist_px)}px distance")
            self._put_text(img, label, (10, 28))
            path = output_dir / f"{stem}_heatmap_worker{wid}.jpg"
            self._write_jpg(img, path)
        print(f"  Saved {len(stats)} individual heatmaps")

    def _save_idle_zones(self, bg, output_dir, stem):
        img = self.heatmap.render_idle_zones(bg)
        self._put_text(img, "Blue = idle / underutilised zones", (10, 28))
        path = output_dir / f"{stem}_idle_zones.jpg"
        self._write_jpg(img, path)
        print(f"  Saved → {path}")

    def _save_charts(self, stats: Dict[int, WorkerStats], output_dir: Path, stem: str):
        if not stats:
            return

        wids = sorted(stats)
        names = [f"Worker {w}" for w in wids]
        colors = [stats[w].color for w in wids]

        metrics = [
            ("Workload share (%)",         [stats[w].workload_pct for w in wids],     "%"),
            ("Movement distance (px)",     [stats[w].travel_dist_px for w in wids],   "px"),
            ("Area coverage (cells)",      [stats[w].coverage_cells for w in wids],   "cells"),
        ]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle(f"Worker Analysis — {stem}", fontsize=14, fontweight="bold")

        for ax, (title, values, unit) in zip(axes, metrics):
            bars = ax.bar(names, values, color=colors, edgecolor="white", linewidth=0.5)
            ax.set_title(title)
            ax.set_ylabel(unit)
            ax.set_ylim(0, max(values) * 1.2 if values else 1)
            for bar, val in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(values) * 0.01,
                    f"{val:.0f}" if isinstance(val, float) else str(val),
                    ha="center", va="bottom", fontsize=9,
                )
            ax.tick_params(axis="x", rotation=30)
            ax.spines[["top", "right"]].set_visible(False)

        plt.tight_layout()
        path = output_dir / f"{stem}_charts.png"
        plt.savefig(path, dpi=self.cfg.chart_dpi, bbox_inches="tight")
        plt.close()
        print(f"  Saved → {path}")

    def _save_json(self, stats, video_meta, frames_processed, output_dir, stem):
        report = {
            "video": video_meta.path,
            "duration_s": round(video_meta.duration_s, 1),
            "resolution": f"{video_meta.width}x{video_meta.height}",
            "frames_processed": frames_processed,
            "workers_detected": len(stats),
            "workers": {str(wid): s.to_dict() for wid, s in stats.items()},
        }
        path = output_dir / f"{stem}_report.json"
        path.write_text(json.dumps(report, indent=2))
        print(f"  Saved → {path}")

    # ── Drawing helpers ───────────────────────────────────────────────────────

    def _put_text(self, img: np.ndarray, text: str, pos,
                  scale: Optional[float] = None, thickness: Optional[int] = None):
        s = scale or self.cfg.text_scale
        t = thickness or self.cfg.text_thickness
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, s,
                    (0, 0, 0), t + 2, cv2.LINE_AA)
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, s,
                    (255, 255, 255), t, cv2.LINE_AA)

    def _draw_legend(self, img: np.ndarray, stats: Dict[int, WorkerStats]):
        h = img.shape[0]
        lh = self.cfg.legend_line_height
        x, y = 10, h - lh * len(stats) - 10
        for wid in sorted(stats):
            s = stats[wid]
            color_bgr = self.heatmap.worker_color_bgr(wid)
            cv2.circle(img, (x + 6, y + 6), 6, color_bgr, -1)
            self._put_text(img, f"Worker {wid}: {s.workload_pct}%",
                           (x + 16, y + 10), scale=0.45)
            y += lh

    def _write_jpg(self, img: np.ndarray, path: Path):
        cv2.imwrite(str(path), img,
                    [cv2.IMWRITE_JPEG_QUALITY, self.cfg.jpeg_quality])
