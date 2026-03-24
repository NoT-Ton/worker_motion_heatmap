"""
models/worker.py
────────────────
Pure data models — no business logic, no imports from other app modules.
These are the shared data structures passed between services.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ── Detection ─────────────────────────────────────────────────────────────────

@dataclass
class BoundingBox:
    """Pixel coordinates of a detected person."""
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self) -> Tuple[int, int]:
        return (self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2

    @property
    def feet(self) -> Tuple[int, int]:
        """Bottom-centre — better ground position for overhead cameras."""
        return (self.x1 + self.x2) // 2, self.y2

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


@dataclass
class Detection:
    """A single person detection from one video frame."""
    bbox: BoundingBox
    confidence: float
    centroid: Tuple[int, int]   # pre-computed: feet or centre depending on config


# ── Tracking ──────────────────────────────────────────────────────────────────

@dataclass
class TrackedWorker:
    """A worker whose identity is maintained across frames by the tracker."""
    worker_id: int
    centroid: Tuple[int, int]
    bbox: BoundingBox
    frames_seen: int = 1
    frames_disappeared: int = 0


# ── Statistics ────────────────────────────────────────────────────────────────

@dataclass
class WorkerStats:
    """Computed summary statistics for one worker over the full video."""
    worker_id: int
    color: str                      # Hex colour assigned by HeatmapBuilder
    frames_active: int              # Number of sampled frames the worker appeared in
    workload_pct: float             # Share of total movement (0–100)
    travel_dist_px: float           # Cumulative pixel distance travelled
    coverage_cells: int             # Unique floor cells visited
    center_x: float                 # Mean X position
    center_y: float                 # Mean Y position

    def to_dict(self) -> dict:
        return {
            "id": self.worker_id,
            "color": self.color,
            "frames_active": self.frames_active,
            "workload_pct": self.workload_pct,
            "travel_dist_px": self.travel_dist_px,
            "coverage_cells": self.coverage_cells,
            "center_x": self.center_x,
            "center_y": self.center_y,
        }


# ── Video metadata ────────────────────────────────────────────────────────────

@dataclass
class VideoMeta:
    """Properties extracted from the video file at open time."""
    path: str
    width: int
    height: int
    native_fps: float
    total_frames: int

    @property
    def duration_s(self) -> float:
        return self.total_frames / self.native_fps

    @property
    def shape(self) -> Tuple[int, int, int]:
        """(H, W, C) — same convention as numpy/cv2 frames."""
        return self.height, self.width, 3
