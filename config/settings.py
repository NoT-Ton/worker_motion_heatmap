"""
config/settings.py
──────────────────
All tuneable constants for the worker heatmap pipeline.
Change values here instead of hunting through source files.
"""

from dataclasses import dataclass, field
from pathlib import Path


# ── Detection ────────────────────────────────────────────────────────────────

@dataclass
class DetectionConfig:
    model_size: str = "n"           # n | s | m | l | x  (nano → xlarge)
    confidence: float = 0.35        # YOLO confidence threshold (0–1)
    iou_threshold: float = 0.40     # Non-max suppression IoU
    person_class_id: int = 0        # COCO class index for "person"
    use_feet_position: bool = True  # Use bottom-centre instead of body-centre


# ── Tracking ─────────────────────────────────────────────────────────────────

@dataclass
class TrackingConfig:
    max_disappeared: int = 30       # Frames before a lost worker is deregistered
    max_distance: int = 80          # Max pixel distance for centroid matching


# ── Heatmap ──────────────────────────────────────────────────────────────────

@dataclass
class HeatmapConfig:
    gaussian_sigma: int = 25        # Smoothing radius (larger = more blurred)
    overlay_alpha: float = 0.60     # Opacity of heatmap over background
    individual_alpha: float = 0.70  # Opacity for per-worker renders
    idle_threshold: float = 0.05    # Normalised intensity below = idle zone
    idle_tint_bgr: tuple = (120, 80, 20)   # BGR colour for idle zone overlay
    idle_tint_strength: float = 0.40
    cell_size: int = 20             # px — grid cell for coverage area counting
    colormap_combined: str = "jet"
    colormap_individual: str = "hot"

    worker_colors: list = field(default_factory=lambda: [
        "#f97316", "#2563eb", "#16a34a", "#8b5cf6",
        "#ec4899", "#eab308", "#06b6d4", "#ef4444",
        "#84cc16", "#f472b6",
    ])


# ── Video processing ─────────────────────────────────────────────────────────

@dataclass
class VideoConfig:
    sample_fps: float = 2.0         # How many frames per second to analyse
    default_native_fps: float = 25.0  # Fallback if video metadata is missing
    show_preview: bool = False


# ── Output ───────────────────────────────────────────────────────────────────

@dataclass
class OutputConfig:
    output_dir: Path = Path("results")
    chart_dpi: int = 150
    jpeg_quality: int = 95
    legend_line_height: int = 20    # px between legend entries on heatmap image
    text_scale: float = 0.55
    text_thickness: int = 1


# ── Master config (compose all sub-configs) ───────────────────────────────────

@dataclass
class AppConfig:
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    heatmap: HeatmapConfig = field(default_factory=HeatmapConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


# Singleton-style default — import and use directly, or override per field
DEFAULT_CONFIG = AppConfig()
