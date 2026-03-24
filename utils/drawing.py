"""
utils/drawing.py
─────────────────
Stateless OpenCV drawing helpers used by the live preview.
Kept separate so services stay free of UI-specific code.
"""

from typing import Dict, Tuple

import cv2
import numpy as np


def draw_worker_dots(
    frame: np.ndarray,
    worker_positions: Dict[int, Tuple[int, int]],
    color_fn,           # callable: wid -> BGR tuple
    radius: int = 8,
) -> np.ndarray:
    """
    Overlay coloured dots on a copy of frame at each worker's position.

    Parameters
    ----------
    frame            : BGR image to annotate (not modified in place)
    worker_positions : {worker_id: (cx, cy)}
    color_fn         : function that takes a worker_id and returns (B, G, R)
    radius           : dot radius in pixels
    """
    out = frame.copy()
    for wid, (cx, cy) in worker_positions.items():
        color = color_fn(wid)
        # Outer halo
        cv2.circle(out, (cx, cy), radius + 3,
                   tuple(max(0, c - 60) for c in color), -1)
        # Main dot
        cv2.circle(out, (cx, cy), radius, color, -1)
        cv2.circle(out, (cx, cy), radius, (255, 255, 255), 1)
        # ID label
        cv2.putText(out, str(wid), (cx + radius + 2, cy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def put_text_outlined(
    img: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    scale: float = 0.55,
    thickness: int = 1,
) -> None:
    """Draw white text with a black outline directly onto img (in-place)."""
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), thickness, cv2.LINE_AA)


def put_progress_bar(
    img: np.ndarray,
    pct: float,
    label: str = "",
    bar_h: int = 18,
) -> None:
    """
    Draw a simple progress bar at the bottom of img (in-place).

    Parameters
    ----------
    pct   : completion 0.0 – 100.0
    label : text to show inside the bar
    bar_h : height of the bar in pixels
    """
    h, w = img.shape[:2]
    filled = int(w * pct / 100)
    cv2.rectangle(img, (0, h - bar_h), (w, h), (40, 40, 40), -1)
    cv2.rectangle(img, (0, h - bar_h), (filled, h), (0, 200, 80), -1)
    if label:
        put_text_outlined(img, label, (4, h - 4), scale=0.40, thickness=1)
