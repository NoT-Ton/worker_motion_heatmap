"""
utils/video.py
───────────────
Thin helpers for opening and reading video files with cv2.
Isolates all VideoCapture boilerplate from business logic.
"""

from pathlib import Path
from typing import Iterator, Tuple

import cv2
import numpy as np

from models.worker import VideoMeta


def open_video(path: str) -> Tuple[cv2.VideoCapture, VideoMeta]:
    """
    Open a video file and return (capture, VideoMeta).
    Raises RuntimeError if the file cannot be opened.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    meta = VideoMeta(
        path=str(path),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        native_fps=fps,
        total_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    return cap, meta


def sampled_frames(
    cap: cv2.VideoCapture,
    sample_every: int,
) -> Iterator[Tuple[int, np.ndarray]]:
    """
    Yield (frame_index, frame) for every Nth frame.
    Caller is responsible for releasing cap when done.
    """
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % sample_every == 0:
            yield idx, frame
        idx += 1
