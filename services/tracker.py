"""
services/tracker.py
────────────────────
Centroid-based multi-object tracker.
Assigns stable integer IDs to workers across video frames using
greedy nearest-neighbour matching on Euclidean distance.
"""

from typing import Dict, List, Tuple

import numpy as np

from config.settings import TrackingConfig
from models.worker import BoundingBox, Detection, TrackedWorker


class WorkerTracker:
    """
    Maintains a set of active TrackedWorker objects and matches each new
    frame's detections to existing workers or registers new ones.

    Algorithm
    ---------
    1. Build a distance matrix between existing centroids and incoming detections.
    2. Greedily assign detections to the nearest existing worker (if within
       max_distance).
    3. Unmatched existing workers accumulate disappeared-frame counts and are
       removed after max_disappeared frames.
    4. Unmatched incoming detections are registered as new workers.
    """

    def __init__(self, cfg: TrackingConfig):
        self.cfg = cfg
        self.next_id: int = 0
        self._workers: Dict[int, TrackedWorker] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def update(self, detections: List[Detection]) -> Dict[int, Tuple[int, int]]:
        """
        Update tracker state with a new list of detections.

        Parameters
        ----------
        detections : list of Detection
            All persons found in the current frame.

        Returns
        -------
        dict mapping worker_id -> (cx, cy) for every currently active worker.
        """
        if not detections:
            return self._age_all_and_purge()

        if not self._workers:
            for det in detections:
                self._register(det)
            return self._active_positions()

        return self._match_and_update(detections)

    @property
    def active_count(self) -> int:
        return len(self._workers)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _register(self, det: Detection) -> None:
        self._workers[self.next_id] = TrackedWorker(
            worker_id=self.next_id,
            centroid=det.centroid,
            bbox=det.bbox,
        )
        self.next_id += 1

    def _deregister(self, wid: int) -> None:
        del self._workers[wid]

    def _active_positions(self) -> Dict[int, Tuple[int, int]]:
        return {wid: w.centroid for wid, w in self._workers.items()}

    def _age_all_and_purge(self) -> Dict[int, Tuple[int, int]]:
        """No detections this frame — age every worker and remove stale ones."""
        for wid in list(self._workers):
            self._workers[wid].frames_disappeared += 1
            if self._workers[wid].frames_disappeared > self.cfg.max_disappeared:
                self._deregister(wid)
        return self._active_positions()

    def _match_and_update(self, detections: List[Detection]) -> Dict[int, Tuple[int, int]]:
        wids = list(self._workers.keys())
        existing = np.array([self._workers[wid].centroid for wid in wids], dtype=float)
        incoming = np.array([d.centroid for d in detections], dtype=float)

        # Euclidean distance matrix  [existing × incoming]
        dist = np.linalg.norm(existing[:, None] - incoming[None, :], axis=2)

        matched_existing: set = set()
        matched_incoming: set = set()

        # Greedy match: process pairs by ascending distance
        for r, c in sorted(np.ndindex(dist.shape), key=lambda rc: dist[rc]):
            if r in matched_existing or c in matched_incoming:
                continue
            if dist[r, c] > self.cfg.max_distance:
                break
            wid = wids[r]
            w = self._workers[wid]
            w.centroid = detections[c].centroid
            w.bbox = detections[c].bbox
            w.frames_seen += 1
            w.frames_disappeared = 0
            matched_existing.add(r)
            matched_incoming.add(c)

        # Age unmatched existing workers
        for r, wid in enumerate(wids):
            if r not in matched_existing:
                self._workers[wid].frames_disappeared += 1
                if self._workers[wid].frames_disappeared > self.cfg.max_disappeared:
                    self._deregister(wid)

        # Register brand-new detections
        for c, det in enumerate(detections):
            if c not in matched_incoming:
                self._register(det)

        return self._active_positions()
