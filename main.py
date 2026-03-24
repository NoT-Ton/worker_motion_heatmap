"""
main.py
────────
CLI entrypoint for the CCTV Worker Heatmap pipeline.

This file is intentionally thin — it only:
  1. Parses CLI arguments
  2. Builds config objects
  3. Wires up services
  4. Runs the processing loop
  5. Delegates all real work to services/

Usage
-----
1. image
python main.py --video factory_floor.mp4 --output results/

2. video 
python main.py --video factory_floor.mp4 --fps 25 --model m --conf 0.4 --show

python main.py --video factory_floor.mp4 --fps 25 --model l --conf 0.4 --show
"""

import argparse
import time
from pathlib import Path

from config.settings import (
    AppConfig, DetectionConfig, HeatmapConfig,
    OutputConfig, TrackingConfig, VideoConfig,
)
from services.detector import WorkerDetector
from services.heatmap import HeatmapBuilder
from services.reporter import Reporter
from services.tracker import WorkerTracker
from utils.drawing import draw_worker_dots, put_progress_bar
from utils.video import open_video, sampled_frames

try:
    import cv2
    _CV2 = True
except ImportError:
    _CV2 = False


def build_config(args) -> AppConfig:
    return AppConfig(
        detection=DetectionConfig(
            model_size=args.model,
            confidence=args.conf,
        ),
        tracking=TrackingConfig(),
        heatmap=HeatmapConfig(),
        video=VideoConfig(
            sample_fps=args.fps,
            show_preview=args.show,
        ),
        output=OutputConfig(
            output_dir=Path(args.output),
        ),
    )


def run(cfg: AppConfig, video_path: str) -> None:
    # ── Setup ────────────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print("  CCTV Worker Heatmap Pipeline")
    print(f"{'='*55}")
    print(f"  Input  : {video_path}")
    print(f"  Output : {cfg.output.output_dir}")
    print(f"  Sample : {cfg.video.sample_fps} fps\n")

    cap, meta = open_video(video_path)
    sample_every = max(1, int(meta.native_fps / cfg.video.sample_fps))
    frames_to_process = meta.total_frames // sample_every

    print(f"  Video  : {meta.width}×{meta.height}  "
          f"{meta.native_fps:.1f}fps  {meta.duration_s:.0f}s")
    print(f"  Sampling every {sample_every}th frame (~{frames_to_process} frames)\n")

    # ── Wire up services ──────────────────────────────────────────────────────
    detector = WorkerDetector(cfg.detection)
    tracker  = WorkerTracker(cfg.tracking)
    heatmap  = HeatmapBuilder(meta.shape, cfg.heatmap)
    reporter = Reporter(cfg.output, heatmap)

    # ── Main loop ─────────────────────────────────────────────────────────────
    first_frame = None
    processed   = 0
    t0          = time.time()
    print("  Processing frames…")

    for frame_idx, frame in sampled_frames(cap, sample_every):
        if first_frame is None:
            first_frame = frame.copy()

        timestamp   = frame_idx / meta.native_fps
        detections  = detector.detect(frame)
        positions   = tracker.update(detections)
        heatmap.update(positions, timestamp)
        processed  += 1

        # Progress log every 50 sampled frames
        if processed % 50 == 0:
            elapsed = time.time() - t0
            pct = 100 * frame_idx / meta.total_frames
            print(f"    {pct:5.1f}%  frame {frame_idx}/{meta.total_frames}  "
                  f"workers={tracker.active_count}  elapsed={elapsed:.0f}s")

        # Optional live preview
        if cfg.video.show_preview and _CV2:
            preview = heatmap.render_combined(frame, alpha=0.5)
            preview = draw_worker_dots(
                preview, positions,
                color_fn=heatmap.worker_color_bgr,
            )
            pct_done = 100 * frame_idx / meta.total_frames
            put_progress_bar(preview, pct_done,
                             label=f"{pct_done:.0f}%  workers={tracker.active_count}")
            cv2.imshow("Worker Heatmap — press Q to quit", preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if cfg.video.show_preview and _CV2:
        cv2.destroyAllWindows()

    elapsed = time.time() - t0
    print(f"\n  Done — {processed} frames in {elapsed:.1f}s")

    # ── Stats & outputs ───────────────────────────────────────────────────────
    stats = heatmap.compute_stats()
    if not stats:
        print("  ⚠  No workers detected. Try --conf 0.25 or --model m.")
        return

    print(f"\n  Detected {len(stats)} workers:\n")
    print(f"  {'Worker':<10} {'Workload':>10} {'Distance':>12} {'Coverage':>10}")
    print(f"  {'-'*46}")
    for wid in sorted(stats):
        s = stats[wid]
        print(f"  Worker {wid:<3}  {s.workload_pct:>8.1f}%  "
              f"{s.travel_dist_px:>10.0f}px  {s.coverage_cells:>8} cells")

    print("\n  Saving outputs…")
    reporter.save_all(stats, meta, first_frame, processed)

    print(f"\n{'='*55}")
    print(f"  All outputs → {cfg.output.output_dir}/")
    print(f"{'='*55}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="CCTV Worker Heatmap Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--video",   required=True,  help="Path to CCTV video file")
    p.add_argument("--output",  default="results", help="Output directory (default: results/)")
    p.add_argument("--fps",     type=float, default=2.0,
                   help="Frames per second to sample (default: 2)")
    p.add_argument("--show",    action="store_true", help="Show live preview window")
    p.add_argument("--model",   default="m", choices=["m","l","x"],
                   help="YOLOv8 size: n=fastest … x=most accurate (default: m)")
    p.add_argument("--conf",    type=float, default=0.35,
                   help="Detection confidence 0–1 (default: 0.35)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg  = build_config(args)
    run(cfg, args.video)
