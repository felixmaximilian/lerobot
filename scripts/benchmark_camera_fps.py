#!/usr/bin/env python3
"""
Benchmark camera capture FPS for multiple cameras and presets.

Examples:
  python scripts/benchmark_camera_fps.py --sweep
  python scripts/benchmark_camera_fps.py --devices /dev/video0 /dev/video2 /dev/video4 --width 640 --height 480 --fps 30
  python scripts/benchmark_camera_fps.py --sweep --duration 20 --simulate-jpeg
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List

import cv2


@dataclass
class CamResult:
    device: str
    opened: bool
    requested_width: int
    requested_height: int
    requested_fps: float
    actual_width: int
    actual_height: int
    actual_fps: float
    fourcc: str
    frames: int
    elapsed_s: float
    achieved_fps: float
    read_failures: int


class CameraWorker(threading.Thread):
    def __init__(
        self,
        device: str,
        width: int,
        height: int,
        fps: float,
        use_mjpg: bool,
        duration_s: float,
        warmup_s: float,
        backend: int,
        simulate_jpeg: bool,
    ):
        super().__init__(daemon=True)
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self.use_mjpg = use_mjpg
        self.duration_s = duration_s
        self.warmup_s = warmup_s
        self.backend = backend
        self.simulate_jpeg = simulate_jpeg
        self.result: CamResult | None = None

    @staticmethod
    def _fourcc_int_to_str(v: float) -> str:
        try:
            i = int(v)
            return "".join(chr((i >> (8 * k)) & 0xFF) for k in range(4))
        except Exception:
            return "????"

    def run(self):
        cap = cv2.VideoCapture(self.device, self.backend)
        if not cap.isOpened():
            self.result = CamResult(
                device=self.device,
                opened=False,
                requested_width=self.width,
                requested_height=self.height,
                requested_fps=self.fps,
                actual_width=0,
                actual_height=0,
                actual_fps=0.0,
                fourcc="",
                frames=0,
                elapsed_s=0.0,
                achieved_fps=0.0,
                read_failures=0,
            )
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
        cap.set(cv2.CAP_PROP_FPS, float(self.fps))
        if self.use_mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fourcc = self._fourcc_int_to_str(cap.get(cv2.CAP_PROP_FOURCC) or 0)

        warmup_end = time.perf_counter() + self.warmup_s
        while time.perf_counter() < warmup_end:
            cap.read()

        start = time.perf_counter()
        end = start + self.duration_s
        frames = 0
        read_failures = 0

        while time.perf_counter() < end:
            ok, frame = cap.read()
            if not ok or frame is None:
                read_failures += 1
                continue

            if self.simulate_jpeg:
                cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])

            frames += 1

        elapsed = time.perf_counter() - start
        cap.release()

        self.result = CamResult(
            device=self.device,
            opened=True,
            requested_width=self.width,
            requested_height=self.height,
            requested_fps=self.fps,
            actual_width=actual_w,
            actual_height=actual_h,
            actual_fps=actual_fps,
            fourcc=fourcc,
            frames=frames,
            elapsed_s=elapsed,
            achieved_fps=(frames / elapsed) if elapsed > 0 else 0.0,
            read_failures=read_failures,
        )


@dataclass
class Preset:
    name: str
    width: int
    height: int
    fps: float
    use_mjpg: bool


PRESETS = [
    Preset("baseline_640x480_30_raw", 640, 480, 30, False),
    Preset("mjpg_640x480_30", 640, 480, 30, True),
    Preset("lowres_424x240_30_raw", 424, 240, 30, False),
    Preset("lowres_320x240_30_raw", 320, 240, 30, False),
    Preset("lowfps_640x480_20_raw", 640, 480, 20, False),
]


def run_once(
    devices: List[str],
    width: int,
    height: int,
    fps: float,
    use_mjpg: bool,
    duration: float,
    warmup: float,
    backend: int,
    simulate_jpeg: bool,
) -> list[CamResult]:
    workers = [
        CameraWorker(
            d,
            width=width,
            height=height,
            fps=fps,
            use_mjpg=use_mjpg,
            duration_s=duration,
            warmup_s=warmup,
            backend=backend,
            simulate_jpeg=simulate_jpeg,
        )
        for d in devices
    ]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    return [w.result for w in workers if w.result is not None]


def summarize(results: list[CamResult]) -> dict:
    opened = [r for r in results if r.opened]
    if not opened:
        return {"opened": 0, "min_fps": 0.0, "avg_fps": 0.0, "max_fps": 0.0}
    fps_values = [r.achieved_fps for r in opened]
    return {
        "opened": len(opened),
        "min_fps": min(fps_values),
        "avg_fps": statistics.mean(fps_values),
        "max_fps": max(fps_values),
    }


def print_results(name: str, results: list[CamResult], baseline_min_fps: float | None):
    summary = summarize(results)
    print(f"\n=== {name} ===")
    print(
        f"opened={summary['opened']} min_fps={summary['min_fps']:.2f} avg_fps={summary['avg_fps']:.2f} max_fps={summary['max_fps']:.2f}"
    )
    if baseline_min_fps and baseline_min_fps > 0:
        gain = ((summary["min_fps"] / baseline_min_fps) - 1.0) * 100.0
        print(f"min_fps gain vs baseline: {gain:+.1f}%")

    for r in results:
        print(
            f"  {r.device}: opened={r.opened} achieved={r.achieved_fps:.2f}fps "
            f"actual={r.actual_width}x{r.actual_height}@{r.actual_fps:.1f} fourcc={r.fourcc} "
            f"frames={r.frames} failures={r.read_failures}"
        )


def main():
    parser = argparse.ArgumentParser(description="Benchmark multi-camera FPS.")
    parser.add_argument("--devices", nargs="+", default=["/dev/video0", "/dev/video2", "/dev/video4"])
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--duration", type=float, default=12.0)
    parser.add_argument("--warmup", type=float, default=2.0)
    parser.add_argument("--use-mjpg", action="store_true")
    parser.add_argument("--simulate-jpeg", action="store_true", help="Add per-frame jpeg encode to emulate write/encode load")
    parser.add_argument("--backend", type=str, default="v4l2", choices=["v4l2", "any"])
    parser.add_argument("--sweep", action="store_true", help="Run multiple presets and compare gains")
    parser.add_argument("--output-json", type=Path, default=None)

    args = parser.parse_args()
    backend = cv2.CAP_V4L2 if args.backend == "v4l2" else cv2.CAP_ANY

    all_runs = []

    if args.sweep:
        baseline_min = None
        for p in PRESETS:
            results = run_once(
                devices=args.devices,
                width=p.width,
                height=p.height,
                fps=p.fps,
                use_mjpg=p.use_mjpg,
                duration=args.duration,
                warmup=args.warmup,
                backend=backend,
                simulate_jpeg=args.simulate_jpeg,
            )
            summary = summarize(results)
            if p.name == "baseline_640x480_30_raw":
                baseline_min = summary["min_fps"]
            print_results(p.name, results, baseline_min)
            all_runs.append(
                {
                    "preset": asdict(p),
                    "summary": summary,
                    "results": [asdict(r) for r in results],
                    "min_fps_gain_vs_baseline_percent": (
                        None
                        if baseline_min in (None, 0)
                        else ((summary["min_fps"] / baseline_min) - 1.0) * 100.0
                    ),
                }
            )
    else:
        name = f"custom_{args.width}x{args.height}_{args.fps}_{'mjpg' if args.use_mjpg else 'raw'}"
        results = run_once(
            devices=args.devices,
            width=args.width,
            height=args.height,
            fps=args.fps,
            use_mjpg=args.use_mjpg,
            duration=args.duration,
            warmup=args.warmup,
            backend=backend,
            simulate_jpeg=args.simulate_jpeg,
        )
        print_results(name, results, baseline_min_fps=None)
        all_runs.append({"name": name, "results": [asdict(r) for r in results], "summary": summarize(results)})

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(all_runs, indent=2))
        print(f"\nSaved results JSON to: {args.output_json}")


if __name__ == "__main__":
    main()
