"""Measure a local camera under several budgets, then restore saved settings.

Only aggregate timings/counters are saved. No frames, embeddings, or source URLs.
Run independently of other inference benchmarks to avoid CPU contention.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--camera", required=True)
    parser.add_argument("--duration", type=float, default=12)
    parser.add_argument("--warmup", type=float, default=3)
    parser.add_argument("--high-preview-fps", type=float)
    parser.add_argument(
        "--output", type=Path, default=Path("runs/performance/dashboard-benchmark.json")
    )
    args = parser.parse_args()
    if args.duration < 5 or args.warmup < 0:
        parser.error("Use a duration of at least 5 seconds and nonnegative warmup")

    def api(path, method="GET", payload=None):
        body = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            args.base_url.rstrip("/") + path,
            data=body,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Dashboard HTTP {exc.code} during {method} {path}") from exc

    def current():
        return next(c for c in api("/api/state")["cameras"] if c["id"] == args.camera)

    def wait_running():
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            camera = current()
            if camera["status"] == "running" and camera["frames"] >= 3:
                return
            if camera["status"] == "error":
                raise RuntimeError("Camera entered error state during the benchmark")
            time.sleep(0.25)
        raise RuntimeError("Camera did not start within the benchmark startup timeout")

    original = api("/api/settings")
    initial = api("/api/state")
    running = [c["id"] for c in initial["cameras"] if c["status"] in {"running", "starting"}]
    # Resolve the local listener once. Process CPU% is unnormalized (100%=one logical CPU).
    from urllib.parse import urlsplit

    port = urlsplit(args.base_url).port or 80
    listener = next(
        (
            c
            for c in psutil.net_connections(kind="tcp")
            if c.status == "LISTEN" and c.laddr.port == port and c.pid
        ),
        None,
    )
    process = psutil.Process(listener.pid) if listener else None
    report = {
        "started_at_utc": datetime.now(UTC).isoformat(),
        "method": "Live single-camera frame-counter throughput; config restored in finally.",
        "cpu_percent_note": "Process CPU100% equals one logical CPU; system CPU% is machine-wide.",
        "initial_device": initial["runtime"],
        "initial_runtime_options": original["runtime"],
        "cases": [],
    }
    cases = [
        ("configured_10fps", 10, original["runtime"]["preview_fps"]),
        ("uncapped_30fps", 30, original["runtime"]["preview_fps"]),
        ("uncapped_preview_10fps", 30, 10),
    ]
    if args.high_preview_fps is not None:
        cases.append(("uncapped_high_preview", 30, args.high_preview_fps))
    try:
        api("/api/cameras/stop-all", "POST")
        for label, rate, preview_rate in cases:
            settings = copy.deepcopy(original)
            settings["runtime"]["target_fps"] = rate
            settings["runtime"]["preview_fps"] = preview_rate
            api("/api/cameras/stop-all", "POST")
            api("/api/settings", "PUT", settings)
            api(f"/api/cameras/{args.camera}/start", "POST")
            wait_running()
            time.sleep(args.warmup)
            first = current()
            started = time.perf_counter()
            if process:
                process.cpu_percent()
            psutil.cpu_percent()
            samples = []
            while time.perf_counter() - started < args.duration:
                time.sleep(1)
                camera = current()
                if camera["status"] != "running":
                    raise RuntimeError("Stream interrupted during throughput measurement")
                samples.append(
                    {
                        "fps": camera["fps"],
                        "pipeline_ms": camera["pipeline_ms"],
                        "faces": len(camera.get("faces", [])),
                        "process_cpu_percent": process.cpu_percent() if process else None,
                        "system_cpu_percent": psutil.cpu_percent(),
                        "rss_mb": process.memory_info().rss / 1024**2 if process else None,
                        "process_threads": process.num_threads() if process else None,
                        "preview_fps": camera.get("preview_fps"),
                        "recognition_calls": camera.get("recognition_calls"),
                        "timing_mean_ms": camera.get("timing_mean_ms", {}),
                        "timing_p95_ms": camera.get("timing_p95_ms", {}),
                    }
                )
            elapsed = time.perf_counter() - started
            last = current()
            result = {
                "label": label,
                "target_fps": rate,
                "preview_fps": preview_rate,
                "duration_seconds": elapsed,
                "processed_frames": last["frames"] - first["frames"],
                "throughput_fps": (last["frames"] - first["frames"]) / elapsed,
                "mean_reported_pipeline_ms": sum(s["pipeline_ms"] for s in samples) / len(samples),
                "mean_process_cpu_percent": (
                    sum(s["process_cpu_percent"] for s in samples) / len(samples)
                    if process
                    else None
                ),
                "max_faces_observed": max(s["faces"] for s in samples),
                "preview_fps_measured": last.get("preview_fps"),
                "stage_mean_ms_last_120": last.get("timing_mean_ms", {}),
                "stage_p95_ms_last_120": last.get("timing_p95_ms", {}),
                "recognition_calls_during_measurement": (
                    last.get("recognition_calls", 0) - first.get("recognition_calls", 0)
                ),
                "samples": samples,
            }
            report["cases"].append(result)
            print(json.dumps({k: v for k, v in result.items() if k != "samples"}), flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        api("/api/cameras/stop-all", "POST")
        api("/api/settings", "PUT", original)
        for camera_id in running:
            api(f"/api/cameras/{camera_id}/start", "POST")
        report["original_settings_restored"] = True
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Original saved settings restored.", flush=True)


if __name__ == "__main__":
    main()
