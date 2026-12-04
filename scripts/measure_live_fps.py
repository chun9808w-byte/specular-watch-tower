"""Measure sustained dashboard throughput using GET /api/state only.

No camera controls, settings changes, image downloads, or model inference occur
here. Output contains counters and timing summaries, never camera names, source
URLs, face observations, events, or enrolled identities.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

COUNTERS = ("frames", "source_sequence", "dropped_sequences", "recognition_calls", "preview_frames")
TIMING_FIELDS = frozenset(
    {
        "capture_wait",
        "model_queue_wait",
        "frame_age_at_inference",
        "detect_roi",
        "track",
        "quality",
        "recognize_match",
        "pipeline",
        "preview_annotate",
        "preview_resize",
        "preview_encode",
        "publish",
        "decode_to_publish",
        "active_iteration",
        "rate_limit_requested",
        "rate_limit_wait",
    }
)
STATUSES = {"starting", "running", "stopping", "stopped", "error", "ended", "reconnecting"}


def finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def counter(value):
    number = finite_number(value)
    return int(number) if number is not None and number >= 0 and number.is_integer() else None


def clean_timings(value):
    if not isinstance(value, dict):
        return {}
    return {
        key: number
        for key, raw in value.items()
        if key in TIMING_FIELDS and (number := finite_number(raw)) is not None and number >= 0
    }


def sanitize_state(payload):
    """Whitelist the API data before retaining any sample in memory or JSON."""
    if not isinstance(payload, dict) or not isinstance(payload.get("cameras"), list):
        raise ValueError("Invalid state response")
    cameras = {}
    for raw in payload["cameras"]:
        if not isinstance(raw, dict) or not re.fullmatch(
            r"[A-Za-z0-9_-]{1,128}", str(raw.get("id", ""))
        ):
            continue
        camera = {key: counter(raw.get(key)) for key in COUNTERS}
        if camera["frames"] is None:
            camera["frames"] = counter(raw.get("processed_frames"))
        camera.update(
            status=raw.get("status") if raw.get("status") in STATUSES else "unknown",
            epoch=counter(raw.get("stream_epoch")),
            timing_p95_ms=clean_timings(raw.get("timing_p95_ms")),
        )
        cameras[raw["id"]] = camera
    runtime = payload.get("runtime") or {}
    providers = runtime.get("active_providers") or []
    providers = [
        provider
        for provider in providers
        if isinstance(provider, str) and re.fullmatch(r"[A-Za-z0-9_]{1,80}", provider)
    ]
    return {
        "cameras": cameras,
        "providers": providers,
        "requested_device": runtime.get("requested_device")
        if runtime.get("requested_device") in {"cpu", "cuda", "auto"}
        else "unknown",
        "enrolled_count": counter(runtime.get("enrolled_count")),
    }


def state_reader(base_url, timeout=5.0):
    parsed = urlsplit(base_url)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise ValueError("Use a loopback dashboard origin, for example http://127.0.0.1:8765")
    endpoint = base_url.rstrip("/") + "/api/state"

    def read():
        request = Request(endpoint, headers={"Accept": "application/json"}, method="GET")
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)

    return read


def _read_sample(read_state, clock, cpu_sampler):
    before = clock()
    try:
        state = sanitize_state(read_state())
        error = None
    except Exception as exc:
        state = None
        # Exception messages can contain URLs or unexpected server data.
        error = {"kind": type(exc).__name__}
        if isinstance(exc, HTTPError):
            error["http_status"] = exc.code
    received = clock()
    cpu = None
    if cpu_sampler is not None:
        try:
            cpu = finite_number(cpu_sampler())
            if cpu is not None and not 0 <= cpu <= 100:
                cpu = None
        except Exception:
            pass
    return {
        "received_at": received,
        "request_ms": (received - before) * 1000,
        "state": state,
        "error": error,
        "system_cpu_percent": cpu,
    }


def _interval(camera_id, first, last, samples):
    elapsed = last["elapsed_s"] - first["elapsed_s"]
    reasons = []
    selected = [
        sample.get("state", {}).get("cameras", {}).get(camera_id) if sample.get("state") else None
        for sample in samples
    ]
    if any(sample.get("error") for sample in samples):
        reasons.append("api_unavailable")
    if any(camera is None for camera in selected):
        reasons.append("camera_missing")
    present = [camera for camera in selected if camera is not None]
    if any(camera["status"] != "running" for camera in present):
        reasons.append("camera_not_running")
    if len({camera["epoch"] for camera in present}) > 1:
        reasons.append("stream_reset")
    for previous, current in zip(selected, selected[1:]):
        if previous is None or current is None:
            continue
        for key in COUNTERS:
            if (
                previous[key] is not None
                and current[key] is not None
                and current[key] < previous[key]
            ):
                reasons.append(f"{key}_reset")
    before, after = selected[0], selected[-1]
    if elapsed <= 0:
        reasons.append("nonpositive_elapsed")
    if before is None or after is None or any(camera["frames"] is None for camera in present):
        reasons.append("frame_counter_unavailable")
    valid = not reasons
    delta = after["frames"] - before["frames"] if valid else None
    return {
        "start_s": first["elapsed_s"],
        "end_s": last["elapsed_s"],
        "elapsed_s": elapsed,
        "valid": valid,
        "invalid_reasons": sorted(set(reasons)),
        "frame_delta": delta,
        "fps": delta / elapsed if valid else None,
    }


def summarize(samples, requested_duration, interval, wall_elapsed):
    available = [sample["state"] for sample in samples if sample["state"] is not None]
    ids = sorted({camera_id for state in available for camera_id in state["cameras"]})
    cameras = []
    for camera_id in ids:
        total = _interval(camera_id, samples[0], samples[-1], samples)
        present = [
            sample["state"]["cameras"][camera_id]
            for sample in samples
            if sample["state"] and camera_id in sample["state"]["cameras"]
        ]
        windows = [
            _interval(camera_id, samples[index - 1], samples[index], samples[index - 1 : index + 1])
            for index in range(1, len(samples))
        ]
        rolling = []
        start = 0
        for end in range(1, len(samples)):
            while (
                start + 1 < end
                and samples[end]["elapsed_s"] - samples[start + 1]["elapsed_s"] >= 5.0
            ):
                start += 1
            if samples[end]["elapsed_s"] - samples[start]["elapsed_s"] >= 5.0:
                rolling.append(
                    _interval(camera_id, samples[start], samples[end], samples[start : end + 1])
                )
        deltas = {}
        warnings = []
        first = samples[0]["state"]["cameras"].get(camera_id) if samples[0]["state"] else None
        last = samples[-1]["state"]["cameras"].get(camera_id) if samples[-1]["state"] else None
        for key in COUNTERS:
            if first and last and first[key] is not None and last[key] is not None:
                difference = last[key] - first[key]
                deltas[f"{key}_delta"] = difference if difference >= 0 else None
            else:
                deltas[f"{key}_delta"] = None
                warnings.append(f"{key}_unavailable")
        valid_rolling = [window["fps"] for window in rolling if window["valid"]]
        cameras.append(
            {
                "camera_id": camera_id,
                "valid": total["valid"],
                "invalid_reasons": total["invalid_reasons"],
                "warnings": warnings,
                "elapsed_s": total["elapsed_s"],
                "sustained_mean_fps": total["fps"],
                "min_5s_window_fps": min(valid_rolling) if valid_rolling else None,
                **deltas,
                "windows": windows,
                "rolling_5s_windows": rolling,
                "timing_p95_ms": present[-1]["timing_p95_ms"] if present else {},
            }
        )
    invalid_reasons = []
    if not ids:
        invalid_reasons.append("no_cameras_observed")
    if any(sample["error"] for sample in samples):
        invalid_reasons.append("api_unavailable")
    if any(not camera["valid"] for camera in cameras):
        invalid_reasons.append("camera_measurement_invalid")
    cpus = [
        sample["system_cpu_percent"]
        for sample in samples
        if sample["system_cpu_percent"] is not None
    ]
    return {
        "schema_version": 1,
        "requested_duration_s": requested_duration,
        "sample_interval_s": interval,
        "elapsed_s": samples[-1]["elapsed_s"],
        "wall_elapsed_s": wall_elapsed,
        "sample_count": len(samples),
        "valid": not invalid_reasons,
        "invalid_reasons": invalid_reasons,
        "api_failures": sum(sample["error"] is not None for sample in samples),
        "providers": available[-1]["providers"] if available else [],
        "requested_device": available[-1]["requested_device"] if available else None,
        "enrolled_count": available[-1]["enrolled_count"] if available else None,
        "system_cpu_mean_percent": sum(cpus) / len(cpus) if cpus else None,
        "system_cpu_max_percent": max(cpus) if cpus else None,
        "rolling_window_definition": (
            "Sampled rolling windows spanning at least 5 seconds; "
            "actual elapsed times are reported."
        ),
        "latency_definition": (
            "Timing p95 values are the server's bounded stage history, not camera exposure latency."
        ),
        "cameras": cameras,
        "requests": [
            {
                "elapsed_s": sample["elapsed_s"],
                "request_ms": sample["request_ms"],
                "error": sample["error"],
                "system_cpu_percent": sample["system_cpu_percent"],
            }
            for sample in samples
        ],
    }


def measure(
    duration=30.0,
    interval=1.0,
    *,
    read_state,
    clock=time.monotonic,
    sleep=time.sleep,
    cpu_sampler=None,
):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be finite and greater than zero")
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("Interval must be finite and greater than zero")
    wall_started = clock()
    first = _read_sample(read_state, clock, cpu_sampler)
    started = first["received_at"]
    first["elapsed_s"] = 0.0
    samples = [first]
    deadline, next_due = started + duration, started + interval
    while clock() < deadline:
        due = min(next_due, deadline)
        sleep(max(0.0, due - clock()))
        sample = _read_sample(read_state, clock, cpu_sampler)
        sample["elapsed_s"] = sample["received_at"] - started
        samples.append(sample)
        next_due += interval
        while next_due <= clock():
            next_due += interval
    return summarize(samples, duration, interval, clock() - wall_started)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765", help="Loopback dashboard origin")
    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
        help="Seconds after the baseline response (default: 30)",
    )
    parser.add_argument(
        "--interval", type=float, default=1.0, help="Sampling interval in seconds (default: 1)"
    )
    parser.add_argument(
        "--timeout", type=float, default=5.0, help="API timeout in seconds (default: 5)"
    )
    parser.add_argument("--output", type=Path, help="Write JSON here instead of stdout")
    parser.add_argument(
        "--cpu", action="store_true", help="Include local system CPU samples using optional psutil"
    )
    args = parser.parse_args(argv)
    try:
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("Timeout must be finite and greater than zero")
        read = state_reader(args.url, args.timeout)
        cpu_sampler = None
        if args.cpu:
            try:
                import psutil
            except ImportError:
                print("psutil unavailable; continuing without CPU samples.", file=sys.stderr)
            else:
                psutil.cpu_percent(interval=None)

                def cpu_sampler():
                    return psutil.cpu_percent(interval=None)

        result = measure(args.duration, args.interval, read_state=read, cpu_sampler=cpu_sampler)
        serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
        else:
            sys.stdout.write(serialized)
        return 0 if result["valid"] else 1
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
