"""Prepare TensorRT engines in an owned child process, outside the API's GIL.

ORT session construction can hold Python's GIL while TensorRT compiles an
engine. A Python worker thread therefore does not keep the dashboard responsive
during a cold build. This helper sends only model options to a short-lived child;
it never opens a source, gallery, registry, incident store, or alert transport.
"""

from __future__ import annotations

import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import CancelledError
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import AppConfig

_PAYLOAD_LIMIT = 32 * 1024
_CHILD_MODULE = "chokepoint.model_preparation"
_FIELDS = {
    "detector": {"path", "input_size", "score_threshold", "nms_threshold"},
    "recognition": {"path", "family"},
    "body": {"path", "input_size", "score_threshold", "nms_threshold", "enabled"},
    "body_reid": {"path", "enabled"},
    "tensorrt": {
        "cache_path", "fp16", "workspace_mb", "builder_optimization_level", "timing_cache",
    },
}
_FAILED = (
    "TensorRT engine preparation failed. Check the SDK/model settings or select NVIDIA CUDA."
)
_STAGE_PREFIX = b"CHOKEPOINT_MODEL_STAGE:"
_STAGES = frozenset({
    "building_face_models", "building_body_models", "warming_face", "warming_body",
    "warming_recognition", "warming_body_reid",
})
_STAGE_MESSAGES = {
    _STAGE_PREFIX + stage.encode("ascii"): stage for stage in _STAGES
}
_STAGE_LINE_LIMIT = max(map(len, _STAGE_MESSAGES)) + 1  # Optional Windows CR before LF.


def _emit_stage(stage: str) -> None:
    if stage not in _STAGES:
        raise ValueError("Unexpected model preparation stage")
    # Begin a fresh line even if a native SDK log omitted its trailing newline.
    print("\n" + (_STAGE_PREFIX + stage.encode("ascii")).decode("ascii"), flush=True)


def _read_stages(stream, events) -> None:
    """Drain native output while retaining only bounded, exact protocol messages.

    SDK output can have arbitrarily long lines or binary bytes. Never decode or
    forward it, and never retain more than one short protocol-sized line. Every
    allowed stage is queued at most once, bounding the queue even under flooding.
    """
    pending = bytearray()
    discarded = False
    seen = set()
    try:
        while chunk := stream.read(4096):
            parts = chunk.split(b"\n")
            for index, part in enumerate(parts):
                if len(pending) + len(part) > _STAGE_LINE_LIMIT:
                    pending.clear()
                    discarded = True
                elif not discarded:
                    pending.extend(part)
                if index == len(parts) - 1:
                    continue
                if not discarded:
                    stage = _STAGE_MESSAGES.get(bytes(pending).removesuffix(b"\r"))
                    if stage is not None and stage not in seen:
                        seen.add(stage)
                        events.put_nowait(stage)
                pending.clear()
                discarded = False
    except (OSError, ValueError):
        # Closing an owned pipe during cancellation is expected. Native output
        # and transport exception details never become user-facing messages.
        return


def _forward_stages(events, progress) -> None:
    while True:
        try:
            stage = events.get_nowait()
        except queue.Empty:
            return
        if progress is not None:
            progress(stage)


def _child_command() -> list[str]:
    if os.name != "nt":
        return [sys.executable, "-m", _CHILD_MODULE]
    # The Windows venv executable is a redirector which starts another Python
    # process. Terminating that redirector alone can orphan a native GPU build.
    # Start the actual interpreter directly, restoring this environment's module
    # paths/prefixes before importing the model-only worker.
    search_paths = [str(Path(__file__).resolve().parents[1]), *sys.path]
    bootstrap = (
        "import runpy,sys;"
        f"sys.path[:]={search_paths!r};"
        f"sys.prefix={sys.prefix!r};sys.exec_prefix={sys.exec_prefix!r};"
        f"runpy.run_module({_CHILD_MODULE!r},run_name='__main__')"
    )
    return [getattr(sys, "_base_executable", sys.executable), "-c", bootstrap]


class _WindowsJob:
    """An owned job whose closure terminates every preparation descendant."""

    def __init__(self):
        import ctypes
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IoCounters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
            )]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimits),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        api.CreateJobObjectW.restype = wintypes.HANDLE
        api.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD
        ]
        api.SetInformationJobObject.restype = wintypes.BOOL
        api.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        api.AssignProcessToJobObject.restype = wintypes.BOOL
        api.CloseHandle.argtypes = [wintypes.HANDLE]
        api.CloseHandle.restype = wintypes.BOOL
        self._api, self._handle = api, api.CreateJobObjectW(None, None)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not api.SetInformationJobObject(
            self._handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            error = ctypes.get_last_error()
            self.close()
            raise ctypes.WinError(error)

    def assign(self, process):
        import ctypes

        if not self._api.AssignProcessToJobObject(self._handle, int(process._handle)):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        import ctypes

        if self._handle is not None:
            if not self._api.CloseHandle(self._handle):
                raise ctypes.WinError(ctypes.get_last_error())
            self._handle = None


def _model_payload(config: AppConfig, batching_enabled: bool, max_batch_size: int) -> dict:
    """An explicit allowlist; a full application/settings dump must never cross IPC."""
    if type(batching_enabled) is not bool:
        raise ValueError("Batching enabled must be a boolean")
    if type(max_batch_size) is not int or not 1 <= max_batch_size <= 4:
        raise ValueError("Maximum batch size must be between one and four")
    payload = {
        "version": 1,
        "batching_enabled": batching_enabled,
        "max_batch_size": max_batch_size,
    }
    for section, allowed in _FIELDS.items():
        payload[section] = getattr(config, section).model_dump(mode="json", include=allowed)
    return payload


def _payload_config(payload):
    from .config import AppConfig

    if not isinstance(payload, dict) or set(payload) != {
        "version", "batching_enabled", "max_batch_size", *_FIELDS
    }:
        raise ValueError("Unexpected model preparation fields")
    if type(payload["version"]) is not int or payload["version"] != 1:
        raise ValueError("Unsupported model preparation version")
    for section, allowed in _FIELDS.items():
        if not isinstance(payload[section], dict) or set(payload[section]) != allowed:
            raise ValueError("Unexpected model preparation fields")
    config = AppConfig.model_validate(
        {"device": "tensorrt", **{section: payload[section] for section in _FIELDS}}
    )
    # Validate strict batching values using the same sender contract.
    _model_payload(config, payload["batching_enabled"], payload["max_batch_size"])
    return config


def _prepare_in_child(payload) -> None:
    """Use exactly the runtime's model factories and provider shape profiles."""
    config = _payload_config(payload)
    import numpy as np

    from .batch_models import BatchPersonDetector, BatchSCRFD, bounded_batch_factory
    from .cli import _configured_providers, _models, _tracking_models
    from .model_profiles import batch_detector_path
    from .models import FACE_TEMPLATE

    providers = _configured_providers(config)
    _emit_stage("building_face_models")
    if payload["batching_enabled"]:
        batch_config = config.model_copy(deep=True)
        batch_config.detector.path = batch_detector_path(config.detector.path)
        detector, recognizer = _models(
            batch_config, providers,
            detector_factory=bounded_batch_factory(BatchSCRFD, payload["max_batch_size"]),
        )
        if config.body.enabled or config.body_reid.enabled:
            _emit_stage("building_body_models")
        body_detector, body_reid = _tracking_models(
            config, providers,
            person_factory=bounded_batch_factory(BatchPersonDetector, payload["max_batch_size"]),
        )
    else:
        # _models also chooses the corrected spatial graph for rectangular TRT
        # inputs when the scheduler itself is not using micro-batches.
        detector, recognizer = _models(config, providers)
        if config.body.enabled or config.body_reid.enabled:
            _emit_stage("building_body_models")
        body_detector, body_reid = _tracking_models(config, providers)

    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    for stage, model in (("warming_face", detector), ("warming_body", body_detector)):
        if model is None:
            continue
        _emit_stage(stage)
        if payload["batching_enabled"]:
            model.detect_batch([blank])
            if payload["max_batch_size"] > 1:
                model.detect_batch([blank] * payload["max_batch_size"])
        else:
            model.detect(blank)
    _emit_stage("warming_recognition")
    recognizer.embed(np.zeros((112, 112, 3), np.uint8), FACE_TEMPLATE)
    if body_reid is not None:
        _emit_stage("warming_body_reid")
        body_reid.embed(blank, (0, 0, blank.shape[1], blank.shape[0]))


def _stop_child(process, job=None) -> None:
    """Stop and reap only the Popen child owned by this invocation."""
    try:
        if job is not None:
            job.close()
            process.wait(timeout=2)
            return
        if process.poll() is not None:
            process.wait()
            return
        try:
            process.terminate()
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        raise RuntimeError("The TensorRT preparation process could not be stopped.") from None


def prepare_tensorrt_models(
    config: AppConfig,
    *,
    batching_enabled: bool,
    max_batch_size: int,
    stop_event=None,
    progress=None,
    timeout_seconds: float = 600,
) -> None:
    """Build/warm caches without allowing native constructor work to freeze HTTP.

    The child receives a bounded model-only JSON message through stdin. Native
    stderr goes to DEVNULL; stdout is drained in bounded chunks and only fixed
    stage messages reach the callback. Cancellation and deadlines terminate/reap
    this owned child; they never enumerate or stop another process on the computer.
    """
    if config.device != "tensorrt":
        return
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Model preparation timeout must be finite and positive")
    if stop_event is not None and stop_event.is_set():
        raise CancelledError("TensorRT preparation cancelled by camera stop")
    payload = json.dumps(
        _model_payload(config, batching_enabled, max_batch_size),
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(payload) > _PAYLOAD_LIMIT:
        raise ValueError("Model preparation settings are too large")
    if progress is not None:
        progress("preparing_tensorrt")
    private_names = {
        config.source.env.upper(),
        config.supervision.webhook_url_env.upper(),
        config.supervision.webhook_token_env.upper(),
        config.supervision.telegram_bot_token_env.upper(),
        config.supervision.telegram_chat_id_env.upper(),
    }
    environment = {
        key: value
        for key, value in os.environ.items()
        if key.upper() == "CHOKEPOINT_TENSORRT_LIB_DIR"
        or (not key.upper().startswith("CHOKEPOINT_") and key.upper() not in private_names)
    }
    job = None
    try:
        if os.name == "nt":
            job = _WindowsJob()
        process = subprocess.Popen(
            _child_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=environment,
            close_fds=True,
            bufsize=0,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except OSError:
        if job is not None:
            job.close()
        raise RuntimeError(_FAILED) from None
    if job is not None:
        try:
            # The direct interpreter cannot import/run any model until stdin
            # is fed below. Assign its job first, so GPU/compiler descendants
            # always inherit the same owned cancellation boundary.
            job.assign(process)
        except OSError:
            _stop_child(process)
            job.close()
            process.stdin.close()
            process.stdout.close()
            raise RuntimeError(_FAILED) from None

    write_errors = []

    def feed():
        try:
            process.stdin.write(payload)
            process.stdin.close()
        except (BrokenPipeError, OSError) as exc:
            write_errors.append(type(exc).__name__)
            try:
                process.stdin.close()
            except OSError:
                pass

    # Startup/input transport cannot prevent the supervisor from honoring stop.
    writer = threading.Thread(target=feed, daemon=True, name="tensorrt-preparation-input")
    stage_events = queue.Queue(maxsize=len(_STAGES))
    reader = threading.Thread(
        target=_read_stages, args=(process.stdout, stage_events), daemon=True,
        name="tensorrt-preparation-progress",
    )
    waiter = stop_event if stop_event is not None else threading.Event()
    deadline = time.perf_counter() + timeout_seconds
    writer_started = False
    reader_started = False
    try:
        try:
            reader.start()
            reader_started = True
            writer.start()
        except RuntimeError:
            raise RuntimeError(_FAILED) from None
        writer_started = True
        while True:
            if stop_event is not None and stop_event.is_set():
                raise CancelledError("TensorRT preparation cancelled by camera stop")
            _forward_stages(stage_events, progress)
            code = process.poll()
            if code is not None:
                # Closing the owned job also closes any inherited descendant
                # pipe handles before waiting for the drain thread's EOF.
                _stop_child(process, job)
                writer.join(timeout=1)
                reader.join(timeout=1)
                _forward_stages(stage_events, progress)
                if code != 0 or write_errors or writer.is_alive() or reader.is_alive():
                    raise RuntimeError(_FAILED)
                if progress is not None:
                    progress("loading_models")
                return
            if time.perf_counter() >= deadline:
                raise RuntimeError(
                    "TensorRT engine preparation timed out. Select NVIDIA CUDA or prepare "
                    "the engines while cameras are stopped."
                )
            waiter.wait(0.05)
    finally:
        try:
            _stop_child(process, job)
        finally:
            if writer_started:
                writer.join(timeout=1)
            else:
                try:
                    process.stdin.close()
                except OSError:
                    pass
            if reader_started:
                reader.join(timeout=1)
            process.stdout.close()
            if reader_started and reader.is_alive():
                reader.join(timeout=1)


def main() -> int:
    try:
        incoming = sys.stdin.buffer.read(_PAYLOAD_LIMIT + 1)
        if len(incoming) > _PAYLOAD_LIMIT:
            raise ValueError("Model preparation message is too large")
        _prepare_in_child(json.loads(incoming))
    except Exception:
        # Never print SDK exception text, model paths, or input payloads.
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
