import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import CancelledError
from pathlib import Path

import pytest

import chokepoint.model_preparation as preparation
from chokepoint.config import AppConfig


def config():
    # Legacy transport internals remain tested independently of saved-device migration.
    result = AppConfig().model_copy(update={"device": "tensorrt"})
    result.detector.path = Path("models/scrfd_2.5g_bnkps.onnx")
    result.detector.input_size = (512, 288)
    result.body.enabled = True
    result.body.input_size = (640, 384)
    return result


def launch_script(monkeypatch, script):
    original = subprocess.Popen
    launches = []

    def launch(command, **kwargs):
        command_for_test = [getattr(sys, "_base_executable", sys.executable), "-c", script]
        process = original(command_for_test, **kwargs)
        launches.append((command, kwargs, process))
        return process

    monkeypatch.setattr(preparation.subprocess, "Popen", launch)
    return launches


def test_payload_is_explicitly_model_only_and_rejects_private_fields():
    original = config()
    original.source.value = "rtsp://private-camera-user:secret@camera.example/private"
    original.recognition.gallery = Path("private-enrollments/student-gallery.npz")
    original.supervision.webhook_url_env = "PRIVATE_ALERT_DESTINATION"
    original.output = Path("private-audit/attendance.jsonl")
    original.tensorrt.builder_optimization_level = 0
    original.tensorrt.timing_cache = False
    payload = preparation._model_payload(original, True, 4)
    encoded = json.dumps(payload)
    assert "secret" not in encoded
    assert "student-gallery" not in encoded
    assert "PRIVATE_ALERT" not in encoded
    assert "attendance" not in encoded
    assert "source" not in payload and "supervision" not in payload
    assert set(payload["recognition"]) == {"path", "family"}
    restored = preparation._payload_config(payload)
    assert restored.detector.path == original.detector.path
    assert restored.detector.input_size == (512, 288)
    assert restored.body.input_size == (640, 384)
    assert restored.tensorrt.builder_optimization_level == 0
    assert restored.tensorrt.timing_cache is False
    assert restored.recognition.gallery != original.recognition.gallery
    payload["source"] = {"value": original.source.value}
    with pytest.raises(ValueError, match="Unexpected"):
        preparation._payload_config(payload)


@pytest.mark.parametrize("section", preparation._FIELDS)
def test_payload_rejects_extra_nested_fields(section):
    payload = preparation._model_payload(config(), True, 4)
    payload[section]["unrelated_private_setting"] = "secret"
    with pytest.raises(ValueError, match="Unexpected"):
        preparation._payload_config(payload)


@pytest.mark.parametrize("enabled,size", [(1, 4), (True, 0), (True, 5), (True, True)])
def test_batching_contract_is_bounded_and_strict(enabled, size):
    with pytest.raises(ValueError):
        preparation._model_payload(config(), enabled, size)


@pytest.mark.parametrize("limit", [1, 2, 4])
def test_child_uses_exact_batch_factories_profiles_and_actual_warmup_shapes(
    monkeypatch, capsys, limit,
):
    import chokepoint.batch_models as batch
    import chokepoint.cli as cli
    from chokepoint.model_profiles import batch_detector_path

    source = config()
    source.tensorrt.fp16 = True
    source.tensorrt.workspace_mb = 256
    source.body_reid.enabled = True
    payload = preparation._model_payload(source, True, limit)
    calls = []
    providers = ["injected providers"]

    class Detector:
        def __init__(self, name):
            self.name = name

        def detect_batch(self, frames):
            assert all(frame.shape == (720, 1280, 3) for frame in frames)
            calls.append((self.name, len(frames)))
            return [[] for _ in frames]

    class Recognizer:
        def embed(self, frame, landmarks):
            assert frame.shape == (112, 112, 3) and landmarks.shape == (5, 2)
            calls.append(("recognizer", 1))

    class ReID:
        def embed(self, frame, bbox):
            assert bbox == (0, 0, 1280, 720)
            calls.append(("reid", 1))

    def configure(received):
        assert received.tensorrt.fp16 is True
        assert received.tensorrt.workspace_mb == 256
        assert received.source.value == 0
        return providers

    def models(received, selected, **kwargs):
        assert received.detector.path == batch_detector_path(source.detector.path)
        assert received.detector.input_size == (512, 288)
        factory = kwargs["detector_factory"]
        if limit == 4:
            assert factory is batch.BatchSCRFD
        else:
            assert factory.func is batch.BatchSCRFD
            assert factory.keywords == {"max_batch_size": limit}
        assert selected is providers
        return Detector("face"), Recognizer()

    def tracking(received, selected, **kwargs):
        assert received.body.input_size == (640, 384)
        factory = kwargs["person_factory"]
        if limit == 4:
            assert factory is batch.BatchPersonDetector
        else:
            assert factory.func is batch.BatchPersonDetector
            assert factory.keywords == {"max_batch_size": limit}
        assert selected is providers
        return Detector("body"), ReID()

    monkeypatch.setattr(cli, "_configured_providers", configure)
    monkeypatch.setattr(cli, "_models", models)
    monkeypatch.setattr(cli, "_tracking_models", tracking)
    preparation._prepare_in_child(payload)
    stages = [
        line.removeprefix(preparation._STAGE_PREFIX.decode())
        for line in capsys.readouterr().out.splitlines() if line
    ]
    assert stages == [
        "building_face_models", "building_body_models", "warming_face", "warming_body",
        "warming_recognition", "warming_body_reid",
    ]
    batches = [1, limit] if limit > 1 else [1]
    assert calls == [
        *(("face", value) for value in batches),
        *(("body", value) for value in batches),
        ("recognizer", 1), ("reid", 1),
    ]


def test_nonbatched_child_keeps_runtime_factories_and_avoids_disabled_models(monkeypatch, capsys):
    import chokepoint.cli as cli

    source = config()
    source.body.enabled = False
    calls = []

    class Detector:
        def detect(self, frame):
            calls.append("face")

    class Recognizer:
        def embed(self, frame, points):
            calls.append("recognizer")

    def models(received, selected, **kwargs):
        assert received.detector.path == source.detector.path
        assert not kwargs
        return Detector(), Recognizer()

    def tracking(received, selected, **kwargs):
        assert not kwargs and not received.body.enabled
        return None, None

    monkeypatch.setattr(cli, "_configured_providers", lambda *_: ["injected"])
    monkeypatch.setattr(cli, "_models", models)
    monkeypatch.setattr(cli, "_tracking_models", tracking)
    preparation._prepare_in_child(preparation._model_payload(source, False, 4))
    assert calls == ["face", "recognizer"]
    stages = [
        line.removeprefix(preparation._STAGE_PREFIX.decode())
        for line in capsys.readouterr().out.splitlines() if line
    ]
    assert stages == ["building_face_models", "warming_face", "warming_recognition"]


def test_successful_supervision_uses_model_only_stdin_and_private_output_channel(
    monkeypatch, tmp_path,
):
    record = tmp_path / "payload.json"
    launches = launch_script(
        monkeypatch,
        f"import pathlib,sys; pathlib.Path({str(record)!r}).write_bytes(sys.stdin.buffer.read())",
    )
    monkeypatch.setenv("CHOKEPOINT_SOURCE", "rtsp://user:secret@private/source")
    monkeypatch.setenv("CHOKEPOINT_ALERT_WEBHOOK_TOKEN", "private-token")
    monkeypatch.setenv("CHOKEPOINT_TENSORRT_LIB_DIR", "local-sdk-path")
    phases = []
    preparation.prepare_tensorrt_models(
        config(), batching_enabled=True, max_batch_size=4, progress=phases.append
    )
    command, options, process = launches[0]
    assert command == preparation._child_command()
    assert process.poll() == 0
    assert options["stdout"] == subprocess.PIPE
    assert options["stderr"] == subprocess.DEVNULL
    assert options["stdin"] == subprocess.PIPE
    assert "CHOKEPOINT_SOURCE" not in options["env"]
    assert "CHOKEPOINT_ALERT_WEBHOOK_TOKEN" not in options["env"]
    assert options["env"]["CHOKEPOINT_TENSORRT_LIB_DIR"] == "local-sdk-path"
    assert json.loads(record.read_bytes()) == preparation._model_payload(config(), True, 4)
    assert phases == ["preparing_tensorrt", "loading_models"]
    assert process.stdout.closed


def test_large_native_stdout_is_drained_without_exposing_or_forwarding_private_text(
    monkeypatch, capsys,
):
    token = preparation._STAGE_PREFIX + b"warming_face"
    launches = launch_script(
        monkeypatch,
        "import sys; sys.stdin.buffer.read(); "
        "sys.stdout.buffer.write(b'private-camera-and-secret' * 400000); "
        f"sys.stdout.buffer.write(b'\\n' + {token!r} + b'\\n'); sys.stdout.buffer.flush()",
    )
    phases = []
    preparation.prepare_tensorrt_models(
        config(), batching_enabled=True, max_batch_size=4,
        progress=phases.append, timeout_seconds=5,
    )
    assert phases == ["preparing_tensorrt", "warming_face", "loading_models"]
    assert "private" not in capsys.readouterr().out
    assert launches[0][2].poll() == 0 and launches[0][2].stdout.closed


def test_only_exact_fixed_stage_lines_forward_live_and_duplicates_are_bounded(monkeypatch):
    prefix = preparation._STAGE_PREFIX
    valid = [prefix + stage.encode() for stage in sorted(preparation._STAGES)]
    invalid = [
        b"warming_face", b"SDK says " + valid[0], valid[0] + b":private-camera-url",
        prefix + b"unknown-secret", b" " + valid[0], valid[0] + b" ", b"\xff" + valid[0],
    ]
    launches = launch_script(
        monkeypatch,
        "import sys,time; sys.stdin.buffer.read(); "
        f"sys.stdout.buffer.write(b'\\n'.join({invalid!r}) + b'\\n'); "
        f"sys.stdout.buffer.write(({valid[0]!r} + b'\\n') * 100000); "
        f"sys.stdout.buffer.write(b'\\r\\n'.join({valid!r}) + b'\\r\\n'); "
        "sys.stdout.buffer.flush(); time.sleep(0.3)",
    )
    phases, live = [], []

    def progress(stage):
        phases.append(stage)
        if stage in preparation._STAGES:
            live.append(launches[0][2].poll() is None)

    preparation.prepare_tensorrt_models(
        config(), batching_enabled=True, max_batch_size=4,
        progress=progress, timeout_seconds=5,
    )
    assert phases == ["preparing_tensorrt", *sorted(preparation._STAGES), "loading_models"]
    assert any(live)


def test_partial_or_overlong_spoofed_stage_line_does_not_become_progress(monkeypatch):
    token = preparation._STAGE_PREFIX + b"warming_recognition"
    launch_script(
        monkeypatch,
        "import sys; sys.stdin.buffer.read(); "
        f"sys.stdout.buffer.write(b'x' * 4096 + {token!r} + b'\\n' + {token!r}); "
        "sys.stdout.buffer.flush()",
    )
    phases = []
    preparation.prepare_tensorrt_models(
        config(), batching_enabled=True, max_batch_size=4, progress=phases.append,
    )
    assert phases == ["preparing_tensorrt", "loading_models"]


def test_verbose_failed_child_cannot_block_or_expose_its_error(monkeypatch):
    launches = launch_script(
        monkeypatch,
        "import sys; sys.stdin.buffer.read(); "
        "sys.stderr.write('private-camera-url-and-secret' * 100000); raise SystemExit(7)",
    )
    with pytest.raises(RuntimeError, match="preparation failed") as error:
        preparation.prepare_tensorrt_models(config(), batching_enabled=True, max_batch_size=4)
    assert "secret" not in str(error.value)
    assert launches[0][2].poll() == 7


def test_custom_source_and_alert_environment_names_are_not_inherited(monkeypatch):
    launches = launch_script(monkeypatch, "import sys; sys.stdin.buffer.read()")
    source = config()
    source.source.env = "My_Private_Source"
    source.supervision.webhook_url_env = "My_Webhook_URL"
    source.supervision.webhook_token_env = "My_Webhook_Token"
    source.supervision.telegram_bot_token_env = "My_Telegram_Bot"
    source.supervision.telegram_chat_id_env = "My_Telegram_Recipient"
    configured = [source.source.env, *[
        source.supervision.webhook_url_env,
        source.supervision.webhook_token_env,
        source.supervision.telegram_bot_token_env,
        source.supervision.telegram_chat_id_env,
    ]]
    for name in configured:
        monkeypatch.setenv(name.upper(), "private-value")
    preparation.prepare_tensorrt_models(source, batching_enabled=True, max_batch_size=4)
    inherited = {name.upper() for name in launches[0][1]["env"]}
    assert not inherited.intersection(name.upper() for name in configured)


@pytest.mark.parametrize("channel", ["input", "progress"])
def test_transport_thread_start_failure_also_reaps_the_owned_child(monkeypatch, channel):
    launches = launch_script(monkeypatch, "import time; time.sleep(30)")
    start = threading.Thread.start

    def unavailable(thread):
        if thread.name == f"tensorrt-preparation-{channel}":
            raise RuntimeError("Cannot create transport thread")
        return start(thread)

    monkeypatch.setattr(preparation.threading.Thread, "start", unavailable)
    with pytest.raises(RuntimeError, match="preparation failed"):
        preparation.prepare_tensorrt_models(config(), batching_enabled=True, max_batch_size=4)
    assert launches[0][2].poll() is not None
    assert launches[0][2].stdout.closed
    assert not any(
        thread.name.startswith("tensorrt-preparation-") for thread in threading.enumerate()
    )


def test_cancelled_preparation_reaps_only_its_owned_child(monkeypatch):
    launches = launch_script(monkeypatch, "import time; time.sleep(30)")
    stopped = threading.Event()
    timer = threading.Timer(0.15, stopped.set)
    timer.start()
    try:
        with pytest.raises(CancelledError):
            preparation.prepare_tensorrt_models(
                config(), batching_enabled=True, max_batch_size=4, stop_event=stopped
            )
    finally:
        timer.cancel()
    assert len(launches) == 1 and launches[0][2].poll() is not None
    assert launches[0][2].stdout.closed
    assert not any(
        thread.name.startswith("tensorrt-preparation-") for thread in threading.enumerate()
    )


def test_timeout_reaps_a_child_that_never_reads_stdin(monkeypatch):
    launches = launch_script(monkeypatch, "import time; time.sleep(30)")
    started = time.perf_counter()
    with pytest.raises(RuntimeError, match="timed out"):
        preparation.prepare_tensorrt_models(
            config(), batching_enabled=True, max_batch_size=4, timeout_seconds=0.1
        )
    assert time.perf_counter() - started < 5
    assert launches[0][2].poll() is not None
    assert launches[0][2].stdout.closed
    assert not any(
        thread.name.startswith("tensorrt-preparation-") for thread in threading.enumerate()
    )


def test_pre_cancelled_or_nontrt_requests_do_not_spawn(monkeypatch):
    def unexpected(*_args, **_kwargs):
        raise AssertionError("No child should be created")

    monkeypatch.setattr(preparation.subprocess, "Popen", unexpected)
    stopped = threading.Event()
    stopped.set()
    with pytest.raises(CancelledError):
        preparation.prepare_tensorrt_models(
            config(), batching_enabled=True, max_batch_size=4, stop_event=stopped
        )
    source = config()
    source.device = "cuda"
    preparation.prepare_tensorrt_models(source, batching_enabled=True, max_batch_size=4)


def test_spawn_failure_is_sanitized(monkeypatch):
    def fail(*_args, **_kwargs):
        raise OSError("private source / secret path")

    monkeypatch.setattr(preparation.subprocess, "Popen", fail)
    with pytest.raises(RuntimeError, match="preparation failed") as error:
        preparation.prepare_tensorrt_models(config(), batching_enabled=True, max_batch_size=4)
    assert "secret" not in str(error.value)


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf")])
def test_preparation_deadline_must_be_finite_and_positive(seconds):
    with pytest.raises(ValueError, match="timeout"):
        preparation.prepare_tensorrt_models(
            config(), batching_enabled=True, max_batch_size=4, timeout_seconds=seconds
        )


@pytest.mark.skipif(os.name != "nt", reason="Windows process/job containment regression")
def test_real_windows_worker_and_its_descendant_both_die_on_cancellation(monkeypatch, tmp_path):
    import ctypes
    from ctypes import wintypes

    record = tmp_path / "owned-processes.json"
    module = tmp_path / "owned_preparation_probe.py"
    module.write_text(
        "import importlib.util,json,os,pathlib,subprocess,sys,time\n"
        "sys.stdin.buffer.read()\n"
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(15)'],"
        "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,"
        "creationflags=subprocess.CREATE_NO_WINDOW)\n"
        f"pathlib.Path({str(record)!r}).write_text(json.dumps({{"
        "'worker':os.getpid(),'descendant':child.pid,'prefix':sys.prefix,"
        "'onnxruntime':importlib.util.find_spec('onnxruntime').origin}))\n"
        "time.sleep(15)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(preparation, "_CHILD_MODULE", "owned_preparation_probe")
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    api.OpenProcess.restype = wintypes.HANDLE
    api.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    api.WaitForSingleObject.restype = wintypes.DWORD
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    api.CloseHandle.restype = wintypes.BOOL
    handles = []
    stopped = threading.Event()
    captured = []
    original = subprocess.Popen

    def capture(*args, **kwargs):
        process = original(*args, **kwargs)
        captured.append(process)
        return process

    monkeypatch.setattr(preparation.subprocess, "Popen", capture)

    def observe():
        try:
            deadline = time.perf_counter() + 4
            while not record.is_file() and time.perf_counter() < deadline:
                time.sleep(0.02)
            if record.is_file():
                data = json.loads(record.read_text())
                for pid in (data["worker"], data["descendant"]):
                    # Retain handles before cancellation, proving termination of
                    # these exact owned processes rather than a recycled PID.
                    handles.append(api.OpenProcess(0x00100000, False, pid))
        finally:
            stopped.set()

    observer = threading.Thread(target=observe, daemon=True)
    observer.start()
    try:
        with pytest.raises(CancelledError):
            preparation.prepare_tensorrt_models(
                config(), batching_enabled=True, max_batch_size=4,
                stop_event=stopped, timeout_seconds=6,
            )
        observer.join(timeout=1)
        assert record.is_file()
        data = json.loads(record.read_text())
        assert data["worker"] == captured[0].pid  # No venv redirector remains.
        assert data["prefix"] == sys.prefix
        assert Path(data["onnxruntime"]).is_file()  # Same venv packages remain available.
        assert len(handles) == 2 and all(handles)
        assert all(api.WaitForSingleObject(handle, 1000) == 0 for handle in handles)
    finally:
        for handle in handles:
            if handle:
                api.CloseHandle(handle)


@pytest.mark.skipif(os.name != "nt", reason="Windows job assignment regression")
def test_windows_job_assignment_failure_stops_before_feeding_model_input(monkeypatch, tmp_path):
    marker = tmp_path / "work-started"
    launches = launch_script(
        monkeypatch,
        "import pathlib,sys; sys.stdin.buffer.read(); "
        f"pathlib.Path({str(marker)!r}).write_text('unexpected model work')",
    )

    def denied(*_args):
        raise OSError("Job assignment not permitted")

    monkeypatch.setattr(preparation._WindowsJob, "assign", denied)
    with pytest.raises(RuntimeError, match="preparation failed"):
        preparation.prepare_tensorrt_models(config(), batching_enabled=True, max_batch_size=4)
    assert launches[0][2].poll() is not None
    assert launches[0][2].stdout.closed
    assert not marker.exists()
