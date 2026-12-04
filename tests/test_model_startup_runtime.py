"""Camera/API lifecycle while CPU model construction is in progress."""

import threading

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("psutil")

from test_dashboard_runtime import WaitingSource, manager, wait_until  # noqa: E402, F401

import chokepoint.dashboard_runtime as runtime  # noqa: E402
from chokepoint.dashboard import create_app  # noqa: E402
from chokepoint.dashboard_schema import CameraInput, DashboardSettings  # noqa: E402


def configure_cpu(mgr, monkeypatch, capacity=1):
    settings = DashboardSettings.model_validate(mgr.get_settings())
    settings.app.device = "cpu"
    settings.runtime.max_active_cameras = capacity
    mgr.save_settings(settings)
    monkeypatch.setattr(runtime, "FrameSource", WaitingSource)


def camera(mgr, name):
    return mgr.add_camera(CameraInput(name=name, source_type="webcam", source="0"))["id"]


def slow_factory(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []
    original = runtime._models

    def load(config, providers):
        calls.append((config.device, providers))
        entered.set()
        assert release.wait(5), "Test did not release model construction"
        return original(config, providers)

    monkeypatch.setattr(runtime, "_models", load)
    return entered, release, calls


def test_http_state_and_static_page_remain_responsive_during_cpu_model_loading(
    manager, monkeypatch  # noqa: F811
):
    from fastapi.testclient import TestClient

    configure_cpu(manager, monkeypatch)
    entered, release, calls = slow_factory(monkeypatch)
    camera_id = camera(manager, "Synthetic loading camera")
    responses, errors = [], []
    try:
        with TestClient(create_app(manager=manager)) as client:
            manager.start_camera(camera_id)
            assert entered.wait(2)

            def read_api():
                try:
                    responses.extend(
                        client.get(path) for path in ("/", "/api/settings", "/api/state")
                    )
                except Exception as exc:
                    errors.append(exc)

            reader = threading.Thread(target=read_api, daemon=True)
            reader.start()
            reader.join(2)
            try:
                assert not reader.is_alive(), "Model construction blocked unrelated HTTP reads"
                assert not errors and [r.status_code for r in responses] == [200, 200, 200]
                state = responses[-1].json()
                progress = state["runtime"]["model_initialization"]
                assert progress["state"] == "loading" and progress["stage"] == "loading_models"
                assert progress["elapsed_seconds"] >= 0
                assert not state["runtime"]["models_loaded"]
                assert state["cameras"][0]["status"] == "starting"
                assert calls == [("cpu", ["CPUExecutionProvider"])]
            finally:
                release.set()
                reader.join(2)
            wait_until(lambda: manager.snapshot()["runtime"]["models_loaded"])
            assert manager.snapshot()["runtime"]["model_initialization"]["state"] == "ready"
            manager.stop_camera(camera_id)
            manager.start_camera(camera_id)
            wait_until(lambda: manager._cameras[camera_id].pipeline is not None)
            assert len(calls) == 1, "Restart must reuse the initialized CPU models"
    finally:
        release.set()


def test_waiting_camera_can_stop_without_interrupting_another_cpu_model_load(
    manager, monkeypatch  # noqa: F811
):
    configure_cpu(manager, monkeypatch, capacity=2)
    entered, release, calls = slow_factory(monkeypatch)
    first, second = camera(manager, "Loading"), camera(manager, "Waiting")
    try:
        manager.start_camera(first)
        assert entered.wait(2)
        manager.start_camera(second)
        stopped = manager.stop_camera(second)
        assert stopped["status"] == "stopped" and not manager._cameras[second].active
        assert len(calls) == 1 and not release.is_set()
        assert manager._cameras[first].active
        assert not manager._cameras[first].stop.is_set()
        assert manager.snapshot()["runtime"]["model_initialization"]["state"] == "loading"
    finally:
        release.set()


def test_stop_all_signals_every_waiter_before_cpu_factory_returns(
    manager, monkeypatch  # noqa: F811
):
    configure_cpu(manager, monkeypatch, capacity=3)
    entered, release, calls = slow_factory(monkeypatch)
    ids = [camera(manager, f"Synthetic {index}") for index in range(3)]
    results = []
    stopper = None
    try:
        manager.start_camera(ids[0])
        assert entered.wait(2)
        for camera_id in ids[1:]:
            manager.start_camera(camera_id)
        stopper = threading.Thread(target=lambda: results.append(manager.stop_all()), daemon=True)
        stopper.start()
        wait_until(lambda: all(manager._cameras[item].stop.is_set() for item in ids))
        # Native CPU construction finishes before its worker can observe Stop;
        # queued workers must already be cancelled and must never reload models.
        assert len(calls) == 1 and not release.is_set()
        release.set()
        stopper.join(3)
        assert not stopper.is_alive() and len(results) == 1
        assert not results[0]["errors"] and set(results[0]["stopped"]) == set(ids)
        assert len(calls) == 1
        assert all(not manager._cameras[item].active for item in ids)
        assert all(manager._cameras[item].source is None for item in ids)
        state = manager.snapshot()
        assert all(item["status"] == "stopped" for item in state["cameras"])
        assert state["runtime"]["models_loaded"]
        assert state["runtime"]["model_initialization"]["state"] == "ready"
    finally:
        release.set()
        if stopper is not None:
            stopper.join(3)


def test_failed_cpu_model_initialization_does_not_publish_partial_models_and_can_retry(
    manager, monkeypatch  # noqa: F811
):
    configure_cpu(manager, monkeypatch)
    attempts = []
    original = runtime._models

    def load(config, providers):
        attempts.append(config.device)
        if len(attempts) == 1:
            raise RuntimeError("Injected CPU session initialization failure")
        return original(config, providers)

    monkeypatch.setattr(runtime, "_models", load)
    first, second = camera(manager, "Failed load"), camera(manager, "Retry load")
    manager.start_camera(first)
    wait_until(lambda: not manager._cameras[first].active)
    state = manager.snapshot()
    assert state["cameras"][0]["status"] == "error"
    assert "Model initialization failed" in state["cameras"][0]["error"]
    assert state["runtime"]["model_initialization"]["state"] == "error"
    assert not state["runtime"]["models_loaded"]
    assert manager._detector is manager._recognizer is manager._gallery is None
    manager.start_camera(second)
    wait_until(lambda: manager.snapshot()["runtime"]["models_loaded"])
    assert attempts == ["cpu", "cpu"]
    state = manager.snapshot()
    assert state["runtime"]["model_initialization"]["state"] == "ready"
    assert not state["runtime"]["model_errors"]


def test_changed_settings_reset_model_loading_status(manager):  # noqa: F811
    manager._set_model_initialization("loading", stage="loading_models")
    manager._set_model_initialization("error", message="Failed")
    manager.save_settings(DashboardSettings.model_validate(manager.get_settings()))
    status = manager.snapshot()["runtime"]["model_initialization"]
    assert status["state"] == "idle" and status["stage"] is None
    assert status["elapsed_seconds"] == 0
