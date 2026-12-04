from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from chokepoint import models
from chokepoint.config import AppConfig, load_config
from chokepoint.dashboard_schema import DashboardSettings, RuntimeOptions


def test_fresh_dashboard_uses_small_cpu_models_and_independent_preview_budget():
    settings = DashboardSettings()
    assert settings.app.device == "cpu"
    assert settings.app.body.enabled
    assert settings.app.detector.path.name == "scrfd_2.5g_bnkps.onnx"
    assert settings.app.recognition.path.name == "w600k_mbf.onnx"
    assert settings.app.detector.input_size == settings.app.body.input_size == (416, 416)
    assert settings.runtime.max_active_cameras == 1
    assert settings.runtime.target_fps == settings.runtime.preview_fps == 20
    assert settings.runtime.inference_stride == 3
    assert not settings.runtime.batching_enabled and not settings.app.motion.enabled
    assert settings.app.quality.min_face_size == 40
    assert settings.app.recognition.margin == .06
    assert settings.app.recognition.confirm_matches == 3


def test_saved_tensorrt_settings_load_as_cpu_without_losing_legacy_options(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("device: tensorrt\ntensorrt:\n  fp16: true\n", encoding="utf-8")
    config = load_config(path)
    assert config.device == "cpu" and config.tensorrt.fp16
    assert AppConfig().device == "cpu"
    assert AppConfig(device="cuda").device == "cuda"


@pytest.mark.parametrize("device", ["auto", "tensorrt"])
def test_legacy_dashboard_profile_migrates_once_to_cpu_without_mutating_input(device):
    raw = {
        "app": {"device": device, "recognition": {"gallery": "data/gallery.npz"}},
        "runtime": {"max_active_cameras": 10, "target_fps": 10, "preview_fps": 5},
    }
    migrated = DashboardSettings.model_validate(raw)
    assert raw["app"]["device"] == device and "inference_stride" not in raw["runtime"]
    assert migrated.app.device == "cpu" and migrated.app.body.enabled
    assert migrated.app.recognition.gallery.name == "gallery_mbf.npz"
    assert migrated.runtime.max_active_cameras == 1
    assert migrated.runtime.target_fps == migrated.runtime.preview_fps == 20
    assert migrated.runtime.inference_stride == 3
    # Once the user has stride-aware settings, preserve their explicit adjustments.
    saved = migrated.model_dump(mode="json")
    saved["runtime"]["preview_fps"] = 17
    saved["app"]["device"] = "auto"
    assert DashboardSettings.model_validate(saved).runtime.preview_fps == 17


def test_legacy_mbf_profile_preserves_its_custom_model_and_enrollment_gallery(caplog):
    raw = {
        "app": {"device": "tensorrt", "recognition": {
            "path": "custom/w600k_mbf.onnx", "gallery": "private/my-gallery.npz",
        }},
        "runtime": {"target_fps": 30},
    }
    migrated = DashboardSettings.model_validate(raw)
    assert str(migrated.app.recognition.path).replace("\\", "/") == "custom/w600k_mbf.onnx"
    assert str(migrated.app.recognition.gallery).replace("\\", "/") == "private/my-gallery.npz"
    assert "Enroll references" not in caplog.text


def test_switching_legacy_r50_to_mbf_warns_about_separate_enrollment(caplog):
    DashboardSettings.model_validate({"app": {"device": "auto"}})
    assert "Enroll references" in caplog.text


def test_body_mode_face_threshold_does_not_conflict_with_body_tracker():
    assert AppConfig(body={"enabled": True}, detector={"score_threshold": .55})
    with pytest.raises(ValidationError, match="Detector threshold"):
        AppConfig(body={"enabled": False}, detector={"score_threshold": .55})
    with pytest.raises(ValidationError, match="Body threshold"):
        AppConfig(body={"enabled": True, "score_threshold": .55})


@pytest.mark.parametrize("stride", [0, 31])
def test_inference_stride_rejects_invalid_values(stride):
    with pytest.raises(ValidationError):
        RuntimeOptions(inference_stride=stride)


def test_cpu_session_uses_bounded_threads_optimized_graph_and_no_spinning(tmp_path, monkeypatch):
    import onnxruntime as ort

    path = tmp_path / "model.onnx"
    path.write_bytes(b"constructor fixture")
    observed = {}
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])

    def session(*args, **kwargs):
        observed.update(kwargs)
        return SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])

    monkeypatch.setattr(ort, "InferenceSession", session)
    models._create_session(path, ["CPUExecutionProvider"])
    options = observed["sess_options"]
    assert options.intra_op_num_threads == 4 and options.inter_op_num_threads == 1
    assert options.graph_optimization_level == ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    assert options.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert options.get_session_config_entry("session.inter_op.allow_spinning") == "0"
