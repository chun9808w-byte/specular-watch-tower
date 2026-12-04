from pathlib import Path

from chokepoint import cli
from chokepoint.config import AppConfig
from chokepoint.model_profiles import batch_detector_path, model_profiles


def test_model_profiles_preserve_existing_gallery_and_keep_mbf_vectors_separate(tmp_path):
    models, data = tmp_path / "models", tmp_path / "data"
    models.mkdir()
    data.mkdir()
    for name in ("det_10g.onnx", "scrfd_2.5g_bnkps.onnx", "w600k_r50.onnx", "w600k_mbf.onnx"):
        (models / name).write_bytes(b"synthetic model")
    gallery = data / "custom-gallery.npz"
    gallery.write_bytes(b"existing enrolled vectors must remain unchanged")
    config = AppConfig()
    config.recognition.path = models / "w600k_r50.onnx"
    config.recognition.gallery = gallery
    profiles = {
        p["id"]: p for p in model_profiles(config, model_root=models, data_root=data)["profiles"]
    }
    assert all(p["available"] for p in profiles.values())
    assert profiles["standard"]["gallery_path"] == str(gallery)
    assert not profiles["standard"]["re_enrollment_required"]
    assert "gallery_path" not in profiles["fast-detection"]
    assert "recognizer_path" not in profiles["fast-detection"]
    assert not profiles["fast-detection"]["re_enrollment_required"]
    assert profiles["edge"]["re_enrollment_required"]
    assert Path(profiles["edge"]["gallery_path"]) == data / "gallery_mbf.npz"
    assert not (data / "gallery_mbf.npz").exists()
    assert gallery.read_bytes() == b"existing enrolled vectors must remain unchanged"


def test_unavailable_model_profiles_never_download_or_create_weights(tmp_path):
    config = AppConfig()
    profiles = model_profiles(config, model_root=tmp_path / "missing-models")
    assert not any(p["available"] for p in profiles["profiles"])
    assert list(tmp_path.iterdir()) == []


def test_batch_path_requires_prepared_graph_and_never_relabels_original(tmp_path):
    import pytest

    source = tmp_path / "det_10g.onnx"
    source.write_bytes(b"original batch-one weights")
    with pytest.raises(ValueError, match="missing"):
        batch_detector_path(source)
    batch = tmp_path / "det_10g_batch.onnx"
    batch.write_bytes(b"prepared batch-aware heads")
    assert batch_detector_path(source) == batch
    assert source.read_bytes() == b"original batch-one weights"
    with pytest.raises(ValueError, match="prepared"):
        batch_detector_path(tmp_path / "custom.onnx")


def test_legacy_tensorrt_config_selects_cpu_without_engine_options_or_cache(tmp_path, monkeypatch):
    config = AppConfig(device="tensorrt")
    config.tensorrt.cache_path = tmp_path / "engine-cache"
    config.tensorrt.fp16 = False
    config.tensorrt.workspace_mb = 256
    calls = []
    monkeypatch.setattr(
        cli, "select_providers", lambda name, **kwargs: calls.append((name, kwargs)) or []
    )
    cli._configured_providers(config)
    assert config.device == "cpu"
    assert calls == [("cpu", {})]
    assert not config.tensorrt.cache_path.exists()


def test_migrated_cpu_profile_keeps_original_rectangular_graph_without_trt_batch_adapter(
    tmp_path, monkeypatch,
):
    original, batch = tmp_path / "det_10g.onnx", tmp_path / "det_10g_batch.onnx"
    original.write_bytes(b"original H and W share a dimension symbol")
    batch.write_bytes(b"derived graph has separate spatial dimensions")
    config = AppConfig(device="tensorrt")
    config.detector.path = original
    config.detector.input_size = (512, 288)
    calls = []
    monkeypatch.setattr(
        cli,
        "_build_models",
        lambda config, providers, **kwargs: (
            calls.append((config, kwargs)) or ("detector", "recognizer")
        ),
    )
    assert cli._models(config, ["CPUExecutionProvider"]) == ("detector", "recognizer")
    assert calls[0][0].device == "cpu"
    assert calls[0][0].detector.path == original
    assert calls[0][1] == {}
    assert config.detector.path == original
