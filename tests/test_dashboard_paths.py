from pathlib import Path

from chokepoint.dashboard_paths import (
    resolve_settings_paths,
    settings_for_storage,
)
from chokepoint.dashboard_schema import DashboardSettings


def bundled_settings(root):
    return resolve_settings_paths(DashboardSettings(), root)


def test_project_paths_round_trip_after_folder_move_without_original_files(tmp_path):
    old = tmp_path / "PC project"
    new = tmp_path / "Laptop project with spaces"
    settings = bundled_settings(old)
    settings.app.detector.path = old / "models/scrfd_2.5g_bnkps.onnx"
    settings.app.recognition.path = old / "models/w600k_mbf.onnx"
    settings.app.recognition.gallery = old / "data/gallery_mbf.npz"

    saved = settings_for_storage(settings, old)
    assert saved["app"]["detector"]["path"] == "models/scrfd_2.5g_bnkps.onnx"
    assert saved["app"]["recognition"]["gallery"] == "data/gallery_mbf.npz"
    restored = resolve_settings_paths(DashboardSettings.model_validate(saved), new, str(old))
    assert restored.app.detector.path == new / "models/scrfd_2.5g_bnkps.onnx"
    assert restored.app.recognition.gallery == new / "data/gallery_mbf.npz"
    assert restored.app.tensorrt.cache_path == new / "runs/tensorrt-cache"
    assert restored.app.output == new / "runs/observations.jsonl"


def test_legacy_absolute_bundled_layout_migrates_without_root_metadata(tmp_path):
    old, new = tmp_path / "PC", tmp_path / "Laptop"
    restored = resolve_settings_paths(bundled_settings(old), new)
    assert restored.app.detector.path == new / "models/scrfd_2.5g_bnkps.onnx"
    assert restored.app.recognition.path == new / "models/w600k_mbf.onnx"
    assert restored.app.recognition.gallery == new / "data/gallery_mbf.npz"
    assert restored.app.output == new / "runs/observations.jsonl"


def test_external_paths_are_preserved_when_project_moves(tmp_path):
    old, new = tmp_path / "PC", tmp_path / "Laptop"
    settings = bundled_settings(old)
    external = tmp_path / "shared external files"
    settings.app.body.path = external / "models/yolo11n.onnx"
    settings.app.recognition.gallery = external / "data/gallery.npz"
    saved = settings_for_storage(settings, old)
    assert Path(saved["app"]["body"]["path"]) == settings.app.body.path
    restored = resolve_settings_paths(DashboardSettings.model_validate(saved), new, str(old))
    assert restored.app.body.path == settings.app.body.path
    assert restored.app.recognition.gallery == settings.app.recognition.gallery


def test_legacy_root_is_not_guessed_from_one_known_model_or_unrelated_layout(tmp_path):
    old, new = tmp_path / "PC", tmp_path / "Laptop"
    settings = bundled_settings(old)
    settings.app.recognition.path = tmp_path / "external/custom.onnx"
    restored = resolve_settings_paths(settings, new)
    assert restored.app.detector.path == settings.app.detector.path
    assert restored.app.recognition.path == settings.app.recognition.path


def test_relative_paths_use_project_directory_instead_of_current_directory(tmp_path, monkeypatch):
    project, elsewhere = tmp_path / "project", tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    restored = resolve_settings_paths(DashboardSettings(), project)
    assert restored.app.detector.path == project / "models/scrfd_2.5g_bnkps.onnx"
    assert restored.app.recognition.gallery == project / "data/gallery_mbf.npz"
