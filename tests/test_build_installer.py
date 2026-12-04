"""Installer ZIPs contain models and records, with runtime downloads left to setup."""

import hashlib
import json
import sqlite3
import subprocess
import sys
import zipfile
from contextlib import closing
from pathlib import Path

import pytest

from scripts import build_installer as installer


@pytest.fixture
def source_project(tmp_path, monkeypatch):
    root = tmp_path / "source with spaces"
    root.mkdir()
    sources = {
        "Run.cmd": b"@echo off\r\n",
        "Run-CUDA.cmd": b"@echo off\r\n",
        "Run-TensorRT.cmd": b"@echo off\r\n",
        "Setup.cmd": b"@echo off\r\n",
        "scripts/setup_windows.ps1": b"# Download dependencies\n",
        "src/chokepoint/__init__.py": b"# application\n",
        "models/det_10g.onnx": b"synthetic detector",
        "models/w600k_r50.onnx": b"synthetic recognition",
        "data/.gitkeep": b"",
    }
    for relative, content in sources.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    def source_release(root, output):
        prefix = installer.ARCHIVE_PREFIX
        with zipfile.ZipFile(output, "w") as archive:
            for name, content in sources.items():
                archive.writestr(f"{prefix}/{name}", content)
            archive.writestr(
                f"{prefix}/{installer.MANIFEST_NAME}", json.dumps({"format": 1, "files": []}),
            )

    monkeypatch.setattr(installer, "build_release", source_release)
    return root


def test_clean_installer_keeps_models_and_launchers_without_machine_runtime(source_project):
    root = source_project
    for relative in (
        "runtime/gpu/python.exe", ".runtime-env/cpu/python.exe", ".env",
        "runs/tensorrt-cache/model.engine", "data/dashboard.json",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"PRIVATE MACHINE FILE")
    result = installer.build_installer(root)
    assert Path(result["output"]).name == "Specula-Windows.zip"
    with zipfile.ZipFile(result["output"]) as archive:
        names = set(archive.namelist())
        prefix = installer.ARCHIVE_PREFIX
        for name in ("Run-CUDA.cmd", "Run-TensorRT.cmd", "Setup.cmd", "models/det_10g.onnx"):
            assert f"{prefix}/{name}" in names
        assert not any("runtime" in name or "/runs/" in name for name in names)
        assert f"{prefix}/data/dashboard.json" not in names
        assert not any(b"PRIVATE MACHINE FILE" in archive.read(name) for name in names)
        manifest_name = f"{prefix}/{installer.MANIFEST_NAME}"
        manifest = json.loads(archive.read(manifest_name))
        assert manifest["dependency_install"] == "first_run"
        assert not manifest["includes_private_data"]
        assert "portable_runtime" not in manifest
        assert {entry["path"] for entry in manifest["files"]} == names - {manifest_name}
        for entry in manifest["files"]:
            content = archive.read(entry["path"])
            assert entry["bytes"] == len(content)
            assert entry["sha256"] == hashlib.sha256(content).hexdigest()
        assert archive.testzip() is None
    assert result["sha256"] == hashlib.sha256(Path(result["output"]).read_bytes()).hexdigest()


def test_private_installer_preserves_wal_records_settings_and_gallery(source_project):
    root = source_project
    for name, content in {
        "data/dashboard.json": b'{"cameras": ["private camera"]}',
        "data/gallery.npz": b"private face gallery",
        "data/.env": b"SECRET=not-in-ZIP",
        "data/runtime/gpu/python.exe": b"not-in-ZIP",
        "data/tensorrt-cache/model.engine": b"not-in-ZIP",
        "config.local.yaml": b"device: tensorrt\n",
    }.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    with closing(sqlite3.connect(root / "data/registry.sqlite3")) as original:
        original.execute("PRAGMA journal_mode=WAL")
        original.execute("CREATE TABLE records (name TEXT)")
        original.execute("INSERT INTO records VALUES ('saved person')")
        original.commit()
        result = installer.build_installer(root, include_data=True)
        with zipfile.ZipFile(result["output"]) as archive:
            prefix = installer.ARCHIVE_PREFIX
            names = archive.namelist()
            for name in ("data/dashboard.json", "data/gallery.npz", "config.local.yaml"):
                assert f"{prefix}/{name}" in names
            assert not any("/runtime/" in name or "tensorrt-cache" in name for name in names)
            assert not any(name.endswith((".env", "-wal", "-shm")) for name in names)
            snapshot = root / "snapshot.sqlite3"
            snapshot.write_bytes(archive.read(f"{prefix}/data/registry.sqlite3"))
            with closing(sqlite3.connect(snapshot)) as database:
                records = database.execute("SELECT name FROM records").fetchall()
                assert records == [("saved person",)]
            manifest = json.loads(archive.read(f"{prefix}/{installer.MANIFEST_NAME}"))
            assert manifest["includes_private_data"]
            assert any(
                entry["path"].endswith("/data/registry.sqlite3") for entry in manifest["files"]
            )


def test_builder_runs_with_site_packages_disabled():
    script = Path(installer.__file__).resolve()
    result = subprocess.run(
        [sys.executable, "-S", str(script), "--help"],
        check=False, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--include-data" in result.stdout


def test_failed_build_preserves_previous_zip_and_cleans_owned_temp_only(
    source_project, monkeypatch,
):
    root = source_project
    previous = root / "existing.zip"
    previous.write_bytes(b"working ZIP")
    neighbor = root / ".unrelated.tmp"
    neighbor.write_bytes(b"unrelated file")

    def refuse(source, destination):
        raise OSError("replace failed")

    monkeypatch.setattr(installer.os, "replace", refuse)
    with pytest.raises(OSError, match="replace failed"):
        installer.build_installer(root, previous, include_data=True)
    assert previous.read_bytes() == b"working ZIP"
    assert neighbor.read_bytes() == b"unrelated file"
    assert not list(root.glob(".installer-build-*"))
