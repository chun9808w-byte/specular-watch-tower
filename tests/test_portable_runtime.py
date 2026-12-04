"""Portable launcher checks without installing packages or starting a server."""

import hashlib
import importlib.metadata
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from scripts import portable_runtime as portable


@pytest.fixture
def bundled_root(tmp_path):
    directory = tmp_path / "portable source with spaces"
    models = directory / "models"
    models.mkdir(parents=True)
    entries = []
    for name in sorted(portable.MODEL_NAMES):
        data = f"test fixture for {name}".encode()
        (models / name).write_bytes(data)
        entries.append(
            {"filename": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        )
    (models / "manifest.json").write_text(json.dumps({"models": entries}), encoding="utf-8")
    return directory


def test_bundled_model_hashes_accept_complete_files_in_path_with_spaces(bundled_root, capsys):
    portable.verify_files(bundled_root)
    assert "checksums passed" in capsys.readouterr().out


def test_same_length_corrupted_model_is_rejected(bundled_root):
    model = bundled_root / "models" / "det_10g.onnx"
    original = model.read_bytes()
    model.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(ValueError, match="checksum mismatch.*det_10g"):
        portable.verify_files(bundled_root)


def test_missing_model_is_rejected(bundled_root):
    (bundled_root / "models" / "w600k_r50.onnx").unlink()
    with pytest.raises(ValueError, match="Missing or incomplete.*w600k"):
        portable.verify_files(bundled_root)


@pytest.mark.parametrize(
    "mode,installed,valid",
    [
        ("cpu", {"onnxruntime"}, True),
        ("gpu", {"onnxruntime-gpu"}, True),
        ("cpu", {"onnxruntime", "onnxruntime-gpu"}, False),
        ("gpu", {"onnxruntime", "onnxruntime-gpu"}, False),
        ("cpu", {"onnxruntime-gpu"}, False),
        ("gpu", {"onnxruntime"}, False),
        ("cpu", set(), False),
    ],
)
def test_exactly_one_matching_onnx_distribution_is_required(monkeypatch, mode, installed, valid):
    def version(name):
        if name in installed:
            return "test-version"
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(portable.importlib.metadata, "version", version)
    monkeypatch.setattr(
        portable.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(
            origin=str(portable.ROOT / "src/chokepoint/__init__.py"),
        ),
    )
    if valid:
        portable.verify_runtime(mode)
    else:
        with pytest.raises(ValueError, match="must not coexist"):
            portable.verify_runtime(mode)


@pytest.mark.parametrize("port", [-1, 0, 65536])
def test_invalid_port_fails_before_file_or_network_checks(monkeypatch, port):
    def forbidden():
        raise AssertionError("Invalid ports must fail before checking files or network")

    monkeypatch.setattr(portable, "verify_files", forbidden)
    monkeypatch.setattr(portable.socket, "socket", forbidden)
    with pytest.raises(ValueError, match="between 1 and 65535"):
        portable.run(port, no_browser=True)


class Probe:
    def __init__(self, connection_result):
        self.connection_result = connection_result
        self.address = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def connect_ex(self, address):
        self.address = address
        return self.connection_result


def test_occupied_port_never_launches_dashboard_or_browser(monkeypatch):
    probe = Probe(0)
    monkeypatch.setattr(portable, "verify_files", lambda: None)
    monkeypatch.setattr(portable, "verify_runtime", lambda mode: None)
    monkeypatch.setattr(portable.socket, "socket", lambda: probe)

    def forbidden(*args, **kwargs):
        raise AssertionError("An occupied port must not launch a server or browser")

    monkeypatch.setattr(portable.threading, "Thread", forbidden)
    monkeypatch.setattr(portable.webbrowser, "open", forbidden)
    with pytest.raises(ValueError, match="already in use"):
        portable.run(8765, no_browser=False)
    assert probe.address == ("127.0.0.1", 8765)


@pytest.mark.parametrize(
    "mode,device,effective",
    [("cpu", None, "cpu"), ("gpu", None, "cuda"), ("gpu", "cuda", "cuda"),
     ("gpu", "tensorrt", "cpu"), ("gpu", "cpu", "cpu")],
)
def test_foreground_launch_preserves_config_paths_with_spaces(
    monkeypatch, tmp_path, mode, device, effective
):
    root = tmp_path / "project with spaces"
    probe, calls = Probe(1), []
    cli = ModuleType("chokepoint.cli")

    def main(arguments):
        calls.append(arguments)
        return 0

    cli.main = main
    monkeypatch.setitem(sys.modules, "chokepoint.cli", cli)
    monkeypatch.setattr(portable, "ROOT", root)
    monkeypatch.setattr(portable, "verify_files", lambda: None)
    monkeypatch.setattr(portable, "verify_runtime", lambda mode: None)
    monkeypatch.setattr(portable.socket, "socket", lambda: probe)
    assert portable.run(8766, no_browser=True, mode=mode, device=device) == 0
    assert calls == [
        [
            "dashboard",
            "--config",
            str(root / "config.example.yaml"),
            "--state",
            str(root / "data/dashboard.json"),
            "--port",
            "8766",
            "--device",
            effective,
        ]
    ]


@pytest.mark.parametrize("origin_kind", ["correct", "moved", "sibling", "missing", "namespace"])
def test_editable_source_must_belong_to_current_project(monkeypatch, tmp_path, origin_kind):
    root = tmp_path / "new portable project"
    origin = root / "src/chokepoint/__init__.py"
    if origin_kind == "moved":
        origin = tmp_path / "old portable project/src/chokepoint/__init__.py"
    elif origin_kind == "sibling":
        origin = root / "src-other/chokepoint/__init__.py"
    if origin_kind not in {"missing", "namespace"}:
        origin.parent.mkdir(parents=True)
        origin.write_text('"""Source-origin test fixture."""', encoding="utf-8")
    spec = (
        None
        if origin_kind == "missing"
        else SimpleNamespace(
            origin=None if origin_kind == "namespace" else str(origin),
        )
    )

    def version(name):
        if name == "onnxruntime":
            return "test-version"
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(portable, "ROOT", root)
    monkeypatch.setattr(portable.importlib.metadata, "version", version)
    monkeypatch.setattr(portable.importlib.util, "find_spec", lambda name: spec)
    if origin_kind == "correct":
        portable.verify_runtime("cpu")
    else:
        with pytest.raises(ValueError, match="another project location"):
            portable.verify_runtime("cpu")
