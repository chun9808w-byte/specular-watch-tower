import os
from types import SimpleNamespace

import pytest

import chokepoint.device as device


def test_system_cuda_preload_preserves_path_when_no_python_packages(monkeypatch):
    calls = []
    monkeypatch.setattr(device.importlib.util, "find_spec", lambda name: None)
    original = os.environ.get("PATH")
    device.prepare_cuda_runtime(SimpleNamespace(preload_dlls=lambda **kw: calls.append(kw)))
    assert calls == [{}]
    assert os.environ.get("PATH") == original


@pytest.mark.skipif(os.name != "nt", reason="Windows dependent DLL search")
def test_nvidia_bin_paths_are_process_local_and_registered_once(tmp_path, monkeypatch):
    root = tmp_path / "nvidia"
    bins = [root / "cudnn" / "bin", root / "cublas" / "bin"]
    for path in bins:
        path.mkdir(parents=True)
    monkeypatch.setattr(
        device.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(submodule_search_locations=[str(root)]),
    )
    monkeypatch.setattr(device, "_CUDA_DLL_HANDLES", {})
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    registered, preloads = [], []
    monkeypatch.setattr(device.os, "add_dll_directory", lambda path: registered.append(path))
    ort = SimpleNamespace(preload_dlls=lambda **kw: preloads.append(kw))
    device.prepare_cuda_runtime(ort)
    first_path = os.environ["PATH"]
    device.prepare_cuda_runtime(ort)
    assert os.environ["PATH"] == first_path
    assert set(registered) == {str(path.resolve()) for path in bins}
    assert preloads == [{"directory": ""}, {"directory": ""}]
    assert set(first_path.split(os.pathsep)) == {
        *(str(path.resolve()) for path in bins),
        str(tmp_path / "existing"),
    }
