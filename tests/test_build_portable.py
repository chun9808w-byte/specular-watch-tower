"""Offline bundles select runtime dependencies and remain independent of source paths."""

import hashlib
import json
import shutil
import sqlite3
import zipfile

import pytest

from scripts import build_portable as portable


def install_fixture(site, name, *, requires=(), records=(), version="1.0"):
    normalized = name.replace("-", "_")
    folder = site / f"{normalized}-{version}.dist-info"
    folder.mkdir(parents=True)
    (folder / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
        + "".join(f"Requires-Dist: {value}\n" for value in requires),
        encoding="utf-8",
    )
    (site / f"{normalized}.py").write_text(f"NAME = {name!r}\n", encoding="utf-8")
    files = [f"{normalized}.py", f"{folder.name}/METADATA", f"{folder.name}/RECORD", *records]
    (folder / "RECORD").write_text("".join(f"{value},,\n" for value in files), encoding="utf-8")
    return folder


@pytest.fixture
def working_installation(tmp_path, monkeypatch):
    root = tmp_path / "project with spaces"
    root.mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\nname = "fixture"\ndependencies = ["web-layer[http]"]\n'
        '[project.optional-dependencies]\ncpu = ["onnxruntime>=1"]\nweb = []\n',
        encoding="utf-8",
    )
    base = tmp_path / "base Python"
    base.mkdir()
    for name in (
        "python.exe", "python3.dll", "python311.dll", "vcruntime140.dll",
        "vcruntime140_1.dll", "msvcp140.dll", "LICENSE.txt", "DLLs/_socket.pyd",
        "Lib/encodings/__init__.py",
        "Lib/site-packages/private-package.py", "Lib/__pycache__/os.cpython-311.pyc",
    ):
        target = base / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f"fixture {name}".encode())
    site = tmp_path / "environment/Lib/site-packages"
    site.mkdir(parents=True)
    install_fixture(site, "onnxruntime")
    install_fixture(
        site, "web-layer",
        requires=['transport; extra == "http"', 'not-installed; sys_platform == "linux"'],
        records=["../../Scripts/web.exe", "machine.pth", "web_layer-1.0.dist-info/direct_url.json"],
    )
    (site / "machine.pth").write_text("C:/private/source\n", encoding="utf-8")
    (site / "web_layer-1.0.dist-info/direct_url.json").write_text("PRIVATE", encoding="utf-8")
    install_fixture(site, "transport", requires=["onnxruntime"])
    install_fixture(site, "pytest")
    monkeypatch.setattr(portable, "_runtime_locations", lambda: (base, site))

    def source_release(root, output):
        prefix = portable.ARCHIVE_PREFIX
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr(f"{prefix}/Run.cmd", b"@echo off\r\n")
            archive.writestr(f"{prefix}/src/chokepoint/__init__.py", b"# source\n")
            archive.writestr(f"{prefix}/data/.gitkeep", b"")
            archive.writestr(
                f"{prefix}/{portable.MANIFEST_NAME}", json.dumps({"format": 1, "files": []}),
            )

    monkeypatch.setattr(portable, "build_release", source_release)
    return root, base, site


@pytest.fixture
def gpu_installation(working_installation):
    root, base, site = working_installation
    shutil.rmtree(site / "onnxruntime-1.0.dist-info")
    (site / "onnxruntime.py").unlink()
    project = root / "pyproject.toml"
    project.write_text(
        project.read_text(encoding="utf-8")
        + 'gpu = ["onnxruntime-gpu[cuda,cudnn]>=1"]\n',
        encoding="utf-8",
    )
    install_fixture(
        site, "onnxruntime-gpu", requires=[
            'nvidia-cuda-runtime-cu12; extra == "cuda"',
            'nvidia-cudnn-cu12; extra == "cudnn"',
        ],
    )
    for name in ("nvidia-cuda-runtime-cu12", "nvidia-cudnn-cu12"):
        install_fixture(site, name)
    transport = site / "transport-1.0.dist-info/METADATA"
    transport.write_text(
        transport.read_text(encoding="utf-8").replace("onnxruntime", "onnxruntime-gpu"),
        encoding="utf-8",
    )
    library_records = [f"tensorrt_libs/{name}" for name in portable.TENSORRT_LIBRARIES]
    license_record = "tensorrt_cu12_libs-10.9.0.34.dist-info/licenses/LICENSE.txt"
    install_fixture(
        site, "tensorrt-cu12-libs", records=[*library_records, license_record],
        version="10.9.0.34",
    )
    for name in [*library_records, license_record]:
        target = site / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"synthetic TensorRT runtime or license")
    return root, base, site


def test_bundle_contains_transitive_runtime_files_and_relocatable_isolated_python(
    working_installation,
):
    root, base, site = working_installation
    (root / "data").mkdir()
    (root / "data/dashboard.json").write_text('"PRIVATE"', encoding="utf-8")
    result = portable.build_portable(root)
    with zipfile.ZipFile(result["output"]) as archive:
        names = set(archive.namelist())
        runtime = f"{portable.ARCHIVE_PREFIX}/{portable.RUNTIME_PREFIX}"
        assert f"{runtime}/python.exe" in names
        assert f"{runtime}/DLLs/_socket.pyd" in names
        assert f"{runtime}/Lib/encodings/__init__.py" in names
        assert f"{runtime}/Lib/site-packages/transport.py" in names
        assert f"{runtime}/Lib/site-packages/web_layer-1.0.dist-info/METADATA" in names
        assert not any("pytest" in name or "private-package" in name for name in names)
        assert not any("__pycache__" in name or "direct_url" in name for name in names)
        assert not any(name.endswith("machine.pth") or "/Scripts/" in name for name in names)
        assert f"{portable.ARCHIVE_PREFIX}/data/dashboard.json" not in names
        pth = archive.read(f"{runtime}/python311._pth").decode()
        assert "../../src" in pth and "import site" not in pth
        assert str(base) not in pth and str(site) not in pth
        manifest_path = f"{portable.ARCHIVE_PREFIX}/{portable.MANIFEST_NAME}"
        manifest = json.loads(archive.read(manifest_path))
        assert not manifest["includes_private_data"]
        assert {entry["name"] for entry in manifest["portable_runtime"]["packages"]} == {
            "onnxruntime", "transport", "web-layer",
        }
        assert {entry["path"] for entry in manifest["files"]} == names - {manifest_path}
        for entry in manifest["files"]:
            content = archive.read(entry["path"])
            assert entry["bytes"] == len(content)
            assert entry["sha256"] == hashlib.sha256(content).hexdigest()
        assert archive.testzip() is None


def test_private_transfer_snapshots_committed_sqlite_wal_and_excludes_environment_secrets(
    working_installation,
):
    root, _, _ = working_installation
    data = root / "data"
    data.mkdir()
    (data / "dashboard.json").write_text('{"cameras": ["private camera"]}', encoding="utf-8")
    (data / ".env").write_text("SECRET=private", encoding="utf-8")
    (root / ".env").write_text("SECRET=private", encoding="utf-8")
    (root / "config.local.yaml").write_text("device: auto\n", encoding="utf-8")
    original = sqlite3.connect(data / "registry.sqlite3")
    try:
        original.execute("PRAGMA journal_mode=WAL")
        original.execute("CREATE TABLE records (name TEXT)")
        original.execute("INSERT INTO records VALUES ('person')")
        original.commit()
        result = portable.build_portable(root, include_data=True)
        assert result["output"].endswith("Chokepoint-Face-Transfer-Windows.zip")
        with zipfile.ZipFile(result["output"]) as archive:
            prefix = portable.ARCHIVE_PREFIX
            assert f"{prefix}/data/dashboard.json" in archive.namelist()
            assert f"{prefix}/config.local.yaml" in archive.namelist()
            assert not any(name.endswith((".env", "-wal", "-shm")) for name in archive.namelist())
            snapshot = root / "snapshot.sqlite3"
            snapshot.write_bytes(archive.read(f"{prefix}/data/registry.sqlite3"))
            with sqlite3.connect(snapshot) as database:
                assert database.execute("SELECT name FROM records").fetchall() == [("person",)]
    finally:
        original.close()


@pytest.mark.parametrize(
    "record", ["../../../private.txt", "C:/private.txt", "/private", "x\\private"],
)
def test_untrusted_dependency_records_cannot_escape_site_packages(working_installation, record):
    root, _, site = working_installation
    record_file = site / "onnxruntime-1.0.dist-info/RECORD"
    with record_file.open("a", encoding="utf-8") as stream:
        stream.write(f"{record},,\n")
    with pytest.raises(ValueError, match="record"):
        portable.collect_runtime_files(root)


def test_missing_recorded_runtime_file_fails_before_overwriting_previous_zip(working_installation):
    root, _, site = working_installation
    output = root / "existing.zip"
    output.write_bytes(b"previous working ZIP")
    (site / "transport.py").unlink()
    with pytest.raises(ValueError, match="missing"):
        portable.build_portable(root, output)
    assert output.read_bytes() == b"previous working ZIP"


def test_missing_transitive_dependency_has_actionable_package_name(working_installation):
    root, _, site = working_installation
    metadata_path = site / "transport-1.0.dist-info/METADATA"
    with metadata_path.open("a", encoding="utf-8") as stream:
        stream.write("Requires-Dist: missing-transport>=2\n")
    with pytest.raises(ValueError, match="not installed: missing-transport"):
        portable.collect_runtime_files(root)


def test_gpu_environment_cannot_be_mispackaged_as_cpu(working_installation):
    root, _, site = working_installation
    install_fixture(site, "onnxruntime-gpu")
    with pytest.raises(ValueError, match="CPU environment"):
        portable.collect_runtime_files(root)


@pytest.mark.parametrize("include_data", [False, True])
def test_gpu_bundle_includes_cuda_cudnn_and_excludes_retired_tensorrt(
    gpu_installation, include_data,
):
    root, _, _ = gpu_installation
    result = portable.build_portable(root, mode="gpu", include_data=include_data)
    kind = "Transfer" if include_data else "Portable"
    assert result["output"].endswith(f"Chokepoint-Face-GPU-{kind}-Windows.zip")
    with zipfile.ZipFile(result["output"]) as archive:
        prefix = f"{portable.ARCHIVE_PREFIX}/runtime/gpu"
        assert f"{prefix}/python.exe" in archive.namelist()
        assert f"{prefix}/python311._pth" in archive.namelist()
        assert not any("/runtime/cpu/" in name for name in archive.namelist())
        assert not any("tensorrt" in name.lower() for name in archive.namelist())
        manifest = json.loads(archive.read(f"{portable.ARCHIVE_PREFIX}/{portable.MANIFEST_NAME}"))
        runtime = manifest["portable_runtime"]
        assert runtime["mode"] == "gpu"
        assert runtime["device"] == "cuda"
        assert runtime["supported_devices"] == ["cuda", "cpu"]
        names = {entry["name"] for entry in runtime["packages"]}
        assert {"onnxruntime-gpu", "nvidia-cuda-runtime-cu12", "nvidia-cudnn-cu12"} <= names
        assert "tensorrt-cu12-libs" not in names
        assert "onnxruntime" not in names and "pytest" not in names


def test_gpu_bundle_no_longer_requires_tensorrt(gpu_installation):
    root, _, site = gpu_installation
    shutil.rmtree(site / "tensorrt_cu12_libs-10.9.0.34.dist-info")
    files, runtime = portable.collect_runtime_files(root, "gpu")
    assert files and runtime["supported_devices"] == ["cuda", "cpu"]
    assert not any("tensorrt" in name.lower() for name in files)


def test_gpu_bundle_rejects_retired_external_sdk_option(gpu_installation):
    root, _, _ = gpu_installation
    with pytest.raises(ValueError, match="packaging is retired"):
        portable.collect_runtime_files(root, "gpu", tensorrt_lib_dir=root)


def test_gpu_bundle_rejects_cpu_onnx_distribution_conflict(gpu_installation):
    root, _, site = gpu_installation
    install_fixture(site, "onnxruntime")
    with pytest.raises(ValueError, match="GPU environment with only onnxruntime-gpu"):
        portable.collect_runtime_files(root, "gpu")


def test_cpu_bundle_rejects_tensorrt_sdk_option(working_installation):
    root, _, _ = working_installation
    with pytest.raises(ValueError, match="packaging is retired"):
        portable.collect_runtime_files(root, tensorrt_lib_dir=root)


@pytest.mark.parametrize("bundled", [False, True])
def test_msvc_dlls_come_from_one_consistent_set(working_installation, monkeypatch, bundled):
    root, base, _ = working_installation
    system_root = root.parent / "Windows"
    system_dlls = system_root / "System32"
    system_dlls.mkdir(parents=True)
    for name in portable.MSVC_DLLS:
        (system_dlls / name).write_bytes(b"new consistent system redistributable")
    monkeypatch.setenv("SystemRoot", str(system_root))
    if bundled:
        (base / "python311._pth").write_text("Lib\n", encoding="utf-8")
    files, _ = portable.collect_runtime_files(root)
    selected = {
        path.parent for name, path in files.items() if name.rsplit("/", 1)[-1] in portable.MSVC_DLLS
    }
    assert selected == {base if bundled else system_dlls}
    for name in portable.MSVC_REQUIRED:
        assert f"{portable.RUNTIME_PREFIX}/{name}" in files


def test_embedded_python_bundle_keeps_zip_and_root_extensions_without_copying_pip(
    working_installation,
):
    root, base, _ = working_installation
    shutil.rmtree(base / "DLLs")
    shutil.rmtree(base / "Lib")
    with zipfile.ZipFile(base / "python311.zip", "w") as archive:
        archive.writestr("encodings/__init__.py", b"# embedded standard library\n")
    (base / "_socket.pyd").write_bytes(b"embedded extension")
    (base / "libcrypto-3.dll").write_bytes(b"embedded support library")
    (base / "python311._pth").write_text("python311.zip\n.\n", encoding="utf-8")
    pip = base / "Lib/site-packages/pip"
    pip.mkdir(parents=True)
    (pip / "__init__.py").write_bytes(b"not an application runtime dependency")
    result = portable.build_portable(root)
    with zipfile.ZipFile(result["output"]) as archive:
        prefix = f"{portable.ARCHIVE_PREFIX}/{portable.RUNTIME_PREFIX}"
        names = archive.namelist()
        assert f"{prefix}/python311.zip" in names
        assert f"{prefix}/_socket.pyd" in names
        assert f"{prefix}/libcrypto-3.dll" in names
        assert not any("/pip/" in name or "/DLLs/" in name for name in names)
        search = archive.read(f"{prefix}/python311._pth").decode().splitlines()
        assert search == ["python311.zip", ".", "Lib", "DLLs", "Lib/site-packages", "../../src"]


def test_incomplete_bootstrap_msvc_set_uses_one_complete_system_set(
    working_installation, monkeypatch,
):
    root, base, _ = working_installation
    (base / "python311._pth").write_text("python311.zip\n.\n", encoding="utf-8")
    (base / "msvcp140.dll").unlink()
    system_root = root.parent / "Windows"
    system_dlls = system_root / "System32"
    system_dlls.mkdir(parents=True)
    for name in portable.MSVC_REQUIRED:
        (system_dlls / name).write_bytes(b"complete current redistributable")
    monkeypatch.setenv("SystemRoot", str(system_root))
    files, _ = portable.collect_runtime_files(root)
    selected = {
        path.parent for name, path in files.items() if name.rsplit("/", 1)[-1] in portable.MSVC_DLLS
    }
    assert selected == {system_dlls}


def test_rebuild_failure_preserves_previous_zip_and_removes_only_owned_temporary_directory(
    working_installation, monkeypatch,
):
    root, _, _ = working_installation
    output = root / "existing.zip"
    output.write_bytes(b"previous working ZIP")

    def refuse(source, destination):
        raise OSError("replace failed")

    monkeypatch.setattr(portable.os, "replace", refuse)
    with pytest.raises(OSError, match="replace failed"):
        portable.build_portable(root, output)
    assert output.read_bytes() == b"previous working ZIP"
    assert not list(root.glob(".portable-build-*"))
