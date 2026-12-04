import hashlib
import json
import stat
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.package_release import (
    ARCHIVE_PREFIX,
    MANIFEST_NAME,
    build_release,
    collect_release_files,
)


@pytest.fixture
def release_tree(tmp_path):
    files = {
        "pyproject.toml": b'[project]\nname="fixture"\n',
        "config.example.yaml": b"device: auto\n",
        "README.md": b"Readme\n",
        "START_HERE.md": b"Run Setup.cmd, then Run.cmd.\n",
        ".gitignore": b".venv/\ndata/*\nruns/*\n",
        "requirements-cpu.lock.txt": b"cpu-package==1\n",
        "requirements-dashboard-cpu.lock.txt": b"web-package==1\n",
        "requirements-gpu.lock.txt": b"gpu-package==1\n",
        "Setup.cmd": b"@echo off\r\n",
        "Run.cmd": b"@echo off\r\n",
        "scripts/setup_windows.ps1": b"Write-Output 'setup'\n",
        "scripts/run_windows.ps1": b"Write-Output 'run'\n",
        "scripts/package_release.py": b"# source tool\n",
        "src/chokepoint/__init__.py": b'__version__ = "fixture"\n',
        "src/chokepoint/nested/module.py": b"VALUE = 1\n",
        "src/chokepoint/web/index.html": b"<!doctype html><title>fixture</title>\n",
        "src/chokepoint/web/app.js": b"console.log('fixture');\n",
        "src/chokepoint/web/styles.css": b"body{margin:0}\n",
        "tests/test_example.py": b"def test_example(): pass\n",
        "tests/frontend_example.test.cjs": b"// fixture test\n",
        "docs/PORTABLE_SETUP.md": b"Portable setup\n",
        "models/.gitkeep": b"",
        "data/.gitkeep": b"",
        "runs/.gitkeep": b"",
        "models/det_10g.onnx": b"tiny detector fixture\x00\x01",
        "models/w600k_r50.onnx": b"tiny recognition fixture\x02\x03",
    }
    for relative, content in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    models = []
    for name in ("det_10g.onnx", "w600k_r50.onnx"):
        data = files[f"models/{name}"]
        models.append(
            {"filename": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        )
    catalog = {"source": "official-fixture", "models": models}
    (tmp_path / "models/manifest.json").write_text(json.dumps(catalog), encoding="utf-8")
    return tmp_path


def test_archive_allowlist_excludes_local_data_environments_and_machine_launchers(release_tree):
    private = b"PRIVATE_NOT_FOR_RELEASE"
    for relative in (
        ".env",
        "dashboard.json",
        "Start-Dashboard.ps1",
        "Start-GPU-Dashboard.cmd",
        "data/dashboard.json",
        "data/gallery.npz",
        "data/supervision.sqlite3",
        "data/alert_crops/person.jpg",
        "runs/live-preview.jpg",
        "runs/performance/result.json",
        "runs/performance/gpu-env/Lib/site-packages/package.py",
        "models/extra.onnx",
        "models/enrollment.json",
        "docs/dashboard-preview.png",
        ".venv/secret.py",
        "src/chokepoint/__pycache__/module.pyc",
        "src/chokepoint/generated.egg-info/data.py",
        "src/chokepoint/web/private.json",
        "tests/__pycache__/test_example.pyc",
        "scripts/__pycache__/tool.pyc",
        "scripts/saved_source.json",
    ):
        path = release_tree / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(private)
    metadata = build_release(release_tree)
    output = release_tree / "dist/Chokepoint-Face-Windows.zip"
    assert metadata["output"] == str(output)
    assert metadata["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    with zipfile.ZipFile(output) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) == metadata["members"]
        assert archive.testzip() is None
        for member in names:
            assert member.startswith(f"{ARCHIVE_PREFIX}/")
            assert ".." not in Path(member).parts
            assert "\\" not in member and ":" not in member
            assert private not in archive.read(member)
        assert {n for n in names if n.startswith(f"{ARCHIVE_PREFIX}/data/")} == {
            f"{ARCHIVE_PREFIX}/data/.gitkeep"
        }
        assert {n for n in names if n.startswith(f"{ARCHIVE_PREFIX}/runs/")} == {
            f"{ARCHIVE_PREFIX}/runs/.gitkeep"
        }
        assert {n for n in names if n.startswith(f"{ARCHIVE_PREFIX}/models/")} == {
            f"{ARCHIVE_PREFIX}/models/{name}"
            for name in (".gitkeep", "manifest.json", "det_10g.onnx", "w600k_r50.onnx")
        }
        assert f"{ARCHIVE_PREFIX}/Setup.cmd" in names
        assert f"{ARCHIVE_PREFIX}/Run.cmd" in names
        assert f"{ARCHIVE_PREFIX}/scripts/setup_windows.ps1" in names
        assert f"{ARCHIVE_PREFIX}/src/chokepoint/nested/module.py" in names
        assert f"{ARCHIVE_PREFIX}/tests/frontend_example.test.cjs" in names


def test_cuda_shortcut_survives_and_retired_tensorrt_is_not_packaged(release_tree):
    project = Path(__file__).resolve().parents[1]
    shared_files = (
        "Setup-CUDA-TensorRT.cmd", "Run-CUDA.cmd", "Run-TensorRT.cmd",
        "scripts/bootstrap_downloads.json", "requirements-tensorrt.lock.txt",
    )
    for name in shared_files:
        (release_tree / name).write_bytes((project / name).read_bytes())
    result = build_release(release_tree)
    with zipfile.ZipFile(result["output"]) as archive:
        for name in shared_files:
            if "TensorRT" in name or "tensorrt" in name:
                assert f"{ARCHIVE_PREFIX}/{name}" not in archive.namelist()
            else:
                assert archive.read(f"{ARCHIVE_PREFIX}/{name}") == (project / name).read_bytes()


def test_release_manifest_hashes_exact_bytes_of_every_other_member(release_tree):
    result = build_release(release_tree, Path("dist/checksums.zip"))
    with zipfile.ZipFile(result["output"]) as archive:
        manifest_name = f"{ARCHIVE_PREFIX}/{MANIFEST_NAME}"
        manifest = json.loads(archive.read(manifest_name))
        entries = manifest["files"]
        assert {entry["path"] for entry in entries} == set(archive.namelist()) - {manifest_name}
        for entry in entries:
            content = archive.read(entry["path"])
            assert entry["bytes"] == len(content)
            assert entry["sha256"] == hashlib.sha256(content).hexdigest()
        assert all(info.compress_type == zipfile.ZIP_DEFLATED for info in archive.infolist())


def test_corrupted_model_fails_before_replacing_archive_or_creating_temp_files(release_tree):
    output = release_tree / "dist/existing.zip"
    output.parent.mkdir()
    output.write_bytes(b"existing archive")
    (release_tree / "models/det_10g.onnx").write_bytes(b"tampered model")
    with pytest.raises(ValueError, match="Model checksum verification failed"):
        build_release(release_tree, output)
    assert output.read_bytes() == b"existing archive"
    assert list(output.parent.iterdir()) == [output]


@pytest.mark.parametrize("change", ["traversal", "duplicate", "invalid_size", "bad_digest"])
def test_untrusted_model_catalog_names_or_checksums_are_rejected(release_tree, change):
    path = release_tree / "models/manifest.json"
    catalog = json.loads(path.read_text())
    if change == "traversal":
        catalog["models"][0]["filename"] = "../data/gallery.npz"
    elif change == "duplicate":
        catalog["models"][1] = catalog["models"][0]
    elif change == "invalid_size":
        catalog["models"][0]["bytes"] = True
    else:
        catalog["models"][0]["sha256"] = "not a SHA256"
    path.write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match="invalid entry"):
        build_release(release_tree)
    assert not (release_tree / "dist").exists()


def test_missing_startup_entry_fails_with_actionable_filename(release_tree):
    (release_tree / "Setup.cmd").unlink()
    with pytest.raises(ValueError, match="missing: Setup.cmd"):
        build_release(release_tree)
    assert not (release_tree / "dist").exists()


def test_atomic_replace_failure_preserves_old_archive_and_cleans_only_own_temp(
    release_tree, monkeypatch
):
    output = release_tree / "dist/existing.zip"
    output.parent.mkdir()
    output.write_bytes(b"existing archive")
    neighbor = output.parent / ".someone-elses.tmp"
    neighbor.write_bytes(b"unrelated")

    def refuse_replace(source, destination):
        assert Path(source).parent == output.parent
        assert Path(destination) == output
        raise OSError("fixture replace failure")

    monkeypatch.setattr("scripts.package_release.os.replace", refuse_replace)
    with pytest.raises(OSError, match="fixture replace failure"):
        build_release(release_tree, output)
    assert output.read_bytes() == b"existing archive"
    assert neighbor.read_bytes() == b"unrelated"
    assert set(output.parent.iterdir()) == {output, neighbor}


def test_output_cannot_overwrite_a_source_input(release_tree):
    original = (release_tree / "README.md").read_bytes()
    with pytest.raises(ValueError, match="must not replace a release input"):
        build_release(release_tree, Path("README.md"))
    assert (release_tree / "README.md").read_bytes() == original


@pytest.mark.parametrize("relative", ["models/det_10g.onnx", "src/chokepoint", "."])
def test_windows_reparse_inputs_and_root_are_rejected(release_tree, monkeypatch, relative):
    target = (release_tree / relative).absolute()
    real_lstat = Path.lstat

    def reparse_lstat(path, *args, **kwargs):
        info = real_lstat(path, *args, **kwargs)
        if path.absolute() == target:
            return SimpleNamespace(
                st_mode=info.st_mode, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT
            )
        return info

    monkeypatch.setattr(Path, "lstat", reparse_lstat)
    with pytest.raises(ValueError, match="link|reparse"):
        collect_release_files(release_tree)


def test_source_symlink_cannot_import_an_external_file(release_tree, tmp_path):
    external = tmp_path / "outside.py"
    external.write_text("PRIVATE = 'outside'\n")
    link = release_tree / "scripts/external.py"
    try:
        link.symlink_to(external)
    except OSError:
        pytest.skip("This Windows account cannot create symbolic links")
    with pytest.raises(ValueError, match="must not be links"):
        build_release(release_tree)


def add_body_catalog(root, names=("yolo11n.onnx", "osnet_x0_25.onnx")):
    entries = []
    for name in names:
        raw = f"synthetic optional body weight {name}".encode()
        (root / "models" / name).write_bytes(raw)
        entries.append(
            {
                "filename": name,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    catalog = {"source": "official synthetic fixture", "models": entries}
    (root / "models/body_manifest.json").write_text(json.dumps(catalog), encoding="utf-8")
    return catalog


@pytest.mark.parametrize("names", [("yolo11n.onnx",), ("yolo11n.onnx", "osnet_x0_25.onnx")])
def test_cataloged_body_models_are_bundled_and_manifested_without_other_private_files(
    release_tree,
    names,
):
    add_body_catalog(release_tree, names)
    private = release_tree / "models/private_embeddings.onnx"
    private.write_bytes(b"PRIVATE_NOT_FOR_RELEASE")
    if len(names) == 1:
        # A known filename is still excluded unless its entry is in the catalog.
        (release_tree / "models/osnet_x0_25.onnx").write_bytes(b"UNCATALOGED_MODEL")
    result = build_release(release_tree)
    with zipfile.ZipFile(result["output"]) as archive:
        expected = {
            f"{ARCHIVE_PREFIX}/models/{name}"
            for name in (
                ".gitkeep",
                "manifest.json",
                "det_10g.onnx",
                "w600k_r50.onnx",
                "body_manifest.json",
                *names,
            )
        }
        assert {name for name in archive.namelist() if "/models/" in name} == expected
        manifest = json.loads(archive.read(f"{ARCHIVE_PREFIX}/{MANIFEST_NAME}"))
        assert manifest["model_checksum_catalog"] == f"{ARCHIVE_PREFIX}/models/manifest.json"
        assert manifest["body_model_checksum_catalog"] == (
            f"{ARCHIVE_PREFIX}/models/body_manifest.json"
        )
        for entry in manifest["files"]:
            raw = archive.read(entry["path"])
            assert entry["bytes"] == len(raw)
            assert entry["sha256"] == hashlib.sha256(raw).hexdigest()
            assert b"PRIVATE_NOT_FOR_RELEASE" not in raw
            assert b"UNCATALOGED_MODEL" not in raw


def test_body_weights_without_catalog_remain_excluded(release_tree):
    for name in ("yolo11n.onnx", "osnet_x0_25.onnx"):
        (release_tree / "models" / name).write_bytes(b"uncataloged private fixture")
    files = collect_release_files(release_tree)
    assert "models/body_manifest.json" not in files
    assert "models/yolo11n.onnx" not in files
    assert "models/osnet_x0_25.onnx" not in files


@pytest.mark.parametrize(
    "change",
    [
        "traversal",
        "unknown",
        "absolute",
        "duplicate",
        "invalid_size",
        "bad_digest",
        "empty",
        "not_list",
        "non_entry",
        "bad_json",
    ],
)
def test_untrusted_body_catalog_cannot_include_arbitrary_paths_or_unverified_models(
    release_tree,
    change,
):
    catalog = add_body_catalog(release_tree)
    path = release_tree / "models/body_manifest.json"
    if change == "traversal":
        catalog["models"][0]["filename"] = "../data/gallery.npz"
    elif change == "unknown":
        catalog["models"][0]["filename"] = "private.onnx"
    elif change == "absolute":
        catalog["models"][0]["filename"] = "C:/private/model.onnx"
    elif change == "duplicate":
        catalog["models"][1] = catalog["models"][0]
    elif change == "invalid_size":
        catalog["models"][0]["bytes"] = True
    elif change == "bad_digest":
        catalog["models"][0]["sha256"] = "invalid hash"
    elif change == "empty":
        catalog["models"] = []
    elif change == "not_list":
        catalog["models"] = {"filename": "yolo11n.onnx"}
    elif change == "non_entry":
        catalog["models"][0] = None
    path.write_text("not JSON" if change == "bad_json" else json.dumps(catalog), encoding="utf-8")
    with pytest.raises(ValueError, match="body model checksum catalog"):
        build_release(release_tree)
    assert not (release_tree / "dist").exists()


def test_tampered_optional_model_does_not_replace_existing_archive(release_tree):
    add_body_catalog(release_tree)
    output = release_tree / "dist/existing.zip"
    output.parent.mkdir()
    output.write_bytes(b"existing archive")
    (release_tree / "models/osnet_x0_25.onnx").write_bytes(b"tampered optional model")
    with pytest.raises(ValueError, match="Model checksum verification failed.*osnet"):
        build_release(release_tree, output)
    assert output.read_bytes() == b"existing archive"
    assert list(output.parent.iterdir()) == [output]


def test_missing_cataloged_body_model_fails_with_its_filename(release_tree):
    add_body_catalog(release_tree)
    (release_tree / "models/yolo11n.onnx").unlink()
    with pytest.raises(ValueError, match="missing: models/yolo11n.onnx"):
        build_release(release_tree)


@pytest.mark.parametrize("relative", ["models/yolo11n.onnx", "models/body_manifest.json"])
def test_optional_weights_and_catalog_reject_windows_reparse_links(
    release_tree,
    monkeypatch,
    relative,
):
    add_body_catalog(release_tree)
    target = (release_tree / relative).absolute()
    real_lstat = Path.lstat

    def reparse_lstat(path, *args, **kwargs):
        info = real_lstat(path, *args, **kwargs)
        if path.absolute() == target:
            return SimpleNamespace(
                st_mode=info.st_mode,
                st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
            )
        return info

    monkeypatch.setattr(Path, "lstat", reparse_lstat)
    with pytest.raises(ValueError, match="must not be links"):
        collect_release_files(release_tree)


def test_optional_weight_changed_after_validation_is_not_published(release_tree, monkeypatch):
    from scripts import package_release

    add_body_catalog(release_tree)
    output = release_tree / "dist/existing.zip"
    output.parent.mkdir()
    output.write_bytes(b"existing archive")
    target = release_tree / "models/yolo11n.onnx"
    real_digest = package_release._digest_file

    def mutate_after_hash(path):
        result = real_digest(path)
        if path == target:
            target.write_bytes(b"model changed after verification")
        return result

    monkeypatch.setattr(package_release, "_digest_file", mutate_after_hash)
    with pytest.raises(ValueError, match="Model changed while packaging.*yolo11n"):
        build_release(release_tree, output)
    assert output.read_bytes() == b"existing archive"
    assert list(output.parent.iterdir()) == [output]


def test_optional_catalog_changed_after_validation_is_not_published(release_tree, monkeypatch):
    from scripts import package_release

    add_body_catalog(release_tree)
    output = release_tree / "dist/existing.zip"
    output.parent.mkdir()
    output.write_bytes(b"existing archive")
    real_validate = package_release.validate_model_checksums

    def mutate_catalog_after_verification(root):
        result = real_validate(root)
        catalog_path = root / "models/body_manifest.json"
        catalog_path.write_text('{"models": []}', encoding="utf-8")
        return result

    monkeypatch.setattr(
        package_release, "validate_model_checksums", mutate_catalog_after_verification
    )
    with pytest.raises(ValueError, match="Model changed while packaging.*body_manifest"):
        build_release(release_tree, output)
    assert output.read_bytes() == b"existing archive"
    assert list(output.parent.iterdir()) == [output]


EXTRA_CATALOGS = (
    ("edge", "edge_manifest.json", ("scrfd_2.5g_bnkps.onnx", "w600k_mbf.onnx")),
    ("batch", "batch_manifest.json", ("det_10g_batch.onnx", "scrfd_2.5g_batch.onnx")),
)


def add_extra_catalog(root, filename, names):
    entries = []
    for name in names:
        data = f"verified synthetic optional model {name}".encode()
        (root / "models" / name).write_bytes(data)
        entries.append(
            {"filename": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        )
    catalog = {"models": entries, "source": "synthetic original models"}
    (root / "models" / filename).write_text(json.dumps(catalog), encoding="utf-8")
    return catalog


@pytest.mark.parametrize("label,catalog,names", EXTRA_CATALOGS)
def test_extra_optional_models_are_allowlisted_and_manifested(release_tree, label, catalog, names):
    add_body_catalog(release_tree)
    add_extra_catalog(release_tree, catalog, names)
    (release_tree / "models/PRIVATE_EMBEDDINGS.onnx").write_bytes(b"NEVER_BUNDLE_PRIVATE_DATA")
    result = build_release(release_tree)
    with zipfile.ZipFile(result["output"]) as archive:
        members = set(archive.namelist())
        assert f"{ARCHIVE_PREFIX}/models/{catalog}" in members
        assert all(f"{ARCHIVE_PREFIX}/models/{name}" in members for name in names)
        assert not any("PRIVATE" in member for member in members)
        manifest = json.loads(archive.read(f"{ARCHIVE_PREFIX}/{MANIFEST_NAME}"))
        assert manifest[f"{label}_model_checksum_catalog"] == f"{ARCHIVE_PREFIX}/models/{catalog}"
        assert manifest["body_model_checksum_catalog"].endswith("body_manifest.json")
        for entry in manifest["files"]:
            data = archive.read(entry["path"])
            assert entry["sha256"] == hashlib.sha256(data).hexdigest()
            assert entry["bytes"] == len(data)


@pytest.mark.parametrize("label,catalog,names", EXTRA_CATALOGS)
def test_uncataloged_edge_and_batch_models_remain_excluded(release_tree, label, catalog, names):
    for name in names:
        (release_tree / "models" / name).write_bytes(b"uncataloged model")
    collected = collect_release_files(release_tree)
    assert all(f"models/{name}" not in collected for name in names)
    assert f"models/{catalog}" not in collected


@pytest.mark.parametrize("label,catalog,names", EXTRA_CATALOGS)
@pytest.mark.parametrize("bad_name", ["../data/gallery.npz", "C:/private.onnx", "yolo11n.onnx"])
def test_each_optional_catalog_rejects_paths_and_models_from_other_catalogs(
    release_tree, label, catalog, names, bad_name
):
    content = add_extra_catalog(release_tree, catalog, names)
    content["models"][0]["filename"] = bad_name
    (release_tree / "models" / catalog).write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match=f"{label} model checksum catalog"):
        build_release(release_tree)
    assert not (release_tree / "dist").exists()


@pytest.mark.parametrize("label,catalog,names", EXTRA_CATALOGS)
def test_optional_edge_or_batch_tampering_preserves_existing_release(
    release_tree, label, catalog, names
):
    add_extra_catalog(release_tree, catalog, names)
    target = release_tree / "dist/existing.zip"
    target.parent.mkdir()
    target.write_bytes(b"keep existing release")
    (release_tree / "models" / names[0]).write_bytes(b"tampered bytes")
    with pytest.raises(ValueError, match="Model checksum verification failed"):
        build_release(release_tree, target)
    assert target.read_bytes() == b"keep existing release"
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize("label,catalog,names", EXTRA_CATALOGS)
def test_extra_optional_catalog_changed_after_validation_is_not_published(
    release_tree, monkeypatch, label, catalog, names
):
    from scripts import package_release

    add_extra_catalog(release_tree, catalog, names)
    target = release_tree / "dist/existing.zip"
    target.parent.mkdir()
    target.write_bytes(b"previous release")
    actual_validate = package_release.validate_model_checksums

    def mutate_catalog(root):
        result = actual_validate(root)
        (root / "models" / catalog).write_text('{"models": []}', encoding="utf-8")
        return result

    monkeypatch.setattr(package_release, "validate_model_checksums", mutate_catalog)
    with pytest.raises(ValueError, match=f"Model changed while packaging.*{catalog}"):
        build_release(release_tree, target)
    assert target.read_bytes() == b"previous release"
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize("label,catalog,names", EXTRA_CATALOGS)
@pytest.mark.parametrize("kind", ["catalog", "model"])
def test_extra_model_catalogs_and_weights_reject_reparse_points(
    release_tree, monkeypatch, label, catalog, names, kind
):
    add_extra_catalog(release_tree, catalog, names)
    target = (release_tree / "models" / (catalog if kind == "catalog" else names[0])).absolute()
    actual_lstat = Path.lstat

    def reparse_lstat(path, *args, **kwargs):
        result = actual_lstat(path, *args, **kwargs)
        if path.absolute() == target:
            return SimpleNamespace(
                st_mode=result.st_mode, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT
            )
        return result

    monkeypatch.setattr(Path, "lstat", reparse_lstat)
    with pytest.raises(ValueError, match="must not be links"):
        collect_release_files(release_tree)
