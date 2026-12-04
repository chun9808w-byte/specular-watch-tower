"""Model acquisition verifies publisher hashes before installing any ONNX bytes."""

import hashlib
import io
import json
import zipfile

import pytest

from scripts import prepare_edge_models as edge


def sha(value):
    return hashlib.sha256(value).hexdigest()


@pytest.fixture
def selected_model():
    value = b"synthetic ONNX bytes; not executable"
    return value, {
        "filename": "scrfd_2.5g_bnkps.onnx",
        "original_filename": "det_2.5g.onnx",
        "archive": "buffalo_m",
        "sha256": sha(value),
    }


def archive(path, members):
    with zipfile.ZipFile(path, "w") as out:
        for name, value in members:
            out.writestr(name, value)


def test_extract_uses_exact_verified_model_bytes_and_alias_only(tmp_path, selected_model):
    value, spec = selected_model
    source, target = tmp_path / "archive.zip", tmp_path / spec["filename"]
    archive(source, [("buffalo_m/det_2.5g.onnx", value), ("unrelated.npz", b"private")])
    edge.extract_model(source, spec, target)
    assert target.read_bytes() == value
    assert not (tmp_path / "buffalo_m").exists()
    assert not (tmp_path / "unrelated.npz").exists()


@pytest.mark.parametrize("name", ["../det_2.5g.onnx", "/det_2.5g.onnx", "C:/det_2.5g.onnx"])
def test_selected_archive_member_cannot_traverse_paths(tmp_path, selected_model, name):
    value, spec = selected_model
    source, target = tmp_path / "archive.zip", tmp_path / spec["filename"]
    archive(source, [(name, value)])
    with pytest.raises(ValueError, match="Unsafe"):
        edge.extract_model(source, spec, target)
    assert not target.exists()


def test_duplicate_selected_model_is_rejected(tmp_path, selected_model):
    value, spec = selected_model
    source, target = tmp_path / "archive.zip", tmp_path / spec["filename"]
    archive(source, [("a/det_2.5g.onnx", value), ("b/det_2.5g.onnx", value)])
    with pytest.raises(ValueError, match="exactly one"):
        edge.extract_model(source, spec, target)
    assert not target.exists()


def test_model_hash_mismatch_preserves_existing_file_and_removes_temporary(
    tmp_path, selected_model
):
    _, spec = selected_model
    source, target = tmp_path / "archive.zip", tmp_path / spec["filename"]
    target.write_bytes(b"previous model")
    archive(source, [("det_2.5g.onnx", b"tampered model")])
    with pytest.raises(ValueError, match="checksum"):
        edge.extract_model(source, spec, target)
    assert target.read_bytes() == b"previous model"
    assert not list(tmp_path.glob(".edge-model-*"))


def test_model_size_limit_is_checked_before_copy(tmp_path, selected_model, monkeypatch):
    value, spec = selected_model
    source, target = tmp_path / "archive.zip", tmp_path / spec["filename"]
    archive(source, [("det_2.5g.onnx", value)])
    monkeypatch.setattr(edge, "MAX_MODEL_BYTES", 3)
    with pytest.raises(ValueError, match="size limit"):
        edge.extract_model(source, spec, target)
    assert not target.exists()


def test_download_hash_and_size_are_verified_before_replacing(tmp_path, monkeypatch):
    target, value = tmp_path / "archive.zip", b"verified archive bytes"
    target.write_bytes(b"existing unverified cache")
    spec = {
        "filename": target.name,
        "url": "https://example.test/a",
        "bytes": len(value),
        "sha256": sha(value),
        "asset_id": 1,
    }
    monkeypatch.setattr(edge.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(value))
    edge.download_archive(spec, target)
    assert target.read_bytes() == value
    monkeypatch.setattr(edge.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(b"bad"))
    spec["sha256"] = sha(b"different")
    with pytest.raises(ValueError, match="checksum/size"):
        edge.download_archive(spec, target)
    assert target.read_bytes() == value
    assert not list(tmp_path.glob(".edge-download-*"))


def test_oversized_download_is_bounded_and_keeps_prior_cache(tmp_path, monkeypatch):
    target = tmp_path / "archive.zip"
    target.write_bytes(b"prior")
    spec = {
        "filename": target.name,
        "url": "https://example.test/a",
        "bytes": 20,
        "sha256": sha(b"not the prior cache"),
        "asset_id": 1,
    }
    monkeypatch.setattr(edge, "MAX_ARCHIVE_BYTES", 5)
    monkeypatch.setattr(edge.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(b"oversize"))
    with pytest.raises(ValueError, match="size limit"):
        edge.download_archive(spec, target)
    assert target.read_bytes() == b"prior"


def test_existing_verified_models_skip_network_and_record_separate_gallery(tmp_path, monkeypatch):
    output = tmp_path / "models"
    output.mkdir()
    specs = []
    for name, value in (("scrfd_2.5g_bnkps.onnx", b"detector"), ("w600k_mbf.onnx", b"mbf")):
        (output / name).write_bytes(value)
        specs.append({"filename": name, "original_filename": name, "sha256": sha(value)})
    monkeypatch.setattr(edge, "MODELS", tuple(specs))
    monkeypatch.setattr(edge, "download_archive", lambda *_: pytest.fail("No download expected"))
    result = edge.prepare(output, tmp_path / "cache", smoke=False)
    catalog = json.loads((output / "edge_manifest.json").read_text())
    assert result == catalog
    assert "separate gallery" in catalog["recognition_gallery_note"]
    assert {row["filename"] for row in catalog["models"]} == {s["filename"] for s in specs}
    assert [row["bytes"] for row in catalog["models"]] == [8, 3]


def test_different_existing_model_requires_explicit_force(tmp_path, selected_model, monkeypatch):
    _, spec = selected_model
    output = tmp_path / "models"
    output.mkdir()
    target = output / spec["filename"]
    target.write_bytes(b"another model")
    monkeypatch.setattr(edge, "MODELS", (spec,))
    monkeypatch.setattr(edge, "download_archive", lambda *_: pytest.fail("No download expected"))
    with pytest.raises(ValueError, match="use --force"):
        edge.prepare(output, tmp_path / "cache", smoke=False)
    assert target.read_bytes() == b"another model"
    assert not (output / "edge_manifest.json").exists()
