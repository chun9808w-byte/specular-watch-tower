"""Install checksum-verified lightweight face models without changing live settings.

Downloads only official InsightFace release archives and copies the two selected
ONNX members. Existing R50 enrollment embeddings cannot be used with MobileFaceNet.
No training/export framework or new runtime dependencies are required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import urllib.error
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

CATALOG_REVISION = "c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52"
CATALOG_URL = (
    "https://raw.githubusercontent.com/deepinsight/insightface/"
    f"{CATALOG_REVISION}/server/backend/insightface_server/models/packages.py"
)
ARCHIVES = {
    "buffalo_m": {
        "filename": "buffalo_m.zip",
        "url": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip",
        "asset_id": 372348396,
        "bytes": 275951529,
        "sha256": "d98264bd8f2dc75cbc2ddce2a14e636e02bb857b3051c234b737bf3b614edca9",
    },
    "buffalo_sc": {
        "filename": "buffalo_sc.zip",
        "url": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip",
        "asset_id": 102362725,
        "bytes": 14969382,
        "sha256": "57d31b56b6ffa911c8a73cfc1707c73cab76efe7f13b675a05223bf42de47c72",
    },
}
MODELS = (
    {
        "filename": "scrfd_2.5g_bnkps.onnx",
        "original_filename": "det_2.5g.onnx",
        "archive": "buffalo_m",
        "sha256": "041f73f47371333d1d17a6fee6c8ab4e6aecabefe398ff32cca4e2d5eaee0af9",
        "task": "face_detection",
        "architecture": "SCRFD-2.5GF with five keypoints",
    },
    {
        "filename": "w600k_mbf.onnx",
        "original_filename": "w600k_mbf.onnx",
        "archive": "buffalo_sc",
        "sha256": "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f",
        "task": "face_recognition",
        "architecture": "MobileFaceNet, WebFace600K, ArcFace preprocessing",
    },
)
MAX_ARCHIVE_BYTES = 400 * 1024 * 1024
MAX_MODEL_BYTES = 200 * 1024 * 1024
CHUNK_BYTES = 1024 * 1024


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matches(path: Path, expected: str) -> bool:
    if path.is_symlink():
        raise ValueError(f"Model inputs/outputs must not be links: {path.name}")
    return path.is_file() and file_sha256(path) == expected


def download_archive(spec: dict, destination: Path) -> None:
    """Download official bytes to a temporary file, then verify before replacing."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if _matches(destination, spec["sha256"]):
        return
    request = urllib.request.Request(spec["url"], headers={"User-Agent": "Chokepoint/0.1"})
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code not in (403, 404):
            raise
        # Official asset API avoids stale browser-download redirects on some networks.
        api_url = (
            "https://api.github.com/repos/deepinsight/insightface/releases/assets/"
            f"{spec['asset_id']}?download=1"
        )
        response = urllib.request.urlopen(
            urllib.request.Request(
                api_url,
                headers={"User-Agent": "Chokepoint/0.1", "Accept": "application/octet-stream"},
            ),
            timeout=60,
        )
    temporary = None
    try:
        with (
            response,
            tempfile.NamedTemporaryFile(
                dir=destination.parent, prefix=".edge-download-", delete=False
            ) as out,
        ):
            temporary = Path(out.name)
            digest, total = hashlib.sha256(), 0
            while chunk := response.read(CHUNK_BYTES):
                total += len(chunk)
                if total > MAX_ARCHIVE_BYTES:
                    raise ValueError("InsightFace model archive exceeds the size limit")
                digest.update(chunk)
                out.write(chunk)
        if total != spec["bytes"] or digest.hexdigest() != spec["sha256"]:
            raise ValueError(f"Official archive checksum/size mismatch: {spec['filename']}")
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def extract_model(archive_path: Path, spec: dict, destination: Path) -> None:
    """Select one known basename; never extract archive paths to the filesystem."""
    temporary = None
    try:
        with zipfile.ZipFile(archive_path) as archive:
            selected = []
            for item in archive.infolist():
                path = PurePosixPath(item.filename)
                if path.name != spec["original_filename"]:
                    continue
                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or "\\" in item.filename
                    or ":" in item.filename
                    or item.is_dir()
                ):
                    raise ValueError("Unsafe selected model archive member")
                selected.append(item)
            if len(selected) != 1:
                raise ValueError(f"Expected exactly one {spec['original_filename']} archive member")
            item = selected[0]
            if not 0 < item.file_size <= MAX_MODEL_BYTES:
                raise ValueError("Selected ONNX member exceeds the model size limit")
            with (
                archive.open(item) as incoming,
                tempfile.NamedTemporaryFile(
                    dir=destination.parent, prefix=".edge-model-", delete=False
                ) as out,
            ):
                temporary = Path(out.name)
                digest, total = hashlib.sha256(), 0
                while chunk := incoming.read(CHUNK_BYTES):
                    total += len(chunk)
                    if total > MAX_MODEL_BYTES:
                        raise ValueError("Selected ONNX member exceeds the model size limit")
                    digest.update(chunk)
                    out.write(chunk)
            if total != item.file_size or digest.hexdigest() != spec["sha256"]:
                raise ValueError(f"Official model checksum mismatch: {spec['original_filename']}")
            os.replace(temporary, destination)
            temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def smoke_models(output_dir: Path) -> dict:
    """Execute existing CPU adapters; a smoke check does not establish accuracy."""
    import numpy as np

    from chokepoint.models import FACE_TEMPLATE, SCRFD, ONNXRecognizer

    detector = SCRFD(output_dir / "scrfd_2.5g_bnkps.onnx", providers=["CPUExecutionProvider"])
    recognizer = ONNXRecognizer(output_dir / "w600k_mbf.onnx", providers=["CPUExecutionProvider"])
    detector.detect(np.zeros((640, 640, 3), np.uint8))
    feature = recognizer.embed(np.zeros((112, 112, 3), np.uint8), FACE_TEMPLATE)
    if feature.shape != (512,) or not np.isfinite(feature).all():
        raise ValueError("MobileFaceNet must return a finite normalized 512-D feature")
    return {
        "status": "passed",
        "providers": ["CPUExecutionProvider"],
        "detector_outputs": len(detector.session.get_outputs()),
        "embedding_dimensions": len(feature),
        "embedding_l2_norm": float(np.linalg.norm(feature)),
        "note": "Execution smoke only; not recognition accuracy or live-camera FPS.",
    }


def prepare(output_dir: Path, cache_dir: Path, *, force=False, smoke=True) -> dict:
    output_dir, cache_dir = Path(output_dir), Path(cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for spec in MODELS:
        target = output_dir / spec["filename"]
        if _matches(target, spec["sha256"]):
            continue
        if target.exists() and not force:
            raise ValueError(f"Different output already exists: {target.name}; use --force")
        source = ARCHIVES[spec["archive"]]
        archive_path = cache_dir / source["filename"]
        download_archive(source, archive_path)
        extract_model(archive_path, spec, target)
    manifest = {
        "format_version": 1,
        "checksum_catalog_url": CATALOG_URL,
        "checksum_verification": (
            "Archives and selected ONNX files match the pinned official catalog."
        ),
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "weights_terms": (
            "InsightFace non-commercial research only; model terms are separate from code."
        ),
        "weights_terms_url": "https://www.insightface.ai/",
        "sources": list(ARCHIVES.values()),
        "models": [
            {**spec, "bytes": (output_dir / spec["filename"]).stat().st_size} for spec in MODELS
        ],
        "recognition_gallery_note": (
            "MobileFaceNet requires a separate gallery and fresh enrollment. R50 embeddings are "
            "not compatible even though both exports output 512 dimensions."
        ),
    }
    if smoke:
        manifest["cpu_smoke_test"] = smoke_models(output_dir)
    manifest_path = output_dir / "edge_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=root / "models")
    parser.add_argument("--cache-dir", type=Path, default=root / "runs/edge-model-downloads")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-smoke", action="store_true")
    args = parser.parse_args()
    result = prepare(args.output_dir, args.cache_dir, force=args.force, smoke=not args.no_smoke)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
