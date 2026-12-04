"""Build the portable Windows ZIP from an explicit, privacy-preserving allowlist.

Run after preparing Setup.cmd, Run.cmd, START_HERE.md and verified model weights.
No virtual environment, local camera settings, gallery, frames or logs are bundled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ARCHIVE_PREFIX = "Chokepoint-Face"
MANIFEST_NAME = "RELEASE_MANIFEST.json"
MODEL_NAMES = ("det_10g.onnx", "w600k_r50.onnx")
OPTIONAL_MODEL_NAMES = ("yolo11n.onnx", "osnet_x0_25.onnx")
OPTIONAL_MODEL_CATALOG = "models/body_manifest.json"
OPTIONAL_MODEL_CATALOGS = {
    OPTIONAL_MODEL_CATALOG: ("body", OPTIONAL_MODEL_NAMES),
    "models/edge_manifest.json": ("edge", ("scrfd_2.5g_bnkps.onnx", "w600k_mbf.onnx")),
    "models/batch_manifest.json": ("batch", ("det_10g_batch.onnx", "scrfd_2.5g_batch.onnx")),
}
REQUIRED_FILES = (
    "pyproject.toml",
    "config.example.yaml",
    "README.md",
    "START_HERE.md",
    ".gitignore",
    "requirements-cpu.lock.txt",
    "requirements-dashboard-cpu.lock.txt",
    "requirements-gpu.lock.txt",
    "Setup.cmd",
    "Run.cmd",
    "scripts/setup_windows.ps1",
    "scripts/run_windows.ps1",
    "models/manifest.json",
    "models/.gitkeep",
    "data/.gitkeep",
    "runs/.gitkeep",
    *(f"models/{name}" for name in MODEL_NAMES),
)
CHUNK_BYTES = 1024 * 1024


def _plain_path(root: Path, relative: str, *, directory: bool = False) -> Path:
    """Reject links/reparse points and paths escaping the chosen release root."""
    parts = PurePosixPath(relative).parts
    if (
        not parts
        or PurePosixPath(relative).is_absolute()
        or any(part in {".", ".."} or ":" in part or "\\" in part for part in parts)
    ):
        raise ValueError(f"Unsafe archive path: {relative}")
    current = root
    for part in parts:
        current /= part
        try:
            info = current.lstat()
        except FileNotFoundError:
            raise ValueError(f"Required release input is missing: {relative}") from None
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & getattr(
            stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400
        ):
            raise ValueError(f"Release inputs must not be links: {relative}")
    if not current.resolve().is_relative_to(root):
        raise ValueError(f"Release input escapes the project root: {relative}")
    if directory and not current.is_dir() or not directory and not current.is_file():
        raise ValueError(f"Release input has the wrong file type: {relative}")
    return current


def _release_root(root: Path) -> Path:
    root = Path(os.path.abspath(root))
    try:
        info = root.lstat()
    except FileNotFoundError:
        raise ValueError("The project root does not exist.") from None
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & getattr(
        stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400
    ):
        raise ValueError("The project root must not be a link or reparse point.")
    if not root.is_dir():
        raise ValueError("The project root must be a directory.")
    return root.resolve()


def collect_release_files(root: Path) -> list[str]:
    """Return source/model files only; never enumerate data, runs or environments."""
    root = _release_root(root)
    selected = set(REQUIRED_FILES)
    for optional in (
        "Transfer.cmd", "Run-CUDA.cmd",
        "scripts/bootstrap_downloads.json",
    ):
        if (root / optional).exists():
            _plain_path(root, optional)
            selected.add(optional)
    for relative in REQUIRED_FILES:
        _plain_path(root, relative)
    # Optional weights are named by a strict catalog, never by enumerating the
    # model directory or following arbitrary paths provided in its metadata.
    for catalog, (label, names) in OPTIONAL_MODEL_CATALOGS.items():
        selected.update(_optional_model_catalog(root, catalog, names, label))
    for folder, suffixes in (
        ("scripts", {".py", ".ps1"}),
        ("tests", {".py", ".cjs"}),
        ("docs", {".md"}),
    ):
        directory = _plain_path(root, folder, directory=True)
        for candidate in directory.iterdir():
            if candidate.suffix.lower() in suffixes and "tensorrt" not in candidate.name.lower():
                relative = candidate.relative_to(root).as_posix()
                _plain_path(root, relative)
                selected.add(relative)

    package = _plain_path(root, "src/chokepoint", directory=True)
    for directory, folders, filenames in os.walk(package, followlinks=False):
        folders[:] = [
            name for name in folders if name != "__pycache__" and not name.endswith(".egg-info")
        ]
        for name in folders:
            _plain_path(root, (Path(directory) / name).relative_to(root).as_posix(), directory=True)
        for name in filenames:
            candidate = Path(directory) / name
            relative = candidate.relative_to(root).as_posix()
            package_relative = candidate.relative_to(package)
            is_web = package_relative.parts[0] == "web" and candidate.suffix.lower() in {
                ".html",
                ".css",
                ".js",
            }
            if candidate.suffix.lower() == ".py" or is_web:
                _plain_path(root, relative)
                selected.add(relative)
    if not any(name.startswith("src/chokepoint/") and name.endswith(".py") for name in selected):
        raise ValueError("The release must contain the Python application sources.")
    return sorted(selected)


def _digest_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _optional_model_catalog(
    root: Path, catalog: str, names: tuple[str, ...], label: str
) -> dict[str, tuple[int, str]]:
    """Read an optional model catalog using its explicit filename allowlist.

    Include the catalog's exact parsed bytes in the returned checksums so a
    concurrent change cannot make the packaged catalog disagree with weights.
    A catalog is optional; if provided, every listed weight is mandatory.
    """
    try:
        (root / catalog).lstat()
    except FileNotFoundError:
        return {}
    path = _plain_path(root, catalog)
    try:
        raw = path.read_bytes()
        manifest = json.loads(raw.decode("utf-8-sig"))
        entries = manifest["models"]
    except (OSError, ValueError, TypeError, KeyError):
        raise ValueError(f"{catalog} is not a valid {label} model checksum catalog.") from None
    if not isinstance(entries, list) or not 1 <= len(entries) <= len(names):
        raise ValueError(
            f"The {label} model checksum catalog must describe one or two known models."
        )
    expected = {
        catalog: (len(raw), hashlib.sha256(raw).hexdigest()),
    }
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"The {label} model checksum catalog contains an invalid entry.")
        name, size, digest = entry.get("filename"), entry.get("bytes"), entry.get("sha256")
        if (
            name not in names
            or f"models/{name}" in expected
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size <= 0
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-fA-F]{64}", digest)
        ):
            raise ValueError(f"The {label} model checksum catalog contains an invalid entry.")
        relative = f"models/{name}"
        _plain_path(root, relative)
        expected[relative] = (size, digest.lower())
    return expected


def validate_model_checksums(root: Path) -> dict[str, tuple[int, str]]:
    root = _release_root(root)
    manifest_path = _plain_path(root, "models/manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        entries = manifest["models"]
    except (OSError, ValueError, TypeError, KeyError):
        raise ValueError("models/manifest.json is not a valid model checksum catalog.") from None
    if not isinstance(entries, list) or len(entries) != len(MODEL_NAMES):
        raise ValueError("The model checksum catalog must describe the two bundled models.")
    expected = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("The model checksum catalog contains an invalid entry.")
        name, size, digest = entry.get("filename"), entry.get("bytes"), entry.get("sha256")
        if (
            name not in MODEL_NAMES
            or f"models/{name}" in expected
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size <= 0
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-fA-F]{64}", digest)
        ):
            raise ValueError("The model checksum catalog contains an invalid entry.")
        relative = f"models/{name}"
        checksum = (size, digest.lower())
        if _digest_file(_plain_path(root, relative)) != checksum:
            raise ValueError(f"Model checksum verification failed: {relative}")
        expected[relative] = checksum
    for catalog, (label, names) in OPTIONAL_MODEL_CATALOGS.items():
        checksums = _optional_model_catalog(root, catalog, names, label)
        for relative, checksum in checksums.items():
            if relative != catalog and _digest_file(_plain_path(root, relative)) != checksum:
                raise ValueError(f"Model checksum verification failed: {relative}")
        expected.update(checksums)
    return expected


def build_release(root: Path, output: Path | None = None) -> dict:
    root = _release_root(root)
    files = collect_release_files(root)
    model_checksums = validate_model_checksums(root)
    optional_paths = set(OPTIONAL_MODEL_CATALOGS)
    optional_paths.update(
        f"models/{name}" for _, names in OPTIONAL_MODEL_CATALOGS.values() for name in names
    )
    if (set(files) & optional_paths) != (set(model_checksums) & optional_paths):
        raise ValueError("An optional model catalog changed while collecting release inputs.")
    output = Path(output) if output is not None else Path("dist/Chokepoint-Face-Windows.zip")
    if not output.is_absolute():
        output = root / output
    output = output.resolve()
    if output in {_plain_path(root, relative) for relative in files}:
        raise ValueError("The output archive must not replace a release input.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        handle, temporary_name = tempfile.mkstemp(
            prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
        )
        os.close(handle)
        temporary = Path(temporary_name)
        entries = []
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True
        ) as archive:
            for relative in files:
                source = _plain_path(root, relative)
                member = f"{ARCHIVE_PREFIX}/{relative}"
                digest = hashlib.sha256()
                size = 0
                with (
                    source.open("rb") as incoming,
                    archive.open(member, "w", force_zip64=True) as out,
                ):
                    while chunk := incoming.read(CHUNK_BYTES):
                        out.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
                checksum = (size, digest.hexdigest())
                if relative in model_checksums and checksum != model_checksums[relative]:
                    raise ValueError(f"Model changed while packaging: {relative}")
                entries.append({"path": member, "bytes": size, "sha256": checksum[1]})
            manifest = {
                "format": 1,
                "archive_prefix": f"{ARCHIVE_PREFIX}/",
                "model_checksum_catalog": f"{ARCHIVE_PREFIX}/models/manifest.json",
                "note": "SHA-256 covers every archive member except this manifest itself.",
                "files": entries,
            }
            for catalog, (label, _) in OPTIONAL_MODEL_CATALOGS.items():
                if catalog in files:
                    manifest[f"{label}_model_checksum_catalog"] = f"{ARCHIVE_PREFIX}/{catalog}"
            archive.writestr(
                f"{ARCHIVE_PREFIX}/{MANIFEST_NAME}",
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            )
        size, digest = _digest_file(temporary)
        os.replace(temporary, output)
        temporary = None
        return {"output": str(output), "bytes": size, "sha256": digest, "members": len(entries) + 1}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, help="ZIP path; relative paths use --root")
    args = parser.parse_args()
    try:
        result = build_release(args.root, args.output)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Release packaging failed: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
