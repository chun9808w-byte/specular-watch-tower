"""Package source, models and optional private records; download dependencies on first run.

This builder uses only the Python standard library. It does not package Python,
CUDA, cuDNN, TensorRT, virtual environments or machine-specific engine caches.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path

if __package__:
    from .package_release import ARCHIVE_PREFIX, MANIFEST_NAME, _plain_path, build_release
else:
    _spec = importlib.util.spec_from_file_location(
        "package_release", Path(__file__).with_name("package_release.py"),
    )
    _release = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_release)
    ARCHIVE_PREFIX = _release.ARCHIVE_PREFIX
    MANIFEST_NAME = _release.MANIFEST_NAME
    _plain_path = _release._plain_path
    build_release = _release.build_release

CHUNK_BYTES = 1024 * 1024
EXCLUDED_DIRECTORIES = {
    "__pycache__", ".runtime-env", ".venv", "venv", "runtime", "tensorrt-cache",
}


def _snapshot_data(root: Path, destination: Path) -> dict[str, Path]:
    """Capture committed SQLite WAL data without transferring active WAL files."""
    files = {}
    data = root / "data"
    if data.is_dir():
        _plain_path(root, "data", directory=True)
        for current, directories, filenames in os.walk(data, followlinks=False):
            directories[:] = [
                name for name in directories if name.casefold() not in EXCLUDED_DIRECTORIES
            ]
            for name in filenames:
                if (
                    name == ".gitkeep" or name.casefold() == ".env"
                    or name.lower().endswith(("-wal", "-shm", ".tmp", ".engine", ".plan"))
                ):
                    continue
                relative = (Path(current) / name).relative_to(root).as_posix()
                source = _plain_path(root, relative)
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if source.suffix.lower() in {".sqlite", ".sqlite3", ".db"}:
                    database_uri = source.as_uri() + "?mode=ro"
                    with (
                        closing(sqlite3.connect(database_uri, uri=True)) as original,
                        closing(sqlite3.connect(target)) as snapshot,
                    ):
                        original.backup(snapshot)
                else:
                    with source.open("rb") as incoming, target.open("wb") as outgoing:
                        for chunk in iter(lambda: incoming.read(CHUNK_BYTES), b""):
                            outgoing.write(chunk)
                files[relative] = target
    if (root / "config.local.yaml").is_file():
        files["config.local.yaml"] = _plain_path(root, "config.local.yaml")
    return files


def _write_member(archive: zipfile.ZipFile, member: str, incoming) -> dict:
    digest, size = hashlib.sha256(), 0
    with archive.open(member, "w", force_zip64=True) as outgoing:
        for chunk in iter(lambda: incoming.read(CHUNK_BYTES), b""):
            outgoing.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    return {"path": member, "bytes": size, "sha256": digest.hexdigest()}


def build_installer(root: Path, output: Path | None = None, *, include_data: bool = False) -> dict:
    root = Path(root).resolve()
    output = Path(output) if output is not None else Path("dist/Specula-Windows.zip")
    if not output.is_absolute():
        output = root / output
    output = output.resolve()
    if output.suffix.lower() != ".zip":
        raise ValueError("The installer output must be a .zip file.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".installer-build-", dir=output.parent) as temporary:
        directory = Path(temporary)
        source_path = directory / "source.zip"
        build_release(root, source_path)
        private_files = _snapshot_data(root, directory / "private-data") if include_data else {}
        assembled = directory / "installer.zip"
        manifest_name = f"{ARCHIVE_PREFIX}/{MANIFEST_NAME}"
        entries, names = [], set()
        with (
            zipfile.ZipFile(source_path) as source,
            zipfile.ZipFile(
                assembled, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6,
            ) as archive,
        ):
            manifest = json.loads(source.read(manifest_name))

            def write(member, incoming):
                if member.casefold() in names:
                    raise ValueError(f"Duplicate installer archive member: {member}")
                names.add(member.casefold())
                entries.append(_write_member(archive, member, incoming))

            for member in source.namelist():
                if member != manifest_name:
                    with source.open(member) as incoming:
                        write(member, incoming)
            for relative, path in sorted(private_files.items()):
                with path.open("rb") as incoming:
                    write(f"{ARCHIVE_PREFIX}/{relative}", incoming)
            manifest["files"] = entries
            manifest["dependency_install"] = "first_run"
            manifest["includes_private_data"] = include_data
            archive.writestr(manifest_name, json.dumps(manifest, indent=2) + "\n")
        digest = hashlib.sha256()
        with assembled.open("rb") as stream:
            for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
                digest.update(chunk)
        size = assembled.stat().st_size
        os.replace(assembled, output)
    return {
        "output": str(output), "bytes": size, "sha256": digest.hexdigest(),
        "members": len(entries) + 1, "includes_private_data": include_data,
        "dependency_install": "first_run",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, help="ZIP path; relative paths use --root")
    parser.add_argument(
        "--include-data", action="store_true",
        help="Include cameras, enrolled people and records; keep the resulting ZIP private.",
    )
    args = parser.parse_args()
    try:
        result = build_installer(args.root, args.output, include_data=args.include_data)
    except (OSError, ValueError, KeyError, sqlite3.Error, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Installer build failed: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
