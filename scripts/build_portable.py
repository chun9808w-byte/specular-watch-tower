"""Build an offline Windows CPU or CUDA ZIP from a working environment.

Run with .runtime-env/<mode>/Scripts/python.exe scripts/build_portable.py --mode <mode>.
Python and the installed runtime dependencies are bundled; no downloads occur.
Local camera settings, people, credentials and records are excluded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import sqlite3
import stat
import struct
import sys
import tempfile
import tomllib
import zipfile
from collections import deque
from contextlib import closing
from pathlib import Path, PurePosixPath

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

if __package__:
    from .package_release import ARCHIVE_PREFIX, MANIFEST_NAME, build_release
else:
    # An isolated _pth runtime deliberately omits the script directory from
    # sys.path. Load this exact sibling instead of relying on ambient paths.
    _spec = importlib.util.spec_from_file_location(
        "package_release", Path(__file__).with_name("package_release.py"),
    )
    _release = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_release)
    ARCHIVE_PREFIX = _release.ARCHIVE_PREFIX
    MANIFEST_NAME = _release.MANIFEST_NAME
    build_release = _release.build_release

RUNTIME_PREFIX = "runtime/cpu"
CHUNK_BYTES = 1024 * 1024
MSVC_DLLS = (
    "vcruntime140.dll", "vcruntime140_1.dll",
    "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll",
    "msvcp140_codecvt_ids.dll", "concrt140.dll",
)
MSVC_REQUIRED = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll")
TENSORRT_DISTRIBUTION = "tensorrt-cu12-libs"
TENSORRT_LIBRARIES = ("nvinfer_10.dll", "nvinfer_plugin_10.dll", "nvonnxparser_10.dll")


def _validate_mode(mode: str) -> str:
    if mode not in {"cpu", "gpu"}:
        raise ValueError("Choose cpu or gpu for the portable runtime mode.")
    return mode


def _plain_file(root: Path, relative: str) -> Path:
    """Only copy ordinary files rooted inside the installation we inspected."""
    parts = PurePosixPath(relative).parts
    if (
        not parts
        or PurePosixPath(relative).is_absolute()
        or any(part in {".", ".."} or ":" in part or "\\" in part for part in parts)
    ):
        raise ValueError(f"Unsafe runtime file: {relative}")
    current = root
    for part in parts:
        current /= part
        try:
            info = current.lstat()
        except FileNotFoundError:
            raise ValueError(f"Runtime file is missing: {current}") from None
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & getattr(
            stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400
        ):
            raise ValueError(f"Runtime files must not be links: {current}")
    if not current.is_file() or not current.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Runtime file is not a local regular file: {current}")
    return current


def _runtime_locations() -> tuple[Path, Path]:
    if (
        sys.platform != "win32"
        or sys.version_info[:2] != (3, 11)
        or struct.calcsize("P") != 8
        or (
            sys.prefix == sys.base_prefix
            and not Path(sys.executable).with_name("python311._pth").is_file()
        )
    ):
        raise ValueError(
            "Build with a working Windows Python 3.11 x64 CPU or GPU environment: "
            r".runtime-env\<mode>\Scripts\python.exe scripts\build_portable.py --mode <mode>"
        )
    return Path(sys.base_prefix).resolve(), Path(sys.prefix, "Lib", "site-packages").resolve()


def _dependency_closure(
    root: Path, site_packages: Path, mode: str = "cpu",
) -> list:
    """Resolve runtime extras from installed metadata, including transitive extras."""
    mode = _validate_mode(mode)
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project.get("optional-dependencies", {})
    requirements = [
        *project.get("dependencies", []),
        *extras.get(mode, []),
        *extras.get("web", []),
    ]
    installed = {}
    for distribution in metadata.distributions(path=[str(site_packages)]):
        name = canonicalize_name(distribution.metadata["Name"])
        if name in installed:
            raise ValueError(f"Duplicate installed package metadata: {name}")
        installed[name] = distribution
    expected = "onnxruntime-gpu" if mode == "gpu" else "onnxruntime"
    conflicting = "onnxruntime" if mode == "gpu" else "onnxruntime-gpu"
    if conflicting in installed or expected not in installed:
        raise ValueError(
            f"Build from a {mode.upper()} environment with only {expected}, not {conflicting}."
        )
    environment = default_environment()
    environment.update(
        python_version="3.11", sys_platform="win32", platform_system="Windows",
        platform_machine="AMD64", implementation_name="cpython",
    )
    queue = deque((Requirement(value), {""}) for value in requirements)
    selected, seen_extras = {}, {}
    while queue:
        requirement, parent_extras = queue.popleft()
        if requirement.marker and not any(
            requirement.marker.evaluate({**environment, "extra": extra})
            for extra in parent_extras
        ):
            continue
        name = canonicalize_name(requirement.name)
        distribution = installed.get(name)
        if distribution is None:
            raise ValueError(f"Runtime dependency is not installed: {requirement}")
        if requirement.url or not requirement.specifier.contains(distribution.version):
            raise ValueError(
                f"Installed {name} {distribution.version} does not satisfy {requirement}"
            )
        contexts = {"", *requirement.extras}
        previous = seen_extras.get(name, set())
        if name in selected and contexts <= previous:
            continue
        selected[name] = distribution
        contexts |= previous
        seen_extras[name] = contexts
        for value in distribution.requires or []:
            queue.append((Requirement(value), contexts))
    return [selected[name] for name in sorted(selected)]


def _dependency_files(
    site_packages: Path, distributions: list, mode: str = "cpu",
) -> dict[str, Path]:
    runtime_prefix = f"runtime/{_validate_mode(mode)}"
    files = {}
    scripts = site_packages.parent.parent / "Scripts"
    manuals = site_packages.parent.parent / "share" / "man"
    for distribution in distributions:
        # Python 3.12+ filters missing paths from Distribution.files. Validate
        # the original wheel records so damaged or escaping files cannot vanish
        # from the archive's integrity checks.
        raw_records = distribution.read_text("RECORD")
        records = (
            [row[0] for row in csv.reader(raw_records.splitlines()) if row]
            if raw_records is not None else distribution.files
        )
        if not records:
            raise ValueError(
                f"Installed package has no file records: {distribution.metadata['Name']}"
            )
        for record in records:
            relative = str(record)
            parts = PurePosixPath(relative).parts
            if not parts or ":" in relative or "\\" in relative or relative.startswith("/"):
                raise ValueError(f"Unsafe installed package record: {relative}")
            if ".." in parts:
                # Wheel console launchers embed the original interpreter path.
                # The dashboard uses python.exe -m, so these are unnecessary.
                target = (site_packages / relative).resolve()
                if target.is_relative_to(scripts.resolve()):
                    continue
                # fonttools installs its ttx manual outside site-packages.
                if target.is_relative_to(manuals.resolve()) and target.suffix in {
                    f".{number}" for number in range(1, 10)
                }:
                    continue
                raise ValueError(f"Installed package record escapes site-packages: {relative}")
            if (
                "__pycache__" in parts
                or relative.endswith((".pyc", ".pyo", ".pth"))
                or parts[-1] == "direct_url.json"
                or parts[-1].startswith("__editable__")
            ):
                continue
            source = _plain_file(site_packages, relative)
            files[f"{runtime_prefix}/Lib/site-packages/{relative}"] = source
    return files


def collect_runtime_files(
    root: Path, mode: str = "cpu", *, tensorrt_lib_dir: Path | None = None,
) -> tuple[dict[str, Path], dict]:
    mode = _validate_mode(mode)
    runtime_prefix = f"runtime/{mode}"
    if tensorrt_lib_dir is not None:
        raise ValueError("TensorRT packaging is retired; use the CPU or CUDA runtime.")
    base, site_packages = _runtime_locations()
    distributions = _dependency_closure(root, site_packages, mode)
    files = _dependency_files(site_packages, distributions, mode)
    for name in (
        "python.exe", "python3.dll", "python311.dll", "LICENSE.txt",
    ):
        files[f"{runtime_prefix}/{name}"] = _plain_file(base, name)
    embedded = (base / "python311.zip").is_file()
    if embedded:
        files[f"{runtime_prefix}/python311.zip"] = _plain_file(base, "python311.zip")
        # The official embedded distribution keeps extension modules and their
        # support libraries beside python.exe instead of in a DLLs directory.
        for path in base.iterdir():
            if path.suffix.lower() in {".pyd", ".dll"} and path.name.casefold() not in MSVC_DLLS:
                files[f"{runtime_prefix}/{path.name}"] = _plain_file(base, path.name)
    system_runtime = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32"
    # Use one installed redistributable set. Python's base directory can contain
    # older vcruntime DLLs that do not match the current System32 msvcp DLLs.
    candidates = (
        (base, system_runtime) if (base / "python311._pth").is_file() else (system_runtime, base)
    )
    msvc_root = next(
        (directory for directory in candidates if all(
            (directory / name).is_file() for name in MSVC_REQUIRED
        )),
        None,
    )
    if msvc_root is None:
        raise ValueError("Install the Microsoft Visual C++ x64 runtime before building.")
    msvc_files = []
    for name in MSVC_DLLS:
        # These are explicit redistributable filenames, not arbitrary OS DLLs.
        if (msvc_root / name).is_file():
            files[f"{runtime_prefix}/{name}"] = _plain_file(msvc_root, name)
            msvc_files.append(name)
    for folder in ("DLLs", "Lib"):
        directory = base / folder
        if not directory.is_dir():
            if embedded:
                continue
            raise ValueError(f"Python standard library directory is missing: {directory}")
        for current, folders, filenames in os.walk(directory, followlinks=False):
            folders[:] = [name for name in folders if name not in {"site-packages", "__pycache__"}]
            for name in filenames:
                if name.endswith((".pyc", ".pyo")):
                    continue
                relative = (Path(current) / name).relative_to(base).as_posix()
                files[f"{runtime_prefix}/{relative}"] = _plain_file(base, relative)
    details = {
        "python": "3.11", "platform": "Windows x64", "mode": mode,
        "device": "cuda" if mode == "gpu" else "cpu",
        "supported_devices": ["cuda", "cpu"] if mode == "gpu" else ["cpu"],
        "entry_point": f"{runtime_prefix}/python.exe",
        "msvc_runtime_files": msvc_files,
        "packages": [
            {"name": dist.metadata["Name"], "version": dist.version} for dist in distributions
        ],
    }
    return files, details


def _write_member(archive: zipfile.ZipFile, member: str, incoming) -> dict:
    digest, size = hashlib.sha256(), 0
    with archive.open(member, "w", force_zip64=True) as outgoing:
        while chunk := incoming.read(CHUNK_BYTES):
            outgoing.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    return {"path": member, "bytes": size, "sha256": digest.hexdigest()}


def _snapshot_data(root: Path, destination: Path) -> dict[str, Path]:
    """Snapshot this user's records; SQLite backup includes committed WAL data."""
    files = {}
    data = root / "data"
    if data.is_dir():
        for current, folders, filenames in os.walk(data, followlinks=False):
            folders[:] = [name for name in folders if name != "__pycache__"]
            for name in filenames:
                if name == ".gitkeep" or name == ".env" or name.endswith(("-wal", "-shm", ".tmp")):
                    continue
                relative = (Path(current) / name).relative_to(root).as_posix()
                source = _plain_file(root, relative)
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
                    # Copy by chunks so private images/galleries need not fit in RAM.
                    with source.open("rb") as incoming, target.open("wb") as outgoing:
                        for chunk in iter(lambda: incoming.read(CHUNK_BYTES), b""):
                            outgoing.write(chunk)
                files[relative] = target
    local_config = root / "config.local.yaml"
    if local_config.is_file():
        files["config.local.yaml"] = _plain_file(root, "config.local.yaml")
    return files


def build_portable(
    root: Path, output: Path | None = None, *, include_data: bool = False,
    mode: str = "cpu", tensorrt_lib_dir: Path | None = None,
) -> dict:
    import io

    root = Path(root).resolve()
    mode = _validate_mode(mode)
    runtime_prefix = f"runtime/{mode}"
    files, runtime = collect_runtime_files(root, mode, tensorrt_lib_dir=tensorrt_lib_dir)
    if output is None:
        name = "Transfer" if include_data else "Portable"
        gpu = "GPU-" if mode == "gpu" else ""
        output = Path(f"dist/Chokepoint-Face-{gpu}{name}-Windows.zip")
    else:
        output = Path(output)
    if not output.is_absolute():
        output = root / output
    output = output.resolve()
    if output.suffix.lower() != ".zip":
        raise ValueError("The portable output must be a .zip file.")
    if output in {path.resolve() for path in files.values()}:
        raise ValueError("The output must not replace a runtime input.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".portable-build-", dir=output.parent) as temporary:
        directory = Path(temporary)
        source_path = directory / "source.zip"
        build_release(root, source_path)
        if include_data:
            files.update(_snapshot_data(root, directory / "private-data"))
        assembled = directory / "portable.zip"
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
                    raise ValueError(f"Duplicate portable archive member: {member}")
                names.add(member.casefold())
                entries.append(_write_member(archive, member, incoming))

            for member in source.namelist():
                if member != manifest_name:
                    with source.open(member) as incoming:
                        write(member, incoming)
            for relative, path in sorted(files.items()):
                with path.open("rb") as incoming:
                    write(f"{ARCHIVE_PREFIX}/{relative}", incoming)
            # _pth disables registry/user/global paths and site customizations.
            # All paths are relative to the executable and survive relocation.
            search_path = b"python311.zip\n.\nLib\nDLLs\nLib/site-packages\n../../src\n"
            write(f"{ARCHIVE_PREFIX}/{runtime_prefix}/python311._pth", io.BytesIO(search_path))
            manifest["files"] = entries
            manifest["portable_runtime"] = runtime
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
        "members": len(entries) + 1, "runtime_packages": len(runtime["packages"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, help="ZIP path; relative paths use --root")
    parser.add_argument("--mode", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument(
        "--include-data", action="store_true",
        help="Include cameras, enrolled people and records for transfer; keep the ZIP private.",
    )
    args = parser.parse_args()
    try:
        result = build_portable(
            args.root, args.output, include_data=args.include_data, mode=args.mode,
        )
    except (OSError, ValueError, KeyError, sqlite3.Error, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Portable build failed: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
