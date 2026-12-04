"""Portable setup checks and foreground local dashboard launcher."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import socket
import sys
import threading
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Use the source beside this launcher, including after moving a configured folder.
# An editable installation's .pth file may still name the previous computer.
sys.path.insert(0, str(ROOT / "src"))
MODEL_NAMES = {"det_10g.onnx", "w600k_r50.onnx"}


def verify_files(root=ROOT):
    catalog = json.loads((root / "models/manifest.json").read_text(encoding="utf-8"))
    entries = {row["filename"]: row for row in catalog["models"]}
    if set(entries) != MODEL_NAMES:
        raise ValueError("The model catalog must include the two bundled ONNX models.")
    for name in sorted(MODEL_NAMES):
        path, entry = root / "models" / name, entries[name]
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Missing or incomplete model: {name}. Extract the complete ZIP.")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"Model checksum mismatch: {name}. Extract a fresh copy.")
    print("Both bundled ONNX model checksums passed.")


def verify_runtime(mode):
    installed = set()
    for name in ("onnxruntime", "onnxruntime-gpu"):
        try:
            importlib.metadata.version(name)
            installed.add(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    expected = {"onnxruntime-gpu" if mode == "gpu" else "onnxruntime"}
    if installed != expected:
        raise ValueError(
            "CPU/GPU ONNX packages must not coexist. Use a fresh extracted folder and Setup.cmd."
        )
    spec = importlib.util.find_spec("chokepoint")
    if (
        spec is None
        or spec.origin is None
        or not Path(spec.origin).resolve().is_relative_to(ROOT / "src")
    ):
        raise ValueError(
            "This environment points to another project location. "
            "Extract a clean ZIP and rerun Setup.cmd."
        )
    print(f"Isolated {mode} runtime package check passed.")


def run(port, no_browser, mode=None, device=None):
    if not 1 <= port <= 65535:
        raise ValueError("Choose a port between 1 and 65535.")
    verify_files()
    if mode is None:
        mode = "gpu" if device == "cuda" else "cpu"
    verify_runtime(mode)
    if device == "tensorrt":
        device = "cpu"
    if mode == "cpu" and device == "cuda":
        raise ValueError(
            "CUDA requires the GPU runtime. Use Run-CUDA.cmd."
        )
    if mode == "cpu":
        print("CPU runtime selected. Saved GPU settings will use CPU on this computer.")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise ValueError(
                f"Port {port} is already in use. Run.cmd -Port 8766 selects another port."
            )
    url = f"http://127.0.0.1:{port}"
    finished = threading.Event()

    def open_when_ready():
        while not finished.wait(0.3):
            try:
                with urllib.request.urlopen(url + "/api/state", timeout=1) as response:
                    if response.status == 200:
                        webbrowser.open(url)
                        return
            except OSError:
                continue

    if not no_browser:
        threading.Thread(target=open_when_ready, daemon=True).start()
    print(f"Open {url}  |  Keep this window open. Ctrl+C stops the dashboard.")
    try:
        from chokepoint.cli import main

        arguments = [
            "dashboard",
            "--config",
            str(ROOT / "config.example.yaml"),
            "--state",
            str(ROOT / "data/dashboard.json"),
            "--port",
            str(port),
        ]
        # Saved desktop settings may request a provider unavailable on the next
        # laptop. Only an explicit GPU launch selects CUDA.
        arguments += ["--device", device or ("cuda" if mode == "gpu" else "cpu")]
        return main(arguments)
    finally:
        finished.set()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("verify-files")
    runtime = actions.add_parser("verify-runtime")
    runtime.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    launch = actions.add_parser("run")
    launch.add_argument("--port", type=int, default=8765)
    launch.add_argument("--no-browser", action="store_true")
    launch.add_argument("--mode", choices=("cpu", "gpu"))
    launch.add_argument("--device", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args(argv)
    try:
        if args.action == "verify-files":
            verify_files()
        elif args.action == "verify-runtime":
            verify_runtime(args.mode)
        else:
            return run(args.port, args.no_browser, args.mode, args.device)
        return 0
    except Exception as exc:
        print(f"Startup failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
