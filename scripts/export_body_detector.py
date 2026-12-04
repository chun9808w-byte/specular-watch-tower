"""Export the official YOLO11n checkpoint using an isolated CPU tool environment.

This is a development utility, not a camera-runtime requirement. Install the
listed export tools in a separate virtual environment; do not install PyTorch
or Ultralytics into the dashboard environment merely to run the ONNX model.

Example tested tool versions:
  torch==2.5.1+cpu torchvision==0.20.1+cpu (official PyTorch CPU index)
  ultralytics==8.3.228 onnx==1.17.0 onnxruntime==1.23.2
  numpy==1.26.4 opencv-python==4.11.0.86
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

SOURCE_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("models/yolo11n.onnx"))
    parser.add_argument("--manifest", type=Path, default=Path("models/body_manifest.json"))
    parser.add_argument("--checkpoint", type=Path, help="Already-downloaded official checkpoint")
    parser.add_argument("--force", action="store_true", help="Replace the output model")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        parser.error(f"Output already exists: {args.output}; use --force to replace it.")
    # Ultralytics can otherwise mutate its environment when export tools are missing.
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="chokepoint-body-export-") as temporary:
        os.environ["YOLO_CONFIG_DIR"] = temporary
        from ultralytics import YOLO

        checkpoint = Path(temporary) / "yolo11n.pt"
        if args.checkpoint:
            shutil.copyfile(args.checkpoint, checkpoint)
        else:
            request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "Chokepoint/0.1"})
            with (
                urllib.request.urlopen(request, timeout=60) as response,
                checkpoint.open("wb") as out,
            ):
                shutil.copyfileobj(response, out)
        checkpoint_hash = sha256(checkpoint)
        export_options = {
            "format": "onnx",
            "imgsz": 640,
            "batch": 1,
            "dynamic": True,
            "opset": 17,
            "simplify": False,
            "nms": False,
            "half": False,
            "device": "cpu",
        }
        result = Path(YOLO(str(checkpoint)).export(**export_options))
        onnx.checker.check_model(str(result))
        session = ort.InferenceSession(str(result), providers=["CPUExecutionProvider"])
        pixels = np.zeros((1, 3, 640, 640), np.float32)
        output = session.run(None, {session.get_inputs()[0].name: pixels})
        if len(output) != 1 or output[0].shape != (1, 84, 8400) or not np.isfinite(output[0]).all():
            raise RuntimeError(
                "Exported YOLO model failed the raw COCO output contract smoke check."
            )
        manifest = {
            "format_version": 1,
            "detector": {
                "filename": args.output.name,
                "sha256": sha256(result),
                "bytes": result.stat().st_size,
                "source_url": SOURCE_URL if not args.checkpoint else None,
                "checkpoint_sha256": checkpoint_hash,
                "checkpoint_bytes": checkpoint.stat().st_size,
                "export": export_options,
                "tool_versions": {
                    name: importlib.metadata.version(name)
                    for name in ("torch", "torchvision", "ultralytics", "onnx", "onnxruntime")
                },
                "license": "Ultralytics AGPL-3.0 / Enterprise; see provider terms",
                "license_url": "https://www.ultralytics.com/license",
                "contract": {
                    "input": "float32 RGB NCHW, centered 114 letterbox, /255",
                    "output": "raw [1,84,N] COCO xywh+80 probabilities; class 0 is person",
                    "default_size": [640, 640],
                    "dynamic_spatial_dimensions": True,
                },
            },
        }
        if args.manifest.is_file():
            previous = json.loads(args.manifest.read_text(encoding="utf-8"))
            if "reid" in previous:
                manifest["reid"] = previous["reid"]
        manifest["models"] = [manifest[key] for key in ("detector", "reid") if key in manifest]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(result, args.output)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"model": str(args.output), "sha256": manifest["detector"]["sha256"]}))


if __name__ == "__main__":
    main()
