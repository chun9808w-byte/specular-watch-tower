"""Export the author's MSMT17-trained OSNet x0.25 in the isolated CPU tool env.

Uses pinned official Torchreid source and the author's Hugging Face weights.
No PyTorch/Torchreid dependency is needed by the resulting camera runtime.
See export_body_detector.py for tested export-tool versions.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path

SOURCE_COMMIT = "f8cd150fdf77e8d9e1ed143b7f308c2c609ded50"
SOURCE_URL = (
    "https://raw.githubusercontent.com/KaiyangZhou/deep-person-reid/"
    f"{SOURCE_COMMIT}/torchreid/models/osnet.py"
)
WEIGHT_REVISION = "a5c5cc037c24235cda3b21085b93ad77c9616224"
WEIGHT_NAME = (
    "osnet_x0_25_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_"
    "fb10_softmax_labelsmooth_flip_jitter.pth"
)
WEIGHT_URL = f"https://huggingface.co/kaiyangzhou/osnet/resolve/{WEIGHT_REVISION}/{WEIGHT_NAME}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "Chokepoint/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("models/osnet_x0_25.onnx"))
    parser.add_argument("--manifest", type=Path, default=Path("models/body_manifest.json"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        parser.error(f"Output already exists: {args.output}; use --force to replace it.")
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="chokepoint-reid-export-") as temporary:
        directory = Path(temporary)
        source, weights = directory / "osnet.py", directory / "osnet_msmt17.pth"
        download(SOURCE_URL, source)
        download(WEIGHT_URL, weights)
        spec = importlib.util.spec_from_file_location("chokepoint_osnet_export", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = {key.removeprefix("module."): value for key, value in state.items()}
        if "classifier.weight" not in state:
            raise RuntimeError("OSNet checkpoint has no classifier metadata; verify its source.")
        model = module.osnet_x0_25(
            num_classes=state["classifier.weight"].shape[0], pretrained=False
        )
        model.load_state_dict(state, strict=True)
        # Expose only the image argument; OSNet's optional featuremaps flag must
        # remain a Python constant, not an extra ONNX input during tracing.
        model = torch.nn.Sequential(model).eval()
        # Torchreid's eval forward returns its features before the classifier.
        pixels = torch.zeros((1, 3, 256, 128), dtype=torch.float32)
        with torch.inference_mode():
            expected = model(pixels).numpy()
        if expected.shape != (1, 512) or not np.isfinite(expected).all():
            raise RuntimeError("OSNet eval must expose one 512-D feature vector.")
        output = directory / "osnet_x0_25_msmt17.onnx"
        torch.onnx.export(
            model,
            pixels,
            str(output),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["images"],
            output_names=["embedding"],
            dynamic_axes={"images": {0: "batch"}, "embedding": {0: "batch"}},
        )
        onnx.checker.check_model(str(output))
        session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
        actual = session.run(None, {"images": pixels.numpy()})[0]
        # CPU fusion/accumulation order causes small raw-feature differences.
        # Verify both raw parity and the actual normalized matching vector.
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(
            actual / np.linalg.norm(actual),
            expected / np.linalg.norm(expected),
            rtol=2e-4,
            atol=2e-4,
        )
        manifest = (
            json.loads(args.manifest.read_text(encoding="utf-8"))
            if args.manifest.is_file()
            else {"format_version": 1}
        )
        manifest["reid"] = {
            "filename": args.output.name,
            "sha256": sha256(output),
            "bytes": output.stat().st_size,
            "source_url": SOURCE_URL,
            "source_sha256": sha256(source),
            "checkpoint_url": WEIGHT_URL,
            "checkpoint_sha256": sha256(weights),
            "checkpoint_bytes": weights.stat().st_size,
            "training": "MSMT17 combineall; official OSNet x0.25 Re-ID checkpoint",
            "tool_versions": {
                name: importlib.metadata.version(name) for name in ("torch", "onnx", "onnxruntime")
            },
            "license": "Torchreid source: MIT; consult model/dataset terms for weights",
            "license_url": "https://github.com/KaiyangZhou/deep-person-reid/blob/master/LICENSE",
            "contract": {
                "input": "float32 RGB NCHW, crop/resize256x128, /255 then ImageNet mean/std",
                "output": "[1,512] eval features; caller L2-normalizes",
                "size": [128, 256],
                "opset": 17,
            },
        }
        manifest["models"] = [manifest[key] for key in ("detector", "reid") if key in manifest]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output, args.output)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"model": str(args.output), "sha256": manifest["reid"]["sha256"]}))


if __name__ == "__main__":
    main()
