"""Derive and verify native batch-preserving SCRFD graphs from verified weights.

The original heads transpose NCHW to H,W,B,C and flatten away batch. Conversion
changes all nine heads to B,H,W,C and [0,-1,C] before enabling dynamic batch.
No weights, convolutions, scores, or spatial preprocessing are changed.

Requires development-only ``onnx`` plus the existing CPU ONNX Runtime. The
dashboard runtime itself does not import ONNX graph-editing dependencies.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import tempfile
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

SOURCES = (
    (
        "det_10g.onnx",
        "det_10g_batch.onnx",
        "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    ),
    (
        "scrfd_2.5g_bnkps.onnx",
        "scrfd_2.5g_batch.onnx",
        "041f73f47371333d1d17a6fee6c8ab4e6aecabefe398ff32cca4e2d5eaee0af9",
    ),
)
SAMPLE_URL = (
    "https://raw.githubusercontent.com/deepinsight/insightface/master/"
    "python-package/insightface/data/images/t1.jpg"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert_graph(original):
    """Accept only the inspected nine-head layout; refuse unknown graph rewrites."""
    import numpy as np
    import onnx

    model = copy.deepcopy(original)
    if len(model.graph.input) != 1 or len(model.graph.output) != 9:
        raise ValueError("Only the inspected nine-output SCRFD layout can be converted")
    shape = model.graph.input[0].type.tensor_type.shape.dim
    if len(shape) != 4 or shape[0].dim_value != 1 or shape[1].dim_value != 3:
        raise ValueError("Source SCRFD must be batch-1 NCHW with three channels")
    nodes = {output: node for node in model.graph.node for output in node.output}
    initializers = {value.name: value for value in model.graph.initializer}
    reshapes, transposes, shape_values = set(), set(), {}
    for index, output in enumerate(model.graph.output):
        columns = (1, 4, 10)[index // 3]
        head = nodes.get(output.name)
        if index < 3:
            if head is None or head.op_type != "Sigmoid" or len(head.input) != 1:
                raise ValueError("SCRFD score outputs must be sigmoid heads")
            head = nodes.get(head.input[0])
        if head is None or head.op_type != "Reshape" or len(head.input) != 2:
            raise ValueError("SCRFD outputs must end in the inspected flattening reshape")
        shape_value = initializers.get(head.input[1])
        if shape_value is None or not np.array_equal(
            onnx.numpy_helper.to_array(shape_value), [-1, columns]
        ):
            raise ValueError("SCRFD head shape must be the inspected [-1,channels] initializer")
        transpose = nodes.get(head.input[0])
        if transpose is None or transpose.op_type != "Transpose":
            raise ValueError("SCRFD head must transpose its current image features")
        attrs = {attr.name: attr for attr in transpose.attribute}
        if "perm" not in attrs or list(attrs["perm"].ints) != [2, 3, 0, 1]:
            raise ValueError("SCRFD source head transpose must be H,W,B,C")
        if transpose.name in transposes or head.name in reshapes:
            raise ValueError("SCRFD outputs must have nine independent detection heads")
        transposes.add(transpose.name)
        reshapes.add(head.name)
        shape_values[shape_value.name] = columns
        attrs["perm"].ints[:] = [0, 2, 3, 1]
        output.type.tensor_type.shape.ClearField("dim")
        output.type.tensor_type.shape.dim.extend(
            [
                onnx.helper.make_tensor_value_info(
                    "_", onnx.TensorProto.FLOAT, ["batch", f"anchors_{index % 3}", columns]
                ).type.tensor_type.shape.dim[axis]
                for axis in range(3)
            ]
        )
    if len(transposes) != 9 or len(reshapes) != 9:
        raise ValueError("Every SCRFD detection head must be converted")
    for name, columns in shape_values.items():
        initializers[name].CopyFrom(
            onnx.numpy_helper.from_array(np.array([0, -1, columns], dtype=np.int64), name=name)
        )
    shape[0].ClearField("dim_value")
    shape[0].dim_param = "batch"
    # The original graphs use the same literal '?' for both spatial axes.
    # TensorRT treats equal dimension names as equal sizes, incorrectly forcing
    # rectangular inputs to be square. Use distinct semantic spatial symbols.
    for axis, name in ((2, "image_height"), (3, "image_width")):
        shape[axis].ClearField("dim_value")
        shape[axis].dim_param = name
    # Old inferred intermediate shapes refer to batch-1/H,W,B,C and must not survive.
    model.graph.ClearField("value_info")
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model, full_check=True)
    return model


def _blob(frame, size):
    import cv2
    import numpy as np

    width, height = size
    image_h, image_w = frame.shape[:2]
    scale = min(width / image_w, height / image_h)
    resized_w, resized_h = round(image_w * scale), round(image_h * scale)
    padded = np.zeros((height, width, 3), np.uint8)
    padded[:resized_h, :resized_w] = cv2.resize(frame, (resized_w, resized_h))
    return cv2.dnn.blobFromImage(padded, 1 / 128.0, size, (127.5, 127.5, 127.5), swapRB=True)


def verify_parity(source: Path, derived: Path, frames, size=(640, 640)) -> dict:
    """Compare raw heads and decoded results for batches 1..4, distinct/repeated."""
    import numpy as np
    import onnxruntime as ort

    from chokepoint import batch_models, models

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    original = ort.InferenceSession(
        str(source), sess_options=options, providers=["CPUExecutionProvider"]
    )
    converted = ort.InferenceSession(
        str(derived), sess_options=options, providers=["CPUExecutionProvider"]
    )
    single_raw = [
        original.run(None, {original.get_inputs()[0].name: _blob(f, size)}) for f in frames
    ]
    batches, largest_error = [], 0.0
    for repeated in (False, True):
        for batch_size in range(1, 5):
            indices = [0] * batch_size if repeated else list(range(batch_size))
            blob = np.concatenate([_blob(frames[index], size) for index in indices])
            batched = converted.run(None, {converted.get_inputs()[0].name: blob})
            for slot, index in enumerate(indices):
                for head, expected in zip(batched, single_raw[index], strict=True):
                    actual = head[slot]
                    if actual.shape != expected.shape:
                        raise ValueError("Converted SCRFD head lost batch/anchor boundaries")
                    largest_error = max(largest_error, float(np.max(np.abs(actual - expected))))
                    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4)
            batches.append({"batch": batch_size, "repeated": repeated, "raw_parity": "passed"})

    # Bind these adapters to the explicit two-thread CPU sessions only in this
    # isolated verifier; no live process or shared runtime configuration changes.
    old_create = models._create_session
    models._create_session = lambda path, *_args, **_kwargs: (
        original if Path(path) == source else converted
    )
    try:
        baseline = models.SCRFD(source, input_size=size, providers=["CPUExecutionProvider"])
    finally:
        models._create_session = old_create
    # SCRFD.__init__ resolves its session helper from models.py.
    models._create_session = lambda *_args, **_kwargs: converted
    try:
        batched_adapter = batch_models.BatchSCRFD(
            derived, input_size=size, providers=["CPUExecutionProvider"]
        )
    finally:
        models._create_session = old_create
    for count in range(1, 5):
        result = batched_adapter.detect_batch(frames[:count])
        for expected, actual in zip(
            [baseline.detect(f) for f in frames[:count]], result, strict=True
        ):
            if len(expected) != len(actual):
                raise ValueError("Converted SCRFD changed decoded detection count")
            for left, right in zip(expected, actual, strict=True):
                np.testing.assert_allclose(left.bbox, right.bbox, atol=0.15, rtol=2e-4)
                np.testing.assert_allclose(left.keypoints, right.keypoints, atol=0.15, rtol=2e-4)
                np.testing.assert_allclose(left.score, right.score, atol=2e-4, rtol=2e-4)
    return {
        "status": "passed",
        "input_size": list(size),
        "max_raw_absolute_error": largest_error,
        "raw_batches": batches,
        "decoded_batches_1_to_4": "passed",
        "note": "CPU numerical parity, not live FPS or recognition accuracy.",
    }


def prepare(models_dir: Path, frames, *, force=False) -> dict:
    import onnx

    records = []
    for source_name, derived_name, expected in SOURCES:
        source, destination = models_dir / source_name, models_dir / derived_name
        if sha256(source) != expected:
            raise ValueError(f"Unverified SCRFD source model: {source_name}")
        original = onnx.load(str(source))
        converted = convert_graph(original)
        temporary = None
        try:
            handle, name = tempfile.mkstemp(dir=models_dir, prefix=".scrfd-batch-", suffix=".onnx")
            os.close(handle)
            temporary = Path(name)
            onnx.save(converted, str(temporary))
            checks = [
                verify_parity(source, temporary, frames, size)
                for size in ((640, 640), (320, 320), (512, 288))
            ]
            digest = sha256(temporary)
            if destination.exists() and sha256(destination) != digest and not force:
                raise ValueError(
                    f"Different derived model already exists: {derived_name}; use --force"
                )
            os.replace(temporary, destination)
            temporary = None
            records.append(
                {
                    "filename": derived_name,
                    "bytes": destination.stat().st_size,
                    "sha256": digest,
                    "source_filename": source_name,
                    "source_sha256": expected,
                    "cpu_parity_checks": checks,
                }
            )
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    manifest = {
        "format_version": 1,
        "prepared_at_utc": datetime.now(UTC).isoformat(),
        "conversion": (
            "Nine head transposes H,W,B,C → B,H,W,C; "
            "reshape [-1,C] → [0,-1,C]; dynamic batch with distinct height/width symbols."
        ),
        "weights_changed": False,
        "batch_sizes": [1, 2, 3, 4],
        "models": records,
        "source_catalogs": ["models/manifest.json", "models/edge_manifest.json"],
        "weights_terms": "Original InsightFace model terms remain applicable.",
        "weights_terms_url": "https://www.insightface.ai/",
    }
    (models_dir / "batch_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main():
    import cv2
    import numpy as np

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=root / "models")
    parser.add_argument(
        "--sample", type=Path, help="Optional local validation image; never enrolled"
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.sample:
        content = args.sample.read_bytes()
        source = "local validation image"
    else:
        content = urllib.request.urlopen(SAMPLE_URL, timeout=30).read()
        source = SAMPLE_URL
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        parser.error("Validation image could not be decoded")
    frames = [
        image,
        cv2.flip(image, 1),
        cv2.resize(image[50:, 80:], (853, 511)),
        np.zeros((360, 640, 3), np.uint8),
    ]
    manifest = prepare(args.models_dir, frames, force=args.force)
    manifest["validation_image"] = {
        "source": source,
        "sha256": hashlib.sha256(content).hexdigest(),
        "variants": "original, mirrored, cropped/resized, blank",
    }
    (args.models_dir / "batch_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
