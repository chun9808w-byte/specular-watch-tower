"""Prepared model choices; switching recognizers never reuses incompatible vectors."""

from pathlib import Path


def model_profiles(config, *, model_root=None, data_root=None):
    models = Path(model_root or Path.cwd() / "models").resolve()
    data = Path(data_root or config.recognition.gallery.parent).resolve()
    current_recognizer = config.recognition.path.resolve()
    profiles = []
    for key, label, detector, recognizer, gallery in (
        (
            "standard",
            "Standard · SCRFD-10G + ArcFace R50",
            "det_10g.onnx",
            "w600k_r50.onnx",
            "gallery.npz",
        ),
        ("fast-detection", "Faster detection · SCRFD-2.5G", "scrfd_2.5g_bnkps.onnx", None, None),
        (
            "edge",
            "Edge · SCRFD-2.5G + MobileFaceNet",
            "scrfd_2.5g_bnkps.onnx",
            "w600k_mbf.onnx",
            "gallery_mbf.npz",
        ),
    ):
        target = models / recognizer if recognizer else current_recognizer
        same_recognizer = target == current_recognizer
        choice = {
            "id": key,
            "label": label,
            "detector_path": str(models / detector),
            "available": (models / detector).is_file() and target.is_file(),
            "re_enrollment_required": recognizer is not None and not same_recognizer,
        }
        if recognizer is not None:
            choice.update(
                recognizer_path=str(target),
                family="arcface",
                gallery_path=str(
                    config.recognition.gallery.resolve() if same_recognizer else data / gallery
                ),
            )
        profiles.append(choice)
    return {"profiles": profiles}


def batch_detector_path(path):
    path = Path(path)
    names = {
        "det_10g.onnx": "det_10g_batch.onnx",
        "scrfd_2.5g_bnkps.onnx": "scrfd_2.5g_batch.onnx",
        "det_2.5g.onnx": "scrfd_2.5g_batch.onnx",
    }
    if path.name in {"det_10g_batch.onnx", "scrfd_2.5g_batch.onnx"}:
        result = path
    elif path.name in names:
        result = path.with_name(names[path.name])
    else:
        raise ValueError(
            "Native batching requires a prepared SCRFD batch graph; see docs/PERFORMANCE.md"
        )
    if not result.is_file():
        raise ValueError(
            "Prepared SCRFD batch weights are missing; run scripts/prepare_batch_models.py"
        )
    return result
