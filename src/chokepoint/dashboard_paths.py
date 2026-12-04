"""Keep project-owned dashboard paths usable after moving the extracted folder."""

from pathlib import Path

from .dashboard_schema import DashboardSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_FOLDERS = {"models", "data", "runs"}
PATH_FIELDS = (
    ("detector", "path"),
    ("body", "path"),
    ("body_reid", "path"),
    ("tensorrt", "cache_path"),
    ("recognition", "path"),
    ("recognition", "gallery"),
    (None, "output"),
)
BUNDLED_DETECTORS = {"det_10g.onnx", "scrfd_2.5g_bnkps.onnx"}
BUNDLED_RECOGNIZERS = {"w600k_r50.onnx", "w600k_mbf.onnx"}


def _local_relative(path: Path, root: Path) -> Path | None:
    try:
        relative = path.relative_to(root)
    except ValueError:
        return None
    if relative.parts and relative.parts[0] in LOCAL_FOLDERS:
        return relative
    return None


def _legacy_root(settings: DashboardSettings) -> Path | None:
    """Recognize the old bundled layout, rather than guessing from one filename.

    External model paths and unrelated missing files remain unchanged. Old
    states had no root provenance, so require both known face models plus the
    gallery and output to agree on the same conventional project layout.
    """
    app = settings.app
    detector, recognizer = app.detector.path, app.recognition.path
    if (
        not detector.is_absolute()
        or not recognizer.is_absolute()
        or detector.name not in BUNDLED_DETECTORS
        or recognizer.name not in BUNDLED_RECOGNIZERS
        or detector.parent.name != "models"
        or recognizer.parent != detector.parent
    ):
        return None
    root = detector.parent.parent
    for path, folder in ((app.recognition.gallery, "data"), (app.output, "runs")):
        relative = _local_relative(path, root)
        if relative is None or relative.parts[0] != folder:
            return None
    return root


def resolve_settings_paths(
    settings: DashboardSettings, root: Path, previous_root: str | None = None
) -> DashboardSettings:
    """Resolve relative paths and migrate explicitly project-owned old paths."""
    settings = settings.model_copy(deep=True)
    root = root.resolve()
    old_root = Path(previous_root) if isinstance(previous_root, str) else None
    if old_root is None or not old_root.is_absolute():
        old_root = _legacy_root(settings)
    for section_name, key in PATH_FIELDS:
        section = getattr(settings.app, section_name) if section_name else settings.app
        path = getattr(section, key)
        if not path.is_absolute():
            path = (root / path).resolve()
        elif old_root is not None:
            relative = _local_relative(path, old_root)
            if relative is not None:
                path = (root / relative).resolve()
        setattr(section, key, path)
    return settings


def settings_for_storage(settings: DashboardSettings, root: Path) -> dict:
    """Store only bundled-folder paths relatively; preserve external locations."""
    data = settings.model_dump(mode="json")
    root = root.resolve()
    for section_name, key in PATH_FIELDS:
        section = data["app"][section_name] if section_name else data["app"]
        relative = _local_relative(Path(section[key]), root)
        if relative is not None:
            section[key] = relative.as_posix()
    return data
