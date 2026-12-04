"""Bounded storage and validation for dashboard video recordings."""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import BinaryIO

import cv2

MAX_VIDEO_BYTES = 2 * 1024**3
UPLOAD_CHUNK_BYTES = 1024**2
VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv",
    ".mjpeg", ".mts", ".m2ts",
}


class VideoUploadTooLarge(ValueError):
    """The recording exceeds the dashboard's storage limit."""


def _video_filename(filename: str | None) -> str:
    name = (filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    extension = Path(name).suffix.lower()
    if extension not in VIDEO_EXTENSIONS:
        raise ValueError("Choose a supported video file, such as MP4, AVI, MOV, MKV or WebM.")
    stem = name[: -len(extension)].rstrip(" .") or "recording"
    # Windows reserves these names even when they have an extension.
    if re.fullmatch(r"(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", stem):
        stem = "_" + stem
    return stem[:120] + extension


def delete_managed_video(source: str | Path, uploads_root: Path) -> bool:
    """Delete only a recording in a UUID directory directly below uploads_root.

    Returns False for unmanaged, missing or linked files. Callers should ensure
    no remaining camera references the recording before deleting it.
    """
    path = Path(source)
    root = Path(uploads_root).resolve()
    if (
        not path.is_absolute()
        or not re.fullmatch(r"[0-9a-f]{32}", path.parent.name)
        or path.parent.parent.resolve() != root
        or path.parent.resolve() != root / path.parent.name
        or path.is_symlink()
        or not path.is_file()
    ):
        return False
    path.unlink()
    try:
        path.parent.rmdir()
    except OSError:
        pass  # Another camera or an unrelated file may still use the directory.
    return True


def save_uploaded_video(stream: BinaryIO, filename: str | None, uploads_root: Path) -> Path:
    """Copy a recording in bounded chunks and require a decodable first frame."""
    name = _video_filename(filename)
    root = Path(uploads_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = root / uuid.uuid4().hex
    directory.mkdir()
    path = directory / name
    try:
        size = 0
        with path.open("xb") as output:
            while chunk := stream.read(UPLOAD_CHUNK_BYTES):
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    raise VideoUploadTooLarge("Video files must be 2 GiB or smaller.")
                output.write(chunk)
        if not size:
            raise ValueError("The selected video is empty. Choose a recorded video file.")
        capture = cv2.VideoCapture(str(path))
        try:
            ok, frame = capture.read() if capture.isOpened() else (False, None)
            if not ok or frame is None or not frame.size:
                raise ValueError(
                    "Cannot read this video. Choose a playable recording; "
                    "MP4 with H.264 or AVI with MJPEG usually works."
                )
        finally:
            capture.release()
        return path
    except BaseException:
        path.unlink(missing_ok=True)
        directory.rmdir()
        raise
