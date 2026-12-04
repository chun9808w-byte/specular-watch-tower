import pytest
from pydantic import ValidationError

from chokepoint.dashboard_schema import CameraInput, CameraRecord


@pytest.mark.parametrize(
    "source",
    [
        "rtsp://192.0.2.10/live",
        "rtsps://camera.local:322/stream",
        "http://192.0.2.10:8080/mjpeg",
        "https://camera.example/live?token=encoded%20value",
        "rtsp://user:encoded%40password@192.0.2.10:554/stream",
        "RTSP://camera.local/stream",
        "http://[2001:db8::1]:8080/stream",
        "https://camera.example:65535/stream",
    ],
)
def test_ip_stream_accepts_supported_absolute_network_urls(source):
    camera = CameraInput(name="IP stream", source_type="ip_camera", source=source)
    assert camera.source == source
    record = CameraRecord(**camera.model_dump())
    assert record.source_type == "ip_camera"


@pytest.mark.parametrize(
    "source",
    [
        "192.0.2.10",
        "//camera.local/stream",
        "file:///video.avi",
        "ftp://camera.local/live",
        "http:///stream",
        "rtsp://user:password@",
        "http://camera.local:0/live",
        "rtsp://camera.local:65536/live",
        "rtsp://camera.local:-1/live",
        "http://camera.local:not-a-port/live",
        "http://camera.local:/live",
        "http://[2001:db8::1/live",
        " rtsp://camera.local/live",
        "rtsp://camera.local/live ",
        "rtsp://camera.local/live\n",
        "http://camera.local/my stream",
        "http://camera.local/\x00stream",
        "http://camera.local/\x7fstream",
    ],
)
def test_ip_stream_rejects_invalid_or_ambiguous_urls(source):
    with pytest.raises(ValidationError, match="IP stream source must be an absolute"):
        CameraInput(name="IP stream", source_type="ip_camera", source=source)


def test_ip_stream_allows_blank_source_for_existing_camera_edit():
    camera = CameraInput(name="Renamed camera", source_type="ip_camera", source="")
    assert camera.source == ""


def test_legacy_rtsp_camera_type_remains_supported():
    camera = CameraInput(
        name="Existing camera", source_type="rtsp", source="rtsp://camera.local/live"
    )
    assert camera.source_type == "rtsp"
    with pytest.raises(ValidationError, match="RTSP source must start"):
        CameraInput(name="Legacy RTSP", source_type="rtsp", source="http://camera.local/live")
