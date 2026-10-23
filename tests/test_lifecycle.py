import queue
import threading
import unittest
from unittest.mock import MagicMock, patch

import cv2 as cv

import config
from engines.recognition_engine import (
    AIWorker,
    FrameGrabber,
    SharedResults,
    run_recognition,
)


class LifecycleTests(unittest.TestCase):
    def test_failed_camera_open_releases_backend(self):
        stop = threading.Event()
        cap = MagicMock()
        cap.isOpened.return_value = False
        with patch("config.open_camera", return_value=cap):
            grabber = FrameGrabber(config.DEFAULTS, stop)
            grabber.run()
        self.assertTrue(grabber.ready.is_set())
        self.assertTrue(grabber.failed)
        cap.release.assert_called_once()

    def test_error_is_visible_and_camera_lock_released(self):
        stop = threading.Event()
        messages = queue.Queue()
        cap = MagicMock()
        cap.isOpened.return_value = False
        with patch("database.init_db"), patch("config.open_camera", return_value=cap):
            run_recognition(stop, messages)
        self.assertIn("Could not open camera", messages.get_nowait())
        self.assertTrue(stop.is_set())
        self.assertFalse(config.CAMERA_LOCK.locked())

    def test_busy_camera_does_not_open_second_capture(self):
        stop = threading.Event()
        messages = queue.Queue()
        config.CAMERA_LOCK.acquire()
        try:
            with patch("config.open_camera") as opener:
                run_recognition(stop, messages)
            opener.assert_not_called()
            self.assertIn("busy", messages.get_nowait())
        finally:
            config.CAMERA_LOCK.release()

    def test_rtsp_honors_source_and_timeouts(self):
        with patch("cv2.VideoCapture") as capture:
            config.open_camera(
                {
                    **config.DEFAULTS,
                    "camera_type": "rtsp",
                    "camera_rtsp_url": "rtsp://test",
                }
            )
        args = capture.call_args.args
        self.assertEqual(args[0], "rtsp://test")
        self.assertEqual(args[1], cv.CAP_FFMPEG)
        self.assertIn(cv.CAP_PROP_READ_TIMEOUT_MSEC, args[2])

    def test_model_failure_surfaces_to_page_and_stops_worker(self):
        stop = threading.Event()
        messages = queue.Queue()
        worker = AIWorker(
            MagicMock(), SharedResults(), stop, "test", config.DEFAULTS, messages
        )
        with (
            patch(
                "engines.recognition_engine.FaceEngine",
                side_effect=RuntimeError("Missing model"),
            ),
            patch("traceback.print_exc"),
        ):
            worker.run()
        self.assertTrue(stop.is_set())
        self.assertIn("RuntimeError", messages.get_nowait())

    def test_latest_frame_timestamp_is_returned_atomically(self):
        grabber = FrameGrabber(config.DEFAULTS, threading.Event())
        grabber._frame = "sample"
        grabber._frame_id = 3
        grabber.stamp = 4.5
        self.assertEqual(grabber.latest(), (3, "sample", 4.5))
        self.assertEqual(grabber.wait_for_new(2), (3, "sample", 4.5))
