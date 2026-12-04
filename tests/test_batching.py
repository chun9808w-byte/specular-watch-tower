"""Concurrent real-Future checks for bounded, one-call detector micro-batches."""

import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from chokepoint.batching import MicroBatchDetector, PreparedBatchDetector


class Detector:
    session = object()

    def __init__(self):
        self.calls = []

    def detect_batch(self, frames):
        self.calls.append(list(frames))
        return [[int(frame[0, 0, 0])] for frame in frames]


def frame(number):
    return np.full((8, 8, 3), number, np.uint8)


def parallel_detect(batcher, numbers):
    barrier = threading.Barrier(len(numbers))

    def detect(number):
        barrier.wait(timeout=2)
        return batcher.detect(frame(number))

    with ThreadPoolExecutor(max_workers=len(numbers)) as executor:
        futures = [executor.submit(detect, number) for number in numbers]
        return [future.result(timeout=3) for future in futures]


def wait_until(predicate):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.001)
    raise AssertionError("Batch worker did not reach the expected state")


def test_four_camera_frames_use_one_model_call_and_demultiplex_to_their_own_requests():
    model = Detector()
    with MicroBatchDetector(model, max_batch_size=4, max_wait_ms=50) as batcher:
        assert parallel_detect(batcher, [7, 31, 89, 156]) == [[7], [31], [89], [156]]
        assert len(model.calls) == 1
        assert len(model.calls[0]) == 4
        assert batcher.session is model.session
        stats = batcher.stats()
        assert stats["batches"] == 1 and stats["frames"] == 4
        assert stats["max_batch_size_seen"] == stats["last_batch_size"] == 4
        assert stats["failures"] == stats["queue_size"] == stats["pending"] == 0
    assert not batcher.stats()["worker_alive"]


def test_single_camera_flushes_partial_batch_without_waiting_for_offline_cameras():
    model = Detector()
    with MicroBatchDetector(model, max_batch_size=4, max_wait_ms=5) as batcher:
        started = time.monotonic()
        assert batcher.detect(frame(42)) == [42]
        assert time.monotonic() - started < 0.3
        assert len(model.calls) == 1 and len(model.calls[0]) == 1
        assert batcher.stats()["last_batch_size"] == 1


@pytest.mark.parametrize("wrong_length", [False, True])
def test_model_exceptions_or_wrong_result_counts_fail_every_request_without_mixing_frames(
    wrong_length,
):
    class BrokenDetector(Detector):
        def detect_batch(self, frames):
            self.calls.append(frames)
            if wrong_length:
                return [[123]]
            raise ValueError("Synthetic inference failure")

    model = BrokenDetector()
    with MicroBatchDetector(model, max_batch_size=4, max_wait_ms=50) as batcher:
        barrier = threading.Barrier(4)

        def detect(number):
            barrier.wait(timeout=2)
            with pytest.raises(RuntimeError, match="batch inference failed"):
                batcher.detect(frame(number))

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(detect, number) for number in range(4)]
            for future in futures:
                future.result(timeout=3)
        assert len(model.calls) == 1
        assert batcher.stats()["failures"] == 1
        assert batcher.stats()["pending"] == 0


class BlockingDetector(Detector):
    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def detect_batch(self, frames):
        self.entered.set()
        assert self.release.wait(3), "Test must release its synthetic inference"
        return super().detect_batch(frames)


def test_queue_pressure_counts_inflight_requests_and_rejects_extra_input_immediately():
    model = BlockingDetector()
    batcher = MicroBatchDetector(model, max_batch_size=1, max_wait_ms=0, max_pending=2)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(batcher.detect, frame(10))
            assert model.entered.wait(1)
            second = executor.submit(batcher.detect, frame(20))
            wait_until(lambda: batcher.stats()["queue_size"] == 1)
            assert batcher.stats()["pending"] == 2
            started = time.monotonic()
            with pytest.raises(RuntimeError, match="queue is full"):
                batcher.detect(frame(30))
            assert time.monotonic() - started < 0.1
            assert batcher.stats()["queue_rejections"] == 1
            model.release.set()
            assert first.result(timeout=1) == [10]
            assert second.result(timeout=1) == [20]
    finally:
        model.release.set()
        assert batcher.close()


def test_close_unblocks_queued_and_executing_callers_and_late_model_completion_is_ignored():
    model = BlockingDetector()
    batcher = MicroBatchDetector(model, max_batch_size=1, max_wait_ms=0)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(batcher.detect, frame(10))
            assert model.entered.wait(1)
            second = executor.submit(batcher.detect, frame(20))
            wait_until(lambda: batcher.stats()["queue_size"] == 1)
            assert batcher.close(timeout=0.01) is False
            for future in (first, second):
                with pytest.raises(RuntimeError, match="batching is closed"):
                    future.result(timeout=0.2)
            with pytest.raises(RuntimeError, match="batching is closed"):
                batcher.detect(frame(30))
            model.release.set()
        assert batcher.close(timeout=1)
        assert len(model.calls) == 1  # Queued frame 20 was never inferred.
        assert batcher.stats()["pending"] == batcher.stats()["queue_size"] == 0
        assert batcher.stats()["failures"] == 0
    finally:
        model.release.set()
        batcher.close()


def test_timed_out_inference_keeps_capacity_until_completion_and_cannot_poison_the_next_result():
    model = BlockingDetector()
    batcher = MicroBatchDetector(
        model, max_batch_size=1, max_wait_ms=0, max_pending=1, request_timeout_seconds=0.04
    )
    try:
        with pytest.raises(RuntimeError, match="Timed out"):
            batcher.detect(frame(10))
        assert batcher.stats()["pending"] == 1
        assert batcher.stats()["request_timeouts"] == 1
        with pytest.raises(RuntimeError, match="queue is full"):
            batcher.detect(frame(20))
        model.release.set()
        wait_until(lambda: batcher.stats()["pending"] == 0)
        assert batcher.detect(frame(30)) == [30]
        assert len(model.calls) == 2
        assert batcher.stats()["failures"] == 0
    finally:
        model.release.set()
        assert batcher.close()


def test_queued_timeout_does_not_steal_another_frames_output():
    model = BlockingDetector()
    batcher = MicroBatchDetector(
        model, max_batch_size=1, max_wait_ms=0, request_timeout_seconds=0.05
    )
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(batcher.detect, frame(11))
            assert model.entered.wait(1)
            second = executor.submit(batcher.detect, frame(22))
            for future in (first, second):
                with pytest.raises(RuntimeError, match="Timed out"):
                    future.result(timeout=1)
            model.release.set()
        wait_until(lambda: batcher.stats()["pending"] == 0)
        assert batcher.detect(frame(33)) == [33]
        assert [int(call[0][0, 0, 0]) for call in model.calls] == [11, 33]
    finally:
        model.release.set()
        assert batcher.close()


@pytest.mark.parametrize(
    "options",
    [
        {"max_batch_size": 0},
        {"max_batch_size": 5},
        {"max_batch_size": True},
        {"max_pending": 0},
        {"max_pending": 1.5},
        {"max_wait_ms": -1},
        {"max_wait_ms": float("nan")},
        {"request_timeout_seconds": 0},
        {"request_timeout_seconds": float("inf")},
    ],
)
def test_invalid_capacity_and_deadline_configuration_is_rejected_before_starting_a_worker(options):
    with pytest.raises(ValueError):
        MicroBatchDetector(Detector(), **options)


def test_serial_only_detector_is_not_silently_used_as_a_fake_batch():
    with pytest.raises(ValueError, match="detect_batch"):
        MicroBatchDetector(object())


def test_pre_cancelled_camera_does_not_enqueue_a_model_request():
    stop = threading.Event()
    stop.set()
    model = Detector()
    with MicroBatchDetector(model) as batcher:
        assert batcher.supports_stop_event
        with pytest.raises(CancelledError, match="camera stop"):
            batcher.detect(frame(1), stop_event=stop)
        assert model.calls == []
        assert batcher.stats()["pending"] == 0


def test_stop_event_cancels_a_queued_request_without_waiting_for_another_cameras_native_call():
    model = BlockingDetector()
    stop = threading.Event()
    batcher = MicroBatchDetector(model, max_batch_size=1, max_wait_ms=0)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(batcher.detect, frame(11))
            assert model.entered.wait(1)
            second = executor.submit(batcher.detect, frame(22), stop_event=stop)
            wait_until(lambda: batcher.stats()["queue_size"] == 1)
            started = time.monotonic()
            stop.set()
            with pytest.raises(CancelledError, match="camera stop"):
                second.result(timeout=0.3)
            assert time.monotonic() - started < 0.2
            assert batcher.stats()["pending"] == 1
            assert batcher.stats()["request_cancellations"] == 1
            model.release.set()
            assert first.result(timeout=1) == [11]
        assert len(model.calls) == 1
    finally:
        model.release.set()
        assert batcher.close()


def test_stop_event_unblocks_an_inflight_request_and_ignores_its_late_completion():
    model = BlockingDetector()
    stop = threading.Event()
    batcher = MicroBatchDetector(
        model, max_batch_size=1, max_wait_ms=0, max_pending=1, request_timeout_seconds=300
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            request = executor.submit(batcher.detect, frame(11), stop_event=stop)
            assert model.entered.wait(1)
            stop.set()
            with pytest.raises(CancelledError, match="camera stop"):
                request.result(timeout=0.3)
            assert batcher.stats()["pending"] == 1
            assert batcher.close(timeout=0.01) is False
            model.release.set()
        assert batcher.close(timeout=1)
        assert batcher.stats()["pending"] == 0
        assert batcher.stats()["failures"] == 0
        assert batcher.stats()["request_cancellations"] == 1
    finally:
        model.release.set()
        batcher.close()


def test_async_submission_returns_before_native_work_and_deadline_starts_at_enqueue():
    model = BlockingDetector()
    batcher = MicroBatchDetector(
        model, max_batch_size=1, max_wait_ms=0, max_pending=1, request_timeout_seconds=0.04
    )
    try:
        ticket = batcher.submit(frame(17))
        assert model.entered.wait(1) and not ticket.done()
        time.sleep(0.06)  # Waiting to call result must not reset the native-work deadline.
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="Timed out"):
            ticket.result()
        assert time.monotonic() - started < 0.03
        assert ticket.done() and ticket.elapsed_seconds >= 0.04
        assert batcher.stats()["pending"] == 1
        with pytest.raises(RuntimeError, match="Timed out"):
            ticket.result()
        assert batcher.stats()["request_timeouts"] == 1
        assert ticket.cancel() is False
        model.release.set()
        wait_until(lambda: batcher.stats()["pending"] == 0)
        assert batcher.submit(frame(29)).result() == [29]
    finally:
        model.release.set()
        assert batcher.close()


def test_native_completion_after_deadline_is_rejected_even_without_an_active_waiter():
    model = BlockingDetector()
    batcher = MicroBatchDetector(
        model, max_batch_size=1, max_wait_ms=0, request_timeout_seconds=0.04
    )
    try:
        ticket = batcher.submit(frame(17))
        assert model.entered.wait(1)
        time.sleep(0.06)
        model.release.set()
        wait_until(ticket.done)
        with pytest.raises(RuntimeError, match="Timed out"):
            ticket.result()
        assert batcher.stats()["request_timeouts"] == 1
        assert batcher.stats()["pending"] == 0
    finally:
        model.release.set()
        assert batcher.close()


def test_async_cancel_removes_queued_work_without_stealing_another_native_result():
    model = BlockingDetector()
    batcher = MicroBatchDetector(model, max_batch_size=1, max_wait_ms=0)
    try:
        first = batcher.submit(frame(11))
        assert model.entered.wait(1)
        second = batcher.submit(frame(22))
        assert second.cancel() is True
        assert second.cancel() is False and second.done()
        with pytest.raises(CancelledError):
            second.result()
        assert batcher.stats()["request_cancellations"] == 1
        assert batcher.stats()["pending"] == 1
        model.release.set()
        assert first.result() == [11]
        assert batcher.submit(frame(33)).result() == [33]
        assert [int(call[0][0, 0, 0]) for call in model.calls] == [11, 33]
    finally:
        model.release.set()
        assert batcher.close()


class SplitDetector:
    session = object()

    def __init__(self, name="model"):
        self.name = name
        self.prepared, self.finished, self.inferred = {}, {}, []

    def prepare(self, image):
        value = int(image[0, 0, 0])
        payload = {"value": value, "model": self.name}
        self.prepared[value] = {"thread": threading.get_ident(), "payload": payload}
        return payload

    def infer_prepared_batch(self, payloads):
        # This is the only method that belongs on the native batch worker.
        self.inferred.append((threading.get_ident(), list(payloads)))
        for payload in payloads:
            assert payload is self.prepared[payload["value"]]["payload"]
        return [{"value": item["value"], "model": item["model"]} for item in payloads]

    def finish(self, payload):
        assert payload["model"] == self.name
        self.finished.setdefault(payload["value"], []).append(threading.get_ident())
        return [payload["value"]]


def test_prepare_and_nms_finish_stay_on_each_camera_thread_with_one_native_batch():
    model = SplitDetector()
    with PreparedBatchDetector(model, max_batch_size=4, max_wait_ms=50) as batcher:
        assert parallel_detect(batcher, [7, 31, 89, 156]) == [[7], [31], [89], [156]]
        assert len(model.inferred) == 1 and len(model.inferred[0][1]) == 4
        native_thread = model.inferred[0][0]
        for value in [7, 31, 89, 156]:
            assert model.prepared[value]["thread"] != native_thread
            assert model.finished[value] == [model.prepared[value]["thread"]]
        assert batcher.session is model.session
        assert batcher.stats()["batches"] == 1 and batcher.stats()["pending"] == 0
    assert not batcher.stats()["worker_alive"]


def test_face_and_body_tickets_can_be_submitted_before_either_model_is_awaited():
    both_entered = threading.Barrier(2)
    body_can_finish = threading.Event()
    caller = threading.get_ident()

    class Face(SplitDetector):
        def infer_prepared_batch(self, payloads):
            both_entered.wait(1)
            return super().infer_prepared_batch(payloads)

        def finish(self, payload):
            body_can_finish.set()
            return super().finish(payload)

    class Body(SplitDetector):
        def infer_prepared_batch(self, payloads):
            both_entered.wait(1)
            assert body_can_finish.wait(1)
            return super().infer_prepared_batch(payloads)

    face_model, body_model = Face("face"), Body("body")
    with (
        PreparedBatchDetector(face_model, max_wait_ms=0) as face,
        PreparedBatchDetector(body_model, max_wait_ms=0) as body,
    ):
        face_ticket = face.submit_prepared(frame(11))
        body_ticket = body.submit_prepared(frame(22))
        assert face_ticket.result() == [11]
        assert body_ticket.result() == [22]
        assert face_model.finished[11] == body_model.finished[22] == [caller]
        assert face_model.inferred[0][0] != body_model.inferred[0][0]
        assert face_ticket.elapsed_seconds >= 0 and body_ticket.elapsed_seconds >= 0


def test_ready_prepared_ticket_can_be_cancelled_without_decoding_its_raw_output():
    model = SplitDetector()
    with PreparedBatchDetector(model, max_wait_ms=0) as batcher:
        ticket = batcher.submit_prepared(frame(11))
        wait_until(ticket.done)
        assert ticket.cancel() is True
        with pytest.raises(CancelledError):
            ticket.result()
        assert ticket.cancel() is False
        assert model.finished == {}
        assert len(model.inferred) == 1 and batcher.stats()["pending"] == 0


def test_prepared_result_decodes_once_and_reuses_the_same_completed_result():
    model = SplitDetector()
    with PreparedBatchDetector(model, max_wait_ms=0) as batcher:
        ticket = batcher.submit_prepared(frame(11))
        result = ticket.result()
        assert ticket.result() is result
        assert model.finished[11] == [threading.get_ident()]
        assert ticket.done() and ticket.cancel() is False


def test_batch_waits_and_ticket_durations_share_the_high_resolution_clock(monkeypatch):
    import chokepoint.batching as batching

    # A different epoch catches mixed clocks as well as accidental use of the
    # coarse GetTickCount64 clock supplied by monotonic() on Windows Python 3.11.
    def clock():
        return time.perf_counter() + 1_000_000

    monkeypatch.setattr(batching, "time", SimpleNamespace(perf_counter=clock))
    with MicroBatchDetector(Detector(), max_wait_ms=5) as raw:
        started = clock()
        ticket = raw.submit(frame(17))
        assert ticket.deadline >= started + raw.request_timeout_seconds
        assert ticket.result() == [17]
        assert 0 <= ticket.elapsed_seconds <= clock() - started
    with PreparedBatchDetector(SplitDetector(), max_wait_ms=5) as prepared:
        started = clock()
        ticket = prepared.submit_prepared(frame(21))
        assert ticket.result() == [21]
        assert 0 <= ticket.elapsed_seconds <= clock() - started


def test_concurrent_result_callers_share_one_cpu_finish_without_changing_native_batching():
    entered, release = threading.Event(), threading.Event()
    calls = []

    class SlowFinish(SplitDetector):
        def finish(self, payload):
            calls.append(threading.get_ident())
            entered.set()
            assert release.wait(3)
            return super().finish(payload)

    model = SlowFinish()
    with PreparedBatchDetector(model, max_wait_ms=0) as batcher:
        ticket = batcher.submit_prepared(frame(11))
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(ticket.result)
            assert entered.wait(1)
            second = executor.submit(ticket.result)
            release.set()
            assert first.result(timeout=1) is second.result(timeout=1)
        assert len(calls) == len(model.inferred) == 1
        assert calls[0] != model.inferred[0][0]


def test_stop_during_cpu_finish_rejects_the_late_result_with_camera_stop_reason():
    entered, release, stop = threading.Event(), threading.Event(), threading.Event()

    class SlowFinish(SplitDetector):
        def finish(self, payload):
            entered.set()
            assert release.wait(3)
            return super().finish(payload)

    with PreparedBatchDetector(SlowFinish(), max_wait_ms=0) as batcher:
        ticket = batcher.submit_prepared(frame(11))
        with ThreadPoolExecutor(max_workers=1) as executor:
            waiting = executor.submit(ticket.result, stop)
            assert entered.wait(1)
            stop.set()
            release.set()
            with pytest.raises(CancelledError, match="camera stop"):
                waiting.result(timeout=1)


def test_stopped_prepared_request_keeps_native_capacity_until_late_inference_completes():
    entered, release, stop = threading.Event(), threading.Event(), threading.Event()

    class Blocked(SplitDetector):
        def infer_prepared_batch(self, payloads):
            entered.set()
            assert release.wait(3)
            return super().infer_prepared_batch(payloads)

    model = Blocked()
    batcher = PreparedBatchDetector(model, max_wait_ms=0, max_batch_size=1, max_pending=1)
    try:
        ticket = batcher.submit_prepared(frame(11))
        assert entered.wait(1)
        with ThreadPoolExecutor(max_workers=1) as executor:
            waiting = executor.submit(ticket.result, stop)
            stop.set()
            with pytest.raises(CancelledError, match="camera stop"):
                waiting.result(timeout=0.3)
        assert batcher.stats()["pending"] == 1
        with pytest.raises(RuntimeError, match="queue is full"):
            batcher.submit_prepared(frame(22))
        assert batcher.close(timeout=0.01) is False
        release.set()
        assert batcher.close(timeout=1)
        assert model.finished == {}
        assert batcher.stats()["request_cancellations"] == 1
    finally:
        release.set()
        batcher.close()


def test_cancellation_during_cpu_finish_cannot_publish_the_late_decoded_result():
    entered, release = threading.Event(), threading.Event()

    class SlowFinish(SplitDetector):
        def finish(self, payload):
            entered.set()
            assert release.wait(3)
            return super().finish(payload)

    model = SlowFinish()
    with PreparedBatchDetector(model, max_wait_ms=0) as batcher:
        ticket = batcher.submit_prepared(frame(11))
        with ThreadPoolExecutor(max_workers=1) as executor:
            waiting = executor.submit(ticket.result)
            assert entered.wait(1)
            assert ticket.cancel() is True
            with pytest.raises(CancelledError):
                ticket.result()
            release.set()
            with pytest.raises(CancelledError):
                waiting.result(timeout=1)
        assert len(model.finished[11]) == 1


def test_pre_cancelled_prepared_request_does_not_run_cpu_prepare_or_native_inference():
    model = SplitDetector()
    stop = threading.Event()
    stop.set()
    with PreparedBatchDetector(model) as batcher:
        with pytest.raises(CancelledError, match="camera stop"):
            batcher.detect(frame(11), stop_event=stop)
        assert model.prepared == {} and model.inferred == []


def test_prepared_wrapper_rejects_models_without_split_methods():
    with pytest.raises(ValueError, match="prepare, infer_prepared_batch and finish"):
        PreparedBatchDetector(Detector())
