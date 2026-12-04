"""Bounded detector micro-batches shared by independent camera workers.

One worker submits one ``detect_batch`` call per group. A short deadline flushes
partial batches, so a missing or slow camera cannot hold the other cameras up.
This module does not change frame ownership or create cross-camera track IDs.
The high-resolution monotonic performance clock keeps sub-frame deadlines precise
on Windows Python versions whose monotonic() clock has a 15.6 ms tick.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from concurrent.futures import CancelledError, Future, TimeoutError
from dataclasses import dataclass


@dataclass(eq=False)
class _Request:
    frame: object
    future: Future
    queued_at: float
    started: bool = False
    completed_at: float | None = None
    timed_out: bool = False


class PendingBatchResult:
    """One camera's inference result; submission does not wait for the batch."""

    def __init__(self, batcher, request):
        self._batcher, self._request = batcher, request

    def result(self, stop_event=None):
        return self._batcher._result(self._request, stop_event)

    def cancel(self) -> bool:
        return self._batcher._cancel(self._request)

    def done(self) -> bool:
        return self._request.future.done()

    @property
    def deadline(self) -> float:
        """Request deadline in the same performance-clock timebase as elapsed time."""
        return self._request.queued_at + self._batcher.request_timeout_seconds

    @property
    def elapsed_seconds(self) -> float:
        completed = self._request.completed_at
        instant = completed if completed is not None else time.perf_counter()
        return instant - self._request.queued_at


class MicroBatchDetector:
    """Synchronous ``detect`` backed by one bounded asynchronous model worker.

    ``max_pending`` counts queued and executing requests together. Timed-out
    executing calls still occupy capacity until the model returns. ``close``
    unblocks all callers immediately and joins for a bounded interval; Python
    cannot interrupt a stalled native model call. The daemon exits as soon as
    that call returns, and ``close`` reports whether it has stopped already.
    """

    supports_stop_event = True

    def __init__(
        self,
        model,
        max_batch_size: int = 4,
        max_wait_ms: float = 5,
        max_pending: int = 20,
        request_timeout_seconds: float = 30,
    ):
        if not callable(getattr(model, "detect_batch", None)):
            raise ValueError("A detector with detect_batch(frames) is required")
        for name, value, lower, upper in (
            ("max_batch_size", max_batch_size, 1, 4),
            ("max_pending", max_pending, 1, 1024),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer in [{lower},{upper}]")
        if not math.isfinite(max_wait_ms) or not 0 <= max_wait_ms <= 1000:
            raise ValueError("max_wait_ms must be finite and in [0,1000]")
        if not math.isfinite(request_timeout_seconds) or request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be finite and positive")
        self.model = model
        self.max_batch_size = max_batch_size
        self.max_wait_ms = float(max_wait_ms)
        self.request_timeout_seconds = float(request_timeout_seconds)
        self._max_pending = max_pending
        self._queue: queue.Queue[_Request] = queue.Queue(maxsize=max_pending)
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._requests: set[_Request] = set()
        self._counters = {
            "batches": 0,
            "frames": 0,
            "max_batch_size_seen": 0,
            "last_batch_size": 0,
            "failures": 0,
            "request_timeouts": 0,
            "request_cancellations": 0,
            "queue_rejections": 0,
        }
        self._thread = threading.Thread(
            target=self._worker, name="chokepoint-detector-batches", daemon=True
        )
        self._thread.start()

    @property
    def session(self):
        return self.model.session

    def stats(self) -> dict:
        with self._lock:
            return {
                **self._counters,
                "queue_size": sum(not request.started for request in self._requests),
                "pending": len(self._requests),
                "closed": self._closed.is_set(),
                "worker_alive": self._thread.is_alive(),
            }

    def _complete(self, request, *, result=None, error=None, release=False):
        """Finish under the same lock used by timeout and shutdown paths."""
        with self._lock:
            if not request.future.done():
                request.completed_at = time.perf_counter()
                if (
                    error is None
                    and request.completed_at - request.queued_at >= self.request_timeout_seconds
                ):
                    error = self._timeout_error(request)
                if error is not None:
                    request.future.set_exception(error)
                else:
                    request.future.set_result(result)
            if release or not request.started:
                self._requests.discard(request)
                request.frame = None

    def submit(self, frame, *, stop_event=None) -> PendingBatchResult:
        if stop_event is not None and stop_event.is_set():
            raise CancelledError("Detector request cancelled by camera stop")
        request = _Request(frame=frame, future=Future(), queued_at=time.perf_counter())
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError("Detector batching is closed")
            if len(self._requests) >= self._max_pending:
                self._counters["queue_rejections"] += 1
                raise RuntimeError("Detector batching queue is full")
            self._requests.add(request)
            try:
                self._queue.put_nowait(request)
            except queue.Full:
                self._requests.discard(request)
                self._counters["queue_rejections"] += 1
                raise RuntimeError("Detector batching queue is full") from None
        return PendingBatchResult(self, request)

    def detect(self, frame, *, stop_event=None):
        return self.submit(frame, stop_event=stop_event).result(stop_event)

    def _timeout_error(self, request):
        if not request.timed_out:
            self._counters["request_timeouts"] += 1
            request.timed_out = True
        return RuntimeError("Timed out waiting for detector batch")

    def _cancel(self, request, *, reason="Detector request cancelled") -> bool:
        with self._lock:
            if request.future.done():
                return False
            self._counters["request_cancellations"] += 1
            self._complete(request, error=CancelledError(reason))
            return True

    def _result(self, request, stop_event):
        try:
            return self._wait_result(request, stop_event)
        except TimeoutError:
            with self._lock:
                if not request.future.done():
                    self._complete(request, error=self._timeout_error(request))
                # Another result may have completed at the deadline boundary.
                return request.future.result()

    def _wait_result(self, request, stop_event):
        deadline = request.queued_at + self.request_timeout_seconds
        while True:
            if stop_event is not None and stop_event.is_set():
                error = CancelledError("Detector request cancelled by camera stop")
                self._cancel(request, reason=str(error))
                raise error
            if request.future.done():
                return request.future.result()
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError
            try:
                return request.future.result(
                    timeout=min(0.05, remaining) if stop_event is not None else remaining
                )
            except TimeoutError:
                continue

    def _collect(self, first):
        batch = [first]
        deadline = first.queued_at + self.max_wait_ms / 1000
        while len(batch) < self.max_batch_size and not self._closed.is_set():
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                # An already queued request does not add any waiting time.
                try:
                    candidate = self._queue.get_nowait()
                except queue.Empty:
                    break
            else:
                try:
                    candidate = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
            if not candidate.future.done():
                batch.append(candidate)
        return batch

    def _dispatch(self, requests):
        with self._lock:
            instant = time.perf_counter()
            for request in requests:
                if (
                    not request.future.done()
                    and instant - request.queued_at >= self.request_timeout_seconds
                ):
                    self._complete(request, error=self._timeout_error(request))
            batch = [request for request in requests if not request.future.done()]
            if self._closed.is_set():
                for request in batch:
                    self._complete(request, error=RuntimeError("Detector batching is closed"))
                return
            if not batch:
                return
            for request in batch:
                request.started = True
            frames = [request.frame for request in batch]
            size = len(batch)
            self._counters["batches"] += 1
            self._counters["frames"] += size
            self._counters["last_batch_size"] = size
            self._counters["max_batch_size_seen"] = max(size, self._counters["max_batch_size_seen"])
        try:
            results = self.model.detect_batch(frames)
            if not isinstance(results, (list, tuple)) or len(results) != len(batch):
                raise ValueError("Batch detector returned the wrong number of frame results")
        except Exception as exc:
            with self._lock:
                self._counters["failures"] += 1
            for request in batch:
                error = RuntimeError("Detector batch inference failed")
                error.__cause__ = exc
                self._complete(request, error=error, release=True)
        else:
            for request, result in zip(batch, results):
                self._complete(request, result=result, release=True)

    def _worker(self):
        try:
            while not self._closed.is_set():
                try:
                    first = self._queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if first.future.done():
                    continue
                self._dispatch(self._collect(first))
        finally:
            with self._lock:
                for request in tuple(self._requests):
                    self._complete(
                        request, error=RuntimeError("Detector batching is closed"), release=True
                    )
                while True:
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        break

    def close(self, timeout: float = 1.0) -> bool:
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("Close timeout must be finite and nonnegative")
        with self._lock:
            self._closed.set()
            for request in tuple(self._requests):
                self._complete(request, error=RuntimeError("Detector batching is closed"))
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout)
        return not self._thread.is_alive()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class PreparedBatchResult:
    """Inference ticket whose CPU decoding is deferred to ``result``'s caller.

    ``done()`` indicates that inference is ready (or this ticket was finalized).
    Decoding runs only once, on the first successful caller of ``result``. A
    cancellation can still reject a ready raw output before CPU decoding starts.
    """

    def __init__(self, model, pending: PendingBatchResult, started_at: float):
        self._model, self._pending = model, pending
        self._started_at = started_at
        self._completed_at: float | None = None
        self._final = Future()
        self._lock = threading.RLock()
        self._finishing = False

    def _complete(self, *, result=None, error=None):
        with self._lock:
            if not self._final.done():
                self._completed_at = time.perf_counter()
                if error is not None:
                    self._final.set_exception(error)
                else:
                    self._final.set_result(result)

    def cancel(self) -> bool:
        with self._lock:
            if self._final.done():
                return False
            self._complete(error=CancelledError("Prepared detector request cancelled"))
        self._pending.cancel()
        return True

    def done(self) -> bool:
        return self._final.done() or self._pending.done()

    @property
    def elapsed_seconds(self) -> float:
        completed = self._completed_at
        return (completed if completed is not None else time.perf_counter()) - self._started_at

    def _check_stop(self, stop_event):
        if stop_event is not None and stop_event.is_set():
            error = CancelledError("Detector request cancelled by camera stop")
            self._complete(error=error)
            self._pending.cancel()
            raise error

    def result(self, stop_event=None):
        self._check_stop(stop_event)
        if self._final.done():
            return self._final.result()
        try:
            raw = self._pending.result(stop_event)
        except Exception as error:
            self._complete(error=error)
            return self._final.result()
        self._check_stop(stop_event)
        with self._lock:
            if self._final.done():
                return self._final.result()
            owner = not self._finishing
            if owner:
                self._finishing = True
        if owner:
            try:
                result = self._model.finish(raw)
                self._check_stop(stop_event)
            except Exception as error:
                self._complete(error=error)
            else:
                self._complete(result=result)
            return self._final.result()
        while True:
            self._check_stop(stop_event)
            if self._final.done():
                return self._final.result()
            remaining = self._pending.deadline - time.perf_counter()
            if remaining <= 0:
                self._complete(error=RuntimeError("Timed out waiting for detector decoding"))
                return self._final.result()
            try:
                return self._final.result(timeout=min(0.05, remaining))
            except TimeoutError:
                continue


class PreparedBatchDetector:
    """Prepare/finish on camera threads and infer one native batch per worker.

    Submitting both face and body requests before awaiting either allows their
    independent inference workers and camera-thread CPU work to overlap. The
    wrapper retains no source-frame copy beyond the model's prepared tensor.
    """

    supports_stop_event = True

    def __init__(
        self,
        model,
        max_batch_size: int = 4,
        max_wait_ms: float = 5,
        max_pending: int = 20,
        request_timeout_seconds: float = 30,
    ):
        from .batch_models import TensorBatchModel

        if not all(
            callable(getattr(model, name, None))
            for name in ("prepare", "infer_prepared_batch", "finish")
        ):
            raise ValueError("A detector with prepare, infer_prepared_batch and finish is required")
        self.model = model
        self._batcher = MicroBatchDetector(
            TensorBatchModel(model),
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
            max_pending=max_pending,
            request_timeout_seconds=request_timeout_seconds,
        )

    @property
    def session(self):
        return self.model.session

    def submit_prepared(self, frame, *, stop_event=None) -> PreparedBatchResult:
        if stop_event is not None and stop_event.is_set():
            raise CancelledError("Detector request cancelled by camera stop")
        if self.stats()["closed"]:
            raise RuntimeError("Detector batching is closed")
        started = time.perf_counter()
        prepared = self.model.prepare(frame)
        pending = self._batcher.submit(prepared, stop_event=stop_event)
        return PreparedBatchResult(self.model, pending, started)

    def detect(self, frame, *, stop_event=None):
        return self.submit_prepared(frame, stop_event=stop_event).result(stop_event)

    def stats(self) -> dict:
        return self._batcher.stats()

    def close(self, timeout: float = 1.0) -> bool:
        return self._batcher.close(timeout)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
