from __future__ import annotations

import time
from collections.abc import Callable

import cv2
import numpy as np

from .body_master import LOST_BODY_FRAMES, BodyMasterPipeline
from .body_tracking import AppearanceCache, associate_faces_to_bodies
from .config import AppConfig
from .identity import Gallery, TrackletStore
from .motion import MotionGate
from .quality import QualityGate, QualityResult
from .tracking import ByteTracker


class Pipeline:
    def __init__(
        self,
        config: AppConfig,
        detector,
        recognizer,
        gallery: Gallery,
        *,
        session_cache=None,
        namespace=None,
        access_check=None,
        body_detector=None,
        body_reid=None,
        stop_event=None,
        recognition_paused: Callable[[], bool] | None = None,
    ):
        self.config = config
        self.detector, self.recognizer, self.gallery = detector, recognizer, gallery
        self.session_cache = session_cache
        self.session_namespace = namespace or gallery.model_fingerprint
        self.access_check = access_check
        self.stop_event = stop_event
        self.recognition_paused = recognition_paused
        self.generation = 0
        self.body_detector = body_detector if config.body.enabled else None
        self.body_reid = body_reid if config.body_reid.enabled and not config.body.enabled else None
        if config.body.enabled and self.body_detector is None:
            raise ValueError("Body tracking requires the configured YOLO ONNX detector")
        if config.body_reid.enabled and not config.body.enabled and self.body_reid is None:
            raise ValueError("Appearance Re-ID requires the configured OSNet ONNX model")
        self.appearance = AppearanceCache(
            ttl_seconds=config.body_reid.ttl_seconds,
            max_entries=config.body_reid.max_entries,
            threshold=config.body_reid.similarity_threshold,
            margin=config.body_reid.margin,
        )
        self._last_body_embedding: dict[int, int] = {}
        self._body_features: dict[int, np.ndarray] = {}
        self._appearance_pending: set[int] = set()
        tracker_options = config.tracker.model_dump()
        if config.body.enabled:
            tracker_options["lost_track_buffer"] = LOST_BODY_FRAMES
        self.tracker = ByteTracker(fps=config.source.fps, **tracker_options)
        if config.body.enabled:
            # Supervision otherwise scales its buffer by fps/30. Body identity
            # lifetime is explicitly 120 processed frames at every camera FPS.
            self.tracker._tracker.max_time_lost = LOST_BODY_FRAMES
        self.gate = QualityGate(**config.quality.model_dump(exclude={"edge_margin_px"}))
        recognition = config.recognition
        self.tracklets = TrackletStore(
            alpha=recognition.ema_alpha,
            min_samples=recognition.min_samples,
            confirm_matches=recognition.confirm_matches,
            max_idle_frames=recognition.max_idle_frames,
            unknown_min_samples=getattr(recognition, "unknown_min_samples", 5),
            unknown_threshold=getattr(recognition, "unknown_threshold", 0.38),
            lock_authorized=getattr(recognition, "lock_authorized", True),
        )
        self._last_embedding: dict[int, int] = {}
        self._acquisition_complete: set[int] = set()
        self._visible_generations: dict[int, int] = {}
        self._next_track_generation = 0
        self._last_frame_index: int | None = None
        self.motion = MotionGate(**config.motion.model_dump())
        self._had_visible_tracks = False
        self._body_master = BodyMasterPipeline(self) if config.body.enabled else None
        self.body_states = self._body_master.states if self._body_master is not None else {}
        if self._body_master is not None:
            self.tracklets = self._body_master.tracklets

    def reset(self):
        self.generation += 1
        self.tracker.reset()
        self.tracklets.reset()
        self._last_embedding.clear()
        self._acquisition_complete.clear()
        self._visible_generations.clear()
        self._next_track_generation = 0
        self._last_frame_index = None
        self.appearance.reset()
        self._last_body_embedding.clear()
        self._body_features.clear()
        self._appearance_pending.clear()
        self.motion.reset()
        self._had_visible_tracks = False
        if self._body_master is not None:
            self._body_master.reset()

    def polygon(self, frame):
        return (
            np.asarray(self.config.roi, np.float32)
            * np.asarray([frame.shape[1], frame.shape[0]], np.float32)
            if self.config.roi
            else None
        )

    def check_motion(self, frame, *, force=False):
        # A stationary tracked person must not disappear or stop verification.
        return self.motion.should_process(
            frame, force=(
                force or self.body_detector is not None or self._had_visible_tracks
                or self._recognition_is_paused()
            )
        )

    def _recognition_is_paused(self) -> bool:
        if self.recognition_paused is None:
            return False
        try:
            return bool(self.recognition_paused())
        except Exception:
            # An unavailable motor-state callback must not admit blurred identity
            # evidence or interrupt face detection/tracking.
            return True

    @staticmethod
    def _moving_quality(quality: QualityResult) -> QualityResult:
        reasons = quality.reasons
        if "camera_moving" not in reasons:
            reasons = (*reasons, "camera_moving")
        return QualityResult(False, reasons, quality.metrics)

    def detect_frame(self, frame):
        """Stateless model stage; a batch coordinator may run outside the state lock."""
        started = time.perf_counter()
        if self._body_master is not None:
            model = self.body_detector
            bodies = (
                model.detect(frame, stop_event=self.stop_event)
                if self.stop_event is not None and getattr(model, "supports_stop_event", False)
                else model.detect(frame)
            )
            elapsed = time.perf_counter() - started
            return {
                "bodies": bodies, "faces": [], "body_seconds": elapsed,
                "face_seconds": 0.0, "elapsed_seconds": elapsed,
            }
        if (
            self.body_detector is not None
            and callable(getattr(self.detector, "submit_prepared", None))
            and callable(getattr(self.body_detector, "submit_prepared", None))
        ):
            # Each camera prepares its own tensors. Both full-frame detector
            # requests can reach their GPU queues before either is awaited.
            face_ticket = self.detector.submit_prepared(frame, stop_event=self.stop_event)
            body_ticket = None
            try:
                body_ticket = self.body_detector.submit_prepared(frame, stop_event=self.stop_event)
                bodies = body_ticket.result(stop_event=self.stop_event)
                faces = face_ticket.result(stop_event=self.stop_event)
                return {
                    "bodies": bodies,
                    "faces": faces,
                    "body_seconds": body_ticket.elapsed_seconds,
                    "face_seconds": face_ticket.elapsed_seconds,
                    "elapsed_seconds": time.perf_counter() - started,
                }
            except BaseException:
                face_ticket.cancel()
                if body_ticket is not None:
                    body_ticket.cancel()
                raise

        def detect(model):
            return (
                model.detect(frame, stop_event=self.stop_event)
                if self.stop_event is not None and getattr(model, "supports_stop_event", False)
                else model.detect(frame)
            )

        bodies = detect(self.body_detector) if self.body_detector is not None else None
        body_done = time.perf_counter()
        faces = detect(self.detector)
        done = time.perf_counter()
        return {
            "bodies": bodies,
            "faces": faces,
            "body_seconds": body_done - started,
            "face_seconds": done - body_done,
            "elapsed_seconds": done - started,
        }

    def process(
        self, frame: np.ndarray, frame_index: int, *, motion_decision=None, prepared=None
    ) -> dict:
        if self._body_master is not None:
            return self._body_master.process(
                frame, frame_index, prepared=prepared, motion_decision=motion_decision,
            )
        start = time.perf_counter()
        recognition_pause_latched = self._recognition_is_paused()

        def pause_recognition():
            nonlocal recognition_pause_latched
            recognition_pause_latched = (
                recognition_pause_latched or self._recognition_is_paused()
            )
            return recognition_pause_latched

        motion_decision = motion_decision or self.check_motion(
            frame, force=recognition_pause_latched
        )
        if not motion_decision.run_inference and pause_recognition():
            # A motor command may begin after a scheduler's earlier motion check.
            motion_decision = self.check_motion(frame, force=True)
        after_motion = time.perf_counter()
        if not motion_decision.run_inference:
            # Age the CPU tracker; no model, embeddings, decisions or sightings.
            self.tracker.update([])
            self.tracklets.retain_visible(set())
            self._visible_generations.clear()
            self._last_frame_index = frame_index
            return {
                "frame_index": frame_index,
                "detections_in_roi": 0,
                "tracking_kind": "body" if self.body_detector is not None else "face",
                "faces": [],
                "bodies": [],
                "_decision_embeddings": {},
                "_authorized_embeddings": {},
                "inference_skipped": True,
                "recognition_paused": False,
                "motion": {
                    "reason": motion_decision.reason,
                    "fraction": motion_decision.motion_fraction,
                },
                "timing_ms": {
                    "motion_gate": (after_motion - start) * 1000,
                    "detect_roi": 0.0,
                    "body_detect": 0.0,
                    "body_reid": 0.0,
                    "track": 0.0,
                    "quality": 0.0,
                    "recognize_match": 0.0,
                    "pipeline": (time.perf_counter() - start) * 1000,
                },
            }
        external_detection = prepared is not None
        prepared = prepared or self.detect_frame(frame)
        bodies, detections = prepared["bodies"], prepared["faces"]
        filter_started = time.perf_counter()
        # Reject clipped border faces before they can create/recover track IDs.
        # Margin zero still rejects boxes actually touching the image boundary.
        margin = getattr(self.config.quality, "edge_margin_px", 30)
        height, width = frame.shape[:2]
        detections = [
            face
            for face in detections
            if np.asarray(face.bbox).shape == (4,)
            and np.isfinite(face.bbox).all()
            and margin < face.bbox[0] < face.bbox[2] < width - margin
            and margin < face.bbox[1] < face.bbox[3] < height - margin
        ]
        polygon = self.polygon(frame)
        if polygon is not None:
            detections = [
                d
                for d in detections
                if cv2.pointPolygonTest(
                    polygon, tuple(map(float, (d.bbox[:2] + d.bbox[2:]) / 2)), False
                )
                >= 0
            ]
        after_detect = time.perf_counter()
        # In body mode only person boxes enter ByteTrack. Face landmarks stay
        # attached to current-frame SCRFD detections, never a predicted body.
        tracked = self.tracker.update(bodies if bodies is not None else detections)
        face_by_body = associate_faces_to_bodies(tracked, detections) if bodies is not None else {}
        ambiguous = self._overlapping_bodies(tracked) if bodies is not None else set()
        after_track = time.perf_counter()
        visible_ids = {face.track_id for face in tracked}
        self._had_visible_tracks = bool(visible_ids)
        if (
            self._last_frame_index is not None
            and frame_index - self._last_frame_index > self.config.recognition.max_idle_frames
        ):
            self._visible_generations.clear()
        self._last_frame_index = frame_index
        self._visible_generations = {
            track_id: generation
            for track_id, generation in self._visible_generations.items()
            if track_id in visible_ids
        }
        for face in tracked:
            if face.track_id not in self._visible_generations:
                self._next_track_generation += 1
                self._visible_generations[face.track_id] = self._next_track_generation
        # Heavy overlap can swap body IDs during a crossing. Discard identity
        # locks until a clean, unambiguous face can verify the body again.
        for track_id in ambiguous:
            if self.tracklets.get(track_id) is not None:
                self._next_track_generation += 1
                self._visible_generations[track_id] = self._next_track_generation
        self.tracklets.retain_visible(visible_ids - ambiguous)
        self.tracklets.expire(frame_index)
        self._acquisition_complete.intersection_update(
            track_id for track_id in visible_ids if self.tracklets.get(track_id) is not None
        )
        self._last_embedding = {
            key: value
            for key, value in self._last_embedding.items()
            if key in visible_ids and frame_index - value <= self.config.recognition.max_idle_frames
        }
        for memory in (self._last_body_embedding, self._body_features):
            for track_id in set(memory) - (visible_ids - ambiguous):
                del memory[track_id]
        self._appearance_pending.intersection_update(visible_ids - ambiguous)
        self.appearance.expire()
        observations = []
        decision_embeddings = {}
        authorized_embeddings = {}
        quality_seconds = recognition_seconds = body_reid_seconds = 0.0
        for face in tracked:
            detection = face_by_body.get(face.track_id) if bodies is not None else face.detection
            gate_start = time.perf_counter()
            quality = (
                QualityResult(False, ("camera_moving",), {})
                if pause_recognition()
                else QualityResult(False, ("ambiguous_body_overlap",), {})
                if face.track_id in ambiguous
                else self.gate.evaluate(frame, detection)
                if detection is not None
                else QualityResult(False, ("face_not_visible",), {})
            )
            quality_seconds += time.perf_counter() - gate_start
            self.tracklets.touch(face.track_id, frame_index)
            result = self.tracklets.get(face.track_id)
            previous_status = result.status if result else "PENDING"
            embedded = False
            last = self._last_embedding.get(face.track_id)
            recognition = self.config.recognition
            acquisition_budget = max(
                recognition.min_samples, getattr(recognition, "unknown_min_samples", 5)
            )
            acquiring = face.track_id not in self._acquisition_complete and (
                result is None or result.samples < acquisition_budget
            )
            cadence = (
                getattr(recognition, "acquisition_every_n_frames", 1)
                if acquiring
                else recognition.every_n_frames
            )
            if (
                quality.accepted
                and not (result and result.locked)
                and (last is None or frame_index - last >= cadence)
                and not pause_recognition()
            ):
                embed_start = time.perf_counter()
                embedding = self.recognizer.embed(frame, detection.keypoints)
                session_match = None
                if (
                    not pause_recognition()
                    and result is None
                    and self.session_cache is not None
                    and self.tracklets.lock_authorized
                ):
                    session_match = self.session_cache.match(
                        embedding,
                        self.session_namespace()
                        if callable(self.session_namespace)
                        else self.session_namespace,
                        eligible=self.access_check,
                    )
                if not pause_recognition():
                    # Motor state can change while native embedding/session
                    # matching runs. Discard that vector without advancing EMA,
                    # verification samples, unknown streaks or cadence budgets.
                    if session_match is not None and session_match.identity is not None:
                        result = self.tracklets.relink(
                            face.track_id, embedding, frame_index, session_match
                        )
                    else:
                        result = self.tracklets.update(
                            face.track_id,
                            embedding,
                            frame_index,
                            self.gallery,
                            threshold=self.config.recognition.threshold,
                            margin=self.config.recognition.margin,
                        )
                    self._last_embedding[face.track_id] = frame_index
                    embedded = True
                    if result.status in {"AUTHORIZED", "UNAUTHORIZED"}:
                        self._acquisition_complete.add(face.track_id)
                recognition_seconds += time.perf_counter() - embed_start
            status = result.status if result else "PENDING"
            decision_changed = status != previous_status
            if status == "UNAUTHORIZED" and decision_changed:
                decision_embeddings[face.track_id] = self.tracklets.embedding(face.track_id)
            if status == "AUTHORIZED" and decision_changed and result.source == "gallery":
                authorized_embeddings[face.track_id] = self.tracklets.embedding(face.track_id)
            if (
                self.body_reid is not None and face.track_id not in ambiguous
                and not pause_recognition()
            ):
                appearance_start = time.perf_counter()
                last_body = self._last_body_embedding.get(face.track_id)
                if (
                    last_body is None
                    or frame_index - last_body >= self.config.body_reid.every_n_frames
                ):
                    feature = self.body_reid.embed(frame, face.detection.bbox)
                    if not pause_recognition():
                        self._body_features[face.track_id] = feature
                        self._last_body_embedding[face.track_id] = frame_index
                        self._appearance_pending.discard(face.track_id)
                    if status == "PENDING" and not pause_recognition():
                        active = {
                            current.identity
                            for track_id in visible_ids
                            if (current := self.tracklets.get(track_id)) is not None
                            and current.status == "AUTHORIZED"
                        }
                        candidate = self.appearance.match(
                            feature, active_identities=active, eligible=self.access_check
                        )
                        if candidate is not None:
                            self._appearance_pending.add(face.track_id)
                # Only face-verified tracks may seed appearance memory. Re-ID
                # hints never become identities, sessions, attendance or alerts.
                feature = self._body_features.get(face.track_id)
                if (
                    status == "AUTHORIZED"
                    and feature is not None
                    and (self.access_check is None or self.access_check(result.identity))
                    and not pause_recognition()
                ):
                    self.appearance.remember(result.identity, feature)
                if status != "PENDING":
                    self._appearance_pending.discard(face.track_id)
                body_reid_seconds += time.perf_counter() - appearance_start
            if pause_recognition():
                quality = self._moving_quality(quality)
            observations.append(
                {
                    "track_id": face.track_id,
                    "track_generation": self._visible_generations[face.track_id],
                    "bbox": face.detection.bbox.tolist(),
                    "face_bbox": detection.bbox.tolist() if detection is not None else None,
                    "tracking_kind": "body" if bodies is not None else "face",
                    "face_visible": detection is not None,
                    "appearance_pending": face.track_id in self._appearance_pending,
                    "detection_score": face.detection.score,
                    "identity": result.identity if result else None,
                    "similarity": result.similarity if result else None,
                    "margin": result.margin if result else None,
                    "samples": result.samples if result else 0,
                    "embedded": embedded,
                    "recognition_paused": recognition_pause_latched,
                    "status": status,
                    "recognition_locked": bool(result and result.locked),
                    "recognition_source": result.source if result else "gallery",
                    "session_relinked": bool(result and result.source == "session"),
                    "decision_changed": decision_changed,
                    "quality": {
                        "accepted": quality.accepted,
                        "reasons": quality.reasons,
                        "metrics": quality.metrics,
                    },
                }
            )
        return {
            "frame_index": frame_index,
            "detections_in_roi": len(detections),
            "tracking_kind": "body" if bodies is not None else "face",
            "bodies": [
                {"bbox": body.bbox.tolist(), "detection_score": body.score}
                for body in (bodies or [])
            ],
            "faces": observations,
            "inference_skipped": False,
            "recognition_paused": recognition_pause_latched,
            "motion": {
                "reason": motion_decision.reason,
                "fraction": motion_decision.motion_fraction,
            },
            # Internal-only: runtime consumes this before any JSON serialization.
            "_decision_embeddings": decision_embeddings,
            "_authorized_embeddings": authorized_embeddings,
            "timing_ms": {
                "motion_gate": (after_motion - start) * 1000,
                "detect_roi": (prepared["face_seconds"] + after_detect - filter_started) * 1000,
                "body_detect": prepared["body_seconds"] * 1000 if bodies is not None else 0.0,
                "body_reid": body_reid_seconds * 1000,
                "track": (after_track - after_detect) * 1000,
                "quality": quality_seconds * 1000,
                "recognize_match": recognition_seconds * 1000,
                "pipeline": (
                    time.perf_counter()
                    - start
                    + (prepared["elapsed_seconds"] if external_detection else 0)
                )
                * 1000,
            },
        }

    @staticmethod
    def _overlapping_bodies(tracked) -> set[int]:
        ambiguous = set()
        for index, left in enumerate(tracked):
            a = left.detection.bbox
            for right in tracked[index + 1 :]:
                b = right.detection.bbox
                intersection = np.maximum(
                    0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
                ).prod()
                area_a, area_b = (a[2:] - a[:2]).prod(), (b[2:] - b[:2]).prod()
                union = area_a + area_b - intersection
                smaller = min(area_a, area_b)
                if (
                    union > 0
                    and intersection / union > 0.35
                    or smaller > 0
                    and intersection / smaller > 0.7
                ):
                    ambiguous.update((left.track_id, right.track_id))
        return ambiguous

    def annotate(self, frame, result):
        image = frame.copy()
        polygon = self.polygon(frame)
        if polygon is not None:
            cv2.polylines(image, [polygon.astype(np.int32)], True, (255, 180, 0), 2)
        for face in result["faces"]:
            x1, y1, x2, y2 = map(int, face["bbox"])
            status = face.get("status", "PENDING")
            color = {
                "AUTHORIZED": (0, 190, 0),
                "PENDING": (0, 180, 255),
                "UNAUTHORIZED": (40, 40, 230),
            }[status]
            name = (
                face.get("display_name") or face["identity"]
                if status == "AUTHORIZED"
                else (
                    "Access denied"
                    if face.get("access_allowed") is False
                    else "Unrecognized - review"
                    if status == "UNAUTHORIZED"
                    else "Verifying"
                )
            )
            if status == "PENDING" and face.get("appearance_pending"):
                name = "Appearance match - face needed"
            elif status == "PENDING" and not face.get("face_visible", True):
                name = "Face needed"
            label = (
                f"#{face['track_id']} {name} | Verified - tracking"
                if face.get("recognition_locked") and status == "AUTHORIZED"
                else f"#{face['track_id']} {name} n={face['samples']}"
            )
            if not face["quality"]["accepted"]:
                label += " [" + ",".join(face["quality"]["reasons"]) + "]"
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                image,
                label,
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
        latency = result["timing_ms"]["pipeline"]
        cv2.putText(
            image,
            f"Pipeline {latency:.1f} ms | Q / Esc: quit",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return image
