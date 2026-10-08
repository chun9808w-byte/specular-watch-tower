"""
Lightweight face tracker + event de-duplication for the Event Log.

The recognition loop hands this module the faces it found on every AI pass.
It follows each face from pass to pass (a "track") and decides when an event
is worth writing to the log:

  * known person   -> logged as soon as the same name has been seen in
                      CONFIRM_DETECTIONS passes (about 0.3 s), once per visit
  * unknown person -> logged once per visit, after a short grace period (so
                      someone who is just about to be recognised isn't logged
                      as Unknown first). The same unknown face coming back is
                      recognised by its embedding and NOT logged again.
  * spoof attempt  -> logged once per track after repeated spoof detections

No camera / OpenCV / database code in here, so it can be tested on its own.
"""
import math
import time
from dataclasses import dataclass

import numpy as np

# ---- tuning knobs ----------------------------------------------------------
TRACK_MAX_DIST = 1.2           # max centre distance (in face sizes) to be the same face
TRACK_TTL_SECONDS = 3.0        # a track ends after this long without a detection
CONFIRM_DETECTIONS = 2         # same known name must be seen this many times (1 = instant)
CONFIRM_SPOOF_DETECTIONS = 3   # spoof must be seen this many times (and beat live votes)
UNKNOWN_GRACE_SECONDS = 1.5    # wait this long before logging an unknown face
MIN_RELOG_GAP_SECONDS = 10.0   # a known person must be gone this long to be logged again
UNKNOWN_DEDUPE_SECONDS = 60.0  # same-looking unknown within this window = same person


@dataclass
class Detection:
    box: tuple                  # (x, y, w, h) in frame pixels
    status: str                 # "known" | "unknown" | "spoof"
    name: str = "Unknown"
    similarity: float = 0.0
    liveness: float = 0.0
    embedding: object = None    # numpy vector (close-up faces only)
    reliable: bool = True       # False for far faces recognised through the zoom crop


@dataclass
class LogEvent:
    name: str
    status: str                 # "known" | "unknown" | "spoof"
    similarity: float
    liveness: float


def _norm_dist(a, b):
    """Distance between two boxes' centres, measured in 'face sizes'."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    dist = math.hypot((ax + aw / 2) - (bx + bw / 2), (ay + ah / 2) - (by + bh / 2))
    return dist / max(aw, ah, bw, bh, 1)


def _unit(vec):
    vec = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class _UnknownEntry:
    """An unknown face we have already logged (kept briefly to spot repeats)."""

    def __init__(self, emb, now):
        self.emb = emb
        self.last_seen = now


class _Track:
    def __init__(self, track_id, now, prior_seen):
        self.id = track_id
        self.first_seen = now
        self.last_seen = now
        self.box = None
        self.prior_seen = prior_seen   # when each known name was last seen BEFORE this track began

        self.known = {}                # name -> [count, similarity_sum, liveness_sum]
        self.live_votes = 0            # detections that passed the liveness check
        self.unknown_count = 0
        self.unknown_sim_sum = 0.0
        self.unknown_live_sum = 0.0
        self.unknown_emb_sum = None
        self.spoof_count = 0
        self.spoof_live_sum = 0.0

        self.known_logged = False
        self.unknown_done = False
        self.spoof_logged = False
        self.unknown_entry = None

    def add(self, det, now):
        self.box = det.box
        self.last_seen = now

        if det.status == "known":
            rec = self.known.setdefault(det.name, [0, 0.0, 0.0])
            rec[0] += 1
            rec[1] += det.similarity
            rec[2] += det.liveness
            self.live_votes += 1

        elif det.status == "unknown":
            self.live_votes += 1
            if det.reliable:
                self.unknown_count += 1
                self.unknown_sim_sum += det.similarity
                self.unknown_live_sum += det.liveness
                if det.embedding is not None:
                    emb = _unit(det.embedding)
                    self.unknown_emb_sum = emb if self.unknown_emb_sum is None else self.unknown_emb_sum + emb

        elif det.status == "spoof" and det.reliable:
            self.spoof_count += 1
            self.spoof_live_sum += det.liveness


class FaceTracker:
    def __init__(self, match_threshold=0.363):
        self.match_threshold = match_threshold
        self.tracks = []
        self._next_id = 1
        self._name_last_seen = {}      # known name -> last time any track saw them
        self._unknown_entries = []

    # ------------------------------------------------------------------ API
    def update(self, detections, now=None):
        """Call once per AI pass (even with an empty list). Returns the
        LogEvent objects that should be written to the log right now."""
        now = time.time() if now is None else now
        events = []

        # 1. match detections to existing tracks, nearest pairs first
        pairs = []
        for ti, track in enumerate(self.tracks):
            for di, det in enumerate(detections):
                d = _norm_dist(track.box, det.box)
                if d <= TRACK_MAX_DIST:
                    pairs.append((d, ti, di))
        pairs.sort()

        used_tracks, used_dets, touched = set(), set(), []
        for _, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            used_tracks.add(ti)
            used_dets.add(di)
            track = self.tracks[ti]
            track.add(detections[di], now)
            touched.append(track)

        for di, det in enumerate(detections):
            if di in used_dets:
                continue
            track = _Track(self._next_id, now, dict(self._name_last_seen))
            self._next_id += 1
            track.add(det, now)
            self.tracks.append(track)
            touched.append(track)

        # 2. decide what is worth logging
        for track in touched:
            events.extend(self._evaluate(track, now))

        # 3. remember who was seen now (AFTER step 2, so a brand-new track is
        #    not blocked by its own detections)
        for det in detections:
            if det.status == "known":
                self._name_last_seen[det.name] = now
        for track in touched:
            if track.unknown_entry is not None:
                track.unknown_entry.last_seen = now

        # 4. end tracks that disappeared
        alive = []
        for track in self.tracks:
            if now - track.last_seen > TRACK_TTL_SECONDS:
                events.extend(self._flush(track, now))
            else:
                alive.append(track)
        self.tracks = alive

        self._unknown_entries = [
            e for e in self._unknown_entries if now - e.last_seen <= UNKNOWN_DEDUPE_SECONDS
        ]
        return events

    # ------------------------------------------------------------ internals
    def _evaluate(self, track, now):
        events = []

        # known person: same name confirmed enough times
        if not track.known_logged and track.known:
            name, (count, sim_sum, live_sum) = max(track.known.items(), key=lambda kv: kv[1][0])
            if count >= CONFIRM_DETECTIONS:
                track.known_logged = True
                gone_for = track.first_seen - track.prior_seen.get(name, -1e12)
                if gone_for >= MIN_RELOG_GAP_SECONDS:
                    events.append(LogEvent(name, "known", sim_sum / count, live_sum / count))

        # spoof attempt: repeated, and more spoof than live detections
        if (not track.spoof_logged
                and track.spoof_count >= CONFIRM_SPOOF_DETECTIONS
                and track.spoof_count > track.live_votes):
            track.spoof_logged = True
            events.append(LogEvent("Unknown", "spoof", 0.0, track.spoof_live_sum / track.spoof_count))

        # unknown person: confirmed, and past the grace period
        if (not track.unknown_done and not track.known_logged
                and track.unknown_count >= CONFIRM_DETECTIONS
                and now - track.first_seen >= UNKNOWN_GRACE_SECONDS):
            event = self._log_unknown(track, now)
            if event:
                events.append(event)

        return events

    def _flush(self, track, now):
        """A track just ended. If an unknown face left before the grace period
        was up, log it now so quick passers-by are not lost."""
        if (not track.unknown_done and not track.known_logged
                and track.unknown_count >= CONFIRM_DETECTIONS):
            event = self._log_unknown(track, now)
            return [event] if event else []
        return []

    def _log_unknown(self, track, now):
        track.unknown_done = True

        emb = None
        if track.unknown_emb_sum is not None:
            emb = _unit(track.unknown_emb_sum)

        if emb is not None:
            # Same-looking unknown seen recently? Then it's the same visitor.
            for entry in self._unknown_entries:
                if (now - entry.last_seen <= UNKNOWN_DEDUPE_SECONDS
                        and float(np.dot(emb, entry.emb)) >= self.match_threshold):
                    track.unknown_entry = entry
                    entry.last_seen = now
                    return None
            entry = _UnknownEntry(emb, now)
            self._unknown_entries.append(entry)
            track.unknown_entry = entry

        return LogEvent(
            "Unknown", "unknown",
            track.unknown_sim_sum / track.unknown_count,
            track.unknown_live_sum / track.unknown_count,
        )
