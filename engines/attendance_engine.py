"""Attendance uses the same quality, liveness, identity, and camera pipeline."""


class AttendanceGate:
    def __init__(self, dwell_seconds=5.0, max_gap=0.75):
        self.dwell_seconds, self.max_gap = dwell_seconds, max_gap
        self.pending = {}  # track id -> (name, start, last seen)
        self.marked = set()

    def update(self, detections, now):
        seen, marked = set(), []
        for det in detections:
            if det.status != "known" or not det.reliable or not det.confirmed:
                continue
            tid = det.track_id
            seen.add(tid)
            prior = self.pending.get(tid)
            if prior is None or prior[0] != det.name or now - prior[2] > self.max_gap:
                prior = (det.name, now, now)
            self.pending[tid] = (det.name, prior[1], now)
            if det.name in self.marked:
                det.label = f"{det.name} CHECKED IN"
            elif now - prior[1] >= self.dwell_seconds:
                self.marked.add(det.name)
                marked.append(det.name)
                det.label = f"{det.name} PRESENT"
            else:
                det.label = (
                    f"{det.name} CHECK IN {self.dwell_seconds - (now - prior[1]):.1f}s"
                )
        # Every analyzed frame matters: a spoof, uncertain result or absence resets dwell.
        self.pending = {tid: data for tid, data in self.pending.items() if tid in seen}
        return marked


def run_attendance(stop_event, session_id, messages=None):
    from engines.recognition_engine import run_recognition

    return run_recognition(stop_event, messages, attendance_session=session_id)
