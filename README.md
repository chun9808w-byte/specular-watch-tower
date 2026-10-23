SPECULAR WATCH TOWER v1.4 — CODE UPDATE

This small ZIP uses the models and database you already have.

1. Close the running app.
2. Extract this ZIP into your existing v1.3 project folder — the folder
   containing gui_app.py, faces.db and models.
3. Allow the existing code files to be replaced.
4. Leave your models folder, faces.db and config.json in that folder.
   They are deliberately not included in this update.
5. Run setup.bat to update dependencies, then run.bat.

New files engines/matching.py and engines/pipeline.py are required;
extract the whole ZIP, not just gui_app.py.

Existing registrations still work. To use five-angle enrollment, open
Manage Users -> Edit -> Recapture 5 Samples.

The first launch migrates your existing database and creates a backup
named faces.pre-v1.4.db.

--- PROJECT DOCUMENTATION ---

# Specular Watch Tower — v1.4

An offline desktop prototype that recognises enrolled faces, collects attendance,
and turns repeated camera observations into a reviewable security event log.
It uses your existing YuNet, SFace and MiniFASNetV2 models; no model was retrained.

## Run the upgraded project

1. Extract the ZIP into a new folder. It includes the database and camera settings
   from your uploaded v1.3 project.
2. Install Python 3.11 or 3.12 on Windows and enable **Add Python to PATH**.
3. Double-click **setup.bat**, then **run.bat**. The launchers work even when
   started from another working directory.
4. Open **Settings** and select the USB or RTSP camera. Both recognition and
   attendance now honour this camera selection.
5. In **Manage Users → Edit → Recapture 5 Samples**, update the existing users.
   Capture front, slight left, slight right, slight up, and slight down views.
   Exactly one face must be visible. Keep turns small enough to show both eyes.
6. Open **Recognition**. Press `q`, close its window, or click Stop to end it.
7. Open **Event Log** to inspect observations and saved crops. **Export CSV**
   exports only the records currently displayed.

Existing registrations still work with one sample. The first database migration
creates `faces.pre-v1.4.db` before adding the new tables/columns. Records are
preserved; legacy events have no evidence image. Canceling enrollment before
five captures saves nothing. Recapturing replaces that person's sample bank.

On Linux/macOS, create a virtual environment, install `requirements.txt`, and run
`python gui_app.py`. Windows is the team's primary target; Linux was used for
model and regression validation. A graphical display is required for the app.

## What changed

| Area | v1.4 behaviour |
| --- | --- |
| Enrollment | Five quality-checked, liveness-checked samples per person; removed the mismatch between mirrored enrollment and unmirrored recognition. |
| Similar identities | Normalised vectorised cosine matching, grouped by person, with a minimum gap between the top two identities. A close tie becomes **SIMILAR IDENTITIES**, rather than an automatic name. |
| Confirmation | Names and events require at least four agreeing observations and a majority in the last seven AI passes. Old votes expire; single-frame names are not presented as confirmed identities. |
| Liveness | Requires a stronger live score; weak model evidence becomes **LIVENESS UNCERTAIN**. A repeated low live score creates a **spoof observation for review**. |
| Face quality | Rejects faces that are too small, clipped, dark, bright or blurry before identification. |
| Zoom | Preview crops come from the original detected face. No second detection can substitute a neighbour's larger face, and digital enlargement does not change the native-pixel quality gate. |
| Evidence | Known, unknown, spoof, prolonged unknown presence and far-face observations can save a JPEG crop in SQLite with track, box and sharpness metadata. |
| Unknown visitors | Session-local `Visitor-001` labels, conservative short-term appearance deduplication, and an alert after 15 seconds of continuously observed, live unknown face evidence. |
| Attendance | Shares the same quality/liveness/matching pipeline, uses USB or RTSP, and requires five continuous seconds of confirmed close-face evidence per track. A missing, spoof, uncertain or stale observation resets the timer. |
| Camera | Only one camera mode can own the device at a time; latest-frame processing, stream reconnects, timestamped results, stale-frame suppression and visible errors. |
| Settings | Editable matching score/gap, liveness score, native face size, sharpness, detection width, AI rate, dwell alert duration and evidence capture. Restart the camera session to apply changes. |
| Review | Dashboard counts, saved evidence viewer, session/date/month and status filters, and CSV export. Cosine similarity is displayed as a score, not an accuracy percentage. |

## Default tuning

Defaults are provisional starting points, not measured accuracy guarantees.
Camera exposure, face distance, lighting, registration quality and the held-out
population all affect results. Settings missing from your old `config.json` use
these defaults; saving pipeline settings writes them to the configuration.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `match_threshold` | 0.40 | Lowest accepted identity cosine score |
| `match_margin` | 0.06 | Required gap from the best competing **person**, not another sample of the same person |
| `attendance_threshold` | 0.45 | Attendance also requires at least this score |
| `live_threshold` | 0.80 | Lowest score treated as live |
| `spoof_threshold` | 0.30 | Live score at/below this can become a spoof observation; middle scores are uncertain |
| `min_face_size` | 80 | Minimum width and height in native camera pixels, before zoom |
| `min_blur` | 25 | Laplacian variance measured on a 112×112 face crop |
| `detection_width` | 960 | Detection width, capped by the incoming image width |
| `ai_fps` | 8 | Maximum AI passes/second, independent of camera/display frame rate |
| `confirm_frames` / `vote_window` | 4 / 7 | Agreement and majority needed for confirmation |
| `unknown_grace_seconds` | 1.5 | Initial grace before an unknown visit event |
| `unknown_dwell_seconds` | 15 | Uninterrupted reliable unknown observations before a review alert |
| `attendance_dwell_seconds` | 5 | Continuous confirmed identity before attendance |
| `evidence_limit` | 1000 | Newest event crops retained; older event metadata remains |

Only the main tuning controls appear in Settings. Other values can be edited in
`config.json`. Invalid settings are rejected by the save function. A malformed
configuration file falls back to defaults. If CPU speed is insufficient, lower
`detection_width` toward 640 and `ai_fps` toward 4–6. Camera FPS is determined by
the device/network; these changes cannot guarantee 30 FPS capture.

Evidence retains native crop detail and is capped at 320 pixels on its longest
side. Far faces are logged as **far_face**, never as a verified known person or
spoof. The default evidence limit is a count limit, not encryption or a complete
privacy/retention system. Turning capture off affects future events only.

## Tests and evaluation

From the activated environment:

```bash
python -m unittest discover -s tests -v
python tools/check_models.py
```

Regression tests cover similar-identity rejection, multi-sample matching,
quality gating, temporal votes, expired tracks, spoof confirmation, unknown
visits/dwell, attendance interruptions, database migration/evidence retention,
camera ownership, RTSP source/timeouts and surfaced processing failures.
The model check runs actual inference through all three supplied binaries.

For image-level recognition measurement, create a CSV next to your held-out
photos:

```csv
image,expected
photos/person-a-front.jpg,Exact Enrolled Name
photos/person-a-side.jpg,Exact Enrolled Name
photos/unregistered-person.jpg,UNKNOWN
```

Then run:

```bash
python tools/evaluate_recognition.py manifest.csv --output recognition-results.csv
python tools/evaluate_recognition.py manifest.csv --output recognition-results.csv --liveness
```

Use new photos or separate recording sessions, not the same enrollment photos.
The tool reports correct known identities, wrong known identities, unknown faces
that were falsely named, and unusable images. Optional liveness output is kept
separate; it is not a measured liveness accuracy without labelled live/attack
examples. This still-image evaluator does not measure temporal tracking or
end-to-end attendance performance. It does not modify enrollment or attendance.

Before competition, test with consenting team members: multiple people in frame,
similar-looking people, an unregistered visitor, printed and screen photographs,
distance, dim lighting, movement, leaving/re-entering, and a disconnected stream.
Record correct matches, wrong identities, rejections, latency, and which attack
examples pass. Repeat with the same conditions for v1.3 versus v1.4. Tune on one
set and report results on a different held-out set.

## A useful competition demonstration

1. Register a consenting team member from five angles and show confirmed identity.
2. Have an unregistered volunteer enter; show their temporary visitor label.
3. Keep them clearly in frame for 15 seconds; show the dwell review alert.
4. Present a print or phone photo; show the observed liveness behaviour honestly.
5. Show a far face preview, then open the saved native crop in Event Log.
6. Inspect the observation timeline and export the displayed event records.

The contribution you can explain is the system around pretrained models:
quality-aware decisions, ambiguity rejection, temporal evidence, camera handling,
and a review workflow. These additions are not a claim of research novelty or
competition eligibility. Do not claim to have trained the supplied models or
claim improved accuracy without your held-out results.

## Limits

- Single RGB-camera anti-spoofing is fallible; photo/screen attacks can still
  pass, and real faces may be rejected. This is a prototype, not a security
  assurance. The supplied ONNX export has no preprocessing metadata; its
  original BGR float32 0–255 input and live class index 1 are retained. Verify
  the exact export source before changing preprocessing or class order.
- Short-term face tracking is not robust person tracking, re-identification,
  multi-camera handoff or persistent identity discovery. Similar-looking
  unknown faces may merge; crossing/occluded faces may swap tracks.
- Unknown dwell measures **continuously visible, quality-approved unknown face
  evidence**, not whole-body presence or proof of suspicious behaviour. Turning
  away, leaving the frame or uncertain evidence resets the dwell duration.
- Names are refreshed from SQLite about every two seconds. Stop camera modes
  before registering/editing users; changes start a new tracking history.
- Latest-frame display improves responsiveness but does not synchronise every
  box to the exact displayed image. Overlays older than 0.75 seconds are hidden.
  Extremely slow inference is discarded rather than used for attendance.
- No camera, Windows hardware, live hallway test, accuracy benchmark or
  real-world spoof benchmark was available in the development environment.
- Recognition also runs with no enrolled users, so unknown monitoring can be
  demonstrated. Attendance requires an enrollment gallery.

## Project structure

```text
gui_app.py                    desktop entry point
config.py                     validated settings and camera ownership
database.py                   enrollment samples, attendance, evidence/events
face_tracker.py               association, bounded votes, visitor/dwell events
engines/face_engine.py         YuNet, SFace, MiniFASNetV2 wrappers
engines/matching.py            normalised identity-aware gallery matching
engines/pipeline.py            shared native-image analysis
engines/recognition_engine.py  capture/AI/display threads
engines/attendance_engine.py   continuous attendance gate
pages/                        desktop screens
tools/                        model compatibility and held-out evaluation
tests/                        executable regression checks
models/                       your unchanged pretrained ONNX models
```

## Model attribution and local files

- YuNet and SFace: [OpenCV Zoo](https://github.com/opencv/opencv_zoo).
- MiniFASNetV2: [Minivision Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing).

The binaries are unchanged from the upload. Their exact distribution provenance
and applicable model/data licences should be checked with the original sources
before redistribution or submission. Camera credentials and face data are local
files; `.gitignore` excludes `config.json`, face databases, backup databases and
cached bytecode from future commits. This ZIP includes your existing local files
for continuity; it is your private working package.
