# Face Attendance System

A real-time, fully offline face recognition attendance system with a GUI —
detection (YuNet), recognition (SFace), and liveness/anti-spoofing
(MiniFASNetV2), backed by a local SQLite database.

## Features
- **Manage Users** — register, view, rename, retake photo, or delete a person
- **Recognition** — live identity check only, no logging (for testing/demo)
- **Collect Attendance** — timed, liveness-checked check-in, grouped into sessions
- **View Attendance** — browse past sessions and who checked in
- **Settings** — use a USB/built-in webcam, or an RTSP IP camera (e.g. a Tapo C200)

## Requirements
- Windows 10/11
- [Python 3.11](https://www.python.org/downloads/) (tick "Add Python to PATH" during install)
- [Git](https://git-scm.com/downloads)
- A webcam, or an IP camera that supports RTSP, on the same network

## Setup (one time only)

1. Clone the repo:
   ```bat
   git clone <your-repo-url>
   cd <repo-folder>
   ```
2. Double-click **`setup.bat`** — it creates a virtual environment and
   installs everything needed. This can take a few minutes the first time.

## Running the app

Double-click **`run.bat`** any time. No need to re-run setup.

## First-run checklist

1. Go to **Settings** — choose your camera (Scan for USB cameras, or enter
   an RTSP URL for an IP camera) and click Save.
2. Go to **Manage Users** — click **+ Register New** to add at least one
   person.
3. Try **Recognition** to confirm it identifies you correctly.
4. Use **Collect Attendance** to start a real session.

Your registered faces (`faces.db`) and camera settings (`config.json`) are
personal to your machine — they're created automatically on first run and
are not part of the repo, so cloning this fresh won't carry over anyone
else's data.

## Project structure

```
gui_app.py               entry point — run this
theme.py                 shared colors/fonts for the GUI
config.py                camera settings (USB or RTSP)
database.py              SQLite: registered people + attendance records
face_engine.py           detection + recognition, used by Manage Users
recognition_engine.py    live recognition loop (opens its own window)
attendance_engine.py     attendance-collection loop (5s confirm + liveness)
pages/                   one file per GUI screen
models/                  the three ONNX models (detection, recognition, anti-spoof)
requirements.txt         Python dependencies
setup.bat / run.bat      one-time setup / everyday launch
```
