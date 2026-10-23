# Validation — v1.4

- 45 automated regression tests passed with `python -m unittest discover -s tests -v`.
- Ruff syntax, undefined-name, unused-import and import-order checks passed.
- All Python files compiled successfully.
- Actual YuNet, SFace (128-D) and MiniFASNetV2 inference smoke checks passed with the supplied binaries.
- Both original enrollment photos passed a real-model pipeline integration check through detection, quality, liveness, matching, track confirmation and the attendance gate.
- The held-out-image evaluation tool was smoke-tested on the two original enrollment photos. This is an evaluator compatibility check, **not an accuracy benchmark**.
- Migration was tested on a disposable copy of the supplied database: two people, two attendance records and 56 events were preserved. Legacy-schema migration, pre-upgrade backup and repeated initialization were tested separately.
- Model hashes are identical to v1.3. The shipped faces.db bytes are unchanged; migration and backup happen at first launch.

Test runtime: Linux, Python 3.12, OpenCV 4.14.0, ONNX Runtime 1.30.0, NumPy 2.3.5 and CustomTkinter 5.2.2.

Not verified here: Windows launcher execution, real USB/RTSP capture, the GUI's visual layout, actual recognition accuracy, crowded/crossing-face tracking, or real photo/screen spoof resistance. A virtual display could not be connected in the available environment. GUI code compiles and page imports pass; a visual and live-camera run on the team's PC is still required.

Defaults are provisional. Improved accuracy is not claimed. Test with held-out people, poses and recording sessions before reporting competition results.
