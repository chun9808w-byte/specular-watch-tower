# Specula · Start here

1. Right-click **Specula-Windows.zip** and choose **Extract All**.
2. Open the extracted **Chokepoint-Face** folder and double-click **Run.cmd**.
3. On the first launch, keep that window open and wait while it downloads Python and the dependencies for this PC. **Internet is required once. Do not launch another copy while setup is running.**
4. The dashboard opens at **http://127.0.0.1:8765** when ready. Keep the console open; Ctrl+C stops the app. Later launches reuse the installed files.

The ZIP contains the app and model weights. **Run.cmd** and **Setup.cmd** prepare a project-local CPU runtime, including on NVIDIA computers. Internet is needed for the first setup; no global Python installation is required. Use a writable folder on Windows 10/11 x64.

## CPU mode

Fresh settings use one active camera, small 416-pixel detector inputs, an inference stride of 3, and a separate 20 FPS preview limit. Preview speed depends on your camera and computer; check measured preview and inference rates in Performance. The CPU preset selects SCRFD 2.5G and MobileFaceNet. A different recognition model requires its matching enrollment gallery.

TensorRT is retired from setup and dashboard choices. Saved TensorRT device settings load as CPU. Older TensorRT shortcuts redirect to CPU and are omitted from new releases; existing runtime files and engine caches are left untouched.

Optional **Run-CUDA.cmd** explicitly prepares the CUDA runtime and requires a compatible NVIDIA GPU and driver. Ordinary Run.cmd does not download NVIDIA libraries. Check the active provider in Performance after model initialization.

**Specula-Friend-Setup.zip** is the fresh sharing edition: app, models and launchers without saved cameras, enrolled people, attendance or credentials. Add cameras and enroll people on that laptop after launch.

## Move the app again

Stop the app, then double-click **Transfer.cmd**. It creates a lightweight ZIP under **dist/** with the app, models, camera settings, enrolled people, gallery and local records. Installed environments and engine caches are excluded. On the next PC, **Extract All** and run **Run.cmd**; that PC downloads its own runtime on first use.

Use `Transfer.cmd -Clean` to omit private local records. Keep a transfer ZIP private: saved camera addresses can contain credentials, and enrolled faces and records are included. External files and credentials supplied through Windows environment variables are not transferred. Camera addresses must remain reachable from the new PC.

For an optional large ZIP with an already prepared runtime, use `Transfer.cmd -Offline`. Add `-Mode gpu` or `-Mode cpu` to choose that runtime. An offline GPU bundle still needs a compatible NVIDIA driver on the destination. Engine caches are excluded.

## Other controls

**Camera tracking** provides the immediate auto-tracking toggle and movement controls. Automatic corrections use the configured maximum step near an image edge and smaller steps near the center. The center deadzone controls when corrections start; it does not change face-recognition thresholds.

For supported ONVIF cameras, Specula captures the current camera position before the first movement in a dashboard run. Aim the camera at the chokepoint before starting it. Automatic following lasts at most **5 seconds** before returning to that starting position, even if an unrecognized person is still visible. Travel back takes additional time. After confirming arrival, it holds the starting view for **5 seconds** before another follow. Changing targets does not restart the scan timer. You can adjust both times in **Camera tracking**. The idle-return setting can also send it home sooner when a target disappears.

Home is also available in Manual controls. No camera preset is required. Stopping/restarting the stream or adjusting movement settings keeps this original position; relaunching the dashboard captures a new one. Manual controls temporarily override automatic scanning. Keep the Tapo app's own Motion Tracking off.

Every camera card in **Overview** and **Cameras** has a **Fullscreen** button. Click it to enlarge that camera with its live detection overlays; use **Exit fullscreen** or **Esc** to return to the grid.

**Setup.cmd** prepares/checks the local runtime without requiring a system Python installation. Use `Setup.cmd gpu` only for optional CUDA setup.

Use `Run.cmd -Port 8766` if port 8765 is occupied, or `Run.cmd -NoBrowser` to launch without opening a browser. See [complete setup and troubleshooting](docs/PORTABLE_SETUP.md).

Add cameras in **Cameras** and enroll people in **People**. See [dashboard](docs/DASHBOARD.md), [lab modules and Telegram](docs/LAB_MODULES.md), [body tracking](docs/BODY_TRACKING.md) and [acceleration controls](docs/ACCELERATION.md).

The included InsightFace pretrained weights have non-commercial research terms; see [model provenance and terms](docs/MODELS.md) and `models/manifest.json`.
