# Windows first-run setup and transfer

The recommended **Specula-Windows.zip** contains the app, frontend and model weights. The fresh sharing edition is **Specula-Friend-Setup.zip**, which omits saved cameras, enrolled people and local records. Runtime binaries are excluded. Run.cmd downloads CPU dependencies; CUDA is optional and explicit. The launchers download and prepare the dependencies this PC needs on first use, then reuse them on later launches. Use **Windows 10/11 x64**, a writable project folder and enough free space for downloaded libraries.

## First launch

1. Right-click the ZIP, choose **Extract All**, then open the extracted `Chokepoint-Face` folder.
2. Double-click **Run.cmd** with internet available.
3. Keep the window open while Python and dependencies download. Launch only one copy during setup.
4. When ready, the dashboard opens at http://127.0.0.1:8765. Keep the console open; Ctrl+C stops it.

Python stays inside the project; no global Python installation is required. CPU and GPU installations are stored separately under `.runtime-env/auto-cpu` and `.runtime-env/auto-gpu`. Interrupted downloads or setup errors remain visible in the console; retry the launcher after addressing the reported problem. Later launches reuse the prepared environment.

## Choose hardware

| Launcher | First-use setup and execution |
| --- | --- |
| `Run.cmd` | Prepare CPU mode on every computer, including NVIDIA systems. |
| `Run-CUDA.cmd` | Prepare the GPU runtime and require CUDA execution. |
| `Run.cmd -Mode cpu` | Prepare/use CPU-only mode. |

Optional CUDA setup uses the GPU lockfile and requires a compatible NVIDIA driver. Run.cmd never chooses or downloads NVIDIA libraries automatically. Use Run-CUDA.cmd only when CUDA is explicitly wanted. The launcher applies its device choice after loading saved settings.

Setup.cmd prepares CPU mode. Use `Setup.cmd gpu` for optional CUDA. TensorRT setup, controls and release shortcuts are retired; saved TensorRT preferences migrate to CPU without deleting installed libraries or caches.

## Make the next ZIP

Stop the app so its files represent the same point in time, then run:

```powershell
.\Transfer.cmd
```

The default transfer is lightweight: it includes application code, model weights, camera settings and local `data/` records, while excluding Python environments, downloaded CUDA/cuDNN/TensorRT libraries, logs and engine caches. SQLite files use SQLite's backup API. Extract the ZIP on the next PC and use **Run.cmd**; its first launch downloads that PC's dependencies.

Use `Transfer.cmd -Clean` to omit local records. Keep ordinary transfer ZIPs private: they include enrolled faces, galleries, attendance, camera addresses and any credentials saved in those addresses. Windows environment-variable credentials and files outside the project are not included. Reconfigure cameras if network addresses change or become unreachable.

For an optional larger archive that includes an already prepared runtime:

```powershell
.\Transfer.cmd -Offline -Mode gpu
.\Transfer.cmd -Offline -Mode cpu
```


## Paths and troubleshooting

Project-local model, gallery, output and cache paths are saved relatively. Legacy absolute paths from a coherent previous project location are migrated when loaded. External file paths keep their explicit locations; transfer external assets separately. Copying `.runtime-env` alone is not a supported transfer method.

- First-use downloads need internet and free disk space. Wait for completion in one console before launching again.
- For CUDA errors, confirm an NVIDIA GPU and compatible installed NVIDIA driver. A system CUDA toolkit alone does not establish application runtime compatibility.
- Use `Run.cmd -Port 8766` if port 8765 is occupied, then open http://127.0.0.1:8766. GPU launchers accept the same port/browser options.
- Use `-NoBrowser` for a headless launch. Keep the console open to see errors.
- Re-extract the complete ZIP if files are missing. Launching from inside Windows ZIP browsing extracts only the launcher.
- For camera failures, verify the stream address, credentials and network. A camera control webpage may not be its video stream.
- If a native Visual C++ runtime error remains after local setup, consult Microsoft's [x64 Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).

Throughput depends on the destination hardware and scene. MobileFaceNet and ArcFace R50 need separate enrollment galleries. The included model provenance and terms are recorded in `models/manifest.json`, optional catalogs and [MODELS.md](MODELS.md); InsightFace pretrained weights are restricted to non-commercial research.
