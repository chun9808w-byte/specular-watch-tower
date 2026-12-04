# CPU mode: short user test

Open http://127.0.0.1:8765 and start one camera. The normal Run.cmd / Setup.cmd now select CPU. This laptop also has a prepared `.venv`; it can run `python -m chokepoint dashboard --device cpu` using that environment's Python.

1. In Performance, check CPU, one active camera, preview/processing targets 20, inference stride 3, and batching off. The small face/body detectors use 416 inputs.
2. Let a person move in view for about a minute. Record incoming FPS, **preview FPS**, **AI FPS**, and laptop CPU usage. Preview targets 20; AI targets roughly 20/3 when the CPU keeps up. A 15+ preview result has not yet been measured. Incoming camera FPS may differ from the preview sampling rate.
3. An enrolled person faces the camera until green, then turns away. Check the green body/name remains and no face box floats. With two people overlapping, an unverified red body should wait for separation before confirmation.
4. Leave for five seconds and return: Audit Log should show one ENTERED entry for the same session. Expiry after 15 minutes without sighting or clean app shutdown creates a separate completed summary. Exit time means last verified sighting, not proof of physical departure.
5. Open Reviews and choose **Enlarge face/view** on a saved image. It runs only on request, up to 2x and a 1280px longest side. Originals stay available. This is interpolation for manual inspection; it cannot reliably recover missing facial detail and never authorizes anyone.

Send back: camera/source resolution, incoming/preview/AI FPS, CPU percentage, and which step failed, if any. Use screenshots if convenient; keep camera passwords out of them.

The runtime keeps one pending AI frame, drops superseded work, and only extrapolates body boxes briefly for display. Stale overlays are hidden after reconnect, identity-policy changes, or a prolonged inference gap. Extra camera streams and oversized previews increase load. Raspberry Pi installation and hardware tuning remain future work.
