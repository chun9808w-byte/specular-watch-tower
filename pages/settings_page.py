import logging
import queue
import threading
from tkinter import messagebox

import customtkinter as ctk

import config as app_config
import theme


class SettingsPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=theme.BG_MAIN)
        self.app = app
        self._camera_results = queue.Queue()
        self._camera_busy = False
        self._camera_poll_id = None
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        # Navigation raises this outer page; only its contents should scroll.
        body = ctk.CTkScrollableFrame(self, fg_color=theme.BG_MAIN, corner_radius=0)
        body.grid(row=0, column=0, sticky="nsew")
        self.body = body

        ctk.CTkLabel(
            body, text="Settings", font=theme.FONT_TITLE, text_color=theme.TEXT_PRIMARY
        ).pack(padx=32, pady=(28, 4), anchor="w")
        ctk.CTkLabel(
            body,
            text="Choose which camera the app should use",
            font=theme.FONT_SUBTITLE,
            text_color=theme.TEXT_MUTED,
        ).pack(padx=32, pady=(0, 24), anchor="w")

        card = ctk.CTkFrame(body, fg_color=theme.BG_CARD, corner_radius=16)
        card.pack(padx=32, fill="x")

        ctk.CTkLabel(
            card,
            text="Camera Type",
            font=theme.FONT_BOLD,
            text_color=theme.TEXT_PRIMARY,
        ).grid(row=0, column=0, padx=20, pady=(20, 8), sticky="w")

        self.type_var = ctk.StringVar(value="USB / Built-in Camera")
        self.type_menu = ctk.CTkOptionMenu(
            card,
            variable=self.type_var,
            values=["USB / Built-in Camera", "IP Camera (RTSP)"],
            fg_color=theme.BG_MAIN,
            button_color=theme.ACCENT,
            button_hover_color=theme.ACCENT_HOVER,
            width=240,
            command=self.on_type_changed,
        )
        self.type_menu.grid(row=1, column=0, padx=20, pady=(0, 16), sticky="w")

        # --- USB section ---
        self.usb_frame = ctk.CTkFrame(card, fg_color="transparent")
        self.usb_frame.grid(row=2, column=0, padx=20, pady=(0, 8), sticky="w")

        self.camera_var = ctk.StringVar(value="Index 0")
        self.camera_menu = ctk.CTkOptionMenu(
            self.usb_frame,
            variable=self.camera_var,
            values=["Index 0"],
            fg_color=theme.BG_MAIN,
            button_color=theme.ACCENT,
            button_hover_color=theme.ACCENT_HOVER,
            width=200,
        )
        self.camera_menu.pack(side="left", padx=(0, 8))
        self.scan_button = ctk.CTkButton(
            self.usb_frame,
            text="Scan for Cameras",
            fg_color=theme.BG_MAIN,
            hover_color="#2a2e3d",
            command=self.scan_cameras,
        )
        self.scan_button.pack(side="left")

        # --- RTSP (IP camera) section ---
        self.rtsp_frame = ctk.CTkFrame(card, fg_color="transparent")
        self.rtsp_frame.grid(row=2, column=0, padx=20, pady=(0, 8), sticky="w")

        ctk.CTkLabel(
            self.rtsp_frame,
            text="Camera Name",
            font=theme.FONT_BODY,
            text_color=theme.TEXT_MUTED,
        ).grid(row=0, column=0, sticky="w", pady=(0, 2))
        self.rtsp_name_entry = ctk.CTkEntry(
            self.rtsp_frame, width=300, placeholder_text="e.g. Tapo C200"
        )
        self.rtsp_name_entry.grid(row=1, column=0, sticky="w", pady=(0, 10))

        ctk.CTkLabel(
            self.rtsp_frame,
            text="RTSP URL",
            font=theme.FONT_BODY,
            text_color=theme.TEXT_MUTED,
        ).grid(row=2, column=0, sticky="w", pady=(0, 2))
        self.rtsp_url_entry = ctk.CTkEntry(
            self.rtsp_frame,
            width=420,
            placeholder_text="rtsp://user:password@ip:554/stream1",
        )
        self.rtsp_url_entry.grid(row=3, column=0, sticky="w", pady=(0, 10))

        self.test_button = ctk.CTkButton(
            self.rtsp_frame,
            text="Test Connection",
            fg_color=theme.BG_MAIN,
            hover_color="#2a2e3d",
            command=self.test_rtsp,
        )
        self.test_button.grid(row=4, column=0, sticky="w")

        ctk.CTkButton(
            card,
            text="Save",
            fg_color=theme.ACCENT,
            hover_color=theme.ACCENT_HOVER,
            command=self.save,
        ).grid(row=3, column=0, padx=20, pady=(16, 20), sticky="w")

        self.hint = ctk.CTkLabel(
            body, text="", font=theme.FONT_BODY, text_color=theme.TEXT_MUTED
        )
        self.hint.pack(padx=32, pady=(12, 0), anchor="w")

        tuning = ctk.CTkFrame(body, fg_color=theme.BG_CARD, corner_radius=16)
        tuning.pack(padx=32, pady=20, fill="x")
        ctk.CTkLabel(
            tuning, text="Recognition & review settings", font=theme.FONT_BOLD
        ).grid(row=0, column=0, columnspan=2, padx=20, pady=14, sticky="w")
        self.pipeline_entries = {}
        labels = [
            ("match_threshold", "Identity score threshold"),
            ("match_margin", "Gap between similar identities"),
            ("live_threshold", "Minimum live score"),
            ("min_face_size", "Minimum native face pixels"),
            ("min_blur", "Minimum sharpness"),
            ("detection_width", "Detection width (CPU cost)"),
            ("ai_fps", "AI passes per second"),
            ("unknown_dwell_seconds", "Unknown dwell alert seconds"),
        ]
        for row, (key, label) in enumerate(labels, 1):
            ctk.CTkLabel(tuning, text=label, font=theme.FONT_BODY).grid(
                row=row, column=0, padx=20, pady=4, sticky="w"
            )
            entry = ctk.CTkEntry(tuning, width=100)
            entry.grid(row=row, column=1, padx=20, pady=4)
            self.pipeline_entries[key] = entry
        self.evidence_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            tuning, text="Save event face crops", variable=self.evidence_var
        ).grid(row=9, column=0, columnspan=2, padx=20, pady=12, sticky="w")
        ctk.CTkButton(
            tuning, text="Save Pipeline Settings", command=self.save_pipeline
        ).grid(row=10, column=0, columnspan=2, padx=20, pady=16, sticky="w")
        self.on_type_changed(self.type_var.get())

    def save_pipeline(self):
        try:
            updates = {
                key: float(entry.get()) for key, entry in self.pipeline_entries.items()
            }
            updates["save_evidence"] = self.evidence_var.get()
            app_config.save_config(updates)
            messagebox.showinfo(
                "Saved", "Restart the camera session to apply the settings."
            )
        except (ValueError, TypeError) as exc:
            messagebox.showerror("Invalid setting", str(exc))

    def on_show(self):
        cfg = app_config.load_config()
        for key, entry in self.pipeline_entries.items():
            entry.delete(0, "end")
            entry.insert(0, str(cfg[key]))
        self.evidence_var.set(cfg["save_evidence"])
        if cfg.get("camera_type") == "rtsp":
            self.type_var.set("IP Camera (RTSP)")
            self.rtsp_name_entry.delete(0, "end")
            self.rtsp_name_entry.insert(0, cfg.get("camera_name", ""))
            self.rtsp_url_entry.delete(0, "end")
            self.rtsp_url_entry.insert(0, cfg.get("camera_rtsp_url", ""))
        else:
            self.type_var.set("USB / Built-in Camera")
            self.camera_var.set(f"Index {cfg.get('camera_index', 0)}")

        self.on_type_changed(self.type_var.get())
        selected = f"Index {cfg.get('camera_index', 0)}"
        self.camera_menu.configure(values=[selected])
        self.camera_var.set(selected)
        # Opening Settings must not probe hardware or wait for a network stream.
        if not self._camera_busy:
            self.hint.configure(
                text="Use Scan for Cameras to discover other USB devices."
            )

    def on_type_changed(self, value):
        if value == "IP Camera (RTSP)":
            self.usb_frame.grid_remove()
            self.rtsp_frame.grid()
        else:
            self.rtsp_frame.grid_remove()
            self.usb_frame.grid()

    def _start_camera_task(self, kind, operation):
        if self._camera_busy:
            return
        if not app_config.CAMERA_LOCK.acquire(blocking=False):
            self.hint.configure(
                text="Camera is busy or closing. Stop the camera, then try again."
            )
            return
        self._camera_busy = True
        self.scan_button.configure(state="disabled")
        self.test_button.configure(state="disabled")
        self.hint.configure(
            text="Scanning for cameras..."
            if kind == "scan"
            else "Testing connection..."
        )
        worker = threading.Thread(
            target=self._run_camera_task, args=(kind, operation), daemon=True
        )
        try:
            worker.start()
        except RuntimeError:
            app_config.CAMERA_LOCK.release()
            self._camera_busy = False
            self.scan_button.configure(state="normal")
            self.test_button.configure(state="normal")
            self.hint.configure(text="Could not start the camera check. Try again.")
            return
        self._camera_poll_id = self.after(100, self._poll_camera_task)

    def _run_camera_task(self, kind, operation):
        # This worker never reads or changes Tk widgets.
        try:
            value = operation()
            error = None
        except Exception:
            logging.getLogger(__name__).exception("Settings camera check failed")
            value = None
            error = "Camera check failed. Check the device or URL, then try again."
        finally:
            app_config.CAMERA_LOCK.release()
        self._camera_results.put((kind, value, error))

    def _poll_camera_task(self):
        self._camera_poll_id = None
        try:
            kind, value, error = self._camera_results.get_nowait()
        except queue.Empty:
            self._camera_poll_id = self.after(100, self._poll_camera_task)
            return
        self._camera_busy = False
        self.scan_button.configure(state="normal")
        self.test_button.configure(state="normal")
        if error:
            self.hint.configure(text=error)
            return
        if kind == "scan":
            values = [f"Index {i}" for i in value]
            current = self.camera_var.get()
            # Keep the saved/manual index even if scanning cannot see it.
            if current not in values:
                values.insert(0, current)
            self.camera_menu.configure(values=values)
            self.hint.configure(
                text=f"Found {len(value)} USB camera(s)."
                if value
                else "No USB cameras found. Saved index kept."
            )
        else:
            self.hint.configure(
                text="Connected successfully."
                if value
                else "Could not connect — check the URL, credentials, and network."
            )

    def scan_cameras(self, silent=False):
        self._start_camera_task("scan", app_config.list_available_cameras)

    def test_rtsp(self):
        # Take a snapshot on the GUI thread before starting background I/O.
        url = self.rtsp_url_entry.get().strip()
        if not url:
            messagebox.showerror("Missing URL", "Enter an RTSP URL first.")
            return

        def check_connection():
            cap = None
            try:
                cap = app_config.open_camera(
                    {"camera_type": "rtsp", "camera_rtsp_url": url}
                )
                if cap is None or not cap.isOpened():
                    return False
                ok, frame = cap.read()
                return bool(ok and frame is not None)
            finally:
                if cap is not None:
                    cap.release()

        self._start_camera_task("rtsp", check_connection)

    def destroy(self):
        if self._camera_poll_id is not None:
            self.after_cancel(self._camera_poll_id)
            self._camera_poll_id = None
        super().destroy()

    def save(self):
        if self.type_var.get() == "IP Camera (RTSP)":
            url = self.rtsp_url_entry.get().strip()
            if not url:
                messagebox.showerror("Missing URL", "Enter an RTSP URL first.")
                return
            app_config.save_config(
                {
                    "camera_type": "rtsp",
                    "camera_rtsp_url": url,
                    "camera_name": self.rtsp_name_entry.get().strip() or "IP Camera",
                }
            )
            messagebox.showinfo("Saved", "Camera set to IP Camera (RTSP).")
        else:
            index = int(self.camera_var.get().replace("Index ", ""))
            app_config.save_config(
                {
                    "camera_type": "usb",
                    "camera_index": index,
                }
            )
            messagebox.showinfo("Saved", f"Camera set to USB index {index}.")
