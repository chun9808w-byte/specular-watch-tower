import cv2 as cv
import customtkinter as ctk
from tkinter import messagebox

import config as app_config
import theme


class SettingsPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=theme.BG_MAIN)
        self.app = app

        ctk.CTkLabel(self, text="Settings", font=theme.FONT_TITLE,
                     text_color=theme.TEXT_PRIMARY).pack(padx=32, pady=(28, 4), anchor="w")
        ctk.CTkLabel(self, text="Choose which camera the app should use",
                     font=theme.FONT_SUBTITLE, text_color=theme.TEXT_MUTED).pack(padx=32, pady=(0, 24), anchor="w")

        card = ctk.CTkFrame(self, fg_color=theme.BG_CARD, corner_radius=16)
        card.pack(padx=32, fill="x")

        ctk.CTkLabel(card, text="Camera Type", font=theme.FONT_BOLD,
                     text_color=theme.TEXT_PRIMARY).grid(row=0, column=0, padx=20, pady=(20, 8), sticky="w")

        self.type_var = ctk.StringVar(value="USB / Built-in Camera")
        self.type_menu = ctk.CTkOptionMenu(
            card, variable=self.type_var,
            values=["USB / Built-in Camera", "IP Camera (RTSP)"],
            fg_color=theme.BG_MAIN, button_color=theme.ACCENT,
            button_hover_color=theme.ACCENT_HOVER, width=240,
            command=self.on_type_changed,
        )
        self.type_menu.grid(row=1, column=0, padx=20, pady=(0, 16), sticky="w")

        # --- USB section ---
        self.usb_frame = ctk.CTkFrame(card, fg_color="transparent")
        self.usb_frame.grid(row=2, column=0, padx=20, pady=(0, 8), sticky="w")

        self.camera_var = ctk.StringVar(value="Index 0")
        self.camera_menu = ctk.CTkOptionMenu(
            self.usb_frame, variable=self.camera_var, values=["Index 0"],
            fg_color=theme.BG_MAIN, button_color=theme.ACCENT,
            button_hover_color=theme.ACCENT_HOVER, width=200,
        )
        self.camera_menu.pack(side="left", padx=(0, 8))
        ctk.CTkButton(self.usb_frame, text="Scan for Cameras", fg_color=theme.BG_MAIN, hover_color="#2a2e3d",
                      command=self.scan_cameras).pack(side="left")

        # --- RTSP (IP camera) section ---
        self.rtsp_frame = ctk.CTkFrame(card, fg_color="transparent")
        self.rtsp_frame.grid(row=2, column=0, padx=20, pady=(0, 8), sticky="w")

        ctk.CTkLabel(self.rtsp_frame, text="Camera Name", font=theme.FONT_BODY,
                     text_color=theme.TEXT_MUTED).grid(row=0, column=0, sticky="w", pady=(0, 2))
        self.rtsp_name_entry = ctk.CTkEntry(self.rtsp_frame, width=300, placeholder_text="e.g. Tapo C200")
        self.rtsp_name_entry.grid(row=1, column=0, sticky="w", pady=(0, 10))

        ctk.CTkLabel(self.rtsp_frame, text="RTSP URL", font=theme.FONT_BODY,
                     text_color=theme.TEXT_MUTED).grid(row=2, column=0, sticky="w", pady=(0, 2))
        self.rtsp_url_entry = ctk.CTkEntry(self.rtsp_frame, width=420,
                                            placeholder_text="rtsp://user:password@ip:554/stream1")
        self.rtsp_url_entry.grid(row=3, column=0, sticky="w", pady=(0, 10))

        ctk.CTkButton(self.rtsp_frame, text="Test Connection", fg_color=theme.BG_MAIN, hover_color="#2a2e3d",
                      command=self.test_rtsp).grid(row=4, column=0, sticky="w")

        ctk.CTkButton(card, text="Save", fg_color=theme.ACCENT, hover_color=theme.ACCENT_HOVER,
                      command=self.save).grid(row=3, column=0, padx=20, pady=(16, 20), sticky="w")

        self.hint = ctk.CTkLabel(self, text="", font=theme.FONT_BODY, text_color=theme.TEXT_MUTED)
        self.hint.pack(padx=32, pady=(12, 0), anchor="w")

        self.on_type_changed(self.type_var.get())

    def on_show(self):
        cfg = app_config.load_config()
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
        if self.type_var.get() == "USB / Built-in Camera":
            self.scan_cameras(silent=True)

    def on_type_changed(self, value):
        if value == "IP Camera (RTSP)":
            self.usb_frame.grid_remove()
            self.rtsp_frame.grid()
        else:
            self.rtsp_frame.grid_remove()
            self.usb_frame.grid()

    def scan_cameras(self, silent=False):
        self.hint.configure(text="Scanning for cameras...")
        self.update_idletasks()
        available = app_config.list_available_cameras()
        if not available:
            self.hint.configure(text="No USB cameras found.")
            return
        values = [f"Index {i}" for i in available]
        self.camera_menu.configure(values=values)
        if self.camera_var.get() not in values:
            self.camera_var.set(values[0])
        self.hint.configure(text="" if silent else f"Found {len(available)} camera(s).")

    def test_rtsp(self):
        url = self.rtsp_url_entry.get().strip()
        if not url:
            messagebox.showerror("Missing URL", "Enter an RTSP URL first.")
            return
        self.hint.configure(text="Testing connection...")
        self.update_idletasks()

        cap = cv.VideoCapture(url, cv.CAP_FFMPEG)
        ok = cap.isOpened()
        if ok:
            ok, _ = cap.read()
        cap.release()

        self.hint.configure(
            text="Connected successfully." if ok
            else "Could not connect — check the URL, credentials, and that you're on the same network."
        )

    def save(self):
        if self.type_var.get() == "IP Camera (RTSP)":
            url = self.rtsp_url_entry.get().strip()
            if not url:
                messagebox.showerror("Missing URL", "Enter an RTSP URL first.")
                return
            app_config.save_config({
                "camera_type": "rtsp",
                "camera_rtsp_url": url,
                "camera_name": self.rtsp_name_entry.get().strip() or "IP Camera",
            })
            messagebox.showinfo("Saved", "Camera set to IP Camera (RTSP).")
        else:
            index = int(self.camera_var.get().replace("Index ", ""))
            app_config.save_config({
                "camera_type": "usb",
                "camera_index": index,
            })
            messagebox.showinfo("Saved", f"Camera set to USB index {index}.")