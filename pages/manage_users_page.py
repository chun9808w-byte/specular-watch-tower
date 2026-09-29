import cv2 as cv
import numpy as np
from PIL import Image
import customtkinter as ctk
from tkinter import messagebox

import database
import config as app_config
import theme


class CaptureDialog(ctk.CTkToplevel):
    """Shared webcam-capture window used for both Register and Retake photo."""

    def __init__(self, master, engine, on_captured):
        super().__init__(master)
        self.title("Capture Photo")
        self.geometry("560x520")
        self.resizable(False, False)
        self.configure(fg_color=theme.BG_MAIN)
        self.engine = engine
        self.on_captured = on_captured
        self.cap = None
        self.latest_frame = None
        self.latest_faces = None
        self.running = True

        self.video_label = ctk.CTkLabel(self, text="", fg_color=theme.BG_CARD, corner_radius=12)
        self.video_label.pack(padx=20, pady=(20, 10), fill="both", expand=True)

        self.hint = ctk.CTkLabel(self, text="Position your face in the frame",
                                  font=theme.FONT_BODY, text_color=theme.TEXT_MUTED)
        self.hint.pack(pady=(0, 8))

        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.pack(pady=(0, 20))
        ctk.CTkButton(btn_row, text="Capture", width=140, fg_color=theme.ACCENT,
                      hover_color=theme.ACCENT_HOVER, command=self.capture).pack(side="left", padx=8)
        ctk.CTkButton(btn_row, text="Cancel", width=140, fg_color=theme.BG_CARD,
                      hover_color="#2a2e3d", command=self.close).pack(side="left", padx=8)

        cfg = app_config.load_config()
        self.cap = app_config.open_camera(cfg)
        if not self.cap.isOpened():
            messagebox.showerror("Camera error", "Could not open the selected camera. Check Settings.")
            self.after(10, self.close)
            return

        self.protocol("WM_DELETE_WINDOW", self.close)
        self._update_frame()

    def _update_frame(self):
        if not self.running:
            return
        ok, frame = self.cap.read()
        if ok:
            frame = cv.flip(frame, 1)
            faces = self.engine.detect(frame)
            self.latest_frame = frame
            self.latest_faces = faces

            display = frame.copy()
            if faces is not None:
                for f in faces:
                    x, y, w, h = f[:4].astype(int)
                    cv.rectangle(display, (x, y), (x + w, y + h), (240, 201, 76), 2)

            rgb = cv.cvtColor(display, cv.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(520, 390))
            self.video_label.configure(image=ctk_img, text="")
            self.video_label.image = ctk_img

        self.after(20, self._update_frame)

    def capture(self):
        if self.latest_faces is None or len(self.latest_faces) == 0:
            self.hint.configure(text="No face detected — try again", text_color=theme.DANGER)
            return

        largest = max(self.latest_faces, key=lambda f: f[2] * f[3])
        embedding = self.engine.embed(self.latest_frame, largest)
        ok, buffer = cv.imencode(".jpg", self.latest_frame)
        if not ok:
            self.hint.configure(text="Capture failed — try again", text_color=theme.DANGER)
            return

        self.on_captured(buffer.tobytes(), embedding)
        self.close()

    def close(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
        self.destroy()


class ManageUsersPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=theme.BG_MAIN)
        self.app = app
        self.engine = app.engine

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=32, pady=(28, 4))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(header, text="Manage Users", font=theme.FONT_TITLE,
                     text_color=theme.TEXT_PRIMARY).grid(row=0, column=0, sticky="w")
        ctk.CTkButton(header, text="+ Register New", fg_color=theme.ACCENT,
                      hover_color=theme.ACCENT_HOVER, height=38,
                      command=self.register_new).grid(row=0, column=1, sticky="e")

        ctk.CTkLabel(self, text="View, edit, or remove registered people",
                     font=theme.FONT_SUBTITLE, text_color=theme.TEXT_MUTED).grid(
            row=1, column=0, padx=32, pady=(0, 16), sticky="w")

        self.list_frame = ctk.CTkScrollableFrame(self, fg_color=theme.BG_CARD, corner_radius=16)
        self.list_frame.grid(row=2, column=0, padx=32, pady=(0, 28), sticky="nsew")
        self.list_frame.grid_columnconfigure(1, weight=1)

    def on_show(self):
        self.refresh_list()

    def refresh_list(self):
        for widget in self.list_frame.winfo_children():
            widget.destroy()

        people = database.list_people()
        if not people:
            ctk.CTkLabel(self.list_frame, text="No one registered yet. Click '+ Register New' to add someone.",
                         font=theme.FONT_BODY, text_color=theme.TEXT_MUTED).grid(
                row=0, column=0, columnspan=4, padx=20, pady=20, sticky="w")
            return

        for row_idx, (pid, name, created_at) in enumerate(people):
            ctk.CTkLabel(self.list_frame, text=name, font=theme.FONT_BOLD,
                         text_color=theme.TEXT_PRIMARY).grid(
                row=row_idx, column=0, padx=(16, 8), pady=10, sticky="w")
            ctk.CTkLabel(self.list_frame, text=created_at[:19].replace("T", "  "), font=theme.FONT_BODY,
                         text_color=theme.TEXT_MUTED).grid(row=row_idx, column=1, padx=8, pady=10, sticky="w")

            btn_frame = ctk.CTkFrame(self.list_frame, fg_color="transparent")
            btn_frame.grid(row=row_idx, column=2, padx=(8, 16), pady=6, sticky="e")

            ctk.CTkButton(btn_frame, text="View", width=64, height=30, fg_color=theme.BG_MAIN,
                          hover_color="#2a2e3d",
                          command=lambda pid=pid: self.view_person(pid)).pack(side="left", padx=4)
            ctk.CTkButton(btn_frame, text="Edit", width=64, height=30, fg_color=theme.BG_MAIN,
                          hover_color="#2a2e3d",
                          command=lambda pid=pid: self.edit_person(pid)).pack(side="left", padx=4)
            ctk.CTkButton(btn_frame, text="Delete", width=64, height=30, fg_color=theme.DANGER,
                          hover_color=theme.DANGER_HOVER,
                          command=lambda pid=pid, name=name: self.delete_person(pid, name)).pack(side="left", padx=4)

    def register_new(self):
        name = ctk.CTkInputDialog(text="Enter the person's name:", title="Register New").get_input()
        if not name:
            return
        name = name.strip()
        if not name:
            return

        def on_captured(image_bytes, embedding):
            if database.add_person(name, image_bytes, embedding):
                self.refresh_list()
            else:
                messagebox.showerror("Name taken", f"'{name}' already exists. Use Edit instead.")

        CaptureDialog(self.app, self.engine, on_captured)

    def view_person(self, pid):
        row = database.get_person_by_id(pid)
        if not row:
            return
        _, name, image_bytes, _, _ = row

        top = ctk.CTkToplevel(self.app)
        top.title(name)
        top.geometry("420x460")
        top.configure(fg_color=theme.BG_MAIN)

        nparr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv.imdecode(nparr, cv.IMREAD_COLOR)
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(380, 380))

        photo_label = ctk.CTkLabel(top, text="", image=ctk_img)
        photo_label.pack(padx=20, pady=20)
        photo_label.image = ctk_img
        ctk.CTkLabel(top, text=name, font=theme.FONT_BOLD, text_color=theme.TEXT_PRIMARY).pack()

    def edit_person(self, pid):
        row = database.get_person_by_id(pid)
        if not row:
            return
        _, current_name, _, _, _ = row

        top = ctk.CTkToplevel(self.app)
        top.title(f"Edit {current_name}")
        top.geometry("360x260")
        top.configure(fg_color=theme.BG_MAIN)

        ctk.CTkLabel(top, text="Name", font=theme.FONT_BODY,
                     text_color=theme.TEXT_MUTED).pack(padx=20, pady=(24, 4), anchor="w")
        name_entry = ctk.CTkEntry(top, width=300)
        name_entry.insert(0, current_name)
        name_entry.pack(padx=20)

        def save_name():
            new_name = name_entry.get().strip()
            if new_name and database.update_name(pid, new_name):
                top.destroy()
                self.refresh_list()
            else:
                messagebox.showerror("Update failed", "Name may be empty or already taken.")

        def retake_photo():
            def on_captured(image_bytes, embedding):
                database.update_photo(pid, image_bytes, embedding)
                self.refresh_list()
            top.destroy()
            CaptureDialog(self.app, self.engine, on_captured)

        ctk.CTkButton(top, text="Save Name", fg_color=theme.ACCENT, hover_color=theme.ACCENT_HOVER,
                      command=save_name).pack(padx=20, pady=(20, 8), fill="x")
        ctk.CTkButton(top, text="Retake Photo", fg_color=theme.BG_CARD, hover_color="#2a2e3d",
                      command=retake_photo).pack(padx=20, pady=8, fill="x")

    def delete_person(self, pid, name):
        if messagebox.askyesno("Delete", f"Permanently delete '{name}'?"):
            database.delete_person(pid)
            self.refresh_list()
