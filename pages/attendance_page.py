import queue
import threading
from datetime import datetime

import customtkinter as ctk

import database
import theme
from engines.attendance_engine import run_attendance


class AttendancePage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=theme.BG_MAIN)
        self.app = app
        self.stop_event = None
        self.thread = None
        self.messages = queue.Queue()
        self.last_error = ""
        self.session_id = None

        self.grid_columnconfigure(0, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=32, pady=(28, 4))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header,
            text="Collect Attendance",
            font=theme.FONT_TITLE,
            text_color=theme.TEXT_PRIMARY,
        ).grid(row=0, column=0, sticky="w")
        self.toggle_btn = ctk.CTkButton(
            header,
            text="Start",
            width=120,
            fg_color=theme.ACCENT,
            hover_color=theme.ACCENT_HOVER,
            command=self.toggle,
        )
        self.toggle_btn.grid(row=0, column=1, sticky="e")

        self.status_label = ctk.CTkLabel(
            self,
            text="No session running",
            font=theme.FONT_SUBTITLE,
            text_color=theme.TEXT_MUTED,
        )
        self.status_label.grid(row=1, column=0, padx=32, pady=(0, 8), sticky="w")

        info_card = ctk.CTkFrame(self, fg_color=theme.BG_CARD, corner_radius=16)
        info_card.grid(row=2, column=0, padx=32, pady=(8, 28), sticky="ew")
        ctk.CTkLabel(
            info_card,
            text=(
                "A person must stay in frame, live (not a photo/screen), and\n"
                "confidently matched for about 5 continuous seconds before\n"
                "they're logged present — once per person, per session.\n\n"
                "Press 'q' in the camera window, or click Stop here, to end the session."
            ),
            font=theme.FONT_BODY,
            text_color=theme.TEXT_MUTED,
            justify="left",
        ).pack(padx=20, pady=20, anchor="w")

    def toggle(self):
        if self.thread is not None and self.thread.is_alive():
            self.stop()
        else:
            self.start()

    def start(self):
        if not database.list_people():
            self.status_label.configure(
                text="No registered people yet — add someone in Manage Users first."
            )
            return

        label = ctk.CTkInputDialog(
            text="Name this session (optional, e.g. 'Morning Class'):",
            title="Start Attendance",
        ).get_input()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if label and label.strip():
            self.session_id = f"{label.strip()}__{timestamp}"
        else:
            self.session_id = f"session_{timestamp}"

        self.last_error = ""
        while not self.messages.empty():
            self.messages.get_nowait()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=run_attendance,
            args=(self.stop_event, self.session_id, self.messages),
            daemon=True,
        )
        self.thread.start()

        self.toggle_btn.configure(
            text="Stop", fg_color=theme.DANGER, hover_color=theme.DANGER_HOVER
        )
        self.status_label.configure(text=f"Session running: {self.session_id}")
        self._poll_thread()

    def stop(self):
        if self.stop_event is not None:
            self.stop_event.set()
        self.status_label.configure(text="Ending session...")

    def _poll_thread(self):
        while not self.messages.empty():
            self.last_error = self.messages.get_nowait()
            self.status_label.configure(text=self.last_error)
        if self.thread is not None and self.thread.is_alive():
            self.after(300, self._poll_thread)
        else:
            self.thread = None
            self.stop_event = None
            self.toggle_btn.configure(
                text="Start", fg_color=theme.ACCENT, hover_color=theme.ACCENT_HOVER
            )
            self.status_label.configure(
                text=self.last_error
                or (
                    f"Session ended: {self.session_id}"
                    if self.session_id
                    else "No session running"
                )
            )

    def on_leave(self):
        if self.thread is not None and self.thread.is_alive():
            self.stop()
