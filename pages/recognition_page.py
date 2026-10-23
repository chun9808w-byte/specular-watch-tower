import queue
import threading

import customtkinter as ctk

import theme
from engines.recognition_engine import run_recognition


class RecognitionPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=theme.BG_MAIN)
        self.app = app
        self.stop_event = None
        self.thread = None
        self.messages = queue.Queue()
        self.last_error = ""

        self.grid_columnconfigure(0, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=32, pady=(28, 4))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header,
            text="Recognition",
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
            text="Camera is off",
            font=theme.FONT_SUBTITLE,
            text_color=theme.TEXT_MUTED,
        )
        self.status_label.grid(row=1, column=0, padx=32, pady=(0, 8), sticky="w")

        info_card = ctk.CTkFrame(self, fg_color=theme.BG_CARD, corner_radius=16)
        info_card.grid(row=2, column=0, padx=32, pady=(8, 28), sticky="ew")
        ctk.CTkLabel(
            info_card,
            text=(
                "Clicking Start opens the recognition camera in its own window,\n"
                "with confirmed identity labels, liveness checks and face previews.\n"
                "Unknown visitors, spoof alerts and prolonged unknown presence\n"
                "are saved in Event Log with reviewable evidence.\n\n"
                "Press 'q' in that window, or click Stop here, to close it."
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
        self.last_error = ""
        while not self.messages.empty():
            self.messages.get_nowait()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=run_recognition, args=(self.stop_event, self.messages), daemon=True
        )
        self.thread.start()

        self.toggle_btn.configure(
            text="Stop", fg_color=theme.DANGER, hover_color=theme.DANGER_HOVER
        )
        self.status_label.configure(
            text="Recognition window open — press 'q' in it, or click Stop here."
        )
        self._poll_thread()

    def stop(self):
        if self.stop_event is not None:
            self.stop_event.set()
        self.status_label.configure(text="Closing camera...")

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
            self.status_label.configure(text=self.last_error or "Camera is off")

    def on_leave(self):
        if self.thread is not None and self.thread.is_alive():
            self.stop()
