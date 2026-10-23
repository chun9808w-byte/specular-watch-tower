import customtkinter as ctk

import database
import theme


class ViewAttendancePage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=theme.BG_MAIN)
        self.app = app
        self.session_map = {}  # display label -> session_id

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=32, pady=(28, 4))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header,
            text="Attendance Records",
            font=theme.FONT_TITLE,
            text_color=theme.TEXT_PRIMARY,
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkButton(
            header,
            text="Refresh",
            width=100,
            fg_color=theme.BG_CARD,
            hover_color="#2a2e3d",
            command=self.refresh_sessions,
        ).grid(row=0, column=1, sticky="e")

        picker_row = ctk.CTkFrame(self, fg_color="transparent")
        picker_row.grid(row=1, column=0, sticky="ew", padx=32, pady=(0, 8))
        ctk.CTkLabel(
            picker_row,
            text="Session",
            font=theme.FONT_BODY,
            text_color=theme.TEXT_MUTED,
        ).pack(side="left", padx=(0, 8))
        self.session_var = ctk.StringVar(value="No sessions yet")
        self.session_menu = ctk.CTkOptionMenu(
            picker_row,
            variable=self.session_var,
            values=["No sessions yet"],
            fg_color=theme.BG_CARD,
            button_color=theme.ACCENT,
            button_hover_color=theme.ACCENT_HOVER,
            width=360,
            command=self.on_session_selected,
        )
        self.session_menu.pack(side="left")

        self.summary_label = ctk.CTkLabel(
            self, text="", font=theme.FONT_SUBTITLE, text_color=theme.TEXT_MUTED
        )
        self.summary_label.grid(row=2, column=0, padx=32, pady=(0, 12), sticky="w")

        self.list_frame = ctk.CTkScrollableFrame(
            self, fg_color=theme.BG_CARD, corner_radius=16
        )
        self.list_frame.grid(row=3, column=0, padx=32, pady=(0, 28), sticky="nsew")
        self.list_frame.grid_columnconfigure(1, weight=1)

    def on_show(self):
        self.refresh_sessions()

    def refresh_sessions(self):
        sessions = database.list_sessions()
        self.session_map = {}

        if not sessions:
            self.session_menu.configure(values=["No sessions yet"])
            self.session_var.set("No sessions yet")
            self.summary_label.configure(text="")
            self._render_rows([])
            return

        values = []
        for session_id, count, first_date, first_time in sessions:
            label = f"{session_id}  —  {first_date} {first_time}  ({count} present)"
            self.session_map[label] = session_id
            values.append(label)

        self.session_menu.configure(values=values)
        if self.session_var.get() not in values:
            self.session_var.set(values[0])
        self.on_session_selected(self.session_var.get())

    def on_session_selected(self, label):
        session_id = self.session_map.get(label)
        if not session_id:
            self._render_rows([])
            self.summary_label.configure(text="")
            return

        rows = database.get_attendance(session_id=session_id)
        self.summary_label.configure(
            text=f"{len(rows)} person(s) present in this session"
        )
        self._render_rows(rows)

    def _render_rows(self, rows):
        for widget in self.list_frame.winfo_children():
            widget.destroy()

        if not rows:
            ctk.CTkLabel(
                self.list_frame,
                text="No attendance recorded for this session yet.",
                font=theme.FONT_BODY,
                text_color=theme.TEXT_MUTED,
            ).grid(row=0, column=0, columnspan=2, padx=20, pady=20, sticky="w")
            return

        for row_idx, (name, date, time_, session_id) in enumerate(rows):
            ctk.CTkLabel(
                self.list_frame,
                text=name,
                font=theme.FONT_BOLD,
                text_color=theme.TEXT_PRIMARY,
            ).grid(row=row_idx, column=0, padx=(16, 8), pady=8, sticky="w")
            ctk.CTkLabel(
                self.list_frame,
                text=f"{date}  {time_}",
                font=theme.FONT_BODY,
                text_color=theme.TEXT_MUTED,
            ).grid(row=row_idx, column=1, padx=(8, 16), pady=8, sticky="e")
