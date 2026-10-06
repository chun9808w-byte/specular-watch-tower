import customtkinter as ctk

import database
import theme


class EventLogPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=theme.BG_MAIN)
        self.app = app
        self.filter_map = {}  # display label -> actual filter value

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(4, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=32, pady=(28, 4))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(header, text="Event Log", font=theme.FONT_TITLE,
                     text_color=theme.TEXT_PRIMARY).grid(row=0, column=0, sticky="w")
        ctk.CTkButton(header, text="Refresh", width=100, fg_color=theme.BG_CARD,
                      hover_color="#2a2e3d", command=self.refresh).grid(row=0, column=1, sticky="e")

        ctk.CTkLabel(self, text="Every face Recognition has seen — known, unknown, or spoof attempts",
                     font=theme.FONT_SUBTITLE, text_color=theme.TEXT_MUTED).grid(
            row=1, column=0, padx=32, pady=(0, 16), sticky="w")

        filter_row = ctk.CTkFrame(self, fg_color="transparent")
        filter_row.grid(row=2, column=0, sticky="ew", padx=32, pady=(0, 8))

        ctk.CTkLabel(filter_row, text="View by", font=theme.FONT_BODY,
                     text_color=theme.TEXT_MUTED).pack(side="left", padx=(0, 8))
        self.mode_var = ctk.StringVar(value="Session")
        ctk.CTkOptionMenu(
            filter_row, variable=self.mode_var, values=["Session", "Date", "Month"],
            fg_color=theme.BG_CARD, button_color=theme.ACCENT,
            button_hover_color=theme.ACCENT_HOVER, width=140,
            command=lambda _: self.refresh(),
        ).pack(side="left", padx=(0, 16))

        self.filter_var = ctk.StringVar(value="—")
        self.filter_menu = ctk.CTkOptionMenu(
            filter_row, variable=self.filter_var, values=["—"],
            fg_color=theme.BG_CARD, button_color=theme.ACCENT,
            button_hover_color=theme.ACCENT_HOVER, width=340,
            command=self.on_filter_selected,
        )
        self.filter_menu.pack(side="left")

        self.summary_label = ctk.CTkLabel(self, text="", font=theme.FONT_SUBTITLE, text_color=theme.TEXT_MUTED)
        self.summary_label.grid(row=3, column=0, padx=32, pady=(4, 12), sticky="w")

        self.list_frame = ctk.CTkScrollableFrame(self, fg_color=theme.BG_CARD, corner_radius=16)
        self.list_frame.grid(row=4, column=0, padx=32, pady=(0, 28), sticky="nsew")
        self.list_frame.grid_columnconfigure(4, weight=1)

    def on_show(self):
        self.refresh()

    def refresh(self):
        mode = self.mode_var.get()
        self.filter_map = {}
        values = []

        if mode == "Session":
            for session_id, count, first_date, first_time in database.list_event_sessions():
                label = f"{session_id}  —  {first_date} {first_time}  ({count} seen)"
                self.filter_map[label] = session_id
                values.append(label)
        elif mode == "Date":
            for d in database.list_event_dates():
                self.filter_map[d] = d
                values.append(d)
        else:  # Month
            for m in database.list_event_months():
                self.filter_map[m] = m
                values.append(m)

        if not values:
            self.filter_menu.configure(values=["—"])
            self.filter_var.set("—")
            self.summary_label.configure(text="")
            self._render_rows([])
            return

        self.filter_menu.configure(values=values)
        if self.filter_var.get() not in values:
            self.filter_var.set(values[0])
        self.on_filter_selected(self.filter_var.get())

    def on_filter_selected(self, label):
        value = self.filter_map.get(label)
        if not value:
            self._render_rows([])
            self.summary_label.configure(text="")
            return

        mode = self.mode_var.get()
        if mode == "Session":
            rows = database.get_events(session_id=value)
        elif mode == "Date":
            rows = database.get_events(date=value)
        else:
            rows = database.get_events(month=value)

        known_count = sum(1 for r in rows if r[1] == "known")
        unknown_count = sum(1 for r in rows if r[1] == "unknown")
        spoof_count = sum(1 for r in rows if r[1] == "spoof")
        unique_known = len({r[0] for r in rows if r[1] == "known"})
        self.summary_label.configure(
            text=(f"{len(rows)} total  —  {known_count} known ({unique_known} unique)  •  "
                  f"{unknown_count} unknown  •  {spoof_count} spoof attempts")
        )
        self._render_rows(rows)

    def _render_rows(self, rows):
        for widget in self.list_frame.winfo_children():
            widget.destroy()

        if not rows:
            ctk.CTkLabel(self.list_frame, text="No events recorded for this filter yet.",
                         font=theme.FONT_BODY, text_color=theme.TEXT_MUTED).grid(
                row=0, column=0, columnspan=5, padx=20, pady=20, sticky="w")
            return

        headers = ["Name", "Status", "Similarity", "Liveness", "When"]
        for col, text in enumerate(headers):
            ctk.CTkLabel(self.list_frame, text=text, font=theme.FONT_BOLD,
                         text_color=theme.TEXT_MUTED).grid(row=0, column=col, padx=12, pady=(12, 4), sticky="w")

        status_colors = {"known": theme.ACCENT, "unknown": theme.TEXT_MUTED, "spoof": theme.DANGER}

        for row_idx, (name, status, similarity, liveness_score, date, time_, session_id) in enumerate(rows, start=1):
            color = status_colors.get(status, theme.TEXT_MUTED)

            ctk.CTkLabel(self.list_frame, text=name, font=theme.FONT_BOLD,
                         text_color=theme.TEXT_PRIMARY).grid(row=row_idx, column=0, padx=12, pady=6, sticky="w")
            ctk.CTkLabel(self.list_frame, text=status.capitalize(), font=theme.FONT_BODY,
                         text_color=color).grid(row=row_idx, column=1, padx=12, pady=6, sticky="w")

            sim_text = "—" if status == "spoof" else f"{similarity * 100:.0f}%"
            ctk.CTkLabel(self.list_frame, text=sim_text, font=theme.FONT_BODY,
                         text_color=theme.TEXT_MUTED).grid(row=row_idx, column=2, padx=12, pady=6, sticky="w")

            ctk.CTkLabel(self.list_frame, text=f"{liveness_score * 100:.0f}%", font=theme.FONT_BODY,
                         text_color=theme.TEXT_MUTED).grid(row=row_idx, column=3, padx=12, pady=6, sticky="w")

            ctk.CTkLabel(self.list_frame, text=f"{date}  {time_}", font=theme.FONT_BODY,
                         text_color=theme.TEXT_MUTED).grid(row=row_idx, column=4, padx=12, pady=6, sticky="w")
