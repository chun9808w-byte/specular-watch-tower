"""Review session observations, their evidence, and export the visible records."""

import csv
import io
import json
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image

import database
import theme


class EventLogPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=theme.BG_MAIN)
        self.app, self.filter_map, self.rows = app, {}, []
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(4, weight=1)
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=32, pady=(28, 4))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(header, text="Event Review", font=theme.FONT_TITLE).grid(
            row=0, column=0, sticky="w"
        )
        ctk.CTkButton(header, text="Refresh", width=90, command=self.refresh).grid(
            row=0, column=1, padx=5
        )
        ctk.CTkButton(
            header, text="Export CSV", width=100, command=self.export_csv
        ).grid(row=0, column=2, padx=5)
        ctk.CTkLabel(
            self,
            text="Known, unknown, spoof and dwell observations — select View to inspect evidence",
            font=theme.FONT_BODY,
            text_color=theme.TEXT_MUTED,
        ).grid(row=1, column=0, padx=32, pady=12, sticky="w")
        filters = ctk.CTkFrame(self, fg_color="transparent")
        filters.grid(row=2, column=0, padx=32, sticky="ew")
        self.mode_var = ctk.StringVar(value="Session")
        ctk.CTkOptionMenu(
            filters,
            variable=self.mode_var,
            values=["Session", "Date", "Month"],
            width=110,
            command=lambda _: self.refresh(),
        ).pack(side="left", padx=(0, 8))
        self.filter_var = ctk.StringVar(value="—")
        self.filter_menu = ctk.CTkOptionMenu(
            filters,
            variable=self.filter_var,
            values=["—"],
            width=240,
            command=self.on_filter_selected,
        )
        self.filter_menu.pack(side="left", padx=(0, 8))
        self.status_var = ctk.StringVar(value="All")
        ctk.CTkOptionMenu(
            filters,
            variable=self.status_var,
            width=145,
            values=["All", "known", "unknown", "spoof", "unknown_dwell", "far_face"],
            command=lambda _: self.on_filter_selected(self.filter_var.get()),
        ).pack(side="left")
        self.summary_label = ctk.CTkLabel(
            self, text="", font=theme.FONT_BODY, text_color=theme.TEXT_MUTED
        )
        self.summary_label.grid(row=3, column=0, padx=32, pady=12, sticky="w")
        self.list_frame = ctk.CTkScrollableFrame(
            self, fg_color=theme.BG_CARD, corner_radius=16
        )
        self.list_frame.grid(row=4, column=0, padx=32, pady=(0, 28), sticky="nsew")
        self.list_frame.grid_columnconfigure(0, weight=1)

    def on_show(self):
        self.refresh()

    def refresh(self):
        mode = self.mode_var.get()
        self.filter_map = {}
        if mode == "Session":
            options = [
                (f"{sid} ({count})", sid)
                for sid, count, _, _ in database.list_event_sessions()
            ]
        elif mode == "Date":
            options = [(v, v) for v in database.list_event_dates()]
        else:
            options = [(v, v) for v in database.list_event_months()]
        self.filter_map = dict(options)
        values = list(self.filter_map) or ["—"]
        self.filter_menu.configure(values=values)
        if self.filter_var.get() not in values:
            self.filter_var.set(values[0])
        self.on_filter_selected(self.filter_var.get())

    def on_filter_selected(self, label):
        value = self.filter_map.get(label)
        key = {"Session": "session_id", "Date": "date", "Month": "month"}[
            self.mode_var.get()
        ]
        rows = database.get_event_records(**{key: value}) if value else []
        status = self.status_var.get()
        self.rows = [r for r in rows if status == "All" or r[2] == status]
        alerts = sum(r[2] in ("spoof", "unknown_dwell") for r in self.rows)
        self.summary_label.configure(
            text=f"{len(self.rows)} displayed | {alerts} review alerts | newest 500 per filter"
        )
        self._render_rows(self.rows)

    def _render_rows(self, rows):
        for widget in self.list_frame.winfo_children():
            widget.destroy()
        if not rows:
            ctk.CTkLabel(
                self.list_frame,
                text="No observations for this filter.",
                text_color=theme.TEXT_MUTED,
            ).grid(row=0, column=0, columnspan=6, padx=20, pady=20)
            return
        for col, label in enumerate(
            [
                "Person / Track",
                "Observation",
                "Cosine / Live",
                "When",
                "Dwell",
                "Evidence",
            ]
        ):
            ctk.CTkLabel(
                self.list_frame,
                text=label,
                font=("Segoe UI", 12, "bold"),
                text_color=theme.TEXT_MUTED,
            ).grid(row=0, column=col, padx=8, pady=10, sticky="w")
        colors = {
            "known": theme.ACCENT,
            "spoof": theme.DANGER,
            "unknown_dwell": theme.DANGER,
        }
        for row, record in enumerate(rows, 1):
            eid, name, status, sim, live, date, time_, _sid, tid, duration = record
            label = {"unknown_dwell": "Unknown dwell", "far_face": "Far face"}.get(
                status, status.capitalize()
            )
            score = (
                f"{sim:.2f} / {live:.2f}"
                if status in ("known", "unknown", "unknown_dwell")
                else (f"— / {live:.2f}" if status == "spoof" else "—")
            )
            values = [
                f"{name}\nT{tid}" if tid else name,
                label,
                score,
                f"{date}\n{time_}",
                f"{duration:.1f}s" if duration else "—",
            ]
            for col, text in enumerate(values):
                ctk.CTkLabel(
                    self.list_frame,
                    text=text,
                    font=("Segoe UI", 12),
                    text_color=colors.get(status, theme.TEXT_PRIMARY)
                    if col == 1
                    else theme.TEXT_PRIMARY,
                ).grid(row=row, column=col, padx=8, pady=6, sticky="w")
            ctk.CTkButton(
                self.list_frame,
                text="View",
                width=55,
                height=28,
                command=lambda eid=eid: self.view_evidence(eid),
            ).grid(row=row, column=5, padx=8, pady=6)

    def view_evidence(self, event_id):
        result = database.get_event_evidence(event_id)
        if not result:
            return
        evidence, details = result
        top = ctk.CTkToplevel(self.app)
        top.title(f"Observation {event_id}")
        top.geometry("470x520")
        if evidence:
            img = Image.open(io.BytesIO(evidence)).convert("RGB")
            img.thumbnail((420, 320))
            picture = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
            label = ctk.CTkLabel(top, text="", image=picture)
            label.image = picture
            label.pack(padx=20, pady=20)
        else:
            ctk.CTkLabel(
                top, text="No crop saved (legacy, disabled or retention limit)."
            ).pack(pady=30)
        try:
            detail = json.loads(details or "{}")
        except ValueError:
            detail = {}
        text = (
            "Native face crop for human review.\nScores are model outputs, not accuracy percentages.\n\n"
            f"Reason: {detail.get('reason') or '—'}\nSharpness: {detail.get('sharpness', '—')}\n"
            f"Observed seconds: {detail.get('observed_seconds', '—')}\nBox: {detail.get('box', '—')}"
        )
        ctk.CTkLabel(top, text=text, justify="left", wraplength=420).pack(
            padx=20, pady=10
        )

    def export_csv(self):
        if not self.rows:
            messagebox.showinfo("Export", "No displayed records to export.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile="watch-tower-events.csv",
            filetypes=[("CSV", "*.csv")],
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "id",
                        "name",
                        "status",
                        "cosine_similarity",
                        "live_score",
                        "date",
                        "time",
                        "session",
                        "track",
                        "duration_seconds",
                    ]
                )
                # Neutralise spreadsheet formulas in user-entered names/session labels.
                for row in self.rows:
                    writer.writerow(
                        [
                            "'" + v
                            if isinstance(v, str)
                            and v.startswith(("=", "+", "-", "@", "\t", "\r"))
                            else v
                            for v in row
                        ]
                    )
            messagebox.showinfo(
                "Export", f"Saved {len(self.rows)} displayed observations."
            )
        except OSError as exc:
            messagebox.showerror("Export failed", str(exc))
