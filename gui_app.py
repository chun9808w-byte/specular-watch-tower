"""
Face Attendance System — GUI shell.

Run this (instead of main.py) for the graphical interface:
    python gui_app.py

Pages: Dashboard, Manage Users, Recognition, Settings.
"""

import customtkinter as ctk

import database
import theme
from engines.face_engine import FaceEngine
from pages.attendance_page import AttendancePage
from pages.dashboard_page import DashboardPage
from pages.event_log_page import EventLogPage
from pages.manage_users_page import ManageUsersPage
from pages.recognition_page import RecognitionPage
from pages.settings_page import SettingsPage
from pages.view_attendance_page import ViewAttendancePage

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Specular Watch Tower")
        self.geometry("1100x700")
        self.minsize(950, 600)
        self.configure(fg_color=theme.BG_MAIN)

        database.init_db()
        self.engine = FaceEngine()  # shared by Manage Users + Recognition pages

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._active_page = None
        self._build_sidebar()
        self._build_content_area()

        self.pages = {
            "dashboard": DashboardPage(self.content, self),
            "manage_users": ManageUsersPage(self.content, self),
            "recognition": RecognitionPage(self.content, self),
            "attendance": AttendancePage(self.content, self),
            "view_attendance": ViewAttendancePage(self.content, self),
            "event_log": EventLogPage(self.content, self),
            "settings": SettingsPage(self.content, self),
        }
        for page in self.pages.values():
            page.grid(row=0, column=0, sticky="nsew")

        self.show_page("dashboard")
        self.protocol("WM_DELETE_WINDOW", self.on_exit)

    def _build_sidebar(self):
        sidebar = ctk.CTkFrame(
            self, width=220, corner_radius=0, fg_color=theme.BG_SIDEBAR
        )
        sidebar.grid(row=0, column=0, sticky="nsw")
        sidebar.grid_propagate(False)

        ctk.CTkLabel(
            sidebar,
            text="Specular Watch",
            font=("Segoe UI", 20, "bold"),
            text_color=theme.TEXT_PRIMARY,
        ).grid(row=0, column=0, padx=24, pady=(28, 4), sticky="w")
        ctk.CTkLabel(
            sidebar,
            text="Security & Attendance",
            font=theme.FONT_BODY,
            text_color=theme.TEXT_MUTED,
        ).grid(row=1, column=0, padx=24, pady=(0, 24), sticky="w")

        nav_items = [
            ("🏠  Dashboard", "dashboard"),
            ("👥  Manage Users", "manage_users"),
            ("🎥  Recognition", "recognition"),
            ("🧾  Collect Attendance", "attendance"),
            ("📋  View Attendance", "view_attendance"),
            ("📝  Event Log", "event_log"),
            ("⚙️  Settings", "settings"),
        ]
        nav_start_row = 2
        self.nav_buttons = {}
        for i, (label, key) in enumerate(nav_items, start=2):
            btn = ctk.CTkButton(
                sidebar,
                text=label,
                anchor="w",
                height=42,
                corner_radius=10,
                fg_color="transparent",
                hover_color=theme.BG_CARD,
                text_color=theme.TEXT_PRIMARY,
                font=theme.FONT_BODY,
                command=lambda k=key: self.show_page(k),
            )
            btn.grid(row=i, column=0, padx=16, pady=4, sticky="ew")
            self.nav_buttons[key] = btn

            # Spacer row pushes Exit to the bottom, right after the last nav item
            spacer_row = nav_start_row + len(nav_items)
            exit_row = spacer_row + 1
            sidebar.grid_rowconfigure(spacer_row, weight=1)

        exit_btn = ctk.CTkButton(
            sidebar,
            text="⏻  Exit",
            height=42,
            corner_radius=10,
            fg_color=theme.DANGER,
            hover_color=theme.DANGER_HOVER,
            font=theme.FONT_BOLD,
            command=self.on_exit,
        )
        exit_btn.grid(row=exit_row, column=0, padx=16, pady=(4, 20), sticky="ews")

    def _build_content_area(self):
        self.content = ctk.CTkFrame(self, fg_color=theme.BG_MAIN, corner_radius=0)
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.grid_rowconfigure(0, weight=1)
        self.content.grid_columnconfigure(0, weight=1)

    def show_page(self, key):
        # Let the page we're leaving stop its camera loop, if it has one.
        if self._active_page is not None and hasattr(self._active_page, "on_leave"):
            self._active_page.on_leave()

        for k, btn in self.nav_buttons.items():
            btn.configure(fg_color=theme.ACCENT if k == key else "transparent")

        page = self.pages[key]
        page.tkraise()
        if hasattr(page, "on_show"):
            page.on_show()
        self._active_page = page

    def on_exit(self):
        for page in self.pages.values():
            if hasattr(page, "on_leave"):
                page.on_leave()
        self.destroy()


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
