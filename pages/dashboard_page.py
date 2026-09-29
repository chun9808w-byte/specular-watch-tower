import customtkinter as ctk

import database
import config as app_config
import theme


class DashboardPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=theme.BG_MAIN)
        self.app = app
        self.grid_columnconfigure((0, 1, 2), weight=1)

        ctk.CTkLabel(self, text="Dashboard", font=theme.FONT_TITLE,
                     text_color=theme.TEXT_PRIMARY).grid(
            row=0, column=0, columnspan=3, padx=32, pady=(28, 4), sticky="w")
        ctk.CTkLabel(self, text="Overview of your face recognition system",
                     font=theme.FONT_SUBTITLE, text_color=theme.TEXT_MUTED).grid(
            row=1, column=0, columnspan=3, padx=32, pady=(0, 24), sticky="w")

        self.card_users = self._make_card(2, 0, "Registered Users", "0")
        self.card_camera = self._make_card(2, 1, "Active Camera", "—")
        self.card_status = self._make_card(2, 2, "System Status", "Ready")

    def _make_card(self, row, col, title, value):
        card = ctk.CTkFrame(self, fg_color=theme.BG_CARD, corner_radius=16)
        card.grid(row=row, column=col, padx=16, pady=12, sticky="nsew")
        ctk.CTkLabel(card, text=title, font=theme.FONT_BODY,
                     text_color=theme.TEXT_MUTED).pack(anchor="w", padx=20, pady=(20, 4))
        value_label = ctk.CTkLabel(card, text=value, font=("Segoe UI", 30, "bold"),
                                    text_color=theme.TEXT_PRIMARY)
        value_label.pack(anchor="w", padx=20, pady=(0, 20))
        card.value_label = value_label
        return card

    def on_show(self):
        people = database.list_people()
        self.card_users.value_label.configure(text=str(len(people)))
        cfg = app_config.load_config()
        self.card_camera.value_label.configure(text=f"Index {cfg['camera_index']}")
        self.card_status.value_label.configure(text="Ready")
