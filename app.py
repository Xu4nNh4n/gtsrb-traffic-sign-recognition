"""
app.py - Giao diện GUI nhận diện biển báo giao thông
=====================================================
Giao diện Tkinter với 2 tab:
  - Màn hình chính (chọn ảnh + nhận diện)
  - Tiền xử lý dữ liệu (trực quan pipeline xử lý ảnh)
"""

import os
import sys
import threading
import tkinter as tk
import json
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont, ImageTk
from torchvision import transforms

# Thêm src vào path để import được các module logic
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from predict import TrafficSignPredictor
from gradcam import GradCAM, overlay_cam_on_image


# ============================================================
# BẢNG MÀU GIAO DIỆN
# ============================================================
BG_MAIN = "#111318"
BG_HEADER = "#181b22"
BG_CARD = "#1e222a"
BG_CARD_LIGHT = "#272c36"
BORDER = "#2e3440"
ACCENT = "#22d3ee"
ACCENT_HOVER = "#06b6d4"
ACCENT_RED = "#f87171"
ACCENT_GREEN = "#4ade80"
ACCENT_ORANGE = "#fbbf24"
ACCENT_TEAL = "#2dd4bf"
TEXT_PRIMARY = "#f1f5f9"
TEXT_SECONDARY = "#94a3b8"
TEXT_DIM = "#475569"
BTN_PRIMARY = "#16a34a"
BTN_PRIMARY_HOVER = "#15803d"
BTN_CHOOSE = "#0e7490"
BTN_CHOOSE_HOVER = "#0891b2"


class TrafficSignApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Traffic Sign Recognition — CNN PyTorch")
        self.root.geometry("1200x900")
        try:
            self.root.state("zoomed")
        except tk.TclError:
            pass
        self.root.minsize(960, 700)
        self.root.configure(bg=BG_MAIN)
        self.root.resizable(True, True)

        self.image_path = None
        self.selected_image = None
        self.predictor = None
        self.pp_steps = []
        self.gc_steps = []
        self.recognition_history = []
        self.max_history_items = 200
        project_root = os.path.dirname(os.path.abspath(__file__))
        self.history_file = os.path.join(project_root, "results", "recognition_history.jsonl")

        self._build_tabs()
        self._build_main_tab()
        self._build_preprocess_tab()
        self._build_gradcam_tab()
        self._load_recognition_history()
        self.root.bind("<Configure>", self._on_window_resize)
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)
        self._load_model()

    def _on_closing(self):
        if hasattr(self, 'webcam_running') and self.webcam_running:
            self._stop_webcam()
        self.root.destroy()

    # ============================================================
    # TABS
    # ============================================================
    def _build_tabs(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("App.TNotebook", background=BG_MAIN, borderwidth=0)
        style.configure(
            "App.TNotebook.Tab",
            background=BG_CARD,
            foreground=TEXT_SECONDARY,
            padding=(20, 10),
            font=("Segoe UI", 10, "bold"),
            borderwidth=0
        )
        style.map(
            "App.TNotebook.Tab",
            background=[("selected", BG_HEADER), ("active", BG_CARD_LIGHT)],
            foreground=[("selected", ACCENT), ("active", TEXT_PRIMARY)]
        )

        self.notebook = ttk.Notebook(self.root, style="App.TNotebook")
        self.main_tab = tk.Frame(self.notebook, bg=BG_MAIN)
        self.preprocess_tab = tk.Frame(self.notebook, bg=BG_MAIN)
        self.gradcam_tab = tk.Frame(self.notebook, bg=BG_MAIN)
        
        self.notebook.add(self.main_tab, text="  ⚡  Nhận diện  ")
        self.notebook.add(self.preprocess_tab, text="  🔬  Tiền xử lý  ")
        self.notebook.add(self.gradcam_tab, text="  🧠  Phân tích đặc trưng  ")
        self.notebook.pack(fill=tk.BOTH, expand=True)

    # ============================================================
    # MAIN TAB
    # ============================================================
    def _build_main_tab(self):
        self._build_header(self.main_tab)

        # Scrollable content
        content = tk.Frame(self.main_tab, bg=BG_MAIN)
        content.pack(fill=tk.BOTH, expand=True)

        self._build_image_area(content)
        self._build_buttons(content)
        self._build_result_area(content)
        self._build_top5_area(content)
        self._build_history_area(content)
        self._build_footer(self.main_tab)

    def _build_header(self, parent):
        header = tk.Frame(parent, bg=BG_HEADER, height=70)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        title_frame = tk.Frame(header, bg=BG_HEADER)
        title_frame.pack(pady=(14, 0))

        tk.Label(
            title_frame,
            text="NHẬN DIỆN BIỂN BÁO GIAO THÔNG",
            font=("Segoe UI", 16, "bold"),
            bg=BG_HEADER,
            fg=TEXT_PRIMARY
        ).pack(side=tk.LEFT)

        # Subtle accent dot
        tk.Label(
            title_frame,
            text=" ●",
            font=("Segoe UI", 8),
            bg=BG_HEADER,
            fg=ACCENT
        ).pack(side=tk.LEFT, padx=(4, 0))

        tk.Label(
            header,
            text="CNN  ·  PyTorch  ·  GTSRB Dataset  ·  43 loại biển báo",
            font=("Segoe UI", 9),
            bg=BG_HEADER,
            fg=TEXT_DIM
        ).pack()

    def _build_image_area(self, parent):
        card = tk.Frame(
            parent, bg=BG_CARD,
            highlightbackground=BORDER, highlightthickness=1,
            padx=2, pady=2
        )
        card.pack(padx=30, pady=(15, 5), fill=tk.BOTH, expand=True)

        self.image_panel = tk.Frame(card, bg=BG_CARD)
        self.image_panel.pack(fill=tk.BOTH, expand=True)

        self.original_frame = tk.Frame(self.image_panel, bg=BG_CARD)
        self.original_frame.pack(fill=tk.BOTH, expand=True)

        self.image_label = tk.Label(
            self.original_frame,
            text="Chưa chọn ảnh\n\nNhấn「Chọn ảnh」để bắt đầu",
            font=("Segoe UI", 12),
            bg=BG_CARD,
            fg=TEXT_DIM,
            justify=tk.CENTER
        )
        self.image_label.pack(expand=True)

        # Khung webcam riêng, chỉ hiển thị khi bật webcam.
        self.cam_frame = tk.Frame(self.image_panel, bg=BG_CARD)
        
        self.cam_label = tk.Label(
            self.cam_frame,
            text="",
            font=("Segoe UI", 12),
            bg=BG_CARD,
            fg=TEXT_DIM,
            justify=tk.CENTER
        )
        self.cam_label.pack(expand=True)

        self.path_label = tk.Label(
            parent,
            text="",
            font=("Consolas", 8),
            bg=BG_MAIN,
            fg=TEXT_DIM,
            wraplength=700
        )
        self.path_label.pack(padx=30, pady=(2, 5))

    def _build_buttons(self, parent):
        btn_frame = tk.Frame(parent, bg=BG_MAIN)
        btn_frame.pack(pady=6)

        self.btn_choose = tk.Button(
            btn_frame,
            text="📂  Chọn ảnh",
            font=("Segoe UI", 11, "bold"),
            bg=BTN_CHOOSE,
            fg=TEXT_PRIMARY,
            activebackground=BTN_CHOOSE_HOVER,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            cursor="hand2",
            padx=20,
            pady=8,
            bd=0,
            command=self._choose_image
        )
        self.btn_choose.pack(side=tk.LEFT, padx=6)
        self._bind_hover(self.btn_choose, BTN_CHOOSE, BTN_CHOOSE_HOVER)

        self.btn_webcam = tk.Button(
            btn_frame,
            text="📸  Webcam",
            font=("Segoe UI", 11, "bold"),
            bg=BTN_CHOOSE,
            fg=TEXT_PRIMARY,
            activebackground=BTN_CHOOSE_HOVER,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            cursor="hand2",
            padx=20,
            pady=8,
            bd=0,
            command=self._toggle_webcam
        )
        self.btn_webcam.pack(side=tk.LEFT, padx=6)
        self._bind_hover(self.btn_webcam, BTN_CHOOSE, BTN_CHOOSE_HOVER)

        self.btn_capture = tk.Button(
            btn_frame,
            text="⏸  Chụp & Phân tích",
            font=("Segoe UI", 11, "bold"),
            bg=BTN_CHOOSE,
            fg=TEXT_PRIMARY,
            activebackground=BTN_CHOOSE_HOVER,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            cursor="hand2",
            padx=20,
            pady=8,
            bd=0,
            command=self._capture_webcam
        )
        self._bind_hover(self.btn_capture, BTN_CHOOSE, BTN_CHOOSE_HOVER)

        self.btn_predict = tk.Button(
            btn_frame,
            text="🔍  Nhận diện",
            font=("Segoe UI", 11, "bold"),
            bg=BTN_PRIMARY,
            fg=TEXT_PRIMARY,
            activebackground=BTN_PRIMARY_HOVER,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            cursor="hand2",
            padx=20,
            pady=8,
            bd=0,
            command=self._predict,
            state=tk.DISABLED
        )
        self.btn_predict.pack(side=tk.LEFT, padx=6)
        self._bind_hover(self.btn_predict, BTN_PRIMARY, BTN_PRIMARY_HOVER)

    def _bind_hover(self, btn, normal_bg, hover_bg):
        def on_enter(_):
            if btn.cget("state") != tk.DISABLED:
                btn.config(bg=hover_bg)

        def on_leave(_):
            if btn.cget("state") != tk.DISABLED:
                btn.config(bg=normal_bg)

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)

    def _build_result_area(self, parent):
        self.result_card = tk.Frame(
            parent, bg=BG_CARD,
            highlightbackground=BORDER, highlightthickness=1
        )
        self.result_card.pack(padx=30, pady=(10, 5), fill=tk.X)

        self.result_title = tk.Label(
            self.result_card,
            text="",
            font=("Segoe UI", 10),
            bg=BG_CARD,
            fg=TEXT_SECONDARY
        )
        self.result_title.pack(padx=20, pady=(10, 0), anchor=tk.W)

        self.result_name = tk.Label(
            self.result_card,
            text="",
            font=("Segoe UI", 15, "bold"),
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            wraplength=700
        )
        self.result_name.pack(padx=20, pady=(2, 2))

        self.result_conf = tk.Label(
            self.result_card,
            text="",
            font=("Segoe UI", 11),
            bg=BG_CARD,
            fg=TEXT_SECONDARY
        )
        self.result_conf.pack(padx=20, pady=(0, 5))

        # Progress bar (canvas-based for smooth rendering)
        self.progress_canvas = tk.Canvas(
            self.result_card, bg=BG_CARD_LIGHT,
            height=6, highlightthickness=0, bd=0
        )
        self.progress_canvas.pack(padx=20, pady=(0, 12), fill=tk.X)

    def _build_top5_area(self, parent):
        self.top5_frame = tk.Frame(parent, bg=BG_MAIN)
        self.top5_frame.pack(padx=30, pady=(8, 10), fill=tk.X)

        self.top5_title = tk.Label(
            self.top5_frame,
            text="",
            font=("Segoe UI", 10, "bold"),
            bg=BG_MAIN,
            fg=TEXT_SECONDARY
        )
        self.top5_title.pack(anchor=tk.W, pady=(0, 4))

        self.top5_rows = []
        for _ in range(5):
            row_frame = tk.Frame(self.top5_frame, bg=BG_MAIN)
            row_frame.pack(fill=tk.X, pady=2)

            name_lbl = tk.Label(
                row_frame,
                text="",
                font=("Segoe UI", 9),
                bg=BG_MAIN,
                fg=TEXT_SECONDARY,
                anchor=tk.W,
                width=38
            )
            name_lbl.pack(side=tk.LEFT)

            bar_canvas = tk.Canvas(
                row_frame, bg=BG_CARD_LIGHT,
                height=14, highlightthickness=0, bd=0
            )
            bar_canvas.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 8))

            pct_lbl = tk.Label(
                row_frame,
                text="",
                font=("Segoe UI", 9),
                bg=BG_MAIN,
                fg=TEXT_DIM,
                anchor=tk.E,
                width=7
            )
            pct_lbl.pack(side=tk.RIGHT)

            self.top5_rows.append({
                "name": name_lbl,
                "bar": bar_canvas,
                "pct": pct_lbl
            })

    def _build_history_area(self, parent):
        self.history_card = tk.Frame(
            parent, bg=BG_CARD,
            highlightbackground=BORDER, highlightthickness=1
        )
        self.history_card.pack(padx=30, pady=(2, 10), fill=tk.X)

        header_row = tk.Frame(self.history_card, bg=BG_CARD)
        header_row.pack(fill=tk.X, padx=16, pady=(10, 6))

        tk.Label(
            header_row,
            text="LỊCH SỬ NHẬN DIỆN",
            font=("Segoe UI", 10, "bold"),
            bg=BG_CARD,
            fg=TEXT_SECONDARY
        ).pack(side=tk.LEFT)

        self.btn_clear_history = tk.Button(
            header_row,
            text="🗑 Xóa lịch sử",
            font=("Segoe UI", 9, "bold"),
            bg=BG_CARD_LIGHT,
            fg=TEXT_PRIMARY,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            cursor="hand2",
            padx=10,
            pady=4,
            bd=0,
            command=self._clear_history
        )
        self.btn_clear_history.pack(side=tk.RIGHT)
        self._bind_hover(self.btn_clear_history, BG_CARD_LIGHT, BORDER)

        list_container = tk.Frame(self.history_card, bg=BG_CARD)
        list_container.pack(fill=tk.X, padx=16, pady=(0, 12))

        self.history_listbox = tk.Listbox(
            list_container,
            bg=BG_CARD_LIGHT,
            fg=TEXT_SECONDARY,
            selectbackground=BORDER,
            selectforeground=TEXT_PRIMARY,
            activestyle=tk.NONE,
            relief=tk.FLAT,
            highlightbackground=BORDER,
            highlightthickness=1,
            bd=0,
            font=("Consolas", 9),
            height=6,
            exportselection=False
        )
        self.history_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        history_scroll = tk.Scrollbar(
            list_container,
            orient=tk.VERTICAL,
            command=self.history_listbox.yview
        )
        history_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.history_listbox.config(yscrollcommand=history_scroll.set)

    def _format_history_entry(self, entry):
        name = entry["name"] if len(entry["name"]) <= 30 else entry["name"][:29] + "…"
        source = entry["source"] if len(entry["source"]) <= 24 else entry["source"][:23] + "…"
        return (
            f"{entry['timestamp']}  |  "
            f"[{entry['class_id']:2d}] {name}  |  "
            f"{entry['confidence']:5.1f}%  |  {source}"
        )

    def _refresh_history_listbox(self):
        self.history_listbox.delete(0, tk.END)
        if not self.recognition_history:
            self.history_listbox.insert(tk.END, "Chưa có lịch sử nhận diện.")
            return

        for entry in reversed(self.recognition_history):
            self.history_listbox.insert(tk.END, self._format_history_entry(entry))

    def _save_history_to_disk(self):
        os.makedirs(os.path.dirname(self.history_file), exist_ok=True)
        with open(self.history_file, "w", encoding="utf-8") as f:
            for entry in self.recognition_history:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _load_recognition_history(self):
        self.recognition_history.clear()

        if not os.path.exists(self.history_file):
            self._refresh_history_listbox()
            return

        try:
            with open(self.history_file, "r", encoding="utf-8") as f:
                for line_idx, raw in enumerate(f, start=1):
                    line = raw.strip()
                    if not line:
                        continue

                    payload = json.loads(line)
                    required = {"timestamp", "class_id", "name", "confidence", "source"}
                    if not required.issubset(payload):
                        raise ValueError(f"Dòng {line_idx} thiếu dữ liệu bắt buộc.")

                    self.recognition_history.append({
                        "timestamp": str(payload["timestamp"]),
                        "class_id": int(payload["class_id"]),
                        "name": str(payload["name"]),
                        "confidence": float(payload["confidence"]),
                        "source": str(payload["source"]),
                    })
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as e:
            self.recognition_history.clear()
            self.status_label.config(text=f"⚠ Không đọc được lịch sử: {e}", fg=ACCENT_ORANGE)

        self.recognition_history = self.recognition_history[-self.max_history_items:]
        self._refresh_history_listbox()

    def _append_recognition_history(self, name, confidence, class_id):
        if self.image_path == "Webcam_Capture.png":
            source = "Webcam Capture"
        elif self.image_path:
            source = os.path.basename(self.image_path)
        else:
            source = "Unknown Source"

        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "class_id": int(class_id),
            "name": str(name),
            "confidence": float(confidence) * 100.0,
            "source": source,
        }

        self.recognition_history.append(entry)
        self.recognition_history = self.recognition_history[-self.max_history_items:]
        self._refresh_history_listbox()

        try:
            self._save_history_to_disk()
        except OSError as e:
            self.status_label.config(text=f"⚠ Không lưu được lịch sử: {e}", fg=ACCENT_ORANGE)

    def _clear_history(self):
        if not self.recognition_history and not os.path.exists(self.history_file):
            self.status_label.config(text="ℹ Chưa có lịch sử để xóa", fg=TEXT_DIM)
            return

        confirm = messagebox.askyesno("Xóa lịch sử", "Bạn có chắc muốn xóa toàn bộ lịch sử nhận diện?")
        if not confirm:
            return

        self.recognition_history.clear()
        self._refresh_history_listbox()

        if os.path.exists(self.history_file):
            try:
                os.remove(self.history_file)
            except OSError as e:
                self.status_label.config(text=f"⚠ Không xóa được lịch sử: {e}", fg=ACCENT_ORANGE)
                return

        self.status_label.config(text="✅ Đã xóa lịch sử nhận diện", fg=ACCENT_GREEN)

    def _build_footer(self, parent):
        footer = tk.Frame(parent, bg=BG_HEADER, height=32)
        footer.pack(side=tk.BOTTOM, fill=tk.X)
        footer.pack_propagate(False)

        self.status_label = tk.Label(
            footer,
            text="",
            font=("Segoe UI", 9),
            bg=BG_HEADER,
            fg=TEXT_DIM
        )
        self.status_label.pack(side=tk.LEFT, padx=15, pady=7)

    # ============================================================
    # PREPROCESS TAB
    # ============================================================
    def _build_preprocess_tab(self):
        pp_header = tk.Frame(self.preprocess_tab, bg=BG_HEADER, height=55)
        pp_header.pack(fill=tk.X)
        pp_header.pack_propagate(False)
        tk.Label(
            pp_header,
            text="QUÁ TRÌNH XỬ LÝ ẢNH CỦA MODEL",
            font=("Segoe UI", 14, "bold"),
            bg=BG_HEADER,
            fg=TEXT_PRIMARY
        ).pack(pady=(10, 0))
        tk.Label(
            pp_header,
            text="Xem từng bước model biến đổi ảnh đầu vào trước khi nhận diện",
            font=("Segoe UI", 9),
            bg=BG_HEADER,
            fg=TEXT_DIM
        ).pack()

        btn_frame = tk.Frame(self.preprocess_tab, bg=BG_MAIN)
        btn_frame.pack(pady=(10, 5))

        self.btn_pp_choose = tk.Button(
            btn_frame,
            text="📂  Chọn ảnh để xem tiền xử lý",
            font=("Segoe UI", 11, "bold"),
            bg=BTN_CHOOSE,
            fg=TEXT_PRIMARY,
            activebackground=BTN_CHOOSE_HOVER,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            cursor="hand2",
            padx=20,
            pady=8,
            bd=0,
            command=self._choose_image_for_preprocess
        )
        self.btn_pp_choose.pack(side=tk.LEFT, padx=6)
        self._bind_hover(self.btn_pp_choose, BTN_CHOOSE, BTN_CHOOSE_HOVER)

        main_content = tk.Frame(self.preprocess_tab, bg=BG_MAIN)
        main_content.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)

        row1 = tk.Frame(main_content, bg=BG_MAIN)
        row1.pack(fill=tk.X, pady=(5, 0))

        self.pp_steps = []
        img_preview = 160

        steps_info_row1 = [
            ("① Ảnh gốc", "Ảnh RGB từ file\nKích thước bất kỳ", ACCENT_GREEN),
            ("② Resize 48×48", "Thu nhỏ về 48×48 pixel\nCNN cần input cùng kích thước", ACCENT),
            ("③ ToTensor [0→1]", "Pixel [0,255] → [0.0,1.0]\n(H,W,C) → (C,H,W)", ACCENT_ORANGE),
        ]

        for i, (title, desc, color) in enumerate(steps_info_row1):
            if i > 0:
                tk.Label(row1, text="→", font=("Segoe UI", 24, "bold"), bg=BG_MAIN, fg=TEXT_DIM).pack(side=tk.LEFT, padx=4)
            self.pp_steps.append(self._create_step_card(row1, title, desc, color, img_preview))

        # Mũi tên nối 2 hàng rõ ràng hơn
        arrow_row = tk.Frame(main_content, bg=BG_MAIN)
        arrow_row.pack(fill=tk.X, pady=2)
        tk.Label(arrow_row, text="── tiếp tục ──────────────────────────────────────────────────  ⬇",
                 font=("Consolas", 9), bg=BG_MAIN, fg=TEXT_DIM).pack(side=tk.RIGHT, padx=20)

        row2 = tk.Frame(main_content, bg=BG_MAIN)
        row2.pack(fill=tk.X, pady=(0, 5))

        steps_info_row2 = [
            ("④ Normalize", "Chuẩn hóa ImageNet\nmean/std → giá trị quanh 0", ACCENT_TEAL),
            ("⑤ Tensor → CNN", "Shape: (1,3,48,48)\nSẵn sàng đưa vào model", ACCENT_RED),
            ("⑥ Kênh R / G / B", "Tách 3 kênh màu\nModel nhìn từng kênh riêng", ACCENT_ORANGE),
        ]

        for i, (title, desc, color) in enumerate(steps_info_row2):
            if i > 0:
                tk.Label(row2, text="→", font=("Segoe UI", 24, "bold"), bg=BG_MAIN, fg=TEXT_DIM).pack(side=tk.LEFT, padx=4)
            self.pp_steps.append(self._create_step_card(row2, title, desc, color, img_preview))

        self.pp_info_label = tk.Label(
            self.preprocess_tab,
            text="Chọn ảnh để xem pipeline xử lý",
            font=("Segoe UI", 10),
            bg=BG_MAIN,
            fg=TEXT_SECONDARY
        )
        self.pp_info_label.pack(pady=(5, 10))

    def _create_step_card(self, parent, title, desc, color, img_size):
        card = tk.Frame(
            parent, bg=BG_CARD,
            highlightbackground=color, highlightthickness=2,
            padx=8, pady=8
        )
        card.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=3)

        tk.Label(
            card, text=title,
            font=("Segoe UI", 11, "bold"),
            bg=BG_CARD, fg=color
        ).pack(pady=(2, 5))

        img_container = tk.Frame(
            card, bg=BG_CARD_LIGHT,
            highlightbackground=BORDER, highlightthickness=1
        )
        img_container.pack()

        img_lbl = tk.Label(
            img_container,
            bg=BG_CARD_LIGHT,
            width=img_size,
            height=img_size,
            text="—",
            font=("Segoe UI", 16),
            fg=TEXT_DIM
        )
        img_lbl.pack()

        tk.Label(
            card, text=desc,
            font=("Segoe UI", 9),
            bg=BG_CARD, fg=TEXT_SECONDARY,
            justify=tk.CENTER
        ).pack(pady=(5, 2))

        info_lbl = tk.Label(
            card,
            text="",
            font=("Consolas", 9),
            bg=BG_CARD,
            fg=TEXT_DIM,
            justify=tk.CENTER,
            wraplength=200
        )
        info_lbl.pack(pady=(0, 2))

        return {"image_label": img_lbl, "info_label": info_lbl}

    # ============================================================
    # MODEL / RESIZE
    # ============================================================
    def _load_model(self):
        self.status_label.config(text="⏳ Đang load model...", fg=ACCENT_ORANGE)
        self.btn_choose.config(state=tk.DISABLED)
        self.btn_predict.config(state=tk.DISABLED)

        def _load_in_thread():
            try:
                predictor = TrafficSignPredictor()
                self.root.after(0, self._on_model_loaded, predictor, None)
            except FileNotFoundError:
                self.root.after(0, self._on_model_loaded, None, "not_found")
            except Exception as e:
                self.root.after(0, self._on_model_loaded, None, str(e))

        threading.Thread(target=_load_in_thread, daemon=True).start()

    def _on_model_loaded(self, predictor, error):
        if predictor is not None:
            self.predictor = predictor
            self.status_label.config(text="✅ Model sẵn sàng", fg=ACCENT_GREEN)
            self.btn_choose.config(state=tk.NORMAL)
            if self.image_path:
                self.btn_predict.config(state=tk.NORMAL)
            return

        if error == "not_found":
            self.status_label.config(text="❌ Không tìm thấy model!", fg=ACCENT_RED)
            messagebox.showerror("Lỗi", "Không tìm thấy file model!\nHãy chạy: python train.py")
        else:
            self.status_label.config(text=f"❌ Lỗi: {error}", fg=ACCENT_RED)
        self.btn_choose.config(state=tk.NORMAL)

    def _on_window_resize(self, event):
        if event.widget is not self.root:
            return
        wrap = max(500, event.width - 120)
        self.path_label.config(wraplength=wrap)
        self.result_name.config(wraplength=wrap)
        if self.selected_image is not None:
            self._show_image_preview(self.selected_image)

    # ============================================================
    # MAIN ACTIONS
    # ============================================================
    def _set_selected_image(self, path, pil_image):
        self.image_path = path
        self.selected_image = pil_image.copy()
        self.path_label.config(text=f"📁 {path}")
        self._show_image_preview(self.selected_image)
        self.btn_predict.config(state=tk.NORMAL if self.predictor is not None else tk.DISABLED)
        self._clear_results()

    def _show_image_preview(self, pil_image):
        self.root.update_idletasks()
        panel_w = max(200, self.image_panel.winfo_width() - 20)
        panel_h = max(200, self.image_panel.winfo_height() - 20)
        
        preview = pil_image.copy()
        img_w, img_h = preview.size
        scale = min(panel_w / img_w, panel_h / img_h)
        new_w = max(1, int(img_w * scale))
        new_h = max(1, int(img_h * scale))
        preview = preview.resize((new_w, new_h), Image.LANCZOS)
        photo = ImageTk.PhotoImage(preview)
        self.image_label.config(image=photo, text="")
        self.image_label.image = photo
        self.cam_label.config(image="", text="")
        self.cam_label.image = None

    def _choose_image(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh biển báo giao thông",
            filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.bmp *.gif *.tiff"), ("Tất cả", "*.*")]
        )
        if not path:
            return
        try:
            pil_image = Image.open(path).convert("RGB")
            self._set_selected_image(path, pil_image)
            self._run_preprocess_pipeline(pil_image, f"Đã tiền xử lý: {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể mở ảnh:\n{e}")

    def _choose_image_for_preprocess(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh để xem tiền xử lý",
            filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.bmp *.gif *.tiff"), ("Tất cả", "*.*")]
        )
        if not path:
            return
        try:
            pil_image = Image.open(path).convert("RGB")
            self._set_selected_image(path, pil_image)
            self._run_preprocess_pipeline(pil_image, f"Pipeline tiền xử lý: {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể mở ảnh:\n{e}")

    def _toggle_webcam(self):
        if hasattr(self, 'webcam_running') and self.webcam_running:
            self._stop_webcam()
        else:
            self._start_webcam()

    def _start_webcam(self):
        try:
            import cv2
        except ImportError:
            messagebox.showerror("Thiếu thư viện", "Vui lòng cài đặt OpenCV: pip install opencv-python")
            return

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Lỗi", "Không thể mở webcam!")
            return
        
        self.webcam_running = True
        self.btn_webcam.config(text="🛑  Dừng Webcam", bg=ACCENT_RED)
        self.btn_choose.config(state=tk.DISABLED)
        self.btn_predict.config(state=tk.DISABLED)
        self.btn_capture.pack(side=tk.LEFT, padx=6)
        self.status_label.config(text="📷 Đang chạy Webcam (Nhận diện Real-time)...", fg=ACCENT_GREEN)
        
        self.original_frame.pack_forget()
        self.cam_frame.pack(fill=tk.BOTH, expand=True)
        
        self._update_webcam_frame()

    def _stop_webcam(self):
        self.webcam_running = False
        if hasattr(self, 'cap') and self.cap:
            self.cap.release()
            
        self.btn_webcam.config(text="📸  Webcam", bg=BTN_CHOOSE)
        self.btn_capture.pack_forget()
        self.btn_choose.config(state=tk.NORMAL)
        if self.image_path:
            self.btn_predict.config(state=tk.NORMAL)
            
        self.cam_label.config(image="", text="")
        self.cam_label.image = None
        self.status_label.config(text="✅ Đã dừng Webcam", fg=TEXT_DIM)
        
        self.cam_frame.pack_forget()
        self.original_frame.pack(fill=tk.BOTH, expand=True)

    def _capture_webcam(self):
        if not self.webcam_running or not hasattr(self, 'current_roi') or self.current_roi is None:
            return
            
        roi_img = self.current_roi.copy()
        
        # Dừng webcam
        self._stop_webcam()
        
        # Thiết lập làm ảnh được chọn
        self._set_selected_image("Webcam_Capture.png", roi_img)
        
        # Chạy nhận diện (cập nhật tab tiền xử lý + kết quả dự đoán)
        self._predict()

    def _update_webcam_frame(self):
        if not self.webcam_running:
            return
            
        import cv2
        ret, frame = self.cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            
            # Vẽ khung nhận diện ở giữa màn hình (ROI)
            h, w = frame_rgb.shape[:2]
            box_size = 200
            x1, y1 = (w - box_size) // 2, (h - box_size) // 2
            x2, y2 = x1 + box_size, y1 + box_size
            
            cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            roi = pil_image.crop((x1, y1, x2, y2))
            self.current_roi = roi.copy()
            
            # Dự đoán trên ROI
            if self.predictor:
                (name, confidence, class_id), top5 = self.predictor.predict_full(roi, k=5)
                self._show_result(name, confidence, class_id)
                self._show_top5(top5)
                
                # Hiển thị trực tiếp kết quả lên luồng video
                cv2.putText(frame_rgb, f"[{class_id}] {confidence*100:.1f}%", (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            display_pil = Image.fromarray(frame_rgb)
            
            panel_w = self.cam_frame.winfo_width() - 10
            panel_h = self.cam_frame.winfo_height() - 10
            if panel_w > 0 and panel_h > 0:
                scale = min(panel_w / w, panel_h / h)
                new_w = max(1, int(w * scale))
                new_h = max(1, int(h * scale))
                display_pil = display_pil.resize((new_w, new_h), Image.LANCZOS)
                
            photo = ImageTk.PhotoImage(display_pil)
            self.cam_label.config(image=photo, text="")
            self.cam_label.image = photo
            
        self.root.after(30, self._update_webcam_frame)

    def _predict(self):
        if not self.selected_image or not self.predictor:
            return

        self.status_label.config(text="⏳ Đang nhận diện...", fg=ACCENT_ORANGE)
        self.root.update()
        try:
            source_img = self.selected_image.copy()
            
            # 1. Chạy Pipeline Tiền xử lý (Cập nhật tab 2)
            self._run_preprocess_pipeline(source_img, "Đã cập nhật pipeline cho ảnh này")
            
            # 2. Dự đoán kết quả
            (name, confidence, class_id), top5 = self.predictor.predict_full(source_img, k=5)
            self._show_result(name, confidence, class_id)
            self._show_top5(top5)
            self._append_recognition_history(name, confidence, class_id)

            # 3. Chạy Grad-CAM tự động (Cập nhật tab 3)
            try:
                self._run_gradcam_pipeline(source_img, f"Grad-CAM: {name}")
            except Exception:
                pass  # Không để lỗi Grad-CAM ảnh hưởng đến kết quả nhận diện

            self._show_image_preview(self.selected_image)
            self.status_label.config(text="✅ Đã nhận diện xong", fg=ACCENT_GREEN)
            
        except Exception as e:
            self.status_label.config(text=f"❌ Lỗi: {e}", fg=ACCENT_RED)
            messagebox.showerror("Lỗi", f"Không thể nhận diện:\n{e}")

    def _show_result(self, name, confidence, class_id):
        self.result_title.config(text="KẾT QUẢ NHẬN DIỆN")
        self.result_name.config(text=name)

        if confidence >= 0.8:
            color = ACCENT_GREEN
        elif confidence >= 0.5:
            color = ACCENT_ORANGE
        else:
            color = ACCENT_RED

        self.result_conf.config(
            text=f"Độ tin cậy: {confidence * 100:.1f}%  ·  Class {class_id}",
            fg=color
        )

        # Draw progress bar on canvas
        self.progress_canvas.update_idletasks()
        canvas_w = self.progress_canvas.winfo_width()
        self.progress_canvas.delete("all")
        bar_w = int(confidence * canvas_w)
        if bar_w > 0:
            self.progress_canvas.create_rectangle(
                0, 0, bar_w, 6,
                fill=color, outline=""
            )

    def _show_top5(self, results):
        self.top5_title.config(text="TOP 5 DỰ ĐOÁN")
        max_conf = results[0][1] if results else 1.0

        for i, (t_name, t_conf, t_id) in enumerate(results):
            row = self.top5_rows[i]

            # Name
            display_name = t_name if len(t_name) <= 35 else t_name[:33] + "…"
            row["name"].config(
                text=f" {i + 1}.  [{t_id:2d}]  {display_name}",
                fg=ACCENT_GREEN if i == 0 else (TEXT_SECONDARY if t_conf > 0.05 else TEXT_DIM)
            )

            # Percentage
            row["pct"].config(
                text=f"{t_conf * 100:5.1f}%",
                fg=ACCENT_GREEN if i == 0 else TEXT_DIM
            )

            # Bar (canvas)
            bar = row["bar"]
            bar.update_idletasks()
            bar_w = bar.winfo_width()
            bar.delete("all")
            fill_w = int((t_conf / max(max_conf, 0.001)) * bar_w)
            if fill_w > 0:
                bar_color = ACCENT_GREEN if i == 0 else (ACCENT if t_conf > 0.1 else BG_CARD_LIGHT)
                bar.create_rectangle(0, 0, fill_w, 14, fill=bar_color, outline="")

    def _clear_results(self):
        self.result_title.config(text="")
        self.result_name.config(text="")
        self.result_conf.config(text="")
        self.progress_canvas.delete("all")
        self.top5_title.config(text="")
        for row in self.top5_rows:
            row["name"].config(text="")
            row["pct"].config(text="")
            row["bar"].delete("all")

    # ============================================================
    # PREPROCESS VISUALIZATION
    # ============================================================
    def _run_preprocess_pipeline(self, pil_image, info_text):
        self._update_preprocess_display(pil_image)
        self.pp_info_label.config(text=f"✅ {info_text}", fg=ACCENT_GREEN)

    def _update_preprocess_display(self, pil_image):
        if len(self.pp_steps) < 6:
            return

        try:
            from model import IMG_SIZE

            mean = [0.485, 0.456, 0.406]
            std = [0.229, 0.224, 0.225]
            preview_size = (160, 160)

            # Bước 1: Ảnh gốc
            original = pil_image.copy()
            orig_w, orig_h = original.size
            preview1 = original.copy()
            preview1.thumbnail(preview_size, Image.LANCZOS)
            preview1 = self._pad_to_square(preview1, preview_size[0])
            photo1 = ImageTk.PhotoImage(preview1)
            self.pp_steps[0]["image_label"].config(image=photo1, text="", width=preview_size[0], height=preview_size[1])
            self.pp_steps[0]["image_label"].image = photo1
            self.pp_steps[0]["info_label"].config(text=f"Size: {orig_w}×{orig_h} │ RGB")

            # Bước 2: Resize
            resized = original.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
            preview2 = resized.resize(preview_size, Image.NEAREST)
            photo2 = ImageTk.PhotoImage(preview2)
            self.pp_steps[1]["image_label"].config(image=photo2, text="", width=preview_size[0], height=preview_size[1])
            self.pp_steps[1]["image_label"].image = photo2
            self.pp_steps[1]["info_label"].config(text=f"{IMG_SIZE}×{IMG_SIZE}px │ uint8 [0,255]")

            # Bước 3: ToTensor
            tensor_img = transforms.ToTensor()(resized)
            np_tensor = tensor_img.numpy()
            vis3 = (np_tensor.transpose(1, 2, 0) * 255).astype(np.uint8)
            preview3 = Image.fromarray(vis3).resize(preview_size, Image.NEAREST)
            photo3 = ImageTk.PhotoImage(preview3)
            self.pp_steps[2]["image_label"].config(image=photo3, text="", width=preview_size[0], height=preview_size[1])
            self.pp_steps[2]["image_label"].image = photo3
            self.pp_steps[2]["info_label"].config(text=f"float32 [{np_tensor.min():.2f}, {np_tensor.max():.2f}]")

            # Bước 4: Normalize (scale để dễ nhìn)
            normalized = transforms.Normalize(mean, std)(tensor_img)
            np_norm = normalized.numpy()
            vis4 = np_norm.copy()
            for c in range(3):
                cmin, cmax = vis4[c].min(), vis4[c].max()
                if cmax > cmin:
                    vis4[c] = (vis4[c] - cmin) / (cmax - cmin)
                else:
                    vis4[c] = 0
            vis4 = (vis4.transpose(1, 2, 0) * 255).astype(np.uint8)
            preview4 = Image.fromarray(vis4).resize(preview_size, Image.NEAREST)
            photo4 = ImageTk.PhotoImage(preview4)
            self.pp_steps[3]["image_label"].config(image=photo4, text="", width=preview_size[0], height=preview_size[1])
            self.pp_steps[3]["image_label"].image = photo4
            self.pp_steps[3]["info_label"].config(
                text=f"Range: [{np_norm.min():.2f}, {np_norm.max():.2f}] (scaled)"
            )

            # Bước 5: Tensor vào CNN
            batch_tensor = normalized.unsqueeze(0)
            preview5_pil = Image.fromarray(vis4).resize(preview_size, Image.NEAREST)
            draw5 = ImageDraw.Draw(preview5_pil)
            shape_text = f"{list(batch_tensor.shape)}"
            try:
                font5 = ImageFont.truetype("arial.ttf", 14)
            except OSError:
                font5 = ImageFont.load_default()
            draw5.rectangle([(0, preview_size[1] - 22), (preview_size[0], preview_size[1])], fill=(0, 0, 0))
            draw5.text((5, preview_size[1] - 20), shape_text, fill=(34, 211, 238), font=font5)
            photo5 = ImageTk.PhotoImage(preview5_pil)
            self.pp_steps[4]["image_label"].config(image=photo5, text="", width=preview_size[0], height=preview_size[1])
            self.pp_steps[4]["image_label"].image = photo5
            self.pp_steps[4]["info_label"].config(
                text=f"Shape: {list(batch_tensor.shape)}\n{batch_tensor.nelement() * 4 / 1024:.1f} KB"
            )

            # Bước 6: Tách kênh R/G/B — hiển thị sáng, rõ ràng
            r_ch, g_ch, b_ch = np_tensor[0], np_tensor[1], np_tensor[2]
            combined_w, combined_h = preview_size
            gap = 3
            single_w = (combined_w - gap * 2) // 3
            label_h = 22
            img_h = combined_h - label_h
            channel_img = Image.new("RGB", (combined_w, combined_h), (30, 34, 42))
            draw_ch = ImageDraw.Draw(channel_img)
            channel_ranges = []

            try:
                label_font = ImageFont.truetype("arial.ttf", 13)
            except OSError:
                label_font = ImageFont.load_default()

            for idx, (ch_data, ch_color, ch_name) in enumerate([
                (r_ch, (255, 100, 100), "R"),
                (g_ch, (100, 255, 100), "G"),
                (b_ch, (100, 150, 255), "B"),
            ]):
                ch_min = float(ch_data.min())
                ch_max = float(ch_data.max())
                channel_ranges.append(f"{ch_name}[{ch_min:.2f},{ch_max:.2f}]")

                # Hiển thị dạng full-color cho từng kênh (sáng hơn nhiều)
                ch_uint8 = (ch_data * 255).clip(0, 255).astype(np.uint8)
                ch_rgb_array = np.zeros((*ch_data.shape, 3), dtype=np.uint8)
                if ch_name == "R":
                    ch_rgb_array[:, :, 0] = ch_uint8
                elif ch_name == "G":
                    ch_rgb_array[:, :, 1] = ch_uint8
                else:
                    ch_rgb_array[:, :, 2] = ch_uint8
                ch_rgb = Image.fromarray(ch_rgb_array).resize((single_w, img_h), Image.NEAREST)

                x_offset = idx * (single_w + gap)
                channel_img.paste(ch_rgb, (x_offset, 0))

                # Label
                text_x = x_offset + single_w // 2 - 5
                draw_ch.text((text_x, img_h + 3), ch_name, fill=ch_color, font=label_font)

            photo6 = ImageTk.PhotoImage(channel_img)
            self.pp_steps[5]["image_label"].config(image=photo6, text="", width=preview_size[0], height=preview_size[1])
            self.pp_steps[5]["image_label"].image = photo6
            self.pp_steps[5]["info_label"].config(
                text=(
                    f"3 channels × {IMG_SIZE}×{IMG_SIZE}\n"
                    f"{', '.join(channel_ranges)}"
                )
            )

            self.pp_info_label.config(
                text=f"✅ Pipeline hoàn tất — Ảnh {orig_w}×{orig_h} → Tensor {list(batch_tensor.shape)}",
                fg=ACCENT_GREEN
            )
        except Exception as e:
            for step in self.pp_steps:
                step["info_label"].config(text=f"❌ Lỗi: {e}")

    def _pad_to_square(self, img, target_size):
        w, h = img.size
        new_img = Image.new("RGB", (target_size, target_size), (17, 19, 24))
        x_offset = (target_size - w) // 2
        y_offset = (target_size - h) // 2
        new_img.paste(img, (x_offset, y_offset))
        return new_img

    # ============================================================
    # GRAD-CAM VISUALIZATION
    # ============================================================
    def _build_gradcam_tab(self):
        gc_header = tk.Frame(self.gradcam_tab, bg=BG_HEADER, height=55)
        gc_header.pack(fill=tk.X)
        gc_header.pack_propagate(False)
        tk.Label(
            gc_header,
            text="GIẢI THÍCH DỰ ĐOÁN — GRAD-CAM",
            font=("Segoe UI", 14, "bold"),
            bg=BG_HEADER,
            fg=TEXT_PRIMARY
        ).pack(pady=(10, 0))
        tk.Label(
            gc_header,
            text="Hiển thị vùng ảnh mà model tập trung nhất khi đưa ra dự đoán",
            font=("Segoe UI", 9),
            bg=BG_HEADER,
            fg=TEXT_DIM
        ).pack()

        btn_frame = tk.Frame(self.gradcam_tab, bg=BG_MAIN)
        btn_frame.pack(pady=(10, 5))

        self.btn_gc_choose = tk.Button(
            btn_frame,
            text="📂  Chọn ảnh để phân tích đặc trưng",
            font=("Segoe UI", 11, "bold"),
            bg=BTN_CHOOSE,
            fg=TEXT_PRIMARY,
            activebackground=BTN_CHOOSE_HOVER,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            cursor="hand2",
            padx=20,
            pady=8,
            bd=0,
            command=self._choose_image_for_gradcam
        )
        self.btn_gc_choose.pack(side=tk.LEFT, padx=6)
        self._bind_hover(self.btn_gc_choose, BTN_CHOOSE, BTN_CHOOSE_HOVER)

        # =============================================
        # MAIN CONTENT
        # =============================================
        main_content = tk.Frame(self.gradcam_tab, bg=BG_MAIN)
        main_content.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)

        # ---- TOP SECTION: Key Visual Results (chiếm nhiều không gian) ----
        top_row = tk.Frame(main_content, bg=BG_MAIN)
        top_row.pack(fill=tk.BOTH, expand=True, pady=(5, 5))

        vis_size = 220

        # Card 1: Original Image
        card1 = tk.Frame(
            top_row, bg=BG_CARD,
            highlightbackground=ACCENT_GREEN, highlightthickness=2,
            padx=10, pady=8
        )
        card1.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3)
        tk.Label(
            card1, text="① Ảnh gốc",
            font=("Segoe UI", 12, "bold"),
            bg=BG_CARD, fg=ACCENT_GREEN
        ).pack(pady=(2, 5))
        gc_orig_container = tk.Frame(
            card1, bg=BG_CARD_LIGHT,
            highlightbackground=BORDER, highlightthickness=1
        )
        gc_orig_container.pack()
        self.gc_orig_label = tk.Label(
            gc_orig_container, bg=BG_CARD_LIGHT,
            width=vis_size, height=vis_size,
            text="—", font=("Segoe UI", 16), fg=TEXT_DIM
        )
        self.gc_orig_label.pack()
        self.gc_orig_info = tk.Label(
            card1, text="",
            font=("Consolas", 9), bg=BG_CARD, fg=TEXT_DIM,
            justify=tk.CENTER
        )
        self.gc_orig_info.pack(pady=(5, 2))

        # Arrow 1
        tk.Label(
            top_row, text="→",
            font=("Segoe UI", 28, "bold"),
            bg=BG_MAIN, fg=ACCENT
        ).pack(side=tk.LEFT, padx=6)

        # Card 2: OVERLAY (★ Kết quả chính, viền nổi bật)
        card2 = tk.Frame(
            top_row, bg=BG_CARD,
            highlightbackground=ACCENT, highlightthickness=3,
            padx=10, pady=8
        )
        card2.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3)
        tk.Label(
            card2, text="★ Model nhìn vào đâu?",
            font=("Segoe UI", 13, "bold"),
            bg=BG_CARD, fg=ACCENT
        ).pack(pady=(2, 5))
        gc_overlay_container = tk.Frame(
            card2, bg=BG_CARD_LIGHT,
            highlightbackground=ACCENT, highlightthickness=1
        )
        gc_overlay_container.pack()
        self.gc_overlay_label = tk.Label(
            gc_overlay_container, bg=BG_CARD_LIGHT,
            width=vis_size, height=vis_size,
            text="—", font=("Segoe UI", 16), fg=TEXT_DIM
        )
        self.gc_overlay_label.pack()

        # Color legend (thanh gradient giải thích màu)
        legend_frame = tk.Frame(card2, bg=BG_CARD)
        legend_frame.pack(pady=(8, 2))
        self._gc_legend_label = tk.Label(legend_frame, bg=BG_CARD)
        self._gc_legend_label.pack()
        self._create_color_legend()

        tk.Label(
            card2,
            text="🔴 Đỏ/Vàng = Vùng model chú ý nhất     🔵 Xanh = Ít quan trọng",
            font=("Segoe UI", 8), bg=BG_CARD, fg=TEXT_SECONDARY,
            wraplength=300
        ).pack(pady=(2, 2))

        # Arrow 2
        tk.Label(
            top_row, text="→",
            font=("Segoe UI", 28, "bold"),
            bg=BG_MAIN, fg=ACCENT
        ).pack(side=tk.LEFT, padx=6)

        # Card 3: Bảng giải thích bằng lời
        card3 = tk.Frame(
            top_row, bg=BG_CARD,
            highlightbackground=ACCENT_ORANGE, highlightthickness=2,
            padx=12, pady=10
        )
        card3.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3)
        tk.Label(
            card3, text="📋 Giải thích kết quả",
            font=("Segoe UI", 12, "bold"),
            bg=BG_CARD, fg=ACCENT_ORANGE
        ).pack(pady=(2, 8), anchor=tk.W)

        # Nhãn dự đoán
        self.gc_pred_label = tk.Label(
            card3, text="",
            font=("Segoe UI", 11, "bold"),
            bg=BG_CARD, fg=TEXT_PRIMARY,
            wraplength=280, justify=tk.LEFT, anchor=tk.W
        )
        self.gc_pred_label.pack(fill=tk.X, pady=(0, 3))

        # Độ tin cậy
        self.gc_conf_label = tk.Label(
            card3, text="",
            font=("Segoe UI", 10),
            bg=BG_CARD, fg=ACCENT_GREEN,
            anchor=tk.W
        )
        self.gc_conf_label.pack(fill=tk.X, pady=(0, 8))

        tk.Frame(card3, bg=BORDER, height=1).pack(fill=tk.X, pady=5)

        # Giải thích bằng ngôn ngữ tự nhiên
        self.gc_explain_text = tk.Label(
            card3, text="Chọn ảnh để xem phân tích...",
            font=("Segoe UI", 10), bg=BG_CARD, fg=TEXT_SECONDARY,
            wraplength=280, justify=tk.LEFT, anchor=tk.NW
        )
        self.gc_explain_text.pack(fill=tk.BOTH, expand=True, pady=(5, 5))

        # Thống kê chi tiết
        self.gc_attention_stats = tk.Label(
            card3, text="",
            font=("Consolas", 9), bg=BG_CARD, fg=TEXT_DIM,
            justify=tk.LEFT, anchor=tk.W
        )
        self.gc_attention_stats.pack(fill=tk.X, pady=(5, 2))

        # ---- BOTTOM SECTION: Chi tiết kỹ thuật (nhỏ hơn) ----
        tk.Frame(main_content, bg=BORDER, height=1).pack(fill=tk.X, pady=(8, 5))

        tech_header = tk.Frame(main_content, bg=BG_MAIN)
        tech_header.pack(fill=tk.X)
        tk.Label(
            tech_header,
            text="🔧 Quy trình kỹ thuật (Grad-CAM Pipeline)",
            font=("Segoe UI", 10, "bold"),
            bg=BG_MAIN, fg=TEXT_DIM
        ).pack(side=tk.LEFT)

        tech_row = tk.Frame(main_content, bg=BG_MAIN)
        tech_row.pack(fill=tk.X, pady=(5, 0))

        self.gc_steps = []
        small_size = 100

        tech_steps = [
            ("① Input", "Tensor 48×48", ACCENT_GREEN),
            ("② Feature Map", "Conv cuối", ACCENT),
            ("③ Gradients", "Đạo hàm ngược", ACCENT_ORANGE),
            ("④ Trọng số", "GAP → αk", ACCENT_TEAL),
            ("⑤ Heatmap thô", "ReLU + Lọc nhiễu", ACCENT_RED),
            ("⑥ Overlay", "Phủ lên ảnh gốc", ACCENT_ORANGE),
        ]

        for i, (title, desc, color) in enumerate(tech_steps):
            if i > 0:
                tk.Label(
                    tech_row, text="→",
                    font=("Segoe UI", 14, "bold"),
                    bg=BG_MAIN, fg=TEXT_DIM
                ).pack(side=tk.LEFT, padx=2)
            self.gc_steps.append(self._create_step_card(tech_row, title, desc, color, small_size))

        self.gc_info_label = tk.Label(
            self.gradcam_tab,
            text="Chọn ảnh để xem giải thích (Grad-CAM)",
            font=("Segoe UI", 10),
            bg=BG_MAIN,
            fg=TEXT_SECONDARY
        )
        self.gc_info_label.pack(pady=(5, 10))

    def _create_color_legend(self):
        """Tạo thanh gradient màu (jet colormap) để giải thích ý nghĩa màu heatmap."""
        w, h = 260, 14
        legend_arr = np.zeros((h, w, 3), dtype=np.uint8)
        for x in range(w):
            rgb = plt.cm.jet(x / w)[:3]
            legend_arr[:, x] = [int(c * 255) for c in rgb]
        legend_img = Image.fromarray(legend_arr)
        photo = ImageTk.PhotoImage(legend_img)
        self._gc_legend_label.config(image=photo)
        self._gc_legend_label.image = photo

    def _choose_image_for_gradcam(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh để xem Grad-CAM",
            filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.bmp *.gif *.tiff"), ("Tất cả", "*.*")]
        )
        if not path:
            return
        try:
            pil_image = Image.open(path).convert("RGB")
            self._set_selected_image(path, pil_image)
            self._run_gradcam_pipeline(pil_image, f"Giải thích Grad-CAM: {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể mở ảnh:\n{e}")

    def _run_gradcam_pipeline(self, pil_image, info_text):
        if not self.predictor:
            self.gc_info_label.config(text="❌ Lỗi: Model chưa sẵn sàng", fg=ACCENT_RED)
            return
        
        self.gc_info_label.config(text="⏳ Đang phân tích...", fg=ACCENT_ORANGE)
        self.root.update()
        
        try:
            # Chạy Grad-CAM pipeline
            input_tensor = self.predictor._load_and_transform(pil_image)
            target_layer = self.predictor.get_gradcam_target_layer()
            cam_extractor = GradCAM(self.predictor.model, target_layer)
            cam_resized, target_class, steps_data = cam_extractor.generate_cam(input_tensor, return_steps=True)
            
            # Lấy thông tin dự đoán để hiển thị giải thích
            (pred_name, pred_conf, pred_id), _ = self.predictor.predict_full(pil_image, k=5)
            
            self._update_gradcam_display(pil_image, input_tensor, cam_resized, steps_data, pred_name, pred_conf, pred_id)
            self.gc_info_label.config(text=f"✅ {info_text} - Class ID: {target_class}", fg=ACCENT_GREEN)
        except Exception as e:
            self.gc_info_label.config(text=f"❌ Lỗi: {e}", fg=ACCENT_RED)
            print(f"Error in Grad-CAM Pipeline: {e}")

    def _update_gradcam_display(self, pil_image, input_tensor, cam_resized, steps_data, pred_name, pred_conf, pred_id):
        if len(self.gc_steps) < 6:
            return

        try:
            vis_size = (220, 220)
            small_size = (100, 100)
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])

            # ========================================================
            # PHẦN TRÊN: Kết quả trực quan chính
            # ========================================================

            # ── Ảnh gốc ──
            orig_preview = pil_image.copy()
            orig_preview.thumbnail(vis_size, Image.LANCZOS)
            orig_preview = self._pad_to_square(orig_preview, vis_size[0])
            photo_orig = ImageTk.PhotoImage(orig_preview)
            self.gc_orig_label.config(image=photo_orig, text="", width=vis_size[0], height=vis_size[1])
            self.gc_orig_label.image = photo_orig
            w_img, h_img = pil_image.size
            self.gc_orig_info.config(text=f"Kích thước: {w_img}×{h_img}")

            # ── Overlay (★ Kết quả chính) ──
            overlay_pil = overlay_cam_on_image(pil_image, cam_resized)
            overlay_preview = overlay_pil.copy()
            overlay_preview.thumbnail(vis_size, Image.LANCZOS)
            overlay_preview = self._pad_to_square(overlay_preview, vis_size[0])
            photo_overlay = ImageTk.PhotoImage(overlay_preview)
            self.gc_overlay_label.config(image=photo_overlay, text="", width=vis_size[0], height=vis_size[1])
            self.gc_overlay_label.image = photo_overlay

            # ── Bảng giải thích ──
            self.gc_pred_label.config(text=f"🏷️ {pred_name}")

            conf_color = ACCENT_GREEN if pred_conf >= 0.8 else (ACCENT_ORANGE if pred_conf >= 0.5 else ACCENT_RED)
            self.gc_conf_label.config(
                text=f"Độ tin cậy: {pred_conf * 100:.1f}%  ·  Class {pred_id}",
                fg=conf_color
            )

            # Phân tích vùng tập trung
            total_pixels = cam_resized.size
            hot_pixels = int(np.sum(cam_resized > 0.5))
            attention_pct = hot_pixels / total_pixels * 100
            peak_val = float(np.max(cam_resized))

            h_cam, w_cam = cam_resized.shape
            third_h = max(1, h_cam // 3)
            third_w = max(1, w_cam // 3)
            regions = {
                'trung tâm': float(cam_resized[third_h:2*third_h, third_w:2*third_w].mean()),
                'phía trên': float(cam_resized[:third_h, :].mean()),
                'phía dưới': float(cam_resized[2*third_h:, :].mean()),
                'bên trái': float(cam_resized[:, :third_w].mean()),
                'bên phải': float(cam_resized[:, 2*third_w:].mean()),
            }
            top_region = max(regions, key=regions.get)

            # Mô tả vùng tập trung
            if attention_pct > 60:
                focus_desc = "Model nhìn vào hầu hết bề mặt biển báo → nhận diện dựa trên tổng thể hình dạng và ký hiệu."
            elif attention_pct > 30:
                focus_desc = f"Model tập trung vào vùng {top_region} của biển báo → có thể đang nhận diện ký hiệu hoặc hình vẽ bên trong."
            else:
                focus_desc = f"Model tập trung rất hẹp vào vùng {top_region} → đang chú ý vào một chi tiết cụ thể trên biển báo."

            # Mô tả độ tin cậy
            if pred_conf >= 0.95:
                conf_desc = "✅ Model rất tự tin với dự đoán này."
            elif pred_conf >= 0.8:
                conf_desc = "✅ Model khá chắc chắn với kết quả."
            elif pred_conf >= 0.5:
                conf_desc = "⚠ Model chưa hoàn toàn chắc chắn, nên kiểm tra lại ảnh."
            else:
                conf_desc = "❌ Model không tự tin — ảnh có thể bị mờ, lệch hoặc không rõ ràng."

            explain_text = (
                f"{focus_desc}\n\n"
                f"{conf_desc}\n\n"
                f"💡 Cách đọc: Vùng màu đỏ/vàng trên heatmap\n"
                f"là nơi ảnh hưởng lớn nhất đến kết quả.\n"
                f"Vùng xanh dương/tím thì ít ảnh hưởng."
            )
            self.gc_explain_text.config(text=explain_text)

            stats_text = (
                f"Vùng chú ý:  {attention_pct:5.1f}% diện tích\n"
                f"Cường độ:    {peak_val:.2f} (max=1.0)\n"
                f"Tập trung:   {top_region}"
            )
            self.gc_attention_stats.config(text=stats_text)

            # ========================================================
            # PHẦN DƯỚI: Chi tiết kỹ thuật (các bước nhỏ)
            # ========================================================

            # Bước 1: Input Tensor
            inp_arr = input_tensor[0].cpu().numpy().transpose(1, 2, 0)
            inp_arr = std * inp_arr + mean
            inp_arr = np.clip(inp_arr, 0, 1)
            vis1 = (inp_arr * 255).astype(np.uint8)
            preview1 = Image.fromarray(vis1).resize(small_size, Image.NEAREST)
            photo1 = ImageTk.PhotoImage(preview1)
            self.gc_steps[0]["image_label"].config(image=photo1, text="", width=small_size[0], height=small_size[1])
            self.gc_steps[0]["image_label"].image = photo1
            self.gc_steps[0]["info_label"].config(text=f"48×48 normalized")

            # Bước 2: Feature Map (dùng BILINEAR để mượt hơn)
            activations = steps_data['activations']
            act_mean = np.mean(activations, axis=0)
            act_min, act_max = act_mean.min(), act_mean.max()
            if act_max - act_min != 0:
                act_norm = (act_mean - act_min) / (act_max - act_min)
            else:
                act_norm = np.zeros_like(act_mean)
            heatmap_act = plt.cm.viridis(act_norm)[:, :, :3] * 255
            preview2 = Image.fromarray(np.uint8(heatmap_act)).resize(small_size, Image.BILINEAR)
            photo2 = ImageTk.PhotoImage(preview2)
            self.gc_steps[1]["image_label"].config(image=photo2, text="", width=small_size[0], height=small_size[1])
            self.gc_steps[1]["image_label"].image = photo2
            self.gc_steps[1]["info_label"].config(text=f"{activations.shape}")

            # Bước 3: Gradients (dùng BILINEAR)
            gradients = steps_data['gradients']
            grad_mean = np.mean(np.abs(gradients), axis=0)
            g_min, g_max = grad_mean.min(), grad_mean.max()
            if g_max - g_min != 0:
                grad_norm = (grad_mean - g_min) / (g_max - g_min)
            else:
                grad_norm = np.zeros_like(grad_mean)
            heatmap_grad = plt.cm.inferno(grad_norm)[:, :, :3] * 255
            preview3 = Image.fromarray(np.uint8(heatmap_grad)).resize(small_size, Image.BILINEAR)
            photo3 = ImageTk.PhotoImage(preview3)
            self.gc_steps[2]["image_label"].config(image=photo3, text="", width=small_size[0], height=small_size[1])
            self.gc_steps[2]["image_label"].image = photo3
            self.gc_steps[2]["info_label"].config(text=f"magnitude gradient")

            # Bước 4: Trọng số (GAP) — biểu đồ thanh có gradient màu
            weights = steps_data['weights']
            w_vis = weights.copy()
            w_min, w_max = w_vis.min(), w_vis.max()
            if w_max - w_min != 0:
                w_norm = (w_vis - w_min) / (w_max - w_min)
            else:
                w_norm = np.zeros_like(w_vis)
            w_img = Image.new("RGB", small_size, (30, 34, 42))
            draw_w = ImageDraw.Draw(w_img)
            num_bars = min(32, len(weights))
            bar_w = small_size[0] / num_bars
            for i in range(num_bars):
                val = w_norm[i]
                bar_h = int(val * (small_size[1] - 15))
                x0 = i * bar_w
                y0 = small_size[1] - bar_h
                x1 = (i + 1) * bar_w - 1
                y1 = small_size[1]
                # Gradient màu: xanh→vàng→đỏ theo mức quan trọng
                color_r = int(min(255, 80 + 175 * val))
                color_g = int(max(60, 220 * (1 - val * 0.7)))
                color_b = int(100 * (1 - val))
                draw_w.rectangle([x0, y0, x1, y1], fill=(color_r, color_g, color_b))
            photo4 = ImageTk.PhotoImage(w_img)
            self.gc_steps[3]["image_label"].config(image=photo4, text="", width=small_size[0], height=small_size[1])
            self.gc_steps[3]["image_label"].image = photo4
            self.gc_steps[3]["info_label"].config(text=f"αk ({len(weights)} kênh)")

            # Bước 5: Heatmap thô (dùng BILINEAR)
            cam_raw = steps_data['cam_raw']
            heatmap_raw = plt.cm.jet(cam_raw)[:, :, :3] * 255
            preview5 = Image.fromarray(np.uint8(heatmap_raw)).resize(small_size, Image.BILINEAR)
            photo5 = ImageTk.PhotoImage(preview5)
            self.gc_steps[4]["image_label"].config(image=photo5, text="", width=small_size[0], height=small_size[1])
            self.gc_steps[4]["image_label"].image = photo5
            self.gc_steps[4]["info_label"].config(text=f"{cam_raw.shape[0]}×{cam_raw.shape[1]} → 48×48")

            # Bước 6: Overlay (bản nhỏ)
            preview6 = overlay_pil.copy()
            preview6.thumbnail(small_size, Image.LANCZOS)
            preview6 = self._pad_to_square(preview6, small_size[0])
            photo6 = ImageTk.PhotoImage(preview6)
            self.gc_steps[5]["image_label"].config(image=photo6, text="", width=small_size[0], height=small_size[1])
            self.gc_steps[5]["image_label"].image = photo6
            self.gc_steps[5]["info_label"].config(text=f"kết quả cuối cùng")

        except Exception as e:
            for step in self.gc_steps:
                step["info_label"].config(text=f"❌ Lỗi: {e}")
            raise e

if __name__ == "__main__":
    root = tk.Tk()
    app = TrafficSignApp(root)
    root.mainloop()
