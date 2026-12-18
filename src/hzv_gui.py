#!/usr/bin/env python3
"""HZV Studio — Interfaz de escritorio en español para el códec HZV v1.2.0.

Co-Creator & Orchestrator: Miguel Elías Flores
Licencia: Apache-2.0
Cero dependencias externas (solo biblioteca estándar Python + tkinter 8.6).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import queue
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

APP_VERSION = "1.2.0"
APP_AUTHOR = "Miguel Elías Flores"
APP_CREDIT_BADGE = f"Co-Creator & Orchestrator: {APP_AUTHOR} · Open Source Apache-2.0"

ROOT = pathlib.Path(__file__).resolve().parent.parent
ENGINE_PY = ROOT / "src" / "hzv_engine.py"
DLL_PATH = ROOT / "build" / "hzv_native.dll"
CUBIN_PATH = ROOT / "build" / "hzv_sm75.cubin"
PREFERRED_VENV_PY = pathlib.Path(
    r"D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217\.venv\Scripts\python.exe"
)
WINGET_FFMPEG_BIN = pathlib.Path(
    r"C:\Users\alner\AppData\Local\Microsoft\WinGet\Packages"
    r"\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin"
)

# Paleta oscura limpia (#0f141c / #18202c / #3b82f6)
BG = "#0f141c"
CARD = "#18202c"
SURFACE = "#1f2937"
BORDER = "#2b3648"
ACCENT = "#3b82f6"
ACCENT_HOVER = "#2563eb"
SUCCESS = "#10b981"
WARNING = "#f59e0b"
ERROR = "#ef4444"
FG = "#e5ecf6"
FG_MUTED = "#94a3b8"

PROFILE_MAP = {
    "Equilibrado (recomendado)": "balanced",
    "Maxima calidad": "master",
    "Archivo ligero": "compact",
}

VIDA_V12_PRESETS: dict[str, int] = {
    "Streaming Compacto (~1.5 Mbps, q=45)": 45,
    "Streaming Web (~3.0 Mbps, q=65)": 65,
    "Streaming Balanceado (~4.3 Mbps, q=80 - Recomendado)": 80,
    "Alta Fidelidad (~7.5 Mbps, q=92)": 92,
}
VIDA_V12_DEFAULT_PRESET = "Streaming Balanceado (~4.3 Mbps, q=80 - Recomendado)"
VIDA_V12_Q_TO_PRESET: dict[int, str] = {q: label for label, q in VIDA_V12_PRESETS.items()}

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def resolve_python_cli() -> str:
    """Devuelve la ruta de python.exe (no pythonw.exe) para lanzar subprocesos."""
    exe = pathlib.Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        cand = exe.with_name("python.exe")
        if cand.is_file():
            return str(cand)
    if PREFERRED_VENV_PY.is_file():
        return str(PREFERRED_VENV_PY)
    if exe.is_file() and "python" in exe.name.lower():
        return str(exe)
    found = shutil.which("python")
    return found or sys.executable


def find_ffmpeg() -> str | None:
    """Localiza ffmpeg sin ejecutar decodificación."""
    hit = shutil.which("ffmpeg")
    if hit:
        return hit
    cand = WINGET_FFMPEG_BIN / "ffmpeg.exe"
    if cand.is_file():
        return str(cand)
    return None


def probe_hardware_status() -> dict[str, Any]:
    """Consulta el estado del entorno SIN reservar contexto CUDA."""
    status: dict[str, Any] = {
        "gpu_detected": False,
        "gpu_name": "No detectada",
        "gpu_free_mib": None,
        "dll_present": DLL_PATH.is_file(),
        "cubin_present": CUBIN_PATH.is_file(),
        "ffmpeg_path": find_ffmpeg(),
        "ffmpeg_present": False,
        "engine_present": ENGINE_PY.is_file(),
    }
    status["ffmpeg_present"] = bool(status["ffmpeg_path"])

    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            proc = subprocess.run(
                [nvsmi, "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=4,
                creationflags=CREATE_NO_WINDOW,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first_line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first_line.split(",")]
                status["gpu_detected"] = True
                status["gpu_name"] = parts[0] if parts else "GPU NVIDIA"
                if len(parts) >= 2:
                    try:
                        status["gpu_free_mib"] = int(float(parts[1]))
                    except ValueError:
                        status["gpu_free_mib"] = None
        except (OSError, subprocess.TimeoutExpired):
            pass
    return status


class HZVStudioApp:
    """Aplicación principal de escritorio HZV Studio."""

    def __init__(self, root: tk.Tk, *, hw_status: dict[str, Any] | None = None) -> None:
        self.root = root
        self.root.title(f"HZV Studio v{APP_VERSION} — Video y Audio Inteligente")
        self.root.geometry("960x780")
        self.root.minsize(860, 680)
        self.root.configure(bg=BG)

        self.hw_status = hw_status if hw_status is not None else probe_hardware_status()
        self.msg_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.active_proc: subprocess.Popen[str] | None = None
        self.stop_requested = False
        self.last_output_path: pathlib.Path | None = None

        # Variables Pestaña 1 (Mejorar Video)
        self.t1_in = tk.StringVar()
        self.t1_out = tk.StringVar()
        self.t1_profile_label = tk.StringVar(value="Equilibrado (recomendado)")

        # Variables Pestaña 2 (Guardar en .HZV)
        self.t2_in = tk.StringVar()
        self.t2_out = tk.StringVar()
        self.t2_mode = tk.StringVar(value="vida")
        self.t2_preset_label = tk.StringVar(value=VIDA_V12_DEFAULT_PRESET)
        self.t2_quality = tk.IntVar(value=80)
        self.t2_quality_label = tk.StringVar(value="Calidad v1.2: 80 / 100")

        # Variables Pestaña 3 (Abrir .HZV)
        self.t3_in = tk.StringVar()
        self.t3_want_mp4 = tk.BooleanVar(value=True)
        self.t3_want_wav = tk.BooleanVar(value=True)
        self.t3_mp4_out = tk.StringVar()
        self.t3_wav_out = tk.StringVar()

        # Estado y acciones
        self.status_var = tk.StringVar(value="Listo. Elige una pestaña y selecciona tu archivo.")
        self.action_buttons: list[ttk.Button] = []

        self._configure_styles()
        self._build_ui()
        self._update_mode_controls()
        self._poll_queue()

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(".", background=BG, foreground=FG, font=("Segoe UI", 10))
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=CARD)
        style.configure("TLabel", background=BG, foreground=FG)
        style.configure("Card.TLabel", background=CARD, foreground=FG)
        style.configure("Muted.TLabel", background=CARD, foreground=FG_MUTED, font=("Segoe UI", 9))
        style.configure("HeaderTitle.TLabel", background=CARD, foreground=FG, font=("Segoe UI", 18, "bold"))
        style.configure("HeaderSub.TLabel", background=CARD, foreground=FG_MUTED, font=("Segoe UI", 10))
        style.configure("Badge.TLabel", background=SURFACE, foreground="#93c5fd", font=("Segoe UI", 9, "bold"), padding=(10, 4))

        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background=SURFACE,
            foreground=FG_MUTED,
            padding=(16, 9),
            font=("Segoe UI", 10, "bold"),
            borderwidth=0,
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", ACCENT), ("active", "#273449")],
            foreground=[("selected", "#ffffff"), ("active", FG)],
        )

        style.configure(
            "Accent.TButton",
            background=ACCENT,
            foreground="#ffffff",
            font=("Segoe UI", 10, "bold"),
            padding=(16, 9),
            borderwidth=0,
        )
        style.map(
            "Accent.TButton",
            background=[("active", ACCENT_HOVER), ("disabled", "#334155")],
            foreground=[("disabled", "#94a3b8")],
        )

        style.configure(
            "Secondary.TButton",
            background=SURFACE,
            foreground=FG,
            font=("Segoe UI", 9),
            padding=(11, 6),
            borderwidth=1,
            bordercolor=BORDER,
        )
        style.map(
            "Secondary.TButton",
            background=[("active", "#2c3a4f"), ("disabled", "#1e293b")],
            foreground=[("disabled", "#64748b")],
        )

        style.configure(
            "Success.TButton",
            background=SUCCESS,
            foreground="#052e16",
            font=("Segoe UI", 9, "bold"),
            padding=(12, 7),
            borderwidth=0,
        )
        style.map(
            "Success.TButton",
            background=[("active", "#059669"), ("disabled", "#1f2937")],
            foreground=[("disabled", "#64748b")],
        )

        style.configure(
            "TEntry",
            fieldbackground=SURFACE,
            foreground=FG,
            insertcolor=FG,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
            padding=6,
        )
        style.configure(
            "TCombobox",
            fieldbackground=SURFACE,
            background=SURFACE,
            foreground=FG,
            arrowcolor=FG,
            bordercolor=BORDER,
            padding=5,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", SURFACE)],
            foreground=[("readonly", FG)],
            selectbackground=[("readonly", ACCENT)],
            selectforeground=[("readonly", "#ffffff")],
        )

        style.configure("Card.TRadiobutton", background=CARD, foreground=FG, font=("Segoe UI", 10))
        style.map("Card.TRadiobutton", background=[("active", CARD)], foreground=[("active", "#ffffff")])

        style.configure("Card.TCheckbutton", background=CARD, foreground=FG, font=("Segoe UI", 10))
        style.map("Card.TCheckbutton", background=[("active", CARD)], foreground=[("active", "#ffffff")])

        style.configure(
            "HZV.Horizontal.TProgressbar",
            troughcolor=SURFACE,
            background=ACCENT,
            bordercolor=BORDER,
            lightcolor=ACCENT,
            darkcolor=ACCENT,
            thickness=10,
        )

        style.configure(
            "Dark.Horizontal.TScale",
            background=CARD,
            troughcolor=SURFACE,
        )

    def _build_ui(self) -> None:
        container = tk.Frame(self.root, bg=BG, padx=16, pady=14)
        container.pack(fill=tk.BOTH, expand=True)

        # Cabecera
        header = tk.Frame(container, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=16, pady=12)
        header.pack(fill=tk.X, pady=(0, 12))

        top_row = tk.Frame(header, bg=CARD)
        top_row.pack(fill=tk.X)

        title_box = tk.Frame(top_row, bg=CARD)
        title_box.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(title_box, text=f"HZV Studio  v{APP_VERSION}", style="HeaderTitle.TLabel").pack(anchor=tk.W)
        ttk.Label(
            title_box,
            text="Restaura videos de redes, guarda en formato bit-exacto .HZV y verifica integridad CRC-32",
            style="HeaderSub.TLabel",
        ).pack(anchor=tk.W, pady=(2, 0))

        self.badge_label = ttk.Label(top_row, text=APP_CREDIT_BADGE, style="Badge.TLabel")
        self.badge_label.pack(side=tk.RIGHT, anchor=tk.N)

        # Estado del hardware (sin reservar CUDA)
        hw_row = tk.Frame(header, bg=CARD)
        hw_row.pack(fill=tk.X, pady=(10, 0))

        gpu_text = self.hw_status["gpu_name"]
        if self.hw_status["gpu_detected"] and self.hw_status["gpu_free_mib"] is not None:
            gpu_text = f"GPU: {self.hw_status['gpu_name']} ({self.hw_status['gpu_free_mib']} MiB libres)"
        elif self.hw_status["gpu_detected"]:
            gpu_text = f"GPU: {self.hw_status['gpu_name']}"
        else:
            gpu_text = "GPU: No detectada (solo CPU)"

        self._make_pill(hw_row, gpu_text, ok=bool(self.hw_status["gpu_detected"]))
        self._make_pill(hw_row, "DLL nativa C11" if self.hw_status["dll_present"] else "DLL nativa faltante", ok=bool(self.hw_status["dll_present"]))
        self._make_pill(hw_row, "Kernel sm_75 cubin" if self.hw_status["cubin_present"] else "cubin sm_75 faltante", ok=bool(self.hw_status["cubin_present"]))
        self._make_pill(hw_row, "FFmpeg listo" if self.hw_status["ffmpeg_present"] else "FFmpeg no encontrado", ok=bool(self.hw_status["ffmpeg_present"]))

        # Pestañas principales
        self.notebook = ttk.Notebook(container)
        self.notebook.pack(fill=tk.BOTH, expand=False, pady=(0, 12))

        self.tab1 = tk.Frame(self.notebook, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=18, pady=16)
        self.tab2 = tk.Frame(self.notebook, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=18, pady=16)
        self.tab3 = tk.Frame(self.notebook, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=18, pady=16)

        self.notebook.add(self.tab1, text="  1. Restaurar Video (Anti-Instagram)  ")
        self.notebook.add(self.tab2, text="  2. Guardar en .HZV (v1.2 Streaming / Lossless)  ")
        self.notebook.add(self.tab3, text="  3. Abrir .HZV (-> MP4 / WAV)  ")

        self._build_tab1()
        self._build_tab2()
        self._build_tab3()

        # Panel inferior: progreso y registro
        log_card = tk.Frame(container, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=12)
        log_card.pack(fill=tk.BOTH, expand=True)

        status_row = tk.Frame(log_card, bg=CARD)
        status_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(status_row, textvariable=self.status_var, style="Card.TLabel", font=("Segoe UI", 9, "bold")).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )

        self.btn_open_folder = ttk.Button(
            status_row,
            text="Abrir carpeta con el resultado",
            style="Success.TButton",
            command=self._open_result_folder,
            state=tk.DISABLED,
        )
        self.btn_open_folder.pack(side=tk.RIGHT, padx=(8, 0))

        self.btn_stop = ttk.Button(
            status_row,
            text="Detener",
            style="Secondary.TButton",
            command=self._stop_job,
            state=tk.DISABLED,
        )
        self.btn_stop.pack(side=tk.RIGHT)

        self.progress = ttk.Progressbar(log_card, style="HZV.Horizontal.TProgressbar", mode="determinate", maximum=100)
        self.progress.pack(fill=tk.X, pady=(0, 8))

        log_frame = tk.Frame(log_card, bg="#0b1017", highlightbackground=BORDER, highlightthickness=1)
        log_frame.pack(fill=tk.BOTH, expand=True)

        self.log_text = tk.Text(
            log_frame,
            height=9,
            bg="#0b1017",
            fg="#cbd5e1",
            insertbackground=FG,
            relief=tk.FLAT,
            font=("Consolas", 9),
            wrap=tk.WORD,
            padx=8,
            pady=6,
            state=tk.DISABLED,
        )
        scroll = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self._append_log(f"HZV Studio v{APP_VERSION} listo. {APP_CREDIT_BADGE}\n")
        self._append_log("Nota: Esta ventana NO reserva VRAM CUDA hasta que pulses un botón de proceso.\n")

    def _make_pill(self, parent: tk.Widget, text: str, *, ok: bool) -> tk.Label:
        dot_color = SUCCESS if ok else WARNING
        lbl = tk.Label(
            parent,
            text=f"● {text}",
            bg=SURFACE,
            fg=dot_color if ok else "#fbbf24",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3,
        )
        lbl.pack(side=tk.LEFT, padx=(0, 8))
        return lbl

    def _build_tab1(self) -> None:
        ttk.Label(
            self.tab1,
            text="Ideal para videos descargados de Instagram, TikTok o WhatsApp que se ven con bloques o audio apagado.",
            style="Muted.TLabel",
        ).pack(anchor=tk.W, pady=(0, 12))

        grid = tk.Frame(self.tab1, bg=CARD)
        grid.pack(fill=tk.X)
        grid.columnconfigure(1, weight=1)

        ttk.Label(grid, text="Video de entrada:", style="Card.TLabel").grid(row=0, column=0, sticky=tk.W, pady=6, padx=(0, 10))
        ttk.Entry(grid, textvariable=self.t1_in).grid(row=0, column=1, sticky=tk.EW, pady=6)
        ttk.Button(grid, text="Elegir video...", style="Secondary.TButton", command=self._pick_t1_in).grid(
            row=0, column=2, padx=(8, 0), pady=6
        )

        ttk.Label(grid, text="Calidad de salida:", style="Card.TLabel").grid(row=1, column=0, sticky=tk.W, pady=6, padx=(0, 10))
        combo = ttk.Combobox(
            grid,
            textvariable=self.t1_profile_label,
            values=list(PROFILE_MAP.keys()),
            state="readonly",
            width=32,
        )
        combo.grid(row=1, column=1, sticky=tk.W, pady=6)
        ttk.Label(
            grid,
            text="Equilibrado = mejor balance peso/calidad (profile: balanced)",
            style="Muted.TLabel",
        ).grid(row=1, column=2, sticky=tk.W, padx=(8, 0), pady=6)

        ttk.Label(grid, text="Archivo MP4 final:", style="Card.TLabel").grid(row=2, column=0, sticky=tk.W, pady=6, padx=(0, 10))
        ttk.Entry(grid, textvariable=self.t1_out).grid(row=2, column=1, sticky=tk.EW, pady=6)
        ttk.Button(grid, text="Guardar como...", style="Secondary.TButton", command=self._pick_t1_out).grid(
            row=2, column=2, padx=(8, 0), pady=6
        )

        btn_row = tk.Frame(self.tab1, bg=CARD)
        btn_row.pack(fill=tk.X, pady=(16, 0))
        self.btn_tab1_run = ttk.Button(
            btn_row,
            text="Mejorar Video (Redes -> MP4)",
            style="Accent.TButton",
            command=self._run_tab1,
        )
        self.btn_tab1_run.pack(side=tk.LEFT)
        self.action_buttons.append(self.btn_tab1_run)

    def _build_tab2(self) -> None:
        ttk.Label(
            self.tab2,
            text="Empaqueta video y audio en .HZV (v1.2: ME 16x16 + 4 sub-bandas deadzone + BinRC C11 + CRC-32). Compatible con v1.1.",
            style="Muted.TLabel",
        ).pack(anchor=tk.W, pady=(0, 12))

        grid = tk.Frame(self.tab2, bg=CARD)
        grid.pack(fill=tk.X)
        grid.columnconfigure(1, weight=1)

        ttk.Label(grid, text="Video de entrada:", style="Card.TLabel").grid(row=0, column=0, sticky=tk.W, pady=6, padx=(0, 10))
        ttk.Entry(grid, textvariable=self.t2_in).grid(row=0, column=1, sticky=tk.EW, pady=6)
        ttk.Button(grid, text="Elegir video...", style="Secondary.TButton", command=self._pick_t2_in).grid(
            row=0, column=2, padx=(8, 0), pady=6
        )

        ttk.Label(grid, text="Modo de guardado:", style="Card.TLabel").grid(row=1, column=0, sticky=tk.W, pady=6, padx=(0, 10))
        mode_row = tk.Frame(grid, bg=CARD)
        mode_row.grid(row=1, column=1, columnspan=2, sticky=tk.W, pady=6)
        ttk.Radiobutton(
            mode_row,
            text="Modo V v1.2 — Streaming GPU (ME 16x16 + BinRC)",
            variable=self.t2_mode,
            value="vida",
            style="Card.TRadiobutton",
            command=self._update_mode_controls,
        ).pack(side=tk.LEFT, padx=(0, 18))
        ttk.Radiobutton(
            mode_row,
            text="Modo L (100% Lossless)",
            variable=self.t2_mode,
            value="lossless",
            style="Card.TRadiobutton",
            command=self._update_mode_controls,
        ).pack(side=tk.LEFT)

        ttk.Label(grid, text="Preset Modo V v1.2:", style="Card.TLabel").grid(row=2, column=0, sticky=tk.W, pady=6, padx=(0, 10))
        self.t2_preset_combo = ttk.Combobox(
            grid,
            textvariable=self.t2_preset_label,
            values=list(VIDA_V12_PRESETS.keys()) + ["Personalizado (usar deslizador)"],
            state="readonly",
            width=48,
        )
        self.t2_preset_combo.grid(row=2, column=1, columnspan=2, sticky=tk.W, pady=6)
        self.t2_preset_combo.bind("<<ComboboxSelected>>", self._on_vida_preset_selected)

        ttk.Label(grid, text="Ajuste fino (q):", style="Card.TLabel").grid(row=3, column=0, sticky=tk.W, pady=6, padx=(0, 10))
        q_row = tk.Frame(grid, bg=CARD)
        q_row.grid(row=3, column=1, columnspan=2, sticky=tk.EW, pady=6)
        self.t2_scale = ttk.Scale(
            q_row,
            from_=10,
            to=100,
            orient=tk.HORIZONTAL,
            style="Dark.Horizontal.TScale",
            command=self._on_quality_slide,
        )
        self.t2_scale.set(80)
        self.t2_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 12))
        self.t2_q_lbl = ttk.Label(q_row, textvariable=self.t2_quality_label, style="Card.TLabel", width=26)
        self.t2_q_lbl.pack(side=tk.LEFT)

        ttk.Label(grid, text="Archivo .HZV final:", style="Card.TLabel").grid(row=4, column=0, sticky=tk.W, pady=6, padx=(0, 10))
        ttk.Entry(grid, textvariable=self.t2_out).grid(row=4, column=1, sticky=tk.EW, pady=6)
        ttk.Button(grid, text="Guardar como...", style="Secondary.TButton", command=self._pick_t2_out).grid(
            row=4, column=2, padx=(8, 0), pady=6
        )

        btn_row = tk.Frame(self.tab2, bg=CARD)
        btn_row.pack(fill=tk.X, pady=(16, 0))
        self.btn_tab2_run = ttk.Button(
            btn_row,
            text="Guardar en .HZV",
            style="Accent.TButton",
            command=self._run_tab2,
        )
        self.btn_tab2_run.pack(side=tk.LEFT)
        self.action_buttons.append(self.btn_tab2_run)

    def _build_tab3(self) -> None:
        ttk.Label(
            self.tab3,
            text="Abre un archivo .HZV, comprueba automáticamente cada bloque con CRC-32 y exporta MP4 y/o audio WAV exacto.",
            style="Muted.TLabel",
        ).pack(anchor=tk.W, pady=(0, 12))

        grid = tk.Frame(self.tab3, bg=CARD)
        grid.pack(fill=tk.X)
        grid.columnconfigure(1, weight=1)

        ttk.Label(grid, text="Archivo .HZV:", style="Card.TLabel").grid(row=0, column=0, sticky=tk.W, pady=6, padx=(0, 10))
        ttk.Entry(grid, textvariable=self.t3_in).grid(row=0, column=1, sticky=tk.EW, pady=6)
        ttk.Button(grid, text="Elegir .HZV...", style="Secondary.TButton", command=self._pick_t3_in).grid(
            row=0, column=2, padx=(8, 0), pady=6
        )

        opts_row = tk.Frame(grid, bg=CARD)
        opts_row.grid(row=1, column=0, columnspan=3, sticky=tk.W, pady=(8, 4))
        ttk.Checkbutton(
            opts_row,
            text="Exportar video MP4",
            variable=self.t3_want_mp4,
            style="Card.TCheckbutton",
        ).pack(side=tk.LEFT, padx=(0, 22))
        ttk.Checkbutton(
            opts_row,
            text="Exportar audio sin perdida (WAV)",
            variable=self.t3_want_wav,
            style="Card.TCheckbutton",
        ).pack(side=tk.LEFT)

        ttk.Label(grid, text="Salida MP4:", style="Card.TLabel").grid(row=2, column=0, sticky=tk.W, pady=4, padx=(0, 10))
        ttk.Entry(grid, textvariable=self.t3_mp4_out).grid(row=2, column=1, columnspan=2, sticky=tk.EW, pady=4)

        ttk.Label(grid, text="Salida WAV:", style="Card.TLabel").grid(row=3, column=0, sticky=tk.W, pady=4, padx=(0, 10))
        ttk.Entry(grid, textvariable=self.t3_wav_out).grid(row=3, column=1, columnspan=2, sticky=tk.EW, pady=4)

        btn_row = tk.Frame(self.tab3, bg=CARD)
        btn_row.pack(fill=tk.X, pady=(14, 0))
        self.btn_tab3_run = ttk.Button(
            btn_row,
            text="Abrir y Verificar .HZV",
            style="Accent.TButton",
            command=self._run_tab3,
        )
        self.btn_tab3_run.pack(side=tk.LEFT)
        self.action_buttons.append(self.btn_tab3_run)

    # --- Helpers de UI ---
    def _on_vida_preset_selected(self, _event: Any = None) -> None:
        label = self.t2_preset_label.get()
        if label in VIDA_V12_PRESETS:
            q = VIDA_V12_PRESETS[label]
            self.t2_quality.set(q)
            self.t2_scale.set(q)
            self.t2_quality_label.set(f"Calidad v1.2: {q} / 100")

    def _on_quality_slide(self, value: str) -> None:
        q = int(round(float(value)))
        self.t2_quality.set(q)
        if self.t2_mode.get() == "vida":
            self.t2_quality_label.set(f"Calidad v1.2: {q} / 100")
            matched = VIDA_V12_Q_TO_PRESET.get(q)
            if matched:
                self.t2_preset_label.set(matched)
            else:
                self.t2_preset_label.set("Personalizado (usar deslizador)")

    def _update_mode_controls(self) -> None:
        is_vida = self.t2_mode.get() == "vida"
        if is_vida:
            self.t2_preset_combo.configure(state="readonly")
            self.t2_scale.state(["!disabled"])
            self.t2_quality_label.set(f"Calidad v1.2: {self.t2_quality.get()} / 100")
        else:
            self.t2_preset_combo.configure(state="disabled")
            self.t2_scale.state(["disabled"])
            self.t2_quality_label.set("No aplica (100% Lossless)")
        inp = self.t2_in.get().strip()
        if inp:
            p = pathlib.Path(inp)
            suffix = "_v12.hzv" if is_vida else "_lossless.hzv"
            self.t2_out.set(str(p.with_name(p.stem + suffix)))

    def _pick_t1_in(self) -> None:
        path = filedialog.askopenfilename(
            title="Elige el video a mejorar",
            filetypes=[("Videos", "*.mp4 *.mov *.mkv *.avi *.webm"), ("Todos", "*.*")],
        )
        if path:
            p = pathlib.Path(path)
            self.t1_in.set(str(p))
            self.t1_out.set(str(p.with_name(p.stem + "_HZV_Restaurado.mp4")))

    def _pick_t1_out(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Guardar video mejorado como",
            defaultextension=".mp4",
            filetypes=[("Video MP4", "*.mp4")],
        )
        if path:
            self.t1_out.set(path)

    def _pick_t2_in(self) -> None:
        path = filedialog.askopenfilename(
            title="Elige el video a guardar en .HZV",
            filetypes=[("Videos", "*.mp4 *.mov *.mkv *.avi *.webm"), ("Todos", "*.*")],
        )
        if path:
            p = pathlib.Path(path)
            self.t2_in.set(str(p))
            suffix = "_v12.hzv" if self.t2_mode.get() == "vida" else "_lossless.hzv"
            self.t2_out.set(str(p.with_name(p.stem + suffix)))

    def _pick_t2_out(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Guardar archivo .HZV como",
            defaultextension=".hzv",
            filetypes=[("Archivo HZV", "*.hzv")],
        )
        if path:
            self.t2_out.set(path)

    def _pick_t3_in(self) -> None:
        path = filedialog.askopenfilename(
            title="Elige un archivo .HZV",
            filetypes=[("Archivo HZV", "*.hzv"), ("Todos", "*.*")],
        )
        if path:
            p = pathlib.Path(path)
            self.t3_in.set(str(p))
            self.t3_mp4_out.set(str(p.with_name(p.stem + "_Decodificado.mp4")))
            self.t3_wav_out.set(str(p.with_name(p.stem + "_Audio.wav")))

    # --- Lanzamiento de trabajos ---
    def _run_tab1(self) -> None:
        inp = self.t1_in.get().strip()
        out = self.t1_out.get().strip()
        if not inp or not pathlib.Path(inp).is_file():
            messagebox.showwarning("Falta video", "Por favor elige un archivo de video válido.")
            return
        if not out:
            out = str(pathlib.Path(inp).with_name(pathlib.Path(inp).stem + "_HZV_Restaurado.mp4"))
            self.t1_out.set(out)
        profile = PROFILE_MAP.get(self.t1_profile_label.get(), "balanced")
        cmd = [resolve_python_cli(), "-B", str(ENGINE_PY), "reconstruct", inp, out, "--profile", profile]
        self._start_job(cmd, output_path=pathlib.Path(out), label=f"Mejorando video ({profile})...")

    def _run_tab2(self) -> None:
        inp = self.t2_in.get().strip()
        out = self.t2_out.get().strip()
        mode = self.t2_mode.get()
        if not inp or not pathlib.Path(inp).is_file():
            messagebox.showwarning("Falta video", "Por favor elige un archivo de video válido.")
            return
        if not out:
            suffix = "_v12.hzv" if mode == "vida" else "_lossless.hzv"
            out = str(pathlib.Path(inp).with_name(pathlib.Path(inp).stem + suffix))
            self.t2_out.set(out)
        cmd = [resolve_python_cli(), "-B", str(ENGINE_PY), "encode", inp, out, "--mode", mode]
        if mode == "vida":
            cmd.extend(["--vida-q", str(self.t2_quality.get()), "--gop", "150"])
        self._start_job(cmd, output_path=pathlib.Path(out), label=f"Guardando en .HZV v1.2 (modo {mode})...")

    def _run_tab3(self) -> None:
        inp = self.t3_in.get().strip()
        if not inp or not pathlib.Path(inp).is_file():
            messagebox.showwarning("Falta archivo", "Por favor elige un archivo .hzv válido.")
            return
        p = pathlib.Path(inp)
        cmd = [resolve_python_cli(), "-B", str(ENGINE_PY), "decode", inp]
        primary_out: pathlib.Path = p
        if self.t3_want_mp4.get():
            mp4_out = self.t3_mp4_out.get().strip() or str(p.with_name(p.stem + "_Decodificado.mp4"))
            self.t3_mp4_out.set(mp4_out)
            cmd.extend(["--out-mp4", mp4_out])
            primary_out = pathlib.Path(mp4_out)
        if self.t3_want_wav.get():
            wav_out = self.t3_wav_out.get().strip() or str(p.with_name(p.stem + "_Audio.wav"))
            self.t3_wav_out.set(wav_out)
            cmd.extend(["--out-wav", wav_out])
            if not self.t3_want_mp4.get():
                primary_out = pathlib.Path(wav_out)
        self._start_job(cmd, output_path=primary_out, label="Verificando CRC-32 y abriendo .HZV...")

    def _start_job(self, cmd: list[str], *, output_path: pathlib.Path, label: str) -> None:
        if self.worker and self.worker.is_alive():
            return
        if not ENGINE_PY.is_file():
            messagebox.showerror("Error", f"No se encontró el motor:\n{ENGINE_PY}")
            return

        self.stop_requested = False
        self.last_output_path = output_path
        self.btn_open_folder.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.NORMAL)
        for btn in self.action_buttons:
            btn.configure(state=tk.DISABLED)

        self.status_var.set(label)
        self.progress.configure(mode="indeterminate")
        self.progress.start(14)

        self._append_log("\n" + "=" * 68 + "\n")
        self._append_log(f"> Ejecutando: {' '.join(cmd)}\n")

        self.worker = threading.Thread(target=self._run_subprocess, args=(cmd,), daemon=True)
        self.worker.start()

    def _run_subprocess(self, cmd: list[str]) -> None:
        try:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=CREATE_NO_WINDOW,
            )
            self.active_proc = proc
            assert proc.stdout is not None
            for line in proc.stdout:
                self.msg_queue.put(("log", line))
            rc = proc.wait()
            self.msg_queue.put(("done", rc))
        except Exception as exc:  # noqa: BLE001
            self.msg_queue.put(("log", f"[ERROR] {exc}\n"))
            self.msg_queue.put(("done", -1))
        finally:
            self.active_proc = None

    def _stop_job(self) -> None:
        self.stop_requested = True
        proc = self.active_proc
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                self._append_log("\n[Aviso] Cancelando proceso a petición del usuario...\n")
            except OSError:
                pass

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self.msg_queue.get_nowait()
                if kind == "log":
                    self._append_log(str(payload))
                elif kind == "done":
                    self._on_job_done(int(payload))
        except queue.Empty:
            pass
        if self.root.winfo_exists():
            self.root.after(80, self._poll_queue)

    def _on_job_done(self, rc: int) -> None:
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self.btn_stop.configure(state=tk.DISABLED)
        for btn in self.action_buttons:
            btn.configure(state=tk.NORMAL)

        if self.stop_requested:
            self.progress["value"] = 0
            self.status_var.set("Proceso cancelado por el usuario.")
            return

        if rc == 0:
            self.progress["value"] = 100
            self.status_var.set("¡Listo! Proceso completado correctamente.")
            if self.last_output_path and (self.last_output_path.exists() or self.last_output_path.parent.exists()):
                self.btn_open_folder.configure(state=tk.NORMAL)
            self._append_log("[OK] Finalizado con código 0.\n")
        else:
            self.progress["value"] = 0
            self.status_var.set(f"Ocurrió un error (código {rc}). Revisa el registro inferior.")
            self._append_log(f"[FALLO] Código de salida: {rc}\n")

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, text)
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _open_result_folder(self) -> None:
        if not self.last_output_path:
            return
        folder = self.last_output_path if self.last_output_path.is_dir() else self.last_output_path.parent
        if folder.exists():
            try:
                os.startfile(str(folder))  # type: ignore[attr-defined]
            except OSError as exc:
                messagebox.showerror("No se pudo abrir la carpeta", str(exc))


def run_self_check() -> int:
    """Construye toda la GUI en modo oculto y verifica pestañas, botones y hardware."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass

    root = tk.Tk()
    root.withdraw()
    app = HZVStudioApp(root)
    root.update_idletasks()

    tabs_count = len(app.notebook.tabs())
    buttons_ok = len(app.action_buttons) == 3 and app.btn_open_folder is not None and app.btn_stop is not None
    hw = dict(app.hw_status)
    root.destroy()

    if tabs_count != 3 or not buttons_ok:
        print(
            json.dumps(
                {
                    "gui_self_check": "FAIL",
                    "author": APP_AUTHOR,
                    "version": APP_VERSION,
                    "tabs": tabs_count,
                    "buttons_ok": buttons_ok,
                },
                ensure_ascii=False,
            )
        )
        return 1

    payload = {
        "gui_self_check": "OK",
        "author": APP_AUTHOR,
        "version": APP_VERSION,
        "dll_present": bool(hw["dll_present"]),
        "cubin_present": bool(hw["cubin_present"]),
        "ffmpeg_present": bool(hw["ffmpeg_present"]),
        "gpu_detected": bool(hw["gpu_detected"]),
        "tabs": tabs_count,
        "buttons_count": len(app.action_buttons),
        "streaming_presets": len(VIDA_V12_PRESETS),
        "credit_visible": APP_AUTHOR in APP_CREDIT_BADGE,
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hzv-studio", description="HZV Studio GUI")
    parser.add_argument("--self-check", action="store_true", help="Verifica la interfaz sin abrir ventana y devuelve JSON")
    args = parser.parse_args(argv)

    if args.self_check:
        return run_self_check()

    root = tk.Tk()
    HZVStudioApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
