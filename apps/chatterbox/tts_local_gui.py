from __future__ import annotations

import gc
import os
import queue
import subprocess
import threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "data" / "chatterbox" / "output"
CACHE_ROOT = ROOT / "cache"

os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "huggingface"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(CACHE_ROOT / "huggingface" / "hub"))
os.environ.setdefault("TORCH_HOME", str(CACHE_ROOT / "torch"))
os.environ.setdefault("PKUSEG_HOME", str(CACHE_ROOT / "pkuseg"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")


class NarracaoLocal:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Narração Local")
        self.root.geometry("820x650")
        self.root.minsize(700, 560)

        self.model = None
        self.torch = None
        self.torchaudio = None
        self.last_file: Path | None = None
        self.messages: queue.Queue[tuple[str, object]] = queue.Queue()
        self.busy = False

        self.language = tk.StringVar(value="Português (Brasil)")
        self.reference = tk.StringVar()
        self.exaggeration = tk.DoubleVar(value=0.50)
        self.cfg_weight = tk.DoubleVar(value=0.50)
        self.temperature = tk.DoubleVar(value=0.80)
        self.keep_loaded = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Pronto. A primeira geração prepara o modelo local.")

        self._build()
        self.root.after(150, self._drain_messages)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _build(self) -> None:
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")

        frame = ttk.Frame(self.root, padding=18)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Narração Local", font=("Segoe UI", 20, "bold")).pack(anchor="w")
        ttk.Label(
            frame,
            text="Digite o texto, escolha o idioma e gere um arquivo WAV local.",
        ).pack(anchor="w", pady=(2, 14))

        ttk.Label(frame, text="Texto para narrar", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.text = tk.Text(frame, height=12, wrap="word", font=("Segoe UI", 11), undo=True)
        self.text.pack(fill="both", expand=True, pady=(5, 12))
        self.text.insert("1.0", "Olá! Este é um teste da minha narração local em português do Brasil.")

        row = ttk.Frame(frame)
        row.pack(fill="x", pady=(0, 10))
        ttk.Label(row, text="Idioma:").pack(side="left")
        ttk.Combobox(
            row,
            textvariable=self.language,
            values=("Português (Brasil)", "English"),
            state="readonly",
            width=23,
        ).pack(side="left", padx=(7, 18))
        ttk.Checkbutton(
            row,
            text="Manter modelo carregado entre gerações",
            variable=self.keep_loaded,
        ).pack(side="left")

        ref_box = ttk.LabelFrame(frame, text="Voz de referência (opcional)", padding=10)
        ref_box.pack(fill="x", pady=(0, 10))
        ttk.Entry(ref_box, textvariable=self.reference).pack(side="left", fill="x", expand=True)
        ttk.Button(ref_box, text="Escolher áudio...", command=self._choose_reference).pack(side="left", padx=(8, 4))
        ttk.Button(ref_box, text="Limpar", command=lambda: self.reference.set("")).pack(side="left")
        ttk.Label(
            frame,
            text="Use sua própria voz ou uma voz para a qual você tenha autorização.",
            foreground="#6a6a6a",
        ).pack(anchor="w", pady=(0, 10))

        controls = ttk.LabelFrame(frame, text="Ajustes", padding=10)
        controls.pack(fill="x", pady=(0, 12))
        self._slider(controls, "Expressividade", self.exaggeration, 0.0, 1.0, 0)
        self._slider(controls, "Fidelidade à voz", self.cfg_weight, 0.0, 1.0, 1)
        self._slider(controls, "Variação", self.temperature, 0.2, 1.2, 2)

        actions = ttk.Frame(frame)
        actions.pack(fill="x")
        self.generate_button = ttk.Button(actions, text="Gerar narração", command=self._start_generation)
        self.generate_button.pack(side="left")
        self.play_button = ttk.Button(actions, text="Ouvir último", command=self._play, state="disabled")
        self.play_button.pack(side="left", padx=8)
        ttk.Button(actions, text="Abrir pasta", command=self._open_output).pack(side="left")

        self.progress = ttk.Progressbar(frame, mode="indeterminate")
        self.progress.pack(fill="x", pady=(14, 6))
        ttk.Label(frame, textvariable=self.status, wraplength=760).pack(anchor="w")

    @staticmethod
    def _slider(parent: ttk.LabelFrame, label: str, variable: tk.DoubleVar, low: float, high: float, row: int) -> None:
        ttk.Label(parent, text=label, width=19).grid(row=row, column=0, sticky="w")
        ttk.Scale(parent, variable=variable, from_=low, to=high).grid(row=row, column=1, sticky="ew", padx=8)
        value = ttk.Label(parent, width=5)
        value.grid(row=row, column=2)
        variable.trace_add("write", lambda *_args, v=variable, w=value: w.config(text=f"{v.get():.2f}"))
        value.config(text=f"{variable.get():.2f}")
        parent.columnconfigure(1, weight=1)

    def _choose_reference(self) -> None:
        path = filedialog.askopenfilename(
            title="Escolha uma voz de referência autorizada",
            filetypes=(("Áudio", "*.wav *.mp3 *.flac *.m4a *.ogg"), ("Todos os arquivos", "*.*")),
        )
        if path:
            self.reference.set(path)

    def _start_generation(self) -> None:
        if self.busy:
            return
        text = self.text.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Texto vazio", "Digite o texto que deseja narrar.")
            return
        if len(text) > 1800:
            messagebox.showwarning("Texto longo", "Use até 1.800 caracteres por geração para manter a estabilidade.")
            return
        ref = self.reference.get().strip()
        if ref and not Path(ref).is_file():
            messagebox.showerror("Áudio não encontrado", "O arquivo de voz de referência não existe.")
            return

        self.busy = True
        self.generate_button.config(state="disabled")
        self.play_button.config(state="disabled")
        self.progress.start(12)
        self.status.set("Carregando o modelo local...")
        args = (
            text,
            "pt" if self.language.get().startswith("Português") else "en",
            ref or None,
            self.exaggeration.get(),
            self.cfg_weight.get(),
            self.temperature.get(),
            self.keep_loaded.get(),
        )
        threading.Thread(target=self._generate, args=args, daemon=True).start()

    def _generate(self, text: str, language: str, reference: str | None, exaggeration: float,
                  cfg_weight: float, temperature: float, keep_loaded: bool) -> None:
        try:
            import time
            started = time.perf_counter()
            if self.model is None:
                import torch
                import torchaudio
                from chatterbox.mtl_tts import ChatterboxMultilingualTTS

                device = os.environ.get("IA_TTS_DEVICE", "auto")
                if device not in {"auto", "cpu", "cuda"}:
                    raise ValueError("IA_TTS_DEVICE deve ser auto, cpu ou cuda.")
                if device == "auto":
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                if device == "cuda" and not torch.cuda.is_available():
                    raise RuntimeError("CUDA não está disponível.")
                self.torch = torch
                self.torchaudio = torchaudio
                self.model = ChatterboxMultilingualTTS.from_pretrained(device=device)
            self.messages.put(("status", "Gerando o áudio..."))
            wav = self.model.generate(
                text,
                language_id=language,
                audio_prompt_path=reference,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                temperature=temperature,
            )
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            path = OUTPUT_DIR / f"Narracao-{language}-{datetime.now():%Y%m%d-%H%M%S}.wav"
            self.torchaudio.save(str(path), wav.cpu(), self.model.sr)
            elapsed = time.perf_counter() - started
            self.last_file = path
            del wav

            if not keep_loaded:
                self.model = None
                gc.collect()
                if self.torch.cuda.is_available():
                    self.torch.cuda.empty_cache()
                unloaded = " O modelo foi descarregado."
            else:
                unloaded = " O modelo ficou carregado para a próxima geração."
            self.messages.put(("done", (path, elapsed, unloaded)))
        except Exception as exc:
            self.model = None
            if self.torch is not None and self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()
            self.messages.put(("error", str(exc)))

    def _drain_messages(self) -> None:
        try:
            while True:
                kind, payload = self.messages.get_nowait()
                if kind == "status":
                    self.status.set(str(payload))
                elif kind == "done":
                    path, elapsed, unloaded = payload
                    self._finish()
                    self.play_button.config(state="normal")
                    self.status.set(f"Concluído em {elapsed:.1f}s: {path}.{unloaded}")
                elif kind == "error":
                    self._finish()
                    self.status.set("Falha ao gerar. A GPU foi liberada.")
                    messagebox.showerror("Falha na narração", str(payload))
        except queue.Empty:
            pass
        self.root.after(150, self._drain_messages)

    def _finish(self) -> None:
        self.busy = False
        self.progress.stop()
        self.generate_button.config(state="normal")

    def _play(self) -> None:
        if self.last_file and self.last_file.exists() and os.name == "nt":
            import winsound
            winsound.PlaySound(str(self.last_file), winsound.SND_FILENAME | winsound.SND_ASYNC)
        elif self.last_file and self.last_file.exists():
            self._open_path(self.last_file)

    @staticmethod
    def _open_output() -> None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        NarracaoLocal._open_path(OUTPUT_DIR)

    @staticmethod
    def _open_path(path: Path) -> None:
        import sys
        if os.name == "nt":
            os.startfile(path)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])

    def _close(self) -> None:
        if self.busy and not messagebox.askyesno("Fechar", "Uma narração está sendo gerada. Deseja fechar mesmo assim?"):
            return
        self.model = None
        if self.torch is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        self.root.destroy()


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    window = tk.Tk()
    NarracaoLocal(window)
    window.mainloop()
