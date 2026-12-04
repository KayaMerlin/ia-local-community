"""Independent local Tk helper. Displays hardware status, copies CLI commands, and can open Web Studio."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import ttk

import hardware

EXAMPLES = {
    "Verificação local (JSON)": "python community.py doctor --json",
    "Diagnóstico & Guia (Setup)": "python community.py setup",
    "Configuração Persistente": "python community.py config show",
    "Otimização Multi-GPU": "python community.py hardware",
    "Interface Web Studio": "python community.py ui --open",
    "Presets Criativos": "python community.py presets",
    "Modelos (Catálogo Ollama)": "python community.py models ollama-catalog",
    "Modelos (Buscar HF API)": 'python community.py models search-hf "wan 2.1" --kind video',
    "Chat Local (Streaming)": 'python community.py chat "Explique o modo VRAM Relay" --stream',
    "Chat Nuvem BYOK (Opt-in)": 'python community.py chat "Explique IA híbrida" --cloud-provider openrouter --allow-cloud --stream',
    "Visão (Imagem → Prompt/OCR)": 'python community.py vision ./imagem.png --task reverse-prompt',
    "Provedores Nuvem (BYOK)": "python community.py cloud providers",
    "Benchmark Multi-GPU": "python community.py benchmark --dry-run",
    "Programação": "python community.py code ./projeto --model qwen3:1.7b",
    "Imagem com Preset": 'python community.py image --checkpoint auto --preset cinematic --quality balanced --prompt "Barco de papel em uma poça" --wait',
    "Imagens Contínuas (Img2Img)": 'python community.py image --checkpoint auto --auto-gpu --prompt "Barco de papel navegando" --count 4 --chain --anchor-first --relay-vram --wait',
    "ControlNet / Inpainting": 'python community.py image --checkpoint auto --prompt "Barco de papel" --controlnet control_v11p_sd15_canny_fp16.safetensors --upload-control ./borda.png --wait',
    "Upscale 2x / 4x": "python community.py upscale ./imagem.png --scale 2.0 --out ./imagem_2x.png",
    "Imagem Flux / GGUF": 'python community.py flux-image --unet flux1-dev-Q4_K_S.gguf --loader gguf --prompt "Paper boat at twilight" --relay-vram --wait',
    "Chat & Melhorar Prompt": 'python community.py enhance-prompt "barco de papel na chuva" --mode image',
    "Vídeo Leve (Wan 2.1)": 'python community.py video --backend wan --auto-gpu --allow-experimental --relay-vram --prompt "Red paper boat drifting on water" --measure',
    "Vídeo Universal (Sequência SD)": 'python community.py video --backend sequence --prompt "Red paper boat drifting on water" --frames 12',
    "Pipeline Storyboard → MP4": 'python community.py pipeline storyboard-to-video "Barco de papel em uma cidade chuvosa" --frames 4',
    "Workflow ComfyUI (API JSON)": "python community.py workflow meu_fluxo_api.json --inspect",
    "Perguntas em Docs (RAG)": 'python community.py docs-qa "Quais os requisitos?" ./documentos',
    "Narração Leve (Piper/SAPI)": 'python community.py speak "Olá, narração local." --output narracao.wav',
    "Histórico (Exportar CSV)": "python community.py history export --format csv --out ./historico.csv",
    "Audiovisual experimental": "python modelpacks.py plan minimax-h3-singularity-v2-q3",
    "Transcrição": "python community.py transcribe audio.wav --device auto",
    "Narração (legado em pausa)": "python community.py narrate",
    "Automação": "python community.py automation meu-fluxo dados.json",
    "PDF": "python community.py pdf-merge combinado.pdf parte-a.pdf parte-b.pdf",
}


def build(root):
    root.title("IA-Local-Community")
    root.minsize(760, 520)
    panel = ttk.Frame(root, padding=22)
    panel.pack(fill="both", expand=True)
    ttk.Label(panel, text="IA-Local-Community", font=("TkDefaultFont", 22, "bold")).pack(anchor="w")
    ttk.Label(panel, text="Escolha um módulo para copiar o comando ou abra o Web Studio local (127.0.0.1).").pack(anchor="w", pady=(0, 10))

    hw_var = tk.StringVar(value="Hardware: clique em 'Detectar GPU' para ver perfil recomendado.")
    hw_bar = ttk.Frame(panel)
    hw_bar.pack(fill="x", pady=(0, 12))
    ttk.Label(hw_bar, textvariable=hw_var).pack(side="left", fill="x", expand=True)

    rows = ttk.Frame(panel)
    rows.pack(fill="both", expand=True)
    selection = tk.Listbox(rows, exportselection=False, height=min(14, len(EXAMPLES)), width=30)
    selection.pack(side="left", fill="y", padx=(0, 14))
    for option in EXAMPLES:
        selection.insert("end", option)
    command = tk.Text(rows, height=10, width=48, wrap="word", state="disabled")
    command.pack(side="left", fill="both", expand=True)
    status = tk.StringVar()
    value = tk.StringVar()

    def update(_event=None):
        entry = selection.curselection()
        if entry:
            value.set(EXAMPLES[selection.get(entry[0])])
            status.set("")
            command.configure(state="normal")
            command.delete("1.0", "end")
            command.insert("1.0", value.get())
            command.configure(state="disabled")

    def copy():
        root.clipboard_clear()
        root.clipboard_append(value.get())
        status.set("Comando copiado.")

    def detect_hw():
        profile = hardware.build_profile()
        gpu = profile.primary_gpu.name if profile.primary_gpu else "CPU-only"
        hw_var.set(f"Perfil: {profile.tier} | {gpu} | ComfyUI: {' '.join(profile.comfyui_args)}")
        status.set("Hardware detectado.")

    def open_web_studio():
        script = Path(__file__).resolve().parent / "web_ui.py"
        subprocess.Popen([sys.executable, str(script), "--open"])
        status.set("Web Studio iniciado em http://127.0.0.1:8765")

    selection.bind("<<ListboxSelect>>", update)
    selection.selection_set(0)
    update()

    actions = ttk.Frame(panel)
    actions.pack(fill="x", pady=(14, 4))
    ttk.Button(actions, text="Detectar GPU", command=detect_hw).pack(side="left")
    ttk.Button(actions, text="Abrir Web Studio (Local)", command=open_web_studio).pack(side="left", padx=(8, 0))
    ttk.Button(actions, text="Copiar comando", command=copy).pack(side="right")
    ttk.Label(panel, textvariable=status).pack(anchor="e")
    return selection, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-ui", action="store_true", help="Construct the widgets without displaying the window.")
    args = parser.parse_args()
    root = tk.Tk()
    if args.validate_ui:
        root.withdraw()
    selection, value = build(root)
    if args.validate_ui:
        root.update_idletasks()
        if selection.size() != len(EXAMPLES) or value.get() != next(iter(EXAMPLES.values())):
            raise RuntimeError("GUI demonstration failed to initialize.")
        root.destroy()
        print("Tk demonstration initialized successfully.")
    else:
        root.mainloop()


if __name__ == "__main__":
    main()
