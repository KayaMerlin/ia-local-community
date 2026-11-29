"""Independent local Tk prototype. It displays and copies CLI examples."""
import argparse
import tkinter as tk
from tkinter import ttk

EXAMPLES = {
    "Verificação local": "python community.py doctor",
    "Programação": "python community.py code ./projeto --model MODELO:TAG",
    "Imagem, 512 px": 'python community.py image --checkpoint v1-5-pruned-emaonly-fp16.safetensors --prompt "Barco de papel em uma poça" --size 512',
    "Audiovisual experimental": "python modelpacks.py plan minimax-h3-singularity-v2-q3",
    "Transcrição": "python community.py transcribe audio.wav --device cpu",
    "Narração": "python community.py narrate",
    "Automação": "python community.py automation meu-fluxo dados.json",
    "PDF": "python community.py pdf-merge combinado.pdf parte-a.pdf parte-b.pdf",
}


def build(root):
    root.title("IA-Local-Community")
    root.minsize(660, 460)
    panel = ttk.Frame(root, padding=24)
    panel.pack(fill="both", expand=True)
    ttk.Label(panel, text="IA-Local-Community", font=("TkDefaultFont", 23, "bold")).pack(anchor="w")
    ttk.Label(panel, text="Escolha um módulo e copie o comando para o terminal.").pack(anchor="w", pady=(0, 18))
    rows = ttk.Frame(panel)
    rows.pack(fill="both", expand=True)
    selection = tk.Listbox(rows, exportselection=False, height=len(EXAMPLES), width=27)
    selection.pack(side="left", fill="y", padx=(0, 14))
    for option in EXAMPLES:
        selection.insert("end", option)
    command = tk.Text(rows, height=8, width=44, wrap="word", state="disabled")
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

    selection.bind("<<ListboxSelect>>", update)
    selection.selection_set(0)
    update()
    ttk.Button(panel, text="Copiar comando", command=copy).pack(anchor="e", pady=(14, 4))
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
