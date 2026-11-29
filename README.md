# IA-Local-Community

[English](README.en.md) · [Demonstração](docs/demo/README.md) · [Resultados medidos](docs/VALIDATION.md) · [Licenças](COPYRIGHT.md) · [Roteiro](ROADMAP.md)

Plataforma modular para programação, imagem, audiovisual experimental, transcrição, voz, automação e PDFs. Cada módulo pode ser instalado separadamente.

**v0.1.0 candidata.** O CLI conecta serviços locais e mantém os pesos fora da distribuição. Na RTX 3060 Ti de 8 GB, confirmamos leitura com ferramentas via OpenCode e Ollama, geração de imagem SD 1.5 FP16 a 512 px, transcrição em CPU e junção de PDFs. O escopo exato e os módulos opcionais estão na [matriz de estabilidade](docs/INTEGRATIONS.md).

Para experimentar a interface gráfica independente, execute **python demo_gui.py** com Tk instalado. Ela mostra e copia comandos. A ideia é validar a navegação antes de adicionar botões que iniciem processos ou baixem modelos.

![Demonstração da janela de comandos do IA-Local-Community](docs/demo/community-overview.jpg)

## Instalação

Use Python 3.11 ou 3.12. Crie um ambiente na raiz com **python -m venv .venv**. No Windows, ative **.venv\Scripts\Activate.ps1**. Em Linux ou macOS, use **source .venv/bin/activate**.

Execute **python community.py doctor** para verificar serviços locais. Use **python -m pip install --require-hashes -r locks/stt.txt** ou **locks/pdf.txt**. Para medir, use **locks/bench.txt**. O teste em ambiente limpo cobriu PDF, STT e medição no Windows. Na máquina testada, a falta de cuBLAS 12 impediu STT CUDA e o modo automático concluiu em CPU.

- **Programação.** Instale OpenCode e Ollama. Baixe o modelo com **ollama pull qwen3:1.7b** e execute **python community.py code ./meu-projeto --model qwen3:1.7b**. Revise configurações, plugins e permissões do OpenCode antes de aprovar ações. O exemplo validado executou leitura em um projeto sintético.
- **Imagens.** Com o ComfyUI em execução e o pacote **sd15-base** instalado, execute **python community.py image --checkpoint v1-5-pruned-emaonly-fp16.safetensors --prompt "Uma montanha ao amanhecer" --size 512**. Consulte o ID da fila no ComfyUI.
- **Transcrição.** Execute **python community.py transcribe audio.wav --model small --device cpu --language pt**. A saída local é TXT, SRT e JSON.
- **Voz.** A narração experimental está pausada nesta versão devido a avisos de segurança em dependências. A conversão em tempo real aponta para um serviço separado e ainda não foi validada.
- **Automação.** Instale n8n localmente. Execute **python community.py automation meu-fluxo dados.json** para chamar um webhook que você criou e revisou. O fluxo responde pelas conexões externas que ele fizer.
- **PDFs.** Execute **python community.py pdf-merge combinado.pdf parte-a.pdf parte-b.pdf**. Para outras ferramentas, instale Stirling PDF e use **python community.py url pdf**.

Configure portas com IA_OLLAMA_URL, IA_COMFYUI_URL, IA_N8N_URL, IA_PDF_URL e IA_VOICE_URL. Use HTTP de loopback. A primeira utilização de modelos de transcrição ou voz pode baixá-los do fornecedor.

## Modelos e hardware

Use **python modelpacks.py list** e **python modelpacks.py plan sd15-base --store PASTA_DE_MODELOS**. A pasta já deve existir fora desta cópia e estar configurada no ComfyUI. Após revisar a licença, use **python modelpacks.py install sd15-base --store PASTA_DE_MODELOS --accept-license**. O subcomando **verify** verifica tamanho e SHA-256. A instalação exige espaço para os arquivos ausentes mais 2 GiB de reserva. Se a transferência falhar, obtenha o arquivo pela fonte fixada no manifesto, coloque-o em **checkpoints/** e execute **python modelpacks.py verify sd15-base --store PASTA_DE_MODELOS** antes de usar.

- **CPU ou GPU de 6 GB.** Comece com transcrição CPU int8 e modelos de texto pequenos. Para imagens, considere o pacote **sd15-base** (1,99 GiB no disco), 512 px e lote 1. A geração foi medida em uma GPU de 8 GB. Configure o offload no ComfyUI. Para CPU ou pouca memória detectada, o CLI exige **--allow-low-memory**.
- **8–12 GB.** Comece com 512 px e aumente depois de medir. O CLI verifica fila e VRAM livre antes da submissão. Clientes externos ainda podem enfileirar independentemente. Essa verificação não reserva VRAM.
- **MiniMax H3 Singularity V2 Q3.** Experimental. O pacote de 28,32 GiB exige aceite da licença territorial e **--allow-experimental** no instalador. A referência é de 12 GiB de VRAM e 32 GiB de RAM para a tentativa. Compatibilidade com hardware abaixo dessa referência segue pendente. O ComfyUI precisa dos nós H3 nativos e de um carregador GGUF compatível com o checkpoint. Instale os nós separadamente pela fonte autorizada.

Execute **python community.py video-smoke --allow-experimental --prompt "Um barco de papel vermelho flutua numa poça" --seed 42 --measure**. O grafo comunitário usa 320×192, 22 frames, duas etapas e saída com áudio. Acrescente **--reference barco.png** para usar uma imagem autorizada no diretório de entrada do ComfyUI. O clipe é diagnóstico e a duração fica abaixo do regime recomendado para qualidade. **--allow-low-memory** permite tentativa deliberada com offload já configurado.

## Validação e benchmarks

- **python -B -m unittest discover -s tests** verifica a lógica. **python -B audit_release.py** verifica a árvore limpa candidata à publicação.
- **python -B tests/chat-benchmark-qwen35/run_chat_benchmark.py --validate-only** valida os 16 casos. Para inferência, use **--model qwen3.5:4b** ou **--model qwen3.5:9b**, uma execução por vez. As respostas integrais podem ficar nos resultados locais.
- Copie **tests/mini-codex-benchmark4-base** ou **tests/mini-codex-benchmark5-base** para uma pasta descartável. Execute **python run_tests.py** antes e depois do agente. As falhas iniciais são intencionais. Preserve os testes e PROTECTED.py. Use uma cópia limpa em cada repetição.
- Fixe revisão dos pesos, versão do runtime, seed, dimensões, frames, passos, offload e estado frio/quente ao comparar execuções. Registre VRAM, RAM e driver. O tempo de vídeo inclui fila, carregamento e inferência.

[Licença MIT](LICENSE) para código e documentação de autoria do projeto. Consulte os [termos de terceiros](THIRD-PARTY.md) e as [notas da v0.1.0](docs/RELEASE-v0.1.0.md).
