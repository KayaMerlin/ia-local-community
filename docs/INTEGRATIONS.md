# Integrações / Integrations — v0.1.0

Estável significa que o fluxo indicado passou na máquina testada. Não implica suporte geral a todos os modelos, plataformas ou ações. / Stable applies only to the validated configuration and operation.

## Estável / Stable

- **Programação:** OpenCode 1.19.6 + Ollama 0.40.2 + Qwen3 1.7B. Uma chamada real de leitura, resposta verificada e fixture preservada. Escrita, shell e tarefas longas estão fora da validação.
- **Imagem:** ComfyUI 0.46.0 + SD 1.5 FP16, 512×512, lote 1, RTX 3060 Ti 8 GB. A validação de execução usou um checkpoint existente com SHA-256 confirmado e um ComfyUI independente.
- **Transcrição:** Faster-Whisper 1.2.1, tiny.en, CPU int8. Uma amostra sintética em inglês passou na comparação exata normalizada. Outras amostras produziram erros de reconhecimento.
- **PDF local:** pypdf 7.2.0, junção sintética e proteção contra sobrescrita.
- **Benchmarks offline:** bases de programação e validação dos 16 inputs de chat. Os benchmarks de inferência não são uma dependência da instalação.

## Experimental / Experimental

- **MiniMax H3:** opt-in, precisa de outro conjunto de pesos, loader e memória. Sem render real aprovado.
- **Chatterbox:** código e lock preservados para auditoria. Launcher desabilitado na v0.1.0 devido a avisos nas dependências.
- **GUI Tk:** demonstração local de navegação e cópia de comandos. O CLI é a interface operacional.

## Ainda não validado / Unverified

- SDXL, execução em GPU de 6 GB, outros sistemas operacionais e modelos de imagem.
- STT CUDA: falhou neste Windows por falta de cuBLAS 12. Contingência CPU funcionou.
- Conversão de voz em tempo real, n8n externo, Stirling PDF externo.
- Programação com edição e terminal, bench de inferência do agente e sessões persistentes.

Nenhuma integração experimental é necessária para instalar ou executar as integrações estáveis. / Stable workflows do not require experimental dependencies.
