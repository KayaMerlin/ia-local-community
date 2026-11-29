# Segurança / Security

Execute os serviços em loopback. Revise permissões do agente e automações antes de ativá-las. Use modelos e dependências de fontes verificadas e mantenha seus serviços atualizados. O CLI não serve como isolamento para ferramentas de terceiros.

Keep services bound to loopback. Review agent permissions and automations before enabling them. Install models and dependencies from verified sources and keep services current. The CLI does not sandbox third-party services.

Relate vulnerabilidades em privado à manutenção. Quando os avisos privados do GitHub estiverem habilitados, use **Security → Report a vulnerability**. Inclua a versão, impacto e evidência mínima sanitizada. Evite chaves, documentos, prompts e logs privados.

Report vulnerabilities privately to the maintainer. Once GitHub private reporting is enabled, use **Security → Report a vulnerability**. Provide version, impact and minimal sanitized evidence.

## v0.1.0

Narração pausada. O PyPI retornou avisos associados a versões no lock experimental de voz: diffusers, gradio, Pillow, Starlette, torch e transformers. Mantenha esse lock apenas para auditoria. Nenhum caminho de instalação estável usa esse lock. O CLI recusa iniciar a narração nesta versão.

Narration is on hold. The experimental voice lock is an audit reference only. The stable installation path does not use it. Review third-party services and extensions separately before use. The registry check is not a comprehensive vulnerability audit.
