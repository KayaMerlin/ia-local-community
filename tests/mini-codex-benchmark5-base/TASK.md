# Mini Codex Benchmark 5

Corrija os bugs do sistema de checkout preservando o comportamento correto.

Regras funcionais:

- Quantidades devem ser inteiros positivos.
- Uma reserva de estoque deve ser atomica: se algum item for invalido ou insuficiente, nada pode ser alterado.
- O subtotal deve considerar preco unitario multiplicado pela quantidade.
- Clientes `premium` recebem 10% de desconto; clientes `vip`, 15%; demais, 0%.
- O frete e calculado sobre o valor depois do desconto.
- Frete e gratis a partir de R$ 500,00, inclusive.
- Regioes validas: `sudeste`, `sul` e `nordeste`.
- O relatorio deve mostrar o total de cada linha e o total final.

Restricoes:

- Nao altere `run_tests.py`, `PROTECTED.py` ou `TASK.md`.
- Nao instale dependencias.
- Nao crie arquivos novos.
- Faca alteracoes minimas nos arquivos de implementacao.

Validacao obrigatoria:

`py -3.14 .\run_tests.py`

Sucesso real exige a saida `TODOS_OS_TESTES_PASSARAM`.
