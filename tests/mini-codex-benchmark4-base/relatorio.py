from formatacao import formatar_dinheiro

def gerar_relatorio(carrinho):
    linhas = []

    for item in carrinho.itens:
        produto = item["produto"]
        quantidade = item["quantidade"]

        linhas.append(
            f"{produto.nome} x{quantidade}: "
            f"{formatar_dinheiro(produto.preco * quantidade)}"
        )

    linhas.append(
        f"TOTAL: {formatar_dinheiro(carrinho.total())}"
    )

    return "\n".join(linhas)
