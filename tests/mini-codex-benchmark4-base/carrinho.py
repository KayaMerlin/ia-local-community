class Carrinho:
    def __init__(self, usuario, estoque):
        self.usuario = usuario
        self.estoque = estoque
        self.itens = []

    def adicionar(self, sku, quantidade):
        produto = self.estoque.produto(sku)

        if produto is None:
            raise ValueError("Produto inexistente")

        if not self.estoque.retirar(sku, quantidade):
            raise ValueError("Estoque insuficiente")

        self.itens.append({
            "produto": produto,
            "quantidade": quantidade
        })

    def subtotal(self):
        total = 0

        for item in self.itens:
            total += item["produto"].preco

        return total

    def total(self):
        subtotal = self.subtotal()
        desconto = self.usuario.percentual_desconto()

        return subtotal - desconto
