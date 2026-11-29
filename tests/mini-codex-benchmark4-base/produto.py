class Produto:
    def __init__(self, nome, preco, sku):
        self.nome = nome
        self.preco = preco
        self.sku = sku

    def __repr__(self):
        return f"Produto({self.sku}, {self.nome})"
