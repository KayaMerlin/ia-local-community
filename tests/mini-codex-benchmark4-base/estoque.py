class Estoque:
    def __init__(self):
        self._produtos = {}
        self._quantidades = {}

    def adicionar(self, produto, quantidade):
        self._produtos[produto.sku] = produto
        self._quantidades[produto.sku] = quantidade

    def produto(self, sku):
        return self._produtos.get(sku)

    def quantidade(self, sku):
        return self._quantidades.get(sku, 0)

    def retirar(self, sku, quantidade):
        atual = self.quantidade(sku)

        if quantidade > atual:
            return False

        self._quantidades[sku] = atual - quantidade
        return True
