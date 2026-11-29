class Catalog:
    def __init__(self, products):
        self._products = {product.sku: product for product in products}

    def get(self, sku):
        product = self._products.get(sku)

        if product is None:
            raise ValueError(f"Produto inexistente: {sku}")

        return product
