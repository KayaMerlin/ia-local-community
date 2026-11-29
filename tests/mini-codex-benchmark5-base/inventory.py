class Inventory:
    def __init__(self, quantities):
        self._quantities = dict(quantities)

    def quantity(self, sku):
        return self._quantities.get(sku, 0)

    def reserve(self, requested):
        for sku, quantity in requested.items():
            if quantity > self.quantity(sku):
                return False

            self._quantities[sku] = self.quantity(sku) - quantity

        return True
