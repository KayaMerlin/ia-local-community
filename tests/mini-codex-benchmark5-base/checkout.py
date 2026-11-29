from dataclasses import dataclass

from discounts import discount_amount
from money import money
from shipping import shipping_cost


@dataclass(frozen=True)
class OrderLine:
    name: str
    quantity: int
    unit_price: float
    line_total: float


@dataclass(frozen=True)
class Order:
    lines: list
    subtotal: float
    discount: float
    shipping: float
    total: float


class Checkout:
    def __init__(self, catalog, inventory):
        self.catalog = catalog
        self.inventory = inventory

    def create_order(self, requested, tier="regular", region="sudeste"):
        products = {
            sku: self.catalog.get(sku)
            for sku in requested
        }

        subtotal = money(sum(product.price for product in products.values()))

        if not self.inventory.reserve(requested):
            raise ValueError("Estoque ou quantidade invalida")

        discount = money(discount_amount(subtotal, tier))
        amount_after_discount = money(subtotal - discount)
        shipping = money(shipping_cost(subtotal, region))

        lines = [
            OrderLine(
                name=product.name,
                quantity=requested[sku],
                unit_price=product.price,
                line_total=money(product.price * requested[sku]),
            )
            for sku, product in products.items()
        ]

        return Order(
            lines=lines,
            subtotal=subtotal,
            discount=discount,
            shipping=shipping,
            total=money(amount_after_discount + shipping),
        )
