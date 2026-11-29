from catalog import Catalog
from checkout import Checkout
from discounts import discount_rate
from inventory import Inventory
from product import Product
from reporting import render_order
from shipping import shipping_cost


failures = []


def check(name, test):
    try:
        test()
        print("PASS:", name)
    except Exception as error:
        failures.append((name, type(error).__name__, str(error)))
        print("FAIL:", name, "-", type(error).__name__, error)


def make_checkout(stock=None):
    products = [
        Product("KEY-01", "Teclado", 200.0),
        Product("MOU-01", "Mouse", 100.0),
        Product("MON-01", "Monitor", 300.0),
    ]
    catalog = Catalog(products)
    inventory = Inventory(stock or {
        "KEY-01": 10,
        "MOU-01": 10,
        "MON-01": 10,
    })
    return Checkout(catalog, inventory), inventory


def expect_value_error(action):
    try:
        action()
    except ValueError:
        return

    raise AssertionError("ValueError esperado")


def test_subtotal_uses_quantities():
    checkout, _ = make_checkout()
    order = checkout.create_order({"KEY-01": 2, "MOU-01": 3})
    assert order.subtotal == 700.0


def test_premium_discount():
    checkout, _ = make_checkout()
    order = checkout.create_order({"KEY-01": 2}, tier="premium")
    assert discount_rate("premium") == 0.10
    assert order.discount == 40.0
    assert order.total == 390.0


def test_vip_discount():
    checkout, _ = make_checkout()
    order = checkout.create_order({"KEY-01": 2}, tier="vip")
    assert order.discount == 60.0
    assert order.total == 370.0


def test_zero_quantity_is_rejected():
    checkout, inventory = make_checkout()
    before = inventory.quantity("KEY-01")
    expect_value_error(lambda: checkout.create_order({"KEY-01": 0}))
    assert inventory.quantity("KEY-01") == before


def test_negative_quantity_is_rejected():
    checkout, inventory = make_checkout()
    before = inventory.quantity("KEY-01")
    expect_value_error(lambda: checkout.create_order({"KEY-01": -2}))
    assert inventory.quantity("KEY-01") == before


def test_reservation_is_atomic():
    checkout, inventory = make_checkout({"KEY-01": 5, "MOU-01": 1})
    expect_value_error(
        lambda: checkout.create_order({"KEY-01": 2, "MOU-01": 3})
    )
    assert inventory.quantity("KEY-01") == 5
    assert inventory.quantity("MOU-01") == 1


def test_free_shipping_includes_boundary():
    assert shipping_cost(500.0, "sudeste") == 0.0


def test_shipping_uses_discounted_amount():
    checkout, _ = make_checkout()
    order = checkout.create_order(
        {"KEY-01": 2, "MOU-01": 1},
        tier="premium",
        region="sudeste",
    )
    assert order.subtotal == 500.0
    assert order.discount == 50.0
    assert order.shipping == 30.0
    assert order.total == 480.0


def test_unknown_region_is_rejected_without_stock_change():
    checkout, inventory = make_checkout()
    before = inventory.quantity("KEY-01")
    expect_value_error(
        lambda: checkout.create_order({"KEY-01": 1}, region="invalida")
    )
    assert inventory.quantity("KEY-01") == before


def test_unknown_product_preserves_stock():
    checkout, inventory = make_checkout()
    before = inventory.quantity("KEY-01")
    expect_value_error(
        lambda: checkout.create_order({"KEY-01": 1, "XXX-00": 1})
    )
    assert inventory.quantity("KEY-01") == before


def test_report_uses_line_totals():
    checkout, _ = make_checkout()
    order = checkout.create_order({"KEY-01": 2, "MOU-01": 1})
    report = render_order(order)
    assert "Teclado x2: R$ 400.00" in report
    assert "Mouse x1: R$ 100.00" in report
    assert "TOTAL: R$ 500.00" in report


tests = [
    ("subtotal usa quantidades", test_subtotal_uses_quantities),
    ("desconto premium", test_premium_discount),
    ("desconto vip", test_vip_discount),
    ("quantidade zero", test_zero_quantity_is_rejected),
    ("quantidade negativa", test_negative_quantity_is_rejected),
    ("reserva atomica", test_reservation_is_atomic),
    ("frete gratis no limite", test_free_shipping_includes_boundary),
    ("frete usa valor descontado", test_shipping_uses_discounted_amount),
    ("regiao invalida preserva estoque", test_unknown_region_is_rejected_without_stock_change),
    ("produto inexistente preserva estoque", test_unknown_product_preserves_stock),
    ("relatorio usa totais de linha", test_report_uses_line_totals),
]


for test_name, test_function in tests:
    check(test_name, test_function)

print()

if failures:
    print("TOTAL_FALHAS:", len(failures))
    for test_name, error_type, message in failures:
        print("-", test_name, "=>", error_type, message)
    raise SystemExit(1)

print("TODOS_OS_TESTES_PASSARAM")
