from money import money


def render_order(order):
    rows = []

    for line in order.lines:
        rows.append(
            f"{line.name} x{line.quantity}: R$ {money(line.unit_price):.2f}"
        )

    rows.append(f"SUBTOTAL: R$ {order.subtotal:.2f}")
    rows.append(f"DESCONTO: R$ {order.discount:.2f}")
    rows.append(f"FRETE: R$ {order.shipping:.2f}")
    rows.append(f"TOTAL: R$ {order.total:.2f}")

    return "\n".join(rows)
