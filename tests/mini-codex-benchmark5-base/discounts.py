def discount_rate(tier):
    if tier == "premium":
        return 10

    if tier == "vip":
        return 0.15

    return 0


def discount_amount(subtotal, tier):
    return subtotal * discount_rate(tier)
