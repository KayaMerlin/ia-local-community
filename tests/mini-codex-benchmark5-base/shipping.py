RATES = {
    "sudeste": 30.0,
    "sul": 35.0,
    "nordeste": 45.0,
}


def shipping_cost(amount_after_discount, region):
    if region not in RATES:
        raise ValueError(f"Regiao invalida: {region}")

    if amount_after_discount > 500:
        return 0.0

    return RATES[region]
