def validar_sku(sku):
    return isinstance(sku, str) and len(sku.strip()) >= 3
