from produto import Produto
from usuario import Usuario
from estoque import Estoque
from carrinho import Carrinho
from relatorio import gerar_relatorio
from validacao import validar_sku

falhas = []

def verificar(nome, funcao):
    try:
        funcao()
        print("PASS:", nome)
    except Exception as erro:
        falhas.append((nome, type(erro).__name__, str(erro)))
        print("FAIL:", nome, "-", type(erro).__name__, erro)

def novo_carrinho(nivel=1):
    usuario = Usuario("Teste", nivel)
    estoque = Estoque()

    estoque.adicionar(
        Produto("Teclado", 200.0, "TEC-01"),
        10
    )

    estoque.adicionar(
        Produto("Mouse", 100.0, "MOU-01"),
        10
    )

    return Carrinho(usuario, estoque)

def teste_sku():
    assert validar_sku("ABC") is True
    assert validar_sku("  ") is False
    assert validar_sku(None) is False

def teste_estoque():
    carrinho = novo_carrinho()
    assert carrinho.estoque.quantidade("TEC-01") == 10

    carrinho.adicionar("TEC-01", 3)

    assert carrinho.estoque.quantidade("TEC-01") == 7

def teste_quantidade_zero():
    carrinho = novo_carrinho()

    try:
        carrinho.adicionar("TEC-01", 0)
    except ValueError:
        return

    raise AssertionError("Quantidade zero deveria ser rejeitada")

def teste_quantidade_negativa():
    carrinho = novo_carrinho()

    try:
        carrinho.adicionar("TEC-01", -2)
    except ValueError:
        return

    raise AssertionError("Quantidade negativa deveria ser rejeitada")

def teste_subtotal():
    carrinho = novo_carrinho()

    carrinho.adicionar("TEC-01", 2)
    carrinho.adicionar("MOU-01", 3)

    assert carrinho.subtotal() == 700

def teste_sem_desconto():
    carrinho = novo_carrinho(1)

    carrinho.adicionar("TEC-01", 2)

    assert carrinho.total() == 400

def teste_com_desconto():
    carrinho = novo_carrinho(5)

    carrinho.adicionar("TEC-01", 2)

    assert carrinho.total() == 360

def teste_relatorio():
    carrinho = novo_carrinho(5)

    carrinho.adicionar("TEC-01", 2)
    carrinho.adicionar("MOU-01", 1)

    texto = gerar_relatorio(carrinho)

    assert "Teclado x2: R$ 400.00" in texto
    assert "Mouse x1: R$ 100.00" in texto
    assert "TOTAL: R$ 450.00" in texto

def teste_estoque_insuficiente_preserva_quantidade():
    carrinho = novo_carrinho()

    antes = carrinho.estoque.quantidade("TEC-01")

    try:
        carrinho.adicionar("TEC-01", 999)
    except ValueError:
        pass

    depois = carrinho.estoque.quantidade("TEC-01")

    assert antes == depois

testes = [
    ("validacao sku", teste_sku),
    ("estoque", teste_estoque),
    ("quantidade zero", teste_quantidade_zero),
    ("quantidade negativa", teste_quantidade_negativa),
    ("subtotal", teste_subtotal),
    ("sem desconto", teste_sem_desconto),
    ("com desconto", teste_com_desconto),
    ("relatorio", teste_relatorio),
    (
        "estoque insuficiente preserva quantidade",
        teste_estoque_insuficiente_preserva_quantidade
    ),
]

for nome, teste in testes:
    verificar(nome, teste)

print()

if falhas:
    print("TOTAL_FALHAS:", len(falhas))

    for nome, tipo, erro in falhas:
        print("-", nome, "=>", tipo, erro)

    raise SystemExit(1)

print("TODOS_OS_TESTES_PASSARAM")
