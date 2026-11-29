from carrinho import Carrinho
from estoque import Estoque
from produto import Produto
from usuario import Usuario
from relatorio import gerar_relatorio

class Aplicacao:
    def executar_demo(self):
        usuario = Usuario("Kay", 5)

        estoque = Estoque()
        teclado = Produto("Teclado", 200.0, "TEC-01")
        mouse = Produto("Mouse", 100.0, "MOU-01")

        estoque.adicionar(teclado, 5)
        estoque.adicionar(mouse, 2)

        carrinho = Carrinho(usuario, estoque)
        carrinho.adicionar("TEC-01", 2)
        carrinho.adicionar("MOU-01", 1)

        return gerar_relatorio(carrinho)
