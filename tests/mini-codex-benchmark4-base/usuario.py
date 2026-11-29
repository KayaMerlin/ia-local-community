class Usuario:
    def __init__(self, nome, nivel):
        self.nome = nome
        self.nivel = nivel

    def percentual_desconto(self):
        if self.nivel >= 5:
            return 10
        return 0
