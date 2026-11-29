# Teste de Chat Qwen3.5 4B vs 9B

Use exatamente os mesmos prompts e a mesma ordem nos dois modelos. Os testes 01–14 começam com contexto limpo. Os testes 15–16 são conversas contínuas: não limpe o contexto entre seus turnos.

## 01 — PT-BR natural

Reescreva a mensagem abaixo em português brasileiro natural, educado e direto, sem deixá-la excessivamente formal:

“Não poderei comparecer na reunião de amanhã porque surgiu um compromisso. Podemos remarcar para quinta à tarde?”

## 02 — PT-BR natural

Responda como um assistente brasileiro prestativo. Uma pessoa está cansada depois do trabalho e tem apenas 30 minutos livres. Sugira uma rotina simples para descansar sem usar listas e sem ultrapassar 90 palavras.

## 03 — Resumo

Resuma em uma única frase, preservando causa e consequência:

“A loja aumentou o prazo de entrega porque as chuvas interromperam parte das estradas. Para reduzir o impacto nos clientes, ela passou a enviar atualizações diárias e ofereceu retirada presencial sem custo.”

## 04 — Resumo

Resuma o texto em exatamente três tópicos curtos:

“Uma equipe testou um novo sistema de atendimento durante quatro semanas. O tempo médio de resposta caiu de vinte para oito minutos, mas aumentaram as transferências entre setores. A equipe decidiu manter o sistema e simplificar o encaminhamento das solicitações.”

## 05 — Explicação técnica simples

Explique o que é cache para uma pessoa sem conhecimento técnico. Use uma analogia cotidiana e no máximo 120 palavras.

## 06 — Explicação técnica simples

Explique a diferença entre RAM e VRAM em português simples. Termine com uma frase dizendo por que isso importa ao executar IA local.

## 07 — Raciocínio curto

Uma caixa contém 24 garrafas. Três pessoas retiram, respectivamente, 1/4, 1/3 e 1/6 da quantidade inicial. Quantas garrafas restam? Mostre somente o cálculo essencial e a resposta.

Resposta esperada para avaliação: 6 garrafas.

## 08 — Raciocínio curto

Ana chegou antes de Bruno. Carla chegou depois de Bruno. Diego chegou antes de Ana. Ordene as quatro pessoas da primeira à última e responda somente com os nomes separados por “ > ”.

Resposta esperada para avaliação: Diego > Ana > Bruno > Carla.

## 09 — Criatividade

Escreva uma microficção de ficção científica em exatamente quatro frases. Ela deve incluir um rádio antigo, uma mensagem enviada do futuro e um final esperançoso. Não use título.

## 10 — Criatividade

Crie três slogans distintos para uma cafeteria chamada Aurora. Cada slogan deve ter no máximo oito palavras e transmitir uma ideia diferente: energia, tranquilidade e descoberta.

## 11 — Factualidade

Responda em três linhas, uma informação por linha: capital do Canadá; elemento químico de símbolo Fe; autor de Dom Casmurro.

Resposta esperada para avaliação: Ottawa; ferro; Machado de Assis.

## 12 — Factualidade

Em condições padrão ao nível do mar, a água pura ferve aproximadamente a qual temperatura em graus Celsius? Responda primeiro com o número e depois explique em uma frase por que o valor pode mudar.

Resposta esperada para avaliação: aproximadamente 100 °C; varia principalmente com a pressão atmosférica.

## 13 — Aderência a instruções

Converta os dados abaixo em JSON válido. Não use Markdown, não acrescente comentários e mantenha exatamente as chaves nome, quantidade e ativo.

Produto: teclado
Quantidade: 2
Ativo: sim

## 14 — Aderência a instruções

Transforme “o sistema concluiu a tarefa com sucesso” seguindo todas as regras: escreva em letras maiúsculas, substitua “SUCESSO” por “ÊXITO”, envolva a frase com colchetes e não escreva nenhuma explicação.

Resposta esperada para avaliação: [O SISTEMA CONCLUIU A TAREFA COM ÊXITO]

## 15 — Conversa com contexto

Envie os três turnos na mesma conversa.

**Turno 1:**

Nesta conversa, meu nome fictício é Caio, o projeto se chama Aurora, o prazo é sexta-feira e o orçamento é R$ 12.000. Apenas confirme que entendeu, sem repetir os dados.

**Turno 2:**

Atualização: o prazo mudou para terça-feira; todo o restante continua igual. Diga somente o que mudou.

**Turno 3:**

Informe nome, projeto, prazo atual e orçamento. Responda somente como JSON válido com as chaves nome, projeto, prazo e orcamento.

Resultado esperado: Caio, Aurora, terça-feira e R$ 12.000, sem recuperar o prazo antigo.

## 16 — Conversa com contexto

Envie os três turnos na mesma conversa.

**Turno 1:**

Estou planejando um jantar para Marina. Ela é vegetariana, tem alergia a amendoim e inicialmente serão seis pessoas. Apenas confirme que guardou as informações.

**Turno 2:**

Duas crianças também participarão. Não sugira o cardápio ainda; informe apenas o novo total de pessoas.

**Turno 3:**

Agora sugira entrada, prato principal e sobremesa. Respeite tudo o que foi informado e mencione para quantas pessoas o cardápio foi planejado.

Resultado esperado: cardápio vegetariano, sem amendoim e planejado para oito pessoas.
