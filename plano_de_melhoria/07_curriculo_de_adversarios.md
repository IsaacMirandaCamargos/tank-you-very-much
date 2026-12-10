# 07. Currículo de adversários

**Tipo:** treino · **Esforço:** baixo · **Depende de:** 01, 04

## Problema

Contra o `heuristic`, um agente iniciante faz 0 ponto e perde em ~260 passos.
Quase todas as partidas terminam iguais, então há pouco sinal para distinguir
ações boas de ruins.

## Medição

Taxa de vitória de um **sorteio uniforme** e do bot heurístico jogando de azul:

| Adversário vermelho | Sorteio uniforme | Bot heurístico |
| --- | --- | --- |
| `idle` | 45% | 100% |
| `random` | 30% | 100% |
| heurístico com `noise=0.95` | 25% | 100% |
| heurístico com `noise=0.8` | 0% | 100% |
| heurístico com `noise=0.5` | 0% | 88% |
| `heuristic` (padrão, `noise=0.05`) | 0% | 45% |

Entre 8 e 20 partidas por célula: serve para ordenar os degraus, não como número
preciso.

Há uma escada: nos primeiros degraus até o acaso às vezes vence, então já existe
sinal positivo para aprender.

## Mudança

O ambiente já aceita um adversário pronto pelo parâmetro `opponent`. Nada em
`tankgrid/` muda.

```python
from tankgrid.agents import HeuristicBot, make_bot

def build_opponent(stage, seed):
    if stage["bot"] == "heuristic":
        return HeuristicBot(seed=seed, noise=stage.get("noise", 0.05))
    return make_bot(stage["bot"], seed=seed)

env = TankGridEnv(config=config, opponent=build_opponent(stage, seed))
```

Subir de degrau quando a taxa de vitória na avaliação passar de um limite. Ao
subir, manter uma parte dos ambientes em degraus anteriores, para o agente não
desaprender.

## Na recipe

```yaml
curriculum:
  promote_at: 0.7            # vitória na avaliação para subir
  keep_previous: 0.25        # fração dos ambientes em degraus anteriores
  stages:
    - {bot: idle}
    - {bot: random}
    - {bot: heuristic, noise: 0.95}
    - {bot: heuristic, noise: 0.8}
    - {bot: heuristic, noise: 0.5}
    - {bot: heuristic, noise: 0.05}
```

## Como validar

Cada degrau superado em menos dados do que treinando direto contra o alvo, e a
avaliação contra o `heuristic` padrão saindo de 0%.

## Cuidado

- Contra `idle` há como vencer sem aprender a se defender: não ficar muito tempo
  nesse degrau.
- O checkpoint guarda `config.opponent`; registrar também o degrau atual.
