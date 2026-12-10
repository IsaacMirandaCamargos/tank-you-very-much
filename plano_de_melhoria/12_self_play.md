# 12. Self-play

**Tipo:** treino · **Esforço:** médio · **Depende de:** 07

## Problema

Treinando só contra bots fixos, o agente aprende a explorar aqueles bots. No
torneio ele enfrenta agentes de outros times.

## Ideia

Depois de vencer o `heuristic` com folga, usar **versões antigas do próprio
agente** como adversário.

Já está disponível: o `PolicyBot` joga com qualquer objeto que tenha
`act(obs, greedy) -> int`, e a observação do vermelho é espelhada, então os mesmos
pesos servem para os dois lados.

```python
from agent import Agent
from tankgrid.agents import PolicyBot

old = Agent("checkpoints/pool/update_0400.pt")
env = TankGridEnv(config=config, opponent=PolicyBot(old))
```

## Mudança

1. Salvar uma cópia do modelo no `pool/` a cada tantos ajustes.
2. Em cada ambiente, sortear o adversário: parte `heuristic`, parte versões
   antigas, com mais peso nas recentes.
3. Se pesar no tempo, carregar um adversário por bloco de partidas e juntar as
   decisões do vermelho em lote.

## Na recipe

```yaml
self_play:
  start_when_win: 0.7        # contra o heuristic padrão
  snapshot_every: 50
  pool_size: 10
  opponents: {heuristic: 0.3, pool: 0.7}
```

## Como validar

Manter a avaliação fixa contra `random` e `heuristic` (item 01) e acrescentar
partidas contra versões antigas. Se o resultado contra os bots cair enquanto o
self-play "melhora", o agente está se especializando demais.

## Cuidado

Cada checkpoint antigo precisa ser reconstruído com o `model_cfg` salvo nele; o
`agent.py` já faz isso. Mudar o código de uma arquitetura quebra os checkpoints
antigos dela.
