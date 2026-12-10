# 09. Imitar o bot heurístico antes do RL

**Tipo:** treino · **Esforço:** médio · **Depende de:** 03, 06

## Problema

Começando do zero, o agente precisa descobrir por acaso como mirar, farmar e ir
até as torres. O bot `heuristic` já faz isso.

## Ideia

1. O bot joga de azul e gravamos pares (observação, ação).
2. A rede aprende a repetir a ação (classificação comum).
3. O PPO continua a partir desses pesos.

Nas medições, o bot de azul vence 45% contra ele mesmo e faz ~509 de XP por
partida, contra 46 do sorteio. Coletar é barato: 20 partidas com ele jogando
levaram menos de 2 segundos.

## Coleta

```python
from tankgrid.agents import HeuristicBot
from tankgrid.observations import encode_action

teacher = HeuristicBot(seed=seed)
obs, info = env.reset(seed=seed)
teacher.reset(seed)
tank = env.game.tanks[info["acting_tank"]]
move, shoot, _ = teacher.act(env.game, tank)
a = encode_action(move, shoot, tank.team)
```

## Ajuste obrigatório com a máscara

O bot pede tiro mesmo com a arma recarregando. No teste, **54% das ações dele**
ficariam proibidas pela máscara do item 06 (quase todas pelo tiro). Trocar a
parte impossível por 0 antes de treinar:

```python
def legalize(actions, obs):
    mask = action_mask(obs).view(-1, 9, 9)
    move, shoot = actions // 9, actions % 9
    row = torch.arange(len(actions))
    move = torch.where(mask[row, move, 0], move, 0)
    shoot = torch.where(mask[row, 0, shoot], shoot, 0)
    return move * 9 + shoot
```

Depois do ajuste, 100% das ações passaram na máscara.

```python
loss = F.cross_entropy(net(obs), legalize(action, obs))   # net já mascara
```

## Treinar o crítico junto

Com os retornos dessas partidas (item 02), ajustar também a saída de valor. Sem
isso, o PPO começa com um crítico sem sentido e pode estragar a política
imitada. Ao iniciar o PPO, usar `lr` menor e `clip` conservador.

## Na recipe

```yaml
imitation:
  samples: 200000
  epochs: 5
  batch: 512
  lr: 1.0e-3
```

Memória: guardando 16 canais espaciais + 25 escalares (sem replicar) em
`float16`, 200 mil amostras ocupam ~1,5 GB. A observação completa em `float32`
ocuparia ~7 GB.

## Como validar

Acurácia em partidas não usadas no treino e, principalmente, a avaliação do item
01 antes de qualquer PPO.

## Limites

- O bot usa informação que a janela 15 x 15 não mostra (mapa inteiro para achar
  caminhos, formas até 12 casas) e tem sorteios: a acurácia não chega a 100%.
- Imitar tende a, no máximo, chegar perto do bot. Passar dele depende do RL.
- Confirmar com o professor se usar o bot como professor é aceito.
