# 02. Gamma por passo do mundo e uma trajetória por tanque

**Tipo:** treino · **Esforço:** médio · **Depende de:** 01

## Problema

Em `train.py`, `discounted_returns` percorre uma lista com **uma entrada por
decisão**, misturando os 3 tanques. Cada `env.step` é a decisão de um tanque; o
mundo só anda depois que os vivos decidiram.

- O desconto conta decisões, não tempo de jogo. Com `gamma = 0,99`:

  | Distância até a recompensa | Peso que chega |
  | --- | --- |
  | 100 passos do mundo (300 decisões, o tempo para vencer por domínio) | 0,049 |
  | ~260 passos (partida inteira contra o `heuristic`) | 0,0004 |

  O começo da partida praticamente não "enxerga" vitória ou derrota.
- O horizonte muda com mortes: com 1 tanque vivo, há 1 decisão por passo.
- A recompensa cai só na decisão que fez o mundo andar (cerca de 30% das
  decisões têm recompensa diferente de zero). A diferença entre os 3 tanques do
  mesmo passo é pequena (fator 0,98); o problema maior é o horizonte.

## Mudança

Tratar cada tanque como uma sequência própria. Entre duas decisões dele, ele
acumula a recompensa do time, descontada por **passos do mundo**. Isso também
cobre o período em que está morto.

```python
class TankBuffer:
    """Um buffer por ambiente."""
    def __init__(self, gamma):
        self.gamma = gamma
        self.open = {}       # tanque -> decisão ainda em andamento
        self.closed = {}     # tanque -> lista de transições completas

    def decide(self, tank, value, **data):
        if tank in self.open:                      # fecha a decisão anterior
            tr = self.open.pop(tank)
            tr["next_value"] = value
            self.closed.setdefault(tank, []).append(tr)
        self.open[tank] = dict(data, value=value, reward=0.0, discount=1.0)

    def world(self, reward, ticks):                # o mundo andou
        for tr in self.open.values():
            tr["reward"] += tr["discount"] * reward
            tr["discount"] *= self.gamma ** ticks

    def end_episode(self):
        for tank, tr in self.open.items():
            tr["next_value"], tr["discount"] = 0.0, 0.0
            self.closed.setdefault(tank, []).append(tr)
        self.open.clear()
```

No laço de coleta:

```python
tank, step = info["acting_tank"], info["step"]   # ANTES do env.step
buf.decide(tank, value, obs=obs, action=a, logp=logp)
obs, r, done, _, info = env.step(a)
if info["step"] > step:
    buf.world(r, info["step"] - step)
if done:
    buf.end_episode()
```

Sem crítico ainda (item 03), use `value = 0`.

## Na recipe

```yaml
rl:
  gamma: 0.997         # por passo do mundo (testar 0.995 a 0.999)
```

Referência: `0,997^260 ≈ 0,46` e `0,999^260 ≈ 0,77`.

## Como validar

Com `value = 0` e `lambda = 1`, o retorno de cada decisão tem que ser igual à
soma descontada das recompensas dos passos do mundo a partir dela. Esse teste
foi feito com o código acima (974 transições, erro na ordem de 1e-14).

## Cuidado

- Gamma alto sem crítico aumenta a variância. Faça junto com o item 03.
- A recompensa continua sendo **do time**: o ambiente não separa por tanque, então
  um tanque ainda recebe crédito pelo que outro fez.
