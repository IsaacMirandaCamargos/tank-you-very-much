# 06. Máscara de ações

**Tipo:** arquitetura · **Esforço:** baixo · **Depende de:** nada

## Problema

Muitas das 81 ações não fazem diferença em um dado momento:

- com a arma recarregando (`recarga pronta = 0`), as 9 opções de tiro têm o mesmo
  efeito. Nas medições, o bot heurístico pedia tiro nessa situação em cerca de
  metade das decisões;
- andar contra muro ou torre não move o tanque.

A rede gasta dados aprendendo isso, e o treino recebe ruído de escolhas que não
mudaram nada.

## Mudança

Calcular a máscara **a partir da própria observação**, dentro de `models/`. Assim
o treino e o `agent.py` usam exatamente a mesma regra, sem mexer no ambiente.

```python
import torch
from tankgrid.classes import DIRS          # na entrega, copiar a tupla

DX = torch.tensor([d[0] for d in DIRS])
DY = torch.tensor([d[1] for d in DIRS])

def action_mask(obs):                      # (B,41,15,15) -> (B,81) bool
    c = 7                                  # centro da janela
    y, x = c + DY.to(obs.device), c + DX.to(obs.device)
    blocked = obs[:, 0, y, x] > 0.5        # muro / fora do mapa
    for ch in (7, 8, 9):                   # torres
        blocked |= obs[:, ch, y, x] > 0
    move_ok = ~blocked
    move_ok[:, 0] = True                   # ficar parado
    shoot_ok = (obs[:, 18, 0, 0] > 0.5)[:, None].repeat(1, 9)
    shoot_ok[:, 0] = True                  # não atirar
    return (move_ok[:, :, None] & shoot_ok[:, None, :]).flatten(1)
```

Dentro do `forward` (e do `policy_value`):

```python
logits = logits.masked_fill(~action_mask(obs), -1e9)
```

## Escolhas feitas de propósito

- **Formas não são bloqueio**: encostar nelas as empurra.
- **Outros tanques não são bloqueio**: eles podem sair da casa no mesmo passo.

## Como validar

Comparado com o motor em 6000 decisões (muros e torres; recarga pronta): nenhuma
divergência.

Depois, comparar a avaliação (item 01) com e sem máscara.

## Cuidado

- A entropia máxima passa a variar com o número de ações válidas; o alarme do
  item 05 precisa levar isso em conta.
- Dados de imitação (item 09) precisam ser ajustados à máscara.
