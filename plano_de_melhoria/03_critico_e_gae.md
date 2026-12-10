# 03. Crítico e GAE

**Tipo:** treino + arquitetura · **Esforço:** médio · **Depende de:** 02

## Problema

REINFORCE sem baseline usa o retorno bruto como "nota". Contra o `heuristic`
quase todo retorno é negativo (média de cerca de -4,6), então quase toda ação é
empurrada para baixo, tenha sido boa ou não para aquela situação.

## Ideia

Um segundo componente, o **crítico**, prevê quanto se espera ganhar a partir de
um estado: `V(s)`. A nota passa a ser a **vantagem**: "foi melhor ou pior do que
o esperado?".

O **GAE** calcula essa vantagem misturando previsão (pouco ruído, algum viés) e
recompensa real (sem viés, muito ruído). O `lambda` regula a mistura: 0 confia no
crítico, 1 confia na recompensa.

## Mudança no modelo

Uma saída extra, usada só no treino. `forward` continua devolvendo os logits,
então `agent.py` não muda.

```python
self.v = nn.Linear(hidden, 1)

def features(self, obs):            # tudo até a penúltima camada
    ...

def forward(self, obs):
    return self.pi(self.features(obs))

def policy_value(self, obs):        # só no treino
    h = self.features(obs)
    return self.pi(h), self.v(h).squeeze(-1)
```

No `MLPPolicyNet`, separar o último `nn.Linear` do `self.mlp` para virar
`self.pi`. Checkpoints antigos deixam de carregar por causa dos nomes.

## Mudança no treino

Método a acrescentar no `TankBuffer` do item 02:

```python
def pop(self, lam):
    out = []
    for seq in self.closed.values():
        adv = 0.0
        for tr in reversed(seq):
            delta = tr["reward"] + tr["discount"] * tr["next_value"] - tr["value"]
            adv = delta + tr["discount"] * lam * adv
            tr["adv"], tr["ret"] = adv, adv + tr["value"]
        out += seq
    self.closed = {}
    return out
```

Decisões ainda abertas ficam no buffer para o próximo lote.

Perda:

```python
adv = (adv - adv.mean()) / (adv.std() + 1e-8)       # normaliza no lote
policy_loss = -(logp * adv).mean()
value_loss  = 0.5 * (v - ret).pow(2).mean()
loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
```

## Na recipe

```yaml
rl:
  gae_lambda: 0.95
  value_coef: 0.5
```

## Como validar

Registrar a **variância explicada**:
`1 - var(ret - v) / var(ret)`. Perto de 0 o crítico não ajuda; subindo em
direção a 1 ele está aprendendo.

## Opcional: crítico com visão completa

O crítico não vai para o torneio, então no treino ele poderia ler o estado
inteiro (`env.game`) em vez da janela 15 x 15. Costuma ajudar em times. As regras
proíbem informação privilegiada **no agente**; confirme com o professor antes de
usar no treino. Comece sem isso.
