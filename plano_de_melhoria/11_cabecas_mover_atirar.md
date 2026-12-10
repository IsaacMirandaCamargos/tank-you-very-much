# 11. Cabeças separadas de mover e atirar

**Tipo:** arquitetura · **Esforço:** baixo · **Depende de:** 01

## Problema

A saída tem 81 ações independentes. Para a rede, "andar N e atirar L" não tem
relação com "andar N e atirar O": o que ela aprende sobre andar para o norte
precisa ser reaprendido 9 vezes.

## Mudança

Prever 9 notas de movimento e 9 de tiro, e somar para formar as 81:

```python
self.move = nn.Linear(hidden, 9)
self.shoot = nn.Linear(hidden, 9)

def policy_logits(self, h):
    m, s = self.move(h), self.shoot(h)
    return (m[:, :, None] + s[:, None, :]).flatten(1)     # (B, 81)
```

O índice continua `move * 9 + shoot`. Como a saída ainda tem 81 posições,
`train.py`, `agent.py`, máscara e imitação funcionam sem outra mudança. O softmax
dessa soma é exatamente o produto das duas distribuições (conferido em teste).

Saídas: de 20.817 pesos (256 → 81) para 4.626 (256 → 18).

## Custo

A rede passa a assumir que, dado o estado, mover e atirar são **independentes**.
Ela não consegue representar "ou ando N atirando L, ou ando S atirando O". Se isso
fizer falta, a alternativa é escolher o tiro condicionado ao movimento.

## Na recipe

```yaml
model:
  action_head: factored      # joint | factored
```

## Como validar

Mesmo treino, mudando só a cabeça: comparar a velocidade de aprendizado e o
resultado final.
