# 10. Recompensa de treino

**Tipo:** treino · **Esforço:** baixo · **Depende de:** 01

> Esta é a única sugestão que muda o **sinal** do aprendizado. Não altera o
> ambiente: a conta é feita no `train.py`, e o README do curso permite isso. Só
> aplique se você concordar.

## Problema

A recompensa padrão vem de placar, captura de torres, vitória e aproximação das
torres. XP, abates e dano têm peso 0. Um iniciante quase nunca captura, e nada o
premia por aprender o passo anterior: acertar tiros e subir de nível (o que dá
força para tomar torres).

## Mudança

Um bônus pequeno somado no treino, que **diminui até zero** ao longo do tempo.

Usar `info["totals"]` (acumulado da partida). `info["events"]` mostra só um passo
do mundo e perde os passos jogados enquanto os 3 tanques estavam mortos.

```python
prev = dict(info["totals"])                    # logo após o reset
obs, r, done, _, info = env.step(a)
now = info["totals"]
bonus = (w_xp     * (now["xp"]     - prev["xp"])
       + w_damage * (now["damage"] - prev["damage"])
       + w_death  * (now["deaths"] - prev["deaths"]))
prev = dict(now)
r_train = r + decay * bonus
```

Somar `r_train` ao buffer apenas quando o mundo andar (item 02).

## Escala

Em um teste, o bot heurístico fez ~1220 de XP em uma partida longa. Com
`w_xp = 0.002` o bônus daria 2,4, maior que a vitória (1,0). Começar menor.

## Na recipe

```yaml
reward_extra:
  xp: 0.001
  damage: 0.002
  death: -0.05
  decay_updates: 300        # peso vai de 1 a 0 neste número de ajustes
```

## Como validar

Sempre pela avaliação com **vitória e placar** (item 01), nunca pelo retorno de
treino, que inclui o bônus.

## Cuidado

- O agente otimiza o que é pago: com XP alto demais, ele pode farmar e ignorar as
  torres. Por isso o decaimento.
- Sobre o bônus de aproximação já existente (`reward_approach`): o comentário do
  motor diz que ele não muda a política ótima, mas a conta usa desconto 1. Com
  `gamma < 1` essa garantia é só aproximada. Manter como está e observar.
