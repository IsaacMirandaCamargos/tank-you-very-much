# 05. Estabilidade contra colapso

**Tipo:** treino · **Esforço:** baixo · **Depende de:** 01

## Problema

O MLP terminou com entropia 0,0004 (o máximo é `ln 81 = 4,39`) e probabilidade
média da ação escolhida de 0,99997. Virou uma ação fixa. A `loss` zerou por volta
do episódio 55; os outros ~245 episódios não ensinaram nada.

Na inicialização ele está normal (entropia 4,39), então o colapso veio do treino.

Suspeitos (não isolados um a um):

- retornos grandes e sempre do mesmo sinal, sem baseline (item 03);
- `lr = 3e-4` com 2,57 milhões de parâmetros, 96,6% deles na primeira camada;
- `entropy_coef = 1e-3`, fraco perto de retornos de várias unidades;
- as 9 x 225 casas categóricas entram como vetores aleatórios, a maioria de
  "casa vazia", formando uma entrada grande e quase constante (item 08).

## Mudança

1. Normalizar a vantagem no lote (item 03). Sem crítico ainda, normalizar o
   retorno: `(R - média) / desvio`.
2. `entropy_coef` em `0.01`, com redução gradual.
3. Limitar o tamanho do passo: `target_kl` (item 04); testar `lr` em `1e-4`.
4. Começar com a saída quase uniforme:

   ```python
   with torch.no_grad():
       self.pi.weight *= 0.01
       self.pi.bias.zero_()
   ```

5. Alarme no log:

   ```python
   if entropy.item() < 0.5:
       print("AVISO: política quase determinística")
   ```

## Na recipe

```yaml
optim:
  lr: 1.0e-4
rl:
  entropy_coef: 0.01
  entropy_coef_final: 0.002     # redução linear ao longo do treino
```

## Como validar

Repetir o treino do MLP mudando **só** `entropy_coef` e `lr`. A entropia não deve
cair para perto de zero. Isso evita o colapso, mas sozinho não garante que
aprenda.

## Cuidado

Entropia alta demais deixa o agente aleatório. Se ela ficar colada em 4,39
durante todo o treino, o coeficiente está forte demais ou não há sinal.
