# 01. Avaliação e métricas

**Tipo:** treino · **Esforço:** baixo · **Depende de:** nada

## Problema

O log de hoje mostra retorno, placar, vitória e `loss`. Com isso não dá para ver:

- o colapso do MLP: a `loss` foi para `-0,000` e a causa (entropia ~0) não
  aparece no log;
- se houve melhora: o retorno de treino varia por partida e usa uma seed
  diferente a cada episódio;
- qual checkpoint é o melhor: o arquivo é sobrescrito sempre.

## Mudança

1. A cada N ajustes, jogar um conjunto **fixo** de partidas de avaliação (seeds
   que o treino nunca usa) contra `random` e `heuristic`.
2. Registrar entropia, norma do gradiente e, quando existirem, KL e variância
   explicada (itens 03 e 04).
3. Salvar `last.pt` sempre e `best.pt` quando a avaliação melhorar.
4. Gravar uma linha por avaliação em um `.csv`.

```python
@torch.no_grad()
def evaluate(net, opponent, n_games, device, greedy=False):
    cfg = TankGridConfig(opponent=opponent, control="team", auto_upgrade=True)
    env = TankGridEnv(config=cfg)
    torch_rng = torch.Generator(device=device).manual_seed(0)
    wins = diff = 0.0
    for g in range(n_games):
        obs, info = env.reset(seed=100_000 + g)       # seeds só de avaliação
        done = False
        while not done:
            x = torch.as_tensor(obs, device=device).unsqueeze(0)
            probs = torch.softmax(net(x), -1)[0]
            a = probs.argmax() if greedy else torch.multinomial(
                probs, 1, generator=torch_rng)[0]
            obs, _, done, _, info = env.step(int(a))
        wins += info["winner"] == 0
        diff += info["score"][0] - info["score"][1]
    return {"win": wins / n_games, "score_diff": diff / n_games}
```

Avaliar amostrando é o padrão (o `Agent` atual joga assim). Vale medir também com
`greedy=True`, porque o bot do curso avisa que o argmax pode travar em laços.

## Na recipe

```yaml
eval:
  every: 20            # ajustes entre avaliações
  games: 20
  opponents: [random, heuristic]
```

## Como validar

Rodar a avaliação nos checkpoints atuais deve reproduzir o quadro do README:
0% contra o `heuristic`, e entropia ~0 no `mlp.pt`.

## Cuidado

Com 20 partidas, a taxa de vitória tem margem de cerca de ±20 pontos. Use a
diferença de placar como desempate e mais partidas para decisões finais.
