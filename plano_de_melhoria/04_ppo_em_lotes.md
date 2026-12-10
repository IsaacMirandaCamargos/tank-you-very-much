# 04. PPO com várias partidas em paralelo

**Tipo:** treino · **Esforço:** médio · **Depende de:** 03

## Problema

- Um ajuste por partida: o treino de 300 episódios fez 300 ajustes, cada um com
  dados de uma única partida (muito correlacionados).
- Cada dado é usado uma vez e jogado fora.
- A rede decide uma observação por vez. Medido em CPU com o MLP: 0,16 ms para 1
  observação e 4,4 ms para 256, ou cerca de 9 vezes mais barato por observação
  em lote. O ambiente custa só 0,06 ms por `step`.

## Ideia

1. Rodar vários ambientes e perguntar à rede tudo de uma vez.
2. Juntar um lote de dados de várias partidas.
3. Treinar algumas épocas em minilotes sobre esse lote.
4. O **corte** (`clip`) do PPO impede que a política mude demais ao reutilizar os
   mesmos dados.

## Mudança

Vários ambientes no mesmo processo já resolvem; multiprocessamento pode vir
depois.

```python
envs   = [make_env() for _ in range(n_envs)]
bufs   = [TankBuffer(gamma) for _ in envs]          # itens 02 e 03
states = [e.reset(seed=...) for e in envs]

for update in range(updates):
    for _ in range(rollout_steps):
        X = torch.from_numpy(np.stack([s[0] for s in states])).to(device)
        with torch.no_grad():
            logits, values = net.policy_value(X)
            dist = torch.distributions.Categorical(logits=logits)
            actions = dist.sample()
            logps = dist.log_prob(actions)
        # um env.step por ambiente, alimentando bufs[i] (item 02);
        # ao terminar a partida: bufs[i].end_episode() e reset com seed nova

    data = [tr for b in bufs for tr in b.pop(gae_lambda)]
    # empilhar obs, action, logp, adv, ret; normalizar adv
    for epoch in range(epochs):
        for idx in torch.randperm(len(data)).split(minibatch):
            logits, v = net.policy_value(obs[idx].to(device))
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(action[idx])
            ratio = (logp - old_logp[idx]).exp()
            pg = -torch.min(ratio * adv[idx],
                            ratio.clamp(1 - clip, 1 + clip) * adv[idx]).mean()
            vf = 0.5 * (v - ret[idx]).pow(2).mean()
            ent = dist.entropy().mean()
            loss = pg + value_coef * vf - entropy_coef * ent
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            optimizer.step()
            kl = ((ratio - 1) - (logp - old_logp[idx])).mean()
```

## Na recipe

Pontos de partida usuais do PPO, ainda não testados neste jogo:

```yaml
rollout:
  n_envs: 16
  steps: 256           # env.step (decisões) por ambiente: 4096 por lote
ppo:
  epochs: 4
  minibatch: 512
  clip: 0.2
  target_kl: 0.02      # para as épocas do lote se a KL passar disto
schedule:
  updates: 1000        # substitui "episodes"
optim:
  lr: 3.0e-4
  grad_clip: 0.5
```

## Orçamento de treino

1000 ajustes x 4096 decisões = 4,1 milhões de decisões, contra cerca de 235 mil
do treino de hoje (300 partidas x ~780). Espere precisar de milhões. O tempo
total ainda precisa ser medido.

## Como validar

- Primeiro contra `idle` e `random`: o retorno deve subir de forma consistente.
- KL pequena e estável; entropia caindo devagar, sem despencar.

## Cuidado

- Um lote de 4096 observações ocupa ~150 MB (`float32`).
- A máscara de ações (item 06), se usada, tem que ser a mesma na coleta e no
  ajuste.
- `train.py` vira outro algoritmo: vale criar `train_ppo.py` e manter o
  REINFORCE para comparar. Atualizar o campo `algorithm` no checkpoint.
