"""Avaliação em seeds fixas, com todas as partidas em lote (plano, item 01).

Todas as partidas de todos os adversários rodam juntas, e os tanques de
um mesmo passo do mundo são decididos numa chamada só (`rounds.py`).
"""
from __future__ import annotations

import numpy as np
import torch

from tankgrid import TankGridConfig
from tankgrid.env import TankGridEnv

from .opponents import make_opponent, spec_name
from .rounds import play_round, round_members

EVAL_SEED = 100_000          # o treino nunca usa seeds nesta faixa


@torch.no_grad()
def evaluate(net, opponents, n_games: int, device, greedy: bool = False,
             max_steps: int = 800, seed0: int = EVAL_SEED) -> dict:
    """`opponents`: lista de specs. Devolve {nome: métricas}."""
    was_training = net.training
    net.eval()
    cfg = TankGridConfig(seed=seed0, control="team", auto_upgrade=True,
                         max_steps=max_steps, view_size=15)
    names, envs, states = [], [], []
    for spec in opponents:
        for g in range(n_games):
            env = TankGridEnv(config=cfg,
                              opponent=make_opponent(spec, seed0 + 7 * g))
            names.append(spec_name(spec))
            envs.append(env)
            states.append(env.reset(seed=seed0 + g))
    gen = torch.Generator(device=device).manual_seed(0)
    results = [None] * len(envs)
    active = list(range(len(envs)))
    while active:
        members = [round_members(envs[g], *states[g]) for g in active]
        x = torch.as_tensor(np.stack([o for _, obs in members for o in obs]),
                            device=device)
        logits = net(x)
        if greedy:
            acts = logits.argmax(-1)
        else:
            acts = torch.multinomial(torch.softmax(logits, -1), 1,
                                     generator=gen)[:, 0]
        acts = acts.tolist()
        still, pos = [], 0
        for g, (tanks, obs) in zip(active, members):
            a = acts[pos:pos + len(tanks)]
            pos += len(tanks)
            o, info, _, done = play_round(envs[g], tanks, obs, a)
            states[g] = (o, info)
            if done:
                results[g] = info
            else:
                still.append(g)
        active = still
    for env in envs:
        env.close()
    if was_training:
        net.train()
    out = {}
    for name in dict.fromkeys(names):
        rs = [r for n, r in zip(names, results) if n == name]
        out[name] = {
            "win": float(np.mean([r["winner"] == 0 for r in rs])),
            "draw": float(np.mean([r["winner"] == -1 for r in rs])),
            "score_diff": float(np.mean([r["score"][0] - r["score"][1]
                                         for r in rs])),
            "score": float(np.mean([r["score"][0] for r in rs])),
            "xp": float(np.mean([r["totals"]["xp"] for r in rs])),
        }
    return out
