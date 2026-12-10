"""Decide os tanques de um passo do mundo numa chamada só da rede.

No modo `team`, o ambiente pede um tanque por `env.step`, mas o mundo só
anda depois do último: as observações dos tanques seguintes já saem do
mesmo estado. Montá-las de uma vez divide por ~3 as chamadas à rede,
o que importa na GPU (cada chamada custa o mesmo, qualquer que seja o
lote).

Lê `env._queue` e usa `env.builder.observe`; não altera o ambiente. O
treino confere que a observação devolvida pelo `step` é a mesma montada
aqui (`check=True`).
"""
from __future__ import annotations

import numpy as np


def round_members(env, obs, info):
    """-> (tanques, observações) de quem decide neste passo do mundo."""
    queue = list(env._queue)
    tanks = [int(info["acting_tank"]), *queue]
    observations = [obs] + [env.builder.observe(t) for t in queue]
    return tanks, observations


def play_round(env, tanks, observations, actions, check=False):
    """Envia as ações em ordem. Devolve (obs, info, recompensa, done) do
    fim do passo do mundo (só o último `step` tem recompensa)."""
    reward_total = 0.0
    for k, a in enumerate(actions):
        obs, r, done, _, info = env.step(int(a))
        reward_total += r
        if k < len(tanks) - 1:
            if done:
                raise RuntimeError("partida terminou no meio do passo")
            if check and not np.array_equal(obs, observations[k + 1]):
                raise RuntimeError("observação antecipada diferente")
    return obs, info, reward_total, done
