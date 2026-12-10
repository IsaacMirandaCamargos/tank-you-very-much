"""Modelo mínimo: média espacial de cada canal + camada linear."""
from __future__ import annotations

import torch

from .base import ActorCritic

N_CHANNELS = 41
VIEW_SIZE = 15
N_ACTIONS = 81


class PolicyNet(ActorCritic):
    """Faz a média de cada um dos 41 canais (ignora a posição na janela)."""

    def __init__(self, n_actions: int = N_ACTIONS, action_head: str = "joint",
                 mask_actions: bool = True):
        super().__init__(N_CHANNELS, n_actions, action_head, mask_actions)

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        return obs.mean(dim=(2, 3))
