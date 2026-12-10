"""Base comum: ator (política) + crítico (valor) sobre as mesmas features.

Cada modelo implementa `features(obs) -> (B, feat_dim)`. A base cuida de:

- cabeça da política: `joint` (81 saídas) ou `factored` (9 de mover +
  9 de atirar, somadas em 81; plano, item 11);
- máscara de ações (plano, item 06);
- cabeça de valor `V(s)`, usada só no treino (plano, item 03);
- saída inicial quase uniforme (plano, item 05).

`forward(obs)` devolve os logits (B, 81): é o que o `agent.py` usa.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .masking import action_mask

MASKED = -1e9


class ActorCritic(nn.Module):
    def __init__(self, feat_dim: int, n_actions: int = 81,
                 action_head: str = "joint", mask_actions: bool = True):
        super().__init__()
        if action_head not in ("joint", "factored"):
            raise ValueError("action_head deve ser 'joint' ou 'factored'")
        if action_head == "factored" and n_actions != 81:
            raise ValueError("a cabeça fatorada exige 81 ações (9 x 9)")
        self.action_head = action_head
        self.mask_actions = bool(mask_actions)
        if action_head == "joint":
            self.pi = nn.Linear(feat_dim, n_actions)
            heads = [self.pi]
        else:
            self.pi_move = nn.Linear(feat_dim, 9)
            self.pi_shoot = nn.Linear(feat_dim, 9)
            heads = [self.pi_move, self.pi_shoot]
        self.v = nn.Linear(feat_dim, 1)
        with torch.no_grad():
            for head in heads:
                head.weight.mul_(0.01)
                head.bias.zero_()

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _logits(self, h: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        if self.action_head == "joint":
            logits = self.pi(h)
        else:
            m, s = self.pi_move(h), self.pi_shoot(h)
            logits = (m[:, :, None] + s[:, None, :]).flatten(1)
        if self.mask_actions:
            logits = logits.masked_fill(~action_mask(obs), MASKED)
        return logits

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self._logits(self.features(obs), obs)

    def policy_value(self, obs: torch.Tensor):
        h = self.features(obs)
        return self._logits(h, obs), self.v(h).squeeze(-1)
