"""CNN compacta sobre a mesma separação de canais do MLP (plano, item 08).

- canais categóricos espaciais: embedding por valor; "casa vazia" (valor 0)
  vira vetor zero, porque a janela é quase toda vazia;
- canais float espaciais: entram como estão;
- escalares: entram depois das convoluções (sem replicar nas 225 casas).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .base import ActorCritic
from .mlp_policy_net import (CAT_SPEC, CATEGORICAL_CH, FLOAT_CH,
                             SCALAR_CAT_CH, SCALAR_CAT_SPEC, SCALAR_FLOAT_CH,
                             CategoricalEmbedding, split_obs)
from .policy_net import N_ACTIONS


class CNNPolicyNet(ActorCritic):
    def __init__(self, n_actions: int = N_ACTIONS, hidden: int = 256,
                 emb_dim: int = 4, scalar_emb_dim: int = 4,
                 channels: tuple[int, int, int] = (32, 64, 64),
                 action_head: str = "joint", mask_actions: bool = True):
        super().__init__(hidden, n_actions, action_head, mask_actions)
        c1, c2, c3 = channels
        self.cat_emb = CategoricalEmbedding(CAT_SPEC, emb_dim)
        self.sca_cat_emb = CategoricalEmbedding(SCALAR_CAT_SPEC,
                                                scalar_emb_dim)
        c_in = len(CATEGORICAL_CH) * emb_dim + len(FLOAT_CH)
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, c1, 3, padding=1), nn.ReLU(),            # 15x15
            nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.ReLU(),    #  8x8
            nn.Conv2d(c2, c3, 3, stride=2, padding=1), nn.ReLU())    #  4x4
        feat = (c3 * 4 * 4 + len(SCALAR_CAT_CH) * scalar_emb_dim
                + len(SCALAR_FLOAT_CH))
        self.trunk = nn.Sequential(nn.Linear(feat, hidden), nn.ReLU())

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        cat, flt, sca_cat, sca_flt = split_obs(obs)
        emb = self.cat_emb(cat) * (cat != 0).unsqueeze(-1)    # vazio = zero
        emb = emb.permute(0, 1, 4, 2, 3).flatten(1, 2)        # (B, 9*E, 15, 15)
        grid = self.conv(torch.cat([emb, flt], dim=1)).flatten(1)
        sca = self.sca_cat_emb(sca_cat).flatten(1)
        return self.trunk(torch.cat([grid, sca, sca_flt], dim=1))
