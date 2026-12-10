"""Agente do time: CNN ator-crítico treinada com PPO (tank_rl_v2).

Arquivo autocontido (o zip do torneio é plano): a arquitetura que estava
em `models/` (embeddings categóricos + CNN + máscara de ações) está toda
aqui. Só depende de numpy e torch.

    class Agent:
        def __init__(self, weights_path: str, device: str = "cpu"): ...
        def reset(self, seed: int | None = None) -> None: ...
        def act(self, obs: numpy.ndarray) -> int: ...
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

N_ACTIONS = 81
MASKED = -1e9

# ---------------------------------------------------------------- máscara
# Mesma ordem de `tankgrid.classes.DIRS`: parado, E, NE, N, NO, O, SO, S, SE.
DIRS = ((0, 0), (1, 0), (1, -1), (0, -1), (-1, -1),
        (-1, 0), (-1, 1), (0, 1), (1, 1))
_DX = torch.tensor([d[0] for d in DIRS])
_DY = torch.tensor([d[1] for d in DIRS])
CENTER = 7                  # centro da janela 15 x 15
WALL_CH = 0                 # muro ou fora do mapa
TOWER_CH = (7, 8, 9)        # torres nossas / deles / neutras
RELOAD_READY_CH = 18        # escalar: o tiro sai se pedir agora


def action_mask(obs: torch.Tensor) -> torch.Tensor:
    """(B, 41, 15, 15) -> (B, 81) bool; True = ação com efeito próprio."""
    y = CENTER + _DY.to(obs.device)
    x = CENTER + _DX.to(obs.device)
    blocked = obs[:, WALL_CH, y, x] > 0.5
    for ch in TOWER_CH:
        blocked |= obs[:, ch, y, x] > 0
    move_ok = ~blocked
    move_ok[:, 0] = True
    shoot_ok = (obs[:, RELOAD_READY_CH, 0, 0] > 0.5)[:, None].repeat(1, 9)
    shoot_ok[:, 0] = True
    return (move_ok[:, :, None] & shoot_ok[:, None, :]).flatten(1)


# ---------------------------------------------------- canais da observação
CATEGORICAL_CH = [0, 1, 2, 5, 6, 10, 11, 12, 13]
FLOAT_CH = [3, 4, 7, 8, 9, 14, 15]
SCALAR_CAT_CH = [18, 20, 21, 26, 27, 28]
SCALAR_FLOAT_CH = [16, 17, 19, 22, 23, 24, 25, *range(29, 41)]

#   índice = round(valor * escala) + deslocamento      (n = nº de categorias)
BINARY = (1, 0, 2)
SHAPE = (3, 0, 4)
CLASS = (14, 0, 15)
OWNER = (1, 1, 3)
CAT_SPEC = {0: BINARY, 1: SHAPE, 2: BINARY, 5: CLASS, 6: CLASS,
            10: BINARY, 11: BINARY, 12: BINARY, 13: BINARY}
SCALAR_CAT_SPEC = {18: BINARY, 20: BINARY, 21: CLASS,
                   26: OWNER, 27: OWNER, 28: OWNER}


class CategoricalEmbedding(nn.Module):
    """Embedding por canal categórico: (B, C, ...) -> (B, C, ..., emb_dim)."""

    def __init__(self, spec: dict, emb_dim: int):
        super().__init__()
        scale, shift, n = zip(*spec.values())
        base = [0]
        for k in n[:-1]:
            base.append(base[-1] + k)
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        self.register_buffer("shift", torch.tensor(shift))
        self.register_buffer("n", torch.tensor(n))
        self.register_buffer("base", torch.tensor(base))
        self.emb = nn.Embedding(sum(n), emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = (1, -1) + (1,) * (x.dim() - 2)
        idx = (x * self.scale.view(shape)).round().long() \
            + self.shift.view(shape)
        idx = torch.minimum(idx.clamp(min=0), self.n.view(shape) - 1)
        return self.emb(idx + self.base.view(shape))


def split_obs(obs: torch.Tensor):
    cat = obs[:, CATEGORICAL_CH]
    flt = obs[:, FLOAT_CH]
    sca_cat = obs[:, SCALAR_CAT_CH, 0, 0]
    sca_flt = obs[:, SCALAR_FLOAT_CH, 0, 0]
    return cat, flt, sca_cat, sca_flt


# ------------------------------------------------------------------ rede
class CNNPolicyNet(nn.Module):
    """Embeddings -> 3 convs (15x15 -> 8x8 -> 4x4) -> MLP -> política/valor."""

    def __init__(self, n_actions: int = N_ACTIONS, hidden: int = 256,
                 emb_dim: int = 4, scalar_emb_dim: int = 4,
                 channels=(32, 64, 64), action_head: str = "joint",
                 mask_actions: bool = True):
        super().__init__()
        if action_head != "joint":
            raise ValueError("este agent.py só suporta action_head='joint'")
        self.mask_actions = bool(mask_actions)
        c1, c2, c3 = channels
        self.cat_emb = CategoricalEmbedding(CAT_SPEC, emb_dim)
        self.sca_cat_emb = CategoricalEmbedding(SCALAR_CAT_SPEC,
                                                scalar_emb_dim)
        c_in = len(CATEGORICAL_CH) * emb_dim + len(FLOAT_CH)
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, c1, 3, padding=1), nn.ReLU(),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(c2, c3, 3, stride=2, padding=1), nn.ReLU())
        feat = (c3 * 4 * 4 + len(SCALAR_CAT_CH) * scalar_emb_dim
                + len(SCALAR_FLOAT_CH))
        self.trunk = nn.Sequential(nn.Linear(feat, hidden), nn.ReLU())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)       # crítico (só usado no treino)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        cat, flt, sca_cat, sca_flt = split_obs(obs)
        emb = self.cat_emb(cat) * (cat != 0).unsqueeze(-1)    # vazio = zero
        emb = emb.permute(0, 1, 4, 2, 3).flatten(1, 2)
        grid = self.conv(torch.cat([emb, flt], dim=1)).flatten(1)
        sca = self.sca_cat_emb(sca_cat).flatten(1)
        h = self.trunk(torch.cat([grid, sca, sca_flt], dim=1))
        logits = self.pi(h)
        if self.mask_actions:
            logits = logits.masked_fill(~action_mask(obs), MASKED)
        return logits


# ---------------------------------------------------------------- agente
class Agent:
    def __init__(self, weights_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        state = torch.load(str(weights_path), map_location=self.device,
                           weights_only=True)
        cfg = dict(state.get("model_cfg", {}))
        cfg.pop("name", None)
        if "channels" in cfg:
            cfg["channels"] = tuple(cfg["channels"])
        self.net = CNNPolicyNet(**cfg).to(self.device)
        self.net.load_state_dict(state["model"])
        self.net.eval()
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(0)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._generator.manual_seed(int(seed))

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> int:
        x = torch.as_tensor(obs, dtype=torch.float32,
                            device=self.device).unsqueeze(0)
        probs = torch.softmax(self.net(x).squeeze(0), dim=-1)
        action = torch.multinomial(probs, 1, generator=self._generator)
        return int(action.item())
