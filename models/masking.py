"""Máscara de ações calculada só a partir da observação (plano, item 06).

Não depende de `tankgrid`: o mesmo código roda no treino e no `agent.py`.
"""
from __future__ import annotations

import torch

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
    """(B, 41, 15, 15) -> (B, 81) bool; True = ação com efeito próprio.

    - mover contra muro, borda ou torre é proibido (o tanque não sai do
      lugar); formas e tanques não bloqueiam (formas são empurradas e
      tanques podem sair da casa no mesmo passo);
    - com a arma recarregando, as 8 direções de tiro são proibidas.
    Ficar parado e não atirar são sempre permitidos.
    """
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


def legalize(actions: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """Troca por 0 a parte (mover/atirar) de uma ação que a máscara proíbe."""
    mask = action_mask(obs).view(-1, 9, 9)
    move, shoot = actions // 9, actions % 9
    row = torch.arange(len(actions), device=actions.device)
    move = torch.where(mask[row, move, 0], move, 0)
    shoot = torch.where(mask[row, 0, shoot], shoot, 0)
    return move * 9 + shoot
