"""MLP que separa a observação em três grupos antes de qualquer processamento."""
from __future__ import annotations

import torch
import torch.nn as nn

from .base import ActorCritic
from .policy_net import N_ACTIONS, VIEW_SIZE

# Canais espaciais (0..15), agrupados pelo que representam.
CATEGORICAL_CH = [0, 1, 2, 5, 6, 10, 11, 12, 13]
#   0 parede | 1 forma (quadrado/triângulo/pentágono) | 2 invasor
#   5/6 classe do tanque aliado/inimigo | 10/11 tiro aliado/inimigo
#   12/13 base própria/inimiga
FLOAT_CH = [3, 4, 7, 8, 9, 14, 15]
#   3/4 hp relativo do tanque aliado/inimigo | 7/8/9 hp das torres
#   14/15 velocidade vx/vy das formas
# Escalares (16..40): o mesmo valor repetido nas 225 células.
SCALAR_CAT_CH = [18, 20, 21, 26, 27, 28]
#   18 recarga pronta | 20 evolução disponível | 21 classe
#   26/27/28 dono de cada torre (1 / 0 / -1)
SCALAR_FLOAT_CH = [16, 17, 19, 22, 23, 24, 25, *range(29, 41)]
#   16 hp | 17 nível | 19 pontos pendentes | 22 tempo | 23 diferença de placar
#   24/25 posição x/y | 29..34 (dx,dy) das 3 torres | 35 sequência de domínio
#   36..40 atributos


# Como transformar o valor float de cada canal categórico em índice inteiro:
#   índice = round(valor * escala) + deslocamento      (n = nº de categorias)
BINARY = (1, 0, 2)    # 0 / 1
SHAPE = (3, 0, 4)     # 0, 1/3, 2/3, 1       -> nenhuma, quadrado, triângulo, pentágono
CLASS = (14, 0, 15)   # (classe+1)/14        -> 0 = nenhuma, 1..14
OWNER = (1, 1, 3)     # -1, 0, 1             -> inimigo, neutra, minha
CAT_SPEC = {0: BINARY, 1: SHAPE, 2: BINARY, 5: CLASS, 6: CLASS,
            10: BINARY, 11: BINARY, 12: BINARY, 13: BINARY}
SCALAR_CAT_SPEC = {18: BINARY, 20: BINARY, 21: CLASS,
                   26: OWNER, 27: OWNER, 28: OWNER}


class CategoricalEmbedding(nn.Module):
    """Embedding por canal categórico.

    Entrada:  (B, C, ...) com o valor float de cada canal.
    Saída:    (B, C, ..., emb_dim)
    Cada canal tem a sua própria tabela (linhas deslocadas dentro de um
    único nn.Embedding).
    """

    def __init__(self, spec: dict[int, tuple[int, int, int]], emb_dim: int):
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
        shape = (1, -1) + (1,) * (x.dim() - 2)      # broadcast pelo canal
        idx = (x * self.scale.view(shape)).round().long() \
            + self.shift.view(shape)
        idx = torch.minimum(idx.clamp(min=0), self.n.view(shape) - 1)
        return self.emb(idx + self.base.view(shape))


def split_obs(obs: torch.Tensor):
    """(B, 41, 15, 15) -> (cat, flt, sca_cat, sca_flt).

    cat:     (B, 9, 15, 15)  canais espaciais categóricos
    flt:     (B, 7, 15, 15)  canais espaciais float
    sca_cat: (B, 6)          escalares categóricos
    sca_flt: (B, 19)         escalares float
    Nos escalares o valor é igual nas 225 células; pega a célula (0, 0).
    """
    cat = obs[:, CATEGORICAL_CH]
    flt = obs[:, FLOAT_CH]
    sca_cat = obs[:, SCALAR_CAT_CH, 0, 0]
    sca_flt = obs[:, SCALAR_FLOAT_CH, 0, 0]
    return cat, flt, sca_cat, sca_flt


class MLPPolicyNet(ActorCritic):
    def __init__(self, n_actions: int = N_ACTIONS, hidden: int = 256,
                 emb_dim: int = 4, scalar_emb_dim: int = 4,
                 action_head: str = "joint", mask_actions: bool = True):
        super().__init__(hidden, n_actions, action_head, mask_actions)
        n_cells = VIEW_SIZE * VIEW_SIZE
        # categórico espacial: cada célula de cada canal vira emb_dim valores
        self.cat_emb = CategoricalEmbedding(CAT_SPEC, emb_dim)
        # categórico escalar: 1 valor por canal (igual em todas as células)
        self.sca_cat_emb = CategoricalEmbedding(SCALAR_CAT_SPEC,
                                                scalar_emb_dim)
        in_dim = (len(CATEGORICAL_CH) * n_cells * emb_dim
                  + len(FLOAT_CH) * n_cells
                  + len(SCALAR_CAT_CH) * scalar_emb_dim
                  + len(SCALAR_FLOAT_CH))
        # as cabeças (política e valor) ficam na base ActorCritic
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        cat, flt, sca_cat, sca_flt = split_obs(obs)
        cat = self.cat_emb(cat).flatten(1)            # (B, 9*225*emb_dim)
        sca_cat = self.sca_cat_emb(sca_cat).flatten(1)  # (B, 6*scalar_emb_dim)
        x = torch.cat([cat, flt.flatten(1), sca_cat, sca_flt], dim=1)
        return self.mlp(x)
