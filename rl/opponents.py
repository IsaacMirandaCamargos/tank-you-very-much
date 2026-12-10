"""Adversários e currículo (plano, item 07). Não altera o `tankgrid/`:
usa o parâmetro `opponent` do ambiente e o `noise` do `HeuristicBot`."""
from __future__ import annotations

import numpy as np

from tankgrid.agents import HeuristicBot, make_bot


def as_spec(spec) -> dict:
    """`"random"` ou `{bot: heuristic, noise: 0.8}` -> dict."""
    return {"bot": spec} if isinstance(spec, str) else dict(spec)


def spec_name(spec) -> str:
    spec = as_spec(spec)
    if spec["bot"] == "heuristic" and "noise" in spec:
        return f"heuristic@{spec['noise']:g}"
    return spec["bot"]


def make_opponent(spec, seed: int):
    spec = as_spec(spec)
    if spec["bot"] == "heuristic":
        return HeuristicBot(seed=seed, noise=float(spec.get("noise", 0.05)))
    return make_bot(spec["bot"], seed=seed)


class Curriculum:
    """Sobe de degrau quando a vitória na avaliação passa de `promote_at`.

    Ao sortear o adversário de uma partida nova, uma fração
    `keep_previous` usa um degrau anterior, para não desaprender.
    """

    def __init__(self, stages, promote_at: float = 0.7,
                 keep_previous: float = 0.25, seed: int = 0, start: int = 0):
        self.stages = [as_spec(s) for s in stages]
        self.promote_at = float(promote_at)
        self.keep_previous = float(keep_previous)
        self.index = int(start)
        self.rng = np.random.default_rng(seed)

    @property
    def current(self) -> dict:
        return self.stages[self.index]

    @property
    def last(self) -> bool:
        return self.index == len(self.stages) - 1

    def sample(self) -> dict:
        if self.index > 0 and self.rng.random() < self.keep_previous:
            return self.stages[int(self.rng.integers(self.index))]
        return self.current

    def update(self, win_rate: float) -> bool:
        if not self.last and win_rate >= self.promote_at:
            self.index += 1
            return True
        return False
