"""Uma trajetória por tanque, descontada por passo do mundo (plano, 02 e 03).

No modo `team` cada `env.step` é a decisão de um tanque; o mundo só anda
depois que os vivos decidiram. Aqui cada tanque tem a sua sequência: entre
duas decisões dele, a decisão aberta acumula a recompensa do time,
descontada por **passos do mundo** (inclusive enquanto ele está morto).

Uso, por ambiente:

    tank, step = info["acting_tank"], info["step"]      # antes do step
    buf.decide(tank, value, obs=obs, action=a, logp=logp, mask=...)
    obs, r, done, _, info = env.step(a)
    if info["step"] > step:
        buf.world(r, info["step"] - step)
    if done:
        buf.end_episode()
"""
from __future__ import annotations


class TankBuffer:
    def __init__(self, gamma: float):
        self.gamma = float(gamma)
        self.open: dict[int, dict] = {}      # tanque -> decisão em andamento
        self.closed: dict[int, list] = {}    # tanque -> transições completas

    def decide(self, tank: int, value: float, **data) -> None:
        if tank in self.open:                # fecha a decisão anterior
            tr = self.open.pop(tank)
            tr["next_value"] = float(value)
            self.closed.setdefault(tank, []).append(tr)
        self.open[tank] = dict(data, value=float(value), reward=0.0,
                               discount=1.0)

    def world(self, reward: float, ticks: int) -> None:
        for tr in self.open.values():
            tr["reward"] += tr["discount"] * float(reward)
            tr["discount"] *= self.gamma ** int(ticks)

    def end_episode(self) -> None:
        for tank, tr in self.open.items():
            tr["next_value"], tr["discount"] = 0.0, 0.0   # estado terminal
            self.closed.setdefault(tank, []).append(tr)
        self.open.clear()

    def pop(self, lam: float) -> list[dict]:
        """Calcula vantagem (GAE) e retorno das transições fechadas.

        As decisões ainda abertas ficam para o próximo lote; a última
        fechada de cada tanque usa o valor da aberta como bootstrap.
        """
        out = []
        for seq in self.closed.values():
            adv = 0.0
            for tr in reversed(seq):
                delta = (tr["reward"] + tr["discount"] * tr["next_value"]
                         - tr["value"])
                adv = delta + tr["discount"] * lam * adv
                tr["adv"], tr["ret"] = adv, adv + tr["value"]
            out += seq
        self.closed = {}
        return out
