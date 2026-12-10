"""Treino PPO, configurado por uma recipe YAML.

    python train.py --recipe recipes/ppo_cnn.yaml

O que entra (ver `plano_de_melhoria/`):

- 01 avaliação em seeds fixas, entropia/KL/variância explicada no log,
  `last.pt` e `best.pt`, CSVs em `run.log_dir`;
- 02 uma trajetória por tanque, gamma por passo do mundo;
- 03 crítico + GAE, vantagem normalizada no lote;
- 04 PPO com vários ambientes em lote e corte da razão;
- 05 entropia alta com redução linear, `target_kl`, saída inicial uniforme;
- 06 máscara de ações (no modelo, se `model.mask_actions`);
- 07 currículo de adversários.

O `train.py` (REINFORCE) continua igual, para comparar.
"""
from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import yaml

from models import N_ACTIONS, build_model
from models.base import MASKED
from rl import Curriculum, TankBuffer, evaluate, make_opponent, spec_name
from rl.rounds import play_round, round_members
from tankgrid import TankGridConfig
from tankgrid.env import TankGridEnv


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", required=True,
                        help="arquivo YAML em recipes/")
    return parser.parse_args(argv)


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


class CsvLog:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.file = None
        self.writer = None

    def write(self, row: dict) -> None:
        if self.writer is None:
            self.file = open(self.path, "w", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()

    def close(self) -> None:
        if self.file is not None:
            self.file.close()


def save_checkpoint(path: Path, net, model_cfg, recipe, config, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": net.state_dict(),
        "model_cfg": model_cfg,
        "recipe": recipe,
        "obs_shape": (41, 15, 15),
        "n_actions": N_ACTIONS,
        "algorithm": "ppo",
        "config": config.to_dict(),
        **extra,
    }, path)


def linear(start: float, end: float, frac: float) -> float:
    return start + (end - start) * min(1.0, max(0.0, frac))


def main(argv=None) -> None:
    args = parse_args(argv)
    with open(args.recipe, encoding="utf-8") as f:
        recipe = yaml.safe_load(f)
    run, envc, model_cfg = recipe["run"], recipe["env"], recipe["model"]
    optc, rl, roll = recipe["optim"], recipe["rl"], recipe["rollout"]
    ppo, curc, evc = recipe["ppo"], recipe["curriculum"], recipe["eval"]
    sched = recipe["schedule"]

    device = resolve_device(run["device"])
    torch.manual_seed(run["seed"])
    np.random.seed(run["seed"])
    if run.get("threads"):
        torch.set_num_threads(int(run["threads"]))
    out_dir, log_dir = Path(run["out_dir"]), Path(run["log_dir"])

    config = TankGridConfig(seed=run["seed"], max_steps=envc["max_steps"],
                            control="team", auto_upgrade=True, view_size=15)
    curriculum = Curriculum(curc["stages"], curc["promote_at"],
                            curc["keep_previous"], seed=run["seed"])
    n_envs = int(roll["n_envs"])
    envs = [TankGridEnv(config=config, opponent=make_opponent("idle", 0))
            for _ in range(n_envs)]
    if tuple(envs[0].observation_space.shape) != (41, 15, 15) or \
            int(envs[0].action_space.n) != N_ACTIONS:
        raise SystemExit("espaço inesperado: o torneio usa (41,15,15) e 81")

    net = build_model(model_cfg).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=optc["lr"], eps=1e-5)
    n_params = sum(p.numel() for p in net.parameters())
    gamma, lam = float(rl["gamma"]), float(rl["gae_lambda"])
    bufs = [TankBuffer(gamma) for _ in envs]

    next_seed = int(run["seed"]) * 10_000       # longe das seeds de avaliação
    stage_of = [""] * n_envs
    ep_return = [0.0] * n_envs
    states = [None] * n_envs

    def new_game(i):
        nonlocal next_seed
        spec = curriculum.sample()
        next_seed += 1
        envs[i].opponent = make_opponent(spec, next_seed + 1)
        stage_of[i] = spec_name(spec)
        ep_return[i] = 0.0
        return envs[i].reset(seed=next_seed)

    for i in range(n_envs):
        states[i] = new_game(i)

    print(f"recipe={args.recipe} modelo={model_cfg['name']} "
          f"parâmetros={n_params:,} device={device}")
    print(f"ambientes={n_envs} passos do mundo/ambiente={roll['rounds']} "
          f"(lote ~{n_envs * roll['rounds'] * 3} decisões) "
          f"ajustes={sched['updates']}")
    print(f"currículo: {[spec_name(s) for s in curriculum.stages]}")

    upd_log = CsvLog(log_dir / "updates.csv")
    eval_log = CsvLog(log_dir / "eval.csv")
    recent = deque(maxlen=int(sched.get("recent_games", 40)))
    best_key = None
    best_by = spec_name(evc.get("best_by", "heuristic"))
    decisions = 0
    games = 0
    update = 0
    started = time.time()

    def run_eval(update):
        nonlocal best_key
        specs = list(evc["opponents"])
        names = [spec_name(s) for s in specs]
        if spec_name(curriculum.current) not in names:
            specs.append(curriculum.current)
            names.append(spec_name(curriculum.current))
        res = evaluate(net, specs, int(evc["games"]), device,
                       max_steps=envc["max_steps"])
        for name in names:
            eval_log.write({"update": update, "decisions": decisions,
                            "minutes": round((time.time() - started) / 60, 2),
                            "stage": spec_name(curriculum.current),
                            "opponent": name, **res[name]})
        text = " | ".join(f"{n}: vit {r['win']:.0%} saldo {r['score_diff']:+.0f}"
                          for n, r in res.items())
        print(f"  [aval {update}] {text}")
        stage_now = spec_name(curriculum.current)
        if curriculum.update(res[stage_now]["win"]):
            print(f"  [currículo] {stage_now} -> "
                  f"{spec_name(curriculum.current)}")
        if best_by in res:
            key = (res[best_by]["win"], res[best_by]["score_diff"])
            if best_key is None or key > best_key:
                best_key = key
                save_checkpoint(out_dir / "best.pt", net, model_cfg, recipe,
                                config, update=update, decisions=decisions,
                                eval=res, stage=curriculum.index)
                print(f"  [best.pt] {best_by}: vit {key[0]:.0%} "
                      f"saldo {key[1]:+.0f}")
        return res

    try:
        if evc.get("at_start", True):
            run_eval(0)
        for update in range(1, int(sched["updates"]) + 1):
            frac = (update - 1) / max(1, int(sched["updates"]) - 1)
            ent_coef = linear(rl["entropy_coef"],
                              rl.get("entropy_coef_final", rl["entropy_coef"]),
                              frac)
            t0 = time.time()
            # ---------------- coleta ----------------
            net.eval()
            for _ in range(int(roll["rounds"])):
                # todos os tanques de todos os ambientes numa chamada só
                members = [round_members(env, *states[i])
                           for i, env in enumerate(envs)]
                x = torch.as_tensor(
                    np.stack([o for _, obs in members for o in obs]),
                    device=device)
                with torch.no_grad():
                    logits, values = net.policy_value(x)
                    dist = torch.distributions.Categorical(logits=logits)
                    acts = dist.sample()
                    logps = dist.log_prob(acts)
                acts, logps, values = acts.tolist(), logps.tolist(), \
                    values.tolist()
                decisions += len(acts)
                pos = 0
                for i, env in enumerate(envs):
                    tanks, obs_list = members[i]
                    step = states[i][1]["step"]
                    sl = slice(pos, pos + len(tanks))
                    pos += len(tanks)
                    for tank, o, a, lp, v in zip(tanks, obs_list, acts[sl],
                                                 logps[sl], values[sl]):
                        bufs[i].decide(tank, v, obs=o, action=a, logp=lp)
                    obs, info, r, done = play_round(
                        env, tanks, obs_list, acts[sl],
                        check=update == 1)
                    ep_return[i] += r
                    if info["step"] > step:
                        bufs[i].world(r, info["step"] - step)
                    if done:
                        bufs[i].end_episode()
                        games += 1
                        recent.append((stage_of[i], info["winner"] == 0,
                                       info["score"][0] - info["score"][1],
                                       ep_return[i]))
                        obs, info = new_game(i)
                    states[i] = (obs, info)
            t_collect = time.time() - t0

            # ---------------- ajuste ----------------
            net.train()
            data = [tr for b in bufs for tr in b.pop(lam)]
            obs_t = torch.as_tensor(np.stack([d["obs"] for d in data]),
                                    device=device)
            act_t = torch.tensor([d["action"] for d in data], device=device)
            # decisões abertas no lote anterior foram amostradas pela
            # política de antes do último ajuste: recalcula o logp de
            # todas com a política atual (nas novas o valor é o mesmo)
            with torch.no_grad():
                old_logp = torch.cat([
                    torch.distributions.Categorical(
                        logits=net.policy_value(obs_t[j:j + 2048])[0])
                    .log_prob(act_t[j:j + 2048])
                    for j in range(0, len(data), 2048)])
            adv = torch.tensor([d["adv"] for d in data], device=device,
                               dtype=torch.float32)
            ret = torch.tensor([d["ret"] for d in data], device=device,
                               dtype=torch.float32)
            old_v = torch.tensor([d["value"] for d in data], device=device,
                                 dtype=torch.float32)
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
            stats = {"pg": [], "vf": [], "ent": [], "ent_rel": [], "kl": [],
                     "clip": []}
            stop = False
            epochs_done = 0
            for epoch in range(int(ppo["epochs"])):
                for idx in torch.randperm(len(data), device=device).split(
                        int(ppo["minibatch"])):
                    logits, v = net.policy_value(obs_t[idx])
                    dist = torch.distributions.Categorical(logits=logits)
                    logp = dist.log_prob(act_t[idx])
                    log_ratio = logp - old_logp[idx]
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        kl = ((ratio - 1) - log_ratio).mean().item()
                    if ppo.get("target_kl") and kl > 1.5 * ppo["target_kl"]:
                        stop = True
                        break
                    a = adv_n[idx]
                    pg = -torch.min(ratio * a, ratio.clamp(
                        1 - ppo["clip"], 1 + ppo["clip"]) * a).mean()
                    vf = 0.5 * (v - ret[idx]).pow(2).mean()
                    ent = dist.entropy()
                    loss = pg + rl["value_coef"] * vf - ent_coef * ent.mean()
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),
                                                   optc["grad_clip"])
                    optimizer.step()
                    with torch.no_grad():
                        n_valid = (logits > MASKED / 2).sum(-1).clamp(min=2)
                        stats["pg"].append(pg.item())
                        stats["vf"].append(vf.item())
                        stats["ent"].append(ent.mean().item())
                        stats["ent_rel"].append(
                            (ent / n_valid.float().log()).mean().item())
                        stats["kl"].append(kl)
                        stats["clip"].append(
                            ((ratio - 1).abs() > ppo["clip"]).float()
                            .mean().item())
                if stop:
                    break
                epochs_done += 1
            ev = 1 - ((ret - old_v).var() / (ret.var() + 1e-8)).item()
            m = {k: (float(np.mean(v)) if v else float("nan"))
                 for k, v in stats.items()}
            dt = time.time() - t0

            # ---------------- log ----------------
            if recent:
                win_r = np.mean([g[1] for g in recent])
                diff_r = np.mean([g[2] for g in recent])
                ret_r = np.mean([g[3] for g in recent])
            else:
                win_r = diff_r = ret_r = float("nan")
            row = {"update": update, "decisions": decisions, "games": games,
                   "minutes": round((time.time() - started) / 60, 2),
                   "stage": spec_name(curriculum.current),
                   "train_win": round(float(win_r), 3),
                   "train_score_diff": round(float(diff_r), 1),
                   "train_return": round(float(ret_r), 3),
                   "entropy": round(m["ent"], 4),
                   "entropy_rel": round(m["ent_rel"], 4),
                   "kl": round(m["kl"], 5), "clipfrac": round(m["clip"], 4),
                   "value_loss": round(m["vf"], 5),
                   "policy_loss": round(m["pg"], 5),
                   "explained_var": round(ev, 4), "epochs": epochs_done,
                   "ent_coef": round(ent_coef, 5), "batch": len(data),
                   "sec_collect": round(t_collect, 2),
                   "sec_total": round(dt, 2)}
            upd_log.write(row)
            if sched.get("log_every", 1) and update % sched["log_every"] == 0:
                print(f"aj {update:4d} | dec {decisions / 1e6:6.3f}M "
                      f"| {row['stage']:>13} | vit{len(recent)} "
                      f"{win_r:4.0%} saldo {diff_r:+5.0f} ret {ret_r:+6.2f} "
                      f"| ent {m['ent']:.2f} ({m['ent_rel']:.0%}) "
                      f"kl {m['kl']:.4f} clip {m['clip']:.2f} "
                      f"ev {ev:+.2f} | {dt:4.1f}s")
            if m["ent_rel"] < 0.1:
                print("  AVISO: política quase determinística")

            if evc["every"] and update % evc["every"] == 0:
                run_eval(update)
                save_checkpoint(out_dir / "last.pt", net, model_cfg, recipe,
                                config, update=update, decisions=decisions,
                                stage=curriculum.index)
            if run.get("max_minutes") and \
                    (time.time() - started) / 60 >= run["max_minutes"]:
                print(f"limite de {run['max_minutes']:g} min atingido")
                break
    except KeyboardInterrupt:
        print("interrompido")
    finally:
        for env in envs:
            env.close()
        save_checkpoint(out_dir / "last.pt", net, model_cfg, recipe, config,
                        update=update, decisions=decisions,
                        stage=curriculum.index)
        upd_log.close()
        eval_log.close()

    print(f"tempo: {(time.time() - started) / 60:.1f} min | ajustes: {update} "
          f"| decisões: {decisions:,} | partidas: {games}")
    print(f"pesos: {out_dir / 'last.pt'} e {out_dir / 'best.pt'}")
    print(f"para assistir: python play.py --weights {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
