"""Self-play PPO for both sides of the game, on the CPU.

Both teams learn at the same time from the same batched games. The pursuers
share one network (each pursuer is one sample) and a team reward; the game is
zero-sum, so the evader's reward is the negative of the pursuers'. Rewards are
terminal only: +1 to the winner, -1 to the loser, 0 to both on a timeout.
Discounting makes the pursuers prefer early captures and the evader late ones.

Either side can be frozen, which turns the same loop into best-response
training against a fixed opponent (used to measure exploitability), and
either side can be a hand-written strategy instead of a network.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from . import env
from .env import GameConfig, State
from .model import EvaderPolicy, PursuerPolicy, gaussian_logp


@dataclass
class PPOConfig:
    envs: int = 2048
    horizon: int = 64
    iterations: int = 400
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 3e-4
    clip: float = 0.2
    epochs: int = 3
    minibatch: int = 16384
    target_kl: float = 0.03  # stop an update early once the policy has moved this far
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 1.0
    seed: int = 0
    device: str = "cpu"


class Side:
    """One team: a network (trainable or frozen) or a fixed strategy."""

    def __init__(self, name: str, policy=None, strategy=None, train: bool = True, lr: float = 3e-4):
        assert (policy is None) != (strategy is None)
        self.name, self.policy, self.strategy = name, policy, strategy
        self.train = train and policy is not None
        self.opt = torch.optim.Adam(policy.parameters(), lr=lr) if self.train else None

    @torch.no_grad()
    def act(self, cfg: GameConfig, s: State, memory: dict):
        if self.policy is None:
            return self.strategy(cfg, s, memory), None, None
        mean, value = self.policy(s.e, s.p, s.alpha, s.mask)
        a = mean + torch.exp(self.policy.log_std) * torch.randn_like(mean)
        return a, gaussian_logp(a, mean, self.policy.log_std), value


def _gae(rew, done, val, last_val, gamma, lam):
    T = rew.shape[0]
    adv = torch.zeros_like(rew)
    nxt_adv = torch.zeros_like(last_val)
    nxt_val = last_val
    for t in reversed(range(T)):
        nonterm = 1.0 - done[t]
        delta = rew[t] + gamma * nxt_val * nonterm - val[t]
        nxt_adv = delta + gamma * lam * nonterm * nxt_adv
        adv[t] = nxt_adv
        nxt_val = val[t]
    return adv, adv + val


def _ppo_update(side: Side, cfg: PPOConfig, batch: dict, select: torch.Tensor | None) -> dict:
    """One PPO update. ``select`` masks valid samples (active pursuers)."""
    pol = side.policy
    e, p, alpha, mask = batch["e"], batch["p"], batch["alpha"], batch["mask"]
    act, logp0, adv, ret = batch["act"], batch["logp"], batch["adv"], batch["ret"]
    n = e.shape[0]
    stats = {"loss": 0.0, "kl": 0.0, "clipfrac": 0.0}
    rows = max(1, cfg.minibatch // (p.shape[1] if select is not None else 1))
    flat_adv = adv[select] if select is not None else adv
    a_mean, a_std = flat_adv.mean(), flat_adv.std() + 1e-8
    updates = 0
    for _ in range(cfg.epochs):
        epoch_kl, epoch_n = 0.0, 0
        perm = torch.randperm(n, device=e.device)
        for i in range(0, n, rows):
            idx = perm[i:i + rows]
            mean, value = pol(e[idx], p[idx], alpha[idx], mask[idx])
            logp = gaussian_logp(act[idx], mean, pol.log_std)
            ratio = torch.exp(logp - logp0[idx])
            A = (adv[idx] - a_mean) / a_std
            pg = -torch.min(ratio * A, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * A)
            vl = 0.5 * (value - ret[idx]) ** 2
            if select is not None:
                sel = select[idx].float()
                k = sel.sum().clamp(min=1)
                pg, vl = (pg * sel).sum() / k, (vl * sel).sum() / k
                kl = (((logp0[idx] - logp) * sel).sum() / k).item()
                cf = (((ratio - 1).abs() > cfg.clip).float() * sel).sum().item() / k.item()
            else:
                pg, vl = pg.mean(), vl.mean()
                kl = (logp0[idx] - logp).mean().item()
                cf = ((ratio - 1).abs() > cfg.clip).float().mean().item()
            ent = pol.log_std  # entropy of a Gaussian, up to a constant
            loss = pg + cfg.value_coef * vl - cfg.entropy_coef * ent
            side.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), cfg.max_grad_norm)
            side.opt.step()
            stats["loss"] += loss.item(); stats["kl"] += kl; stats["clipfrac"] += cf
            updates += 1
            epoch_kl += kl; epoch_n += 1
        if epoch_kl / max(epoch_n, 1) > cfg.target_kl:
            break
    return {k: v / max(updates, 1) for k, v in stats.items()} | {"std": float(torch.exp(pol.log_std.detach())), "updates": updates}


def train(game: GameConfig, cfg: PPOConfig, evader: Side, pursuers: Side, log=print, callback=None) -> list[dict]:
    """Run self-play (or best-response) training. Returns per-iteration statistics."""
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    s = env.sample_starts(game, cfg.envs, generator=gen, device=cfg.device)
    memory: dict = {}
    history = []
    t_start = time.time()
    B, N, T = cfg.envs, game.n_max, cfg.horizon
    for it in range(cfg.iterations):
        buf = {k: [] for k in ("e", "p", "alpha", "mask", "ea", "elp", "ev", "pa", "plp", "pv", "rew", "done")}
        outcomes = []
        for _ in range(T):
            ea, elp, ev = evader.act(game, s, memory)
            pa, plp, pv = pursuers.act(game, s, memory)
            for k, v in (("e", s.e), ("p", s.p), ("alpha", s.alpha), ("mask", s.mask), ("ea", ea), ("elp", elp),
                         ("ev", ev), ("pa", pa), ("plp", plp), ("pv", pv)):
                buf[k].append(v)
            ns, out = env.step(game, s, ea, pa)
            memory["evader_heading"] = ea
            r = (out == env.ESCAPE).float() - (out == env.CAPTURE).float()  # evader's reward
            done = out != env.RUNNING
            buf["rew"].append(r)
            buf["done"].append(done.float())
            outcomes.append(out[done])
            k = int(done.sum())
            if k:  # auto-reset finished games (ns shares alpha and mask with the buffer, so copy first)
                fresh = env.sample_starts(game, k, generator=gen, device=cfg.device)
                idx = torch.nonzero(done).squeeze(1)
                ns = ns.clone()
                ns.e[idx], ns.p[idx], ns.alpha[idx], ns.mask[idx], ns.t[idx] = fresh.e, fresh.p, fresh.alpha, fresh.mask, fresh.t
            s = ns
        outs = torch.cat(outcomes).cpu() if outcomes else torch.zeros(0, dtype=torch.long)
        n_games = max(int(outs.numel()), 1)
        row = {
            "iteration": it, "games": int(outs.numel()),
            "capture": float((outs == env.CAPTURE).sum()) / n_games,
            "escape": float((outs == env.ESCAPE).sum()) / n_games,
            "timeout": float((outs == env.TIMEOUT).sum()) / n_games,
        }
        stack = {k: torch.stack(v) for k, v in buf.items() if v[0] is not None}
        flat = lambda x: x.reshape(T * B, *x.shape[2:])  # noqa: E731
        with torch.no_grad():
            if evader.train:
                _, last_v = evader.policy(s.e, s.p, s.alpha, s.mask)
                adv, ret = _gae(stack["rew"], stack["done"], stack["ev"], last_v, cfg.gamma, cfg.lam)
            if pursuers.train:
                _, last_pv = pursuers.policy(s.e, s.p, s.alpha, s.mask)
                prew = -stack["rew"][..., None].expand(T, B, N)
                pdone = stack["done"][..., None].expand(T, B, N)
                padv, pret = _gae(prew, pdone, stack["pv"], last_pv, cfg.gamma, cfg.lam)
        common = {"e": flat(stack["e"]), "p": flat(stack["p"]), "alpha": flat(stack["alpha"]), "mask": flat(stack["mask"])}
        if evader.train:
            st = _ppo_update(evader, cfg, common | {"act": flat(stack["ea"]), "logp": flat(stack["elp"]),
                                                    "adv": flat(adv), "ret": flat(ret)}, None)
            row |= {f"evader_{k}": v for k, v in st.items()}
        if pursuers.train:
            st = _ppo_update(pursuers, cfg, common | {"act": flat(stack["pa"]), "logp": flat(stack["plp"]),
                                                      "adv": flat(padv), "ret": flat(pret)}, common["mask"])
            row |= {f"pursuer_{k}": v for k, v in st.items()}
        row["elapsed"] = time.time() - t_start
        history.append(row)
        log(row)
        if callback is not None:
            callback(it, row)
    return history


def new_policies(game: GameConfig, hidden: int = 64) -> tuple[EvaderPolicy, PursuerPolicy]:
    return EvaderPolicy(game.n_max, hidden), PursuerPolicy(game.n_max, hidden)
