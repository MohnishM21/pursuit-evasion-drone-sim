"""Play batches of games to the end and record what happened."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import env, geometry
from .env import GameConfig, State


@dataclass
class Result:
    outcome: torch.Tensor  # (B,) CAPTURE / ESCAPE / TIMEOUT
    duration: torch.Tensor  # (B,) seconds
    start_margin: torch.Tensor  # (B,) coverage margin at the start (rad); < 0 means certified escape
    ever_certified: torch.Tensor  # (B,) the evader held a certified escape at some step
    trajectory: dict | None = None

    def rates(self, where: torch.Tensor | None = None) -> dict[str, float]:
        o = self.outcome if where is None else self.outcome[where]
        n = max(int(o.numel()), 1)
        return {
            "n": int(o.numel()),
            "capture": float((o == env.CAPTURE).sum()) / n,
            "escape": float((o == env.ESCAPE).sum()) / n,
            "timeout": float((o == env.TIMEOUT).sum()) / n,
        }


@torch.no_grad()
def play(cfg: GameConfig, start: State, evader, pursuers, record: bool = False) -> Result:
    """Run every game in ``start`` until it ends.

    ``evader`` and ``pursuers`` are strategies: callables (cfg, state, memory)
    returning headings. Finished games are frozen in place.
    """
    s = start.clone()
    B = s.e.shape[0]
    outcome = torch.zeros(B, dtype=torch.long, device=s.e.device)
    duration = torch.zeros(B, device=s.e.device)
    c0, _ = geometry.coverage_margin(s.e, s.p, s.alpha, s.mask, cfg.capture_radius)
    ever = c0 < 0
    memory: dict = {}
    traj = {"e": [s.e.clone()], "p": [s.p.clone()]} if record else None
    steps = int(round(cfg.t_max / cfg.dt))
    for _ in range(steps):
        live = outcome == env.RUNNING
        if not bool(live.any()):
            break
        he = evader(cfg, s, memory)
        hp = pursuers(cfg, s, memory)
        ns, out = env.step(cfg, s, he, hp)
        memory["evader_heading"] = he
        c, _ = geometry.coverage_margin(ns.e, ns.p, ns.alpha, ns.mask, cfg.capture_radius)
        ever = ever | (live & (c < 0) & (out != env.CAPTURE))
        s = State(
            torch.where(live[:, None], ns.e, s.e),
            torch.where(live[:, None, None], ns.p, s.p),
            s.alpha, s.mask,
            torch.where(live, ns.t, s.t),
        )
        newly = live & (out != env.RUNNING)
        outcome = torch.where(newly, out, outcome)
        duration = torch.where(newly, ns.t, duration)
        if record:
            traj["e"].append(s.e.clone())
            traj["p"].append(s.p.clone())
    still = outcome == env.RUNNING
    outcome = torch.where(still, torch.full_like(outcome, env.TIMEOUT), outcome)
    duration = torch.where(still, s.t, duration)
    if record:
        traj = {k: torch.stack(v, dim=1) for k, v in traj.items()}
    return Result(outcome, duration, c0, ever, traj)
