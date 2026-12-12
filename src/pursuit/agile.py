"""The same game with drones that cannot change velocity instantly.

The escape certificate assumes simple motion: every agent can point its full
speed in any direction at any instant. Real multirotors are limited by how far
they can tilt, so their acceleration is bounded. Here every agent (same
airframe on both sides, different top speeds) changes its velocity by at most
``a_max * dt`` per step toward the commanded heading at full speed, starting
from rest.

The single parameter is the *acceleration length* ``ell = v_e^2 / a_max`` in
the game's distance units (the evader's top speed is 1): roughly the distance
the evader covers while getting up to speed. ``ell = 0`` is the simple-motion
game. For scale, a drone with a 5 m/s top speed and 10 m/s^2 of usable
acceleration has ``ell = 2.5 m``; with pursuers starting 5 to 15 m away
(0.5 to 1.5 units of 10 m) that is ``ell = 0.25``.

Strategies and learned policies are unchanged: they see positions only and
output headings, which become velocity commands.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import env, geometry, rollout
from .env import GameConfig, State


@dataclass
class AgileState:
    s: State
    ve: torch.Tensor  # (B, 2)
    vp: torch.Tensor  # (B, N, 2)


def _track(v: torch.Tensor, v_des: torch.Tensor, dv_max: float) -> torch.Tensor:
    dv = v_des - v
    n = torch.linalg.norm(dv, dim=-1, keepdim=True)
    return v + dv * torch.clamp(dv_max / torch.clamp(n, min=1e-12), max=1.0)


def step(cfg: GameConfig, ell: float, st: AgileState, he: torch.Tensor, hp: torch.Tensor) -> tuple[AgileState, torch.Tensor]:
    s = st.s
    dv_max = float("inf") if ell <= 0 else cfg.dt / ell  # a_max * dt with a_max = 1 / ell
    ve_des = torch.stack([torch.cos(he), torch.sin(he)], dim=-1)
    vp_des = s.alpha[..., None] * torch.stack([torch.cos(hp), torch.sin(hp)], dim=-1)
    ve = _track(st.ve, ve_des, dv_max)
    vp = _track(st.vp, vp_des, dv_max)
    vp = torch.where(s.mask[..., None], vp, torch.zeros_like(vp))
    # trapezoidal position update; relative motion is linear within the step at the mean velocities
    ve_m, vp_m = (ve, vp) if ell <= 0 else (0.5 * (st.ve + ve), 0.5 * (st.vp + vp))
    dmin = env.segment_min_distance(s.p - s.e[:, None, :], vp_m - ve_m[:, None, :], cfg.dt)
    captured = ((dmin <= cfg.capture_radius) & s.mask).any(dim=1)
    ns = State(s.e + cfg.dt * ve_m, s.p + cfg.dt * vp_m, s.alpha, s.mask, s.t + cfg.dt)
    out = torch.full_like(captured, env.RUNNING, dtype=torch.long)
    c, _ = geometry.coverage_margin(ns.e, ns.p, ns.alpha, ns.mask, cfg.capture_radius)
    free = c < 0
    if not cfg.certify_escape:
        far = (torch.linalg.norm(ns.p - ns.e[:, None, :], dim=-1) + (~ns.mask) * 1e9).min(dim=1).values
        free = free & (far >= cfg.escape_distance)
    out = torch.where(free, torch.full_like(out, env.ESCAPE), out)
    out = torch.where(captured, torch.full_like(out, env.CAPTURE), out)
    out = torch.where((out == env.RUNNING) & (ns.t >= cfg.t_max - 1e-9), torch.full_like(out, env.TIMEOUT), out)
    return AgileState(ns, ve, vp), out


@torch.no_grad()
def play(cfg: GameConfig, ell: float, start: State, evader, pursuers, record: bool = False) -> rollout.Result:
    """Like ``rollout.play`` but with bounded acceleration, all agents starting from rest."""
    st = AgileState(start.clone(), torch.zeros_like(start.e), torch.zeros_like(start.p))
    B = start.e.shape[0]
    outcome = torch.zeros(B, dtype=torch.long, device=start.e.device)
    duration = torch.zeros(B, device=start.e.device)
    c0, _ = geometry.coverage_margin(start.e, start.p, start.alpha, start.mask, cfg.capture_radius)
    ever = c0 < 0
    memory: dict = {}
    traj = {"e": [start.e.clone()], "p": [start.p.clone()]} if record else None
    for _ in range(int(round(cfg.t_max / cfg.dt))):
        live = outcome == env.RUNNING
        if not bool(live.any()):
            break
        he = evader(cfg, st.s, memory)
        hp = pursuers(cfg, st.s, memory)
        nst, out = step(cfg, ell, st, he, hp)
        memory["evader_heading"] = he
        c, _ = geometry.coverage_margin(nst.s.e, nst.s.p, nst.s.alpha, nst.s.mask, cfg.capture_radius)
        ever = ever | (live & (c < 0) & (out != env.CAPTURE))
        keep = lambda new, old: torch.where(live.view(-1, *([1] * (new.dim() - 1))), new, old)  # noqa: E731
        st = AgileState(
            State(keep(nst.s.e, st.s.e), keep(nst.s.p, st.s.p), st.s.alpha, st.s.mask, keep(nst.s.t, st.s.t)),
            keep(nst.ve, st.ve), keep(nst.vp, st.vp),
        )
        newly = live & (out != env.RUNNING)
        outcome = torch.where(newly, out, outcome)
        duration = torch.where(newly, nst.s.t, duration)
        if record:
            traj["e"].append(st.s.e.clone())
            traj["p"].append(st.s.p.clone())
    still = outcome == env.RUNNING
    outcome = torch.where(still, torch.full_like(outcome, env.TIMEOUT), outcome)
    duration = torch.where(still, st.s.t, duration)
    if record:
        traj = {k: torch.stack(v, dim=1) for k, v in traj.items()}
    return rollout.Result(outcome, duration, c0, ever, traj)
