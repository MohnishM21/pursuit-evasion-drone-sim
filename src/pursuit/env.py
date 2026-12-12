"""Batched simple-motion pursuit-evasion game in the plane.

One evader (speed 1) and 3 to 8 pursuers with speed ratio ``alpha < 1``. Every
agent moves at full speed and chooses only its heading each step. Capture is
checked continuously along each step, not only at the sample times, so a fast
pass between two frames still counts.

An episode ends when

* some pursuer comes within the capture radius (``outcome = CAPTURE``), or
* the evader holds a certified straight-line escape (see ``geometry``) and
  ``certify_escape`` is on (``outcome = ESCAPE``). From such a state the
  evader wins against every pursuer strategy, so the rest of the game is
  decided analytically. With ``certify_escape`` off, the evader must instead
  get ``escape_distance`` away from every pursuer while holding a certified
  escape, or
* the time limit is reached (``outcome = TIMEOUT``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from . import geometry

RUNNING, CAPTURE, ESCAPE, TIMEOUT = 0, 1, 2, 3


@dataclass
class GameConfig:
    n_min: int = 3
    n_max: int = 8
    alpha_min: float = 0.5
    alpha_max: float = 0.9
    capture_radius: float = 0.05
    dt: float = 0.05
    t_max: float = 20.0
    dist_min: float = 0.5
    dist_max: float = 1.5
    bearing_noise: float = 0.35  # std of each pursuer's bearing, as a fraction of the even spacing
    certify_escape: bool = True
    escape_distance: float = 4.0
    covered_starts_only: bool = True


@dataclass
class State:
    e: torch.Tensor  # (B, 2) evader position
    p: torch.Tensor  # (B, N, 2) pursuer positions
    alpha: torch.Tensor  # (B, N) speed ratios
    mask: torch.Tensor  # (B, N) active pursuers
    t: torch.Tensor  # (B,) time

    def clone(self) -> "State":
        return State(self.e.clone(), self.p.clone(), self.alpha.clone(), self.mask.clone(), self.t.clone())

    def to(self, device) -> "State":
        return State(self.e.to(device), self.p.to(device), self.alpha.to(device), self.mask.to(device), self.t.to(device))


def sample_starts(cfg: GameConfig, batch: int, generator: torch.Generator | None = None,
                  n: int | None = None, alpha: float | None = None, device="cpu") -> State:
    """Random starts: the evader at the origin, pursuers on a noisy ring around it.

    Even bearings plus noise give a mix of covered and uncovered starts; with
    ``covered_starts_only`` the uncovered ones are redrawn, because under the
    certificate they are already decided.
    """
    N = cfg.n_max
    out = None
    need = torch.ones(batch, dtype=torch.bool)
    for _ in range(50):
        k = int(need.sum())
        if k == 0:
            break
        s = _draw(cfg, k, N, generator, n, alpha)
        if cfg.covered_starts_only:
            c, _ = geometry.coverage_margin(s.e, s.p, s.alpha, s.mask, cfg.capture_radius)
            good = c >= 0
        else:
            good = torch.ones(k, dtype=torch.bool)
        if out is None:
            out = _draw(cfg, batch, N, generator, n, alpha)
        idx = torch.nonzero(need).squeeze(1)
        take = idx[good]
        for name in ("e", "p", "alpha", "mask", "t"):
            getattr(out, name)[take] = getattr(s, name)[good]
        need[take] = False
    if cfg.covered_starts_only and bool(need.any()):
        raise RuntimeError("could not draw covered starts; the pursuers are too few or too slow")
    return out.to(device)  # drawn on the CPU so a seeded generator gives the same starts on any device


def _draw(cfg: GameConfig, k: int, N: int, g: torch.Generator | None, n: int | None, alpha: float | None) -> State:
    if n is None:
        n_act = torch.randint(cfg.n_min, cfg.n_max + 1, (k,), generator=g)
    else:
        n_act = torch.full((k,), n)
    mask = torch.arange(N)[None, :] < n_act[:, None]
    if alpha is None:
        a = cfg.alpha_min + (cfg.alpha_max - cfg.alpha_min) * torch.rand(k, generator=g)
    else:
        a = torch.full((k,), alpha)
    spacing = 2 * math.pi / n_act.float()
    rot = 2 * math.pi * torch.rand(k, generator=g)
    theta = rot[:, None] + spacing[:, None] * (torch.arange(N)[None, :] + cfg.bearing_noise * torch.randn(k, N, generator=g))
    dist = cfg.dist_min + (cfg.dist_max - cfg.dist_min) * torch.rand(k, N, generator=g)
    p = torch.stack([dist * torch.cos(theta), dist * torch.sin(theta)], dim=-1)
    p = torch.where(mask[..., None], p, torch.zeros_like(p) + 50.0)  # park inactive pursuers far away
    return State(torch.zeros(k, 2), p, a[:, None].expand(k, N).clone(), mask, torch.zeros(k))


def segment_min_distance(rel0: torch.Tensor, rel_v: torch.Tensor, dt: float) -> torch.Tensor:
    """Minimum of |rel0 + rel_v * tau| over tau in [0, dt] (closed form)."""
    vv = (rel_v * rel_v).sum(-1)
    tau = torch.clamp(-(rel0 * rel_v).sum(-1) / torch.clamp(vv, min=1e-12), 0.0, dt)
    return torch.linalg.norm(rel0 + rel_v * tau[..., None], dim=-1)


def step(cfg: GameConfig, s: State, evader_heading: torch.Tensor, pursuer_heading: torch.Tensor) -> tuple[State, torch.Tensor]:
    """Advance every game by one step. Returns the new state and the outcome codes (B,)."""
    ve = torch.stack([torch.cos(evader_heading), torch.sin(evader_heading)], dim=-1)
    vp = s.alpha[..., None] * torch.stack([torch.cos(pursuer_heading), torch.sin(pursuer_heading)], dim=-1)
    rel0 = s.p - s.e[:, None, :]
    dmin = segment_min_distance(rel0, vp - ve[:, None, :], cfg.dt)
    captured = ((dmin <= cfg.capture_radius) & s.mask).any(dim=1)
    vp = torch.where(s.mask[..., None], vp, torch.zeros_like(vp))
    ns = State(s.e + cfg.dt * ve, s.p + cfg.dt * vp, s.alpha, s.mask, s.t + cfg.dt)
    out = torch.full_like(captured, RUNNING, dtype=torch.long)
    c, _ = geometry.coverage_margin(ns.e, ns.p, ns.alpha, ns.mask, cfg.capture_radius)
    free = c < 0
    if not cfg.certify_escape:
        far = (torch.linalg.norm(ns.p - ns.e[:, None, :], dim=-1) + (~ns.mask) * 1e9).min(dim=1).values
        free = free & (far >= cfg.escape_distance)
    out = torch.where(free, torch.full_like(out, ESCAPE), out)
    out = torch.where(captured, torch.full_like(out, CAPTURE), out)
    out = torch.where((out == RUNNING) & (ns.t >= cfg.t_max - 1e-9), torch.full_like(out, TIMEOUT), out)
    return ns, out


def replace(s: State, where: torch.Tensor, fresh: State) -> State:
    """Copy the games in ``fresh`` into ``s`` wherever ``where`` is set (auto-reset)."""
    w = where
    return State(
        torch.where(w[:, None], fresh.e, s.e),
        torch.where(w[:, None, None], fresh.p, s.p),
        torch.where(w[:, None], fresh.alpha, s.alpha),
        torch.where(w[:, None], fresh.mask, s.mask),
        torch.where(w, fresh.t, s.t),
    )
