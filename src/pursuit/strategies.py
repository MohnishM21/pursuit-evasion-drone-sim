"""Hand-written strategies for both sides.

Every strategy maps (config, state, memory) to headings. ``memory`` carries the
evader's heading from the previous step, the only thing a pursuer can know
about the evader's intent in a simultaneous-move game.

Evaders
  gap       Run toward the minimiser of the coverage depth (``geometry``). When
            an uncovered direction exists this is the certified escape, so the
            strategy is optimal there; when the circle is covered it heads for
            the weakest point of the cover, which is a heuristic.
  away      Run directly away from the nearest pursuer.

Pursuers
  pure      Pure pursuit: head at the evader.
  intercept Constant bearing: head for the earliest point where the evader's
            last heading, held straight, can be intercepted; pure pursuit when
            it cannot.
  weaklink  Heuristic encirclement. The two pursuers whose arcs meet at the
            weakest point of the cover move along the gradient that deepens
            the cover there (computed after the evader's predicted step toward
            that point); the others close in by pure pursuit.

Only ``gap`` has a guarantee, and only from uncovered states.
"""

from __future__ import annotations

from typing import Callable

import torch

from . import geometry
from .env import GameConfig, State

Strategy = Callable[[GameConfig, State, dict], torch.Tensor]


def _toward(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    v = dst - src
    return torch.atan2(v[..., 1], v[..., 0])


def evader_gap(cfg: GameConfig, s: State, memory: dict) -> torch.Tensor:
    _, best = geometry.coverage_margin(s.e, s.p, s.alpha, s.mask, cfg.capture_radius)
    return best


def evader_away(cfg: GameConfig, s: State, memory: dict) -> torch.Tensor:
    d = torch.linalg.norm(s.p - s.e[:, None, :], dim=-1) + (~s.mask) * 1e9
    k = d.argmin(dim=1)
    near = s.p[torch.arange(len(k), device=k.device), k]
    return _toward(near, s.e)


def pursuer_pure(cfg: GameConfig, s: State, memory: dict) -> torch.Tensor:
    return _toward(s.p, s.e[:, None, :].expand_as(s.p))


def pursuer_intercept(cfg: GameConfig, s: State, memory: dict) -> torch.Tensor:
    h = memory.get("evader_heading")
    if h is None:
        return pursuer_pure(cfg, s, memory)
    u = torch.stack([torch.cos(h), torch.sin(h)], dim=-1)
    heading, reach = geometry.intercept_point_heading(s.e, u, s.p, s.alpha, cfg.capture_radius)
    return torch.where(reach, heading, pursuer_pure(cfg, s, memory))


def pursuer_weaklink(cfg: GameConfig, s: State, memory: dict) -> torch.Tensor:
    with torch.no_grad():
        _, weak = geometry.coverage_margin(s.e, s.p, s.alpha, s.mask, cfg.capture_radius)
        e_next = s.e + cfg.dt * torch.stack([torch.cos(weak), torch.sin(weak)], dim=-1)
    p = s.p.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        c, _ = geometry.coverage_margin(e_next, p, s.alpha, s.mask, cfg.capture_radius)
        (grad,) = torch.autograd.grad(c.sum(), p)
    gnorm = torch.linalg.norm(grad, dim=-1)
    climb = torch.atan2(grad[..., 1], grad[..., 0])
    return torch.where(gnorm > 1e-9, climb, pursuer_pure(cfg, s, memory))


EVADERS: dict[str, Strategy] = {"gap": evader_gap, "away": evader_away}
PURSUERS: dict[str, Strategy] = {"pure": pursuer_pure, "intercept": pursuer_intercept, "weaklink": pursuer_weaklink}
