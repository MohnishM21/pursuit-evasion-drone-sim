"""Policies for both sides, built to respect the game's symmetries.

The game is unchanged by rotating the plane and by relabelling pursuers, so the
networks are made rotation-equivariant and permutation-invariant by
construction instead of having to learn it:

* A *view* anchored at pursuer k describes every pursuer by its bearing offset
  counter-clockwise from k (as seen from the evader), its distance and its speed
  ratio, listed in counter-clockwise order starting with k itself. A view does
  not depend on the absolute orientation of the scene.
* A pursuer acts from the view anchored at itself and outputs a heading
  relative to the direction from itself to the evader, so rotating the scene
  rotates its action. The output layer starts at zero offset, so an untrained
  pursuer heads straight at the evader (pure pursuit) plus exploration noise;
  that is the only prior, and the network is free to move away from it.
* The evader scores every view (a logit and a direction relative to that
  view's anchor bearing) and moves along the softmax-weighted sum of those
  directions, rotated back to the world frame.

No geometric quantity from ``geometry`` (arcs, margins, gaps) is given to the
networks: they see positions and speeds only.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from . import geometry

FEATURES = 7


def views(e: torch.Tensor, p: torch.Tensor, alpha: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Counter-clockwise views anchored at every pursuer.

    Returns (features (B, N, N * FEATURES), anchor bearings (B, N)).
    """
    theta, dist = geometry.bearings(e, p)
    B, N = theta.shape
    off = torch.remainder(theta[:, None, :] - theta[:, :, None], 2 * math.pi)  # (B, anchor k, j)
    eye = torch.eye(N, dtype=torch.bool, device=e.device)[None]
    off = torch.where(eye, torch.zeros_like(off), off)
    off = torch.where(mask[:, None, :], off, torch.full_like(off, 10.0))  # inactive pursuers sort last
    off, order = off.sort(dim=-1)
    d = torch.gather(dist[:, None, :].expand(B, N, N), 2, order)
    a = torch.gather(alpha[:, None, :].expand(B, N, N), 2, order)
    valid = torch.gather(mask[:, None, :].expand(B, N, N), 2, order).float()
    feat = torch.stack([
        off / math.pi, torch.cos(off), torch.sin(off), d, torch.log(torch.clamp(d, min=1e-3)), a, valid,
    ], dim=-1) * valid[..., None]
    return feat.reshape(B, N, N * FEATURES), theta


def mlp(inp: int, out: int, hidden: int = 64) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out))


class PursuerPolicy(nn.Module):
    def __init__(self, n_max: int, hidden: int = 64, log_std: float = math.log(0.6)):
        super().__init__()
        self.actor = mlp(n_max * FEATURES, 2, hidden)
        self.critic = mlp(n_max * FEATURES, 1, hidden)
        self.log_std = nn.Parameter(torch.tensor(log_std))
        last = self.actor[-1]
        with torch.no_grad():  # output (1, 0): zero offset from the line of sight to the evader
            last.weight.mul_(0.01)
            last.bias.copy_(torch.tensor([1.0, 0.0]))

    def forward(self, e, p, alpha, mask):
        """Mean world heading (B, N) and value (B, N) for every pursuer."""
        feat, theta = views(e, p, alpha, mask)
        out = self.actor(feat)
        mean = theta + math.pi + torch.atan2(out[..., 1], out[..., 0])
        return mean, self.critic(feat).squeeze(-1)


class EvaderPolicy(nn.Module):
    def __init__(self, n_max: int, hidden: int = 64, log_std: float = math.log(0.6)):
        super().__init__()
        self.actor = mlp(n_max * FEATURES, 3, hidden)
        self.critic = mlp(n_max * FEATURES, 1, hidden)
        self.log_std = nn.Parameter(torch.tensor(log_std))

    def forward(self, e, p, alpha, mask):
        """Mean world heading (B,) and value (B,)."""
        feat, theta = views(e, p, alpha, mask)
        out = self.actor(feat)
        logit = torch.where(mask, out[..., 0], torch.full_like(out[..., 0], -1e9))
        w = torch.softmax(logit, dim=1)
        local = out[..., 1:3]
        c, s = torch.cos(theta), torch.sin(theta)
        world = torch.stack([c * local[..., 0] - s * local[..., 1], s * local[..., 0] + c * local[..., 1]], dim=-1)
        v = (w[..., None] * world).sum(dim=1)
        mean = torch.atan2(v[:, 1], v[:, 0])
        value = (self.critic(feat).squeeze(-1) * mask).sum(1) / mask.sum(1)
        return mean, value


def gaussian_logp(x: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    z = geometry.wrap(x - mean) / torch.exp(log_std)
    return -0.5 * z * z - log_std - 0.5 * math.log(2 * math.pi)


def as_strategy(policy: nn.Module, side: str, deterministic: bool = True, generator: torch.Generator | None = None):
    """Wrap a policy as a strategy for ``rollout.play``."""

    @torch.no_grad()
    def act(cfg, s, memory):
        mean, _ = policy(s.e, s.p, s.alpha, s.mask)
        if deterministic:
            return mean
        return mean + torch.exp(policy.log_std) * torch.randn(mean.shape, generator=generator)

    assert side in ("evader", "pursuers")
    return act
