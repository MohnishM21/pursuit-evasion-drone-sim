"""Exact escape geometry for a fast evader and slower pursuers (simple motion).

Setting: the evader moves at speed ``v_e``, pursuer ``i`` at ``v_i = alpha_i * v_e``
with ``alpha_i < 1``, both with unbounded turn rate, in the open plane. The
evader is captured when some pursuer comes within the capture radius ``r``.

Straight-run lemma
------------------
Let the evader run in a straight line along the unit vector ``u`` at full speed,
and let ``q = p_i - e`` (distance ``d > r``), with ``beta`` the angle between
``u`` and ``q``. Pursuer ``i`` can capture the evader somewhere on that ray if and
only if

    |beta| <= psi_i,   psi_i = arcsin(alpha_i) + arcsin(r / d).

Proof sketch. After the evader has travelled a distance ``s``, the pursuer can
be anywhere within ``alpha_i * s`` of ``p_i``, so it can be within ``r`` of the
evader iff ``|s u - q| <= alpha_i s + r`` for some ``s >= 0``. Minimising
``f(s) = |s u - q| - alpha_i s`` gives ``min f = d sin(|beta| - phi)`` with
``phi = arcsin(alpha_i)`` when ``|beta| - phi < pi/2``, and ``f(0) = d``
otherwise. So the ray is safe iff ``sin(|beta| - phi) > r / d``, that is
``|beta| > phi + arcsin(r / d)``. With ``r = 0`` this is the classical
Apollonius-circle tangent angle ``arcsin(alpha)``, independent of distance.

Consequence (escape certificate). Each pursuer blocks the closed arc of
directions ``[theta_i - psi_i, theta_i + psi_i]`` around its bearing
``theta_i``. If these arcs leave any direction uncovered, the evader escapes
against every possible pursuer strategy by running straight along it. If they
cover the whole circle, no straight-line escape exists; whether the pursuers
can then guarantee capture is a different question, which this module does not
answer.

Everything here is batched in PyTorch: ``e`` is (B, 2), ``p`` is (B, N, 2),
``alpha`` and ``mask`` are (B, N). Inactive pursuers (mask False) are ignored.
"""

from __future__ import annotations

import math

import torch

TWO_PI = 2.0 * math.pi
_NEG = -1e3  # tent height for inactive pursuers: always below every real tent


def wrap(a: torch.Tensor) -> torch.Tensor:
    """Wrap angles to [-pi, pi)."""
    return torch.remainder(a + math.pi, TWO_PI) - math.pi


def blocked_half_angle(dist: torch.Tensor, alpha: torch.Tensor, r: float) -> torch.Tensor:
    """Half-width of the arc of straight-run directions a pursuer can intercept.

    ``psi = arcsin(alpha) + arcsin(r / d)``, capped at pi. A pursuer already
    within the capture radius blocks every direction.
    """
    if torch.any(alpha >= 1.0):
        raise ValueError("the straight-run lemma needs every pursuer slower than the evader")
    ratio = torch.clamp(r / torch.clamp(dist, min=1e-12), max=1.0)
    psi = torch.asin(alpha) + torch.asin(ratio)
    return torch.where(dist <= r, torch.full_like(psi, math.pi), torch.clamp(psi, max=math.pi))


def bearings(e: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bearing (rad) and distance of every pursuer as seen from the evader."""
    q = p - e[:, None, :]
    return torch.atan2(q[..., 1], q[..., 0]), torch.linalg.norm(q, dim=-1)


def coverage_depth(x: torch.Tensor, theta: torch.Tensor, psi: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """g(x) = max_i (psi_i - |x - theta_i|), the depth of coverage at direction x.

    x is (B, K); theta, psi, mask are (B, N). Returns (B, K). Direction x is
    blocked by some pursuer iff g(x) >= 0.
    """
    dist = torch.abs(wrap(x[:, :, None] - theta[:, None, :]))
    tents = torch.where(mask[:, None, :], psi[:, None, :] - dist, torch.full_like(dist, _NEG))
    return tents.max(dim=-1).values


def coverage_margin(
    e: torch.Tensor, p: torch.Tensor, alpha: torch.Tensor, mask: torch.Tensor, r: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Signed coverage margin c = min over directions x of g(x), and the argmin.

    * ``c < 0``: some direction is uncovered, so the evader has a certified
      straight-line escape. ``-c`` is the angular clearance of the best escape
      direction, which is the returned direction (the centre of the widest gap).
    * ``c >= 0``: every direction is blocked; ``c`` is how far every arc could
      shrink while still covering the circle, and the returned direction is the
      weakest point of the cover.

    g is the upper envelope of tent functions on the circle, so its minimum
    lies where the descending side of one tent meets the ascending side of the
    next (or at a tent's own antipode). Those points are enumerated over all
    ordered pairs and g is evaluated exactly at each, so the result is exact.
    """
    theta, dist = bearings(e, p)
    psi = blocked_half_angle(dist, alpha, r)
    psi = torch.where(mask, psi, torch.full_like(psi, _NEG))
    B, N = theta.shape
    gap = torch.remainder(theta[:, None, :] - theta[:, :, None], TWO_PI)  # (B, i, j): ccw from i to j
    eye = torch.eye(N, dtype=torch.bool, device=theta.device)[None]
    gap = torch.where(eye, torch.full_like(gap, TWO_PI), gap)
    s = torch.clamp(0.5 * (gap + psi[:, :, None] - psi[:, None, :]), min=0.0)
    s = torch.minimum(s, gap)
    x = (theta[:, :, None] + s).reshape(B, N * N)
    g = coverage_depth(x, theta, psi, mask)
    pair_ok = (mask[:, :, None] & mask[:, None, :]).reshape(B, N * N)
    g = torch.where(pair_ok, g, torch.full_like(g, float("inf")))
    c, k = g.min(dim=1)
    best = wrap(torch.gather(x, 1, k[:, None]).squeeze(1))
    none = ~mask.any(dim=1)
    c = torch.where(none, torch.full_like(c, -math.pi), c)
    return c, best


def ray_capture_distance(
    e: torch.Tensor, u: torch.Tensor, p: torch.Tensor, alpha: torch.Tensor, mask: torch.Tensor, r: float
) -> torch.Tensor:
    """Earliest evader travel distance s at which some pursuer can intercept a straight run.

    Solves ``|s u - q| = alpha s + r`` for the smallest ``s >= 0`` per pursuer
    (``inf`` where the ray is safe) and returns the minimum over pursuers, (B,).
    """
    q = p - e[:, None, :]
    c = (q * u[:, None, :]).sum(-1)
    d2 = (q * q).sum(-1)
    # (s u - q)^2 = (alpha s + r)^2  ->  (1 - a^2) s^2 - 2 (c + a r) s + (d^2 - r^2) = 0
    a = 1.0 - alpha**2
    b = c + alpha * r
    disc = b * b - a * (d2 - r * r)
    root = (b - torch.sqrt(torch.clamp(disc, min=0.0))) / a
    ok = mask & (disc >= 0) & (root >= 0) & (b > 0)
    inside = d2 <= r * r
    s = torch.where(ok, root, torch.full_like(root, float("inf")))
    s = torch.where(inside & mask, torch.zeros_like(s), s)
    return s.min(dim=1).values


def intercept_point_heading(
    e: torch.Tensor, u: torch.Tensor, p: torch.Tensor, alpha: torch.Tensor, r: float, aim: str = "earliest"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Heading for each pursuer to a point where it can meet a straight run along u.

    ``aim="earliest"`` heads for the first point of the run the pursuer can
    reach (the constant-bearing intercept). ``aim="slack"`` heads for the point
    where it arrives with the most time to spare, so the capture is strict.
    Returns (heading (B, N), reachable (B, N)). Where the run cannot be
    intercepted the heading points at the evader's current position.
    """
    q = p - e[:, None, :]
    c = (q * u[:, None, :]).sum(-1)
    d2 = (q * q).sum(-1)
    a = 1.0 - alpha**2
    b = c + alpha * r
    disc = b * b - a * (d2 - r * r)
    root = (b - torch.sqrt(torch.clamp(disc, min=0.0))) / a
    if aim == "slack":
        root = b / a
    elif aim != "earliest":
        raise ValueError(aim)
    reach = (disc >= 0) & (root >= 0) & (b > 0)
    target = e[:, None, :] + torch.clamp(root, min=0.0)[..., None] * u[:, None, :]
    target = torch.where(reach[..., None], target, e[:, None, :].expand_as(p))
    v = target - p
    return torch.atan2(v[..., 1], v[..., 0]), reach


def min_pursuers_to_cover(alpha: float) -> int:
    """Fewest pursuers whose arcs can cover the circle when far away (r / d -> 0)."""
    return math.ceil(math.pi / math.asin(alpha) - 1e-12)
