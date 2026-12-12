import math

import numpy as np
import pytest
import torch

from pursuit import env, geometry, rollout, strategies
from pursuit.env import GameConfig, State


def _random_pairs(n, seed):
    rng = np.random.default_rng(seed)
    d = rng.uniform(0.2, 3.0, n)
    alpha = rng.uniform(0.1, 0.95, n)
    r = rng.uniform(0.0, 0.15, n)
    beta = rng.uniform(-math.pi, math.pi, n)
    return d, alpha, r, beta


def test_blocked_half_angle_matches_brute_force():
    d, alpha, r, beta = _random_pairs(4000, 0)
    psi = geometry.blocked_half_angle(torch.tensor(d), torch.tensor(alpha), torch.tensor(r)).numpy()
    s = np.linspace(0.0, 60.0, 200_001)
    checked = 0
    for i in range(len(d)):
        if abs(abs(beta[i]) - psi[i]) < 2e-3:
            continue  # too close to the boundary for a grid search to decide
        q = d[i] * np.array([math.cos(beta[i]), math.sin(beta[i])])  # u = (1, 0)
        gap = np.sqrt((s - q[0]) ** 2 + q[1] ** 2) - alpha[i] * s
        caught = gap.min() <= r[i]
        assert caught == (abs(beta[i]) <= psi[i]), (d[i], alpha[i], r[i], beta[i])
        checked += 1
    assert checked > 3900


def test_half_angle_is_apollonius_tangent_without_capture_radius():
    # Apollonius circle of the pursuer's dominance region: centre q / (1 - a^2), radius a d / (1 - a^2)
    for a in (0.3, 0.6, 0.9):
        for d in (0.5, 2.0, 7.0):
            centre, radius = d / (1 - a * a), a * d / (1 - a * a)
            got = geometry.blocked_half_angle(torch.tensor([d], dtype=torch.float64), torch.tensor([a], dtype=torch.float64), 0.0).item()
            assert got == pytest.approx(math.asin(radius / centre), abs=1e-12)


def _random_states(cfg, batch, seed):
    g = torch.Generator().manual_seed(seed)
    return env.sample_starts(cfg, batch, generator=g)


def test_coverage_margin_matches_dense_sampling():
    cfg = GameConfig(covered_starts_only=False, capture_radius=0.05)
    s = _random_states(cfg, 3000, 1)
    s.e = s.e + 0.3 * torch.randn(s.e.shape, generator=torch.Generator().manual_seed(2))
    c, best = geometry.coverage_margin(s.e, s.p, s.alpha, s.mask, cfg.capture_radius)
    theta, dist = geometry.bearings(s.e, s.p)
    psi = geometry.blocked_half_angle(dist, s.alpha, cfg.capture_radius)
    K = 20_000
    x = torch.linspace(-math.pi, math.pi, K + 1)[:-1].expand(len(c), K)
    g = geometry.coverage_depth(x, theta, psi, s.mask)
    dense = g.min(dim=1).values
    assert torch.all(dense >= c - 1e-5)  # c is a true minimum (float32), never above the envelope
    assert torch.all(dense - c <= 2 * math.pi / K + 1e-5)  # and the grid gets within one cell of it
    at_best = geometry.coverage_depth(best[:, None], theta, psi, s.mask).squeeze(1)
    assert torch.allclose(at_best, c, atol=1e-5)
    assert 0.2 < float((c < 0).float().mean()) < 0.9  # the start distribution mixes both cases


def test_ray_capture_agrees_with_cover():
    cfg = GameConfig(covered_starts_only=False)
    s = _random_states(cfg, 2000, 3)
    c, best = geometry.coverage_margin(s.e, s.p, s.alpha, s.mask, cfg.capture_radius)
    u = torch.stack([torch.cos(best), torch.sin(best)], dim=-1)
    sc = geometry.ray_capture_distance(s.e, u, s.p, s.alpha, s.mask, cfg.capture_radius)
    free, covered = c < -1e-6, c > 1e-6
    assert torch.all(torch.isinf(sc[free]))
    assert torch.all(torch.isfinite(sc[covered]))
    # in a covered state every direction, not only the weakest, can be intercepted
    for k in range(16):
        h = torch.full_like(c, 2 * math.pi * k / 16)
        uk = torch.stack([torch.cos(h), torch.sin(h)], dim=-1)
        sk = geometry.ray_capture_distance(s.e, uk, s.p, s.alpha, s.mask, cfg.capture_radius)
        assert torch.all(torch.isfinite(sk[covered]))


def test_min_pursuers_to_cover():
    assert [geometry.min_pursuers_to_cover(a) for a in (0.5, 0.6, 0.7, 0.8, 0.9)] == [6, 5, 5, 4, 3]
    cfg = GameConfig(covered_starts_only=False, n_min=4, n_max=4, alpha_min=0.6, alpha_max=0.6)
    s = _random_states(cfg, 5000, 4)
    c, _ = geometry.coverage_margin(s.e, s.p, s.alpha, s.mask, cfg.capture_radius)
    assert torch.all(c < 0)  # four pursuers at speed 0.6 can never close the circle from d >= 0.5


def _straight(heading):
    return lambda cfg, s, memory: heading


def _oracle(heading, aim):
    u = torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1)

    def pursue(cfg, s, memory):
        h, reach = geometry.intercept_point_heading(s.e, u, s.p, s.alpha, cfg.capture_radius, aim=aim)
        return torch.where(reach, h, strategies.pursuer_pure(cfg, s, memory))

    return pursue


def _random_pursuers(seed):
    g = torch.Generator().manual_seed(seed)
    return lambda cfg, s, memory: 2 * math.pi * torch.rand(s.alpha.shape, generator=g)


def test_certified_escape_is_never_caught():
    """The theorem, in simulation: a straight run along an uncovered direction beats every pursuer."""
    cfg = GameConfig(covered_starts_only=False, certify_escape=False, escape_distance=1e9, t_max=6.0)
    s = _random_states(cfg, 4000, 5)
    c, best = geometry.coverage_margin(s.e, s.p, s.alpha, s.mask, cfg.capture_radius)
    keep = c < 0
    s = State(s.e[keep], s.p[keep], s.alpha[keep], s.mask[keep], s.t[keep])
    best = best[keep]
    assert len(best) > 1000
    pursuers = dict(strategies.PURSUERS)
    pursuers["oracle_earliest"] = _oracle(best, "earliest")
    pursuers["oracle_slack"] = _oracle(best, "slack")
    pursuers["random"] = _random_pursuers(6)
    for name, p in pursuers.items():
        res = rollout.play(cfg, s, _straight(best), p)
        assert int((res.outcome == env.CAPTURE).sum()) == 0, name


def test_covered_straight_run_is_caught():
    """Conversely, from a covered state an informed pursuer team intercepts any straight run."""
    # with alpha near 1 the max-slack intercept point lies far down the run, hence the long limit
    cfg = GameConfig(covered_starts_only=True, certify_escape=False, escape_distance=1e9, t_max=40.0)
    s = _random_states(cfg, 2000, 7)
    c, _ = geometry.coverage_margin(s.e, s.p, s.alpha, s.mask, cfg.capture_radius)
    assert torch.all(c >= 0)
    heading = 2 * math.pi * torch.rand(len(c), generator=torch.Generator().manual_seed(8))
    res = rollout.play(cfg, s, _straight(heading), _oracle(heading, "slack"))
    assert bool(torch.all(res.outcome == env.CAPTURE))


def test_capture_is_checked_between_samples():
    cfg = GameConfig(capture_radius=0.01, dt=0.5)
    s = State(torch.zeros(1, 2), torch.tensor([[[0.3, 0.0]]]), torch.tensor([[0.9]]), torch.tensor([[True]]), torch.zeros(1))
    # evader runs right, pursuer runs left: they pass each other inside one step
    _, out = env.step(cfg, s, torch.tensor([0.0]), torch.tensor([[math.pi]]))
    assert int(out[0]) == env.CAPTURE


def test_covered_starts_only_draws_covered_starts():
    cfg = GameConfig()
    s = _random_states(cfg, 1000, 9)
    c, _ = geometry.coverage_margin(s.e, s.p, s.alpha, s.mask, cfg.capture_radius)
    assert torch.all(c >= 0)
