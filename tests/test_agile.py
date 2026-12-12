import torch

from pursuit import agile, env, rollout, strategies
from pursuit.env import GameConfig


def _starts(cfg, n, seed):
    return env.sample_starts(cfg, n, generator=torch.Generator().manual_seed(seed))


def test_zero_acceleration_length_is_the_simple_motion_game():
    cfg = GameConfig()
    s = _starts(cfg, 400, 0)
    for pn in ("pure", "intercept", "weaklink"):
        a = rollout.play(cfg, s, strategies.evader_gap, strategies.PURSUERS[pn])
        b = agile.play(cfg, 0.0, s, strategies.evader_gap, strategies.PURSUERS[pn])
        assert torch.equal(a.outcome, b.outcome), pn
        assert torch.allclose(a.duration, b.duration)


def test_acceleration_is_bounded_and_speed_never_exceeds_the_limit():
    cfg = GameConfig()
    s = _starts(cfg, 64, 1)
    st = agile.AgileState(s.clone(), torch.zeros_like(s.e), torch.zeros_like(s.p))
    ell = 0.5
    for k in range(40):
        he = torch.full((64,), 0.3 * k)  # keep turning
        hp = torch.full((64, cfg.n_max), -0.2 * k)
        nst, _ = agile.step(cfg, ell, st, he, hp)
        assert torch.all(torch.linalg.norm(nst.ve - st.ve, dim=-1) <= cfg.dt / ell + 1e-6)
        assert torch.all(torch.linalg.norm(nst.ve, dim=-1) <= 1.0 + 1e-6)
        assert torch.all(torch.linalg.norm(nst.vp, dim=-1) <= s.alpha + 1e-6)
        st = nst
