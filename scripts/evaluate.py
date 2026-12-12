"""Final evaluation of trained policies against each other and the hand-written strategies.

    python scripts/evaluate.py --run selfplay_seed0 [--run selfplay_seed1 ...]

Three experiments, all on fixed, seeded test starts:

1. Certified starts (the evader holds a straight-line escape at t = 0), played
   out physically (no early stop): the analytic ``gap`` evader against every
   pursuer strategy, learned ones included. The theorem says 0 captures.
   The learned evader is also run here, to see whether it takes the escape.
2. Covered starts, every evader against every pursuer: capture, escape and
   timeout rates with 95 % Wilson intervals.
3. The same games broken down by the start's coverage margin and by the
   number of pursuers relative to the minimum that can close the circle.

Writes results/evaluation.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pursuit import env, geometry, model, rollout, selfplay, strategies  # noqa: E402
from pursuit.env import GameConfig, State  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, mid - half), min(1.0, mid + half)]


def summarise(res: rollout.Result, where: torch.Tensor | None = None) -> dict:
    o, d = res.outcome.cpu(), res.duration.cpu()
    if where is not None:
        o, d = o[where.cpu()], d[where.cpu()]
    n = int(o.numel())
    out = {"n": n}
    for name, code in (("capture", env.CAPTURE), ("escape", env.ESCAPE), ("timeout", env.TIMEOUT)):
        k = int((o == code).sum())
        out[name] = k / max(n, 1)
        out[f"{name}_ci"] = wilson(k, n)
    cap = o == env.CAPTURE
    out["mean_capture_time"] = float(d[cap].mean()) if bool(cap.any()) else None
    return out


def load(run: str, game: GameConfig, device="cpu"):
    ck = torch.load(ROOT / "models" / run / "final.pt", map_location="cpu")
    ev, pu = selfplay.new_policies(game)
    ev.load_state_dict(ck["evader"])
    pu.load_state_dict(ck["pursuers"])
    return ev.eval().to(device), pu.eval().to(device)


def subset(s: State, keep: torch.Tensor) -> State:
    return State(s.e[keep], s.p[keep], s.alpha[keep], s.mask[keep], s.t[keep])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--starts", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    dev = args.device
    game = GameConfig()
    out: dict = {"config": vars(game), "runs": args.run}

    # 1. certified starts, played out physically
    phys = GameConfig(certify_escape=False, covered_starts_only=False, escape_distance=4.0, t_max=20.0)
    s_all = env.sample_starts(phys, 3 * args.starts, generator=torch.Generator().manual_seed(2024))
    c, _ = geometry.coverage_margin(s_all.e, s_all.p, s_all.alpha, s_all.mask, phys.capture_radius)
    cert = subset(s_all, c < 0)
    cert = subset(cert, torch.arange(len(cert.t)) < args.starts).to(dev)
    pursuers = dict(strategies.PURSUERS)
    evaders = dict(strategies.EVADERS)
    for run in args.run:
        ev, pu = load(run, game, dev)
        pursuers[f"learned[{run}]"] = model.as_strategy(pu, "pursuers")
        evaders[f"learned[{run}]"] = model.as_strategy(ev, "evader")
    cert_rows = {}
    for pn, pf in pursuers.items():
        r = rollout.play(phys, cert, strategies.evader_gap, pf)
        cert_rows[f"gap vs {pn}"] = summarise(r)
        print(f"certified  gap vs {pn:28s} captures {int((r.outcome == env.CAPTURE).sum())} / {len(r.outcome)}", flush=True)
    for en in [k for k in evaders if k.startswith("learned")]:
        for pn in ["pure", "intercept", "weaklink"] + [k for k in pursuers if k.startswith("learned")]:
            r = rollout.play(phys, cert, evaders[en], pursuers[pn])
            row = summarise(r)
            row["certified_then_captured"] = row["capture"]  # every start here was certified
            cert_rows[f"{en} vs {pn}"] = row
            print(f"certified  {en} vs {pn:28s} escape {row['escape']:.3f}  capture {row['capture']:.3f}", flush=True)
    out["certified_starts"] = {"n": len(cert.t), "rows": cert_rows}

    # 2 and 3. covered starts, certificate ends the game
    cov = env.sample_starts(game, args.starts, generator=torch.Generator().manual_seed(4048))
    c0, _ = geometry.coverage_margin(cov.e, cov.p, cov.alpha, cov.mask, game.capture_radius)
    n_act = cov.mask.sum(1)
    n_min = torch.tensor([geometry.min_pursuers_to_cover(float(a)) for a in cov.alpha[:, 0]])
    margin_edges = [0.0, 0.05, 0.1, 0.2, 0.4, math.pi]
    matrix, by_margin, by_surplus = {}, {}, {}
    for en, ef in evaders.items():
        for pn, pf in pursuers.items():
            r = rollout.play(game, cov.to(dev), ef, pf)
            key = f"{en} vs {pn}"
            matrix[key] = summarise(r)
            by_margin[key] = [summarise(r, (c0 >= lo) & (c0 < hi)) | {"lo": lo, "hi": hi}
                              for lo, hi in zip(margin_edges[:-1], margin_edges[1:])]
            by_surplus[key] = [summarise(r, (n_act - n_min) == k) | {"surplus": k} for k in range(0, 6)]
            print(f"covered    {key:52s} capture {matrix[key]['capture']:.3f}  escape {matrix[key]['escape']:.3f}", flush=True)
    out["covered_starts"] = {"n": len(cov.t), "matrix": matrix, "by_margin": by_margin, "by_surplus": by_surplus,
                             "margin_quantiles": torch.quantile(c0, torch.tensor([0.1, 0.5, 0.9])).tolist()}
    path = ROOT / "results" / "evaluation.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
