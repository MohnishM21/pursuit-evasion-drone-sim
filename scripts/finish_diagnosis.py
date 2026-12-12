"""What do learned evaders do after reaching a certified-escape position?

Plays certified starts in physical mode (no certificate, escape = 4 units clear)
against pure pursuit and tracks, over time, the distance to the nearest pursuer
and whether the position is still certified.

    python scripts/finish_diagnosis.py --run selfplay_seed0 --run selfplay_seed0_physical
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pursuit import env, geometry, model, rollout, strategies  # noqa: E402
from pursuit.env import GameConfig  # noqa: E402
from evaluate import load, subset  # noqa: E402

TIMES = [0.0, 1.0, 2.0, 4.0, 8.0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--starts", type=int, default=512)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    game = GameConfig()
    phys = GameConfig(certify_escape=False, covered_starts_only=False, escape_distance=4.0, t_max=20.0)
    s = env.sample_starts(phys, 6 * args.starts, generator=torch.Generator().manual_seed(2024))
    c, _ = geometry.coverage_margin(s.e, s.p, s.alpha, s.mask, phys.capture_radius)
    cert = subset(s, c < 0)
    cert = subset(cert, torch.arange(len(cert.t)) < args.starts)

    out = {"times": TIMES, "n": len(cert.t), "opponent": "pure", "runs": {}}
    for run in args.run:
        ev, _ = load(run, game)
        res = rollout.play(phys, cert, model.as_strategy(ev, "evader"), strategies.pursuer_pure, record=True)
        E, P = res.trajectory["e"], res.trajectory["p"]
        d = torch.linalg.norm(P - E[:, :, None, :], dim=-1) + (~cert.mask[:, None, :]) * 1e9
        nearest, certified = [], []
        for t in TIMES:
            k = min(int(round(t / phys.dt)), E.shape[1] - 1)
            nearest.append(float(d[:, k].min(-1).values.median()))
            ck, _ = geometry.coverage_margin(E[:, k], P[:, k], cert.alpha, cert.mask, phys.capture_radius)
            certified.append(float((ck < 0).float().mean()))
        counts = torch.bincount(res.outcome, minlength=4).tolist()
        out["runs"][run] = {"median_nearest_distance": nearest, "share_certified": certified,
                            "capture": counts[env.CAPTURE] / len(cert.t), "escape": counts[env.ESCAPE] / len(cert.t),
                            "timeout": counts[env.TIMEOUT] / len(cert.t)}
        print(run, json.dumps(out["runs"][run]))
    (ROOT / "results" / "finish_diagnosis.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
