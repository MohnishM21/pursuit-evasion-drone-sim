"""How much agility does the escape certificate need?

    python scripts/agility.py --run selfplay_seed0

Replays the game with bounded acceleration (``pursuit.agile``) over a sweep of
acceleration lengths ``ell = v_e^2 / a_max``, every agent starting from rest:

* certified starts, played out physically: the analytic ``gap`` evader against
  the strongest pursuers. At ``ell = 0`` the theorem guarantees zero captures;
  the sweep shows where that guarantee stops holding in practice.
* covered starts with the certificate ending the game: the learned policies
  (trained without any acceleration limit) against each other and against the
  hand-written strategies, to see how a policy learned for simple motion
  transfers to drones that must accelerate.

Writes results/agility.json.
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

from pursuit import agile, env, geometry, model, strategies  # noqa: E402
from pursuit.env import GameConfig  # noqa: E402
from evaluate import load, subset, summarise  # noqa: E402

ELLS = [0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--starts", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    game = GameConfig()
    ev, pu = load(args.run, game, args.device)
    learned_ev, learned_pu = model.as_strategy(ev, "evader"), model.as_strategy(pu, "pursuers")

    phys = GameConfig(certify_escape=False, covered_starts_only=False, escape_distance=4.0, t_max=20.0)
    s_all = env.sample_starts(phys, 3 * args.starts, generator=torch.Generator().manual_seed(2024))
    c, _ = geometry.coverage_margin(s_all.e, s_all.p, s_all.alpha, s_all.mask, phys.capture_radius)
    cert = subset(s_all, c < 0)
    cert = subset(cert, torch.arange(len(cert.t)) < args.starts).to(args.device)
    cov = env.sample_starts(game, args.starts, generator=torch.Generator().manual_seed(4048), device=args.device)

    out = {"ells": ELLS, "run": args.run, "certified": {}, "covered": {}, "n_certified": len(cert.t), "n_covered": len(cov.t)}
    cert_pursuers = {"intercept": strategies.pursuer_intercept, "weaklink": strategies.pursuer_weaklink, "learned": learned_pu}
    for name, pf in cert_pursuers.items():
        out["certified"][f"gap vs {name}"] = []
        for ell in ELLS:
            r = agile.play(phys, ell, cert, strategies.evader_gap, pf)
            out["certified"][f"gap vs {name}"].append(summarise(r))
            print(f"certified  ell {ell:5.3f}  gap vs {name:9s}  capture {out['certified'][f'gap vs {name}'][-1]['capture']:.3f}", flush=True)
    pairs = {
        "learned vs learned": (learned_ev, learned_pu),
        "gap vs learned": (strategies.evader_gap, learned_pu),
        "learned vs intercept": (learned_ev, strategies.pursuer_intercept),
        "gap vs intercept": (strategies.evader_gap, strategies.pursuer_intercept),
    }
    for name, (ef, pf) in pairs.items():
        out["covered"][name] = []
        for ell in ELLS:
            r = agile.play(game, ell, cov, ef, pf)
            out["covered"][name].append(summarise(r))
            print(f"covered    ell {ell:5.3f}  {name:22s}  capture {out['covered'][name][-1]['capture']:.3f}", flush=True)
    path = ROOT / "results" / "agility.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
