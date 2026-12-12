"""Exploitability: train a fresh opponent against a frozen policy or a fixed strategy.

    python scripts/best_response.py --learner evader --opponent learned:selfplay_seed0
    python scripts/best_response.py --learner pursuers --opponent gap

A self-play solution is only as good as its worst case. Freezing one side and
training a new opponent from scratch against it (same PPO, same budget for
every target) measures how much that side can be exploited. The trained best
response is then evaluated deterministically on fixed covered starts.

Writes results/best_response/<learner>_vs_<opponent>.json and the model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pursuit import env, model, rollout, selfplay, strategies  # noqa: E402
from pursuit.env import GameConfig  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import load, summarise  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--learner", choices=["evader", "pursuers"], required=True)
    ap.add_argument("--opponent", required=True, help="a strategy name, or learned:<run>")
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    game = GameConfig()
    cfg = selfplay.PPOConfig(iterations=args.iterations, seed=args.seed, device=args.device)
    fresh_ev, fresh_pu = (m.to(args.device) for m in selfplay.new_policies(game))

    if args.opponent.startswith("learned:"):
        run = args.opponent.split(":", 1)[1]
        ev, pu = load(run, game, args.device)
        frozen = selfplay.Side("frozen", ev if args.learner == "pursuers" else pu, train=False)
        opp_strategy = model.as_strategy(frozen.policy, "evader" if args.learner == "pursuers" else "pursuers")
    else:
        table = strategies.EVADERS if args.learner == "pursuers" else strategies.PURSUERS
        frozen = selfplay.Side("frozen", strategy=table[args.opponent])
        opp_strategy = table[args.opponent]

    if args.learner == "evader":
        learner = selfplay.Side("evader", fresh_ev, lr=cfg.lr)
        ev_side, pu_side = learner, frozen
    else:
        learner = selfplay.Side("pursuers", fresh_pu, lr=cfg.lr)
        ev_side, pu_side = frozen, learner

    tag = f"{args.learner}_vs_{args.opponent.replace(':', '-')}"
    hist = selfplay.train(game, cfg, ev_side, pu_side, log=lambda r: print(
        f"it {r['iteration']:4d} capture {r['capture']:.3f} escape {r['escape']:.3f} {r['elapsed'] / 60:.1f} min", flush=True))

    starts = env.sample_starts(game, 4096, generator=torch.Generator().manual_seed(4048), device=args.device)
    br = model.as_strategy(learner.policy, args.learner)
    res = rollout.play(game, starts, br, opp_strategy) if args.learner == "evader" else rollout.play(game, starts, opp_strategy, br)
    summary = summarise(res)
    print(tag, {k: summary[k] for k in ("capture", "escape", "timeout")})
    out_dir = ROOT / "results" / "best_response"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{tag}.json").write_text(json.dumps({"learner": args.learner, "opponent": args.opponent,
                                                      "iterations": args.iterations, "seed": args.seed,
                                                      "result": summary, "history": hist}, indent=1))
    mdir = ROOT / "models" / "best_response"
    mdir.mkdir(parents=True, exist_ok=True)
    torch.save(learner.policy.state_dict(), mdir / f"{tag}.pt")


if __name__ == "__main__":
    main()
