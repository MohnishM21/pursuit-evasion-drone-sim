"""Train both sides by self-play PPO, evaluating against hand-written strategies as it goes.

    python scripts/train_selfplay.py --iterations 600 --seed 0

Writes models/<name>/it<k>.pt checkpoints, models/<name>/final.pt and
results/training/<name>.jsonl (one line per iteration, plus evaluation rows).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pursuit import env, model, rollout, selfplay, strategies  # noqa: E402
from pursuit.env import GameConfig  # noqa: E402


def evaluate(game: GameConfig, starts, evader, pursuers) -> dict:
    """Deterministic learned policies against each other and against the hand-written strategies."""
    ev = model.as_strategy(evader, "evader")
    pu = model.as_strategy(pursuers, "pursuers")
    rows = {"learned_vs_learned": rollout.play(game, starts, ev, pu).rates()}
    for name, strat in strategies.PURSUERS.items():
        rows[f"learned_evader_vs_{name}"] = rollout.play(game, starts, ev, strat).rates()
    for name, strat in strategies.EVADERS.items():
        rows[f"{name}_vs_learned_pursuers"] = rollout.play(game, starts, strat, pu).rates()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iterations", type=int, default=600)
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--name", default=None)
    ap.add_argument("--physical-escape", action="store_true",
                    help="end games only when the evader is actually far away, not when it first holds a certified escape")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    name = args.name or f"selfplay_seed{args.seed}" + ("_physical" if args.physical_escape else "")
    game = GameConfig(certify_escape=not args.physical_escape, covered_starts_only=not args.physical_escape)
    eval_game = GameConfig(certify_escape=True, covered_starts_only=True)
    cfg = selfplay.PPOConfig(envs=args.envs, horizon=args.horizon, iterations=args.iterations, seed=args.seed,
                             device=args.device)
    out_dir = ROOT / "models" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = ROOT / "results" / "training" / f"{name}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8")
    starts = env.sample_starts(eval_game, 1024, generator=torch.Generator().manual_seed(12345), device=args.device)

    evader, pursuers = (m.to(args.device) for m in selfplay.new_policies(game))
    ev_side = selfplay.Side("evader", evader, lr=cfg.lr)
    pu_side = selfplay.Side("pursuers", pursuers, lr=cfg.lr)
    meta = {"game": vars(game), "ppo": vars(cfg), "args": vars(args)}
    log_file.write(json.dumps({"meta": meta}) + "\n")

    def save(path: Path, it: int) -> None:
        torch.save({"evader": evader.state_dict(), "pursuers": pursuers.state_dict(), "iteration": it, "meta": meta}, path)

    def log(row: dict) -> None:
        log_file.write(json.dumps(row) + "\n")
        log_file.flush()
        print(f"it {row['iteration']:4d}  games {row['games']:5d}  capture {row['capture']:.3f}  escape {row['escape']:.3f}  "
              f"timeout {row['timeout']:.3f}  std e/p {row.get('evader_std', 0):.3f}/{row.get('pursuer_std', 0):.3f}  "
              f"{row['elapsed'] / 60:.1f} min", flush=True)

    def callback(it: int, row: dict) -> None:
        if (it + 1) % args.eval_every == 0 or it == 0:
            t0 = time.time()
            res = evaluate(eval_game, starts, evader, pursuers)
            log_file.write(json.dumps({"eval_iteration": it, "eval": res}) + "\n")
            log_file.flush()
            print("   eval:", "  ".join(f"{k} cap {v['capture']:.2f}" for k, v in res.items()), f"({time.time() - t0:.0f}s)", flush=True)
            save(out_dir / f"it{it + 1:04d}.pt", it)

    selfplay.train(game, cfg, ev_side, pu_side, log=log, callback=callback)
    save(out_dir / "final.pt", args.iterations - 1)
    log_file.close()


if __name__ == "__main__":
    main()
