"""Draw every README figure (light and dark) and the game GIF from the saved results.

    python scripts/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pursuit import env, model, plotting, rollout, strategies  # noqa: E402
from pursuit.env import GameConfig  # noqa: E402
from evaluate import load  # noqa: E402

FIG = ROOT / "results" / "figures"
RUN = "selfplay_seed0"
LABELS = {
    "gap": "gap (analytic)", "away": "run away", "pure": "pure pursuit", "intercept": "constant bearing",
    "weaklink": "weak-link", f"learned[{RUN}]": "learned (self-play)",
}


def read_jsonl(path: Path):
    rows, evals = [], []
    for line in path.read_text().splitlines():
        d = json.loads(line)
        if "eval" in d:
            evals.append(d)
        elif "iteration" in d:
            rows.append(d)
    return rows, evals


def gif() -> None:
    game = GameConfig()
    ev, pu = load(RUN, game)
    lev, lpu = model.as_strategy(ev, "evader"), model.as_strategy(pu, "pursuers")
    starts = env.sample_starts(game, 256, generator=torch.Generator().manual_seed(77))
    n = starts.mask.sum(1)
    games = [
        ("Learned pursuers vs learned evader", lev, lpu, env.CAPTURE),
        ("Learned evader vs constant bearing", lev, strategies.pursuer_intercept, env.ESCAPE),
        ("Learned pursuers vs analytic gap evader", strategies.evader_gap, lpu, env.CAPTURE),
    ]
    trajs, titles = [], []
    for title, ef, pf, want in games:
        res = rollout.play(game, starts, ef, pf, record=True)
        ok = (res.outcome == want) & (n >= 5) & (res.duration < 4.0)
        k = int(torch.argmax(torch.where(ok, res.duration, torch.zeros_like(res.duration))))  # longest such game
        steps = int(round(float(res.duration[k]) / game.dt)) + 1
        m = starts.mask[k].numpy()
        e = res.trajectory["e"][k, :steps].numpy()
        p = res.trajectory["p"][k, :steps][:, m].numpy()
        allpts = np.concatenate([e, p.reshape(-1, 2)])
        word = "captured" if want == env.CAPTURE else "certified escape"
        span = float((allpts.max(0) - allpts.min(0)).max())
        trajs.append({"e": e, "p": p, "alpha": float(starts.alpha[k, 0]), "dt": game.dt,
                      "centre": tuple(0.5 * (allpts.min(0) + allpts.max(0))), "half": max(1.6, 0.5 * span + 0.7),
                      "result": f"{word} at t = {float(res.duration[k]):.2f} s"})
        titles.append(f"{title}\n{int(m.sum())} pursuers at speed {float(starts.alpha[k, 0]):.2f}")
    plotting.game_gif(trajs, titles, FIG / "games.gif", (0.0, game.capture_radius), fps=12, theme="dark")


def main() -> None:
    ev = json.loads((ROOT / "results" / "evaluation.json").read_text())
    rows, evals = read_jsonl(ROOT / "results" / "training" / f"{RUN}.jsonl")
    agil = json.loads((ROOT / "results" / "agility.json").read_text())
    br = {p.stem: json.loads(p.read_text())["result"] for p in (ROOT / "results" / "best_response").glob("*.json")}
    mat = ev["covered_starts"]["matrix"]
    margins = ev["covered_starts"]["by_margin"]
    cert = ev["certified_starts"]["rows"]
    l0, l1, lp = f"learned[{RUN}]", "learned[selfplay_seed1]", "learned[selfplay_seed0_physical]"
    labels = dict(LABELS, **{l0: "learned, seed 0", l1: "learned, seed 1"})
    exploit = [
        ("Analytic gap evader", mat["gap vs intercept"]["escape"], "vs constant bearing", br["pursuers_vs_gap"]["escape"]),
        ("Learned evader", mat[f"{l0} vs {l0}"]["escape"], "vs its self-play partner",
         br[f"pursuers_vs_learned-{RUN}"]["escape"]),
        ("Constant-bearing pursuers", mat["gap vs intercept"]["capture"], "vs analytic evader",
         br["evader_vs_intercept"]["capture"]),
        ("Learned pursuers", mat[f"{l0} vs {l0}"]["capture"], "vs their self-play partner",
         br[f"evader_vs_learned-{RUN}"]["capture"]),
    ]
    finish = [("analytic gap evader", cert["gap vs intercept"]),
              ("learned with certificate, seed 0", cert[f"{l0} vs intercept"]),
              ("learned with certificate, seed 1", cert[f"{l1} vs intercept"]),
              ("learned without certificate", cert[f"{lp} vs intercept"])]
    for theme in ("light", "dark"):
        plotting.concept(FIG, theme)
        plotting.training_curves(rows, evals, FIG, theme)
        plotting.matrix(mat, ["gap", "away", l0, l1], ["pure", "intercept", "weaklink", l0, l1], labels, FIG, theme)
        curves = {k: margins[k] for k in ("gap vs intercept", f"gap vs {l0}", f"{l0} vs {l0}")}
        plotting.by_margin(curves, {"gap vs intercept": "analytic evader vs constant bearing",
                                    f"gap vs {l0}": "analytic evader vs learned pursuers",
                                    f"{l0} vs {l0}": "learned vs learned"}, FIG, theme)
        plotting.agility(agil, FIG, theme)
        plotting.exploitability(exploit, FIG, theme)
        plotting.finish_escape(finish, "constant-bearing pursuers", FIG, theme)
    if "--no-gif" not in sys.argv:
        gif()
    print("figures in", FIG)


if __name__ == "__main__":
    main()
