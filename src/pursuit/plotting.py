"""README figures for GitHub's light and dark themes, and the game GIF.

Colours follow one fixed assignment everywhere: the evader in blue, pursuers in
orange, escape directions in green (the first three slots of a palette checked
for colour-vision deficiency on both backgrounds).
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Patch, Wedge  # noqa: E402

THEMES = {
    "light": {"surface": "#ffffff", "text": "#0b0b0b", "muted": "#52514e", "grid": "#e8e7e3",
              "series": ["#2a78d6", "#eb6834", "#1baf7a"], "wedge_alpha": 0.16},
    "dark": {"surface": "#0d1117", "text": "#ffffff", "muted": "#c3c2b7", "grid": "#262b33",
             "series": ["#3987e5", "#d95926", "#199e70"], "wedge_alpha": 0.24},
}


def apply(theme: str) -> dict:
    th = THEMES[theme]
    plt.rcParams.update({
        "figure.facecolor": th["surface"], "axes.facecolor": th["surface"], "savefig.facecolor": th["surface"],
        "text.color": th["text"], "axes.labelcolor": th["muted"], "axes.edgecolor": th["grid"],
        "xtick.color": th["muted"], "ytick.color": th["muted"], "axes.grid": True, "grid.color": th["grid"],
        "axes.axisbelow": True, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    })
    return th


def save(fig, out_dir: Path, stem: str, theme: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}_{theme}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _scene(ax, th, e, p, alpha, r, show_circles=True, ray=None, ray_color=None, weak=None):
    """Draw the evader, pursuers, Apollonius circles and blocked direction wedges."""
    q = p - e
    d = np.linalg.norm(q, axis=1)
    theta = np.arctan2(q[:, 1], q[:, 0])
    psi = np.arcsin(alpha) + np.arcsin(np.minimum(r / d, 1.0))
    R = 3.45
    for t, s in zip(theta, psi):
        ax.add_patch(Wedge(e, R, math.degrees(t - s), math.degrees(t + s), color=th["series"][1],
                           alpha=th["wedge_alpha"], linewidth=0))
    if show_circles:
        for pi, di in zip(p, d):
            c = e + (pi - e) / (1 - alpha**2)
            ax.add_patch(Circle(c, alpha * di / (1 - alpha**2), fill=False, color=th["series"][1], lw=1.0, ls=(0, (3, 2))))
    ax.scatter(p[:, 0], p[:, 1], s=46, color=th["series"][1], zorder=5, edgecolor=th["surface"], linewidth=1.2)
    ax.scatter([e[0]], [e[1]], s=60, color=th["series"][0], zorder=6, edgecolor=th["surface"], linewidth=1.2)
    if ray is not None:
        u = np.array([math.cos(ray), math.sin(ray)])
        ax.annotate("", xy=e + 3.0 * u, xytext=e, arrowprops=dict(arrowstyle="-|>", color=ray_color, lw=2.0))
    if weak is not None:
        u = np.array([math.cos(weak), math.sin(weak)])
        ax.plot(*np.stack([e, e + 3.0 * u]).T, color=th["muted"], lw=1.2, ls=(0, (1, 2)))
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-3.5, 3.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def concept(out_dir: Path, theme: str) -> None:
    """Two scenes: a gap in the blocked arcs (certified escape) and a closed cover."""
    import torch

    from . import geometry

    th = apply(theme)
    r, a = 0.05, 0.6
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6))
    scenes = [
        ("A gap: the evader escapes by running straight", [20, 105, 200, 285], [1.0, 1.3, 0.9, 1.2]),
        ("Closed cover: no straight escape exists", [10, 75, 140, 200, 265, 320], [1.1, 0.9, 1.3, 1.0, 1.2, 0.95]),
    ]
    for ax, (title, deg, dist) in zip(axes, scenes):
        ang = np.radians(deg)
        p = np.stack([np.array(dist) * np.cos(ang), np.array(dist) * np.sin(ang)], axis=1)
        e = np.zeros(2)
        tt = lambda x: torch.tensor(x, dtype=torch.float64)[None]  # noqa: E731
        c, best = geometry.coverage_margin(tt(e), tt(p), torch.full((1, len(deg)), a, dtype=torch.float64),
                                           torch.ones(1, len(deg), dtype=torch.bool), r)
        free = float(c[0]) < 0
        _scene(ax, th, e, p, a, r, ray=float(best[0]) if free else None, ray_color=th["series"][2],
               weak=None if free else float(best[0]))
        ax.set_title(title, color=th["text"], pad=22)
        txt = (f"widest gap {math.degrees(-2 * float(c[0])):.0f}°" if free
               else f"every arc could shrink {math.degrees(float(c[0])):.0f}° and still cover")
        ax.text(0.5, 1.02, txt, transform=ax.transAxes, ha="center", va="bottom", color=th["muted"])
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=th["series"][0], label="evader (speed 1)"),
        plt.Line2D([], [], marker="o", ls="", color=th["series"][1], label=f"pursuers (speed {a})"),
        plt.Rectangle((0, 0), 1, 1, color=th["series"][1], alpha=th["wedge_alpha"] * 2, label="directions a pursuer can intercept"),
        plt.Line2D([], [], color=th["series"][1], ls=(0, (3, 2)), label="Apollonius circle"),
        plt.Line2D([], [], color=th["series"][2], lw=2, label="certified escape"),
        plt.Line2D([], [], color=th["muted"], ls=(0, (1, 2)), label="weakest point of the cover"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, out_dir, "concept", theme)


def _end_label(ax, x, y, text, color, th, dy=0.0):
    ax.text(x, y + dy, " " + text, color=th["text"], va="center", fontsize=9)
    ax.plot([x], [y], marker="o", ms=4, color=color)


def training_curves(rows: list[dict], evals: list[dict], out_dir: Path, theme: str) -> None:
    """Self-play progress: learned pursuers against fixed evaders, learned evader against fixed pursuers."""
    th = apply(theme)
    it = [e["eval_iteration"] + 1 for e in evals]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), sharey=True)
    panels = [
        ("Learned pursuers: share of games captured", [("gap_vs_learned_pursuers", "vs gap evader"),
                                                        ("away_vs_learned_pursuers", "vs run-away evader"),
                                                        ("learned_vs_learned", "vs learned evader")], "capture"),
        ("Learned evader: share of games escaped", [("learned_evader_vs_intercept", "vs constant bearing"),
                                                     ("learned_evader_vs_weaklink", "vs weak-link"),
                                                     ("learned_evader_vs_pure", "vs pure pursuit")], "escape"),
    ]
    for ax, (title, series, key) in zip(axes, panels):
        for k, (name, label) in enumerate(series):
            y = [e["eval"][name][key] for e in evals]
            ax.plot(it, y, color=th["series"][k], lw=2, label=label)
        ax.set_title(title, color=th["text"], loc="left")
        ax.set_xlabel("self-play iteration")
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("share of 1,024 covered starts")
    fig.tight_layout()
    save(fig, out_dir, "training", theme)


def matrix(mat: dict, evaders: list[str], pursuers: list[str], labels: dict, out_dir: Path, theme: str) -> None:
    """Capture rate of every evader against every pursuer, as a single-hue heat map with values."""
    th = apply(theme)
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("ramp", [th["surface"], th["series"][1]])
    vals = np.array([[mat[f"{e} vs {p}"]["capture"] for p in pursuers] for e in evaders])
    fig, ax = plt.subplots(figsize=(1.6 * len(pursuers) + 2.4, 0.62 * len(evaders) + 1.4))
    ax.imshow(vals, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(evaders)):
        for j in range(len(pursuers)):
            ax.text(j, i, f"{100 * vals[i, j]:.0f}%", ha="center", va="center", color=th["text"], fontsize=11)
    ax.set_xticks(range(len(pursuers)), [labels.get(p, p) for p in pursuers])
    ax.set_yticks(range(len(evaders)), [labels.get(e, e) for e in evaders])
    ax.set_xlabel("pursuers", labelpad=10)
    ax.set_ylabel("evader")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Share of covered starts ending in capture", color=th["text"], pad=12, loc="left")
    fig.tight_layout()
    save(fig, out_dir, "matrix", theme)


def by_margin(curves: dict, labels: dict, out_dir: Path, theme: str) -> None:
    """Capture rate against the start's coverage margin (how tightly the circle is closed)."""
    th = apply(theme)
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    for k, (key, bins) in enumerate(curves.items()):
        x = [math.degrees(0.5 * (b["lo"] + min(b["hi"], 0.8))) for b in bins]
        y = [b["capture"] for b in bins]
        lo = [b["capture_ci"][0] for b in bins]
        hi = [b["capture_ci"][1] for b in bins]
        ax.fill_between(x, lo, hi, color=th["series"][k], alpha=0.15, linewidth=0)
        ax.plot(x, y, color=th["series"][k], lw=2, marker="o", ms=4, label=labels.get(key, key))
    ax.set_xlabel("coverage margin at the start (degrees)")
    ax.set_ylabel("share captured")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    ax.set_title("Tighter starting covers are captured more often", color=th["text"], loc="left")
    fig.tight_layout()
    save(fig, out_dir, "by_margin", theme)


def agility(res: dict, out_dir: Path, theme: str) -> None:
    """Capture rate as the agents' turning lag grows (all start from rest with bounded acceleration)."""
    th = apply(theme)
    ells = res["ells"]
    x = list(range(len(ells)))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
    cert = {"gap vs intercept": "vs constant bearing", "gap vs weaklink": "vs weak-link", "gap vs learned": "vs learned pursuers"}
    for k, (key, label) in enumerate(cert.items()):
        axes[0].plot(x, [100 * r["capture"] for r in res["certified"][key]], color=th["series"][k], lw=2,
                     marker="o", ms=4, label=label)
    axes[0].set_ylim(-0.2, 5)
    axes[0].set_ylabel("% captured")
    axes[0].set_title("Certified starts, analytic evader", color=th["text"], loc="left")
    cov = {"learned vs intercept": "learned evader vs constant bearing",
           "gap vs intercept": "analytic evader vs constant bearing",
           "learned vs learned": "learned vs learned"}
    for k, (key, label) in enumerate(cov.items()):
        axes[1].plot(x, [100 * r["capture"] for r in res["covered"][key]], color=th["series"][k], lw=2,
                     marker="o", ms=4, label=label)
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Covered starts", color=th["text"], loc="left")
    for ax in axes:
        ax.set_xticks(x, [f"{e:g}" for e in ells])
        ax.set_xlabel("acceleration length  v\u00b2/a_max  (start distances are 0.5 to 1.5)")
        ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, out_dir, "agility", theme)


def exploitability(rows: list[tuple[str, float, str, float]], out_dir: Path, theme: str) -> None:
    """Dumbbells: each fixed strategy's win rate against its usual opponent and against a trained best response."""
    th = apply(theme)
    fig, ax = plt.subplots(figsize=(7.6, 0.62 * len(rows) + 1.3))
    y = np.arange(len(rows))[::-1]
    for yi, (name, usual, usual_label, br) in zip(y, rows):
        ax.plot([br * 100, usual * 100], [yi, yi], color=th["grid"], lw=3, solid_capstyle="round", zorder=1)
        ax.scatter([usual * 100], [yi], s=70, color=th["muted"], zorder=3, edgecolor=th["surface"], linewidth=2)
        ax.scatter([br * 100], [yi], s=70, color=th["series"][1], zorder=3, edgecolor=th["surface"], linewidth=2)
        ax.text(usual * 100, yi + 0.28, f"{usual * 100:.0f}% {usual_label}", ha="center", va="bottom",
                color=th["muted"], fontsize=8.5)
        ax.text(br * 100, yi - 0.3, f"{br * 100:.0f}%", ha="center", va="top", color=th["text"], fontsize=8.5)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(-3, 103)
    ax.set_ylim(y.min() - 0.7, y.max() + 0.7)
    ax.set_xlabel("share of covered starts won by the fixed strategy (%)")
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], s=70, color=th["muted"], label="against its usual opponent")
    ax.scatter([], [], s=70, color=th["series"][1], label="against a best response trained to beat it")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2)
    ax.set_title("Every strategy can be beaten by a trained opponent", color=th["text"], loc="left")
    fig.tight_layout()
    save(fig, out_dir, "exploitability", theme)


def finish_escape(rows: list[tuple[str, dict]], opponent: str, out_dir: Path, theme: str) -> None:
    """Stacked shares of escape, timeout and capture from certified starts when the game runs to the end."""
    th = apply(theme)
    fig, ax = plt.subplots(figsize=(7.6, 0.55 * len(rows) + 1.4))
    y = np.arange(len(rows))[::-1]
    parts = [("escape", "escaped", th["series"][2]), ("timeout", "still running at 20 s", th["muted"]),
             ("capture", "captured", th["series"][1])]
    for yi, (name, r) in zip(y, rows):
        left = 0.0
        for key, _, col in parts:
            w = 100 * r[key]
            if w > 0:
                ax.barh(yi, w, left=left, height=0.6, color=col, edgecolor=th["surface"], linewidth=2)
                if w >= 8:
                    ax.text(left + w / 2, yi, f"{w:.0f}%", ha="center", va="center", color=th["surface"], fontsize=9,
                            fontweight="bold")
            left += w
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"share of 4,096 certified-escape starts, against {opponent} (%)")
    ax.grid(False)
    ax.legend(handles=[Patch(color=col, label=label) for _, label, col in parts], loc="upper center",
              bbox_to_anchor=(0.5, -0.3), ncol=3)
    ax.set_title("Winning positions, played to the end", color=th["text"], loc="left")
    fig.tight_layout()
    save(fig, out_dir, "finish_escape", theme)


def _runs(flags: np.ndarray) -> list[tuple[int, int, bool]]:
    """Maximal runs of equal values on a circular array: (start index, length, value)."""
    n = len(flags)
    if flags.all() or not flags.any():
        return [(0, n, bool(flags[0]))]
    k = int(np.nonzero(flags != np.roll(flags, 1))[0][0])
    f = np.roll(flags, -k)
    runs, start = [], 0
    for i in range(1, n + 1):
        if i == n or f[i] != f[start]:
            runs.append(((start + k) % n, i - start, bool(f[start])))
            start = i
    return runs


def game_gif(trajs: list[dict], titles: list[str], path: Path, alpha_r: tuple[float, float], fps: int = 12,
             theme: str = "dark", tail: int = 40, hold: float = 2.0) -> None:
    """Animate games side by side. A ring around the evader marks blocked directions in orange and open
    escape directions in green, so green appears exactly when an escape is certified."""
    from PIL import Image

    th = apply(theme)
    r = alpha_r[1]
    grid = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    step = 360 / len(grid)
    T = max(len(t["e"]) for t in trajs)
    frames = []
    for k in range(T):
        fig, axes = plt.subplots(1, len(trajs), figsize=(4.0 * len(trajs), 4.4))
        fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.07, wspace=0.04)
        axes = np.atleast_1d(axes)
        for ax, tr, title in zip(axes, trajs, titles):
            i = min(k, len(tr["e"]) - 1)
            e, p, a = tr["e"][i], tr["p"][i], tr["alpha"]
            q = p - e
            d = np.linalg.norm(q, axis=1)
            bearing = np.arctan2(q[:, 1], q[:, 0])
            psi = np.arcsin(a) + np.arcsin(np.minimum(r / d, 1.0))
            off = np.abs((grid[:, None] - bearing[None, :] + np.pi) % (2 * np.pi) - np.pi)
            blocked = (off <= psi[None, :]).any(axis=1)
            for start, length, val in _runs(blocked):
                t1 = start * step
                ax.add_patch(Wedge(e, 0.55, t1, t1 + length * step, width=0.1, linewidth=0,
                                   color=th["series"][1] if val else th["series"][2], alpha=0.45 if val else 0.95))
            j0 = max(0, i - tail)
            ax.plot(tr["e"][j0:i + 1, 0], tr["e"][j0:i + 1, 1], color=th["series"][0], lw=1.8)
            for n in range(p.shape[0]):
                ax.plot(tr["p"][j0:i + 1, n, 0], tr["p"][j0:i + 1, n, 1], color=th["series"][1], lw=1.2, alpha=0.75)
            ax.scatter(p[:, 0], p[:, 1], s=34, color=th["series"][1], zorder=5, edgecolor=th["surface"], linewidth=1)
            ax.scatter([e[0]], [e[1]], s=46, color=th["series"][0], zorder=6, edgecolor=th["surface"], linewidth=1)
            cx, cy = tr["centre"]
            half = tr.get("half", 2.0)
            ax.set_xlim(cx - half, cx + half)
            ax.set_ylim(cy - half, cy + half)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            status = tr["result"] if i == len(tr["e"]) - 1 else f"t = {i * tr['dt']:.2f} s"
            ax.set_title(title, color=th["text"], fontsize=10)
            ax.text(0.5, 0.0, status, transform=ax.transAxes, ha="center", va="bottom", color=th["muted"], fontsize=9.5)
        fig.canvas.draw()
        img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
        frames.append(img.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
        plt.close(fig)
    frames += [frames[-1]] * int(hold * fps)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
