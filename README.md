# Pursuit-Evasion With a Faster Evader: an Escape Certificate Against Self-Play

[![tests](https://github.com/MohnishM21/pursuit-evasion-drone-sim/actions/workflows/tests.yml/badge.svg)](https://github.com/MohnishM21/pursuit-evasion-drone-sim/actions/workflows/tests.yml)

A team of slower drones tries to catch one faster drone in the plane. Each
pursuer can stop a straight-line run only inside an exact cone of directions,
derived and proven below. If the pursuers' cones leave a gap, the evader is
guaranteed to escape, whatever the pursuers do. This repository proves that
condition and checks it in 24,576 simulated games. It then trains both sides
with multi-agent reinforcement learning (PPO self-play) and asks what learning
finds where the theory is silent.

The main lesson: a closed circle of cones is a long way from a capture. From
starting positions where every straight run would be caught, the learned
evader still escapes 92 to 99.5% of games against hand-written pursuers. It
does this by turning. Self-play itself does not reach an equilibrium: a
policy trained against either frozen side takes away about half of that
side's wins.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/games.gif">
  <img alt="Three simulated games: learned pursuers catching a learned evader, a learned evader escaping constant-bearing pursuers, and learned pursuers catching the analytic evader." src="results/figures/games.gif">
</picture>

*Trained policies (seed 0) from starts where the pursuers' cones close the
circle. The ring around the evader (blue) shows the directions it could not
escape along in a straight line (orange) and the open directions (green). A
game is scored as an escape the instant any green appears. Out of 256 starts,
each panel shows the longest game under 4 s with that outcome and at least
five pursuers. Playback is slowed to 0.6× real time.*

## Findings

All rates are over 4,096 starts unless noted. With that many games, 95% Wilson
intervals are at most ±1.5 points
([`scripts/evaluate.py`](scripts/evaluate.py) stores every interval in
[`results/evaluation.json`](results/evaluation.json)).

1. **The escape certificate held in every one of 24,576 games.** There were
   4,096 starts where the cones leave a gap. From each, the analytic "gap"
   evader ran for the gap and was never caught by any of six pursuer
   strategies, three of them trained in self-play (95% upper bound 0.09% per
   strategy). Games were played to the end. 88 to 97% ended with the nearest
   pursuer 4 units away. The rest were still pulling away at the 20 s limit,
   slowly, against pursuers almost as fast as the evader. The unit tests add
   two oracle pursuers that know the evader's exact path in advance; they
   never catch it either.
2. **A closed circle is far from a capture.** "Covered" starts are those where
   the cones cover every direction, so every straight run would be
   intercepted. The self-play evader escapes 92 to 99.5% of these games
   against the three hand-written pursuer strategies (both seeds). How tightly
   the circle is closed matters most. If the thinnest part of the cover is
   under 3° deep, learned pursuers catch the learned evader 8% of the time.
   Over 23° deep, they catch it 98% of the time.
3. **Self-play pursuers beat the best hand-written ones.** Against the
   analytic gap evader they capture 70% and 72% (two seeds), against 63% for
   constant-bearing interception and 38% for the weak-link heuristic. Against
   an evader that simply flees the nearest pursuer, they capture 97 to 99%.
4. **Neither side of self-play is close to an equilibrium.** A fresh evader
   trained for 200 iterations against the frozen seed-0 pursuers raises the
   escape rate from 53% to 76%. Fresh pursuers trained against the frozen
   seed-0 evader raise capture from 47% to 77%. Each pursuer team is also tuned
   to its own training partner: seed-0 pursuers catch their own evader 47% of
   the time, but the seed-1 evader only 25%. The hand-written strategies are
   even easier to beat. A trained evader escapes constant-bearing pursuers 99%
   of the time, and trained pursuers catch the gap evader 87% of the time.
5. **Ending training games at the certificate teaches the evader to reach a
   winning position, not to win from it.** During training, a game ends as an
   escape the moment a gap opens. That gives an exact reward and short games.
   But when these evaders play certified starts to the end, they never escape
   (0 of 4,096 against every pursuer strategy). Constant-bearing pursuers catch
   them 81% (seed 0) and 52% (seed 1) of the time. A separate check of 512
   certified starts against pure pursuit shows why
   ([`finish_diagnosis.py`](scripts/finish_diagnosis.py)). These evaders never
   run. After 8 s the median distance to the nearest pursuer is 0.19 (seed 0),
   against 2.9 for an evader that runs. By then 24% (seed 0) and 45% (seed 1)
   of games have left a won position, counting those already caught. An
   evader trained without the certificate, on mixed starts, behaves like the
   analytic one. It escapes
   87% of games against constant bearing and is never caught (the analytic
   evader: 88% and never), and it is caught at most 1.2% of the time against
   any pursuer strategy.
6. **The guarantee needs agility, and so does the learned evader.** With
   bounded acceleration (every drone starts from rest), the analytic evader
   was never caught from certified starts up to an acceleration length of 0.1.
   It was caught once in 6,144 games at 0.2, 0.7 to 0.9% of the time at 0.4,
   and 3.9 to 4.2% at 0.8, against weak-link and learned pursuers.
   Constant-bearing pursuers never caught it. The learned evader, trained with
   instant turns, degrades fastest: constant-bearing pursuers catch it 3% of
   the time at 0, 26% at 0.2 and 52% at 0.8. The analytic evader's rate barely
   moves (61% to 55%).

## The geometry

Put the evader at the origin, moving at speed 1. Pursuer *i* starts at
position $q_i$, at distance $d_i$ and bearing $\theta_i$. It moves at speed
$\alpha_i < 1$ and catches the evader within radius $r$.

Whatever a pursuer does, after time $s$ it is within $\alpha_i s$ of where it
started. So if the evader runs straight along a unit vector $u$, pursuer *i*
can catch it at time $s$ only if

$$|q_i - s\,u| \le \alpha_i s + r .$$

Squaring gives a quadratic in $s$. It has a non-negative root exactly when the
angle $\beta$ between $u$ and the pursuer's bearing satisfies

$$|\beta| \le \psi_i = \arcsin\alpha_i + \arcsin\frac{r}{d_i}.$$

*Proof sketch.* Write $\sin\varphi = \alpha_i$ and $\sin\rho = r/d_i$. The
root condition is $(d_i\cos\beta + \alpha_i r)^2 \ge (1-\alpha_i^2)(d_i^2-r^2)$
with $d_i\cos\beta + \alpha_i r > 0$. Dividing by $d_i^2$, this becomes
$\cos\beta \ge \cos\varphi\cos\rho - \sin\varphi\sin\rho = \cos(\varphi+\rho)$.
For the converse, a pursuer that heads straight for the earliest meeting
point catches any straight run inside the cone, so the cone is exact.

With $r = 0$ the half-angle $\arcsin\alpha_i$ is the angle of the tangents to
the pursuer's Apollonius circle (the points both drones reach at the same
time). The figure below draws them, and the cones are tangent to the circles.

**Escape certificate.** If the arcs $[\theta_i - \psi_i,\ \theta_i + \psi_i]$
leave any direction uncovered, running straight that way escapes every
pursuer, whatever they do. The argument uses only how far each pursuer can
get, not how it steers. Without a capture radius each arc is exactly
$2\arcsin\alpha$ wide, so closing the circle takes at least
$\lceil \pi / \arcsin\alpha \rceil$ pursuers: 3 at $\alpha = 0.9$, 4 at 0.8,
5 at 0.6 to 0.7, and 6 at 0.5. A capture radius widens each arc a little.

**What it does not say.** When the arcs cover every direction, every *straight*
run can be intercepted, but the evader can turn. Whether the pursuers can then
always win is not established here. Finding 2 shows that the strategies tried
here usually cannot.

The **coverage margin** measures how tightly the circle is closed:

$$c = \min_x \max_i \big(\psi_i - |x - \theta_i|\big).$$

When $c < 0$, the widest gap is $2|c|$ wide and escape is certified. When
$c \ge 0$, the most weakly covered direction is covered $c$ radians deep.
[`geometry.coverage_margin`](src/pursuit/geometry.py) computes it exactly, by
checking the finite set of directions where two arc edges balance. It is
tested against 20,000 sampled directions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/concept_dark.png">
  <img alt="Two panels: four pursuers whose cones leave a 16 degree gap, and six pursuers whose cones close the circle with a 7 degree margin." src="results/figures/concept_light.png">
</picture>

## Setup

| | |
|---|---|
| Game | Plane, one evader and 3 to 8 pursuers on a noisy ring 0.5 to 1.5 units away |
| Speeds | Evader 1. Each game draws one pursuer speed from 0.5 to 0.9 |
| Capture | Within 0.05 units, checked continuously between 0.05 s steps |
| End of game | Capture, escape or 20 s. *Certificate mode*: escape when a gap opens. *Physical mode*: escape when the nearest pursuer is 4 units away |

**Hand-written strategies** ([`strategies.py`](src/pursuit/strategies.py)):

- *Gap evader (analytic):* heads for the direction with the least coverage.
  That is the centre of the widest gap if there is one, otherwise the most
  weakly covered direction.
- *Run-away evader:* heads directly away from the nearest pursuer.
- *Pure pursuit:* every pursuer heads straight at the evader.
- *Constant bearing:* every pursuer heads for the point where it would meet
  the evader if the evader kept its current heading.
- *Weak-link:* every pursuer steers to deepen the cover where it is thinnest
  (the gradient of the coverage margin), falling back to pure pursuit.

**Learned strategies** ([`model.py`](src/pursuit/model.py),
[`selfplay.py`](src/pursuit/selfplay.py)):

- Both sides learn at once with PPO. The reward is zero-sum: +1 to the winner
  and −1 to the loser at the end of a game. The pursuers share a team reward.
- Every pursuer runs the same network on its own view of the game. The view
  is rotated so the pursuer-evader line is the reference, and the other
  pursuers are listed in angular order. One policy therefore handles any team
  of 3 to 8 and does not depend on how the pursuers are numbered. It starts
  out as pure pursuit.
- The evader scores each pursuer's view, proposes a direction from each, and
  blends them with softmax weights.
- About 16,000 parameters per side. Each run plays 2,048 games in parallel for
  600 iterations (about 1.7 million games), on covered starts in certificate
  mode. That takes 35 minutes per seed on an RTX 4060 Laptop GPU, with two
  seeds running at once.

**Evaluations:**

- *Certified starts:* 4,096 starts with a gap, played in physical mode.
- *Covered starts:* 4,096 covered starts, drawn with a different random seed
  from the ones used during training, played in certificate mode.
- *Best responses:* a fresh policy trained for 200 iterations against a frozen
  opponent, scored on the same covered starts.
- *Agility:* 2,048 starts of each kind, with the acceleration length
  (v²/a<sub>max</sub>, also the evader's tightest turning radius at full speed)
  from 0 to 0.8.

## Results

### Training

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/training_dark.png">
  <img alt="Training curves over 600 iterations. Learned pursuers reach about 70% capture against the gap evader. The learned evader reaches about 99% escape against fixed pursuers." src="results/figures/training_light.png">
</picture>

*Seed 0, scored every 20 iterations on 1,024 covered starts. The learned
pursuers' capture rate against their own evader falls from 89% to 43% as the
evader improves.*

### Who beats whom

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/matrix_dark.png">
  <img alt="Capture-rate matrix of four evaders against five pursuer teams." src="results/figures/matrix_light.png">
</picture>

*Share of the 4,096 covered starts that end in capture. Learned policies
from the two seeds, played against each other and against the hand-written
strategies. Every game ended in capture or escape; none ran to the time
limit.*

### How tightly the circle is closed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/by_margin_dark.png">
  <img alt="Capture rate rises with the coverage margin at the start, from under 10% below 3 degrees to near 100% above 23 degrees." src="results/figures/by_margin_light.png">
</picture>

*Capture rate against the coverage margin at the start, in five bins (0–3°,
3–6°, 6–11°, 11–23° and over 23°; 419 to 1,425 starts each), with 95%
intervals. A quarter of covered starts have a margin under 2°, and half have
one under 10.3°.*

Extra pursuers have a similar effect. Count the pursuers beyond
$\lceil \pi / \arcsin\alpha \rceil$, the minimum needed to close the circle.
With none to spare, learned pursuers catch the
learned evader 3% of the time; with five to spare, 99% of the time.

### Exploitability

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/exploitability_dark.png">
  <img alt="Dumbbell chart: every fixed strategy loses about half or more of its wins against an opponent trained to beat it." src="results/figures/exploitability_light.png">
</picture>

*Each fixed strategy's win rate against its usual opponent (grey) and against
a policy trained for 200 iterations to beat it (orange). The best responses
are approximate, so these gaps are lower bounds on how exploitable each
strategy is.*

### Winning positions, played to the end

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/finish_escape_dark.png">
  <img alt="Stacked bars: the analytic evader and the evader trained without the certificate escape about 87% of certified starts. Evaders trained with the certificate are caught 52 to 81% of the time." src="results/figures/finish_escape_light.png">
</picture>

*Certified starts against constant-bearing pursuers, played in physical
mode. "With certificate" evaders were trained in games that ended as soon as
a gap opened.*

### Agility

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/agility_dark.png">
  <img alt="Left: the analytic evader is first caught from certified starts at an acceleration length of 0.2, and in up to 4% of games at 0.8. Right: the learned evader's capture rate against constant bearing rises from 3% to 52%." src="results/figures/agility_light.png">
</picture>

*Every drone starts from rest and changes velocity at most a<sub>max</sub> per
second, with the same a<sub>max</sub> on both sides. On the scale used here, a drone
with a 5 m/s top speed and 10 m/s² of acceleration, with pursuers starting 5
to 15 m away, has an acceleration length of 0.25. Left: physical mode, so
every escape is real. Right: covered-start games still end when the
simple-motion certificate fires. That certificate ignores current velocities,
so escapes there are optimistic for the evader; the captures are real.*

## Limitations

- The model is simple motion in the plane: full observability, one pursuer
  speed per game, no obstacles, and no sensing or actuation delay. The
  agility study adds bounded acceleration and nothing else.
- Self-play was run with two seeds. The run without the certificate used one
  seed and 400 iterations.
- The best responses are themselves trained policies (200 iterations), so the
  exploitability numbers are lower bounds.
- The certificate is a sufficient condition for escape. Whether covered
  positions are wins for the pursuers under optimal play remains open here.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or /whl/cpu
pip install -e ".[dev]"
pytest -q                              # 13 tests, about 2 minutes on a CPU
bash scripts/run_all.sh                # every experiment, about 1 h 40 min on one laptop GPU
python scripts/make_figures.py         # figures and GIF
```

The trained policies (`models/*/final.pt`) and every raw result
(`results/*.json`, `results/training/*.jsonl`) are in the repository. So
`make_figures.py` and `evaluate.py` run without any training.

## Layout

```
src/pursuit/geometry.py    blocked cones, coverage margin, interception points
src/pursuit/env.py         batched game, continuous capture check, start sampler
src/pursuit/strategies.py  hand-written evaders and pursuers
src/pursuit/model.py       rotation- and order-invariant policies
src/pursuit/selfplay.py    PPO self-play and best-response training
src/pursuit/agile.py       the game with bounded acceleration
src/pursuit/rollout.py     plays any two strategies against each other
src/pursuit/plotting.py    figures and the GIF
scripts/                   training, evaluation, best responses, agility, figures
tests/                     the cone against brute force, the certificate against 6 pursuer strategies, and more
models/  results/          trained policies, raw results, figures
```

## References

- R. Isaacs. *Differential Games.* Wiley, 1965.
- V. R. Makkapati and P. Tsiotras. Optimal evading strategies and task
  allocation in multi-player pursuit–evasion problems. *Dynamic Games and
  Applications* 9(4):1168–1187, 2019.
- M. Mammadov and S. Ranasinghe. Area-optimal control strategies for
  heterogeneous multi-agent pursuit. AAAI-26. arXiv:2511.15036.
- J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov. Proximal
  policy optimization algorithms. arXiv:1707.06347, 2017.
- C. Yu, A. Velu, E. Vinitsky, J. Gao, Y. Wang, A. Bayen and Y. Wu. The
  surprising effectiveness of PPO in cooperative multi-agent games. NeurIPS
  2022 Datasets and Benchmarks.
- M. Lanctot, V. Zambaldi, A. Gruslys, A. Lazaridou, K. Tuyls, J. Pérolat,
  D. Silver and T. Graepel. A unified game-theoretic approach to multiagent
  reinforcement learning. NeurIPS 2017.

## License

MIT
