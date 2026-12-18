"""Figure 2: the reversing direction of Theorem 5.7 (Section 5.4).

Drawn from the formulas of the proof of Theorem 5.7: with e = (1, 0),
a = (y - 1/2)_+, b' = (-y - 1/2)_+, c = (|x| - 1/2)_+, v = (clip_[-1,1](2x), (1 - 2|x|)_+) and
P(x, y) = a v v^T + (b' + c) e e^T. The path p(t) traverses the square ||(x, y)||_inf = 3/4
once, starting at the top left corner and crossing the top side first (clockwise). A unit
eigenvector of P(p(t)) is w(t) = v/||v||_2 on the top side and e afterwards.
Before drawing, the program checks in exact rational arithmetic at 961 points of the path
(t = j/960, all coordinates rational; x = -1/4 and 1/4 are among them): P v = trace(P) v on the top side and P e = trace(P) e on
the other sides (so the drawn vector is an eigenvector), the eigenvalue trace(P) is at
least 1/8 with equality exactly at x = -1/4 and x = 1/4 on the top side, P = 0 inside the closed
central square ||(x, y)||_inf <= 1/2, and w(1) = -w(0) with w(0) = (-1, 0).
Left panel: the path, the central square where P = 0, and short segments along the line of
w(t) at twelve points. Right panel: the two coordinates of w(t). Black and grey, no colour.

Run from the repository root:  python3 -I -B code/figures/reversing_direction_path.py
Writes paper/reversing_direction_path.pdf (the file included by the paper). About 10 seconds.
"""
import math
import os
import sys
from fractions import Fraction as Fr

import logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "paper", "reversing_direction_path.pdf")

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def pos(v):
    return max(v, Fr(0))


def clip(v):
    return min(Fr(1), max(Fr(-1), v))


CORNERS = [(Fr(-3, 4), Fr(3, 4)), (Fr(3, 4), Fr(3, 4)), (Fr(3, 4), Fr(-3, 4)), (Fr(-3, 4), Fr(-3, 4)),
           (Fr(-3, 4), Fr(3, 4))]


def path(t):
    """p(t) for t in [0, 1]: four sides of equal length, clockwise from the top left corner."""
    s = min(int(t * 4), 3)
    u = t * 4 - s
    (x0, y0), (x1, y1) = CORNERS[s], CORNERS[s + 1]
    return x0 + u * (x1 - x0), y0 + u * (y1 - y0), s


def P(x, y):
    a, b2, c = pos(y - Fr(1, 2)), pos(-y - Fr(1, 2)), pos(abs(x) - Fr(1, 2))
    v = (clip(2 * x), pos(1 - 2 * abs(x)))
    return [[a * v[0] * v[0] + b2 + c, a * v[0] * v[1]], [a * v[1] * v[0], a * v[1] * v[1]]], v


N = 960
ts = [Fr(j, N) for j in range(N + 1)]
eig_ok, min_eig, argmins, wvec = True, None, [], []
for t in ts:
    x, y, side = path(t)
    M, v = P(x, y)
    tr = M[0][0] + M[1][1]
    u = v if side == 0 else (Fr(1), Fr(0))
    Mu = (M[0][0] * u[0] + M[0][1] * u[1], M[1][0] * u[0] + M[1][1] * u[1])
    if Mu != (tr * u[0], tr * u[1]) or u == (0, 0):
        eig_ok = False
    if min_eig is None or tr < min_eig:
        min_eig, argmins = tr, [(x, y)]
    elif tr == min_eig:
        argmins.append((x, y))
    nrm = math.sqrt(float(u[0] * u[0] + u[1] * u[1]))
    wvec.append((float(u[0]) / nrm, float(u[1]) / nrm))
check("w(t) is an eigenvector of P(p(t)) with eigenvalue trace P at all 961 points (exact)", eig_ok)
check("eigenvalue >= 1/8 along the path, minimum 1/8 exactly at (-1/4, 3/4) and (1/4, 3/4)",
      min_eig == Fr(1, 8) and sorted(argmins) == [(Fr(-1, 4), Fr(3, 4)), (Fr(1, 4), Fr(3, 4))])
inner = all(P(Fr(i, 20), Fr(j, 20))[0] == [[0, 0], [0, 0]] for i in range(-10, 11) for j in range(-10, 11))
check("P = 0 on the closed central square ||(x,y)||_inf <= 1/2 (grid of spacing 1/20, exact)", inner)
check("w(0) = (-1, 0) and w(1) = -w(0)", wvec[0] == (-1.0, 0.0) and wvec[-1] == (1.0, 0.0))

# the Computer Modern fonts of the labels carry old font timestamps; silence that notice of fontTools
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm",
                     "pdf.fonttype": 42})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 2.9), gridspec_kw={"width_ratios": [1, 1.3]})
a.add_patch(Rectangle((-0.5, -0.5), 1, 1, facecolor="0.9", edgecolor="0.6", lw=0.6))
a.text(0, 0, "$P=0$", ha="center", va="center", fontsize=9)
cx = [float(c[0]) for c in CORNERS]
cy = [float(c[1]) for c in CORNERS]
a.plot(cx, cy, color="0.45", lw=1.0)
marks = [0, 60, 90, 120, 150, 180, 240, 360, 480, 600, 720, 840]
for j in marks:
    x, y, _ = path(ts[j])
    w = wvec[j]
    a.plot([float(x) - 0.11 * w[0], float(x) + 0.11 * w[0]], [float(y) - 0.11 * w[1], float(y) + 0.11 * w[1]],
           color="black", lw=2.0, solid_capstyle="butt")
a.plot([-0.75], [0.75], marker="o", ms=4.5, color="black")
a.annotate("", xy=(0.35, 0.92), xytext=(-0.35, 0.92), arrowprops=dict(arrowstyle="->", color="black", lw=0.9))
a.set_aspect("equal")
a.set_xlim(-0.97, 0.97)
a.set_ylim(-0.94, 1.02)
a.set_xticks([-0.75, 0, 0.75])
a.set_xticklabels(["$-3/4$", "0", "3/4"])
a.set_yticks([-0.75, 0, 0.75])
a.set_yticklabels(["$-3/4$", "0", "3/4"])
a.set_xlabel("First mean $x$")
a.set_ylabel("Second mean $y$")
tf = [float(t) for t in ts]
b.plot(tf, [w[0] for w in wvec], color="black", lw=1.6, ls="-", label="First coordinate")
b.plot(tf, [w[1] for w in wvec], color="0.45", lw=1.6, ls=(0, (5, 3)), label="Second coordinate")
b.plot([0, 1], [-1, 1], marker="o", ms=4.5, color="black", ls="none")
b.set_xlim(-0.025, 1.025)
b.set_ylim(-1.15, 1.18)
b.set_xticks([0, 0.25, 0.5, 0.75, 1])
b.set_xticklabels(["0", "1/4", "1/2", "3/4", "1"])
b.set_yticks([-1, 0, 1])
b.set_yticklabels(["$-1$", "0", "1"])
b.set_xlabel("Fraction of the path completed")
b.set_ylabel("Unit vector $w(t)$")
b.legend(loc="lower right", frameon=False, fontsize=9)
for ax in (a, b):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
fig.tight_layout(w_pad=2.0)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, metadata={"CreationDate": None, "Creator": None, "Producer": None})
print("wrote paper/reversing_direction_path.pdf")
print("RESULT: PASS" if ok else "RESULT: FAIL")
sys.exit(0 if ok else 1)
