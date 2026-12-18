"""Figure 1: two disjoint laws with identical envelope samples at k = 3 (Section 2.3).

Drawn from the explicit pair of Section 2.3 ("An explicit pair for the optimal encoder"):
d = 1/(1 + sqrt(2) k), nodes x_0 = 0 and x_i = d + (i - 1) sqrt(2) d for 1 <= i <= k + 1
(so x_{k+1} = 1), and the gap D = f_A - f_B with D(0) = 0, D(x_i) = (-1)^(i+1) d^2, linear
between the nodes. The two laws are the positive and the negative part of the slope jumps
of D. Before drawing, the program checks in exact arithmetic (sympy, numbers a + b sqrt(2)):
both parts are probability laws with disjoint supports; the k = 3 stored coordinates
z_i = R(s_i) of Theorem 2.1 (s_i = x_i + x_{i+1}) agree for the two laws; the gap at every
positive node is d^2 = 2 eps_3 in absolute value with alternating signs.
Left panel: the two laws. Right panel: D/d^2 = (f_A - f_B)/(2 eps_3) against the threshold.
Black and grey, no colour.

Run from the repository root:  python3 -I -B code/figures/collision_pair.py
Writes paper/collision_pair.pdf (the file included by the paper). About 30 seconds.
"""
import os
import sys

import sympy as sp
import logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "paper", "collision_pair.pdf")

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


k = 3
r2 = sp.sqrt(2)
d = 1 / (1 + r2 * k)
x = [sp.Integer(0)] + [d + (i - 1) * r2 * d for i in range(1, k + 2)]
x = [sp.nsimplify(sp.radsimp(v)) for v in x]
check("x_{k+1} = 1 exactly", sp.simplify(x[-1] - 1) == 0)
x[-1] = sp.Integer(1)
D = [sp.Integer(0)] + [(-1) ** (i + 1) * d ** 2 for i in range(1, k + 2)]
slopes = [sp.Integer(0)] + [sp.radsimp((D[i + 1] - D[i]) / (x[i + 1] - x[i])) for i in range(k + 1)] + [sp.Integer(0)]
jumps = [sp.radsimp(slopes[i + 1] - slopes[i]) for i in range(k + 2)]
massA = [sp.Max(j, 0) for j in jumps]
massB = [sp.Max(-j, 0) for j in jumps]
check("slope jumps sum to zero", sp.simplify(sum(jumps)) == 0)
check("law A is a probability law", sp.simplify(sum(massA) - 1) == 0 and all(m >= 0 for m in massA))
check("law B is a probability law", sp.simplify(sum(massB) - 1) == 0 and all(m >= 0 for m in massB))
check("supports are disjoint", all(a == 0 or b == 0 for a, b in zip(massA, massB)))


def f(mass, p):
    return sum(m * sp.Max(p - xi, 0) for m, xi in zip(mass, x))


def M(mass, s):
    """min over x in [0,1] of f(x) + (s - x)^2/2 for piecewise linear convex f, exactly."""
    cands = list(x)
    for i in range(k + 1):
        sl = sum(m for m, xi in zip(mass, x) if xi <= x[i])   # slope of f on (x_i, x_{i+1})
        c = s - sl
        if sp.simplify(c - x[i]) > 0 and sp.simplify(x[i + 1] - c) > 0:
            cands.append(sp.radsimp(c))
    vals = [sp.radsimp(f(mass, c) + (s - c) ** 2 / 2) for c in cands]
    best = vals[0]
    for v in vals[1:]:
        if sp.simplify(v - best) < 0:
            best = v
    return best


codes_equal = True
for i in range(1, k + 1):
    s_i = sp.radsimp((2 + r2) * d + (i - 1) * 2 * r2 * d)
    if sp.simplify(s_i - (x[i] + x[i + 1])) != 0:
        codes_equal = False
    if sp.simplify(M(massA, s_i) - M(massB, s_i)) != 0:
        codes_equal = False
check("the k = 3 stored coordinates R(s_i) of Theorem 2.1 agree for the two laws", codes_equal)
eps3 = 1 / (2 * (1 + r2 * k) ** 2)
gaps = [sp.radsimp(f(massA, xi) - f(massB, xi)) for xi in x]
check("f_A - f_B = D at every node", all(sp.simplify(g - Dv) == 0 for g, Dv in zip(gaps, D)))
check("|gap| = d^2 = 2 eps_3 at every positive node, signs alternate",
      all(sp.simplify(abs(g) - 2 * eps3) == 0 for g in gaps[1:])
      and all(sp.simplify(gaps[i] * gaps[i + 1]) < 0 for i in range(1, k + 1)))
print("nodes:", [f"{float(v):.4f}" for v in x])
print("law A masses:", [f"{float(v):.4f}" for v in massA])
print("law B masses:", [f"{float(v):.4f}" for v in massB])
print(f"eps_3 = 1/(2(1+3 sqrt 2)^2) = {float(eps3):.6f}")

xf = [float(v) for v in x]
# the Computer Modern fonts of the labels carry old font timestamps; silence that notice of fontTools
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm",
                     "pdf.fonttype": 42})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 2.7))
for mass, col, lbl, mk, ls in ((massA, "black", "Law A", "o", "-"), (massB, "0.45", "Law B", "s", (0, (4, 2)))):
    for xi, m in zip(xf, mass):
        if m > 0:
            a.plot([xi, xi], [0, float(m)], color=col, lw=1.6, ls=ls)
            a.plot([xi], [float(m)], marker=mk, ms=4.5, color=col, ls="none")
    a.plot([], [], color=col, lw=1.6, ls=ls, marker=mk, ms=4.5, label=lbl)
a.set_xlim(-0.04, 1.04)
a.set_ylim(0, 0.75)
a.set_xticks([0, 0.25, 0.5, 0.75, 1])
a.set_xticklabels(["0", "1/4", "1/2", "3/4", "1"])
a.set_yticks([0, 0.2, 0.4, 0.6])
a.set_xlabel("Household state")
a.set_ylabel("Probability")
a.legend(loc="upper center", ncol=2, frameon=False, fontsize=9)
b.axhline(0, color="0.6", lw=0.8, ls=":")
b.plot(xf, [float(v / d ** 2) for v in D], color="black", lw=1.4, marker="o", ms=3.5)
b.set_xlim(-0.04, 1.04)
b.set_ylim(-1.15, 1.15)
b.set_xticks([0, 0.25, 0.5, 0.75, 1])
b.set_xticklabels(["0", "1/4", "1/2", "3/4", "1"])
b.set_yticks([-1, -0.5, 0, 0.5, 1])
b.set_yticklabels(["$-1$", "$-1/2$", "0", "1/2", "1"])
b.set_xlabel("Policy threshold $p$")
b.set_ylabel(r"$(f_A-f_B)(p)\,/\,(2\varepsilon_3)$")
for ax in (a, b):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
fig.tight_layout(w_pad=2.0)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, metadata={"CreationDate": None, "Creator": None, "Producer": None})
print("wrote paper/collision_pair.pdf")
print("RESULT: PASS" if ok else "RESULT: FAIL")
sys.exit(0 if ok else 1)
