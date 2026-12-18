"""Figure 3: largest post-reform errors on the rank-adjustment path (Section 11.2).

The fifteen points of each panel are computed here, by the functions of
code/evidence/reform_benchmarks.py (loaded from that file; the same implementation that
recomputes the tables of Section 11.2): the two synthetic laws of Section 11.2, the
twelve-date threshold path, retention 0.65, the main transition (2), budgets k = 2, 4, 8, 16, 32,
three methods (equal-width bins, interpolated Chebyshev moments, the envelope code of
Theorem 2.1), and for each method and k the largest error from date four on over both laws,
separately for consumption C and household surplus W. Floating point (numpy).
Checks: the envelope errors stay within eps_k = 1/(2(1 + sqrt(2) k)^2) (Theorem 2.1, up to
2e-7 for the quadrature of W); the k = 8 values agree to six decimals with the rank-adjustment rows of
Table 3 (also checked in reform_benchmarks.py).
Left panel: C. Right panel: W. Both axes logarithmic. Black and grey, no colour.

Run from the repository root:  python3 -I -B code/figures/reform_path_errors.py
Writes paper/reform_path_errors.pdf (the file included by the paper). About 20 seconds.
"""
import importlib.util
import math
import os
import sys

import logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "paper", "reform_path_errors.pdf")
spec = importlib.util.spec_from_file_location("reform_benchmarks",
                                              os.path.join(HERE, "..", "evidence", "reform_benchmarks.py"))
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


KS = [2, 4, 8, 16, 32]
METHODS = [("bins", "Bins", "s", "0.45", (0, (5, 3))), ("moments", "Moments", "^", "0.45", "-"),
           ("envelope", "Envelope", "o", "black", "-")]
data = {}
within = True
for k in KS:
    res, extra = rb.rank_path(k, ("moments", "bins", "envelope"))
    data[k] = res
    within = within and extra <= 2e-7
    print(f"k = {k:2d}: " + "  ".join(f"{m} C {v[0]:.6f} W {v[1]:.6f}" for m, v in res.items()))
check("envelope errors within eps_k at every k (tolerance 2e-7)", within)
table_k8 = {"moments": (.050130, .015816), "bins": (.042224, .009354), "envelope": (.002761, .000718)}
check("k = 8 values equal the rank-adjustment rows of Table 3 to six decimals",
      all(round(data[8][m][0], 6) == c and round(data[8][m][1], 6) == w for m, (c, w) in table_k8.items()))
check("no failure inside the benchmark functions", not rb.FAIL)

# the Computer Modern fonts of the labels carry old font timestamps; silence that notice of fontTools
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm",
                     "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.9), sharey=True)
for ax, col, title in zip(axes, (0, 1), ("Consumption $C$", "Household surplus $W$")):
    for meth, name, mk, color, ls in METHODS:
        ax.loglog(KS, [data[k][meth][col] for k in KS], marker=mk, ms=4, color=color, ls=ls, lw=1.4,
                  label=name, mfc=color if meth != "moments" else "white")
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) for k in KS])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(2e-5, 0.3)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax.set_xlabel("Coordinates $k$")
    ax.set_title(title, fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
axes[0].set_ylabel("Largest reform error")
axes[0].legend(loc="lower left", frameon=False, fontsize=9)
fig.tight_layout(w_pad=1.5)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, metadata={"CreationDate": None, "Creator": None, "Producer": None})
print("wrote paper/reform_path_errors.pdf")
print("RESULT: PASS" if ok else "RESULT: FAIL")
sys.exit(0 if ok else 1)
