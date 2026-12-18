"""The first grid calculation (Section 1.2) and the finite-grid rank table (Table 1, Section 11.2).

On the nine states x = i/8 with the downward shift i -> (i-1)_+ as the transition, the single
threshold p = 1/8 gives ranks 1, 2, ..., 8 of the report functions (modulo constants) in
successive periods; the identity transition with p = 1 gives rank 1; all grid thresholds
together give 8. Exact rational elimination (sympy).

Run from the repository root:  python3 -I -B code/evidence/grid_ranks.py
About 5 seconds.
"""
from fractions import Fraction as Fr
import sympy as sp

FAIL = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        FAIL.append(name)


X = [Fr(i, 8) for i in range(9)]
hinge = lambda p: [max(p - x, 0) for x in X]
shift = lambda v: [v[max(i - 1, 0)] for i in range(9)]      # (K v)(i) = v((i-1)_+)
ident = lambda v: list(v)


def rank_mod_const(cols):
    M = sp.Matrix([[c[i] for c in cols] + [1] for i in range(9)])
    return M.rank() - 1


def ranks(outcomes, K, hs):
    out = []
    for h in hs:
        cols = []
        cur = [list(v) for v in outcomes]
        for _ in range(h):
            cols += cur
            cur = [K(v) for v in cur]
        out.append(rank_mod_const(cols))
    return out


hs = list(range(1, 11))
r1 = ranks([hinge(Fr(1))], ident, hs)
r2 = ranks([hinge(Fr(1, 8))], shift, hs)
r3 = ranks([hinge(x) for x in X if x > 0], ident, hs)
print("   p=1 identity:", r1)
print("   p=1/8 shift :", r2)
print("   all grid thresholds identity:", r3)
check("p=1/8 with the downward shift: ranks 1,2,...,8 then 8", r2 == [1, 2, 3, 4, 5, 6, 7, 8, 8, 8])
check("p=1 identity: rank 1; all grid thresholds identity: rank 8", r1 == [1] * 10 and r3 == [8] * 10)
print("RESULT: " + ("PASS" if not FAIL else "FAIL"))
