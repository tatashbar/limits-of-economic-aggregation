"""Section 5: the worked examples of the clearing economy.

(1) Opening of Section 5: phi(r) = r - mu f_{p,r} increases at rate >= 1 - beta and maps
    [0, 1] onto itself (random finite instances with f_{p,0} = f_{p,1} = 0), so the clearing
    price is unique.
(2) Paragraph "Stopping and scope": delta_p and (1 - p) delta_0 + p delta_1 have the same mean
    but transfers (p - x)_+ of 0 and p(1 - p) (exact); with only b = 0 and
    f = gamma r(1 - r)(p - x)_+, the only clearing price is 0.
(3) Paragraph "An economy with infinite free rank and finite actual rank" (Section 5.1):
    f_{j,r}(x) = r(1 - r) exp(-r x_j)/4, b = 1/2. The printed bounds M_f <= 5/16 and
    L_f <= 1/16 hold (on a dense grid the exact values are M_f = 1/4 and L_f = 1/27), and
    (1/16)/(1 - 5/16) = 1/11 exactly. The d-coordinate recursive code (store the d prices;
    after action j replace entry j by the price of a point mass at its old value) is
    simulated on random finitely supported laws and random policy words (floating point).

Run from the repository root:  python3 -I -B code/rank_tests/clearing_examples.py
About 5 seconds.
"""
import math
import random
from fractions import Fraction

random.seed(20261218)
ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and cond


def solve_increasing(phi, target, lo=0.0, hi=1.0, it=200):
    # phi strictly increasing on [lo, hi]
    for _ in range(it):
        mid = (lo + hi) / 2
        if phi(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# (1) clearing map, random instances: f_{p,r}(x) = beta * r(1-r) * h(x) * 4 with |h| <= 1/4 ... keep Lip_r <= beta
worst = 1e9
for trial in range(300):
    beta = random.uniform(0.05, 0.95)
    atoms = [random.uniform(-1, 1) for _ in range(5)]
    w = [random.random() for _ in range(5)]
    s = sum(w)
    w = [v / s for v in w]
    # f(r, a) = beta * a * r(1-r): |d/dr| = beta |a| |1-2r| <= beta
    mf = lambda r: sum(wi * beta * a * r * (1 - r) for wi, a in zip(w, atoms))
    phi = lambda r: r - mf(r)
    grid = [i / 400 for i in range(401)]
    for r1, r2 in zip(grid, grid[1:]):
        worst = min(worst, (phi(r2) - phi(r1)) / (r2 - r1) - (1 - beta))
    if abs(phi(0.0)) > 1e-15 or abs(phi(1.0) - 1) > 1e-15:
        worst = -1
check("phi increases at rate >= 1 - beta and phi(0)=0, phi(1)=1 (random instances)", worst > -1e-9)

# (2) transfers
for p in [Fraction(1, 7), Fraction(1, 3), Fraction(1, 2), Fraction(5, 6)]:
    mean_a = p
    mean_b = (1 - p) * 0 + p * 1
    tr_a = max(p - p, 0)
    tr_b = (1 - p) * max(p - 0, 0) + p * max(p - 1, 0)
    check(f"p={p}: equal means, transfers 0 and p(1-p)", mean_a == mean_b and tr_a == 0 and tr_b == p * (1 - p))

# only price zero when b = 0 and f = gamma r(1-r)(p-x)_+
for trial in range(200):
    gamma = random.uniform(0.01, 0.99)
    p = random.random()
    atoms = [random.random() for _ in range(4)]
    w = [random.random() for _ in range(4)]
    s = sum(w)
    w = [v / s for v in w]
    m = sum(wi * max(p - a, 0) for wi, a in zip(w, atoms))
    # r = gamma r(1-r) m  <=>  r (1 - gamma (1-r) m) = 0 ; second factor > 0 on [0,1]
    sec = [1 - gamma * (1 - r / 100) * m for r in range(101)]
    if min(sec) <= 0:
        only_zero = False
        break
else:
    only_zero = True
check("b = 0, f = gamma r(1-r)(p-x)_+: the only clearing price in [0,1] is r = 0", only_zero)

# (3) free-rank example
fr = lambda r, x: r * (1 - r) * math.exp(-r * x) / 4
dfr = lambda r, x: ((1 - 2 * r) - x * r * (1 - r)) * math.exp(-r * x) / 4
dfx = lambda r, x: -r * r * (1 - r) * math.exp(-r * x) / 4
G = 600
Mf = max(abs(dfr(i / G, j / G)) for i in range(G + 1) for j in range(G + 1))
Lf = max(abs(dfx(i / G, j / G)) for i in range(G + 1) for j in range(G + 1))
print("grid sup |d f/d r| =", Mf, " grid sup |d f/d x| =", Lf)
check("M_f = 1/4 on the grid (attained at r in {0,1}, x = 0), so M_f <= 5/16", abs(Mf - 0.25) < 1e-12 and Mf <= 5 / 16)
check("L_f = 1/27 on the grid (r = 2/3, x = 0), so L_f <= 1/16", abs(Lf - 1 / 27) < 1e-6 and Lf <= 1 / 16)
check("(1/16)/(1 - 5/16) = 1/11 exactly", Fraction(1, 16) / (1 - Fraction(5, 16)) == Fraction(1, 11))
check("sharper: (1/27)/(1 - 1/4) = 4/81 < 1/11", Fraction(1, 27) / (1 - Fraction(1, 4)) == Fraction(4, 81) < Fraction(1, 11))


def price(law, j):
    # law: list of (weight, point in [0,1]^d); clearing r = 1/2 + mu f_{j,r}
    return solve_increasing(lambda r: r - sum(wt * fr(r, x[j]) for wt, x in law), 0.5)


def psi(sv):
    sv = min(max(sv, 0.0), 1.0)
    return solve_increasing(lambda r: r - fr(r, sv), 0.5)


d = 3
maxerr = 0.0
prange = [1, 0]
for trial in range(150):
    law = []
    for _ in range(5):
        law.append((random.random(), [random.random() for _ in range(d)]))
    s = sum(wt for wt, _ in law)
    law = [(wt / s, x) for wt, x in law]
    code = [price(law, j) for j in range(d)]
    for step in range(6):
        j = random.randrange(d)
        actual = price(law, j)
        prange = [min(prange[0], actual), max(prange[1], actual)]
        maxerr = max(maxerr, abs(actual - code[j]))
        # transition: x_j <- r for every type
        law = [(wt, x[:j] + [actual] + x[j + 1:]) for wt, x in law]
        code = code[:j] + [psi(code[j])] + code[j + 1:]
print("max |predicted - actual price| over random paths:", maxerr, " observed price range:", prange)
check("d stored prices give exact recursion (to bisection accuracy)", maxerr < 1e-12)
check("prices lie in [1/2, 1/2 + 1/16]", prange[0] >= 0.5 - 1e-15 and prange[1] <= 0.5 + 1 / 16)
# psi nonexpansive: |psi'| <= L_f/(1 - M_f) = 4/81
pts = [i / 200 for i in range(201)]
lip = max(abs(psi(b) - psi(a)) / (b - a) for a, b in zip(pts, pts[1:]))
check("update entry map psi is nonexpansive (slope <= 4/81)", lip <= 4 / 81 + 1e-9)

print("RESULT: PASS" if ok else "RESULT: FAIL")
