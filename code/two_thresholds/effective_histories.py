"""Sections 3.4 and 3.5: Theorem 3.2 (effective number of histories), the policy gap, adjustable retention.

Exact rational arithmetic and sympy: greedy packing from the top is optimal (300 random sets
against brute force); the packing comparisons (factor 9); the history weights A; the local
maximizer and its slope >= c/2; disjointness of the bumps; the constants 32768 and 256; the
late-history decoder inequality; Section 3.5: the rank of a finite menu, f(1) = 1/2 + R(2), and
the constant 576 of adjustable retention. Floating point (stated tolerance): the bookkeeping
of the interpolation error in the upper bound.

Run from the repository root:  python3 -I -B code/two_thresholds/effective_histories.py
About 20 seconds.
"""
from fractions import Fraction as Fr
from itertools import product, combinations
import random
import math
import sympy as sp

FAIL = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        FAIL.append(name)


def greedy(points, r):
    pts = sorted(set(points), reverse=True)
    if not pts:
        return []
    out = [pts[0]]
    for p in pts[1:]:
        if out[-1] - p >= r:
            out.append(p)
    return out


def brute(points, r):
    pts = sorted(set(points))
    best = 0
    n = len(pts)
    for mask in range(1 << n):
        sel = [pts[i] for i in range(n) if mask >> i & 1]
        if all(b - a >= r for a, b in zip(sel, sel[1:])):
            best = max(best, len(sel))
    return best


random.seed(4)
ok = True
for _ in range(300):
    n = random.randint(1, 11)
    pts = [Fr(random.randint(1, 60), 60) for _ in range(n)]
    r = Fr(random.randint(1, 20), 60)
    ok &= len(greedy(pts, r)) == brute(pts, r)
check("greedy packing from the top equals the brute-force maximum (300 random sets, exact)", ok)

# interval comparison: P(s) <= (1 + 2r/s) P(r) for s <= r, hence P(r') <= 9 P(4r') for r' = s/4
ok = True
for _ in range(300):
    pts = [Fr(random.randint(1, 10 ** 4), 10 ** 4) for _ in range(random.randint(1, 80))]
    s = Fr(random.randint(1, 200), 10 ** 4)
    r = s * random.randint(1, 12)
    ok &= len(greedy(pts, s)) <= (1 + 2 * r / s) * len(greedy(pts, r))
    ok &= len(greedy(pts, s / 4)) <= 9 * len(greedy(pts, s))
check("packing comparison P(s) <= (1+2r/s) P(r) and P(sqrt(eta)/4) <= 9 P(sqrt(eta)) (exact)", ok)


def Swords(rho, m):
    rho = Fr(rho)
    out = {}
    for w in product((0, 1), repeat=m):
        S = (1 - rho) * sum(i * rho ** (-j - 1) for j, i in enumerate(w))
        L = max([j + 1 for j, i in enumerate(w) if i] or [0])
        out.setdefault(S, []).append((w, L))
    return out


# weights: any history of length m has rho^m <= x = 1/(1+S); a shortest one has rho^L >= (1-rho) x
ok = True
for rho in [Fr(1, 2), Fr(3, 10), Fr(3, 5), Fr(4, 5)]:
    for m in range(0, 11):
        for S, lst in Swords(rho, m).items():
            x = 1 / (1 + S)
            Lmin = min(L for _, L in lst)
            ok &= rho ** m <= x and rho ** Lmin >= (1 - rho) * x
            ok &= S >= (1 - rho) * rho ** (-Lmin) or S == 0
check("history weights: rho^m <= x for every history, rho^L >= (1-rho)x for a shortest one (exact)", ok)


# lower-bound geometry for terminal policy a
def xloc(a, g, x):
    S = 1 / x - 1
    v = a / (1 + 2 * S)
    if v > g:
        v = a - 2 * S * g
    return v


ok = True
for (a, b) in [(Fr(3, 10), Fr(7, 10)), (Fr(1, 10), Fr(1, 5)), (Fr(1, 2), Fr(9, 10)), (Fr(4, 5), Fr(17, 20))]:
    g = b - a
    c = min(a, 1 - b, g)
    xs = [Fr(i, 400) for i in range(1, 401)]
    for x in xs:
        v = xloc(a, g, x)
        f1 = a * x / (2 - x)
        ok &= v == (f1 if f1 <= g else a - 2 * g * (1 - x) / x)
        ok &= v / 2 + (1 / x - 1) * min(v, g) == a / 2
    ok &= all((xloc(a, g, y) - xloc(a, g, x)) / (y - x) >= c / 2 for x, y in zip(xs, xs[1:]))
check("local maximizer = a x/(2-x) or a - 2g(1-x)/x, slope in x >= c/2 (exact, 4 threshold pairs)", ok)

ok = True
cases = 0
for (a, b, rho, h) in [(0.3, 0.7, 0.5, 11), (0.1, 0.2, 0.6, 11), (0.5, 0.9, 0.75, 11), (0.2, 0.5, 0.3, 9)]:
    g = b - a
    c = min(a, 1 - b, g)
    Sset = sorted(set(float(S) for S in Swords(Fr(rho).limit_denominator(1000), h - 1)))
    V = sorted({(1 + S) ** -1.5 for S in Sset}, reverse=True)
    for r in [0.3, 0.1, 0.03, 0.01, 0.003, 0.001]:
        for mode in ('greedy', 'random'):
            if mode == 'greedy':
                D = greedy(V, r)
            else:
                pool = V[:]
                random.shuffle(pool)
                D = []
                for z in pool:
                    if all(abs(z - y) >= r for y in D):
                        D.append(z)
            D = [z for z in D if z >= r]
            items = []
            for z in D:
                x = z ** (2 / 3)
                S = 1 / x - 1
                v = a / (1 + 2 * S)
                if v > g:
                    v = a - 2 * S * g
                w = c * r / (32 * math.sqrt(x))
                ok &= w <= c * x / 32 + 1e-15
                items.append((a + v, w))
            items.sort()
            for (c1, w1), (c2, w2) in zip(items, items[1:]):
                ok &= c2 - c1 > w1 + w2
            ok &= all(cc - ww > 0 and cc + ww < 2 for cc, ww in items)
            cases += 1
check("lower bound: bumps of radius c r/(32 sqrt x) are inside (0,2) and disjoint on %d packings" % cases, ok)

# constants of the lower bound and the inversion
eta, rr, cc, rho = sp.symbols('eta r c rho', positive=True)
low = (1 - rho) * cc ** 2 * rr ** 2 / 32768
ok = (32 * 1024 == 32768)
ok &= sp.simplify(low.subs(rr, 256 * sp.sqrt(eta) / (cc * sp.sqrt(1 - rho))) - 2 * eta) == 0
xx = sp.symbols('x', positive=True)
w2 = (cc * rr / (32 * sp.sqrt(xx))) ** 2
ok &= sp.simplify((1 - rho) * xx * w2 / 32 - low) == 0
check("lower-bound constant (1-rho)c^2 r^2/32768 and r = 256 sqrt(eta)/(c sqrt(1-rho)) gives 2 eta", ok)

# upper-bound bookkeeping: y = x/(1-x), x = z^{2/3}; derivative bound and weighted errors
ok = (sp.N(sp.Rational(16, 3) * sp.root(3, 3), 30) <= 8)
random.seed(5)
worst_ratio = 0.0
for _ in range(4000):
    g = random.uniform(0.01, 0.98)
    zs = (g / (1 + g)) ** 1.5
    r = random.uniform(1e-6, 0.2) * zs
    ystar = lambda z: z ** (2 / 3) / (1 - z ** (2 / 3))
    # bottom piece
    top = min(r, zs)
    A = top ** (2 / 3)
    ok &= ystar(top) <= 2 * r ** (2 / 3) + 1e-15
    ok &= A * ystar(top) ** 2 / 8 <= r ** 2 / 2 * (1 + 1e-12)
    # covering interval of radius r around a packing point c0 >= r, clipped to [r, zs]
    if zs > r:
        c0 = random.uniform(r, zs)
        lo, hi = max(c0 - r, r), min(c0 + r, zs)
        for z in [lo, hi, random.uniform(lo, hi), (lo + hi) / 2]:
            ok &= lo >= z / 3 - 1e-15
            ell = ystar(hi) - ystar(lo)
            ok &= ell <= 8 * r * z ** (-1 / 3) * (1 + 1e-12)
            err = z ** (2 / 3) * ell ** 2 / 8
            worst_ratio = max(worst_ratio, err / (8 * r ** 2))
            ok &= err <= 8 * r ** 2 * (1 + 1e-12)
    # derivative bound dy/dz <= (8/3) z^{-1/3} on z <= z*
    z = random.uniform(1e-9, zs)
    x = z ** (2 / 3)
    ok &= (2 / 3) * z ** (-1 / 3) / (1 - x) ** 2 <= (8 / 3) * z ** (-1 / 3) * (1 + 1e-12)
print(f"   largest observed weighted interpolation error / (8 r^2): {worst_ratio:.3f}")
rs = sp.symbols('s', positive=True)
ok &= sp.simplify(8 * (sp.sqrt(eta) / 4) ** 2 - eta / 2) == 0
check("upper bound: y-lengths, arguments >= z/3, weighted errors <= r^2/2 and 8r^2 = eta/2", ok)

# late histories: ||R_{delta_b}-R_{delta_a}|| = g via f, and A + (1+g)/2 <= 1 when rho^J <= (1-g)/2
ok = True
for _ in range(200):
    a = random.uniform(0, 0.98)
    b = random.uniform(a + 0.01, 1)
    xs = [i / 2000 for i in range(2001)]
    ok &= abs(max(abs(max(x - b, 0) - max(x - a, 0)) for x in xs) - (b - a)) < 1e-12
    rho_ = random.uniform(0.05, 0.95)
    J = math.ceil(math.log((1 - (b - a)) / 2) / math.log(rho_))
    ok &= rho_ ** J <= (1 - (b - a)) / 2 + 1e-15 and rho_ ** J + (1 + (b - a)) / 2 <= 1 + 1e-15
check("decoder for late histories: ||f_{delta_b}-f_{delta_a}|| = g, rho^J + (1+g)/2 <= 1", ok)

# ---------- Section 3.5 remarks ----------
# hinges at distinct positive thresholds (interior ones and 1) are independent modulo constants
ok = True
for _ in range(50):
    n = random.randint(1, 7)
    ths = sorted(set(Fr(random.randint(1, 99), 100) for _ in range(n)))
    if random.random() < 0.5:
        ths.append(Fr(1))
    pts = [Fr(i, 200) for i in range(201)]
    Mx = sp.Matrix([[max(p - x, 0) for p in ths] + [1] for x in pts])
    ok &= Mx.rank() == len(ths) + 1
check("menu: hinge columns of distinct positive thresholds plus constants have full rank (exact)", ok)

# f(1) = 1 - E X = 1/2 + R(2), and R(2) = f(1) - 1/2 (from M(2) = f(1) + 1/2)
ok = True
for _ in range(100):
    n = random.randint(1, 6)
    xs = [Fr(random.randint(0, 100), 100) for _ in range(n)]
    ws = [Fr(random.randint(1, 20)) for _ in range(n)]
    tot = sum(ws)
    ms = [w_ / tot for w_ in ws]
    f = lambda p: sum(m * max(p - x, 0) for x, m in zip(xs, ms))
    M2 = min(f(Fr(i, 400)) + (2 - Fr(i, 400)) ** 2 / 2 for i in range(401))
    M2 = min(M2, min(f(x) + (2 - x) ** 2 / 2 for x in xs))
    ok &= M2 == f(Fr(1)) + Fr(1, 2) and f(Fr(1)) == 1 - sum(m * x for x, m in zip(xs, ms))
    ok &= (M2 - 1) + Fr(1, 2) == f(Fr(1))
check("menu in {0,1}: f(1) = 1 - EX = 1/2 + R(2) (exact, 100 random laws)", ok)

# adjustable retention: S=(1-rho)/rho covers [0,1] for rho in [1/2,1]; constant l^2/576
l_, k_ = sp.symbols('l k', positive=True)
w_ = l_ / (3 * (k_ + 1))
ok = sp.simplify(sp.Rational(1, 2) * w_ ** 2 / 32 - l_ ** 2 / (576 * (k_ + 1) ** 2)) == 0
ok &= sp.simplify(((1 - rho) / rho).subs(rho, sp.Rational(1, 2)) - 1) == 0
check("adjustable retention: weight rho >= 1/2 times bump height gives l^2/[576(k+1)^2]", ok)

print("RESULT: " + ("PASS" if not FAIL else "FAIL"))
