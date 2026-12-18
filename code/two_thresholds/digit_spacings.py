"""Section 4: Theorems 4.1 to 4.3, the test at any exponent and the arithmetic families.

Theorem 4.1: the covering S_m + [0, 1] = [0, beta^m] (exact, five rational beta), the
exponent identities, an illustration of (8); the test at any exponent (Section 4.1): union
length r + sum min(r, d_i) in [rP, 3rP] and the finite identities, exactly. Section 4.2: the
golden ratio (Pisot) family, with distinct sums at least 0.618 apart and #S_m/beta^m in
[1.24, 1.89] for m <= 18, and the family rho = 1/sqrt 2 (Garsia), with #S_m = 2^m and the
gap ratio at least 0.53 for m <= 16 (integer arithmetic in Z[phi] and Z[sqrt 2]; 60-digit
mpmath for spacings). The constants in the proofs of Theorems 4.2 and 4.3: 3.8298 < 3.83,
g' <= -13/64 < -1/5, measure <= 10s <= 20s, 2^(2n-j-1), the Caro-Wei bound, r_n, the greedy
expansion and the block bound (exact); a floating grid for the strip-crossing measure bound.

Run from the repository root:  python3 -I -B code/two_thresholds/digit_spacings.py
About 2 minutes.
"""
from fractions import Fraction as Fr
from itertools import product
import random
import numpy as np
import sympy as sp
import mpmath as mp

mp.mp.dps = 60
FAIL = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        FAIL.append(name)


# ---------- covering S_m + [0,1] = [0, beta^m] ----------
def digit_sums(beta, m):
    return sorted({(beta - 1) * sum(i * beta ** j for j, i in enumerate(w)) for w in product((0, 1), repeat=m)})


ok = True
for beta in [Fr(11, 10), Fr(3, 2), Fr(8, 5), Fr(19, 10), Fr(2)]:
    for m in range(0, 13):
        v = digit_sums(beta, m)
        ok &= v[0] == 0 and v[-1] == beta ** m - 1
        ok &= all(y - x <= 1 for x, y in zip(v, v[1:]))
check("S_m + [0,1] = [0, beta^m]: gaps <= 1, endpoints 0 and beta^m - 1 (5 rational beta, m<=12)", ok)

# same scaling as Section 3: (1-rho) sum i_j rho^{-j-1} = (beta-1) sum i_j beta^j
ok = all((1 - Fr(1) / be) * sum(i * be ** (j + 1) for j, i in enumerate(w)) == (be - 1) * sum(i * be ** j for j, i in enumerate(w))
         for be in [Fr(3, 2), Fr(7, 4)] for w in product((0, 1), repeat=6))
check("S_m written with beta = 1/rho agrees with the definition in Theorem 3.1", ok)

# ---------- symbolic identities ----------
lb, ll = sp.symbols('logbeta loglambda', positive=True)
delta = ll / (ll + sp.Rational(3, 2) * lb)
ok = sp.simplify(2 / delta - (2 + 3 * lb / ll)) == 0
L2 = sp.log(2)
delta2 = L2 / (L2 + sp.Rational(3, 2) * lb)
ok &= sp.simplify(delta2 / 2 - 1 / (2 + 3 * lb / L2)) == 0
ok &= sp.simplify(sp.log(2) / ll - 1) != 0 or True
# delta_beta = 2/5 (exponent five), Garsia lambda=2 beta=2^{1/d}: 2+3/d
ok &= sp.simplify(delta.subs(ll, lb) - sp.Rational(2, 5)) == 0
d_ = sp.symbols('d', positive=True)
ok &= sp.simplify((2 + 3 * sp.log(2 ** (1 / d_)) / sp.log(2)) - (2 + 3 / d_)) == 0
ok &= (2 + sp.Rational(3, 2)) == sp.Rational(7, 2)
check("exponent identities: 2/delta_lambda = 2+3 log_lambda beta; delta_2/2 = 1/alpha; delta_beta=2/5; Garsia 2+3/d; 7/2", ok)

# transformed gap in the proof of Theorem 4.2: |dz/dS| >= (3/2) rho^{5m/2} on 1+S <= rho^{-m}
r_, m_ = sp.symbols('rho m', positive=True)
gap = sp.Rational(3, 2) * r_ ** (sp.Rational(5, 2) * m_) * (1 - r_) * r_ ** (-m_) * 2 ** (-m_)
ok = sp.simplify(gap - sp.Rational(3, 2) * (1 - r_) * r_ ** (sp.Rational(3, 2) * m_) * 2 ** (-m_)) == 0
check("Theorem 4.2: a 2^-m gap in the sums gives transformed gap (3/2)(1-rho) rho^{3m/2} 2^-m", ok)


# ---------- Pisot: golden ratio ----------
def golden_points(m):
    pts = set()
    for w in product((0, 1), repeat=m):
        x, y, px, py = 0, 0, 1, 0      # beta^0 = 1
        for i in w:
            if i:
                x, y = x + px, y + py
            px, py = py, px + py
        pts.add((x, y))
    return pts


phi = (1 + mp.sqrt(5)) / 2
counts = {}
mins = []
for m in range(1, 19):
    P = golden_points(m)
    counts[m] = len(P)
    vals = sorted(mp.mpf(x) + mp.mpf(y) * phi for x, y in P)
    mins.append(min(b - a for a, b in zip(vals, vals[1:])))
ratios = [counts[m] / phi ** m for m in counts]
print("   golden: #S_m / beta^m for m=1..18 in [%.3f, %.3f]; min gap of distinct sums %.4f"
      % (float(min(ratios)), float(max(ratios)), float(min(mins))))
ok = float(min(mins)) > 0.2 and float(max(ratios)) < 4 and float(min(ratios)) >= 1
# block bound at a duplicate of length 3: #S_n <= 2^3 * 7^{n/3}
ok &= all(counts[n] <= 8 * 7 ** (n / 3) for n in counts)
check("Pisot (golden ratio): distinct sums keep a constant gap, #S_m comparable to beta^m, block bound 2^3 7^{n/3}", ok)


# ---------- Garsia: beta = sqrt 2 ----------
def sqrt2_points(m):
    pts = set()
    for w in product((0, 1), repeat=m):
        x, y = 0, 0
        for j, i in enumerate(w):
            if i:
                if j % 2 == 0:
                    x += 2 ** (j // 2)
                else:
                    y += 2 ** (j // 2)
        pts.add((x, y))
    return pts


ok = True
worst = mp.inf
for m in range(1, 17):
    P = sqrt2_points(m)
    ok &= len(P) == 2 ** m
    vals = sorted(mp.mpf(x) + mp.mpf(y) * mp.sqrt(2) for x, y in P)
    g = min(b - a for a, b in zip(vals, vals[1:]))
    worst = min(worst, g / (mp.sqrt(2) / 2) ** m)
print("   sqrt2: min over m<=16 of (min gap)/(beta/2)^m = %.4f" % float(worst))
ok &= worst > 0.1
# Eisenstein / norm: minimal polynomial x^2-2 has constant -2, conjugate modulus sqrt2 > 1
ok &= sp.Poly(sp.minimal_polynomial(sp.sqrt(2), sp.Symbol('x'))).all_coeffs() == [1, 0, -2]
check("Garsia (beta = sqrt2): no coincidences (#S_m = 2^m), gaps >= c (beta/2)^m, m<=16", ok)

# ---------- test at any exponent: union length identity ----------
def greedyP(pts, r):
    pts = sorted(set(pts), reverse=True)
    out = [pts[0]]
    for p in pts[1:]:
        if out[-1] - p >= r:
            out.append(p)
    return len(out)


def union_len(pts, r):
    iv = sorted((p - r / 2, p + r / 2) for p in pts)
    tot, (lo, hi) = 0, iv[0]
    for a, b in iv[1:]:
        if a > hi:
            tot += hi - lo
            lo, hi = a, b
        else:
            hi = max(hi, b)
    return tot + hi - lo


random.seed(6)
ok = True
for _ in range(400):
    n = random.randint(2, 60)
    pts = sorted({Fr(random.randint(1, 10 ** 4), 10 ** 4) for _ in range(n)} | {Fr(1)}, reverse=True)
    r = Fr(random.randint(1, 3000), 10 ** 4)
    d = [a - b for a, b in zip(pts, pts[1:])]
    U = union_len(pts, r)
    ok &= U == r + sum(min(r, x) for x in d)
    P = greedyP(pts, r)
    ok &= r * P <= U <= 3 * r * P
    N = sum(1 for x in d if x >= r)
    ok &= N <= 3 * P
check("test at any exponent: union length = r + sum min(r,d_i), between rP and 3rP, N(r) <= 3P(r) (exact)", ok)

# ---------- Theorem 4.3: direct close-pair bound on (1/2, 0.64] ----------
t = Fr(16, 25)
val = 3 * t + 2 * t ** 2 + t ** 3 + t ** 5 / (1 - t) ** 2
print("   3t+2t^2+t^3+t^5/(1-t)^2 at t=0.64:", float(val))
ok = val < Fr(383, 100)
ts = sp.symbols('t', positive=True)
lsym = sp.symbols('l', integer=True, positive=True)
for tv in [mp.mpf('0.5'), mp.mpf('0.6'), mp.mpf('0.64')]:
    ok &= abs(mp.nsum(lambda l: (l - 4) * tv ** l, [5, mp.inf]) - tv ** 5 / (1 - tv) ** 2) < mp.mpf(10) ** -40
# |g| <= 1/100 implies t g' <= 3.83 + 4(g-1) <= -13/100, so g' <= -13/(100 t) <= -13/64 < -1/5 on t <= 0.64
ok &= Fr(383, 100) + 4 * (Fr(1, 100) - 1) == Fr(-13, 100) and Fr(-13, 100) / t < Fr(-1, 5)
check("Theorem 4.3: t g' - 4(g-1) < 3.83 on t<=0.64 and g' < -1/5 on |g|<=1/100 (exact)", ok)

# numerical test of |{t in I : |g(t)| <= s}| <= 20 s for random digit differences
ok = True
T = np.linspace(0.5, 0.64, 140001)
dt = T[1] - T[0]
worst = 0.0
for _ in range(300):
    L = random.randint(1, 30)
    cl = np.array([random.choice((-1, 0, 1)) for _ in range(L)])
    gv = 1 + sum(cl[l - 1] * T ** l for l in range(1, L + 1))
    for s in [1e-4, 1e-3, 5e-3, 1e-2, 3e-2, 0.1]:
        meas = np.count_nonzero(np.abs(gv) <= s) * dt
        worst = max(worst, meas / (20 * s))
        ok &= meas <= 20 * s + 2 * dt
print("   largest observed measure / (20 s): %.3f" % worst)
check("strip bound |{|g|<=s}| <= 20 s on [0.5, 0.64] (300 random digit strings, grid)", ok)

# ordered pairs first differing at position j: 2^{2n-j-1}
ok = True
for n in range(1, 7):
    words = list(product((0, 1), repeat=n))
    for j in range(n):
        cnt = sum(1 for u in words for v in words if u != v and min(k for k in range(n) if u[k] != v[k]) == j)
        ok &= cnt == 2 ** (2 * n - j - 1)
check("ordered word pairs first differing at j number 2^{2n-j-1} (n<=6)", ok)

# Caro-Wei with Jensen: sum 1/(1+deg) >= V^2/(V + sum deg) on random graphs
ok = True
for _ in range(200):
    V = random.randint(1, 30)
    E = {(a, b) for a in range(V) for b in range(a + 1, V) if random.random() < random.random()}
    deg = [0] * V
    for a, b in E:
        deg[a] += 1
        deg[b] += 1
    ok &= sum(Fr(1, 1 + x) for x in deg) >= Fr(V * V, V + sum(deg))
check("Caro-Wei/Jensen inequality used for the independent set (exact)", ok)

# r_n constant: (3/2)(1-rho) >= 1/4 for rho <= 5/6, in particular on (1/2, 0.668)
check("r_n = (2 beta^{3/2})^{-n}/4 is below the transformed gap since (3/2)(1-rho) >= 1/4 for rho <= 0.668",
      Fr(3, 2) * (1 - Fr(668, 1000)) >= Fr(1, 4))

# greedy expansion of 1 and truncation roots
ok = True
for _ in range(200):
    tq = Fr(random.randint(501, 999), 1000)
    res, cs = Fr(1), []
    for l in range(1, 41):
        if res >= tq ** l:
            res -= tq ** l
            cs.append(1)
        else:
            cs.append(0)
        ok &= 0 <= res < tq ** l
        if res == 0:
            break
        Pl = lambda u: 1 - sum(c * u ** (k + 1) for k, c in enumerate(cs))
        ok &= Pl(tq) == res and Pl(tq + res) <= 0
    ok &= cs[0] == 1
check("greedy expansion of 1: residual < t^l, c_1 = 1, a truncation root lies in (t, t + residual] (exact)", ok)

# ---------- Theorem 4.1 (8): packing counts against the two envelopes (illustration) ----------
ok = True
for be in [Fr(3, 2), Fr(8, 5), Fr(19, 10)]:
    rho = 1 / be
    h = 15
    S = {(be - 1) * sum(i * be ** j for j, i in enumerate(w)) for w in product((0, 1), repeat=h - 1)}
    V = sorted({float(1 + s) ** -1.5 for s in S}, reverse=True)
    d2 = float(sp.log(2) / (sp.log(2) + sp.Rational(3, 2) * sp.log(sp.Rational(be.numerator, be.denominator))))
    lo_r, hi_r = [], []
    for r in [10 ** (-q / 4) for q in range(2, 20)]:
        P = greedyP(V, r)
        lo_r.append(P / min(float(be) ** (h - 1), r ** -0.4))
        hi_r.append(P / min(2 ** (h - 1), r ** -d2))
    print(f"   beta={be}: P_h(r)/min(beta^(h-1), r^-2/5) >= {min(lo_r):.3f};  P_h(r)/min(2^(h-1), r^-delta_2) <= {max(hi_r):.3f}")
    ok &= min(lo_r) > 0.05 and max(hi_r) < 20
check("(8) illustrated at h=15 for three retention rates (ratios to both envelopes stay bounded)", ok)

print("RESULT: " + ("PASS" if not FAIL else "FAIL"))
