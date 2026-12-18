"""Sections 3.1 to 3.3: Theorem 3.1 (two thresholds) and the recursive decoder.

Exact rational arithmetic: the history counts and d_h = 2 #S_{h-1}; d_10 = 1,024 at rho = 1/2;
d_4 = 14 at rho = (sqrt 5 - 1)/2, where the words 110 and 001 give the same sum; the formula for
D_p; (6) and (7); the spacing of the centres; the storage count of the decoder; the grouping
and interval lengths; the constant 12^alpha. Floating point (a grid of step 1e-5 on [0, 2]):
simulations of the exact list, of the shift identity (6), of the bump perturbation, and of the
recursive decoder of Section 3.3 against its error bound rho^(5M)/[8(1 - rho)^5].

Run from the repository root:  python3 -I -B code/two_thresholds/history_dimension.py
About 30 seconds.
"""
from fractions import Fraction as Fr
from itertools import product
import random
import numpy as np
import sympy as sp

FAIL = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        FAIL.append(name)


def Svals(rho, m):
    rho = Fr(rho)
    return {(1 - rho) * sum(i * rho ** (-j - 1) for j, i in enumerate(w)) for w in product((0, 1), repeat=m)}


# ---------- 1. counts ----------
ok = all(len(Svals(Fr(1, 2), m)) == 2 ** m for m in range(0, 13))
d10 = 2 * len(Svals(Fr(1, 2), 9))
check("rho=1/2: #S_m = 2^m (m<=12); d_10 = %d" % d10, ok and d10 == 1024)

# golden ratio: beta^2 = beta + 1, represent sum_j i_j beta^(j+1) as (x, y) meaning x + y*beta
def golden_count(m):
    pts = set()
    for w in product((0, 1), repeat=m):
        x, y = 0, 0
        px, py = 0, 1  # beta^1 = 0 + 1*beta
        for i in w:
            if i:
                x, y = x + px, y + py
            px, py = py, px + py  # multiply by beta: (px + py b) b = py + (px+py) b
        pts.add((x, y))
    return len(pts)


def golden_word(w):
    x, y, px, py = 0, 0, 0, 1
    for i in w:
        if i:
            x, y = x + px, y + py
        px, py = py, px + py
    return (x, y)


check("golden ratio: strings 110 and 001 have the same S", golden_word((1, 1, 0)) == golden_word((0, 0, 1)))
check("golden ratio: #S_3 = 7, so d_4 = 14", 2 * golden_count(3) == 14)

# ---------- 2. rho <= 1/2: distinct strings differ by at least one ----------
ok = True
for rho in [Fr(1, 2), Fr(2, 5), Fr(1, 3), Fr(3, 10), Fr(1, 4)]:
    for m in range(1, 11):
        v = sorted(Svals(rho, m))
        ok &= len(v) == 2 ** m and min(b - a for a, b in zip(v, v[1:])) >= 1 if m > 0 else True
        ok &= max(v) == rho ** (-m) - 1   # 1 + S <= rho^-m with equality at the all-ones word
check("rho<=1/2: gaps in S_m at least 1, max S = rho^-m - 1 (5 values, m<=10)", ok)


# ---------- 3. D_p formula (exact) ----------
def IQdelta(q, s):
    if s <= q:
        return s * s / 2
    if s <= q + 1:
        return q * q / 2 + q * (s - q)
    return q * q / 2 + q + ((s - 1) ** 2 - q * q) / 2


def Rdelta(q, s):
    return s * s / 4 - IQdelta(q, s)


def Bp(p, s):
    return s * s / 4 - (s - p) ** 2 / 2


def Dp_def(p, o, s):
    return max(p - o, 0) - Rdelta(o, s) - Bp(p, s)


def Dp_closed(x, g):
    return x * x / 2 if x <= g else g * g / 2 + g * (x - g)


random.seed(2)
ok = True
for _ in range(200):
    a = Fr(random.randint(1, 98), 100)
    b = Fr(random.randint(int(a * 100) + 1, 99), 100)
    g = b - a
    for _ in range(10):
        xl = Fr(random.randint(0, 1000), 1000)
        ok &= Dp_def(a, b, a + xl) == Dp_closed(xl, g)          # p = a, x from left end of I_a
        ok &= Dp_def(b, a, b + 1 - xl) == Dp_closed(xl, g)      # p = b, x from right end of I_b
    # R_delta_p + B_p = 0 on I_p
    for _ in range(5):
        s = a + Fr(random.randint(0, 1000), 1000)
        ok &= Rdelta(a, s) + Bp(a, s) == 0
check("D_p(x) = int_0^x min(t,g)dt in local coordinates; R_{delta_p}+B_p = 0 on I_p (exact, 200 pairs)", ok)


# ---------- 4. spacing of the centers (exact) ----------
def center(p, a, b, S):
    g = b - a
    rp = a if p == 'a' else 1 - b
    x = rp / (1 + 2 * S)
    if x > g:
        x = rp - 2 * S * g
    return (a + x) if p == 'a' else (b + 1 - x)


ok = True
for (a, b, rho) in [(Fr(3, 10), Fr(7, 10), Fr(1, 2)), (Fr(1, 10), Fr(1, 5), Fr(2, 5)),
                    (Fr(1, 2), Fr(9, 10), Fr(1, 3)), (Fr(1, 5), Fr(3, 4), Fr(1, 2))]:
    g = b - a
    c = min(a, 1 - b, g)
    for m in range(0, 9):
        Sm = sorted(Svals(rho, m))
        ga = sorted(center('a', a, b, S) for S in Sm)
        gb = sorted(center('b', a, b, S) for S in Sm)
        sep = c * rho ** (2 * m) / 2
        w = c * rho ** (2 * m) / 8
        if m > 0:
            ok &= min(y - x for x, y in zip(ga, ga[1:])) >= sep
            ok &= min(y - x for x, y in zip(gb, gb[1:])) >= sep
        ok &= max(ga) <= 2 * a and min(gb) >= 2 * b
        ok &= min(ga) - w > 0 and max(gb) + w < 2 and min(gb) - max(ga) >= 2 * w
        # each center solves (7)
        for S in Sm:
            xa = center('a', a, b, S) - a
            ok &= xa / 2 + S * min(xa, g) == a / 2
            xb = b + 1 - center('b', a, b, S)
            ok &= xb / 2 + S * min(xb, g) == (1 - b) / 2
check("(7): centers solve the equation; same-list separation >= c rho^{2m}/2; lists and ends fit w (exact)", ok)

# bump curvature: phi(t) = (1-t^2)^2, |phi''| <= 8 on [-1,1] so |R''| <= 8/32 = 1/4
tt = sp.symbols('t', real=True)
phi2 = sp.diff((1 - tt ** 2) ** 2, tt, 2)
crit = [sp.Integer(-1), sp.Integer(1), sp.Integer(0)]
check("bump: max |phi''| on [-1,1] is 8, so |R''| <= 1/4; phi'(+-1)=0",
      max(abs(phi2.subs(tt, v)) for v in crit) == 8 and sp.diff((1 - tt ** 2) ** 2, tt).subs(tt, 1) == 0)

# ---------- 5. storage count and constants ----------
ok = all(2 ** (M - 1) + 2 * sum(2 ** (j - 1) for j in range(1, M + 1)) + 2 <= 3 * 2 ** M for M in range(1, 60))
check("decoder storage 2^{M-1} + 2 sum 2^{j-1} + 2 <= 3*2^M (M=1..59)", ok)

rr, MM = sp.symbols('rho M', positive=True)
E = rr ** (4 * MM) / (8 * (1 - rr) ** 4)
check("rho^M E/(1-rho) = rho^{5M}/[8(1-rho)^5]",
      sp.simplify(rr ** MM * E / (1 - rr) - rr ** (5 * MM) / (8 * (1 - rr) ** 5)) == 0)


def groups(rho, M, m):
    """length-m strings grouped by digits at positions m-1 .. m-(2M-m)."""
    rho = Fr(rho)
    nfix = 2 * M - m
    nfree = m - nfix
    out = {}
    for w in product((0, 1), repeat=m):
        if w[m - 1] != 1:
            continue
        key = w[nfree:]
        S = (1 - rho) * sum(i * rho ** (-j - 1) for j, i in enumerate(w))
        out.setdefault(key, []).append(S)
    return out


ok = True
for rho in [Fr(1, 2), Fr(2, 5), Fr(1, 3), Fr(3, 5), Fr(4, 5)]:
    for M in range(1, 5):
        bound = rho ** (2 * M) / (1 - rho) ** 2
        for m in range(M, 2 * M):
            G = groups(rho, M, m)
            ok &= len(G) == 2 ** (2 * M - m - 1)
            for key, Ss in G.items():
                ok &= (max(Ss) - min(Ss)) <= rho ** (-(2 * m - 2 * M))
                ok &= min(Ss) >= (1 - rho) * rho ** (-m)
                ok &= (1 / min(Ss) - 1 / max(Ss)) <= bound
        ok &= 1 / ((1 - rho) * rho ** (-2 * M)) <= bound   # final interval [0, y_2M]
check("grouping: 2^{2M-m-1} groups, S-variation <= rho^{-(2m-2M)}, y-length <= rho^{2M}/(1-rho)^2", ok)

# constant 12^alpha: k in [6*2^M, 12*2^M) gives rho^{5M} <= 12^alpha (k+1)^{-alpha}  (alpha = 5 log2(1/rho))
ok = True
for M in range(1, 16):
    for k in range(6 * 2 ** M, 12 * 2 ** M):
        ok &= (k + 1) <= 12 * 2 ** M          # equivalent to (2^M)^{-alpha} <= 12^alpha (k+1)^{-alpha}
check("upper constant 12^alpha/[8(1-rho)^5] covers every k with M = floor(log2(k/6))", ok)

# ---------- 6. simulations on a grid ----------
N = 200001
S = np.linspace(0.0, 2.0, N)


def law_R(xs, ms):
    xs = np.asarray(xs, float)
    ms = np.asarray(ms, float)
    o = np.argsort(xs)
    xs, ms = xs[o], ms[o]
    cum = np.concatenate([[0.0], np.cumsum(ms)])
    tops = xs + cum[1:]
    j = np.searchsorted(tops, S, side='left')
    jj = np.minimum(j, len(xs) - 1)
    xc = S - cum[j]
    Q = np.where((j < len(xs)) & (xc >= xs[jj]), xs[jj], np.clip(xc, 0, 1))
    f = lambda q: np.sum(ms[None, :] * np.maximum(np.asarray(q)[:, None] - xs[None, :], 0), axis=1)
    return f(Q) + (S - Q) ** 2 / 2 - S ** 2 / 4, f


def Rdelta_vec(q):
    IQ = np.where(S <= q, S ** 2 / 2, np.where(S <= q + 1, q * q / 2 + q * (S - q), q * q / 2 + q + ((S - 1) ** 2 - q * q) / 2))
    return S ** 2 / 4 - IQ


class Econ:
    def __init__(self, a, b, rho):
        self.a, self.b, self.rho = a, b, rho
        self.g = b - a
        self.Rd = {'a': Rdelta_vec(a), 'b': Rdelta_vec(b)}
        self.idx, self.B, self.D, self.c, self.zero = {}, {}, {}, {}, {}
        for p, pv, ov, o in (('a', a, b, 'b'), ('b', b, a, 'a')):
            sel = np.where((S >= pv - 1e-12) & (S <= pv + 1 + 1e-12))[0]
            self.idx[p] = sel
            Bv = S[sel] ** 2 / 4 - (S[sel] - pv) ** 2 / 2
            self.B[p] = Bv
            self.c[p] = max(pv - ov, 0)
            self.D[p] = self.c[p] - self.Rd[o][sel] - Bv
            self.zero[p] = sel[0] if p == 'a' else sel[-1]

    def Phi(self, p, R, Sv):
        if Sv == np.inf:
            return R[self.zero[p]] + (self.B[p][0] if p == 'a' else self.B[p][-1])
        return np.max(R[self.idx[p]] + self.B[p] - Sv * self.D[p])

    def step(self, R, u):
        return self.rho * R + (1 - self.rho) * self.Rd[u]


random.seed(3)
np.random.seed(3)  # fixed seed for the Dirichlet weights as well, so that the saved output is reproducible
# 6a. shift identity (6) and Phi_{p,0} = f(p)
ok = True
E1 = Econ(0.3, 0.7, 0.55)
for _ in range(6):
    n = random.randint(1, 5)
    R, f = law_R([random.random() for _ in range(n)], [w / s for s in [1] for w in np.random.dirichlet(np.ones(n))])
    for p in 'ab':
        ok &= abs(E1.Phi(p, R, 0.0) - f(np.array([E1.a if p == 'a' else E1.b]))[0]) < 1e-8
        for Sv in [0.0, 0.3, 1.7, 5.0]:
            for u in 'ab':
                i = 1 if u != p else 0
                lhs = E1.Phi(p, E1.step(R, u), Sv)
                rhs = E1.rho * E1.Phi(p, R, (Sv + (1 - E1.rho) * i) / E1.rho) + (1 - E1.rho) * i * E1.c[p]
                ok &= abs(lhs - rhs) < 1e-12
        # features in [-1/2, 1]
        for Sv in [0.0, 2.0, 50.0]:
            v = E1.Phi(p, R, Sv)
            ok &= -0.5 - 1e-12 <= v <= 1 + 1e-12
check("shift identity (6), Phi_{p,0}(R) = f(p), features in [-1/2,1] (grid, random laws)", ok)

# 6b. exact list at finite horizon reproduces every report
ok = True
for (a, b, rho, h) in [(0.3, 0.7, 0.5, 5), (0.2, 0.6, 0.62, 5), (0.25, 0.8, 0.35, 4)]:
    E2 = Econ(a, b, rho)
    words = list(product((0, 1), repeat=h - 1))
    Sw = {w: (1 - rho) * sum(i * rho ** (-j - 1) for j, i in enumerate(w)) for w in words}
    for trial in range(3):
        n = random.randint(1, 4)
        R, f = law_R([random.random() for _ in range(n)], list(np.random.dirichlet(np.ones(n))))
        code = {(p, w): E2.Phi(p, R, Sw[w]) for p in 'ab' for w in words}
        for t in range(h):
            u = random.choice('ab')
            truth = E2.Phi(u, R, 0.0)
            rep = code[(u, tuple([0] * (h - 1)))]
            ok &= abs(rep - truth) < 1e-10
            new = {}
            for p in 'ab':
                i = 1 if u != p else 0
                for w in words:
                    w2 = (i,) + w[:-1]
                    if w[-1] == 1:
                        new[(p, w)] = 0.0     # index outside S_{h-1}: written as zero
                    else:
                        new[(p, w)] = rho * code[(p, w2)] + (1 - rho) * i * E2.c[p]
            code = new
            R = E2.step(R, u)
check("exact list of 2#S_{h-1} entries reproduces every report up to date h-1 (grid)", ok)

# 6c. bump perturbation moves each feature by w^2 u_j / 32
ok = True
a, b, rho, m = 0.3, 0.7, 0.5, 2
E3 = Econ(a, b, rho)
c = min(a, 1 - b, b - a)
w = c * rho ** (2 * m) / 8
Sm = sorted(float(x) for x in Svals(Fr(1, 2), m))
cent = [center('a', Fr(3, 10), Fr(7, 10), Fr(Sv).limit_denominator(10 ** 6)) for Sv in Sm] + \
       [center('b', Fr(3, 10), Fr(7, 10), Fr(Sv).limit_denominator(10 ** 6)) for Sv in Sm]
cent = [float(x) for x in cent]
uvec = [random.uniform(-1, 1) for _ in cent]
Ru = np.zeros_like(S)
for cj, uj in zip(cent, uvec):
    Ru += w ** 2 / 32 * uj * np.maximum(1 - ((S - cj) / w) ** 2, 0) ** 2
d2 = np.diff(Ru, 2) / (S[1] - S[0]) ** 2
ok &= np.max(np.abs(d2)) <= 0.25 + 1e-6
Z = np.zeros_like(S)
for j, Sv in enumerate(Sm):
    ok &= abs(E3.Phi('a', Ru, Sv) - E3.Phi('a', Z, Sv) - w ** 2 / 32 * uvec[j]) < 1e-12
    ok &= abs(E3.Phi('b', Ru, Sv) - E3.Phi('b', Z, Sv) - w ** 2 / 32 * uvec[len(Sm) + j]) < 1e-12
check("bumps: |R''|<=1/4 and each feature moves by exactly w^2 u_j/32 (grid)", ok)


# 6d. recursive decoder of Section 3.3
def run_decoder(a, b, rho, M, T, trials):
    E = Econ(a, b, rho)
    assert rho ** M / (1 - rho) <= b - a
    Sof = lambda wd: (1 - rho) * sum(i * rho ** (-j - 1) for j, i in enumerate(wd))
    keys = {}   # key -> S value
    for wd in product((0, 1), repeat=M - 1):
        keys[('E', wd)] = Sof(wd)
    grp = {}
    for m in range(M, 2 * M):
        nfix = 2 * M - m
        nfree = m - nfix
        for top in product((0, 1), repeat=nfix):
            if top[-1] != 1:
                continue
            Smin = Sof((0,) * nfree + top)
            Smax = Smin + (1 - rho) * sum(rho ** (-j - 1) for j in range(nfree))
            grp[(m, top)] = (Smin, Smax)
            keys[('G', m, top, 'lo')] = Smin
            keys[('G', m, top, 'hi')] = Smax
    yF = 1 / ((1 - rho) * rho ** (-2 * M))
    keys[('F', 0)] = np.inf
    keys[('F', 1)] = 1 / yF
    per_policy = len(keys)
    assert per_policy <= 3 * 2 ** M

    def interp_rule(Snew, m, top):
        """lookup for an index of length m with given top digits (m in M..2M), as [(key, weight)]."""
        y = 1 / Snew
        if m >= 2 * M:
            y0, y1 = 0.0, yF
            th = (y - y0) / (y1 - y0)
            assert -1e-12 <= th <= 1 + 1e-12
            return [(('F', 0), 1 - th), (('F', 1), th)]
        Smin, Smax = grp[(m, top)]
        if Smax - Smin < 1e-15:
            return [(('G', m, top, 'lo'), 1.0)]
        ylo, yhi = 1 / Smax, 1 / Smin
        th = (y - ylo) / (yhi - ylo)
        assert -1e-9 <= th <= 1 + 1e-9
        return [(('G', m, top, 'hi'), 1 - th), (('G', m, top, 'lo'), th)]

    rules = {}
    for key, Sv in keys.items():
        for i in (0, 1):
            if key[0] == 'E':
                wd = (i,) + key[1]
                if wd[-1] == 0:
                    rules[(key, i)] = [(('E', wd[:-1]), 1.0)]
                else:
                    rules[(key, i)] = interp_rule(Sof(wd), M, tuple(wd))
            elif key[0] == 'G':
                _, m, top, _ = key
                Snew = (Sv + (1 - rho) * i) / rho
                # the new digit enters at position 0; the highest 2M-m-1 digits are kept
                rules[(key, i)] = interp_rule(Snew, m + 1, top[1:])
            else:
                if key == ('F', 0):
                    rules[(key, i)] = [(('F', 0), 1.0)]
                else:
                    Snew = (Sv + (1 - rho) * i) / rho
                    rules[(key, i)] = interp_rule(Snew, 2 * M + 1, ())
    bound = rho ** (5 * M) / (8 * (1 - rho) ** 5)
    worst = 0.0
    for _ in range(trials):
        n = random.randint(1, 6)
        R, f = law_R([random.random() for _ in range(n)], list(np.random.dirichlet(np.ones(n) * 0.7)))
        code = {(p, k): E.Phi(p, R, Sv) for p in 'ab' for k, Sv in keys.items()}
        for t in range(T):
            u = random.choice('ab')
            rep = code[(u, ('E', (0,) * (M - 1)))]
            truth = E.Phi(u, R, 0.0)
            worst = max(worst, abs(rep - truth))
            new = {}
            for p in 'ab':
                i = 1 if u != p else 0
                for k in keys:
                    new[(p, k)] = rho * sum(wt * code[(p, k2)] for k2, wt in rules[(k, i)]) + (1 - rho) * i * E.c[p]
            code = new
            R = E.step(R, u)
    return worst, bound, 2 * per_policy


ok = True
for (a, b, rho, M) in [(0.3, 0.7, 0.5, 3), (0.3, 0.7, 0.5, 4), (0.2, 0.7, 0.4, 2), (0.2, 0.7, 0.4, 3), (0.1, 0.6, 0.45, 2)]:
    wst, bd, ncoord = run_decoder(a, b, rho, M, T=25, trials=8)
    print(f"   decoder a={a} b={b} rho={rho} M={M}: coordinates {ncoord}, worst error {wst:.3e}, bound {bd:.3e}")
    ok &= wst <= bd + 1e-9
check("recursive decoder: error at every date <= rho^{5M}/[8(1-rho)^5] (25 dates, random laws and paths)", ok)

print("RESULT: " + ("PASS" if not FAIL else "FAIL"))
