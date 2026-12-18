"""Section 2: the exact cost of covering every threshold.

Theorem 2.1 and Lemma 2.2. Exact arithmetic in Q(sqrt 2) (numbers a + b sqrt 2 with rational a, b)
and sympy: the error eps_k = 1/(2(1 + sqrt 2 k)^2) and the count k_* of (3) (k_*(1%) = 5,
k_*(0.1%) = 16; (3) against a direct search on 65 tolerances); the node geometry of Section 2.2,
the interior interpolation error l^2/16 = d^2/2, the last interval, and the first-interval
bound [t^2 - 2(t - d)^2]/4 <= d^2/2 (symbolic); the explicit pair of Section 2.3 and Figure 1
for k = 1, ..., 8 (two disjoint probability laws, identical stored samples R(s_i), gaps
+-d^2 = +-2 eps_k at the nodes); the curvature 1/2 of the independent reconstruction.
Floating point, with stated tolerances: random tests of Lemma 2.2 and formula (4), and of the
upper-bound construction (the observed error reaches eps_k but never exceeds it).

Run from the repository root:  python3 -I -B code/width/exact_width.py
About 4 minutes.
"""
from fractions import Fraction as Fr
import random
import numpy as np
import sympy as sp

FAIL = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        FAIL.append(name)


class Q2:
    """a + b*sqrt(2) with rational a, b; exact comparisons."""
    def __init__(self, a, b=0):
        self.a, self.b = Fr(a), Fr(b)
    def __add__(s, o):
        o = o if isinstance(o, Q2) else Q2(o); return Q2(s.a + o.a, s.b + o.b)
    __radd__ = __add__
    def __neg__(s): return Q2(-s.a, -s.b)
    def __sub__(s, o):
        o = o if isinstance(o, Q2) else Q2(o); return s + (-o)
    def __rsub__(s, o): return Q2(o) - s
    def __mul__(s, o):
        o = o if isinstance(o, Q2) else Q2(o)
        return Q2(s.a * o.a + 2 * s.b * o.b, s.a * o.b + s.b * o.a)
    __rmul__ = __mul__
    def inv(s):
        n = s.a * s.a - 2 * s.b * s.b
        return Q2(s.a / n, -s.b / n)
    def __truediv__(s, o):
        o = o if isinstance(o, Q2) else Q2(o); return s * o.inv()
    def sign(s):
        a, b = s.a, s.b
        if a >= 0 and b >= 0: return 0 if (a == 0 and b == 0) else 1
        if a <= 0 and b <= 0: return -1
        # opposite signs: compare a^2 with 2 b^2
        if a > 0: return 1 if a * a > 2 * b * b else (-1 if a * a < 2 * b * b else 0)
        return 1 if 2 * b * b > a * a else (-1 if 2 * b * b < a * a else 0)
    def __eq__(s, o):
        o = o if isinstance(o, Q2) else Q2(o); return (s - o).sign() == 0
    def __lt__(s, o):
        o = o if isinstance(o, Q2) else Q2(o); return (s - o).sign() < 0
    def __le__(s, o):
        o = o if isinstance(o, Q2) else Q2(o); return (s - o).sign() <= 0
    def __gt__(s, o): return not s <= o
    def __ge__(s, o): return not s < o
    def __float__(s): return float(s.a) + float(s.b) * 2 ** 0.5
    def __repr__(s): return f"({s.a})+({s.b})sqrt2"


R2 = Q2(0, 1)


def eps(k):
    d = Q2(1) / (1 + R2 * k)
    return d * d / 2, d


# ---------------- 1. threshold counts k_*(eta) ----------------
def kstar_brute(eta):
    k = 0
    while True:
        e, _ = eps(k)
        if e <= Q2(eta):
            return k
        k += 1


def kstar_formula(eta):
    x = (1 / sp.sqrt(2 * sp.Rational(eta.numerator, eta.denominator)) - 1) / sp.sqrt(2)
    return max(0, int(sp.ceiling(x)))


ok = True
etas = [Fr(1, 100), Fr(1, 1000), Fr(1, 2), Fr(3, 5), Fr(1, 3), Fr(1, 7), Fr(1, 50), Fr(1, 9)]
etas += [Fr(1, n) for n in range(2, 400, 7)]
for eta in etas:
    kb, kf = kstar_brute(eta), kstar_formula(eta)
    ok &= (kb == kf)
check("k_* formula of (3) equals brute-force minimum on %d tolerances" % len(etas), ok)
print("   k_*(0.01) =", kstar_brute(Fr(1, 100)), " k_*(0.001) =", kstar_brute(Fr(1, 1000)))
check("printed example: 1% needs 5 and 0.1% needs 16 coordinates",
      kstar_brute(Fr(1, 100)) == 5 and kstar_brute(Fr(1, 1000)) == 16)

# ---------------- 2. node geometry ----------------
ok = True
for k in range(1, 16):
    e, d = eps(k)
    s = [(2 + R2) * d + (i - 1) * 2 * R2 * d for i in range(1, k + 1)]
    x = [Q2(0)] + [d + (i - 1) * R2 * d for i in range(1, k + 2)]
    ok &= (x[k + 1] == 1)
    ok &= all(s[i - 1] == x[i] + x[i + 1] for i in range(1, k + 1))
    ok &= (2 - s[k - 1] == R2 * d)
    l = 2 * R2 * d
    ok &= (l * l / 16 == d * d / 2) and ((2 - s[k - 1]) * (2 - s[k - 1]) / 4 == d * d / 2)
    b = s[0]
    ok &= (b * b - 4 * b * d + 2 * d * d == 0)          # int_0^d (b-u) = int_d^b (b-u)
    ok &= (2 * d + k * 2 * R2 * d == 2)                 # reconstruction lengths total two
    # curvature in the independent reconstruction: 4*change/len^2 <= 1/2
    ok &= (4 * e / ((2 * d) * (2 * d)) == Q2(1, 0) / 2) and (4 * (2 * e) / (l * l) == Q2(1) / 2)
    ok &= (e == d * d / 2)
check("node geometry, interval errors d^2/2, b=(2+sqrt2)d, reconstruction curvature (k=1..15)", ok)

# ---------------- 3. first interval bound (symbolic, d = 1) ----------------
t, u = sp.symbols('t u', positive=True)
b = 2 + sp.sqrt(2)
th = (t - 1) / (b - 1)
g = (t - u) - th * (b - u)                     # integrand for u < t
I = sp.integrate(g, (u, 0, 1)) - sp.integrate(g, (u, 1, t)) + sp.integrate(th * (b - u), (u, t, b))
ok = sp.simplify(I / 2 - (t ** 2 - 2 * (t - 1) ** 2) / 4) == 0
ok &= sp.simplify(g.subs(u, 1)) == 0           # sign change exactly at u = d
# numeric confirmation of the absolute-value integral at random t in [1, b]
for _ in range(20):
    tv = random.uniform(1, float(b))
    uu = np.linspace(0, float(b), 400001)
    integrand = np.abs(np.maximum(tv - uu, 0) - (tv - 1) / (float(b) - 1) * (float(b) - uu))
    num = np.trapezoid(integrand, uu) / 2 if hasattr(np, 'trapezoid') else np.trapz(integrand, uu) / 2
    ok &= abs(num - (tv ** 2 - 2 * (tv - 1) ** 2) / 4) < 1e-8
tm = sp.solve(sp.diff(t ** 2 - 2 * (t - 1) ** 2, t), t)[0]
ok &= (tm == 2) and sp.simplify((tm ** 2 - 2 * (tm - 1) ** 2) / 4 - sp.Rational(1, 2)) == 0
ok &= sp.simplify((b ** 2 - 2 * (b - 1) ** 2)) == 0
check("first interval: (1/2) int |...| = [t^2-2(t-d)^2]/4, maximum d^2/2 at t=2d, zero at t=b", ok)


# ---------------- 4. explicit colliding pair (exact) ----------------
def law_f(nodes, masses, xq):
    return sum((m * (xq - xn) for xn, m in zip(nodes, masses) if xn <= xq), Q2(0))


def quantile(nodes, masses, s):
    """pooled quantile: x with x+F(x-) <= s <= x+F(x); nodes sorted."""
    F = Q2(0)
    prev = Q2(0)
    for xn, m in zip(nodes, masses):
        # continuous part on [prev, xn): x + F
        if s <= xn + F:
            return s - F if s - F >= prev else prev
        if s <= xn + F + m:
            return xn
        F = F + m
        prev = xn
    return s - F  # beyond last node (x <= 1)


def M_by_candidates(nodes, masses, s):
    """independent check: min over candidate x of f(x)+(s-x)^2/2."""
    cands = list(nodes)
    F = Q2(0)
    pts = list(nodes) + [Q2(1)]
    lo = Q2(0)
    for xn, m in zip(nodes, masses):
        xc = s - F
        if lo <= xc <= xn:
            cands.append(xc)
        F = F + m
        lo = xn
    xc = s - F
    if lo <= xc <= 1:
        cands.append(xc)
    cands.append(Q2(1))
    best = None
    for xc in cands:
        v = law_f(nodes, masses, xc) + (s - xc) * (s - xc) / 2
        if best is None or v < best:
            best = v
    return best


ok = True
for k in range(1, 9):
    e, d = eps(k)
    x = [Q2(0)] + [d + (i - 1) * R2 * d for i in range(1, k + 2)]
    D = [Q2(0)] + [(d * d) * (1 if i % 2 == 1 else -1) for i in range(1, k + 2)]
    slopes = [Q2(0)] + [(D[i] - D[i - 1]) / (x[i] - x[i - 1]) for i in range(1, k + 2)] + [Q2(0)]
    jumps = [slopes[i + 1] - slopes[i] for i in range(k + 2)]
    A = [j if j > 0 else Q2(0) for j in jumps]
    B = [-j if j < 0 else Q2(0) for j in jumps]
    ok &= (sum(A, Q2(0)) == 1) and (sum(B, Q2(0)) == 1)
    ok &= all((a == 0) or (bb == 0) for a, bb in zip(A, B))
    nA = [(xn, m) for xn, m in zip(x, A) if not m == 0]
    nB = [(xn, m) for xn, m in zip(x, B) if not m == 0]
    for i in range(1, k + 2):
        ok &= (law_f([p for p, _ in nA], [m for _, m in nA], x[i])
               - law_f([p for p, _ in nB], [m for _, m in nB], x[i]) == D[i])
    for i in range(1, k + 1):
        s = x[i] + x[i + 1]
        MA = M_by_candidates([p for p, _ in nA], [m for _, m in nA], s)
        MB = M_by_candidates([p for p, _ in nB], [m for _, m in nB], s)
        qa = quantile([p for p, _ in nA], [m for _, m in nA], s)
        qb = quantile([p for p, _ in nB], [m for _, m in nB], s)
        ok &= (MA == MB)
        ok &= ({float(qa), float(qb)} == {float(x[i]), float(x[i + 1])})
        MA2 = law_f([p for p, _ in nA], [m for _, m in nA], qa) + (s - qa) * (s - qa) / 2
        ok &= (MA2 == MA)
    if k == 3:
        print("   k=3 law A masses:", [(round(float(p), 4), round(float(m), 4)) for p, m in nA])
        print("   k=3 law B masses:", [(round(float(p), 4), round(float(m), 4)) for p, m in nB])
        print("   k=3 gaps D(x_i)/(2 eps_3):", [float(D[i] / (2 * e)) for i in range(k + 2)])
check("explicit pair: probability laws, disjoint, equal samples R(s_i), gap +-d^2 = +-2eps_k (k=1..8)", ok)

# ---------------- 5. Lemma 2.2 and the upper-bound construction (floating point) ----------------
N = 200001
S = np.linspace(0.0, 2.0, N)


def law_tools(xs, ms):
    order = np.argsort(xs)
    xs, ms = np.asarray(xs)[order], np.asarray(ms)[order]
    cum = np.concatenate([[0.0], np.cumsum(ms)])

    def f(p):
        p = np.asarray(p, dtype=float)
        return np.sum(ms[None, :] * np.maximum(p[..., None] - xs[None, :], 0), axis=-1)

    def Q(s):
        # pooled CDF G(x) = x + F(x); invert
        out = np.empty_like(s)
        for idx, sv in enumerate(s):
            j = np.searchsorted(xs + cum[1:], sv, side='left')  # first atom with x+F(x) >= s
            # candidate continuous position before atom j
            Fbefore = cum[j]
            xc = sv - Fbefore
            lo = xs[j - 1] if j > 0 else 0.0
            if j < len(xs) and xc >= xs[j]:
                out[idx] = xs[j]
            else:
                out[idx] = min(max(xc, lo), 1.0)
        return out
    return f, Q


def R_of(f, Q):
    q = Q(S)
    return f(q) + (S - q) ** 2 / 2 - S ** 2 / 4


def psi(v):
    return (np.maximum(v, 0) ** 2 - np.maximum(v - 1, 0) ** 2) / 2


random.seed(1)
okL = True
okU = True
worst = {}
Ps = np.linspace(0, 1, 201)
laws = []
for trial in range(12):
    n = random.randint(1, 5)
    xs = [random.random() for _ in range(n)]
    if trial % 3 == 0:
        xs[0] = 0.0
    ws = [random.random() for _ in range(n)]
    tot = sum(ws)
    laws.append((xs, [w / tot for w in ws]))
Rs = []
for xs, ms in laws:
    f, Q = law_tools(xs, ms)
    R = R_of(f, Q)
    Rs.append((f, R))
    # bounds of Lemma 2.2
    okL &= abs(R[0]) < 1e-12 and np.max(np.abs(R)) <= 0.5 + 1e-12
    dR = np.gradient(R, S)
    okL &= np.all(np.abs(dR) <= np.minimum(S, 2 - S) / 2 + 2e-4)
    # recovery formula (4), second form, at thresholds
    for p in Ps[::10]:
        val = np.max(R + S ** 2 / 4 - psi(S - p))
        okL &= abs(val - f(p)) < 1e-8 and val <= f(p) + 1e-12
# isometry of sup distances
for i in range(len(Rs) - 1):
    f1, R1 = Rs[i]
    f2, R2_ = Rs[i + 1]
    xg = np.linspace(0, 1, 100001)
    dF = np.max(np.abs(f1(xg) - f2(xg)))
    dRr = np.max(np.abs(R1 - R2_))
    okL &= abs(dF - dRr) < 1e-6
check("Lemma 2.2 on 12 random atomic laws: R(0)=0, |R|<=1/2, |R'|<=min(s,2-s)/2, formula (4), sup isometry", okL)

for k in range(1, 7):
    e = 1 / (2 * (1 + 2 ** 0.5 * k) ** 2)
    d = 1 / (1 + 2 ** 0.5 * k)
    knots_s = [0.0, d] + [(2 + 2 ** 0.5) * d + (i - 1) * 2 * 2 ** 0.5 * d for i in range(1, k + 1)] + [2.0]
    worstC = 0.0
    worstW = 0.0
    for (f, R) in Rs:
        z = np.interp(knots_s[2:-1], S, R)
        Iz = np.interp(S, knots_s, [0.0, 0.0] + list(z) + [z[-1]])
        okU &= np.max(np.abs(Iz - R)) <= e + 1e-9
        fh = np.array([min(max(np.max(Iz + S ** 2 / 4 - psi(S - p)), 0), p) for p in Ps])
        err = np.max(np.abs(fh - f(Ps)))
        worstC = max(worstC, err)
        # welfare: integrate the forecast from 0 to p (trapezoid on the threshold grid)
        Wh = np.concatenate([[0], np.cumsum((fh[1:] + fh[:-1]) / 2 * np.diff(Ps))])
        Wt = np.concatenate([[0], np.cumsum((f(Ps)[1:] + f(Ps)[:-1]) / 2 * np.diff(Ps))])
        worstW = max(worstW, np.max(np.abs(Wh - Wt)))
    okU &= worstC <= e + 1e-9 and worstW <= e + 1e-9
    worst[k] = (worstC, e)
check("upper bound: interpolant within eps_k of R and forecast error <= eps_k for C and W (k=1..6)", okU)
for k, (w, e) in worst.items():
    print(f"   k={k}: worst observed C error {w:.6f}  eps_k {e:.6f}")

# explicit pair attains eps_k under the optimal encoder (floating point)
ok = True
for k in range(1, 6):
    e, d = eps(k)
    df = float(d)
    x = [0.0] + [df + (i - 1) * 2 ** 0.5 * df for i in range(1, k + 2)]
    Dv = [0.0] + [(df * df) * (1 if i % 2 == 1 else -1) for i in range(1, k + 2)]
    sl = [0.0] + [(Dv[i] - Dv[i - 1]) / (x[i] - x[i - 1]) for i in range(1, k + 2)] + [0.0]
    jm = [sl[i + 1] - sl[i] for i in range(k + 2)]
    A = [(x[i], jm[i]) for i in range(k + 2) if jm[i] > 1e-15]
    B = [(x[i], -jm[i]) for i in range(k + 2) if jm[i] < -1e-15]
    fA, QA = law_tools([p for p, _ in A], [m for _, m in A])
    fB, QB = law_tools([p for p, _ in B], [m for _, m in B])
    RA, RB = R_of(fA, QA), R_of(fB, QB)
    knots = [(2 + 2 ** 0.5) * df + (i - 1) * 2 * 2 ** 0.5 * df for i in range(1, k + 1)]
    ok &= np.max(np.abs(np.interp(knots, S, RA) - np.interp(knots, S, RB))) < 1e-9
    ok &= abs(np.max(np.abs(fA(np.array(x)) - fB(np.array(x)))) - 2 * float(e)) < 1e-12
check("explicit pair: same stored samples, gap 2 eps_k at the nodes (float, k=1..5)", ok)

print("RESULT: " + ("PASS" if not FAIL else "FAIL"))
