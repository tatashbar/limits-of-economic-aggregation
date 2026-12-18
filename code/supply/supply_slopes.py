"""Section 8: Theorem 8.1 and Proposition 8.2 (a clearing price and supply slope lambda).

Exact parts (fractions):
  * the clearing root of Q = f_mu(a - lambda Q) is unique, moves by at most delta under a
    sup-norm change delta of the demand curve, and is 1/(1 + lambda)-Lipschitz in a;
  * k = 0: the exact error 1/(2(1 + lambda));
  * the separating family of Theorem 8.1 (with 1 + lambda = q^n so that C_i is rational):
    gap m_i/(4n) at the midpoint, m_i/(1 + lambda C_i) = (1 - exp(-L/n))/lambda, and the
    quantity gap Delta >= m_i/(4n(1 + lambda C_i)), so one error >= D/8;
  * the uniform-grid construction: the repair map is nonexpansive and fixes valid data; the
    decoder error is <= 1/(k(1 + lambda)).
Floating point:
  * inequality (17): sup_a |r_mu - r_nu| <= 2 sup_[0,1] |h_mu - h_nu|;
  * the full transformed-law decoder: error <= B/(1 + sqrt 2 k)^2 (up to a grid tolerance);
  * the constants: 1 - e^(-v) >= (1 - e^(-1)) min(v, 1) and
    min{L/(lambda n^2), 2/(lambda n)} <= 2D/(1 - e^(-1));
  * Proposition 8.2: the identities for J, A and r_mu(a), the anchor bound, and the ratio of
    both asymptotic bounds to log(1 + lambda)/(4 lambda k^2) as k grows (for lambda = 1:
    1.297 and 0.671 at k = 100, 1.0003 and 0.9996 at k = 10^8).
In this program L = log(1 + lambda), as in Section 8.

Run from the repository root:  python3 -I -B code/supply/supply_slopes.py
About a minute.
"""
import math, random
from fractions import Fraction as Fr
import numpy as np

ok = True
def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok = ok and bool(cond)

# ---------- exact piecewise-linear machinery ----------
def f_disc(atoms, masses, y):
    return sum(m * (y - a) for a, m in zip(atoms, masses) if y > a)

def root_pl(knots_y, knots_v, slope_right, a, lam):
    """root of Q = fhat(a - lam Q), fhat piecewise linear through (knots_y, knots_v),
    zero left of knots_y[0] (where knots_v[0] = 0), slope slope_right beyond the last knot."""
    def fhat(y):
        if y <= knots_y[0]:
            return knots_v[0]
        for i in range(len(knots_y) - 1):
            if y <= knots_y[i + 1]:
                t = (y - knots_y[i]) / (knots_y[i + 1] - knots_y[i])
                return knots_v[i] + t * (knots_v[i + 1] - knots_v[i])
        return knots_v[-1] + slope_right * (y - knots_y[-1])
    phi = lambda Q: Q - fhat(a - lam * Q)
    # candidate breakpoints in Q
    cands = {Fr(0)}
    hiQ = Fr(0)
    while phi(hiQ) < 0:
        hiQ = 2 * hiQ + 1
    cands.add(hiQ)
    if lam != 0:
        for yk in knots_y:
            Qk = (a - yk) / lam
            if 0 < Qk < hiQ:
                cands.add(Qk)
    cs = sorted(cands)
    for lo, hi in zip(cs, cs[1:]):
        plo, phi_ = phi(lo), phi(hi)
        if plo == 0:
            return lo
        if plo < 0 <= phi_:
            # phi linear on [lo,hi]
            return lo - plo * (hi - lo) / (phi_ - plo)
    return cs[-1]

def root_disc(atoms, masses, a, lam):
    ys = sorted(set([Fr(0)] + list(atoms) + [Fr(1)]))
    vs = [f_disc(atoms, masses, y) for y in ys]
    return root_pl(ys, vs, Fr(1), a, lam)

random.seed(17)
def rand_law(nmax=5):
    n = random.randint(1, nmax)
    atoms = [Fr(random.randint(0, 40), 40) for _ in range(n)]
    w = [random.randint(1, 9) for _ in range(n)]
    return atoms, [Fr(x, sum(w)) for x in w]

good = True
for _ in range(300):
    lam = Fr(random.randint(0, 40), 10)
    at, ms = rand_law()
    a1 = Fr(random.randint(0, 100), 100) * (1 + lam); a2 = Fr(random.randint(0, 100), 100) * (1 + lam)
    Q1, Q2 = root_disc(at, ms, a1, lam), root_disc(at, ms, a2, lam)
    good &= Q1 == f_disc(at, ms, a1 - lam * Q1) and 0 <= Q1 <= 1
    good &= abs(Q1 - Q2) <= abs(a1 - a2) / (1 + lam)
    good &= (a1 <= a2) <= (Q1 <= Q2)
    at2, ms2 = rand_law()
    ys = sorted(set([Fr(i, 40) for i in range(41)]))
    delta = max(abs(f_disc(at, ms, yy) - f_disc(at2, ms2, yy)) for yy in ys)  # both piecewise linear with knots on this grid
    good &= abs(root_disc(at, ms, a1, lam) - root_disc(at2, ms2, a1, lam)) <= delta
check(good, "root: exact, in [0,1], 1/(1+lambda)-Lipschitz and nondecreasing in a, moves <= sup change of f")

good = True
for _ in range(200):
    lam = Fr(random.randint(0, 40), 10)
    a = Fr(random.randint(0, 100), 100) * (1 + lam)
    top, bot = root_disc([Fr(0)], [Fr(1)], a, lam), root_disc([Fr(1)], [Fr(1)], a, lam)
    good &= top == a / (1 + lam) and bot == max(a - 1, 0) / (1 + lam)
    at, ms = rand_law(); Q = root_disc(at, ms, a, lam)
    good &= bot <= Q <= top
    good &= (top - bot) / 2 <= Fr(1, 2) / (1 + lam)
    good &= root_disc([Fr(0)], [Fr(1)], Fr(1), lam) - root_disc([Fr(1)], [Fr(1)], Fr(1), lam) == 1 / (1 + lam)
check(good, "k = 0: extreme demands a/(1+lam), (a-1)_+/(1+lam); half-gap max 1/(2(1+lam)) attained at a = 1")

# ---------- Theorem 8.1 lower family ----------
good = True
for n in (2, 3, 4):
    for q in (Fr(3, 2), Fr(2), Fr(5, 4)):
        lam = q ** n - 1
        C = [(q ** i - 1) / lam for i in range(n + 1)]
        m = [C[i] - C[i - 1] for i in range(1, n + 1)]
        good &= sum(m) == 1
        for i in range(1, n + 1):
            good &= m[i - 1] / (1 + lam * C[i]) == (1 - 1 / q) / lam
        for _ in range(30):
            u = [Fr(random.randint(-10, 10), 10) for _ in range(n)]
            isat = random.randrange(n); u[isat] = Fr(random.choice([-1, 1]))
            def law(uu):
                at, ms = [], []
                for i in range(1, n + 1):
                    l, r = Fr(i - 1, n), Fr(i, n); mid = (l + r) / 2
                    at += [l, r, mid]; ms += [m[i - 1] * (1 + uu[i - 1]) / 4] * 2 + [m[i - 1] * (1 - uu[i - 1]) / 2]
                return at, ms
            A1, M1 = law(u); A2, M2 = law([-x for x in u])
            y = Fr(2 * isat + 1, 2 * n)
            gap = f_disc(A1, M1, y) - f_disc(A2, M2, y)
            good &= abs(gap) == m[isat] / (4 * n)
            # check that only interval isat contributes at its midpoint
            (Ap, Mp), (Am, Mm) = ((A1, M1), (A2, M2)) if gap > 0 else ((A2, M2), (A1, M1))
            a = y + lam * f_disc(Am, Mm, y)
            Qm, Qp = root_disc(Am, Mm, a, lam), root_disc(Ap, Mp, a, lam)
            good &= Qm == f_disc(Am, Mm, y)
            Delta = Qp - Qm
            good &= Delta >= m[isat] / (4 * n * (1 + lam * C[isat + 1]))
            D = (1 - 1 / q) / (lam * n)
            good &= Delta / 2 >= D / 8
check(good, "Theorem 8.1 separating family: gap m_i/(4n), identity m_i/(1+lam C_i), Delta >= gap/(1+lam C_i), error >= D/8")

# ---------- uniform grid construction ----------
def repair(z, k):
    zc = [Fr(0)] + [min(max(v, Fr(0)), Fr(1)) for v in z]
    return [min(zc[j] + max(Fr(i - j, k), Fr(0)) for j in range(k + 1)) for i in range(1, k + 1)]
good = True
for _ in range(200):
    k = random.randint(1, 6)
    za = [Fr(random.randint(-15, 15), 10) for _ in range(k)]
    zb = [Fr(random.randint(-15, 15), 10) for _ in range(k)]
    ra, rb = repair(za, k), repair(zb, k)
    good &= max(abs(x - y) for x, y in zip(ra, rb)) <= max(abs(x - y) for x, y in zip(za, zb))
    full = [Fr(0)] + ra
    good &= all(0 <= full[i + 1] - full[i] <= Fr(1, k) for i in range(k))
    at, ms = rand_law()
    valid = [f_disc(at, ms, Fr(i, k)) for i in range(1, k + 1)]
    good &= repair(valid, k) == valid
check(good, "grid repair: nonexpansive, monotone with steps <= 1/k, fixes valid data")
good = True
worst = Fr(0)
for _ in range(150):
    k = random.randint(1, 6); lam = Fr(random.randint(0, 30), 10)
    at, ms = rand_law()
    z = repair([f_disc(at, ms, Fr(i, k)) for i in range(1, k + 1)], k)
    ys = [Fr(i, k) for i in range(0, k + 1)]; vs = [Fr(0)] + z
    for _ in range(8):
        a = Fr(random.randint(0, 200), 200) * (1 + lam)
        Qh = root_pl(ys, vs, Fr(1), a, lam); Q = root_disc(at, ms, a, lam)
        err = abs(Qh - Q); bound = 1 / (k * (1 + lam))
        worst = max(worst, err / bound)
        good &= err <= bound
check(good, f"grid decoder error <= 1/(k(1+lambda)) (exact; worst ratio {float(worst):.3f})")

# ---------- (17) and the transformed-law decoder (floating point) ----------
def h_curve(atoms, masses, lam, ys):
    g = lambda v: math.log1p(lam * v) / lam if lam > 0 else v
    order = np.argsort(atoms); a = np.asarray(atoms, float)[order]; m = np.asarray(masses, float)[order]
    cum = np.cumsum(m)
    out = np.zeros_like(ys)
    for idx, y in enumerate(ys):
        # integral_0^y g(F(t)) dt with F right-continuous step function
        tot = 0.0; prev = 0.0; Fv = 0.0
        for aj, cj in zip(a, cum):
            if aj >= y: break
            tot += g(Fv) * (aj - prev); prev = aj; Fv = cj
        tot += g(Fv) * (y - prev)
        out[idx] = tot
    return out

def root_float(atoms, masses, a, lam):
    f = lambda y: float(np.sum(np.asarray(masses) * np.maximum(y - np.asarray(atoms), 0)))
    lo, hi = 0.0, 1.0 + 1e-12
    for _ in range(80):
        mid = (lo + hi) / 2
        if mid - f(a - lam * mid) < 0: lo = mid
        else: hi = mid
    return (lo + hi) / 2

rng = np.random.default_rng(5)
good = True; worst = 0.0
ysg = np.linspace(0, 1, 401)
for _ in range(120):
    lam = float(rng.choice([0.3, 1.0, 4.0, 20.0]))
    n1, n2 = rng.integers(1, 6, size=2)
    a1 = rng.random(n1); m1 = rng.random(n1); m1 /= m1.sum()
    if rng.random() < 0.5:
        a2 = np.clip(a1 + 0.05 * rng.standard_normal(n1), 0, 1); m2 = m1.copy()
    else:
        a2 = rng.random(n2); m2 = rng.random(n2); m2 /= m2.sum()
    Dsup = np.max(np.abs(h_curve(a1, m1, lam, ysg) - h_curve(a2, m2, lam, ysg)))
    agrid = np.linspace(0, 1 + lam, 121)
    rsup = max(abs(root_float(a1, m1, a, lam) - root_float(a2, m2, a, lam)) for a in agrid)
    worst = max(worst, rsup / max(Dsup, 1e-15))
    good &= rsup <= 2 * Dsup + 1e-9
check(good, f"(17): sup_a |r_mu - r_nu| <= 2 sup |h_mu - h_nu| on 120 random pairs (worst ratio {worst:.3f})")

# transformed-law decoder using the code of Theorem 2.1
NG = 8001
S = np.linspace(0.0, 2.0, NG)
def R_of_law(atoms, masses):
    order = np.argsort(atoms); a = np.asarray(atoms)[order]; m = np.asarray(masses)[order]
    vs, vq = [0.0], [0.0]; F = 0.0
    for ai, mi in zip(a, m):
        vs.append(ai + F); vq.append(ai); F += mi; vs.append(ai + F); vq.append(ai)
    vs.append(2.0); vq.append(1.0); vs, vq = np.array(vs), np.array(vq)
    area = np.concatenate([[0.0], np.cumsum(np.diff(vs) * (vq[1:] + vq[:-1]) / 2)])
    idx = np.clip(np.searchsorted(vs, S, side='right') - 1, 0, len(vs) - 2)
    ds = S - vs[idx]; seg = vs[idx + 1] - vs[idx]
    slope = np.where(seg > 0, (vq[idx + 1] - vq[idx]) / np.where(seg > 0, seg, 1), 0.0)
    qs = vq[idx] + slope * ds
    return S * S / 4 - (area[idx] + ds * (vq[idx] + qs) / 2)
def psi(v):
    return (np.maximum(v, 0) ** 2 - np.maximum(v - 1, 0) ** 2) / 2
def knots(k):
    dd = 1 / (1 + math.sqrt(2) * k)
    return dd, np.array([(2 + math.sqrt(2)) * dd + (i - 1) * 2 * math.sqrt(2) * dd for i in range(1, k + 1)])
def interp(z, k):
    dd, sk = knots(k)
    return np.interp(S, np.concatenate([[0.0, dd], sk]), np.concatenate([[0.0, 0.0], z]))
def lower_hull(xs, ys):
    hull = []
    for p in zip(xs, ys):
        while len(hull) >= 2 and (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-1][0]) >= (p[1] - hull[-1][1]) * (hull[-1][0] - hull[-2][0]):
            hull.pop()
        hull.append(p)
    return np.array(hull)
good = True; worst = 0.0
YG = np.linspace(0, 1, 1001)
for _ in range(40):
    lam = float(rng.choice([0.5, 2.0, 10.0])); k = int(rng.integers(1, 5))
    B = math.log1p(lam) / lam
    n1 = rng.integers(1, 6); at = np.sort(rng.random(n1)); ms = rng.random(n1); ms /= ms.sum()
    cum = np.cumsum(ms); gcum = np.log1p(lam * cum) / lam / B
    tm = np.diff(np.concatenate([[0.0], gcum]))           # transformed law: same atoms, masses from g(F)/B
    _, sk = knots(k)
    z = B * np.interp(sk, S, R_of_law(at, tm))              # code (coordinates times B)
    Iz = interp(z / B, k)
    fhat = np.array([min(max(float(np.max(Iz + S * S / 4 - psi(S - y))), 0), y) for y in YG])
    hhat = B * fhat
    b1 = np.clip(hhat, 0, B * YG)
    b2 = np.min(b1[None, :] + B * np.abs(YG[:, None] - YG[None, :]), axis=1)
    hull = lower_hull(YG, b2)
    slopes = np.diff(hull[:, 1]) / np.diff(hull[:, 0])
    Fvals = np.expm1(lam * np.clip(slopes, 0, B)) / lam   # CDF on each hull segment
    # law: atom at the left end of each hull segment with the CDF increment, rest at 1
    atoms_r = hull[:-1, 0]; incr = np.diff(np.concatenate([[0.0], Fvals]))
    atoms_r = np.append(atoms_r, 1.0); incr = np.append(incr, 1 - Fvals[-1])
    bound = B / (1 + math.sqrt(2) * k) ** 2
    for a in np.linspace(0, 1 + lam, 41):
        err = abs(root_float(atoms_r, incr, a, lam) - root_float(at, ms, a, lam))
        worst = max(worst, err / bound)
        good &= err <= bound + 2e-3
check(good, f"transformed-law decoder: error <= B/(1+sqrt2 k)^2 + grid tolerance (worst ratio {worst:.3f})")

# constants
v = np.linspace(0, 50, 200001)
check(np.all(1 - np.exp(-v) >= (1 - math.exp(-1)) * np.minimum(v, 1) - 1e-15), "1-e^{-v} >= (1-e^{-1}) min(v,1) on [0,50]")
good = True
for lam in list(np.logspace(-4, 6, 200)):
    L = math.log1p(lam)
    for k in range(1, 300):
        n = k + 1
        D = -math.expm1(-L / n) / (lam * n)
        bA = 1 / (k * (1 + lam)); bB = (L / lam) / (1 + math.sqrt(2) * k) ** 2
        good &= min(bA, bB) <= min(L / (lam * n * n), 2 / (lam * n)) * (1 + 1e-12) <= 2 * D / (1 - math.exp(-1)) * (1 + 1e-12)
    D1 = 1 / (1 + lam)
    good &= D1 / 8 <= 1 / (2 * (1 + lam)) <= 2 * D1 / (1 - math.exp(-1))
for k in range(0, 300):
    n = k + 1; ek = 1 / (2 * (1 + math.sqrt(2) * k) ** 2)
    good &= n ** -2 / 8 <= ek <= 2 * n ** -2 / (1 - math.exp(-1))
check(good, "constants of Theorem 8.1: both constructions within 2D/(1-1/e); k=0 and lambda=0 values within the bounds")

# ---------- Proposition 8.2 identities ----------
good = True
for _ in range(60):
    lam = float(rng.choice([0.5, 2.0, 7.0]))
    n1 = rng.integers(1, 6); at = np.sort(rng.random(n1)); ms = rng.random(n1); ms /= ms.sum()
    cum = np.cumsum(ms)
    X = lambda s_: at[np.searchsorted(cum, s_ - 1e-15)] if s_ > 0 else 0.0   # left-continuous quantile
    ts = np.linspace(0, 1, 801)[1:]
    sgrid = np.linspace(0, 1, 40001)
    Xg = np.array([X(s_) for s_ in sgrid])
    Jint = np.concatenate([[0.0], np.cumsum(np.diff(sgrid) * ((Xg / (1 + lam * sgrid))[1:] + (Xg / (1 + lam * sgrid))[:-1]) / 2)])
    Aint = np.concatenate([[0.0], np.cumsum(np.diff(sgrid) * (Xg[1:] + Xg[:-1]) / 2)])
    yg = np.linspace(0, 1, 4001); hy = h_curve(at, ms, lam, yg)
    gfun = lambda v_: math.log1p(lam * v_) / lam
    for t in ts[::80]:
        Jt = np.interp(t, sgrid, Jint)
        good &= abs(np.max(yg * gfun(t) - hy) - Jt) < 2e-3
        intJ = np.trapezoid(np.interp(sgrid[sgrid <= t], sgrid, Jint), sgrid[sgrid <= t])
        good &= abs((1 + lam * t) * Jt - lam * intJ - np.interp(t, sgrid, Aint)) < 2e-3
    for a in np.linspace(0, 1 + lam, 9):
        rmax = np.max((a * sgrid - Aint) / (1 + lam * sgrid))
        good &= abs(rmax - root_float(at, ms, a, lam)) < 2e-3
check(good, "Prop 8.2: J(t) = max_y{y g(t) - h(y)} = int_0^t X/(1+lam s), A = (1+lam t)J - lam int J, r(a) = max_t (at-A)/(1+lam t)")
good = True
for lam in [0.1, 1.0, 50.0]:
    L = math.log1p(lam)
    for N in [1, 3, 10, 50]:
        c = [math.expm1(i * L / N) / lam for i in range(N + 1)]
        for i in range(N):
            tt = np.linspace(c[i], c[i + 1], 200)
            good &= np.all(lam * (tt - c[i]) / (1 + lam * tt) <= -math.expm1(-L / N) + 1e-12)
check(good, "Prop 8.2: lambda(t-c)/(1+lambda t) <= 1-exp(-L/N) between consecutive anchors")
print("    ratios of upper and lower bound expressions to log(1+lam)/(4 lam k^2):")
good = True
for lam in [1.0, 100.0]:
    rs = []
    for k in [10 ** 2, 10 ** 4, 10 ** 6, 10 ** 8]:
        L = math.log1p(lam); N = math.ceil(math.sqrt(k * max(1, L))); B = L / lam
        up = (2 - math.exp(-L / N)) * B / (2 * (1 + math.sqrt(2) * (k - N)) ** 2)
        npr = math.ceil((k + 1) / N)
        lo = -math.expm1(-L / N) / (4 * lam * N * (npr + 1) ** 2)
        tgt = L / (4 * lam * k * k)
        rs.append((k, up / tgt, lo / tgt))
    for kk, ru, rl in rs:
        print(f"      lambda={lam:g} k={kk:.0e}: upper/target={ru:.5f} lower/target={rl:.5f}")
    good &= abs(rs[-1][1] - 1) < 1e-3 and abs(rs[-1][2] - 1) < 1e-3 and rs[-1][2] <= 1 <= rs[-1][1] + 1e-12
check(good, "Prop 8.2: both bounds divided by L/(4 lambda k^2) tend to 1")

print("RESULT: PASS" if ok else "RESULT: FAIL")
