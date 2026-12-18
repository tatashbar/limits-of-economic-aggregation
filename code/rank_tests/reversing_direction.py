"""Section 5.4: Theorem 5.7 (a reversing direction).

Economy of the proof: types {-1, 1}^10 with coordinates X1, X2, Q1, Q2, S11, S12, S13, S21, S22,
S23, discrete metric, intercept b = 1/2, f_A = r(1 - r)X1/4, f_B = r(1 - r)X2/4. Policy B: identity
kernel, reports the price and R_j = (a s_j1 + b' s_j2 + s_j3)/2. Policy A: reports the price and
zeros; its kernel draws independent signs with conditional means X1, X2, 0, 0 and, for
j = 1, 2, (v_j v.Q, e_j Q1, c e_j Q1).
Checks:
 (1) prices lie in [7/16, 9/16]; the slope of the price in the mean lies in [1/25, 1/12]
     (closed-form endpoints with sqrt 17, exact; a dense grid for the slope);
 (2) the six-coordinate code (x, y, R, Z)/10 with A: (R, Z) -> (Z, 0) reproduces every report
     on random words of length <= 5 from random (non-product) laws on all 1,024 types
     (floating point, error about 1e-15);
 (3) dim W_2(mu) = 5 outside the central square and 4 inside (numerical rank);
 (4) ||P||_(inf->inf) <= 3/2 (in fact <= 1) and Lip_(x,y) P <= 6 (in fact <= 3) on a grid; the
     eigenvalue is >= 1/8 along the path, with minimum 1/8 attained; w(1) = -w(0);
     mu_1(z) = mu_0(z with z_5 reversed);
 (5) exact: 1/(8 sqrt 2) - 6 tau > 1/32 at tau = 1/128, and tau/64 = 1/8192;
 (6) antipodal report gaps >= tau/32 at 40,000 sampled (t, z), z on the cube boundary;
 (7) R is 5/4-Lipschitz in the means; its constant in W1 (= total variation) is 5/2, and the
     encoder (x, y, R, Z)/10 stays nonexpansive.

Run from the repository root:  python3 -I -B code/rank_tests/reversing_direction.py
About a minute.
"""
import itertools
import math
from fractions import Fraction

import numpy as np

rng = np.random.default_rng(20261218)
ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


# ---------- primitives ----------
def price(m):
    # unique root in [0,1] of r = 1/2 + r(1-r) m/4
    b = 1 - m / 4
    return 1.0 / (b + math.sqrt(b * b + m / 2))


def mean_from_price(r):
    return min(1.0, max(-1.0, 4 * (r - 0.5) / (r * (1 - r))))


def vfun(x):
    return np.array([min(1.0, max(-1.0, 2 * x)), max(1 - 2 * abs(x), 0.0)])


def cfun(x):
    return max(abs(x) - 0.5, 0.0)


def afun(y):
    return max(y - 0.5, 0.0)


def bfun(y):
    return max(-y - 0.5, 0.0)


E = np.array([1.0, 0.0])


def Pmat(x, y):
    v = vfun(x)
    return afun(y) * np.outer(v, v) + (bfun(y) + cfun(x)) * np.outer(E, E)


# ---------- (1) prices ----------
s17 = math.sqrt(17)
check("price at mean +1 is (sqrt17-3)/2 <= 9/16", abs(price(1) - (s17 - 3) / 2) < 1e-15 and (s17 - 3) / 2 <= 9 / 16)
check("price at mean -1 is (5-sqrt17)/2 >= 7/16", abs(price(-1) - (5 - s17) / 2) < 1e-15 and (5 - s17) / 2 >= 7 / 16)
# exact versions: (sqrt17-3)/2 <= 9/16 <=> sqrt17 <= 33/8 <=> 17 <= 1089/64
check("exact: 17*64 <= 33^2 and (5 - 7/8)^2 >= 17", 17 * 64 <= 33 ** 2 and Fraction(33, 8) ** 2 >= 17)
ms = np.linspace(-1, 1, 20001)
sl = []
for m in ms:
    r = price(m)
    sl.append((r * (1 - r) / 4) / (1 - (1 - 2 * r) * m / 4))  # implicit derivative
print("price slope range on grid:", min(sl), max(sl))
check("price slope in [1/25, 1/12]", min(sl) >= 1 / 25 and max(sl) <= 1 / 12)
check("mean recovered from price", max(abs(mean_from_price(price(m)) - m) for m in ms[::50]) < 1e-12)

# ---------- type space ----------
T = np.array(list(itertools.product([-1.0, 1.0], repeat=10)))  # 1024 x 10
X1, X2, Q1, Q2, S11, S12, S13, S21, S22, S23 = range(10)


def product_law(mvec):
    return np.prod((1 + T * np.asarray(mvec)) / 2, axis=1)


def means(mu):
    return mu @ T


def kernel_A(x):
    v = vfun(x)
    c = cfun(x)
    vq = v[0] * T[:, Q1] + v[1] * T[:, Q2]
    cm = np.zeros((1024, 10))
    cm[:, X1] = T[:, X1]
    cm[:, X2] = T[:, X2]
    cm[:, S11] = v[0] * vq
    cm[:, S12] = T[:, Q1]          # e_1 Q1
    cm[:, S13] = c * T[:, Q1]      # c e_1 Q1
    cm[:, S21] = v[1] * vq
    cm[:, S22] = 0.0               # e_2 Q1 = 0
    cm[:, S23] = 0.0
    K = np.ones((1024, 1024))
    for k in range(10):
        K *= (1 + np.outer(cm[:, k], T[:, k])) / 2
    return K


def Rfun_types(y):
    a, bp = afun(y), bfun(y)
    return np.stack([(a * T[:, S11] + bp * T[:, S12] + T[:, S13]) / 2,
                     (a * T[:, S21] + bp * T[:, S22] + T[:, S23]) / 2])


def report(mu, pol):
    m = means(mu)
    if pol == "A":
        return np.array([price(m[X1]), 0.0, 0.0])
    R = Rfun_types(mean_from_price(price(m[X2]))) @ mu
    return np.array([price(m[X2]), R[0], R[1]])


def step(mu, pol):
    if pol == "B":
        return mu
    x = mean_from_price(price(means(mu)[X1]))
    return mu @ kernel_A(x)


def encode(mu):
    m = means(mu)
    R = Rfun_types(m[X2]) @ mu
    Z = Pmat(m[X1], m[X2]) @ np.array([m[Q1], m[Q2]]) / 2
    return np.concatenate([[m[X1], m[X2]], R, Z]) / 10


def decode(z, pol):
    z = np.clip(10 * z, -1, 1)
    if pol == "A":
        return np.array([price(z[0]), 0.0, 0.0])
    return np.array([price(z[1]), z[2], z[3]])


def update(z, pol):
    if pol == "B":
        return z.copy()
    return np.concatenate([z[:2], z[4:6], [0.0, 0.0]])


def random_law():
    m = rng.uniform(-1, 1, 10)
    for k in (X1, X2):
        if rng.uniform() < 0.7:
            m[k] = rng.choice([-1.0, 1.0]) * rng.uniform(0.75, 1.0)
    lam = rng.uniform(0.8, 0.97)
    noise = rng.dirichlet(np.ones(1024) * 0.3)
    return lam * product_law(m) + (1 - lam) * noise


# ---------- (2) exactness of the six-coordinate code ----------
maxerr = 0.0
for trial in range(25):
    mu = random_law()
    z = encode(mu)
    for t in range(5):
        pol = rng.choice(["A", "B"])
        maxerr = max(maxerr, np.max(np.abs(report(mu, pol) - decode(z, pol))))
        # recursion: code of the next law equals the updated code
        mu = step(mu, pol)
        z = update(z, pol)
        maxerr = max(maxerr, np.max(np.abs(encode(mu) - z)))
print("max report / code discrepancy on random words:", maxerr)
check("six-coordinate code is exact and recursive", maxerr < 1e-10)


# ---------- (3) dim W_2 ----------
def rows_W2(mu):
    m = means(mu)
    rA, rB = price(m[X1]), price(m[X2])
    date0 = [rA * (1 - rA) * T[:, X1] / 4, rB * (1 - rB) * T[:, X2] / 4]
    date0 += list(Rfun_types(m[X2]))
    K = kernel_A(m[X1])
    date1 = [K @ r for r in date0]  # A first (prices unchanged after A); B first is the identity
    return np.array(date0 + date1)


def rank_mod_constants(rows):
    M = np.vstack([rows, np.ones(1024)])
    s = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(s > 1e-9 * s[0])) - 1


inside = [rank_mod_constants(rows_W2(0.8 * product_law(np.r_[rng.uniform(-0.45, 0.45, 2), rng.uniform(-1, 1, 8)])
                                     + 0.2 * rng.dirichlet(np.ones(1024)))) for _ in range(4)]
outside = [rank_mod_constants(rows_W2(random_law())) for _ in range(6)]
print("dim W_2 inside the square:", inside, " outside:", outside)
check("dim W_2 = 4 inside the central square", all(r == 4 for r in inside))
# outside laws: random_law puts |x| or |y| > 1/2 with high probability; check those
outside_ok = []
for _ in range(8):
    mu = random_law()
    m = means(mu)
    if max(abs(m[X1]), abs(m[X2])) > 0.5 + 1e-9:
        outside_ok.append(rank_mod_constants(rows_W2(mu)))
print("dim W_2 at laws with |x| or |y| > 1/2:", outside_ok)
check("dim W_2 = 5 outside the central square", len(outside_ok) > 0 and all(r == 5 for r in outside_ok))

# ---------- (4) P bounds and the path ----------
g = np.linspace(-1, 1, 401)
nrm = max(np.max(np.sum(np.abs(Pmat(x, y)), axis=1)) for x in g for y in g)
h = g[1] - g[0]
lip = 0.0
for x in g[:-1]:
    for y in g[:-1]:
        P0 = Pmat(x, y)
        for dx, dy in ((h, 0), (0, h)):
            D = Pmat(x + dx, y + dy) - P0
            lip = max(lip, np.max(np.sum(np.abs(D), axis=1)) / h)
print("grid max ||P||_inf =", nrm, " grid max Lipschitz quotient =", lip)
check("||P||_{inf->inf} <= 3/2", nrm <= 1.5 + 1e-12)
check("Lip of P in (x,y), sup norm, <= 6", lip <= 6 + 1e-9)


def path(t):
    s = 6 * t
    if s <= 1.5:
        return (-0.75 + s, 0.75)
    if s <= 3:
        return (0.75, 0.75 - (s - 1.5))
    if s <= 4.5:
        return (0.75 - (s - 3), -0.75)
    return (-0.75, -0.75 + (s - 4.5))


def wvec(t):
    x, y = path(t)
    if 6 * t <= 1.5:
        v = vfun(x)
        return v / np.linalg.norm(v)
    return E.copy()


ts = np.linspace(0, 1, 60001)
lam_min = 1e9
cont = 0.0
prev = wvec(0.0)
for t in ts:
    x, y = path(t)
    w = wvec(t)
    Pw = Pmat(x, y) @ w
    lam = Pw @ w
    lam_min = min(lam_min, lam)
    if np.linalg.norm(Pw - lam * w) > 1e-12:
        lam_min = -1
    cont = max(cont, np.linalg.norm(w - prev))
    prev = w
print("min eigenvalue along the path:", lam_min, " largest step of w:", cont)
check("w(t) is an eigenvector with eigenvalue >= 1/8 (min 1/8 at |x| = 1/4 on top)",
      lam_min >= 1 / 8 - 1e-12 and abs(lam_min - 1 / 8) < 1e-6)
check("w continuous along the path (small steps)", cont < 1e-3)
check("w(1) = -w(0)", np.allclose(wvec(1.0), -wvec(0.0)))
check("path closes: p(1) = p(0)", np.allclose(path(1.0), path(0.0)))

# ---------- (5) exact inequalities ----------
tau = Fraction(1, 128)
# 1/(8 sqrt2) - 6 tau > 1/32  <=>  1/(8 sqrt2) > 1/32 + 6 tau = 5/64  <=>  (64/40)^2 > 2
check("1/(8 sqrt2) - 6 tau > 1/32 at tau = 1/128 (exact)",
      Fraction(1, 32) + 6 * tau == Fraction(5, 64) and Fraction(64, 40) ** 2 > 2)
check("tau/64 = 1/8192", tau / 64 == Fraction(1, 8192))
check("price gap 2 tau/25 >= tau/32 and R gap tau >= tau/32", 2 * tau / 25 >= tau / 32 and tau >= tau / 32)


# ---------- (6) antipodal gaps on the family mu_t(z) ----------
def reports_from_means(xm, ym, s13, s23, q):
    R1 = s13 / 2  # s_j1 = s_j2 = 0
    R2 = s23 / 2
    Z = Pmat(xm, ym) @ q / 2
    return np.array([price(xm), price(ym), R1, R2, Z[0], Z[1]])


def family(t, z):
    p = path(t)
    w = wvec(t)
    tf = float(tau)
    return (p[0] + tf * z[0], p[1] + tf * z[1], tf * z[2], tf * z[3], tf * z[4] * w)


mingap = 1e9
for trial in range(40000):
    t = rng.uniform()
    z = rng.uniform(-1, 1, 5)
    k = rng.integers(0, 5) if trial % 2 == 0 else 4
    z[k] = rng.choice([-1.0, 1.0])
    a = reports_from_means(*family(t, z))
    b = reports_from_means(*family(t, -z))
    mingap = min(mingap, np.max(np.abs(a - b)))
print("smallest antipodal report gap / tau:", mingap / float(tau))
check("antipodal report gap >= tau/32 on all samples", mingap >= float(tau) / 32)
z = rng.uniform(-1, 1, 5)
z[4] = 1.0
zr = z.copy()
zr[4] = -1.0
check("mu_1(z) = mu_0(z with fifth coordinate reversed)",
      np.allclose(np.r_[family(1.0, z)[:4], family(1.0, z)[4]], np.r_[family(0.0, zr)[:4], family(0.0, zr)[4]]))

# ---------- (7) Lipschitz constant of R ----------
# R_1 as a function of the means (y, s11, s12, s13): l1 norm of the gradient <= 1/2 + 1/4 + 1/2 = 5/4
# W1 example: point mass at type t0 vs moving mass eps to type t1
t0 = np.zeros(10) + 1.0
t1 = t0.copy()
t1[[X2, S11, S13]] = -1.0


def idx(tt):
    return int(np.where((T == tt).all(axis=1))[0][0])


ratios = []
for eps in [1e-3, 1e-4, 1e-5]:
    mu = np.zeros(1024)
    mu[idx(t0)] = 1
    nu = mu.copy()
    nu[idx(t0)] -= eps
    nu[idx(t1)] += eps
    Rm = Rfun_types(means(mu)[X2]) @ mu
    Rn = Rfun_types(means(nu)[X2]) @ nu
    ratios.append(abs(Rm[0] - Rn[0]) / eps)  # total variation = eps
print("W1 difference quotients of R_1 near y = 1:", ratios)
check("R has W1 constant 5/2 (> 2), still within the 1/10 scaling", abs(ratios[-1] - 2.5) < 1e-3 and 2.5 / 10 <= 1)

print("RESULT: PASS" if ok else "RESULT: FAIL")
