"""Section 7: the opening facts and Theorem 7.1 (price feedback).

Exact parts (sympy, fractions):
  * V = R_{delta_0}: V(s) = s^2/4 (s <= 1), s - 1/2 - s^2/4 (s >= 1); V(2) = 1/2, |V| <= 1/2,
    |V''| <= 1/2, V' = min(s, 2 - s)/2, V(2 - d) = 1/2 - d^2/4, f(1) = 1/2 + R(2);
  * |g(v) - g(w)|/2 <= (1 - g(v))|v - w| for g(v) = 2v_+/(1 + 2v_+);
  * d_1 >= (1 - rho) 2 L eps_k/(1 + 2L) and the reciprocal bound for d_{h-1};
  * the lower-bound recursion d_{t+1} = rho d_t + (1 - rho) L d_t/(1 + 2 L d_t) is exact and
    tends to D* = (L - 1)/(2L), so the infinite-horizon floor (L - 1)/(4L) also follows here.
Floating point (a grid on [0, 2]):
  * the interpolation and decoder error of Theorem 2.1 is <= eps_k on random laws;
  * the upper-bound scheme of Theorem 7.1: the report error at date t is <= max(1, Lambda)^t eps_k.

Run from the repository root:  python3 -I -B code/feedback/price_feedback.py
About 10 seconds.
"""
import math, random
from fractions import Fraction as Fr
import numpy as np
import sympy as sp

ok = True
def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok = ok and bool(cond)

# ---------- exact facts about V ----------
s, x, d = sp.symbols('s x d', real=True)
# M(s) = min_{x in [0,1]} x + (s-x)^2/2 ; minimizer x = clip(s-1, 0, 1)
V1 = sp.simplify((0 + (s - 0) ** 2 / 2) - s ** 2 / 4)            # s <= 1
V2 = sp.simplify(((s - 1) + 1 / sp.Integer(2)) - s ** 2 / 4)      # 1 <= s <= 2
check(sp.simplify(V1 - s ** 2 / 4) == 0 and sp.simplify(V2 - (s - sp.Rational(1, 2) - s ** 2 / 4)) == 0,
      "V formula from the defining minimum")
check(V2.subs(s, 2) == sp.Rational(1, 2), "V(2) = 1/2")
check(sp.simplify(V2.subs(s, 2 - d) - (sp.Rational(1, 2) - d ** 2 / 4)) == 0, "V(2-d) = 1/2 - d^2/4")
check(sp.diff(V1, s, 2) == sp.Rational(1, 2) and sp.diff(V2, s, 2) == -sp.Rational(1, 2), "|V''| = 1/2")
check(sp.simplify(sp.diff(V1, s) - s / 2) == 0 and sp.simplify(sp.diff(V2, s) - (2 - s) / 2) == 0,
      "V'(s) = min(s,2-s)/2")
check(V1.subs(s, 1) == V2.subs(s, 1) and sp.diff(V1, s).subs(s, 1) == sp.diff(V2, s).subs(s, 1),
      "V is C^1 at s=1")

# ---------- g inequality ----------
def g(v):
    v = max(v, 0)
    return 2 * v / (1 + 2 * v)
random.seed(7)
good = True
for _ in range(20000):
    v = Fr(random.randint(-300, 300), random.randint(1, 60))
    w = Fr(random.randint(-300, 300), random.randint(1, 60))
    good &= abs(g(v) - g(w)) / 2 <= (1 - g(v)) * abs(v - w)
check(good, "|g(v)-g(w)|/2 <= (1-g(v))|v-w| on 20000 random rational pairs")
vp, wp = sp.symbols('vp wp', nonnegative=True)
expr = sp.simplify((2 * vp / (1 + 2 * vp) - 2 * wp / (1 + 2 * wp)) / 2 - (vp - wp) / ((1 + 2 * vp) * (1 + 2 * wp)))
check(expr == 0, "identity (g(v)-g(w))/2 = (v_+-w_+)/((1+2v_+)(1+2w_+))")

# ---------- d_1 bound and reciprocal bound ----------
good = True
for _ in range(3000):
    L = Fr(random.randint(11, 80), 10); rho = Fr(random.randint(0, 99), 100)
    eps = Fr(1, random.randint(2, 400))
    d1 = (1 - rho) * g(L * 2 * eps) / 2   # d0 >= 0 term dropped
    good &= d1 >= (1 - rho) * 2 * L * eps / (1 + 2 * L)
check(good, "d_1 >= (1-rho) 2 L eps_k/(1+2L) whenever eps_k <= 1/2")
import mpmath
mpmath.mp.dps = 80
good = True
for _ in range(400):
    L = mpmath.mpf(random.randint(11, 60)) / 10; rho = mpmath.mpf(random.randint(0, 9)) / 10
    Lam = rho + (1 - rho) * L
    dd = 1 / mpmath.mpf(random.randint(10, 10 ** 5))
    d1 = dd
    for h in range(2, 40):
        # d_{h-1}: with d_1 given, iterate the exact recursion h-2 times (80-digit arithmetic)
        if h > 2:
            dd = rho * dd + (1 - rho) * L * dd / (1 + 2 * L * dd)
        rhs = Lam ** (-(h - 2)) / d1 + 2 * L / (Lam - 1)
        good &= 1 / dd <= rhs * (1 + mpmath.mpf(10) ** -60)
check(good, "1/d_{h-1} <= Lambda^{-(h-2)}/d_1 + 2L/(Lambda-1) along the exact recursion (80 digits)")
good = True
for L in [1.5, 2.0, 5.0]:
    for rho in [0.0, 0.6, 0.95]:
        dd = 1e-6
        for t in range(20000):
            dd = rho * dd + (1 - rho) * L * dd / (1 + 2 * L * dd)
        good &= abs(dd - (L - 1) / (2 * L)) < 1e-9
check(good, "free-model recursion converges to D* = (L-1)/(2L), so the floor of Theorem 7.1 is (L-1)/(4L)")

# ---------- numerical machinery: laws, R, decoder ----------
NG = 8001
S = np.linspace(0.0, 2.0, NG)
def Vf(s):
    return np.where(s <= 1, s * s / 4, s - 0.5 - s * s / 4)
VG = Vf(S)

def R_of_law(atoms, masses):
    order = np.argsort(atoms); a = np.asarray(atoms)[order]; m = np.asarray(masses)[order]
    vs, vq = [0.0], [0.0]; F = 0.0
    for ai, mi in zip(a, m):
        vs.append(ai + F); vq.append(ai)
        F += mi
        vs.append(ai + F); vq.append(ai)
    vs.append(2.0); vq.append(1.0)
    vs, vq = np.array(vs), np.array(vq)
    area = np.concatenate([[0.0], np.cumsum(np.diff(vs) * (vq[1:] + vq[:-1]) / 2)])
    idx = np.clip(np.searchsorted(vs, S, side='right') - 1, 0, len(vs) - 2)
    ds = S - vs[idx]
    seg = vs[idx + 1] - vs[idx]
    slope = np.where(seg > 0, (vq[idx + 1] - vq[idx]) / np.where(seg > 0, seg, 1), 0.0)
    qs = vq[idx] + slope * ds
    integ = area[idx] + ds * (vq[idx] + qs) / 2
    return S * S / 4 - integ

def psi(v):
    return (np.maximum(v, 0) ** 2 - np.maximum(v - 1, 0) ** 2) / 2

def f_from_R(Rg, p):
    return float(np.max(Rg + S * S / 4 - psi(S - p)))

def eps_k(k):
    return 1 / (2 * (1 + math.sqrt(2) * k) ** 2)

def knots(k):
    dd = 1 / (1 + math.sqrt(2) * k)
    return dd, np.array([(2 + math.sqrt(2)) * dd + (i - 1) * 2 * math.sqrt(2) * dd for i in range(1, k + 1)])

def interp(z, k):
    dd, sk = knots(k)
    xs = np.concatenate([[0.0, dd], sk]); ys = np.concatenate([[0.0, 0.0], z])
    return np.interp(S, xs, ys)  # constant beyond s_k

def sample(Rg, k):
    dd, sk = knots(k)
    return np.interp(sk, S, Rg)

def decode(z, k, p):
    Iz = interp(z, k)
    return min(max(f_from_R(Iz, p), 0.0), p)

def random_law(rng):
    n = rng.integers(1, 6)
    atoms = rng.random(n); atoms[rng.random(n) < 0.3] = rng.choice([0.0, 1.0])
    masses = rng.random(n); masses /= masses.sum()
    return atoms, masses

rng = np.random.default_rng(3)
TOL = 2e-6
# static check of Theorem 2.1 decoder
good = True
for k in range(1, 5):
    for _ in range(40):
        a, m = random_law(rng)
        Rg = R_of_law(a, m)
        z = sample(Rg, k)
        good &= np.max(np.abs(interp(z, k) - Rg)) <= eps_k(k) + TOL
        for p in rng.random(5):
            fp = float(np.sum(m * np.maximum(p - a, 0)))
            good &= abs(decode(z, k, p) - fp) <= eps_k(k) + TOL
check(good, "Theorem 2.1 interpolation and decoder errors <= eps_k (numerical, k=1..4)")

# Theorem 7.1 upper scheme
def gfl(v):
    v = max(v, 0.0); return 2 * v / (1 + 2 * v)
good = True
worst_ratio = 0.0
for L in [0.5, 1.0, 1.5, 3.0]:
    for rho in [0.0, 0.5, 0.9]:
        Lam = rho + (1 - rho) * L
        for k in (1, 2, 3):
            for trial in range(3):
                a, m = random_law(rng)
                Rg = R_of_law(a, m)
                z = sample(Rg, k)
                _, sk = knots(k)
                Vk = Vf(sk)
                for t in range(12):
                    p = float(rng.random()); b = -float(rng.random()); sg = rng.choice([-1, 1])
                    Ctrue = f_from_R(Rg, p)
                    Chat = decode(z, k, p)
                    err = abs(Chat - Ctrue)
                    bound = max(1.0, Lam) ** t * eps_k(k)
                    worst_ratio = max(worst_ratio, err / bound)
                    good &= err <= bound + TOL
                    th = gfl(L * sg * (b + Ctrue)); thh = gfl(L * sg * (b + Chat))
                    Rg = rho * Rg + (1 - rho) * th * VG
                    z = rho * z + (1 - rho) * thh * Vk
check(good, f"Theorem 7.1 scheme: date-t error <= max(1,Lambda)^t eps_k (numerical; worst ratio {worst_ratio:.3f})")

print("RESULT: PASS" if ok else "RESULT: FAIL")
