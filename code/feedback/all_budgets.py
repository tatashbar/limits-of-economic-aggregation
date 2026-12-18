"""Section 7.2: Theorem 7.3 (all budgets under price feedback).

Exact parts:
  * inequality (14): a <= j <= a+, a+ - a = (1 - 2a) 2LE/(1 + 2L(t + E)) <= (1 - 2a) J(2E)
    <= 2E(1 - 2a), the last step if and only if E >= (L - 1)/(4L);
  * (15) for k = 1: s_1 = sqrt 2, and 1 + tau - 4V = (s - 3/2)^2 + 7/4 - sqrt 2 > 0 on
    [1, sqrt 2]; s_1 > 1 only for k = 1;
  * the formula for k_floor against a direct search; the example rho = 0.6, L = 2 gives
    k_floor = 1.
Floating point:
  * (15) for k = 1, ..., 200: |Iv - V| <= eps_k, 0 <= tau <= 1, 4V <= 1 + tau on a fine grid;
  * the bias update: |Iw - 2jV| <= E for all admissible (a, j);
  * the full scheme on random laws and inputs: invariant |Iz - R| <= E and report error <= E.

Run from the repository root:  python3 -I -B code/feedback/all_budgets.py
About 20 seconds.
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

def J(v, L):
    v = max(v, 0); return L * v / (1 + 2 * L * v)

# (14) symbolic and random
x, E, L = sp.symbols('x E L', positive=True)
Js = lambda v: L * v / (1 + 2 * L * v)
expr = sp.simplify(Js(x + 2 * E) - Js(x) - (1 - 2 * Js(x)) * 2 * L * E / (1 + 2 * L * (x + 2 * E)))
check(expr == 0, "a+ - a = (1-2a) 2LE/(1+2L(t+E)) when t-E > 0")
check(sp.simplify((2 * E - Js(2 * E)) * (1 + 4 * L * E) / (2 * E) - (1 + 4 * L * E - L)) == 0,
      "J(2E) <= 2E  <=>  1 + 4LE - L >= 0  <=>  E >= (L-1)/(4L)")
random.seed(3)
good = True
for _ in range(20000):
    Lr = Fr(random.randint(11, 80), 10)
    floor = (Lr - 1) / (4 * Lr)
    Er = floor + Fr(random.randint(0, 50), 200)
    t = Fr(random.randint(-200, 300), 100)
    Ctrue_shift = t + Fr(random.randint(-100, 100), 100) * Er   # sigma(b+C) within E of t
    a, ap, j = J(t - Er, Lr), J(t + Er, Lr), J(Ctrue_shift, Lr)
    good &= a <= j <= ap
    good &= ap - a <= (1 - 2 * a) * J(2 * Er, Lr) <= 2 * Er * (1 - 2 * a)
check(good, "(14) on 20000 random rational cases with E >= (L-1)/(4L)")

# (15) exact part for k = 1
s = sp.symbols('s', real=True)
r2 = sp.sqrt(2)
d1 = 1 / (1 + r2)
s1 = sp.nsimplify(sp.simplify((2 + r2) * d1))
check(sp.simplify(s1 - r2) == 0 and sp.simplify(s1 - d1 - 1) == 0, "k=1: first knot s_1 = sqrt 2 and s_1 - d = 1")
tau = (s - d1) / (s1 - d1)
V2 = s - sp.Rational(1, 2) - s ** 2 / 4
diff = sp.simplify(1 + tau - 4 * V2 - ((s - sp.Rational(3, 2)) ** 2 + sp.Rational(7, 4) - r2))
check(diff == 0 and sp.Rational(7, 4) - r2 > 0, "on [1, sqrt2]: 1 + tau - 4V = (s-3/2)^2 + 7/4 - sqrt 2 > 0")
good = all(((2 + r2) / (1 + r2 * k) > 1) == (k == 1) for k in range(1, 50))
check(good, "first knot exceeds 1 only for k = 1 (k = 1..49)")

# k_floor
def eps_k(k):
    return 1 / (2 * (1 + math.sqrt(2) * k) ** 2)
good = True
for Ln in list(np.linspace(1.001, 50, 3000)):
    fl = (Ln - 1) / (4 * Ln)
    kf = math.ceil((math.sqrt(2 * Ln / (Ln - 1)) - 1) / math.sqrt(2))
    ks = next(k for k in range(0, 10 ** 6) if eps_k(k) <= fl * (1 + 1e-12))
    good &= kf == ks
check(good, "k_floor formula equals the direct search min{k: eps_k <= (L-1)/(4L)} (3000 values of L)")
check(math.ceil((math.sqrt(4) - 1) / math.sqrt(2)) == 1 and eps_k(1) <= 1 / 8 < eps_k(0) == 0.5,
      "example L = 2: k_floor = 1, eps_1 = 0.0858 <= 1/8, zero coordinates give 1/2")

# numerical machinery
NG = 20001
S = np.linspace(0.0, 2.0, NG)
VG = np.where(S <= 1, S * S / 4, S - 0.5 - S * S / 4)
def knots(k):
    dd = 1 / (1 + math.sqrt(2) * k)
    return dd, np.array([(2 + math.sqrt(2)) * dd + (i - 1) * 2 * math.sqrt(2) * dd for i in range(1, k + 1)])
def interp(z, k):
    dd, sk = knots(k)
    return np.interp(S, np.concatenate([[0.0, dd], sk]), np.concatenate([[0.0, 0.0], z]))
def Vf(v):
    return np.where(v <= 1, v * v / 4, v - 0.5 - v * v / 4)

good = True
for k in range(1, 201):
    _, sk = knots(k)
    Iv = interp(Vf(sk), k); tau_ = interp(np.ones(k), k)
    good &= np.max(np.abs(Iv - VG)) <= eps_k(k) + 1e-9
    good &= tau_.min() >= -1e-12 and tau_.max() <= 1 + 1e-12
    good &= np.all(4 * VG <= 1 + tau_ + 1e-12)
check(good, "(15) for k = 1..200 on a 20001-point grid")

# bias update bound
rng = np.random.default_rng(2)
good = True
for _ in range(3000):
    k = int(rng.integers(1, 8)); Ln = float(rng.uniform(1.01, 10))
    Eb = max(eps_k(k), (Ln - 1) / (4 * Ln)) * float(rng.uniform(1, 1.5))
    Eb = min(Eb, 0.5)
    a = float(rng.uniform(0, 0.5)); jj = a + float(rng.uniform(0, 1)) * 2 * Eb * (1 - 2 * a)
    _, sk = knots(k)
    wv = 2 * a * Vf(sk) + (1 - 2 * a) * Eb
    good &= np.max(np.abs(interp(wv, k) - 2 * jj * VG)) <= Eb + 1e-9
    good &= np.all(np.abs(2 * (Vf(sk) - Eb)) <= 1 + 1e-12)
check(good, "bias update: |Iw - 2jV| <= E for admissible a <= j <= a + 2E(1-2a); |dw_i/da| <= 1")

# full scheme
def psi(v):
    return (np.maximum(v, 0) ** 2 - np.maximum(v - 1, 0) ** 2) / 2
def f_from_R(Rg, p):
    return float(np.max(Rg + S * S / 4 - psi(S - p)))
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
good = True; worst_inv = 0.0; worst_rep = 0.0
for Ln in [1.2, 2.0, 5.0]:
    for rho in [0.0, 0.6, 0.9]:
        for k in [1, 2, 4]:
            Eb = max(eps_k(k), (Ln - 1) / (4 * Ln))
            _, sk = knots(k); vk = Vf(sk)
            for trial in range(2):
                nat = rng.integers(1, 6); atoms = rng.random(nat); atoms[rng.random(nat) < 0.3] = 0.0
                masses = rng.random(nat); masses /= masses.sum()
                Rg = R_of_law(atoms, masses); z = np.interp(sk, S, Rg)
                for t in range(40):
                    pp = float(rng.random()); b = -float(rng.random()); sg = int(rng.choice([-1, 1]))
                    inv = np.max(np.abs(interp(z, k) - Rg)); worst_inv = max(worst_inv, inv / Eb)
                    good &= inv <= Eb + 2e-6
                    C = f_from_R(Rg, pp); Ch = min(max(f_from_R(interp(z, k), pp), 0), pp)
                    worst_rep = max(worst_rep, abs(C - Ch) / Eb)
                    good &= abs(C - Ch) <= Eb + 2e-6
                    tt = sg * (b + Ch); a = J(tt - Eb, Ln); jt = J(sg * (b + C), Ln)
                    wv = 2 * a * vk + (1 - 2 * a) * Eb
                    z = rho * z + (1 - rho) * wv
                    Rg = rho * Rg + 2 * (1 - rho) * jt * VG
check(good, f"plateau scheme (numerical): invariant <= E and report error <= E (worst ratios {worst_inv:.3f}, {worst_rep:.3f})")

print("RESULT: PASS" if ok else "RESULT: FAIL")
