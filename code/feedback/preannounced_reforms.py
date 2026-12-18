"""Section 7.1: Theorem 7.2 (preannounced reforms and a finite-budget plateau).

Exact parts (sympy, fractions):
  * the one-parameter family: p(y, d) = 1 - (1/2 + y)d and
    C - 1/2 = F(y, d) = y - (1/2 + y)d + (1/4 - y^2)d^2/2 for R = 2yV and score s = 2 - d; the
    score lies in [p, p + 1]; the objective is strictly concave;
  * monotonicity of F on [0, 1/8] x [0, 1/4], |dF/dd| <= 1, the zero d(y) in [0, 2y];
  * bump curvature: with E = w^2/64 the bump term has |R''| <= 1/4;
  * closed forms of the enclosure recursions B_t, D_t; J(D*) = D*;
  * the fixed point (L eta - 1)/(2 L eta); log(1 - x) >= -2x on [0, 1/2];
  * the example rho = 0.6, L = 2: smallest j = 5, smallest m = 6, so k >= 14, error 1/8.
Floating point:
  * the lower-bound construction run forward (k = 1, 2): the lower law keeps demand 1/2, the
    date-0 gap is 2E, gap_t >= eta_t Delta_t, the Delta recursion bounds, liminf Delta_t >= D*;
  * the two-enclosure upper bound: midpoint error <= D*/2 = (L - 1)/(4L) at every date.

Run from the repository root:  python3 -I -B code/feedback/preannounced_reforms.py
About 10 seconds.
"""
import math, random
from fractions import Fraction as Fr
import numpy as np
import sympy as sp
from scipy.optimize import minimize_scalar

ok = True
def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok = ok and bool(cond)

y, d, s, p = sp.symbols('y d s p', real=True)
V2 = s - sp.Rational(1, 2) - s ** 2 / 4          # V on [1,2]
R = 2 * y * V2
obj = R + s ** 2 / 4 - (s - p) ** 2 / 2
pstar = sp.solve(sp.Eq(sp.diff(obj, s).subs(s, 2 - d), 0), p)[0]
check(sp.simplify(pstar - (1 - (sp.Rational(1, 2) + y) * d)) == 0, "p(y,d) = 1-(1/2+y)d from the maximizing-score equation")
Cval = sp.expand(obj.subs({s: 2 - d, p: pstar}))
Fexpr = y - (sp.Rational(1, 2) + y) * d + (sp.Rational(1, 4) - y ** 2) * d ** 2 / 2
check(sp.simplify(Cval - sp.Rational(1, 2) - Fexpr) == 0, "C - 1/2 = F(y,d) = y-(1/2+y)d+(1/4-y^2)d^2/2")
check(sp.simplify(sp.diff(obj, s, 2) - (y * (-1) - sp.Rational(1, 2))) == 0, "objective curvature -y-1/2 < 0 (strictly concave)")
# score in [p,p+1]: 2-d >= p and 2-d <= p+1 on the rectangle
lo = sp.simplify((2 - d) - pstar); hi = sp.simplify(pstar + 1 - (2 - d))
good = True
for yy in [Fr(i, 80) for i in range(0, 11)]:
    for dd in [Fr(j, 40) for j in range(0, 11)]:
        good &= lo.subs({y: yy, d: dd}) >= 0 and hi.subs({y: yy, d: dd}) >= 0
check(good, "score 2-d lies in [p, p+1] on y in [0,1/8], d in [0,1/4] (rational grid)")
Fy = sp.diff(Fexpr, y); Fd = sp.diff(Fexpr, d)
check(sp.simplify(Fy - (1 - d - y * d ** 2)) == 0 and sp.simplify(Fd - (-(sp.Rational(1, 2) + y) + (sp.Rational(1, 4) - y ** 2) * d)) == 0,
      "dF/dy = 1-d-y d^2, dF/dd = -(1/2+y)+(1/4-y^2)d")
# on the rectangle: Fy >= 1 - 1/4 - 1/8*1/16 > 0 ; Fd <= -1/2 + d/4 < 0 ; |Fd| <= 1/2+1/8 < 1
check(1 - Fr(1, 4) - Fr(1, 8) * Fr(1, 16) > 0 and -Fr(1, 2) + Fr(1, 16) < 0 and Fr(1, 2) + Fr(1, 8) <= 1,
      "F increasing in y, decreasing in d, |dF/dd| <= 1 on the rectangle (corner bounds)")
check(sp.simplify(Fexpr.subs(d, 2 * y) - (-sp.Rational(3, 2) * y ** 2 - 2 * y ** 4)) == 0, "F(y,2y) = -3y^2/2 - 2y^4 <= 0, so d(y) in [0,2y]")

u = sp.symbols('u', real=True)
phi = (1 - u ** 2) ** 2
phi2 = sp.diff(phi, u, 2)
crit = [sp.Integer(-1), sp.Integer(0), sp.Integer(1)]
check(max(abs(phi2.subs(u, c)) for c in crit) == 8 and sp.simplify(phi2 - (12 * u ** 2 - 4)) == 0, "max |phi''| = 8 on [-1,1] for phi = (1-u^2)^2")
check(phi.subs(u, 1) == 0 and sp.diff(phi, u).subs(u, 1) == 0, "bump is C^1 at the ends of its support")
w = sp.symbols('w', positive=True)
check(sp.simplify(2 * (w ** 2 / 64) * 8 / w ** 2) == sp.Rational(1, 4), "bump curvature 2E*8/w^2 = 1/4 with E = w^2/64; plus base 1/8 gives 3/8 <= 1/2")

# enclosure recursions
random.seed(5)
good = True
for _ in range(500):
    L = Fr(random.randint(11, 50), 10); rho = Fr(random.randint(0, 9), 10)
    Lam = rho + (1 - rho) * L; em = Fr(1, random.randint(10, 1000))
    Bt, Dt = 2 * em, Fr(1)
    for t in range(12):
        good &= Bt == 2 * em * (L * Lam ** t - 1) / (L - 1)
        good &= Dt <= rho ** t + 2 * em * L / (L - 1) * (Lam ** t - rho ** t)
        Bt, Dt = rho * Bt + 2 * (1 - rho) * em + (1 - rho) * L * Bt, rho * Dt + (1 - rho) * L * Bt
check(good, "B_t = 2 eps_m (L Lambda^t - 1)/(L-1) (equality case) and D_t <= rho^t + 2 eps_m L (Lambda^t - rho^t)/(L-1)")
Ls = sp.symbols('L', positive=True)
Dst = (Ls - 1) / (2 * Ls)
check(sp.simplify(Ls * Dst / (1 + 2 * Ls * Dst) - Dst) == 0, "J(D*) = D*")
eta, rh, xx = sp.symbols('eta rho x', positive=True)
xs = (Ls * eta - 1) / (2 * Ls * eta)
check(sp.simplify(rh * xs + (1 - rh) * Ls * eta * xs / (1 + 2 * Ls * eta * xs) - xs) == 0, "positive fixed point of x -> rho x + (1-rho) J(eta x) is (L eta - 1)/(2 L eta)")
check(sp.simplify(sp.diff(2 * xx + sp.log(1 - xx), xx) - (2 - 1 / (1 - xx))) == 0, "d/dx [2x + log(1-x)] = 2 - 1/(1-x) >= 0 on [0,1/2], value 0 at 0")

# example rho = 0.6, L = 2
rho, L = Fr(3, 5), Fr(2)
Dst_ = (L - 1) / (2 * L); Lam = rho + (1 - rho) * L
jmin = next(j for j in range(1, 100) if rho ** j <= Dst_ / 2)
def eps_exact(m):
    return sp.Rational(1, 2) / (1 + sp.sqrt(2) * m) ** 2
mmin = next(m for m in range(1, 100) if sp.N(2 * eps_exact(m) * L * Lam ** jmin / (L - 1) - Dst_ / 2, 50) <= 0)
check(jmin == 5 and mmin == 6 and 2 * mmin + 2 == 14 and Dst_ / 2 == Fr(1, 8), f"example rho=0.6, L=2: j={jmin}, m={mmin}, k>=14, floor 1/8")

# ---------- numerical: lower-bound construction ----------
def Vf(s):
    return s * s / 4 if s <= 1 else s - 0.5 - s * s / 4
def Ff(yv, dv):
    return yv - (0.5 + yv) * dv + (0.25 - yv * yv) * dv * dv / 2
def dzero(yv):
    lo_, hi_ = 0.0, 2 * yv
    for _ in range(200):
        mid = (lo_ + hi_) / 2
        if Ff(yv, mid) > 0: lo_ = mid
        else: hi_ = mid
    return (lo_ + hi_) / 2
def pf(yv, dv):
    return 1 - (0.5 + yv) * dv
def Jf(v, L):
    v = max(v, 0.0); return L * v / (1 + 2 * L * v)
def demand(Rfun, p):
    res = minimize_scalar(lambda s: -(Rfun(s) + s * s / 4 - (s - p) ** 2 / 2), bounds=(p, min(p + 1, 2.0)),
                          method='bounded', options={'xatol': 1e-13, 'maxiter': 2000})
    return -res.fun

good = True; notes = []
for (k, rho, L) in [(1, 0.6, 2.0), (2, 0.6, 2.0), (1, 0.0, 3.0), (2, 0.3, 1.5)]:
    y0 = 1 / 8; Y = (1 + rho) * y0 / 2
    ell = min((dzero(y0) - dzero(Y)) / 4, y0 / (8 * L))
    Ilo, Ihi = dzero(y0) - 2 * ell, dzero(y0) - ell
    n = k + 1; wv = ell / (3 * n); E = wv * wv / 64
    centers = [Ilo + (i + 0.5) * (Ihi - Ilo) / n for i in range(n)]
    def bump(s, c):
        uu = (s - 2 + c) / wv
        return (1 - uu * uu) ** 2 if abs(uu) < 1 else 0.0
    vvec = [1.0] + [0.3 * (-1) ** i for i in range(1, n)]   # saturated component 0
    pert_up = lambda s: E * sum((1 + vvec[i]) * bump(s, centers[i]) for i in range(n))
    pert_lo = lambda s: E * sum((1 - vvec[i]) * bump(s, centers[i]) for i in range(n))
    di = centers[0]
    Lam = rho + (1 - rho) * L; Dst = (L - 1) / (2 * L)
    # date 0
    p0 = pf(y0, di)
    Clo = demand(lambda s: 2 * y0 * Vf(s) + pert_lo(s), p0)
    Cup = demand(lambda s: 2 * y0 * Vf(s) + pert_up(s), p0)
    good &= abs((Cup - Clo) - 2 * E) < 1e-12 and abs(Clo - 0.5 - Ff(y0, di)) < 1e-12
    u1 = rho * y0 + (1 - rho) * Jf(Ff(y0, di), L)
    good &= 0 < u1 <= Y + 1e-15 and 0 < Jf(Ff(y0, di), L) < y0 / 2
    Delta = (1 - rho) * (Jf(Cup - 0.5, L) - Jf(Clo - 0.5, L))
    good &= Delta >= 2 * (1 - rho) * L * E / (1 + 2 * L) ** 2 * (1 - 1e-9)
    ut = u1; Deltas = [Delta]; prevp = p0
    for t in range(1, 400):
        dt = dzero(ut); pt = pf(ut, dt)
        good &= pt >= prevp - 1e-15; prevp = pt
        rt = rho ** t
        Rlo = lambda s, ut=ut, rt=rt: 2 * ut * Vf(s) + rt * pert_lo(s)
        Rup = lambda s, ut=ut, rt=rt, De=Delta: 2 * ut * Vf(s) + rt * pert_lo(s) + rt * (pert_up(s) - pert_lo(s)) + 2 * De * Vf(s)
        Cl = demand(Rlo, pt); Cu = demand(Rup, pt)
        good &= abs(Cl - 0.5) < 1e-12                     # lower law demand exactly 1/2
        etat = 1 - dt * dt / 2
        good &= Cu - Cl >= etat * Delta - 1e-12          # gap >= eta_t Delta_t
        Ynext = rho * Delta + (1 - rho) * Jf(Cu - 0.5, L)
        good &= Ynext >= etat * Lam * Delta / (1 + 2 * L * Delta) - 1e-13
        Delta = Ynext; Deltas.append(Delta)
        ut = rho * ut
    notes.append(f"k={k} rho={rho} L={L}: E={E:.3e}, Delta_400={Deltas[-1]:.6f}, D*={Dst:.6f}")
    good &= Deltas[-1] >= Dst - 1e-6
for nline in notes: print("   ", nline)
check(good, "lower-bound construction (numerical): lower demand 1/2, gaps, Delta recursion, liminf Delta >= D*")

# ---------- numerical: two-enclosure upper bound ----------
NG = 8001
S = np.linspace(0.0, 2.0, NG)
VG = np.where(S <= 1, S * S / 4, S - 0.5 - S * S / 4)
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
    return np.interp(S, np.concatenate([[0.0, dd], sk]), np.concatenate([[0.0, 0.0], z]))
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
def Jv(v, L):
    v = max(v, 0.0); return L * v / (1 + 2 * L * v)

rng = np.random.default_rng(11)
good = True; worst = 0.0
for (rho, L, m) in [(0.6, 2.0, 6), (0.3, 1.5, None)]:
    Lam = rho + (1 - rho) * L; Dst = (L - 1) / (2 * L)
    if m is None:
        j = next(j for j in range(1, 200) if rho ** j <= Dst / 2)
        m = next(mm for mm in range(1, 400) if 2 * eps_k(mm) * L * Lam ** j / (L - 1) <= Dst / 2)
    _, sk = knots(m); Vk = np.where(sk <= 1, sk * sk / 4, sk - 0.5 - sk * sk / 4)
    for trial in range(4):
        nat = rng.integers(1, 6); atoms = rng.random(nat); masses = rng.random(nat); masses /= masses.sum()
        Rg = R_of_law(atoms, masses)
        zm = np.interp(sk, S, Rg); zp = zm.copy(); ym, yp = -0.5, 0.5
        for t in range(60):
            pp = float(rng.random()); b = -float(rng.random()); sg = int(rng.choice([-1, 1]))
            C = f_from_R(Rg, pp)
            lo1 = min(max(f_from_R(interp(zm, m), pp), 0), pp) - eps_k(m)
            hi1 = min(max(f_from_R(interp(zp, m), pp), 0), pp) + eps_k(m)
            lo2 = f_from_R(2 * ym * VG, pp); hi2 = f_from_R(2 * yp * VG, pp)
            Cm = min(max(max(lo1, lo2), 0), pp); Cp = min(max(min(hi1, hi2), 0), pp)
            good &= Cm - 2e-6 <= C <= Cp + 2e-6
            err = abs((Cm + Cp) / 2 - C); worst = max(worst, err / Dst * 2)
            good &= err <= Dst / 2 + 2e-6
            jv = [Jv(sg * (b + Cm), L), Jv(sg * (b + Cp), L)]
            jm, jp = min(jv), max(jv)
            jt = Jv(sg * (b + C), L)
            Rg = rho * Rg + 2 * (1 - rho) * jt * VG
            zm = rho * zm + 2 * (1 - rho) * jm * Vk; zp = rho * zp + 2 * (1 - rho) * jp * Vk
            ym = rho * ym + (1 - rho) * jm; yp = rho * yp + (1 - rho) * jp
check(good, f"two-enclosure upper bound (numerical): enclosure holds, error <= (L-1)/(4L) (worst error/floor {worst:.3f})")

print("RESULT: PASS" if ok else "RESULT: FAIL")
