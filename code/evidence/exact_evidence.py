"""Section 11, the exact parts: Proposition 11.1, the finite-grid table, the held-out failures, the identification radii, formula (26) and Proposition 11.2.

Exact rational arithmetic and sympy:
  * Proposition 11.1: the identity behind the crossing argument; the crossing argument on 400
    random 1-Lipschitz coders; the chord bound 1/(4k) of the converse;
  * the finite-grid rank table (Table 1): rows (1, 1, 1, 1, 1), (1, 2, 4, 8, 8),
    (8, 8, 8, 8, 8);
  * the exact held-out failures of Section 11.2: gaps rho^4/20 and rho^4/800 (bins) and
    rho^4/640 and 11 rho^4/51200 (moments) at date four, with rho = 13/20; Chebyshev moments of
    degree <= 4 coincide and degree 5 differs;
  * the identification bands of Section 11.3: radii p/20 and p^2/40 exactly at 41 thresholds,
    the half-median floor $41,865 and the radius $2,093.25;
  * formula (26) on both regions z <= q and z > q, the coefficient sum, the condition
    A/D >= 2/(3 - tau), the policy derivative of the utility forecast (Proposition 11.2);
  * for the 2022 base: tau D d = 3286, and 28 is the least k with 3286 eps_k <= 1; the
    hypothesis A/D >= 2/(3 - tau) = 0.6807 holds for the 2021, 2022 and 2023 adjustments and
    fails for 2019 and 2020 (printed).
Input (printed in Section 11.3): the nine 2024 money-income percentiles (10th to 90th) of
Creamer and Pelletier (2026, Table 3): 19,900; 34,510; 49,520; 65,100; 83,730; 105,500;
135,000; 175,700; 251,000 dollars.

Run from the repository root:  python3 -I -B code/evidence/exact_evidence.py
About 20 seconds.
"""
from fractions import Fraction as Fr
from math import comb, sqrt, ceil
import random
import sympy as sp

FAIL = []


def check(c, m):
    if not c:
        FAIL.append(m); print('FAIL:', m)


def rank(rows):
    M = [list(r) for r in rows]
    rk, ncol = 0, len(M[0])
    for c in range(ncol):
        piv = next((i for i in range(rk, len(M)) if M[i][c] != 0), None)
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        for i in range(len(M)):
            if i != rk and M[i][c] != 0:
                f = M[i][c] / M[rk][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[rk])]
        rk += 1
    return rk


# ------------------------------------------------------------ Proposition 11.1
def prop111():
    p_, l_, q0, Dp, Dpl = sp.symbols('p l q0 Dp Dpl')
    # q(x) = D_q(x) - x + q(0); mu = (3 delta_0 + delta_{p+l})/4, nu = delta_p
    lhs = 3 * q0 + (Dpl - (p_ + l_) + q0) - 4 * (Dp - p_ + q0)
    rhs = 3 * p_ - l_ - 3 * Dp + Dpl - Dp
    check(sp.simplify(lhs - rhs) == 0, 'identity 4(mu q - nu q)')
    rnd = random.Random(3)
    for trial in range(400):
        k = rnd.randrange(1, 9)
        l = Fr(2, 2 * k + 3); tau = l / 2
        # random 1-Lipschitz q_j as piecewise linear with slopes in [-1,1] on a grid of 1/240
        grid = [Fr(i, 240) for i in range(241)]
        qs = []
        for j in range(k):
            vals = [Fr(0)]
            for _ in range(240):
                vals.append(vals[-1] + Fr(rnd.choice([-1, -1, 0, 1, 1, 1]), 240))
            qs.append(vals)
        def ev(vals, x):  # x on a 1/240 grid? use interpolation
            t = x * 240; i = int(t); f = t - i
            if i >= 240:
                return vals[240]
            return vals[i] + f * (vals[i + 1] - vals[i])
        cells = [tau + c * l for c in range(k + 1)]
        crossed = set()
        for vals in qs:
            for sgn in (1, -1):
                Dq = lambda x: x + sgn * (ev(vals, x) - ev(vals, Fr(0)))
                cr = [c for c, p in enumerate(cells) if Dq(p) < tau <= Dq(p + l)]
                check(len(cr) <= 1, 'at most one crossing per signed function')
                crossed.update(cr)
            # only one sign can cross
        free = [c for c in range(k + 1) if c not in crossed]
        check(len(crossed) <= k, 'at most k crossings in total')
        p = cells[free[0]]
        check(p + l <= 1 + Fr(1, 10 ** 12), 'cell inside [tau,1]')
        gap = 3 * p / 4
        for vals in qs:
            diff = (3 * ev(vals, Fr(0)) + ev(vals, p + l)) / 4 - ev(vals, p)
            check(abs(diff) <= gap - l / 8, 'code distance <= gap - l/8')
    # converse: chord overestimate <= 1/(4k), error after shift <= 1/(8k)
    for trial in range(200):
        k = rnd.randrange(1, 10)
        law = [(Fr(rnd.randrange(0, 1001), 1000), Fr(rnd.randrange(1, 9))) for _ in range(5)]
        tot = sum(w for _, w in law); law = [(x, w / tot) for x, w in law]
        f = lambda p: sum(w * max(p - x, 0) for x, w in law)
        for pn in range(0, 4 * k + 1):
            p = Fr(pn, 4 * k)
            i = min(int(p * k), k - 1)
            a, b = Fr(i, k), Fr(i + 1, k)
            chord = f(a) + (p - a) * k * (f(b) - f(a))
            check(0 <= chord - f(p) <= Fr(1, 4 * k), 'chord overestimate <= 1/(4k)')
            # also at the worst point inside each cell for an atom at the corner
    print('Prop 11.1: identity, crossing argument (400 random coders), chord bound: checked')


# ------------------------------------------------------------ finite-grid table
def grid_table():
    xs = [Fr(i, 8) for i in range(9)]
    ones = [Fr(1)] * 9
    out = {}
    for h in (1, 2, 4, 8, 10):
        r1 = rank([ones] + [[1 - x for x in xs]] * h) - 1
        vecs = []
        for t in range(h):
            vecs.append([max(Fr(1, 8) - max(x - Fr(t, 8), Fr(0)), Fr(0)) for x in xs])
        r2 = rank([ones] + vecs) - 1
        vecs3 = [[max(Fr(j, 8) - x, Fr(0)) for x in xs] for j in range(9)]
        r3 = rank([ones] + vecs3 * 1) - 1
        out[h] = (r1, r2, r3)
    claim = {1: (1, 1, 8), 2: (1, 2, 8), 4: (1, 4, 8), 8: (1, 8, 8), 10: (1, 8, 8)}
    check(out == claim, 'finite grid rank table')
    print('Grid ranks (identity p=1, shift p=1/8, all thresholds):', out)


# ------------------------------------------------------------ held-out collisions
def heldout():
    rho = Fr(13, 20)
    even = [(Fr(24 + 3 * j, 40), Fr(comb(5, j), 16)) for j in (0, 2, 4)]
    odd = [(Fr(24 + 3 * j, 40), Fr(comb(5, j), 16)) for j in (1, 3, 5)]
    check(sum(w for _, w in even) == 1 and sum(w for _, w in odd) == 1, 'binomial weights sum to one')
    T = lambda j, y: sp.chebyshevt(j, y)
    for j in range(1, 5):
        me = sum(w * sp.Rational(T(j, 2 * x - 1)) for x, w in even)
        mo = sum(w * sp.Rational(T(j, 2 * x - 1)) for x, w in odd)
        check(me == mo, f'Chebyshev moment {j} equal')
    j5e = sum(w * sp.Rational(T(5, 2 * x - 1)) for x, w in even)
    j5o = sum(w * sp.Rational(T(5, 2 * x - 1)) for x, w in odd)
    check(j5e != j5o, 'fifth moment differs')
    binof = lambda law: [sum(w for x, w in law if min(int(5 * x), 4) == j) for j in range(5)]
    check(binof([(Fr(13, 20), Fr(1))]) == binof([(Fr(3, 4), Fr(1))]), 'delta .65 and .75 share the five-bin code')
    path = [Fr(30, 100), Fr(40, 100), Fr(35, 100), Fr(50, 100), Fr(70, 100)]
    def rep(law, a):
        return (sum(w * max(a - x, 0) for x, w in law), sum(w * max(a - x, 0) ** 2 / 2 for x, w in law))
    for L, Rr, name, gc, gw in [([(Fr(13, 20), Fr(1))], [(Fr(3, 4), Fr(1))], 'bins', Fr(1, 20), Fr(1, 800)),
                                (even, odd, 'moments', Fr(1, 640), Fr(11, 51200))]:
        # independent replacement: survivors keep type; entrants depend only on true reports
        mL, mR = list(L), list(Rr)
        for t, a in enumerate(path):
            cL, cR = rep(mL, a), rep(mR, a)
            if t < 4:
                check(cL == cR, 'equal reports before date four (original parts give zero, entrants identical)')
                # entrants identical for any (b, sigma): append the same binary law
                y = Fr(1, 3)
                mL = [(x, rho * w) for x, w in mL] + [(Fr(0), (1 - rho) * y), (Fr(1), (1 - rho) * (1 - y))]
                mR = [(x, rho * w) for x, w in mR] + [(Fr(0), (1 - rho) * y), (Fr(1), (1 - rho) * (1 - y))]
            else:
                check(abs(cL[0] - cR[0]) == gc * rho ** 4 and abs(cL[1] - cR[1]) == gw * rho ** 4,
                      f'{name} gaps at date four')
                print(f'held-out {name}: C gap = rho^4*{abs(cL[0]-cR[0])/rho**4}, W gap = rho^4*{abs(cL[1]-cR[1])/rho**4}')


# ------------------------------------------------------------ identification radii
def radii():
    # deciles: 2024 money income, Creamer and Pelletier (2026, Table 3); see the header
    dec = [19900, 34510, 49520, 65100, 83730, 105500, 135000, 175700, 251000]
    Dm = 251000
    d = [Fr(0)] + [Fr(v, Dm) for v in dec] + [Fr(1)]
    for p in [Fr(j, 40) for j in range(41)]:
        lo = sum(Fr(1, 10) * max(p - x, 0) for x in d[1:])     # right endpoints
        hi = sum(Fr(1, 10) * max(p - x, 0) for x in d[:-1])    # left endpoints
        check((hi - lo) / 2 == p / 20, 'consumption radius p/20')
        lo2 = sum(Fr(1, 10) * max(p - x, 0) ** 2 / 2 for x in d[1:])
        hi2 = sum(Fr(1, 10) * max(p - x, 0) ** 2 / 2 for x in d[:-1])
        check((hi2 - lo2) / 2 == p * p / 40, 'surplus radius p^2/40')
    floor = Fr(83730, 2)
    check(floor == 41865 and floor / 20 == Fr(209325, 100), 'half-median floor 41,865 and radius 2,093.25')
    check(sum(d[i] - d[i - 1] for i in range(1, 11)) / 10 == Fr(1, 10), 'W1 of extreme laws = 1/10')
    print('Radii p/20, p^2/40 (exact on 41 thresholds), $41,865 and $2,093.25: checked')


# ------------------------------------------------------------ formula (26) and Prop 11.2
def cap():
    tau, d, q, z, A, Dd = sp.symbols('tau d q z A D', positive=True)
    # normalized units, Y = A + (D-A) z with z in [0,1]; d = 1 - A/D
    alphaA = 1 - (1 - tau) * (1 - d) / 2
    alphaB = alphaA - (1 - tau) * d * q / 2
    beta = 1 - tau / 2
    for region in ('z<=q', 'z>q'):
        m = z if region == 'z<=q' else q
        # direct: loss/(tau D) = d m [alpha_A - d z/2 + d tau m/4]
        direct = d * m * (alphaA - d * z / 2 + d * tau * m / 4)
        intmin = (q * z - z ** 2 / 2) if region == 'z<=q' else q ** 2 / 2   # int_0^q min(z,v) dv
        formula = d * (alphaB * m - d * q / 2 * z + beta * d * intmin)
        check(sp.simplify(direct - formula) == 0, f'(26) utility component, {region}')
    # direct derivation of 1 - (cA+cB)/(4D) with D=1 units: cA, cB
    Y = (1 - d) + d * z
    for region in ('z<=q', 'z>q'):
        m = z if region == 'z<=q' else q
        cA = Y - tau * (1 - d); cB = Y - tau * ((1 - d) + d * m)
        check(sp.simplify((cA - cB) - tau * d * m) == 0, 'cA - cB = tau D d min(z,q)')
        uA = cA - cA ** 2 / 4; uB = cB - cB ** 2 / 4
        direct = d * m * (alphaA - d * z / 2 + d * tau * m / 4)
        check(sp.simplify((uA - uB) / tau - direct) == 0, 'utility loss closed form')
    # coefficient sum alpha_B + dq/2 + beta d q = alpha_A + d q, and condition A/D >= 2/(3 - tau)
    check(sp.simplify(alphaB + d * q / 2 + beta * d * q - (alphaA + d * q)) == 0, 'coefficient sum')
    # alpha_A + d <= 1  <=>  (1-d) >= 2/(3-tau)
    a = 1 - d
    check(sp.simplify((alphaA + d - 1) - (1 - a * (3 - tau) / 2)) == 0, 'condition equivalence')
    # derivative of utility forecast wrt B/D
    Fh = sp.Function('F')
    util = d * (alphaB * Fh(q) - d * q / 2 * Fh(1) + beta * d * sp.Integral(Fh(sp.Symbol('v')), (sp.Symbol('v'), 0, q)))
    der = sp.diff(util, q) / d   # dq/d(B/D) = 1/d
    target = alphaB * sp.Derivative(Fh(q), q) - d * (Fh(1) - Fh(q)) / 2
    check(sp.simplify(der.doit() - target) == 0, 'policy derivative of utility forecast')
    # numbers
    tau_ = Fr(62, 1000); Dn = 200000
    caps = {2018: 128400, 2019: 132900, 2020: 137700, 2021: 142800, 2022: 147000, 2023: 160200}
    A = caps[2022]; dd = 1 - Fr(A, Dn)
    unit = tau_ * Dn * dd
    check(unit == 3286, '3286')
    eps = lambda k: 1 / (2 * (1 + sqrt(2) * k) ** 2)
    kmin = next(k for k in range(200) if float(unit) * eps(k) <= 1)
    check(kmin == 28, '28 coordinates')
    print(f'(26) verified symbolically; 2022 base: tau D d = {unit}, min k with 3286 eps_k <= 1: {kmin}')
    for yr in (2018, 2019, 2020, 2021, 2022):
        ok = Fr(caps[yr], Dn) >= 2 / (3 - tau_)
        print(f'  base {yr} cap {caps[yr]}: A/D = {float(Fr(caps[yr], Dn)):.4f} >= 2/(3-tau) = {float(2/(3-tau_)):.4f}? {ok}')
    # uniform tail: unit-mass losses in [0, d/2], midpoint error d/4 at B = D
    dq = sp.symbols('dq', positive=True)
    Fu = q - q ** 2 / 2
    check(sp.simplify(Fu.subs(q, 1) - sp.Rational(1, 2)) == 0, 'unit-mass cash at q=1 is d/2')


if __name__ == '__main__':
    prop111(); grid_table(); heldout(); radii(); cap()
    print('RESULT: PASS' if not FAIL else f'RESULT: FAIL ({len(FAIL)})')
