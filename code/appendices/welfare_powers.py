"""Appendix B: Theorems B.1 and B.2 (welfare and higher powers of the transfer).

Theorem B.1, lower bound: the signed measures sigma_i annihilate polynomials of degree <= r,
have positive and negative parts of mass one, and the antipodal pair has gap exactly
2^(-r) l^r / n at a = x_i + l (exact, any values of the other u_j).
Theorem B.1, upper bound: the decoder of the proof (moments M_ij = int_0^{s_i} Q^j, R_di, the
penalty for even r) has error <= (1/(r + 1) + 1{r even} 2^((r-3)/2)) / m^(r+1) on random atomic
laws, r = 1, ..., 4 (exact moments; the penalty with a half-integer power in floating point).
Budget arithmetic: r 2^(r-1) + 2^r p 2^(p-1) and r 2^r + 1 + 4 2^(r-1) p 2^(p-1) <= (r + 2)^2 4^r.
Theorem B.2: the tent integral 1/(12 N^2); the signed welfare difference identity; the
accumulation factor 2 rho (1 - rho^(2j))/(1 + rho) <= min(1, 8B); the cell errors of C_hat
(<= 2 delta^3 for point targets, <= 2 delta^2 for general targets) on random quantiles; total
variation 2 and intercept variation 7 of the secant data; 15 = 9 + 2(1 + 2).

Run from the repository root:  python3 -I -B code/appendices/welfare_powers.py
About 10 seconds.
"""
from fractions import Fraction as Fr
from math import comb
import math
import random

random.seed(11)
ok = True


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        ok = False


# ---------------- B.1 lower bound -------------------------------------------------------
good = True
for r in range(1, 5):
    for n in range(1, 6):
        l = Fr(1, n * (r + 1))
        xs = [Fr(i - 1, n) for i in range(1, n + 1)]

        def sigma(i):
            return [(xs[i] + j * l, Fr((-1) ** j * comb(r + 1, j), 2 ** r)) for j in range(r + 2)]
        for i in range(n):
            sg = sigma(i)
            good &= sum(m for _, m in sg if m > 0) == 1 and sum(-m for _, m in sg if m < 0) == 1
            good &= all(sum(m * x ** deg for x, m in sg) == 0 for deg in range(r + 1))
        for trial in range(10):
            u = [Fr(random.randint(-3, 3), 3) for _ in range(n)]
            i = random.randrange(n)
            u[i] = Fr(random.choice([-1, 1]))

            def law(uu):
                out = []
                for t in range(n):
                    for x, m in sigma(t):
                        wgt = (1 + uu[t]) / 2 if m > 0 else (1 - uu[t]) / 2
                        out.append((x, abs(m) * wgt / n))
                return out
            a = xs[i] + l
            G = lambda L: sum(m * max(a - x, 0) ** r for x, m in L)
            gap = abs(G(law(u)) - G(law([-v for v in u])))
            good &= sum(m for _, m in law(u)) == 1
            good &= gap == l ** r / (2 ** r * n)
            good &= gap / 2 == Fr(1, 2 ** (r + 1) * (r + 1) ** r * n ** (r + 1))
check(good, "B.1 lower bound: annihilation, unit parts, gap 2^-r l^r/n, half gap = printed bound (r<=4, n<=5)")


# ---------------- B.1 upper bound -------------------------------------------------------
def pooled_pieces(law):
    """pooled quantile Q on [0,2] of law + Lebesgue[0,1] as list of (s0, s1, kind, value):
    kind 'lin' means Q(s) = s - c on [s0,s1]; kind 'const' means Q = x."""
    atoms = sorted(law)
    pieces = []
    s = Fr(0); x = Fr(0); c = Fr(0)  # Q(s) = s - c on Lebesgue stretches
    for xa, m in atoms:
        if xa > x:
            pieces.append((s, s + (xa - x), 'lin', c))
            s += xa - x; x = xa
        pieces.append((s, s + m, 'const', xa))
        s += m; c += m
    if x < 1:
        pieces.append((s, s + (1 - x), 'lin', c))
    return pieces


def int_Qpow(pieces, S, j):
    tot = Fr(0)
    for s0, s1, kind, v in pieces:
        hi = min(s1, S)
        if hi <= s0:
            continue
        if j == 0:
            tot += hi - s0
        elif kind == 'const':
            tot += (hi - s0) * v ** j
        else:
            tot += ((hi - v) ** (j + 1) - (s0 - v) ** (j + 1)) / (j + 1)
    return tot


def decode(Mrow, s, a, r, m):
    # Mrow[i][j] = M_ij for i = 0..m, j = 0..r
    def R(d, i):
        return sum(comb(d, j) * (-1) ** j * a ** (d - j) * Mrow[i][j] for j in range(d + 1)) - a ** (d + 1) / (d + 1)
    if r % 2 == 1:
        val = max(R(r, i) for i in range(m + 1))
        return min(max(float(val), 0.0), 1.0)
    p = (r + 1) / 2
    R1 = [R(1, i) for i in range(m + 1)]
    mx = max(R1)
    best = -1e9
    for i in range(m + 1):
        Di = min(Fr(2), mx - R1[i])
        best = max(best, float(R(r, i)) - 2 ** (r - 1) * float(Di) ** p)
    return min(max(best, 0.0), 1.0)


good = True
worst_ratio = 0.0
for r in range(1, 5):
    for m in range(1, 6):
        bound = (1 / (r + 1) + (2 ** ((r - 3) / 2) if r % 2 == 0 else 0)) / m ** (r + 1)
        s = [Fr(2 * i, m) for i in range(m + 1)]
        for trial in range(8):
            nat = random.randint(1, 4)
            law = {}
            ws = [random.randint(1, 5) for _ in range(nat)]
            for wv in ws:
                x = Fr(random.randint(0, 30), 30)
                law[x] = law.get(x, 0) + Fr(wv, sum(ws))
            law = list(law.items())
            pcs = pooled_pieces(law)
            Mrow = [[int_Qpow(pcs, si, j) for j in range(r + 1)] for si in s]
            for ai in range(0, 41):
                a = Fr(ai, 40)
                est = decode(Mrow, s, a, r, m)
                tru = float(sum(mm * max(a - x, 0) ** r for x, mm in law))
                err = abs(est - tru)
                good &= err <= bound + 1e-12
                worst_ratio = max(worst_ratio, err / bound)
check(good, f"B.1 decoder error within the printed upper bound (r<=4, m<=5, 41 thresholds); largest error/bound = {worst_ratio:.3f}")

# pooled quantile sanity: int_0^2 Q = 1/2 + E x
good = True
for trial in range(50):
    law = [(Fr(random.randint(0, 9), 9), Fr(1, 2)), (Fr(random.randint(0, 9), 9), Fr(1, 2))]
    pcs = pooled_pieces(law)
    good &= int_Qpow(pcs, Fr(2), 1) == Fr(1, 2) + sum(m * x for x, m in law) and pcs[-1][1] == 2
check(good, "pooled-quantile routine: total length 2 and int_0^2 Q = 1/2 + E x")

good = True
for r in range(1, 21):
    p = (r + 1) / 2
    pen = (2 ** (r - 1) * p * 2 ** (p - 1)) if r % 2 == 0 else 0
    code = r * 2 ** (r - 1) + 2 * pen
    thr = r * 2 ** r + 1 + 4 * pen
    good &= code <= (r + 2) ** 2 * 4 ** r and thr <= (r + 2) ** 2 * 4 ** r
check(good, "decoder Lipschitz bounds r2^(r-1)+2pen and r2^r+1+4pen stay below L_r=(r+2)^2 4^r (r<=20)")

# ---------------- B.2 ---------------------------------------------------------------------
good = True
for N in range(1, 30):
    n = 2 * N
    Lb = Fr(2, n)
    tent = 2 * (Fr(1, 4) * (Lb / 2) ** 3 / 3)            # int of (x/2)^2 over two halves
    good &= tent == Lb ** 3 / 48 and 4 * N * tent == Fr(1, 12 * N * N)
    good &= Fr(1, 4) * Fr(1, 12 * N * N) == Fr(1, 48 * N * N)
    good &= Fr(1, 2) * Fr(1, 2 ** 3 * 3 ** 2 * N ** 3) == Fr(1, 144 * N ** 3)
check(good, "tent integral (2/n)^3/48, sum 1/(12N^2), quarter 1/(48N^2), first-date 1/(144N^3)")

# signed welfare identity, pointwise algebra: with W(Q) = (1/2) int (1-Q)^2 - 1/6 at a = 1,
# gap(R) = W(r Q+ + (1-r)R) - W(r Q- + (1-r)R); gap(Q+) - gap(Q-) = r(1-r) int (Q+ - Q-)^2
good = True
for trial in range(200):
    rr = Fr(random.randint(0, 20), 20)
    qp = [Fr(random.randint(0, 50), 50) for _ in range(7)]
    qm = [Fr(random.randint(0, 50), 50) for _ in range(7)]

    def W(Q):
        return sum((1 - v) ** 2 for v in Q) / 2
    def gap(R):
        return W([rr * a + (1 - rr) * b for a, b in zip(qp, R)]) - W([rr * a + (1 - rr) * b for a, b in zip(qm, R)])
    good &= gap(qp) - gap(qm) == rr * (1 - rr) * sum((a - b) ** 2 for a, b in zip(qp, qm))
check(good, "signed welfare gaps: difference equals rho^j(1-rho^j) int (Q+ - Q-)^2 (200 exact cases)")

# accumulation factor
good = True
for num in range(0, 41):
    rho = Fr(num, 40)
    Bj = Fr(0)
    for j in range(0, 80):
        Bj = max(Bj, rho ** j * (1 - rho ** j))
        fac = 2 * rho * (1 - rho ** (2 * j)) / (1 + rho)
        good &= fac <= 1 and fac <= 8 * Bj
check(good, "2 rho (1-rho^{2j})/(1+rho) <= min(1, 8 B) with B over dates 0..j (rho in steps of 1/40, j < 80)")


# C_hat cell errors and secant data, floating point on fine grids
def rand_quantile(K):
    # random nondecreasing 1-Lipschitz Q on [0,2] with Q(0)=0, Q(2)=1: slopes in [0,1] averaging 1/2
    sl = [random.random() for _ in range(K)]
    tot = sum(sl) * 2 / K
    if tot == 0:
        return None
    sl = [v / tot / 2 * 1.0 for v in sl]
    sl = [v * (1 / (sum(sl) * 2 / K)) for v in sl]
    if max(sl) > 1:
        return None
    return sl


def Qval(sl, v):
    K = len(sl); hstep = 2 / K
    i = min(int(v / hstep), K - 1)
    return sum(sl[:i]) * hstep + sl[i] * (v - i * hstep)


good = True
tv_ok = True
for trial in range(40):
    sl = None
    while sl is None:
        sl = rand_quantile(random.choice([3, 7, 50]))
    for m in (2, 4, 8):
        delta = 2 / m
        for point in (True, False):
            if point:
                p = random.random()
                R = lambda v, p=p: min(v, p) + max(v - 1 - p, 0)
            else:
                sl2 = None
                while sl2 is None:
                    sl2 = rand_quantile(9)
                R = lambda v, sl2=sl2: Qval(sl2, v)
            G = 400
            C = 0.0; Ch = 0.0; worst = 0.0
            slopes = []; inters = []
            for c in range(m):
                a0, a1 = c * delta, (c + 1) * delta
                vs = [a0 + (a1 - a0) * (i + 0.5) / G for i in range(G)]
                Rbar = sum(R(v) for v in vs) / G
                vbar = (a0 + a1) / 2
                dsl = (R(a1) - R(a0)) / delta if point else 0.0
                slopes.append(dsl); inters.append(Rbar - dsl * vbar)
                for v in vs:
                    q = Qval(sl, v)
                    C += q * R(v) * delta / G
                    Ch += q * (Rbar + dsl * (v - vbar)) * delta / G
                worst = max(worst, abs(C - Ch))
            lim = 2 * delta ** 3 if point else 2 * delta ** 2
            good &= worst <= lim + 1e-9
            if point:
                tv = sum(abs(a - b) for a, b in zip(slopes, slopes[1:]))
                ti = sum(abs(a - b) for a, b in zip(inters, inters[1:]))
                tv_ok &= tv <= 2 + 1e-9 and ti <= 7 + 1e-9 and max(abs(x) for x in inters) <= 2 + 1e-9
check(good, "prefix errors of C_hat: <= 2 delta^3 (point targets), <= 2 delta^2 (general targets), random cases")
check(tv_ok, "secant slopes: total variation <= 2; intercepts |.| <= 2 with variation <= 7")
check(9 + 2 * (1 + 2) == 15 and 1 + 2 * 2 + 1 * 2 == 7 and 2 + 7 == 9, "constants 7, 9 = 2 + 7 and 15 = 9 + 2(1 + 2)")

print("RESULT: PASS" if ok else "RESULT: FAIL")
