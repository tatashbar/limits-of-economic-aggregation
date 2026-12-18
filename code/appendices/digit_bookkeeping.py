"""Appendices C and D (elementary steps) and the stability example of Section E.1.

These checks do NOT check the cited projection theorem (equation (27), from Gan, Guo and Wang)
nor the probabilistic and parameter-averaging steps of Appendix D; they check the inequalities
between exponents and counts that the two proofs state.
Theorem C.1: with alpha > 1 - tau/4, D/K < tau/4, C_K sqrt(b) < tau/4 the exponent gap
     tau - (1 - alpha + D/K + C_K sqrt b) is positive (contradiction for large m); the
     covering count and the arithmetic of the Hausdorff exponent.
Proposition C.2: the counting step: average >= delta^(-1+2b), at most 3/delta per word, so the
     fraction is >= delta^(2b)/6.
Theorem D.1: for U in [0, T/2], Y = max(U, (T - U)/2), Delta = T - U - Y: Delta >= 0, 2Y + U >= T,
     Y >= U, Y = U or Y = Delta, U + Delta >= T/2; the three exponent inequalities (q >= s),
     (2 = q < s <= 3), (q = 1) with the final gain (xi/6)(1 - p) d_q T.
Section E.1 ("A stability check that matters"): C_0 = B((1 - gamma)x - t_0)/(1 - gamma/2) = 16/31
     and dC_0/dx = 480/31 for B = 16, x = 1/6, gamma = 1/16, t_0 = 1/8; interior deposit and
     clearing price s = 14/93; dividing by 8 fails and the scaled bound 1/(8B) works.
Illustration (not evidence for an almost-everywhere statement): log2 Q_m(rho)/m for m <= 18
at a few rho (floating point); about 0.98 at rho = 0.55, 0.7, 0.8, 0.9 and 0.745 at the
inverse golden ratio, a Pisot exception.
Exact rational arithmetic except the illustration.

Run from the repository root:  python3 -I -B code/appendices/digit_bookkeeping.py
About a minute.
"""
from fractions import Fraction as Fr
import itertools
import random

random.seed(3)
ok = True


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        ok = False


# ---- C.1 / C.2 exponent arithmetic -------------------------------------------------------
good = True
for tau in [Fr(i, 20) for i in range(1, 20)]:
    for frac_a in (Fr(1, 100), Fr(1, 2), Fr(99, 100)):
        alpha = 1 - tau / 4 + frac_a * tau / 4          # in (1 - tau/4, 1)
        if alpha >= 1:
            continue
        for dk in (Fr(1, 100), Fr(1, 2), Fr(99, 100)):
            DK = dk * tau / 4
            for cb in (Fr(1, 100), Fr(1, 2), Fr(99, 100)):
                Cb = cb * tau / 4
                lhs = 1 - alpha + DK + Cb
                good &= lhs < 3 * tau / 4
                # contradiction: delta^{-2+tau} >= c delta^{-1-alpha+D/K+C sqrt b} needs exponent > 0
                good &= (-1 + tau + alpha - DK - Cb) > 0
check(good, "C.1: 1-alpha+D/K+C_K sqrt b < 3tau/4 and the box-count exponents contradict for large m")

good = True
for K in range(2, 12):
    for b in (Fr(1, 100), Fr(1, 10)):
        # O(delta^{-1-1/K+b}) intervals of length 2 u delta = 2 delta^{1+1/K}: total O(delta^b)
        good &= (-1 - Fr(1, K) + b) + (1 + Fr(1, K)) == b
        dcrit = 1 - b / (1 + Fr(1, K))
        for dd in (dcrit + Fr(1, 1000), dcrit + Fr(1, 10)):
            good &= (-1 - Fr(1, K) + b) + dd * (1 + Fr(1, K)) > 0     # geometric convergence
check(good, "C.1: total length O(delta^b); d-th power sums converge for d > 1 - b/(1+1/K)")

good = True
for trial in range(2000):
    # words with capture counts c_w in [0, X], X = 3/delta, average >= A0; fraction with c_w >= A0/2
    X = random.randint(10, 60); A0 = Fr(random.randint(1, X))
    n = random.randint(1, 30)
    # adversarial: put as much as possible just below A0/2, rest at X
    below = A0 / 2 - Fr(1, 1000)
    # minimal number of words at X to reach average A0
    k = 0
    while (k * X + (n - k) * below) / n < A0:
        k += 1
    good &= Fr(k, n) >= A0 / (2 * X) - Fr(1, 10 ** 9)
check(good, "C.2: average >= A and values <= X force a fraction >= A/(2X) of words with >= A/2 (A/(2X) = delta^{2b}/6)")

# ---- D.1 case analysis --------------------------------------------------------------------
good = True
grid_p = [Fr(i, 10) for i in range(0, 10)]
grid_xi = [Fr(1, 6 ** j) for j in range(0, 3)] + [Fr(1, 2)]
for T in [Fr(i, 2) for i in range(1, 41)]:
    for Ui in range(0, 21):
        U = T / 2 * Fr(Ui, 20)
        Y = max(U, (T - U) / 2)
        Dl = T - U - Y
        good &= Dl >= 0 and 2 * Y + U >= T and Y >= U and (Y == U or Y == Dl) and U + Dl >= T / 2
check(good, "D.1: Y, Delta relations and U + Delta >= T/2 on a grid")

good_qs = good_2 = good_1 = True
s_grid = [Fr(1) + Fr(i, 5) for i in range(1, 11)]           # s in (1, 3]
grid_p = [Fr(i, 5) for i in range(0, 5)]
for s in s_grid:
    for p in grid_p:
        for xi in grid_xi:
            for T in [Fr(i, 2) for i in range(1, 25)]:
                for Ui in range(0, 11):
                    U = T / 2 * Fr(Ui, 10)
                    Y = max(U, (T - U) / 2); Dl = T - U - Y
                    # case q >= s, with d_{q-1} = min(q-1, s) for q = ceil(s) .. 4
                    for q in range(2, 5):
                        if q < s:
                            continue
                        dq1 = min(Fr(q - 1), s)
                        lhs = (p + xi * (1 - p)) * s * U + p * s * Y + p * dq1 * Dl + Dl
                        rhs = p * s * T + (1 - p) * (xi * s * U + Dl)
                        good_qs &= lhs >= rhs
                        good_qs &= rhs >= (p + xi / 6 * (1 - p)) * s * T      # d_q = s here
                    # case 2 = q < s <= 3, any m >= 2T
                    if s > 2:
                        for mextra in (Fr(0), Fr(1, 3), T):
                            m = 2 * T + mextra
                            M = m - s * U
                            lhs = (p + xi * (1 - p)) * s * U + p * min(M, 2 * Y) + p * min(max(M - s * Y, 0), Dl) + Dl
                            rhs = 2 * p * T + (1 - p) * (xi * s * U + Dl)
                            good_2 &= lhs >= rhs and rhs >= (p + xi / 6 * (1 - p)) * 2 * T
                    # case q = 1: Y = U, Delta = T - 2U, m >= T
                    Y1 = U; D1 = T - 2 * U
                    d2 = min(Fr(2), s)
                    for mextra in (Fr(0), Fr(1, 2), T):
                        m = T + mextra
                        lhs = (p + xi * (1 - p)) * d2 * U + p * min(max(m - s * U, 0), U) + D1
                        rhs = p * T + (1 - p) * (xi * U + D1)
                        good_1 &= lhs >= rhs and rhs >= (p + xi / 6 * (1 - p)) * T
check(good_qs, "D.1 case q >= s: exponent >= p s T + (1-p)(xi s U + Delta) >= [p + (xi/6)(1-p)] s T")
check(good_2, "D.1 case 2 = q < s <= 3: exponent >= 2pT + (1-p)(xi s U + Delta) >= [p + (xi/6)(1-p)] 2T")
check(good_1, "D.1 case q = 1: exponent >= pT + (1-p)(xi U + Delta) >= [p + (xi/6)(1-p)] T")


# ---- E.1 stability example ----------------------------------------------------------------
B = Fr(16); gamma = Fr(1, 16); t0 = Fr(1, 8); x = Fr(1, 6); R = 2 * B
C0 = B * ((1 - gamma) * x - t0) / (1 - gamma / 2)
s = x - C0 / R
check(C0 == Fr(16, 31), "C_0 = 16/31")
check(0 < C0 < 1 and 0 <= s <= 1, f"deposit interior (0<C_0<1) and clearing s = P - 1 = {s} in [0,1]")
check(C0 == min(max(B * (x - t0 - gamma * s), 0), 1), "C_0 solves D = [B(x - t_0 - gamma s)]_0^1 with s = x - D/R")
dC = B * (1 - gamma) / (1 - gamma / 2)
check(dC == Fr(480, 31), "dC_0/dx = 480/31")
check(dC / 8 > 1 and dC / (8 * B) < 1, "dividing by 8 alone exceeds the unit encoder bound; 1/(8B) restores it")
good = all(B_ * (1 - gamma) / (1 - gamma / 2) / (8 * B_) < 1 for B_ in [Fr(4), Fr(10), Fr(100), Fr(10 ** 6)])
check(good, "slope B(1-gamma)/(1-gamma/2) divided by 8B equals 30/248 < 1 for every B")

# ---- Appendix E parity example: uniform laws on even / odd parity vectors of {0,1}^d ---------
good = True
for d in range(2, 7):
    vecs = list(itertools.product([0, 1], repeat=d))
    ev = [v for v in vecs if sum(v) % 2 == 0]; od = [v for v in vecs if sum(v) % 2 == 1]
    for size in range(1, d):
        for S in itertools.combinations(range(d), size):
            me = {}; mo = {}
            for v in ev:
                key = tuple(v[i] for i in S); me[key] = me.get(key, 0) + Fr(1, len(ev))
            for v in od:
                key = tuple(v[i] for i in S); mo[key] = mo.get(key, 0) + Fr(1, len(od))
            good &= me == mo
    ones = tuple([1] * d)
    good &= (ones in ev) != (ones in od)
    pe = sum(Fr(1, len(ev)) for v in ev if v == ones); po = sum(Fr(1, len(od)) for v in od if v == ones)
    good &= abs(pe - po) == Fr(1, 2 ** (d - 1))
check(good, "parity laws agree on every proper subset of attributes; product expectation differs by 2^-(d-1) (d<=6)")

# ---- illustration of Q_m(rho) (floating point; not a proof) -------------------------------
print("illustration: log2 Q_m(rho) / m, 2^-m separated packing of the 2^m digit sums")
for rho in (0.55, 0.618033988749895, 0.7, 0.8, 0.9):
    row = []
    for m in (10, 14, 18):
        vals = [0.0]
        for j in range(m):
            pw = rho ** j
            vals = vals + [v + pw for v in vals]
        vals.sort()
        sep = 2.0 ** -m
        cnt = 0; last = -1e9
        for v in vals:
            if v >= last + sep:
                cnt += 1; last = v
        import math
        row.append(round(math.log2(cnt) / m, 3))
    print(f"  rho = {rho:.4f}: m = 10, 14, 18 -> {row}")

print("RESULT: PASS" if ok else "RESULT: FAIL")
