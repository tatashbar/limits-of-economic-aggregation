"""Appendix C: the finite conventions of the specialization (27) and the counting step of Proposition C.2, exact.

(27) applies Theorem 2.1 of Gan, Guo and Wang (arXiv 2211.09508, version 2), which is cited and
not checked here; this program checks only the finite conventions of the specialization.
 G1  Their delta-net (their (2.4)): delta <= |t1 - t2| for distinct net points, and every t in
     [-1, 1] has a net point t' with delta <= |t - t'| < 2 delta. Our grid: t_j = -1 + j delta,
     delta = 2^(-m), j = 0..2^(m+1). Checked exactly at every grid point, every midpoint and 200
     random rationals, m = 1..10.
 G2  Their curve gamma(t) = (t/1!, ..., t^n/n!) has gamma'(t) = (1, t, ..., t^(n-1)/(n-1)!) = v(t)
     of Appendix C, and the first-order tangent space is spanned by gamma'(t) (one short side;
     alpha in (0, 1)). Non-degeneracy det[gamma', ..., gamma^(n)] = 1 (exact, n = 2..7, random
     rational t).
 G3  Exponents: with their O(sqrt eps) taken as 10^(10n) sqrt eps (n = K), the choice
     1 - tau/4 < alpha < 1, D/K < tau/4, C_K sqrt b < tau/4 gives tau > 1 - alpha + D/K + C_K sqrt b;
     b = (tau/(8 C_K))^2 is an explicit admissible value (exact rationals; C_K = 10^(10K)).
 G4  The pigeonhole step of Proposition C.2: if the total number of captures is at least
     W delta^(-1+2b) (W words) and each word is captured in at most 3/delta directions, then at
     least a fraction delta^(2b)/6 of the words is captured at least delta^(-1+2b)/2 times.
     Checked as the extremal linear inequality, exactly, on a grid.

Run from the repository root:  python3 -I -B code/appendices/projection_conventions.py
About 2 minutes.
"""
from fractions import Fraction as Fr
import random

random.seed(7)
ok = True


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        ok = False


# G1
good = True
for m in range(1, 11):
    dl = Fr(1, 2 ** m)
    grid = [-1 + j * dl for j in range(2 ** (m + 1) + 1)]
    good &= grid[-1] == 1
    good &= all(grid[i + 1] - grid[i] >= dl for i in range(len(grid) - 1))
    tests = list(grid) + [(grid[i] + grid[i + 1]) / 2 for i in range(len(grid) - 1)]
    tests += [Fr(random.randint(-10 ** 6, 10 ** 6), 10 ** 6) for _ in range(200)]
    for t in tests:
        good &= any(dl <= abs(t - g) < 2 * dl for g in grid)
check(good, "G1: the full grid of spacing delta = 2^-m on [-1,1] is a delta-net in the sense of GGW (2.4)")

# G2


def fact(k):
    r = 1
    for i in range(2, k + 1):
        r *= i
    return r


def deriv_vec(t, n, order):
    # d^order/dt^order of (t^k / k!)_{k=1..n}
    out = []
    for k in range(1, n + 1):
        if k < order:
            out.append(Fr(0))
        else:
            out.append(Fr(t) ** (k - order) / fact(k - order))
    return out


def det(M):
    M = [row[:] for row in M]
    n = len(M)
    dt = Fr(1)
    for c in range(n):
        piv = next((r for r in range(c, n) if M[r][c] != 0), None)
        if piv is None:
            return Fr(0)
        if piv != c:
            M[c], M[piv] = M[piv], M[c]
            dt = -dt
        dt *= M[c][c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            for k in range(c, n):
                M[r][k] -= f * M[c][k]
    return dt


good = True
for n in range(2, 8):
    for _ in range(5):
        t = Fr(random.randint(-100, 100), 100)
        g1 = deriv_vec(t, n, 1)
        v = [t ** j / fact(j) for j in range(n)]
        good &= g1 == v
        good &= det([deriv_vec(t, n, o) for o in range(1, n + 1)]) == 1
check(good, "G2: gamma'(t) = v(t) and det[gamma',...,gamma^(n)] = 1 for the moment curve, n = 2..7")

# G3
good = True
for K in range(2, 9):
    CK = Fr(10) ** (10 * K)
    for tau in [Fr(i, 16) for i in range(1, 16)]:
        alpha = 1 - tau / 8                      # in (1 - tau/4, 1)
        DK = tau / 8                              # D/K < tau/4
        b = (tau / (8 * CK)) ** 2                 # C_K sqrt b = tau/8 < tau/4
        Csb = CK * (tau / (8 * CK))
        good &= alpha > 1 - tau / 4 and alpha < 1 and DK < tau / 4 and Csb < tau / 4
        good &= 1 - alpha + DK + Csb < 3 * tau / 4 < tau
        # box count: upper exponent 2 - tau versus lower exponent 1 + alpha - D/K - C sqrt b
        good &= (1 + alpha - DK - Csb) - (2 - tau) >= tau / 4 - Fr(0)
check(good, "G3: explicit admissible alpha, D/K, b with C_K = 10^{10K}; exponent gap >= tau/4 > 0")

# G4  minimise the captured fraction x subject to x*(3/delta) + (1-x)*(A/2) >= A, A = delta^{-1+2b}
good = True
for m in range(2, 30):
    dl = Fr(1, 2 ** m)
    for b in (Fr(1, 100), Fr(1, 20), Fr(1, 8)):
        # use A = 2^{m(1-2b)} as an exact rational surrogate: any A in [1, 1/delta] must work
        for A in (Fr(1), Fr(2 ** m) / 7, Fr(2 ** m) / 2, Fr(2 ** m)):
            if A > 3 / dl:
                continue
            xmin = (A / 2) / (3 / dl - A / 2)      # from x(3/delta - A/2) >= A/2
            good &= xmin >= (A * dl) / 6
check(good, "G4: C.2 pigeonhole: fraction of heavily captured words >= (A delta)/6 = delta^{2b}/6 for A = delta^{-1+2b}")

print("\nRESULT: " + ("PASS" if ok else "FAIL"))
