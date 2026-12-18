"""Section 6: Theorem 6.1, the path-tree bound, Proposition 6.2.

1. Theorem 6.1 on a small instance, solved exactly by z3 (linear real arithmetic, that is,
   finitely many linear programs): three types with unit discrete metric, identity
   transition, two isolated policies reporting the masses of types 1 and 2, A = B = C = 1, eight
   laws on the boundary of a square around the uniform law. The finite test FAILS for k = 1
   (no exact recursive statistic with one coordinate) and SUCCEEDS for k = 2.
2. The rounding recursion a_{t+1} = L_F (a_t + 1), b_{t+1} = C (b_t + 1) of the path-tree bound
   (paragraph "Forecast error on a finite path tree"), against a brute-force worst case on
   random Lipschitz scalar systems (exact fractions).
3. Proposition 6.2: the tent function is 1-Lipschitz with peak 2^(-n-2); the k + 1 reports
   e_1, ..., e_k, peak * e_{k+1} are independent modulo constants on k + 2 types (exact rank).

Run from the repository root:  python3 -I -B code/certificates/finite_certificates.py
About 5 seconds.
"""
from fractions import Fraction as Fr
import itertools, random
import z3

ok = True

def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok = ok and bool(cond)

# ---------- 1. Theorem 6.1 toy instance ----------
eps = Fr(1, 10)
pts = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
laws = []
for v1, v2 in pts:
    m1 = Fr(1, 3) + eps * v1
    m2 = Fr(1, 3) + eps * v2
    laws.append((m1, m2, 1 - m1 - m2))

def tv(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / 2

def zabs(e):
    return z3.If(e >= 0, e, -e)

def finite_test(k):
    s = z3.Solver()
    z = [[z3.Real(f"z_{i}_{c}") for c in range(k)] for i in range(len(laws))]
    def supn(i, j):
        terms = [zabs(z[i][c] - z[j][c]) for c in range(k)]
        m = terms[0]
        for t in terms[1:]:
            m = z3.If(t > m, t, m)
        return m
    for i in range(len(laws)):
        for c in range(k):
            s.add(z[i][c] >= -1, z[i][c] <= 1)
    for i, j in itertools.combinations(range(len(laws)), 2):
        d = supn(i, j)
        s.add(d <= z3.RealVal(str(tv(laws[i], laws[j]))))  # A = 1 (T Lipschitz)
        for p in (0, 1):  # same policy, d_P = 0; reports are masses of types 1, 2
            g = abs(laws[i][p] - laws[j][p])
            s.add(z3.RealVal(str(g)) <= d)                    # B = 1
        # identity transition: C constraint ||z_F_i - z_F_j|| <= C D_ij is implied
        # cross-policy pairs: d_P = 1 and reports in [0,1], implied as well
    return s.check()

check(finite_test(1) == z3.unsat, "Theorem 6.1 toy: finite test fails for k=1 (certificate of impossibility)")
check(finite_test(2) == z3.sat, "Theorem 6.1 toy: finite test succeeds for k=2")

# ---------- 2. rounding recursion of the path-tree bound ----------
random.seed(1)
def rounding_trial():
    LF = Fr(random.randint(1, 30), 10); C = Fr(random.randint(1, 30), 10)
    A = Fr(random.randint(0, 20), 10); delta = Fr(1, random.randint(5, 50))
    # worst case scalar systems: F(x,u) = LF*(x+u), T = A x, U(z,u) = C (z+u)
    a, b = Fr(1), A
    x, xt = Fr(0), delta          # true initial and rounded initial, distance delta
    z, zt = A * x, A * xt
    good = True
    for t in range(6):
        good &= abs(x - xt) <= a * delta and abs(z - zt) <= b * delta
        u, ut = Fr(0), delta
        x, xt = LF * (x + u), LF * (xt + ut)
        z, zt = C * (z + u), C * (zt + ut)
        a, b = LF * (a + 1), C * (b + 1)
    return good
check(all(rounding_trial() for _ in range(300)), "path-tree rounding: state and code gaps <= a_t delta, b_t delta (attained by linear systems)")

# ---------- 3. Proposition 6.2 ----------
def tent(t, n):
    lo, hi = Fr(1, 2 ** (n + 1)), Fr(1, 2 ** n)
    if t <= lo or t >= hi:
        return Fr(0)
    return min(t - lo, hi - t)
good = True
for n in range(1, 7):
    xs = [Fr(i, 2 ** (n + 6)) for i in range(0, 2 ** 6 + 1)]
    vals = [tent(x, n) for x in xs]
    good &= max(vals) == Fr(1, 2 ** (n + 2))
    good &= all(abs(vals[i + 1] - vals[i]) <= xs[i + 1] - xs[i] for i in range(len(xs) - 1))
check(good, "Prop 6.2: tent on [2^-n-1, 2^-n] is 1-Lipschitz with peak 2^-n-2 (n=1..6)")

def rank(rows):
    rows = [list(r) for r in rows]; r = 0
    ncol = len(rows[0])
    for c in range(ncol):
        piv = next((i for i in range(r, len(rows)) if rows[i][c] != 0), None)
        if piv is None: continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i][c] != 0:
                f = rows[i][c] / rows[r][c]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[r])]
        r += 1
    return r
good = True
for k in range(0, 6):
    for n in range(1, 4):
        peak = Fr(1, 2 ** (n + 2))
        funcs = []
        for j in range(1, k + 1):
            funcs.append([Fr(int(x == j)) for x in range(k + 2)])
        funcs.append([peak * int(x == k + 1) for x in range(k + 2)])
        ones = [Fr(1)] * (k + 2)
        good &= rank(funcs + [ones]) - 1 == k + 1
check(good, "Prop 6.2: halting case gives k+1 report functions independent modulo constants (k=0..5)")

print("RESULT: PASS" if ok else "RESULT: FAIL")
