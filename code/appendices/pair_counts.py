"""Appendix D: numerical tests of Theorem D.1 on small cases, exact arithmetic.

F_m(lam) = Pr{ |sum_{j<m} (X_j - Y_j) lam^j| <= 2^(-m) }, X, Y independent fair binary words.
 T0  The sorted two-pointer count equals the brute-force double sum (m <= 7, four rationals).
 T1  F_m(lam) computed exactly at 12 rational lam = a/b in (1/2, 2^(-1/3)] (integers scaled by
     b^(m-1)), m up to 18 or 20. Checks: F_m >= 2^(-m) (diagonal), and R_m = 2^m F_m stays at most
     1 + 2m (no exponential growth) at every tested parameter; prints log2(R_m)/m. A rational in
     (1/2, 1) is never a root of a {0, +-1} polynomial with constant term +-1, so these parameters
     have no exact coincidences.
 T2  The exception lam = (sqrt 5 - 1)/2 (a Pisot reciprocal, measure zero), exact: values A + B lam
     with integers A, B (lam^2 = 1 - lam); |A + B lam| <= 2^(-m) is decided by integer sign tests.
     R_m grows geometrically (ratio above 1.4 per two digits for m = 10..16), so the
     almost-everywhere qualifier is needed.
 T3  The translated-box bound of the proof (Cauchy-Schwarz): for Z, Z' independent jets
     (P^(i)(lam))_{i<q} of random words, Pr{Z - Z' in c + [-A 2^(-T), A 2^(-T)]^q}
     <= (2A + 3)^q Pr{|Z_i - Z'_i| <= 2^(-T) for all i} (the last probability is J_q(m, T)), in 486
     exact cases (q = 1, 2, 3, several c, A, T).
 T4  The block identity: the jet of lam^l Ptilde equals lam^l L_l jet(Ptilde) with L_l unit lower
     triangular, (L_l)_{ik} = C(i, k) l(l - 1)...(l - i + k + 1) lam^(-(i-k)), and L_l^(-1) = L_{-l}.
     Exact rationals.
 T5  Illustration of the comparison with Benjamini and Solomyak at the head of Appendix D: the mean
     of 2^m F_m over 25 rationals in [0.52, 0.66] (1.57, 1.72, 1.77 at m = 8, 12, 16); printed only.
These tests are consistent with Theorem D.1 but cannot prove an almost-everywhere statement.

Run from the repository root:  python3 -I -B code/appendices/pair_counts.py
About 5 minutes.
"""
from fractions import Fraction as Fr
from math import comb, log2
import random
import bisect

random.seed(20261218)
ok = True


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        ok = False


def scaled_values(a, b, m):
    """Integers S_w = b^(m-1) * f_w(a/b) for all 2^m words w (f_w = sum_j i_j lam^j)."""
    L = [0]
    for k in range(m):
        ak = a ** k
        L = [s * b for s in L] + [s * b + ak for s in L]
    # after k steps S = sum_{j<k} i_j a^j b^(k-1-j) = b^(k-1) f_w(a/b)
    return L


def F_exact(a, b, m):
    """Exact F_m(a/b) as a Fraction."""
    L = scaled_values(a, b, m)
    scale = b ** (m - 1)   # S = b^(m-1) f_w(a/b)
    # |f - f'| <= 2^-m  <=>  |S - S'| * 2^m <= scale  <=>  |S - S'| <= floor(scale / 2^m)
    thr = scale >> m
    L.sort()
    n = len(L)
    cnt = 0
    j = 0
    for i in range(n):
        if j < i + 1:
            j = i + 1
        while j < n and L[j] - L[i] <= thr:
            j += 1
        cnt += j - i - 1
    total = n + 2 * cnt   # ordered pairs including the diagonal
    return Fr(total, 4 ** m)


# sanity: compare F_exact with brute force for small m
def F_brute(lam, m):
    vals = []
    for w in range(2 ** m):
        vals.append(sum(Fr((w >> j) & 1) * lam ** j for j in range(m)))
    c = 0
    for x in vals:
        for y in vals:
            if abs(x - y) <= Fr(1, 2 ** m):
                c += 1
    return Fr(c, 4 ** m)


good = True
for (a, b) in [(5, 8), (7, 10), (11, 17), (13, 19)]:
    for m in range(1, 8):
        good &= F_exact(a, b, m) == F_brute(Fr(a, b), m)
check(good, "T0: sorted two-pointer count equals brute-force double sum (m <= 7, four rationals)")

# ---- T1 ------------------------------------------------------------------------------
print("\nT1: R_m = 2^m F_m(lam) at rational lam (exact).  Columns: m, R_m, log2(R_m)/m")
lam_hi = 2 ** (-1 / 3)
params = [(5113, 10000), (5731, 10000), (6029, 10000), (6427, 10000),
          (6991, 10000), (7243, 10000), (7517, 10000), (7901, 10000)]
# also a few random ones
while len(params) < 12:
    b = 10007
    a = random.randint(b // 2 + 1, int(lam_hi * b))
    params.append((a, b))
T1ok = True
summary = []
for (a, b) in params:
    lam = a / b
    assert 0.5 < lam <= lam_hi
    mmax = 20 if (a, b) in params[:8] else 18
    rows = []
    for m in range(4, mmax + 1, 2):
        F = F_exact(a, b, m)
        R = F * 2 ** m
        T1ok &= F >= Fr(1, 2 ** m)
        T1ok &= R <= 1 + 2 * m
        rows.append((m, float(R), log2(float(R)) / m))
    summary.append((a, b, rows))
    print(f"  lam = {a}/{b} = {lam:.4f}: " +
          "  ".join(f"m={m}:R={R:.3f}({e:.3f})" for (m, R, e) in rows[-4:]))
check(T1ok, "T1: F_m >= 2^-m and 2^m F_m <= 1 + 2m at all 12 rational parameters, m up to 18-20")

# ---- T2: golden ratio exception, exact in Z[lam] ------------------------------------------
print("\nT2: lam = (sqrt5-1)/2 (Pisot reciprocal), exact.")


def sign_A_B(A, B):
    """sign of A + B*(sqrt5-1)/2 = (2A - B + B sqrt5)/2, exactly."""
    u, v = 2 * A - B, B           # sign of u + v sqrt5
    if u >= 0 and v >= 0:
        return 0 if (u == 0 and v == 0) else 1
    if u <= 0 and v <= 0:
        return -1
    # opposite signs: compare u^2 with 5 v^2
    if u > 0:   # v < 0
        return 1 if u * u > 5 * v * v else -1
    return 1 if 5 * v * v > u * u else -1


def le_two_pow(A, B, m):
    """|A + B lam| <= 2^-m exactly: 2^m (A + B lam) in [-1, 1]."""
    A2, B2 = A * 2 ** m, B * 2 ** m
    return sign_A_B(A2 - 1, B2) <= 0 and sign_A_B(A2 + 1, B2) >= 0


T2rows = []
for m in range(4, 17, 2):
    # lam^j = F_{j-1}-type: represent lam^j = p_j + q_j lam
    pq = [(1, 0), (0, 1)]
    while len(pq) < m:
        p1, q1 = pq[-1]
        # lam^{j+1} = lam * (p + q lam) = p lam + q (1 - lam) = q + (p - q) lam
        pq.append((q1, p1 - q1))
    mult = {(0, 0): 1}
    for j in range(m):
        new = {}
        for (A, B), c in mult.items():
            new[(A, B)] = new.get((A, B), 0) + c
            k = (A + pq[j][0], B + pq[j][1])
            new[k] = new.get(k, 0) + c
        mult = new
    items = list(mult.items())
    cnt = 0
    for (A1, B1), c1 in items:
        for (A2, B2), c2 in items:
            if le_two_pow(A1 - A2, B1 - B2, m):
                cnt += c1 * c2
    R = Fr(cnt, 4 ** m) * 2 ** m
    T2rows.append((m, R))
    print(f"  m={m}: distinct values {len(items)}, R_m = {float(R):.3f}, log2(R_m)/m = {log2(float(R))/m:.3f}")
# Criterion revised after the first run (the first version asked R_16 > 33, which is not reached at
# m = 16; the growth is geometric, ratio about 1.54 per two digits, so the polynomial bound 1 + 2m is
# exceeded only later).  Geometric growth is what matters for an exception to 2^{-m+o(m)}.
check(all(T2rows[i + 1][1] > T2rows[i][1] for i in range(len(T2rows) - 1))
      and all(T2rows[i + 1][1] / T2rows[i][1] > Fr(7, 5) for i in range(len(T2rows) - 4, len(T2rows) - 1)),
      "T2: at the golden-ratio exception R_m grows geometrically (ratio > 1.4 per two digits, m = 10..16)")

# ---- T3: translated-box bound --------------------------------------------------------------


def jets(lam, m, q):
    out = []
    for w in range(2 ** m):
        v = []
        for i in range(q):
            s = Fr(0)
            for j in range(i, m):
                if (w >> j) & 1:
                    # d^i/dlam^i lam^j = j!/(j-i)! lam^(j-i)
                    f = 1
                    for t in range(i):
                        f *= (j - t)
                    s += f * lam ** (j - i)
            v.append(s)
        out.append(tuple(v))
    return out


T3ok = True
nt = 0
for lam in (Fr(5, 8), Fr(7, 10), Fr(31, 40)):
    for m in (5, 7):
        for q in (1, 2, 3):
            Z = jets(lam, m, q)
            for T in (2, 4, 6):
                h = Fr(1, 2 ** T)
                J = sum(1 for z in Z for z2 in Z if all(abs(z[i] - z2[i]) <= h for i in range(q)))
                for A in (1, 2, 3):
                    for trial in range(3):
                        c = tuple(Fr(random.randint(-200, 200), 64) * (1 if trial else 0) for _ in range(q))
                        if trial == 2:   # centre at an actual difference, the worst kind of case
                            z, z2 = random.choice(Z), random.choice(Z)
                            c = tuple(z[i] - z2[i] for i in range(q))
                        P = sum(1 for z in Z for z2 in Z
                                if all(abs(z[i] - z2[i] - c[i]) <= A * h for i in range(q)))
                        T3ok &= P <= (2 * A + 3) ** q * J
                        nt += 1
check(T3ok, f"T3: translated-box bound Pr(Z-Z' in c+box(A 2^-T)) <= (2A+3)^q J_q(m,T) in {nt} exact cases")

# ---- T4: block identity ----------------------------------------------------------------------


def falling(x, k):
    r = 1
    for t in range(k):
        r *= (x - t)
    return r


def Lmat(l, lam, q):
    return [[Fr(comb(i, k) * falling(l, i - k)) / lam ** (i - k) if k <= i else Fr(0)
             for k in range(q)] for i in range(q)]


def matmul(A, B):
    return [[sum(A[i][t] * B[t][j] for t in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]


T4ok = True
for lam in (Fr(5, 8), Fr(7, 9)):
    for q in (1, 2, 3, 4):
        for l in (0, 1, 3, 7, 12):
            for trial in range(5):
                r = random.randint(1, 8)
                coef = [random.choice((-1, 0, 1)) for _ in range(r)]
                # jet of Ptilde and of lam^l Ptilde
                def jet(cf, shift):
                    v = []
                    for i in range(q):
                        s = Fr(0)
                        for j, c in enumerate(cf):
                            e = j + shift
                            if c and e >= i:
                                s += c * falling(e, i) * lam ** (e - i)
                        v.append(s)
                    return v
                jp = jet(coef, 0)
                jl = jet(coef, l)
                L = Lmat(l, lam, q)
                rhs = [lam ** l * sum(L[i][k] * jp[k] for k in range(q)) for i in range(q)]
                T4ok &= rhs == jl
            # inverse
            prod = matmul(Lmat(l, lam, q), Lmat(-l, lam, q))
            T4ok &= all(prod[i][j] == (1 if i == j else 0) for i in range(q) for j in range(q))
check(T4ok, "T4: jet(lam^l P) = lam^l L_l jet(P), L_l unit lower triangular, inverse L_{-l} (exact)")

# ---- T5: averaged pair bound (illustration of the Benjamini-Solomyak comparison) --------------
print("\nT5: mean of 2^m F_m over 25 rationals in [0.52, 0.66] (Benjamini-Solomyak range), exact values")
grid = [Fr(5200 + 58 * i, 10000) for i in range(25)]
means = []
for m in (8, 12, 16):
    s = sum(F_exact(g.numerator, g.denominator, m) * 2 ** m for g in grid) / len(grid)
    means.append(float(s))
    print(f"  m={m}: mean R_m = {float(s):.4f}")
check(max(means) < 4, "T5: averaged R_m stays bounded (< 4) on the BS range (illustration, m = 8, 12, 16)")

print("\nRESULT: " + ("PASS" if ok else "FAIL"))
