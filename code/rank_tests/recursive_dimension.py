"""Section 5.6: the finite parts of Theorem 5.9 (sharp recursive dimension).

For d = 2, 3 (n = 2d + 2, vertices 0..n, m = n + 1 types), exact rational arithmetic:
 (1) A_l e_i = n^(-l)(i, i^2, ..., i^l): any l + 1 images are affinely independent (l = 2d, 2d + 1);
 (2) the pairs of distinct points of the d-skeleton K identified by A_{2d}: for every two
     disjoint (d + 1)-supports the affine dependence is one-dimensional; a pair exists exactly
     when its signs split the two supports (7 pairs for d = 2, 9 for d = 3, all interlacing);
     beta = half the minimum of 1/(d + 1) and all positive weights (1/130 and 1/770); the member
     of each pair whose support omits vertex 0 has all weights >= 2 beta > beta, so it lies in a
     removed open inner simplex; alpha = 1 - (d + 1) beta >= 1/2;
 (3) the two formulas for q agree on the annulus, q is the identity on the outer boundary and
     the centroid on the inner boundary;
 (4) the second policy list covers each facet E: every y in E is r y' + (1 - r) a with y' in E;
 (5) the first policy list: for a unit zero-sum v, some |v_j| >= 1/sqrt(m), and then the laws
     (1 +- v)/m get t = 1 and t = 0;
 (6) the final algebra of the paragraph "An explicit cost of approximate recursion".
The topological steps (Borsuk-Ulam, topological Radon, van Kampen-Flores, density of the
iterated images) are proved in the text, not by this program.

Run from the repository root:  python3 -I -B code/rank_tests/recursive_dimension.py
About 5 seconds.
"""
import itertools
import math
import random
from fractions import Fraction as Fr

random.seed(20261218)
ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def det(M):
    M = [r[:] for r in M]
    n = len(M)
    D = Fr(1)
    for c in range(n):
        p = next((r for r in range(c, n) if M[r][c] != 0), None)
        if p is None:
            return Fr(0)
        if p != c:
            M[c], M[p] = M[p], M[c]
            D = -D
        D *= M[c][c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return D


def nullvec(M):
    # M: rows x cols with cols = rows + 1 and full rank; return the 1-dim kernel by cofactors
    cols = len(M[0])
    v = []
    for j in range(cols):
        sub = [row[:j] + row[j + 1:] for row in M]
        v.append((-1) ** j * det(sub))
    return v


for d in (2, 3):
    n = 2 * d + 2
    m = n + 1

    def A(l, i):
        return [Fr(i ** k, n ** l) for k in range(1, l + 1)]

    # (1)
    indep = True
    for l in (2 * d, 2 * d + 1):
        for S in itertools.combinations(range(m), l + 1):
            M = [[A(l, i)[k] for i in S] for k in range(l)] + [[Fr(1)] * (l + 1)]
            indep = indep and det(M) != 0
    check(f"d={d}: any l+1 moment-curve images affinely independent (l = 2d, 2d+1)", indep)
    # (2)
    pairs = []
    for S in itertools.combinations(range(m), d + 1):
        rest = [i for i in range(m) if i not in S]
        for S2 in itertools.combinations(rest, d + 1):
            if S2 < S:
                continue
            U = list(S) + list(S2)
            M = [[A(2 * d, i)[k] for i in U] for k in range(2 * d)] + [[Fr(1)] * len(U)]
            lam = nullvec(M)
            assert any(x != 0 for x in lam)
            a, b = lam[:d + 1], lam[d + 1:]
            if all(x > 0 for x in a) and all(x < 0 for x in b) or all(x < 0 for x in a) and all(x > 0 for x in b):
                sa, sb = sum(a), sum(b)
                pairs.append((S, [x / sa for x in a], S2, [x / sb for x in b]))
    print(f"d={d}: {len(pairs)} identified pairs, e.g. supports {pairs[0][0]} and {pairs[0][2]}")
    minw = min(min(min(p[1]), min(p[3])) for p in pairs)
    beta = min(Fr(1, d + 1), minw) / 2
    alpha = 1 - (d + 1) * beta
    print(f"   beta = {beta}, alpha = {alpha}")
    removed = True
    for S, wa, S2, wb in pairs:
        cand = [(S, wa), (S2, wb)]
        hit = [w for (T, w) in cand if 0 not in T]
        removed = removed and len(hit) >= 1 and all(min(w) >= 2 * beta > beta for w in hit)
    check(f"d={d}: one member of every pair omits 0 and lies in a removed inner simplex", removed)
    check(f"d={d}: alpha >= 1/2 and beta rational", alpha >= Fr(1, 2))
    # pairs interlace (moment curve): signs alternate along the merged order
    inter = all(all((i in S) != (j in S) for i, j in zip(sorted(S + S2), sorted(S + S2)[1:])) for S, _, S2, _ in pairs)
    check(f"d={d}: identified supports interlace (alternating signs)", inter)

    # (3) q on the annulus of a face sigma omitting 0
    sigma = list(range(1, d + 2))
    c = Fr(1, d + 1)
    q_ok = True
    for _ in range(300):
        w = [Fr(random.randint(0, 40)) for _ in sigma]
        if sum(w) == 0:
            continue
        x = [v / sum(w) for v in w]
        rho = 1 - (d + 1) * min(x)
        if rho < alpha:
            continue
        u = [(xi - c) / rho for xi in x] if rho > 0 else [Fr(0)] * len(x)
        q1 = [c + (rho - alpha) / (1 - alpha) * ui for ui in u]
        q2 = [xi + alpha / (1 - alpha) * (1 / rho - 1) * (c - xi) for xi in x]
        q_ok = q_ok and q1 == q2 and min(ci + ui for ci, ui in zip([c] * len(u), u)) == 0
    # boundary values
    xb = [Fr(0)] + [Fr(1, d)] * d  # on the outer boundary (some weight zero): rho = 1
    rho = 1 - (d + 1) * min(xb)
    q_ok = q_ok and rho == 1
    xi_ = [beta] + [(1 - beta) / d] * d  # on the inner boundary: min weight beta
    rho = 1 - (d + 1) * min(xi_)
    q_ok = q_ok and rho == alpha
    qq = [v + alpha / (1 - alpha) * (1 / rho - 1) * (c - v) for v in xi_]
    q_ok = q_ok and all(v == c for v in qq)
    check(f"d={d}: q formulas agree; q = x on the outer boundary, = centroid on the inner boundary", q_ok)

    # (4) covering by the second list: E has d vertices; r = 1 - 1/d
    r = 1 - Fr(1, d)
    cov = True
    for _ in range(500):
        w = [Fr(random.randint(0, 30)) for _ in range(d)]
        if sum(w) == 0:
            continue
        y = [v / sum(w) for v in w]
        a = max(range(d), key=lambda i: y[i])
        yp = [(y[i] - (1 - r) * (i == a)) / r for i in range(d)]
        cov = cov and y[a] >= Fr(1, d) and min(yp) >= 0 and sum(yp) == 1
    check(f"d={d}: second list covers each facet (homotheties of ratio 1 - 1/d)", cov)

    # (5) first list
    fl = True
    for _ in range(2000):
        v = [random.gauss(0, 1) for _ in range(m)]
        mean = sum(v) / m
        v = [x - mean for x in v]
        nv = math.sqrt(sum(x * x for x in v))
        v = [x / nv for x in v]
        j = max(range(m), key=lambda i: abs(v[i]))
        fl = fl and abs(v[j]) >= 1 / math.sqrt(m)
        tp = min(max((1 + m * m * ((1 + v[j]) / m - 1 / m)) / 2, 0), 1)
        tm = min(max((1 + m * m * ((1 - v[j]) / m - 1 / m)) / 2, 0), 1)
        fl = fl and {tp, tm} == {0, 1} and all(abs(x) <= 1 for x in v)
    check(f"d={d}: first list sends the collision to the two vertices (t in {{0,1}})", fl)

# (6) algebra of the explicit cost
alg = True
for _ in range(2000):
    d = random.randint(2, 9)
    B = Fr(random.randint(1, 10 ** 6), random.randint(1, 50))
    B = max(B, Fr(1))
    j = random.randint(0, 60)
    rj = Fr(1, 8) / (B * (d + 1)) * Fr(random.randint(1, 100), 100)  # any r^j <= 1/(8B(d+1))
    # smallest delta allowed by 1/(d+1) <= 2 delta + 4 B ((2+4j) delta + r^j)
    dmin = (Fr(1, d + 1) - 4 * B * rj) / (2 + 4 * B * (2 + 4 * j))
    alg = alg and dmin >= Fr(1, 2 * (d + 1) * (2 + 4 * B * (2 + 4 * j)))
check("explicit cost: r^j <= 1/(8B(d+1)) gives delta >= 1/(2(d+1)(2 + 4B(2+4j)))", alg)

print("RESULT: PASS" if ok else "RESULT: FAIL")
