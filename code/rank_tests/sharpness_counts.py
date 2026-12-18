"""Section 5.7: the integer facts used in the proof of Theorem 5.10 (sharpness with one input).

 (1) r = floor(2d/(d - 1)) satisfies (r + 1)(d - 1) > 2d >= r(d - 1) for 2 <= d < 500 (so a cup
     product of r + 1 classes of degree d - 1 vanishes on an open subset of R^(2d));
 (2) the number (d + 1)! of top simplices in the barycentric subdivision of a d-simplex is even;
 (3) degree d - 1 >= 1, so the degree-(d - 1) cohomology of a product of (d - 1)-spheres is
     spanned by the factor generators (products have degree >= 2(d - 1) > d - 1);
 (4) the moment curve with l = 2d + 1 on vertices 0..N separates any two points of the
     d-skeleton: two supports of size <= d + 1 have union <= 2d + 2 = l + 1 (exact, small N);
 (5) for information: the number of nonempty faces of the d-skeleton of the (2d + 2)-simplex.
The theorem itself rests on the homological van Kampen-Flores theorem (Goaoc et al. 2015),
which is cited, not checked here.

Run from the repository root:  python3 -I -B code/rank_tests/sharpness_counts.py
About 5 seconds.
"""
import itertools
import math
from fractions import Fraction as Fr

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


c1 = all((2 * d // (d - 1) + 1) * (d - 1) > 2 * d and (2 * d // (d - 1)) * (d - 1) <= 2 * d for d in range(2, 500))
check("(r+1)(d-1) > 2d >= r(d-1) for 2 <= d < 500", c1)
print("r for d = 2..8:", [2 * d // (d - 1) for d in range(2, 9)])
check("(d+1)! even for d >= 1", all(math.factorial(d + 1) % 2 == 0 for d in range(1, 200)))
check("d - 1 >= 1 and 2(d-1) > d-1 for d >= 2", all(d - 1 >= 1 and 2 * (d - 1) > d - 1 for d in range(2, 200)))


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


sep = True
for d, N in ((2, 8), (3, 9)):
    l = 2 * d + 1
    for S in itertools.combinations(range(N + 1), l + 1):
        M = [[Fr(i ** k, N ** l) for i in S] for k in range(1, l + 1)] + [[Fr(1)] * (l + 1)]
        sep = sep and det(M) != 0
check("moment curve l = 2d+1: any 2d+2 of the vertices 0..N affinely independent (d=2,N=8; d=3,N=9)", sep)
for d in (2, 3, 4):
    b = sum(math.comb(2 * d + 3, i) for i in range(1, d + 2))
    print(f"d={d}: b = {b} nonempty faces of the d-skeleton of the (2d+2)-simplex")
print("RESULT: PASS" if ok else "RESULT: FAIL")
