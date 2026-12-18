"""Proposition 9.2 (price-dependent entry, Section 9.1) and the compression of corrections (Section 10.3).

Exact rational arithmetic.
Part A (Proposition 9.2). The economy of Section 9: D_i(x) = clip(2x - i), P - 1 = int r_i,
r_i = x - D_i/4, saving report int D_i. Entrants: a fraction alpha(P - 1) of the (1 - rho)
entrants at 1, the rest at 0. Checks: (a) reports = zero-entry reports + (3m/4, m), with
m_{t+1} = rho m_t + (1 - rho) alpha(s_t); (b) the hinge-grid update
B'(u) = 2 rho {B((i + u)/2) - B((i + 1)/2)} + (1 - rho) alpha(s)(1 - u) is exact; (c) the
permanent price list 2^(-j) int G_j with shift x 2 rho plus 2^(-j) (1 - rho) alpha(s) 3/4 is
exact; (d) the error recursion b_{t+1} <= rho b_t + (1 - rho)(E + 3 b_t/4) keeps b_t <= 4E.
Part B (paragraph "Compressing the corrections" of Section 10.3). For random signed lists d
with sum |d| <= E: |Yhat - Y| <= 1/b, |dhat - d| <= 4E/b; the nested clipping update and the
local-index inversion are exact.

Run from the repository root:  python3 -I -B code/saving/entry_and_corrections.py
About 5 seconds.
"""
from fractions import Fraction as Fr
import random

FAIL = []


def check(c, m):
    if not c:
        FAIL.append(m); print('FAIL:', m)


def clip(v, lo=Fr(0), hi=Fr(1)):
    return lo if v < lo else hi if v > hi else v


def D(i, x):
    return clip(2 * x - i)


def r(i, x):
    return x - D(i, x) / 4


def reports(law, i):
    return sum(p * r(i, x) for x, p in law), sum(p * D(i, x) for x, p in law)


def step(law, i, rho, entry_one):
    new = {}
    for x, p in law:
        y = D(i, x)
        new[y] = new.get(y, 0) + rho * p
    new[Fr(1)] = new.get(Fr(1), 0) + (1 - rho) * entry_one
    new[Fr(0)] = new.get(Fr(0), 0) + (1 - rho) * (1 - entry_one)
    return [(x, p) for x, p in new.items() if p != 0]


def Bcurve(law, t):
    return sum(p * max(x - t, 0) for x, p in law)


def partA():
    rnd = random.Random(5)
    alphas = [lambda s: s * s / 2, lambda s: s, lambda s: 1 - s, lambda s: Fr(1, 3)]
    for trial in range(120):
        rho = Fr(rnd.randrange(0, 11), 10)
        al = alphas[trial % 4]
        law = [(Fr(rnd.randrange(0, 65), 64), Fr(rnd.randrange(1, 9))) for _ in range(6)]
        tot = sum(p for _, p in law)
        law = [(x, p / tot) for x, p in law]
        zero = list(law)       # zero-endowment entry economy
        m = Fr(0)
        h = 6
        word = [rnd.randrange(2) for _ in range(h)]
        perm_i = word[0]
        # permanent list check uses its own run with permanent policy
        for t, i in enumerate(word):
            s, sav = reports(law, i)
            s0, sav0 = reports(zero, i)
            check(s == s0 + 3 * m / 4 and sav == sav0 + m, 'reports = zero-entry + (3m/4, m)')
            # hinge-grid update exactness at dyadic points
            new = step(law, i, rho, al(s))
            for u in [Fr(j, 16) for j in range(17)]:
                pred = 2 * rho * (Bcurve(law, (i + u) / 2) - Bcurve(law, Fr(i + 1, 2))) + (1 - rho) * al(s) * (1 - u)
                check(pred == Bcurve(new, u), 'hinge-grid update with entrants')
            # price from grid: P-1 = B(0) - (1/2)(B(i/2) - B((i+1)/2))
            check(s == Bcurve(law, 0) - (Bcurve(law, Fr(i, 2)) - Bcurve(law, Fr(i + 1, 2))) / 2, 'price read from grid')
            law = new
            zero = step(zero, i, rho, Fr(0))
            m = rho * m + (1 - rho) * al(s)
        # permanent price list
        law = [(x, p) for x, p in zip([a for a, _ in law], [b for _, b in law])]
        i = perm_i
        def G(j, x):
            for _ in range(j):
                x = D(i, x)
            return r(i, x)
        lst = [Fr(1, 2 ** j) * sum(p * G(j, x) for x, p in law) for j in range(5)]
        for t in range(3):
            s, _ = reports(law, i)
            check(lst[0] == s, 'permanent list first entry = price net of one')
            new = step(law, i, rho, al(s))
            pred = [2 * rho * lst[j + 1] + Fr(1, 2 ** j) * (1 - rho) * al(s) * Fr(3, 4) for j in range(len(lst) - 1)]
            truth = [Fr(1, 2 ** j) * sum(p * G(j, x) for x, p in new) for j in range(len(pred))]
            check(pred == truth, 'permanent list shift with entrant addition')
            law, lst = new, pred
    # (d) error recursion
    for rho in [Fr(j, 20) for j in range(21)]:
        for E in (Fr(1, 7), Fr(1, 1000)):
            b = Fr(0)
            for _ in range(200):
                b = rho * b + (1 - rho) * (E + 3 * b / 4)
                check(b <= 4 * E, 'b_t <= 4E')
            # inequality at the worst admissible b
            bb = 4 * E
            check(rho * bb + (1 - rho) * (E + 3 * bb / 4) <= 4 * E, 'invariance of b<=4E')
    print('A. Prop 9.2: decomposition, grid update, permanent list, error recursion: checked (120 random runs)')


def partB():
    rnd = random.Random(7)
    for trial in range(60):
        r_ = rnd.choice([3, 4, 5, 6])
        N = 2 ** r_
        b = max(1, N // 8)
        E = Fr(rnd.randrange(1, 9), 4)
        raw = [Fr(rnd.randrange(-50, 51)) if rnd.random() < 0.4 else Fr(0) for _ in range(N)]
        tot = sum(abs(x) for x in raw) or Fr(1)
        scale = E * Fr(rnd.randrange(1, 11), 10) / tot
        d = [x * scale for x in raw]
        check(sum(abs(x) for x in d) <= E, 'sum |d| <= E')
        dhat = [Fr(0)] * N
        for sign in (1, -1):
            Y = [sum(max(sign * d[a], 0) for a in range(j, N)) / E for j in range(N + 1)]
            check(all(0 <= y <= 1 for y in Y) and Y[N] == 0, 'Y decreasing list in [0,1]')
            Vz = [sum(clip(b * Y[j] - z + 1) for j in range(N)) for z in range(1, b + 1)]
            Yh = [sum(clip(V - j) for V in Vz) / b for j in range(N + 1)]
            check(all(abs(a - c) <= Fr(1, b) for a, c in zip(Yh, Y)), '|Yhat - Y| <= 1/b')
            for j in range(N):
                dhat[j] += sign * E * (Yh[j] - Yh[j + 1])
            # nested clipping along a random prefix and local inversion at date r-1
            word = [rnd.randrange(2) for _ in range(r_ - 1)]
            a = 0
            ent = [clip(V - a, Fr(0), Fr(2 ** r_ + 1)) for V in Vz]   # scale factors dropped (exact affine)
            for t, bit in enumerate(word):
                half = 2 ** (r_ - t - 1)
                off = bit * half
                ent = [clip(e - off, Fr(0), Fr(half + 1)) for e in ent]
                a += off
                check(ent == [clip(V - a, Fr(0), Fr(half + 1)) for V in Vz], 'nested clipping update')
            # at date r-1 block [a, a+2): words j = a, a+1
            for jl in (0, 1):
                j = a + jl
                for jj in (j, j + 1):
                    got = [clip(e - (jj - a)) for e in ent]
                    want = [clip(V - jj) for V in Vz]
                    check(got == want, 'local-index inversion')
        dh = [clip(x, Fr(-1), Fr(1)) for x in dhat]
        check(all(abs(x - y) <= 4 * E / b for x, y in zip(dh, d)), '|dhat - d| <= 4E/b')
    print('B. compression of corrections: |Yhat-Y|<=1/b, |dhat-d|<=4E/b, nested clipping, inversion: checked (60 lists)')


if __name__ == '__main__':
    partA()
    partB()
    print('RESULT: PASS' if not FAIL else f'RESULT: FAIL ({len(FAIL)})')
