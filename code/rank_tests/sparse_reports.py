"""Section 5.5: Theorem 5.8 (a sharp factor of two and the whole error curve), exact rational arithmetic.

n = 2d + 1 types at distance one (W1 = total variation), identity transition,
G_i(mu) = (mu_i - t_{d+1}(mu))_+, t_j the j-th largest mass. Checks for d = 1, 2, 3:
 (1) the image: G has at most d positive entries and sum <= 1; every such vector is attained;
 (2) the upper scheme: s = min(d, floor(k/2)), g = (mu - t_{s+1})_+, code V_s g/(4n) of length
     2s <= k, decoding by sparse recovery, adding 1/(2(s + 1)) when s < d; the error is
     <= 1/(2(floor(k/2) + 1)) for k < 2d and exactly 0 for k >= 2d, and the scheme attains it;
 (3) the encoder is nonexpansive in total variation; the recovery is Lipschitz with constant
     <= B_d on code differences (B_1 = 6, B_2 = 315, B_3 = 16,380);
 (4) the variant with decoder constant four: transmit (G_i - G_n)/2, append 0, subtract the
     minimum, double.
The lower bound (Borsuk-Ulam on 2r + 1 types) is topological and is proved in the text.

Run from the repository root:  python3 -I -B code/rank_tests/sparse_reports.py
About 5 seconds.
"""
import itertools
import random
from fractions import Fraction as Fr

random.seed(20261218)
ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def tv(mu, nu):
    return sum(abs(a - b) for a, b in zip(mu, nu)) / 2


def order_stat(mu, j):
    return sorted(mu, reverse=True)[j - 1]


def G(mu, d):
    t = order_stat(mu, d + 1)
    return [max(m - t, Fr(0)) for m in mu]


def Vmat(s, n):
    return [[Fr(i, n) ** j for i in range(1, n + 1)] for j in range(2 * s)]


def matvec(V, g):
    return [sum(a * b for a, b in zip(row, g)) for row in V]


def solve(A, b):
    # exact Gaussian elimination, square nonsingular
    m = len(A)
    M = [row[:] + [bb] for row, bb in zip(A, b)]
    for c in range(m):
        p = next(r for r in range(c, m) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        for r in range(m):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[r][m] / M[r][r] for r in range(m)]


def inv_norm(A):
    m = len(A)
    cols = [solve(A, [Fr(int(i == j)) for i in range(m)]) for j in range(m)]
    inv = [[cols[j][i] for j in range(m)] for i in range(m)]
    return max(sum(abs(x) for x in row) for row in inv)


def recover(y, s, n):
    V = Vmat(s, n)
    for supp in itertools.combinations(range(n), s):
        A = [[V[j][i] for i in supp] for j in range(s)]
        sol = solve(A, y[:s])
        g = [Fr(0)] * n
        for i, val in zip(supp, sol):
            g[i] = val
        if matvec(V, g) == y:
            return g
    raise ValueError("no sparse preimage")


def rand_law(n, den=24):
    while True:
        w = [random.randint(0, den) for _ in range(n)]
        if random.random() < 0.3:  # create ties
            w[random.randrange(n)] = w[random.randrange(n)]
        if sum(w) > 0:
            s = sum(w)
            return [Fr(x, s) for x in w]


for d in (1, 2, 3):
    n = 2 * d + 1
    Bd = max(inv_norm([[Vmat(s, n)[j][i] for i in cols] for j in range(2 * s)])
             for s in range(1, d + 1) for cols in itertools.combinations(range(n), 2 * s))
    print(f"d={d}: B_d = {Bd} (about {float(Bd):.4g}); decoder bound 4 n B_d = {float(4 * n * Bd):.4g}")
    laws = [rand_law(n) for _ in range(120)]
    # (1) image
    img_ok = all(sum(1 for x in G(mu, d) if x > 0) <= d and sum(G(mu, d)) <= 1 and min(G(mu, d)) >= 0 for mu in laws)
    conv_ok = True
    for _ in range(60):
        supp = random.sample(range(n), random.randint(0, d))
        g = [Fr(0)] * n
        tot = Fr(random.randint(0, 20), 20)
        if supp:
            w = [random.randint(1, 9) for _ in supp]
            for i, x in zip(supp, w):
                g[i] = tot * Fr(x, sum(w))
        c = (1 - sum(g)) / n
        mu = [x + c for x in g]
        conv_ok = conv_ok and G(mu, d) == g
    check(f"d={d}: image = nonnegative vectors with <= d positive entries and sum <= 1", img_ok and conv_ok)
    # (2) scheme error
    sch_ok = True
    for k in range(0, 2 * d + 2):
        s = min(d, k // 2)
        target = Fr(1, 2 * (k // 2 + 1)) if k < 2 * d else Fr(0)
        worst = Fr(0)
        for mu in laws[:40] + [[Fr(1, k // 2 + 1)] * (k // 2 + 1) + [Fr(0)] * (n - k // 2 - 1)] if k < 2 * d else laws[:40]:
            Gm = G(mu, d)
            if s == 0:
                gh = [Fr(0)] * n
            else:
                t = order_stat(mu, s + 1)
                g = [max(m - t, 0) for m in mu]
                code = [y / (4 * n) for y in matvec(Vmat(s, n), g)]
                assert 2 * s <= k
                gh = recover([4 * n * c for c in code], s, n)
                assert gh == g
            if s < d:
                rep = [min(max(x + Fr(1, 2 * (s + 1)), 0), 1) for x in gh]
            else:
                rep = gh
            worst = max(worst, max(abs(a - b) for a, b in zip(rep, Gm)))
        sch_ok = sch_ok and worst == target
        print(f"   k={k}: scheme worst error {worst} (formula {target})")
    check(f"d={d}: scheme error equals the formula (attained) and is 0 for k >= 2d", sch_ok)
    # (3) Lipschitz bounds
    enc_ok = dec_ok = True
    for _ in range(150):
        mu, nu = random.sample(laws, 2)
        for s in range(1, d + 1):
            gm = [max(m - order_stat(mu, s + 1), 0) for m in mu]
            gn = [max(m - order_stat(nu, s + 1), 0) for m in nu]
            cm = [y / (4 * n) for y in matvec(Vmat(s, n), gm)]
            cn = [y / (4 * n) for y in matvec(Vmat(s, n), gn)]
            dz = max(abs(a - b) for a, b in zip(cm, cn))
            enc_ok = enc_ok and dz <= tv(mu, nu) and max(abs(x) for x in cm) <= 1
            dec_ok = dec_ok and max(abs(a - b) for a, b in zip(gm, gn)) <= 4 * n * Bd * dz
    check(f"d={d}: encoder nonexpansive in TV with values in [-1,1]", enc_ok)
    check(f"d={d}: recovery Lipschitz <= 4 n B_d on codes", dec_ok)
    # (4) decoder-four variant
    v4_ok = True
    for _ in range(150):
        mu, nu = random.sample(laws, 2)
        Gm, Gn = G(mu, d), G(nu, d)
        cm = [(Gm[i] - Gm[n - 1]) / 2 for i in range(n - 1)]
        cn = [(Gn[i] - Gn[n - 1]) / 2 for i in range(n - 1)]
        dz = max(abs(a - b) for a, b in zip(cm, cn))
        rec = lambda c: [2 * (x - min(c + [Fr(0)])) for x in c + [Fr(0)]]
        v4_ok = v4_ok and rec(cm) == Gm and dz <= tv(mu, nu)
        if dz > 0:
            v4_ok = v4_ok and max(abs(a - b) for a, b in zip(rec(cm), rec(cn))) <= 4 * dz
    check(f"d={d}: decoder-four variant exact, nonexpansive encoder, decoder ratio <= 4", v4_ok)

print("RESULT: PASS" if ok else "RESULT: FAIL")
