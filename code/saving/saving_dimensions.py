"""Section 9: the saving model and Theorem 9.1 (saving under reform).

Exact arithmetic throughout (fractions), except the brute-force check of the household
optimum (rational grid search):
  * household optimum y = [x/2 - i/4] clipped to [0, 1/4], so D_i(x) = 4y = [2x - i]_0^1,
    independent of P; clearing price P = 1 + int r_i, r_i = x - D_i/4 (equation (18));
  * D_i([v]) = [2v - i], compositions D_{m,j}(x) = [2^m x - j]_0^1;
  * update of B(t) = int (x - t)_+ dmu, and int D_i dmu = 2{B(i/2) - B((i + 1)/2)};
  * the table of exact dimensions of Theorem 9.1 (ranks of the report functions) for
    h = 1, ..., 7 and for rho = 0;
  * the exact codes (grid of B values, permanent lists) reproduce every report on random laws
    and words;
  * D_i = (-4 r_i + 8 r_{1-i})/3; Delta_s F_j = d_s 1{s = j}; Gamma_s G_j = (3/32) 1{s = j};
    coefficient sums <= 1; reflection for i = 1;
  * the switching and permanent lower-bound constructions evaluated exactly on their laws;
  * the quantile-proxy approximation: error <= rho^M/n; Lipschitz constant 6 of the first
    phase formula;
  * the truncation errors rho^k and rho^(k-1); n >= (k + 1)/8 for k >= 6.

Run from the repository root:  python3 -I -B code/saving/saving_dimensions.py
About a minute.
"""
import itertools, random
from fractions import Fraction as Fr

ok = True
def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok = ok and bool(cond)

def clip(v, lo=Fr(0), hi=Fr(1)):
    return min(max(v, lo), hi)
def D(i, x):
    return clip(2 * x - i)
def r(i, x):
    return x - D(i, x) / 4

# ---------- household optimum ----------
import math
random.seed(9)
good = True
for _ in range(300):
    x = Fr(random.randint(0, 40), 40); i = random.randint(0, 1); P = Fr(random.randint(5, 40), 10)
    yfoc = clip(x / 2 - Fr(i, 4), Fr(0), Fr(1, 4))
    best = max((math.log(float((1 + x - yy) / P)) + math.log(float(1 + Fr(i, 2) + yy)), yy)
               for yy in [Fr(j, 400) for j in range(0, 101)])
    good &= abs(best[1] - yfoc) <= Fr(1, 400)
    good &= D(i, x) == 4 * yfoc
check(good, "household optimum y = clip(x/2 - i/4, 0, 1/4) (grid search), D_i = 4y = [2x-i]_0^1, independent of P")
good = True
for _ in range(200):
    n = random.randint(1, 5)
    atoms = [Fr(random.randint(0, 40), 40) for _ in range(n)]; w = [random.randint(1, 9) for _ in range(n)]
    ms = [Fr(v, sum(w)) for v in w]; i = random.randint(0, 1)
    ys = [clip(x / 2 - Fr(i, 4), Fr(0), Fr(1, 4)) for x in atoms]
    P = sum(m * (1 + x - y) for m, x, y in zip(ms, atoms, ys))   # goods demand (1+x-y)/P integrates to 1
    good &= P - 1 == sum(m * r(i, x) for m, x in zip(ms, atoms)) and 0 <= P - 1 <= 1
check(good, "clearing: P - 1 = int r_i dmu in [0,1]")

good = True
for _ in range(500):
    v = Fr(random.randint(-80, 120), 40); i = random.randint(0, 1)
    good &= D(i, clip(v)) == clip(2 * v - i)
for m in range(0, 6):
    for word in itertools.product([0, 1], repeat=m):
        j = int("".join(map(str, word)), 2) if m else 0
        for x in [Fr(t, 2 ** (m + 2)) for t in range(0, 2 ** (m + 2) + 1)]:
            y = x
            for i in word:
                y = D(i, y)
            good &= y == clip(2 ** m * x - j)
check(good, "D_i([v]) = [2v-i] and D_{m,j}(x) = [2^m x - j] for all words of length <= 5")

# ---------- B update ----------
def Bcurve(law, t):
    return sum(m * max(x - t, 0) for x, m in law)
def step(law, i, rho):
    out = {}
    for x, m in law:
        y = D(i, x); out[y] = out.get(y, 0) + rho * m
    out[Fr(0)] = out.get(Fr(0), 0) + (1 - rho)
    return list(out.items())
def rand_law(n=None):
    n = n or random.randint(1, 6)
    atoms = [Fr(random.randint(0, 64), 64) for _ in range(n)]; w = [random.randint(1, 9) for _ in range(n)]
    return [(a, Fr(v, sum(w))) for a, v in zip(atoms, w)]
good = True
for _ in range(200):
    law = rand_law(); i = random.randint(0, 1); rho = Fr(random.randint(0, 10), 10)
    nl = step(law, i, rho)
    for t in [Fr(q, 16) for q in range(0, 17)]:
        good &= Bcurve(nl, t) == 2 * rho * (Bcurve(law, (i + t) / 2) - Bcurve(law, Fr(i + 1, 2)))
    good &= sum(m * D(i, x) for x, m in law) == 2 * (Bcurve(law, Fr(i, 2)) - Bcurve(law, Fr(i + 1, 2)))
check(good, "B'(t) = 2 rho {B((i+t)/2) - B((i+1)/2)} on [0,1], int D_i = 2{B(i/2) - B((i+1)/2)}")

# ---------- exact dimensions ----------
def rank(rows):
    rows = [list(x) for x in rows if any(x)]; rnk = 0
    if not rows: return 0
    for c in range(len(rows[0])):
        piv = next((q for q in range(rnk, len(rows)) if rows[q][c] != 0), None)
        if piv is None: continue
        rows[rnk], rows[piv] = rows[piv], rows[rnk]
        for q in range(len(rows)):
            if q != rnk and rows[q][c] != 0:
                f = rows[q][c] / rows[rnk][c]
                rows[q] = [a - f * b for a, b in zip(rows[q], rows[rnk])]
        rnk += 1
    return rnk
def report_funcs(h, regime, joint, rho_zero=False):
    """report functions of the initial type x (up to the factor rho^t > 0), as values on the grid j/2^(h+1)."""
    grid = [Fr(q, 2 ** (h + 1)) for q in range(2 ** (h + 1) + 1)]
    funcs = []
    dates = 1 if rho_zero else h
    words = []
    for t in range(dates):
        if regime == 'switch':
            words += [list(w) for w in itertools.product([0, 1], repeat=t + 1)]
        else:
            words += [[regime] * (t + 1)]
    for w in words:
        prefix, i = w[:-1], w[-1]
        def comp(x, prefix=prefix):
            for b in prefix:
                x = D(b, x)
            return x
        funcs.append([r(i, comp(x)) for x in grid])
        if joint:
            funcs.append([D(i, comp(x)) for x in grid])
    ones = [Fr(1)] * len(grid)
    return rank(funcs + [ones]) - 1
good = True
for h in range(1, 8):
    dims = (report_funcs(h, 0, False), report_funcs(h, 1, False), report_funcs(h, 0, True), report_funcs(h, 1, True),
            report_funcs(h, 'switch', False), report_funcs(h, 'switch', True))
    exp = (h, h, h + 1, h + 1, 2 ** h, 2 ** h)
    good &= dims == exp
    print(f"    h={h}: perm price {dims[0]},{dims[1]}; perm joint {dims[2]},{dims[3]}; switch price {dims[4]}; switch joint {dims[5]}")
check(good, "exact dimensions (rank modulo constants): permanent h and h+1, switching 2^h and 2^h, h = 1..7")
d0 = (report_funcs(3, 0, False, True), report_funcs(3, 0, True, True), report_funcs(3, 'switch', False, True), report_funcs(3, 'switch', True, True))
check(d0 == (1, 2, 2, 2), f"rho = 0: first-date dimensions {d0} equal the h = 1 values (1,2,2,2)")
check(all(2 ** h > h for h in range(1, 60)) and all((2 ** h > h + 1) == (h > 1) for h in range(1, 60)),
      "price-only gap strict for every h; joint gap strict exactly for h > 1")

# ---------- exact codes reproduce the reports ----------
def true_reports(law, word, rho):
    out = []
    for i in word:
        out.append((sum(m * r(i, x) for x, m in law), sum(m * D(i, x) for x, m in law)))
        law = step(law, i, rho)
    return out
good = True
for _ in range(120):
    h = random.randint(1, 5); rho = Fr(random.randint(1, 10), 10); law = rand_law()
    word = [random.randint(0, 1) for _ in range(h)]
    # switching grid: coordinate j holds B(j/2^h) of the current law, valid at multiples of 2^t
    z = [Bcurve(law, Fr(j, 2 ** h)) for j in range(2 ** h)]
    Bz = lambda zz, tt: Fr(0) if tt == 1 else zz[int(tt * 2 ** h)]
    for t, (i, tr) in enumerate(zip(word, true_reports(law, word, rho))):
        price = Bz(z, Fr(0)) - (Bz(z, Fr(i, 2)) - Bz(z, Fr(i + 1, 2))) / 2
        sav = 2 * (Bz(z, Fr(i, 2)) - Bz(z, Fr(i + 1, 2)))
        good &= (price, sav) == tr
        step_ = 2 ** (t + 1)
        nz = [Fr(0)] * (2 ** h)
        for j in range(0, 2 ** h, step_):
            tt = Fr(j, 2 ** h)
            nz[j] = 2 * rho * (Bz(z, (i + tt) / 2) - Bz(z, Fr(i + 1, 2)))
        z = nz
    # permanent price list
    i = random.randint(0, 1)
    def Fs(sn, x):
        for _ in range(sn):
            x = D(i, x)
        return x
    G = lambda sn, x: r(i, Fs(sn, x))
    z = [Fr(1, 2 ** sn) * sum(m * G(sn, x) for x, m in law) for sn in range(h)]
    good &= all(abs(sum(m * G(sn, x) for x, m in law)) <= 1 for sn in range(h))
    trs = true_reports(law, [i] * h, rho)
    for t in range(h):
        good &= z[0] == trs[t][0]
        z = [2 * rho * v for v in z[1:]] + [Fr(0)]
    # permanent joint list (h+1 coordinates)
    z = [Fr(1, 2 ** sn) * sum(m * Fs(sn, x) for x, m in law) for sn in range(h + 1)]
    for t in range(h):
        good &= (z[0] - z[1] / 2, 2 * z[1]) == trs[t]
        z = [2 * rho * v for v in z[1:]] + [Fr(0)]
check(good, "exact codes (switching grid 2^h, permanent price list h, permanent joint list h+1) reproduce all reports")

# 1-Lipschitz of the permanent list entries: 2^-s G_s has slope <= 1
good = True
for i in (0, 1):
    for sn in range(0, 6):
        xs = [Fr(q, 2 ** 8) for q in range(2 ** 8 + 1)]
        vals = []
        for x in xs:
            y = x
            for _ in range(sn): y = D(i, y)
            vals.append(Fr(1, 2 ** sn) * r(i, y))
        good &= all(abs(vals[q + 1] - vals[q]) <= xs[q + 1] - xs[q] for q in range(len(xs) - 1))
check(good, "permanent list entries 2^-s int G_s are 1-Lipschitz functions of the type")

# ---------- lower-bound identities ----------
xs = [Fr(q, 256) for q in range(257)]
check(all(D(i, x) == (-4 * r(i, x) + 8 * r(1 - i, x)) / 3 for i in (0, 1) for x in xs), "D_i = (-4 r_i + 8 r_{1-i})/3 on [0,1]")
def F0(sn, x):
    return clip(2 ** sn * x)
def Delta(sn):
    if sn == 0:
        return [(Fr(1), Fr(1)), (Fr(3, 4), Fr(-1))]
    z = Fr(1, 2 ** sn)
    return [(z, Fr(1)), (3 * z / 4, Fr(-1, 2)), (5 * z / 4, Fr(-1, 2))]
def apply(meas, fn):
    return sum(c * fn(x) for x, c in meas)
dd = lambda sn: Fr(1, 4) if sn == 0 else Fr(1, 8)
good = True
for sn in range(0, 9):
    for j in range(0, 12):
        good &= apply(Delta(sn), lambda x: F0(j, x)) == (dd(sn) if sn == j else 0)
        # reflection for i = 1: measure x -> 1-x with reversed sign, F_j^{(1)}(x) = 1 - F_j(1-x)
        refl = [(1 - x, -c) for x, c in Delta(sn)]
        good &= apply(refl, lambda x: 1 - F0(j, 1 - x)) == (dd(sn) if sn == j else 0)
check(good, "Delta_s F_j = d_s 1{s=j}, d_0 = 1/4, d_s = 1/8 (s,j <= 8,11), and the reflected version for i = 1")
good = True
for sn in range(0, 9):
    coeffs = [Fr(3, 32) * Fr(4) ** (l - sn) / dd(l) for l in range(sn + 1)]
    good &= all(c >= 0 for c in coeffs) and sum(coeffs) <= 1
    Gam = [(x, c * cf) for l, cf in zip(range(sn + 1), coeffs) for x, c in Delta(l)]
    for j in range(0, 12):
        good &= apply(Gam, lambda x: F0(j, x) - F0(j + 1, x) / 4) == (Fr(3, 32) if j == sn else 0)
check(good, "Gamma_s: coefficients >= 0 with sum <= 1, Gamma_s G_j = (3/32) 1{j=s} (s <= 8)")

# switching lower bound evaluated exactly
good = True
for k in range(0, 15):
    n = k + 1; m = max(1, math.ceil(math.log2(n)))
    good &= (2 ** (m - 1) < n <= 2 ** m) or n == 1
    rho = Fr(random.randint(1, 10), 10)
    cells = random.sample(range(2 ** m), n)
    u = [Fr(random.randint(-9, 9), 10) for _ in range(n)]; js = random.randrange(n); u[js] = Fr(1)
    def law(uu):
        out = []
        for c, uc in zip(cells, uu):
            out += [(Fr(c, 2 ** m), Fr(1, n) * (1 + uc) / 2), (Fr(c + 1, 2 ** m), Fr(1, n) * (1 - uc) / 2)]
        return out
    lp, lm = law(u), law([-x for x in u])
    bits = [int(b) for b in format(cells[js], f"0{m}b")]
    prefix, last = bits[:-1], bits[-1]
    rp = true_reports(lp, prefix + [last], rho)[-1]; rm = true_reports(lm, prefix + [last], rho)[-1]
    rp2 = true_reports(lp, prefix + [1 - last], rho)[-1]; rm2 = true_reports(lm, prefix + [1 - last], rho)[-1]
    gap = abs(rp[1] - rm[1])
    good &= gap == rho ** (m - 1) / n
    good &= gap == abs((-4 * (rp[0] - rm[0]) + 8 * (rp2[0] - rm2[0])) / 3)
    good &= rho ** (m - 1) / n >= rho ** max(0, math.log2(n)) / n - Fr(1, 10 ** 30) if n > 1 else True
check(good, "switching lower bound: saving gap rho^(m-1)/n exactly, recovered from the two price reports")

# permanent lower bound evaluated exactly
good = True
for k in range(0, 7):
    for rho in (Fr(1, 2), Fr(9, 10), Fr(1)):
        Ssum = sum(rho ** (-l) for l in range(k + 1))
        ws = [rho ** (-sn) / Ssum for sn in range(k + 1)]
        good &= sum(ws) == 1 and 1 / Ssum >= ((1 - rho) * rho ** k if rho < 1 else Fr(1, k + 1)) and (rho < 1 or 1 / Ssum == Fr(1, k + 1))
        u = [Fr(random.randint(-9, 9), 10) for _ in range(k + 1)]; sn = random.randrange(k + 1); u[sn] = Fr(1)
        # difference of the two antipodal laws is sum_s w_s u_s Gamma_s; its price at date sn
        G = lambda j, x: F0(j, x) - F0(j + 1, x) / 4
        diffmeas = []
        for q in range(k + 1):
            coeffs = [Fr(3, 32) * Fr(4) ** (l - q) / dd(l) for l in range(q + 1)]
            diffmeas += [(x, ws[q] * u[q] * c * cf) for l, cf in zip(range(q + 1), coeffs) for x, c in Delta(l)]
        price_gap = rho ** sn * apply(diffmeas, lambda x: G(sn, x))
        good &= price_gap == Fr(3, 32) / Ssum
        # joint: Delta pairs
        dm = [(x, ws[q] * u[q] * c) for q in range(k + 1) for x, c in Delta(q)]
        if sn >= 1:
            good &= rho ** (sn - 1) * apply(dm, lambda x: F0(sn, x)) == rho ** (-1) * Fr(1, 8) / Ssum
        else:
            good &= apply(dm, lambda x: F0(0, x)) == Fr(1, 4) / Ssum
            # combination (P-1) + saving/4 reads int F_0; errors e on both give 2*(5e/4) >= gap
            good &= Fr(1, 4) / Ssum / 2 / (Fr(5, 4)) == Fr(1, 10) / Ssum >= Fr(1, 20) / Ssum
check(good, "permanent lower bounds: price gap (3/32)/sum rho^-l, joint gaps; error >= 3/(64 sum), >= 1/(20 sum) (at a date-zero coordinate the combination gives 1/(10 sum))")

# ---------- uniform approximation ----------
def quantile_bins(law, n):
    """n * integral of the ordinary quantile over each bin of length 1/n (exact for atomic laws)."""
    pts = sorted(law); cum = []; c = Fr(0)
    for x, m in pts:
        cum.append((c, c + m, x)); c += m
    out = []
    for jb in range(n):
        lo, hi = Fr(jb, n), Fr(jb + 1, n); tot = Fr(0)
        for a, b, x in cum:
            ov = min(b, hi) - max(a, lo)
            if ov > 0: tot += ov * x
        out.append(n * tot)
    return out
good = True; worst = Fr(0)
for _ in range(60):
    M = random.randint(1, 3); n = 2 ** M; rho = Fr(random.randint(1, 10), 10)
    law = rand_law(random.randint(1, 8))
    h = M + random.randint(1, 5)
    word = [random.randint(0, 1) for _ in range(h)]
    trs = true_reports(law, word, rho)
    v = [x / n for x in quantile_bins(law, n)]; A = Fr(1, n); dt = Fr(1)
    for t, i in enumerate(word):
        if t >= M:
            good &= A == 1
            pr = dt * sum(r(i, vj) for vj in v) / n; sv = dt * sum(D(i, vj) for vj in v) / n
            e = max(abs(pr - trs[t][0]), abs(sv - trs[t][1]))
            worst = max(worst, e / (rho ** M / n))
            good &= e <= rho ** M / n
        if A <= Fr(1, 2):
            v = [clip(4 * vj - 2 * i * A, Fr(0), 2 * A) for vj in v]; A = 2 * A
        else:
            v = [D(i, vj) for vj in v]
        dt = rho * dt
check(good, f"quantile proxies: error from date M on <= rho^M/n (exact; worst ratio {float(worst):.3f})")
good = True
for _ in range(3000):
    i = random.randint(0, 1)
    v1, v2 = Fr(random.randint(-20, 40), 40), Fr(random.randint(-20, 40), 40)
    A1, A2 = Fr(random.randint(1, 20), 40), Fr(random.randint(1, 20), 40)
    f1 = clip(4 * v1 - 2 * i * A1, Fr(0), 2 * A1); f2 = clip(4 * v2 - 2 * i * A2, Fr(0), 2 * A2)
    good &= abs(f1 - f2) <= 6 * max(abs(v1 - v2), abs(A1 - A2))
check(good, "phase-one formula [4v - 2iA]_0^{2A} is 6-Lipschitz in (v, A) with the sup norm")
good = all(max(2 ** e for e in range(0, 40) if 2 * 2 ** e + 2 <= k) >= Fr(k + 1, 8) for k in range(6, 20000))
check(good, "largest power of two n with 2n+2 <= k satisfies n >= (k+1)/8 for 6 <= k < 20000")
good = True
for _ in range(100):
    k = random.randint(1, 6); h = k + random.randint(1, 6); rho = Fr(random.randint(1, 9), 10); i = random.randint(0, 1)
    law = rand_law(); trs = true_reports(law, [i] * h, rho)
    def Fs(sn, x):
        for _ in range(sn): x = D(i, x)
        return x
    zp = [Fr(1, 2 ** sn) * sum(m * r(i, Fs(sn, x)) for x, m in law) for sn in range(k)]
    zj = [Fr(1, 2 ** sn) * sum(m * Fs(sn, x) for x, m in law) for sn in range(k)]
    for t in range(h):
        pp = zp[0] if zp else Fr(0)
        good &= abs(pp - trs[t][0]) <= (0 if t < k else rho ** k)
        z0 = zj[0] if len(zj) > 0 else Fr(0); z1 = zj[1] if len(zj) > 1 else Fr(0)
        e = max(abs(z0 - z1 / 2 - trs[t][0]), abs(2 * z1 - trs[t][1]))
        good &= e <= (0 if t < k - 1 else rho ** (k - 1))
        zp = [2 * rho * x for x in zp[1:]] + ([Fr(0)] if zp else [])
        zj = [2 * rho * x for x in zj[1:]] + ([Fr(0)] if zj else [])
check(good, "permanent truncation: price exact before date k then error <= rho^k; joint exact before k-1 then <= rho^(k-1)")

print("RESULT: PASS" if ok else "RESULT: FAIL")
