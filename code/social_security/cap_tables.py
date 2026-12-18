"""Section 11.4: the Social Security cap exercise, exact rational arithmetic (fractions).

Recomputes Table 6, the five adjustments 2019 to 2023 (prior cash and utility forecasts,
later cash and utility ranges), the statement that the uncompressed cash forecast falls below
the later cash interval in all five years while the utility forecast lies inside all five
intervals, the gaps 0.040, 0.059, 1.448, 1.264, the rounding bound Rm/(2N - m) and the
allowances below $0.019, the 2023 range [0, 58.02] and the prior cash 44.34 (D = 175,000) and
54.30 (D = 250,000), the guarantee 3286 eps_k and the 28 coordinates for the 2022 base.
Inputs (printed in Table 5 and Section 11.4): Social Security Administration, Annual
Statistical Supplement 2025, Table 4.B7, all wage and salary workers, counts in thousands by
earnings band for 2018 to 2023, listed in HIST below with the published totals in PRINTED_TOTAL;
caps 2018 128,400; 2019 132,900; 2020 137,700; 2021 142,800; 2022 147,000; 2023 160,200; employee
OASDI rate 0.062; truncation D = 200,000. The program also checks that each year's cells add up
to the published total.

Run from the repository root:  python3 -I -B code/social_security/cap_tables.py
About 5 seconds.
"""
from fractions import Fraction as Fr
import math

TAU = Fr(62, 1000)
CAPS = {2018: 128400, 2019: 132900, 2020: 137700, 2021: 142800, 2022: 147000, 2023: 160200}
# (lower, upper, count in thousands); the last band of each year is the censored band [cap, D]
TOP = None
HIST = {
    2018: [(1, 10000, 31639), (10000, 20000, 22763), (20000, 40000, 40525), (40000, 60000, 26915),
           (60000, 80000, 15576), (80000, 100000, 8875), (100000, 120000, 5314),
           (120000, 128400, 1726), (128400, TOP, 10256)],
    2019: [(1, 10000, 30616), (10000, 20000, 22014), (20000, 40000, 40578), (40000, 60000, 27671),
           (60000, 80000, 16326), (80000, 100000, 9402), (100000, 120000, 5631),
           (120000, 132900, 2628), (132900, TOP, 10384)],
    2020: [(1, 10000, 32942), (10000, 20000, 21203), (20000, 40000, 37168), (40000, 60000, 26852),
           (60000, 80000, 16310), (80000, 100000, 9615), (100000, 120000, 5839),
           (120000, 137700, 3512), (137700, TOP, 10323)],
    2021: [(1, 10000, 29503), (10000, 20000, 19630), (20000, 40000, 37298), (40000, 60000, 28305),
           (60000, 80000, 17557), (80000, 100000, 10451), (100000, 120000, 6405),
           (120000, 140000, 4117), (140000, 142800, 575), (142800, TOP, 10878)],
    2022: [(1, 10000, 26984), (10000, 20000, 18838), (20000, 40000, 36607), (40000, 60000, 29981),
           (60000, 80000, 19250), (80000, 100000, 11584), (100000, 120000, 7194),
           (120000, 140000, 4715), (140000, 147000, 1382), (147000, TOP, 11944)],
    2023: [(1, 10000, 25834), (10000, 20000, 18105), (20000, 40000, 35134), (40000, 60000, 30706),
           (60000, 80000, 20299), (80000, 100000, 12586), (100000, 120000, 7790),
           (120000, 140000, 5139), (140000, 150000, 1906), (150000, 160200, 1757),
           (160200, TOP, 10992)],
}
PRINTED_TOTAL = {2018: 163589, 2019: 165250, 2020: 163764, 2021: 164719, 2022: 168479, 2023: 170248}

ok = True


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        ok = False


def bands(year, D):
    return [(Fr(l), Fr(D if u is None else u), Fr(n)) for (l, u, n) in HIST[year]]


def g_cash(Y, A, B):
    return TAU * min(max(Y - A, 0), B - A)


def g_util(Y, A, B, D):
    def u(c):
        return c - c * c / (4 * D)
    cA = Y - TAU * min(Y, A)
    cB = Y - TAU * min(Y, B)
    return u(cA) - u(cB)


def uniform_mean(g, l, h, kinks):
    """Exact mean of a piecewise quadratic g over uniform [l,h]; Simpson on each piece."""
    pts = sorted(set([l, h] + [k for k in kinks if l < k < h]))
    tot = Fr(0)
    for a, b in zip(pts, pts[1:]):
        tot += (b - a) * (g(a) + 4 * g((a + b) / 2) + g(b)) / 6
    return tot / (h - l)


def ext(g, l, h, kinks):
    pts = [l, h] + [k for k in kinks if l <= k <= h]
    vals = [g(p) for p in pts]
    return min(vals), max(vals)


def r2(x):
    return float(x)


rows = []
for t in range(2019, 2024):
    A, B, D = Fr(CAPS[t - 1]), Fr(CAPS[t]), Fr(200000)
    prior = bands(t - 1, D)
    later = bands(t, D)
    Np = sum(n for _, _, n in prior)
    Nl = sum(n for _, _, n in later)
    check(Np == PRINTED_TOTAL[t - 1] and Nl == PRINTED_TOTAL[t],
          f"{t}: cell counts sum to the printed totals ({Np}, {Nl})")
    check(prior[-1][0] == A and later[-1][0] == B, f"{t}: censored bands start at the caps A={A}, B={B}")
    gc = lambda Y: g_cash(Y, A, B)
    gu = lambda Y: g_util(Y, A, B, D)
    kinks = [A, B]
    pc = sum(n * uniform_mean(gc, l, h, kinks) for l, h, n in prior) / Np
    pu = sum(n * uniform_mean(gu, l, h, kinks) for l, h, n in prior) / Np
    s = prior[-1][2] / Np
    closed = TAU * (B - A) * s * (1 - (B - A) / (2 * (D - A)))
    check(pc == closed, f"{t}: prior cash equals the closed form tau(B-A)s(1-(B-A)/(2(D-A)))")
    lc = sum(n * ext(gc, l, h, kinks)[0] for l, h, n in later) / Nl
    hc = sum(n * ext(gc, l, h, kinks)[1] for l, h, n in later) / Nl
    lu = sum(n * ext(gu, l, h, kinks)[0] for l, h, n in later) / Nl
    hu = sum(n * ext(gu, l, h, kinks)[1] for l, h, n in later) / Nl
    prior_max = s * TAU * (B - A)
    R = TAU * (B - A)
    mp, ml = len(prior), len(later)
    allow = R * mp / (2 * Np - mp) + R * ml / (2 * Nl - ml)
    rows.append((t, int(B), pc, lc, hc, pu, lu, hu, lc - prior_max, allow, prior_max))

print()
print("Year  New cap  Prior cash  Later cash range   Prior util  Later util range")
printed = {
    2019: ("16.94", "17.53", "21.97", "10.28", "9.12", "15.11"),
    2020: ("18.03", "18.76", "25.14", "10.85", "9.77", "17.01"),
    2021: ("19.12", "21.38", "25.55", "11.40", "11.23", "17.01"),
    2022: ("16.57", "18.46", "20.60", "9.80", "9.64", "13.49"),
    2023: ("50.79", "54.76", "63.37", "29.57", "28.92", "39.55"),
}
for (t, B, pc, lc, hc, pu, lu, hu, gap, allow, pm) in rows:
    vals = (pc, lc, hc, pu, lu, hu)
    print(f"{t}  {B:7d}  {float(pc):9.4f}  [{float(lc):.4f}, {float(hc):.4f}]  {float(pu):9.4f}  "
          f"[{float(lu):.4f}, {float(hu):.4f}]")
    check(all(f"{float(v):.2f}" == p for v, p in zip(vals, printed[t])), f"{t}: table row matches to two decimals")
    check(pc < lc, f"{t}: uncompressed prior cash lies below the later cash interval")
    check(lu <= pu <= hu, f"{t}: prior utility lies inside the later utility interval")

print()
gaps_printed = {2019: "0.040", 2020: "0.059", 2021: "1.448", 2022: "1.264"}
for (t, B, pc, lc, hc, pu, lu, hu, gap, allow, pm) in rows:
    print(f"{t}: gap later-lower minus prior-max = {float(gap):.6f}, rounding allowance = {float(allow):.6f}")
    if t < 2023:
        check(f"{float(gap):.3f}" == gaps_printed[t], f"{t}: gap matches printed {gaps_printed[t]}")
        check(allow < Fr(19, 1000), f"{t}: rounding allowance below 0.019")
        check(gap > allow, f"{t}: gap survives rounding")
    else:
        check(f"{float(pm):.2f}" == "58.02", "2023: unrestricted prior range is [0, 58.02]")
        check(lc < pm, "2023: the range [0, 58.02] overlaps the later cash interval")

# rounding lemma: |mean' - mean| <= R m /(2N - m) when each count moves by at most 1/2
# exact worst case check on small random instances (extreme points suffice: perturbations in {-1/2, 1/2})
import itertools, random
random.seed(1)
worst_ok = True
for trial in range(300):
    m = random.randint(1, 5)
    n = [Fr(random.randint(1, 6)) for _ in range(m)]
    v = [Fr(random.randint(0, 10), 10) for _ in range(m)]
    N = sum(n)
    mean = sum(a * b for a, b in zip(n, v)) / N
    for e in itertools.product([Fr(-1, 2), Fr(1, 2)], repeat=m):
        n2 = [a + b for a, b in zip(n, e)]
        N_new = sum(n2)
        if N_new <= 0:
            continue
        mean2 = sum(a * b for a, b in zip(n2, v)) / N_new
        if abs(mean2 - mean) > Fr(1) * m / (2 * N - m):
            worst_ok = False
check(worst_ok, "rounding bound R m/(2N-m) holds on 300 random exact instances (R=1)")

# sensitivity of the 2023 prior cash forecast to the upper endpoint D
for Dv, p in ((175000, "44.34"), (250000, "54.30")):
    A, B, D = Fr(147000), Fr(160200), Fr(Dv)
    prior = bands(2022, D)
    Np = sum(n for _, _, n in prior)
    pc = sum(n * uniform_mean(lambda Y: g_cash(Y, A, B), l, h, [A, B]) for l, h, n in prior) / Np
    check(f"{float(pc):.2f}" == p, f"2023 prior cash with D={Dv} is {float(pc):.4f} (printed {p})")

# Proposition 11.2 numbers: tau (D - A) eps_k with A = 147,000 (2022 base)
A, D = 147000, 200000
const = TAU * (D - A)
check(const == 3286, "unrestricted guarantee tau(D-A) eps_k = 3286 eps_k for the 2022 base")
check(Fr(A, D) >= Fr(2) / (3 - TAU), "hypothesis A/D >= 2/(3-tau) holds for the 2022 base")


def eps_le(k, bound):  # eps_k = 1/(2(1+sqrt2 k)^2) <= bound, decided exactly
    # 2(1+sqrt2 k)^2 >= 1/bound  <=>  2(1 + 2k^2) + 4 sqrt2 k >= 1/bound
    lhs_rat = 2 * (1 + 2 * k * k)
    rhs = 1 / bound - lhs_rat
    if rhs <= 0:
        return True
    return 32 * k * k >= rhs * rhs  # (4 sqrt2 k)^2 >= rhs^2


kmin = next(k for k in range(0, 100) if eps_le(k, Fr(1) / const))
check(kmin == 28, f"smallest k with 3286 eps_k <= 1 is {kmin} (printed 28)")

# sharp error interval for a point prediction a against an interval [l, r]
okint = True
for _ in range(2000):
    l = Fr(random.randint(0, 50)); r = l + Fr(random.randint(0, 50)); a = Fr(random.randint(-20, 120))
    grid = [l + (r - l) * Fr(i, 40) for i in range(41)] + [min(max(a, l), r)]
    errs = [abs(a - x) for x in grid]
    lo = max(l - a, 0, a - r)
    hi = max(abs(a - l), abs(a - r))
    if not (min(errs) == lo and max(errs) == hi):
        okint = False
check(okint, "error interval [dist(a,[l,r]), max(|a-l|,|a-r|)] attained on the grid (2000 cases)")

print("RESULT: PASS" if ok else "RESULT: FAIL")
