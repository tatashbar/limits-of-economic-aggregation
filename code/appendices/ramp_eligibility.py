"""Appendix A: hard cutoffs and Proposition A.1 (ramp eligibility), exact rational arithmetic.

  1. Hard cutoff facts: the headcounts of the two unscaled laws; the ramp gap 1/2 at a = 1 for
     w <= 1.
  2. Upper bound: the decoder of the proof (s_i = 2i/k, D_i = int_0^{s_i} Q,
     f_hat = max_i(s_i a - D_i) - a^2/2, forecast clip((f_hat(a) - f_hat(a - w))/w)) has error
     <= min(2/k, 1/(2 w k^2)) on random atomic laws, and
     min(2/k, 1/(2wk^2)) <= 4 min(1/N, 1/(w N^2)) with N = k + 1.
  3. Lower bound, w <= 1/(2N): N cells, a saturated cell, gap exactly 1/N at its right endpoint.
  4. Lower bound, w > 1/(2N): 4N cells, conflict graph of degree <= 2, N independent cells, ramp
     gap exactly 1/(16 N^2 w) at a saturated centre; the final constant 1/32.

Run from the repository root:  python3 -I -B code/appendices/ramp_eligibility.py
About 5 seconds.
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


def ramp(a, w, x):
    return min(Fr(1), max(a - x, Fr(0)) / w)


def expect(law, g):
    return sum(m * g(x) for x, m in law)


# 1. hard cutoffs (unscaled example on [0,2])
conc = [(Fr(1), Fr(1))]
disp = [(Fr(0), Fr(1, 2)), (Fr(2), Fr(1, 2))]
good = True
for a in [Fr(i, 8) for i in range(0, 25)]:
    hc = expect(conc, lambda x: 1 if x < a else 0)
    hd = expect(disp, lambda x: 1 if x < a else 0)
    good &= hc == (1 if a > 1 else 0) and hd == Fr((1 if a > 0 else 0) + (1 if a > 2 else 0), 2)
check(good, "strict headcounts: 1{a>1} (concentrated) and (1{a>0}+1{a>2})/2 (dispersed)")
good = all(expect(disp, lambda x: ramp(Fr(1), w, x)) - expect(conc, lambda x: ramp(Fr(1), w, x)) == Fr(1, 2)
           for w in [Fr(i, 10) for i in range(1, 11)])
check(good, "ramp expectations of the two laws differ by 1/2 at a = 1 for all w <= 1")


# 2. upper bound decoder
def int_Q(law, S):
    """int_0^S Q(s) ds for the pooled quantile of law + Lebesgue on [0,1]:
    equals int_0^1 (S - G(x))_+ dx with G(x) = x + F(x) (F right-continuous)."""
    atoms = sorted(law)
    pts = [Fr(0)] + [x for x, _ in atoms if 0 < x < 1] + [Fr(1)]
    pts = sorted(set(pts))
    tot = Fr(0)
    for lo, hi in zip(pts, pts[1:]):
        c = sum(m for x, m in atoms if x <= lo)          # F on [lo, hi)
        # integrate (S - x - c)_+ over [lo, hi]
        top = min(hi, S - c)
        if top > lo:
            tot += (S - c) * (top - lo) - (top * top - lo * lo) / 2
    return tot


def decoder_error(law, k, w, agrid):
    s = [Fr(2 * i, k) for i in range(k + 1)]
    Dv = [int_Q(law, si) for si in s]

    def fhat(a):
        if a < 0:
            return Fr(0)
        return max(si * a - Di for si, Di in zip(s, Dv)) - a * a / 2
    worst = Fr(0)
    for a in agrid:
        est = min(Fr(1), max(Fr(0), (fhat(a) - fhat(a - w)) / w))
        tru = expect(law, lambda x: ramp(a, w, x))
        worst = max(worst, abs(est - tru))
    return worst


good = True
cnt = 0
for trial in range(60):
    k = random.choice([1, 2, 3, 4, 6, 8])
    w = random.choice([Fr(1, 50), Fr(1, 10), Fr(1, 4), Fr(1, 2), Fr(1)])
    n = random.randint(1, 5)
    xs = [Fr(random.randint(0, 40), 40) for _ in range(n)]
    ms = [Fr(random.randint(1, 9)) for _ in range(n)]
    tot = sum(ms)
    law = {}
    for x, m in zip(xs, ms):
        law[x] = law.get(x, 0) + m / tot
    law = list(law.items())
    agrid = [Fr(i, 80) for i in range(81)]
    err = decoder_error(law, k, w, agrid)
    bound = min(Fr(2, k), 1 / (2 * w * k * k))
    N = k + 1
    good &= err <= bound and bound <= 4 * min(Fr(1, N), 1 / (w * N * N))
    cnt += 1
check(good, f"decoder error <= min(2/k, 1/(2wk^2)) <= 4 min(1/N, 1/(wN^2)) on {cnt} random laws x 81 thresholds")

# 3. lower bound, w <= 1/(2N)
good = True
for N in range(1, 7):
    for w in (Fr(1, 2 * N), Fr(1, 5 * N)):
        for trial in range(20):
            u = [Fr(random.randint(-4, 4), 4) for _ in range(N)]
            i = random.randrange(N)
            u[i] = Fr(random.choice([-1, 1]))

            def law(uu):
                L = []
                for j in range(N):
                    L.append((Fr(j, N), Fr(1, N) * (1 + uu[j]) / 2))
                    L.append((Fr(j + 1, N), Fr(1, N) * (1 - uu[j]) / 2))
                return L
            a = Fr(i + 1, N)
            gap = abs(expect(law(u), lambda x: ramp(a, w, x)) - expect(law([-v for v in u]), lambda x: ramp(a, w, x)))
            good &= gap == Fr(1, N) and Fr(1, 2 * N) >= Fr(1, 32) * min(Fr(1, N), 1 / (w * N * N))
check(good, "w <= 1/(2N): gap exactly 1/N at the right endpoint of a saturated cell; 1/(2N) >= (1/32) min")

# 4. lower bound, w > 1/(2N)
good = True
for N in range(1, 7):
    for w in sorted(set([Fr(1, 2 * N) + Fr(1, 1000), Fr(3, 4 * N), Fr(1, N), Fr(2, N), Fr(1, 2), Fr(1)])):
        if w > 1:
            continue
        L = Fr(1, 4 * N); h = L / 2
        cent = [L * j + h for j in range(4 * N)]

        def interior(x, j):
            return L * j < x < L * (j + 1)
        adj = {j: set() for j in range(4 * N)}
        for j in range(4 * N):
            for l in range(4 * N):
                if j != l and interior(cent[j] - w, l):
                    adj[j].add(l); adj[l].add(j)
        good &= max(len(v) for v in adj.values()) <= 2
        sel = []
        for j in range(4 * N):
            if all(l not in adj[j] for l in sel):
                sel.append(j)
        good &= len(sel) >= N
        sel = sel[:N]
        for trial in range(10):
            u = [Fr(random.randint(-4, 4), 4) for _ in range(N)]
            i = random.randrange(N)
            u[i] = Fr(random.choice([-1, 1]))

            def law(uu):
                out = []
                for t, j in enumerate(sel):
                    c = cent[j]
                    out.append((c, Fr(1, N) * (1 + uu[t]) / 2))
                    out.append((c - h, Fr(1, N) * (1 - uu[t]) / 4))
                    out.append((c + h, Fr(1, N) * (1 - uu[t]) / 4))
                return out
            a = cent[sel[i]]
            gap = abs(expect(law(u), lambda x: ramp(a, w, x)) - expect(law([-v for v in u]), lambda x: ramp(a, w, x)))
            good &= gap == 1 / (16 * N * N * w)
            good &= gap / 2 >= Fr(1, 32) * min(Fr(1, N), 1 / (w * N * N))
check(good, "w > 1/(2N): degree <= 2, N independent cells, gap exactly 1/(16N^2 w), half gap >= (1/32) min")

# budgets of the decoder: code-Lipschitz 2/w, threshold-Lipschitz 4/w (<= 6/w), derivative of
# f_hat in a lies in [-1, 2]
good = all(-1 <= Fr(2 * i, k) - a <= 2 for k in range(1, 9) for i in range(k + 1) for a in [Fr(j, 20) for j in range(21)])
check(good, "slopes s_i - a of f_hat lie in [-1, 2]; ramp decoder is (2+2)/w <= 6/w Lipschitz in a and 2/w in code")

print("RESULT: PASS" if ok else "RESULT: FAIL")
