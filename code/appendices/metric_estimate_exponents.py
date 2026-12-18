"""Appendix D: the exponent bookkeeping of the proof of Theorem D.1, exact rationals.

The block decay of each case is computed from the block structure itself (lengths, number of
coordinates, relative depths, the cap 2^(-p' min(r, d T')) of each block), not from the printed
sum, and compared with the target [p + (xi/6)(1 - p)] d_q T.
 E1  U, Y, Delta relations (Delta >= 0, 2Y + U >= T, Y >= U, Y in {U, Delta}, U + Delta >= T/2,
     U + Y <= T).
 E2  Case q >= s (q = 2..6, s in (1, 3]): blocks sU / sY / s Delta, caps for q + 1 (improved), q, q - 1.
 E3  Case 2 = q < s <= 3, every m >= 2T on a grid: blocks sU / min(M, sY) / rest.
 E4  Case q = 1, every m >= T: blocks min(m, sU) / rest.
 E5  Case q = D with U <= U0: the first block is free; the shortfall against the target is at
     most 3 U0 + 3.
 E6  Closing: prefix j, T' = clamp(T - beta j, 0, (m - j)/d_q): j + d_q T' >= d_q T, with p' <= 1.
 E7  Round gain: p_q = p + 6^(-(D-q+1))(1 - p) for q = D..1; common gain 6^(-D)(1 - p); the identity
     1 - p_R = (1 - x)^R with x = 6^(-D) (exact for R <= 5) and (1 - x)^R <= 1/(1 + Rx) (Bernoulli), so
     floor((1/eps - 1)/x) + 2 rounds reach 1 - eps (exact).
 E8  Pruning and Markov counts: (2N + 1) N^(-7) + D N^2 N^(-8) (cells of weight N^(-2)) = O(N^(-5))
     for N >= 2.
E2 to E4 cover 404,800, 211,200 and 440,000 exact cases on rational grids.

Run from the repository root:  python3 -I -B code/appendices/metric_estimate_exponents.py
About 6 minutes.
"""
from fractions import Fraction as Fr

ok = True


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        ok = False


def d(q, s):
    return min(Fr(q), s)


def UYD(U, T):
    Y = max(U, (T - U) / 2)
    return Y, T - U - Y


S_GRID = [Fr(101, 100), Fr(5, 4), Fr(3, 2), Fr(7, 4), Fr(19, 10), Fr(2), Fr(21, 10), Fr(5, 2), Fr(11, 4), Fr(3)]
P_GRID = [Fr(0), Fr(1, 7), Fr(1, 2), Fr(9, 10), Fr(99, 100)]
XI_GRID = [Fr(1, 36), Fr(1, 6), Fr(1, 2), Fr(1)]
T_GRID = [Fr(t, 2) for t in range(1, 41)]

# E1
good = True
for T in T_GRID:
    for k in range(0, 21):
        U = T / 2 * Fr(k, 20)
        Y, D_ = UYD(U, T)
        good &= D_ >= 0 and 2 * Y + U >= T and Y >= U and (Y == U or Y == D_)
        good &= U + D_ >= T / 2 and U + Y <= T
check(good, "E1: Delta >= 0, 2Y+U >= T, Y >= U, Y = U or Y = Delta, U + Delta >= T/2, U + Y <= T")

# E2  q >= s
good = True
cnt = 0
for s in S_GRID:
    for q in range(2, 7):
        if q < s:
            continue
        for p in P_GRID:
            for xi in XI_GRID:
                for T in T_GRID:
                    for k in range(0, 11):
                        U = T / 2 * Fr(k, 10)
                        Y, Dl = UYD(U, T)
                        m = s * T            # smallest admissible m (T <= m/d_q, d_q = s)
                        r1, r2 = s * U, s * Y
                        r3 = m - r1 - r2      # the third block takes the rest (>= s Delta)
                        dec = (p + xi * (1 - p)) * min(r1, d(q + 1, s) * U)   # q+1 coords, depth U
                        dec += p * min(r2, d(q, s) * Y)                         # q coords, rel. depth Y
                        dec += p * min(r3, d(q - 1, s) * Dl)                    # q-1 coords, rel. depth Delta
                        dec += Dl                                               # averaging gain
                        good &= dec >= p * s * T + (1 - p) * (xi * s * U + Dl)
                        good &= dec >= (p + xi / 6 * (1 - p)) * d(q, s) * T
                        cnt += 1
check(good, f"E2: case q >= s, block decay >= p s T + (1-p)(xi s U + Delta) >= [p+(xi/6)(1-p)] d_q T ({cnt} cases)")

# E3  2 = q < s <= 3
good = True
cnt = 0
for s in [x for x in S_GRID if x > 2]:
    for p in P_GRID:
        for xi in XI_GRID:
            for T in T_GRID:
                for k in range(0, 11):
                    U = T / 2 * Fr(k, 10)
                    Y, Dl = UYD(U, T)
                    for extra in (Fr(0), Fr(1, 3), Fr(1), Fr(5, 2), T, 3 * T):
                        m = 2 * T + extra
                        r1 = s * U
                        assert r1 <= m
                        M = m - r1
                        r2 = min(M, s * Y)
                        r3 = M - r2
                        dec = (p + xi * (1 - p)) * min(r1, d(3, s) * U)
                        dec += p * min(r2, d(2, s) * Y)
                        if r3 > 0:
                            dec += p * min(r3, d(1, s) * Dl)
                        dec += Dl
                        good &= dec >= 2 * p * T + (1 - p) * (xi * s * U + Dl)
                        good &= dec >= (p + xi / 6 * (1 - p)) * 2 * T
                        cnt += 1
check(good, f"E3: case 2 = q < s <= 3, decay >= 2pT + (1-p)(xi s U + Delta) >= [p+(xi/6)(1-p)] 2T ({cnt} cases)")

# E4  q = 1
good = True
cnt = 0
for s in S_GRID:
    for p in P_GRID:
        for xi in XI_GRID:
            for T in T_GRID:
                for k in range(0, 11):
                    U = T / 2 * Fr(k, 10)
                    Dl = T - 2 * U
                    for extra in (Fr(0), Fr(1, 2), Fr(2), T, 2 * T):
                        m = T + extra
                        r1 = min(m, s * U)
                        r2 = m - r1
                        dec = (p + xi * (1 - p)) * min(r1, d(2, s) * U)  # 2 coords at depth U
                        if r2 > 0:
                            dec += p * min(r2, U)                      # scalar, relative depth 2U - U
                        dec += Dl
                        good &= dec >= p * T + (1 - p) * (xi * U + Dl)
                        good &= dec >= (p + xi / 6 * (1 - p)) * T
                        cnt += 1
check(good, f"E4: case q = 1, decay >= pT + (1-p)(xi U + Delta) >= [p+(xi/6)(1-p)] T ({cnt} cases)")

# E5  q = D, U <= U0, first block free
good = True
U0 = Fr(3)
for s in S_GRID:
    for q in (3, 4, 5):
        for p in P_GRID:
            for T in T_GRID:
                for U in (Fr(0), Fr(1, 2), Fr(1), U0):
                    if U > T / 2:
                        continue
                    Y, Dl = UYD(U, T)
                    m = s * T
                    r1, r2 = s * U, s * Y
                    r3 = m - r1 - r2
                    dec = p * min(r2, d(q, s) * Y) + p * min(r3, d(q - 1, s) * Dl) + Dl
                    target = (p + (1 - p) / 6) * d(q, s) * T
                    good &= dec >= target - 3 * U0 - 3
check(good, "E5: case q = D (U = O(1), first block free): decay >= [p + (1-p)/6] s T - O(1)")

# E6  closing
good = True
for s in S_GRID:
    beta = 1 / s
    for q in (1, 2, 3, 4):
        dq = d(q, s)
        for m in range(1, 25):
            for T in [Fr(t, 3) for t in range(0, 3 * 25)]:
                if T > m / dq:
                    continue
                for j in range(0, m):
                    Tp = T - beta * j
                    Tp = max(Fr(0), min(Tp, Fr(m - j) / dq))
                    good &= j + dq * Tp >= dq * T
                    for pp in (Fr(1, 3), Fr(1)):
                        # 2^{-j} 2^{-p' d T'} <= 2^{-p'(j + d T')}
                        good &= j + pp * dq * Tp >= pp * (j + dq * Tp)
check(good, "E6: closing step j + d_q T' >= d_q T (also when truncated or clamped at zero)")

# E7  round gain
good = True
for D in (3, 4, 5, 6):
    for p in P_GRID:
        xi = Fr(1)
        pq = {}
        for q in range(D, 0, -1):
            pq[q] = p + xi / 6 * (1 - p)
            xi = (pq[q] - p) / (1 - p) if p < 1 else Fr(0)
        good &= all(pq[q] == p + Fr(1, 6 ** (D - q + 1)) * (1 - p) for q in pq)
        good &= min(pq.values()) - p == Fr(1, 6 ** D) * (1 - p)
    # rounds until 1 - p < eps: 1 - p_R = (1 - 6^-D)^R exactly (induction), and
    # (1 - x)^R <= 1/(1 + R x) for 0 < x < 1 (Bernoulli), so R = ceil((1/eps - 1) / x) + 1 rounds suffice.
    # (Exact iteration of p is avoided: the denominators grow like 6^{DR}.)
    x = Fr(1, 6 ** D)
    p, ok_ind = Fr(0), True
    for R in range(1, 6):
        p = p + x * (1 - p)
        ok_ind &= (1 - p) == (1 - x) ** R
    good &= ok_ind
    for eps in (Fr(1, 10), Fr(1, 1000)):
        R = int((1 / eps - 1) / x) + 2
        good &= 1 / (1 + R * x) < eps
check(good, "E7: p_q = p + 6^{-(D-q+1)}(1-p), common gain 6^{-D}(1-p), finitely many rounds to 1-eps")

# E8  measure bookkeeping (cells of total length <= 1 + N^-2, m <= N, integer 0 <= T <= N, q <= D)
good = True
for D in (3, 6):
    for N in range(2, 200):
        prune = Fr(2 * N + 1, N ** 7)
        markov = Fr(1, N ** 8) * (1 + Fr(1, N ** 2)) * N * (N + 1) * D
        good &= prune + markov <= Fr(6 * D, N ** 5)
check(good, "E8: pruning (2N+1)N^-7 plus Markov N^-8 * N(N+1) * D <= 6D N^-5 (summable over N)")

print("\nRESULT: " + ("PASS" if ok else "FAIL"))
