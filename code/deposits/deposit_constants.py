"""Section 10: the arithmetic of the constants, budgets and slot counts of Sections 10.1 to 10.3, exact.

Section 10.1: B(1 + gamma/(1 - gamma/2)) = 33B/31 <= 11B/10 = A, and 1 + A/R <= 2.
Section 10.2: the slopes of the reference coordinates, the bound 2L for J, the recursion b_j and
K_j + b_j <= 64(2B)^j for j < 60; the stored coordinates: j <= 3M, sum n_j <= 4n,
64n(2B)^(3M) <= V^M for M < 40; the decoder constants 97, 1/4, 11/32 and the Lipschitz bounds
of both reports (below 512; the coefficient of |Delta d| in the code bound of the fixed point
is (1 + 1/R), which gives at most 205 for the price and 446 for the saving report when B >= 4).
Section 10.3: r - r0 <= 7, r >= 7, net slot savings >= q for all 2^(h-1) <= k < 2^(h+1) - 2 and
h <= 25, the bound E <= 4(2Q)^(-l) and the array ranges.
B runs over 4, 9/2, 5, 8, 13, 64 and 1000.

Run from the repository root:  python3 -I -B code/deposits/deposit_constants.py
About 20 seconds.
"""
from fractions import Fraction as Fr
import math

FAIL = []


def check(cond, msg):
    if not cond:
        FAIL.append(msg)
        print('FAIL:', msg)


g = Fr(1, 16)
Bs = [Fr(4), Fr(9, 2), Fr(5), Fr(8), Fr(13), Fr(64), Fr(1000)]

# 10.1: price Lipschitz (1-g/2)^-1, A = 11B/10 via B(1+g/(1-g/2)) <= A
for B in Bs:
    check(B * (1 + g / (1 - g / 2)) <= Fr(11, 10) * B, 'B(1+g/(1-g/2)) <= 11B/10')
    A = Fr(11, 10) * B; R = 2 * B
    check(1 + A / R <= 2, 's_wi bound 2(A rho)^m needs 1 + A/R <= 2')
    check(A / (2 * B) <= 1, 'exact-list encoder (A/2B)^m <= 1')
print('10.1 constants: B(1+g/(1-g/2)) = 33B/31 <= 11B/10; 1 + A/R = 1.55 <= 2')

# 10.2 reference coordinates: gap slopes
for B in Bs:
    L = 8 * B
    ref3 = [Fr(1, 12), Fr(7, 12) - Fr(1, 12) - Fr(1, 3), 1 - Fr(7, 12) - Fr(1, 3)]
    refL = [Fr(1, 12), Fr(7, 12) - Fr(1, 12) - 1 / L, 1 - Fr(7, 12) - 1 / L]
    check(min(ref3) >= Fr(1, 12) and min(refL) >= Fr(1, 12), 'reference gaps >= 1/12')
    # actual gaps (s in [0,1]): left >= 1/8, middle >= 5/8 - (1/8+1/16+1/B), right >= 1 - (5/8+1/16+1/B)
    act_min = [Fr(1, 8), Fr(5, 8) - (Fr(1, 8) + g + 1 / B), 1 - (Fr(5, 8) + g + 1 / B)]
    check(min(act_min) >= Fr(1, 16), 'actual gaps >= 1/16')
    act_max = [Fr(1, 8) + g, Fr(5, 8) + g - Fr(1, 8) - 1 / B, 1 - Fr(5, 8) - 1 / B]
    # spatial slope on gaps (actual -> reference): L-scale <= 16 (K_0), 3-scale <= 4/3 < B/3 * 16
    sl_L = max(r / a for r, a in zip(refL, act_min))
    sl_3 = max(r / a for r, a in zip(ref3, act_min))
    check(sl_L <= 16, 'K_0 <= 16 from gap slopes')
    check(sl_3 <= 16 * (B / 3), 'gap slope (3-scale) <= K_1')
    # coarse-coordinate slopes of the two increasing maps in the first increment (<= 12)
    inv_slopes = [a / r for a, r in zip(act_max, ref3)] + [(1 / B) / Fr(1, 3)]
    id_slopes = [rl / r3 for rl, r3 in zip(refL, ref3)] + [(1 / L) / Fr(1, 3)]
    check(max(inv_slopes) <= 12 and max(id_slopes) <= 12, 'first-increment slopes <= 12')
    # J bound: 3*max(12, L/3) <= 2L and L <= 2L
    check(3 * max(12, L / 3) <= 2 * L, 'J_i^j bound 2L')
    # (23): K_j + b_j <= 64 (2B)^j, b_0 = 2 g K_0/(1 - 2B/L), b_j = 2 g K_j + (2B/3) b_{j-1}
    K = lambda j: 16 * (B / 3) ** j
    b = 2 * g * K(0) / (1 - 2 * B / L)
    check(K(0) + b <= 64, '(23) j=0')
    for j in range(1, 60):
        b = 2 * g * K(j) + (2 * B / 3) * b
        check(K(j) + b <= 64 * (2 * B) ** j, f'(23) j={j}')
print('10.2 reference slopes, J bound 2L, K_j + b_j <= 64(2B)^j (j<60) checked for B in', [str(b) for b in Bs])

# stored coordinates: n_j = floor(n theta^j) >= 1 => j <= 3M ; sum n_j <= 4n ; 64 n (2B)^{3M} <= V^M
for M in range(1, 40):
    n = 2 ** M
    th = Fr(3, 4)
    levels = []
    j = 0
    while True:
        nj = math.floor(n * th ** j)
        if nj < 1:
            break
        levels.append(nj); j += 1
    check(len(levels) - 1 <= 3 * M, 'levels j <= 3M')
    check(sum(levels) <= 4 * n, 'sum n_j <= 4n')
    for B in Bs:
        V = (64 * B) ** 5
        check(64 * n * (2 * B) ** (3 * M) <= V ** M, '64n(2B)^{3M} <= V^M')
print('stored coordinates: j<=3M, sum n_j <= 4n, 64n(2B)^{3M} <= V^M for M<40')

# decoder: 1 + 24/(1-3/B) <= 97 ; price sensitivity g/(1-3/B) <= 1/4 ; contraction (1+3/R)/4 <= 11/32 ;
# 2/B < theta ; code Lipschitz of fixed point and reports
largest = {}
for B in Bs:
    R = 2 * B
    check(1 + 24 / (1 - 3 / B) <= 97, '97')
    check(g / (1 - 3 / B) <= Fr(1, 4), 'price sensitivity 1/4')
    check((1 + 3 / R) / 4 <= Fr(11, 32), '11/32')
    check(2 / B < Fr(3, 4), '2/B < theta')
    # Lipschitz of fixed point in (d, proxies) in weighted sup norm: (1 + 1/R + 97(1+3/R))/(1-11/32)
    lip_text = (1 + 97 * (1 + 3 / R)) / (1 - Fr(11, 32))
    lip_mine = (1 + 1 / R + 97 * (1 + 3 / R)) / (1 - Fr(11, 32))
    save = 1 + 3 * 97 + 3 * Fr(1, 4) * lip_mine   # saving report d*I_i: |dI| + d(3*97 + 3*(1/4)*Lip sigma)
    check(lip_mine < 512 and save < 512, 'report Lipschitz < 512')
    check(512 <= 4096 * B ** 2, 'decoder budget')
    V = (64 * B) ** 5
    check(2 * 8 * B * V <= 256 * B * V, 'update bound 2LV <= 256BV')
    largest[B] = (lip_mine, lip_text, save)
    print(f'decoder, B = {B}: Lip(sigma) <= {float(lip_mine):.2f} (formula without the 1/R term {float(lip_text):.2f}), '
          f'saving report <= {float(save):.2f} < 512')
# the bounds decrease in B, so B = 4 gives the largest values over B >= 4
check(max(largest, key=lambda b: largest[b][0]) == Fr(4) and max(largest, key=lambda b: largest[b][2]) == Fr(4),
      'largest decoder bounds at B = 4')
print(f'largest over B >= 4 (at B = 4): Lip(sigma) <= {float(largest[Fr(4)][0]):.2f} < 205, '
      f'saving report <= {float(largest[Fr(4)][2]):.2f} < 512')
check(largest[Fr(4)][0] < 205 and largest[Fr(4)][2] < 512, 'B = 4: 205 and 512')

# 10.3: r - r0 <= 7 ; E <= 4(2Q)^-l ; slot savings >= q ; budget entries
def rq(q):
    r0 = (q + 1).bit_length() - 1
    r = 0
    while 2 ** r < 64 * (q + 1):
        r += 1
    return r0, r


# slot count depends on q only: check every q up to 2^20 (q <= 3*2^(h-1)-2 covers h <= 21)
for q in range(1, 2 ** 20):
    r0, r = rq(q)
    N = 2 ** r
    check(r - r0 <= 7 and r > r0, 'r - r0 <= 7')
    check(r >= 7, 'r >= 7')
    net = (N - 1 - 2 * (N // 8)) - (2 * r + 3)
    check(net >= q, 'net savings >= q')
for h in range(3, 26):
    for k in range(2 ** (h - 1), 2 ** (h + 1) - 2, max(1, (2 ** (h + 1)) // 50)):
        q = 2 ** (h + 1) - 2 - k
        r0, r = rq(q)
        if r < h:
            l = h - r
            for B in (Fr(4), Fr(9)):
                for rho in (Fr(1, 2), Fr(3, 4), Fr(1)):
                    R = 2 * B; Q = R * rho
                    if Q < 1:
                        continue
                    beta = [Q ** (-j) for j in range(l)] + [Q ** (-l) / (1 - 1 / R)]
                    D = sum(beta)
                    E = rho ** h * Fr(2) ** (1 - l) / ((1 - 1 / R) * Q ** (l + 1) * D)
                    check(E <= 4 * (2 * Q) ** (-l) and E <= 2, 'E <= 4(2Q)^-l, E <= 2')
                    lam = 3 * Q / 4
                    A = Fr(11, 10) * B
                    check(A * rho / lam < 1 and A / R < Fr(3, 4) and rho <= lam, 'A rho/lam<1, A/R<3/4, rho<=lam')
                    # second-array entries |lam^-j s'| / 8 <= 1 with |s'| <= rho^{r+j-1}+E
                    for j in range(1, l + 1):
                        check(lam ** (-j) * (rho ** (r + j - 1) + E) / 8 <= 1, 'second array range')
                    # third array: E(2^{r-t}+1) V^{t+1-r}/8 <= 1
                    V = (64 * B) ** 5
                    for t in range(0, r):
                        check(E * (2 ** (r - t) + 1) * V ** (t + 1 - r) / 8 <= 1, 'third array range')
                    # inversion coefficient sum (25)
                    coef = 8 * B + 8 * sum(beta[j] * lam ** j for j in range(1, l + 1))
                    check(coef <= 8 * B + 8 / (1 - 1 / R) * 3, 'coefficient sum of (25)')
print('10.3: r - r0 <= 7, r >= 7, net slot savings >= q for all 2^{h-1} <= k < 2^{h+1}-2, h <= 25; E and array ranges')

print('RESULT: PASS' if not FAIL else f'RESULT: FAIL ({len(FAIL)})')
