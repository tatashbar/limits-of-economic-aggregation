"""Section 4.5: the numbers after Proposition 4.4.

(a) At h = 20 and a parameter with no coincidences, d_h = 2 #S_{h-1} = 2^20 = 1,048,576;
(b) at rho_0 = (sqrt 5 - 1)/2, d_20 = 2 #S_19 = 35,420, computed two ways (the pair recursion
of the text and a direct enumeration of all 2^19 digit words with exact Fibonacci arithmetic:
values x + y beta with integers x, y and beta^2 = beta + 1); (c) for the decimal
rho = 0.6180339887498948482, (rho_0 - rho)/(1 - rho) < 1.21e-20, decided in exact rational
arithmetic; (d) 35,420 <= floor(2^20/20) = 52,428; (e) d_4 = 14 at rho_0 (Section 3).
Distinctness in S_m does not depend on the factor (1 - rho), so the program counts distinct
values of sum_{j<m} i_j beta^j with beta = 1/rho_0.

Run from the repository root:  python3 -I -B code/two_thresholds/golden_count.py
About 5 seconds.
"""
from fractions import Fraction

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and cond


# (b1) the text's recursion: (x, y) -> (y + i, x + y), i = 0, 1, nineteen steps
S = {(0, 0)}
counts = [1]
for step in range(19):
    S = {(y + i, x + y) for (x, y) in S for i in (0, 1)}
    counts.append(len(S))
print("#S_m for m = 0..19 by the pair recursion:", counts)
check("#S_3 = 7 at the golden ratio, so d_4 = 14", counts[3] == 7 and 2 * counts[3] == 14)
d20 = 2 * counts[19]
print("d_20(rho0) =", d20)
check("d_20(rho0) = 35,420", d20 == 35420)

# (b2) independent enumeration: beta^j = F_{j-1} + F_j * beta (F_{-1} = 1, F_0 = 0)
F = {-1: 1, 0: 0}
for j in range(1, 25):
    F[j] = F[j - 1] + F[j - 2]
pw = [(F[j - 1], F[j]) for j in range(19)]
vals = set()
for w in range(1 << 19):
    x = y = 0
    for j in range(19):
        if (w >> j) & 1:
            x += pw[j][0]
            y += pw[j][1]
    vals.add((x, y))
check("direct enumeration of 2^19 words gives the same #S_19", len(vals) == counts[19])

# (a) generic parameter
check("2^20 = 1,048,576", 2 ** 20 == 1048576)

# (c) exact comparison. rho0 = (sqrt5-1)/2. For rational c > -1/2: rho0 < c iff 5 < (2c+1)^2
rho = Fraction("0.6180339887498948482")
bound = Fraction(121, 10 ** 22)  # 1.21e-20


def rho0_less_than(c):
    return 2 * c + 1 > 0 and 5 < (2 * c + 1) ** 2


check("rho < rho0 (so |rho - rho0| = rho0 - rho)", rho0_less_than(rho) is False)
c = rho + bound * (1 - rho)  # rho0 - rho < bound*(1-rho)  iff  rho0 < c
check("|rho - rho0|/(1 - rho) < 1.21e-20 (exact)", rho0_less_than(c))
# a tighter two-sided bracket for the record
lo, hi = Fraction(120, 10 ** 22), Fraction(1201, 10 ** 23)
check("the ratio lies in (1.200e-20, 1.201e-20)",
      (not rho0_less_than(rho + lo * (1 - rho))) and rho0_less_than(rho + hi * (1 - rho)))
check("rho lies in (1/2, 1)", Fraction(1, 2) < rho < 1)

# (d) budget of the proposition at h = 20
check("d_20(rho0) <= floor(2^20/20) = 52,428", d20 <= (2 ** 20) // 20)

print("RESULT: PASS" if ok else "RESULT: FAIL")
