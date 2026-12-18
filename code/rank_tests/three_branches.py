"""Section 5.3: the example "Three branches" after Theorem 5.6.

Three types at distance one (W1 = total variation), identity dynamics, one policy, reports
G_i(x) = (2 x_i - 1)_+. Exact rational arithmetic:
 (1) the image is three unit segments {t e_i : 0 <= t <= 1} meeting at the origin;
 (2) the constant prediction 1/2 has error exactly 1/2;
 (3) for linear scalar codes T(x) = w.x (a test family), a law on the edge joining the two
     extreme vertices has the code of the middle vertex, and the reports differ by one there;
 (4) storing (x1, x2): the encoder is nonexpansive in total variation, and the decoder that
     recovers x3 = 1 - x1 - x2 and clips has Lipschitz constant exactly 4 in the sup norm.

Run from the repository root:  python3 -I -B code/rank_tests/three_branches.py
About 5 seconds.
"""
import random
from fractions import Fraction as Fr

random.seed(20261218)
ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def G(x):
    return [max(2 * xi - 1, Fr(0)) for xi in x]


def rand_law(den=60):
    a, b = sorted(random.randint(0, den) for _ in range(2))
    return [Fr(a, den), Fr(b - a, den), Fr(den - b, den)]


laws = [rand_law() for _ in range(3000)] + [[Fr(1), Fr(0), Fr(0)], [Fr(0), Fr(1), Fr(0)], [Fr(0), Fr(0), Fr(1)]]
# (1) image
img_ok = all(sum(1 for g in G(x) if g > 0) <= 1 and max(G(x)) <= 1 for x in laws)
for i in range(3):
    for t in [Fr(k, 10) for k in range(11)]:
        x = [Fr(1 - t, 2)] * 3
        x[i] = (1 + t) / 2
        img_ok = img_ok and G(x) == [t if j == i else 0 for j in range(3)]
check("image = three unit segments meeting at the origin", img_ok)
# (2) constant prediction
err = max(max(abs(g - Fr(1, 2)) for g in G(x)) for x in laws)
check("constant prediction 1/2 has error exactly 1/2", err == Fr(1, 2))
# (3) linear scalar codes
iv_ok = True
for _ in range(200):
    w = [Fr(random.randint(-9, 9)) for _ in range(3)]
    if len(set(w)) < 3:
        continue
    order = sorted(range(3), key=lambda i: w[i])
    lo, mid, hi = order
    # point on edge [e_lo, e_hi] with code w[mid]: s w_hi + (1-s) w_lo = w_mid
    s = (w[mid] - w[lo]) / (w[hi] - w[lo])
    x = [Fr(0)] * 3
    x[hi], x[lo] = s, 1 - s
    em = [Fr(0)] * 3
    em[mid] = Fr(1)
    iv_ok = iv_ok and sum(a * b for a, b in zip(w, x)) == w[mid] and abs(G(em)[mid] - G(x)[mid]) == 1
check("for linear scalar codes the middle-vertex code is attained on the opposite edge, report gap 1", iv_ok)
# (4) two-mass code


def decode(z):
    z1, z2 = [min(max(v, Fr(0)), Fr(1)) for v in z]
    x3 = min(max(1 - z1 - z2, Fr(0)), Fr(1))
    return G([z1, z2, x3])


enc_ok = dec_ok = True
best = Fr(0)
for _ in range(3000):
    x, y = random.sample(laws, 2)
    tv = sum(abs(a - b) for a, b in zip(x, y)) / 2
    dz = max(abs(x[0] - y[0]), abs(x[1] - y[1]))
    enc_ok = enc_ok and dz <= tv
    dec_ok = dec_ok and decode(x[:2]) == G(x)
    if dz > 0:
        q = max(abs(a - b) for a, b in zip(decode(x[:2]), decode(y[:2]))) / dz
        best = max(best, q)
        dec_ok = dec_ok and q <= 4
# the constant 4 is attained: x3 > 1/2 and both z coordinates move by eps
z = [Fr(1, 10), Fr(1, 10)]
z2 = [Fr(1, 10) - Fr(1, 100), Fr(1, 10) - Fr(1, 100)]
q4 = max(abs(a - b) for a, b in zip(decode(z), decode(z2))) / Fr(1, 100)
check("encoder (x1, x2) nonexpansive in total variation", enc_ok)
check("decoder exact on laws with Lipschitz ratio <= 4", dec_ok)
check("ratio 4 attained (third report)", q4 == 4)
print("largest sampled ratio:", best)
print("RESULT: PASS" if ok else "RESULT: FAIL")
