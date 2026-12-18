"""Section 11.4: the compression table, Table 7 (eight coordinates of the law of z = (Y - A)_+/(D - A)).

Five methods, forecasts for 2023 and the largest deviations from the uncompressed prior
forecast over the five adjustments 2019 to 2023. Own implementation from the descriptions in
Sections 2, 11.2 and 11.3:
  interpolated moments : E g(z) ~ sum_k g(z_k) E[L_k(z)], Lagrange basis at the 9 Chebyshev roots
                         of T_9 on [0, 1] (equivalent to integrating the degree-8 interpolant
                         against the shifted Chebyshev moments of orders 1 to 8); the forecast
                         of F(q) is clipped to [0, q], the other two terms of (26) are not;
  positive moments     : average of the two Gauss-Radau rules (endpoints -1, +1) built from the
                         same 8 moments (Golub-Welsch, Section 11.3);
  midpoint bins        : 9 equal bins on [0, 1], masses moved to the midpoints;
  separate zero bin    : the atom at zero kept, 8 equal positive bins moved to the midpoints;
  envelope             : the code of Theorem 2.1 (k = 8 samples of R) with its decoder.
Forecasts of the two reports use (26):
  (L_c, L_u)/(tau D) = d (F(q), alpha_B F(q) - (d q/2) F(1) + beta d int_0^q F).
Formula (26) itself is first checked against direct integration (exact fractions). Floating
point (numpy) for the methods; the table is printed to three decimals. With the clip, the
interpolated-moment utility forecasts for 2019 to 2022 are negative (between -1.43 and -1.10).
Inputs: as in cap_tables.py (Table 4.B7 counts, caps, rate 0.062, D = 200,000).

Run from the repository root:  python3 -I -B code/social_security/cap_compression.py
About 20 seconds.
"""
from fractions import Fraction as Fr
import math
import numpy as np

TAU = 0.062
D = 200000.0
CAPS = {2018: 128400, 2019: 132900, 2020: 137700, 2021: 142800, 2022: 147000, 2023: 160200}
TOPSHARE = {2018: (10256, 163589), 2019: (10384, 165250), 2020: (10323, 163764),
            2021: (10878, 164719), 2022: (11944, 168479)}
ok = True


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        ok = False


# ---------- (26) exact check against direct integration, uniform tail law -------------
def eq26_exact():
    tau = Fr(62, 1000)
    Dq = Fr(200000)
    good = True
    for (A, B) in ((128400, 132900), (147000, 160200), (147000, 200000), (130000, 131000)):
        A, B = Fr(A), Fr(B)
        for s in (Fr(1, 16), Fr(1, 3), Fr(1)):
            d = 1 - A / Dq
            q = (B - A) / (Dq - A)
            F = lambda v: s * (v - v * v / 2)
            IF = lambda v: s * (v * v / 2 - v ** 3 / 6)
            aB = 1 - (1 - tau) * B / (2 * Dq)
            beta = 1 - tau / 2
            Lc26 = tau * Dq * d * F(q)
            Lu26 = tau * Dq * d * (aB * F(q) - d * q / 2 * F(Fr(1)) + beta * d * IF(q))

            def u(c):
                return c - c * c / (4 * Dq)

            def g(Y):
                return u(Y - tau * min(Y, A)) - u(Y - tau * min(Y, B))

            def gc(Y):
                return tau * (min(Y, B) - min(Y, A))
            # Y uniform on [A, D] with mass s, else Y <= A (contributes 0)
            pts = sorted(set([A, B, Dq]))
            Iu = Fr(0); Ic = Fr(0)
            for a, b in zip(pts, pts[1:]):
                Iu += (b - a) * (g(a) + 4 * g((a + b) / 2) + g(b)) / 6
                Ic += (b - a) * (gc(a) + 4 * gc((a + b) / 2) + gc(b)) / 6
            Iu = s * Iu / (Dq - A); Ic = s * Ic / (Dq - A)
            good &= (Iu == Lu26 and Ic == Lc26)
    return good


check(eq26_exact(), "equation (26) equals direct integration (exact, 12 cases)")


# ---------- the z law and the methods --------------------------------------------------
def reports(Fq, F1, IFq, A, B):
    d = 1 - A / D
    q = (B - A) / (D - A)
    aB = 1 - (1 - TAU) * B / (2 * D)
    beta = 1 - TAU / 2
    return TAU * D * d * Fq, TAU * D * d * (aB * Fq - d * q / 2 * F1 + beta * d * IFq)


def discrete_FI(nodes, weights, q):
    Fq = sum(w * min(c, q) for c, w in zip(nodes, weights))
    F1 = sum(w * c for c, w in zip(nodes, weights))
    IF = sum(w * (q * c - (c * c - max(c - q, 0) ** 2) / 2) for c, w in zip(nodes, weights))
    return Fq, F1, IF


def truth(s, q):
    return s * (q - q * q / 2), s / 2, s * (q * q / 2 - q ** 3 / 6)


def law_moment(s, poly):
    """E[poly(z)] for z ~ (1-s) delta_0 + s U[0,1]; poly is a numpy Polynomial in z."""
    P = poly.integ()
    return (1 - s) * poly(0.0) + s * (P(1.0) - P(0.0))


def interp_moments(s, q, k=8):
    n = k + 1
    y = np.cos((2 * np.arange(1, n + 1) - 1) * np.pi / (2 * n))
    z = (1 + y) / 2
    w = []
    for i in range(n):
        others = np.delete(z, i)
        L = np.polynomial.Polynomial.fromroots(others)
        L = L / L(z[i])
        w.append(law_moment(s, L))
    w = np.array(w)
    Fq = float(np.dot(w, np.minimum(z, q)))
    F1 = float(np.dot(w, z))
    IF = float(np.dot(w, q * z - (z * z - np.maximum(z - q, 0) ** 2) / 2))
    return Fq, F1, IF


def cheb_moments(s, upto):
    # E T_j(2z-1), j = 0..upto
    out = []
    for j in range(upto + 1):
        Tj = np.polynomial.Chebyshev.basis(j).convert(kind=np.polynomial.Polynomial)
        # substitute y = 2z - 1
        Pz = Tj(np.polynomial.Polynomial([-1.0, 2.0]))
        out.append(law_moment(s, Pz))
    return out


def radau_law(s, k=8):
    n = k // 2
    m = cheb_moments(s, k)          # m[j] = E T_j(y), j <= 2n
    G = np.zeros((n + 1, n + 1)); A = np.zeros((n + 1, n + 1))
    for i in range(n + 1):
        for j in range(n + 1):
            G[i, j] = (m[i + j] + m[abs(i - j)]) / 2
            if i == n and j == n:
                continue
            # y T_i T_j = (T_{i+j+1} + T_{|i+j-1|} + T_{|i-j|+1} + T_{||i-j|-1|})/4
            A[i, j] = (m[i + j + 1] + m[abs(i + j - 1)] + m[abs(i - j) + 1] + m[abs(abs(i - j) - 1)]) / 4
    nodes_all, w_all = [], []
    for sg in (1.0, -1.0):
        # choose A[n,n] so that G - sg*A has zero last Schur complement
        M = G - sg * A
        S11 = M[:n, :n]; S12 = M[:n, n]
        schur_wo = G[n, n] - S12 @ np.linalg.solve(S11, S12)   # value with A[n,n] = 0
        Ann = schur_wo / sg
        A2 = A.copy(); A2[n, n] = Ann
        L = np.linalg.cholesky(G)
        Li = np.linalg.inv(L)
        J = Li @ A2 @ Li.T
        J = (J + J.T) / 2
        ev, V = np.linalg.eigh(J)
        wts = V[0, :] ** 2
        nodes_all += list(ev); w_all += list(wts / 2)
    zn = [(1 + y) / 2 for y in nodes_all]
    return zn, w_all


def envelope(s, q, k=8):
    rt2 = math.sqrt(2.0)
    dd = 1 / (1 + rt2 * k)
    knots = [(2 + rt2) * dd + (i - 1) * 2 * rt2 * dd for i in range(1, k + 1)]

    def Q(sig):
        return min(max((sig - (1 - s)) / (1 + s), 0.0), 1.0)

    def f(x):
        return (1 - s) * x + s * x * x / 2

    def R(sig):
        x = Q(sig)
        return f(x) + (sig - x) ** 2 / 2 - sig * sig / 4
    zs = [R(t) for t in knots]
    xs = [0.0, dd] + knots + [2.0]
    ys = [0.0, 0.0] + zs + [zs[-1]]

    def fhat(p):
        # max over sigma in [0,2] of Iz(sigma) + sigma^2/4 - psi(sigma - p), piecewise quadratic
        brk = sorted(set(xs + [p, p + 1.0]))
        brk = [b for b in brk if 0.0 <= b <= 2.0]
        best = -1e9
        for a, b in zip(brk, brk[1:]):
            # on [a,b]: Iz linear, psi quadratic -> objective quadratic; evaluate ends and vertex
            def obj(t):
                Iz = float(np.interp(t, xs, ys))
                v = t - p
                psi = (max(v, 0) ** 2 - max(v - 1, 0) ** 2) / 2
                return Iz + t * t / 4 - psi
            cands = [a, b]
            # numerical vertex via three-point fit
            m_ = (a + b) / 2
            fa, fm, fb = obj(a), obj(m_), obj(b)
            denom = fa - 2 * fm + fb
            if denom < 0:
                t0 = m_ + (b - a) / 4 * (fa - fb) / denom
                if a < t0 < b:
                    cands.append(t0)
            best = max(best, max(obj(t) for t in cands))
        return min(max(best, 0.0), p)
    Fq = q - fhat(q)
    F1 = 1 - fhat(1.0)
    # integral of F-hat from 0 to q: composite Simpson on a fine grid
    M = 4000
    h = q / M
    tot = 0.0
    for i in range(M + 1):
        t = i * h
        wgt = 1 if i in (0, M) else (4 if i % 2 else 2)
        tot += wgt * (t - fhat(t))
    IF = tot * h / 3
    return Fq, F1, IF


methods = ["Interpolated moments", "Positive moments", "Midpoint bins", "Separate zero bin", "Envelope"]
res = {mname: {} for mname in methods}
full = {}
raw_i = {}
for t in range(2019, 2024):
    A, B = float(CAPS[t - 1]), float(CAPS[t])
    num, den = TOPSHARE[t - 1]
    s = num / den
    q = (B - A) / (D - A)
    full[t] = reports(*truth(s, q), A, B)
    Fq_i, F1_i, IF_i = interp_moments(s, q)
    # the printed row corresponds to clipping the interpolated F(q) to [0, q] (as for the
    # envelope decoder) and leaving the other two terms of (26) unclipped; the raw value of
    # F(q) is negative in 2019-2022 and the resulting utility forecast is then negative
    raw_i[t] = reports(Fq_i, F1_i, IF_i, A, B)
    res["Interpolated moments"][t] = reports(min(max(Fq_i, 0.0), q), F1_i, IF_i, A, B)
    zn, wn = radau_law(s)
    res["Positive moments"][t] = reports(*discrete_FI(zn, wn, q), A, B)
    nodes = [(j - 0.5) / 9 for j in range(1, 10)]
    wts = [(1 - s) + s / 9] + [s / 9] * 8
    res["Midpoint bins"][t] = reports(*discrete_FI(nodes, wts, q), A, B)
    nodes = [0.0] + [(j - 0.5) / 8 for j in range(1, 9)]
    wts = [1 - s] + [s / 8] * 8
    res["Separate zero bin"][t] = reports(*discrete_FI(nodes, wts, q), A, B)
    res["Envelope"][t] = reports(*envelope(s, q), A, B)

printed = {
    "Interpolated moments": (53.966, 31.764, 19.116, 12.830),
    "Positive moments": (51.213, 29.834, .419, .264),
    "Midpoint bins": (220.491, 139.565, 231.485, 159.558),
    "Separate zero bin": (50.794, 29.580, .538, .374),
    "Envelope": (50.794, 29.495, 5.983, 3.832),
}
print()
print("uncompressed prior forecasts:", {t: (round(full[t][0], 4), round(full[t][1], 4)) for t in full})
print(f"{'Method':22s} {'2023 cash':>10s} {'2023 util':>10s} {'max cash':>10s} {'max util':>10s}   per-year raw (cash, util)")
for mname in methods:
    r = res[mname]
    c23, u23 = r[2023]
    mc = max(abs(r[t][0] - full[t][0]) for t in r)
    mu = max(abs(r[t][1] - full[t][1]) for t in r)
    raw = {t: (round(float(r[t][0]), 3), round(float(r[t][1]), 3)) for t in r}
    print(f"{mname:22s} {c23:10.3f} {u23:10.3f} {mc:10.3f} {mu:10.3f}   {raw}")
    p = printed[mname]
    same = all(abs(x - y) <= 0.0015 for x, y in zip((c23, u23, mc, mu), p))
    check(same, f"{mname}: printed row {p} reproduced to three decimals")
print("interpolated moments without the clip (cash, utility):",
      {t: (round(raw_i[t][0], 3), round(raw_i[t][1], 3)) for t in raw_i})
check(all(res["Interpolated moments"][t][1] < 0 for t in range(2019, 2023)),
      "interpolated moments: the printed row implies negative utility-loss forecasts in 2019-2022")

# consistency with Proposition 11.2: envelope error <= tau (D - A) eps_8 dollars (cash always;
# utility where the hypothesis A/D >= 2/(3 - tau) holds)
eps8 = 1 / (2 * (1 + math.sqrt(2) * 8) ** 2)
for t in range(2019, 2024):
    A = float(CAPS[t - 1])
    bound = TAU * (D - A) * eps8
    ec = abs(res["Envelope"][t][0] - full[t][0]); eu = abs(res["Envelope"][t][1] - full[t][1])
    hyp = A / D >= 2 / (3 - TAU)
    print(f"{t}: envelope errors cash {ec:.3f}, utility {eu:.3f}; guarantee {bound:.3f}; hypothesis A/D>=2/(3-tau): {hyp}")
    check(ec <= bound and (eu <= bound or not hyp), f"{t}: envelope within the Proposition 11.2 guarantee")

print("RESULT: PASS" if ok else "RESULT: FAIL")
