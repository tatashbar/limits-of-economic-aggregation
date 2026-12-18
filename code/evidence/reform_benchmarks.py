"""Section 11.2 and 11.3, the numerical tables: own implementation of the experiments, floating point.

Methods with k coordinates: shifted Chebyshev moments with interpolatory weights at the k + 1
Chebyshev roots ("moments", reports clipped); equal-width bins with midpoints ("bins"); the
envelope code of Theorem 2.1 (values of R = s^2/4 - int_0^s Q at the knots, "envelope");
positive moments (average of the two Gauss-Radau rules; computed here by the modified
Chebyshev algorithm, a different route to the same rules). Truth: exact pooled-quantile
propagation of the main transition (2). Welfare of the envelope forecast: composite 8-point
Gauss-Legendre rule on 64 panels (and on 4,096 panels as a reference).
Recomputed and compared with the printed values to six decimals: Table 3 (static, rank
adjustment and independent replacement, k = 8), the points of Figure 3 (k = 2, 4, 8, 16, 32; the
figure is drawn by code/figures/reform_path_errors.py), the quadrature sensitivity (530 queries,
largest change below 1.61e-7 between 64 and 512 panels), Table 4 (the two synthetic laws and
the income calibration, rho = 0.65, k = 8), the values at rho = 0.95 and k = 32 with and
without rounding to a mesh 2^(-14), the identification radius rho^t/20 along the calibrated
path for four retention rates, and the rounding bound of the envelope code.
Inputs (printed in the paper):
  * the entry path (b, sigma) of the independent-replacement experiment (Table 2), one pair per date of
    the threshold path 0.30, 0.40, 0.35, 0.50, 0.70, 0.81, 0.96, 0.65, 0.74, 0.92, 1, 0.88:
    (0.15, +1), (0.20, +1), (0.20, -1), (0.20, -1), (0.32, +1), (0.41, -1), (0.46, +1), (0.30, +1),
    (0.34, -1), (0.49, -1), (0.51, +1), (0.43, +1); the entry probability (pi in Section 11.2) is
    y = [0.5 + 0.9 sigma (C - b)] clipped to [0, 1], with C the true consumption report at the
    current threshold for the actual entrants and each method's own forecast for its own
    entrant law;
  * the nine 2024 money-income percentiles of Creamer and Pelletier (2026, Table 3), printed in
    Section 11.3: 19,900; 34,510; 49,520; 65,100; 83,730; 105,500; 135,000; 175,700; 251,000 dollars.

Run from the repository root:  python3 -I -B code/evidence/reform_benchmarks.py
About 30 seconds.
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from math import sqrt, pi

FAIL = []


def check(c, m):
    if not c:
        FAIL.append(m); print('FAIL:', m)


# ------------------------------------------------------------------ laws as pooled quantiles
def q_from_atoms(x, w):
    x = np.asarray(x, float); w = np.asarray(w, float)
    o = np.argsort(x); x, w = x[o], w[o]
    w = np.maximum(w, 0); w = w / w.sum()
    S, Qv = [0.0], [0.0]
    cum = 0.0
    for xi, wi in zip(x, w):
        S.append(xi + cum); Qv.append(xi)
        cum += wi
        S.append(xi + cum); Qv.append(xi)
    S.append(2.0); Qv.append(1.0)
    return np.array(S), np.array(Qv)


def step(state, p, rho):
    S, Qv = state
    u = np.unique(np.r_[S, p, p + 1])
    qd = np.minimum(u, p) + np.maximum(u - p - 1, 0)
    return u, rho * np.interp(u, S, Qv) + (1 - rho) * qd


def segments(state):
    S, Qv = state
    m = np.diff(S) - np.diff(Qv)
    return Qv[:-1], Qv[1:], np.maximum(m, 0)


def truth(state, p):
    a, b, m = segments(state)
    wid = b - a
    uni = wid > 1e-14
    ca, cb = np.maximum(p - a, 0), np.maximum(p - b, 0)
    C1 = np.where(uni, (ca ** 2 - cb ** 2) / (2 * np.where(uni, wid, 1)), ca)
    W1 = np.where(uni, (ca ** 3 - cb ** 3) / (6 * np.where(uni, wid, 1)), ca ** 2 / 2)
    return np.array([m @ C1, m @ W1])


def cheb_moments(state, k):
    a, b, m = segments(state)
    out = np.zeros(k)
    ya, yb = 2 * a - 1, 2 * b - 1
    for j in range(1, k + 1):
        cj = np.zeros(j + 1); cj[j] = 1
        I = C.chebint(cj)
        uni = (yb - ya) > 1e-14
        val = np.where(uni, (C.chebval(yb, I) - C.chebval(ya, I)) / np.where(uni, yb - ya, 1), C.chebval(ya, cj))
        out[j - 1] = m @ val
    return out


def bin_masses(state, k):
    a, b, m = segments(state)
    edges = np.arange(k + 2) / (k + 1)
    out = np.zeros(k + 1)
    for c in range(k + 1):
        lo, hi = edges[c], edges[c + 1]
        uni = (b - a) > 1e-14
        frac_u = np.clip((np.minimum(b, hi) - np.maximum(a, lo)) / np.where(uni, b - a, 1), 0, 1)
        if c < k:
            frac_a = ((a >= lo) & (a < hi)).astype(float)
        else:
            frac_a = (a >= lo).astype(float)
        out[c] = m @ np.where(uni, frac_u, frac_a)
    return out[:k]


def envelope_code(state, k):
    if k == 0:
        return np.zeros(0)
    S, Qv = state
    knots = knotgrid(k)
    u = np.unique(np.r_[S, knots])
    qu = np.interp(u, S, Qv)
    cq = np.r_[0, np.cumsum(np.diff(u) * (qu[:-1] + qu[1:]) / 2)]
    return knots ** 2 / 4 - np.interp(knots, u, cq)


def knotgrid(k):
    d = 1 / (1 + sqrt(2) * k)
    return (2 + sqrt(2)) * d + np.arange(k) * 2 * sqrt(2) * d


def env_fv(z, P):
    """Envelope decoder (2.3) with clipping, exact maximization, vectorized over thresholds P."""
    P = np.atleast_1d(np.asarray(P, float))
    k = len(z)
    if k == 0:
        return P / 2
    d = 1 / (1 + sqrt(2) * k)
    u = np.r_[0, d, knotgrid(k), 2.0]
    v = np.r_[0, 0, z, z[-1]]
    slopes = np.diff(v) / np.diff(u)
    pp = P[:, None]
    st = 2 * (slopes[None, :] + pp)
    ok = (st >= u[None, :-1]) & (st <= u[None, 1:]) & (st >= pp) & (st <= pp + 1)
    st = np.where(ok, st, 0.0)
    S = np.concatenate([np.broadcast_to(u, (len(P), len(u))), pp, np.minimum(pp + 1, 2.0), st], axis=1)
    t = S - pp
    psi = 0.5 * np.maximum(t, 0) ** 2 - 0.5 * np.maximum(t - 1, 0) ** 2
    val = np.interp(S, u, v) + S * S / 4 - psi
    return np.clip(val.max(axis=1), 0, P)


def env_f(z, p):
    return float(env_fv(z, [p])[0])


GL = np.polynomial.legendre.leggauss(8)


def env_w(z, p, panels):
    if len(z) == 0:
        return p * p / 4
    t, w = GL
    h = p / panels
    xs = (h * np.arange(panels)[:, None] + h * (t[None, :] + 1) / 2).ravel()
    return float(h / 2 * (env_fv(z, xs).reshape(panels, -1) @ w).sum())


def env_report(z, p, panels=64):
    return np.array([env_f(z, p), env_w(z, p, panels)])


def mom_weights(z):
    k = len(z)
    th = pi * (np.arange(k + 1) + .5) / (k + 1)
    x = (1 + np.cos(th)) / 2
    w = (1 + 2 * np.cos(np.outer(th, np.arange(1, k + 1))) @ z) / (k + 1)
    return x, w


def atoms_report(x, w, p):
    c = np.maximum(p - x, 0)
    return np.array([w @ c, w @ (c * c / 2)])


def clipped(r, p):
    return np.clip(r, 0, [p, p * p / 2])


def report(method, z, p, panels=64):
    k = len(z)
    if method == 'moments':
        x, w = mom_weights(z)
        return clipped(atoms_report(x, w, p), p)
    if method == 'bins':
        x = (np.arange(k + 1) + .5) / (k + 1)
        return clipped(atoms_report(x, np.r_[z, 1 - z.sum()], p), p)
    if method == 'envelope':
        return env_report(z, p, panels)
    if method == 'radau':
        x, w = radau(z)
        return atoms_report(x, w, p)
    raise ValueError


def reconstruct(method, z):
    k = len(z)
    if method == 'moments':
        x, w = mom_weights(z)
    elif method == 'bins':
        x = (np.arange(k + 1) + .5) / (k + 1); w = np.r_[z, 1 - z.sum()]
    elif method == 'radau':
        x, w = radau(z)
    return q_from_atoms(x, np.maximum(w, 0))


def encode(method, state, k):
    if method in ('moments', 'radau'):
        return cheb_moments(state, k)
    if method == 'bins':
        return bin_masses(state, k)
    return envelope_code(state, k)


# ------------------------------------------------------------------ positive moments (Radau)
MESH = [0.0]


def radau(z):
    """Average of the two Gauss-Radau rules (endpoints -1 and 1) for the regularized moments,
    via Gautschi's modified Chebyshev algorithm with monic Chebyshev polynomials."""
    k = len(z); n = k // 2
    tau = k * MESH[0] + 1e-8
    m = np.r_[1.0, z / (1 + tau)]          # E T_j(y), j = 0..2n
    nu = np.array([m[0]] + [m[l] / 2 ** (l - 1) for l in range(1, 2 * n + 1)])
    L = 2 * n + 1
    a = np.zeros(L + 1)
    b = np.r_[0.0, 0.5, np.full(L, 0.25)]
    prev2, prev = np.zeros(L), nu.copy()
    alpha, beta = [a[0] + nu[1] / nu[0]], [nu[0]]
    for kk in range(1, n + 1):
        cur = np.full(L, np.nan)
        for l in range(kk, 2 * n - kk + 1):
            cur[l] = prev[l + 1] - (alpha[kk - 1] - a[l]) * prev[l] - beta[kk - 1] * prev2[l] + b[l] * prev[l - 1]
        beta.append(cur[kk] / prev[kk - 1])
        if kk <= n - 1:
            alpha.append(a[kk] + cur[kk + 1] / cur[kk] - prev[kk] / prev[kk - 1])
        prev2, prev = prev, cur
    alpha, beta = np.array(alpha), np.array(beta)
    check(np.all(beta > 0), 'positive recurrence coefficients')
    xs, ws = [], []
    for s in (-1.0, 1.0):
        pm1, p0 = 0.0, 1.0
        for j in range(n):
            pm1, p0 = p0, (s - alpha[j]) * p0 - beta[j] * pm1 * (j > 0)
        alpha_n = s - beta[n] * pm1 / p0
        off = np.sqrt(beta[1:n + 1])
        J = np.diag(np.r_[alpha, alpha_n]) + np.diag(off, 1) + np.diag(off, -1)
        ev, V = np.linalg.eigh(J)
        check(np.max(np.abs(ev)) < 1 + 1e-7, 'Radau nodes in [-1,1]')
        xs.extend((np.clip(ev, -1, 1) + 1) / 2); ws.extend(beta[0] * V[0] ** 2 / 2)
    xs, ws = np.array(xs), np.array(ws)
    T = C.chebvander(2 * xs - 1, k)
    RES[0] = max(RES[0], np.max(np.abs(ws @ T - m)))
    return xs, ws


RES = [0.0]

# ------------------------------------------------------------------ experiments
def laws():
    x = (np.arange(128) + .5) / 128
    w = x * (1 - x) ** 2
    return {'mixed': (np.r_[0, x, 1], np.r_[.15, .75 * w / w.sum(), .10]),
            'spikes': (np.array([.04, .23, .515, .636, .711, .859, .975]),
                       np.array([.11, .07, .08, .17, .36, .12, .09]))}


PATH_P = [.30, .40, .35, .50, .70, .81, .96, .65, .74, .92, 1., .88]
# (b, sigma) of the independent-replacement experiment, one pair per date (listed in the header)
PATH_BS = [(.15, 1), (.20, 1), (.20, -1), (.20, -1), (.32, 1), (.41, -1), (.46, 1), (.30, 1),
           (.34, -1), (.49, -1), (.51, 1), (.43, 1)]


def static(k, panels=64):
    res = {}
    for meth in ('moments', 'bins', 'envelope'):
        ce = we = 0.0
        for name, (x, w) in laws().items():
            st = q_from_atoms(x, w)
            z = encode(meth, st, k)
            for ai in range(60, 101):
                p = ai / 100
                t = truth(st, p); e = report(meth, z, p, panels)
                ce, we = max(ce, abs(t[0] - e[0])), max(we, abs(t[1] - e[1]))
        res[meth] = (ce, we)
    return res


def rank_path(k, methods, rho=.65, panels=64, path=PATH_P, lawset=None, mesh=0.0):
    MESH[0] = mesh
    res = {m: [0.0, 0.0] for m in methods}
    extra = 0.0
    for name, st0 in (lawset or {n: q_from_atoms(*v) for n, v in laws().items()}).items():
        st = st0
        z = {m: encode(m, st, k) for m in methods}
        for t, p in enumerate(path):
            tr = truth(st, p)
            for m in methods:
                code = z[m]
                if mesh:
                    code = np.clip(mesh * np.rint(code / mesh), -1, 1)
                if m == 'bins' and mesh:
                    x = (np.arange(k + 1) + .5) / (k + 1); w = np.maximum(np.r_[code, 1 - code.sum()], 0); w /= w.sum()
                    e = atoms_report(x, w, p)
                    newst = step(q_from_atoms(x, w), p, rho)
                    z[m] = encode(m, newst, k)
                elif m == 'envelope':
                    e = report(m, code, p, panels)
                    z[m] = rho * code + (1 - rho) * envelope_code(q_from_atoms([p], [1.0]), k)
                else:
                    e = report(m, code, p, panels)
                    z[m] = encode(m, step(reconstruct(m, code), p, rho), k)
                if t >= 4:
                    res[m][0] = max(res[m][0], abs(tr[0] - e[0])); res[m][1] = max(res[m][1], abs(tr[1] - e[1]))
                if m == 'envelope':
                    eps = .5 / (1 + sqrt(2) * k) ** 2
                    bound = eps + mesh / 2 * sum(rho ** j for j in range(t + 1))
                    extra = max(extra, max(abs(tr - e)) - bound)
            st = step(st, p, rho)
    return res, extra


def indep(k, panels=64, rho=.65, gain=.9):
    res = {m: [0.0, 0.0] for m in ('moments', 'bins', 'envelope')}
    for name, (x0, w0) in laws().items():
        xx = np.r_[0.0, x0, 1.0]; ww = np.r_[0.0, w0, 0.0]
        st = q_from_atoms(x0, w0)
        z = {'moments': cheb_moments(st, k), 'bins': bin_masses(st, k),
             'envelope': (envelope_code(st, k - 2), 1.0, 0.0)}
        for t, (p, (b, sg)) in enumerate(zip(PATH_P, PATH_BS)):
            tr = atoms_report(xx, ww, p)
            for m in res:
                if m == 'envelope':
                    zz, A, mm = z[m]
                    e = clipped(A * env_report(zz, p, panels) + mm * np.array([p, p * p / 2]), p)
                    yh = min(max(.5 + sg * gain * (e[0] - b), 0), 1)
                    z[m] = (zz, rho * A, rho * mm + (1 - rho) * yh)
                else:
                    e = report(m, z[m], p)
                    yh = min(max(.5 + sg * gain * (e[0] - b), 0), 1)
                    ent = q_from_atoms([0.0, 1.0], [yh, 1 - yh]) if 0 < yh < 1 else q_from_atoms([0.0 if yh == 1 else 1.0], [1.0])
                    z[m] = rho * z[m] + (1 - rho) * encode(m, ent, k)
                if t >= 4:
                    res[m][0] = max(res[m][0], abs(tr[0] - e[0])); res[m][1] = max(res[m][1], abs(tr[1] - e[1]))
            y = min(max(.5 + sg * gain * (tr[0] - b), 0), 1)
            ww = rho * ww; ww[0] += (1 - rho) * y; ww[-1] += (1 - rho) * (1 - y)
    return res


def income():
    dec = np.array([19900, 34510, 49520, 65100, 83730, 105500, 135000, 175700, 251000])
    D = dec[-1]
    d = np.r_[0, dec / D, 1]
    st = (np.arange(11) / 10 + d, d)
    floors = np.array([.5, .5, .5, .5, .65, .75, .40, .90, .55, .80, .35, 1.]) * dec[4] / D
    return st, floors, d


def calib_radii():
    st, floors, d = income()
    for rho in (.25, .65, .95, 1.):
        lo = q_from_atoms(d[:-1], np.full(10, .1)); hi = q_from_atoms(d[1:], np.full(10, .1)); ce = st
        for t, p in enumerate(floors):
            a, b, c = truth(hi, p), truth(lo, p), truth(ce, p)
            check(np.all(a <= c + 1e-12) and np.all(c <= b + 1e-12), 'income law inside identified band')
            half = (b - a) / 2
            check(np.all(half <= .05 * rho ** t + 1e-12), 'radius <= rho^t/20')
            if t == 0:
                check(abs(half[0] - p / 20) < 1e-14 and abs(half[1] - p * p / 40) < 1e-14, 'date-0 radii')
            lo, hi, ce = step(lo, p, rho), step(hi, p, rho), step(ce, p, rho)


def fmt(v):
    return f'{v:.6f}'


if __name__ == '__main__':
    out = []
    # ---- static table, k = 8
    s8 = static(8)
    s8f = static(8, panels=4096)
    claim_static = {'moments': (.007458, .000158), 'bins': (.008927, .007826), 'envelope': (.003187, .000673)}
    for m, (c, w) in s8.items():
        print(f'static k=8 {m:9s} C {c:.6f} W {w:.6f} (4096 panels W {s8f[m][1]:.6f}); printed {claim_static[m]}')
        check(round(c, 6) == claim_static[m][0] and round(w, 6) == claim_static[m][1], f'static {m}')
    # ---- rank adjustment, k = 8 and the figure
    claim_rank = {'moments': (.050130, .015816), 'bins': (.042224, .009354), 'envelope': (.002761, .000718)}
    fig = {}
    for k in (2, 4, 8, 16, 32):
        r, extra = rank_path(k, ('moments', 'bins', 'envelope'))
        fig[k] = r
        check(extra <= 2e-7, 'envelope within eps_k on rank path')
        print(f'rank path k={k}: ' + '  '.join(f'{m} C {v[0]:.6f} W {v[1]:.6f}' for m, v in r.items()))
    for m, (c, w) in fig[8].items():
        check(round(c, 6) == claim_rank[m][0] and round(w, 6) == claim_rank[m][1], f'rank {m}')
    # ---- independent replacement, k = 8
    claim_ind = {'moments': (.004701, .000931), 'bins': (.033169, .022194), 'envelope': (.000411, .000221)}
    ind = indep(8)
    for m, (c, w) in ind.items():
        print(f'independent replacement k=8 {m:9s} C {c:.6f} W {w:.6f}; printed {claim_ind[m]}')
        check(round(c, 6) == claim_ind[m][0] and round(w, 6) == claim_ind[m][1], f'indep {m}')
    # ---- quadrature sensitivity 64 vs 512 panels (530 queries)
    big = 0.0; nq = 0
    for k in (2, 4, 8, 16, 32):
        for name, (x, w) in laws().items():
            st = q_from_atoms(x, w)
            for path in (False, True):
                z = envelope_code(st, k - 2 if path else k)
                ps = PATH_P if path else [a / 100 for a in range(60, 101)]
                for p in ps:
                    big = max(big, abs(env_w(z, p, 64) - env_w(z, p, 512))); nq += 1
    print(f'quadrature 64 vs 512 panels: {nq} queries, largest change {big:.3e} (printed: below 1.61e-7)')
    check(nq == 530 and big < 1.61e-7, 'quadrature sensitivity')
    # ---- calibration
    calib_radii()
    st, floors, d = income()
    inc = {'income': st}
    cal, _ = rank_path(8, ('moments', 'radau', 'bins', 'envelope'), lawset=inc, path=list(floors))
    claim_cal = {'moments': (.019202, .000945), 'radau': (.001296, .000051), 'bins': (.033669, .002418), 'envelope': (.002497, .000345)}
    for m, (c, w) in cal.items():
        print(f'income k=8 rho=.65 {m:9s} C {c:.6f} W {w:.6f}; printed {claim_cal[m]}')
        check(round(c, 6) == claim_cal[m][0] and round(w, 6) == claim_cal[m][1], f'calibration {m}')
    syn, _ = rank_path(8, ('radau', 'envelope'))
    print(f'two original laws k=8 radau C {syn["radau"][0]:.6f} W {syn["radau"][1]:.6f}; printed (.000629, .000133)')
    check(round(syn['radau'][0], 6) == .000629 and round(syn['radau'][1], 6) == .000133, 'radau synthetic')
    c95, _ = rank_path(8, ('radau', 'envelope'), lawset=inc, path=list(floors), rho=.95)
    print(f'income rho=.95 k=8: envelope C {c95["envelope"][0]:.6f}, radau C {c95["radau"][0]:.6f}; printed .001522 vs .002379')
    check(round(c95['envelope'][0], 6) == .001522 and round(c95['radau'][0], 6) == .002379, 'rho=.95')
    for mesh, claim in ((0.0, (.0000024, .0000219)), (2.0 ** -14, (.0000542, .0000226))):
        wr = we = 0.0; extra = -1
        for rho in (.25, .65, .95, 1.):
            r32, ex = rank_path(32, ('radau', 'envelope'), lawset=inc, path=list(floors), rho=rho, mesh=mesh)
            wr, we = max(wr, r32['radau'][1]), max(we, r32['envelope'][1]); extra = max(extra, ex)
        print(f'income k=32 pooled rho, mesh={mesh}: max W radau {wr:.7f}, envelope {we:.7f}; printed {claim}; '
              f'envelope excess over eps+rounding bound {extra:.2e}')
        check(round(wr, 7) == claim[0] and round(we, 7) == claim[1], f'k=32 mesh {mesh}')
        check(extra <= 2e-7, 'envelope rounding bound')
    print(f'Radau moment-reproduction residual (max over all uses): {RES[0]:.2e}')
    check(RES[0] < 1e-7, 'Radau exactness')
    print('RESULT: PASS' if not FAIL else f'RESULT: FAIL ({len(FAIL)})')
