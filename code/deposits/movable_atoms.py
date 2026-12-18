"""Section 10 (price-sensitive deposits): the model, Theorem 10.1 and Sections 10.1 and 10.3, exact rational arithmetic.

Model (19): D_{i,s}(x) = clip(B(x - t_i - gamma s), 0, 1), R = 2B, gamma = 1/16, t_0 = 1/8,
t_1 = 5/8, clearing s = int (x - D/R) dmu, next law rho D_# mu + (1 - rho) delta_0.
Checks:
 1. the closed-form deposit rule against a direct maximization of the household problem;
 2. the clearing map: slope in [0, gamma/2], fixed point in [0, 1] (300 laws);
 3. the family with independently movable atoms (Section 10.1): band placement, ordering,
    (21), (22), prices in [0, 1], and the ranks of the report maps, which equal the exact
    dimensions of Theorem 10.1 for h <= 3 (switching 2^(h+1) - 2 and 2^(h+1) - 1, permanent h
    and h + 1) at several (B, rho);
 4. the identity (24), the bound sum_w |A_l - rho A_{l-1}| <= rho^h 2^(1-l), and the recovery
    formula (25), on random atomic laws, h = 5 and 6.
Section 10.2 is not simulated end to end; its constants are checked in deposit_constants.py.

Run from the repository root:  python3 -I -B code/deposits/movable_atoms.py
About 2 minutes.
"""
from fractions import Fraction as Fr
import itertools, random

GAMMA = Fr(1, 16)
T = (Fr(1, 8), Fr(5, 8))
FAIL = []


def check(cond, msg):
    if not cond:
        FAIL.append(msg)
        print('FAIL:', msg)


def clip(v, lo=Fr(0), hi=Fr(1)):
    return lo if v < lo else hi if v > hi else v


def dep(x, i, s, B):
    return clip(B * (x - T[i] - GAMMA * s))


def clear(atoms, i, B, scale):
    """Exact clearing price for the law scale*sum p delta_x (+ rest at 0).
    atoms: list of (x, p). Phi(s) = scale*sum p (x - D/(2B)). Fixed point exact."""
    R = 2 * B
    # float iteration to locate, then exact solve on the active regime
    s = 0.5
    for _ in range(200):
        s = float(scale) * sum(float(p) * (float(x) - min(1, max(0, float(B) * (float(x) - float(T[i]) - float(GAMMA) * s))) / float(R)) for x, p in atoms)
    # regimes at s (float); try neighbouring regime sets until exact fixed point verified
    def solve(regime):
        # s = scale*sum p (x - y), y = 0 / 1/R / (x - t - g s)/2
        const = Fr(0); coef = Fr(0)
        for (x, p), r in zip(atoms, regime):
            if r == 0:
                const += p * x
            elif r == 2:
                const += p * (x - 1 / R)
            else:
                const += p * (x - (x - T[i]) / 2)
                coef += p * GAMMA / 2
        const *= scale; coef *= scale
        return const / (1 - coef)
    def reg(x, sv):
        v = B * (x - T[i] - GAMMA * sv)
        return 0 if v <= 0 else 2 if v >= 1 else 1
    for eps in (0.0, 1e-9, -1e-9, 1e-6, -1e-6):
        regime = []
        for x, p in atoms:
            v = float(B) * (float(x) - float(T[i]) - float(GAMMA) * (s + eps))
            regime.append(0 if v <= 0 else 2 if v >= 1 else 1)
        se = solve(regime)
        # verify exactly
        phi = scale * sum(p * (x - dep(x, i, se, B) / R) for x, p in atoms)
        if phi == se:
            return se
    raise RuntimeError('no exact fixed point found')


def tree_forecasts(atoms0, B, rho, words):
    """Simulate the economy along every word in `words` (prefix closed, incl. ()).
    Returns X[w] (list of positions per atom), C[w], s[w] for nonempty w."""
    X = {(): [x for x, p in atoms0]}
    P = [p for x, p in atoms0]
    C = {(): sum(p * x for x, p in atoms0)}
    S = {}
    for w in sorted(words, key=len):
        if w == ():
            continue
        par, i = w[:-1], w[-1]
        m = len(par)
        cur = list(zip(X[par], P))
        s = clear(cur, i, B, rho ** m)
        S[w] = s
        X[w] = [dep(x, i, s, B) for x in X[par]]
        C[w] = sum(p * x for x, p in zip(X[w], P))
    return X, C, S


# ---------------------------------------------------------------- 1. deposit rule
def check_household():
    import math
    rnd = random.Random(1)
    worst = 0.0
    for _ in range(400):
        B = rnd.choice([4, 5, 7.5, 12])
        R = 2 * B
        i = rnd.randrange(2)
        x = rnd.random()
        P = 1 + rnd.random()
        g, t = 1 / 16, (1 / 8, 5 / 8)[i]
        # direct maximization over y on a fine grid plus golden refinement
        def obj(y):
            c = (1 + x - y) / P
            return math.log(c - g) + math.log(1 - g + t + y)
        lo, hi = 0.0, 1 / R
        for _ in range(200):
            a = lo + (hi - lo) * 0.382; b = lo + (hi - lo) * 0.618
            if obj(a) < obj(b):
                lo = a
            else:
                hi = b
        ystar = (lo + hi) / 2
        formula = min(1, max(0, B * (x - t - g * (P - 1)))) / R
        worst = max(worst, abs(ystar - formula))
        check((1 + x - 1 / R) / P > g, 'consumption above subsistence at y=1/R')
    print(f'1. deposit rule vs direct maximization: max |y - formula| = {worst:.2e}')
    check(worst < 1e-7, 'deposit rule')


# ---------------------------------------------------------------- 2. clearing map
def check_clearing():
    rnd = random.Random(2)
    for _ in range(300):
        B = Fr(rnd.choice([4, 5, 9, 16]))
        i = rnd.randrange(2)
        atoms = [(Fr(rnd.randrange(0, 1001), 1000), Fr(rnd.randrange(1, 50))) for _ in range(8)]
        tot = sum(p for _, p in atoms)
        atoms = [(x, p / tot) for x, p in atoms]
        R = 2 * B
        phi = lambda s: sum(p * (x - dep(x, i, s, B) / R) for x, p in atoms)
        vals = [phi(Fr(j, 20)) for j in range(21)]
        for a, b in zip(vals, vals[1:]):
            check(0 <= b - a <= GAMMA / 2 * Fr(1, 20), 'clearing slope in [0, gamma/2]')
        check(all(0 <= v <= 1 for v in vals), 'clearing map sends [0,1] to [0,1]')
        # no price below one: for s in (-1,0) phi(s) >= 0 > s
        for s in (Fr(-1, 2), Fr(-1, 10)):
            check(phi(s) >= 0, 'no clearing below one')
        s = clear(atoms, i, B, Fr(1))
        check(0 <= s <= 1 and phi(s) == s, 'exact clearing price in [0,1]')
    print('2. clearing map: slope in [0,gamma/2], range [0,1], exact fixed points: checked on 300 laws')


# ---------------------------------------------------------------- 3. movable atoms
def build_family(nodes, mass, v, B, rho):
    """Movable-atom construction of Sec. 10.1. nodes: prefix-closed list of words.
    Returns initial atoms [(x, p, node)] and constructed prices s[wi]."""
    R = 2 * B
    nodes = set(nodes)
    children = {w: [w + (i,) for i in (0, 1) if w + (i,) in nodes] for w in nodes}
    # in-order: subtree w0 < atom w < subtree w1
    def inorder(w):
        out = []
        if w + (0,) in nodes:
            out += inorder(w + (0,))
        out.append(w)
        if w + (1,) in nodes:
            out += inorder(w + (1,))
        return out
    order = inorder(())
    pos_index = {w: k for k, w in enumerate(order)}
    def subtree(w):
        return [u for u in order if u[:len(w)] == w]
    def bmass(w):  # mass strictly right of subtree w
        st = subtree(w)
        last = max(pos_index[u] for u in st)
        return sum(mass[u] for u in order[last + 1:])
    local = {}   # local[w] = {u: coordinate of atom u in X_w}
    Cw = {}
    S = {}
    for w in sorted(nodes, key=len, reverse=True):
        m = len(w)
        # C_w = b_w + p_w v_w + sum_i [M_wi (t_i + g s_wi) + (C_wi - b_wi)/B] ; s_wi = rho^m (C_w - C_wi/R)
        base = bmass(w) + mass[w] * v[w]
        coef = {}
        for c in children[w]:
            i = c[-1]
            Mc = sum(mass[u] for u in subtree(c))
            base += Mc * T[i] + (Cw[c] - bmass(c)) / B
            coef[c] = Mc * GAMMA
        # solve C = base + sum coef_c * rho^m (C - C_c/R)
        num = base - sum(coef[c] * rho ** m * Cw[c] / R for c in coef)
        den = 1 - sum(coef[c] * rho ** m for c in coef)
        C = num / den
        Cw[w] = C
        loc = {w: v[w]}
        for c in children[w]:
            i = c[-1]
            S[c] = rho ** m * (C - Cw[c] / R)
            for u, uc in local[c].items():
                loc[u] = T[i] + GAMMA * S[c] + uc / B
        local[w] = loc
    atoms = [(local[()][u], mass[u], u) for u in order]
    return atoms, S, Cw, bmass, subtree


def check_family(h, B, rho, full=True, chain_policy=None, seed=3):
    rnd = random.Random(seed)
    if chain_policy is None:
        nodes = [w for L in range(h + 1) for w in itertools.product((0, 1), repeat=L)]
    else:
        nodes = [tuple([chain_policy] * L) for L in range(h + 1)]
    raw = {w: Fr(rnd.randrange(1, 20)) for w in nodes}
    tot = sum(raw.values())
    mass = {w: raw[w] / tot for w in nodes}
    def family(vv):
        return build_family(nodes, mass, vv, B, rho)
    center = {w: Fr(1, 2) for w in nodes}
    vv = {w: Fr(15, 32) + Fr(rnd.randrange(0, 33), 512) for w in nodes}
    atoms, S, Cw, bmass, subtree = family(vv)
    # every constructed price in [0,1]; atoms in increasing order; band containment
    check(all(0 <= s <= 1 for s in S.values()), 'constructed prices in [0,1]')
    xs = [a[0] for a in atoms]
    check(all(a < b for a, b in zip(xs, xs[1:])), 'atoms strictly ordered')
    check(all(0 <= x <= 1 for x in xs), 'atoms in [0,1]')
    # direct simulation along all words of depth <= h+1 (one level past the tree)
    words = [w for L in range(h + 2) for w in itertools.product((0, 1), repeat=L)]
    if chain_policy is not None:
        words = [tuple([chain_policy] * L) for L in range(h + 2)]
    X, C, Ssim = tree_forecasts([(a[0], a[1]) for a in atoms], B, rho, words)
    idx = {a[2]: k for k, a in enumerate(atoms)}
    for w in nodes:
        check(X[w][idx[w]] == vv[w], f'atom {w} sits at v_w in X_w')
        check(C[w] == Cw[w], f'C_w of construction equals simulated C_w at {w}')
        # eq (22)
        rhs = bmass(w) + mass[w] * vv[w]
        for i in (0, 1):
            c = w + (i,)
            if c in Cw:
                Mc = sum(mass[u] for u in subtree(c))
                rhs += Mc * (T[i] + GAMMA * Ssim[c]) + (C[c] - bmass(c)) / B
        check(C[w] == rhs, f'eq (22) at {w}')
        # band claims: images of children lie below 7/16 / above 5/8 ; atoms outside subtree at 0 or 1
        st = set(subtree(w))
        for u, k in idx.items():
            if u not in st:
                check(X[w][k] in (0, 1), 'atoms outside subtree at 0 or 1')
        for i in (0, 1):
            c = w + (i,)
            if c in Ssim:
                lo, hi = T[i] + GAMMA * Ssim[c], T[i] + GAMMA * Ssim[c] + 1 / B
                if i == 0:
                    check(hi <= Fr(7, 16), 'left band inner endpoint <= 7/16')
                else:
                    check(lo >= Fr(5, 8), 'right band inner endpoint >= 5/8')
        # eq (21)
        m = len(w)
        for i in (0, 1):
            c = w + (i,)
            if c in Ssim:
                check(Ssim[c] == rho ** m * (C[w] - C[c] / (2 * B)), 'eq (21) price')
                check(Ssim[c] == rho ** m * C[w] - rho ** (m + 1) * C[c] / (2 * B * rho), 'eq (21) a-form')
    # ranks: perturb each v_w by a small rational step; affine maps => exact Jacobian columns
    def reports(vvv):
        at, S2, C2, _, _ = family(vvv)
        Xs, Cs, Ss = tree_forecasts([(a[0], a[1]) for a in at], B, rho, words)
        prices = [Ss[w] for w in sorted(Ss) if len(w) <= h]
        savings = [rho ** (len(w) - 1) * Cs[w] for w in sorted(Cs) if 1 <= len(w) <= h]
        return prices, savings
    base_p, base_s = reports(center)
    cols_p, cols_j = [], []
    for w in nodes:
        pert = dict(center); pert[w] = Fr(17, 32)
        p2, s2 = reports(pert)
        cols_p.append([(a - b) for a, b in zip(p2, base_p)])
        cols_j.append([(a - b) for a, b in zip(p2 + s2, base_p + base_s)])
        # affinity: half step gives exactly half difference
        pert2 = dict(center); pert2[w] = (center[w] + Fr(17, 32)) / 2
        p3, s3 = reports(pert2)
        check(all(2 * (a - b) == (c - b) for a, b, c in zip(p3 + s3, base_p + base_s, p2 + s2)), 'reports affine in v_w')
    return rank(cols_p), rank(cols_j), len(nodes)


def rank(cols):
    M = [list(r) for r in zip(*cols)]  # rows = reports, cols = parameters
    M = [r[:] for r in M]
    rk = 0
    ncol = len(cols)
    for c in range(ncol):
        piv = next((r for r in range(rk, len(M)) if M[r][c] != 0), None)
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        for r in range(len(M)):
            if r != rk and M[r][c] != 0:
                f = M[r][c] / M[rk][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[rk])]
        rk += 1
    return rk


# ---------------------------------------------------------------- 4. eqs (24),(25)
def check_missing(h, r, B, rho, natoms, seed):
    rnd = random.Random(seed)
    R = 2 * B; Q = R * rho; l = h - r
    raw = [(Fr(rnd.randrange(0, 4097), 4096), Fr(rnd.randrange(1, 30))) for _ in range(natoms)]
    tot = sum(p for _, p in raw)
    atoms = [(x, p / tot) for x, p in raw]
    words = [w for L in range(h + 1) for w in itertools.product((0, 1), repeat=L)]
    X, C, S = tree_forecasts(atoms, B, rho, words)
    a = {w: rho ** len(w) * C[w] for w in words}
    for w in S:
        check(S[w] == a[w[:-1]] - a[w] / Q, 's_wi = a_w - a_wi/Q')
    beta = [Q ** (-j) for j in range(l)] + [Q ** (-l) / (1 - 1 / R)]
    Dsum = sum(beta)
    total = Fr(0)
    for w in itertools.product((0, 1), repeat=r):
        wm = w[:-1]
        A = [sum(a[w + v] for v in itertools.product((0, 1), repeat=j)) / 2 ** j for j in range(l + 1)]
        P = [sum(S[w + v] for v in itertools.product((0, 1), repeat=j)) / 2 ** j for j in range(l + 1)]
        d1 = (a[wm] - sum(b * p for b, p in zip(beta, P))) / Dsum
        d2 = (A[l] - rho * A[l - 1]) / ((1 - 1 / R) * Q ** (l + 1) * Dsum)
        check(d1 == d2, 'eq (24) two expressions agree')
        check(abs(d1) <= 1, '|d_w| <= 1')
        total += abs(A[l] - rho * A[l - 1])
        # recovery (25)
        sp = {v: S[w + v] + d1 for L in range(0, l + 1) for v in itertools.product((0, 1), repeat=L)}
        rec = a[wm] - sum(beta[j] * Fr(1, 2 ** j) * sum(sp[v] for v in itertools.product((0, 1), repeat=j)) for j in range(1, l + 1))
        check(rec == sp[()], 'eq (25) recovers s\'_w')
    bound = rho ** h * Fr(2) ** (1 - l)
    check(total <= bound, 'sum |A_l - rho A_{l-1}| <= rho^h 2^{1-l}')
    return float(total), float(bound)


if __name__ == '__main__':
    check_household()
    check_clearing()
    for (h, B, rho) in [(1, Fr(4), Fr(1)), (2, Fr(4), Fr(7, 10)), (3, Fr(4), Fr(3, 4)), (2, Fr(9, 2), Fr(1, 3)), (3, Fr(5), Fr(1))]:
        rp, rj, n = check_family(h, B, rho)
        print(f'3. switching family h={h} B={B} rho={rho}: rank(price map)={rp} (claim {2**(h+1)-2}), '
              f'rank(joint map)={rj} (claim {2**(h+1)-1}), atoms={n}')
        check(rp == 2 ** (h + 1) - 2 and rj == 2 ** (h + 1) - 1, 'switching exact dimensions')
        for pol in (0, 1):
            rp, rj, n = check_family(h, B, rho, chain_policy=pol)
            print(f'   permanent policy {pol}: rank(price)={rp} (claim {h}), rank(joint)={rj} (claim {h+1})')
            check(rp == h and rj == h + 1, 'permanent exact dimensions')
    for (h, r, B, rho, n, seed) in [(5, 2, Fr(4), Fr(1, 2), 30, 11), (5, 3, Fr(4), Fr(3, 4), 40, 12),
                                    (6, 3, Fr(5), Fr(1), 40, 13), (6, 4, Fr(4), Fr(9, 10), 25, 14),
                                    (5, 1, Fr(6), Fr(1, 4), 30, 15)]:
        tot, bd = check_missing(h, r, B, rho, n, seed)
        print(f'4. h={h} r={r} B={B} rho={rho}: sum|A_l-rho A_(l-1)| = {tot:.3e} <= {bd:.3e}; (24),(25) exact')
    print('RESULT: PASS' if not FAIL else f'RESULT: FAIL ({len(FAIL)} failures)')
