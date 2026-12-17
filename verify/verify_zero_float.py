import ast
import json
import pathlib
from fractions import Fraction

# Pure exact-Q rational & interval arithmetic verification for:
# Sharp Spectral Phase Transitions, Two-by-Two Monotonicity, and Determinant
# Log-Convexity for the Heinz Singular-Value Function (Zhan Problem 28)
# Zero floats, zero math/numpy/scipy/mpmath imports.

F = Fraction


def mat_mul(A, B):
    m = len(A)
    k = len(B)
    n = len(B[0])
    return [[sum(A[i][r] * B[r][j] for r in range(k)) for j in range(n)] for i in range(m)]


def mat_T(A):
    m = len(A)
    n = len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def mat_vec(A, v):
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def mat_is_orth(Q):
    n = len(Q)
    P = mat_mul(mat_T(Q), Q)
    for i in range(n):
        for j in range(n):
            expected = F(1) if i == j else F(0)
            if P[i][j] != expected:
                return False
    return True


def hadamard_W(Q, a_t, a_1t, b_t, b_1t):
    n = len(Q)
    W = []
    for i in range(n):
        row = []
        for j in range(n):
            k_ij = a_t[i] * b_1t[j] + a_1t[i] * b_t[j]
            row.append(Q[i][j] * k_ij)
        W.append(row)
    return W


def det3(M):
    return (
        M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
        - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
    )


def charpoly3(G):
    e1 = G[0][0] + G[1][1] + G[2][2]
    e2 = (
        (G[0][0] * G[1][1] - G[0][1] * G[1][0])
        + (G[0][0] * G[2][2] - G[0][2] * G[2][0])
        + (G[1][1] * G[2][2] - G[1][2] * G[2][1])
    )
    e3 = det3(G)
    return (e1, e2, e3)


def eval_poly3(coeffs, x):
    e1, e2, e3 = coeffs
    return x * x * x - e1 * x * x + e2 * x - e3


def check_sylvester_pd3(G):
    m1 = G[0][0]
    m2 = G[0][0] * G[1][1] - G[0][1] * G[1][0]
    m3 = det3(G)
    return m1 > 0 and m2 > 0 and m3 > 0


def int_isqrt(n):
    assert n >= 0
    if n == 0:
        return 0
    x = 1 << ((n.bit_length() + 1) // 2)
    while True:
        y = (x + n // x) // 2
        if y >= x:
            return x
        x = y


def sqrt_interval(q, digits=30):
    assert q >= 0
    if q == 0:
        return (F(0), F(0))
    scale = 10 ** digits
    num = q.numerator * scale * scale
    den = q.denominator
    k = int_isqrt(num // den)
    while (k + 1) * (k + 1) * den <= num:
        k += 1
    while k * k * den > num:
        k -= 1
    lo = F(k, scale)
    hi = lo if k * k * den == num else F(k + 1, scale)
    assert lo * lo <= q <= hi * hi
    return (lo, hi)


def ln_ratio(a, b, N=60):
    # Exact-Q enclosure for ln(a/b) for integers a > b > 0 using y = (a-b)/(a+b) with 0 < y < 1
    y = F(a - b, a + b)
    assert F(0) < y < F(1)
    y2 = y * y
    s = F(0)
    p = y
    for k in range(N):
        s += p / F(2 * k + 1)
        p *= y2
    rem = p / (F(2 * N + 1) * (F(1) - y2))
    return (F(2) * s, F(2) * (s + rem))


def log_interval_pos_int(m):
    assert isinstance(m, int) and m >= 1
    if m == 1:
        return (F(0), F(0))
    if m == 2:
        return ln_ratio(2, 1, N=60)
    if m == 3:
        l2_lo, l2_hi = ln_ratio(2, 1, N=60)
        l32_lo, l32_hi = ln_ratio(3, 2, N=60)
        return (l2_lo + l32_lo, l2_hi + l32_hi)
    if m == 5:
        l2_lo, l2_hi = ln_ratio(2, 1, N=60)
        l54_lo, l54_hi = ln_ratio(5, 4, N=60)
        return (F(2) * l2_lo + l54_lo, F(2) * l2_hi + l54_hi)
    if m == 25:
        l5_lo, l5_hi = log_interval_pos_int(5)
        return (F(2) * l5_lo, F(2) * l5_hi)
    if m == 64:
        l2_lo, l2_hi = log_interval_pos_int(2)
        return (F(6) * l2_lo, F(6) * l2_hi)
    if m == 81:
        l3_lo, l3_hi = log_interval_pos_int(3)
        return (F(4) * l3_lo, F(4) * l3_hi)
    if m == 256:
        l2_lo, l2_hi = log_interval_pos_int(2)
        return (F(8) * l2_lo, F(8) * l2_hi)
    lo, hi = F(0), F(0)
    for j in range(1, m):
        a, b = ln_ratio(j + 1, j, N=40)
        lo += a
        hi += b
    return (lo, hi)


def fmt_dec(lo, hi, dp=12):
    scale = 10 ** dp
    mid = (lo + hi) / F(2)
    neg = mid < 0
    if neg:
        mid = -mid
    scaled = (mid.numerator * scale * 2 + mid.denominator) // (2 * mid.denominator)
    ip = scaled // scale
    fp = scaled % scale
    # Verify both endpoints round within 1 ULP
    assert (hi - lo) * scale < F(1, 100)
    return ('-' if neg else '') + str(ip) + '.' + str(fp).zfill(dp)


def bisect_root3(coeffs, lo, hi, steps=140):
    plo = eval_poly3(coeffs, lo)
    phi = eval_poly3(coeffs, hi)
    assert (plo < 0 and phi > 0) or (plo > 0 and phi < 0)
    for _ in range(steps):
        mid = (lo + hi) / F(2)
        pm = eval_poly3(coeffs, mid)
        if pm == 0:
            return (mid, mid)
        if (plo < 0 and pm < 0) or (plo > 0 and pm > 0):
            lo, plo = mid, pm
        else:
            hi, phi = mid, pm
    return (lo, hi)


def all_roots3(cp):
    e1, e2, e3 = cp
    disc = e1 * e1 - F(3) * e2
    assert disc > 0
    sd_lo, _ = sqrt_interval(disc, 25)
    c1 = (e1 - sd_lo) / F(3)
    c2 = (e1 + sd_lo) / F(3)
    assert eval_poly3(cp, F(0)) < 0 < eval_poly3(cp, c1)
    assert eval_poly3(cp, c2) < 0 < eval_poly3(cp, e1 + F(1))
    r3 = bisect_root3(cp, F(0), c1, 160)
    r2 = bisect_root3(cp, c1, c2, 160)
    r1 = bisect_root3(cp, c2, e1 + F(1), 160)
    return (r1, r2, r3)


def certify_s2_2x2(W, digits=30):
    T = W[0][0] ** 2 + W[0][1] ** 2 + W[1][0] ** 2 + W[1][1] ** 2
    D0 = W[0][0] * W[1][1] - W[0][1] * W[1][0]
    assert D0 > 0
    p_lo, p_hi = sqrt_interval(T + F(2) * D0, digits)
    q_lo, q_hi = sqrt_interval(T - F(2) * D0, digits)
    s2_lo = F(2) * D0 / (p_hi + q_hi)
    s2_hi = F(2) * D0 / (p_lo + q_lo)
    s1_lo = (p_lo + q_lo) / F(2)
    s1_hi = (p_hi + q_hi) / F(2)
    return (T, D0, (s2_lo, s2_hi), (s1_lo, s1_hi))


def iv_mul(a, b):
    prods = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
    return (min(prods), max(prods))


def iv_add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def iv_sub(a, b):
    return (a[0] - b[1], a[1] - b[0])


def certify_svd_vector_3x3(M0, target_j_zero_based):
    # Exact-Q rigorous Davis-Kahan enclosure for (sig_j, u_j, v_j) of 3x3 rational matrix M0
    M0T = mat_T(M0)
    G = mat_mul(M0T, M0)
    assert check_sylvester_pd3(G)
    coeffs = charpoly3(G)
    lams = all_roots3(coeffs)
    lam_lo, lam_hi = lams[target_j_zero_based]
    lam_mid = (lam_lo + lam_hi) / F(2)
    sig_lo = sqrt_interval(lam_lo, 35)[0]
    sig_hi = sqrt_interval(lam_hi, 35)[1]
    sig_mid = (sig_lo + sig_hi) / F(2)

    gaps = []
    for idx in range(3):
        if idx != target_j_zero_based:
            o_lo, o_hi = lams[idx]
            if o_lo > lam_hi:
                gaps.append(o_lo - lam_hi)
            else:
                assert lam_lo > o_hi
                gaps.append(lam_lo - o_hi)
    gap_lb = min(gaps)
    assert gap_lb > 0

    A_shift = [[G[i][j] - (lam_mid if i == j else F(0)) for j in range(3)] for i in range(3)]
    def cross(r1, r2):
        return [
            r1[1] * r2[2] - r1[2] * r2[1],
            r1[2] * r2[0] - r1[0] * r2[2],
            r1[0] * r2[1] - r1[1] * r2[0],
        ]
    cands = [cross(A_shift[0], A_shift[1]), cross(A_shift[0], A_shift[2]), cross(A_shift[1], A_shift[2])]
    v_raw = max(cands, key=lambda v: dot(v, v))
    nv_lo, nv_hi = sqrt_interval(dot(v_raw, v_raw), 35)
    nv_mid = (nv_lo + nv_hi) / F(2)
    v_hat = [x / nv_mid for x in v_raw]
    Gv = mat_vec(G, v_hat)
    res_G_vec = [Gv[i] - lam_mid * v_hat[i] for i in range(3)]
    _, res_G_hi = sqrt_interval(dot(res_G_vec, res_G_vec), 35)

    Mv = mat_vec(M0, v_hat)
    u_hat = [x / sig_mid for x in Mv]
    nv_hat_lo, nv_hat_hi = sqrt_interval(dot(v_hat, v_hat), 35)
    nu_hat_lo, nu_hat_hi = sqrt_interval(dot(u_hat, u_hat), 35)
    eps_lam = (lam_hi - lam_lo) / F(2)

    sin_v_hi = (res_G_hi + eps_lam * nv_hat_hi) / (nv_hat_lo * gap_lb)
    dv_hi = max(abs(F(1) - nv_hat_lo), abs(F(1) - nv_hat_hi)) + F(2) * sin_v_hi

    m0_frob_sq = sum(M0[i][j] ** 2 for i in range(3) for j in range(3))
    _, m0_norm_hi = sqrt_interval(m0_frob_sq, 25)
    _, mv_norm_hi = sqrt_interval(dot(Mv, Mv), 35)
    dsig_hi = max(abs(sig_hi - sig_mid), abs(sig_mid - sig_lo))
    du_matched_hi = (m0_norm_hi * dv_hi) / sig_lo + mv_norm_hi * dsig_hi / (sig_lo * sig_mid)
    return {
        'sig': (sig_lo, sig_hi),
        'sig_mid': sig_mid,
        'dsig_hi': dsig_hi,
        'u_hat': u_hat,
        'v_hat': v_hat,
        'du_hi': du_matched_hi,
        'dv_hi': dv_hi,
        'nu_hi': nu_hat_hi,
        'nv_hi': nv_hat_hi,
        'm0_norm_hi': m0_norm_hi,
    }


def certify_curvature_symmetric_3x3(Q, L_int, target_j_zero_based):
    # For a = b = (L, 1, 1/L) with L = m^2 exact square
    m = int_isqrt(L_int)
    assert m * m == L_int
    sa = [F(m), F(1), F(1, m)]
    M0 = [[sa[i] * Q[i][j] * sa[j] for j in range(3)] for i in range(3)]
    info = certify_svd_vector_3x3(M0, target_j_zero_based)
    u_hat = info['u_hat']
    v_hat = info['v_hat']
    sig_mid = info['sig_mid']
    Ju = [u_hat[0], F(0), -u_hat[2]]
    Jv = [v_hat[0], F(0), -v_hat[2]]
    M0Jv = mat_vec(M0, Jv)
    K_hat = F(2) * (sig_mid * (dot(Ju, Ju) + dot(Jv, Jv)) - F(2) * dot(Ju, M0Jv))
    err_K = F(2) * (
        info['dsig_hi'] * F(2)
        + sig_mid * (F(1) + info['nu_hi']) * info['du_hi']
        + sig_mid * (F(1) + info['nv_hi']) * info['dv_hi']
        + F(2) * info['m0_norm_hi'] * (info['du_hi'] * info['nv_hi'] + info['dv_hi'])
    )
    K_lo, K_hi = K_hat - err_K, K_hat + err_K
    assert K_hi < 0
    lnL_lo, lnL_hi = log_interval_pos_int(L_int)
    fpp_lo = lnL_hi * lnL_hi * K_lo
    fpp_hi = lnL_lo * lnL_lo * K_hi
    assert fpp_hi < 0
    return {'K': (K_lo, K_hi), 'fpp': (fpp_lo, fpp_hi)}


def certify_fpp_general_3x3(Q, sa_vec, log_diag_intervals, target_j_zero_based):
    # Exact-Q enclosure for f_j''(1/2) = 2*(sig_0*(||X u||^2 + ||Y v||^2) - 2*<X u, M0 Y v>)
    # where X = Y = diag(log_diag_intervals) and M0 = diag(sa_vec) Q diag(sa_vec).
    M0 = [[sa_vec[i] * Q[i][j] * sa_vec[j] for j in range(3)] for i in range(3)]
    info = certify_svd_vector_3x3(M0, target_j_zero_based)
    u_hat = info['u_hat']
    v_hat = info['v_hat']
    sig_lo, sig_hi = info['sig']
    sig_mid = info['sig_mid']
    # Bound ||X||_op <= X_max
    X_max = max(max(abs(lo), abs(hi)) for (lo, hi) in log_diag_intervals)
    # Evaluate exact intervals for ||X u_hat||^2, ||X v_hat||^2, <X u_hat, M0 X v_hat>
    Xu_iv = [iv_mul(log_diag_intervals[i], (u_hat[i], u_hat[i])) for i in range(3)]
    Xv_iv = [iv_mul(log_diag_intervals[i], (v_hat[i], v_hat[i])) for i in range(3)]
    norm_Xu_sq = (F(0), F(0))
    norm_Xv_sq = (F(0), F(0))
    for i in range(3):
        norm_Xu_sq = iv_add(norm_Xu_sq, iv_mul(Xu_iv[i], Xu_iv[i]))
        norm_Xv_sq = iv_add(norm_Xv_sq, iv_mul(Xv_iv[i], Xv_iv[i]))
    cross_iv = (F(0), F(0))
    for i in range(3):
        for j in range(3):
            term = iv_mul(Xu_iv[i], iv_mul((M0[i][j], M0[i][j]), Xv_iv[j]))
            cross_iv = iv_add(cross_iv, term)
    base_iv = iv_sub(
        iv_mul((F(2) * sig_lo, F(2) * sig_hi), iv_add(norm_Xu_sq, norm_Xv_sq)),
        iv_mul((F(4), F(4)), cross_iv),
    )
    # Add rigorous perturbation error from replacing (u_true, v_true) by (u_hat, v_hat)
    # | ||X u||^2 - ||X u_hat||^2 | <= X_max^2 * (1 + nu_hi) * du_hi
    # | <X u, M0 X v> - <X u_hat, M0 X v_hat> | <= X_max^2 * m0_norm_hi * (du_hi * nv_hi + dv_hi)
    X2 = X_max * X_max
    err = (
        F(2) * sig_hi * X2 * ((F(1) + info['nu_hi']) * info['du_hi'] + (F(1) + info['nv_hi']) * info['dv_hi'])
        + F(4) * X2 * info['m0_norm_hi'] * (info['du_hi'] * info['nv_hi'] + info['dv_hi'])
    )
    return ((F(2) * sig_lo, F(2) * sig_hi), (base_iv[0] - err, base_iv[1] + err))


def ast_audit(path):
    src = pathlib.Path(path).read_text(encoding='utf-8')
    tree = ast.parse(src)
    float_lits = 0
    bad_imports = 0
    bad_calls = 0
    banned_mods = {'math', 'cmath', 'numpy', 'scipy', 'mpmath', 'decimal', 'random', 'statistics'}
    banned_funcs = {'float', 'complex'}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            float_lits += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split('.')[0] in banned_mods:
                    bad_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split('.')[0] in banned_mods:
                bad_imports += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in banned_funcs:
                bad_calls += 1
    return (float_lits, bad_imports, bad_calls)


def main():
    audit = ast_audit(__file__)
    assert audit == (0, 0, 0), f'AST audit failed: {audit}'
    out = {'ast_audit': list(audit)}

    # =========================================================================
    # W1: n=2, j=2 non-convexity AND non-log-convexity at t = 1/2, 3/4, 1
    # =========================================================================
    Q25 = [[F(24, 25), F(-7, 25)], [F(7, 25), F(24, 25)]]
    assert mat_is_orth(Q25)
    a_14 = [F(2), F(1)]
    b_14 = [F(2), F(4)]
    W1_half = hadamard_W(Q25, [x**2 for x in a_14], [x**2 for x in a_14], [x**2 for x in b_14], [x**2 for x in b_14])
    W1_34 = hadamard_W(Q25, [x**3 for x in a_14], a_14, [x**3 for x in b_14], b_14)
    W1_1 = hadamard_W(Q25, [x**4 for x in a_14], [F(1), F(1)], [x**4 for x in b_14], [F(1), F(1)])
    T_h, D_h, (s2_h_lo, s2_h_hi), _ = certify_s2_2x2(W1_half)
    T_34, D_34, (s2_34_lo, s2_34_hi), _ = certify_s2_2x2(W1_34)
    T_1, D_1, (s2_1_lo, s2_1_hi), _ = certify_s2_2x2(W1_1)
    assert s2_h_hi < s2_34_lo and s2_34_hi < s2_1_lo
    conv_gap_lo = s2_34_lo - (s2_h_hi + s2_1_hi) / F(2)
    conv_gap_hi = s2_34_hi - (s2_h_lo + s2_1_lo) / F(2)
    assert conv_gap_lo > 0
    assert s2_34_lo * s2_34_lo - s2_h_hi * s2_1_hi > 0
    out['W1'] = {
        'f2_half': fmt_dec(s2_h_lo, s2_h_hi, 12),
        'f2_34': fmt_dec(s2_34_lo, s2_34_hi, 12),
        'f2_1': fmt_dec(s2_1_lo, s2_1_hi, 12),
        'conv_gap': fmt_dec(conv_gap_lo, conv_gap_hi, 12),
        'T_half': str(T_h), 'D0_half': str(D_h),
        'T_34': str(T_34), 'D0_34': str(D_34),
        'T_1': str(T_1), 'D0_1': str(D_1),
    }

    # =========================================================================
    # W2: n=2, j=2 non-monotonicity outside [0, 1] at t = 2 vs t = 3
    # =========================================================================
    Q61 = [[F(11, 61), F(-60, 61)], [F(60, 61), F(11, 61)]]
    assert mat_is_orth(Q61)
    a2 = [F(16), F(1)]
    b2 = [F(8), F(32)]
    W2_2 = hadamard_W(Q61, [x**2 for x in a2], [F(1)/x for x in a2], [x**2 for x in b2], [F(1)/x for x in b2])
    W2_3 = hadamard_W(Q61, [x**3 for x in a2], [F(1)/(x**2) for x in a2], [x**3 for x in b2], [F(1)/(x**2) for x in b2])
    _, _, (s2_2_lo, s2_2_hi), _ = certify_s2_2x2(W2_2)
    _, _, (s2_3_lo, s2_3_hi), _ = certify_s2_2x2(W2_3)
    assert s2_3_hi < s2_2_lo
    out['W2'] = {
        'f2_t2': fmt_dec(s2_2_lo, s2_2_hi, 12),
        'f2_t3': fmt_dec(s2_3_lo, s2_3_hi, 12),
        'ratio': fmt_dec(s2_3_lo / s2_2_hi, s2_3_hi / s2_2_lo, 12),
    }

    # =========================================================================
    # W3: n=3, j=2, 2-compound (s1*s2) failure at t=3/4 AND (s1*s2)''(1/2) < 0
    # =========================================================================
    Q_half = [
        [F(2, 3), F(1, 3), F(2, 3)],
        [F(1, 3), F(2, 3), F(-2, 3)],
        [F(-2, 3), F(2, 3), F(1, 3)],
    ]
    assert mat_is_orth(Q_half)
    a3_14 = [F(3), F(1), F(1, 4)]
    W3_h = hadamard_W(Q_half, [x**2 for x in a3_14], [x**2 for x in a3_14], [x**2 for x in a3_14], [x**2 for x in a3_14])
    W3_34 = hadamard_W(Q_half, [x**3 for x in a3_14], a3_14, [x**3 for x in a3_14], a3_14)
    G3_h = mat_mul(mat_T(W3_h), W3_h)
    G3_34 = mat_mul(mat_T(W3_34), W3_34)
    assert check_sylvester_pd3(G3_h) and check_sylvester_pd3(G3_34)
    cp3_h = charpoly3(G3_h)
    cp3_34 = charpoly3(G3_34)
    (h1, h2, h3) = all_roots3(cp3_h)
    (t1, t2, t3) = all_roots3(cp3_34)
    assert t2[1] < h2[0]
    s2h_lo, s2h_hi = sqrt_interval(h2[0], 30)[0], sqrt_interval(h2[1], 30)[1]
    s2t_lo, s2t_hi = sqrt_interval(t2[0], 30)[0], sqrt_interval(t2[1], 30)[1]
    c2h_lo, c2h_hi = cp3_h[2] / h3[1], cp3_h[2] / h3[0]
    c2t_lo, c2t_hi = cp3_34[2] / t3[1], cp3_34[2] / t3[0]
    assert c2t_hi < c2h_lo
    cs2h_lo, cs2h_hi = sqrt_interval(c2h_lo, 30)[0], sqrt_interval(c2h_hi, 30)[1]
    cs2t_lo, cs2t_hi = sqrt_interval(c2t_lo, 30)[0], sqrt_interval(c2t_hi, 30)[1]

    # Exact-Q certification of W3 2-compound midpoint curvature (s1*s2)''(1/2) < 0
    ln81 = log_interval_pos_int(81)
    ln256 = log_interval_pos_int(256)
    log_a3 = [ln81, (F(0), F(0)), (-ln256[1], -ln256[0])]
    sa3 = [F(9), F(1), F(1, 16)]
    f1_iv, f1_pp_iv = certify_fpp_general_3x3(Q_half, sa3, log_a3, target_j_zero_based=0)
    f2_iv, f2_pp_iv = certify_fpp_general_3x3(Q_half, sa3, log_a3, target_j_zero_based=1)
    pi2_pp_iv = iv_add(iv_mul(f1_pp_iv, f2_iv), iv_mul(f1_iv, f2_pp_iv))
    assert pi2_pp_iv[1] < 0

    out['W3'] = {
        's2_half': fmt_dec(s2h_lo, s2h_hi, 12),
        's2_34': fmt_dec(s2t_lo, s2t_hi, 12),
        's2_ratio': fmt_dec(s2t_lo / s2h_hi, s2t_hi / s2h_lo, 12),
        's1s2_half': fmt_dec(cs2h_lo, cs2h_hi, 12),
        's1s2_34': fmt_dec(cs2t_lo, cs2t_hi, 12),
        's1s2_ratio': fmt_dec(cs2t_lo / cs2h_hi, cs2t_hi / cs2h_lo, 12),
        'pi2_pp_half': fmt_dec(pi2_pp_iv[0], pi2_pp_iv[1], 9),
    }

    # =========================================================================
    # W4: n=3, j=3 inner-regime failure at t = 5/8
    # =========================================================================
    Q_rat = [
        [F(16, 25), F(12, 25), F(15, 25)],
        [F(12, 25), F(9, 25), F(-20, 25)],
        [F(15, 25), F(-20, 25), F(0)],
    ]
    assert mat_is_orth(Q_rat)
    a4_18 = [F(2), F(1), F(1, 2)]
    W4_h = hadamard_W(Q_rat, [x**4 for x in a4_18], [x**4 for x in a4_18], [x**4 for x in a4_18], [x**4 for x in a4_18])
    W4_58 = hadamard_W(Q_rat, [x**5 for x in a4_18], [x**3 for x in a4_18], [x**5 for x in a4_18], [x**3 for x in a4_18])
    G4_h = mat_mul(mat_T(W4_h), W4_h)
    G4_58 = mat_mul(mat_T(W4_58), W4_58)
    assert check_sylvester_pd3(G4_h) and check_sylvester_pd3(G4_58)
    cp4_h = charpoly3(G4_h)
    cp4_58 = charpoly3(G4_58)
    (_, _, h43) = all_roots3(cp4_h)
    (_, _, t43) = all_roots3(cp4_58)
    assert t43[1] < h43[0]
    s3h_lo, s3h_hi = sqrt_interval(h43[0], 30)[0], sqrt_interval(h43[1], 30)[1]
    s3t_lo, s3t_hi = sqrt_interval(t43[0], 30)[0], sqrt_interval(t43[1], 30)[1]
    out['W4'] = {
        's3_half': fmt_dec(s3h_lo, s3h_hi, 12),
        's3_58': fmt_dec(s3t_lo, s3t_hi, 12),
        's3_ratio': fmt_dec(s3t_lo / s3h_hi, s3t_hi / s3h_lo, 12),
    }

    # =========================================================================
    # W5a & W5b: Strict local maxima at t = 1/2 (f_2''(1/2) < 0 and f_3''(1/2) < 0)
    # =========================================================================
    w5a = certify_curvature_symmetric_3x3(Q_half, 25, target_j_zero_based=1)
    w5b = certify_curvature_symmetric_3x3(Q_rat, 64, target_j_zero_based=2)
    out['W5a'] = {
        'K_alg': fmt_dec(w5a['K'][0], w5a['K'][1], 12),
        'f2_pp_half': fmt_dec(w5a['fpp'][0], w5a['fpp'][1], 12),
    }
    out['W5b'] = {
        'K_alg': fmt_dec(w5b['K'][0], w5b['K'][1], 12),
        'f3_pp_half': fmt_dec(w5b['fpp'][0], w5b['fpp'][1], 12),
    }

    # =========================================================================
    # W6: n=3 failure of log-convexity for f_1(t) = ||M(t)||_op on (0, 1)
    # R = 4096, a = (1, R^2, 0), b = (R, R^3, 0), t0 = 3/4, H = [[2, 1], [-2, 2]]
    # For r in {3/4, 1, 4/3}: u = (64*r + 1/r)/65, v = (64^3*r^3 + 1/r^3)/(64^3 + 1)
    # g(r) = d * f_1(t0 + log_R r) = (sqrt(16*u^2 + (2u + v)^2) + |2u - v|) / 2
    # =========================================================================
    def certify_g(r):
        u = (F(64) * r + F(1) / r) / F(65)
        v = (F(64 ** 3) * (r ** 3) + F(1) / (r ** 3)) / F(64 ** 3 + 1)
        rad = F(16) * u * u + (F(2) * u + v) ** 2
        s_lo, s_hi = sqrt_interval(rad, 30)
        av = abs(F(2) * u - v)
        return ((s_lo + av) / F(2), (s_hi + av) / F(2))

    g_m = certify_g(F(3, 4))
    g_0 = certify_g(F(1, 1))
    g_p = certify_g(F(4, 3))
    assert g_0 == (F(3), F(3))
    prod_iv = iv_mul(g_m, g_p)
    assert prod_iv[1] < F(9)
    out['W6'] = {
        'g_minus': fmt_dec(g_m[0], g_m[1], 12),
        'g_mid': '3.000000000000',
        'g_plus': fmt_dec(g_p[0], g_p[1], 12),
        'prod': fmt_dec(prod_iv[0], prod_iv[1], 12),
    }

    cpath = pathlib.Path(__file__).resolve().parent / 'constants.json'
    cpath.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=2))
    print('ZERO_FLOAT_ALL_PASS')


if __name__ == '__main__':
    main()
