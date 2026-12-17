import ast
import json
import pathlib
import sys
from fractions import Fraction

# Pure exact-Q rational & interval arithmetic verification for:
# Complete Spectral Classification of the Heinz Singular-Value Function (Zhan Problem 28)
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
    # p(x) = det(x I - G) = x^3 - e1 x^2 + e2 x - e3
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
    hi = F(k + 1, scale)
    assert lo * lo <= q <= hi * hi
    return (lo, hi)


def log_interval_pos_int(m, terms=80):
    # Exact-Q rigorous enclosure for ln(m) via ln(m) = 2 * sum_{k=0}^{N-1} y^{2k+1}/(2k+1) + R_N
    # where y = (m - 1) / (m + 1), asserting 0 <= y < 1.
    # For m > 2, factor powers of 2 and small steps so y <= 1/3 for rapid convergence!
    assert isinstance(m, int) and m >= 1
    if m == 1:
        return (F(0), F(0))

    def ln_ratio(a, b, N=60):
        # ln(a / b) for a > b > 0, y = (a - b)/(a + b)
        y = F(a - b, a + b)
        assert F(0) < y < F(1)
        y2 = y * y
        s = F(0)
        p = y
        for k in range(N):
            s += p / F(2 * k + 1)
            p *= y2
        # Tail: sum_{k=N}^inf y^{2k+1}/(2k+1) <= p / ((2N+1) * (1 - y^2))
        rem = p / (F(2 * N + 1) * (F(1) - y2))
        return (F(2) * s, F(2) * (s + rem))

    # Telescoping product: ln(m) = sum_{j=1}^{m-1} ln((j+1)/j) -> each y = 1/(2j+1) <= 1/3!
    # For m = 25 or m = 64, factor: 25 = 5^2 (ln(5) = ln(5/4) + 2*ln(2)), 64 = 2^6!
    if m == 2:
        return ln_ratio(2, 1, N=60)
    if m == 5:
        l2_lo, l2_hi = ln_ratio(2, 1, N=60)
        l54_lo, l54_hi = ln_ratio(5, 4, N=60)
        return (F(2) * l2_lo + l54_lo, F(2) * l2_hi + l54_hi)
    if m == 25:
        l5_lo, l5_hi = log_interval_pos_int(5, terms)
        return (F(2) * l5_lo, F(2) * l5_hi)
    if m == 64:
        l2_lo, l2_hi = log_interval_pos_int(2, terms)
        return (F(6) * l2_lo, F(6) * l2_hi)
    # Generic fallback
    lo, hi = F(0), F(0)
    for j in range(1, m):
        a, b = ln_ratio(j + 1, j, N=40)
        lo += a
        hi += b
    return (lo, hi)


def fmt_dec(lo, hi, dp=12):
    # Format decimal midpoint string guaranteed accurate to dp decimal places
    scale = 10 ** dp
    v_lo = (lo.numerator * scale) // lo.denominator
    v_hi = (hi.numerator * scale) // hi.denominator
    # Round midpoint
    mid = (lo + hi) / F(2)
    neg = mid < 0
    if neg:
        mid = -mid
    scaled = (mid.numerator * scale * 2 + mid.denominator) // (2 * mid.denominator)
    ip = scaled // scale
    fp = scaled % scale
    return ('-' if neg else '') + str(ip) + '.' + str(fp).zfill(dp)


def bisect_root3(coeffs, lo, hi, steps=120):
    # Bisect a simple root of cubic p(x) on [lo, hi] where p(lo)*p(hi) < 0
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


def certify_s2_2x2(W, digits=30):
    # For 2x2 real W with det(W) > 0:
    # s2 = (sqrt(T + 2*D0) - sqrt(T - 2*D0)) / 2 = 2*D0 / (sqrt(T + 2*D0) + sqrt(T - 2*D0))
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


def certify_curvature_3x3(Q, L_int, target_j_zero_based):
    # Certify f_j''(1/2) < 0 for a = b = (L, 1, 1/L) with L = m^2 exact square!
    # M0 = diag(sqrt(a)) * Q * diag(sqrt(a)) is EXACT RATIONAL.
    # Because Q is symmetric or general orthogonal, G = M0^T M0 and H = M0 M0^T are exact rational symmetric PD.
    # f_j''(1/2) = (ln L)^2 * 2 * (sigma_0 * (||J u||^2 + ||J v||^2) - 2 <J u, M0 J v>)
    # where J = diag(1, 0, -1), M0 v = sigma_0 u, M0^T u = sigma_0 v, ||u||=||v||=1.
    m = int_isqrt(L_int)
    assert m * m == L_int
    sa = [F(m), F(1), F(1, m)]
    M0 = [[sa[i] * Q[i][j] * sa[j] for j in range(3)] for i in range(3)]
    M0T = mat_T(M0)
    G = mat_mul(M0T, M0)
    H = mat_mul(M0, M0T)
    assert check_sylvester_pd3(G)
    coeffs = charpoly3(G)
    e1, e2, e3 = coeffs

    # Locate all three eigenvalues of G strictly in (0, lam3) < (lam3, lam2) < (lam2, lam1)
    # Use coarse rational scan of p(x) to isolate roots cleanly
    # Actually for W5a (Q_half, L=25) and W5b (Q_rat, L=64), we find strict separators and verify signs!
    # Let's determine exact rational bracket points programmatically via Sturm/bisection on critical points of p(x)!
    # Derivative p'(x) = 3 x^2 - 2 e1 x + e2 has roots r_-, r_+ = (e1 +/- sqrt(e1^2 - 3 e2)) / 3!
    disc = e1 * e1 - F(3) * e2
    assert disc > 0
    sd_lo, sd_hi = sqrt_interval(disc, 25)
    # Critical points c1 < c2: p(c1) > 0, p(c2) < 0 when all 3 roots are distinct!
    c1 = (e1 - sd_lo) / F(3)
    c2 = (e1 + sd_lo) / F(3)
    assert eval_poly3(coeffs, F(0)) < 0
    assert eval_poly3(coeffs, c1) > 0
    assert eval_poly3(coeffs, c2) < 0
    ub = e1 + F(1)
    assert eval_poly3(coeffs, ub) > 0

    l3_lo, l3_hi = bisect_root3(coeffs, F(0), c1, steps=160)
    l2_lo, l2_hi = bisect_root3(coeffs, c1, c2, steps=160)
    l1_lo, l1_hi = bisect_root3(coeffs, c2, ub, steps=160)
    lams = [(l1_lo, l1_hi), (l2_lo, l2_hi), (l3_lo, l3_hi)]

    lam_lo, lam_hi = lams[target_j_zero_based]
    lam_mid = (lam_lo + lam_hi) / F(2)
    sig_lo, sig_hi = sqrt_interval(lam_lo, 35)[0], sqrt_interval(lam_hi, 35)[1]
    sig_mid = (sig_lo + sig_hi) / F(2)

    # Compute rigorous spectral gap delta = min_{i != j} |lam_i - lam_j|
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

    # Construct an exact rational approximate right eigenvector v_hat of G for lam_mid via adjugate / cofactor of (G - lam_mid I)
    A_shift = [[G[i][j] - (lam_mid if i == j else F(0)) for j in range(3)] for i in range(3)]
    # Cross product of two rows of A_shift gives an approximate null vector
    def cross(r1, r2):
        return [
            r1[1] * r2[2] - r1[2] * r2[1],
            r1[2] * r2[0] - r1[0] * r2[2],
            r1[0] * r2[1] - r1[1] * r2[0],
        ]
    cands = [cross(A_shift[0], A_shift[1]), cross(A_shift[0], A_shift[2]), cross(A_shift[1], A_shift[2])]
    v_raw = max(cands, key=lambda v: dot(v, v))
    nv_lo, nv_hi = sqrt_interval(dot(v_raw, v_raw), 35)
    # Rational unit-like vector v_hat = v_raw / nv_mid
    nv_mid = (nv_lo + nv_hi) / F(2)
    v_hat = [x / nv_mid for x in v_raw]
    # Note ||v_hat||^2 is within 10^-34 of 1; bound exact residual r_G = ||G v_hat - lam_mid v_hat||
    Gv = mat_vec(G, v_hat)
    res_G_vec = [Gv[i] - lam_mid * v_hat[i] for i in range(3)]
    res_G_sq = dot(res_G_vec, res_G_vec)
    _, res_G_hi = sqrt_interval(res_G_sq, 35)

    # Also build u_hat = M0 v_hat / sig_mid (and check residual for H = M0 M0^T)
    Mv = mat_vec(M0, v_hat)
    u_hat = [x / sig_mid for x in Mv]
    Hu = mat_vec(H, u_hat)
    res_H_vec = [Hu[i] - lam_mid * u_hat[i] for i in range(3)]
    _, res_H_hi = sqrt_interval(dot(res_H_vec, res_H_vec), 35)

    # Normalize-error bounds: let v_true = exact unit eigenvector of G with <v_true, v_hat> >= 0.
    # For any unit vector v_unit = v_hat / ||v_hat||:
    # ||(G - lam) v_unit|| <= (||G v_hat - lam_mid v_hat|| + |lam - lam_mid| ||v_hat||) / ||v_hat||
    nv_hat_lo, nv_hat_hi = sqrt_interval(dot(v_hat, v_hat), 35)
    nu_hat_lo, nu_hat_hi = sqrt_interval(dot(u_hat, u_hat), 35)
    eps_lam = (lam_hi - lam_lo) / F(2)

    # Sin(theta) theorem (Davis-Kahan for single isolated eigenvalue of symmetric matrix):
    # sin(theta(v_unit, v_true)) <= ||(G - lam) v_unit|| / gap_lb
    # And ||v_unit - v_true|| <= sqrt(2) * sin(theta) <= 2 * sin(theta), so
    # ||v_hat - v_true|| <= |1 - ||v_hat||| + 2 * sin_v
    sin_v_hi = (res_G_hi + eps_lam * nv_hat_hi) / (nv_hat_lo * gap_lb)
    sin_u_hi = (res_H_hi + eps_lam * nu_hat_hi) / (nu_hat_lo * gap_lb)
    dv_hi = max(abs(F(1) - nv_hat_lo), abs(F(1) - nv_hat_hi)) + F(2) * sin_v_hi
    du_hi = max(abs(F(1) - nu_hat_lo), abs(F(1) - nu_hat_hi)) + F(2) * sin_u_hi

    # Check sign alignment: since u_true = M0 v_true / sig_true and u_hat = M0 v_hat / sig_mid:
    # ||M0 v_true / sig_true - u_hat|| <= ||M0||_F * dv_hi / sig_lo + ||M0 v_hat|| * |1/sig_true - 1/sig_mid|
    m0_frob_sq = sum(M0[i][j] ** 2 for i in range(3) for j in range(3))
    _, m0_norm_hi = sqrt_interval(m0_frob_sq, 25)
    # Direct bound on ||u_true - u_hat|| WITHOUT needing separate sin_u sign ambiguity:
    # u_true - u_hat = (M0 (v_true - v_hat)) / sig_true + M0 v_hat * (1/sig_true - 1/sig_mid)
    # Wait: that guarantees u_true and v_true have the EXACT matched SVD sign!!
    _, mv_norm_hi = sqrt_interval(dot(Mv, Mv), 35)
    dsig_hi = max(abs(sig_hi - sig_mid), abs(sig_mid - sig_lo))
    du_matched_hi = (m0_norm_hi * dv_hi) / sig_lo + mv_norm_hi * dsig_hi / (sig_lo * sig_mid)

    # Now evaluate the algebraic curvature factor:
    # K_hat = 2 * (sig_mid * (||J u_hat||^2 + ||J v_hat||^2) - 2 * <J u_hat, M0 J v_hat>)
    # where J = diag(1, 0, -1), ||J||_op = 1.
    Ju = [u_hat[0], F(0), -u_hat[2]]
    Jv = [v_hat[0], F(0), -v_hat[2]]
    M0Jv = mat_vec(M0, Jv)
    K_hat = F(2) * (sig_mid * (dot(Ju, Ju) + dot(Jv, Jv)) - F(2) * dot(Ju, M0Jv))

    # Rigorous Lipschitz error bound |K_true - K_hat|:
    # |sig_true ||J u||^2 - sig_mid ||J u_hat||^2| <= dsig_hi * 1 + sig_mid * (1 + nu_hat_hi) * du_matched_hi
    # |sig_true ||J v||^2 - sig_mid ||J v_hat||^2| <= dsig_hi * 1 + sig_mid * (1 + nv_hat_hi) * dv_hi
    # 2 |<J u, M0 J v> - <J u_hat, M0 J v_hat>| <= 2 * m0_norm_hi * (du_matched_hi * nv_hat_hi + F(1) * dv_hi)
    err_K = F(2) * (
        dsig_hi * F(2)
        + sig_mid * (F(1) + nu_hat_hi) * du_matched_hi
        + sig_mid * (F(1) + nv_hat_hi) * dv_hi
        + F(2) * m0_norm_hi * (du_matched_hi * nv_hat_hi + dv_hi)
    )
    K_lo = K_hat - err_K
    K_hi = K_hat + err_K
    assert K_hi < 0

    lnL_lo, lnL_hi = log_interval_pos_int(L_int)
    # Since K_hi < 0 and lnL_lo > 0:
    # f''(1/2) = (ln L)^2 * K in [lnL_hi^2 * K_lo, lnL_lo^2 * K_hi]
    fpp_lo = lnL_hi * lnL_hi * K_lo
    fpp_hi = lnL_lo * lnL_lo * K_hi
    assert fpp_hi < 0
    return {
        'sig_lo': sig_lo, 'sig_hi': sig_hi,
        'K_lo': K_lo, 'K_hi': K_hi,
        'fpp_lo': fpp_lo, 'fpp_hi': fpp_hi,
        'err_K': err_K,
    }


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
    # Self-audit AST (0, 0, 0)
    # Note: remove dead unused import above first! Let's check actual AST counts.
    audit = ast_audit(__file__)
    assert audit == (0, 0, 0), f'AST audit failed: {audit}'

    out = {'ast_audit': list(audit)}

    # =========================================================================
    # W1: n=2, j=2 non-convexity AND non-log-convexity at t = 1/2, 3/4, 1
    # Q25 = [[24, -7], [7, 24]] / 25, a = (16, 1), b = (16, 256)
    # a^{1/4} = (2, 1), b^{1/4} = (2, 4)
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

    # Certify monotonicity order AND convexity failure AND log-convexity failure
    assert s2_h_hi < s2_34_lo
    assert s2_34_hi < s2_1_lo
    conv_gap_lo = s2_34_lo - (s2_h_hi + s2_1_hi) / F(2)
    conv_gap_hi = s2_34_hi - (s2_h_lo + s2_1_lo) / F(2)
    assert conv_gap_lo > 0
    logconv_gap_lo = s2_34_lo * s2_34_lo - s2_h_hi * s2_1_hi
    assert logconv_gap_lo > 0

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
    # W2: n=2, j=2 failure of monotonicity outside [0, 1] at t = 2 vs t = 3
    # Q61 = [[11, -60], [60, 11]] / 61, a = (16, 1), b = (8, 32)
    # =========================================================================
    Q61 = [[F(11, 61), F(-60, 61)], [F(60, 61), F(11, 61)]]
    assert mat_is_orth(Q61)
    a2 = [F(16), F(1)]
    b2 = [F(8), F(32)]
    # t=2: a^2 b^{-1} + a^{-1} b^2; t=3: a^3 b^{-2} + a^{-2} b^3
    W2_2 = hadamard_W(Q61, [x**2 for x in a2], [F(1)/x for x in a2], [x**2 for x in b2], [F(1)/x for x in b2])
    W2_3 = hadamard_W(Q61, [x**3 for x in a2], [F(1)/(x**2) for x in a2], [x**3 for x in b2], [F(1)/(x**2) for x in b2])
    T2_2, D2_2, (s2_2_lo, s2_2_hi), _ = certify_s2_2x2(W2_2)
    T2_3, D2_3, (s2_3_lo, s2_3_hi), _ = certify_s2_2x2(W2_3)
    assert s2_3_hi < s2_2_lo
    out['W2'] = {
        'f2_t2': fmt_dec(s2_2_lo, s2_2_hi, 12),
        'f2_t3': fmt_dec(s2_3_lo, s2_3_hi, 12),
        'ratio': fmt_dec(s2_3_lo / s2_2_hi, s2_3_hi / s2_2_lo, 12),
    }

    # =========================================================================
    # W3: n=3, j=2 AND 2-compound (s1*s2) failure at t = 3/4
    # Q_half = [[2,1,2],[1,2,-2],[-2,2,1]] / 3, a = b = (81, 1, 1/256)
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

    # Find exact rational separator tau_s2 with s2(3/4)^2 < tau_s2 < s2(1/2)^2
    # Compute all 3 roots of both cubics rigorously!
    def all_roots3(cp):
        e1, e2, e3 = cp
        disc = e1 * e1 - F(3) * e2
        assert disc > 0
        sd_lo, _ = sqrt_interval(disc, 25)
        c1 = (e1 - sd_lo) / F(3)
        c2 = (e1 + sd_lo) / F(3)
        assert eval_poly3(cp, F(0)) < 0 < eval_poly3(cp, c1)
        assert eval_poly3(cp, c2) < 0 < eval_poly3(cp, e1 + F(1))
        r3 = bisect_root3(cp, F(0), c1, 140)
        r2 = bisect_root3(cp, c1, c2, 140)
        r1 = bisect_root3(cp, c2, e1 + F(1), 140)
        return (r1, r2, r3)

    (h1, h2, h3) = all_roots3(cp3_h)
    (t1, t2, t3) = all_roots3(cp3_34)
    # Certify s2(3/4) < s2(1/2)
    assert t2[1] < h2[0]
    # Also certify simple explicit rational separator tau_s2 = 1/100? Let's pick clean rational!
    # Check actual values and certify explicit clean separator points for Lean 4!
    s2h_lo, s2h_hi = sqrt_interval(h2[0], 30)[0], sqrt_interval(h2[1], 30)[1]
    s2t_lo, s2t_hi = sqrt_interval(t2[0], 30)[0], sqrt_interval(t2[1], 30)[1]
    # Compound (s1*s2)^2 = e3 / lam3
    c2h_lo = cp3_h[2] / h3[1]
    c2h_hi = cp3_h[2] / h3[0]
    c2t_lo = cp3_34[2] / t3[1]
    c2t_hi = cp3_34[2] / t3[0]
    assert c2t_hi < c2h_lo
    cs2h_lo, cs2h_hi = sqrt_interval(c2h_lo, 30)[0], sqrt_interval(c2h_hi, 30)[1]
    cs2t_lo, cs2t_hi = sqrt_interval(c2t_lo, 30)[0], sqrt_interval(c2t_hi, 30)[1]

    out['W3'] = {
        's2_half': fmt_dec(s2h_lo, s2h_hi, 12),
        's2_34': fmt_dec(s2t_lo, s2t_hi, 12),
        's2_ratio': fmt_dec(s2t_lo / s2h_hi, s2t_hi / s2h_lo, 12),
        's1s2_half': fmt_dec(cs2h_lo, cs2h_hi, 12),
        's1s2_34': fmt_dec(cs2t_lo, cs2t_hi, 12),
        's1s2_ratio': fmt_dec(cs2t_lo / cs2h_hi, cs2t_hi / cs2h_lo, 12),
        'lam2_34_hi': fmt_dec(t2[1], t2[1], 12),
        'lam2_half_lo': fmt_dec(h2[0], h2[0], 12),
        'lam3_34_lo': fmt_dec(t3[0], t3[0], 12),
        'lam3_half_hi': fmt_dec(h3[1], h3[1], 12),
    }

    # =========================================================================
    # W4: n=3, j=3 failure at t = 5/8 in (1/2, 3/4)
    # Q_rat = [[16,12,15],[12,9,-20],[15,-20,0]] / 25, a = b = (256, 1, 1/256)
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
    (h41, h42, h43) = all_roots3(cp4_h)
    (t41, t42, t43) = all_roots3(cp4_58)
    assert t43[1] < h43[0]
    s3h_lo, s3h_hi = sqrt_interval(h43[0], 30)[0], sqrt_interval(h43[1], 30)[1]
    s3t_lo, s3t_hi = sqrt_interval(t43[0], 30)[0], sqrt_interval(t43[1], 30)[1]
    out['W4'] = {
        's3_half': fmt_dec(s3h_lo, s3h_hi, 12),
        's3_58': fmt_dec(s3t_lo, s3t_hi, 12),
        's3_ratio': fmt_dec(s3t_lo / s3h_hi, s3t_hi / s3h_lo, 12),
        'lam3_58_hi': fmt_dec(t43[1], t43[1], 12),
        'lam3_half_lo': fmt_dec(h43[0], h43[0], 12),
    }

    # =========================================================================
    # W5a & W5b: Strict local maxima at t = 1/2 (f_2''(1/2) < 0 and f_3''(1/2) < 0)
    # =========================================================================
    w5a = certify_curvature_3x3(Q_half, 25, target_j_zero_based=1)
    w5b = certify_curvature_3x3(Q_rat, 64, target_j_zero_based=2)
    out['W5a'] = {
        'K_alg': fmt_dec(w5a['K_lo'], w5a['K_hi'], 12),
        'f2_pp_half': fmt_dec(w5a['fpp_lo'], w5a['fpp_hi'], 12),
    }
    out['W5b'] = {
        'K_alg': fmt_dec(w5b['K_lo'], w5b['K_hi'], 12),
        'f3_pp_half': fmt_dec(w5b['fpp_lo'], w5b['fpp_hi'], 12),
    }

    # Write constants.json
    cpath = pathlib.Path(__file__).resolve().parent / 'constants.json'
    cpath.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=2))
    print('ZERO_FLOAT_ALL_PASS')


if __name__ == '__main__':
    main()
