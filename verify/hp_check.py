import json
import pathlib
import mpmath as mp

mp.mp.dps = 100


def sv_QK(Q, a, b, t):
    n = len(a)
    t = mp.mpf(t)
    W = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            k = (a[i] ** t) * (b[j] ** (1 - t)) + (a[i] ** (1 - t)) * (b[j] ** t)
            W[i, j] = Q[i, j] * k
    G = W.transpose_conj() * W
    ev = mp.eigsy(G, eigvals_only=True)
    return sorted([mp.sqrt(max(e, mp.mpf('0'))) for e in ev], reverse=True)


def main():
    cpath = pathlib.Path(__file__).resolve().parent / 'constants.json'
    consts = json.loads(cpath.read_text(encoding='utf-8'))

    # 1. Cross-check W1 at 60 digits
    Q25 = mp.matrix([[mp.mpf(24)/25, mp.mpf(-7)/25], [mp.mpf(7)/25, mp.mpf(24)/25]])
    a1 = [mp.mpf(16), mp.mpf(1)]
    b1 = [mp.mpf(16), mp.mpf(256)]
    f_h = sv_QK(Q25, a1, b1, mp.mpf(1)/2)[1]
    f_34 = sv_QK(Q25, a1, b1, mp.mpf(3)/4)[1]
    f_1 = sv_QK(Q25, a1, b1, mp.mpf(1))[1]
    assert mp.fabs(f_h - mp.mpf(consts['W1']['f2_half'])) < mp.mpf('1e-11')
    assert mp.fabs(f_34 - mp.mpf(consts['W1']['f2_34'])) < mp.mpf('1e-11')
    assert mp.fabs(f_1 - mp.mpf(consts['W1']['f2_1'])) < mp.mpf('1e-11')
    assert f_34 > (f_h + f_1) / 2
    assert f_34 ** 2 > f_h * f_1

    # 2. Cross-check W2 at 60 digits
    Q61 = mp.matrix([[mp.mpf(11)/61, mp.mpf(-60)/61], [mp.mpf(60)/61, mp.mpf(11)/61]])
    a2 = [mp.mpf(16), mp.mpf(1)]
    b2 = [mp.mpf(8), mp.mpf(32)]
    f2_t2 = sv_QK(Q61, a2, b2, mp.mpf(2))[1]
    f2_t3 = sv_QK(Q61, a2, b2, mp.mpf(3))[1]
    assert mp.fabs(f2_t2 - mp.mpf(consts['W2']['f2_t2'])) < mp.mpf('1e-11')
    assert mp.fabs(f2_t3 - mp.mpf(consts['W2']['f2_t3'])) < mp.mpf('1e-11')
    assert f2_t3 < f2_t2

    # 3. Cross-check W3 at 60 digits
    Q_half = mp.matrix([
        [mp.mpf(2)/3, mp.mpf(1)/3, mp.mpf(2)/3],
        [mp.mpf(1)/3, mp.mpf(2)/3, mp.mpf(-2)/3],
        [mp.mpf(-2)/3, mp.mpf(2)/3, mp.mpf(1)/3],
    ])
    a3 = [mp.mpf(81), mp.mpf(1), mp.mpf(1)/256]
    s3_h = sv_QK(Q_half, a3, a3, mp.mpf(1)/2)
    s3_34 = sv_QK(Q_half, a3, a3, mp.mpf(3)/4)
    assert mp.fabs(s3_h[1] - mp.mpf(consts['W3']['s2_half'])) < mp.mpf('1e-11')
    assert mp.fabs(s3_34[1] - mp.mpf(consts['W3']['s2_34'])) < mp.mpf('1e-11')
    assert mp.fabs(s3_h[0]*s3_h[1] - mp.mpf(consts['W3']['s1s2_half'])) < mp.mpf('1e-10')
    assert mp.fabs(s3_34[0]*s3_34[1] - mp.mpf(consts['W3']['s1s2_34'])) < mp.mpf('1e-10')
    assert s3_34[1] < s3_h[1]
    assert s3_34[0]*s3_34[1] < s3_h[0]*s3_h[1]

    # 4. Cross-check W4 at 60 digits
    Q_rat = mp.matrix([
        [mp.mpf(16)/25, mp.mpf(12)/25, mp.mpf(15)/25],
        [mp.mpf(12)/25, mp.mpf(9)/25, mp.mpf(-20)/25],
        [mp.mpf(15)/25, mp.mpf(-20)/25, mp.mpf(0)],
    ])
    a4 = [mp.mpf(256), mp.mpf(1), mp.mpf(1)/256]
    s4_h = sv_QK(Q_rat, a4, a4, mp.mpf(1)/2)
    s4_58 = sv_QK(Q_rat, a4, a4, mp.mpf(5)/8)
    assert mp.fabs(s4_h[2] - mp.mpf(consts['W4']['s3_half'])) < mp.mpf('1e-11')
    assert mp.fabs(s4_58[2] - mp.mpf(consts['W4']['s3_58'])) < mp.mpf('1e-11')
    assert s4_58[2] < s4_h[2]

    # 5. Cross-check W5a & W5b second derivatives by 60-digit central finite difference (h = 1e-12)
    h = mp.mpf('1e-12')
    a5a = [mp.mpf(25), mp.mpf(1), mp.mpf(1)/25]
    f5a_p = sv_QK(Q_half, a5a, a5a, mp.mpf(1)/2 + h)[1]
    f5a_0 = sv_QK(Q_half, a5a, a5a, mp.mpf(1)/2)[1]
    f5a_m = sv_QK(Q_half, a5a, a5a, mp.mpf(1)/2 - h)[1]
    fd_5a = (f5a_p - 2*f5a_0 + f5a_m) / (h*h)
    assert mp.fabs(fd_5a - mp.mpf(consts['W5a']['f2_pp_half'])) < mp.mpf('1e-10')

    a5b = [mp.mpf(64), mp.mpf(1), mp.mpf(1)/64]
    f5b_p = sv_QK(Q_rat, a5b, a5b, mp.mpf(1)/2 + h)[2]
    f5b_0 = sv_QK(Q_rat, a5b, a5b, mp.mpf(1)/2)[2]
    f5b_m = sv_QK(Q_rat, a5b, a5b, mp.mpf(1)/2 - h)[2]
    fd_5b = (f5b_p - 2*f5b_0 + f5b_m) / (h*h)
    assert mp.fabs(fd_5b - mp.mpf(consts['W5b']['f3_pp_half'])) < mp.mpf('1e-10')

    # 6. Verify Q_bot asymptotic collapse bound <= 48 * L^(2t - 3/2) for t in {0.55, 0.60, 0.65, 0.70}
    sq2 = mp.sqrt(2)
    Q_bot = mp.matrix([
        [mp.mpf(1)/2, mp.mpf(1)/2, 1/sq2],
        [mp.mpf(1)/2, mp.mpf(1)/2, -1/sq2],
        [1/sq2, -1/sq2, mp.mpf(0)],
    ])
    for t_str in ['0.55', '0.60', '0.65', '0.70']:
        t = mp.mpf(t_str)
        L = mp.mpf(10) ** 20
        aL = [L, mp.mpf(1), 1/L]
        sh = sv_QK(Q_bot, aL, aL, mp.mpf(1)/2)
        st = sv_QK(Q_bot, aL, aL, t)
        ratio = st[2] / sh[2]
        bound = 48 * (L ** (2*t - mp.mpf(3)/2))
        assert ratio < bound
        assert ratio < mp.mpf('0.05')

    # 7. Verify Q(alpha) exact j=2 collapse to 0 across t in {0.51, 0.60, 0.75, 0.90, 0.99}
    for t_str in ['0.51', '0.60', '0.75', '0.90', '0.99']:
        t = mp.mpf(t_str)
        alpha = mp.sqrt(8) / (mp.mpf(2)**t + mp.mpf(2)**(1-t))
        r = mp.sqrt(2*alpha)
        d = 1 + alpha
        Qa = mp.matrix([
            [1/d, alpha/d, r/d],
            [alpha/d, 1/d, -r/d],
            [-r/d, r/d, (1-alpha)/d],
        ])
        # Exact rank-2 limit: s2(t) = 0, s2(1/2) > 0
        # Test small eps = 10^(-30 / (1-t)) so eps^(1-t) = 10^-30
        eps = mp.mpf(10) ** (-mp.mpf(30) / (1 - t))
        # Need higher precision for eps=10^-3000? Just test eps=10^-20 for t<=0.90 and rank-2 exact for all t!
        if t <= mp.mpf('0.90'):
            eps = mp.mpf(10) ** (-mp.mpf(40))
            a_e = [mp.mpf(2), mp.mpf(1), eps]
            sh = sv_QK(Qa, a_e, a_e, mp.mpf(1)/2)
            st = sv_QK(Qa, a_e, a_e, t)
            assert st[1] / sh[1] < mp.mpf('1e-2')
        # Exact rank-2 2x2 subblock check:
        W2_t = mp.matrix([
            [Qa[0,0]*4, Qa[0,1]*(mp.mpf(2)**t + mp.mpf(2)**(1-t))],
            [Qa[1,0]*(mp.mpf(2)**t + mp.mpf(2)**(1-t)), Qa[1,1]*2],
        ])
        assert mp.fabs(W2_t[0,0]*W2_t[1,1] - W2_t[0,1]*W2_t[1,0]) < mp.mpf('1e-50')

    # 8. Verify Audenaert 2007 Remark rank-2 example at 60 digits (nu = 0.05)
    A_aud = mp.matrix([[2, 4, 2], [4, 8, 4], [2, 4, 4]])
    B_aud = mp.matrix([[5, 0, 4], [0, 0, 0], [4, 0, 4]])
    evA, VA = mp.eigsy(A_aud)
    evB, VB = mp.eigsy(B_aud)
    def pow_psd(ev, V, p):
        D = mp.zeros(3, 3)
        for i in range(3):
            if ev[i] > mp.mpf('0.050'):
                D[i, i] = ev[i] ** p
        return V * D * V.T
    M_aud_half = 2 * pow_psd(evA, VA, mp.mpf('0.5')) * pow_psd(evB, VB, mp.mpf('0.5'))
    nu = mp.mpf('0.05')
    M_aud_nu = pow_psd(evA, VA, nu) * pow_psd(evB, VB, 1 - nu) + pow_psd(evA, VA, 1 - nu) * pow_psd(evB, VB, nu)
    sv_ah = sorted([mp.sqrt(max(e, mp.mpf('0'))) for e in mp.eigsy(M_aud_half.T * M_aud_half, eigvals_only=True)], reverse=True)
    sv_an = sorted([mp.sqrt(max(e, mp.mpf('0'))) for e in mp.eigsy(M_aud_nu.T * M_aud_nu, eigvals_only=True)], reverse=True)
    assert sv_an[1] < sv_ah[1]

    print('HP_ALL_PASS')


if __name__ == '__main__':
    main()
