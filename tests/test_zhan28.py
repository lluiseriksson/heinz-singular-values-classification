import json
import pathlib
import subprocess
import sys
import numpy as np
from scipy.linalg import eigh, svd, svdvals

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def rand_pd(rng, n, spread=4.0, is_complex=False):
    Z = rng.normal(size=(n, n)) + (1j * rng.normal(size=(n, n)) if is_complex else 0.0)
    Q, _ = np.linalg.qr(Z)
    ev = np.exp(rng.uniform(-spread, spread, size=n))
    H = (Q * ev) @ Q.conj().T
    return 0.5 * (H + H.conj().T)


def M_complex(A, B, z):
    wA, VA = eigh(A)
    wB, VB = eigh(B)
    Az = (VA * np.exp(z * np.log(wA))) @ VA.conj().T
    A1z = (VA * np.exp((1.0 - z) * np.log(wA))) @ VA.conj().T
    Bz = (VB * np.exp(z * np.log(wB))) @ VB.conj().T
    B1z = (VB * np.exp((1.0 - z) * np.log(wB))) @ VB.conj().T
    return Az @ B1z + A1z @ Bz


def test_zero_float_and_hp_scripts():
    r1 = subprocess.run([sys.executable, str(REPO_ROOT / 'verify' / 'verify_zero_float.py')],
                        capture_output=True, text=True, check=True)
    assert 'ZERO_FLOAT_ALL_PASS' in r1.stdout
    consts = json.loads((REPO_ROOT / 'verify' / 'constants.json').read_text(encoding='utf-8'))
    assert consts['ast_audit'] == [0, 0, 0]

    r2 = subprocess.run([sys.executable, str(REPO_ROOT / 'verify' / 'hp_check.py')],
                        capture_output=True, text=True, check=True)
    assert 'HP_ALL_PASS' in r2.stdout


def test_negative_control_theorem1_det_strip_and_logconvexity():
    # Adversarial negative control: |det M(t + iy)| <= det M(t) and log-convexity of det M(t) on R
    rng = np.random.default_rng(202601)
    for n in [2, 3, 4]:
        for is_cplx in [False, True]:
            for _ in range(40):
                A = rand_pd(rng, n, spread=3.0, is_complex=is_cplx)
                B = rand_pd(rng, n, spread=3.0, is_complex=is_cplx)
                t = float(rng.uniform(-0.5, 1.5))
                y = float(rng.uniform(-4.0, 4.0))
                det_real = abs(np.linalg.det(M_complex(A, B, t)))
                det_cplx = abs(np.linalg.det(M_complex(A, B, t + 1j * y)))
                assert det_cplx <= det_real * (1.0 + 1e-10)
                t1 = float(rng.uniform(-0.5, 1.0))
                t2 = t1 + float(rng.uniform(0.05, 1.0))
                tm = 0.5 * (t1 + t2)
                d1 = np.log(abs(np.linalg.det(M_complex(A, B, t1))))
                d2 = np.log(abs(np.linalg.det(M_complex(A, B, t2))))
                dm = np.log(abs(np.linalg.det(M_complex(A, B, tm))))
                assert dm <= 0.5 * (d1 + d2) + 1e-10


def test_negative_control_theorem2_2x2_monotonicity_and_spectral_projections():
    # Adversarial negative control: 2x2 monotonicity on [1/2, 1] and all spectral projection signs >= 0
    rng = np.random.default_rng(202602)
    for _ in range(400):
        A = rand_pd(rng, 2, spread=5.0, is_complex=True)
        B = rand_pd(rng, 2, spread=5.0, is_complex=True)
        t1 = float(rng.uniform(0.5, 0.98))
        t2 = float(rng.uniform(t1, 1.0))
        s1 = svdvals(M_complex(A, B, t1))[1]
        s2 = svdvals(M_complex(A, B, t2))[1]
        assert s2 >= s1 * (1.0 - 1e-11)

    # Check spectral projection integrand >= 0 directly on real Hadamard reduction
    for _ in range(300):
        a = np.sort(np.exp(rng.uniform(-4, 4, 2)))[::-1]
        b = np.sort(np.exp(rng.uniform(-4, 4, 2)))[::-1]
        th = float(rng.uniform(0.01, np.pi / 2 - 0.01))
        c, s = np.cos(th), np.sin(th)
        Q = np.array([[c, -s], [s, c]])
        t = float(rng.uniform(0.51, 0.99))
        K = (a[:, None]**t) * (b[None, :]**(1-t)) + (a[:, None]**(1-t)) * (b[None, :]**t)
        Del = (a[:, None]**t) * (b[None, :]**(1-t)) - (a[:, None]**(1-t)) * (b[None, :]**t)
        W = Q * K
        D = Q * Del
        U, sv, Vt = svd(W)
        u2, v2 = U[:, 1], Vt[1, :]
        pts = sorted([a[0], a[1], b[0], b[1]])
        for idx in range(3):
            lam = 0.5 * (pts[idx] + pts[idx + 1])
            P = np.diag((a > lam).astype(float))
            Qm = np.diag((b > lam).astype(float))
            val = float(u2 @ (P @ D - D @ Qm) @ v2)
            assert val >= -1e-10 * sv[1]


def test_negative_control_theorem3_outer_regime_smin():
    # Adversarial negative control: s_n(M(t)) >= s_n(M(1/2)) for ALL n and ALL t in [0, 1/4] U [3/4, 1]
    rng = np.random.default_rng(202603)
    for n in [2, 3, 4, 5]:
        for is_cplx in [False, True]:
            for _ in range(40):
                A = rand_pd(rng, n, spread=4.0, is_complex=is_cplx)
                B = rand_pd(rng, n, spread=4.0, is_complex=is_cplx)
                sh = svdvals(M_complex(A, B, 0.5))[-1]
                for t in [0.0, 0.1, 0.25, 0.75, 0.9, 1.0]:
                    st = svdvals(M_complex(A, B, t))[-1]
                    assert st >= sh * (1.0 - 1e-10)


def test_negative_control_j1_and_commuting_equality():
    rng = np.random.default_rng(202604)
    for n in [2, 3, 4]:
        # Commuting pair A = B -> constant M(t) = 2A
        A = rand_pd(rng, n, spread=3.0)
        s_ref = svdvals(2.0 * A)
        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            np.testing.assert_allclose(svdvals(M_complex(A, A, t)), s_ref, rtol=1e-12)
        # j=1 convexity and monotonicity never fail
        B = rand_pd(rng, n, spread=3.0)
        s_h = svdvals(M_complex(A, B, 0.5))[0]
        s_34 = svdvals(M_complex(A, B, 0.75))[0]
        s_1 = svdvals(M_complex(A, B, 1.0))[0]
        assert s_h <= s_34 + 1e-11
        assert s_34 <= s_1 + 1e-11
        assert s_34 <= 0.5 * (s_h + s_1) + 1e-11


def test_all_dimension_direct_sum_lifting():
    # Verify direct-sum lifting for n=4,5,6 and every 2 <= j <= n (both W3 for 2<=j<=n-1 and W4 for j=n)
    Q_half = np.array([[2, 1, 2], [1, 2, -2], [-2, 2, 1]], dtype=float) / 3.0
    a3 = np.array([81.0, 1.0, 1.0 / 256.0])
    A3 = np.diag(a3)
    B3 = Q_half @ np.diag(a3) @ Q_half.T

    Q_rat = np.array([[16, 12, 15], [12, 9, -20], [15, -20, 0]], dtype=float) / 25.0
    a4 = np.array([256.0, 1.0, 1.0 / 256.0])
    A4 = np.diag(a4)
    B4 = Q_rat @ np.diag(a4) @ Q_rat.T

    for n in [4, 5, 6]:
        # Intermediate 2 <= j <= n - 1: embed (A3, B3) with (j-2) large copies and (n-j-1) tiny copies
        for j in range(2, n):
            n_hi = j - 2
            n_lo = n - j - 1
            blocks_A = ([1e5 * np.eye(n_hi)] if n_hi else []) + [A3] + ([1e-6 * np.eye(n_lo)] if n_lo else [])
            blocks_B = ([1e5 * np.eye(n_hi)] if n_hi else []) + [B3] + ([1e-6 * np.eye(n_lo)] if n_lo else [])
            An = np.block([[blocks_A[r] if r == c else np.zeros((blocks_A[r].shape[0], blocks_A[c].shape[1]))
                            for c in range(len(blocks_A))] for r in range(len(blocks_A))])
            Bn = np.block([[blocks_B[r] if r == c else np.zeros((blocks_B[r].shape[0], blocks_B[c].shape[1]))
                            for c in range(len(blocks_B))] for r in range(len(blocks_B))])
            sh = svdvals(M_complex(An, Bn, 0.5))
            s34 = svdvals(M_complex(An, Bn, 0.75))
            assert s34[j - 1] < sh[j - 1] * 0.80
            # Also check k-compound for k = j!
            assert np.prod(s34[:j]) < np.prod(sh[:j]) * 0.80

        # Smallest singular value j = n: embed (A4, B4) with (n-3) large copies of 1e5 * I
        n_hi = n - 3
        An = np.block([[1e5 * np.eye(n_hi), np.zeros((n_hi, 3))], [np.zeros((3, n_hi)), A4]])
        Bn = np.block([[1e5 * np.eye(n_hi), np.zeros((n_hi, 3))], [np.zeros((3, n_hi)), B4]])
        sh = svdvals(M_complex(An, Bn, 0.5))
        s58 = svdvals(M_complex(An, Bn, 0.625))
        assert s58[n - 1] < sh[n - 1] * 0.85
