"""Fisher spectrum and oracle constant for the disordered TFIM (identifiable directions).
Usage: python fisher_dis.py CACHE_DIR N_STATES WORKERS OUT_JSON"""
import sys, json, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from multiprocessing import Pool
from pathlib import Path
EPS = 1e-4
def setup(n):
    global D, ZZ_i, X_i, COMPL, NN
    NN = n; D = 2 ** n; idx = np.arange(D)
    bits = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8); spin = 1 - 2 * bits
    ZZ_i = [(spin[:, i] * spin[:, (i + 1) % n]).astype(float) for i in range(n)]
    X_i = [sp.csr_matrix((np.ones(D), (idx, idx ^ (1 << i))), shape=(D, D)) for i in range(n)]
    COMPL = D - 1 - idx
def born(theta):
    J, h = theta[:NN], theta[NN:]
    H = (sp.diags(-sum(J[i] * ZZ_i[i] for i in range(NN))) - sum(h[i] * X_i[i] for i in range(NN))).tocsr()
    w, v = eigsh(H, k=1, which='SA', tol=1e-13, maxiter=50000, ncv=40)
    psi = v[:, 0]; psi = psi + psi[COMPL]; psi /= np.linalg.norm(psi)
    return psi ** 2
def one(theta):
    p0 = born(theta); k = len(theta); dp = np.zeros((k, len(p0)))
    for j in range(k):
        e = np.zeros(k); e[j] = EPS
        dp[j] = (born(theta + e) - born(theta - e)) / (2 * EPS)
    keep = p0 > 1e-14; p = p0[keep]; d = dp[:, keep]
    s = d / p                                   # score, k x X
    I = (s * p) @ s.T
    lam, V = np.linalg.eigh(I)
    null_align = abs(V[:, 0] @ theta) / np.linalg.norm(theta)
    kept = lam > lam[-1] * 1e-8
    kept[0] = False                              # drop the scale direction
    W = (V[:, kept] / np.sqrt(lam[kept])).T @ s  # whitened score on identifiable subspace
    c = float((p * np.linalg.norm(W, axis=0)).sum())
    c_full_bound = float(np.sqrt(kept.sum()))
    return dict(lam=lam.tolist(), null_align=float(null_align), c=c, k_id=int(kept.sum()))
if __name__ == '__main__':
    cache, NS, WK, outp = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    res = {}
    for n in (8, 10, 12, 14):
        setup(n)
        rng = np.random.default_rng(1000 + n)
        pars = [np.r_[rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 2.0, n)] for _ in range(1200)]
        P = np.load(cache / f'gs_tfim_dis_n{n}.npz')['P']
        chk = float(abs(born(pars[1000]) - P[1000]).sum())
        with Pool(WK) as pool:
            rows = pool.map(one, pars[1000:1000 + NS])
        cs = np.array([r['c'] for r in rows])
        lam = np.array([r['lam'] for r in rows])
        res[str(n)] = dict(cache_check_L1=chk, k=2 * n,
                           c_mean=float(cs.mean()), c_sd=float(cs.std()),
                           d_oracle=float(cs.mean() ** 2),
                           abs_lam_min_over_second_max=float(np.max(np.abs(lam[:, 0]) / lam[:, 1])),
                           lam_second_over_max_min=float(np.min(lam[:, 1] / lam[:, -1])),
                           k_id_min=int(min(r['k_id'] for r in rows)), k_id_max=int(max(r['k_id'] for r in rows)),
                           null_align_min=float(min(r['null_align'] for r in rows)),
                           c_over_sqrt_kid=float(cs.mean() / np.sqrt(2 * n - 1)),
                           per_state=[dict(abs_lam_ratio=float(abs(r['lam'][0]) / r['lam'][1]), k_id=r['k_id'], null_align=r['null_align'], c=r['c']) for r in rows])
        print(n, {k: v for k, v in res[str(n)].items() if k != 'per_state'}, flush=True)
        json.dump(res, open(outp, 'w'), indent=1)
