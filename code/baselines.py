"""Library posterior mean and linear MMSE baselines on the cached families.
Usage: python baselines.py CACHE_DIR OUT_JSON   (uses visible GPU 0)"""
import sys, json, numpy as np, torch
from pathlib import Path
torch.set_num_threads(2); dev = 'cuda:0'
SG = [2 ** j for j in range(1, 13)]
R = 32
def counts(p, m):
    i = torch.multinomial(p, m, replacement=True)
    return torch.zeros_like(p).scatter_add_(1, i, torch.ones_like(i, dtype=p.dtype))
def tv(a, b): return (a - b).abs().sum(1) * 0.5
def affine_setup(ptr):
    mu = ptr.double().mean(0); A = (ptr.double() - mu) / len(ptr) ** .5
    B = A / mu.clamp_min(1e-25); vals, V = torch.linalg.eigh(B @ A.T)
    return mu.float(), (V.T @ A).float(), (B.T @ V).float(), vals.float()
def shots_to(ms, err, t):
    for i in range(len(ms) - 1):
        if err[i] >= t > err[i + 1]:
            a, b = np.log(ms[i]), np.log(ms[i + 1]); fa, fb = np.log(err[i]), np.log(err[i + 1])
            return float(np.exp(a + (np.log(t) - fa) * (b - a) / (fb - fa)))
    return None
out = {}
for fam in ('tfim_u', 'xxz', 'tfim_dis', 'mnist'):
    out[fam] = {}
    for n in (8, 10, 12, 14):
        torch.manual_seed(7000 + n)
        P = torch.tensor(np.load(Path(sys.argv[1]) / f'gs_{fam}_n{n}.npz')['P'], device=dev)
        tr, te = P[:1000], P[1000:]
        L = tr.clamp_min(1e-30).log().T.contiguous()
        mu, dec, enc, ev = affine_setup(tr)
        res = {'library': {}, 'linear': {}, 'prior_mean': float(tv(mu.unsqueeze(0), te).mean())}
        for m in SG:
            e1, e2 = [], []
            for _ in range(R):
                c = counts(te, m)
                lib = torch.softmax(c @ L, 1) @ tr
                lin = (mu + (((c - m * mu) @ enc) / (1 + (m - 1) * ev)) @ dec).clamp_min(0)
                lin = lin / lin.sum(1, keepdim=True)
                e1.append(tv(lib, te)); e2.append(tv(lin, te))
            res['library'][str(m)] = float(torch.stack(e1).mean()); res['linear'][str(m)] = float(torch.stack(e2).mean())
        for k in ('library', 'linear'):
            errs = [res[k][str(m)] for m in SG]
            res[k + '_shots_to'] = {str(t): shots_to(SG, errs, t) for t in (0.05, 0.1, 0.17)}
        out[fam][str(n)] = res
        print(fam, n, {k: [round(res[k][str(m)], 4) for m in (8, 64, 512, 4096)] for k in ('library', 'linear')}, flush=True)
        json.dump(out, open(sys.argv[2], 'w'), indent=1)
