"""Paired statistics for network vs library/linear on identical draws.
Usage: python paired_stats.py PAIRED_DIR BASELINES_JSON OUT_JSON"""
import sys, json, glob, numpy as np
from scipy.stats import wilcoxon
pdir, bj, outp = sys.argv[1], sys.argv[2], sys.argv[3]
B = json.load(open(bj)); rng = np.random.default_rng(0); out = {}
FAMS = sys.argv[4].split(',') if len(sys.argv) > 4 else ['tfim_dis', 'mnist']
for fam in FAMS:
    out[fam] = {}
    for n in (8, 10, 12, 14):
        fs = sorted(glob.glob(f'{pdir}/paired_{fam}_n{n}_s*.npz'))
        assert len(fs) == 3, (fam, n, fs)
        Z = [np.load(f) for f in fs]; out[fam][n] = {}
        for m in Z[0].files:
            E = np.stack([z[m] for z in Z])                # seed x R x 3 x 200
            assert np.allclose(E[0, :, 1:], E[1, :, 1:]) and np.allclose(E[0, :, 1:], E[2, :, 1:])
            net_s = E[:, :, 0].mean(1)                     # seed x 200
            net = net_s.mean(0); lib = E[0, :, 1].mean(0); lin = E[0, :, 2].mean(0)
            best_name = 'library' if lib.mean() < lin.mean() else 'linear'
            best = lib if best_name == 'library' else lin
            rel = 1 - net.mean() / best.mean()
            idx = rng.integers(0, 200, (2000, 200))
            boot = 1 - net[idx].mean(1) / best[idx].mean(1)
            rel_seed = [float(1 - ns.mean() / best.mean()) for ns in net_s]
            p = float(wilcoxon(best - net).pvalue)
            out[fam][n][m] = dict(net=float(net.mean()), library=float(lib.mean()), linear=float(lin.mean()),
                                  best=best_name, rel=float(rel), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                  rel_seed=rel_seed, wilcoxon_p=p, frac_states_better=float((net < best).mean()),
                                  lib_vs_json=float(lib.mean() - B[fam][str(n)]['library'][m]),
                                  lin_vs_json=float(lin.mean() - B[fam][str(n)]['linear'][m]))
            r = out[fam][n][m]
            print(fam, n, m, f"net {r['net']:.4f} lib {r['library']:.4f} lin {r['linear']:.4f} rel {100*rel:+.1f}% "
                  f"CI [{100*r['ci'][0]:+.1f},{100*r['ci'][1]:+.1f}] seeds {[round(100*x,1) for x in rel_seed]} p={p:.1e} frac={r['frac_states_better']:.2f}", flush=True)
json.dump(out, open(outp, 'w'), indent=1)
