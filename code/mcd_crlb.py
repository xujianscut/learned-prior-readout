"""Predicted oracle-MLE error for one-parameter families: E[TV] ~ c(theta)/sqrt(2 pi m),
c = ||dp/dtheta||_1 / sqrt(I(theta)), I = sum (dp)^2/p. Also the naive constant D_eff."""
import numpy as np, json
out = {}
for fam in ("tfim_u", "xxz"):
    out[fam] = {}
    for n in (8, 10, 12, 14):
        z = np.load(f"/work1/jianxu/mcd/param/gs_{fam}_n{n}.npz")
        g, Pg = z["grid"], z["Pgrid"].astype(np.float64)
        dP = np.gradient(Pg, g, axis=0)
        I = (dP ** 2 / np.clip(Pg, 1e-300, None)).sum(1)
        c = np.abs(dP).sum(1) / np.sqrt(I)
        th = z["theta"][1000:]
        ci = np.interp(th, g, c); Ii = np.interp(th, g, I)
        Deff = (np.sqrt(z["P"][1000:].astype(np.float64)).sum(1) ** 2)
        out[fam][n] = {"c_mean": float(ci.mean()), "I_mean_per_n": float((Ii / n).mean()),
                       "pred_oracle_tv64": float((ci / np.sqrt(2 * np.pi * 64)).mean()),
                       "pred_naive_tv64_clt": float(np.sqrt(Deff / (2 * np.pi * 64)).mean())}
        print(fam, n, {k: round(v, 4) for k, v in out[fam][n].items()})
json.dump(out, open("/work1/jianxu/mcd/param/crlb.json", "w"), indent=1)
