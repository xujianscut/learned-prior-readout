"""E5: is the flat frontier a property of a fixed number of *physical parameters*?

The disordered TFIM of E4 has k = 2n couplings, so its intrinsic complexity grows with n
and the frontier was not flat. Cramer-Rao predicts that for a k-parameter family the
plug-in MLE reaches E[TV] ~ sqrt(k/m), independent of D = 2^n. Test:
  tfim_u   : uniform periodic TFIM, H = -sum Z_i Z_{i+1} - h sum X_i,  h ~ U[0.5, 2.0]   (k=1)
  xxz      : periodic XXZ, H = sum (X X + Y Y + Delta Z Z),            Delta ~ U[-0.9, 0.9] (k=1)
  tfim_dis : disordered TFIM, J_i ~ U[0.5,1.5], h_i ~ U[0.5,2.0]                       (k=2n)
  mnist    : image reference
For k=1 families an oracle MLE over a fine parameter grid gives the floor the learned
prior can at best reach. Ground states are cached so seeds share data.
"""
import os, json, time, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from multiprocessing import Pool

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=1)
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--steps", type=int, default=8000)
ap.add_argument("--fams", nargs="+", default=["tfim_u", "xxz", "tfim_dis", "mnist"])
ap.add_argument("--workers", type=int, default=12)
ap.add_argument("--out", default="/work1/jianxu/mcd/param")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
n = a.n; D = 2 ** n; side = int(round(D ** 0.5)); assert side * side == D
N_TR, N_TE, G = 1000, 200, 801
SG = [2 ** j for j in range(1, 13)]  # 2..4096

# ---------------- Hamiltonian pieces (built once, inherited by forked workers) ------------
idx = np.arange(D)
bits = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8)   # D x n
spin = 1 - 2 * bits                                                   # Z eigenvalues
ZZ_i = [(spin[:, i] * spin[:, (i + 1) % n]).astype(float) for i in range(n)]
X_i = [sp.csr_matrix((np.ones(D), (idx, idx ^ (1 << i))), shape=(D, D)) for i in range(n)]
ZZ_sum = sum(ZZ_i)
X_sum = sum(X_i).tocsr()
# XX+YY on bond (i,i+1): amplitude 2 when the two bits differ, flipping both
rows, cols = [], []
for i in range(n):
    j = (i + 1) % n
    diff = bits[:, i] != bits[:, j]
    r = idx[diff]; rows.append(r); cols.append(r ^ ((1 << i) | (1 << j)))
rows = np.concatenate(rows); cols = np.concatenate(cols)
FLIP = sp.csr_matrix((2.0 * np.ones(len(rows)), (rows, cols)), shape=(D, D))
COMPL = D - 1 - idx  # global spin flip


def ground_born(H, z2):
    w, v = eigsh(H, k=1, which="SA", tol=1e-10, maxiter=20000)
    psi = v[:, 0]
    if z2:  # project onto the Z2-even sector (guards against near-degenerate mixing)
        psi = psi + psi[COMPL]; psi /= np.linalg.norm(psi)
    return (psi ** 2).astype(np.float64)


def gs_tfim_u(h):
    return ground_born(sp.diags(-ZZ_sum) - h * X_sum, True)

def gs_xxz(d):
    return ground_born(FLIP + sp.diags(d * ZZ_sum), False)

def gs_tfim_dis(par):
    J, h = par
    H = sp.diags(-sum(J[i] * ZZ_i[i] for i in range(n))) - sum(h[i] * X_i[i] for i in range(n))
    return ground_born(H.tocsr(), True)


def load_idx(path):
    with open(path, "rb") as f: f.read(16); buf = f.read()
    return np.frombuffer(buf, np.uint8).astype(np.float32).reshape(-1, 28, 28) / 255.


def build(fam):
    path = f"{a.out}/gs_{fam}_n{n}.npz"
    if os.path.exists(path):
        z = np.load(path); return {k: z[k] for k in z.files}
    t0 = time.time(); rng = np.random.default_rng(1000 + n)
    out = {}
    if fam == "mnist":
        img = load_idx("/work1/jianxu/ssdm/mnist_data/MNIST/raw/t10k-images-idx3-ubyte")[:N_TR + N_TE].copy()
        P = F.interpolate(torch.from_numpy(img).unsqueeze(1), size=(side, side), mode="bilinear",
                          align_corners=False).squeeze(1).reshape(-1, D).clamp_min(0).numpy() + 1e-6
        out["P"] = P / P.sum(1, keepdims=True)
    else:
        with Pool(a.workers) as pool:
            if fam == "tfim_u":
                th = rng.uniform(0.5, 2.0, N_TR + N_TE); grid = np.linspace(0.5, 2.0, G)
                out["P"] = np.stack(pool.map(gs_tfim_u, th)); out["theta"] = th
                out["grid"] = grid; out["Pgrid"] = np.stack(pool.map(gs_tfim_u, grid))
            elif fam == "xxz":
                th = rng.uniform(-0.9, 0.9, N_TR + N_TE); grid = np.linspace(-0.9, 0.9, G)
                out["P"] = np.stack(pool.map(gs_xxz, th)); out["theta"] = th
                out["grid"] = grid; out["Pgrid"] = np.stack(pool.map(gs_xxz, grid))
            else:
                pars = [(rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 2.0, n)) for _ in range(N_TR + N_TE)]
                out["P"] = np.stack(pool.map(gs_tfim_dis, pars))
    for k in ("P", "Pgrid"):
        if k in out: out[k] = (out[k] / out[k].sum(1, keepdims=True)).astype(np.float32)
    np.savez_compressed(path, **out)
    print(f"[gs] {fam} n={n}: {time.time() - t0:.0f}s", flush=True)
    return out


# ---------------- measurement, restorers ----------------
def measure(p, m):
    i = torch.multinomial(p, m, replacement=True); o = torch.zeros_like(p)
    o.scatter_add_(1, i, torch.ones_like(i, dtype=p.dtype)); return o / m

def tv(x, y): return (x - y).abs().sum(1).mean().item() * 0.5


class ConvR(nn.Module):
    def __init__(s, side):
        super().__init__(); s.side, s.D = side, side * side; c = 64
        def cb(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())
        s.in_c = cb(2, c); s.d1 = cb(c, c); s.p1 = nn.Conv2d(c, c, 2, 2)
        s.d2 = cb(c, 2 * c); s.p2 = nn.Conv2d(2 * c, 2 * c, 2, 2); s.mid = cb(2 * c, 2 * c)
        s.u2 = nn.ConvTranspose2d(2 * c, 2 * c, 2, 2); s.c2 = cb(4 * c, c)
        s.u1 = nn.ConvTranspose2d(c, c, 2, 2); s.c1 = cb(2 * c, c); s.out_c = nn.Conv2d(c, 1, 3, padding=1)
    def forward(s, ph, lm):
        B = ph.shape[0]; cond = lm.view(B, 1, 1, 1).expand(B, 1, s.side, s.side)
        x = torch.cat([(ph * s.D).view(B, 1, s.side, s.side), cond], 1)
        h0 = s.in_c(x); h1 = s.d1(h0); h2 = s.d2(s.p1(h1)); mm = s.mid(s.p2(h2))
        u2 = s.c2(torch.cat([s.u2(mm), h2], 1)); u1 = s.c1(torch.cat([s.u1(u2), h1], 1))
        return F.log_softmax(s.out_c(u1).reshape(B, -1), 1)


class MLPR(nn.Module):
    def __init__(s, D, w=1024):
        super().__init__(); s.D = D
        s.net = nn.Sequential(nn.Linear(D + 1, w), nn.GELU(), nn.Linear(w, w), nn.GELU(),
                              nn.Linear(w, w), nn.GELU(), nn.Linear(w, D))
    def forward(s, ph, lm):  # log-probabilities
        return F.log_softmax(s.net(torch.cat([ph * s.D, lm.unsqueeze(1)], 1)), 1)


def shots_to(curve, eps):
    """Smallest m (log-log interpolated) with TV <= eps; None if never reached on SG."""
    ms = np.array(SG, float); v = np.array([curve[m] for m in SG])
    for j in range(len(ms)):
        if v[j] <= eps:
            if j == 0: return float(ms[0])
            x0, x1 = np.log(ms[j - 1]), np.log(ms[j]); y0, y1 = np.log(v[j - 1]), np.log(v[j])
            return float(np.exp(x0 + (np.log(eps) - y0) * (x1 - x0) / (y1 - y0)))
    return None


if __name__ == "__main__":
    data = {f: build(f) for f in a.fams}  # CPU stage first (forked pools see the globals)
    dev = f"cuda:{a.gpu}"
    for seed in a.seeds:
        res_path = f"{a.out}/param_n{n}_s{seed}.json"
        res = json.load(open(res_path)) if os.path.exists(res_path) else {}
        for fam in a.fams:
            if fam in res: continue
            torch.manual_seed(seed); np.random.seed(seed)
            P = torch.from_numpy(data[fam]["P"]).to(dev); Ptr, Pte = P[:N_TR], P[N_TR:]
            row = {"n": n, "D_eff_over_D": ((Pte.sqrt().sum(1) ** 2).mean().item()) / D,
                   "naive": {m: tv(measure(Pte, m), Pte) for m in SG}}
            if "Pgrid" in data[fam]:  # oracle MLE over the known one-parameter family
                lg = torch.from_numpy(data[fam]["Pgrid"]).to(dev).clamp_min(1e-30).log()
                Pg = torch.from_numpy(data[fam]["Pgrid"]).to(dev); orc = {}
                for m in SG:
                    c = measure(Pte, m) * m
                    orc[m] = tv(Pg[(c @ lg.T).argmax(1)], Pte)
                row["oracle_mle"] = orc
            for ar in (["mlp", "conv"] if fam == "mnist" else ["mlp"]):
                t0 = time.time(); torch.manual_seed(100 + seed)
                mdl = (ConvR(side) if ar == "conv" else MLPR(D)).to(dev)
                opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-4)
                sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps, pct_start=0.05)
                for st in range(a.steps):
                    m = SG[np.random.randint(len(SG))]
                    tgt = Ptr[torch.randint(0, N_TR, (256,), device=dev)]
                    lm = torch.full((256,), float(np.log10(m)), device=dev)
                    loss = -(tgt * mdl(measure(tgt, m), lm)).sum(1).mean()  # cross-entropy = data likelihood
                    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
                mdl.eval()
                with torch.no_grad():
                    row[f"restored_{ar}"] = {m: tv(mdl(measure(Pte, m), torch.full((N_TE,), float(np.log10(m)),
                                             device=dev)).exp(), Pte) for m in SG}
                print(f"n={n} s={seed} {fam:8s} {ar:4s} D_eff/D={row['D_eff_over_D']:.3f} "
                      f"naive@64={row['naive'][64]:.3f} restored@64={row[f'restored_{ar}'][64]:.3f}"
                      + (f" oracle@64={row['oracle_mle'][64]:.3f}" if 'oracle_mle' in row else "")
                      + f" ({time.time() - t0:.0f}s)", flush=True)
            row["shots_to"] = {k: {str(e): shots_to(row[k], e) for e in (0.05, 0.1, 0.17)}
                               for k in row if k in ("naive", "oracle_mle", "restored_mlp", "restored_conv")}
            res[fam] = row
            json.dump(res, open(res_path, "w"), indent=1)
