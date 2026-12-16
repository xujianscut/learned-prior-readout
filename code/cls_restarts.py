"""The parameter-matched classical control is a tiny net and is the noisiest column
in the barrier table. It is also the column whose noise could flatter our claim: an
unlucky classical run makes the PQC look better than it is. So we run it R times per
configuration and report the distribution, not one draw."""
import os, sys, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=3)
ap.add_argument("--restarts", type=int, default=10)
ap.add_argument("--steps", type=int, default=800)
ap.add_argument("--m", type=int, default=32)
ap.add_argument("--out", default="/work1/jianxu/mcd/cls_restarts.json")
a = ap.parse_args()
dev = f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu"

def load_mnist():
    p = "/work1/jianxu/ssdm/mnist_data/MNIST/raw/t10k-images-idx3-ubyte"
    with open(p, "rb") as f: f.read(16); buf = f.read()
    return np.frombuffer(buf, np.uint8).astype(np.float32).reshape(-1, 28, 28) / 255.
IMG = load_mnist()
def tv(x, y): return (x - y).abs().sum(1).mean().item() * 0.5
def measure_shots(p, m):
    i = torch.multinomial(p, m, replacement=True); o = torch.zeros_like(p)
    o.scatter_add_(1, i, torch.ones_like(i, dtype=p.dtype)); return o / m

class MatchedClassical(nn.Module):
    def __init__(s, side, D, target):
        super().__init__(); s.side, s.D = side, D
        c = 1
        while 9*(c+1)**2 + 20*(c+1) + 1 <= target and c < 256: c += 1
        s.c = c
        s.b1 = nn.Conv2d(1, c, 3, padding=1); s.b2 = nn.Conv2d(c, c, 3, padding=1); s.b3 = nn.Conv2d(c, 1, 3, padding=1)
    def forward(s, ph):
        B = ph.shape[0]; x = (ph*s.D).view(B,1,s.side,s.side)
        h = F.gelu(s.b1(x)); h = F.gelu(s.b2(h)); o = F.softplus(s.b3(h)).view(B,-1)
        return o / o.sum(1, keepdim=True)

# (n, L) -> PQC parameter budget the classical model must stay under
CFG = [(8,12,216), (8,24,432), (10,12,264), (12,12,312)]
res = {}
for n, L, budget in CFG:
    side = int(round((2**n)**0.5)); D = 2**n; N_TR, N_TE = 512, 256
    x = torch.from_numpy(IMG[:N_TR+N_TE].copy()).unsqueeze(1)
    x = F.interpolate(x, size=(side,side), mode="bilinear", align_corners=False).clamp_min(0).reshape(-1,D)+1e-6
    p = (x / x.sum(1, keepdim=True)).to(dev); p_tr, p_te = p[:N_TR], p[N_TR:]
    vals = []
    for r in range(a.restarts):
        torch.manual_seed(1000+r); np.random.seed(1000+r)
        cm = MatchedClassical(side, D, budget).to(dev)
        npar = sum(q.numel() for q in cm.parameters())
        opt = torch.optim.Adam(cm.parameters(), lr=3e-3)
        for s_ in range(a.steps):
            idx = torch.randint(0, N_TR, (128,), device=dev); ph = measure_shots(p_tr[idx], a.m)
            loss = ((cm(ph) - p_tr[idx]).abs().sum(1)*0.5).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        cm.eval()
        with torch.no_grad(): vals.append(tv(cm(measure_shots(p_te, a.m)), p_te))
    v = np.array(vals)
    res[f"{n}_{L}"] = {"n": n, "L": L, "pqc_budget": budget, "cls_params": npar,
                       "vals": vals, "mean": float(v.mean()), "sd": float(v.std()),
                       "best": float(v.min()), "worst": float(v.max())}
    print(f"n={n} L={L}: classical {npar}p (PQC {budget}p) over {a.restarts} restarts -> "
          f"mean {v.mean():.3f}+-{v.std():.3f}  best {v.min():.3f}  worst {v.max():.3f}", flush=True)
json.dump(res, open(a.out, "w"), indent=2)
print("saved", a.out)
