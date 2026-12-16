"""E3: does the flat restored frontier survive when intrinsic complexity grows with n?

A referee objection to Sec 5: on MNIST, adding qubits makes the SAME digit
higher-resolution, it does not make the data harder. So a prior that flattens the
shot barrier there may be exploiting fixed intrinsic complexity rather than saying
anything general. We test that directly with a synthetic family whose degrees of
freedom scale with the grid.

Three families at each n:
  mnist        MNIST resampled to D pixels      -- intrinsic complexity FIXED
  blobs-fixed  K = 8 Gaussian blobs             -- FIXED, synthetic control
  blobs-grow   K = D/32 Gaussian blobs          -- complexity GROWS with D

If the flat frontier is an artifact of fixed complexity, blobs-grow should degrade
with n while the other two stay flat. We report whichever way it comes out.
"""
import os, sys, json, time, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=3)
ap.add_argument("--qubits", type=int, nargs="+", default=[8, 10, 12])
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="/work1/jianxu/mcd/intrinsic")
a = ap.parse_args()
dev = f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu"
torch.manual_seed(a.seed); np.random.seed(a.seed)
os.makedirs(a.out, exist_ok=True)

def load_mnist():
    p = "/work1/jianxu/ssdm/mnist_data/MNIST/raw/t10k-images-idx3-ubyte"
    with open(p, "rb") as f: f.read(16); buf = f.read()
    return np.frombuffer(buf, np.uint8).astype(np.float32).reshape(-1, 28, 28) / 255.
IMG = load_mnist()

def make_blobs(n_img, side, K, rng):
    """K Gaussian blobs per image. K fixed -> intrinsic complexity independent of the
    grid; K proportional to D -> complexity grows with the grid."""
    yy, xx = np.meshgrid(np.linspace(0, 1, side), np.linspace(0, 1, side), indexing="ij")
    out = np.zeros((n_img, side, side), np.float32)
    for j in range(n_img):
        img = np.zeros((side, side), np.float32)
        cy, cx = rng.random(K), rng.random(K)
        # width shrinks as sqrt(K) so total ink stays comparable and blobs stay resolvable
        w = (0.16 / np.sqrt(max(K, 1) / 8.0)) * (0.6 + 0.8 * rng.random(K))
        amp = 0.4 + rng.random(K)
        for k in range(K):
            img += amp[k] * np.exp(-(((yy - cy[k]) ** 2 + (xx - cx[k]) ** 2) / (2 * w[k] ** 2)))
        out[j] = img
    return out

def to_prob(arr, side, D):
    x = torch.from_numpy(arr).reshape(-1, D).clamp_min(0) + 1e-6
    return x / x.sum(1, keepdim=True)

def measure(p, m):
    i = torch.multinomial(p, m, replacement=True); o = torch.zeros_like(p)
    o.scatter_add_(1, i, torch.ones_like(i, dtype=p.dtype)); return o / m
def tv(x, y): return (x - y).abs().sum(1).mean().item() * 0.5

class Restorer(nn.Module):
    def __init__(s, side):
        super().__init__(); s.side, s.D = side, side*side; c = 64
        def cb(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())
        s.in_c = cb(2, c); s.d1 = cb(c, c); s.p1 = nn.Conv2d(c, c, 2, 2)
        s.d2 = cb(c, 2*c); s.p2 = nn.Conv2d(2*c, 2*c, 2, 2); s.mid = cb(2*c, 2*c)
        s.u2 = nn.ConvTranspose2d(2*c, 2*c, 2, 2); s.c2 = cb(4*c, c)
        s.u1 = nn.ConvTranspose2d(c, c, 2, 2); s.c1 = cb(2*c, c)
        s.out_c = nn.Conv2d(c, 1, 3, padding=1)
    def forward(s, ph, lm):
        B = ph.shape[0]
        cond = lm.view(B,1,1,1).expand(B,1,s.side,s.side)
        x = torch.cat([(ph*s.D).view(B,1,s.side,s.side), cond], 1)
        h0=s.in_c(x); h1=s.d1(h0); h2=s.d2(s.p1(h1)); mm=s.mid(s.p2(h2))
        u2=s.c2(torch.cat([s.u2(mm),h2],1)); u1=s.c1(torch.cat([s.u1(u2),h1],1))
        o=F.softplus(s.out_c(u1)).reshape(B,-1); return o/o.sum(1,keepdim=True)

SG = [2,4,8,16,32,64,128,256,512,1024]
N_TR, N_TE = 1800, 300
FAMS = ["mnist", "blobs-fixed", "blobs-grow"]
res = {}
for fam in FAMS:
    res[fam] = {}
    for n in a.qubits:
        t0=time.time(); side=int(round((2**n)**0.5)); D=2**n
        rng = np.random.default_rng(1234 + a.seed)
        if fam == "mnist":
            arr = IMG[:N_TR+N_TE].copy()
            arr = F.interpolate(torch.from_numpy(arr).unsqueeze(1), size=(side,side),
                                mode="bilinear", align_corners=False).squeeze(1).numpy()
            K = None
        else:
            K = 8 if fam == "blobs-fixed" else max(8, D // 32)
            arr = make_blobs(N_TR+N_TE, side, K, rng)
        P = to_prob(arr, side, D).to(dev)
        Ptr, Pte = P[:N_TR], P[N_TR:]
        deff = (Pte.sqrt().sum(1)**2).mean().item()
        naive = {m: tv(measure(Pte, m), Pte) for m in SG}
        torch.manual_seed(4321 + a.seed)
        mdl = Restorer(side).to(dev); opt = torch.optim.Adam(mdl.parameters(), lr=1e-3)
        for st in range(a.steps):
            li = np.random.randint(len(SG)); m = SG[li]
            idx = torch.randint(0, N_TR, (128,), device=dev); tgt = Ptr[idx]
            ph = measure(tgt, m); lm = torch.full((128,), float(np.log10(m)), device=dev)
            loss = (((mdl(ph, lm) - tgt) * D)**2).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        mdl.eval()
        with torch.no_grad():
            rest = {m: tv(mdl(measure(Pte, m), torch.full((N_TE,), float(np.log10(m)), device=dev)), Pte)
                    for m in SG}
        res[fam][str(n)] = {"side": side, "K": K, "D_eff": deff, "D_eff_over_D": deff/D,
                            "naive": naive, "restored": rest}
        print(f"  {fam:12s} n={n:2d} K={str(K):>5s}  D_eff/D={deff/D:.4f}  "
              f"restored@64={rest[64]:.3f}  naive@64={naive[64]:.3f}  ({time.time()-t0:.0f}s)", flush=True)
        json.dump(res, open(f"{a.out}/intrinsic_s{a.seed}.json","w"), indent=2)

print("\n=== restored TV at m=64 (is the frontier flat in n?) ===")
print(f'{"family":>12} ' + " ".join(f"{'n='+str(n):>8}" for n in a.qubits) + f'{"growth":>9}')
for fam in FAMS:
    v = [res[fam][str(n)]["restored"][64] for n in a.qubits]
    print(f"{fam:>12} " + " ".join(f"{x:>8.3f}" for x in v) + f"{v[-1]/v[0]:>9.2f}x")
