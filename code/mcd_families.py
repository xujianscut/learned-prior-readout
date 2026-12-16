"""E4: the frontier on a structured Born-distribution family and on a second real dataset.

Referee: the evidence is local -- n<=12 and essentially MNIST. The most on-target
answer is not another image set but the object this pipeline actually targets, a
family of genuine Born distributions. We use ground states of a disordered
transverse-field Ising chain,
    H = -sum_i J_i Z_i Z_{i+1} - sum_i h_i X_i,
whose ground-state amplitudes give p_x = |<x|psi_0>|^2 on 2^n outcomes. These are
real quantum states, not images reinterpreted as distributions, and they are far from
the smooth low-frequency structure a convolutional prior likes. Fashion-MNIST is
included as a second real image family.
"""
import os, sys, json, time, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=3)
ap.add_argument("--qubits", type=int, nargs="+", default=[8, 10, 12])
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="/work1/jianxu/mcd/families")
a = ap.parse_args()
dev = f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu"
torch.manual_seed(a.seed); np.random.seed(a.seed)
os.makedirs(a.out, exist_ok=True)

# ---------------- TFIM ground-state Born distributions ----------------
_sx = sp.csr_matrix(np.array([[0,1],[1,0]], float))
_sz = sp.csr_matrix(np.array([[1,0],[0,-1]], float))
_id = sp.identity(2, format="csr")

def _op_at(op, i, n):
    m = sp.identity(1, format="csr")
    for k in range(n):
        m = sp.kron(m, op if k == i else _id, format="csr")
    return m

def tfim_born(n, n_samples, rng):
    """Ground-state Born distributions of a disordered TFIM chain, one per sample."""
    D = 2**n
    XS = [_op_at(_sx, i, n) for i in range(n)]
    ZZ = [_op_at(_sz, i, n) @ _op_at(_sz, (i+1) % n, n) for i in range(n)]
    out = np.empty((n_samples, D), np.float32)
    for s in range(n_samples):
        J = rng.uniform(0.5, 1.5, n)         # disordered couplings
        h = rng.uniform(0.2, 1.8, n)         # disordered transverse fields
        H = -sum(J[i]*ZZ[i] for i in range(n)) - sum(h[i]*XS[i] for i in range(n))
        w, v = eigsh(H, k=1, which="SA", maxiter=5000, tol=1e-7)
        psi = v[:, 0]
        out[s] = (psi**2).astype(np.float32)
    return out

def load_idx(path):
    with open(path, "rb") as f: f.read(16); buf = f.read()
    return np.frombuffer(buf, np.uint8).astype(np.float32).reshape(-1, 28, 28) / 255.

def resample(arr, side):
    return F.interpolate(torch.from_numpy(arr).unsqueeze(1), size=(side, side),
                         mode="bilinear", align_corners=False).squeeze(1).numpy()

def measure(p, m):
    i = torch.multinomial(p, m, replacement=True); o = torch.zeros_like(p)
    o.scatter_add_(1, i, torch.ones_like(i, dtype=p.dtype)); return o / m
def tv(x, y): return (x - y).abs().sum(1).mean().item() * 0.5

class Restorer(nn.Module):
    """Same architecture as the image experiments. For the TFIM family the 2^n outcomes
    have no spatial meaning, so we also report an MLP of matched size -- a convolutional
    prior should not be assumed appropriate for quantum data."""
    def __init__(s, side):
        super().__init__(); s.side, s.D = side, side*side; c = 64
        def cb(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())
        s.in_c=cb(2,c); s.d1=cb(c,c); s.p1=nn.Conv2d(c,c,2,2)
        s.d2=cb(c,2*c); s.p2=nn.Conv2d(2*c,2*c,2,2); s.mid=cb(2*c,2*c)
        s.u2=nn.ConvTranspose2d(2*c,2*c,2,2); s.c2=cb(4*c,c)
        s.u1=nn.ConvTranspose2d(c,c,2,2); s.c1=cb(2*c,c); s.out_c=nn.Conv2d(c,1,3,padding=1)
    def forward(s, ph, lm):
        B=ph.shape[0]; cond=lm.view(B,1,1,1).expand(B,1,s.side,s.side)
        x=torch.cat([(ph*s.D).view(B,1,s.side,s.side),cond],1)
        h0=s.in_c(x); h1=s.d1(h0); h2=s.d2(s.p1(h1)); mm=s.mid(s.p2(h2))
        u2=s.c2(torch.cat([s.u2(mm),h2],1)); u1=s.c1(torch.cat([s.u1(u2),h1],1))
        o=F.softplus(s.out_c(u1)).reshape(B,-1); return o/o.sum(1,keepdim=True)

class MLPRestorer(nn.Module):
    """Permutation-agnostic baseline for the non-spatial (quantum) family."""
    def __init__(s, D, w=512):
        super().__init__(); s.D=D
        s.net=nn.Sequential(nn.Linear(D+1,w), nn.GELU(), nn.Linear(w,w), nn.GELU(), nn.Linear(w,D))
    def forward(s, ph, lm):
        o=F.softplus(s.net(torch.cat([ph*s.D, lm.unsqueeze(1)],1))); return o/o.sum(1,keepdim=True)

SG=[2,4,8,16,32,64,128,256,512,1024]
res={}
for fam in ["tfim", "fashion", "mnist"]:
    res[fam]={}
    for n in a.qubits:
        t0=time.time(); side=int(round((2**n)**0.5)); D=2**n
        rng=np.random.default_rng(99+a.seed)
        if fam=="tfim":
            N_TR,N_TE=600,200
            P=torch.from_numpy(tfim_born(n, N_TR+N_TE, rng))
            arch=["conv","mlp"]
        else:
            N_TR,N_TE=1800,300
            root=("/work1/jianxu/qshot/data/FashionMNIST/raw" if fam=="fashion"
                  else "/work1/jianxu/ssdm/mnist_data/MNIST/raw")
            img=load_idx(f"{root}/t10k-images-idx3-ubyte")[:N_TR+N_TE].copy()
            P=torch.from_numpy(resample(img, side)).reshape(-1,D).clamp_min(0)+1e-6
            P=P/P.sum(1,keepdim=True); arch=["conv"]
        P=(P/P.sum(1,keepdim=True)).to(dev)
        Ptr,Pte=P[:N_TR],P[N_TR:]
        deff=(Pte.sqrt().sum(1)**2).mean().item()
        naive={m: tv(measure(Pte,m),Pte) for m in SG}
        row={"side":side,"D_eff_over_D":deff/D,"naive":naive,"n_train":N_TR}
        for ar in arch:
            torch.manual_seed(7+a.seed)
            mdl=(Restorer(side) if ar=="conv" else MLPRestorer(D)).to(dev)
            opt=torch.optim.Adam(mdl.parameters(), lr=1e-3)
            for st in range(a.steps):
                m=SG[np.random.randint(len(SG))]
                idx=torch.randint(0,N_TR,(128,),device=dev); tgt=Ptr[idx]
                ph=measure(tgt,m); lm=torch.full((128,),float(np.log10(m)),device=dev)
                loss=(((mdl(ph,lm)-tgt)*D)**2).sum(1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            mdl.eval()
            with torch.no_grad():
                row[f"restored_{ar}"]={m: tv(mdl(measure(Pte,m),
                    torch.full((N_TE,),float(np.log10(m)),device=dev)),Pte) for m in SG}
            print(f"  {fam:8s} n={n:2d} {ar:4s}  D_eff/D={deff/D:.3f}  "
                  f"naive@64={naive[64]:.3f}  restored@64={row[f'restored_{ar}'][64]:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        res[fam][str(n)]=row
        json.dump(res, open(f"{a.out}/families_s{a.seed}.json","w"), indent=2)

print("\n=== restored TV at m=64: does the frontier stay flat off MNIST? ===")
print(f'{"family":>10} {"arch":>5} ' + " ".join(f"{'n='+str(n):>8}" for n in a.qubits) + f'{"growth":>9}')
for fam in res:
    for ar in ("conv","mlp"):
        k=f"restored_{ar}"
        if k not in res[fam][str(a.qubits[0])]: continue
        v=[res[fam][str(n)][k][64] for n in a.qubits]
        print(f'{fam:>10} {ar:>5} ' + " ".join(f"{x:>8.3f}" for x in v) + f"{v[-1]/v[0]:>8.2f}x")
