"""E5b: can a generic learned restorer reach the oracle-MLE frontier on k=1 families?
Uses ground states cached by mcd_param.py. Variants differ only in loss / width / steps."""
import json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=3)
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--fam", default="tfim_u")
ap.add_argument("--loss", default="ce", choices=["mse", "ce"])
ap.add_argument("--width", type=int, default=1024)
ap.add_argument("--bottleneck", type=int, default=0)
ap.add_argument("--steps", type=int, default=8000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="/work1/jianxu/mcd/param")
a = ap.parse_args()
dev = f"cuda:{a.gpu}"; torch.manual_seed(a.seed); np.random.seed(a.seed)
n = a.n; D = 2 ** n; N_TR = 1000
SG = [2 ** j for j in range(1, 13)]
z = np.load(f"{a.out}/gs_{a.fam}_n{n}.npz")
P = torch.from_numpy(z["P"]).to(dev); Ptr, Pte = P[:N_TR], P[N_TR:]

def measure(p, m):
    i = torch.multinomial(p, m, replacement=True); o = torch.zeros_like(p)
    o.scatter_add_(1, i, torch.ones_like(i, dtype=p.dtype)); return o / m
def tv(x, y): return (x - y).abs().sum(1).mean().item() * 0.5

class MLPR(nn.Module):
    def __init__(s, D, w, b):
        super().__init__()
        mid = [nn.Linear(w, b), nn.Linear(b, w), nn.GELU()] if b else [nn.Linear(w, w), nn.GELU()]
        s.net = nn.Sequential(nn.Linear(D + 1, w), nn.GELU(), *mid, nn.Linear(w, w), nn.GELU(), nn.Linear(w, D))
        s.D = D
    def forward(s, ph, lm):  # returns log-probabilities
        return F.log_softmax(s.net(torch.cat([ph * s.D, lm.unsqueeze(1)], 1)), 1)

mdl = MLPR(D, a.width, a.bottleneck).to(dev)
opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps, pct_start=0.05)
t0 = time.time()
for st in range(a.steps):
    m = SG[np.random.randint(len(SG))]
    tgt = Ptr[torch.randint(0, N_TR, (256,), device=dev)]
    lq = mdl(measure(tgt, m), torch.full((256,), float(np.log10(m)), device=dev))
    if a.loss == "ce": loss = -(tgt * lq).sum(1).mean()
    else: loss = (((lq.exp() - tgt) * D) ** 2).sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
mdl.eval()
with torch.no_grad():
    cur = {m: tv(mdl(measure(Pte, m), torch.full((len(Pte),), float(np.log10(m)), device=dev)).exp(), Pte) for m in SG}
tag = f"{a.fam}_n{n}_{a.loss}_w{a.width}_b{a.bottleneck}_st{a.steps}_s{a.seed}"
json.dump(cur, open(f"{a.out}/v2_{tag}.json", "w"))
print(tag, " ".join(f"{m}:{cur[m]:.3f}" for m in (16, 64, 256, 1024)), f"({time.time()-t0:.0f}s)", flush=True)
