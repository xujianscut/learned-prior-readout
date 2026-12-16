"""Retrain the restorer of Fig. 4 (same recipe and seeds as mcd_param.py) and evaluate it,
the library posterior mean and the linear estimator on the SAME measurement draws, keeping
per-state errors for paired statistics.
Usage: python paired_all.py CACHE_DIR FAMILY N SEED GPU OUT_DIR"""
import sys, json, time
from pathlib import Path
cache, fam, n, seed, gpu, outd = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), Path(sys.argv[6])
sys.argv = ['mcd_param.py', '--gpu', str(gpu), '--n', str(n), '--out', str(cache)]
sys.path.insert(0, '/work1/jianxu/mcd')
from mcd_param import MLPR, ConvR, measure, SG, torch, np
outd.mkdir(parents=True, exist_ok=True)
dev = f'cuda:{gpu}'; torch.set_num_threads(2)
D = 2 ** n; side = int(round(D ** 0.5)); assert side * side == D
STEPS, R = 8000, 32
P = torch.from_numpy(np.load(cache / f'gs_{fam}_n{n}.npz')['P']).to(dev)
assert P.shape == (1200, D), P.shape
Ptr, Pte = P[:1000], P[1000:]
# same RNG sequence as mcd_param.py: np seeded per family; for MNIST the MLP trains first
torch.manual_seed(seed); np.random.seed(seed)
if fam == 'mnist':
    for _ in range(STEPS): np.random.randint(len(SG))
torch.manual_seed(100 + seed)
mdl = (ConvR(side) if fam == 'mnist' else MLPR(D)).to(dev)
opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=STEPS, pct_start=0.05)
t0 = time.time()
for st in range(STEPS):
    m = SG[np.random.randint(len(SG))]
    tgt = Ptr[torch.randint(0, 1000, (256,), device=dev)]
    lm = torch.full((256,), float(np.log10(m)), device=dev)
    loss = -(tgt * mdl(measure(tgt, m), lm)).sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
print(fam, n, seed, 'trained', round(time.time() - t0), 's', flush=True)
mdl.eval()
mu = Ptr.double().mean(0); A = (Ptr.double() - mu) / 1000 ** .5
B = A / mu.clamp_min(1e-25); ev, V = torch.linalg.eigh(B @ A.T)
mu, dec, enc, ev = mu.float(), (V.T @ A).float(), (B.T @ V).float(), ev.float()
L = Ptr.clamp_min(1e-30).log().T.contiguous()
torch.manual_seed(32100 + n)           # identical draws for every seed of this (family, n)
out = {}
with torch.no_grad():
    for m in SG:
        err = []
        for _ in range(R):
            ph = measure(Pte, m); c = ph * m
            net = mdl(ph, torch.full((200,), float(np.log10(m)), device=dev)).exp()
            lib = torch.softmax(c @ L, 1) @ Ptr
            lin = (mu + (((c - m * mu) @ enc) / (1 + (m - 1) * ev)) @ dec).clamp_min(0)
            lin = lin / lin.sum(1, keepdim=True)
            err.append(torch.stack([(q - Pte).abs().sum(1) * 0.5 for q in (net, lib, lin)]))
        out[str(m)] = torch.stack(err).cpu().numpy().astype(np.float32)   # R x 3 x 200
        print(m, out[str(m)].mean((0, 2)).round(4), flush=True)
np.savez_compressed(outd / f'paired_{fam}_n{n}_s{seed}.npz', **out)
