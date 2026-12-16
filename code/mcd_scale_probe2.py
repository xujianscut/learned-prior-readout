"""
E2: Is the pure-quantum expressivity barrier an artifact of small n / small PQC?

The barrier was established at n=8 with one PQC size. A reviewer's first move is
"your circuit was too small / your n was too small". This probe removes both escapes
by growing BOTH n and the PQC together, and by adding a parameter-matched classical
control at every point.

At each n in {8,10,12}, m=32 shots, we report:
  naive        finite-shot readout, no prior                      (the thing to beat)
  teacher      large classical U-Net restorer                     (a good map exists)
  cls-matched  classical MLP with ~ the PQC's parameter count     (is it just param count?)
  PQC-overfit  PQC trained to MEMORIZE 8 fixed pairs (train TV)   (can it represent ANY strong map?)
  PQC-distill  PQC student matching teacher outputs (test TV)     (is the map learnable given the answer?)
for two PQC depths L in {12,24} so the PQC's parameter budget also grows.

Decisive reading:
  if (PQC - cls_matched) gap GROWS with n while PQC-overfit stays ~ naive,
  the barrier is a function-class property, not a small-n or small-budget artifact.
"""
import os, sys, json, time, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "/work1/jianxu/ssdm"); from QDDPM_torch import QDDPM

ap = argparse.ArgumentParser()
ap.add_argument("--qubits", type=int, nargs="+", default=[8, 10, 12])
ap.add_argument("--depths", type=int, nargs="+", default=[12, 24])
ap.add_argument("--m", type=int, default=32)
ap.add_argument("--teacher_steps", type=int, default=700)
ap.add_argument("--overfit_steps", type=int, default=1400)
ap.add_argument("--distill_steps", type=int, default=800)
ap.add_argument("--out", default="/work1/jianxu/mcd/scale")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--gpu", type=int, default=3)
ap.add_argument("--distill_bs", type=int, default=48)
args = ap.parse_args()
torch.manual_seed(args.seed); np.random.seed(args.seed)
gdev = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"   # classical parts
cdev = "cpu"                                                        # PQC (tensorcircuit)
os.makedirs(args.out, exist_ok=True)

def load_mnist():
    p = "/work1/jianxu/ssdm/mnist_data/MNIST/raw/t10k-images-idx3-ubyte"
    with open(p, "rb") as f: f.read(16); buf = f.read()
    return np.frombuffer(buf, np.uint8).astype(np.float32).reshape(-1, 28, 28) / 255.
IMG = load_mnist()

def tv(a, b): return (a - b).abs().sum(1).mean().item() * 0.5
def nparams(mod): return sum(p.numel() for p in mod.parameters())

def measure_shots(pp, mm):
    idx = torch.multinomial(pp, mm, replacement=True)
    out = torch.zeros_like(pp); out.scatter_add_(1, idx, torch.ones_like(idx, dtype=pp.dtype))
    return out / mm

class Teacher(nn.Module):
    def __init__(s, side, D, c=64):
        super().__init__(); s.side, s.D = side, D
        def cb(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())
        s.inc = cb(1, c); s.d1 = cb(c, c); s.p = nn.Conv2d(c, c, 2, 2); s.mid = cb(c, c)
        s.u = nn.ConvTranspose2d(c, c, 2, 2); s.c1 = cb(2*c, c); s.out = nn.Conv2d(c, 1, 3, padding=1)
    def forward(s, ph):
        B = ph.shape[0]; h = s.inc((ph*s.D).view(B,1,s.side,s.side)); h1 = s.d1(h); mm = s.mid(s.p(h1))
        u = s.c1(torch.cat([s.u(mm), h1], 1)); o = F.softplus(s.out(u)).view(B, -1)
        return o / o.sum(1, keepdim=True)

class MatchedClassical(nn.Module):
    """depthwise-separable conv stack sized to land near a target parameter count.
    Same input/output contract as the PQC restorer, so the comparison is apples-to-apples."""
    def __init__(s, side, D, target_params):
        super().__init__(); s.side, s.D = side, D
        # exact parameter count of the stack below: 9c^2 + 20c + 1
        c = 1
        while 9*(c+1)**2 + 20*(c+1) + 1 <= target_params and c < 256:
            c += 1
        s.c = c
        s.b1 = nn.Conv2d(1, c, 3, padding=1); s.b2 = nn.Conv2d(c, c, 3, padding=1)
        s.b3 = nn.Conv2d(c, 1, 3, padding=1)
    def forward(s, ph):
        B = ph.shape[0]; x = (ph*s.D).view(B,1,s.side,s.side)
        h = F.gelu(s.b1(x)); h = F.gelu(s.b2(h)); o = F.softplus(s.b3(h)).view(B,-1)
        return o / o.sum(1, keepdim=True)

results = {}
for n in args.qubits:
    side = int(round((2**n)**0.5)); D = 2**n
    N_TR, N_TE = 512, 256
    x = torch.from_numpy(IMG[:N_TR+N_TE].copy()).unsqueeze(1)
    x = F.interpolate(x, size=(side,side), mode="bilinear", align_corners=False).clamp_min(0).reshape(-1,D)+1e-6
    p = x / x.sum(1, keepdim=True)
    p_tr, p_te = p[:N_TR], p[N_TR:]
    naive = tv(measure_shots(p_te, args.m), p_te)
    print(f"\n{'='*70}\n=== n={n} ({side}x{side}={D})  m={args.m}  naive={naive:.3f} ===", flush=True)
    rec = {"side": side, "naive": naive, "depths": {}}

    # ---- teacher ----
    p_tr_g, p_te_g = p_tr.to(gdev), p_te.to(gdev)
    t0 = time.time(); teacher = Teacher(side, D).to(gdev); opt = torch.optim.Adam(teacher.parameters(), lr=2e-3)
    for s_ in range(args.teacher_steps):
        idx = torch.randint(0, N_TR, (128,), device=gdev); ph = measure_shots(p_tr_g[idx], args.m)
        loss = (((teacher(ph) - p_tr_g[idx])*D)**2).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    teacher.eval()
    with torch.no_grad(): t_te = tv(teacher(measure_shots(p_te_g, args.m)), p_te_g)
    rec["teacher"] = t_te; rec["teacher_params"] = nparams(teacher)
    print(f"  [teacher]  U-Net test TV = {t_te:.3f}  ({nparams(teacher)} params, {time.time()-t0:.0f}s)", flush=True)

    for L in args.depths:
        na = 1; n_tot = n + na; pqc_params = 2*n_tot*L
        print(f"  --- L={L}  (PQC params = {pqc_params}) ---", flush=True)
        d = {"pqc_params": pqc_params}

        # ---- parameter-matched classical control ----
        t0 = time.time(); cm = MatchedClassical(side, D, pqc_params).to(gdev)
        opt = torch.optim.Adam(cm.parameters(), lr=3e-3)
        for s_ in range(args.distill_steps):
            idx = torch.randint(0, N_TR, (128,), device=gdev); ph = measure_shots(p_tr_g[idx], args.m)
            loss = ((cm(ph) - p_tr_g[idx]).abs().sum(1)*0.5).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        cm.eval()
        with torch.no_grad(): cm_te = tv(cm(measure_shots(p_te_g, args.m)), p_te_g)
        d["cls_matched"] = cm_te; d["cls_matched_params"] = nparams(cm)
        print(f"    [cls-matched] test TV = {cm_te:.3f}  ({nparams(cm)} params, {time.time()-t0:.0f}s)", flush=True)

        def make_pqc():
            model = QDDPM(n=n, na=na, T=1, L=L)
            prm = torch.tensor(np.random.normal(scale=0.1, size=pqc_params), dtype=torch.float32, requires_grad=True)
            def restore(amp):
                full = torch.zeros((amp.shape[0], 2**n_tot), dtype=torch.cfloat); full[:, :D] = amp
                return model.backwardOutput_t(full, prm)
            return restore, prm

        # ---- PQC overfit-8 (memorization probe) ----
        t0 = time.time(); restore, prm = make_pqc(); opt = torch.optim.Adam([prm], lr=4e-3)
        of_clean = p_tr[:8]; of_deg = torch.sqrt(measure_shots(of_clean, args.m)).cfloat()
        for s_ in range(args.overfit_steps):
            out = restore(of_deg); pr = (out.conj()*out).real
            loss = ((pr - of_clean).abs().sum(1)*0.5).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if s_ % 200 == 0: print(f"      [ovf] step {s_} train TV {loss.item():.4f}", flush=True)
        d["pqc_overfit8_train"] = loss.item()
        print(f"    [PQC-overfit] memorize-8 train TV = {loss.item():.3f}  ({time.time()-t0:.0f}s)", flush=True)

        # ---- PQC distill from teacher ----
        t0 = time.time(); restore, prm = make_pqc(); opt = torch.optim.Adam([prm], lr=4e-3)
        for s_ in range(args.distill_steps):
            idx = torch.randint(0, N_TR, (args.distill_bs,))
            amp = torch.sqrt(measure_shots(p_tr[idx], args.m)).cfloat()
            with torch.no_grad(): y_t = teacher((amp.conj()*amp).real.to(gdev)).cpu()
            out = restore(amp); pr = (out.conj()*out).real
            loss = ((pr - y_t).abs().sum(1)*0.5).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if s_ % 200 == 0: print(f"      [dst] step {s_} match-teacher TV {loss.item():.4f}", flush=True)
        with torch.no_grad():
            accs = [tv((lambda o: (o.conj()*o).real)(restore(torch.sqrt(measure_shots(p_te, args.m)).cfloat())), p_te)
                    for _ in range(3)]
        d["pqc_distill_test"] = float(np.mean(accs))
        print(f"    [PQC-distill] test TV = {np.mean(accs):.3f}  ({time.time()-t0:.0f}s)", flush=True)
        d["gap_pqc_minus_clsmatched"] = d["pqc_distill_test"] - cm_te
        print(f"    >>> gap (PQC - param-matched classical) = {d['gap_pqc_minus_clsmatched']:+.3f}", flush=True)
        rec["depths"][str(L)] = d
        results[str(n)] = rec
        with open(f"{args.out}/scale_s{args.seed}.json", "w") as f: json.dump(results, f, indent=2)

print(f"\n{'='*70}\n=== SUMMARY (TV, lower better) ===", flush=True)
print(f"{'n':>4} {'L':>4} {'naive':>7} {'teacher':>8} {'cls-match':>10} {'PQC-ovf8':>9} {'PQC-dist':>9} {'gap':>7}", flush=True)
for n in args.qubits:
    if str(n) not in results: continue
    r = results[str(n)]
    for L in args.depths:
        if str(L) not in r["depths"]: continue
        d = r["depths"][str(L)]
        print(f"{n:>4} {L:>4} {r['naive']:>7.3f} {r['teacher']:>8.3f} {d['cls_matched']:>10.3f} "
              f"{d['pqc_overfit8_train']:>9.3f} {d['pqc_distill_test']:>9.3f} {d['gap_pqc_minus_clsmatched']:>+7.3f}", flush=True)
print(f"saved {args.out}/scale_s{args.seed}.json", flush=True)
