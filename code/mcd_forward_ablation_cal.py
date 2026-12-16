"""
E1: Is the measurement forward process REPLACEABLE by a classical cold-diffusion corruption?

This is the control the paper needs. We do NOT assume the answer.

Setup: identical data, identical restorer architecture, identical training budget.
Only the FORWARD corruption family changes. All families are SEVERITY-MATCHED:
for each of 10 target naive-TV levels, we solve for the family's severity parameter
that reproduces that exact naive error. So every family sees the same degradation
ladder measured in reconstruction error -- only its *structure* differs.

Families
  shot     multinomial(m, p)/m           <- ours: Born-rule finite-shot readout
  poisson  Poisson(m*p)/m                <- the "it's just counting noise" null
  gauss    p + sigma*N(0,1)              <- QGen's choice (artificial Gaussian)
  blur     Gaussian blur, width w        <- Bansal cold diffusion
  mask     Bernoulli pixel dropout r     <- masking cold diffusion

Three readouts:
 (a) RESOURCE: for counting families the severity IS a budget you pay for (shots).
     How does the shot budget needed for a fixed error scale with n? Do the
     non-counting families have any n-dependent cost at all? (predicted: no --
     which is exactly the cost QGen's Gaussian forward silently assumes away.)
 (b) RESTORATION: is the flat, n-independent restored frontier specific to the
     measurement forward, or does every severity-matched family get it?
     (predicted: generic -> then restoration flatness is NOT the quantum claim.)
 (c) TRANSFER: train the restorer on family A, test on family B. If corruptions
     are interchangeable the matrix is flat; if the measurement corruption has
     distinct structure, the diagonal wins. This is the sharpest test.
"""
import os, sys, json, time, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=2)
ap.add_argument("--qubits", type=int, nargs="+", default=[8, 10, 12])
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--out", default="/work1/jianxu/mcd/nmi_rev2/ablation_cal")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

dev = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
torch.manual_seed(args.seed); np.random.seed(args.seed)
os.makedirs(args.out, exist_ok=True)

# ---------------- data ----------------
def load_mnist():
    p = "/work1/jianxu/ssdm/mnist_data/MNIST/raw/t10k-images-idx3-ubyte"
    with open(p, "rb") as f:
        f.read(16); buf = f.read()
    return np.frombuffer(buf, np.uint8).astype(np.float32).reshape(-1, 28, 28) / 255.
IMG = load_mnist()

def make_prob(n, n_img):
    side = int(round((2 ** n) ** 0.5)); assert side * side == 2 ** n
    x = torch.from_numpy(IMG[:n_img].copy()).unsqueeze(1)
    x = F.interpolate(x, size=(side, side), mode="bilinear", align_corners=False)
    x = x.clamp_min(0).reshape(n_img, -1) + 1e-6
    return (x / x.sum(1, keepdim=True)), side

def tv(a, b):  # total variation distance, the paper's error metric
    return (a - b).abs().sum(1).mean().item() * 0.5

# ---------------- forward corruption families ----------------
def _renorm(x):
    x = x.clamp_min(0) + 1e-12
    return x / x.sum(1, keepdim=True)

def c_shot(p, s):
    m = max(1, int(round(s)))
    idx = torch.multinomial(p, m, replacement=True)
    out = torch.zeros_like(p)
    out.scatter_add_(1, idx, torch.ones_like(idx, dtype=p.dtype))
    return out / m

def c_poisson(p, s):
    m = max(1.0, float(s))
    return _renorm(torch.poisson(m * p))

def c_gauss(p, s):
    return _renorm(p + s * torch.randn_like(p))

_blur_cache = {}
def c_blur(p, s, side=None):
    w = max(1e-3, float(s))
    k = int(2 * round(3 * w) + 1); k = max(3, min(k, side - 1 if side % 2 == 0 else side))
    key = (w, k, side, p.device)
    if key not in _blur_cache:
        ax = torch.arange(k, dtype=torch.float32, device=p.device) - (k - 1) / 2
        g = torch.exp(-(ax ** 2) / (2 * w * w)); g = g / g.sum()
        _blur_cache[key] = (g.view(1, 1, 1, k), g.view(1, 1, k, 1))
    gx, gy = _blur_cache[key]
    im = p.view(-1, 1, side, side)
    im = F.conv2d(F.pad(im, (k // 2, k // 2, 0, 0), mode="reflect"), gx)
    im = F.conv2d(F.pad(im, (0, 0, k // 2, k // 2), mode="reflect"), gy)
    return _renorm(im.reshape(p.shape[0], -1))

def c_mask(p, s):
    r = float(np.clip(s, 0.0, 0.999))
    keep = (torch.rand_like(p) > r).to(p.dtype)
    return _renorm(p * keep)

FAMILIES = ["shot", "poisson", "gauss", "blur", "mask"]
# (severity search range, is severity a *decreasing* function of error?)
SEV_RANGE = {
    "shot":    (1.0, 4.0e6, True),    # more shots -> less error
    "poisson": (1.0, 4.0e6, True),
    "gauss":   (1e-9, 1.0,  False),   # more sigma  -> more error
    "blur":    (1e-2, 64.0, False),
    "mask":    (1e-4, 0.999, False),
}
def apply_corrupt(fam, p, s, side):
    if fam == "shot":    return c_shot(p, s)
    if fam == "poisson": return c_poisson(p, s)
    if fam == "gauss":   return c_gauss(p, s)
    if fam == "blur":    return c_blur(p, s, side)
    if fam == "mask":    return c_mask(p, s)
    raise ValueError(fam)

# common degradation ladder, in naive-TV units (identical for every family and every n)
LEVELS = [0.95, 0.88, 0.78, 0.66, 0.54, 0.43, 0.33, 0.24, 0.17, 0.12]

def solve_severity(fam, p, side, target, iters=34):
    """bisect the family's severity parameter to reproduce `target` naive TV."""
    lo, hi, decreasing = SEV_RANGE[fam]
    log = fam in ("shot", "poisson", "blur")
    def err_at(s):
        e = [tv(apply_corrupt(fam, p, s, side), p) for _ in range(2)]
        return float(np.mean(e))
    for _ in range(iters):
        mid = float(np.exp((np.log(lo) + np.log(hi)) / 2)) if log else (lo + hi) / 2
        e = err_at(mid)
        # want e == target
        if (e > target) == decreasing:   # too much error, and more severity-param reduces error
            lo = mid
        else:
            hi = mid
    s = float(np.exp((np.log(lo) + np.log(hi)) / 2)) if log else (lo + hi) / 2
    return s, err_at(s)

# ---------------- restorer (identical for every family) ----------------
class Restorer(nn.Module):
    def __init__(self, side):
        super().__init__()
        self.side = side; self.D = side * side; c = 64
        def cb(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())
        self.in_c = cb(2, c)
        self.d1 = cb(c, c);   self.p1 = nn.Conv2d(c, c, 2, 2)
        self.d2 = cb(c, 2*c); self.p2 = nn.Conv2d(2*c, 2*c, 2, 2)
        self.mid = cb(2*c, 2*c)
        self.u2 = nn.ConvTranspose2d(2*c, 2*c, 2, 2); self.c2 = cb(4*c, c)
        self.u1 = nn.ConvTranspose2d(c, c, 2, 2);     self.c1 = cb(2*c, c)
        self.out_c = nn.Conv2d(c, 1, 3, padding=1)
    def forward(self, phat, lvl):
        B = phat.shape[0]
        cond = lvl.view(B, 1, 1, 1).expand(B, 1, self.side, self.side)
        x = torch.cat([(phat * self.D).view(B, 1, self.side, self.side), cond], 1)
        h0 = self.in_c(x); h1 = self.d1(h0); h2 = self.d2(self.p1(h1)); mm = self.mid(self.p2(h2))
        u2 = self.c2(torch.cat([self.u2(mm), h2], 1))
        u1 = self.c1(torch.cat([self.u1(u2), h1], 1))
        o = F.softplus(self.out_c(u1)).reshape(B, -1)
        return o / o.sum(1, keepdim=True)

N_TR, N_TE, N_CAL = 1800, 300, 300   # calibration images are disjoint from training and test
results = {}

for n in args.qubits:
    t0 = time.time()
    P, side = make_prob(n, N_TR + N_TE + N_CAL)
    Ptr, Pte, Pcal = P[:N_TR].to(dev), P[N_TR:N_TR + N_TE].to(dev), P[N_TR + N_TE:].to(dev)
    assert len(Pcal) == N_CAL and len(Pte) == N_TE
    D = 2 ** n
    print(f"\n{'='*72}\n=== n={n}  ({side}x{side} = {D} outcomes) ===", flush=True)

    # ---- severity matching on a held-out CALIBRATION set ----
    sev, naive_hit, naive_test = {}, {}, {}
    for fam in FAMILIES:
        sev[fam], naive_hit[fam], naive_test[fam] = [], [], []
        for tgt in LEVELS:
            s, e = solve_severity(fam, Pcal, side, tgt)
            sev[fam].append(s); naive_hit[fam].append(e)
            naive_test[fam].append(float(np.mean([tv(apply_corrupt(fam, Pte, s, side), Pte) for _ in range(2)])))
        rng = f"{sev[fam][0]:.3g}..{sev[fam][-1]:.3g}"
        mx = max(abs(a - b) for a, b in zip(naive_hit[fam], LEVELS))
        print(f"  [match] {fam:8s} severity {rng:22s}  max|naive-target| = {mx:.4f}", flush=True)

    # ---- train one restorer per family ----
    models, restored = {}, {}
    for fam in FAMILIES:
        torch.manual_seed(1234+args.seed)
        model = Restorer(side).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for step in range(args.steps):
            li = np.random.randint(len(LEVELS))
            idx = torch.randint(0, N_TR, (128,), device=dev)
            tgt = Ptr[idx]
            with torch.no_grad():
                ph = apply_corrupt(fam, tgt, sev[fam][li], side)
            lvl = torch.full((128,), li / (len(LEVELS) - 1.), device=dev)
            loss = (((model(ph, lvl) - tgt) * D) ** 2).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval(); models[fam] = model
        with torch.no_grad():
            restored[fam] = [tv(model(apply_corrupt(fam, Pte, sev[fam][li], side),
                                    torch.full((N_TE,), li / (len(LEVELS) - 1.), device=dev)), Pte)
                             for li in range(len(LEVELS))]
        print(f"  [train] {fam:8s} restored TV = {[round(v,3) for v in restored[fam]]}", flush=True)

    # ---- (c) cross-family transfer at a mid level ----
    MID = 6   # naive TV ~ 0.33
    transfer = {}
    with torch.no_grad():
        for ftr in FAMILIES:
            transfer[ftr] = {}
            for fte in FAMILIES:
                ph = apply_corrupt(fte, Pte, sev[fte][MID], side)
                lvl = torch.full((N_TE,), MID / (len(LEVELS) - 1.), device=dev)
                transfer[ftr][fte] = tv(models[ftr](ph, lvl), Pte)
    print(f"  [transfer @ naive={LEVELS[MID]}]  rows=train, cols=test", flush=True)
    print(f"    {'':10s}" + "".join(f"{f:>10s}" for f in FAMILIES), flush=True)
    for ftr in FAMILIES:
        print(f"    {ftr:10s}" + "".join(f"{transfer[ftr][fte]:>10.3f}" for fte in FAMILIES), flush=True)

    results[str(n)] = {"side": side, "levels": LEVELS, "severity": sev,
                       "naive_hit": naive_hit, "naive_test": naive_test, "restored": restored, "transfer": transfer}
    with open(f"{args.out}/ablation_s{args.seed}.json", "w") as f: json.dump(results, f, indent=2)
    print(f"  (n={n} done in {time.time()-t0:.0f}s)", flush=True)

# ---------------- (a) resource scaling summary ----------------
print(f"\n{'='*72}\n=== (a) RESOURCE: severity needed for a fixed naive error, vs n ===", flush=True)
for li, lv in enumerate(LEVELS):
    row = " | ".join(f"{fam} " + ",".join(f"{results[str(n)]['severity'][fam][li]:.3g}" for n in args.qubits)
                     for fam in FAMILIES)
    print(f"  naive={lv:.2f}: {row}", flush=True)
print(f"\n(qubit order in each cell: {args.qubits})", flush=True)
print(f"saved {args.out}/ablation.json", flush=True)
