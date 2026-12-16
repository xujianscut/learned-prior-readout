"""
Measurement-as-Cold-Diffusion (MCD) -- core mechanism prototype.

Thesis (differentiation from QGen / QSC-Diffusion, ICLR'26 reject):
  QGen forward corruption = ARTIFICIAL classical Gaussian noise (reviewers asked
  "why Gaussian, not quantum noise?") and it dies on "exponential measurement
  shots for readout" with no shots-vs-error-vs-qubit analysis.

  MCD forward corruption = the PHYSICAL quantum measurement itself, at a controlled
  SHOT BUDGET m_t. Born-rule computational-basis sampling, no Gaussian. The shot
  count m IS the cold-diffusion time (Bansal'22: deterministic/physical degradation
  + learned restoration). Fewer shots -> more degraded image.

This script validates the two load-bearing claims:
  (C1) shot count behaves as a monotone noise schedule (error decreases smoothly with m).
  (C2) a learned restoration (manifold prior) recovers images from FAR fewer shots than
       naive readout -> the gap GROWS with qubit number n. This converts QGen's death
       (O(2^n) shots) into a controllable resource frontier = the missing AC analysis.

Restoration here is a small CNN (fast proof that the manifold prior buys shots; the
pure-quantum paper version replaces it with a PQC restorer, QDDPM-style).
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import time, json, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)
OUT = "/work1/jianxu/mcd"; os.makedirs(OUT, exist_ok=True)

# ---------- load MNIST (local raw idx files) ----------
def load_mnist_images(path):
    with open(path, "rb") as f:
        f.read(16)  # magic+dims
        buf = f.read()
    data = np.frombuffer(buf, dtype=np.uint8).astype(np.float32)
    return data.reshape(-1, 28, 28) / 255.0

IMG = load_mnist_images("/work1/jianxu/ssdm/mnist_data/MNIST/raw/t10k-images-idx3-ubyte")
print("MNIST images:", IMG.shape)

def make_prob_images(n_qubits, n_img):
    """downsample MNIST to side x side (side^2 = 2^n) and normalize each to a prob dist."""
    side = int(round((2 ** n_qubits) ** 0.5))
    assert side * side == 2 ** n_qubits, f"n={n_qubits} not a square grid"
    x = torch.from_numpy(IMG[:n_img]).unsqueeze(1)                 # [N,1,28,28]
    x = F.interpolate(x, size=(side, side), mode="bilinear", align_corners=False)
    x = x.clamp_min(0).reshape(n_img, -1)
    x = x + 1e-6                                                   # avoid all-zero
    p = x / x.sum(dim=1, keepdim=True)                             # |amplitude|^2, sum=1
    return p.reshape(n_img, side, side), side

# ---------- forward degradation: finite-shot computational-basis measurement ----------
def measure_shots(p, m):
    """p:[B,D] prob (Born), m shots -> empirical p_hat:[B,D]. Pure quantum readout, no Gaussian."""
    B, D = p.shape
    pn = (p / p.sum(1, keepdim=True)).cpu().double().numpy()
    out = np.empty((B, D), dtype=np.float32)
    for i in range(B):
        pi = pn[i] / pn[i].sum()
        pi[-1] = max(0.0, 1.0 - pi[:-1].sum())   # guard float64 rounding for np.multinomial
        out[i] = np.random.multinomial(m, pi).astype(np.float32) / m
    return torch.from_numpy(out)

# ---------- restoration model (conditional small CNN) ----------
class Restorer(nn.Module):
    """small U-Net; operates in D-scaled space (pixels O(1)) so prob~1e-4 doesn't kill grads."""
    def __init__(self, side):
        super().__init__()
        self.side = side; self.D = side * side
        c = 64
        def cb(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())
        self.in_c  = cb(2, c)
        self.d1    = cb(c, c); self.p1 = nn.Conv2d(c, c, 2, 2)
        self.d2    = cb(c, 2*c); self.p2 = nn.Conv2d(2*c, 2*c, 2, 2)
        self.mid   = cb(2*c, 2*c)
        self.u2    = nn.ConvTranspose2d(2*c, 2*c, 2, 2); self.c2 = cb(4*c, c)
        self.u1    = nn.ConvTranspose2d(c, c, 2, 2);     self.c1 = cb(2*c, c)
        self.out_c = nn.Conv2d(c, 1, 3, padding=1)
    def forward(self, phat, logm):
        B = phat.shape[0]
        cond = logm.view(B, 1, 1, 1).expand(B, 1, self.side, self.side)
        x = torch.cat([(phat * self.D).unsqueeze(1), cond], dim=1)   # D-scaled input
        h0 = self.in_c(x)
        h1 = self.d1(h0); h2 = self.d2(self.p1(h1)); m = self.mid(self.p2(h2))
        u2 = self.c2(torch.cat([self.u2(m), h2], 1))
        u1 = self.c1(torch.cat([self.u1(u2), h1], 1))
        out = F.softplus(self.out_c(u1)).squeeze(1)
        return out / out.sum(dim=(1, 2), keepdim=True)               # back to prob (sum=1)

def err(a, b):  # mean L1 over pixels (total-variation-ish), robust + interpretable
    return (a - b).abs().sum(dim=(1, 2)).mean().item() * 0.5

# ---------- experiment ----------
SHOT_GRID = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
QUBITS = [8, 10, 12]
N_TRAIN, N_TEST = 1800, 300
results = {}

for n in QUBITS:
    t0 = time.time()
    n_img = N_TRAIN + N_TEST
    P, side = make_prob_images(n, n_img)
    Ptr, Pte = P[:N_TRAIN].to(dev), P[N_TRAIN:].to(dev)
    print(f"\n=== n={n} qubits, grid {side}x{side}={2**n} pixels ===")

    # (A) naive readout error vs shots (the QGen-style baseline, no prior)
    naive = {}
    for m in SHOT_GRID:
        ph = measure_shots(Pte.reshape(N_TEST, -1), m).reshape(N_TEST, side, side).to(dev)
        naive[m] = err(ph, Pte)
    print("  naive readout L1:", {m: round(naive[m], 4) for m in SHOT_GRID})

    # (B) train restoration across the shot schedule
    model = Restorer(side).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Ptr_flat = Ptr.reshape(N_TRAIN, -1)
    logm_grid = {m: float(np.log10(m)) for m in SHOT_GRID}
    D = float(2 ** n); STEPS, BS = 1500, 128
    for step in range(STEPS):
        idx = torch.randint(0, N_TRAIN, (BS,))
        m = SHOT_GRID[np.random.randint(len(SHOT_GRID))]
        tgt = Ptr[idx]
        ph = measure_shots(Ptr_flat[idx], m).reshape(BS, side, side).to(dev)
        logm = torch.full((BS,), logm_grid[m], device=dev)
        pred = model(ph, logm)
        loss = (((pred - tgt) * D) ** 2).sum(dim=(1, 2)).mean()   # MSE in D-scaled (O(1)) space
        opt.zero_grad(); loss.backward(); opt.step()
    # (C) restoration error vs shots on held-out test
    restored = {}
    model.eval()
    with torch.no_grad():
        for m in SHOT_GRID:
            ph = measure_shots(Pte.reshape(N_TEST, -1), m).reshape(N_TEST, side, side).to(dev)
            logm = torch.full((N_TEST,), logm_grid[m], device=dev)
            restored[m] = err(model(ph, logm), Pte)
    print("  restored    L1:", {m: round(restored[m], 4) for m in SHOT_GRID})
    results[n] = {"side": side, "naive": naive, "restored": restored}

    # shot-savings @ matched error: find shots each method needs to hit a target L1
    def shots_for(curve, target):
        ok = [m for m in SHOT_GRID if curve[m] <= target]
        return min(ok) if ok else None
    tgt = restored[SHOT_GRID[len(SHOT_GRID)//2]]  # mid restored error as reference
    print(f"  @L1<= {tgt:.3f}: naive needs >= {shots_for(naive,tgt)} shots, "
          f"restored needs >= {shots_for(restored,tgt)} shots")
    print(f"  (n={n} done in {time.time()-t0:.0f}s)")

# ---------- save numbers + frontier figure ----------
with open(f"{OUT}/results.json", "w") as f:
    json.dump({str(n): {"side": r["side"],
                        "naive": {str(m): r["naive"][m] for m in SHOT_GRID},
                        "restored": {str(m): r["restored"][m] for m in SHOT_GRID}}
               for n, r in results.items()}, f, indent=2)

fig, axes = plt.subplots(1, len(QUBITS), figsize=(5*len(QUBITS), 4), sharey=True)
for ax, n in zip(axes, QUBITS):
    r = results[n]
    ax.plot(SHOT_GRID, [r["naive"][m] for m in SHOT_GRID], "o--", label="naive readout (QGen-style)")
    ax.plot(SHOT_GRID, [r["restored"][m] for m in SHOT_GRID], "s-", label="MCD restoration (ours)")
    ax.set_xscale("log"); ax.set_title(f"n={n} qubits ({r['side']}x{r['side']})")
    ax.set_xlabel("measurement shots m  (= cold-diffusion time)"); ax.grid(alpha=0.3)
axes[0].set_ylabel("reconstruction error (L1 / TV)"); axes[0].legend()
plt.suptitle("Measurement-as-Cold-Diffusion: learned restoration breaks the shot-scaling barrier")
plt.tight_layout(); plt.savefig(f"{OUT}/frontier.png", dpi=130)
print(f"\nsaved {OUT}/frontier.png and {OUT}/results.json")

# ---------- qualitative forward-degradation strip (cold-diffusion trajectory) ----------
n = 10; P, side = make_prob_images(n, 8); P = P.to(dev)
ms = [2, 8, 32, 128, 512]
fig, axes = plt.subplots(3, len(ms)+1, figsize=(2*(len(ms)+1), 6))
for r in range(3):
    axes[r,0].imshow(P[r].cpu(), cmap="gray"); axes[r,0].set_title("clean" if r==0 else ""); axes[r,0].axis("off")
    for c, m in enumerate(ms):
        ph = measure_shots(P[r:r+1].reshape(1,-1), m).reshape(side,side)
        axes[r,c+1].imshow(ph, cmap="gray"); axes[r,c+1].axis("off")
        if r==0: axes[r,c+1].set_title(f"m={m}")
plt.suptitle("Forward degradation = finite-shot quantum measurement (no Gaussian)")
plt.tight_layout(); plt.savefig(f"{OUT}/forward_strip.png", dpi=130)
print(f"saved {OUT}/forward_strip.png")
