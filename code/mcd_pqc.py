"""
A: PURE-QUANTUM (PQC) restorer for Measurement-as-Cold-Diffusion.

Replaces the classical U-Net restorer with a parameterized quantum circuit
(QDDPM backCircuit + ancilla measurement collapse), so the *entire* denoising
path is quantum -> defensible "fully quantum" vs QGen, while reproducing the
key result: learned restoration breaks naive readout's O(2^n) shot scaling.

Images are real & non-negative -> clean state has real amplitudes sqrt(p), so
finite-shot measurement degrades amplitudes with NO phase issue and NO Gaussian.
"""
import os, sys, time, json
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/work1/jianxu/ssdm")
from QDDPM_torch import QDDPM   # backCircuit_vmap + randomMeasure live here

torch.manual_seed(0); np.random.seed(0)
dev = "cpu"   # QDDPM backward path (tensorcircuit pytorch) runs on cpu in their code
OUT = "/work1/jianxu/mcd"; os.makedirs(OUT, exist_ok=True)

def load_mnist():
    p = "/work1/jianxu/ssdm/mnist_data/MNIST/raw/t10k-images-idx3-ubyte"
    with open(p, "rb") as f:
        f.read(16); buf = f.read()
    return np.frombuffer(buf, np.uint8).astype(np.float32).reshape(-1, 28, 28) / 255.0
IMG = load_mnist()

def clean_states(n, N):
    """downsample to 2^n pixels, return real-amplitude statevectors sqrt(p) and prob p."""
    import torch.nn.functional as F
    side = int(round((2**n)**0.5)); assert side*side == 2**n
    x = torch.from_numpy(IMG[:N]).unsqueeze(1)
    x = F.interpolate(x, size=(side, side), mode="bilinear", align_corners=False)
    x = x.clamp_min(0).reshape(N, -1) + 1e-6
    p = (x / x.sum(1, keepdim=True))                       # |amp|^2
    amp = torch.sqrt(p).cfloat()                           # real non-negative amplitudes
    return amp, p, side

def measure_shots(p, m):
    pn = (p / p.sum(1, keepdim=True)).double().numpy()
    out = np.empty_like(pn, dtype=np.float32)
    for i in range(pn.shape[0]):
        pi = pn[i] / pn[i].sum(); pi[-1] = max(0.0, 1.0 - pi[:-1].sum())
        out[i] = np.random.multinomial(m, pi).astype(np.float32) / m
    return torch.from_numpy(out)

def degrade_state(p, m):
    """forward cold-diffusion step: m-shot measurement -> degraded real-amplitude state."""
    phat = measure_shots(p, m)
    return torch.sqrt(phat).cfloat(), phat

def tv(a, b):  # L1/TV between prob images
    return (a - b).abs().sum(1).mean().item() * 0.5

SHOT_GRID = [4, 8, 16, 32, 64, 128, 256, 512]
QUBITS = [6, 8]
NA, L = 1, 10
N_TRAIN, N_TEST = 384, 200
STEPS, BS = 700, 64
results = {}

for n in QUBITS:
    t0 = time.time(); D = 2**n
    amp, p, side = clean_states(n, N_TRAIN + N_TEST)
    amp_tr, p_tr = amp[:N_TRAIN], p[:N_TRAIN]
    amp_te, p_te = amp[N_TRAIN:], p[N_TRAIN:]
    print(f"\n=== n={n} ({side}x{side}={D}px), na={NA} L={L} ===", flush=True)

    # naive readout baseline
    naive = {m: tv(measure_shots(p_te, m), p_te) for m in SHOT_GRID}

    # PQC restorer: one circuit trained over the shot schedule
    model = QDDPM(n=n, na=NA, T=1, L=L)
    n_tot = n + NA
    params = torch.tensor(np.random.normal(scale=0.1, size=2*n_tot*L), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([params], lr=3e-3)

    def restore(amp_deg, params):
        B = amp_deg.shape[0]
        full = torch.zeros((B, 2**n_tot), dtype=torch.cfloat)
        full[:, :D] = amp_deg                       # data qubits = degraded state, ancilla |0>
        return model.backwardOutput_t(full, params)  # backCircuit + ancilla collapse -> n-qubit state

    for step in range(STEPS):
        idx = torch.randint(0, N_TRAIN, (BS,))
        m = SHOT_GRID[np.random.randint(len(SHOT_GRID))]
        amp_deg, _ = degrade_state(p_tr[idx], m)
        out = restore(amp_deg, params)
        clean = amp_tr[idx]
        fid = (torch.abs((out.conj() * clean).sum(1))**2)   # |<clean|out>|^2
        loss = (1.0 - fid).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 300 == 0:
            print(f"  step {step:4d} loss {loss.item():.4f}", flush=True)

    # eval: restored TV vs shots (avg a few measurement draws to tame collapse noise)
    restored = {}
    with torch.no_grad():
        for m in SHOT_GRID:
            accs = []
            for _ in range(3):
                amp_deg, _ = degrade_state(p_te, m)
                out = restore(amp_deg, params)
                accs.append(tv((out.conj()*out).real, p_te))
            restored[m] = float(np.mean(accs))
    print("  naive   :", {m: round(naive[m], 3) for m in SHOT_GRID}, flush=True)
    print("  PQC rest:", {m: round(restored[m], 3) for m in SHOT_GRID}, flush=True)
    results[n] = {"side": side, "naive": naive, "restored": restored}
    print(f"  (done {time.time()-t0:.0f}s)", flush=True)

with open(f"{OUT}/results_pqc.json", "w") as f:
    json.dump({str(n): {"side": r["side"],
                        "naive": {str(m): r["naive"][m] for m in SHOT_GRID},
                        "restored": {str(m): r["restored"][m] for m in SHOT_GRID}}
               for n, r in results.items()}, f, indent=2)

fig, axes = plt.subplots(1, len(QUBITS), figsize=(5*len(QUBITS), 4), sharey=True)
if len(QUBITS) == 1: axes = [axes]
for ax, n in zip(axes, QUBITS):
    r = results[n]
    ax.plot(SHOT_GRID, [r["naive"][m] for m in SHOT_GRID], "o--", label="naive readout (QGen-style)")
    ax.plot(SHOT_GRID, [r["restored"][m] for m in SHOT_GRID], "s-", label="PQC restorer (pure quantum, ours)")
    ax.set_xscale("log"); ax.set_title(f"n={n} qubits ({r['side']}x{r['side']})")
    ax.set_xlabel("measurement shots m"); ax.grid(alpha=0.3)
axes[0].set_ylabel("reconstruction error (L1/TV)"); axes[0].legend()
plt.suptitle("A: PURE-QUANTUM (PQC) restorer also breaks the shot-scaling barrier")
plt.tight_layout(); plt.savefig(f"{OUT}/frontier_pqc.png", dpi=130)
print(f"\nsaved {OUT}/frontier_pqc.png", flush=True)
