"""
Quantum-U-Net restorer (stage-1): test whether HIERARCHY + image-matched amplitude
layout + measurement nonlinearity beats the flat hardware-efficient PQC (which was
~identity, only ~3% better than naive readout).

Three non-standard ingredients vs flat PQC:
  (1) Morton/Z-order pixel layout -> high-order qubits = coarse spatial scale,
      low-order qubits = fine detail (quantum-wavelet-like). So pooling the fine
      qubits = literal spatial down-sampling.
  (2) QCNN encoder: weight-shared local conv on scale-adjacent qubit pairs, then
      measurement-POOLING of the finest qubit (hierarchy + nonlinearity).
  (3) decoder: conv layers re-entangle the pooled (collapsed) qubits with the coarse
      register -> "upsample" fine detail back. Fixed 6-qubit statevector throughout.

Compare to naive readout and (printed) flat-PQC A+ numbers, on n=6, m in {16,64}.
"""
import os, sys, time, numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import tensorcircuit as tc
sys.path.insert(0, "/work1/jianxu/ssdm")
K = tc.set_backend("pytorch"); tc.set_dtype("complex64")
torch.manual_seed(0); np.random.seed(0)
OUT = "/work1/jianxu/mcd"

# ---- data ----
def load_mnist():
    p = "/work1/jianxu/ssdm/mnist_data/MNIST/raw/t10k-images-idx3-ubyte"
    with open(p, "rb") as f: f.read(16); buf = f.read()
    return np.frombuffer(buf, np.uint8).astype(np.float32).reshape(-1, 28, 28) / 255.
IMG = load_mnist()
import torch.nn.functional as F
n = 6; side = 8; D = 2**n
N_TR, N_TE = 384, 200; STEPS = 600
MGRID = [16, 64]

# ---- Morton (Z-order) permutation: amplitude index <-> (row,col) interleaved bits ----
def morton_perm(side):
    bits = int(np.log2(side))
    perm = np.zeros(side*side, dtype=np.int64)
    for r in range(side):
        for c in range(side):
            z = 0
            for b in range(bits):
                z |= ((r >> b) & 1) << (2*b+1)
                z |= ((c >> b) & 1) << (2*b)
            perm[z] = r*side + c          # amplitude position z holds pixel (r,c)
    return perm
PERM = morton_perm(side)                  # row-major[PERM] -> morton order

x = torch.from_numpy(IMG[:N_TR+N_TE]).unsqueeze(1)
x = F.interpolate(x, size=(side, side), mode="bilinear", align_corners=False).clamp_min(0).reshape(-1, D)+1e-6
p = (x / x.sum(1, keepdim=True))
p_morton = p[:, PERM]                      # reorder pixels into Morton/qubit-scale order
p_tr, p_te = p_morton[:N_TR], p_morton[N_TR:]

def measure_shots(pp, m):
    pn = (pp/pp.sum(1, keepdim=True)).double().numpy(); out = np.empty_like(pn, np.float32)
    for i in range(pn.shape[0]):
        pi = pn[i]/pn[i].sum(); pi[-1] = max(0., 1.-pi[:-1].sum())
        out[i] = np.random.multinomial(m, pi).astype(np.float32)/m
    return torch.from_numpy(out)
def tv(a, b): return (a-b).abs().sum(1).mean().item()*0.5

# ---- conv layer: weight-shared 2-qubit block on given pairs (tc circuit, vmapped over batch) ----
def conv_circuit(state, theta, pairs):
    c = tc.Circuit(n, inputs=state)
    for (i, j) in pairs:
        c.ry(i, theta=theta[0]); c.ry(j, theta=theta[1])
        c.cnot(i, j)
        c.ry(i, theta=theta[2]); c.ry(j, theta=theta[3])
        c.rz(i, theta=theta[4]); c.rz(j, theta=theta[5])
    return c.state()

# ---- measurement pooling: collapse qubit q (computational basis), keep 6-qubit vector ----
def pool(state, q):
    B = state.shape[0]
    sv = state.reshape(B, *([2]*n))
    idx = [slice(None)]*(n+1); idx[q+1] = 0
    amp0 = sv[tuple(idx)].reshape(B, -1)
    p0 = (amp0.abs()**2).sum(1)                       # prob qubit q = 0
    r = torch.rand(B)
    res = (r > p0).long()                             # sampled outcome
    mask = torch.ones(B, 2, dtype=state.dtype)
    mask[torch.arange(B), 1-res] = 0.0                # keep chosen branch
    sv = sv * mask.reshape(B, *([1]*q), 2, *([1]*(n-q-1)))
    sv = sv.reshape(B, D)
    sv = sv / torch.linalg.norm(sv, dim=1, keepdim=True)
    return sv

PAIRS_FINE = [(4,5),(2,3),(0,1)]
PAIRS_MIX  = [(0,2),(2,4),(1,3),(3,5)]     # cross-scale entangling

class QUNet:
    """encoder: conv -> pool q5 -> conv -> pool q4 ; bottleneck conv ; decoder: re-entangle q4,q5."""
    def __init__(self):
        self.nth = 6
        self.layers = ["c_fine","p5","c_mix","p4","c_coarse","c_up4","c_up5","c_out"]
        self.np_ = {l: 6 for l in ["c_fine","c_mix","c_coarse","c_up4","c_up5","c_out"]}
    def init_params(self):
        return {l: torch.tensor(np.random.normal(scale=0.1, size=6), dtype=torch.float32, requires_grad=True)
                for l in self.np_}
    def forward(self, state, P):
        cf = K.vmap(lambda s: conv_circuit(s, P["c_fine"], PAIRS_FINE), vectorized_argnums=0)
        state = cf(state); state = pool(state, 5)
        cm = K.vmap(lambda s: conv_circuit(s, P["c_mix"], PAIRS_MIX), vectorized_argnums=0)
        state = cm(state); state = pool(state, 4)
        cc = K.vmap(lambda s: conv_circuit(s, P["c_coarse"], [(0,1),(0,2),(1,3)]), vectorized_argnums=0)
        state = cc(state)
        u4 = K.vmap(lambda s: conv_circuit(s, P["c_up4"], [(2,4),(0,4),(3,4)]), vectorized_argnums=0)
        state = u4(state)
        u5 = K.vmap(lambda s: conv_circuit(s, P["c_up5"], [(3,5),(1,5),(4,5)]), vectorized_argnums=0)
        state = u5(state)
        co = K.vmap(lambda s: conv_circuit(s, P["c_out"], PAIRS_FINE), vectorized_argnums=0)
        state = co(state)
        return state

qun = QUNet()
print(f"[Q-U-Net] n={n} Morton layout, conv/pool hierarchy, params={sum(qun.np_.values())}", flush=True)
naive = {m: tv(measure_shots(p_te, m), p_te) for m in MGRID}
restored = {}
for m in MGRID:
    P = qun.init_params(); opt = torch.optim.Adam(list(P.values()), lr=4e-3); t0 = time.time()
    for s in range(STEPS):
        idx = torch.randint(0, N_TR, (48,))
        amp_deg = torch.sqrt(measure_shots(p_tr[idx], m)).cfloat()
        out = qun.forward(amp_deg, P)
        pr = (out.conj()*out).real
        loss = ((pr - p_tr[idx]).abs().sum(1)*0.5).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 150 == 0: print(f"  m={m} step {s} loss {loss.item():.4f}", flush=True)
    with torch.no_grad():
        accs = []
        for _ in range(3):
            amp_deg = torch.sqrt(measure_shots(p_te, m)).cfloat()
            out = qun.forward(amp_deg, P); accs.append(tv((out.conj()*out).real, p_te))
        restored[m] = float(np.mean(accs))
    print(f"  >> m={m}: naive {naive[m]:.3f} | Q-U-Net {restored[m]:.3f}  ({time.time()-t0:.0f}s)", flush=True)

print("naive    :", {m: round(naive[m],3) for m in MGRID}, flush=True)
print("Q-U-Net  :", {m: round(restored[m],3) for m in MGRID}, flush=True)
print("(flat PQC A+ ref: m=16 0.329, m=64 0.173)", flush=True)
