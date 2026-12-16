"""
B: full PURE-QUANTUM generative loop for Measurement-as-Cold-Diffusion.

Forward (cold-diffusion via measurement): a DECREASING shot schedule
  m_0=inf (clean) > m_1 > ... > m_T  degrades each digit state psi=sqrt(p) by
  finite-shot computational-basis measurement.  Terminal ensemble X_diff[T] =
  few-shot measurement of the data -> sparse, data-independent-ish prior that is
  cheaply SAMPLABLE: draw m_T pixels ~ average image.  No Gaussian, no random
  unitary scrambling -- the corruption IS the quantum measurement.

Reverse (pure quantum): QDDPM backCircuit (PQC) + ancilla measurement collapse,
  trained divide-and-conquer to invert each forward step (naturalDistance loss).
  Sampling the prior + running the reverse chain generates new digit images.
"""
import os, sys, time, numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/work1/jianxu/ssdm")
from QDDPM_torch import QDDPM, naturalDistance

torch.manual_seed(0); np.random.seed(0)
OUT = "/work1/jianxu/mcd"; os.makedirs(OUT, exist_ok=True)

# ---- data: MNIST 0/1, 8x8 = 6 qubits ----
def load_mnist():
    base = "/work1/jianxu/ssdm/mnist_data/MNIST/raw"
    with open(base+"/t10k-images-idx3-ubyte","rb") as f: f.read(16); im=f.read()
    with open(base+"/t10k-labels-idx1-ubyte","rb") as f: f.read(8); lb=f.read()
    X = np.frombuffer(im,np.uint8).astype(np.float32).reshape(-1,28,28)/255.
    y = np.frombuffer(lb,np.uint8)
    return X, y
IMGS, LBL = load_mnist()

n, na, L = 6, 1, 6
D = 2**n; side = int(round(D**0.5))
T = 5
Ndata = int(os.environ.get("MCD_NDATA","128"))
EPOCHS = int(os.environ.get("MCD_EPOCHS","160"))
SHOTS = np.round(np.exp(np.linspace(np.log(256), np.log(4), T))).astype(int)  # m_1..m_T decreasing
print(f"[MCD-gen] n={n} T={T} L={L} Ndata={Ndata} shot-schedule={list(SHOTS)}", flush=True)

import torch.nn.functional as F
sel = np.where((LBL==0)|(LBL==1))[0][:Ndata]
x = torch.from_numpy(IMGS[sel]).unsqueeze(1)
x = F.interpolate(x, size=(side,side), mode="bilinear", align_corners=False).clamp_min(0).reshape(Ndata,-1)+1e-6
p_data = (x / x.sum(1,keepdim=True))                      # |amp|^2
amp_data = torch.sqrt(p_data).cfloat()
avg_p = p_data.mean(0)                                    # average image -> prior source

def measure_shots(p, m):
    pn = (p/p.sum(1,keepdim=True)).double().numpy(); out=np.empty_like(pn,np.float32)
    for i in range(pn.shape[0]):
        pi=pn[i]/pn[i].sum(); pi[-1]=max(0.,1.-pi[:-1].sum())
        out[i]=np.random.multinomial(m,pi).astype(np.float32)/m
    return torch.from_numpy(out)

# ---- forward: measurement cold-diffusion ensembles X_diff[0..T] ----
Xdiff = np.zeros((T+1, Ndata, D), dtype=np.complex64)
Xdiff[0] = amp_data.numpy()
for t in range(1, T+1):
    Xdiff[t] = torch.sqrt(measure_shots(p_data, int(SHOTS[t-1]))).cfloat().numpy()
    print(f"  forward step {t}/{T} (m={SHOTS[t-1]})", flush=True)

# prior samples: few-shot measurement of the AVERAGE image (data-independent, samplable)
def sample_prior(N):
    return torch.sqrt(measure_shots(avg_p.unsqueeze(0).repeat(N,1), int(SHOTS[-1]))).cfloat()

# ---- reverse PQC, divide-and-conquer training (adapted from run_qddpm_10q_light) ----
model = QDDPM(n=n, na=na, T=T, L=L); model.set_diffusionSet(Xdiff)
inputs_T = sample_prior(Ndata)
params_tot = np.zeros((T, 2*(n+na)*L))

def train_t(t):
    inp = model.prepareInput_t(inputs_T, params_tot, t, Ndata)
    params_t = torch.tensor(np.random.normal(scale=0.1, size=2*model.n_tot*L), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([params_t], lr=2e-3); t0=time.time()
    for step in range(EPOCHS):
        idx = np.random.choice(model.states_diff.shape[1], size=Ndata, replace=False)
        target = model.states_diff[t, idx]
        out = model.backwardOutput_t(inp, params_t)
        loss = naturalDistance(out, target)
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"  [t={t}] final loss {loss.item():.4e} ({time.time()-t0:.0f}s)", flush=True)
    return params_t.detach().cpu().numpy()

t0 = time.time()
for t in range(T-1, -1, -1):
    params_tot[t] = train_t(t)
print(f"reverse trained in {time.time()-t0:.0f}s", flush=True)

# ---- generate ----
with torch.no_grad():
    gen = model.backDataGeneration(sample_prior(Ndata), params_tot, Ndata)[0, :, :D].cfloat()
gen = gen / torch.linalg.norm(gen, dim=1, keepdim=True)
mmd = naturalDistance(gen, amp_data).item()

def overlap_mmd(X,Y):
    X=X/torch.linalg.norm(X,dim=1,keepdim=True)
    Y=Y/torch.linalg.norm(Y,dim=1,keepdim=True)
    return (torch.abs(X@X.conj().T).pow(2).mean()+torch.abs(Y@Y.conj().T).pow(2).mean()-2*torch.abs(X@Y.conj().T).pow(2).mean()).item()
print(f"=== MCD-gen results (n={n}) ===", flush=True)
print(f"naturalDistance(gen, data) ↓ : {mmd:.4e}", flush=True)
print(f"overlap-MMD(gen, data)     ↓ : {overlap_mmd(amp_data, gen):.4e}", flush=True)

# ---- figures: forward strip + generated samples + real reference ----
gp = (gen.conj()*gen).real.numpy().reshape(-1, side, side)
fig, ax = plt.subplots(3, 8, figsize=(12, 4.6))
for j in range(8):
    ax[0,j].imshow(p_data[j].reshape(side,side), cmap="gray"); ax[0,j].axis("off")
    ax[1,j].imshow((Xdiff[-1][j].real.reshape(side,side))**2, cmap="gray"); ax[1,j].axis("off")
    ax[2,j].imshow(gp[j], cmap="gray"); ax[2,j].axis("off")
ax[0,0].set_ylabel("real", rotation=0, labelpad=30);
fig.text(0.02,0.78,"real data",fontsize=10); fig.text(0.02,0.5,f"prior (m={SHOTS[-1]})",fontsize=10); fig.text(0.02,0.2,"generated",fontsize=10)
plt.suptitle(f"B: pure-quantum measurement-cold-diffusion generation (n={n}, T={T})")
plt.tight_layout(rect=[0.06,0,1,1]); plt.savefig(f"{OUT}/gen_samples.png", dpi=130)
print(f"saved {OUT}/gen_samples.png", flush=True)

# forward measurement-diffusion strip for 3 digits
fig, ax = plt.subplots(3, T+1, figsize=(2*(T+1), 6))
for r in range(3):
    for t in range(T+1):
        ax[r,t].imshow((np.abs(Xdiff[t][r])**2).reshape(side,side), cmap="gray"); ax[r,t].axis("off")
        if r==0: ax[r,t].set_title("clean" if t==0 else f"m={SHOTS[t-1]}")
plt.suptitle("Forward measurement cold-diffusion: clean -> few-shot prior")
plt.tight_layout(); plt.savefig(f"{OUT}/gen_forward.png", dpi=130)
print(f"saved {OUT}/gen_forward.png", flush=True)
