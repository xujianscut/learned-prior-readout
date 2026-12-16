"""
B': slice-wise (score/restoration-matching) measurement-cold-diffusion generation.

Contrast with QDDPM's chained two-ended alignment (mcd_gen.py):
  - forward is CLOSED FORM: x_t = sqrt(measure(p, m_t)) -> jump to any t directly.
  - train ONE t-conditioned PQC restorer R(x_t,t)->x0 on RANDOM t (no chain rollout,
    no sequential dependency between steps). This is the QDDPM->SSDM speedup.
  - sample with Cold-Diffusion iteration (Bansal Alg.2): predict x0, re-degrade to t-1.
"""
import os, sys, time, numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/work1/jianxu/ssdm")
from QDDPM_torch import QDDPM, naturalDistance
torch.manual_seed(0); np.random.seed(0)
OUT = "/work1/jianxu/mcd"

def load_mnist():
    b="/work1/jianxu/ssdm/mnist_data/MNIST/raw"
    with open(b+"/t10k-images-idx3-ubyte","rb") as f: f.read(16); im=f.read()
    with open(b+"/t10k-labels-idx1-ubyte","rb") as f: f.read(8); lb=f.read()
    return (np.frombuffer(im,np.uint8).astype(np.float32).reshape(-1,28,28)/255.,
            np.frombuffer(lb,np.uint8))
IMGS,LBL=load_mnist()

n,na,L=6,1,6; D=2**n; side=int(round(D**0.5)); n_tot=n+na
T=5; Ndata=int(os.environ.get("MCD_NDATA","128"))
STEPS=int(os.environ.get("MCD_STEPS","700"))
SHOTS=np.round(np.exp(np.linspace(np.log(256),np.log(4),T))).astype(int)  # m for t=1..T
print(f"[MCD-slice] n={n} T={T} L={L} Ndata={Ndata} steps={STEPS} shots={list(SHOTS)}",flush=True)

import torch.nn.functional as F
sel=np.where((LBL==0)|(LBL==1))[0][:Ndata]
x=torch.from_numpy(IMGS[sel]).unsqueeze(1)
x=F.interpolate(x,size=(side,side),mode="bilinear",align_corners=False).clamp_min(0).reshape(Ndata,-1)+1e-6
p_data=(x/x.sum(1,keepdim=True)); amp_data=torch.sqrt(p_data).cfloat(); avg_p=p_data.mean(0)

def measure_shots(p,m):
    pn=(p/p.sum(1,keepdim=True)).double().numpy(); out=np.empty_like(pn,np.float32)
    for i in range(pn.shape[0]):
        pi=pn[i]/pn[i].sum(); pi[-1]=max(0.,1.-pi[:-1].sum())
        out[i]=np.random.multinomial(m,pi).astype(np.float32)/m
    return torch.from_numpy(out)
def degrade(p,m): return torch.sqrt(measure_shots(p,m)).cfloat()

model=QDDPM(n=n,na=na,T=T,L=L)
# one parameter head per noise level t (still slice-wise: each trained on direct corruptions,
# NO chain rollout, NO ordering dependency -> all heads optimized jointly by sampling random t)
params=[torch.tensor(np.random.normal(scale=0.1,size=2*n_tot*L),dtype=torch.float32,requires_grad=True) for _ in range(T)]
opt=torch.optim.Adam(params,lr=3e-3)

def Rt(amp_t,t):
    full=torch.zeros((amp_t.shape[0],2**n_tot),dtype=torch.cfloat); full[:,:D]=amp_t
    return model.backwardOutput_t(full,params[t])

t0=time.time()
for step in range(STEPS):
    t=np.random.randint(T)                       # random slice (random shot level)
    idx=torch.randint(0,Ndata,(64,))
    xt=degrade(p_data[idx],int(SHOTS[t]))        # closed-form jump to level t (no rollout)
    out=Rt(xt,t); clean=amp_data[idx]
    loss=(1.-torch.abs((out.conj()*clean).sum(1))**2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step%150==0: print(f"  step {step:4d} t={t} loss {loss.item():.4f}",flush=True)
train_time=time.time()-t0
print(f"slice-wise trained in {train_time:.0f}s",flush=True)

# Cold-Diffusion sampling: prior -> predict x0 -> re-degrade to t-1 -> ...
@torch.no_grad()
def generate(N):
    x=degrade(avg_p.unsqueeze(0).repeat(N,1),int(SHOTS[-1]))   # prior = few-shot avg image
    for t in range(T-1,-1,-1):
        x0=Rt(x,t); x0=x0/torch.linalg.norm(x0,dim=1,keepdim=True)
        if t>0:
            p0=(x0.conj()*x0).real
            x=degrade(p0,int(SHOTS[t-1]))                      # renoise one level less
        else:
            x=x0
    return x
gen=generate(Ndata)
nd=naturalDistance(gen,amp_data).item()
print(f"=== slice-wise results: naturalDistance(gen,data) ↓ = {nd:.4e} | train {train_time:.0f}s ===",flush=True)

gp=(gen.conj()*gen).real.numpy().reshape(-1,side,side)
fig,ax=plt.subplots(2,10,figsize=(15,3.2))
for j in range(10):
    ax[0,j].imshow(p_data[j].reshape(side,side),cmap="gray"); ax[0,j].axis("off")
    ax[1,j].imshow(gp[j],cmap="gray"); ax[1,j].axis("off")
fig.text(0.005,0.72,"real",fontsize=10); fig.text(0.005,0.27,"gen",fontsize=10)
plt.suptitle(f"B' slice-wise measurement-cold-diffusion generation (n={n}, T={T}, train {train_time:.0f}s)")
plt.tight_layout(rect=[0.03,0,1,1]); plt.savefig(f"{OUT}/gen_slice.png",dpi=130)
print(f"saved {OUT}/gen_slice.png",flush=True)
