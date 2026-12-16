"""
A+: stronger PURE-QUANTUM restorer -- can a more expressive PQC actually beat
naive readout (i.e. genuinely use the image-manifold prior), unlike the na=1 L=10
circuit that collapsed to ~identity?

Changes: na=2 ancillas, deeper L, ONE dedicated restorer per noise level m
(forced to denoise that level), loss = TV in probability domain (= eval metric).
"""
import os, sys, time, numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0,"/work1/jianxu/ssdm"); from QDDPM_torch import QDDPM
torch.manual_seed(0); np.random.seed(0)
OUT="/work1/jianxu/mcd"

def load_mnist():
    p="/work1/jianxu/ssdm/mnist_data/MNIST/raw/t10k-images-idx3-ubyte"
    with open(p,"rb") as f: f.read(16); buf=f.read()
    return np.frombuffer(buf,np.uint8).astype(np.float32).reshape(-1,28,28)/255.
IMG=load_mnist()
import torch.nn.functional as F
n,na,L=6,2,16; D=2**n; side=int(round(D**0.5)); n_tot=n+na
N_TR,N_TE=384,200; STEPS=600
MGRID=[16,64]

x=torch.from_numpy(IMG[:N_TR+N_TE]).unsqueeze(1)
x=F.interpolate(x,size=(side,side),mode="bilinear",align_corners=False).clamp_min(0).reshape(-1,D)+1e-6
p=(x/x.sum(1,keepdim=True)); p_tr,p_te=p[:N_TR],p[N_TR:]

def measure_shots(pp,m):
    pn=(pp/pp.sum(1,keepdim=True)).double().numpy(); out=np.empty_like(pn,np.float32)
    for i in range(pn.shape[0]):
        pi=pn[i]/pn[i].sum(); pi[-1]=max(0.,1.-pi[:-1].sum())
        out[i]=np.random.multinomial(m,pi).astype(np.float32)/m
    return torch.from_numpy(out)
def tv(a,b): return (a-b).abs().sum(1).mean().item()*0.5

model=QDDPM(n=n,na=na,T=1,L=L)
def restore(amp_deg,params):
    full=torch.zeros((amp_deg.shape[0],2**n_tot),dtype=torch.cfloat); full[:,:D]=amp_deg
    return model.backwardOutput_t(full,params)

print(f"[A+] n={n} na={na} L={L} per-m heads, TV loss",flush=True)
naive={m:tv(measure_shots(p_te,m),p_te) for m in MGRID}
restored={}
for m in MGRID:
    params=torch.tensor(np.random.normal(scale=0.1,size=2*n_tot*L),dtype=torch.float32,requires_grad=True)
    opt=torch.optim.Adam([params],lr=3e-3); t0=time.time()
    for s in range(STEPS):
        idx=torch.randint(0,N_TR,(64,))
        amp_deg=torch.sqrt(measure_shots(p_tr[idx],m)).cfloat()
        out=restore(amp_deg,params); pr=(out.conj()*out).real
        loss=((pr-p_tr[idx]).abs().sum(1)*0.5).mean()    # TV loss
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        accs=[]
        for _ in range(3):
            amp_deg=torch.sqrt(measure_shots(p_te,m)).cfloat()
            out=restore(amp_deg,params); accs.append(tv((out.conj()*out).real,p_te))
        restored[m]=float(np.mean(accs))
    print(f"  m={m:4d}: naive {naive[m]:.3f} | PQC+ {restored[m]:.3f}  ({time.time()-t0:.0f}s)",flush=True)

print("naive:",{m:round(naive[m],3) for m in MGRID},flush=True)
print("PQC+ :",{m:round(restored[m],3) for m in MGRID},flush=True)
plt.figure(figsize=(5,4))
plt.plot(MGRID,[naive[m] for m in MGRID],"o--",label="naive readout")
plt.plot(MGRID,[restored[m] for m in MGRID],"s-",label="PQC+ restorer (na=2)")
plt.xscale("log"); plt.xlabel("shots m"); plt.ylabel("TV error"); plt.legend(); plt.grid(alpha=.3)
plt.title(f"A+: stronger PQC restorer (n={n}, na={na}, L={L})")
plt.tight_layout(); plt.savefig(f"{OUT}/frontier_pqc2.png",dpi=130); print(f"saved {OUT}/frontier_pqc2.png",flush=True)
