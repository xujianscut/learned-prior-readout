"""
Probe the real lever: is pure-quantum denoising limited by NON-UNITARITY budget
(ancilla measurement = contraction), not by parameters/topology?

Fix everything (flat hardware-efficient PQC restorer, n=6, m=32, TV loss, L=12),
sweep ONLY ancilla count na in {1,2,3}. If restoration error drops monotonically
with na -> denoising power comes from measurement-induced contraction, so the design
lever is controlled non-unitarity (dissipative quantum net), not U-Net topology.
"""
import os, sys, time, numpy as np, torch
sys.path.insert(0, "/work1/jianxu/ssdm"); from QDDPM_torch import QDDPM
torch.manual_seed(0); np.random.seed(0)

def load_mnist():
    p="/work1/jianxu/ssdm/mnist_data/MNIST/raw/t10k-images-idx3-ubyte"
    with open(p,"rb") as f: f.read(16); buf=f.read()
    return np.frombuffer(buf,np.uint8).astype(np.float32).reshape(-1,28,28)/255.
IMG=load_mnist()
import torch.nn.functional as F
n=6; side=8; D=2**n; N_TR,N_TE=384,200; STEPS=450; L=12; m=32
x=torch.from_numpy(IMG[:N_TR+N_TE]).unsqueeze(1)
x=F.interpolate(x,size=(side,side),mode="bilinear",align_corners=False).clamp_min(0).reshape(-1,D)+1e-6
p=(x/x.sum(1,keepdim=True)); p_tr,p_te=p[:N_TR],p[N_TR:]
def measure_shots(pp,mm):
    pn=(pp/pp.sum(1,keepdim=True)).double().numpy(); out=np.empty_like(pn,np.float32)
    for i in range(pn.shape[0]):
        pi=pn[i]/pn[i].sum(); pi[-1]=max(0.,1.-pi[:-1].sum())
        out[i]=np.random.multinomial(mm,pi).astype(np.float32)/mm
    return torch.from_numpy(out)
def tv(a,b): return (a-b).abs().sum(1).mean().item()*0.5

naive=tv(measure_shots(p_te,m),p_te)
print(f"[na-sweep] n={n} m={m} L={L}  naive={naive:.3f}",flush=True)
res={}
for na in [1,2,3]:
    model=QDDPM(n=n,na=na,T=1,L=L); n_tot=n+na
    params=torch.tensor(np.random.normal(scale=0.1,size=2*n_tot*L),dtype=torch.float32,requires_grad=True)
    opt=torch.optim.Adam([params],lr=3e-3); t0=time.time()
    def restore(amp_deg):
        full=torch.zeros((amp_deg.shape[0],2**n_tot),dtype=torch.cfloat); full[:,:D]=amp_deg
        return model.backwardOutput_t(full,params)
    for s in range(STEPS):
        idx=torch.randint(0,N_TR,(48,))
        amp_deg=torch.sqrt(measure_shots(p_tr[idx],m)).cfloat()
        out=restore(amp_deg); pr=(out.conj()*out).real
        loss=((pr-p_tr[idx]).abs().sum(1)*0.5).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        accs=[tv((lambda o:(o.conj()*o).real)(restore(torch.sqrt(measure_shots(p_te,m)).cfloat())),p_te) for _ in range(3)]
    res[na]=float(np.mean(accs))
    print(f"  na={na} (n_tot={n_tot}): restored {res[na]:.3f}  (naive {naive:.3f}, {time.time()-t0:.0f}s)",flush=True)
print("summary naive=%.3f | "%naive + " ".join(f"na{k}={v:.3f}" for k,v in res.items()),flush=True)
