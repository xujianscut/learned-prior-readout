"""
Decisive diagnostic: is the PQC restorer's failure REPRESENTATIONAL or OPTIMIZATION?

Three probes at n=6, m=32 (where flat PQC / na-sweep all plateau ~0.239 vs naive 0.248):

 [teacher] train a classical U-Net restorer -> confirms a good denoising map exists
           (should land ~0.10-0.15, well below naive).
 [overfit] train the PQC to MEMORIZE 8 fixed (degraded->clean) pairs, 1500 steps.
           - train TV << 0.239  => PQC CAN represent strong restoration (problem = optimization/generalization)
           - train TV ~ 0.239   => PQC cannot even memorize  => deep representational/trainability wall
 [distill] train PQC student to match the teacher's outputs on the full train set.
           - test TV < naive    => the good map is LEARNABLE with a better signal (optimization-fixable)
           - test TV ~ 0.239    => not learnable even with teacher  => need new quantum primitive
"""
import os, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "/work1/jianxu/ssdm"); from QDDPM_torch import QDDPM
torch.manual_seed(0); np.random.seed(0)

def load_mnist():
    p="/work1/jianxu/ssdm/mnist_data/MNIST/raw/t10k-images-idx3-ubyte"
    with open(p,"rb") as f: f.read(16); buf=f.read()
    return np.frombuffer(buf,np.uint8).astype(np.float32).reshape(-1,28,28)/255.
IMG=load_mnist()
n=8; side=16; D=2**n; m=32; N_TR,N_TE=512,256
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
print(f"[distill] n={n} m={m}  naive(test)={naive:.3f}",flush=True)

# ---------- teacher: classical U-Net (small) ----------
class Teacher(nn.Module):
    def __init__(s):
        super().__init__(); c=64
        def cb(i,o): return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.GroupNorm(8,o),nn.GELU())
        s.inc=cb(1,c); s.d1=cb(c,c); s.p=nn.Conv2d(c,c,2,2); s.mid=cb(c,c)
        s.u=nn.ConvTranspose2d(c,c,2,2); s.c1=cb(2*c,c); s.out=nn.Conv2d(c,1,3,padding=1)
    def forward(s,ph):
        B=ph.shape[0]; h=s.inc((ph*D).view(B,1,side,side)); h1=s.d1(h); mm=s.mid(s.p(h1))
        u=s.c1(torch.cat([s.u(mm),h1],1)); o=F.softplus(s.out(u)).view(B,-1)
        return o/o.sum(1,keepdim=True)
teacher=Teacher(); opt=torch.optim.Adam(teacher.parameters(),lr=2e-3)
for s in range(700):
    idx=torch.randint(0,N_TR,(128,)); ph=measure_shots(p_tr[idx],m)
    pred=teacher(ph); loss=(((pred-p_tr[idx])*D)**2).sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step()
teacher.eval()
with torch.no_grad(): t_te=tv(teacher(measure_shots(p_te,m)),p_te)
print(f"[teacher] U-Net test TV = {t_te:.3f}  (naive {naive:.3f})",flush=True)

# ---------- PQC helpers ----------
na,L=1,12; n_tot=n+na   # n=8 -> n_tot=9 (512-dim) keeps PQC tractable
def make_pqc():
    model=QDDPM(n=n,na=na,T=1,L=L)
    params=torch.tensor(np.random.normal(scale=0.1,size=2*n_tot*L),dtype=torch.float32,requires_grad=True)
    def restore(amp_deg):
        full=torch.zeros((amp_deg.shape[0],2**n_tot),dtype=torch.cfloat); full[:,:D]=amp_deg
        return model.backwardOutput_t(full,params)
    return restore,params

# ---------- probe 2: OVERFIT 8 fixed pairs ----------
restore,params=make_pqc(); opt=torch.optim.Adam([params],lr=4e-3)
of_clean=p_tr[:8]; of_deg=torch.sqrt(measure_shots(of_clean,m)).cfloat()   # fixed degraded inputs
t0=time.time()
for s in range(1400):
    out=restore(of_deg); pr=(out.conj()*out).real
    loss=((pr-of_clean).abs().sum(1)*0.5).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if s%400==0: print(f"  [overfit] step {s} train TV {loss.item():.3f}",flush=True)
of_train=loss.item()
print(f"[overfit] PQC memorize-8 train TV = {of_train:.3f}  (naive {naive:.3f})  ({time.time()-t0:.0f}s)",flush=True)

# ---------- probe 3: DISTILL teacher -> PQC student ----------
restore,params=make_pqc(); opt=torch.optim.Adam([params],lr=4e-3); t0=time.time()
for s in range(800):
    idx=torch.randint(0,N_TR,(48,)); amp_deg=torch.sqrt(measure_shots(p_tr[idx],m)).cfloat()
    with torch.no_grad(): y_t=teacher((amp_deg.conj()*amp_deg).real)   # teacher sees phat=|amp_deg|^2
    out=restore(amp_deg); pr=(out.conj()*out).real
    loss=((pr-y_t).abs().sum(1)*0.5).mean()            # match teacher output
    opt.zero_grad(); loss.backward(); opt.step()
    if s%200==0: print(f"  [distill] step {s} match-teacher TV {loss.item():.3f}",flush=True)
with torch.no_grad():
    accs=[tv((lambda o:(o.conj()*o).real)(restore(torch.sqrt(measure_shots(p_te,m)).cfloat())),p_te) for _ in range(3)]
dist_te=float(np.mean(accs))
print(f"[distill] PQC student test TV = {dist_te:.3f}  ({time.time()-t0:.0f}s)",flush=True)

print("\n=== DIAGNOSIS ===",flush=True)
print(f"naive {naive:.3f} | teacher(U-Net) {t_te:.3f} | PQC overfit-8 train {of_train:.3f} | PQC distill test {dist_te:.3f}",flush=True)
