"""Qualitative figures: what the forward process does, what restoration recovers,
what the PQC restorer actually outputs, and what the pure-quantum generator produces.

The paper so far reports only scalars. A reader cannot see what is being generated,
which matters most precisely where our claims are negative.
"""
import os, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/work1/jianxu/ssdm"); from QDDPM_torch import QDDPM
OUT="/work1/jianxu/mcd"; torch.manual_seed(0); np.random.seed(0)
dev="cuda:3" if torch.cuda.is_available() else "cpu"

def load_idx(p):
    with open(p,"rb") as f: f.read(16); b=f.read()
    return np.frombuffer(b,np.uint8).astype(np.float32).reshape(-1,28,28)/255.
IMG=load_idx("/work1/jianxu/ssdm/mnist_data/MNIST/raw/t10k-images-idx3-ubyte")

def to_prob(a, side, D):
    x=F.interpolate(torch.from_numpy(a).unsqueeze(1),size=(side,side),mode="bilinear",
                    align_corners=False).squeeze(1).reshape(-1,D).clamp_min(0)+1e-6
    return x/x.sum(1,keepdim=True)
def measure(p,m):
    i=torch.multinomial(p,m,replacement=True); o=torch.zeros_like(p)
    o.scatter_add_(1,i,torch.ones_like(i,dtype=p.dtype)); return o/m
def tv(x,y): return (x-y).abs().sum(1).mean().item()*0.5

class Restorer(nn.Module):
    def __init__(s, side):
        super().__init__(); s.side,s.D=side,side*side; c=64
        def cb(i,o): return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.GroupNorm(8,o),nn.GELU())
        s.in_c=cb(2,c); s.d1=cb(c,c); s.p1=nn.Conv2d(c,c,2,2)
        s.d2=cb(c,2*c); s.p2=nn.Conv2d(2*c,2*c,2,2); s.mid=cb(2*c,2*c)
        s.u2=nn.ConvTranspose2d(2*c,2*c,2,2); s.c2=cb(4*c,c)
        s.u1=nn.ConvTranspose2d(c,c,2,2); s.c1=cb(2*c,c); s.out_c=nn.Conv2d(c,1,3,padding=1)
    def forward(s,ph,lm):
        B=ph.shape[0]; cond=lm.view(B,1,1,1).expand(B,1,s.side,s.side)
        x=torch.cat([(ph*s.D).view(B,1,s.side,s.side),cond],1)
        h0=s.in_c(x); h1=s.d1(h0); h2=s.d2(s.p1(h1)); mm=s.mid(s.p2(h2))
        u2=s.c2(torch.cat([s.u2(mm),h2],1)); u1=s.c1(torch.cat([s.u1(u2),h1],1))
        o=F.softplus(s.out_c(u1)).reshape(B,-1); return o/o.sum(1,keepdim=True)

# ---------------- Figure: forward trajectory + learned restoration ----------------
n=10; side=32; D=1024; SG=[2,4,8,16,32,64,128,256,512,1024]
P=to_prob(IMG[:2100].copy(), side, D).to(dev); Ptr,Pte=P[:1800],P[1800:]
mdl=Restorer(side).to(dev); opt=torch.optim.Adam(mdl.parameters(),lr=1e-3)
t0=time.time()
for st in range(1500):
    m=SG[np.random.randint(len(SG))]
    idx=torch.randint(0,1800,(128,),device=dev); tgt=Ptr[idx]
    loss=(((mdl(measure(tgt,m),torch.full((128,),float(np.log10(m)),device=dev))-tgt)*D)**2).sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step()
mdl.eval(); print(f"[vis] restorer trained ({time.time()-t0:.0f}s)", flush=True)

MS=[2,8,32,128,512]; NR=4
fig,ax=plt.subplots(2*NR,len(MS)+2,figsize=(1.25*(len(MS)+2),2.5*NR))
with torch.no_grad():
    for r in range(NR):
        clean=Pte[r:r+1]
        ax[2*r,0].imshow(clean.view(side,side).cpu(),cmap="magma"); ax[2*r,0].set_ylabel("degraded",fontsize=7)
        ax[2*r+1,0].imshow(clean.view(side,side).cpu(),cmap="magma"); ax[2*r+1,0].set_ylabel("restored",fontsize=7)
        for c_,mm in enumerate(MS):
            ph=measure(clean,mm)
            rec=mdl(ph,torch.full((1,),float(np.log10(mm)),device=dev))
            ax[2*r,c_+1].imshow(ph.view(side,side).cpu(),cmap="magma")
            ax[2*r+1,c_+1].imshow(rec.view(side,side).cpu(),cmap="magma")
            if r==0:
                ax[0,c_+1].set_title(f"$m$={mm}",fontsize=8)
        ax[2*r,len(MS)+1].imshow(clean.view(side,side).cpu(),cmap="magma")
        ax[2*r+1,len(MS)+1].imshow(clean.view(side,side).cpu(),cmap="magma")
        if r==0:
            ax[0,0].set_title("clean",fontsize=8); ax[0,len(MS)+1].set_title("target",fontsize=8)
for a_ in ax.ravel(): a_.set_xticks([]); a_.set_yticks([])
plt.suptitle("Forward process (odd rows) is finite-shot Born readout; learned restoration (even rows)",fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_trajectory.pdf",bbox_inches="tight")
plt.savefig(f"{OUT}/fig_trajectory.png",dpi=130,bbox_inches="tight"); print("saved fig_trajectory",flush=True)

# ---------------- Figure: what the PQC restorer actually outputs ----------------
n=8; side=16; D=256; m=32; na=1; L=12; n_tot=n+na
P8=to_prob(IMG[:800].copy(), side, D); tr8=P8[:512]
teacher=Restorer(side); opt=torch.optim.Adam(teacher.parameters(),lr=2e-3)
for st in range(700):
    idx=torch.randint(0,512,(128,)); tgt=tr8[idx]
    loss=(((teacher(measure(tgt,m),torch.full((128,),float(np.log10(m))))-tgt)*D)**2).sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step()
teacher.eval()
qm=QDDPM(n=n,na=na,T=1,L=L)
prm=torch.tensor(np.random.normal(scale=0.1,size=2*n_tot*L),dtype=torch.float32,requires_grad=True)
def pqc(amp):
    full=torch.zeros((amp.shape[0],2**n_tot),dtype=torch.cfloat); full[:,:D]=amp
    return qm.backwardOutput_t(full,prm)
of_clean=tr8[:8]; of_deg=torch.sqrt(measure(of_clean,m)).cfloat()
opt=torch.optim.Adam([prm],lr=4e-3); t0=time.time()
for st in range(1400):
    o=pqc(of_deg); pr=(o.conj()*o).real
    loss=((pr-of_clean).abs().sum(1)*0.5).mean()
    opt.zero_grad(); loss.backward(); opt.step()
print(f"[vis] PQC memorize-8 train TV={loss.item():.3f} ({time.time()-t0:.0f}s)",flush=True)
with torch.no_grad():
    o=pqc(of_deg); pqc_out=(o.conj()*o).real
    deg=(of_deg.conj()*of_deg).real
    tea=teacher(deg,torch.full((8,),float(np.log10(m))))
rows=[("target $p$",of_clean),("degraded $\\hat p_{32}$",deg),
      ("PQC restorer",pqc_out),("classical teacher",tea)]
fig,ax=plt.subplots(len(rows),8,figsize=(9,1.35*len(rows)))
for r,(lab,dat) in enumerate(rows):
    for c_ in range(8):
        ax[r,c_].imshow(dat[c_].view(side,side).cpu(),cmap="magma")
        ax[r,c_].set_xticks([]); ax[r,c_].set_yticks([])
    ax[r,0].set_ylabel(lab,fontsize=7.5)
d_tv=tv(deg,of_clean); p_tv=tv(pqc_out,of_clean); t_tv=tv(tea,of_clean)
plt.suptitle(f"PQC restorer trained to memorize these eight images (TV: degraded {d_tv:.2f}, "
             f"PQC {p_tv:.2f}, classical {t_tv:.2f})",fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_pqc_output.pdf",bbox_inches="tight")
plt.savefig(f"{OUT}/fig_pqc_output.png",dpi=130,bbox_inches="tight")
print(f"saved fig_pqc_output  degraded {d_tv:.3f} pqc {p_tv:.3f} teacher {t_tv:.3f}",flush=True)
