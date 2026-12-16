"""E6: push the frontier and the resource calculus to n=14 and n=16.

Referee: the paper argues about exponential scaling from three qubit counts. Theory
supports the extrapolation but the experiments do not. We add two more octaves, which
doubles the range over which alpha = m/D can be tested (Prop 1's structural claim) and
over which the learned frontier can be observed.
"""
import os, sys, json, time, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=2)
ap.add_argument("--qubits", type=int, nargs="+", default=[8,10,12,14,16])
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="/work1/jianxu/mcd/big")
a = ap.parse_args()
dev=f"cuda:{a.gpu}"; torch.manual_seed(a.seed); np.random.seed(a.seed)
os.makedirs(a.out, exist_ok=True)

def load_idx(p):
    with open(p,"rb") as f: f.read(16); b=f.read()
    return np.frombuffer(b,np.uint8).astype(np.float32).reshape(-1,28,28)/255.
IMG=load_idx("/work1/jianxu/ssdm/mnist_data/MNIST/raw/t10k-images-idx3-ubyte")

def measure(p,m,chunk=4_000_000):
    """multinomial readout, chunked so very large m stays within memory."""
    o=torch.zeros_like(p); B,D=p.shape; left=m
    per=max(1,chunk//max(B,1))
    while left>0:
        k=min(per,left)
        i=torch.multinomial(p,k,replacement=True)
        o.scatter_add_(1,i,torch.ones_like(i,dtype=p.dtype)); left-=k
    return o/m
def tv(x,y): return (x-y).abs().sum(1).mean().item()*0.5

class Restorer(nn.Module):
    def __init__(s, side, c=48):
        super().__init__(); s.side,s.D=side,side*side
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

# shot grid scales with D so the restorer sees the same alpha range at every n
LEVELS=[0.33,0.24,0.17]
res={}
for n in a.qubits:
    t0=time.time(); side=int(round((2**n)**0.5)); D=2**n
    N_TR = 1800 if n<=12 else (900 if n==14 else 400)
    N_TE = 300  if n<=12 else (200 if n==14 else 100)
    BS   = 128  if n<=12 else (48 if n==14 else 16)
    x=torch.from_numpy(IMG[:N_TR+N_TE].copy()).unsqueeze(1)
    x=F.interpolate(x,size=(side,side),mode="bilinear",align_corners=False)
    x=x.clamp_min(0).reshape(-1,D)+1e-6
    P=(x/x.sum(1,keepdim=True)).to(dev); Ptr,Pte=P[:N_TR],P[N_TR:]
    deff=(Pte.sqrt().sum(1)**2).mean().item()
    ALPHA=[1/64,1/16,1/4,1/2,1,2,4]
    SG=[max(2,int(round(al*D))) for al in ALPHA]
    naive={str(m): tv(measure(Pte,m),Pte) for m in SG}

    # alpha at which each target error is reached -- the Prop 1 structural test
    alph={}
    for tgt in LEVELS:
        lo,hi=1e-4,8.0
        for _ in range(22):
            mid=float(np.exp((np.log(lo)+np.log(hi))/2)); mm=max(2,int(round(mid*D)))
            e=np.mean([tv(measure(Pte,mm),Pte) for _ in range(2)])
            if e>tgt: lo=mid
            else: hi=mid
        alph[str(tgt)]=float(np.exp((np.log(lo)+np.log(hi))/2))
    print(f"  n={n:2d} D={D:6d} D_eff/D={deff/D:.4f}  alpha@" +
          " ".join(f"{t}={alph[str(t)]:.4f}" for t in LEVELS) + f"  ({time.time()-t0:.0f}s)", flush=True)

    torch.manual_seed(11+a.seed)
    mdl=Restorer(side).to(dev); opt=torch.optim.Adam(mdl.parameters(),lr=1e-3)
    for st in range(a.steps):
        m=SG[np.random.randint(len(SG))]
        idx=torch.randint(0,N_TR,(BS,),device=dev); tgt=Ptr[idx]
        loss=(((mdl(measure(tgt,m),torch.full((BS,),float(np.log10(m)),device=dev))-tgt)*D)**2).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    mdl.eval()
    with torch.no_grad():
        rest={}
        for m in SG:
            acc=[]
            for i in range(0,N_TE,50):
                sub=Pte[i:i+50]
                acc.append(tv(mdl(measure(sub,m),torch.full((sub.shape[0],),float(np.log10(m)),device=dev)),sub))
            rest[str(m)]=float(np.mean(acc))
    res[str(n)]={"D":D,"side":side,"D_eff_over_D":deff/D,"alpha":alph,
                 "shots":SG,"alpha_grid":ALPHA,"naive":naive,"restored":rest,
                 "n_train":N_TR,"batch":BS}
    print(f"       naive/restored at alpha=1 (m={SG[4]}): "
          f"{naive[str(SG[4])]:.3f} / {rest[str(SG[4])]:.3f}   total {time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(f"{a.out}/big_s{a.seed}.json","w"), indent=2)
    del P,Ptr,Pte,mdl; torch.cuda.empty_cache()

print("\n=== alpha = m/D at fixed error (Prop 1: constant in n) ===")
print(f'{"target":>7} ' + " ".join(f"{'n='+str(n):>9}" for n in a.qubits) + f'{"spread":>9}')
for t in LEVELS:
    v=[res[str(n)]["alpha"][str(t)] for n in a.qubits]
    print(f"{t:>7.2f} " + " ".join(f"{x:>9.4f}" for x in v) + f"{100*(max(v)/min(v)-1):>8.1f}%")
print("\n=== restored TV at alpha = 1 (frontier flatness over five octaves) ===")
v=[res[str(n)]["restored"][str(res[str(n)]["shots"][4])] for n in a.qubits]
w=[res[str(n)]["naive"][str(res[str(n)]["shots"][4])] for n in a.qubits]
print("  naive   : " + " ".join(f"{x:>7.3f}" for x in w))
print("  restored: " + " ".join(f"{x:>7.3f}" for x in v) + f"   growth {v[-1]/v[0]:.2f}x")
