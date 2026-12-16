"""E5: is the ideal finite-shot forward model an adequate description of a real device?

Referee: the forward process is p_hat = Multinomial(m,p)/m, which is ideal Born
sampling. Real hardware also has readout error, SPAM and state-preparation/gate noise,
and the paper contains no device experiment. This runs one.

We amplitude-encode n=6 test distributions on ibm_kawasaki (156-qubit Heron), read out
in the computational basis, and ask two questions.
  (a) CALIBRATION. How does TV(p_hw, p) compare with TV(p_ideal, p) at matched shot
      budget? Real readout should be strictly worse, and unlike the ideal model it
      should not converge to 0 as m grows -- state preparation and gate error leave a
      floor. We measure that floor.
  (b) TRANSFER. Take the restorer trained on the ideal forward and apply it to real
      device readout. This is the Sec 6 transfer experiment with hardware as a sixth
      corruption family, and it is the question that decides whether the ideal model
      is good enough to build on.

One job: circuits are executed once at the largest budget and smaller budgets are
obtained by subsampling that shot record, so the whole curve costs a single submission.
"""
import os, sys, json, time, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--nimg", type=int, default=6)
ap.add_argument("--maxshots", type=int, default=8192)
ap.add_argument("--backend", default="ibm_kawasaki")
ap.add_argument("--instance", default="Riken internal-dedicated")
ap.add_argument("--out", default="/work1/jianxu/mcd/hw")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
n, D = a.n, 2**a.n; side = int(round(D**0.5)); assert side*side == D
torch.manual_seed(0); np.random.seed(0)

def load_idx(p):
    with open(p,"rb") as f: f.read(16); b=f.read()
    return np.frombuffer(b,np.uint8).astype(np.float32).reshape(-1,28,28)/255.
IMG = load_idx("/work1/jianxu/ssdm/mnist_data/MNIST/raw/t10k-images-idx3-ubyte")
def to_prob(arr):
    x=F.interpolate(torch.from_numpy(arr).unsqueeze(1),size=(side,side),mode="bilinear",
                    align_corners=False).squeeze(1).reshape(-1,D).clamp_min(0)+1e-6
    return x/x.sum(1,keepdim=True)
def tv(x,y): return (x-y).abs().sum(-1).mean().item()*0.5
def measure(p,m):
    i=torch.multinomial(p,m,replacement=True); o=torch.zeros_like(p)
    o.scatter_add_(1,i,torch.ones_like(i,dtype=p.dtype)); return o/m

# ---------- restorer trained on the IDEAL forward only ----------
class Restorer(nn.Module):
    def __init__(s, side):
        super().__init__(); s.side,s.D=side,side*side; c=48
        def cb(i,o): return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.GroupNorm(8,o),nn.GELU())
        s.a=cb(2,c); s.b=cb(c,c); s.c=cb(c,c); s.o=nn.Conv2d(c,1,3,padding=1)
    def forward(s,ph,lm):
        B=ph.shape[0]; cond=lm.view(B,1,1,1).expand(B,1,s.side,s.side)
        h=s.a(torch.cat([(ph*s.D).view(B,1,s.side,s.side),cond],1)); h=s.b(h); h=s.c(h)
        o=F.softplus(s.o(h)).reshape(B,-1); return o/o.sum(1,keepdim=True)

SG=[32,128,512,2048,8192]
Ptr=to_prob(IMG[:1500].copy()); mdl=Restorer(side); opt=torch.optim.Adam(mdl.parameters(),lr=1e-3)
for st in range(2000):
    m=SG[np.random.randint(len(SG))]
    idx=torch.randint(0,1500,(128,)); tgt=Ptr[idx]
    loss=(((mdl(measure(tgt,m),torch.full((128,),float(np.log10(m))))-tgt)*D)**2).sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step()
mdl.eval(); print("[hw] ideal-trained restorer ready", flush=True)

# Offline evaluation at full budget. No device access or Qiskit calls.
P=to_prob(IMG[2000:2000+a.nimg].copy())
assert np.allclose(np.load(a.out+'/target_n6.npy'),P.numpy())
q=torch.tensor(np.load(a.out+'/hw_full_n6.npy'),dtype=torch.float32)
with torch.no_grad():
    r=mdl(q,torch.full((a.nimg,),float(np.log10(8192))))
    print('device raw',tv(q,P),'restored',tv(r,P))
    print((r-P).abs().sum(1)*0.5)
    np.save('offline_prediction.npy',r.numpy())
