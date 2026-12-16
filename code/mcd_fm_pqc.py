"""
Pure-quantum FLOW MATCHING: replace the classical VelocityNet (which ingests all 2^n
amplitudes into an MLP) with a velocity field whose STATE EVOLUTION is a unitary PQC;
nonlinearity (x-dependence, essential for FM transport) comes from MEASUREMENT FEEDBACK
-- a few measured observables <Z>,<X>,<Y> of psi condition the circuit angles (quantum
optimal-control style). The full state never enters a classical net.

Reuses the group's Riemannian-CFM recipe (geodesic path, tangent loss, Euler sampling)
from ssdm/sse1_fm.py, on mnist01 6-qubit states. Compares MMD(data,gen) to the classical
velocity baseline (~0.010) and to Haar (~0.145).
"""
import os, sys, time, numpy as np, torch, torch.nn as nn
torch.manual_seed(0); np.random.seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
n = 6; D = 2**n; side = 8

# ---- data: mnist01 real-amplitude states ----
def load_mnist():
    b="/work1/jianxu/ssdm/mnist_data/MNIST/raw"
    with open(b+"/t10k-images-idx3-ubyte","rb") as f: f.read(16); im=f.read()
    with open(b+"/t10k-labels-idx1-ubyte","rb") as f: f.read(8); lb=f.read()
    return (np.frombuffer(im,np.uint8).astype(np.float32).reshape(-1,28,28)/255.,
            np.frombuffer(lb,np.uint8))
IMG,LBL=load_mnist()
import torch.nn.functional as F
sel=np.where((LBL==0)|(LBL==1))[0][:4096]
x=torch.from_numpy(IMG[sel]).unsqueeze(1)
x=F.interpolate(x,size=(side,side),mode="bilinear",align_corners=False).clamp_min(0).reshape(-1,D)+1e-6
DATA=torch.sqrt(x/x.sum(1,keepdim=True)).to(torch.complex64).to(dev)   # [4096, 64] real-amp states

def cinner(a,b): return (a.conj()*b).sum(-1)
def normalize(p,eps=1e-12): return p/torch.sqrt((p.conj()*p).sum(-1).real+eps).unsqueeze(-1)
def tangent_project(psi,v): return v - psi*cinner(psi,v).unsqueeze(-1)
def sample_data(k): return DATA[torch.randint(0,DATA.shape[0],(k,),device=dev)]
def sample_base(k,scale=0.05):
    b=torch.zeros(k,D,device=dev,dtype=torch.complex64); b[:,0]=1.0
    return normalize(b+torch.complex(torch.randn(k,D,device=dev),torch.randn(k,D,device=dev))*scale)

def phase_align(p0,p1):
    ph=cinner(p0,p1); ph=ph/ph.abs().clamp_min(1e-12); return p0, p1*ph.conj().unsqueeze(-1)
def geodesic_path(p0,p1,t):           # spherical_linear_path (from sse1_fm.py)
    x0,x1=phase_align(p0,p1)
    ct=cinner(x0,x1).real.clamp(-1+1e-6,1-1e-6); th=torch.arccos(ct); st=torch.sin(th).clamp_min(1e-6)
    t=t.clamp(0,1); a=torch.sin((1-t)*th)/st; b=torch.sin(t*th)/st
    psi_t=normalize(a.unsqueeze(-1)*x0+b.unsqueeze(-1)*x1)
    da=-th*torch.cos((1-t)*th)/st; db=th*torch.cos(t*th)/st
    return psi_t, tangent_project(psi_t, da.unsqueeze(-1)*x0+db.unsqueeze(-1)*x1)

# ---- batched pure-torch statevector PQC ----
Zsign = torch.stack([1-2*((torch.arange(D)>>q)&1) for q in range(n)]).float().to(dev)  # [n,D]
def flip(q): return torch.arange(D,device=dev)^(1<<q)
FLIP=[flip(q) for q in range(n)]
CZ_PAIRS=[(q,(q+1)%n) for q in range(n)]
def cz_phase(q1,q2):
    idx=torch.arange(D,device=dev); return 1.0-2.0*(((idx>>q1)&1)*((idx>>q2)&1)).float()
CZPH=[cz_phase(a,b) for (a,b) in CZ_PAIRS]

def apply_1q(psi,G,q):                 # psi[B,D], G[B,2,2] per-sample
    B=psi.shape[0]; v=psi.reshape(B,2**q,2,2**(n-1-q))
    out=torch.einsum('bji,bxiy->bxjy',G,v)
    return out.reshape(B,D)
def ry(B,th):
    c=torch.cos(th/2); s=torch.sin(th/2); z=torch.zeros_like(c)
    return torch.stack([torch.stack([c,-s],-1),torch.stack([s,c],-1)],-2).to(torch.complex64)
def rz(B,th):
    e=torch.exp(-0.5j*th.to(torch.complex64)); ei=torch.exp(0.5j*th.to(torch.complex64)); z=torch.zeros_like(e)
    return torch.stack([torch.stack([e,z],-1),torch.stack([z,ei],-1)],-2)

ZZpairs=[(q,(q+1)%n) for q in range(n)]
ZZsign=torch.stack([Zsign[a]*Zsign[b] for (a,b) in ZZpairs]).to(dev)   # [n,D]
def measure_feats(psi):                # <Z>,<X>,<Y>,<ZZ> measurement-feedback features
    prob=(psi.conj()*psi).real
    Z=prob@Zsign.T
    X=torch.stack([(psi.conj()*psi[:,FLIP[q]]).sum(-1).real for q in range(n)],-1)
    Y=torch.stack([(psi.conj()*psi[:,FLIP[q]]).sum(-1).imag.neg() for q in range(n)],-1)
    ZZ=prob@ZZsign.T
    return torch.cat([Z,X,Y,ZZ],-1)                         # [B,4n]

class QuantumVelocity(nn.Module):
    def __init__(self,L=10,width=256):
        super().__init__(); self.L=L
        self.ctrl=nn.Sequential(nn.Linear(4*n+16,width),nn.SiLU(),
                                nn.Linear(width,width),nn.SiLU(),
                                nn.Linear(width,L*2*n+1))    # +1 = learnable velocity gain
    def temb(self,t):
        fr=torch.exp(torch.linspace(0,np.log(1000),8,device=dev)); a=t.unsqueeze(-1)*fr*2*np.pi
        return torch.cat([torch.sin(a),torch.cos(a)],-1)
    def forward(self,psi,t):
        B=psi.shape[0]
        out=self.ctrl(torch.cat([measure_feats(psi),self.temb(t)],-1))
        ang=out[:,:self.L*2*n].reshape(B,self.L,2,n); gain=F.softplus(out[:,-1]).unsqueeze(-1)
        s=psi
        for l in range(self.L):
            for q in range(n): s=apply_1q(s,ry(B,ang[:,l,0,q]),q)
            for q in range(n): s=apply_1q(s,rz(B,ang[:,l,1,q]),q)
            for pi in range(len(CZ_PAIRS)): s=s*CZPH[pi]
        return gain*tangent_project(psi, s-psi)             # scaled unitary-step velocity

def fid_mmd(Xc,Yc):
    X=normalize(Xc); Y=normalize(Yc)
    Kxx=(X@X.conj().T).abs().pow(2).mean(); Kyy=(Y@Y.conj().T).abs().pow(2).mean()
    Kxy=(X@Y.conj().T).abs().pow(2).mean(); return (Kxx+Kyy-2*Kxy).item()

@torch.no_grad()
def sample(model,B=256,K=100):
    psi=sample_base(B); ts=torch.linspace(0,1,K+1,device=dev)
    for k in range(K):
        v=model(psi,ts[k].expand(B)); psi=normalize(psi+(ts[k+1]-ts[k])*v)
    return psi

model=QuantumVelocity().to(dev); opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
nparam=sum(p.numel() for p in model.parameters())
print(f"[FM-PQC] pure-quantum velocity, measurement-feedback, n={n}, ctrl-params={nparam}",flush=True)
haar=normalize(torch.complex(torch.randn(256,D,device=dev),torch.randn(256,D,device=dev)))
print(f"  ref MMD(data,haar)={fid_mmd(sample_data(256),haar):.4f}",flush=True)
t0=time.time()
for step in range(1,3001):
    p1=sample_data(64); p0=sample_base(64); t=torch.rand(64,device=dev)
    pt,ut=geodesic_path(p0,p1,t); v=model(pt,t)
    loss=(tangent_project(pt,v-ut).abs().pow(2).sum(-1)).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step%500==0:
        gen=sample(model,256); mmd=fid_mmd(sample_data(256),gen)
        print(f"  step {step} loss {loss.item():.4f} | MMD(data,gen) {mmd:.4f}  ({time.time()-t0:.0f}s)",flush=True)
print("DONE",flush=True)
