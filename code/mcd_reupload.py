"""
Measure-and-reupload (hybrid quantum-classical loop) restorer + the make-or-break
classical-unit ABLATION.  Tests Jian's idea: does iterating
   est -> reencode(x_deg, est) -> U_k(theta) -> Born-measure -> est'
build enough nonlinear depth to break the 0.24->0.37 expressivity plateau that
single-shot PQC / na-sweep / Q-U-Net / distillation all hit at n=8, m=32
(naive 0.489, teacher U-Net 0.218, flat PQC distilled 0.366).

Per round the QUANTUM unit's nonlinearity = re-encode sqrt(.) + Born |.|^2 (measurement).
The classical feedback (est carried as a classical vector) makes it explicitly HYBRID.

ABLATION: replace the quantum unit (encode->U->Born) with a small conv unit of ~matched
params, SAME loop. If quantum ~ classical-unit -> the loop (not the qubits) does the work.
"""
import os, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import tensorcircuit as tc
sys.path.insert(0, "/work1/jianxu/ssdm")
K = tc.set_backend("pytorch"); tc.set_dtype("complex64")
torch.manual_seed(0); np.random.seed(0)

def load_mnist():
    p="/work1/jianxu/ssdm/mnist_data/MNIST/raw/t10k-images-idx3-ubyte"
    with open(p,"rb") as f: f.read(16); buf=f.read()
    return np.frombuffer(buf,np.uint8).astype(np.float32).reshape(-1,28,28)/255.
IMG=load_mnist()
n=8; side=16; D=2**n; m=32; N_TR,N_TE=512,256
ROUNDS=4; L=10; STEPS=700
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

# ---- quantum unit: prob q -> encode sqrt(q) -> U(theta) -> Born |.|^2 ----
def qunit_circuit(state, theta, L):
    c=tc.Circuit(n, inputs=state)
    for l in range(L):
        for i in range(n):
            c.rx(i, theta=theta[2*n*l+i]); c.ry(i, theta=theta[2*n*l+n+i])
        for i in range(n-1): c.cz(i, i+1)
        c.cz(n-1, 0)
    return c.state()
qvmap=K.vmap(lambda s,th: qunit_circuit(s,th,L), vectorized_argnums=0)

class ReuploadLoop(nn.Module):
    """est_0=p_deg; each round: qin=norm(softplus(a)*est+softplus(b)*p_deg); unit; residual mix."""
    def __init__(self, kind):
        super().__init__(); self.kind=kind
        if kind=="quantum":
            self.theta=nn.ParameterList([nn.Parameter(torch.randn(2*n*L)*0.1) for _ in range(ROUNDS)])
        else:  # classical conv unit of ~matched params (2*n*L=160 -> conv c=9: ~9*9*2~160)
            c=9
            self.units=nn.ModuleList([nn.Sequential(
                nn.Conv2d(1,c,3,padding=1), nn.GELU(), nn.Conv2d(c,1,3,padding=1)) for _ in range(ROUNDS)])
        self.a=nn.Parameter(torch.zeros(ROUNDS)); self.b=nn.Parameter(torch.zeros(ROUNDS)-1.)
        self.g=nn.Parameter(torch.zeros(ROUNDS))
    def unit(self, q, k):
        if self.kind=="quantum":
            amp=torch.sqrt(q.clamp_min(0)+1e-9).cfloat()
            out=qvmap(amp, self.theta[k]); return (out.conj()*out).real
        else:
            o=self.units[k]((q*D).view(-1,1,side,side)).view(-1,D)
            o=F.softplus(o); return o/o.sum(1,keepdim=True)
    def forward(self, p_deg):
        est=p_deg
        for k in range(ROUNDS):
            qin=F.softplus(self.a[k])*est + F.softplus(self.b[k])*p_deg
            qin=qin/qin.sum(1,keepdim=True)
            out=self.unit(qin, k)
            g=torch.sigmoid(self.g[k]); est=(1-g)*est + g*out
            est=est/est.sum(1,keepdim=True)
        return est

def train_eval(kind):
    model=ReuploadLoop(kind); opt=torch.optim.Adam(model.parameters(), lr=3e-3); t0=time.time()
    npar=sum(pp.numel() for pp in model.parameters())
    for s in range(STEPS):
        idx=torch.randint(0,N_TR,(48,)); p_deg=measure_shots(p_tr[idx],m)
        est=model(p_deg); loss=((est-p_tr[idx]).abs().sum(1)*0.5).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if s%150==0: print(f"  [{kind}] step {s} TV {loss.item():.3f}", flush=True)
    with torch.no_grad():
        accs=[tv(model(measure_shots(p_te,m)),p_te) for _ in range(3)]
    r=float(np.mean(accs)); print(f"[{kind}] test TV={r:.3f}  params={npar}  ({time.time()-t0:.0f}s)", flush=True)
    return r

print(f"[reupload] n={n} m={m} ROUNDS={ROUNDS} L={L}  naive={naive:.3f} (teacher U-Net ref 0.218, flat PQC 0.366)", flush=True)
rq=train_eval("quantum")
rc=train_eval("classical")
print(f"\n=== ABLATION ===  naive {naive:.3f} | quantum-loop {rq:.3f} | classical-unit-loop {rc:.3f} | teacher 0.218", flush=True)
print("verdict:", "quantum unit pulls weight" if rq < rc-0.01 else
      ("classical-equivalent (loop does the work)" if abs(rq-rc)<=0.01 else "classical-unit better"), flush=True)
