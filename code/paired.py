"""Run from a new directory next to mcd_param.py. Argument 1 = cache directory, argument 2 = training seed."""
import sys, time, json
from pathlib import Path
data_dir = Path(sys.argv[1])
seed = int(sys.argv[2])
sys.argv = ['mcd_param.py', '--gpu','0','--n','14','--out',str(data_dir)]
from mcd_param import MLPR, measure, SG, torch, np
dev='cuda:0'
torch.set_num_threads(2)
torch.manual_seed(seed); np.random.seed(seed)
D=16384
P=torch.from_numpy(np.load(data_dir/'gs_tfim_u_n14.npz')['P']).to(dev)
Ptr,Pte=P[:1000],P[1000:]
t=time.time()
torch.manual_seed(100+seed)
mdl=MLPR(D).to(dev)
opt=torch.optim.AdamW(mdl.parameters(),lr=1e-3,weight_decay=1e-4)
sch=torch.optim.lr_scheduler.OneCycleLR(opt,1e-3,total_steps=8000,pct_start=0.05)
for st in range(8000):
    m=SG[np.random.randint(len(SG))]
    tgt=Ptr[torch.randint(0,1000,(256,),device=dev)]
    lm=torch.full((256,),float(np.log10(m)),device=dev)
    loss=-(tgt*mdl(measure(tgt,m),lm)).sum(1).mean()
    opt.zero_grad(); loss.backward();opt.step();sch.step()
    if st%1000==999: print(seed,st+1,loss.item(),time.time()-t,flush=True)
mdl.eval()
with torch.no_grad():
    replay={str(m):float((mdl(measure(Pte,m),torch.full((200,),float(np.log10(m)),device=dev)).exp()-Pte).abs().sum(1).mean()/2) for m in SG}
    print('replay',replay,flush=True)
    torch.manual_seed(32100+seed)
    L=Ptr.clamp_min(1e-30).log().T.contiguous()
    result={}
    for m in [4,5,6,7,8,16,32,64,128,256,1024,4096]:
        err=[]
        for repeat in range(32):
            ph=measure(Pte,m)
            pred=mdl(ph,torch.full((200,),float(np.log10(m)),device=dev)).exp()
            eb=torch.softmax((ph*m)@L,1)@Ptr
            err.append(torch.stack([(p-Pte).abs().sum(1)*0.5 for p in (pred,eb)]))
        err=torch.stack(err).cpu().numpy()
        result[str(m)]=err
        print(m,err.mean((0,2)),flush=True)
    np.savez_compressed('paired_s%d.npz'%seed,**result)
    Path('replay_s%d.json'%seed).write_text(json.dumps(replay))
