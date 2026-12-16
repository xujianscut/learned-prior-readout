import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT="/work1/jianxu/mcd"; R=json.load(open(f"{OUT}/hw/hw_n6.json"))
SG=[32,128,512,2048,8192]; rows=R["rows"]
g=lambda k:[rows[str(m)][k] for m in SG]
fig,ax=plt.subplots(figsize=(5.6,4.0))
ax.plot(SG,g("naive_ideal"),"o--",color="#1f4e79",lw=1.8,ms=5,label="naive, ideal model")
ax.plot(SG,g("naive_hw"),"o-",color="#d1495b",lw=2.4,ms=6,label="naive, ibm\\_kawasaki")
ax.plot(SG,g("restored_ideal"),"s--",color="#66a182",lw=1.8,ms=5,label="restored, ideal model")
ax.plot(SG,g("restored_hw"),"s-",color="#edae49",lw=2.4,ms=6,label="restored, ibm\\_kawasaki")
fl=np.mean(g("naive_hw")[-2:])
ax.axhline(fl,color="0.5",ls=":",lw=1.6)
ax.annotate(f"device floor $\\approx${fl:.2f}",xy=(600,fl),xytext=(600,fl*1.35),fontsize=8,color="0.35")
ax.set_xscale("log",base=2); ax.set_yscale("log")
ax.set_xlabel("measurement shots $m$"); ax.set_ylabel("reconstruction error (TV)")
ax.set_title("Ideal forward model vs a real device ($n{=}6$)",fontsize=10)
ax.grid(alpha=0.3,which="both"); ax.legend(fontsize=8,loc="lower left")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_hw.pdf",bbox_inches="tight")
plt.savefig(f"{OUT}/fig_hw.png",dpi=140,bbox_inches="tight"); print("saved fig_hw")
for m in SG:
    r=rows[str(m)]
    print(f"  m={m:>5} naive hw/ideal ratio {r['naive_hw']/r['naive_ideal']:.2f}x   "
          f"restorer cuts hw error by {100*(1-r['restored_hw']/r['naive_hw']):.0f}%")
