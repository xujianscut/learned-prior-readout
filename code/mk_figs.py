"""Figures for the MCD paper: resource scaling + transfer structure."""
import json, glob, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/work1/jianxu/mcd"
seeds = sorted(glob.glob(f"{OUT}/ablation/ablation_s*.json"))
R = [json.load(open(f)) for f in seeds]
# keep only seeds that finished every qubit count (partial seeds are still running)
full = max((sorted(int(k) for k in r.keys()) for r in R), key=len)
R = [r for r in R if sorted(int(k) for k in r.keys()) == full]
print(f"using {len(R)}/{len(seeds)} complete seed(s); qubits {full}")
QB = full
FAM = ["shot", "poisson", "gauss", "blur", "mask"]
LEVELS = R[0][str(QB[0])]["levels"]
LI = LEVELS.index(0.17) if 0.17 in LEVELS else 8

COL = {"shot": "#1f4e79", "poisson": "#4a90d9", "gauss": "#d1495b",
       "blur": "#edae49", "mask": "#66a182"}
MRK = {"shot": "o", "poisson": "s", "gauss": "^", "blur": "v", "mask": "D"}

# ---------- Fig 1: severity needed for fixed naive error, vs n ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.plot(QB, [2.0 ** (n - QB[0]) for n in QB], "k:", lw=2.2, zorder=1,
        label=r"$\propto 2^{n}$ (a real budget)")
ax.axhline(1.0, color="0.55", lw=1.2, ls="-.", zorder=1, label="free (no cost in $n$)")
STY = {"shot": ("-", 3.0), "poisson": ("--", 2.0), "gauss": ("-", 2.0),
       "blur": ("-", 2.0), "mask": ("-", 2.0)}
for fam in FAM:
    y = np.array([[r[str(n)]["severity"][fam][LI] for n in QB] for r in R])
    y = y / y[:, :1]                      # normalize each seed to its own n=8 value
    mu, sd = y.mean(0), y.std(0)
    ls, lw = STY[fam]
    ax.errorbar(QB, mu, yerr=sd, marker=MRK[fam], color=COL[fam], lw=lw, ms=7,
                ls=ls, capsize=3, label=fam, zorder=3)
ax.set_yscale("log", base=2); ax.set_xticks(QB)
ax.set_xlabel("qubits $n$")
ax.set_ylabel(f"severity for naive TV = {LEVELS[LI]}\n(relative to $n$=8)")
ax.set_title("(a) Only counting severity is a resource")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17),
          frameon=False, columnspacing=1.2, handlelength=2.2)

# ---------- Fig 1b: transfer penalty onto real readout ----------
ax = axes[1]
width = 0.35
srcs = ["gauss", "blur", "mask", "poisson"]
x = np.arange(len(srcs))
for k, n in enumerate(QB):
    pen = []
    for s in srcs:
        v = np.array([r[str(n)]["transfer"][s]["shot"] for r in R])
        d = np.array([r[str(n)]["transfer"]["shot"]["shot"] for r in R])
        pen.append(100 * (v / d - 1).mean())
    ax.bar(x + (k - 1) * 0.27, pen, 0.25, label=f"$n$={n}",
           color=plt.cm.viridis(0.2 + 0.3 * k))
ax.axhline(0, color="k", lw=1)
ax.set_xticks(x); ax.set_xticklabels([f"train on\n{s}" for s in srcs])
ax.set_ylabel("% error increase on real readout")
ax.set_title("(b) Restorers do not transfer onto measurement")
ax.grid(alpha=0.3, axis="y")
ax.legend(fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17),
          frameon=False, columnspacing=1.6)
plt.tight_layout()
plt.savefig(f"{OUT}/fig_ablation.pdf", bbox_inches="tight")
plt.savefig(f"{OUT}/fig_ablation.png", dpi=140, bbox_inches="tight")
print(f"saved {OUT}/fig_ablation.pdf")

# ---------- Fig 2: the shot frontier ----------
res = json.load(open(f"{OUT}/results.json"))
SG = [2,4,8,16,32,64,128,256,512,1024]
fig, ax = plt.subplots(figsize=(6.0, 4.4))
hands = []
for k, n in enumerate([8, 10, 12]):
    r = res[str(n)]
    c = plt.cm.plasma(0.12 + 0.30 * k)
    h1, = ax.plot(SG, [r["naive"][str(m)] for m in SG], "--", marker="o", ms=4.5,
                  color=c, alpha=0.8)
    h2, = ax.plot(SG, [r["restored"][str(m)] for m in SG], "-", marker="s", ms=4.5,
                  color=c, lw=2.3)
    hands += [h1, h2]
ax.set_xscale("log", base=2)
ax.set_xlabel("measurement shots $m$   (= diffusion time)")
ax.set_ylabel("reconstruction error (TV)")
ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3, which="both")
# legend BELOW the axes so it never covers the curves; grouped naive/restored per n
ax.legend(hands, [lab for n in (8, 10, 12) for lab in (f"naive, $n$={n}",
                                                       f"MCD restoration, $n$={n}")],
          fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16),
          frameon=False, columnspacing=1.4, handlelength=2.4)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_frontier.pdf", bbox_inches="tight")
plt.savefig(f"{OUT}/fig_frontier.png", dpi=140, bbox_inches="tight")
print(f"saved {OUT}/fig_frontier.pdf")

# ---------- printed summary for the paper tables ----------
print("\n=== severity for naive TV = %.2f (mean +- sd over %d seeds) ===" % (LEVELS[LI], len(R)))
for fam in FAM:
    y = np.array([[r[str(n)]["severity"][fam][LI] for n in QB] for r in R])
    mu, sd = y.mean(0), y.std(0)
    rat = [mu[i+1]/mu[i] for i in range(len(QB)-1)]
    print(f"  {fam:8s} " + "  ".join(f"{m:9.4g}+-{s:<8.3g}" for m, s in zip(mu, sd))
          + "   ratios " + ", ".join(f"{x:.3f}" for x in rat))
print("\n=== transfer onto real readout (mean +- sd) ===")
for n in QB:
    d = np.array([r[str(n)]["transfer"]["shot"]["shot"] for r in R])
    print(f"  n={n}: shot->shot diag {d.mean():.3f}+-{d.std():.3f}", end="")
    for s in ["poisson", "gauss", "blur", "mask"]:
        v = np.array([r[str(n)]["transfer"][s]["shot"] for r in R])
        print(f" | {s}->shot {v.mean():.3f}+-{v.std():.3f} ({100*(v/d-1).mean():+.0f}%)", end="")
    print()
