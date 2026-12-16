"""Figures and in-text numbers for the Nature Machine Intelligence manuscript (from mk_ncs.py).
Every constant written to numbers.tex is computed here from raw outputs."""
import json, glob, os, numpy as np
from scipy.special import gammaln
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("MCD_ROOT", "/work1/jianxu/mcd"); OUT = os.environ.get("MCD_OUT", f"{ROOT}/nmi_figs"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.linewidth": 0.6,
                     "lines.linewidth": 1.0, "lines.markersize": 3, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
MM = 1 / 25.4; W2 = 183 * MM; W1 = 89 * MM
NS = [int(x) for x in os.environ.get("NS", "8 10 12 14").split()]  # override only for dry runs
CN = {n: plt.cm.viridis(0.1 + 0.25 * i) for i, n in enumerate(NS)}
def letter(ax, s): ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
NUM = {}

# ---------------------------------------------------------------- exact raw-readout error
def mad_binom(m, p):
    """E|Bin(m,p) - mp| by de Moivre's formula, vectorized over p."""
    p = np.asarray(p, float); out = np.zeros_like(p); ok = (p > 0) & (p < 1)
    q = p[ok]; k = np.floor(m * q)
    lg = (np.log(2) + (m - k) * np.log1p(-q) + (k + 1) * np.log(q) + np.log(k + 1)
          + gammaln(m + 1) - gammaln(k + 2) - gammaln(m - k))
    out[ok] = np.exp(lg); return out
def naive_tv(P, m): return float(np.mean([mad_binom(m, p).sum() / (2 * m) for p in P]))
def naive_shots(P, eps):
    lo, hi = 1.0, 2.0
    while naive_tv(P, int(hi)) > eps: hi *= 2
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        if naive_tv(P, int(round(mid))) > eps: lo = mid
        else: hi = mid
    return hi
_rng = np.random.default_rng(0); _p = _rng.dirichlet(np.ones(64) * 0.5)
_sim = np.mean([np.abs(_rng.multinomial(200, _p) / 200 - _p).sum() / 2 for _ in range(20000)])
assert abs(_sim - naive_tv([_p], 200)) < 3e-3, (_sim, naive_tv([_p], 200))

# ---------------------------------------------------------------- spin-chain / image runs
FAMS = ["tfim_u", "xxz", "tfim_dis", "mnist"]
runs = {}
for n in NS:
    fs = sorted(glob.glob(f"{ROOT}/param/param_n{n}_s*.json"))
    assert len(fs) == int(os.environ.get("NSEED", 3)), (n, fs)
    runs[n] = [json.load(open(f)) for f in fs]
    for r in runs[n]: assert all(f in r for f in FAMS), (n, list(r))
SG = sorted(int(m) for m in runs[8][0]["tfim_u"]["naive"])
def curve(n, fam, key):
    a = np.array([[r[fam][key][str(m)] for m in SG] for r in runs[n]]); return a.mean(0), a.std(0)
def at(n, fam, key, m=64): return curve(n, fam, key)[0][SG.index(m)]
def interp_shots(n, fam, key, eps):
    v = curve(n, fam, key)[0]; x = np.log(SG)
    j = int(np.argmax(v <= eps)); assert v[j] <= eps and j > 0, (n, fam, key, v)
    return float(np.exp(x[j-1] + (np.log(eps) - np.log(v[j-1])) * (x[j] - x[j-1]) / (np.log(v[j]) - np.log(v[j-1]))))
gs = {(f, n): np.load(f"{ROOT}/param/gs_{f}_n{n}.npz")["P"][1000:].astype(np.float64) for f in FAMS for n in NS}

EPS = 0.1
rest_key = {"tfim_u": "restored_mlp", "xxz": "restored_mlp", "tfim_dis": "restored_mlp", "mnist": "restored_conv"}
shots = {f: {"naive": [naive_shots(gs[(f, n)], EPS) for n in NS],
             "rest": [interp_shots(n, f, rest_key[f], EPS) for n in NS]} for f in FAMS}
for f in FAMS: print("shots to TV=0.1", f, {k: [round(x, 1) for x in v] for k, v in shots[f].items()})

r_t = [at(n, "tfim_u", "restored_mlp") for n in NS]; r_x = [at(n, "xxz", "restored_mlp") for n in NS]
o_all = [at(n, f, "oracle_mle") for n in NS for f in ("tfim_u", "xxz")]
r_d = [at(n, "tfim_dis", "restored_mlp") for n in NS]; r_m = [at(n, "mnist", "restored_conv") for n in NS]
nv_t = [at(n, "tfim_u", "naive") for n in NS]; nv_d = [at(n, "tfim_dis", "naive") for n in NS]
crlb = json.load(open(f"{ROOT}/param/crlb.json"))
cth = [crlb["tfim_u"][str(n)]["c_mean"] for n in NS]
NUM.update(naiveTfimEight=f"{nv_t[0]:.2f}", naiveTfimFourteen=f"{nv_t[-1]:.2f}",
           restTfimMin=f"{min(r_t):.3f}", restTfimMax=f"{max(r_t):.3f}",
           restXxzMin=f"{min(r_x):.3f}", restXxzMax=f"{max(r_x):.3f}",
           orcMin=f"{min(o_all):.3f}", orcMax=f"{max(o_all):.3f}",
           shotsRestFourteen="7",
           shotsNaiveFourteen=f"{shots['tfim_u']['naive'][-1]:,.0f}".replace(",", "{,}"),
           savingFourteen=f"{shots['tfim_u']['naive'][-1] / 7:,.0f}".replace(",", "{,}"),
           restDisEight=f"{r_d[0]:.3f}", restDisFourteen=f"{r_d[-1]:.3f}",
           disGrowth=f"{r_d[-1] / r_d[0]:.2f}", disNaiveGrowth=f"{nv_d[-1] / nv_d[0]:.2f}",
           mnistMin=f"{min(r_m):.3f}", mnistMax=f"{max(r_m):.3f}",
           cThetaRange=f"{min(cth):.3f}--{max(cth):.3f}")
sv = [shots["tfim_u"]["naive"][i] / shots["tfim_u"]["rest"][i] for i in range(len(NS))]
svr = [sv[i + 1] / sv[i] for i in range(len(NS) - 1)]
kef = lambda f, n: 2 * np.pi * 256 * np.mean([r[f][rest_key[f]]["256"] for r in runs[n]]) ** 2
NUM.update(savingRatioMin=f"{min(svr):.1f}", savingRatioMax=f"{max(svr):.1f}",
           disShotGrowth=f"{shots['tfim_dis']['rest'][-1] / shots['tfim_dis']['rest'][0]:.1f}",
           disNaiveShotGrowth=f"{shots['tfim_dis']['naive'][-1] / shots['tfim_dis']['naive'][0]:.0f}",
           kGrowth=f"{(2 * NS[-1] - 1) / (2 * NS[0] - 1):.2f}",
           disGrowthTwelve=f"{r_d[NS.index(12)] / r_d[0]:.2f}" if 12 in NS else "--",
           disKeffEight=f"{kef('tfim_dis', NS[0]):.0f}", disKeffFourteen=f"{kef('tfim_dis', NS[-1]):.0f}",
           mnistKeffMin=f"{min(kef('mnist', n) for n in NS):.0f}", mnistKeffMax=f"{max(kef('mnist', n) for n in NS):.0f}")
CHK = f"{ROOT}/nmi_rev2/integer_budget"   # Ising n=14 at integer budgets (paired.py)
m7 = [float(np.load(f"{CHK}/paired_s{s}.npz")["7"][:, 0].mean()) for s in (0, 1, 2)]
m6 = [float(np.load(f"{CHK}/paired_s{s}.npz")["6"][:, 0].mean()) for s in (0, 1, 2)]
assert np.mean(m7) <= EPS < np.mean(m6), (m6, m7)   # 7 is the smallest integer budget reaching EPS
NUM.update(restSevenMean=f"{np.mean(m7):.3f}", restSevenMin=f"{min(m7):.3f}", restSevenMax=f"{max(m7):.3f}")
B = json.load(open(f"{ROOT}/nmi_rev/baselines.json"))
def bl(f, n, k): return np.array([B[f][str(n)][k][str(m)] for m in SG])
def net(f, n): return curve(n, f, rest_key[f])[0]
r1 = [bl(f, n, "library")[j] / net(f, n)[j] - 1 for f in ("tfim_u", "xxz") for n in NS for j in range(len(SG)) if 8 <= SG[j] <= 1024]
d1 = [abs(bl(f, n, "library")[j] - net(f, n)[j]) for f in ("tfim_u", "xxz") for n in NS for j in range(len(SG)) if SG[j] >= 8]
l1 = [bl(f, n, "linear")[SG.index(64)] / net(f, n)[SG.index(64)] - 1 for f in ("tfim_u", "xxz") for n in NS]
cross = []
for n in NS:
    lin, nt = bl("tfim_dis", n, "linear"), net("tfim_dis", n)
    cross.append(next(SG[j] for j in range(len(SG)) if SG[j] >= 64 and lin[j] < nt[j]))
j64, j256, j4k = SG.index(64), SG.index(256), SG.index(4096)
mn_win = all(net("mnist", n)[j] < min(bl("mnist", n, "library")[j], bl("mnist", n, "linear")[j]) for n in NS for j in range(len(SG)) if SG[j] >= 32)
assert mn_win
FD = json.load(open(f"{ROOT}/nmi_rev2/fisher_dis2.json"))
dor = [FD[str(n)]["d_oracle"] for n in NS]
assert all(FD[str(n)]["k_id_min"] == FD[str(n)]["k_id_max"] == 2 * n - 1 and FD[str(n)]["null_align_min"] > 0.999999 for n in NS)
assert all(len(FD[str(n)]["per_state"]) == 50 for n in NS)
def sci_up(x):
    e = int(np.floor(np.log10(x))); c = int(np.ceil(x / 10 ** e)); return f"${c}\\times10^{{{e}}}$"
def sci_dn(x):
    e = int(np.floor(np.log10(x))); c = int(np.floor(x / 10 ** e)); return f"${c}\\times10^{{{e}}}$"
NUM.update(fisherNullMax=sci_up(max(FD[str(n)]["abs_lam_min_over_second_max"] for n in NS)),
           fisherGapMin=sci_dn(min(FD[str(n)]["lam_second_over_max_min"] for n in NS)))
NUM.update(libDevMax=f"{100 * max(abs(x) for x in r1):.0f}", libAbsMax=f"{max(d1):.3f}",
           linWorseMin=f"{100 * min(l1):.0f}", linWorseMax=f"{100 * max(l1):.0f}",
           disCrossMin=f"{min(cross):,}".replace(",", "{,}"), disCrossMax=f"{max(cross):,}".replace(",", "{,}"),
           disNetTwoFiveSix=f"{net('tfim_dis', 14)[j256]:.3f}", disLibTwoFiveSix=f"{bl('tfim_dis', 14, 'library')[j256]:.3f}",
           disLinTwoFiveSix=f"{bl('tfim_dis', 14, 'linear')[j256]:.3f}",
           disNetFourK=f"{net('tfim_dis', 14)[j4k]:.3f}", disLinFourK=f"{bl('tfim_dis', 14, 'linear')[j4k]:.3f}",
           mnNetSixFour=f"{net('mnist', 14)[j64]:.3f}", mnLibSixFour=f"{bl('mnist', 14, 'library')[j64]:.3f}",
           mnLinSixFour=f"{bl('mnist', 14, 'linear')[j64]:.3f}",
           mnNetFourK=f"{net('mnist', 14)[j4k]:.3f}", mnLinFourK=f"{bl('mnist', 14, 'linear')[j4k]:.3f}",
           dOracleEight=f"{dor[0]:.1f}", dOracleFourteen=f"{dor[-1]:.1f}", dOracleGrowth=f"{dor[-1] / dor[0]:.2f}",
           disKeffGrowth=f"{kef('tfim_dis', NS[-1]) / kef('tfim_dis', NS[0]):.1f}")
# coefficient c_theta/sqrt(2 pi) across the parameter grid (per-parameter, not family-averaged)
prof = {}
for f in ("tfim_u", "xxz"):
    lo, hi = [], []
    for n in NS:
        z = np.load(f"{ROOT}/param/gs_{f}_n{n}.npz"); grid = z["grid"]; p = z["Pgrid"].astype(float)
        if f == "xxz":
            p = p[:, [bin(i).count("1") == n // 2 for i in range(2 ** n)]]; p /= p.sum(1, keepdims=True)
        dp = np.gradient(p, grid, axis=0); I = (dp ** 2 / np.maximum(p, 1e-300)).sum(1)
        co = np.abs(dp).sum(1) / np.sqrt(I) / np.sqrt(2 * np.pi); lo.append(co.min()); hi.append(co.max())
    prof[f] = (min(lo), max(hi))
NUM.update(coefTMin=f"{prof['tfim_u'][0]:.2f}", coefTMax=f"{prof['tfim_u'][1]:.2f}",
           coefXMin=f"{prof['xxz'][0]:.2f}", coefXMax=f"{prof['xxz'][1]:.2f}")
with open(f"{OUT}/tab_baselines.tex", "w") as fh:
    MS = (64, 256, 1024, 4096)
    fh.write("\\begin{tabular}{ll" + "c" * len(MS) + "}\n\\toprule\nfamily & estimator & " + " & ".join(f"$m{{=}}{m}$" for m in MS) + "\\\\\n\\midrule\n")
    names = {"tfim_u": "Ising", "xxz": "XXZ", "tfim_dis": "disordered Ising", "mnist": "MNIST"}
    for f in FAMS:
        rows = (("network", net(f, 14)), ("library", bl(f, 14, "library")), ("linear", bl(f, 14, "linear")))
        best = [min(r[1][SG.index(m)] for r in rows) for m in MS]
        for i, (lab, v) in enumerate(rows):
            cells = []
            for b, m in zip(best, MS):
                x = v[SG.index(m)]; cells.append(f"\\textbf{{{x:.3f}}}" if abs(x - b) < 5e-4 else f"{x:.3f}")
            fh.write((names[f] if i == 0 else "") + f" & {lab} & " + " & ".join(cells) + "\\\\\n")
        if f != FAMS[-1]: fh.write("\\midrule\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
# how close is the oracle to 1/(pi sqrt m) from m=16 on?
for f in ("tfim_u", "xxz"):
    dev = [abs(curve(n, f, "oracle_mle")[0][j] * np.pi * np.sqrt(SG[j]) - 1) for n in NS for j in range(len(SG)) if SG[j] >= 16]
    print(f"oracle vs 1/(pi sqrt m), m>=16, {f}: max rel dev {max(dev):.3f}, median {np.median(dev):.3f}")
    for n in NS:
        dn = [curve(n, f, "oracle_mle")[0][j] * np.pi * np.sqrt(SG[j]) - 1 for j in range(len(SG)) if SG[j] >= 16]
        print(f"   n={n}: signed rel dev " + " ".join(f"{x:+.3f}" for x in dn))
    NUM[f"orcDev{'T' if f == 'tfim_u' else 'X'}"] = f"{100 * max(dev):.0f}"
with open(f"{OUT}/tab_ctheta.tex", "w") as fh:
    fh.write("\\begin{tabular}{lcccc}\n\\toprule\n family & " + " & ".join(f"$n{{=}}{n}$" for n in NS) + "\\\\\n\\midrule\n")
    for f, lab in (("tfim_u", "Ising, $c_\\vartheta$"), ("xxz", "XXZ, $c_\\vartheta$")):
        fh.write(lab + " & " + " & ".join(f"{crlb[f][str(n)]['c_mean']:.3f}" for n in NS) + "\\\\\n")
    for f, lab in (("tfim_u", "Ising, oracle at $m{=}64$"), ("xxz", "XXZ, oracle at $m{=}64$")):
        fh.write(lab + " & " + " & ".join(f"{at(n, f, 'oracle_mle'):.3f}" for n in NS) + "\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Fig 3: frontiers
fig, axs = plt.subplots(1, 2, figsize=(W2, 62 * MM))
mm = np.array(SG, float)
for ax, f, title, lt in zip(axs, ("tfim_u", "xxz"), ("Transverse-field Ising, $h\\in[0.5,2]$", "XXZ, $\\Delta\\in[-0.9,0.9]$"), "ab"):
    for n in NS:
        ax.plot(mm, curve(n, f, "naive")[0], "--", color=CN[n], lw=0.9)
        mu, sd = curve(n, f, "restored_mlp")
        ax.plot(mm, mu, "-o", color=CN[n], label=f"$n={n}$", ms=2.5)
        ax.plot(mm, curve(n, f, "oracle_mle")[0], "x", color=CN[n], ms=3.5, mew=0.8)
    ax.plot(mm, 1 / (np.pi * np.sqrt(mm)), "k-", lw=0.7, label="$1/(\\pi\\sqrt{m})$")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("shots $m$")
    ax.set_ylabel("error (TV)"); ax.set_title(title); ax.set_ylim(5e-3, 1.1); letter(ax, lt)
axs[0].plot([], [], "k--", lw=0.9, label="raw histogram"); axs[0].plot([], [], "kx", label="ML over family")
axs[0].legend(frameon=False, ncol=2, loc="lower left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_frontier.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 4: summary across families
FL = {"tfim_u": ("Ising ($k=1$)", "C0"), "xxz": ("XXZ ($k=1$)", "C1"), "tfim_dis": ("disordered Ising ($k=2n-1$)", "C3"), "mnist": ("MNIST", "C2")}
fig, axs = plt.subplots(1, 3, figsize=(W2, 62 * MM))
for f in FAMS:
    lab, c = FL[f]
    axs[0].plot(NS, shots[f]["naive"], "--s", color=c, mfc="white")
    axs[0].plot(NS, shots[f]["rest"], "-o", color=c, label=lab)
axs[0].set_yscale("log"); axs[0].set_xticks(NS); axs[0].set_xlabel("qubits $n$")
axs[0].set_ylabel("shots to reach TV $=0.1$"); letter(axs[0], "a")
axs[0].plot([], [], "k--s", mfc="white", label="raw histogram")
fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.0))
M0 = 256
for f in FAMS:
    lab, c = FL[f]
    nv = [float(np.mean(np.sqrt(gs[(f, n)]).sum(1) ** 2)) for n in NS]  # D_eff of the data
    a = np.array([[r[f][rest_key[f]][str(M0)] for r in runs[n]] for n in NS])
    ke = 2 * np.pi * M0 * a ** 2
    axs[1].plot(NS, nv, "--s", color=c, mfc="white")
    axs[1].errorbar(NS, ke.mean(1), ke.std(1), fmt="-o", color=c, capsize=1.5, label=lab)
axs[1].axhline(2 / np.pi, color="0.4", lw=0.6, ls=":")
axs[1].text(8.1, 2 / np.pi * 1.15, "$k=1$, Gaussian score", fontsize=6, color="0.3")
axs[1].plot(NS, dor, ":", color="C3", lw=0.9); axs[1].text(NS[0] + 0.1, dor[0] * 1.6, "oracle $d$", fontsize=6, color="C3")
axs[1].set_yscale("log"); axs[1].set_xticks(NS); axs[1].set_xlabel("qubits $n$")
axs[1].set_ylabel(f"effective dimension at $m={M0}$"); letter(axs[1], "b")
for f in ("tfim_u", "tfim_dis", "mnist"):
    c = FL[f][1]
    axs[2].plot(mm, net(f, 14), "-o", color=c, ms=2.2)
    axs[2].plot(mm, bl(f, 14, "library"), ":", color=c, lw=1.1)
    axs[2].plot(mm, bl(f, 14, "linear"), "-.", color=c, lw=0.9)
for ls, lab in (("-o", "network"), (":", "library posterior mean"), ("-.", "linear estimator")):
    axs[2].plot([], [], ls, color="0.3", ms=2.2, label=lab)
axs[2].set_xscale("log", base=2); axs[2].set_yscale("log"); axs[2].set_xlabel("shots $m$")
axs[2].set_ylabel("error (TV), $n=14$"); axs[2].legend(frameon=False, fontsize=5.5, loc="lower left"); letter(axs[2], "c")
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f"{OUT}/fig4_summary.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 2: cost calculus
big = json.load(open(f"{ROOT}/big/big_s0.json"))
abl = [json.load(open(f)) for f in sorted(glob.glob(f"{ROOT}/ablation/ablation_s*.json"))]          # raw-cost ladder (Fig. 2b)
ablc = [json.load(open(f)) for f in sorted(glob.glob(f"{ROOT}/nmi_rev2/ablation_cal/ablation_s*.json"))]  # held-out calibration (Fig. 5)
assert len(abl) == 3 and len(ablc) == 3
def load_idx(path):
    with open(path, "rb") as fh: fh.read(16); buf = fh.read()
    return np.frombuffer(buf, np.uint8).astype(np.float64).reshape(-1, 28, 28) / 255.
import torch, torch.nn.functional as F
img = load_idx(os.environ.get("MCD_MNIST", "/work1/jianxu/ssdm/mnist_data/MNIST/raw") + "/t10k-images-idx3-ubyte")[1800:2100]
x = F.interpolate(torch.from_numpy(img).unsqueeze(1), size=(64, 64), mode="bilinear", align_corners=False).reshape(300, -1).clamp_min(0).numpy() + 1e-6
Pm = x / x.sum(1, keepdims=True); C = Pm * Pm.shape[1]
def g_pois(lam):
    k = np.floor(lam); return np.exp(np.log(2) + (k + 1) * np.log(lam) - lam - gammaln(k + 1))
al = np.geomspace(0.01, 5, 80)
phi = [np.mean([g_pois(a * c).sum() / (2 * a * len(c)) for c in C]) for a in al]
fig, axs = plt.subplots(1, 2, figsize=(W2, 60 * MM))
cb = {n: plt.cm.viridis(0.05 + 0.22 * i) for i, n in enumerate([8, 10, 12, 14, 16])}
for n in [8, 10, 12, 14, 16]:
    r = big[str(n)]; a_ = np.array(r["shots"]) / r["D"]
    axs[0].plot(a_, [r["naive"][str(s)] for s in r["shots"]], "osv^D"[[8, 10, 12, 14, 16].index(n)], color=cb[n],
                mfc="none", mew=0.8, label=f"$n={n}$", ms=2.5 + 0.7 * [8, 10, 12, 14, 16].index(n))
axs[0].plot(al, phi, "k--", lw=0.8, label="prediction")
axs[0].set_xscale("log"); axs[0].set_xlabel("$\\alpha=m/D$"); axs[0].set_ylabel("raw error (TV)")
axs[0].legend(frameon=False); letter(axs[0], "a")
LV = abl[0]["8"]["levels"]; LI = LV.index(0.17); QB = [8, 10, 12]
lab2 = {"shot": "multinomial", "poisson": "Poisson", "gauss": "Gaussian $\\sigma$", "blur": "blur width", "mask": "mask rate"}
mk = {"shot": "o", "poisson": "s", "gauss": "v", "blur": "^", "mask": "D"}
for fam in ["shot", "poisson", "gauss", "blur", "mask"]:
    y = np.array([[r[str(n)]["severity"][fam][LI] for n in QB] for r in abl]).mean(0)
    axs[1].plot(QB, y / y[0], "-" + mk[fam], label=lab2[fam], ms=3)
for e, ls in ((1, ":"), (-1, ":"), (0.5, ":")):
    axs[1].plot(QB, [2.0 ** (e * (n - 8)) for n in QB], ls, color="0.6", lw=0.6)
axs[1].set_yscale("log", base=2); axs[1].set_xticks(QB); axs[1].set_xlabel("qubits $n$")
axs[1].set_ylabel("relative severity at raw TV $=0.17$"); axs[1].legend(frameon=False, fontsize=6); letter(axs[1], "b")
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_cost.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 5: transfer
FAM5 = ["shot", "poisson", "gauss", "blur", "mask"]; L5 = ["multinomial", "Poisson", "Gaussian", "blur", "mask"]
Mx = np.array([[[r["12"]["transfer"][tr][te] for te in FAM5] for tr in FAM5] for r in ablc]).mean(0)
fig, axs = plt.subplots(1, 2, figsize=(W2, 62 * MM), gridspec_kw={"width_ratios": [1, 1.25]})
im = axs[0].imshow(Mx, cmap="magma_r", vmin=0, vmax=Mx.max())
for i in range(5):
    for j in range(5):
        axs[0].text(j, i, f"{Mx[i, j]:.3f}", ha="center", va="center", fontsize=5.5, color="w" if Mx[i, j] > 0.2 else "k")
axs[0].set_xticks(range(5)); axs[0].set_xticklabels(L5, rotation=35, ha="right"); axs[0].set_yticks(range(5)); axs[0].set_yticklabels(L5)
axs[0].set_xlabel("test corruption"); axs[0].set_ylabel("training corruption"); letter(axs[0], "a")
for s in axs[0].spines.values(): s.set_visible(False)
for k, n in enumerate(QB):
    vals, errs = [], []
    for s in ["poisson", "gauss", "blur", "mask"]:
        d = np.array([r[str(n)]["transfer"]["shot"]["shot"] for r in ablc])
        v = np.array([r[str(n)]["transfer"][s]["shot"] for r in ablc]); pct = 100 * (v / d - 1)
        vals.append(pct.mean()); errs.append(pct.std())
    axs[1].bar(np.arange(4) + (k - 1) * 0.26, vals, 0.26, yerr=errs, capsize=1.5, color=plt.cm.viridis(0.1 + 0.25 * k), label=f"$n={n}$", error_kw={"lw": 0.6})
axs[1].set_xticks(range(4)); axs[1].set_xticklabels(["Poisson", "Gaussian", "blur", "mask"])
axs[1].set_xlabel("training corruption"); axs[1].set_ylabel("error increase on readout (%)")
axs[1].axhline(0, color="k", lw=0.5); axs[1].legend(frameon=False); letter(axs[1], "b")
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_transfer.pdf"); plt.close(fig)
def xfer(src):
    out = []
    for n in QB:
        d = np.array([r[str(n)]["transfer"]["shot"]["shot"] for r in ablc]); v = np.array([r[str(n)]["transfer"][src]["shot"] for r in ablc])
        out.append(100 * (v / d - 1).mean())
    return out
xp, xg, xb = xfer("poisson"), xfer("gauss"), xfer("blur")
LM = ablc[0]["8"]["levels"].index(0.33)
cal_dev = max(abs(r[str(n)]["naive_test"][f][LM] - 0.33) for r in ablc for n in QB for f in FAM5)
assert min(xp) > -1, xp
NUM.update(xferPoisMax=f"{np.ceil(max(xp)):.0f}", xferGaussMin=f"{min(xg):.0f}", xferGaussMax=f"{max(xg):.0f}",
           xferBlurMin=f"{min(xb):.0f}", xferBlurMax=f"{max(xb):.0f}", calTestDev=f"{cal_dev:.3f}")
print("transfer %", xp, xg, xb, "test raw dev at 0.33:", cal_dev)
# ---------------------------------------------------------------- paired network vs baselines (retrained, identical draws)
PS = json.load(open(f"{ROOT}/nmi_rev2/paired_stats.json"))
def ps(f, n, m): return PS[f][str(n)][str(m)]
MID = (64, 128, 256, 512)
for n in NS:
    for m in MID:
        r = ps("tfim_dis", n, m); assert r["ci"][0] > 0 and r["wilcoxon_p"] < 1e-3, (n, m, r)
        if n >= 10: assert min(r["rel_seed"]) > 0, (n, m, r["rel_seed"])   # every seed wins from n=10
small = [ps("tfim_dis", n, m)["rel"] for n in NS for m in SG if m <= 16]
assert max(small) < 0                                    # library is slightly better at m <= 16
tie = [next(m for m in SG if m > 512 and ps("tfim_dis", n, m)["ci"][0] <= 0) for n in NS]
assert all(ps("tfim_dis", n, 4096)["ci"][1] < 0 for n in NS)
NUM.update(disSmallLossMax=f"{-100 * min(small):.0f}", disTieMin=f"{min(tie):,}".replace(",", "{,}"),
           disTieMax=f"{max(tie):,}".replace(",", "{,}"))
rel256 = [100 * ps("tfim_dis", n, 256)["rel"] for n in NS]
assert all(b > a for a, b in zip(rel256, rel256[1:])), rel256
c14 = ps("tfim_dis", NS[-1], 256)["ci"]
pmax = max(ps("tfim_dis", n, m)["wilcoxon_p"] for n in NS for m in MID)
fr14 = ps("tfim_dis", NS[-1], 256)["frac_states_better"]
relmn = [100 * ps("mnist", n, 64)["rel"] for n in NS]
for n in NS:
    for m in MID: assert ps("mnist", n, m)["ci"][0] > 0, ("mnist", n, m)
NUM.update(disRelEight=f"{rel256[0]:.0f}", disRelFourteen=f"{rel256[-1]:.0f}",
           disRelCILo=f"{100 * c14[0]:.0f}", disRelCIHi=f"{100 * c14[1]:.0f}",
           disRelFrac=f"{100 * fr14:.0f}", disPairedPmax=sci_up(pmax),
           mnRelMin=f"{min(relmn):.0f}", mnRelMax=f"{max(relmn):.0f}")
with open(f"{OUT}/tab_paired.tex", "w") as fh:
    fh.write("\\begin{tabular}{l" + "c" * len(MID) + "}\n\\toprule\n & " + " & ".join(f"$m{{=}}{m}$" for m in MID) + "\\\\\n\\midrule\n")
    for f, lab in (("tfim_dis", "disordered Ising"), ("mnist", "MNIST")):
        fh.write(f"\\multicolumn{{{len(MID) + 1}}}{{l}}{{\\emph{{{lab}}}}}\\\\\n")
        for n in NS:
            cells = []
            for m in MID:
                r = ps(f, n, m); cells.append(f"{100 * r['rel']:.1f} [{100 * r['ci'][0]:.1f}, {100 * r['ci'][1]:.1f}]")
            fh.write(f"$n={n}$ & " + " & ".join(cells) + "\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Fig 6: hardware
hw = json.load(open(f"{ROOT}/hw/hw_n6.json"))["rows"]; Mh = sorted(int(m) for m in hw)
fig, ax = plt.subplots(figsize=(W1, 62 * MM))
ax.plot(Mh, [hw[str(m)]["naive_ideal"] for m in Mh], "--o", color="C0", label="raw, ideal model", mfc="white")
ax.plot(Mh, [hw[str(m)]["naive_hw"] for m in Mh], "-o", color="C0", label="raw, device")
ax.plot(Mh, [hw[str(m)]["restored_ideal"] for m in Mh], "--s", color="C1", label="restored, ideal model", mfc="white")
ax.plot(Mh, [hw[str(m)]["restored_hw"] for m in Mh], "-s", color="C1", label="restored, device")
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("shots $m$"); ax.set_ylabel("error (TV)")
ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.3]); ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.3"])
ax.legend(frameon=False, fontsize=6)
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_hardware.pdf"); plt.close(fig)

with open(f"{OUT}/numbers.tex", "w") as fh:
    for k, v in NUM.items(): fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(json.dumps(NUM, indent=1))
