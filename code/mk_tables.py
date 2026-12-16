"""Emit the LaTeX bodies for the E1 and E2 tables from the raw JSON, with seed stats."""
import json, glob, numpy as np, os
OUT = "/work1/jianxu/mcd"

# ---------- E1 ----------
R = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/ablation/ablation_s*.json"))]
full = max((sorted(int(k) for k in r.keys()) for r in R), key=len)
R = [r for r in R if sorted(int(k) for k in r.keys()) == full]
QB, FAM = full, ["shot", "poisson", "gauss", "blur", "mask"]
LEVELS = R[0][str(QB[0])]["levels"]; LI = LEVELS.index(0.17); MID = 6
print(f"% E1: {len(R)} complete seeds, qubits {QB}\n")

PARAM = {"shot": "shots $m$", "poisson": "rate $m$", "gauss": r"noise scale $\sigma$",
         "blur": "width $w$", "mask": "dropout rate $r$"}
print("% ---- Table: resource scaling ----")
for fam in FAM:
    y = np.array([[r[str(n)]["severity"][fam][LI] for n in QB] for r in R])
    mu, sd = y.mean(0), y.std(0)
    rat = [mu[i+1]/mu[i] for i in range(len(QB)-1)]
    def fmt(m, s):
        if m >= 10:   return f"${m:.0f}\\!\\pm\\!{s:.0f}$"
        if m >= 0.01: return f"${m:.3f}$"
        return f"${m:.2e}$".replace("e-0", r"{\cdot}10^{-").replace("$", "$") + "}$" if False else f"${m:.2e}$"
    cells = " & ".join(fmt(m, s) for m, s in zip(mu, sd))
    print(f"{fam:8s} & {PARAM[fam]:22s} & {cells} & $\\times{rat[0]:.2f}$, $\\times{rat[1]:.2f}$ \\\\")

print("\n% ---- Table: transfer matrix (mean over seeds) ----")
print(f"% severity matched to naive TV = {LEVELS[MID]}, n = {QB[-1]}")
n = QB[-1]
for ftr in FAM:
    row = []
    for fte in FAM:
        v = np.array([r[str(n)]["transfer"][ftr][fte] for r in R])
        cell = f"{v.mean():.3f}"
        row.append(f"\\textbf{{{cell}}}" if ftr == fte else cell)
    print(f"{ftr:8s} & " + " & ".join(row) + " \\\\")

print("\n% ---- transfer penalty onto real readout (for the text) ----")
allpen = {"gauss": [], "blur": [], "mask": [], "poisson": []}
for n in QB:
    d = np.array([r[str(n)]["transfer"]["shot"]["shot"] for r in R])
    line = f"%  n={n}: diag {d.mean():.3f}+-{d.std():.3f}"
    for s in allpen:
        v = np.array([r[str(n)]["transfer"][s]["shot"] for r in R])
        pen = 100 * (v / d - 1)
        allpen[s].append(pen)
        line += f" | {s} {pen.mean():+.0f}%+-{pen.std():.0f}"
    print(line)
print("%  ranges over all n and seeds:")
for s, v in allpen.items():
    a = np.concatenate(v)
    print(f"%    {s:8s} {a.min():+.0f}% .. {a.max():+.0f}%")

# ---------- E2 ----------
print("\n\n% ---- Table: expressivity barrier (E2) ----")
files = sorted(glob.glob(f"{OUT}/scale/scale_s*.json")) + sorted(glob.glob(f"{OUT}/scale12/scale_s*.json"))
S = {}
for f in files:
    for k, v in json.load(open(f)).items():
        S.setdefault(k, {"side": v["side"], "naive": v["naive"], "teacher": v["teacher"], "depths": {}})
        S[k]["depths"].update(v["depths"])
if not S:
    print("% (no E2 results yet)")
else:
    for nk in sorted(S, key=int):
        r = S[nk]
        for Lk in sorted(r["depths"], key=int):
            d = r["depths"][Lk]
            ovf = d.get("pqc_overfit8_train"); dis = d.get("pqc_distill_test")
            cm = d.get("cls_matched")
            if ovf is None or dis is None:
                print(f"% n={nk} L={Lk}: incomplete (cls-matched {cm})")
                continue
            print(f"{nk} & {Lk} & {r['naive']:.3f} & {r['teacher']:.3f} & "
                  f"{cm:.3f} \\,({d['cls_matched_params']}p) & {ovf:.3f} & "
                  f"{dis:.3f} \\,({d['pqc_params']}p) & ${dis-cm:+.3f}$ \\\\")
