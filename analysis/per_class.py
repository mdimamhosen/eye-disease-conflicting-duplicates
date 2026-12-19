"""Per-class table for the full single model and R1, seed 0. usage: per_class.py <original_split.csv> <eye_ablation dir>"""
import sys, os, runpy, io, contextlib
import numpy as np
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_tables.py"))
R, clean, y0, cls = g["R"], g["clean"], g["y0"], g["cls"]
SHORT = [c.replace(" Color Fundus", "") for c in cls]; SHORT = [c[0]+c[1:].lower() for c in SHORT]
z = {r: np.load(f"{R}/{r}/seed0/probs.npz") for r in ("S6_ema", "R1_fundus_prep")}
h = z["S6_ema"]["original_plain"][clean].argmax(1); y = y0[clean]
def rec(r, e, k):
    p, t = z[r][e+"_plain"], z[r][e+"_y"]; mp = np.unique(t)
    return f"{(mp[p[:, mp].argmax(1)][t==k]==k).mean():.3f}" if k in mp else "--"
L = [r"\begin{tabular}{lrcccccccc}", r"\toprule", r" & \multicolumn{4}{c}{Clean internal, full model} & \multicolumn{2}{c}{JSIEC recall} & \multicolumn{2}{c}{Kaggle EDC recall} \\",
     r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}", r"Class & $n$ & Precision & Recall & F1 & Full & R1 & Full & R1 \\", r"\midrule"]
L[0] = r"\begin{tabular}{lrccccccc}"
for k, c in enumerate(SHORT):
    tp = ((y==k)&(h==k)).sum(); pr, rc = tp/max((h==k).sum(),1), tp/(y==k).sum()
    L.append(f"{c} & {(y==k).sum()} & {pr:.3f} & {rc:.3f} & {2*pr*rc/max(pr+rc,1e-9):.3f} & " + " & ".join(rec(r, e, k) for e in ("JSIEC","KaggleEDC") for r in z) + r" \\")
L += [r"\bottomrule", r"\end{tabular}%"]
open(os.path.join(g["OUT"], "per_class.tex"), "w").write("\n".join(L)+"\n"); print("\n".join(L))
for r in z:
    p, t = z[r]["KaggleEDC_plain"], z[r]["KaggleEDC_y"]; mp = np.unique(t); q = mp[p[:, mp].argmax(1)]
    print(r, "EDC confusion (rows true)", [SHORT[m] for m in mp], [[int(((t==a)&(q==b)).sum()) for b in mp] for a in mp])
