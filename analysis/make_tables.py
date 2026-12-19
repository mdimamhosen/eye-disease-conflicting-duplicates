"""Build the result tables and paired tests from saved predictions.
usage: make_tables.py <original_split.csv> <eye_ablation dir>   (writes tables/*.tex and tables/stats.txt)"""
import os, sys, glob
from math import comb
import numpy as np, pandas as pd
o = pd.read_csv(sys.argv[1]); R = sys.argv[2]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables"); os.makedirs(OUT, exist_ok=True)
rng = np.random.RandomState(42); S = {}          # assign_70_20_10 from custom_10class_groupkfold.ipynb
for c, g in o.groupby("class_name"):
    ids = g.content_md5.drop_duplicates().tolist(); rng.shuffle(ids)
    n = len(ids); tr = int(round(n*.7)); va = int(round(n*.2))
    if tr+va > n-1 and n >= 3: va = max(1, n-tr-1)
    tr = max(tr, 1)
    for i, m in enumerate(ids): S[(c, m)] = "train" if i < tr else "val" if i < tr+va else "test"
o["s"] = [S[k] for k in zip(o.class_name, o.content_md5)]
t = o[o.s == "test"].reset_index(drop=True)
clean = ~t.content_md5.isin(set(o[o.s != "test"].content_md5)).values
cls = sorted(o.class_name.unique()); y0 = t.class_name.map({c: i for i, c in enumerate(cls)}).values
assert len(t) == 531 and clean.sum() == 441
NAMES = [("S0_resnet","ResNet50, originals only"),("S1_vit","ViT-B/16, originals only"),("S2_concat","Concatenation, originals only"),
 ("S3_attn","Attention, originals only"),("S4_aug",r"\quad + augmented copies"),("S5a_padding",r"\quad + class padding"),("S5_balance",r"\quad + balanced sampling"),
 ("S6_ema",r"\quad + weight averaging (full single model)"),("S7_tta",r"\quad + flip averaging"),("S8_gkf_ensemble",r"\quad + three-fold ensemble"),None,
 ("LOO_no_attn","Full model, concatenation for attention"),("LOO_no_vit","Full model without ViT (ResNet50)"),("LOO_no_resnet","Full model without ResNet50 (ViT-B/16)"),("LOO_no_sampler","Full model without balanced sampling"),None,
 ("B_swin_t","Swin-T"),("B_vgg16","VGG16"),None,("R1_fundus_prep","R1: normalisation"),("R2_robust","R2: normalisation and strong augmentation")]
PAIRS = [("S2_concat","S0_resnet"),("S3_attn","S2_concat"),("S4_aug","S3_attn"),("S5a_padding","S4_aug"),("S5_balance","S5a_padding"),("S6_ema","S5_balance"),
 ("S7_tta","S6_ema"),("S8_gkf_ensemble","S7_tta"),("LOO_no_attn","S6_ema"),("LOO_no_vit","S6_ema"),("LOO_no_resnet","S6_ema"),("LOO_no_sampler","S6_ema"),
 ("B_swin_t","S6_ema"),("B_vgg16","S6_ema"),("R1_fundus_prep","S6_ema"),("R2_robust","R1_fundus_prep"),("R2_robust","S6_ema")]
SETS = ["clean", "conflict", "JSIEC", "KaggleEDC"]
def ece(p, y, B=15):
    c, h = p.max(1), p.argmax(1) == y; b = np.clip(np.ceil(c*B).astype(int)-1, 0, B-1)
    return sum(abs(h[b==k].mean()-c[b==k].mean())*(b==k).mean() for k in range(B) if (b==k).any())
def mf1(y, h): return np.mean([2*((y==k)&(h==k)).sum()/((y==k).sum()+(h==k).sum()) for k in np.unique(y)])
V = {}; M = {}   # (run, seed, set) -> correctness vector / extra metrics
for pz in sorted(glob.glob(os.path.join(R, "*", "seed*", "probs.npz"))):
    r, s = pz.split(os.sep)[-3], int(pz.split(os.sep)[-2][4:]); z = np.load(pz)
    if "original_y" not in z.files: continue
    assert (z["original_y"] == y0).all(), pz
    for name, v in ([("S6_ema","plain"),("S7_tta","tta")] if r == "S6_ema" else [(r, "tta" if r == "S8_gkf_ensemble" else "plain")]):
        p = z["original_"+v]
        for q, m in (("clean", clean), ("conflict", ~clean)):
            V[name, s, q] = p[m].argmax(1) == y0[m]; M[name, s, q] = (mf1(y0[m], p[m].argmax(1)), ece(p[m], y0[m]))
        for e in ("JSIEC", "KaggleEDC"):
            p, y = z[f"{e}_{v}"], z[f"{e}_y"]; mp = np.unique(y); h = mp[p[:, mp].argmax(1)]
            V[name, s, e] = h == y; M[name, s, e] = (mf1(y, h), None)
def seeds(r): return sorted({k[1] for k in V if k[0] == r})
def ci(d, B=2000): return np.quantile(d[np.random.RandomState(42).randint(0, len(d), (B, len(d)))].mean(1), [.025, .975])
def f(r, q):
    a = [V[r, s, q].mean() for s in seeds(r)]
    return f"{np.mean(a):.3f}" + (f" $\\pm$ {np.std(a, ddof=1):.3f}" if len(a) > 1 else "")
rows = []
for it in NAMES:
    if it is None: rows.append(r"\midrule"); continue
    r, lab = it
    if not seeds(r): continue
    L, H = ci(V[r, 0, "clean"].astype(float))
    rows.append(f"{lab} & {V[r,0,'clean'].mean():.3f} & {L:.3f}--{H:.3f} & {M[r,0,'clean'][0]:.3f} & {M[r,0,'clean'][1]:.3f} & {V[r,0,'conflict'].mean():.3f} & {V[r,0,'JSIEC'].mean():.3f} & {V[r,0,'KaggleEDC'].mean():.3f} \\\\")
HEAD = r"""\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{4}{c}{Clean internal ($n=441$)} & Conflicting & JSIEC & Kaggle EDC \\
\cmidrule(lr){2-5}
Variant & Accuracy & 95\% CI & Macro F1 & ECE & ($n=90$) & ($n=386$) & ($n=3{,}159$) \\
\midrule
"""
open(f"{OUT}/main_table.tex", "w").write(HEAD+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}%\n")
log = []
def mcn(a, b):
    u, w = int((a&~b).sum()), int((~a&b).sum()); m = u+w
    return min(1.0, 2*sum(comb(m, i) for i in range(min(u, w)+1))/2**m) if m else 1.0
for q in SETS:
    out = [(a, b, V[a,0,q], V[b,0,q]) for a, b in PAIRS if (a,0,q) in V and (b,0,q) in V]
    pv = [mcn(x, z) for *_, x, z in out]; adj = {}; run = 0
    for k, i in enumerate(np.argsort(pv)): run = max(run, min(1, pv[i]*(len(pv)-k))); adj[i] = run
    log.append(f"[{q}] n={len(out[0][2])} comparisons={len(out)} seed 0")
    for i, (a, b, x, z) in enumerate(out):
        d = x.astype(float)-z; L, H = ci(d)
        log.append(f"  {a:16s} vs {b:15s} {100*d.mean():+6.2f} [{100*L:+.2f}, {100*H:+.2f}] p={pv[i]:.3g} holm={adj[i]:.3g}{' *' if adj[i] < .05 else ''}")
log.append("per seed accuracy")
for r in sorted({k[0] for k in V}):
    if len(seeds(r)) > 1:
        for q in SETS: log.append(f"  {r:16s} {q:10s} " + " ".join(f"s{s}={V[r,s,q].mean():.4f}" for s in seeds(r)) + f"  mean/sd {f(r,q)}")
for a, b in (("S4_aug","S3_attn"), ("R1_fundus_prep","S6_ema"), ("R2_robust","S6_ema"), ("R2_robust","R1_fundus_prep")):
    for q in SETS:
        ss = [s for s in seeds(a) if s in seeds(b)]
        # average correctness over seeds per image, then bootstrap images
        d = np.mean([V[a,s,q].astype(float)-V[b,s,q] for s in ss], axis=0); L, H = ci(d)
        log.append(f"  seeds {ss} {a}-{b} {q}: " + " ".join(f"{100*(V[a,s,q].mean()-V[b,s,q].mean()):+.2f}" for s in ss) + f" | mean {100*d.mean():+.2f} [{100*L:+.2f}, {100*H:+.2f}]")
open(f"{OUT}/stats.txt", "w").write("\n".join(log)+"\n"); print("\n".join(rows)); print("\n".join(log))
