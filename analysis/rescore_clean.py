"""Re-score saved predictions on test originals with no exact copy in train/val.
usage: rescore_clean.py <original_split.csv> <eye_ablation dir>"""
import sys, os
import numpy as np, pandas as pd
from math import comb
o = pd.read_csv(sys.argv[1]); R = sys.argv[2]
# identical to assign_70_20_10 in custom_10class_groupkfold.ipynb
rng = np.random.RandomState(42); S = {}
for c, g in o.groupby("class_name"):
    ids = g.content_md5.drop_duplicates().tolist(); rng.shuffle(ids)
    n = len(ids); tr = int(round(n*.7)); va = int(round(n*.2))
    if tr+va > n-1 and n >= 3: va = max(1, n-tr-1)
    tr = max(tr, 1)
    for i, m in enumerate(ids): S[(c, m)] = "train" if i < tr else "val" if i < tr+va else "test"
o["s"] = [S[k] for k in zip(o.class_name, o.content_md5)]
t = o[o.s == "test"].reset_index(drop=True)
bad = t.content_md5.isin(set(o[o.s != "test"].content_md5)).values
cls = sorted(o.class_name.unique()); y = t.class_name.map({c: i for i, c in enumerate(cls)}).values
def load(r, k): return np.load(os.path.join(R, r, "seed0", "probs.npz"))[k]
runs = [("S0_resnet","plain"),("S1_vit","plain"),("S2_concat","plain"),("S3_attn","plain"),("S4_aug","plain"),
        ("S6_ema","plain"),("S6_ema","tta"),("S8_gkf_ensemble","tta"),("LOO_no_vit","plain"),("LOO_no_resnet","plain"),("R2_robust","plain"),
        ("S5a_padding","plain"),("S5_balance","plain"),("R1_fundus_prep","plain"),("LOO_no_attn","plain"),("LOO_no_sampler","plain"),("B_swin_t","plain"),("B_vgg16","plain")]
runs = [q for q in runs if os.path.exists(os.path.join(R, q[0], "seed0", "probs.npz"))]
P = {}
for r, v in runs:
    assert (load(r, "original_y") == y).all(), r
    P[(r, v)] = load(r, "original_"+v)
# order check: same pixels must give the same probabilities
gi = [g.index.tolist() for _, g in t.groupby("content_md5") if len(g) > 1]
p = P[("S6_ema", "plain")]
d = [np.abs(p[g[0]]-p[j]).max() for g in gi for j in g[1:]]
rand = np.median([np.abs(p[i]-p[i+1]).max() for i in range(len(p)-1)])
print(f"order check: {len(d)} identical pairs, max prob diff {max(d) if d else None}; median diff of adjacent different rows {rand:.3f}")
other = {m: set(g.class_name) for m, g in o[o.s != "test"].groupby("content_md5")}
def mf1(a, b):
    f = []
    for k in np.unique(a):
        tp = ((a==k)&(b==k)).sum(); f.append(2*tp/((a==k).sum()+(b==k).sum()))
    return np.mean(f)
ok = ~bad; n = ok.sum(); idx = np.random.RandomState(42).randint(0, n, (2000, n))
print(f"n all {len(t)} clean {n} contaminated {bad.sum()}")
print("clean per class", dict(zip([c[:20] for c in cls], np.bincount(y[ok], minlength=10))))
print(f"{'run':22s} {'all':>7} {'clean':>7} {'95% CI':>15} {'cleanF1':>8} {'contam':>7} {'pred=train label':>17}")
C = {}
for k, p in P.items():
    h = p.argmax(1); c = h == y; C[k] = c[ok]
    b = C[k][idx].mean(1); lab = np.mean([cls[h[i]] in other[t.content_md5[i]] for i in np.where(bad)[0]])
    print(f"{k[0]+('+tta' if k[1]=='tta' else ''):22s} {c.mean():7.4f} {C[k].mean():7.4f} [{np.quantile(b,.025):.3f}, {np.quantile(b,.975):.3f}] {mf1(y[ok],h[ok]):8.4f} {c[bad].mean():7.4f} {lab:17.4f}")
S6 = ("S6_ema","plain"); pl = lambda r: (r,"plain")
pairs = [(pl("S2_concat"),pl("S0_resnet")),(pl("S3_attn"),pl("S2_concat")),(pl("S4_aug"),pl("S3_attn")),(("S6_ema","tta"),S6),
         (("S8_gkf_ensemble","tta"),("S6_ema","tta")),(pl("LOO_no_vit"),S6),(pl("LOO_no_resnet"),S6),(pl("R2_robust"),S6),
         (pl("S5a_padding"),pl("S4_aug")),(pl("S5_balance"),pl("S5a_padding")),(S6,pl("S5_balance")),(pl("LOO_no_attn"),S6),(pl("LOO_no_sampler"),S6),
         (pl("B_swin_t"),S6),(pl("B_vgg16"),S6),(pl("R1_fundus_prep"),S6),(pl("R2_robust"),pl("R1_fundus_prep"))]
pairs = [q for q in pairs if q[0] in P and q[1] in P]
out = []
for a, b in pairs:
    x, z = C[a], C[b]; u, w = int((x&~z).sum()), int((~x&z).sum()); m = u+w
    pv = min(1, 2*sum(comb(m, i) for i in range(min(u, w)+1))/2**m) if m else 1
    dd = x[idx].mean(1)-z[idx].mean(1); out.append((a, b, x.mean()-z.mean(), *np.quantile(dd, [.025, .975]), pv))
run = 0; adj = {}
for r, i in enumerate(np.argsort([q[5] for q in out])):
    run = max(run, min(1, out[i][5]*(len(out)-r))); adj[i] = run
for i, (a, b, d_, lo, hi, pv) in enumerate(out):
    print(f"{'+'.join(a):22s} vs {'+'.join(b):18s} {d_:+.4f} [{lo:+.4f}, {hi:+.4f}] p={pv:.3g} holm={adj[i]:.3g}")
