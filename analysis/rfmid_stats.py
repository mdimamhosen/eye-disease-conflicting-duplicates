"""RFMiD held-out analysis, as fixed in RFMID_PROTOCOL.md.
usage: rfmid_stats.py <eye_rfmid dir>   ->  tables/rfmid_stats.txt, tables/rfmid_table.tex"""
import json, os, sys
import numpy as np
from scipy.stats import binomtest

R = sys.argv[1]
CLASSES = sorted(["Central Serous Chorioretinopathy Color Fundus", "Diabetic Retinopathy", "Disc Edema", "Glaucoma",
                  "Healthy", "Macular Scar", "Myopia", "Pterygium", "Retinal Detachment", "Retinitis Pigmentosa"])
GL = CLASSES.index("Glaucoma")
RUNS = [("S6_ema", "Full single model (S6)"), ("R1_fundus_prep", "R1: normalisation"),
        ("R2_robust", "R2: normalisation and strong augmentation")]
PAIRS = [("R1_fundus_prep", "S6_ema"), ("R2_robust", "S6_ema"), ("R2_robust", "R1_fundus_prep")]


def load(run, s):
    p = os.path.join(R, run, f"seed{s}")
    z = np.load(os.path.join(p, "probs.npz"))
    meta = json.load(open(os.path.join(p, "metrics.json")))
    return z["RFMiD_plain"], z["RFMiD_y"], meta


def correct(p, y, keep):
    p, y = p[keep], y[keep]
    mapped = np.unique(y)
    return mapped[p[:, mapped].argmax(1)] == y, y, mapped[p[:, mapped].argmax(1)]


def mf1(y, h):
    return np.mean([2 * ((y == k) & (h == k)).sum() / ((y == k).sum() + (h == k).sum()) for k in np.unique(y)])


def ci(d, B=2000):
    return np.quantile(d[np.random.RandomState(42).randint(0, len(d), (B, len(d)))].mean(1), [.025, .975])


P, Y, META = {}, None, {}
for run, _ in RUNS + [("S8_gkf_ensemble", "")]:
    for s in (0, 1, 2):
        if os.path.isfile(os.path.join(R, run, f"seed{s}", "probs.npz")):
            p, y, m = load(run, s)
            P[run, s] = p; META[run, s] = m
            assert Y is None or np.array_equal(Y, y), "label vectors differ between runs"
            Y = y
log = [f"RFMiD held-out evaluation, n = {len(Y)} single-label images",
       "class counts: " + ", ".join(f"{CLASSES[k]}={int((Y == k).sum())}" for k in np.unique(Y)),
       "checkpoint verification (internal prediction agreement): " +
       ", ".join(f"{r}/s{s}={META[r, s]['internal_prediction_agreement']}" for r, s in sorted(META))]
SEEDS = lambda r: sorted(s for (q, s) in P if q == r)
log.append("seeds per run: " + ", ".join(f"{r}={SEEDS(r)}" for r, _ in RUNS))
assert all(META[k]["verified"] for k in META), "a checkpoint failed the internal agreement check"
rows = {}
for tag, keep in (("all", np.ones(len(Y), bool)), ("no_glaucoma", Y != GL)):
    log.append(f"\n[{tag}] n={int(keep.sum())}")
    C = {}
    for (r, s), p in sorted(P.items()):
        c, y, h = correct(p, Y, keep)
        C[r, s] = c
        log.append(f"  {r:16s} s{s} acc={c.mean():.4f} macroF1={mf1(y, h):.4f}")
    for r, _ in RUNS:
        a = [C[r, s].mean() for s in SEEDS(r)]
        rows[tag, r] = (np.mean(a), np.std(a, ddof=1))
        log.append(f"  {r:16s} mean/sd {np.mean(a):.4f} {np.std(a, ddof=1):.4f}")
    for a, b in PAIRS:
        ss = [s for s in SEEDS(a) if s in SEEDS(b)]
        d = np.mean([C[a, s] for s in ss], 0) - np.mean([C[b, s] for s in ss], 0)
        L, H = ci(d)
        x, z = C[a, ss[0]], C[b, ss[0]]
        n01, n10 = int((x & ~z).sum()), int((~x & z).sum())
        pm = binomtest(min(n01, n10), n01 + n10, .5).pvalue if n01 + n10 else 1.0
        per = " ".join(f"s{s}:{100 * (C[a, s].mean() - C[b, s].mean()):+.2f}" for s in ss)
        log.append(f"  {a}-{b} seeds {ss}: {per} | mean {100 * d.mean():+.2f} [{100 * L:+.2f}, {100 * H:+.2f}] | seed{ss[0]} McNemar p={pm:.3g}")
        rows[tag, a, b] = (100 * d.mean(), 100 * L, 100 * H, pm)
os.makedirs("tables", exist_ok=True)
open("tables/rfmid_stats.txt", "w").write("\n".join(log) + "\n")
print("\n".join(log))
t = ["\\begin{tabular}{lcc}", "\\toprule", " & All mapped classes & Without glaucoma (ODC) \\\\", "\\midrule",
     "\\multicolumn{3}{l}{\\emph{Accuracy, mean $\\pm$ SD over seeds}}\\\\"]
for r, lab in RUNS:
    t.append(f"{lab} & {rows['all', r][0]:.3f} $\\pm$ {rows['all', r][1]:.3f} & {rows['no_glaucoma', r][0]:.3f} $\\pm$ {rows['no_glaucoma', r][1]:.3f} \\\\")
t += ["\\midrule", "\\multicolumn{3}{l}{\\emph{Difference in points, mean over seeds [95\\% CI]}}\\\\"]
for a, b in PAIRS:
    la = dict(RUNS)[a].split(":")[0]; lb = dict(RUNS)[b].split(" (")[0].split(":")[0]
    f = lambda v: f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]"
    t.append(f"{la} $-$ {lb} & {f(rows['all', a, b])} & {f(rows['no_glaucoma', a, b])} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
open("tables/rfmid_table.tex", "w").write("\n".join(t) + "\n")
