"""Method diagram and repeated-seed chart. usage: make_figures.py <original_split.csv> <eye_ablation dir>"""
import utils.session
import os, io, runpy, contextlib
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, "figures")
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(os.path.join(HERE, "make_tables.py"))
V, seeds = g["V"], g["seeds"]
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})

# --- method diagram (numbers: EVIDENCE_LEDGER rows D1-D6) ---
fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")
def box(x, y, w, h, txt, fc="#eef2f7", ec="#4a5a70"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w/2, y + h/2, txt, ha="center", va="center", fontsize=7.2, linespacing=1.3)
def arr(x0, y0, x1, y1): ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#4a5a70"))
box(1, 36, 20, 11, "Eye Disease Image Dataset\n5,335 original files\n10 classes")
box(26, 36, 22, 11, "MD5 grouping\n4,851 unique images\n464 groups under >1 label\n(942 files)")
box(53, 36, 21, 11, "70/20/10 split\ngrouped within each class\n+ augmented copies\nfollow their parent")
box(79, 36, 20, 11, "Internal test: 531\n441 clean\n90 conflicting\n(copy in pool, other label)", fc="#fbeee6", ec="#a05a2c")
box(53, 19, 21, 11, "Training pool, fold 0\n17,894 train / 8,947 val\n(includes conflicting labels)")
box(26, 19, 22, 11, "Model variants\nResNet50 + ViT-B/16\nattention fusion,\nablations, R1, R2")
box(1, 19, 20, 11, "Repeated seeds\nS3, S4, S6, R1, R2\n(3 seeds)")
box(26, 2, 22, 11, "External evaluation\nJSIEC n = 386\nKaggle EDC n = 3,159")
box(53, 2, 21, 11, "Paired tests\nMcNemar + Holm,\nbootstrap CI;\nGrad-CAM++ masking", fc="#eaf4ea", ec="#3d7a3d")
box(79, 2, 20, 11, "Internal evaluation\n441 clean images\n(90 conflicting\nreported apart)", fc="#fbeee6", ec="#a05a2c")
arr(21.8, 41.5, 25.2, 41.5); arr(48.8, 41.5, 52.2, 41.5); arr(74.8, 41.5, 78.2, 41.5)
arr(63.5, 35.2, 63.5, 30.8); arr(52.2, 24.5, 48.8, 24.5); arr(25.2, 24.5, 21.8, 24.5)
arr(37, 18.2, 37, 13.8); arr(89, 35.2, 89, 13.8); arr(48.8, 7.5, 52.2, 7.5); arr(78.2, 7.5, 74.8, 7.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "method.pdf")); plt.close(fig)

# --- repeated seeds ---
RUNS = [("S3_attn", "S3"), ("S4_aug", "S4"), ("S6_ema", "S6"), ("R1_fundus_prep", "R1"), ("R2_robust", "R2")]
SETS = [("clean", "Clean internal (n = 441)"), ("JSIEC", "JSIEC (n = 386)"), ("KaggleEDC", "Kaggle EDC (n = 3,159)")]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=False)
for a, (q, title) in zip(axs, SETS):
    for i, (r, lab) in enumerate(RUNS):
        acc = [V[r, s, q].mean() for s in seeds(r)]
        a.scatter(np.full(len(acc), i) + np.linspace(-.12, .12, len(acc)), acc, s=14, color="#3b6ea5", zorder=3)
        a.hlines(np.mean(acc), i - .28, i + .28, color="#222", lw=1.4, zorder=4)
    a.set_xticks(range(len(RUNS))); a.set_xticklabels([f"{l}\n({len(seeds(r))})" for r, l in RUNS], fontsize=7)
    a.set_title(title, fontsize=8); a.grid(axis="y", lw=.3, color="#ccc"); a.spines[["top", "right"]].set_visible(False)
    lo, hi = a.get_ylim(); a.set_ylim(lo - .01, hi)
axs[0].set_ylabel("Accuracy")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "seeds.pdf")); fig.savefig(os.path.join(FIG, "seeds.png"), dpi=150); plt.close(fig)
print({r: seeds(r) for r, _ in RUNS})
