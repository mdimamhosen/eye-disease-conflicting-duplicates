import os,json,time,math
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageFilter
from torchvision import models, transforms
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
SEED=42; IMG_SIZE=224; NUM_CLASSES=10; FUSION_HIDDEN=512
IMAGENET_MEAN=[0.485,0.456,0.406]; IMAGENET_STD=[0.229,0.224,0.225]
EXPECTED_DIM={"resnet50":2048,"vit_b_16":768}
def _shallow_dirs(root, max_depth=6):
    if not root.is_dir():
        return
    stack = [(root, 0)]
    while stack:
        cur, depth = stack.pop()
        yield cur
        if depth >= max_depth:
            continue
        try:
            kids = [p for p in cur.iterdir() if p.is_dir() and not p.name.startswith(".")]
        except OSError:
            continue
        for k in kids:
            stack.append((k, depth + 1))



def find_splits_dir():
    cwd = Path.cwd().resolve()
    candidates = [cwd / "splits", cwd / "ClassWorkOne" / "splits", cwd.parent / "splits", cwd.parent / "ClassWorkOne" / "splits"]
    if Path("/kaggle/input").is_dir():
        for d in _shallow_dirs(Path("/kaggle/input"), 6):
            if (d / "original_split.csv").is_file() and (d / "augmented_split.csv").is_file():
                return d
    for c in candidates:
        if (c / "original_split.csv").is_file() and (c / "augmented_split.csv").is_file():
            return c
    raise FileNotFoundError("splits/ with original_split.csv + augmented_split.csv not found — attach SplitsFile")



def find_named_dataset(name, required=True):
    cwd = Path.cwd().resolve()
    candidates = [cwd / name, cwd.parent / name, cwd.parent.parent / name]
    if Path("/kaggle/input").is_dir():
        for d in _shallow_dirs(Path("/kaggle/input"), 6):
            if d.name == name:
                candidates.append(d)
    for base in candidates:
        if not base.is_dir():
            continue
        cur = base
        while (cur / cur.name).is_dir():
            cur = cur / cur.name
        kids = {p.name for p in cur.iterdir() if p.is_dir()}
        if "Glaucoma" in kids and "Healthy" in kids:
            return cur
    if required:
        raise FileNotFoundError(f"{name} not found — attach Dataset")
    return None



def find_named_output(dirname, required=True):
    hits = []
    for root in [Path.cwd().resolve(), Path("/kaggle/working"), Path("/kaggle/input")]:
        if not root.is_dir():
            continue
        for d in _shallow_dirs(root, 6):
            if d.name == dirname:
                hits.append(d)
    for d in hits:
        if any((d / f"fold{i}" / "best.pth").is_file() for i in range(5)):
            return d
    if hits:
        return hits[0]
    if required:
        raise FileNotFoundError(f"{dirname} not found — attach that Kaggle output")
    return None



def search_roots():
    cwd = Path.cwd().resolve()
    roots = [cwd, cwd.parent]
    if Path("/kaggle/input").is_dir():
        roots.append(Path("/kaggle/input"))
    return roots



def resolve_image(base, class_name, image_name, image_path=None):
    tries = []
    if image_path:
        tries.append(Path(image_path))
    tries.append(base / class_name / image_name)
    tries.append(base / base.name / class_name / image_name)
    for p in tries:
        if p.is_file():
            return p
    raise FileNotFoundError(f"missing {class_name}/{image_name}")


class FundusCrop:
    # crop to the bounding box of the bright fundus disc, pad to square (removes camera-specific black borders)
    def __init__(self, thr=12):
        self.thr = thr

    def __call__(self, img):
        a = np.asarray(img)
        mask = a.max(axis=2) > self.thr
        ys, xs = np.where(mask)
        if len(xs) < 0.05 * mask.size:
            return img
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        img = img.crop((x0, y0, x1, y1))
        w, h = img.size
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (0, 0, 0))
        canvas.paste(img, ((side - w) // 2, (side - h) // 2))
        return canvas



class BenGraham:
    # 4*I - 4*GaussianBlur(I) + 128: removes global illumination/colour cast between cameras
    def __init__(self, size=256, sigma_frac=1 / 30):
        self.size, self.sigma_frac = size, sigma_frac

    def __call__(self, img):
        img = img.resize((self.size, self.size), Image.BILINEAR)
        a = np.asarray(img).astype(np.float32)
        b = np.asarray(img.filter(ImageFilter.GaussianBlur(self.size * self.sigma_frac))).astype(np.float32)
        out = np.clip(4 * a - 4 * b + 128, 0, 255)
        yy, xx = np.mgrid[:self.size, :self.size]
        r = self.size / 2
        out[(yy - r + 0.5) ** 2 + (xx - r + 0.5) ** 2 > (0.95 * r) ** 2] = 128   # same neutral border for every camera
        return Image.fromarray(out.astype(np.uint8))



def taken_vector(backbone, name, x):
    if name == "resnet50":
        x = backbone.conv1(x)
        x = backbone.bn1(x)
        x = backbone.relu(x)
        x = backbone.maxpool(x)
        x = backbone.layer1(x)
        x = backbone.layer2(x)
        x = backbone.layer3(x)
        x = backbone.layer4(x)
        return torch.flatten(backbone.avgpool(x), 1)
    if name == "vit_b_16":
        x = backbone._process_input(x)
        n = x.shape[0]
        cls = backbone.class_token.expand(n, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = backbone.encoder(x)
        return x[:, 0]
    return backbone(x)   # baselines: classifier head replaced by Identity, so forward() returns pooled features



class FusionNet(nn.Module):
    # fusion="attn": the proposed model (identical keys to the GKF checkpoints)
    # fusion="concat": projected tokens concatenated, LayerNorm, linear head
    # fusion="single": one backbone, projection, LayerNorm, linear head
    def __init__(self, num_classes=NUM_CLASSES, branches=("resnet50", "vit_b_16"), fusion="attn", pretrained=False):
        super().__init__()
        self.branch_names = tuple(branches)
        self.fusion = fusion
        nets, dims = [], []
        for name in self.branch_names:
            net = models.get_model(name, weights="DEFAULT" if pretrained else None)
            if name == "resnet50":
                dim = net.fc.in_features
                net.fc = nn.Identity()
            elif name == "vit_b_16":
                head = net.heads.head if hasattr(net.heads, "head") else net.heads
                dim = head.in_features
                net.heads = nn.Identity()
            elif name == "efficientnet_b3":
                dim = net.classifier[-1].in_features
                net.classifier = nn.Identity()
            elif name == "densenet121":
                dim = net.classifier.in_features
                net.classifier = nn.Identity()
            elif name == "vgg16":
                dim = net.classifier[-1].in_features
                net.classifier[-1] = nn.Identity()
            elif name == "swin_t":
                dim = net.head.in_features
                net.head = nn.Identity()
            else:
                raise ValueError(name)
            assert dim == EXPECTED_DIM[name], (name, dim)
            nets.append(net)
            dims.append(dim)
        self.branches = nn.ModuleList(nets)
        self.proj = nn.ModuleList([nn.Linear(d, FUSION_HIDDEN) for d in dims])
        if fusion == "attn":
            assert len(self.branch_names) >= 2
            self.attn = nn.MultiheadAttention(FUSION_HIDDEN, num_heads=4, dropout=0.1, batch_first=True)
            self.norm = nn.LayerNorm(FUSION_HIDDEN)
            self.fc = nn.Linear(FUSION_HIDDEN, num_classes)
        elif fusion == "concat":
            self.norm = nn.LayerNorm(FUSION_HIDDEN * len(self.branch_names))
            self.fc = nn.Linear(FUSION_HIDDEN * len(self.branch_names), num_classes)
        elif fusion == "single":
            assert len(self.branch_names) == 1
            self.norm = nn.LayerNorm(FUSION_HIDDEN)
            self.fc = nn.Linear(FUSION_HIDDEN, num_classes)
        else:
            raise ValueError(fusion)

    def forward(self, x):
        toks = [proj(taken_vector(net, name, x)) for net, name, proj in zip(self.branches, self.branch_names, self.proj)]
        if self.fusion == "attn":
            t = torch.stack(toks, dim=1)
            a, _ = self.attn(t, t, t, need_weights=False)
            t = self.norm(t + a)
            return self.fc(t.mean(dim=1))
        if self.fusion == "concat":
            return self.fc(self.norm(torch.cat(toks, dim=1)))
        return self.fc(self.norm(toks[0]))



OUT=Path("/kaggle/working/eye_xai_clean"); OUT.mkdir(exist_ok=True)
o=pd.read_csv(find_splits_dir()/"original_split.csv"); ORIG=find_named_dataset("Original Dataset"); GKF=find_named_output("eye_10class_gkf")
ABL=[d for d in _shallow_dirs(Path("/kaggle/input"),6) if d.name=="eye_ablation" and (d/"R2_robust"/"seed0"/"best.pth").is_file()][0]
# same split as the paper
rng=np.random.RandomState(42); S={}
for c,g in o.groupby("class_name"):
    ids=g.content_md5.drop_duplicates().tolist(); rng.shuffle(ids); n=len(ids); tr=int(round(n*.7)); va=int(round(n*.2))
    if tr+va>n-1 and n>=3: va=max(1,n-tr-1)
    tr=max(tr,1)
    for i,m in enumerate(ids): S[(c,m)]="train" if i<tr else "val" if i<tr+va else "test"
o["s"]=[S[k] for k in zip(o.class_name,o.content_md5)]
t=o[o.s=="test"].reset_index(drop=True); t["clean"]=~t.content_md5.isin(set(o[o.s!="test"].content_md5))
CLS=sorted(o.class_name.unique()); t["y"]=t.class_name.map({c:i for i,c in enumerate(CLS)})
assert len(t)==531 and t.clean.sum()==441
post=[transforms.ToTensor(),transforms.Normalize(IMAGENET_MEAN,IMAGENET_STD)]
tf_base=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(IMG_SIZE)]+post)
tf_prep=transforms.Compose([FundusCrop(),BenGraham(256),transforms.CenterCrop(IMG_SIZE)]+post)
def load(state):
    m=FusionNet(NUM_CLASSES,("resnet50","vit_b_16"),"attn"); m.load_state_dict(state); return m.eval()
ck=torch.load(GKF/"fold0"/"best.pth",map_location="cpu",weights_only=False)
s6=load(ck["ema"] if "ema" in ck else ck["model"])
r2=load(torch.load(ABL/"R2_robust"/"seed0"/"best.pth",map_location="cpu",weights_only=False)["weights"])
MODELS={"S6_ema":(s6,tf_base),"R2_robust":(r2,tf_prep)}
blur=transforms.GaussianBlur(61,sigma=15.0)
def maps(m,x):
    st={}
    h1=m.branches[0].layer4[-1].register_forward_hook(lambda mod,i,out:(st.__setitem__("a",out),out.register_hook(lambda g:st.__setitem__("g",g)))and None)
    sa=m.branches[1].encoder.layers[-1].self_attention
    h2=sa.register_forward_pre_hook(lambda mod,a:st.__setitem__("q",a[0].detach()))
    out=m(x); h1.remove(); h2.remove(); k=int(out.argmax(1)); m.zero_grad(set_to_none=True); out[0,k].backward()
    A,g=st["a"].detach(),st["g"]; den=2*g**2+A.sum((2,3),keepdim=True)*g**3
    al=g**2/torch.where(den!=0,den,torch.ones_like(den)); w=(al*F.relu(g)).sum((2,3),keepdim=True); cam=F.relu((w*A).sum(1,keepdim=True))
    with torch.no_grad(): at=sa(st["q"],st["q"],st["q"],need_weights=True)[1][0,0,1:].reshape(1,1,14,14)
    up=lambda z:F.interpolate(z,size=(224,224),mode="bilinear",align_corners=False)[0,0]
    nz=lambda z:((z-z.min())/(z.max()-z.min()).clamp_min(1e-8)).numpy()
    return torch.softmax(out.detach(),1)[0].numpy(),k,nz(up(cam)),nz(up(at))
FR=0.2
def mask(z):
    th=np.argsort(z.ravel())[-int(FR*z.size):]; b=np.zeros(z.size,bool); b[th]=True; return b.reshape(z.shape)
rs=np.random.RandomState(0); rows=[]; keep={}
for name,(m,tf) in MODELS.items():
    ref=np.load(ABL/name/"seed0"/"probs.npz")["original_plain"]; t0=time.time()
    for i in np.where(t.clean)[0]:
        r=t.loc[i]
        img=Image.open(resolve_image(ORIG,r.class_name,r.image_name)).convert("RGB"); x=tf(img)[None]
        p,k,cam,att=maps(m,x); xb=blur(x); rec=dict(model=name,row=int(i),y=int(r.y),pred=k,prob=float(p[k]),max_diff_saved=float(np.abs(p-ref[i]).max()),agree=bool(ref[i].argmax()==k))
        batch=[]
        for z in (cam,att):
            b=mask(z); batch.append(b)
            for _ in range(4): batch.append(np.roll(b,(rs.randint(40,184),rs.randint(40,184)),(0,1)))
        B=torch.tensor(np.stack(batch))[:,None]
        with torch.no_grad(): q=torch.softmax(m(torch.where(B,xb,x)),1)[:,k].numpy()
        yy,xx=np.mgrid[:224,:224]; cen=((yy-111.5)**2+(xx-111.5)**2)<=56**2
        rec.update(cam_drop=float(p[k]-q[0]),cam_rand=float(p[k]-q[1:5].mean()),att_drop=float(p[k]-q[5]),att_rand=float(p[k]-q[6:10].mean()),
                   cam_centre=float((cam*cen).sum()/max(cam.sum(),1e-8)),att_centre=float((att*cen).sum()/max(att.sum(),1e-8)),cam_zero=bool(cam.max()<=0))
        rows.append(rec); keep[(name,int(i))]=(x[0],cam,att,k,float(p[k]))
        if len(rows)%100==0: print(name,len(rows),round(time.time()-t0),"s",flush=True)
d=pd.DataFrame(rows); d.to_csv(OUT/"xai_per_image.csv",index=False); res={}
for name,g in d.groupby("model"):
    e=dict(n=len(g),accuracy=float((g.y==g.pred).mean()),agree_saved=float(g.agree.mean()),max_diff_saved=float(g.max_diff_saved.max()),cam_zero=int(g.cam_zero.sum()))
    for a in ("cam","att"):
        df=(g[a+"_drop"]-g[a+"_rand"]).values; bs=df[np.random.RandomState(1).randint(0,len(df),(2000,len(df)))].mean(1)
        e[a]=dict(drop=float(g[a+"_drop"].mean()),rand=float(g[a+"_rand"].mean()),diff=float(df.mean()),ci=[float(np.quantile(bs,.025)),float(np.quantile(bs,.975))],wilcoxon_p=float(wilcoxon(df).pvalue),centre_energy=float(g[a+"_centre"].mean()))
        for lab,s in (("correct",g.y==g.pred),("wrong",g.y!=g.pred)): e[a]["diff_"+lab]=float((g[a+"_drop"]-g[a+"_rand"])[s].mean())
    res[name]=e
(OUT/"XAI_CLEAN.json").write_text(json.dumps(res,indent=1)); print(json.dumps(res,indent=1))
def show(x): return (x.permute(1,2,0).numpy()*np.array(IMAGENET_STD)+np.array(IMAGENET_MEAN)).clip(0,1)
def grid(sel,fn,lab):
    fig,ax=plt.subplots(len(sel),6,figsize=(11,1.95*len(sel)),squeeze=False)
    for a,i in zip(ax,sel):
        for j,n in enumerate(("S6_ema","R2_robust")):
            x,cam,att,k,p=keep[(n,i)]; im=show(x)
            a[3*j].imshow(im); a[3*j].set_title(f"{CLS[k][:24]} {p:.2f}",fontsize=7)
            for q,z in ((1,cam),(2,att)): a[3*j+q].imshow(im); a[3*j+q].imshow(z,cmap="jet",alpha=.4); a[3*j+q].set_title(("Grad-CAM++","ViT attention")[q-1],fontsize=7)
        for b in a: b.set_xticks([]); b.set_yticks([])
        a[0].set_ylabel(CLS[int(t.y[i])][:22],fontsize=6.5)
    fig.tight_layout(); fig.savefig(OUT/(fn+".jpg"),dpi=200); plt.close(fig)
w=d.pivot(index="row",columns="model",values=["pred","prob"]); yt=t.y.loc[w.index]
both=(w[("pred","S6_ema")]==yt)&(w[("pred","R2_robust")]==yt)
sel=[]
for c in range(10):   # median-confidence case, not the best one
    z=w[both&(yt==c)][("prob","S6_ema")].sort_values()
    if len(z): sel.append(int(z.index[len(z)//2]))
grid(sel,"xai_correct","c")
wr=w[(w[("pred","S6_ema")]!=yt)&(w[("pred","R2_robust")]!=yt)][("prob","S6_ema")].sort_values(ascending=False)
if len(wr): grid([int(i) for i in wr.index[:5]],"xai_errors","e")
print("DONE")
