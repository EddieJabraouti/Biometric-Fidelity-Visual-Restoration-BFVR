"""Penalty, input-context and clean-prediction ablations for the ocular representation.

Every arm of one seed sees the same initial encoder weights, batches and degraded views.
"""
import argparse
import copy
import json
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn

from src.criterion.benchmark import (
    diversity_loss, group_profile, match_candidates, motion_scores, mse, paired_summary, siamese_loss,
    probe_features, spatial_code, within_frame_distances,
)
from src.preprocessing.clean_process import (
    CHALLENGES, OUT, camera_pair, challenge, eligible_indices, eye_mask, files, local_shift,
    paired_views, read, siamese_views,
)
from src.upscale.encode_decode import EyeEncoder, SplitEncoder, device_for, eye_cells

DEST = OUT/"predict_clean"
RIDGE = (1e-4,1e-3,1e-2,1e-1,1.)


@dataclass(frozen=True)
class Arm:
    kind: str = "siamese"        # siamese, jepa, or fixed (never trained)
    variance: float = 2.
    covariance: float = .05
    context: str = "visible"     # visible, masked (outside the strip set to zero), strip
    normalize: str = "face"      # region supplying the input mean and scale
    code: str = "grid"           # region supplying the feature mean and scale
    view: str = "near"           # cells each clean prediction uses: near (3 by 3) or face (all)
    agreement: float = 0         # weight of the Siamese all-pairs loss on a JEPA encoder
    pull: float = 1.             # strength of every noise-invariance loss relative to the penalties
    geometry: float = 0          # weight of the loss keeping eye shifts larger than noise
    cover: str = ""              # eye cells hidden from the predictor in training: part or full


ARMS = {
    "siamese":Arm(),
    "var0":Arm(variance=0),
    "var0.5":Arm(variance=.5),
    "var8":Arm(variance=8),
    "cov0":Arm(covariance=0),
    "none":Arm(variance=0,covariance=0),
    "strip":Arm(context="strip",normalize="strip",code="eyes"),
    "masked_strip_eyes":Arm(context="masked",normalize="strip",code="eyes"),
    "masked_face_eyes":Arm(context="masked",code="eyes"),
    "visible_strip_eyes":Arm(normalize="strip",code="eyes"),
    "visible_face_eyes":Arm(code="eyes"),
    "visible_strip_grid":Arm(normalize="strip"),
    "jepa":Arm("jepa"),
    "jepa_face":Arm("jepa",view="face"),
    "siamese_jepa":Arm("jepa",view="face",agreement=1.),
    "random":Arm("fixed"),
}
# Tradeoff sweep: ignore noise harder, with and without the geometry loss.
ARMS.update({f"siamese_pull{p:g}":Arm(pull=p) for p in (.5,2,4,8)})
ARMS.update({f"siamese_geo{g:g}":Arm(geometry=g) for g in (.1,.3,1,3)})
ARMS.update({f"siamese_pull{p:g}_geo{g:g}":Arm(pull=p,geometry=g) for p in (2,4,8) for g in (.1,.3,1,3)})
ARMS.update({f"siamese_jepa_geo{g:g}":Arm("jepa",view="face",agreement=1.,geometry=g) for g in (.1,.3,1,3)})
ARMS.update({f"siamese_jepa_{c}":Arm("jepa",view="face",agreement=1.,cover=c) for c in ("part","full")})
PREDICTORS = tuple(k for k,a in ARMS.items() if a.kind=="jepa")


def gray_face(x):
    b,g,r = x.split(1,1)
    return .114*b+.587*g+.299*r


def arm_input(gray,arm):
    """Standardize by the chosen region, then hide or crop the surroundings."""
    region = gray[:,:,10:38,8:56] if arm.normalize=="strip" else gray
    mean = region.mean((2,3),keepdim=True)
    scale = ((region-mean).square().mean((2,3),keepdim=True)+.0025).sqrt()
    x = (gray-mean)/scale
    if arm.context=="strip":
        return x[:,:,10:38,8:56]
    if arm.context=="masked":
        out = torch.zeros_like(x)
        out[:,:,10:38,8:56] = x[:,:,10:38,8:56]
        return out
    return x


class FaceAttention(nn.Module):
    """One residual self-attention layer in which every cell reads the whole 16 by 16 face grid."""
    def __init__(self,width=64,heads=4):
        super().__init__()
        self.heads = heads
        self.position = nn.Parameter(torch.randn(1,256,width)*.02)
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width,3*width)
        self.out = nn.Linear(width,width)

    def forward(self,x):
        n,c,h,w = x.shape
        tokens = self.norm(x.flatten(2).transpose(1,2)+self.position)
        q,k,v = self.qkv(tokens).reshape(n,h*w,3,self.heads,c//self.heads).permute(2,0,3,1,4)
        weights = (q@k.transpose(2,3)/(c//self.heads)**.5).softmax(-1)
        mixed = self.out((weights@v).transpose(1,2).reshape(n,h*w,c))
        return x+mixed.transpose(1,2).reshape(n,c,h,w)


class ArmModel(nn.Module):
    """Eye cells of one encoder, with an optional predictor of the clean features."""
    def __init__(self,arm,net):
        super().__init__()
        self.arm = arm
        self.net = copy.deepcopy(net)
        self.predictor = None
        if arm.kind=="jepa":
            self.predictor = nn.Sequential(nn.Conv2d(16,64,1),nn.LeakyReLU(.1),nn.Conv2d(64,16,3,padding=1))
            if arm.view=="face":
                self.predictor.insert(2,FaceAttention())
            if arm.cover:
                self.token = nn.Parameter(torch.zeros(1,16,1,1))     # Stands in for every hidden cell.

    def region(self,z):
        if self.arm.context=="strip":
            return spatial_code(z)
        return spatial_code(eye_cells(z)) if self.arm.code=="eyes" else eye_cells(spatial_code(z))

    def forward(self,x):
        return self.region(self.net(x))

    def predict_clean(self,x):
        """Estimate of the clean frame's features from this view."""
        z = spatial_code(self.net(x))
        return eye_cells(z),eye_cells(spatial_code(self.predictor(z)))

    def fill_in(self,x,hidden):
        """Estimate of the clean eye features when the hidden cells of this view cannot be seen."""
        z = spatial_code(self.net(cover_pixels(x,hidden)))
        return eye_cells(spatial_code(self.predictor(torch.where(hidden,self.token,z))))


def choose_cover(n,kind,rng):
    """Cells to hide in each frame: the whole 7 by 12 eye block, or half of its 2 by 2 tiles."""
    hidden = torch.zeros(n,1,16,16,dtype=torch.bool)
    if kind=="full":
        hidden[:,:,3:10,2:14] = True
        return hidden
    tiles = torch.rand((n,24),generator=rng).argsort(1)<12
    cells = tiles.reshape(n,4,6).repeat_interleave(2,1).repeat_interleave(2,2)
    down = torch.rand(n,generator=rng)<.5        # The spare eighth row falls above or below the eyes.
    hidden[:,0,3:10,2:14] = torch.where(down[:,None,None],cells[:,1:],cells[:,:7])
    return hidden


def cover_pixels(x,hidden):
    """Blank the 4 by 4 pixels centered on each hidden cell. Zero is the mean of a standardized face."""
    cell = (torch.arange(64)+2)//4
    padded = nn.functional.pad(hidden.cpu(),(0,1,0,1))
    return x*(~padded[:,:,cell][:,:,:,cell]).to(x)


def shift_eyes(gray,mask,offset,axis):
    """Move the eye patches by signed pixels: right or down when positive."""
    if axis=="horizontal":
        return local_shift(gray,mask,offset)
    return local_shift(gray.transpose(2,3),mask.transpose(2,3),offset).transpose(2,3)


def training_shift(gray,mask,rng):
    """Each frame's eyes move 1 or 2 whole pixels left, right, up or down."""
    n = len(gray)
    offset = (torch.randint(1,3,(n,),generator=rng)*(torch.randint(0,2,(n,),generator=rng)*2-1)).float()
    vertical = torch.rand(n,generator=rng)<.5
    return torch.where(vertical[:,None,None,None],shift_eyes(gray,mask,offset,"vertical"),
                       shift_eyes(gray,mask,offset,"horizontal"))


def geometry_loss(clean,noisy,shifted):
    """Penalize each noisy copy that lands further from its clean frame than the eye shift does.

    The log ratio of distances is unchanged by feature scale, so growing every feature cannot help."""
    noise = (noisy-clean).square().flatten(2).mean(2)+1e-6
    shift = (shifted-clean).square().flatten(2).mean(2)+1e-6
    return torch.relu(.5*(noise/shift).log()).mean()


def arm_loss(model,inputs,n,shifted=None,hidden=None):
    """inputs holds n clean views followed by the degraded copies of the same frames.
    shifted holds the same clean frames with displaced eyes, used only by the geometry loss.
    hidden marks the cells covered in the first two degraded copies, used only by covering arms."""
    arm = model.arm
    if arm.cover:
        # The encoder still learns agreement from uncovered views. The predictor fills in the first two
        # degraded copies and cleans the other two, so it also practises on the full frames it is used on.
        z = model(inputs).reshape(-1,n,16,7,12)
        filled = model.fill_in(inputs[n:3*n],hidden)
        cleaned = model.predict_clean(inputs[3*n:])[1]
        match = (torch.cat([filled,cleaned]).reshape(-1,n,16,7,12)-z[:1]).square().mean()
        return (arm.pull*(match+arm.agreement*siamese_loss(z,0,0))
                +diversity_loss(z.mean(0),arm.variance,arm.covariance))
    if arm.geometry:
        inputs = torch.cat([inputs,shifted])
    def geometry(out):
        return arm.geometry*geometry_loss(out[:1],out[1:-1],out[-1:]) if arm.geometry else 0
    views = slice(None,-1 if arm.geometry else None)
    if arm.kind=="siamese":
        z = model(inputs)
        z = z.reshape(-1,n,*z.shape[1:])
        return (arm.pull*siamese_loss(z[views],0,0)+diversity_loss(z[views].mean(0),arm.variance,arm.covariance)
                +geometry(z))
    if arm.kind=="jepa":
        # One encoder embeds every view. The predictor maps each degraded embedding to the clean one.
        z,estimate = [v.reshape(-1,n,*v.shape[1:]) for v in model.predict_clean(inputs)]
        # The geometry loss acts on the predictor's output, the representation used after training.
        keep = geometry(estimate)
        z,estimate = z[views],estimate[views]
        match = (estimate[1:]-z[:1]).square().mean()
        if arm.agreement:
            match = match+arm.agreement*siamese_loss(z,0,0)     # Agreement only; penalties are counted once.
        return arm.pull*match+diversity_loss(z.mean(0),arm.variance,arm.covariance)+keep
    raise ValueError(arm.kind)


def load_train(dataset):
    return torch.cat([read(p) for p in files(dataset,"train")]).permute(0,3,1,2)


def load_outlines(dataset):
    """Annotated points, used only to place the synthetic eye patches."""
    parts = []
    for p in files(dataset,"train"):
        with np.load(p) as c:
            parts.append(torch.from_numpy(c["xy"]).float())
    return torch.cat(parts)


def train(dataset,device,names,seed):
    images = load_train(dataset)
    moves = any(ARMS[k].geometry for k in names)
    outlines = load_outlines(dataset) if moves else None
    shifts = torch.Generator().manual_seed(7719+seed)     # Separate, so other arms keep their batches.
    covers = torch.Generator().manual_seed(4127+seed)
    torch.manual_seed(935+seed)
    net = SplitEncoder().net          # Same initialization as the earlier focused encoder at seed 0.
    rng = torch.Generator().manual_seed(935+seed)
    augment = torch.Generator().manual_seed(529+seed)
    epochs = 4 if dataset=="lapa" else 1
    steps = epochs*((len(images)+127)//128)
    start,models = torch.get_rng_state(),{}
    for k in names:
        torch.set_rng_state(start)    # Predictors also start alike, whichever arms are trained together.
        models[k] = ArmModel(ARMS[k],net).to(device)
    runs = {}
    for k,m in models.items():
        if m.arm.kind=="fixed":
            continue
        opt = torch.optim.Adam(m.parameters(),lr=.002,foreach=False)
        runs[k] = m,opt,torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    history = []
    for epoch in range(epochs):
        for i,ids in enumerate(torch.randperm(len(images),generator=rng).split(128)):
            gray = gray_face(torch.cat(list(siamese_views(images[ids].float()/255,augment))))
            cache,moved,losses = {},{},{}
            if moves:
                shifted = training_shift(gray[:len(ids)],eye_mask(outlines[ids]),shifts)
            hidden = {c:choose_cover(2*len(ids),c,covers).to(device)
                      for c in sorted({ARMS[k].cover for k in names}-{""})}
            for k,(m,opt,schedule) in runs.items():
                key = m.arm.context,m.arm.normalize
                if key not in cache:
                    cache[key] = arm_input(gray,m.arm).to(device)
                if m.arm.geometry and key not in moved:
                    moved[key] = arm_input(shifted,m.arm).to(device)
                loss = arm_loss(m,cache[key],len(ids),moved.get(key),hidden.get(m.arm.cover))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                schedule.step()
                if i%50==0:
                    losses[k] = loss.item()
                    if not np.isfinite(losses[k]):
                        raise ValueError(f"Nonfinite loss in {k}")
            if i%50==0:
                history.append(dict(epoch=epoch,step=i,**losses))
                print(dataset,seed,epoch,i,{k:round(v,3) for k,v in losses.items()},flush=True)
    for k,m in models.items():
        torch.save({a:b.detach().cpu() for a,b in m.state_dict().items()},DEST/f"{dataset}_{k}_{seed}.pt")
    path = DEST/f"{dataset}_{seed}_loss.json"
    if path.exists():                 # Keep the logs of arms trained earlier on the same batches.
        old = {(r["epoch"],r["step"]):r for r in json.loads(path.read_text())}
        history = [{**old.get((r["epoch"],r["step"]),{}),**r} for r in history]
    path.write_text(json.dumps(history))


class Readouts:
    """Flattened eye cells of every encoder, plus predictor outputs and the raw eye pixels."""
    def __init__(self,dataset,device,names,seed):
        self.device,self.models = device,{}
        for k in names:
            m = ArmModel(ARMS[k],EyeEncoder().net)
            m.load_state_dict(torch.load(DEST/f"{dataset}_{k}_{seed}.pt",map_location="cpu",weights_only=True))
            self.models[k] = m.to(device).eval()

    @torch.no_grad()
    def __call__(self,gray):
        cache,out = {},{}
        for k,m in self.models.items():
            key = m.arm.context,m.arm.normalize
            if key not in cache:
                cache[key] = arm_input(gray,m.arm).to(self.device)
            if m.predictor is None:
                out[k] = m(cache[key]).flatten(1).cpu()
            else:
                z,p = m.predict_clean(cache[key])
                out[k],out[k+"+predictor"] = z.flatten(1).cpu(),p.flatten(1).cpu()
        strip = arm_input(gray,Arm(context="strip",normalize="strip"))
        out["pixels"] = nn.functional.pixel_unshuffle(strip,4).flatten(1)
        return out


class Moments:
    """Sufficient statistics for ridge regression."""
    def __init__(self):
        self.n,self.parts = 0,None

    def add(self,x,y):
        x,y = x.double(),y.double()
        new = [x.sum(0),y.sum(0),x.T@x,x.T@y,y.square().sum(0)]
        self.parts = new if self.parts is None else [a.add_(b) for a,b in zip(self.parts,new)]
        self.n += len(x)

    def fit(self,ridge):
        sx,sy,xx,xy,_ = self.parts
        mx,my = sx/self.n,sy/self.n
        cov = xx/self.n-torch.outer(mx,mx)
        cross = xy/self.n-torch.outer(mx,my)
        penalty = ridge*cov.diagonal().mean().clamp_min(1e-8)
        w = torch.linalg.solve(cov+penalty*torch.eye(len(cov),dtype=cov.dtype),cross)
        return w,my-mx@w

    def error(self,w,b):
        sx,sy,xx,xy,yy = self.parts
        total = ((w*(xx@w)).sum(0)+self.n*b*b+yy+2*b*(sx@w)-2*(w*xy).sum(0)-2*b*sy)
        return (total.sum()/self.n).item()


def describe(z):
    """The 320 spatial and channel statistics used by the earlier camera probes, squares included."""
    d = probe_features(z.reshape(-1,16,7,12))
    return torch.cat([d,d.square()],1)


def fit_probes(dataset,readouts,seed):
    """Linear readout of the camera effect (unchanged or one of seven) from training frames only."""
    images = load_train(dataset)
    sizes = [len(read(p)) for p in files(dataset,"train")]
    held = torch.arange(len(images))>=sum(sizes[:-len(sizes)//5])   # Whole files choose the penalty.
    stats = {}
    for part in (False,True):
        rng = torch.Generator().manual_seed(6100+seed)
        for ids in (held==part).nonzero().flatten()[::1 if dataset=="lapa" else 4].split(256):
            for view,label in siamese_views(images[ids].float()/255,rng,labeled=True):
                # Four of seven effects appear per frame, so thin the unchanged view to match.
                keep = torch.rand(len(ids),generator=rng)<(4/7 if not label.any() else 1)
                target = nn.functional.one_hot(label[keep],len(CHALLENGES)+1)
                for k,z in readouts(gray_face(view[keep])).items():
                    stats.setdefault((k,part),Moments()).add(describe(z),target)
    probes,chosen = {},{}
    for k in {k for k,_ in stats}:
        fits = [stats[k,False].fit(r) for r in RIDGE]
        best = int(np.argmin([stats[k,True].error(*f) for f in fits]))
        probes[k],chosen[k] = [v.float() for v in fits[best]],RIDGE[best]
    return probes,chosen


def spread(z):
    """Across-frame scale and effective dimension of one file's features."""
    centered = z-z.mean(0)
    power = torch.linalg.svdvals(centered.double()).square()
    share = power/power.sum().clamp_min(1e-30)
    return centered.square().mean().sqrt().item(),(-(share*share.clamp_min(1e-30).log()).sum()).exp().item()


def clean_prediction(clean,noisy,name="jepa"):
    """Distance from each noisy frame's features to the encoder's features of its clean original,
    before and after the predictor, and from the prediction to other clean frames."""
    target,predicted = clean[name],noisy[name+"+predictor"]
    n = len(target)
    return dict(before=mse(noisy[name],target),after=mse(predicted,target),
                other=torch.stack([mse(predicted,target.roll(j*n//8,0)) for j in range(1,8)]).mean(0))


def prediction_report(data,groups,name="jepa"):
    """Share of the noisy-to-clean gap removed by the predictor, for each effect and on average."""
    _,idx = np.unique(groups,return_inverse=True)
    n = np.bincount(idx)
    draws = np.random.default_rng(935).choice(len(n),(2000,len(n)))
    out = {}
    for case in (*CHALLENGES,"all"):
        cases = CHALLENGES if case=="all" else (case,)
        before,after,other = [np.bincount(idx,weights=np.mean([data[f"{name}_prediction/{k}_{c}"] for c in cases],0))/n
                              for k in ("before","after","other")]
        closed = 1-after[draws].mean(1)/before[draws].mean(1)
        out[case] = dict(before=before.mean(),after=after.mean(),gap_closed=1-after.mean()/before.mean(),
                         ci=np.quantile(closed,[.025,.975]).tolist(),
                         relative_error=after.mean()/other.mean())
    return out


def evaluate(dataset,device,names,seed,split="test",stride=1):
    readouts = Readouts(dataset,device,names,seed)
    probes,chosen = fit_probes(dataset,readouts,seed)
    rows,spreads = {},{}
    motion_rng = torch.Generator().manual_seed(507)
    def add(key,v):
        rows.setdefault(key,[]).append(np.asarray(v))
    def encode(x):
        parts = [readouts(gray_face(v) if v.shape[1]==3 else v) for v in x.split(256)]
        return {k:torch.cat([p[k] for p in parts]) for k in parts[0]}
    def camera(z,label):
        return {k:((describe(z[k])@w+b).argmax(1)==label).float() for k,(w,b) in probes.items()}
    for i,path in enumerate(files(dataset,split)):
        ids = eligible_indices(path)[::stride]
        with np.load(path) as c:
            x = torch.from_numpy(c["image"][ids]).permute(0,3,1,2).float()/255
            full = torch.from_numpy(c["xy"][ids]).float()     # Only locates the synthetic patches.
            add("groups",c["group"][ids] if dataset=="lapa" else np.repeat(path.stem,len(x)))
        clean = encode(x)
        for k,z in clean.items():
            spreads.setdefault(k,[]).append(spread(z[torch.linspace(0,len(z)-1,min(len(z),512)).long()]))
        hits = [camera(clean,0)]
        views = {k:[] for k in clean}
        for j,case in enumerate(CHALLENGES):
            rng = torch.Generator().manual_seed(27000+10*i+j)
            z = encode(torch.cat([challenge(b,case,rng) for b in x.split(256)]))
            hits.append(camera(z,j+1))
            for k,v in z.items():
                views[k].append(v)
            for name in PREDICTORS:
                if name in z:
                    for k,v in clean_prediction(clean,z,name).items():
                        add(f"{name}_prediction/{k}_{case}",v)
        for k in clean:
            add(k+"/camera",torch.stack([h[k] for h in hits]).mean(0))
        for k,v in views.items():
            d = torch.cat([within_frame_distances(torch.stack(s,1)) for s in zip(*(a.split(512) for a in v))])
            add(k+"/drift",d.mean(1))
            add(k+"/peak",d.max(1).values)
        del views
        (a,_),(b,_) = paired_views(x,1870+i)
        a,b = encode(a),encode(b)
        for k in a:
            for m,v in match_candidates(a[k],b[k]).items():
                add(f"{k}/{m}",v)
        for x_b,full_b in zip(x.split(256),full.split(256)):
            gray,mask = gray_face(x_b),eye_mask(full_b)
            sign = torch.randint(0,2,(len(gray),),generator=motion_rng)*2-1
            for size in (1,2):
                moved = local_shift(gray,mask,sign.float()*size)
                base,right,wrong = [encode(v) for v in (gray,moved,local_shift(gray,mask,-sign.float()*size))]
                for level,label in ((1,"moderate"),(2,"severe")):
                    still,again,shifted = [encode(v) for v in camera_pair(gray,moved,level,motion_rng)]
                    for k in base:
                        s = motion_scores(*(v[k] for v in (base,right,wrong,still,again,shifted)))
                        add(f"{k}/motion{size}_{label}",.5*(1+s["hit"]-s["false_alarm"]))
        if i%5==0:
            print(dataset,"evaluate",seed,i,flush=True)
    data = {k:np.concatenate(v) for k,v in rows.items()}
    if not all(np.isfinite(v).all() for k,v in data.items() if k!="groups"):
        raise ValueError("Nonfinite evaluation")
    info = dict(ridge=chosen,spread={k:np.mean(v,0).tolist() for k,v in spreads.items()})
    path = DEST/f"{dataset}_{split}_{seed}.npz"
    if path.exists():                 # Add these arms to the ones already scored on the same trials.
        old,old_info = dict(np.load(path)),json.loads(path.with_suffix(".json").read_text())
        if any(not np.array_equal(old[k],v) for k,v in data.items() if k=="groups" or k.startswith("pixels/")):
            raise ValueError("Saved scores come from different trials")
        data = {**old,**data}
        info = {k:{**old_info[k],**v} for k,v in info.items()}
    np.savez(path,**data)
    path.with_suffix(".json").write_text(json.dumps(info,indent=1))


def fill_scores(dataset,device,names,seed):
    """Error on hidden eye cells only, in unseen test frames, for clean and for corrupted inputs.

    average is the error of answering with the mean clean encoding of the file, the best single guess.
    other is the distance from the prediction to different frames."""
    readouts = Readouts(dataset,device,names,seed)
    rows = {}
    def add(key,v):
        rows.setdefault(key,[]).append(v.numpy())
    for i,path in enumerate(files(dataset,"test")):
        ids = eligible_indices(path)
        x = read(path)[ids].permute(0,3,1,2).float()/255
        with np.load(path) as c:
            rows.setdefault("groups",[]).append(c["group"][ids])
        rng = torch.Generator().manual_seed(6300+i)
        hidden = {c:choose_cover(len(x),c,rng) for c in ("part","full")}
        for j,case in enumerate(("clean",*CHALLENGES)):
            noise = torch.Generator().manual_seed(27000+10*i+j-1)
            views = [v if case=="clean" else challenge(v,case,noise) for v in x.split(256)]
            for k,m in readouts.models.items():
                with torch.no_grad():
                    target = torch.cat([m(arm_input(gray_face(v),m.arm).to(device)).cpu() for v in x.split(256)])
                    for c,h in hidden.items():
                        guess = torch.cat([m.fill_in(arm_input(gray_face(v),m.arm).to(device),b.to(device)).cpu()
                                           for v,b in zip(views,h.split(256))])
                        cells = eye_cells(h).float()
                        def error(a,b):
                            return ((a-b).square().mean(1,keepdim=True)*cells).sum((1,2,3))/cells.sum((1,2,3))
                        add(f"{k}/{c}/{case}/error",error(guess,target))
                        add(f"{k}/{c}/{case}/average",error(target.mean(0,keepdim=True),target))
                        add(f"{k}/{c}/{case}/other",torch.stack(
                            [error(guess,target.roll(s*len(x)//8,0)) for s in range(1,8)]).mean(0))
    np.savez(DEST/f"{dataset}_fill_{seed}.npz",**{k:np.concatenate(v) for k,v in rows.items()})


# Prespecified contrasts, candidate first.
CONTRASTS = [(k,"siamese") for k in ("var0","var0.5","var8","cov0","none","strip","visible_strip_grid",
                                     "visible_face_eyes","jepa","jepa+predictor","random")]
CONTRASTS += [("visible_strip_eyes","masked_strip_eyes"),("visible_face_eyes","masked_face_eyes"),
              ("masked_face_eyes","masked_strip_eyes"),("visible_face_eyes","visible_strip_eyes"),
              ("masked_strip_eyes","strip"),("jepa+predictor","jepa"),
              ("jepa_face","siamese"),("jepa_face+predictor","siamese"),("jepa_face","jepa"),
              ("jepa_face+predictor","jepa+predictor"),("jepa_face+predictor","jepa_face"),
              ("siamese_jepa","siamese"),("siamese_jepa+predictor","siamese"),("siamese_jepa","jepa_face"),
              ("siamese_jepa_part","siamese"),("siamese_jepa_part+predictor","siamese"),
              ("siamese_jepa_full","siamese"),("siamese_jepa_full+predictor","siamese"),
              ("siamese_jepa_part","siamese_jepa"),("siamese_jepa_part+predictor","siamese_jepa+predictor"),
              ("siamese_jepa_full","siamese_jepa"),("siamese_jepa_full+predictor","siamese_jepa+predictor"),
              ("siamese_jepa_part+predictor","siamese_jepa_full+predictor"),
              ("siamese_jepa_part","siamese_pull8"),("siamese_jepa_part+predictor","siamese_pull8"),
              ("siamese_jepa_full","siamese_pull8"),("siamese_jepa_full+predictor","siamese_pull8"),
              ("siamese_jepa+predictor","jepa_face+predictor"),("siamese_jepa+predictor","siamese_jepa")]


def ratio_summary(a,b,groups):
    """Paired group bootstrap for relative distance, a ratio of group-weighted means."""
    _,idx = np.unique(groups,return_inverse=True)
    n = np.bincount(idx)
    means = [[np.bincount(idx,weights=v)/n for v in pair] for pair in (a,b)]
    draws = np.random.default_rng(935).choice(len(n),(2000,len(n)))
    point = [p.mean()/q.mean() for p,q in means]
    boot = [p[draws].mean(1)/q[draws].mean(1) for p,q in means]
    return dict(control=point[1],candidate=point[0],change=point[0]-point[1],
                ci=np.quantile(boot[0]-boot[1],[.025,.975]).tolist())


def report(dataset,seeds,split="test",name="report"):
    """Summarize the arms scored for every seed."""
    runs = [dict(np.load(DEST/f"{dataset}_{split}_{s}.npz")) for s in seeds]
    info = [json.loads((DEST/f"{dataset}_{split}_{s}.json").read_text()) for s in seeds]
    groups = runs[0]["groups"]
    if any(not np.array_equal(groups,r["groups"]) for r in runs):
        raise ValueError("Different evaluation order")
    shared = set.intersection(*(set(r) for r in runs))-{"groups"}
    runs = [{k:v.astype(float) for k,v in r.items() if k in shared} for r in runs]
    data = {k:np.mean([r[k] for r in runs],0) for k in runs[0]}
    summary = dict(seeds=list(seeds),arms={},contrasts={})
    for arm in PREDICTORS:
        if arm+"/drift" in data:
            cell = summary[arm+"_prediction"] = prediction_report(data,groups,arm)
            cell["seeds"] = [prediction_report(r,groups,arm)["all"]["gap_closed"] for r in runs]
    for k in data:
        arm,metric = k.rsplit("/",1)
        if arm.endswith("_prediction"):
            continue
        per_seed = [group_profile(r[k],groups)["mean"] for r in runs]
        summary["arms"].setdefault(arm,{})[metric] = dict(mean=float(np.mean(per_seed)),seeds=per_seed)
    for arm,cell in summary["arms"].items():
        v = [p/q for p,q in zip(cell["pair"]["seeds"],cell["different"]["seeds"])]
        cell["relative"] = dict(mean=float(np.mean(v)),seeds=v)
        cell["scale"],cell["rank"] = [dict(mean=float(np.mean([s["spread"][arm][j] for s in info])))
                                      for j in (0,1)]
    for a,b in CONTRASTS:
        if a+"/drift" not in data or b+"/drift" not in data:
            continue
        cell = summary["contrasts"][a+" - "+b] = {}
        cell["relative"] = ratio_summary(*[(data[k+"/pair"],data[k+"/different"]) for k in (a,b)],groups)
        for m in ("drift","peak","camera","retrieval","motion1_moderate","motion1_severe",
                  "motion2_moderate","motion2_severe"):
            s = paired_summary(data[f"{b}/{m}"],data[f"{a}/{m}"],groups)
            cell[m] = dict(change=float(s["change"]),ci=s["ci"])
    (DEST/f"{dataset}_{split}_{name}.json").write_text(json.dumps(summary,indent=1))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("train","evaluate","fill","report"))
    parser.add_argument("--dataset",choices=("lapa","vw"),default="lapa")
    parser.add_argument("--device",choices=("cpu","dml"),default="cpu")
    parser.add_argument("--seeds",type=int,nargs="+",default=[0])
    parser.add_argument("--stride",type=int,default=1,help="score every nth test frame")
    parser.add_argument("--name",default="report",help="suffix of the report file")
    parser.add_argument("--arms",nargs="+",choices=tuple(ARMS),default=list(ARMS))
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(8)
    if args.action=="report":
        report(args.dataset,args.seeds,name=args.name)
        return
    device = device_for(args.device)
    for seed in args.seeds:
        if args.action=="train":
            train(args.dataset,device,args.arms,seed)
        elif args.action=="fill":
            fill_scores(args.dataset,device,args.arms,seed)
        else:
            evaluate(args.dataset,device,args.arms,seed,stride=args.stride)


if __name__=="__main__":
    main()
