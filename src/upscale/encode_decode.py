"""Spatial ocular representation learning and image reconstruction controls."""
import argparse
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from src.criterion.benchmark import (
    position_loss, spatial_code, ocular_loss, latent_checks, paired_summary,
    motion_scores, compare_motion, representation_loss, separation_ratios, siamese_loss,
    match_candidates, group_profile, probe_features, probe_report, reverse_gradient, paired_motion_report,
    group_dro_loss, worst_condition, view_dependence, within_frame_distances,
)
from src.preprocessing.clean_process import (
    OUT, CHALLENGES, batch, corrupt, eligible_indices, files, native_bands,
    paired_views, prepare, quantize, read, eye_mask, local_shift, camera_pair, siamese_views, challenge,
    probe_view, PROBE_CASES,
)


def device_for(name):
    if name=="dml":
        import torch_directml as dml
        print(dml.device_name(0).strip(chr(0)),flush=True)
        return dml.device(0)
    return torch.device(name)


def eye_input(x,full=False):
    b,g,r = (x if full else x[:,:,10:38,8:56]).split(1,1)
    return normalize_eye(.114*b+.587*g+.299*r)


def normalize_eye(gray):
    centered = gray-gray.mean((2,3),keepdim=True)
    return centered/(centered.square().mean((2,3),keepdim=True)+.0025).sqrt()


def eye_cells(z):
    """Stride-four cell centers in face rows [10,38) and columns [8,56)."""
    if z.shape[-2:]!=(16,16):
        raise ValueError("Expected a full 16 by 16 feature grid")
    return z[...,3:10,2:14]


FACE_MODELS = tuple(area+"_"+arch for area in ("face","focused") for arch in ("siamese","split"))


def face_readouts(models,x):
    """Same full input, with either all output cells or the eye cells read out."""
    for model in models:
        features = model(x)
        yield features
        yield eye_cells(features)


class EyeEncoder(nn.Module):
    """One spatial vector per 4x4 region. No pooling across the two eyes."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1,16,5,2,2),nn.LeakyReLU(.1),
            nn.Conv2d(16,24,3,2,1),nn.LeakyReLU(.1),
            nn.Conv2d(24,16,3,padding=1))

    def forward(self,x):
        return spatial_code(self.net(x))


class SplitEncoder(EyeEncoder):
    """Shared first two convolutions and independent spatial projections."""
    def __init__(self):
        super().__init__()
        self.environment = nn.Conv2d(24,16,3,padding=1)

    def both(self,x):
        trunk = self.net[:-1](x)
        return spatial_code(self.net[-1](trunk)),self.environment(trunk)


class EyeRepresentation(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = EyeEncoder()
        self.decoder = nn.Sequential(nn.Conv2d(16,64,3,padding=1),nn.PixelShuffle(2),
                                     nn.LeakyReLU(.1),nn.Conv2d(16,16,3,padding=1),
                                     nn.PixelShuffle(4))

    def forward(self,x):
        z = self.encoder(x)
        return z,.5+.2*self.decoder(z)


def train_latent(dataset,device,method="latent"):
    full = method in ("face","focused")
    pure,adversarial,dro,split = (method==k for k in ("pure","adversarial","dro","split"))
    siamese = full or method in ("siamese","adversarial","dro","split")
    paths = files(dataset,"train")
    images = torch.cat([read(p) for p in paths]).permute(0,3,1,2)
    if not (pure or siamese):
        details = torch.from_numpy(np.concatenate([native_bands(p) for p in paths]))[:,None]
    torch.manual_seed(935)
    rng = torch.Generator().manual_seed(935)
    epochs = 4 if dataset=="lapa" else 1
    initial = SplitEncoder() if split or full else EyeEncoder() if pure or siamese else EyeRepresentation()
    if not siamese:
        teacher = copy.deepcopy(initial if pure else initial.encoder).to(device).requires_grad_(False).eval()
    augment = torch.Generator().manual_seed(529)
    runs = {}
    names = (method,) if pure or siamese else ("reconstruction","latent")
    if full:
        names = (method+"_siamese",method+"_split")
    if dro:
        log_weights = torch.zeros(len(CHALLENGES))
    if adversarial or split or full:
        head = nn.Sequential(nn.BatchNorm1d(320),nn.Linear(320,96),nn.ReLU(),
                             nn.Linear(96,len(CHALLENGES)+1))
        head_opt = torch.optim.Adam(head.parameters(),lr=.002)
    for name in names:
        model = copy.deepcopy(initial).to(device)
        if full and name.endswith("_siamese"):
            model = EyeEncoder()
            model.net.load_state_dict(initial.net.state_dict())
            model = model.to(device)
        opt = torch.optim.Adam(model.parameters(),lr=.002,foreach=False)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt,epochs*((len(images)+127)//128),eta_min=.0001)
        runs[name] = model,opt,scheduler
    print(dataset,len(images),flush=True)
    for epoch in range(epochs):
        for i,ids in enumerate(torch.randperm(len(images),generator=rng).split(128)):
            x = images[ids].float()/255
            if not (pure or siamese):
                target = details[ids].float().to(device)/255
            if adversarial or dro or split or full:
                views,labels = zip(*siamese_views(x,augment,labeled=True))
                inputs = torch.cat([eye_input(v,full) for v in views]).to(device)
                labels = torch.cat(labels)
            elif siamese:
                inputs = torch.cat([eye_input(v) for v in siamese_views(x,augment)]).to(device)
            else:
                z_target = teacher(eye_input(x).to(device))
                mask = (torch.rand(len(ids),1,7,12,generator=rng)<.125).float()
                noisy = eye_input(batch(x,rng))*(1-nn.functional.interpolate(mask,scale_factor=4))
                noisy,mask = noisy.to(device),mask.to(device)
            losses = []
            for name,(model,opt,scheduler) in runs.items():
                two_branch = isinstance(model,SplitEncoder)
                if siamese:
                    if two_branch:
                        features,env = model.both(inputs)
                    else:
                        features = model(inputs)
                    if method=="focused":
                        features = eye_cells(features)
                    maps = features.reshape(-1,len(ids),*features.shape[1:])
                    loss = group_dro_loss(maps,labels,log_weights) if dro else siamese_loss(maps)
                    if two_branch:
                        head_opt.zero_grad(set_to_none=True)
                        eye_stats,env_stats = probe_features(features.cpu()),probe_features(env.cpu())
                        logits = head(env_stats)
                        environment = nn.functional.cross_entropy(logits,labels)
                        dependence = view_dependence(eye_stats,env_stats,len(ids))
                        loss = loss.cpu()+.02*environment+.5*dependence
                    elif adversarial:
                        strength = .02*min(1.,4*scheduler.last_epoch/scheduler.T_max)
                        head_opt.zero_grad(set_to_none=True)
                        logits = head(probe_features(reverse_gradient(features.cpu(),strength)))
                        environment = nn.functional.cross_entropy(logits,labels)
                        # Keep the head on CPU for DirectML backward compatibility.
                        loss = loss.cpu()+environment
                elif pure:
                    loss = representation_loss(model(noisy),z_target,mask)
                else:
                    z,y = model(noisy)
                    loss = ocular_loss(y,target,z,z_target if name=="latent" else None,mask)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if adversarial or two_branch:
                    head_opt.step()
                opt.step()
                scheduler.step()
                losses.append(loss.item())
            if not np.isfinite(losses).all():
                raise ValueError("Nonfinite training loss")
            if i%100==0:
                print(dataset,epoch,i,losses,flush=True)
                if dro:
                    print("weights",log_weights.exp().tolist(),flush=True)
                if adversarial or split or full:
                    print("head",environment.item(),"accuracy",
                          (logits.argmax(1)==labels).float().mean().item(),flush=True)
            if siamese:
                continue
            with torch.no_grad():
                student = runs["pure"][0] if pure else runs["latent"][0].encoder
                for t,s in zip(teacher.parameters(),student.parameters()):
                    t.mul_(.99).add_(s,alpha=.01)
    for name,(model,_,_) in runs.items():
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},
                   OUT/f"{dataset}_{name}_eye.pt")
    if dro:
        weights = dict(zip(CHALLENGES,log_weights.exp().tolist()))
        (OUT/f"{dataset}_dro_weights.json").write_text(json.dumps(weights,indent=2,allow_nan=False))
    if not siamese:
        torch.save({k:v.detach().cpu() for k,v in teacher.state_dict().items()},
                   OUT/f"{dataset}_{'pure_teacher' if pure else 'teacher'}_eye.pt")


def load_eyes(dataset,name,device):
    architecture = name.removeprefix("face_").removeprefix("focused_")
    model = SplitEncoder() if architecture=="split" else EyeEncoder() if architecture in ("pure","siamese","adversarial","dro") else EyeRepresentation()
    state = torch.load(OUT/f"{dataset}_{name}_eye.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def evaluate_latent(dataset,device,standalone=None):
    models = ({standalone:load_eyes(dataset,standalone,device)} if standalone else
              {k:load_eyes(dataset,k,device).encoder for k in ("reconstruction","latent")})
    if standalone=="split":
        models["environment"] = lambda x: models["split"].both(x)[1]
    rows = {}
    def add(key,values):
        rows.setdefault(key,[]).append(np.asarray(values))
    for i,path in enumerate(files(dataset,"test")):
        ids = eligible_indices(path)
        with np.load(path) as z:
            x = torch.from_numpy(z["image"][ids]).permute(0,3,1,2).float()/255
            groups = z["group"][ids] if dataset=="lapa" else np.repeat(path.stem,len(x))
        add("groups",groups)
        (a,ca),(b,cb) = paired_views(x,1870+i)
        add("cases",torch.stack([ca,cb],1))
        sign = 2*(torch.arange(len(x))%2)-1
        shifted = torch.where((sign>0)[:,None,None,None],a.roll(4,3),a.roll(-4,3))
        for name,model in models.items():
            codes = []
            for view in (x,a,b,shifted):
                z = torch.cat([model(eye_input(v).to(device)).cpu() for v in view.split(256)])
                if not torch.isfinite(z).all():
                    raise ValueError("Nonfinite eye features")
                codes.append(z)
            for k,v in latent_checks(*codes,sign).items():
                add(name+"_"+k,v)
        if i%10==0:
            print(dataset,i,flush=True)
    data = {k:np.concatenate(v) for k,v in rows.items()}
    groups = data["groups"]
    prefix = f"{dataset}_{standalone or 'latent'}_checks"
    np.savez(OUT/f"{prefix}.npz",**data)
    reference = "siamese" if standalone in ("adversarial","dro","split") else "latent"
    if standalone:
        with np.load(OUT/f"{dataset}_{reference}_checks.npz") as previous:
            if any(not np.array_equal(data[k],previous[k]) for k in ("groups","cases")):
                raise ValueError("Different evaluation groups or noise conditions")
            data.update({k:previous[k] for k in previous if k.startswith(reference+"_")})
    names = (reference,standalone) if standalone else ("reconstruction","latent")
    def summarize(a,b,g):
        stats = paired_summary(a,b,g)
        if standalone:
            stats[standalone] = stats.pop("latent")
            stats["hybrid" if reference=="latent" else reference] = stats.pop("control")
        return stats
    report = {}
    for k in ("pair","different","retrieval","shift"):
        report[k] = summarize(*(data[name+"_"+k] for name in names),groups)
        print(k,report[k],flush=True)
    if reference=="siamese":
        report["relative_distance"] = {k:report["pair"][k]/report["different"][k] for k in names}
        report["retrieval_p10"] = {k:group_profile(data[k+"_retrieval"],groups)["p10"] for k in names}
    if standalone=="split":
        report["environment_retrieval"] = group_profile(data["environment_retrieval"],groups)
    for j,condition in enumerate(CHALLENGES):
        a,b = np.where(data["cases"]==j)
        distances = [np.stack([data[name+"_clean_a"],data[name+"_clean_b"]],1)[a,b]
                     for name in names]
        report[condition] = summarize(*distances,groups[a])
    (OUT/f"{prefix}.json").write_text(json.dumps(report,indent=2,allow_nan=False))


class PositionRestorer(nn.Module):
    """Per-pixel correction to a fixed resize, with no learned coordinate prior."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.LeakyReLU(.1),
                                 nn.Conv2d(16,16,3,padding=1),nn.LeakyReLU(.1),
                                 nn.Conv2d(16,12,3,padding=1),nn.PixelShuffle(2))
        nn.init.zeros_(self.net[-2].weight)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self,x,base):
        return (base+self.net(x)).clamp(0,1)


def train_position(dataset,device):
    paths = files(dataset,"train")
    # Read only image arrays. Neither coordinates nor any fitted evaluator
    # or quality classifier enters this training loop.
    x = torch.cat([read(p) for p in paths]).permute(0,3,1,2)
    high = torch.from_numpy(np.concatenate([native_bands(p) for p in paths]))[:,None]
    torch.manual_seed(736)
    rng = torch.Generator().manual_seed(736)
    model = PositionRestorer().to(device)
    opt = torch.optim.Adam(model.parameters(),lr=.001,foreach=False)
    epochs = 4 if dataset=="lapa" else 1
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((len(x)+127)//128),eta_min=.0001)
    print(dataset,len(x),flush=True)
    for epoch in range(epochs):
        for i,ids in enumerate(torch.randperm(len(x),generator=rng).split(128)):
            original = x[ids].float()/255
            view = batch(original,rng)
            view[::4] = original[::4]
            base = quantize(nn.functional.interpolate(view,128,mode="bicubic",align_corners=False))
            image = model(view.to(device),base.to(device))
            loss = position_loss(image,original.to(device),high[ids].float().to(device)/255)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            if i%150==0:
                print(epoch,i,loss.item(),flush=True)
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},
               OUT/f"{dataset}_position.pt")


class PositionFrames:
    """Inference from aligned BGR crops. Independent of every landmark model."""
    def __init__(self,dataset,device="cpu"):
        if dataset not in ("vw","lapa"):
            raise ValueError(dataset)
        self.device = device_for(device)
        self.model = PositionRestorer()
        state = torch.load(OUT/f"{dataset}_position.pt",map_location="cpu",weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self,x):
        if x.ndim!=4 or x.shape[1:]!=(3,64,64):
            raise ValueError("Expected a batch of 64 px BGR crops")
        base = quantize(nn.functional.interpolate(x.cpu(),128,mode="bicubic",align_corners=False))
        return quantize(self.model(x.to(self.device),base.to(self.device))).cpu()


def position_examples(dataset):
    """Write local-only, lossless examples from a predetermined test sample."""
    from PIL import Image,ImageDraw,ImageFont
    model = PositionFrames(dataset)
    dest = OUT/"examples"/dataset
    dest.mkdir(parents=True,exist_ok=True)
    cases = [("dim","Low light"),("shadow","Side lighting"),("webcam","Webcam compression"),
             ("gaussian","Noise"),("motion","Motion blur"),("sensor","Sensor noise")]
    paths = files(dataset,"test")
    outputs = Image.new("RGB",(816,620),"#101820")
    table = Image.new("RGB",(784,6*278+74),"#101820")
    def font(size):
        path = "C:/Windows/Fonts/segoeui.ttf"
        return ImageFont.truetype(path,size) if Path(path).exists() else ImageFont.load_default()
    def caption(canvas,x,y,text,size=18):
        ImageDraw.Draw(canvas).text((x,y),text,font=font(size),fill="#f0f5fc")
    for j,title in enumerate(("Source  64 px","Degraded  64 px","Restored  128 px")):
        caption(table,24+252*j,18,title,20)
    for i,(case,title) in enumerate(cases):
        path = paths[i*len(paths)//len(cases)]
        with np.load(path) as z:
            eligible = eligible_indices(path)
            idx = eligible[(13+37*i)%len(eligible)] if dataset=="lapa" else eligible[len(eligible)//2]
            source = torch.from_numpy(z["image"][idx]).permute(2,0,1)[None].float()/255
        noisy = corrupt(source,case,torch.Generator().manual_seed(922+i))
        result = model(noisy)
        for j,(key,tensor) in enumerate(zip(("source","input","output"),(source,noisy,result))):
            bgr = (tensor[0].permute(1,2,0)*255).round().byte().numpy()
            image = Image.fromarray(bgr[:,:,::-1].copy())
            save_to = dest/f"{case}_{key}.png"
            image.save(save_to)
            np.testing.assert_array_equal(cv2.imread(str(save_to)),bgr)
            table.paste(image.resize((240,240),Image.Resampling.NEAREST),(20+252*j,80+278*i))
            if j==2:
                x0,y0 = 16+268*(i%3),12+306*(i//3)
                outputs.paste(image.resize((256,256),Image.Resampling.NEAREST),(x0,y0))
                caption(outputs,x0,y0+260,title)
        caption(table,20,52+278*i,title)
    outputs.save(dest/"outputs.png")
    table.save(dest/"comparison.png")
    print(dest,flush=True)


@torch.no_grad()
def evaluate_motion(dataset,device,mode="motion"):
    if mode=="face":
        models = [load_eyes(dataset,name,device) for name in FACE_MODELS]
    elif mode in ("pure","siamese","adversarial","dro","split"):
        models = [load_eyes(dataset,mode,device)]
    elif mode=="pixels":
        models = [nn.Identity()]
    else:
        models = [load_eyes(dataset,k,device).encoder for k in ("reconstruction","latent")]
    prefix = dataset+"_"+mode
    rng = torch.Generator().manual_seed(507)
    rows,groups = {},[]
    def encode(x):
        if mode=="face":
            return [z.flatten(1) for z in face_readouts(models,normalize_eye(x).to(device))]
        band = normalize_eye(x[:,:,10:38,8:56]).to(device)
        return [model(band).flatten(1).cpu() for model in models]
    for i,path in enumerate(files(dataset,"test")):
        ids = eligible_indices(path)
        with np.load(path) as cache:
            images = torch.from_numpy(cache["image"][ids])
            xy = torch.from_numpy(cache["xy"][ids]).float()
            groups.extend(cache["group"][ids] if dataset=="lapa" else [path.stem]*len(ids))
        for images_b,xy_b in zip(images.split(128),xy.split(128)):
            b,g,r = (images_b.permute(0,3,1,2).float()/255).split(1,1)
            gray = .114*b+.587*g+.299*r
            mask = eye_mask(xy_b)
            base = encode(gray)
            sign = torch.randint(0,2,(len(gray),),generator=rng)*2-1
            for size in (.5,1,2,4):
                moved = local_shift(gray,mask,sign*size)
                opposite = local_shift(gray,mask,-sign*size)
                templates = [z.chunk(2) for z in encode(torch.cat([moved,opposite]))]
                for level,label in enumerate(("mild","moderate","severe")):
                    samples = camera_pair(gray,moved,level,rng)
                    views = encode(torch.cat(samples))
                    scores = [motion_scores(x,*t,*v.chunk(3)) for x,t,v in zip(base,templates,views)]
                    packed = torch.stack([torch.stack(list(s.values())) for s in scores]).cpu().numpy()
                    for j,k in enumerate(scores[0]):
                        key = f"{size}_{label}_{k}"
                        rows.setdefault(key,[]).append(packed[:,j])
        if i%5==0:
            print(dataset,i,flush=True)
    data = {k:np.concatenate(v,1) for k,v in rows.items()}
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Nonfinite motion results")
    if mode=="face":
        report = {}
        for i,name in enumerate(FACE_MODELS):
            arch = name.split("_")[1]
            with np.load(OUT/f"{dataset}_{arch}.npz") as control:
                for offset,region in enumerate(("whole","eyes")):
                    variant = name+"_"+region
                    run = {k:v[[2*i+offset]] for k,v in data.items()}
                    run["groups"] = np.asarray(groups)
                    np.savez(OUT/f"{dataset}_{variant}_motion.npz",**run)
                    report[variant] = paired_motion_report(control,run,variant,arch)
        for i,arch in enumerate(("siamese","split")):
            for offset,region in enumerate(("whole","eyes")):
                a = 2*i+offset
                runs = [dict(groups=groups,**{k:v[[index]] for k,v in data.items()}) for index in (a,a+4)]
                report["objective_"+arch+"_"+region] = paired_motion_report(*runs,"focused","face")
        (OUT/f"{prefix}_motion.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        return
    np.savez(OUT/f"{prefix}.npz",groups=groups,**data)
    if mode in ("adversarial","dro","split"):
        with np.load(OUT/f"{dataset}_siamese.npz") as control:
            comparison = paired_motion_report(control,dict(groups=groups,**data),mode)
        (OUT/f"{prefix}_comparison.json").write_text(json.dumps(comparison,indent=2,allow_nan=False))
    report = {}
    _,idx = np.unique(groups,return_inverse=True)
    counts = np.bincount(idx)
    for key,values in data.items():
        size,label,metric = key.split("_",2)
        cell = report.setdefault(size+"_"+label,{})
        if mode!="motion":
            cell[metric] = {mode:(np.bincount(idx,weights=values[0])/counts).mean()}
        else:
            cell[metric] = paired_summary(*values,groups)
    for key,cell in report.items():
        names = ("control","latent") if mode=="motion" else (mode,)
        cell["osnr"] = {k:cell["signal"][k]/cell["noise"][k] for k in names}
        print(key,*[round(cell[k][names[-1]],4) for k in ("osnr","direction","hit","false_alarm")])
    (OUT/f"{prefix}.json").write_text(json.dumps(report,indent=2,allow_nan=False))


@torch.no_grad()
def face_consistency(dataset,device):
    """Apply every simulated condition to every source, keeping paired observations."""
    torch.set_num_threads(2)
    models = {k:load_eyes(dataset,k,device) for k in ("siamese","split",*FACE_MODELS)}
    pairs = [a+"+"+b for i,a in enumerate(CHALLENGES) for b in CHALLENGES[i+1:]]
    rows,groups = {},[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,path in enumerate(files(dataset,"test")):
            ids = eligible_indices(path)
            with np.load(path) as cache:
                x = torch.from_numpy(cache["image"][ids]).permute(0,3,1,2)
                groups.extend(cache["group"][ids] if dataset=="lapa" else [path.stem]*len(x))
            seeds = [torch.Generator().manual_seed(27000+10*i+j) for j in range(len(CHALLENGES))]
            for batch_x in x.split(256):
                source = batch_x.float()/255
                jobs = [pool.submit(challenge,source,case,rng) for case,rng in zip(CHALLENGES,seeds)]
                stack = torch.cat([job.result() for job in jobs])
                bands = {full:eye_input(stack,full).to(device).split(256) for full in (True,False)}
                for name,model in models.items():
                    full = name in FACE_MODELS
                    z = torch.cat([model(v).cpu() for v in bands[full]])
                    z = z.reshape(len(CHALLENGES),len(source),*z.shape[1:]).transpose(0,1)
                    if not torch.isfinite(z).all():
                        raise ValueError("Nonfinite latent representation")
                    if full:
                        rows.setdefault(name+"_whole",[]).append(within_frame_distances(z).numpy())
                        z = eye_cells(z)
                    rows.setdefault(name+"_eyes" if full else name,[]).append(within_frame_distances(z).numpy())
            if i%5==0:
                print(dataset,i,flush=True)
    data = {k:np.concatenate(v) for k,v in rows.items()}
    np.savez(OUT/f"{dataset}_consistency.npz",groups=groups,pairs=pairs,**data)
    report = {}
    for name,dist in data.items():
        means = {k:group_profile(v,groups)["mean"] for k,v in zip(pairs,dist.T)}
        cell = dict(pairs=means,worst=max(means,key=means.get),
                    average=group_profile(dist.mean(1),groups),
                    peak=group_profile(dist.max(1),groups))
        if "_" in name:
            ref = name.split("_")[1]
            for key in ([ref,name.replace("focused_","face_")] if name.startswith("focused_") else [ref]):
                for label,fn in (("average",np.mean),("peak",np.max)):
                    stats = paired_summary(fn(data[key],1),fn(dist,1),groups)
                    cell[label+"_minus_"+key] = dict(change=stats["change"],ci=stats["ci"])
        report[name] = cell
        print(name,cell["average"]["mean"],cell["worst"],means[cell["worst"]],flush=True)
    (OUT/f"{dataset}_consistency.json").write_text(json.dumps(report,indent=2,allow_nan=False))


@torch.no_grad()
def face_matching(dataset,device):
    models = [load_eyes(dataset,name,device) for name in FACE_MODELS]
    names = [name+"_"+roi for name in FACE_MODELS for roi in ("whole","eyes")]
    rows,groups,cases = {},[],[]
    def encode(bands):
        chunks = [list(face_readouts(models,b.to(device))) for b in bands.split(256)]
        return [torch.cat(parts) for parts in zip(*chunks)]
    def compare(first,second,condition):
        for name,a,b in zip(names,first,second):
            stats = match_candidates(a.cpu(),b.cpu())
            if not torch.isfinite(stats["pair"]).all():
                raise ValueError("Nonfinite full-face distances")
            for key,value in stats.items():
                rows.setdefault(name+"_"+condition+"_"+key,[]).append(value.numpy())
    for i,path in enumerate(files(dataset,"test")):
        ids = eligible_indices(path)
        with np.load(path) as cache:
            x = torch.from_numpy(cache["image"][ids]).permute(0,3,1,2).float()/255
            groups.extend(cache["group"][ids] if dataset=="lapa" else [path.stem]*len(ids))
        (a,ca),(b,cb) = paired_views(x,1870+i)
        cases.append(torch.stack([ca,cb],1).numpy())
        compare(encode(eye_input(a,True)),encode(eye_input(b,True)),"noisy")
        del a,b
        if i%5==0:
            print(dataset,i,flush=True)
    data = {k:np.concatenate(v) for k,v in rows.items()}
    cases = np.concatenate(cases)
    np.savez(OUT/f"{dataset}_face_matching.npz",groups=groups,cases=cases,**data)
    report = {}
    for name in names:
        arch = name.split("_")[1]
        with np.load(OUT/f"{dataset}_{arch}_checks.npz") as control:
            if not np.array_equal(groups,control["groups"]) or not np.array_equal(cases,control["cases"]):
                raise ValueError("Different cross-noise trials")
            cell = report[name] = {}
            for k in ("retrieval","pair","different"):
                stats = paired_summary(control[arch+"_"+k],data[name+"_noisy_"+k],groups)
                stats[name] = stats.pop("latent")
                cell[k] = stats
            cell["p10"] = group_profile(data[name+"_noisy_retrieval"],groups)["p10"]
            print(name,cell["retrieval"],flush=True)
    (OUT/f"{dataset}_face_matching.json").write_text(json.dumps(report,indent=2,allow_nan=False))


@torch.no_grad()
def evaluate_conditions(dataset,device,method=None):
    """Same source, distractors and unperturbed gallery for all acquisition effects."""
    torch.set_num_threads(2)
    names = ("siamese",method) if method else ("pure","siamese")
    models = {k:load_eyes(dataset,k,device) for k in names}
    if not method:
        models["hybrid"] = load_eyes(dataset,"latent",device).encoder
    groups,rows = [],{}
    for i,path in enumerate(files(dataset,"test")):
        ids = eligible_indices(path)
        with np.load(path) as cache:
            x = torch.from_numpy(cache["image"][ids]).permute(0,3,1,2).float()/255
            groups.extend(cache["group"][ids] if dataset=="lapa" else [path.stem]*len(ids))
        def encode(bands):
            chunks = bands.to(device).split(256)
            return {k:torch.cat([model(b).cpu() for b in chunks]) for k,model in models.items()}
        gallery = encode(eye_input(x))
        def simulate(item):
            j,case = item
            rng = torch.Generator().manual_seed(27000+10*i+j)
            return torch.cat([eye_input(challenge(batch_x,case,rng)) for batch_x in x.split(256)])
        with ThreadPoolExecutor(max_workers=4) as pool:
            queries = list(pool.map(simulate,enumerate(CHALLENGES)))
        for j,case in enumerate(CHALLENGES):
            query = encode(queries[j])
            for k in models:
                scores = match_candidates(query[k],gallery[k])
                if not torch.isfinite(scores["pair"]).all():
                    raise ValueError("Nonfinite features")
                rows.setdefault(k+"_"+case,[]).append(scores["retrieval"].numpy())
                if method:
                    for metric in ("pair","different"):
                        rows.setdefault(k+"_"+case+"_"+metric,[]).append(scores[metric].numpy())
        if i%5==0:
            print(dataset,i,flush=True)
    data = {k:np.concatenate(v) for k,v in rows.items()}
    report = {}
    for k in models:
        data[k+"_passed_all"] = np.stack([data[k+"_"+case] for case in CHALLENGES]).min(0)
    for case in (*CHALLENGES,"passed_all"):
        scores = {k:data[k+"_"+case] for k in models}
        cell = {k:group_profile(v,groups) for k,v in scores.items()}
        if method and case!="passed_all":
            for k in models:
                pair,other = [group_profile(data[k+"_"+case+"_"+m],groups)["mean"]
                              for m in ("pair","different")]
                cell[k]["relative_distance"] = pair/other
        candidate = method or "siamese"
        for k in models:
            if k!=candidate:
                stats = paired_summary(scores[k],scores[candidate],groups)
                cell[candidate+"_minus_"+k] = dict(change=stats["change"],ci=stats["ci"])
        report[case] = cell
        print(case,{k:round(cell[k]["mean"],4) for k in models})
    prefix = dataset+(f"_{method}_conditions" if method else "_conditions")
    if method:
        report["worst"] = worst_condition(data,groups,CHALLENGES,method)
    np.savez(OUT/f"{prefix}.npz",groups=groups,**data)
    (OUT/f"{prefix}.json").write_text(json.dumps(report,indent=2,allow_nan=False))


@torch.no_grad()
def probe_batches(dataset,split,encoder,device,include_pixels=True):
    """Emit both descriptors for each trial without fitting on test observations."""
    seed = 85000 if split=="train" else 100000000
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,path in enumerate(files(dataset,split)):
            with np.load(path) as cache:
                ids = eligible_indices(path) if split=="test" else slice(None)
                x = torch.from_numpy(cache["image"][ids]).permute(0,3,1,2)
                groups = cache["group"][ids] if dataset=="lapa" else np.repeat(path.stem,len(x))
            for start in range(0,len(x),256):
                source = x[start:start+256].float()/255
                jobs = [pool.submit(probe_view,source,case,seed+idx)
                        for idx,case in enumerate(PROBE_CASES)]
                seed += len(jobs)
                for j,job in enumerate(jobs):
                    view,level = job.result()
                    band = eye_input(view,full=isinstance(encoder,nn.ModuleDict))
                    if isinstance(encoder,nn.ModuleDict):
                        inputs = band.to(device)
                        descriptors = []
                        for model in encoder.values():
                            maps = model.both(inputs) if isinstance(model,SplitEncoder) else (model(inputs),)
                            z = maps[0].cpu()
                            descriptors.extend((probe_features(z),probe_features(eye_cells(z))))
                            if len(maps)==2:
                                descriptors.append(probe_features(maps[1].cpu()))
                        pair = torch.stack(descriptors,1)
                    elif isinstance(encoder,SplitEncoder):
                        pair = torch.stack([probe_features(z.cpu()) for z in encoder.both(band.to(device))],1)
                    else:
                        z = encoder(band.to(device)).cpu()
                        pair = (torch.stack([probe_features(band),probe_features(z)],1)
                                if include_pixels else probe_features(z)[:,None])
                    if not torch.isfinite(pair).all():
                        raise ValueError("Invalid probe input")
                    yield pair,3*j+level,groups[start:start+len(source)]
            if i%5==0:
                print(dataset,split,i,flush=True)


def run_probe(dataset,device,method="siamese"):
    torch.set_num_threads(2)
    if method=="face":
        names = [k+"_"+part for k in FACE_MODELS for part in ("whole","eyes","environment")
                 if part!="environment" or k.endswith("split")]
        encoder = nn.ModuleDict({k:load_eyes(dataset,k,device) for k in FACE_MODELS})
    else:
        names = {"adversarial":("adversarial",),"siamese":("pixels","siamese"),
                 "split":("split","environment")}[method]
        encoder = load_eyes(dataset,method,device)
    encoder.requires_grad_(False)
    before = {k:v.cpu().clone() for k,v in encoder.state_dict().items()}
    features,labels = [],[]
    for pair,y,_ in probe_batches(dataset,"train",encoder,device,method=="siamese"):
        features.append(pair.half())
        labels.append(y)
    y = torch.cat(labels)
    del labels
    print(dataset,len(y),"training trials",flush=True)
    probes = []
    for j,name in enumerate(names):
        torch.manual_seed(356)
        values = torch.cat([part[:,j] for part in features]).float()
        std,mean = torch.std_mean(values,0)
        std = std.clamp_min(1e-4)
        values.sub_(mean).div_(std)
        model = nn.Sequential(nn.Linear(values.shape[1],96),nn.ReLU(),nn.Linear(96,len(PROBE_CASES)*3))
        opt = torch.optim.Adam(model.parameters(),lr=.003)
        for epoch in range(10):
            for ids in torch.randperm(len(y)).split(1024):
                loss = nn.functional.cross_entropy(model(values[ids]),y[ids])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite probe loss")
        print(dataset,name,loss.item(),flush=True)
        probes.append((model.eval().requires_grad_(False),mean,std))
        torch.save(dict(weights=model.state_dict(),mean=mean,std=std),
                   OUT/f"{dataset}_probe_{name}.pt")
        del values
    del features,y
    scores,labels,groups = [],[],[]
    for pair,y,g in probe_batches(dataset,"test",encoder,device,method=="siamese"):
        scores.append(torch.stack([model((pair[:,j].half().float()-mean)/std)
                                  for j,(model,mean,std) in enumerate(probes)],1))
        labels.append(y)
        groups.append(g)
    if any(not torch.equal(before[k],v.cpu()) for k,v in encoder.state_dict().items()):
        raise ValueError("Encoder changed during probe")
    logits = torch.cat(scores)
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid probe scores")
    y,groups = torch.cat(labels).numpy(),np.concatenate(groups)
    prefix = dataset+"_probe"
    if method=="face":
        report = {}
        for arch,source in (("siamese","probe"),("split","split_probe")):
            with np.load(OUT/f"{dataset}_{source}.npz") as control:
                if any(not np.array_equal(control[k],v) for k,v in
                       (("labels",y),("groups",groups),("cases",PROBE_CASES))):
                    raise ValueError("Different full-face probe trials")
                scores_ref = control["logits"]
                for j,name in enumerate(names):
                    if "_"+arch+"_" not in name:
                        continue
                    index = 2 if name.endswith("environment") else 1
                    pair = np.stack([scores_ref[:,index],logits[:,j].numpy()],1)
                    report[name] = probe_report(pair,y,groups,PROBE_CASES,("control",name))
                    print(name,report[name]["original_types"],flush=True)
        np.savez(OUT/f"{dataset}_face_probe.npz",logits=logits.numpy(),labels=y,groups=groups,
                 cases=PROBE_CASES,names=names)
        (OUT/f"{dataset}_face_probe.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        return
    if method!="siamese":
        with np.load(OUT/f"{prefix}.npz") as control:
            if any(not np.array_equal(control[k],v) for k,v in
                   (("labels",y),("groups",groups),("cases",PROBE_CASES))):
                raise ValueError("Different trials in paired probes")
            reference = torch.from_numpy(control["logits"][:,1:])
        prefix = dataset+"_"+method+"_probe"
        paired = torch.cat([reference,logits[:,:1]],dim=1)
        result = probe_report(paired.numpy(),y,groups,PROBE_CASES,("siamese",method))
        if method=="split":
            result["branch_comparison"] = probe_report(logits.numpy(),y,groups,PROBE_CASES,names)
            logits = torch.cat([reference,logits],dim=1)
        else:
            logits = paired
        (OUT/f"{prefix}.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        print(result["original_types"],result["severity"],flush=True)
    np.savez(OUT/f"{prefix}.npz",logits=logits.numpy(),labels=y,groups=groups,cases=PROBE_CASES)
    print(dataset,len(logits),"test trials",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","train","examples","train-latent","train-pure",
        "evaluate-latent","evaluate-motion","evaluate-pixels","compare-motion","motion-pure",
        "evaluate-pure","compare-pure","train-siamese","evaluate-siamese","motion-siamese",
        "compare-siamese","conditions","probe","score-probe","train-adversarial",
        "evaluate-adversarial","motion-adversarial","probe-adversarial","train-dro",
        "evaluate-dro","motion-dro","conditions-dro","train-split","evaluate-split",
        "motion-split","conditions-split","probe-split","train-face","train-focused",
        "motion-face","evaluate-face","probe-face","consistency"))
    parser.add_argument("--dataset",choices=("lapa","vw","both"),default="both")
    parser.add_argument("--device",choices=("cpu","dml"),default="cpu")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    for dataset in (("lapa","vw") if args.dataset=="both" else (args.dataset,)):
        if args.action=="prepare":
            prepare(dataset)
        elif args.action=="consistency":
            face_consistency(dataset,device_for(args.device))
        elif args.action.startswith("probe"):
            run_probe(dataset,device_for(args.device),method=args.action.partition("-")[2] or "siamese")
        elif args.action=="score-probe":
            with np.load(OUT/f"{dataset}_probe.npz") as trial:
                result = probe_report(**trial)
            (OUT/f"{dataset}_probe.json").write_text(json.dumps(result,indent=2,allow_nan=False))
            for name in ("original_types","type","severity","known_type_severity","joint"):
                print(dataset,name,result[name])
        elif args.action.startswith("train-"):
            train_latent(dataset,device_for(args.device),method=args.action.split("-")[1])
        elif args.action=="evaluate-face":
            face_matching(dataset,device_for(args.device))
        elif args.action.startswith("evaluate-") and args.action not in ("evaluate-motion","evaluate-pixels"):
            name = args.action.split("-")[1]
            evaluate_latent(dataset,device_for(args.device),None if name=="latent" else name)
        elif args.action=="evaluate-motion":
            evaluate_motion(dataset,device_for(args.device))
        elif args.action=="evaluate-pixels":
            evaluate_motion(dataset,torch.device("cpu"),"pixels")
        elif args.action.startswith("motion-"):
            evaluate_motion(dataset,device_for(args.device),args.action.split("-")[1])
        elif args.action.startswith("conditions"):
            evaluate_conditions(dataset,device_for(args.device),method=args.action.partition("-")[2])
        elif args.action=="compare-siamese":
            with (np.load(OUT/f"{dataset}_motion.npz") as a,np.load(OUT/f"{dataset}_pixels.npz") as b,
                  np.load(OUT/f"{dataset}_pure.npz") as c,np.load(OUT/f"{dataset}_siamese.npz") as d):
                summary = compare_motion(a,b,c,d)
            with (np.load(OUT/f"{dataset}_latent_checks.npz") as a,
                  np.load(OUT/f"{dataset}_pure_checks.npz") as b,
                  np.load(OUT/f"{dataset}_siamese_checks.npz") as c):
                summary["distance_ratios"] = separation_ratios(a,b,c)
                summary["retrieval"] = {name:group_profile(run[name+"_retrieval"],run["groups"])
                    for name,run in (("latent",a),("pure",b),("siamese",c))}
            (OUT/f"{dataset}_siamese_comparison.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
        elif args.action in ("compare-motion","compare-pure"):
            pure = args.action=="compare-pure"
            with np.load(OUT/f"{dataset}_motion.npz") as a,np.load(OUT/f"{dataset}_pixels.npz") as b:
                if pure:
                    with np.load(OUT/f"{dataset}_pure.npz") as c:
                        summary = compare_motion(a,b,c)
                else:
                    summary = compare_motion(a,b)
            label = "pure_comparison" if pure else "comparison"
            if pure:
                with np.load(OUT/f"{dataset}_latent_checks.npz") as first, np.load(OUT/f"{dataset}_pure_checks.npz") as last:
                    summary["distance_ratios"] = separation_ratios(first,last)
            (OUT/f"{dataset}_{label}.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
        elif args.action=="train":
            train_position(dataset,device_for(args.device))
        else:
            position_examples(dataset)


if __name__=="__main__":
    main()
