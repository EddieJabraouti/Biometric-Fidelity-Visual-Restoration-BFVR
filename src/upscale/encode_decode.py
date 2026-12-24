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
    match_candidates, group_profile,
)
from src.preprocessing.clean_process import (
    OUT, CHALLENGES, batch, corrupt, eligible_indices, files, native_bands,
    paired_views, prepare, quantize, read, eye_mask, local_shift, camera_pair, siamese_views, challenge,
)


def device_for(name):
    if name=="dml":
        import torch_directml as dml
        print(dml.device_name(0).strip(chr(0)),flush=True)
        return dml.device(0)
    return torch.device(name)


def eye_input(x):
    b,g,r = x[:,:,10:38,8:56].split(1,1)
    return normalize_eye(.114*b+.587*g+.299*r)


def normalize_eye(gray):
    centered = gray-gray.mean((2,3),keepdim=True)
    return centered/(centered.square().mean((2,3),keepdim=True)+.0025).sqrt()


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


def train_latent(dataset,device,pure=False,siamese=False):
    paths = files(dataset,"train")
    images = torch.cat([read(p) for p in paths]).permute(0,3,1,2)
    if not (pure or siamese):
        details = torch.from_numpy(np.concatenate([native_bands(p) for p in paths]))[:,None]
    torch.manual_seed(935)
    rng = torch.Generator().manual_seed(935)
    epochs = 4 if dataset=="lapa" else 1
    initial = EyeEncoder() if pure or siamese else EyeRepresentation()
    if not siamese:
        teacher = copy.deepcopy(initial if pure else initial.encoder).to(device).requires_grad_(False).eval()
    augment = torch.Generator().manual_seed(529)
    runs = {}
    names = ("siamese",) if siamese else (("pure",) if pure else ("reconstruction","latent"))
    for name in names:
        model = copy.deepcopy(initial).to(device)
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
            if siamese:
                inputs = torch.cat([eye_input(v) for v in siamese_views(x,augment)]).to(device)
            else:
                z_target = teacher(eye_input(x).to(device))
                mask = (torch.rand(len(ids),1,7,12,generator=rng)<.125).float()
                noisy = eye_input(batch(x,rng))*(1-nn.functional.interpolate(mask,scale_factor=4))
                noisy,mask = noisy.to(device),mask.to(device)
            losses = []
            for name,(model,opt,scheduler) in runs.items():
                if siamese:
                    features = model(inputs)
                    loss = siamese_loss(features.reshape(-1,len(ids),*features.shape[1:]))
                elif pure:
                    loss = representation_loss(model(noisy),z_target,mask)
                else:
                    z,y = model(noisy)
                    loss = ocular_loss(y,target,z,z_target if name=="latent" else None,mask)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                scheduler.step()
                losses.append(loss.item())
            if not np.isfinite(losses).all():
                raise ValueError("Nonfinite training loss")
            if i%100==0:
                print(dataset,epoch,i,losses,flush=True)
            if siamese:
                continue
            with torch.no_grad():
                student = runs["pure"][0] if pure else runs["latent"][0].encoder
                for t,s in zip(teacher.parameters(),student.parameters()):
                    t.mul_(.99).add_(s,alpha=.01)
    for name,(model,_,_) in runs.items():
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},
                   OUT/f"{dataset}_{name}_eye.pt")
    if not siamese:
        torch.save({k:v.detach().cpu() for k,v in teacher.state_dict().items()},
                   OUT/f"{dataset}_{'pure_teacher' if pure else 'teacher'}_eye.pt")


def load_eyes(dataset,name,device):
    model = EyeEncoder() if name in ("pure","siamese") else EyeRepresentation()
    state = torch.load(OUT/f"{dataset}_{name}_eye.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def evaluate_latent(dataset,device,standalone=None):
    models = ({standalone:load_eyes(dataset,standalone,device)} if standalone else
              {k:load_eyes(dataset,k,device).encoder for k in ("reconstruction","latent")})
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
    if standalone:
        with np.load(OUT/f"{dataset}_latent_checks.npz") as previous:
            if any(not np.array_equal(data[k],previous[k]) for k in ("groups","cases")):
                raise ValueError("Different evaluation groups or noise conditions")
            data.update({k:previous[k] for k in previous if k.startswith("latent_")})
    names = ("latent",standalone) if standalone else ("reconstruction","latent")
    def summarize(a,b,g):
        stats = paired_summary(a,b,g)
        if standalone:
            stats[standalone] = stats.pop("latent")
            stats["hybrid"] = stats.pop("control")
        return stats
    report = {}
    for k in ("pair","different","retrieval","shift"):
        report[k] = summarize(*(data[name+"_"+k] for name in names),groups)
        print(k,report[k],flush=True)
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
    if mode in ("pure","siamese"):
        models = [load_eyes(dataset,mode,device)]
    elif mode=="pixels":
        models = [nn.Identity()]
    else:
        models = [load_eyes(dataset,k,device).encoder for k in ("reconstruction","latent")]
    prefix = dataset+"_"+mode
    rng = torch.Generator().manual_seed(507)
    rows,groups = {},[]
    def encode(x):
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
                    for k in scores[0]:
                        key = f"{size}_{label}_{k}"
                        rows.setdefault(key,[]).append(torch.stack([s[k] for s in scores]).numpy())
        if i%5==0:
            print(dataset,i,flush=True)
    data = {k:np.concatenate(v,1) for k,v in rows.items()}
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Nonfinite motion results")
    np.savez(OUT/f"{prefix}.npz",groups=groups,**data)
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
def evaluate_conditions(dataset,device):
    """Same source, distractors and unperturbed gallery for all acquisition effects."""
    torch.set_num_threads(2)
    models = {k:load_eyes(dataset,k,device) for k in ("pure","siamese")}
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
        if i%5==0:
            print(dataset,i,flush=True)
    data = {k:np.concatenate(v) for k,v in rows.items()}
    report = {}
    for case in CHALLENGES:
        scores = {k:data[k+"_"+case] for k in models}
        cell = {k:group_profile(v,groups) for k,v in scores.items()}
        for k in ("pure","hybrid"):
            stats = paired_summary(scores[k],scores["siamese"],groups)
            cell["siamese_minus_"+k] = dict(change=stats["change"],ci=stats["ci"])
        report[case] = cell
        print(case,{k:round(cell[k]["mean"],4) for k in models})
    for k in models:
        passed = np.stack([data[k+"_"+case] for case in CHALLENGES]).min(0)
        report.setdefault("passed_all",{})[k] = group_profile(passed,groups)
    np.savez(OUT/f"{dataset}_conditions.npz",groups=groups,**data)
    (OUT/f"{dataset}_conditions.json").write_text(json.dumps(report,indent=2,allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","train","examples","train-latent","train-pure",
        "evaluate-latent","evaluate-motion","evaluate-pixels","compare-motion","motion-pure",
        "evaluate-pure","compare-pure","train-siamese","evaluate-siamese","motion-siamese",
        "compare-siamese","conditions"))
    parser.add_argument("--dataset",choices=("lapa","vw","both"),default="both")
    parser.add_argument("--device",choices=("cpu","dml"),default="cpu")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    for dataset in (("lapa","vw") if args.dataset=="both" else (args.dataset,)):
        if args.action=="prepare":
            prepare(dataset)
        elif args.action in ("train-latent","train-pure","train-siamese"):
            train_latent(dataset,device_for(args.device),pure=args.action=="train-pure",
                         siamese=args.action=="train-siamese")
        elif args.action in ("evaluate-latent","evaluate-pure","evaluate-siamese"):
            name = args.action.split("-")[1]
            evaluate_latent(dataset,device_for(args.device),None if name=="latent" else name)
        elif args.action=="evaluate-motion":
            evaluate_motion(dataset,device_for(args.device))
        elif args.action=="evaluate-pixels":
            evaluate_motion(dataset,torch.device("cpu"),"pixels")
        elif args.action in ("motion-pure","motion-siamese"):
            evaluate_motion(dataset,device_for(args.device),args.action.split("-")[1])
        elif args.action=="conditions":
            evaluate_conditions(dataset,device_for(args.device))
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
