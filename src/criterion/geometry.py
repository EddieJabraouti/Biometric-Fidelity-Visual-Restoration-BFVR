"""How much eye movement does an encoder give up in order to ignore frame corruption?

Every change starts from the same clean frame and is the RMS difference of the eye features.
  noise     only the frame is corrupted
  shift     only the eye patches move
  ratio     shift / noise; above 1 a real eye shift outweighs the corruption
  matching  eye movement, in pixels, that changes the encoding as much as the corruption does
  cost      percent of shift response lost per percent of noise response lost, against Siamese;
            above 1 the encoder discards eye movement faster than it discards noise
No classifier is trained.
"""
import argparse
import json

import numpy as np
import torch

from src.preprocessing.clean_process import CHALLENGES, challenge, eligible_indices, eye_mask, files
from src.upscale.encode_decode import device_for
from src.upscale.predict_clean import ARMS, DEST, Readouts, gray_face, ratio_summary, shift_eyes

AXES = ("horizontal","vertical")
SIZES = (.25,.5,1,2,3,4)
TRAINED = tuple(f"{a}{s}" for a in AXES for s in (1,2))     # The geometry loss sees only these.
UNSEEN = tuple(f"{a}{s:g}" for a in AXES for s in (.25,.5,3,4))+("diagonal1",)


def change(a,b):
    return (a-b).square().mean(1).sqrt()


def shifted_views(gray,mask,rng):
    """Eye shifts as pairs whose difference is the movement; None stands for the clean frame.

    Subpixel moves compare opposite half shifts, so both sides have equal interpolation blur."""
    def sign():
        return torch.randint(0,2,(len(gray),),generator=rng)*2.-1
    out = {}
    for axis in AXES:
        for size in SIZES:
            s = sign()*size
            if size<1:
                out[f"{axis}{size:g}"] = shift_eyes(gray,mask,s/2,axis),shift_eyes(gray,mask,-s/2,axis)
            else:
                out[f"{axis}{size:g}"] = shift_eyes(gray,mask,s,axis),None
    out["diagonal1"] = shift_eyes(shift_eyes(gray,mask,sign(),"horizontal"),mask,sign(),"vertical"),None
    return out


def scored_frames(dataset,split,path,stride):
    if split=="test":
        return eligible_indices(path)[::stride]
    seen = set()                      # Validation frames whose source also appears in training are dropped.
    for p in files(dataset,"train"):
        with np.load(p) as c:
            seen.update(c["group"].tolist())
    with np.load(path) as c:
        return np.flatnonzero([g not in seen for g in c["group"].tolist()])[::stride]


def measure(dataset,device,seed,arms,split="test",stride=1):
    readouts = Readouts(dataset,device,arms,seed)
    signs = torch.Generator().manual_seed(811)
    rows = {}
    def add(key,v):
        rows.setdefault(key,[]).append(np.asarray(v))
    for i,path in enumerate(files(dataset,split)):
        ids = scored_frames(dataset,split,path,stride)
        with np.load(path) as c:
            images = torch.from_numpy(c["image"][ids]).permute(0,3,1,2).float()/255
            outline = torch.from_numpy(c["xy"][ids]).float()          # Only locates the eye patches.
            add("groups",c["group"][ids] if dataset=="lapa" else np.repeat(path.stem,len(ids)))
        noise = [torch.Generator().manual_seed(27000+10*i+j) for j in range(len(CHALLENGES))]
        whole = {}
        for x,xy in zip(images.split(256),outline.split(256)):
            gray,mask = gray_face(x),eye_mask(xy)
            clean = readouts(gray)
            for k,z in clean.items():
                whole.setdefault(k,[]).append(z)
            views = {"noise_"+c:(gray_face(challenge(x,c,rng)),None) for c,rng in zip(CHALLENGES,noise)}
            views.update({"shift_"+k:v for k,v in shifted_views(gray,mask,signs).items()})
            for name,(a,b) in views.items():
                za,zb = readouts(a),clean if b is None else readouts(b)
                for k in clean:
                    add(f"{k}/{name}",change(za[k],zb[k]))
        for k,z in whole.items():
            z = torch.cat(z)
            add(k+"/different",torch.stack([change(z,z.roll(j*len(z)//8,0)) for j in range(1,8)]).mean(0))
    data = {k:np.concatenate(v) for k,v in rows.items()}
    if not all(np.isfinite(v).all() for k,v in data.items() if k!="groups"):
        raise ValueError("Nonfinite geometry scores")
    path = DEST/f"{dataset}_{split}_geometry_{seed}.npz"
    if path.exists():
        old = dict(np.load(path))
        if any(not np.array_equal(old[k],v) for k,v in data.items() if k=="groups" or k.startswith("pixels/")):
            raise ValueError("Saved scores come from different frames")
        data = {**old,**data}
    np.savez(path,**data)
    print(dataset,split,seed,len(data["groups"]),"frames",flush=True)


def matching_shift(noise,curve):
    """Pixels of eye movement whose response equals the noise response; infinite beyond the largest."""
    sizes,response = np.array([0,*SIZES]),np.maximum.accumulate([0,*curve])
    return float(np.interp(noise,response,sizes)) if noise<=response[-1] else float("inf")


def report(dataset,seeds,split="test",reference="siamese",name="report"):
    """Seed-averaged measures of every arm scored for all seeds, with group-bootstrap intervals."""
    runs = [dict(np.load(DEST/f"{dataset}_{split}_geometry_{s}.npz")) for s in seeds]
    groups = runs[0].pop("groups")
    if any(not np.array_equal(groups,r.pop("groups")) for r in runs[1:]):
        raise ValueError("Different frames across seeds")
    _,idx = np.unique(groups,return_inverse=True)
    count = np.bincount(idx)
    def mean(run,*keys):
        return float(np.mean([(np.bincount(idx,weights=run[k].astype(float))/count).mean() for k in keys]))
    def pair(run,arm,shifts,cases):
        return [np.mean([run[f"{arm}/{kind}_{n}"].astype(float) for n in names],0)
                for kind,names in (("shift",shifts),("noise",cases))]
    shared = set.intersection(*(set(r) for r in runs))
    average = {k:np.mean([r[k].astype(float) for r in runs],0) for k in shared}
    ranges = dict(trained=TRAINED,unseen=UNSEEN,**{k:(k,) for k in TRAINED+UNSEEN})
    out = {}
    for arm in sorted({k.split("/")[0] for k in shared}):
        cell = out[arm] = dict(ratio={},matching={})
        # Dividing by the distance between frames removes any overall change of feature scale.
        scale,base = mean(average,arm+"/different"),mean(average,reference+"/different")
        cell["noise"] = mean(average,*[f"{arm}/noise_{c}" for c in CHALLENGES])/scale
        for label in ("trained","unseen"):
            keys = [f"{{}}/shift_{s}" for s in ranges[label]]
            cell["shift_"+label] = mean(average,*[k.format(arm) for k in keys])/scale
            lost = np.log(cell["shift_"+label]*base/mean(average,*[k.format(reference) for k in keys]))
            quieter = np.log(cell["noise"]*base/mean(average,*[f"{reference}/noise_{c}" for c in CHALLENGES]))
            cell["cost_"+label] = float(lost/quieter) if quieter<-.02 else None
        curve = [mean(average,*[f"{arm}/shift_{a}{s:g}" for a in AXES]) for s in SIZES]
        cell["response"] = {f"{s:g}":v/scale for s,v in zip(SIZES,curve)}
        for case in (*CHALLENGES,"all"):
            cases = CHALLENGES if case=="all" else (case,)
            cell["matching"][case] = matching_shift(mean(average,*[f"{arm}/noise_{c}" for c in cases]),curve)
            for label,shifts in ranges.items():
                if case!="all" and label not in ("trained","unseen"):
                    continue
                s = ratio_summary(pair(average,arm,shifts,cases),pair(average,reference,shifts,cases),groups)
                cell["ratio"].setdefault(label,{})[case] = dict(
                    value=float(s["candidate"]),change=float(s["change"]),ci=s["ci"],
                    seeds=[mean(r,*[f"{arm}/shift_{k}" for k in shifts])/mean(r,*[f"{arm}/noise_{c}" for c in cases])
                           for r in runs])
    (DEST/f"{dataset}_{split}_geometry_{name}.json").write_text(
        json.dumps(dict(seeds=list(seeds),reference=reference,arms=out),indent=1))
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action",choices=("measure","report"))
    parser.add_argument("--dataset",choices=("lapa","vw"),default="lapa")
    parser.add_argument("--split",choices=("val","test"),default="test")
    parser.add_argument("--device",choices=("cpu","dml"),default="cpu")
    parser.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    parser.add_argument("--arms",nargs="+",choices=tuple(ARMS),default=["siamese","jepa_face","siamese_jepa"])
    parser.add_argument("--stride",type=int,default=1,help="score every nth frame")
    parser.add_argument("--threads",type=int,default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.action=="report":
        report(args.dataset,args.seeds,args.split)
    else:
        for seed in args.seeds:
            measure(args.dataset,device_for(args.device),seed,args.arms,args.split,args.stride)
