"""Local aligned crop preparation, split checks and camera perturbations."""
import hashlib
import io
from pathlib import Path
import zipfile

import cv2
import numpy as np
import torch
from torch.nn import functional as F

BASE = Path("artifacts/full")
OUT = BASE / "ocular"
CACHE = Path("artifacts/position")
ROOT = Path("data/LaPa/LaPa")
VW = Path("data/300VW_Dataset_2015_12_14")
CASES = ("clean","gaussian","sensor","dim","shadow","motion","webcam")


def files(dataset, split):
    if dataset not in ("lapa", "vw") or split not in ("train", "val", "test"):
        raise ValueError((dataset,split))
    folder = CACHE/dataset if (CACHE/dataset/"ready").exists() else BASE/dataset
    if dataset=="lapa":
        paths = sorted(folder.glob(split+"_*.npz"))
    else:
        test = categories()
        paths = [p for p in sorted(folder.glob("*.npz")) if (p.stem in test)==(split=="test")]
        if len(paths)!=(50 if split=="train" else 64):
            raise ValueError("Incomplete video cache")
    if not paths:
        raise FileNotFoundError(f"Prepare {dataset} before loading {split}")
    return paths


def native_bands(path):
    if path.parent.parent==CACHE:
        with np.load(path) as z:
            return z["band"]
    with np.load(BASE/"native128"/path.parent.name/path.name) as z:
        return np.stack([band(im) for im in z["image"]])


def read(path):
    with np.load(path) as z:
        return torch.from_numpy(z["image"])


def eligible_indices(path):
    dataset = path.parent.name
    if path.parent.parent==CACHE:
        with np.load(CACHE/dataset/"eligible"/path.name) as z:
            return np.flatnonzero(z["eligible"])
    with np.load(BASE/(dataset+"_test")/path.name) as z:
        return np.flatnonzero(z["eligible"])


def band(im):
    return cv2.cvtColor(im[20:76,16:112],cv2.COLOR_BGR2GRAY)


def categories():
    cats={}
    for line in (VW/"ReadMe.txt").read_text().splitlines():
        if line.startswith("Category "):
            for key in line.split(":")[1].strip().split(", "):
                cats[key]=int(line.split()[1])
    return cats


def aligned(im,xy):
    # Source annotations determine only the bounding box, never a training target.
    extent = np.ptp(xy,axis=0).max()
    if extent<=0 or not np.isfinite(xy).all():
        raise ValueError("Invalid crop")
    scale = 64/(1.5*extent)
    center = (xy.max(0)+xy.min(0))/2
    matrix = np.column_stack([np.eye(2)*scale,31.5-center*scale])
    low = cv2.warpAffine(im,matrix,(64,64))
    twice = matrix*2
    twice[:,2] += .5
    return low,band(cv2.warpAffine(im,twice,(128,128))),matrix


def prepare_lapa(folder):
    splits = ("train","val","test")
    paths = {s:sorted((ROOT/s/"images").glob("*.jpg")) for s in splits}
    if not all(paths.values()):
        raise FileNotFoundError(ROOT)
    hashes = {p:hashlib.sha256(p.read_bytes()).hexdigest() for s in splits for p in paths[s]}
    sets = [set(hashes[p] for p in paths[s]) for s in splits]
    banned = (sets[0]&sets[1]) | (sets[1]&sets[2]) | (sets[0]&sets[2])
    seen = set()
    for split,images in paths.items():
        for i in range(0,len(images),512):
            rows = []
            for p in images[i:i+512]:
                if hashes[p] in banned:
                    continue
                xy = np.loadtxt(p.parent.parent/"landmarks"/(p.stem+".txt"),skiprows=1)
                if xy.shape!=(106,2):
                    raise ValueError("Missing face annotation")
                im = cv2.imread(str(p),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                low,detail,m = aligned(im,xy)
                uid = hashes[p],(xy*m[0,0]+m[:,2]).astype("float32").tobytes()
                if uid in seen:
                    continue
                seen.add(uid)
                group = hashlib.sha256(p.stem.rsplit("_",1)[0].encode()).hexdigest()
                rows.append((low,detail,group,xy*m[0,0]+m[:,2]))
            if rows:
                images64,bands,groups,coords = zip(*rows)
                np.savez(folder/f"{split}_{i:05d}.npz",image=images64,band=bands,group=groups,xy=coords)


def prepare_video(folder):
    from scipy.io import loadmat
    with zipfile.ZipFile(VW/"extra.zip") as extra:
        for clip in sorted(p for p in VW.iterdir() if p.is_dir()):
            cap = cv2.VideoCapture(str(clip/"vid.avi"),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not count or len(list((clip/"annot").glob("*.pts")))!=count:
                raise ValueError("Frame and crop counts differ")
            images = np.empty((count,64,64,3),np.uint8)
            bands = np.empty((count,56,96),np.uint8)
            keep = np.ones(count,bool)
            key = clip.name+".mat"
            if key in extra.namelist():
                excluded = loadmat(io.BytesIO(extra.read(key)))["error"].flatten().astype(int)
                if np.any((excluded<1)|(excluded>count)):
                    raise ValueError("Bad exclusion index")
                keep[excluded-1] = False
            coords = np.empty((count,68,2),dtype=np.float32)
            try:
                for i in range(count):
                    ok,im = cap.read()
                    if not ok:
                        raise ValueError("Video decoding failed")
                    pts = (clip/"annot"/f"{i+1:06d}.pts").read_bytes()
                    xy = np.fromstring(pts.split(b"{")[1].split(b"}")[0],sep=" ").reshape(68,2)
                    images[i],bands[i],m = aligned(im,xy)
                    coords[i] = xy*m[0,0]+m[:,2]
            finally:
                cap.release()
            np.savez(folder/(clip.name+".npz"),image=images,band=bands,eligible=keep,xy=coords)


def signatures(images):
    # Fixed descriptors. No labels or fitted normalization statistics.
    y=torch.from_numpy(images).float().mean(-1)[:,None]
    thumb=F.avg_pool2d(y,8).flatten(1)
    return F.normalize(thumb-thumb.mean(1,keepdim=True),dim=1),F.avg_pool2d(y,2).byte().flatten(1)


def collect(paths):
    groups=[]
    exact=[]
    small=[]
    large=[]
    for p in paths:
        with np.load(p) as z:
            im=z["image"]
            groups.extend(z["group"].tolist() if "group" in z else ["vw"+p.stem]*len(im))
        exact.extend(hashlib.sha256(x).digest() for x in im)
        a,b=signatures(im)
        small.append(a)
        large.append(b)
    return groups,exact,torch.cat(small),torch.cat(large)


def prepare(dataset):
    folder = CACHE/dataset
    folder.mkdir(parents=True,exist_ok=False)
    (folder/"eligible").mkdir()
    if dataset=="lapa":
        prepare_lapa(folder)
        splits = [sorted(folder.glob(s+"_*.npz")) for s in ("train","val","test")]
    else:
        prepare_video(folder)
        test = categories()
        paths = sorted(folder.glob("*.npz"))
        splits = [[p for p in paths if (p.stem in test)==held] for held in (False,True)]
    seen,hashes,thumb,fine = collect(splits[0])
    seen,hashes = set(seen),set(hashes)
    for paths in splits[1:]:
        groups,h,t,f=collect(paths)
        group_conflict=set(groups)&seen
        exact={k for k,v in zip(groups,h) if v in hashes}
        near=set()
        # Screen all queries against training. Confirm nearest low-res match at 32 px.
        for i in range(0,len(t),256):
            q=t[i:i+256]
            sim,idx=(q@thumb.T).max(1)
            keep=sim>.995
            a=f[i:i+256][keep].float()
            b=fine[idx[keep]].float()
            corr=F.cosine_similarity(a-a.mean(1,keepdim=True),b-b.mean(1,keepdim=True))
            for j in keep.nonzero().flatten()[corr>.995].tolist():
                near.add(groups[i+j])
        banned=group_conflict|exact|near
        eligible=np.array([key not in banned for key in groups])
        offset = 0
        for path in paths:
            with np.load(path) as z:
                n = len(z["image"])
                keep = eligible[offset:offset+n].copy()
                if "eligible" in z:
                    keep &= z["eligible"]
            np.savez(folder/"eligible"/path.name,eligible=keep)
            offset += n
        if paths!=splits[-1]:
            seen.update(groups)
            hashes.update(h)
            thumb = torch.cat([thumb,t])
            fine = torch.cat([fine,f])
    (folder/"ready").touch()


def quantize(x):
    return (x.clamp(0,1)*255).round()/255


def corrupt(x,case,g,training=False,level=None):
    """Synthetic camera approximations. Exposure and photon counts are simulation parameters."""
    def draw(lo,hi,fixed):
        return lo+(hi-lo)*torch.rand((len(x),1,1,1),generator=g) if training else fixed
    def setting(default,values):
        return default if level is None else values[level]
    def noise():
        return torch.randn(x.shape,generator=g)
    if case=="clean":
        return x
    if case=="gaussian":
        return quantize(x+noise()*draw(5,27,setting(20,(7,16,27)))/255)
    if case=="motion":
        width = setting(7,(3,5,7))
        return quantize(F.avg_pool2d(x,(1,width),1,(0,width//2),count_include_pad=False))
    if case=="jpeg":
        return jpeg(x,setting(30,(75,40,15)))
    if case not in ("sensor","dim","shadow","webcam"):
        raise ValueError(case)
    signal=x.pow(2.2)
    if case=="webcam":
        width = setting(5,(3,5,7))
        signal=F.avg_pool2d(signal,(1,width),1,(0,width//2),count_include_pad=False)
    if case in ("dim","webcam"):
        signal=signal*draw(.06,.55,setting(.12,(.5,.22,.08)))
    if case=="shadow":
        ramp=torch.linspace(0,1,x.shape[-1])
        low=draw(.04,.35,setting(.08,(.35,.16,.04)))
        signal=signal*(low+(1-low)*ramp)
    sensor_level = level if case in ("sensor","webcam") else None
    photons=draw(80,450,160 if sensor_level is None else (400,160,80)[sensor_level])
    read=draw(1,3,2 if sensor_level is None else (1,2,3)[sensor_level])
    noisy=(torch.poisson(signal*photons,generator=g)+read*noise())/photons
    y=quantize(noisy.clamp(0,1).pow(1/2.2))
    if case!="webcam":
        return y
    return jpeg(y,30 if training else setting(20,(60,30,15)))


def jpeg(y,quality):
    frames=[]
    for a in (y.permute(0,2,3,1)*255).round().byte().numpy():
        ok,b=cv2.imencode(".jpg",a,[cv2.IMWRITE_JPEG_QUALITY,quality])
        if not ok:
            raise ValueError("JPEG encode failed")
        frames.append(cv2.imdecode(b,cv2.IMREAD_COLOR))
    return torch.from_numpy(np.stack(frames)).permute(0,3,1,2).float()/255


def batch(x,g):
    views=[]
    for b in x.split(8):
        kind=int(torch.randint(len(CASES)+1,(),generator=g))
        if kind==len(CASES):
            side=int(torch.randint(20,51,(),generator=g))
            views.append(F.interpolate(F.interpolate(b,(side,side),mode="area"),(64,64),mode="bilinear",align_corners=False))
        else:
            views.append(corrupt(b,CASES[kind],g,True))
    return torch.cat(views)


CHALLENGES = CASES[1:] + ("resolution",)
PROBE_CASES = CHALLENGES + ("jpeg",)


def probe_view(x,case,seed):
    """Randomly balance three severities within each batch, independent of content."""
    rng = torch.Generator().manual_seed(seed)
    levels = torch.randperm(3,generator=rng)[torch.randperm(len(x),generator=rng)%3]
    out = torch.empty_like(x)
    for level in range(3):
        ids = levels==level
        if not ids.any():
            continue
        if case=="resolution":
            side = (48,32,20)[level]
            low = F.interpolate(x[ids],(side,side),mode="area")
            out[ids] = quantize(F.interpolate(low,(64,64),mode="bilinear",align_corners=False))
        else:
            out[ids] = corrupt(x[ids],case,rng,level=level)
    return out,levels


def siamese_views(x,rng,*,labeled=False):
    """Original plus four distinct acquisition effects per source."""
    yield (x,torch.zeros(len(x),dtype=torch.long)) if labeled else x
    choices = torch.rand((len(x),len(CHALLENGES)),generator=rng).argsort(1)[:,:4]
    for column in choices.T:
        view = torch.empty_like(x)
        for j,case in enumerate(CHALLENGES):
            ids = column==j
            if not ids.any():
                continue
            if case=="resolution":
                side = int(torch.randint(20,51,(),generator=rng))
                small = F.interpolate(x[ids],(side,side),mode="area")
                view[ids] = quantize(F.interpolate(small,(64,64),mode="bilinear",align_corners=False))
            else:
                view[ids] = corrupt(x[ids],case,rng,training=True)
        yield (view,column+1) if labeled else view


def eye_mask(xy):
    """Use eye contours solely to locate two tapered patches on a 64 px crop."""
    if xy.shape[1]==106:
        eyes = torch.stack([xy[:,66:74],xy[:,75:83]],1)
    elif xy.shape[1]==68:
        eyes = xy[:,36:48].reshape(-1,2,6,2)
    else:
        raise ValueError("Unknown eye outline")
    cx,cy = eyes.mean(2).unbind(-1)
    dx = torch.arange(64)[None,None,None,:]-cx[:,:,None,None]
    dy = torch.arange(64)[None,None,:,None]-cy[:,:,None,None]
    # Flat core with a smooth transition to unchanged surroundings.
    t = (2-((dx/4)**2+(dy/2)**2).sqrt()).clamp(0,1)
    return (t*t*(3-2*t)).amax(1,keepdim=True)


def local_shift(gray,mask,dx):
    """Translate texture inside the patches with horizontal linear interpolation."""
    k = torch.arange(64)-dx[:,None,None,None]
    lo = k.floor().long()
    a = gray.gather(3,lo.clamp(0,63).expand_as(gray))
    b = gray.gather(3,(lo+1).clamp(0,63).expand_as(gray))
    return gray+mask*(a+(b-a)*(k-lo)-gray)


def camera_pair(gray,moved,level,generator):
    """Independent noise draws for two stationary and one moved observation."""
    exposure,width,sigma = ((.8,1,2),(.45,3,5),(.18,5,9))[level]
    x = torch.cat([gray,gray,moved])
    if width>1:
        x = F.avg_pool2d(x,(1,width),1,(0,width//2),count_include_pad=False)
    noise = torch.randn(x.shape,generator=generator)
    return quantize(x*exposure+noise*sigma/255).chunk(3)


def challenge(x,case,rng):
    if case=="resolution":
        small = F.interpolate(x,(24,24),mode="area")
        return quantize(F.interpolate(small,(64,64),mode="bilinear",align_corners=False))
    return corrupt(x,case,rng)


def paired_views(x,seed):
    """Two different simulated acquisition conditions for each held-out frame."""
    rng = torch.Generator().manual_seed(seed)
    count = len(CHALLENGES)
    first = torch.randperm(len(x),generator=rng)%count
    second = (first+torch.randint(1,count,(len(x),),generator=rng))%count
    for assignment in (first,second):
        out = torch.empty_like(x)
        for j,case in enumerate(CHALLENGES):
            ids = assignment==j
            if not ids.any():
                continue
            out[ids] = challenge(x[ids],case,rng)
        yield out,assignment
