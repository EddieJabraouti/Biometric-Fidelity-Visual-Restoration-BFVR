"""Ocular representation losses, reconstruction controls and paired evaluations."""
import numpy as np
import torch
from torch import nn


def spatial_code(z):
    """Keep spatial layout and remove each feature channel's offset and scale."""
    centered = z-z.mean((2,3),keepdim=True)
    return centered/(centered.square().mean((2,3),keepdim=True)+1e-4).sqrt()


def representation_loss(student,teacher,mask):
    """Match corresponding sites while keeping variation across samples at each site."""
    match = ((student-teacher.detach()).square()*(1+mask)).mean()
    return match+diversity_loss(student)


def siamese_loss(views):
    """Mean pairwise spatial MSE plus diversity across source observations."""
    k = len(views)
    if k<2:
        raise ValueError("At least two views required")
    consensus = views.mean(0)
    # Exact all-pairs mean without materializing the quadratic set of pairs.
    match = (views-consensus).square().mean()*(2*k/(k-1))
    return match+diversity_loss(consensus)


def diversity_loss(student):
    centered = student-student.mean(0,keepdim=True)
    std = (centered.square().mean(0)+1e-4).sqrt()
    variance = torch.relu(.8-std).mean()
    channels = centered.shape[1]
    flat = centered.permute(0,2,3,1).reshape(-1,channels)
    cov = (flat.T@flat)/len(flat)
    off = cov*(1-torch.eye(channels)).to(student)
    return 2*variance+.05*off.square().sum()/channels


def ocular_loss(prediction,detail,student=None,teacher=None,mask=None):
    residual = prediction-detail
    edges = ((residual[:,:,:,1:]-residual[:,:,:,:-1]).abs().mean()
             +(residual[:,:,1:,:]-residual[:,:,:-1,:]).abs().mean())
    loss = residual.abs().mean()+.5*edges
    if teacher is not None:
        distance = (student-teacher.detach()).square().mean(1,keepdim=True)
        loss = loss+.15*(distance*(1+mask)).mean()
    return loss


def grayscale_band(x):
    b,g,r = x[:,:,20:76,16:112].split(1,1)
    return .114*b+.587*g+.299*r


def position_loss(output,original,detail):
    """Native intensity and signed spatial changes at the same pixel locations."""
    eye = grayscale_band(output)
    # Matching signed differences penalizes moving an edge or reversing polarity.
    residual = eye-detail
    dx = residual[:,:,:,1:]-residual[:,:,:,:-1]
    dy = residual[:,:,1:,:]-residual[:,:,:-1,:]
    return (residual.abs().mean()+.5*(dx.abs().mean()+dy.abs().mean())
            +.5*(nn.functional.avg_pool2d(output,2)-original).abs().mean())


def mse(x,y):
    return (x-y).square().flatten(1).mean(1)


def match_candidates(a,b):
    n = len(a)
    if n<8:
        raise ValueError("Eight distinct candidate frames required")
    self_distance = mse(a,b)
    competitors = torch.stack([mse(a,b.roll(j*n//8,0)) for j in range(1,8)])
    return dict(pair=self_distance,different=competitors.mean(0),
                retrieval=(self_distance<competitors.min(0).values).float())


def latent_checks(original,a,b,shifted,sign):
    """Distances and retrieval within one file. Strict wins exclude ties."""
    n = len(a)
    # A +/-4 input-pixel translation is one feature column. Score only the interior.
    query = shifted[:,:,2:-2,3:-3]
    dx = torch.stack([mse(query,original.roll(k,3)[:,:,2:-2,3:-3]) for k in (-1,0,1)])
    expected = dx[sign+1,torch.arange(n)]
    correct = ((dx<=expected[None]).sum(0)==1).float()
    return dict(**match_candidates(a,b),
                shift=correct, clean_a=mse(original,a),clean_b=mse(original,b))


def paired_summary(a,b,groups):
    """Use equal source-group weight and paired group bootstrap difference."""
    _,idx = np.unique(groups,return_inverse=True)
    n = np.bincount(idx)
    x,y = [np.bincount(idx,weights=v)/n for v in (a,b)]
    draws = np.random.default_rng(935).choice(y-x,(2000,len(n))).mean(1)
    return dict(control=x.mean(),latent=y.mean(),change=(y-x).mean(),
                ci=np.quantile(draws,[.025,.975]).tolist(),groups=len(n),n=len(a))


def separation_ratios(previous,pure,siamese=None):
    """Bootstrap ratios of group-weighted means, preserving paired draws."""
    if any(not np.array_equal(previous[k],d[k]) for d in (pure,siamese) if d is not None
           for k in ("groups","cases")):
        raise ValueError("Different evaluation groups or noise conditions")
    _,idx = np.unique(previous["groups"],return_inverse=True)
    counts = np.bincount(idx)
    draws = np.random.default_rng(935).choice(len(counts),(2000,len(counts)))
    report,ratios = {},{}
    models = {"reconstruction":previous,"latent":previous,"pure":pure}
    if siamese is not None:
        models["siamese"] = siamese
    for name,data in models.items():
        same,other = [np.bincount(idx,weights=data[name+"_"+k])/counts for k in ("pair","different")]
        if np.any(other[draws].mean(1)<=0):
            raise ValueError("No separation between observations")
        report[name] = same.mean()/other.mean()
        ratios[name] = same[draws].mean(1)/other[draws].mean(1)
    candidate = "siamese" if siamese is not None else "pure"
    for name in models:
        if name!=candidate:
            report[candidate+"_minus_"+name] = dict(change=report[candidate]-report[name],
                ci=np.quantile(ratios[candidate]-ratios[name],[.025,.975]).tolist())
    return report


def motion_scores(base,target,opposite,stationary,repeat,moved):
    """Compare noisy differences to same-frame clean templates. Ties fail."""
    def energy(x):
        return x.square().mean(1)
    signal,reverse = target-base,opposite-base
    observed,null = moved-stationary,repeat-stationary
    right,wrong,zero = energy(observed-signal),energy(observed-reverse),energy(observed)
    false = torch.minimum(energy(null-signal),energy(null-reverse)) < energy(null)
    cosine = (signal*observed).mean(1)/(energy(signal)*zero).sqrt().clamp_min(1e-12)
    return dict(signal=energy(signal),noise=energy(stationary-base),cosine=cosine,
                direction=(right<wrong).float(),hit=((right<wrong)&(right<zero)).float(),
                false_alarm=false.float())


def group_profile(values,groups):
    """Descriptive distribution of equally weighted source means."""
    _,idx = np.unique(groups,return_inverse=True)
    means = np.bincount(idx,weights=values)/np.bincount(idx)
    return dict(mean=means.mean(),p10=np.quantile(means,.1),median=np.median(means),
                p90=np.quantile(means,.9),groups=len(means))


def compare_motion(features,pixels,pure=None,siamese=None):
    """Give equal weight to correctly signed motion and correctly rejected noise."""
    groups = features["groups"]
    if not np.array_equal(groups,pixels["groups"]):
        raise ValueError("Motion and pixel evaluations must use the same group order")
    if pure is not None and not np.array_equal(groups,pure["groups"]):
        raise ValueError("Encoder evaluations must use the same group order")
    if siamese is not None and (pure is None or not np.array_equal(groups,siamese["groups"])):
        raise ValueError("Siamese comparison requires aligned encoder evaluations")
    summary = {}
    for key in features:
        if not key.endswith("_hit"):
            continue
        prefix = key[:-4]
        def score(run):
            return .5*(run[key] + (1-run[prefix+"_false_alarm"]))
        control,latent = score(features)
        raw, = score(pixels)
        cell = {}
        for name,values in (("pixels",raw),("reconstruction",control)):
            stats = paired_summary(values,latent,groups)
            cell[name] = stats.pop("control")
            cell["latent"] = stats["latent"]
            cell["gain_over_"+name] = dict(change=stats["change"],ci=stats["ci"])
        if pure is not None:
            standalone, = score(pure)
            stats = paired_summary(latent,standalone,groups)
            cell["pure"] = stats["latent"]
            cell["pure_minus_hybrid"] = dict(change=stats["change"],ci=stats["ci"])
        if siamese is not None:
            multi, = score(siamese)
            methods = dict(reconstruction=control,hybrid=latent,pure=standalone,siamese=multi)
            cell["profiles"] = {k:group_profile(v,groups) for k,v in methods.items()}
            cell["siamese"] = cell["profiles"]["siamese"]["mean"]
            for name in ("hybrid","pure"):
                stats = paired_summary(methods[name],multi,groups)
                cell["siamese_minus_"+name] = dict(change=stats["change"],ci=stats["ci"])
        summary[prefix] = cell
    return summary
