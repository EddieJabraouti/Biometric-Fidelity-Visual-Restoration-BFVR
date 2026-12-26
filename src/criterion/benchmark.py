"""Ocular representation losses, reconstruction controls and paired evaluations."""
import numpy as np
import torch
from torch import nn


def spatial_code(z):
    """Keep spatial layout and remove each feature channel's offset and scale."""
    centered = z-z.mean((2,3),keepdim=True)
    return centered/(centered.square().mean((2,3),keepdim=True)+1e-4).sqrt()


def probe_features(z):
    """Identical spatial readout for 16-channel codes and rearranged input pixels."""
    if z.shape[1:]==(1,28,48):
        z = nn.functional.pixel_unshuffle(z,4)
    if z.shape[1:] not in ((16,7,12),(16,16,16)):
        raise ValueError("Expected eye band or spatial code")
    flat = z.flatten(2)
    gram = torch.bmm(flat,flat.transpose(1,2))/flat.shape[2]
    dx = (z[:,:,:,1:]-z[:,:,:,:-1]).abs().mean((2,3))
    dy = (z[:,:,1:,:]-z[:,:,:-1,:]).abs().mean((2,3))
    return torch.cat([gram.flatten(1),dx,dy,z[:,:,:,:z.shape[-1]//2].mean((2,3)),flat.abs().mean(2)],1)


def representation_loss(student,teacher,mask):
    """Match corresponding sites while keeping variation across samples at each site."""
    match = ((student-teacher.detach()).square()*(1+mask)).mean()
    return match+diversity_loss(student)


def reverse_gradient(x,strength):
    """Identity in the forward pass, negative scaled gradient in the backward pass."""
    return x.detach()+(x.detach()-x)*strength


def view_dependence(ocular,environment,batch_size):
    """Penalize shared responses to conditions, removing each source's mean first."""
    def changes(x):
        v = x.reshape(-1,batch_size,x.shape[-1])
        residual = (v-v.mean(0,keepdim=True)).flatten(0,1)
        return residual/(x.var(0,unbiased=False)+1e-4).sqrt()
    a,b = changes(ocular),changes(environment)
    return ((a.T@b)/len(a)).square().mean()


def siamese_loss(views,variance=2.,covariance=.05):
    """Mean pairwise spatial MSE plus diversity across source observations."""
    k = len(views)
    if k<2:
        raise ValueError("At least two views required")
    consensus = views.mean(0)
    # Exact all-pairs mean without materializing the quadratic set of pairs.
    match = (views-consensus).square().mean()*(2*k/(k-1))
    return match+diversity_loss(consensus,variance,covariance)


def group_dro_loss(views,labels,log_weights,step=.05):
    """Assign each pair to its degradation, splitting pairs of degradations equally."""
    k,b = views.shape[:2]
    center = views.mean(0)
    energy = (views-center).square().reshape(k,b,-1).mean(2)
    # Sum of distances from view i to all views = k*energy[i] + sum(energy).
    clean = (views[1:]-views[:1]).square().reshape(k-1,b,-1).mean(2)
    risks = (energy[1:]+(energy.sum(0)+clean)/k).flatten().cpu()
    membership = nn.functional.one_hot(labels.reshape(k,b)[1:].flatten()-1,len(log_weights)).float()
    counts = membership.sum(0)
    means = (risks@membership)/counts.clamp_min(1)
    present = counts>0
    with torch.no_grad():
        log_weights.add_(means.detach(),alpha=step)
        log_weights.sub_(log_weights.logsumexp(0))
    weights = log_weights.masked_fill(~present,-torch.inf).softmax(0)
    return (weights*means).sum()+diversity_loss(center).cpu()


def diversity_loss(student,variance_weight=2.,covariance_weight=.05):
    centered = student-student.mean(0,keepdim=True)
    std = (centered.square().mean(0)+1e-4).sqrt()
    variance = torch.relu(.8-std).mean()
    channels = centered.shape[1]
    flat = centered.permute(0,2,3,1).reshape(-1,channels)
    cov = (flat.T@flat)/len(flat)
    off = cov*(1-torch.eye(channels)).to(student)
    return variance_weight*variance+covariance_weight*off.square().sum()/channels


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


def within_frame_distances(features):
    """All distinct view pairs per frame, without expanding pairs of feature grids."""
    n,k = features.shape[:2]
    flat = features.reshape(n,k,-1)
    centered = flat-flat.mean(1,keepdim=True)
    gram = torch.bmm(centered,centered.transpose(1,2))/flat.shape[-1]
    norm = gram.diagonal(dim1=1,dim2=2)
    i,j = torch.triu_indices(k,k,offset=1)
    return (norm[:,i]+norm[:,j]-2*gram[:,i,j]).clamp_min(0)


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


def worst_condition(data,groups,cases,candidate="dro"):
    """Re-select the hardest effect in every paired source bootstrap draw."""
    _,idx = np.unique(groups,return_inverse=True)
    counts = np.bincount(idx)
    draws = np.random.default_rng(935).choice(len(counts),(2000,len(counts)))
    report,estimates = {},{}
    for name in ("siamese",candidate):
        ratios,matching,ratio_draws,match_draws = [],[],[],[]
        for case in cases:
            accuracy,same,other = [np.bincount(idx,weights=data[name+"_"+case+suffix])/counts
                                   for suffix in ("","_pair","_different")]
            if other.mean()<=0:
                raise ValueError("No separation between frames")
            ratios.append(same.mean()/other.mean())
            matching.append(accuracy.mean())
            ratio_draws.append(same[draws].mean(1)/other[draws].mean(1))
            match_draws.append(accuracy[draws].mean(1))
        report[name] = dict(max_distance=max(ratios),distance_case=cases[np.argmax(ratios)],
                            min_matching=min(matching),matching_case=cases[np.argmin(matching)])
        estimates[name] = np.stack([np.max(ratio_draws,axis=0),np.min(match_draws,axis=0)])
    delta = estimates[candidate]-estimates["siamese"]
    for key,samples in zip(("max_distance","min_matching"),delta):
        report[key+"_change_ci"] = np.quantile(samples,[.025,.975]).tolist()
    return report


def paired_motion_report(control,candidate,method="adversarial",baseline="siamese"):
    """Compare motion scores and both types of error on corresponding source groups."""
    groups = control["groups"]
    if not np.array_equal(groups,candidate["groups"]):
        raise ValueError("Mismatched movement evaluation groups")
    report = {}
    for key in control:
        if not key.endswith("_hit"):
            continue
        prefix = key[:-4]
        cell = report[prefix] = {}
        hits = [d[key][0] for d in (control,candidate)]
        false = [d[prefix+"_false_alarm"][0] for d in (control,candidate)]
        combined = [(1+h-f)*.5 for h,f in zip(hits,false)]
        for name,values in (("hit",hits),("false_alarm",false),("score",combined)):
            stats = paired_summary(*values,groups)
            stats[baseline] = stats.pop("control")
            stats[method] = stats.pop("latent")
            cell[name] = stats
        cell["p10"] = {name:group_profile(v,groups)["p10"] for name,v in
                       zip((baseline,method),combined)}
    return report


def probe_report(logits,labels,groups,cases,names=("pixels","siamese")):
    """Marginalize the joint probe over effects or levels before taking argmax."""
    n,k = len(labels),len(cases)
    if logits.shape!=(n,2,3*k) or len(groups)!=n or not np.isfinite(logits).all():
        raise ValueError("Invalid probe scores")
    effect,level = labels//3,labels%3
    if not np.array_equal(np.bincount(effect,minlength=k),np.full(k,n//k)) or n%k:
        raise ValueError("Unbalanced condition coverage")
    _,idx = np.unique(groups,return_inverse=True)
    counts = np.bincount(idx)
    for j in range(k):
        if not np.array_equal(np.bincount(idx[effect==j],minlength=len(counts))*k,counts):
            raise ValueError("Missing conditions in a source group")
    probs = torch.from_numpy(logits).softmax(-1).reshape(n,2,k,3).numpy()
    effects = probs.sum(-1)
    pred = effects.argmax(-1)
    severity = probs.sum(2).argmax(-1)
    known = probs[np.arange(n),:,effect,:].argmax(-1)
    def summarize(predicted,target,mask=None):
        correct = (predicted==target[:,None]).astype(float)
        selected = np.ones(n,bool) if mask is None else mask
        stats = paired_summary(*correct[selected].T,groups[selected])
        stats[names[0]] = stats.pop("control")
        stats[names[1]] = stats.pop("latent")
        return stats
    report = dict(type=summarize(pred,effect),severity=summarize(severity,level),
                  known_type_severity=summarize(known,level),
                  joint=summarize(logits.argmax(-1),labels))
    if cases[-1]=="jpeg":
        report["original_types"] = summarize(effects[:,:,:-1].argmax(-1),effect,effect<k-1)
    report["effects"] = {}
    for j,case in enumerate(cases):
        mask = effect==j
        report["effects"][str(case)] = dict(recall=summarize(pred,effect,mask),
            severity=summarize(known,level,mask),counts=np.bincount(level[mask],minlength=3).tolist())
    report["type_by_level"] = [summarize(pred,effect,level==j) for j in range(3)]
    report["order"] = list(map(str,cases))
    report["confusion"] = {}
    for j,name in enumerate(names):
        matrix = np.bincount(k*effect+pred[:,j],weights=1/counts[idx],minlength=k*k).reshape(k,k)
        shares = matrix/matrix.sum(1,keepdims=True)
        report["confusion"][name] = shares.tolist()
        for c,case in enumerate(cases):
            cell = report["effects"][str(case)]
            false_rate = (shares[:,c].sum()-shares[c,c])/(k-1)
            cell.setdefault("false_positive",{})[name] = false_rate
            cell.setdefault("recall_minus_false_positive",{})[name] = shares[c,c]-false_rate
    return report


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
