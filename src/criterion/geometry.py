"""How much eye movement siamese_pull8 retains relative to camera degradation.

Every change starts from the same clean frame and is the RMS difference of the
eye features. Noise changes only acquisition conditions; shift moves only the
eye patches; ratio is shift / noise. No classifier is trained.
"""
import argparse
import json
import math

import numpy as np
import torch

from src.preprocessing.clean_process import CHALLENGES, challenge, eligible_indices, eye_mask, files
from src.upscale.encode_decode import device_for, eye_cells, normalize_eye
from src.upscale.predict_clean import ARM, DEST, gray_face, load_model

AXES = ("horizontal", "vertical")
SIZES = (.25, .5, 1, 2, 3, 4)
TRAINED = tuple(f"{a}{s}" for a in AXES for s in (1, 2))
UNSEEN = tuple(f"{a}{s:g}" for a in AXES for s in (.25, .5, 3, 4)) + ("diagonal1",)


def change(a, b):
    return (a - b).square().mean(1).sqrt()


def shifted_views(gray, mask, rng):
    """Eye shifts as pairs whose difference is the movement; None stands for the clean frame."""
    def sign():
        return torch.randint(0, 2, (len(gray),), generator=rng) * 2. - 1

    out = {}
    for axis in AXES:
        for size in SIZES:
            s = sign() * size
            if size < 1:
                out[f"{axis}{size:g}"] = (local_shift(gray, mask, s / 2, axis),
                                          local_shift(gray, mask, -s / 2, axis))
            else:
                out[f"{axis}{size:g}"] = local_shift(gray, mask, s, axis), None
    out["diagonal1"] = (local_shift(local_shift(gray, mask, sign(), "horizontal"), mask, sign(), "vertical"), None)
    return out


def local_shift(gray, mask, dx, axis="horizontal"):
    if axis == "horizontal":
        return _shift(gray, mask, dx)
    return _shift(gray.transpose(2, 3), mask.transpose(2, 3), dx).transpose(2, 3)


def _shift(gray, mask, dx):
    k = torch.arange(64) - dx[:, None, None, None]
    lo = k.floor().long()
    a = gray.gather(3, lo.clamp(0, 63).expand_as(gray))
    b = gray.gather(3, (lo + 1).clamp(0, 63).expand_as(gray))
    return gray + mask * (a + (b - a) * (k - lo) - gray)


def scored_frames(dataset, split, path, stride):
    if split == "test":
        return eligible_indices(path)[::stride]
    seen = set()
    for p in files(dataset, "train"):
        with np.load(p) as c:
            seen.update(c["group"].tolist())
    with np.load(path) as c:
        return np.flatnonzero([g not in seen for g in c["group"].tolist()])[::stride]


def encode_gray(model, gray, device):
    with torch.no_grad():
        return eye_cells(model(normalize_eye(gray).to(device))).cpu()


def measure(dataset, device, seed, split="test", stride=1):
    DEST.mkdir(exist_ok=True, parents=True)
    model = load_model(dataset, seed, device)
    signs = torch.Generator().manual_seed(811)
    rows = {}

    def add(key, value):
        rows.setdefault(key, []).append(np.asarray(value))

    for i, path in enumerate(files(dataset, split)):
        ids = scored_frames(dataset, split, path, stride)
        if len(ids) == 0:
            continue
        with np.load(path) as c:
            images = torch.from_numpy(c["image"][ids]).permute(0, 3, 1, 2).float() / 255
            xy = torch.from_numpy(c["xy"][ids]).float()
            add("groups", c["group"][ids] if dataset == "lapa" else np.repeat(path.stem, len(ids)))
        noise = [torch.Generator().manual_seed(27000 + 10 * i + j) for j in range(len(CHALLENGES))]
        cleans = []
        for x, outline in zip(images.split(256), xy.split(256)):
            gray, mask = gray_face(x), eye_mask(outline)
            clean = encode_gray(model, gray, device)
            cleans.append(clean)
            views = {"noise_" + c: (gray_face(challenge(x, c, rng)), None)
                     for c, rng in zip(CHALLENGES, noise)}
            views.update({"shift_" + k: v for k, v in shifted_views(gray, mask, signs).items()})
            for name, (a, b) in views.items():
                za = encode_gray(model, a, device)
                zb = clean if b is None else encode_gray(model, b, device)
                add(f"{ARM}/{name}", change(za, zb))
        z = torch.cat(cleans)
        add(f"{ARM}/different", torch.stack([change(z, z.roll(j * len(z) // 8, 0)) for j in range(1, 8)]).mean(0))
        if i % 5 == 0:
            print(dataset, split, seed, i, flush=True)
    data = {key: np.concatenate(value) for key, value in rows.items()}
    if not all(np.isfinite(value).all() for key, value in data.items() if key != "groups"):
        raise ValueError("Nonfinite geometry scores")
    path = DEST / f"{dataset}_{split}_geometry_{seed}.npz"
    if path.exists():
        old = dict(np.load(path))
        if not np.array_equal(old["groups"], data["groups"]):
            raise ValueError("Saved scores come from different frames")
        data = {**old, **data}
    np.savez(path, **data)
    print(dataset, split, seed, len(data["groups"]), "frames", flush=True)


def matching_shift(noise, curve):
    """Pixels of eye movement whose response equals the noise response; infinite beyond the largest."""
    sizes, response = np.array([0, *SIZES]), np.maximum.accumulate([0, *curve])
    return float(np.interp(noise, response, sizes)) if noise <= response[-1] else float("inf")


def report(dataset, seeds, split="test", name="report"):
    runs = [dict(np.load(DEST / f"{dataset}_{split}_geometry_{s}.npz")) for s in seeds]
    groups = runs[0].pop("groups")
    if any(not np.array_equal(groups, r.pop("groups")) for r in runs[1:]):
        raise ValueError("Different frames across seeds")
    _, idx = np.unique(groups, return_inverse=True)
    count = np.bincount(idx)
    shared = set.intersection(*(set(r) for r in runs))
    average = {k: np.mean([r[k].astype(float) for r in runs], 0) for k in shared}

    def mean(*keys):
        return float(np.mean([(np.bincount(idx, weights=average[k]) / count).mean() for k in keys]))

    scale = mean(f"{ARM}/different")
    cell = {"noise": mean(*[f"{ARM}/noise_{c}" for c in CHALLENGES]) / scale,
            "shift_trained": mean(*[f"{ARM}/shift_{s}" for s in TRAINED]) / scale,
            "shift_unseen": mean(*[f"{ARM}/shift_{s}" for s in UNSEEN]) / scale}
    cell["ratio_trained"] = cell["shift_trained"] / cell["noise"]
    cell["ratio_unseen"] = cell["shift_unseen"] / cell["noise"]
    curve = [mean(*[f"{ARM}/shift_{a}{s:g}" for a in AXES]) for s in SIZES]
    cell["response"] = {f"{s:g}": v / scale for s, v in zip(SIZES, curve)}
    cell["matching"] = {}
    for case in (*CHALLENGES, "all"):
        value = matching_shift(
            mean(*[f"{ARM}/noise_{c}" for c in (CHALLENGES if case == "all" else (case,))]), curve)
        cell["matching"][case] = value if math.isfinite(value) else None
    (DEST / f"{dataset}_{split}_geometry_{name}.json").write_text(
        json.dumps(dict(seeds=list(seeds), arms={ARM: cell}), indent=1, allow_nan=False))
    return cell


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("measure", "report"))
    parser.add_argument("--dataset", choices=("lapa", "vw"), default="lapa")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", choices=("cpu", "dml"), default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--name", default="report")
    args = parser.parse_args()
    torch.set_num_threads(8)
    if args.action == "report":
        report(args.dataset, args.seeds, args.split, args.name)
    else:
        dev = device_for(args.device)
        for seed in args.seeds:
            measure(args.dataset, dev, seed, args.split, args.stride)
