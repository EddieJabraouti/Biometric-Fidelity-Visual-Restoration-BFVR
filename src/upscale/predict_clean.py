"""Train and evaluate the selected Siamese ocular encoder, siamese_pull8."""
import argparse
import json

import cv2
import numpy as np
import torch
from torch import nn

from src.criterion.benchmark import (
    diversity_loss, group_profile, match_candidates, motion_scores, probe_features,
    siamese_loss, within_frame_distances,
)
from src.preprocessing.clean_process import (
    CHALLENGES, OUT, batch, camera_pair, challenge, eligible_indices, eye_mask, files,
    local_shift, paired_views, read, siamese_views,
)
from src.upscale.encode_decode import EyeEncoder, device_for, eye_cells, eye_input, normalize_eye

DEST = OUT / "predict_clean"
ARM = "siamese_pull8"
PULL = 8.
VARIANCE = 2.
COVARIANCE = .05
RIDGE = (1e-4, 1e-3, 1e-2, 1e-1, 1.)


def gray_face(x):
    b, g, r = x.split(1, 1)
    return .114 * b + .587 * g + .299 * r


def load_train(dataset):
    return torch.cat([read(p) for p in files(dataset, "train")]).permute(0, 3, 1, 2)


def load_model(dataset, seed, device):
    model = EyeEncoder().to(device)
    model.load_state_dict(torch.load(
        DEST / f"{dataset}_{ARM}_{seed}.pt", map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def encode_norm(model, normalized, device):
    return eye_cells(model(normalized.to(device))).cpu()


@torch.no_grad()
def encode_bgr(model, x, device):
    return encode_norm(model, eye_input(x), device)


def train(dataset, device, seed, epochs=None):
    DEST.mkdir(exist_ok=True, parents=True)
    images = load_train(dataset)
    epochs = (4 if dataset == "lapa" else 1) if epochs is None else epochs
    torch.manual_seed(935 + seed)
    model = EyeEncoder().to(device)
    rng = torch.Generator().manual_seed(935 + seed)
    augment = torch.Generator().manual_seed(529 + seed)
    opt = torch.optim.Adam(model.parameters(), lr=.002, foreach=False)
    steps = epochs * ((len(images) + 127) // 128)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0001)
    print(dataset, len(images), flush=True)
    for epoch in range(epochs):
        total, count = 0., 0
        for ids in torch.randperm(len(images), generator=rng).split(128):
            clean = images[ids].float() / 255
            views = torch.cat([eye_input(v) for v in siamese_views(clean, augment)]).to(device)
            features = eye_cells(model(views)).reshape(5, len(ids), 16, 7, 12)
            loss = PULL * siamese_loss(features, 0, 0) + diversity_loss(
                features.mean(0), VARIANCE, COVARIANCE)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            scheduler.step()
            total += loss.item()
            count += 1
        print(dataset, "epoch", epoch, "loss", round(total / count, 4), flush=True)
    model.eval()
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
               DEST / f"{dataset}_{ARM}_{seed}.pt")


def describe(z):
    """The 320 spatial and channel statistics used by the camera probe."""
    d = probe_features(z.reshape(-1, 16, 7, 12))
    return torch.cat([d, d.square()], 1)


class Moments:
    """Sufficient statistics for ridge regression."""

    def __init__(self):
        self.n, self.parts = 0, None

    def add(self, x, y):
        if len(x) == 0:
            return
        x, y = x.double(), y.double()
        new = [x.sum(0), y.sum(0), x.T @ x, x.T @ y, y.square().sum(0)]
        self.parts = new if self.parts is None else [a.add_(b) for a, b in zip(self.parts, new)]
        self.n += len(x)

    def fit(self, ridge):
        sx, sy, xx, xy, _ = self.parts
        mx, my = sx / self.n, sy / self.n
        cov = xx / self.n - torch.outer(mx, mx)
        cross = xy / self.n - torch.outer(mx, my)
        penalty = ridge * cov.diagonal().mean().clamp_min(1e-8)
        w = torch.linalg.solve(cov + penalty * torch.eye(len(cov), dtype=cov.dtype), cross)
        return w, my - mx @ w

    def error(self, w, b):
        sx, sy, xx, xy, yy = self.parts
        total = ((w * (xx @ w)).sum(0) + self.n * b * b + yy + 2 * b * (sx @ w)
                 - 2 * (w * xy).sum(0) - 2 * b * sy)
        return (total.sum() / self.n).item()


def fit_probe(dataset, model, seed, device):
    """Linear readout of the simulated condition from selected-model eye features."""
    images = load_train(dataset)
    sizes = [len(read(p)) for p in files(dataset, "train")]
    held = torch.arange(len(images)) >= sum(sizes[:-len(sizes) // 5])
    stats = {}
    for part in (False, True):
        rng = torch.Generator().manual_seed(6100 + seed)
        for ids in (held == part).nonzero().flatten()[::1 if dataset == "lapa" else 4].split(256):
            for view, label in siamese_views(images[ids].float() / 255, rng, labeled=True):
                # Four of seven effects appear per frame, so thin the unchanged view to match.
                keep = torch.rand(len(ids), generator=rng) < (4 / 7 if not label.any() else 1)
                target = nn.functional.one_hot(label[keep], len(CHALLENGES) + 1)
                z = encode_bgr(model, view[keep], device)
                stats.setdefault(part, Moments()).add(describe(z), target)
    fits = [stats[False].fit(r) for r in RIDGE]
    best = int(np.argmin([stats[True].error(*f) for f in fits]))
    return tuple(v.float() for v in fits[best]), RIDGE[best]


def evaluate(dataset, device, seeds, stride=1):
    DEST.mkdir(exist_ok=True, parents=True)
    for seed in seeds:
        model = load_model(dataset, seed, device)
        (w, b), ridge = fit_probe(dataset, model, seed, device)

        def camera(z, label):
            return ((describe(z) @ w + b).argmax(1) == label).float()

        rows = {}

        def add(key, value):
            rows.setdefault(key, []).append(np.asarray(value))

        motion_rng = torch.Generator().manual_seed(507)
        for i, path in enumerate(files(dataset, "test")):
            ids = eligible_indices(path)[::stride]
            if len(ids) == 0:
                continue
            with np.load(path) as c:
                x = torch.from_numpy(c["image"][ids]).permute(0, 3, 1, 2).float() / 255
                full = torch.from_numpy(c["xy"][ids]).float()
                groups = c["group"][ids] if dataset == "lapa" else np.repeat(path.stem, len(x))
            add("groups", groups)

            clean = encode_bgr(model, x, device)
            hits = [camera(clean, 0)]
            views = []
            for j, case in enumerate(CHALLENGES):
                rng = torch.Generator().manual_seed(27000 + 10 * i + j)
                z = encode_bgr(model, challenge(x, case, rng), device)
                views.append(z)
                hits.append(camera(z, j + 1))
            add(f"{ARM}/camera", torch.stack(hits).mean(0))

            distances = within_frame_distances(torch.stack(views, 1))
            add(f"{ARM}/drift", distances.mean(1))
            add(f"{ARM}/peak", distances.max(1).values)
            add(f"{ARM}/drift_pairs", distances)

            (a, _), (b_view, _) = paired_views(x, 1870 + i)
            a, b_view = encode_bgr(model, a, device), encode_bgr(model, b_view, device)
            for metric, value in match_candidates(a, b_view).items():
                add(f"{ARM}/{metric}", value)

            for x_b, full_b in zip(x.split(256), full.split(256)):
                gray, mask = gray_face(x_b), eye_mask(full_b)
                sign = torch.randint(0, 2, (len(gray),), generator=motion_rng) * 2 - 1
                for size in (1, 2):
                    moved = local_shift(gray, mask, sign.float() * size)
                    base, right, wrong = [
                        encode_norm(model, normalize_eye(g), device)
                        for g in (gray, moved, local_shift(gray, mask, -sign.float() * size))]
                    for level, label in ((1, "moderate"), (2, "severe")):
                        still, again, shifted = [
                            encode_norm(model, normalize_eye(g), device)
                            for g in camera_pair(gray, moved, level, motion_rng)]
                        s = motion_scores(base, right, wrong, still, again, shifted)
                        add(f"{ARM}/motion{size}_{label}",
                            .5 * (1 + s["hit"] - s["false_alarm"]))
            if i % 5 == 0:
                print(dataset, "evaluate", seed, i, flush=True)

        data = {key: np.concatenate(value) for key, value in rows.items()}
        if not all(np.isfinite(value).all() for key, value in data.items() if key != "groups"):
            raise ValueError("Nonfinite evaluation")
        path = DEST / f"{dataset}_test_{seed}.npz"
        if path.exists():
            old = dict(np.load(path))
            if not np.array_equal(old["groups"], data["groups"]):
                raise ValueError("Saved scores come from different trials")
            data = {**old, **data}
        np.savez(path, **data)
        print(dataset, "seed", seed, "ridge", ridge, flush=True)


def report(dataset, seeds, split="test", name="report"):
    """Summarize the selected encoder over seeds, weighting source groups equally."""
    runs = [dict(np.load(DEST / f"{dataset}_{split}_{s}.npz")) for s in seeds]
    groups = runs[0]["groups"]
    if any(not np.array_equal(groups, r["groups"]) for r in runs):
        raise ValueError("Different evaluation order")
    shared = set.intersection(*(set(r) for r in runs)) - {"groups"}
    keys = sorted(k for k in shared if k.startswith(ARM + "/"))
    data = {k: np.mean([r[k] for r in runs], 0) for k in keys}
    summary = {"seeds": list(seeds), "arms": {ARM: {}}, "pair_drift": {ARM: {}}}
    for key in keys:
        metric = key.split("/", 1)[1]
        if metric == "drift_pairs":
            continue
        per_seed = [group_profile(r[key], groups)["mean"] for r in runs]
        summary["arms"][ARM][metric] = dict(mean=float(np.mean(per_seed)), seeds=per_seed)
    cell = summary["arms"][ARM]
    cell["relative"] = dict(
        mean=cell["pair"]["mean"] / cell["different"]["mean"],
        seeds=[p / q for p, q in zip(cell["pair"]["seeds"], cell["different"]["seeds"])])
    pair_names = [a + "+" + b for i, a in enumerate(CHALLENGES) for b in CHALLENGES[i + 1:]]
    _, idx = np.unique(groups, return_inverse=True)
    count = np.bincount(idx)
    for j, pair in enumerate(pair_names):
        per_seed = [(np.bincount(idx, weights=r[f"{ARM}/drift_pairs"][:, j].astype(float)) / count).mean()
                    for r in runs]
        summary["pair_drift"][ARM][pair] = dict(mean=float(np.mean(per_seed)), seeds=per_seed)
    (DEST / f"{dataset}_{split}_{name}.json").write_text(json.dumps(summary, indent=1, allow_nan=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate", "report"))
    parser.add_argument("--dataset", choices=("lapa", "vw"), default="lapa")
    parser.add_argument("--device", choices=("cpu", "dml"), default="cpu")
    parser.add_argument("--arms", nargs="+", choices=(ARM,), default=[ARM])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--stride", type=int, default=1, help="score every nth test frame")
    parser.add_argument("--name", default="report", help="suffix of the report file")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(8)
    if args.action == "report":
        report(args.dataset, args.seeds, name=args.name)
        return
    device = device_for(args.device)
    for seed in args.seeds:
        if args.action == "train":
            train(args.dataset, device, seed)
        else:
            evaluate(args.dataset, device, [seed], stride=args.stride)


if __name__ == "__main__":
    main()
