"""Losses and evaluations for the selected Siamese ocular encoder."""
import numpy as np
import torch


def spatial_code(z):
    """Keep spatial layout and remove each feature channel's offset and scale."""
    centered = z - z.mean((2, 3), keepdim=True)
    return centered / (centered.square().mean((2, 3), keepdim=True) + 1e-4).sqrt()


def probe_features(z):
    """Spatial descriptors used by the frozen camera-effect probe."""
    if z.shape[1:] != (16, 7, 12):
        raise ValueError("Expected eye cells")
    flat = z.flatten(2)
    gram = torch.bmm(flat, flat.transpose(1, 2)) / flat.shape[2]
    dx = (z[:, :, :, 1:] - z[:, :, :, :-1]).abs().mean((2, 3))
    dy = (z[:, :, 1:, :] - z[:, :, :-1, :]).abs().mean((2, 3))
    return torch.cat([gram.flatten(1), dx, dy,
                      z[:, :, :, :z.shape[-1] // 2].mean((2, 3)), flat.abs().mean(2)], 1)


def siamese_loss(views, variance=2., covariance=.05):
    """Mean pairwise spatial MSE plus diversity across source observations."""
    k = len(views)
    if k < 2:
        raise ValueError("At least two views required")
    consensus = views.mean(0)
    # Exact all-pairs mean without materialising the quadratic set of pairs.
    match = (views - consensus).square().mean() * (2 * k / (k - 1))
    return match + diversity_loss(consensus, variance, covariance)


def diversity_loss(student, variance_weight=2., covariance_weight=.05):
    centered = student - student.mean(0, keepdim=True)
    std = (centered.square().mean(0) + 1e-4).sqrt()
    variance = torch.relu(.8 - std).mean()
    channels = centered.shape[1]
    flat = centered.permute(0, 2, 3, 1).reshape(-1, channels)
    cov = (flat.T @ flat) / len(flat)
    off = cov * (1 - torch.eye(channels)).to(student)
    return variance_weight * variance + covariance_weight * off.square().sum() / channels


def mse(x, y):
    return (x - y).square().flatten(1).mean(1)


def within_frame_distances(features):
    """All distinct view pairs per frame, without expanding pairs of feature grids."""
    n, k = features.shape[:2]
    flat = features.reshape(n, k, -1)
    centered = flat - flat.mean(1, keepdim=True)
    gram = torch.bmm(centered, centered.transpose(1, 2)) / flat.shape[-1]
    norm = gram.diagonal(dim1=1, dim2=2)
    i, j = torch.triu_indices(k, k, offset=1)
    return (norm[:, i] + norm[:, j] - 2 * gram[:, i, j]).clamp_min(0)


def match_candidates(a, b):
    n = len(a)
    if n < 8:
        raise ValueError("Eight distinct candidate frames required")
    self_distance = mse(a, b)
    competitors = torch.stack([mse(a, b.roll(j * n // 8, 0)) for j in range(1, 8)])
    return dict(pair=self_distance, different=competitors.mean(0),
                retrieval=(self_distance < competitors.min(0).values).float())


def motion_scores(base, target, opposite, stationary, repeat, moved):
    """Compare noisy differences to same-frame clean templates. Ties fail."""
    def energy(x):
        return x.flatten(1).square().mean(1)

    signal, reverse = target - base, opposite - base
    observed, null = moved - stationary, repeat - stationary
    right, wrong, zero = energy(observed - signal), energy(observed - reverse), energy(observed)
    false = torch.minimum(energy(null - signal), energy(null - reverse)) < energy(null)
    cosine = (signal * observed).flatten(1).mean(1) / (energy(signal) * zero).sqrt().clamp_min(1e-12)
    return dict(signal=energy(signal), noise=energy(stationary - base), cosine=cosine,
                direction=(right < wrong).float(),
                hit=((right < wrong) & (right < zero)).float(), false_alarm=false.float())


def group_profile(values, groups):
    """Descriptive distribution of equally weighted source means."""
    _, idx = np.unique(groups, return_inverse=True)
    means = np.bincount(idx, weights=values) / np.bincount(idx)
    return dict(mean=means.mean(), p10=np.quantile(means, .1), median=np.median(means),
                p90=np.quantile(means, .9), groups=len(means))
