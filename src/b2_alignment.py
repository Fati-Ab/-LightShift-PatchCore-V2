"""Alignements B2 sur les cartes layer2 et layer3 avant le pooling."""

import torch
from tqdm.auto import tqdm

from src.patchcore import extract_features
from src.preprocessing import load_image, preprocess_image


@torch.no_grad()
def compute_feature_stats(image_paths, feature_extractor, transform_fn=None):

    collected = {"layer2": [], "layer3": []}

    for path in tqdm(image_paths):

        image = load_image(path)

        if transform_fn is not None:
            image = transform_fn(image)

        features = extract_features(preprocess_image(image), feature_extractor)

        for layer, feature in features.items():
            collected[layer].append(feature.cpu())

    stats = {}

    for layer, values in collected.items():

        values = torch.cat(values, dim=0)

        stats[layer] = {
            "mean": values.mean(dim=(0, 2, 3)),
            "std": values.std(dim=(0, 2, 3), unbiased=False)
        }

    return stats


# B2-A stabilisé : les canaux à faible variance gardent leur valeur.
def align_features(features, source_stats, target_stats):

    aligned = {}

    for layer, feature in features.items():

        mu_s = source_stats[layer]["mean"].view(1, -1, 1, 1)
        std_s = source_stats[layer]["std"].view(1, -1, 1, 1)

        mu_t = target_stats[layer]["mean"].view(1, -1, 1, 1)
        std_t = target_stats[layer]["std"].view(1, -1, 1, 1)

        corrected = (
            (feature - mu_t) / (std_t + 1e-6)
        ) * std_s + mu_s

        aligned[layer] = torch.where(
            std_t > 1e-4,
            corrected,
            feature
        )

    return aligned


# B2-B applique les statistiques sources après normalisation par image.
def align_features_b2b(features, source_stats):
    aligned = {}

    for layer, feature in features.items():

        mu_i = feature.mean(dim=(2, 3), keepdim=True)
        std_i = feature.std(dim=(2, 3), keepdim=True, unbiased=False)

        mu_s = source_stats[layer]["mean"].view(1, -1, 1, 1)
        std_s = source_stats[layer]["std"].view(1, -1, 1, 1)

        corrected = (feature - mu_i) / (std_i + 1e-6)
        corrected = corrected * std_s + mu_s

        aligned[layer] = torch.where(
            std_i > 1e-4, corrected, feature
        )

    return aligned


@torch.inference_mode()
def covariance_stats(image_paths, feature_extractor, transform_fn=None):
    """Calcule moyenne et covariance par couche, en double précision."""
    sums, products, counts = {}, {}, {}
    for path in image_paths:
        image = load_image(path)
        if transform_fn is not None:
            image = transform_fn(image)
        for layer, feature in extract_features(preprocess_image(image), feature_extractor).items():
            x = feature.permute(0, 2, 3, 1).reshape(-1, feature.shape[1]).double()
            sums[layer] = sums.get(layer, 0) + x.sum(0)
            products[layer] = products.get(layer, 0) + x.T @ x
            counts[layer] = counts.get(layer, 0) + len(x)

    stats = {}
    for layer, n in counts.items():
        mean = sums[layer] / n
        covariance = (products[layer] - n * torch.outer(mean, mean)) / (n - 1)
        stats[layer] = (mean, (covariance + covariance.T) / 2)
    return stats


def matrix_power(cov, ridge, power):
    # Les valeurs propres négatives dues aux arrondis sont ramenées à zéro.
    values, vectors = torch.linalg.eigh(cov)
    return (vectors * (values.clamp_min(0) + ridge).pow(power)) @ vectors.T


def make_alignment(source, target):
    """Prépare le blanchiment cible et la recoloration source pour CORAL."""
    params = {}
    for layer, (source_mean, source_cov) in source.items():
        target_mean, target_cov = target[layer]
        ridge = max(1e-8, 1e-3 * source_cov.diag().mean().item())
        matrix = matrix_power(target_cov, ridge, -0.5) @ matrix_power(source_cov, ridge, 0.5)
        if not torch.isfinite(matrix).all():
            raise ValueError(f"Matrice CORAL non finie pour {layer}.")
        params[layer] = (target_mean.float(), source_mean.float(), matrix.float())
    return params


def align_coral(features, params):
    aligned = {}
    for layer, feature in features.items():
        target_mean, source_mean, matrix = params[layer]
        corrected = (feature.permute(0, 2, 3, 1) - target_mean) @ matrix + source_mean
        aligned[layer] = corrected.permute(0, 3, 1, 2)
    return aligned
