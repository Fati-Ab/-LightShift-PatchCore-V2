"""Extraction et scoring PatchCore sur CPU."""

from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.neighbors import NearestNeighbors
import torch
from torch.nn import functional as F
from torchvision import models
from torchvision.models.feature_extraction import create_feature_extractor
from tqdm.auto import tqdm

from src.config import ALPHA, CORESET_RATIO, IMAGE_SIZE, SEED
from src.preprocessing import load_image, preprocess, preprocess_image

PATCH_GRID = (28, 28)
PROJECTION_DIM = 32
BATCH_SIZE = 4


def load_feature_extractor(weights_path=None):
    """Charge les poids ResNet18 depuis un fichier local et gèle le modèle."""
    if weights_path is None:
        weights = models.ResNet18_Weights.DEFAULT
        filename = weights.url.rsplit("/", 1)[-1]
        weights_path = Path(torch.hub.get_dir()) / "checkpoints" / filename

    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Poids ResNet18 absents du chemin local : {weights_path}")

    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model = models.resnet18(weights=None)
    model.load_state_dict(state_dict)
    model.requires_grad_(False).eval()

    return create_feature_extractor(
        model, return_nodes={"layer2": "layer2", "layer3": "layer3"}
    ).eval()


@torch.inference_mode()
def extract_features(image_batch, feature_extractor):
    """Extrait layer2 et layer3 à partir d'un lot prétraité."""
    return feature_extractor(image_batch.cpu())


@torch.inference_mode()
def features_to_patches(features):
    """Applique le pooling puis assemble les deux couches sur la grille layer2."""
    layer2 = F.avg_pool2d(features["layer2"], kernel_size=3, stride=1, padding=1)
    layer3 = F.avg_pool2d(features["layer3"], kernel_size=3, stride=1, padding=1)
    layer3 = F.interpolate(
        layer3, size=layer2.shape[-2:], mode="bilinear", align_corners=False
    )
    embedding = torch.cat([layer2, layer3], dim=1)
    return embedding.permute(0, 2, 3, 1).reshape(-1, embedding.shape[1]).cpu()


def extract_patches(image_batch, feature_extractor):
    return features_to_patches(extract_features(image_batch, feature_extractor))


def build_memory_bank(image_paths, feature_extractor, batch_size=BATCH_SIZE):
    """Concatène les patches des images normales de référence."""
    image_paths = list(image_paths)
    if not image_paths or batch_size < 1:
        raise ValueError("Fournir des images de référence et une taille de lot positive.")

    all_patches = []
    for start in tqdm(range(0, len(image_paths), batch_size), desc="Extraction des patches"):
        batch_paths = image_paths[start:start + batch_size]
        batch = torch.stack([preprocess(load_image(path)) for path in batch_paths])
        all_patches.append(extract_patches(batch, feature_extractor))
    return torch.cat(all_patches, dim=0)


def greedy_coreset(features, num_samples, seed=SEED):
    """Sélectionne les indices par parcours glouton dans l'espace projeté."""
    features = features.numpy()
    n = len(features)
    if not 1 <= num_samples <= n:
        raise ValueError("Le nombre de patches du Coreset doit être compris entre 1 et N.")

    rng = np.random.default_rng(seed)
    current_index = rng.integers(0, n)
    min_distances = np.full(n, np.inf)
    selected_indices = []

    for _ in tqdm(range(num_samples), desc="Sélection Coreset"):
        selected_indices.append(current_index)
        distances = np.sum((features - features[current_index]) ** 2, axis=1)
        min_distances = np.minimum(min_distances, distances)
        min_distances[current_index] = -np.inf
        current_index = np.argmax(min_distances)

    return np.array(selected_indices)


def select_coreset(full_memory_bank, ratio=CORESET_RATIO, seed=SEED,
                   projection_dim=PROJECTION_DIM):
    """Projette les patches pour la sélection et renvoie les patches originaux."""
    if not 0 < ratio <= 1 or projection_dim < 1:
        raise ValueError("Le ratio doit être dans ]0, 1] et la dimension positive.")

    num_samples = int(len(full_memory_bank) * ratio)
    generator = torch.Generator().manual_seed(seed)
    projection = torch.randn(
        full_memory_bank.shape[1], projection_dim, generator=generator
    ) / np.sqrt(projection_dim)
    projected_bank = full_memory_bank @ projection
    indices = greedy_coreset(projected_bank, num_samples, seed)
    return full_memory_bank[indices]


def fit_knn(memory_bank):
    """Indexe le Coreset pour la recherche du voisin euclidien le plus proche."""
    knn = NearestNeighbors(n_neighbors=1, metric="euclidean", algorithm="brute", n_jobs=-1)
    return knn.fit(memory_bank.numpy())


def score_patches(patches, knn):
    distances, _ = knn.kneighbors(patches.numpy())
    patch_scores = distances.flatten()
    if not np.isfinite(patch_scores).all():
        raise ValueError("Les scores des patches doivent être finis.")
    return float(np.max(patch_scores)), patch_scores


@torch.inference_mode()
def compute_anomaly_score(image, feature_extractor, knn, align_fn=None):
    """Calcule le score global et les scores locaux à partir d'une image ou d'un chemin."""
    if not isinstance(image, Image.Image):
        image = load_image(image)
    features = extract_features(preprocess_image(image), feature_extractor)
    # Les méthodes B2 alignent les cartes avant le pooling.
    if align_fn is not None:
        features = align_fn(features)
    return score_patches(features_to_patches(features), knn)


def create_anomaly_map(patch_scores, patch_grid=PATCH_GRID, image_size=IMAGE_SIZE):
    """Interpole la grille des scores par interpolation bilinéaire."""
    anomaly_map = torch.as_tensor(patch_scores, dtype=torch.float32).reshape(
        1, 1, *patch_grid
    )
    anomaly_map = F.interpolate(
        anomaly_map, size=(image_size, image_size), mode="bilinear", align_corners=False
    )
    return anomaly_map[0, 0].cpu().numpy()


def calibrate_threshold(calibration_scores, alpha=ALPHA):
    """Calcule le quantile 1 - alpha sur les scores normaux de calibration."""
    return float(np.quantile(calibration_scores, 1 - alpha))


def predict_image(image, feature_extractor, knn, threshold, align_fn=None):
    score, patch_scores = compute_anomaly_score(image, feature_extractor, knn, align_fn)
    return int(score > threshold), score, patch_scores
