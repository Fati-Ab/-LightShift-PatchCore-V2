"""Mesures de classification, de localisation et de coût."""

from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.ndimage import label
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import IMAGE_SIZE


def compute_classification_metrics(y_true, y_pred):
    """Calcule les métriques binaires avec les classes dans l'ordre [0, 1]."""
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "confusion_matrix": matrix,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "fpr": fp / (fp + tn) if fp + tn else np.nan,
    }


def compute_image_metrics(y_true, scores):
    return {
        "image_auroc": roc_auc_score(y_true, scores),
        "average_precision": average_precision_score(y_true, scores),
    }


def load_ground_truth(image_path, ground_truth_dir, image_size=IMAGE_SIZE):
    """Charge le masque MVTec de la catégorie donnée."""
    image_path = Path(image_path)
    if image_path.parent.name == "good":
        return np.zeros((image_size, image_size), dtype=np.uint8)

    mask_path = (
        Path(ground_truth_dir) / image_path.parent.name / f"{image_path.stem}_mask.png"
    )
    with Image.open(mask_path) as mask:
        mask = mask.convert("L").resize(
            (image_size, image_size), resample=Image.Resampling.NEAREST
        )
        return (np.array(mask) > 0).astype(np.uint8)


def compute_aupro(masks, anomaly_maps, max_fpr=0.30, num_thresholds=200,
                  *, return_curve=False):
    """Intègre le recouvrement moyen des régions jusqu'au FPR maximal."""
    masks = np.asarray(masks)
    anomaly_maps = np.asarray(anomaly_maps)
    if masks.ndim != 3 or masks.shape != anomaly_maps.shape:
        raise ValueError("Les masques et les cartes doivent avoir la même forme (N, H, W).")
    if not 0 < max_fpr <= 1 or num_thresholds < 2:
        raise ValueError("Fournir un FPR dans ]0, 1] et au moins deux seuils.")

    # Chaque région connexe contribue avec le même poids.
    regions = []
    for mask, anomaly_map in zip(masks, anomaly_maps):
        labeled, n = label(mask, structure=np.ones((3, 3)))
        for region_id in range(1, n + 1):
            regions.append(anomaly_map[labeled == region_id])

    normal_scores = anomaly_maps[masks == 0]
    if not regions or not normal_scores.size:
        raise ValueError("L'AUPRO nécessite des régions défectueuses et des pixels normaux.")

    thresholds = np.linspace(anomaly_maps.max(), anomaly_maps.min(), num_thresholds)
    fprs, pros = [0.0], [0.0]
    for threshold in thresholds:
        fprs.append(np.mean(normal_scores > threshold))
        pros.append(np.mean([np.mean(region > threshold) for region in regions]))

    fprs = np.array(fprs + [1.0])
    pros = np.array(pros + [1.0])
    pro_limit = np.interp(max_fpr, fprs, pros)
    valid = fprs < max_fpr
    fprs = np.append(fprs[valid], max_fpr)
    pros = np.append(pros[valid], pro_limit)
    aupro = auc(fprs, pros) / max_fpr
    return (aupro, fprs, pros) if return_curve else aupro


def compute_pixel_metrics(masks, anomaly_maps, max_fpr=0.30, num_thresholds=200):
    return {
        "pixel_auroc": roc_auc_score(
            np.asarray(masks).ravel(), np.asarray(anomaly_maps).ravel()
        ),
        "aupro": compute_aupro(masks, anomaly_maps, max_fpr, num_thresholds),
    }


def extract_statistics(features):
    """Calcule les statistiques spatiales par image et par canal."""
    return {
        layer: {
            "mean": feature.mean(dim=(2, 3)),
            "std": feature.std(dim=(2, 3), unbiased=False),
        }
        for layer, feature in features.items()
    }


def compute_drift(original, modified):
    """Calcule l'écart absolu moyen des moyennes et écarts types par couche."""
    return {
        layer: {
            "mean_drift": (stats["mean"] - modified[layer]["mean"]).abs().mean().item(),
            "std_drift": (stats["std"] - modified[layer]["std"]).abs().mean().item(),
        }
        for layer, stats in original.items()
    }


def compute_oracle_threshold(y_true, scores, *, coral=False):
    """Maximise le F1 sur la courbe précision-rappel à des fins de diagnostic."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    # B2-C utilise un plancher. Les autres notebooks ajoutent epsilon.
    denominator = precision + recall
    denominator = np.maximum(denominator, 1e-12) if coral else denominator + 1e-10
    f1 = 2 * precision * recall / denominator
    index = np.argmax(f1[:-1])
    return thresholds[index], f1[index]


def measure_latency(function, *args, **kwargs):
    """Renvoie le résultat de l'appel et sa durée en millisecondes."""
    start = perf_counter()
    result = function(*args, **kwargs)
    return result, (perf_counter() - start) * 1000


def compute_latency_metrics(times_ms):
    times_ms = np.asarray(times_ms)
    return {
        "min_ms": np.min(times_ms),
        "mean_ms": np.mean(times_ms),
        "median_ms": np.median(times_ms),
        "p95_ms": np.percentile(times_ms, 95),
        "max_ms": np.max(times_ms),
    }


def tensor_memory_mib(tensor):
    return tensor.numel() * tensor.element_size() / 1024**2


def compute_memory_metrics(memory_bank, full_memory_bank=None, alignments=None):
    """Mesure les tenseurs de la banque et, si fournis, les paramètres CORAL."""
    bank_size = tensor_memory_mib(memory_bank)
    metrics = {"num_patches": len(memory_bank), "memory_bank_mib": bank_size}
    if full_memory_bank is not None:
        full_size = tensor_memory_mib(full_memory_bank)
        metrics["full_bank_mib"] = full_size
        metrics["memory_reduction_pct"] = 100 * (1 - bank_size / full_size)
    if alignments is not None:
        metrics["alignment_mib"] = sum(
            tensor_memory_mib(tensor)
            for alignment in alignments.values()
            for params in alignment.values()
            for tensor in params
        )
    return metrics
