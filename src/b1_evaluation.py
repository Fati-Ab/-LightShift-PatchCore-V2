"""Évaluation Bottle appariée de PatchCore Vanilla et de la mémoire B1.

L'évaluation réutilise les extractions et métriques du projet. Les deux méthodes
reçoivent les mêmes patches pour chaque image et chaque condition lumineuse;
seul l'index k-NN dépend de la mémoire évaluée.

Depuis la racine du dépôt, lancer explicitement avec ``python -m src.b1_evaluation``.
Ce module ne construit aucune mémoire et n'utilise pas le split test pour calibrer
un seuil.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import tempfile
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm.auto import tqdm

from src.config import ARTIFACTS_DIR, DATA_DIR, PROJECT_DIR, RESULTS_DIR, get_split_images
from src.lighting_shift import TRANSFORMATIONS
from src.metrics import compute_aupro, compute_image_metrics, compute_pixel_metrics, load_ground_truth
from src.patchcore import (
    create_anomaly_map,
    extract_features,
    features_to_patches,
    fit_knn,
    load_feature_extractor,
    score_patches,
)
from src.preprocessing import IMAGENET_MEAN, IMAGENET_STD, load_image, preprocess_image


CATEGORY = "bottle"
EXPECTED_TEST_IMAGES = 83
FEATURE_DIM = 384
EXPECTED_MEMORY_ROWS = 7761
TEST_DIR = DATA_DIR / CATEGORY / "test"
SPLITS_PATH = ARTIFACTS_DIR / "bottle_splits.csv"
VANILLA_MEMORY_PATH = ARTIFACTS_DIR / "bottle_memory_bank.pt"
B1_MEMORY_PATH = ARTIFACTS_DIR / "bottle_memory_bank_b1.pt"
OUTPUT_DIR = RESULTS_DIR / "b1_vs_vanilla" / CATEGORY
METHODS = ("Vanilla", "B1")


def load_and_validate_memory_bank(path: str | Path) -> torch.Tensor:
    """Charge une banque CPU et valide son type, sa forme et ses valeurs."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Banque mémoire absente : {path}")

    try:
        memory_bank = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Impossible de charger la banque mémoire {path}: {exc}") from exc

    if not isinstance(memory_bank, torch.Tensor):
        raise TypeError(f"Le contenu de {path} n'est pas un tenseur PyTorch.")
    if memory_bank.ndim != 2:
        raise ValueError(
            f"Banque mémoire invalide ({path}) : tenseur bidimensionnel attendu, "
            f"forme reçue {tuple(memory_bank.shape)}."
        )
    if memory_bank.shape != (EXPECTED_MEMORY_ROWS, FEATURE_DIM):
        raise ValueError(
            f"Banque mémoire invalide ({path}) : forme attendue "
            f"({EXPECTED_MEMORY_ROWS}, {FEATURE_DIM}), forme reçue {tuple(memory_bank.shape)}."
        )
    if memory_bank.dtype != torch.float32:
        raise TypeError(
            f"Banque mémoire invalide ({path}) : dtype torch.float32 attendu, "
            f"dtype reçu {memory_bank.dtype}."
        )
    if not torch.isfinite(memory_bank).all():
        raise ValueError(f"Banque mémoire invalide ({path}) : valeurs NaN ou infinies détectées.")
    return memory_bank.contiguous()


def get_bottle_test_images() -> list[Path]:
    """Retourne les images PNG Bottle dans le même ordre trié que le notebook Vanilla."""
    if not TEST_DIR.is_dir():
        raise FileNotFoundError(f"Dossier de test Bottle absent : {TEST_DIR}")
    return sorted(TEST_DIR.rglob("*.png"))


def _reference_paths() -> list[Path]:
    """Charge les chemins reference du CSV utilisé pour séparer les données."""
    if not SPLITS_PATH.is_file():
        raise FileNotFoundError(f"CSV des splits absent : {SPLITS_PATH}")
    return get_split_images("reference", SPLITS_PATH)


def validate_test_images(
    test_paths: list[str | Path] | None = None,
    reference_paths: list[str | Path] | None = None,
) -> list[Path]:
    """Valide le lot test, ses masques et son absence de recouvrement reference."""
    paths = get_bottle_test_images() if test_paths is None else [Path(p) for p in test_paths]
    if len(paths) != EXPECTED_TEST_IMAGES:
        raise ValueError(
            f"Bottle doit contenir {EXPECTED_TEST_IMAGES} images de test; {len(paths)} trouvées."
        )
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Images de test absentes : {missing[:5]}")

    reference = _reference_paths() if reference_paths is None else [Path(p) for p in reference_paths]
    overlap = {p.resolve() for p in paths} & {p.resolve() for p in reference}
    if overlap:
        examples = sorted(str(path) for path in overlap)[:5]
        raise ValueError(f"Fuite test/reference détectée : {examples}")

    ground_truth_dir = DATA_DIR / CATEGORY / "ground_truth"
    missing_masks = [
        path for path in paths
        if path.parent.name != "good"
        and not (ground_truth_dir / path.parent.name / f"{path.stem}_mask.png").is_file()
    ]
    if missing_masks:
        raise FileNotFoundError(f"Masques de défaut absents : {missing_masks[:5]}")
    return paths


def _conditions() -> list[tuple[str, float, object]]:
    """Déplie, sans ajout ni retrait, les facteurs déclarés par le projet."""
    conditions = [
        (name, float(factor), transform)
        for name, (transform, factors) in TRANSFORMATIONS.items()
        for factor in factors
    ]
    if not conditions:
        raise ValueError("TRANSFORMATIONS ne contient aucune condition d'évaluation.")
    return conditions


def evaluate_image_condition(
    image_path: str | Path,
    transform,
    factor: float,
    feature_extractor,
    knn_by_method: dict[str, object],
) -> dict[str, tuple[float, np.ndarray, np.ndarray]]:
    """Calcule scores et cartes des deux méthodes depuis une seule extraction.

    Le tuple retourné pour chaque méthode est ``(score_image, scores_patches,
    carte_224x224)``. La transformation, le prétraitement et ResNet sont exécutés
    une fois; chaque index k-NN interroge les mêmes patches.
    """
    if set(knn_by_method) != set(METHODS):
        raise ValueError(f"Les index k-NN requis sont exactement {METHODS}.")
    transformed = transform(load_image(image_path), factor)
    if not isinstance(transformed, Image.Image):
        raise TypeError("La transformation photométrique doit renvoyer une image PIL.")

    features = extract_features(preprocess_image(transformed), feature_extractor)
    patches = features_to_patches(features)
    if patches.ndim != 2 or patches.shape != (28 * 28, FEATURE_DIM):
        raise ValueError(f"Forme de patches inattendue : {tuple(patches.shape)}")

    result = {}
    for method in METHODS:
        score, patch_scores = score_patches(patches, knn_by_method[method])
        anomaly_map = create_anomaly_map(patch_scores)
        if not math.isfinite(score) or not np.isfinite(anomaly_map).all():
            raise ValueError(f"Sortie non finie pour {method}, image {image_path}.")
        result[method] = (score, patch_scores, anomaly_map)
    return result


def evaluate_method_metrics(
    labels: np.ndarray,
    image_scores: np.ndarray,
    masks: np.ndarray,
    anomaly_maps: np.ndarray,
) -> dict[str, float | str]:
    """Calcule chaque métrique sans seuil et conserve séparément ses erreurs."""
    result = {
        "image_auroc": float("nan"),
        "average_precision": float("nan"),
        "pixel_auroc": float("nan"),
        "aupro": float("nan"),
        "image_auroc_error": "",
        "average_precision_error": "",
        "pixel_auroc_error": "",
        "aupro_error": "",
    }
    try:
        values = compute_image_metrics(labels, image_scores)
        result["image_auroc"] = float(values["image_auroc"])
        result["average_precision"] = float(values["average_precision"])
    except Exception as exc:
        # Le helper partagé renvoie les deux valeurs ensemble. Si l'une échoue,
        # les calculs directs ci-dessous permettent de sauver l'autre.
        result["image_auroc_error"] = f"compute_image_metrics: {type(exc).__name__}: {exc}"
        result["average_precision_error"] = f"compute_image_metrics: {type(exc).__name__}: {exc}"
    try:
        values = compute_pixel_metrics(masks, anomaly_maps)
        result["pixel_auroc"] = float(values["pixel_auroc"])
        result["aupro"] = float(values["aupro"])
    except Exception as exc:
        result["pixel_auroc_error"] = f"compute_pixel_metrics: {type(exc).__name__}: {exc}"
        result["aupro_error"] = f"compute_pixel_metrics: {type(exc).__name__}: {exc}"

    independent_metrics = (
        ("image_auroc", "image_auroc_error",
         lambda: roc_auc_score(np.asarray(labels), np.asarray(image_scores))),
        ("average_precision", "average_precision_error",
         lambda: average_precision_score(np.asarray(labels), np.asarray(image_scores))),
        ("pixel_auroc", "pixel_auroc_error",
         lambda: roc_auc_score(np.asarray(masks).ravel(), np.asarray(anomaly_maps).ravel())),
        ("aupro", "aupro_error", lambda: compute_aupro(masks, anomaly_maps)),
    )
    for metric, error_key, calculate in independent_metrics:
        if math.isfinite(float(result[metric])):
            continue
        try:
            value = float(calculate())
            if not math.isfinite(value):
                raise ValueError("résultat non fini")
            result[metric] = value
            result[error_key] = ""
        except Exception as exc:
            result[metric] = float("nan")
            result[error_key] = f"{type(exc).__name__}: {exc}"
    return result


def _atomic_write_bytes(path: Path, payload: bytes, *, replace: bool = False) -> None:
    """Écrit un temporaire local puis publie le fichier terminé atomiquement.

    Le mode normal refuse une destination présente. Le remplacement est réservé
    aux fichiers d'état appartenant à l'exécution courante.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            # Le temporaire et la destination partagent le volume. link échoue
            # atomiquement si la destination existe déjà.
            os.link(temporary, path)
            temporary.unlink()
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_write_text(path: Path, content: str, *, replace: bool = False) -> None:
    _atomic_write_bytes(path, content.encode("utf-8"), replace=replace)


def _atomic_write_json(path: Path, payload: dict, *, replace: bool = False) -> None:
    content = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _atomic_write_text(path, content, replace=replace)


def _atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    _atomic_write_text(path, frame.to_csv(index=False, lineterminator="\n"))


def _save_condition_maps(
    method_dir: Path,
    condition_name: str,
    factor: float,
    paths: list[Path],
    maps: np.ndarray,
) -> None:
    """Écrit les cartes d'une seule condition sans accumuler toutes les conditions."""
    filename = method_dir / _condition_slug(condition_name, factor)
    filename = filename.with_suffix(".npz")
    buffer = __import__("io").BytesIO()
    np.savez_compressed(
        buffer,
        anomaly_maps=maps.astype(np.float32, copy=False),
        paths=np.asarray([p.as_posix() for p in paths], dtype="U"),
    )
    _atomic_write_bytes(filename, buffer.getvalue())


def _prepare_output_directory(output_dir: Path) -> None:
    """Accepte une destination neuve/vide et refuse les reprises ambiguës."""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            "Le dossier contient une exécution antérieure ou partielle. "
            "La reprise automatique n'est pas sûre; choisissez un nouveau "
            f"sous-dossier dédié sous {OUTPUT_DIR}: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(distribution: str) -> str:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "unknown"


def _condition_slug(condition_name: str, factor: float) -> str:
    safe_name = "_".join(part.lower() for part in condition_name.split())
    safe_factor = format(factor, ".8g").replace("-", "m").replace(".", "p")
    return f"{safe_name}_{safe_factor}"


def _json_safe_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Convertit les NaN en null afin de produire un JSON strict valide."""
    return [
        {
            key: (None if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)) else value)
            for key, value in row.items()
        }
        for row in rows
    ]


def run_b1_vs_vanilla_evaluation(
    *, progress: bool = True, save_anomaly_maps: bool = True,
    output_dir: str | Path = OUTPUT_DIR,
) -> dict[str, Path]:
    """Lance Bottle dans un dossier neuf et publie son statut de façon atomique.

    Une sortie partielle n'est jamais reprise automatiquement : elle reste
    ``in_progress`` et le prochain lancement doit utiliser un nouveau dossier.
    Aucun seuil n'est calibré sur les données test.
    """
    vanilla_memory = load_and_validate_memory_bank(VANILLA_MEMORY_PATH)
    b1_memory = load_and_validate_memory_bank(B1_MEMORY_PATH)
    print(f"Vanilla memory bank: {tuple(vanilla_memory.shape)}")
    print(f"B1 memory bank: {tuple(b1_memory.shape)}")

    test_paths = validate_test_images()
    conditions = _conditions()
    output_dir = Path(output_dir).resolve()
    results_root = OUTPUT_DIR.resolve()
    if output_dir != results_root and results_root not in output_dir.parents:
        raise ValueError(f"La destination doit être {results_root} ou un sous-dossier dédié.")
    _prepare_output_directory(output_dir)

    # Toutes les validations et chargements préalables sont faits avant de
    # créer l'état in_progress, afin qu'il corresponde au début réel du calcul.
    feature_extractor = load_feature_extractor()
    knn_by_method = {
        "Vanilla": fit_knn(vanilla_memory),
        "B1": fit_knn(b1_memory),
    }
    labels = np.asarray([int(path.parent.name != "good") for path in test_paths], dtype=np.uint8)
    categories = [path.parent.name for path in test_paths]
    ground_truth_dir = DATA_DIR / CATEGORY / "ground_truth"
    masks = np.stack([load_ground_truth(path, ground_truth_dir) for path in test_paths])

    config_path = output_dir / "config.json"
    status_path = output_dir / "run_status.json"
    memory_metadata = {
        "Vanilla": {
            "path": VANILLA_MEMORY_PATH.relative_to(PROJECT_DIR).as_posix(),
            "shape": list(vanilla_memory.shape), "dtype": str(vanilla_memory.dtype),
            "sha256": _sha256(VANILLA_MEMORY_PATH),
        },
        "B1": {
            "path": B1_MEMORY_PATH.relative_to(PROJECT_DIR).as_posix(),
            "shape": list(b1_memory.shape), "dtype": str(b1_memory.dtype),
            "sha256": _sha256(B1_MEMORY_PATH),
        },
    }
    started_at = datetime.now(ZoneInfo("Europe/Paris")).isoformat(timespec="seconds")
    config = {
        "category": CATEGORY,
        "status": "in_progress",
        "test_images": len(test_paths),
        "conditions": [{"transformation": name, "factor": factor} for name, factor, _ in conditions],
        "condition_count": len(conditions),
        "memory_banks": memory_metadata,
        "model": {
            "backbone": "torchvision ResNet18 local ImageNet weights",
            "feature_layers": ["Layer2", "Layer3"], "feature_dim": FEATURE_DIM,
            "preprocessing_size": [224, 224],
            "preprocessing_mean": list(IMAGENET_MEAN),
            "preprocessing_std": list(IMAGENET_STD),
            "image_score": "maximum patch 1-NN distance",
            "seed": None,
        },
        "knn": {"neighbors": 1, "metric": "euclidean", "algorithm": "brute", "n_jobs": -1},
        "reference_split_csv": SPLITS_PATH.relative_to(PROJECT_DIR).as_posix(),
        "test_paths": [p.resolve().relative_to(PROJECT_DIR.resolve()).as_posix() for p in test_paths],
        "threshold_calibration": "none; no threshold-dependent metrics",
        "anomaly_maps_saved": bool(save_anomaly_maps),
        "software_versions": {
            "python": sys.version.split()[0], "platform": platform.platform(),
            "pytorch": str(torch.__version__), "torchvision": _package_version("torchvision"),
            "numpy": np.__version__, "scikit_learn": _package_version("scikit-learn"),
            "pandas": pd.__version__,
        },
        "started_at": started_at,
        "finished_at": None,
    }
    _atomic_write_json(config_path, config)
    _atomic_write_json(status_path, {
        "status": "in_progress", "completed_conditions": 0,
        "total_conditions": len(conditions),
    })

    map_dirs = {}
    if save_anomaly_maps:
        map_dirs = {method: output_dir / "anomaly_maps" / method.lower() for method in METHODS}
        for directory in map_dirs.values():
            directory.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "condition_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    prediction_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    iterator = tqdm(enumerate(conditions, start=1), total=len(conditions),
                    desc="B1 vs Vanilla Bottle", disable=not progress)
    for condition_number, (transformation, factor, transform) in iterator:
        condition_scores = {method: [] for method in METHODS}
        condition_maps = {method: [] for method in METHODS}
        condition_prediction_rows = []
        for index, image_path in enumerate(test_paths):
            results = evaluate_image_condition(
                image_path, transform, factor, feature_extractor, knn_by_method
            )
            row = {
                "image": image_path.name,
                "path": image_path.resolve().relative_to(PROJECT_DIR.resolve()).as_posix(),
                "category": categories[index],
                "label": int(labels[index]),
                "transformation": transformation,
                "factor": factor,
                "score_vanilla": results["Vanilla"][0],
                "score_b1": results["B1"][0],
            }
            prediction_rows.append(row)
            condition_prediction_rows.append(row)
            for method in METHODS:
                condition_scores[method].append(results[method][0])
                condition_maps[method].append(results[method][2])

        maps_by_method = {
            method: np.stack(condition_maps[method]).astype(np.float32, copy=False)
            for method in METHODS
        }
        condition_metric_rows = []
        for method in METHODS:
            metrics = evaluate_method_metrics(
                labels, np.asarray(condition_scores[method], dtype=np.float64),
                masks, maps_by_method[method],
            )
            metric_row = {
                "method": method, "transformation": transformation,
                "factor": factor, **metrics,
            }
            metric_rows.append(metric_row)
            condition_metric_rows.append(metric_row)
            if save_anomaly_maps:
                _save_condition_maps(
                    map_dirs[method], transformation, factor, test_paths, maps_by_method[method]
                )

        slug = _condition_slug(transformation, factor)
        _atomic_write_json(checkpoint_dir / f"{slug}.json", {
            "transformation": transformation, "factor": factor,
            "predictions": condition_prediction_rows,
            "metrics": _json_safe_rows(condition_metric_rows),
        })
        _atomic_write_json(status_path, {
            "status": "in_progress", "completed_conditions": condition_number,
            "total_conditions": len(conditions), "last_completed_condition": slug,
        }, replace=True)
        del condition_maps, maps_by_method

    predictions = pd.DataFrame(prediction_rows)
    metrics_by_condition = pd.DataFrame(metric_rows)
    metric_columns = ["image_auroc", "average_precision", "pixel_auroc", "aupro"]
    summary_rows = []
    for method, group in metrics_by_condition.groupby("method", sort=False):
        row = {
            "method": method,
            "aggregation": "moyenne arithmétique non pondérée des conditions valides",
        }
        for metric in metric_columns:
            values = group[metric].to_numpy(dtype=float)
            valid = np.isfinite(values)
            row[metric] = float(values[valid].mean()) if valid.any() else float("nan")
            row[f"{metric}_valid_conditions"] = int(valid.sum())
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)

    _atomic_write_csv(output_dir / "predictions.csv", predictions)
    _atomic_write_csv(output_dir / "metrics_by_condition.csv", metrics_by_condition)
    _atomic_write_csv(output_dir / "metrics_summary.csv", summary)
    finished_at = datetime.now(ZoneInfo("Europe/Paris")).isoformat(timespec="seconds")
    config["status"] = "complete"
    config["finished_at"] = finished_at
    _atomic_write_json(config_path, config, replace=True)
    # C'est le dernier fichier écrit : son statut complete valide la transaction.
    _atomic_write_json(status_path, {
        "status": "complete", "completed_conditions": len(conditions),
        "total_conditions": len(conditions), "completed_at": finished_at,
    }, replace=True)

    return {
        "output_dir": output_dir,
        "predictions": output_dir / "predictions.csv",
        "metrics_by_condition": output_dir / "metrics_by_condition.csv",
        "metrics_summary": output_dir / "metrics_summary.csv",
        "config": config_path,
        "status": status_path,
    }


if __name__ == "__main__":
    outputs = run_b1_vs_vanilla_evaluation()
    for name, path in outputs.items():
        print(f"{name}: {path}")
