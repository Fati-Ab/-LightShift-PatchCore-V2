"""Leakage-checked, resumable Vanilla + B3 calibration pipeline."""

import json
import math
from numbers import Integral
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from src.b3_calibration import (
    conformal_order_rank,
    conformal_threshold,
    json_safe_threshold,
)
from src.config import (
    ALPHA,
    ARTIFACTS_DIR,
    CATEGORIES,
    DATA_DIR,
    PROJECT_DIR,
    RESULTS_DIR,
    SEED,
    get_split_images,
)
from src.lighting_shift import TRANSFORMATIONS
from src.patchcore import compute_anomaly_score, fit_knn, load_feature_extractor
from src.preprocessing import load_image


EXPECTED_SPLIT_COUNTS = {
    "bottle": {"reference": 99, "validation": 20, "calibration_source": 20,
               "target_b2": 20, "target_b3": 50},
    "grid": {"reference": 154, "validation": 20, "calibration_source": 20,
             "target_b2": 20, "target_b3": 50},
    "toothbrush": {"reference": 26, "validation": 5, "calibration_source": 5,
                   "target_b2": 5, "target_b3": 19},
}

METHOD = "PatchCore-Vanilla+SplitConformal-B3"
SCORING = "maximum_euclidean_1nn_patch_distance"
SPLITS = ("reference", "validation", "calibration_source", "target_b2", "target_b3")


def verified_splits(category, splits_path=None):
    """Load and prove the category's train partitions are disjoint and complete."""
    category = str(category).lower()
    if category not in CATEGORIES:
        raise ValueError(f"Catégorie inconnue : {category}")
    splits_path = Path(splits_path or ARTIFACTS_DIR / f"{category}_splits.csv")
    groups = {name: get_split_images(name, splits_path) for name in SPLITS}

    all_paths = [path.resolve() for values in groups.values() for path in values]
    if len(all_paths) != len(set(all_paths)):
        raise ValueError("Doublon ou recouvrement entre les partitions train.")

    expected = EXPECTED_SPLIT_COUNTS[category]
    observed = {name: len(groups[name]) for name in SPLITS}
    if observed != expected:
        raise ValueError(f"Effectifs des partitions inattendus : {observed} != {expected}")

    train_normal = {path.resolve() for path in (DATA_DIR / category / "train" / "good").glob("*.png")}
    partition_paths = set(all_paths)
    if partition_paths != train_normal:
        raise ValueError("Les partitions ne couvrent pas exactement train/good.")
    if not all(path.is_file() for values in groups.values() for path in values):
        raise FileNotFoundError("Au moins un chemin du CSV de partitions est absent.")

    test_paths = {path.resolve() for path in (DATA_DIR / category / "test").rglob("*.png")}
    if partition_paths & test_paths:
        raise ValueError("Fuite détectée entre les partitions train et le test final.")

    return groups


def _condition_slug(transformation, factor):
    factor_text = format(float(factor), ".8g").replace("-", "m").replace(".", "p")
    name = "_".join(str(transformation).strip().lower().split())
    return f"{name}_{factor_text}"


def _atomic_json(path, payload):
    path = Path(path)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False,
    ) as temporary:
        temporary.write(serialized)
        temporary.flush()
        os.fsync(temporary.fileno())
        temporary_path = Path(temporary.name)
    try:
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing != payload:
                raise FileExistsError(f"Refus d'écraser une configuration différente : {path}")
            return
        temporary_path.rename(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _atomic_csv(path, frame):
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False,
    ) as temporary:
        frame.to_csv(temporary, index=False)
        temporary.flush()
        os.fsync(temporary.fileno())
        temporary_path = Path(temporary.name)
    try:
        if path.exists():
            existing = pd.read_csv(path)
            try:
                pd.testing.assert_frame_equal(
                    existing, frame, check_dtype=False, check_exact=False,
                    rtol=0, atol=1e-12,
                )
            except AssertionError as exc:
                raise FileExistsError(f"Refus d'écraser des résultats différents : {path}") from exc
            return
        temporary_path.rename(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _condition_sidecar(checkpoint_path, records, alpha, category, transformation, factor):
    rank = conformal_order_rank(len(records), alpha)
    threshold = conformal_threshold(records["score"].to_numpy(), alpha)
    payload = {
        "category": category,
        "method": METHOD,
        "transformation": transformation,
        "factor": float(factor),
        "alpha": float(alpha),
        "n": int(len(records)),
        "rank_ascending_1based": rank,
        "threshold": json_safe_threshold(threshold),
        "threshold_is_infinite": math.isinf(threshold),
        "threshold_rule": "k-th smallest score; k=ceil((n+1)*(1-alpha)); +inf when k>n",
        "decision_rule": "anomaly_score > threshold",
        "score_definition": SCORING,
    }
    sidecar_path = checkpoint_path.with_suffix(".json")
    if sidecar_path.exists():
        existing = json.loads(sidecar_path.read_text(encoding="utf-8"))
        # CSV float round-tripping can change the last binary digit of an order
        # statistic. Treat only this serialization noise as equal; keep the
        # original sidecar bytes and reject any substantive protocol difference.
        for key, value in payload.items():
            if key == "threshold" and value is not None and existing.get(key) is not None:
                if not np.isclose(float(existing[key]), float(value), rtol=0, atol=1e-12):
                    raise FileExistsError(f"Refusing to overwrite a different threshold sidecar: {sidecar_path}")
            elif existing.get(key) != value:
                raise FileExistsError(f"Refusing to overwrite a different threshold sidecar: {sidecar_path}")
        return existing
    _atomic_json(sidecar_path, payload)
    return payload


def _read_or_validate_checkpoint(path, expected_paths, category, transformation, factor, alpha, seed):
    frame = pd.read_csv(path, dtype={"path": "string", "image": "string"})
    required = {
        "category", "method", "transformation", "factor", "alpha", "n", "rank",
        "seed", "image", "path", "score", "elapsed_seconds",
    }
    if not required.issubset(frame.columns):
        raise ValueError(f"Checkpoint incomplet : {path}")
    observed_paths = set(frame["path"].astype(str))
    expected_relpaths = {p.resolve().relative_to(PROJECT_DIR.resolve()).as_posix() for p in expected_paths}
    if len(frame) != len(expected_paths) or observed_paths != expected_relpaths:
        raise ValueError(f"Checkpoint incomplet ou désaligné avec target_b3 : {path}")
    if frame["path"].duplicated().any() or frame["score"].isna().any() or not np.isfinite(frame["score"]).all():
        raise ValueError(f"Scores invalides ou doublons dans le checkpoint : {path}")
    if (not frame["category"].eq(category).all()
        or not frame["method"].eq(METHOD).all()
        or not frame["transformation"].eq(transformation).all()):
        raise ValueError(f"Checkpoint associé à une autre catégorie/condition : {path}")
    if not np.allclose(frame["factor"], float(factor), rtol=0, atol=1e-12):
        raise ValueError(f"Facteur incohérent dans le checkpoint : {path}")
    if not np.allclose(frame["alpha"], float(alpha), rtol=0, atol=1e-12):
        raise ValueError(f"Alpha incohérent dans le checkpoint : {path}")
    if not frame["seed"].eq(int(seed)).all() or not frame["n"].eq(len(expected_paths)).all():
        raise ValueError(f"Traçabilité incohérente dans le checkpoint : {path}")
    return frame


def run_category_calibration(
    category,
    alpha=ALPHA,
    seed=SEED,
    *,
    feature_extractor=None,
    memory_bank=None,
    knn=None,
    progress=True,
):
    """Calibrate Vanilla PatchCore on all target_b3 lighting conditions.

    Completed condition CSVs are checkpointed under ``results/b3/<category>/``.
    A rerun reuses only complete checkpoints and refuses to overwrite different
    outputs. No test image is opened or scored by this function.
    """
    category = str(category).lower()
    if category not in CATEGORIES:
        raise ValueError(f"Catégorie inconnue : {category}")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("seed doit être un entier.")
    if not (0 < float(alpha) < 1) or not math.isfinite(float(alpha)):
        raise ValueError("alpha doit être un réel strictement compris entre 0 et 1.")

    groups = verified_splits(category)
    target_images = groups["target_b3"]
    output_dir = RESULTS_DIR / "b3" / category
    checkpoint_dir = output_dir / "checkpoints"
    figures_dir = output_dir / "figures"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    conditions = [
        (name, float(factor), transform)
        for name, (transform, factors) in TRANSFORMATIONS.items()
        for factor in factors
    ]
    config = {
        "schema_version": 1,
        "category": category,
        "method": METHOD,
        "alpha": float(alpha),
        "seed": int(seed),
        "source_split": "target_b3",
        "calibration_image_paths": [
            path.resolve().relative_to(PROJECT_DIR.resolve()).as_posix()
            for path in target_images
        ],
        "conditions": [{"transformation": name, "factor": factor} for name, factor, _ in conditions],
        "backbone": "Torchvision ResNet18_Weights.DEFAULT (IMAGENET1K_V1)",
        "features": ["layer2", "layer3"],
        "image_size": 224,
        "memory_bank": f"artifacts/{category}_memory_bank.pt",
        "scoring": SCORING,
        "calibration_method": "split_conformal_upper_order_statistic_ascending",
        "rank_rule": "k=ceil((n+1)*(1-alpha)); threshold is kth-smallest if k<=n, otherwise +inf",
        "decision_rule": "anomaly_score > threshold",
        "infinite_threshold_json_encoding": {"threshold": None, "threshold_is_infinite": True},
        "test_used_for_calibration_or_selection": False,
    }
    _atomic_json(output_dir / "calibration_config.json", config)

    memory_bank_path = ARTIFACTS_DIR / f"{category}_memory_bank.pt"
    if memory_bank is None:
        memory_bank = torch.load(memory_bank_path, map_location="cpu", weights_only=True)
    if memory_bank.ndim != 2 or memory_bank.shape[1] != 384 or not torch.isfinite(memory_bank).all():
        raise ValueError(f"Memory Bank invalide : {memory_bank_path}")
    if feature_extractor is None:
        feature_extractor = load_feature_extractor()
    if knn is None:
        knn = fit_knn(memory_bank)

    records_by_condition = []
    threshold_rows = []
    time_rows = []
    iterator = tqdm(conditions, desc=f"B3 {category}", disable=not progress)
    for transformation, factor, transform_fn in iterator:
        checkpoint_path = checkpoint_dir / f"{_condition_slug(transformation, factor)}.csv"
        if checkpoint_path.exists():
            frame = _read_or_validate_checkpoint(
                checkpoint_path, target_images, category, transformation, factor, alpha, seed
            )
            elapsed_seconds = float(frame["elapsed_seconds"].iloc[0])
        else:
            start = perf_counter()
            records = []
            for image_path in target_images:
                image = transform_fn(load_image(image_path), factor)
                score, patch_scores = compute_anomaly_score(image, feature_extractor, knn)
                if not math.isfinite(score) or not np.isfinite(patch_scores).all():
                    raise ValueError(
                        f"Score non fini pour {image_path}, {transformation}={factor}"
                    )
                relative_path = image_path.resolve().relative_to(PROJECT_DIR.resolve()).as_posix()
                records.append({
                    "category": category,
                    "method": METHOD,
                    "transformation": transformation,
                    "factor": float(factor),
                    "alpha": float(alpha),
                    "n": len(target_images),
                    "rank": conformal_order_rank(len(target_images), alpha),
                    "seed": int(seed),
                    "image": image_path.name,
                    "path": relative_path,
                    "score": score,
                })
            elapsed_seconds = perf_counter() - start
            frame = pd.DataFrame(records)
            frame["elapsed_seconds"] = elapsed_seconds
            _atomic_csv(checkpoint_path, frame)

        sidecar = _condition_sidecar(
            checkpoint_path, frame, alpha, category, transformation, factor
        )
        threshold_rows.append({
            "category": category,
            "method": METHOD,
            "transformation": transformation,
            "factor": float(factor),
            "alpha": float(alpha),
            "n": int(sidecar["n"]),
            "rank_ascending_1based": int(sidecar["rank_ascending_1based"]),
            "threshold": sidecar["threshold"],
            "threshold_is_infinite": sidecar["threshold_is_infinite"],
            "decision_rule": sidecar["decision_rule"],
            "seed": int(seed),
        })
        time_rows.append({
            "category": category,
            "method": METHOD,
            "transformation": transformation,
            "factor": float(factor),
            "n": len(target_images),
            "elapsed_seconds": elapsed_seconds,
            "scope": "target_b3 image scoring; excludes model/knn loading and file writing",
            "seed": int(seed),
        })
        records_by_condition.append(frame)

    calibration_scores = pd.concat(records_by_condition, ignore_index=True)
    thresholds = pd.DataFrame(threshold_rows)
    calibration_times = pd.DataFrame(time_rows)
    _atomic_csv(output_dir / "calibration_scores.csv", calibration_scores)
    _atomic_csv(output_dir / "conformal_thresholds.csv", thresholds)
    _atomic_csv(output_dir / "calibration_time.csv", calibration_times)

    return {
        "output_dir": output_dir,
        "calibration_scores": calibration_scores,
        "conformal_thresholds": thresholds,
        "calibration_time": calibration_times,
        "verified_splits": groups,
    }
