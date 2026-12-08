"""Resumable B2-aligned split-conformal calibration; never evaluates test data."""

import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from src.b2_alignment import (
    align_coral, align_features, align_features_b2b, compute_feature_stats,
    covariance_stats, make_alignment,
)
from src.b3_calibration import conformal_order_rank, conformal_threshold, json_safe_threshold
from src.b3_pipeline import _atomic_csv, _atomic_json, _condition_slug, verified_splits
from src.config import ALPHA, ARTIFACTS_DIR, CATEGORIES, PROJECT_DIR, RESULTS_DIR, SEED
from src.lighting_shift import TRANSFORMATIONS
from src.patchcore import (
    extract_features, features_to_patches, fit_knn, load_feature_extractor, score_patches,
)
from src.preprocessing import load_image, preprocess_image

VARIANTS = ("b2_a", "b2_b", "b2_c")
METHOD_NAMES = {
    "b2_a": "PatchCore+B2-A+SplitConformal-B3",
    "b2_b": "PatchCore+B2-B+SplitConformal-B3",
    "b2_c": "PatchCore+B2-C+SplitConformal-B3",
}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_stats(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = torch.load(path, map_location="cpu", weights_only=True)
        if existing.keys() != payload.keys():
            raise FileExistsError(f"Refusing to replace different statistics: {path}")
        def identical(left, right):
            if isinstance(left, torch.Tensor):
                return isinstance(right, torch.Tensor) and torch.equal(left, right)
            if isinstance(left, dict):
                return left.keys() == right.keys() and all(identical(left[k], right[k]) for k in left)
            if isinstance(left, (tuple, list)):
                return type(left) is type(right) and len(left) == len(right) and all(
                    identical(a, b) for a, b in zip(left, right)
                )
            return left == right
        if not identical(existing, payload):
            raise FileExistsError(f"Statistics differ: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _path_text(path):
    return Path(path).resolve().relative_to(PROJECT_DIR.resolve()).as_posix()


def _finite_features(features, context):
    for layer, tensor in features.items():
        if tensor.ndim != 4 or not torch.isfinite(tensor).all():
            raise ValueError(f"Features invalides ({context}, {layer})")


def _fit_stats(variant, reference_paths, target_b2_paths, extractor, transform, factor,
               stats_dir, condition):
    source_path = stats_dir / "source_stats.pt"
    if variant in ("b2_a", "b2_b"):
        if source_path.exists():
            source = torch.load(source_path, map_location="cpu", weights_only=True)
        else:
            source = compute_feature_stats(reference_paths, extractor)
            _save_stats(source_path, source)
        if variant == "b2_b":
            return source, None, None
        target_path = stats_dir / f"target_b2_{condition}.pt"
        if target_path.exists():
            target = torch.load(target_path, map_location="cpu", weights_only=True)
        else:
            target = compute_feature_stats(
                target_b2_paths, extractor, lambda image: transform(image, factor)
            )
            _save_stats(target_path, target)
        return source, target, None

    target_path = stats_dir / f"target_b2_{condition}.pt"
    if source_path.exists():
        source = torch.load(source_path, map_location="cpu", weights_only=True)
    else:
        source = covariance_stats(reference_paths, extractor)
        _save_stats(source_path, source)
    if target_path.exists():
        target = torch.load(target_path, map_location="cpu", weights_only=True)
    else:
        target = covariance_stats(
            target_b2_paths, extractor, lambda image: transform(image, factor)
        )
        _save_stats(target_path, target)
    return source, target, make_alignment(source, target)


def _align(variant, features, source, target, coral_params):
    if variant == "b2_a":
        return align_features(features, source, target)
    if variant == "b2_b":
        return align_features_b2b(features, source)
    return align_coral(features, coral_params)


def run_category_calibration(category, *, alpha=ALPHA, seed=SEED, progress=True):
    """Run/resume all 25 conditions x 3 B2 variants on target_b3 only."""
    category = str(category).lower()
    if category not in CATEGORIES:
        raise ValueError(f"Unknown category: {category}")
    groups = verified_splits(category)
    reference, target_b2, target_b3 = (
        groups["reference"], groups["target_b2"], groups["target_b3"]
    )
    if {p.resolve() for p in target_b2} & {p.resolve() for p in target_b3}:
        raise ValueError("Leakage between target_b2 and target_b3")

    bank_path = ARTIFACTS_DIR / f"{category}_memory_bank.pt"
    bank_hash_before = _sha256(bank_path)
    memory_bank = torch.load(bank_path, map_location="cpu", weights_only=True)
    if memory_bank.ndim != 2 or memory_bank.shape[1] != 384 or not torch.isfinite(memory_bank).all():
        raise ValueError(f"Invalid existing Vanilla memory bank: {bank_path}")
    knn = fit_knn(memory_bank)
    extractor = load_feature_extractor()

    root = RESULTS_DIR / "b2_b3" / category
    for variant in VARIANTS:
        (root / variant / "checkpoints").mkdir(parents=True, exist_ok=True)
        (root / variant / "alignment_stats").mkdir(parents=True, exist_ok=True)
        (root / variant / "figures").mkdir(parents=True, exist_ok=True)
    condition_rows = [
        (name, float(factor), transform, _condition_slug(name, factor))
        for name, (transform, factors) in TRANSFORMATIONS.items() for factor in factors
    ]
    config = {
        "schema_version": 1, "category": category, "methods": METHOD_NAMES,
        "alpha": float(alpha), "seed": int(seed), "conditions": [
            {"transformation": name, "factor": factor} for name, factor, _, _ in condition_rows
        ],
        "source_split": "reference", "target_fit_split": "target_b2",
        "calibration_split": "target_b3", "test_used": False,
        "counts": {"reference": len(reference), "target_b2": len(target_b2),
                   "target_b3": len(target_b3)},
        "backbone": "Torchvision ResNet18_Weights.DEFAULT (IMAGENET1K_V1)",
        "features": ["layer2", "layer3"], "input_size": [224, 224],
        "memory_bank_path": _path_text(bank_path), "memory_bank_sha256": bank_hash_before,
        "memory_bank_rebuilt": False, "scoring": "max Euclidean distance to 1-NN over 784 pooled patches",
        "threshold_rule": "k=ceil((n+1)*(1-alpha)); kth ascending score; +inf if k>n",
        "decision_rule": "anomaly_score > threshold",
        "b2_a_low_variance": "target channel std <= 1e-4 leaves feature channel unchanged",
        "b2_b_low_variance": "per-image channel spatial std <= 1e-4 leaves feature channel unchanged",
        "coral_regularization": "ridge=max(1e-8, 1e-3*mean(diag(source_covariance))); eigh negative eigenvalues clamped to zero",
    }
    for variant in VARIANTS:
        _atomic_json(root / variant / "calibration_config.json", {**config, "variant": variant})

    records_by_variant = {v: [] for v in VARIANTS}
    thresholds_by_variant = {v: [] for v in VARIANTS}
    times_by_variant = {v: [] for v in VARIANTS}

    for transformation, factor, transform, slug in condition_rows:
        pending = [v for v in VARIANTS if not (root / v / "checkpoints" / f"{slug}.csv").exists()]
        fitted = {}
        for variant in pending:
            stats_dir = root / variant / "alignment_stats"
            source, target, coral_params = _fit_stats(
                variant, reference, target_b2, extractor, transform, factor, stats_dir, slug
            )
            fitted[variant] = (source, target, coral_params)

        frames = {}
        elapsed_start = {v: perf_counter() for v in pending}
        rows = {v: [] for v in pending}
        for image_path in (target_b3 if pending else []):
            image = transform(load_image(image_path), factor)
            raw_features = extract_features(preprocess_image(image), extractor)
            _finite_features(raw_features, f"{category}/{slug}/{image_path.name}")
            relpath = _path_text(image_path)
            for variant in pending:
                source, target, params = fitted[variant]
                aligned = _align(variant, raw_features, source, target, params)
                _finite_features(aligned, f"{variant}/{slug}/{image_path.name}")
                score, patch_scores = score_patches(features_to_patches(aligned), knn)
                if not math.isfinite(score) or not np.isfinite(patch_scores).all():
                    raise ValueError(f"Non-finite score for {variant}/{slug}/{image_path}")
                rows[variant].append({
                    "category": category, "variant": variant, "method": METHOD_NAMES[variant],
                    "transformation": transformation, "factor": factor, "alpha": float(alpha),
                    "n": len(target_b3), "rank": conformal_order_rank(len(target_b3), alpha),
                    "seed": int(seed), "image": image_path.name, "path": relpath,
                    "score": score,
                })

        for variant in VARIANTS:
            checkpoint = root / variant / "checkpoints" / f"{slug}.csv"
            if variant in pending:
                elapsed = perf_counter() - elapsed_start[variant]
                frames[variant] = pd.DataFrame(rows[variant])
                frames[variant]["elapsed_seconds"] = elapsed
                _atomic_csv(checkpoint, frames[variant])
            else:
                frame = pd.read_csv(checkpoint, dtype={"path": "string", "image": "string"})
                expected = {_path_text(p) for p in target_b3}
                if (len(frame) != len(expected) or set(frame.path.astype(str)) != expected
                    or frame.path.duplicated().any() or not np.isfinite(frame.score).all()
                    or frame.category.ne(category).any()
                    or not frame.variant.eq(variant).all()
                    or not frame.method.eq(METHOD_NAMES[variant]).all()
                    or not frame.transformation.eq(transformation).all()
                    or not np.allclose(frame.factor, factor, rtol=0, atol=1e-12)
                    or not np.allclose(frame.alpha, float(alpha), rtol=0, atol=1e-12)
                    or not frame.n.eq(len(target_b3)).all()
                    or not frame["rank"].eq(conformal_order_rank(len(target_b3), alpha)).all()
                    or not frame.seed.eq(int(seed)).all()
                    or not frame.image.eq(frame.path.map(lambda value: Path(value).name)).all()):
                    raise ValueError(f"Invalid or misaligned checkpoint: {checkpoint}")
                frames[variant] = frame
                elapsed = float(frame.elapsed_seconds.iloc[0])
            frame = frames[variant]
            threshold = conformal_threshold(frame.score.to_numpy(), alpha)
            rank = conformal_order_rank(len(frame), alpha)
            records_by_variant[variant].append(frame)
            thresholds_by_variant[variant].append({
                "category": category, "variant": variant, "method": METHOD_NAMES[variant],
                "transformation": transformation, "factor": factor, "alpha": float(alpha),
                "n": len(frame), "rank_ascending_1based": rank,
                "threshold": json_safe_threshold(threshold),
                "threshold_is_infinite": math.isinf(threshold),
                "decision_rule": "anomaly_score > threshold", "seed": int(seed),
            })
            times_by_variant[variant].append({
                "category": category, "variant": variant, "transformation": transformation,
                "factor": factor, "n": len(frame), "elapsed_seconds": elapsed,
                "scope": "shared target_b3 feature extraction plus scoring for all three B2 variants; excludes B2 statistic fitting and model/bank loading; not additive across variants",
                "seed": int(seed),
            })
        if progress:
            print(f"{category}: {slug} terminé ({len(target_b3)} images, B2-A/B/C)", flush=True)

    for variant in VARIANTS:
        out = root / variant
        scores = pd.concat(records_by_variant[variant], ignore_index=True)
        thresholds = pd.DataFrame(thresholds_by_variant[variant])
        times = pd.DataFrame(times_by_variant[variant])
        _atomic_csv(out / "calibration_scores.csv", scores)
        _atomic_csv(out / "conformal_thresholds.csv", thresholds)
        _atomic_csv(out / "calibration_time.csv", times)
        _atomic_json(out / "alignment_stats" / "provenance.json", {
            "source_split": "reference", "target_fit_split": "target_b2",
            "calibration_split": "target_b3", "reference_paths": [_path_text(p) for p in reference],
            "target_b2_paths": [_path_text(p) for p in target_b2],
            "target_b3_paths": [_path_text(p) for p in target_b3],
            "fit_per_condition": variant in ("b2_a", "b2_c"),
            "variant_b2_b": "source reference stats plus per-image spatial statistics; no target batch fit",
        })
    if _sha256(bank_path) != bank_hash_before:
        raise RuntimeError("Existing memory bank changed during calibration")
    return {v: {
        "scores": pd.read_csv(root / v / "calibration_scores.csv"),
        "thresholds": pd.read_csv(root / v / "conformal_thresholds.csv"),
        "times": pd.read_csv(root / v / "calibration_time.csv"),
    } for v in VARIANTS}


def run_all_calibrations(progress=True):
    return {category: run_category_calibration(category, progress=progress) for category in CATEGORIES}
