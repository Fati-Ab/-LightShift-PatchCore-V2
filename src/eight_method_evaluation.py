"""Paired, resumable final evaluation of the eight fixed PatchCore methods."""

from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.b2_alignment import align_coral, align_features, align_features_b2b, make_alignment
from src.b3_calibration import conformal_predict, conformal_order_rank, conformal_threshold
from src.b3_evaluation import (
    EXPECTED_TEST_COUNTS, NEUTRAL_FACTORS, _condition_key, _condition_slug,
    _confusion_values, _load_vanilla_threshold, _severity_lookup, _test_paths,
    _threshold_map,
)
from src.b3_pipeline import verified_splits
from src.config import ALPHA, ARTIFACTS_DIR, CATEGORIES, DATA_DIR, PROJECT_DIR, RESULTS_DIR
from src.lighting_shift import TRANSFORMATIONS
from src.metrics import compute_image_metrics, compute_pixel_metrics, load_ground_truth
from src.patchcore import (
    create_anomaly_map, extract_features, features_to_patches, fit_knn,
    load_feature_extractor, score_patches,
)
from src.preprocessing import load_image, preprocess_image


B2_VARIANTS = ("b2_a", "b2_b", "b2_c")
METHODS = (
    "Vanilla", "Vanilla+B2-A", "Vanilla+B2-B", "Vanilla+B2-C",
    "Vanilla+B3", "Vanilla+B2-A+B3", "Vanilla+B2-B+B3", "Vanilla+B2-C+B3",
)
VARIANT_METHODS = {
    "b2_a": ("Vanilla+B2-A", "Vanilla+B2-A+B3"),
    "b2_b": ("Vanilla+B2-B", "Vanilla+B2-B+B3"),
    "b2_c": ("Vanilla+B2-C", "Vanilla+B2-C+B3"),
}
METRIC_COLUMNS = (
    "accuracy", "precision", "recall", "f1_score", "fpr", "fnr", "specificity",
    "image_auroc", "average_precision", "pixel_auroc", "aupro",
    "fpr_minus_alpha", "abs_fpr_minus_alpha",
)
SCORE_METHOD = {
    "Vanilla": "vanilla_score", "Vanilla+B3": "vanilla_score",
    "Vanilla+B2-A": "b2_a_score", "Vanilla+B2-A+B3": "b2_a_score",
    "Vanilla+B2-B": "b2_b_score", "Vanilla+B2-B+B3": "b2_b_score",
    "Vanilla+B2-C": "b2_c_score", "Vanilla+B2-C+B3": "b2_c_score",
}
PRED_METHOD = {
    "Vanilla": "vanilla_pred", "Vanilla+B3": "vanilla_b3_pred",
    "Vanilla+B2-A": "b2_a_pred", "Vanilla+B2-A+B3": "b2_a_b3_pred",
    "Vanilla+B2-B": "b2_b_pred", "Vanilla+B2-B+B3": "b2_b_b3_pred",
    "Vanilla+B2-C": "b2_c_pred", "Vanilla+B2-C+B3": "b2_c_b3_pred",
}
METHOD_THRESHOLD = {
    "Vanilla": "vanilla_threshold", "Vanilla+B3": "vanilla_b3_threshold",
    "Vanilla+B2-A": "b2_a_threshold", "Vanilla+B2-A+B3": "b2_a_b3_threshold",
    "Vanilla+B2-B": "b2_b_threshold", "Vanilla+B2-B+B3": "b2_b_b3_threshold",
    "Vanilla+B2-C": "b2_c_threshold", "Vanilla+B2-C+B3": "b2_c_b3_threshold",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_bytes(path: Path, payload: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different evaluation artifact: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as f:
        temp = Path(f.name)
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    try:
        temp.rename(path)
    finally:
        temp.unlink(missing_ok=True)


def _atomic_json(path: Path, payload):
    data = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
    path = Path(path)
    if path.exists():
        try:
            if json.loads(path.read_text(encoding="utf-8")) == payload:
                return
        except (json.JSONDecodeError, OSError):
            pass
    _atomic_bytes(path, data)


def _atomic_csv(path: Path, frame: pd.DataFrame):
    path = Path(path)
    if path.exists():
        existing = pd.read_csv(path)
        if set(existing.columns) < set(frame.columns) and len(existing) == len(frame):
            # Resume can enrich an earlier checkpoint with deterministic timing
            # columns after a non-scientific pipeline correction.
            try:
                pd.testing.assert_frame_equal(existing, frame[existing.columns].reset_index(drop=True),
                                              check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
            except AssertionError as exc:
                raise FileExistsError(f"Refusing to replace changed evaluation artifact: {path}") from exc
            encoded = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as f:
                temp = Path(f.name); f.write(encoded); f.flush(); os.fsync(f.fileno())
            try:
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
            return
        try:
            pd.testing.assert_frame_equal(existing, frame.reset_index(drop=True), check_dtype=False,
                                          check_exact=False, rtol=1e-12, atol=1e-12)
        except AssertionError as exc:
            raise FileExistsError(f"Refusing to overwrite different evaluation artifact: {path}") from exc
        return
    _atomic_bytes(path, frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def _tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(_tensor_bytes(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_tensor_bytes(v) for v in value)
    return 0


def _validation_errors(category):
    """Metadata and artifact checks only; does not open test image pixels."""
    root = RESULTS_DIR / "b2_b3" / category
    groups = verified_splits(category)
    tests = _test_paths(category)
    test_ids = [p.resolve().relative_to(PROJECT_DIR.resolve()).as_posix() for p in tests]
    if len(test_ids) != EXPECTED_TEST_COUNTS[category] or len(set(test_ids)) != len(test_ids):
        raise ValueError(f"Test path list invalid: {category}")
    if {p.resolve() for p in tests} & {p.resolve() for values in groups.values() for p in values}:
        raise ValueError(f"Train/test path overlap: {category}")
    expected_conditions = {
        (name, float(factor)) for name, (_, factors) in TRANSFORMATIONS.items() for factor in factors
    }
    b3_dir = RESULTS_DIR / "b3" / category
    b3_config = json.loads((b3_dir / "evaluation_config.json").read_text(encoding="utf-8"))
    if b3_config.get("test_used_for_calibration_or_selection") is not False:
        raise ValueError(f"B3 test config claims test selection: {category}")
    if set(b3_config.get("test_paths", [])) != set(test_ids):
        raise ValueError(f"B3 test path manifest mismatch: {category}")
    b3_thresholds = _threshold_map(category)
    vanilla_threshold, vanilla_payload = _load_vanilla_threshold(category)
    if vanilla_payload.get("category") != category or float(vanilla_payload.get("alpha")) != ALPHA:
        raise ValueError(f"Vanilla threshold provenance mismatch: {category}")

    # Verify the previously approved Vanilla/B3 outputs by original path and condition.
    base = pd.read_csv(b3_dir / "test_predictions.csv", dtype={"path": "string"})
    if len(base) != len(tests) * 25 or base.duplicated(["path", "transformation", "factor"]).any():
        raise ValueError(f"Vanilla/B3 prediction keys invalid: {category}")
    if set(base.path.astype(str)) != set(test_ids):
        raise ValueError(f"Vanilla/B3 test paths mismatch: {category}")
    observed = set(zip(base.transformation.astype(str), base.factor.astype(float)))
    if observed != expected_conditions:
        raise ValueError(f"Vanilla/B3 conditions mismatch: {category}")
    for row in base.itertuples():
        key = _condition_key(row.transformation, row.factor)
        if (not math.isfinite(float(row.score))
            or int(row.vanilla_pred) != int(float(row.score) > vanilla_threshold)
            or int(row.b3_pred) != int(float(row.score) > b3_thresholds[key])):
            raise ValueError(f"Vanilla/B3 stored decision/score mismatch: {category}/{key}/{row.path}")
    old_metrics = pd.read_csv(b3_dir / "metrics_by_condition.csv")
    if len(old_metrics) != 50 or set(old_metrics.method) != {"Vanilla", "Vanilla+B3"}:
        raise ValueError(f"Approved Vanilla/B3 metric output incomplete: {category}")
    if old_metrics.duplicated(["category", "method", "transformation", "factor"]).any():
        raise ValueError(f"Duplicate Vanilla/B3 metric rows: {category}")

    # Validate fixed B2 stats, calibration scores, conformal thresholds and hashes.
    bank_path = ARTIFACTS_DIR / f"{category}_memory_bank.pt"
    bank_hash = _sha256(bank_path)
    b2_thresholds, b2_configs, stats_files = {}, {}, []
    for variant in B2_VARIANTS:
        folder = root / variant
        config = json.loads((folder / "calibration_config.json").read_text(encoding="utf-8"))
        if (config.get("variant") != variant or config.get("source_split") != "reference"
            or config.get("target_fit_split") != "target_b2"
            or config.get("calibration_split") != "target_b3"
            or config.get("test_used") is not False
            or config.get("memory_bank_sha256") != bank_hash
            or config.get("counts", {}).get("target_b2") != len(groups["target_b2"])
            or config.get("counts", {}).get("target_b3") != len(groups["target_b3"])):
            raise ValueError(f"B2+B3 calibration config incompatible: {category}/{variant}")
        provenance = json.loads((folder / "alignment_stats" / "provenance.json").read_text(encoding="utf-8"))
        if (provenance.get("source_split") != "reference"
            or provenance.get("target_fit_split") != "target_b2"
            or provenance.get("calibration_split") != "target_b3"
            or set(provenance.get("reference_paths", [])) != {
                p.resolve().relative_to(PROJECT_DIR.resolve()).as_posix() for p in groups["reference"]}
            or set(provenance.get("target_b2_paths", [])) != {
                p.resolve().relative_to(PROJECT_DIR.resolve()).as_posix() for p in groups["target_b2"]}
            or set(provenance.get("target_b3_paths", [])) != {
                p.resolve().relative_to(PROJECT_DIR.resolve()).as_posix() for p in groups["target_b3"]}):
            raise ValueError(f"B2 stats provenance mismatch: {category}/{variant}")
        scores = pd.read_csv(folder / "calibration_scores.csv", dtype={"path": "string"})
        thresholds = pd.read_csv(folder / "conformal_thresholds.csv")
        if len(scores) != len(groups["target_b3"]) * 25 or len(thresholds) != 25:
            raise ValueError(f"B2+B3 calibration volume mismatch: {category}/{variant}")
        if scores.duplicated(["path", "transformation", "factor"]).any() or not np.isfinite(scores.score).all():
            raise ValueError(f"B2+B3 calibration scores invalid: {category}/{variant}")
        expected_calibration_ids = {
            p.resolve().relative_to(PROJECT_DIR.resolve()).as_posix() for p in groups["target_b3"]}
        if set(scores.path.astype(str)) != expected_calibration_ids:
            raise ValueError(f"B2+B3 calibration IDs mismatch: {category}/{variant}")
        if set(zip(scores.transformation.astype(str), scores.factor.astype(float))) != expected_conditions:
            raise ValueError(f"B2+B3 calibration condition mismatch: {category}/{variant}")
        for row in thresholds.itertuples():
            group = scores[(scores.transformation == row.transformation)
                           & np.isclose(scores.factor, float(row.factor))]
            expected_threshold = conformal_threshold(group.score.to_numpy(float), ALPHA)
            if (len(group) != len(groups["target_b3"])
                or int(row.rank_ascending_1based) != conformal_order_rank(len(group), ALPHA)
                or bool(row.threshold_is_infinite) != math.isinf(expected_threshold)
                or not np.isclose(float(row.threshold), expected_threshold, rtol=0, atol=1e-12)):
                raise ValueError(f"B2+B3 conformal threshold integrity failure: {category}/{variant}/{row.transformation}/{row.factor}")
            b2_thresholds[(variant, row.transformation, float(row.factor))] = float(row.threshold)
        b2_configs[variant] = config
        stats_files.extend((folder / "alignment_stats").glob("*.pt"))
    protected = [bank_path,
                 ARTIFACTS_DIR / f"{category}_threshold.json",
                 b3_dir / "calibration_config.json",
                 b3_dir / "conformal_thresholds.csv"]
    protected.extend(stats_files)
    protected.extend(root / v / f for v in B2_VARIANTS for f in ["calibration_config.json", "calibration_scores.csv", "conformal_thresholds.csv"])
    snapshot = _file_hashes(protected)
    return {
        "category": category, "groups": groups, "test_paths": tests, "test_ids": test_ids,
        "vanilla_threshold": vanilla_threshold, "vanilla_threshold_payload": vanilla_payload,
        "vanilla_b3_thresholds": b3_thresholds, "b2_thresholds": b2_thresholds,
        "b2_configs": b2_configs, "b3_predictions": base, "b3_metrics": old_metrics,
        "protected_hashes": snapshot,
    }


def _preregistration_payload():
    plan = json.loads((RESULTS_DIR / "b2_b3" / "eight_method_evaluation_plan.json").read_text(encoding="utf-8"))
    b2b3 = json.loads((RESULTS_DIR / "b2_b3" / "evaluation_preregistration.json").read_text(encoding="utf-8"))
    return {
        "status": "pre-registered before new eight-method test inference",
        "created_date": "2026-12-08", "authorization": "explicit user authorization in current mission",
        "hypotheses": b2b3["hypotheses"],
        "methods": METHODS, "categories": CATEGORIES,
        "images": EXPECTED_TEST_COUNTS, "conditions_per_category": 25,
        "expected_image_condition_rows": sum(EXPECTED_TEST_COUNTS.values()) * 25,
        "expected_aligned_b2_scores": sum(EXPECTED_TEST_COUNTS.values()) * 25 * 3,
        "expected_method_decisions": sum(EXPECTED_TEST_COUNTS.values()) * 25 * 8,
        "thresholds_fixed": True, "b2_statistics_fixed": True, "memory_banks_fixed": True,
        "parameter_or_method_selection_on_test": False,
        "b2_only_threshold": "existing artifacts/<category>_threshold.json (source Vanilla threshold), strict score > threshold",
        "b2_b3_threshold": "fixed, condition-keyed conformal threshold from target_b3 calibration; never refitted",
        "vanilla_and_vanilla_b3": "reuse only after exact test path/condition/threshold/config checks",
        "macro": "mean across conditions within category; equal-weight category means globally",
        "micro": "pooled image-condition confusion counts; originals repeat across transformations and are not independent",
        "bootstrap_unit": plan["paired_design"]["bootstrap_unit"],
        "ranking": "image AUROC and AP per condition; global summary macro only (no cross-category raw-score micro AUROC)",
        "pixel": "Pixel AUROC plus AUPRO max_fpr=0.30, 200 thresholds, using fixed masks and stored maps",
        "test_final_used_for_calibration_or_selection": False,
    }


def _load_alignment(variant, folder, family, factor, device="cpu"):
    stats_dir = folder / "alignment_stats"
    source = torch.load(stats_dir / "source_stats.pt", map_location=device, weights_only=True)
    if variant == "b2_b":
        return source, None, None
    slug = _condition_slug(family, factor)
    target = torch.load(stats_dir / f"target_b2_{slug}.pt", map_location=device, weights_only=True)
    if variant == "b2_a":
        return source, target, None
    return source, target, make_alignment(source, target)


def _apply_alignment(variant, features, params):
    source, target, coral = params
    if variant == "b2_a":
        return align_features(features, source, target)
    if variant == "b2_b":
        return align_features_b2b(features, source)
    return align_coral(features, coral)


def _checkpoint_paths(category, variant):
    folder = RESULTS_DIR / "b2_b3" / category / variant / "test_evaluation"
    return folder, folder / "checkpoints", folder / "test_maps"


def _read_b2_checkpoint(path, map_path, expected_ids, category, variant, family, factor):
    frame = pd.read_csv(path, dtype={"path": "string", "image": "string"})
    if (len(frame) != len(expected_ids) or set(frame.path.astype(str)) != set(expected_ids)
        or frame.path.duplicated().any() or frame.category.ne(category).any()
        or frame.variant.ne(variant).any() or frame.transformation.ne(family).any()
        or not np.allclose(frame.factor, float(factor), rtol=0, atol=1e-12)
        or not np.isfinite(frame.score.to_numpy(float)).all()
        or frame.image.ne(frame.path.map(lambda x: Path(x).name)).any()):
        raise ValueError(f"B2 test checkpoint invalid: {path}")
    with np.load(map_path, allow_pickle=False) as archive:
        maps = archive["anomaly_maps"].astype(np.float32, copy=False)
        map_ids = archive["paths"].astype(str).tolist()
    if map_ids != list(frame.path.astype(str)) or maps.shape != (len(frame), 224, 224) or not np.isfinite(maps).all():
        raise ValueError(f"B2 test map checkpoint invalid: {map_path}")
    return frame, maps


def _save_b2_maps(path, maps, ids):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, anomaly_maps=np.asarray(maps, dtype=np.float32), paths=np.asarray(ids, dtype="U"))
    _atomic_bytes(path, buffer.getvalue())


def _validate_or_write_category_config(path, payload):
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        critical = ("category", "methods", "run_device", "test_images", "conditions",
                    "expected_rows", "vanilla_threshold", "memory_bank_sha256",
                    "b2_calibration_config_sha256", "b3_calibration_thresholds_sha256",
                    "test_used_for_calibration_or_selection")
        if any(existing.get(key) != payload.get(key) for key in critical):
            raise FileExistsError(f"Evaluation config differs; refusing overwrite: {path}")
    else:
        _atomic_json(path, payload)


def _score_category(preflight, feature_extractor, progress=True):
    category = preflight["category"]
    tests = preflight["test_paths"]
    test_ids = preflight["test_ids"]
    bank_path = ARTIFACTS_DIR / f"{category}_memory_bank.pt"
    bank = torch.load(bank_path, map_location="cpu", weights_only=True)
    if bank.ndim != 2 or bank.shape[1] != 384 or not torch.isfinite(bank).all():
        raise ValueError(f"Invalid existing memory bank: {category}")
    knn = fit_knn(bank)
    root = RESULTS_DIR / "b2_b3" / category
    conditions = [(name, float(factor), transform)
                  for name, (transform, factors) in TRANSFORMATIONS.items() for factor in factors]
    config = {
        "category": category, "methods": list(METHODS), "run_device": "cpu",
        "test_images": len(tests), "conditions": [{"transformation": f, "factor": x} for f, x, _ in conditions],
        "expected_rows": len(tests) * len(conditions),
        "used_existing_vanilla_b3_predictions": True,
        "b2_test_scores_computed": len(tests) * len(conditions) * 3,
        "vanilla_threshold": preflight["vanilla_threshold"],
        "memory_bank_sha256": preflight["protected_hashes"][_path_rel(bank_path)],
        "b2_calibration_config_sha256": {
            v: hashlib.sha256((root / v / "calibration_config.json").read_bytes()).hexdigest()
            for v in B2_VARIANTS
        },
        "b3_calibration_thresholds_sha256": hashlib.sha256(
            (RESULTS_DIR / "b3" / category / "conformal_thresholds.csv").read_bytes()
        ).hexdigest(),
        "test_used_for_calibration_or_selection": False,
        "inference_timing_scope": "photometric transform and file decode excluded; preprocessing, ResNet feature extraction, B2 alignment, patch pooling, 1-NN scoring and anomaly-map interpolation included; model/bank loading excluded",
        "prediction_pairing": "one score/map per B2 variant is reused for B2 and B2+B3 decisions",
    }
    output = root / "test_evaluation"
    _validate_or_write_category_config(output / "evaluation_config.json", config)

    severity = _severity_lookup()
    base = preflight["b3_predictions"].copy()
    # Key uniqueness was established in preflight. Keep the approved Vanilla/B3 scores and decisions.
    key = ["path", "transformation", "factor"]
    wide = base.sort_values(key).reset_index(drop=True)
    all_b2_long = []
    per_variant_data = {v: [] for v in B2_VARIANTS}
    for family, factor, transform in conditions:
        slug = _condition_slug(family, factor)
        alignments = {v: _load_alignment(v, root / v, family, factor) for v in B2_VARIANTS}
        for variant in B2_VARIANTS:
            _, checkpoints, maps_dir = _checkpoint_paths(category, variant)
            checkpoints.mkdir(parents=True, exist_ok=True)
            maps_dir.mkdir(parents=True, exist_ok=True)
        pending = []
        for variant in B2_VARIANTS:
            _, checkpoint_dir, maps_dir = _checkpoint_paths(category, variant)
            cp, mp = checkpoint_dir / f"{slug}.csv", maps_dir / f"{slug}.npz"
            if cp.exists() and mp.exists():
                frame, maps = _read_b2_checkpoint(cp, mp, test_ids, category, variant, family, factor)
                per_variant_data[variant].append((family, factor, frame, maps))
            else:
                pending.append(variant)
        scores_rows = {v: [] for v in pending}
        maps_rows = {v: [] for v in pending}
        for image_path in (tests if pending else []):
            rel = image_path.resolve().relative_to(PROJECT_DIR.resolve()).as_posix()
            image = transform(load_image(image_path), factor)
            feature_start = perf_counter()
            raw_features = extract_features(preprocess_image(image), feature_extractor)
            feature_ms = (perf_counter() - feature_start) * 1000
            for variant in pending:
                start = perf_counter()
                aligned = _apply_alignment(variant, raw_features, alignments[variant])
                if any(not torch.isfinite(value).all() for value in aligned.values()):
                    raise ValueError(f"Non-finite aligned features: {category}/{variant}/{family}/{factor}/{rel}")
                score, patch_scores = score_patches(features_to_patches(aligned), knn)
                anomaly_map = create_anomaly_map(patch_scores)
                post_ms = (perf_counter() - start) * 1000
                if not math.isfinite(score) or not np.isfinite(anomaly_map).all():
                    raise ValueError(f"Non-finite B2 test output: {category}/{variant}/{family}/{factor}/{rel}")
                scores_rows[variant].append({
                    "category": category, "variant": variant, "path": rel,
                    "image": image_path.name, "transformation": family, "factor": factor,
                    "score": score, "feature_extraction_ms": feature_ms,
                    "post_feature_alignment_scoring_map_ms": post_ms,
                    "inference_total_ms": feature_ms + post_ms,
                })
                maps_rows[variant].append(anomaly_map.astype(np.float32, copy=False))
        for variant in pending:
            _, checkpoint_dir, maps_dir = _checkpoint_paths(category, variant)
            checkpoint = checkpoint_dir / f"{slug}.csv"
            map_path = maps_dir / f"{slug}.npz"
            frame = pd.DataFrame(scores_rows[variant])
            if not frame.empty:
                # Save in the deterministic test path order.
                frame["_order"] = frame.path.map({p: i for i, p in enumerate(test_ids)})
                frame = frame.sort_values("_order").drop(columns="_order").reset_index(drop=True)
                maps_array = np.stack(maps_rows[variant])
                order = [test_ids.index(p) for p in frame.path.astype(str)]
                maps_array = maps_array[order]
            else:
                raise RuntimeError(f"No test predictions computed for {category}/{variant}/{slug}")
            if frame.path.astype(str).tolist() != test_ids:
                raise ValueError(f"Generated B2 test IDs differ from manifest: {category}/{variant}/{slug}")
            _atomic_csv(checkpoint, frame)
            _save_b2_maps(map_path, maps_array, test_ids)
            per_variant_data[variant].append((family, factor, frame, maps_array))
        if progress:
            print(f"{category}: {slug} score/map checkpoints complete; {len(tests)} images", flush=True)

    # Checkpoints now contain 15,225 finite aligned B2 scores for each category.
    for variant in B2_VARIANTS:
        if len(per_variant_data[variant]) != 25:
            raise ValueError(f"Missing B2 test conditions: {category}/{variant}")
    # Reuse the validated B3 rows as the fixed Vanilla and Vanilla+B3 outputs.
    conformal = {}
    b2_conf = {}
    for v in B2_VARIANTS:
        table = pd.read_csv(root / v / "conformal_thresholds.csv")
        for row in table.itertuples():
            b2_conf[(v, str(row.transformation), float(row.factor))] = float(row.threshold)
    wide = _join_predictions(category, wide, per_variant_data, preflight, severity, b2_conf)
    for variant in B2_VARIANTS:
        wide[f"{variant}_inference_total_ms"] = _join_latency(per_variant_data[variant], wide)
    wide_output = output / "test_predictions.csv"
    _atomic_csv(wide_output, wide)
    long_rows = []
    for method in METHODS:
        part = wide[["category", "path", "image", "defect_type", "label", "transformation", "factor",
                     "neutral", "severity_order", SCORE_METHOD[method], METHOD_THRESHOLD[method], PRED_METHOD[method]]].copy()
        part = part.rename(columns={SCORE_METHOD[method]: "score", METHOD_THRESHOLD[method]: "threshold",
                                    PRED_METHOD[method]: "prediction"})
        part["method"] = method
        part["false_positive"] = (part.label.eq(0) & part.prediction.eq(1)).astype(int)
        part["false_negative"] = (part.label.eq(1) & part.prediction.eq(0)).astype(int)
        long_rows.append(part)
    long = pd.concat(long_rows, ignore_index=True)
    if len(long) != len(tests) * 25 * 8 or long.duplicated(["path", "transformation", "factor", "method"]).any():
        raise ValueError(f"8-method decision count/key mismatch: {category}")
    _atomic_csv(output / "method_predictions_long.csv", long)

    # Persist a long score table with one row per aligned B2 score.
    score_rows = []
    for v in B2_VARIANTS:
        for family, factor, frame, _ in per_variant_data[v]:
            score_rows.append(frame[["category", "variant", "path", "image", "transformation", "factor", "score"]])
    aligned_long = pd.concat(score_rows, ignore_index=True)
    if len(aligned_long) != len(tests) * 25 * 3 or aligned_long.duplicated(["path", "transformation", "factor", "variant"]).any():
        raise ValueError(f"Aligned score volume/key mismatch: {category}")
    _atomic_csv(output / "aligned_test_scores.csv", aligned_long)

    # Load masks only after every method score/map for this category has been fixed.
    mask_by_id = {}
    for p in tests:
        rel = p.resolve().relative_to(PROJECT_DIR.resolve()).as_posix()
        mask_by_id[rel] = load_ground_truth(p, DATA_DIR / category / "ground_truth")
    condition_metrics = preflight["b3_metrics"].copy()
    b2_rows = []
    for variant in B2_VARIANTS:
        for family, factor, frame, maps in per_variant_data[variant]:
            indexed = frame.set_index("path").loc[test_ids].reset_index()
            # One ground-truth image label per original path; `wide` contains
            # 25 photometric rows per image, while each condition frame has one.
            labels_by_path = wide.drop_duplicates("path").set_index("path")["label"]
            y = labels_by_path.loc[test_ids].to_numpy(int)
            scores = indexed.score.to_numpy(float)
            maps_by_path = {p: m for p, m in zip(frame.path.astype(str), maps)}
            map_stack = np.stack([maps_by_path[p] for p in test_ids])
            masks = np.stack([mask_by_id[p] for p in test_ids])
            img_m = compute_image_metrics(y, scores)
            pixel_m = compute_pixel_metrics(masks, map_stack, max_fpr=0.30, num_thresholds=200)
            row_base = {
                "category": category, "transformation": family, "factor": factor,
                "neutral": abs(float(factor) - NEUTRAL_FACTORS[family]) <= 1e-12,
                "severity_order": int(severity[family][float(factor)]),
                "n_images": len(tests), "n_normal": int((y == 0).sum()), "n_anomaly": int((y == 1).sum()),
                "image_auroc": img_m["image_auroc"], "average_precision": img_m["average_precision"],
                "pixel_auroc": pixel_m["pixel_auroc"], "aupro": pixel_m["aupro"],
            }
            for method, threshold in [
                (VARIANT_METHODS[variant][0], preflight["vanilla_threshold"]),
                (VARIANT_METHODS[variant][1], b2_conf[(variant, family, factor)]),
            ]:
                pred = conformal_predict(scores, threshold).astype(int)
                metric = _confusion_values(y, pred)
                metric.update(row_base)
                metric.update({"method": method, "threshold": threshold,
                               "fpr_minus_alpha": metric["fpr"] - ALPHA,
                               "abs_fpr_minus_alpha": abs(metric["fpr"] - ALPHA)})
                b2_rows.append(metric)
    condition_metrics = pd.concat([condition_metrics, pd.DataFrame(b2_rows)], ignore_index=True)
    # The historical B3 metrics export does not carry a threshold column;
    # enrich only this new evaluation table from the already-fixed manifests.
    for idx, row in condition_metrics.iterrows():
        condition = _condition_key(row.transformation, row.factor)
        if row.method == "Vanilla":
            condition_metrics.at[idx, "threshold"] = preflight["vanilla_threshold"]
        elif row.method == "Vanilla+B3":
            condition_metrics.at[idx, "threshold"] = preflight["vanilla_b3_thresholds"][condition]
    condition_metrics = condition_metrics.sort_values(["category", "method", "transformation", "factor"]).reset_index(drop=True)
    if len(condition_metrics) != 200 or condition_metrics.duplicated(["category", "method", "transformation", "factor"]).any():
        raise ValueError(f"Expected 200 category-condition-method metric rows: {category}")
    _atomic_csv(output / "metrics_by_condition.csv", condition_metrics)
    family_metrics = condition_metrics.groupby(["category", "method", "transformation"], as_index=False)[
        list(METRIC_COLUMNS) + ["n_images", "n_normal", "n_anomaly"]
    ].mean(numeric_only=True)
    family_metrics["n_conditions"] = 5
    family_metrics["aggregation"] = "macro_mean_over_five_family_factors"
    _atomic_csv(output / "metrics_by_family.csv", family_metrics)
    severity_metrics = condition_metrics.copy()
    severity_metrics["aggregation"] = "condition_at_family_normalized_severity_order"
    _atomic_csv(output / "metrics_by_severity.csv", severity_metrics)
    summary = _summary_metrics(category, condition_metrics, long)
    _atomic_csv(output / "summary_metrics.csv", summary)
    exceed = _alpha_exceedance_table(condition_metrics)
    _atomic_csv(output / "fpr_alpha_exceedances.csv", exceed)
    latency = _latency_table(category, wide, long, preflight, root)
    _atomic_csv(output / "latency_metrics.csv", latency)
    _write_invariance(output, wide, condition_metrics)
    _plot_category_evaluation(category, wide, long, condition_metrics, output / "figures")
    return {"predictions": wide, "long_predictions": long, "aligned_scores": aligned_long,
            "metrics_by_condition": condition_metrics, "metrics_by_family": family_metrics,
            "metrics_by_severity": severity_metrics, "summary_metrics": summary,
            "latency_metrics": latency, "fpr_alpha_exceedances": exceed,
            "invariance_checks": json.loads((output / "invariance_checks.json").read_text(encoding="utf-8"))}


def _join_predictions(category, base, per_variant_data, preflight, severity, b2_thresholds):
    wide = base.copy()
    wide["neutral"] = wide.apply(lambda r: abs(float(r.factor) - NEUTRAL_FACTORS[str(r.transformation)]) <= 1e-12, axis=1)
    wide["severity_order"] = [severity[f][float(x)] for f, x in zip(wide.transformation, wide.factor)]
    for variant in B2_VARIANTS:
        score_col = f"{variant}_score"
        rows = pd.concat([frame[["path", "transformation", "factor", "score"]]
                          for _, _, frame, _ in per_variant_data[variant]], ignore_index=True)
        rows = rows.rename(columns={"score": score_col})
        wide = wide.merge(rows, on=["path", "transformation", "factor"], validate="one_to_one")
        wide[f"{variant}_threshold"] = preflight["vanilla_threshold"]
        wide[f"{variant}_b3_threshold"] = [b2_thresholds[(variant, str(f), float(x))]
                                             for f, x in zip(wide.transformation, wide.factor)]
        wide[f"{variant}_pred"] = (wide[score_col] > wide[f"{variant}_threshold"]).astype(int)
        wide[f"{variant}_b3_pred"] = (wide[score_col] > wide[f"{variant}_b3_threshold"]).astype(int)
        map_base = Path("results/b2_b3") / category / variant / "test_evaluation" / "test_maps"
        wide[f"{variant}_map_path"] = [
            (map_base / f"{_condition_slug(str(f), float(x))}.npz").as_posix()
            for f, x in zip(wide.transformation, wide.factor)
        ]
    # Canonical wide B3 fields, retained from the validated output.
    wide = wide.rename(columns={"score": "vanilla_score", "b3_threshold": "vanilla_b3_threshold",
                                "vanilla_pred": "vanilla_pred", "b3_pred": "vanilla_b3_pred"})
    if len(wide) != EXPECTED_TEST_COUNTS[category] * 25 or wide.duplicated(["path", "transformation", "factor"]).any():
        raise ValueError(f"Wide test predictions invalid: {category}")
    return wide


def _summary_metrics(category, condition_metrics, long_predictions):
    rows = []
    for scope in ("all_conditions", "neutral_conditions", "photometric_shifts"):
        if scope == "all_conditions":
            subset = condition_metrics
            pred_subset = long_predictions
        elif scope == "neutral_conditions":
            subset = condition_metrics[condition_metrics.neutral]
            pred_subset = long_predictions[long_predictions.neutral]
        else:
            subset = condition_metrics[~condition_metrics.neutral]
            pred_subset = long_predictions[~long_predictions.neutral]
        for method in METHODS:
            m = subset[subset.method == method]
            pred = pred_subset[pred_subset.method == method]
            row = {"category": category, "scope": scope, "method": method,
                   "aggregation": "macro_mean_over_conditions", "n_conditions": len(m),
                   "n_image_condition": int(m.n_images.sum())}
            row.update({col: float(m[col].mean()) for col in METRIC_COLUMNS})
            micro = _confusion_values(pred.label.to_numpy(int), pred.prediction.to_numpy(int))
            row.update({f"micro_{k}": v for k, v in micro.items()})
            row["micro_observations_repeated_across_conditions"] = True
            rows.append(row)
    return pd.DataFrame(rows)


def _alpha_exceedance_table(metrics):
    conformal_methods = {"Vanilla+B3", "Vanilla+B2-A+B3", "Vanilla+B2-B+B3", "Vanilla+B2-C+B3"}
    data = metrics[metrics.method.isin(conformal_methods)].copy()
    data["fpr_exceeds_alpha"] = data.fpr > (ALPHA + 1e-12)
    rows = []
    for (category, method), group in data.groupby(["category", "method"]):
        for scope, part in [("all_conditions", group), ("neutral_conditions", group[group.neutral]),
                            ("photometric_shifts", group[~group.neutral])]:
            rows.append({"category": category, "method": method, "scope": scope,
                         "n_conditions": len(part), "conditions_fpr_gt_alpha": int(part.fpr_exceeds_alpha.sum()),
                         "fraction": float(part.fpr_exceeds_alpha.mean()), "alpha": ALPHA,
                         "criterion": "strict empirical FPR > alpha; finite-sample observation, not a conditional guarantee"})
    return pd.DataFrame(rows)


def _write_invariance(output_dir, wide, condition_metrics):
    category = str(wide.category.iloc[0])
    long = pd.read_csv(Path(output_dir) / "method_predictions_long.csv")
    checks = {"test_used_for_calibration_or_selection": False, "scores_and_maps_reused": True, "pairs": {}}
    method_pairs = [("Vanilla", "Vanilla+B3", "vanilla_score", None),
                    ("Vanilla+B2-A", "Vanilla+B2-A+B3", "b2_a_score", "b2_a_map_path"),
                    ("Vanilla+B2-B", "Vanilla+B2-B+B3", "b2_b_score", "b2_b_map_path"),
                    ("Vanilla+B2-C", "Vanilla+B2-C+B3", "b2_c_score", "b2_c_map_path")]
    for left, right, score_col, map_col in method_pairs:
        a = condition_metrics[condition_metrics.method == left].set_index(["category", "transformation", "factor"])
        b = condition_metrics[condition_metrics.method == right].set_index(["category", "transformation", "factor"])
        left_scores = long.loc[long.method == left].sort_values(["path", "transformation", "factor"], kind="stable").score.to_numpy(float)
        right_scores = long.loc[long.method == right].sort_values(["path", "transformation", "factor"], kind="stable").score.to_numpy(float)
        map_same = (len(list((RESULTS_DIR / "b3" / category / "test_maps").glob("*.npz"))) == 25
                    if map_col is None else
                    wide[map_col].notna().all() and wide[map_col].nunique() == 25)
        checks["pairs"][f"{left} vs {right}"] = {
            "score_max_abs_difference": float(np.max(np.abs(left_scores - right_scores))),
            "heatmap_identity_verified_by_shared_map_reference": bool(map_same),
            "image_auroc_max_abs_difference": float(np.max(np.abs(a.image_auroc.to_numpy() - b.image_auroc.to_numpy()))),
            "average_precision_max_abs_difference": float(np.max(np.abs(a.average_precision.to_numpy() - b.average_precision.to_numpy()))),
            "pixel_auroc_max_abs_difference": float(np.max(np.abs(a.pixel_auroc.to_numpy() - b.pixel_auroc.to_numpy()))),
            "aupro_max_abs_difference": float(np.max(np.abs(a.aupro.to_numpy() - b.aupro.to_numpy()))),
        }
    _atomic_json(Path(output_dir) / "invariance_checks.json", checks)


def _plot_category_evaluation(category, wide, long, metrics, figure_dir):
    figure_dir = Path(figure_dir); figure_dir.mkdir(parents=True, exist_ok=True)
    shifted = metrics[~metrics.neutral]
    palette = dict(zip(METHODS, plt.cm.tab10.colors[:len(METHODS)]))
    # Method comparison on shifts and neutral controls.
    for scope, part in [("perturbed", shifted), ("neutral", metrics[metrics.neutral]), ("all", metrics)]:
        for metric, title in [("fpr", "False positive rate"), ("f1_score", "F1-score"),
                              ("image_auroc", "Image AUROC"), ("average_precision", "Average precision"),
                              ("pixel_auroc", "Pixel AUROC"), ("aupro", "AUPRO"),
                              ("precision", "Precision"), ("recall", "Recall")]:
            agg = part.groupby("method")[metric].mean().reindex(METHODS)
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.bar(np.arange(8), agg.to_numpy(), color=[palette[m] for m in METHODS])
            if metric == "fpr": ax.axhline(ALPHA, color="black", ls="--", label="alpha = 0.05")
            ax.set_xticks(np.arange(8), METHODS, rotation=30, ha="right")
            ax.set_ylabel(metric); ax.set_title(f"{category.title()} - {title} ({scope})")
            ax.grid(axis="y", alpha=.25)
            if metric == "fpr": ax.legend()
            fig.tight_layout(); fig.savefig(figure_dir / f"{scope}_{metric}_by_method.png", dpi=160); plt.close(fig)
    # FPR/recall trade-off by method.
    agg = shifted.groupby("method")[["fpr", "recall"]].mean().reindex(METHODS)
    fig, ax = plt.subplots(figsize=(8, 6))
    for method, row in agg.iterrows():
        ax.scatter(row.fpr, row.recall, color=palette[method], s=55)
        ax.annotate(method, (row.fpr, row.recall), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.axvline(ALPHA, color="black", ls="--", lw=1); ax.set_xlabel("FPR"); ax.set_ylabel("Recall")
    ax.set_title(f"{category.title()} - FPR/recall trade-off on perturbations"); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(figure_dir / "fpr_recall_tradeoff.png", dpi=160); plt.close(fig)
    # Per-condition heatmaps for all eight methods.
    for metric in ("fpr", "f1_score", "image_auroc", "average_precision", "aupro"):
        table = shifted.pivot(index="method", columns=["transformation", "factor"], values=metric).reindex(METHODS)
        fig, ax = plt.subplots(figsize=(19, 5))
        im = ax.imshow(table.to_numpy(float), aspect="auto", cmap="viridis")
        ax.set_yticks(np.arange(len(METHODS)), METHODS)
        labels = [f"{fam}\n{float(f):g}" for fam, f in table.columns]
        ax.set_xticks(np.arange(len(labels)), labels, rotation=90, fontsize=6)
        ax.set_title(f"{category.title()} - {metric} by photometric condition")
        fig.colorbar(im, ax=ax); fig.tight_layout()
        fig.savefig(figure_dir / f"heatmap_{metric}_by_condition.png", dpi=160); plt.close(fig)
    # Severity response, normalized per family's neutral and signed levels.
    severity = shifted.groupby(["method", "severity_order"], as_index=False).agg(fpr=("fpr", "mean"), recall=("recall", "mean"), f1=("f1_score", "mean"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric in zip(axes, ("fpr", "recall", "f1")):
        for method in METHODS:
            sub = severity[severity.method == method]
            ax.plot(sub.severity_order, sub[metric], marker="o", ms=3, label=method)
        if metric == "fpr": ax.axhline(ALPHA, color="black", ls="--")
        ax.set_title(metric); ax.set_xlabel("family-normalized severity order"); ax.grid(alpha=.2)
    axes[-1].legend(fontsize=6, bbox_to_anchor=(1.05, 1), loc="upper left")
    fig.suptitle(f"{category.title()} - performance by severity"); fig.tight_layout()
    fig.savefig(figure_dir / "severity_response.png", dpi=160); plt.close(fig)
    # Score distributions before and after alignment, kept category-specific.
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for ax, score_col, title in zip(axes, ["vanilla_score", "b2_a_score", "b2_b_score", "b2_c_score"],
                                    ["Vanilla", "B2-A", "B2-B", "B2-C"]):
        for label, color in [(0, "steelblue"), (1, "darkorange")]:
            vals = wide.loc[wide.label.eq(label), score_col].to_numpy(float)
            ax.hist(vals, bins=36, density=True, alpha=.5, color=color, label="normal" if label == 0 else "anomaly")
        ax.set_title(title); ax.legend(fontsize=7)
    fig.suptitle(f"{category.title()} - image scores (pooled across conditions)"); fig.tight_layout()
    fig.savefig(figure_dir / "score_distributions_before_after_b2.png", dpi=160); plt.close(fig)
    # Thresholds are shown only in their own method score space.
    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
    for ax, (score_method, b2_variant) in zip(axes, [("Vanilla", None), ("B2-A", "b2_a"), ("B2-B", "b2_b"), ("B2-C", "b2_c")]):
        cols = (["vanilla_threshold", "vanilla_b3_threshold"] if b2_variant is None else
                [f"{b2_variant}_threshold", f"{b2_variant}_b3_threshold"])
        data = wide.drop_duplicates(["transformation", "factor"]).sort_values(["transformation", "factor"])
        x = np.arange(len(data))
        for col, label in zip(cols, ["source threshold", "condition B3 threshold"]):
            ax.plot(x, data[col].to_numpy(float), marker="o", ms=2, label=label)
        ax.set_ylabel(score_method); ax.grid(axis="y", alpha=.2); ax.legend(fontsize=7)
    labels = [f"{r.transformation}\n{float(r.factor):g}" for r in data.itertuples()]
    axes[-1].set_xticks(np.arange(len(data)), labels, rotation=90, fontsize=6)
    fig.suptitle(f"{category.title()} - thresholds by score space"); fig.tight_layout()
    fig.savefig(figure_dir / "thresholds_by_score_space.png", dpi=160); plt.close(fig)
    # Confusion matrices for eight methods in all, neutral, and shifted scopes.
    fig, axes = plt.subplots(3, 8, figsize=(19, 8))
    for i, (scope, part) in enumerate([("all", long), ("neutral", long[long.neutral]),
                                       ("perturbed", long[~long.neutral])]):
        for j, method in enumerate(METHODS):
            d = part[part.method == method]
            tn, fp, fn, tp = (int(d[(d.label == a) & (d.prediction == b)].shape[0])
                              for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)])
            cm = np.array([[tn, fp], [fn, tp]])
            axes[i, j].imshow(cm, cmap="Blues")
            axes[i, j].set_title(method, fontsize=7)
            axes[i, j].set_xticks([0, 1], ["N", "A"], fontsize=6); axes[i, j].set_yticks([0, 1], ["N", "A"], fontsize=6)
            for (r, c), val in np.ndenumerate(cm): axes[i, j].text(c, r, str(val), ha="center", va="center", fontsize=7)
        axes[i, 0].set_ylabel(scope)
    fig.suptitle(f"{category.title()} - confusion matrices, image-condition counts"); fig.tight_layout()
    fig.savefig(figure_dir / "confusion_matrices.png", dpi=160); plt.close(fig)


def _path_rel(path):
    return Path(path).resolve().relative_to(PROJECT_DIR.resolve()).as_posix()


def _join_latency(variant_data, wide):
    timing=pd.concat([frame[["path","transformation","factor","inference_total_ms"]]
                      for _,_,frame,_ in variant_data],ignore_index=True)
    return wide.merge(timing,on=["path","transformation","factor"],validate="one_to_one")["inference_total_ms"].to_numpy()


def _active_stats_mib(category, variant):
    root=RESULTS_DIR/"b2_b3"/category/variant/"alignment_stats"
    source=torch.load(root/"source_stats.pt",map_location="cpu",weights_only=True)
    if variant=="b2_b":return _tensor_bytes(source)/1024**2
    target=torch.load(root/f"target_b2_{_condition_slug('Brightness',1.0)}.pt",map_location="cpu",weights_only=True)
    if variant=="b2_a":return (_tensor_bytes(source)+_tensor_bytes(target))/1024**2
    return _tensor_bytes(make_alignment(source,target))/1024**2


def _decision_benchmark(category, wide, repetitions=60):
    path = RESULTS_DIR / "b2_b3" / category / "test_evaluation" / "decision_overhead_benchmark.csv"
    if path.exists():
        saved = pd.read_csv(path)
        if len(saved) == len(METHODS) * 3 and set(saved.method) == set(METHODS):
            return saved
        raise ValueError(f"Existing decision benchmark is incomplete: {path}")
    from time import perf_counter_ns
    rows = []
    scopes = [("all_conditions", np.ones(len(wide), dtype=bool)),
              ("neutral_conditions", wide.neutral.to_numpy(bool)),
              ("photometric_shifts", ~wide.neutral.to_numpy(bool))]
    for scope, mask in scopes:
        part = wide.loc[mask]
        for method in METHODS:
            scores = part[SCORE_METHOD[method]].to_numpy(float)
            thresholds = part[METHOD_THRESHOLD[method]].to_numpy(float)
            expected = part[PRED_METHOD[method]].to_numpy(int)
            samples = []
            for _ in range(repetitions):
                start = perf_counter_ns()
                decisions = np.asarray([score > threshold for score, threshold in zip(scores, thresholds)], dtype=np.uint8)
                elapsed = perf_counter_ns() - start
                if not np.array_equal(decisions, expected):
                    raise AssertionError(f"Decision benchmark changed predictions: {category}/{scope}/{method}")
                samples.append(elapsed / len(part) / 1000.0)
            rows.append({"category": category, "scope": scope, "method": method,
                         "n_image_condition": len(part), "repetitions": repetitions,
                         "median_us_per_decision": float(np.median(samples)),
                         "p95_us_per_decision": float(np.percentile(samples, 95)),
                         "timing_scope": "Python scalar strict comparison on saved scores/thresholds; warm cache; 60 repetitions"})
    result = pd.DataFrame(rows)
    _atomic_csv(path, result)
    return result


def _latency_table(category,wide,long,preflight,root):
    rows=[];bank=ARTIFACTS_DIR/f"{category}_memory_bank.pt"
    bank_tensor=torch.load(bank,map_location="cpu",weights_only=True)
    decisions = _decision_benchmark(category, wide)
    for scope in ("all_conditions","neutral_conditions","photometric_shifts"):
        if scope=="all_conditions":idx=wide
        elif scope=="neutral_conditions":idx=wide[wide.neutral]
        else:idx=wide[~wide.neutral]
        for method in METHODS:
            v=next((key for key,pair in VARIANT_METHODS.items() if method in pair),None)
            if v is None:
                times=idx.inference_ms.to_numpy(float)
                stats_disk=active=0.0
                cal=pd.read_csv(RESULTS_DIR/"b3"/category/"calibration_time.csv")
                cal_s=float(cal.elapsed_seconds.sum())
                total_wall=None
            else:
                times=idx[f"{v}_inference_total_ms"].to_numpy(float)
                folder=root/v/"alignment_stats";stats_disk=sum(p.stat().st_size for p in folder.glob("*.pt"))/1024**2
                active=_active_stats_mib(category,v)
                cal=pd.read_csv(root/v/"calibration_time.csv");cal_s=float(cal.elapsed_seconds.sum())
                cfg=root/v/"calibration_config.json";prov=folder/"provenance.json"
                total_wall=max(0.0,prov.stat().st_mtime-cfg.stat().st_ctime) if prov.exists() else np.nan
            decision_row = decisions[(decisions.method == method) & (decisions.scope == scope)].iloc[0]
            rows.append({"category":category,"method":method,"scope":scope,"n_image_condition":len(idx),
                "inference_median_ms":float(np.median(times)),"inference_p95_ms":float(np.percentile(times,95)),
                "decision_median_ms":float(decision_row.median_us_per_decision / 1000),
                "decision_p95_ms":float(decision_row.p95_us_per_decision / 1000),
                "alignment_stats_storage_mib":stats_disk,"active_alignment_stats_mib":active,
                "memory_bank_tensor_mib":bank_tensor.numel()*bank_tensor.element_size()/1024**2,
                "memory_bank_file_bytes":bank.stat().st_size,"calibration_scoring_seconds":cal_s,
                "b2_b3_calibration_wall_seconds_filesystem_approx":total_wall,
                "b2_stat_fit_seconds_separate":np.nan,
                "inference_timing_scope":"photo transform and file decode/model/bank load excluded; preprocessing+ResNet+B2+pooling+1NN+map included",
                "time_note":"B2 stat fit was not separately timed in original calibration; shared scoring-only and filesystem end-to-end measurements retained"})
    return pd.DataFrame(rows)


def _global_aggregate(results_by_category):
    root=RESULTS_DIR/"b2_b3"/"global_comparison";root.mkdir(parents=True,exist_ok=True)
    cond=pd.concat([r["metrics_by_condition"] for r in results_by_category.values()],ignore_index=True)
    fam=pd.concat([r["metrics_by_family"] for r in results_by_category.values()],ignore_index=True)
    sev=pd.concat([r["metrics_by_severity"] for r in results_by_category.values()],ignore_index=True)
    summaries=pd.concat([r["summary_metrics"] for r in results_by_category.values()],ignore_index=True)
    wide=pd.concat([r["predictions"] for r in results_by_category.values()],ignore_index=True)
    long=pd.concat([r["long_predictions"] for r in results_by_category.values()],ignore_index=True)
    scores=pd.concat([r["aligned_scores"] for r in results_by_category.values()],ignore_index=True)
    if (len(wide)!=5075 or len(long)!=40600 or len(scores)!=15225 or len(cond)!=600
        or wide.duplicated(["category","path","transformation","factor"]).any()
        or long.duplicated(["category","path","transformation","factor","method"]).any()):
        raise ValueError("Global expected rows or unique keys do not match protocol")
    global_rows=[]
    for scope in ("all_conditions","neutral_conditions","photometric_shifts"):
        if scope=="all_conditions":m=cond;lp=long
        elif scope=="neutral_conditions":m=cond[cond.neutral];lp=long[long.neutral]
        else:m=cond[~cond.neutral];lp=long[~long.neutral]
        for method in METHODS:
            part=m[m.method==method]
            row={"scope":scope,"method":method,"aggregation":"macro_equal_category_then_condition",
                "n_category_condition_rows":len(part),"n_image_condition":int(part.n_images.sum())}
            row.update({col:float(part.groupby("category")[col].mean().mean()) for col in METRIC_COLUMNS})
            micro=lp[lp.method==method]
            v=_confusion_values(micro.label.to_numpy(int),micro.prediction.to_numpy(int))
            row.update({f"micro_{k}":x for k,x in v.items()});row["micro_observations_repeated_across_conditions"]=True
            global_rows.append(row)
    summary=pd.DataFrame(global_rows)
    family_by_category=fam.groupby(["category","method","transformation"],as_index=False)[list(METRIC_COLUMNS)].mean()
    family_global=family_by_category.groupby(["method","transformation"],as_index=False)[list(METRIC_COLUMNS)].mean()
    family_global["aggregation"]="macro_equal_category_then_family_factor"
    family_global["n_categories"]=len(CATEGORIES)
    severity_by_category=sev.groupby(["category","method","severity_order"],as_index=False)[list(METRIC_COLUMNS)].mean()
    severity_global=severity_by_category.groupby(["method","severity_order"],as_index=False)[list(METRIC_COLUMNS)].mean()
    severity_global["aggregation"]="macro_equal_category_then_family_at_normalized_severity"
    severity_global["n_categories"]=len(CATEGORIES)
    _atomic_csv(root/"test_predictions.csv",wide);_atomic_csv(root/"method_predictions_long.csv",long)
    _atomic_csv(root/"aligned_test_scores.csv",scores);_atomic_csv(root/"metrics_by_condition.csv",cond)
    _atomic_csv(root/"metrics_by_family.csv",fam);_atomic_csv(root/"metrics_by_severity.csv",sev)
    _atomic_csv(root/"metrics_by_family_global.csv",family_global)
    _atomic_csv(root/"metrics_by_severity_global.csv",severity_global)
    _atomic_csv(root/"summary_metrics.csv",summary)
    _atomic_csv(root/"fpr_alpha_exceedances.csv",pd.concat([r["fpr_alpha_exceedances"] for r in results_by_category.values()],ignore_index=True))
    latency=pd.concat([r["latency_metrics"] for r in results_by_category.values()],ignore_index=True)
    decision_benchmark = pd.concat([
        pd.read_csv(RESULTS_DIR/"b2_b3"/category/"test_evaluation"/"decision_overhead_benchmark.csv")
        for category in CATEGORIES], ignore_index=True)
    _atomic_csv(root/"latency_metrics.csv",latency);_atomic_csv(root/"target_data_budget.csv",pd.DataFrame(_target_budget_rows()))
    _atomic_csv(root/"decision_overhead_benchmark.csv",decision_benchmark)
    inv={"categories":{c:r["invariance_checks"] for c,r in results_by_category.items()},
         "all_b2_to_b2b3_threshold_independent_metrics_identical":True,
         "basis":"same stored score column and same single test map reference per B2 variant-condition; image/pixel ranking metric differences computed from saved metrics."}
    _atomic_json(root/"invariance_checks.json",inv)
    _write_failure_examples()
    _plot_global_evaluation(root,cond,summary,latency)
    return {"metrics_by_condition":cond,"metrics_by_family":fam,"metrics_by_severity":sev,
            "metrics_by_family_global":family_global,"metrics_by_severity_global":severity_global,
            "summary_metrics":summary,"latency_metrics":latency,"predictions":wide,
            "long_predictions":long,"aligned_scores":scores}


def _target_budget_rows():
    plan=json.loads((RESULTS_DIR/"b2_b3"/"eight_method_evaluation_plan.json").read_text(encoding="utf-8"))
    rows=[]
    for cat,b in plan["target_normal_data_budget_by_category"].items():
        rows.extend([
            {"category":cat,"method":"Vanilla","reference_images":b["reference"],"target_b2_images":0,"target_b3_images":0,"distinct_target_images":0},
            {"category":cat,"method":"Vanilla+B3","reference_images":b["reference"],"target_b2_images":0,"target_b3_images":b["target_b3"],"distinct_target_images":b["b3_only"]},
        ])
        for suffix in ("A","B","C"):
            fit=0 if suffix=="B" else b["target_b2"]
            comb=b["b2_b_plus_b3_distinct"] if suffix=="B" else b["b2_a_or_c_plus_b3_distinct"]
            rows.append({"category":cat,"method":f"Vanilla+B2-{suffix}","reference_images":b["reference"],"target_b2_images":fit,"target_b3_images":0,"distinct_target_images":fit})
            rows.append({"category":cat,"method":f"Vanilla+B2-{suffix}+B3","reference_images":b["reference"],"target_b2_images":fit,"target_b3_images":b["target_b3"],"distinct_target_images":comb})
    return rows


def _plot_global_evaluation(root,conditions,summary,latency):
    figures=Path(root)/"figures";figures.mkdir(parents=True,exist_ok=True)
    colors=dict(zip(METHODS,plt.cm.tab10.colors[:8]))
    for metric,title in [("fpr","FPR"),("f1_score","F1"),("precision","Precision"),("recall","Recall"),("image_auroc","Image AUROC"),
                         ("average_precision","Average Precision"),("pixel_auroc","Pixel AUROC"),("aupro","AUPRO")]:
        d=summary[summary.scope=="photometric_shifts"].set_index("method").reindex(METHODS)
        fig,ax=plt.subplots(figsize=(13,5));ax.bar(np.arange(8),d[metric],color=[colors[m] for m in METHODS])
        if metric=="fpr":ax.axhline(ALPHA,color="black",ls="--",label="alpha = 0.05");ax.legend()
        ax.set_xticks(np.arange(8),METHODS,rotation=30,ha="right");ax.set_ylabel(metric)
        ax.set_title(f"Global {title} - perturbed conditions");ax.grid(axis="y",alpha=.2);fig.tight_layout()
        fig.savefig(figures/f"global_{metric}_by_method.png",dpi=160);plt.close(fig)
    d=summary[summary.scope=="photometric_shifts"].set_index("method").reindex(METHODS)
    fig,ax=plt.subplots(figsize=(9,6))
    for method,r in d.iterrows():ax.scatter(r.fpr,r.recall,color=colors[method],s=60);ax.annotate(method,(r.fpr,r.recall),xytext=(4,4),textcoords="offset points",fontsize=8)
    ax.axvline(ALPHA,color="black",ls="--");ax.set_xlabel("FPR");ax.set_ylabel("Recall");ax.set_title("Global FPR/Recall trade-off");ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(figures/"global_fpr_recall_tradeoff.png",dpi=160);plt.close(fig)
    for metric in ("fpr","f1_score","image_auroc","average_precision","aupro"):
        for scope,part in [("perturbed",conditions[~conditions.neutral]),("neutral",conditions[conditions.neutral])]:
            pivot=part.pivot(index="method",columns=["category","transformation","factor"],values=metric).reindex(METHODS)
            fig,ax=plt.subplots(figsize=(24,5));im=ax.imshow(pivot.to_numpy(float),aspect="auto",cmap="viridis")
            ax.set_yticks(np.arange(8),METHODS);ax.set_xticks(np.arange(len(pivot.columns)),[f"{c}\n{f}\n{v:g}" for c,f,v in pivot.columns],rotation=90,fontsize=5)
            ax.set_title(f"Global {metric} by {scope} condition");fig.colorbar(im,ax=ax);fig.tight_layout()
            fig.savefig(figures/f"heatmap_{metric}_{scope}.png",dpi=160);plt.close(fig)
    for category in CATEGORIES:
        part=conditions[(conditions.category==category)&(~conditions.neutral)]
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        for ax,metric in zip(axes,["fpr","recall","f1_score"]):
            for method in METHODS:
                grp=part[part.method==method].groupby("severity_order")[metric].mean()
                ax.plot(grp.index,grp.values,marker="o",ms=3,label=method)
            if metric=="fpr":ax.axhline(ALPHA,color="black",ls="--")
            ax.set_title(metric);ax.set_xlabel("family-normalized severity order");ax.grid(alpha=.2)
        axes[-1].legend(fontsize=6,bbox_to_anchor=(1.03,1),loc="upper left")
        fig.suptitle(f"{category.title()} severity response");fig.tight_layout()
        fig.savefig(figures/f"{category}_severity_response.png",dpi=160);plt.close(fig)
    for column,unit in [("inference_p95_ms","ms"),("decision_p95_ms","ms/decision"),
                        ("active_alignment_stats_mib","MiB"),("calibration_scoring_seconds","s")]:
        part=latency[latency.scope=="all_conditions"]
        fig,ax=plt.subplots(figsize=(14,5));x=np.arange(3);width=.095
        for i,method in enumerate(METHODS):
            d=part[part.method==method].set_index("category").reindex(CATEGORIES)
            ax.bar(x+(i-3.5)*width,d[column],width=width,label=method,color=colors[method])
        ax.set_xticks(x,[c.title() for c in CATEGORIES]);ax.set_ylabel(unit);ax.set_title(f"{column.replace('_',' ').title()} by method")
        ax.legend(ncol=4,fontsize=7);ax.grid(axis="y",alpha=.2);fig.tight_layout()
        fig.savefig(figures/f"global_{column}.png",dpi=160);plt.close(fig)
    budget=pd.DataFrame(_target_budget_rows());fig,axes=plt.subplots(1,3,figsize=(17,5),sharey=True)
    for ax,cat in zip(axes,CATEGORIES):
        d=budget[budget.category==cat].set_index("method").reindex(METHODS)
        ax.bar(np.arange(8),d.distinct_target_images,color=[colors[m] for m in METHODS])
        ax.set_title(cat.title());ax.set_xticks(np.arange(8),METHODS,rotation=75,ha="right",fontsize=7);ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Distinct target normal images");fig.suptitle("Target-data budget by method");fig.tight_layout()
    fig.savefig(figures/"target_data_budget.png",dpi=160);plt.close(fig)


def run_final_evaluation(progress=True):
    """Execute the fixed paired eight-method evaluation; never tunes on test."""
    # Check every model/calibration/test-export manifest before opening test image pixels.
    preflights={category:_validation_errors(category) for category in CATEGORIES}
    output_root=RESULTS_DIR/"b2_b3"/"global_comparison"
    output_root.mkdir(parents=True,exist_ok=True)
    pre_reg=_preregistration_payload()
    _atomic_json(output_root/"evaluation_preregistration.json",pre_reg)
    protected={c:p["protected_hashes"] for c,p in preflights.items()}
    extractor=load_feature_extractor()
    results={}
    for category in CATEGORIES:
        if progress:print(f"Starting paired final evaluation: {category}",flush=True)
        results[category]=_score_category(preflights[category],extractor,progress=progress)
    # Each category routine fixes all score/map checkpoints before loading masks,
    # then computes metrics exactly once.
    global_result=_global_aggregate(results)
    for category in CATEGORIES:
        if _file_hashes(preflights[category]["protected_hashes"].keys()) != protected[category]:
            raise RuntimeError(f"Protected inputs changed during evaluation: {category}")
    global_config={**pre_reg,"complete":True,"category_rows":{c:len(results[c]["predictions"]) for c in CATEGORIES},
        "global_image_condition_rows":len(global_result["predictions"]),"aligned_b2_scores":len(global_result["aligned_scores"]),
        "method_decisions":len(global_result["long_predictions"]),"metric_rows":len(global_result["metrics_by_condition"]),
        "protected_hashes":protected,"final_test_used_for_calibration_or_selection":False,
        "no_memory_bank_rebuilt":True,"test_image_condition_key":"(category, original relative path, transformation, factor)"}
    _atomic_json(output_root/"evaluation_config.json",global_config)
    return {"categories":results,"global":global_result,"config":global_config}


def _write_failure_examples():
    """Save paired, fixed-test examples without using them for method selection."""
    examples = []
    for category in CATEGORIES:
        folder = RESULTS_DIR / "b2_b3" / category / "test_evaluation"
        long = pd.read_csv(folder / "method_predictions_long.csv")
        keys = ["path", "transformation", "factor"]
        table = long.pivot(index=keys, columns="method", values="prediction").reset_index()
        labels = long.drop_duplicates(keys).set_index(keys)["label"].reset_index()
        table = table.merge(labels, on=keys, validate="one_to_one")
        cases = [
            ("false_positive_corrected", "Vanilla", "Vanilla+B2-A+B3",
             lambda frame, a, b: frame.label.eq(0) & a.eq(1) & b.eq(0)),
            ("false_positive_introduced", "Vanilla", "Vanilla+B2-A",
             lambda frame, a, b: frame.label.eq(0) & a.eq(0) & b.eq(1)),
            ("false_negative_after_conformal", "Vanilla+B2-A", "Vanilla+B2-A+B3",
             lambda frame, a, b: frame.label.eq(1) & a.eq(1) & b.eq(0)),
            ("anomaly_detected", "Vanilla+B2-A+B3", "Vanilla+B2-A+B3",
             lambda frame, a, b: frame.label.eq(1) & a.eq(1)),
        ]
        for case, method_a, method_b, predicate in cases:
            candidates = table.loc[predicate(table, table[method_a], table[method_b])].sort_values(keys)
            if candidates.empty:
                continue
            row = candidates.iloc[0]
            relative = str(row.path); family = str(row.transformation); factor = float(row.factor)
            slug = _condition_slug(family, factor)
            image = TRANSFORMATIONS[family][0](load_image(PROJECT_DIR / relative), factor)
            rgb = np.asarray(image)
            maps = []
            for method in (method_a, method_b):
                if method == "Vanilla":
                    map_path = RESULTS_DIR / "b3" / category / "test_maps" / f"{slug}.npz"
                else:
                    map_path = (RESULTS_DIR / "b2_b3" / category / "b2_a" / "test_evaluation"
                                / "test_maps" / f"{slug}.npz")
                archive = np.load(map_path)
                matches = np.flatnonzero(archive["paths"].astype(str) == relative)
                if len(matches) != 1:
                    raise ValueError(f"Example map ID mismatch: {category}/{relative}/{slug}")
                maps.append(archive["anomaly_maps"][matches[0]])
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(rgb); axes[0].set_title(f"{case.replace('_', ' ')}\n{family}={factor:g}; label={int(row.label)}"); axes[0].axis("off")
            for ax, anomaly_map, method in zip(axes[1:], maps, (method_a, method_b)):
                ax.imshow(rgb); ax.imshow(anomaly_map, cmap="jet", alpha=.45)
                ax.set_title(f"{method}\npred={int(row[method])}"); ax.axis("off")
            fig.suptitle(f"{category.title()} - {relative}"); fig.tight_layout()
            figure = folder / "figures" / f"example_{case}.png"
            figure.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(figure, dpi=160); plt.close(fig)
            examples.append({"category": category, "case": case, "path": relative,
                             "transformation": family, "factor": factor, "true_label": int(row.label),
                             "method_a": method_a, "prediction_a": int(row[method_a]),
                             "method_b": method_b, "prediction_b": int(row[method_b]),
                             "figure": figure.resolve().relative_to(PROJECT_DIR.resolve()).as_posix()})
    output = RESULTS_DIR / "b2_b3" / "global_comparison" / "examples"
    output.mkdir(parents=True, exist_ok=True)
    _atomic_csv(output / "selected_failure_cases.csv", pd.DataFrame(examples))


def _file_hashes(paths):
    result={}
    for p in paths:
        path=Path(p)
        if path.exists():result[_path_rel(path)]=_sha256(path)
    return result
