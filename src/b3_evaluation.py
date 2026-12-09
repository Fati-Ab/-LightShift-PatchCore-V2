"""Resumable, paired PatchCore Vanilla vs conformal B3 test evaluation."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path
from time import perf_counter, perf_counter_ns

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm

from src.b3_calibration import conformal_predict
from src.b3_pipeline import EXPECTED_SPLIT_COUNTS, METHOD, verified_splits
from src.config import ALPHA, ARTIFACTS_DIR, CATEGORIES, DATA_DIR, PROJECT_DIR, RESULTS_DIR
from src.lighting_shift import TRANSFORMATIONS
from src.metrics import (
    compute_aupro,
    compute_classification_metrics,
    compute_image_metrics,
    compute_memory_metrics,
    compute_pixel_metrics,
    load_ground_truth,
)
from src.patchcore import (
    compute_anomaly_score,
    create_anomaly_map,
    fit_knn,
    load_feature_extractor,
)
from src.preprocessing import load_image


EVAL_METHODS = ("Vanilla", "Vanilla+B3")
EXPECTED_TEST_COUNTS = {"bottle": 83, "grid": 78, "toothbrush": 42}
NEUTRAL_FACTORS = {
    "Brightness": 1.0,
    "Contrast": 1.0,
    "Gamma": 1.0,
    "Color Temperature": 0.0,
    "Directional Shading": 0.0,
}


def evaluation_protocol():
    """Predeclared scientific hypotheses and protocol, before test scoring."""
    return {
        "protocol_version": 1,
        "status": "pre-registered-before-test-inference",
        "alpha": ALPHA,
        "categories": CATEGORIES,
        "conditions": [
            {"transformation": name, "factor": float(factor)}
            for name, (transform, factors) in TRANSFORMATIONS.items()
            for factor in factors
        ],
        "hypotheses": {
            "H1": "B3 reduces false positives under photometric shifts; this may fail on some finite test lots.",
            "H2": "B3 may improve F1 without changing anomaly scores, heatmaps, image AUROC/AP, pixel AUROC, or AUPRO.",
            "H3": "An increased threshold may reduce recall and increase false negatives.",
            "H4": "Empirical FPR can exceed alpha on a finite lot even when calibration/test exchangeability is plausible.",
        },
        "protocol": {
            "backbone": "Torchvision ResNet18_Weights.DEFAULT (IMAGENET1K_V1), existing official weights",
            "features": ["Layer2", "Layer3"],
            "input_size": [224, 224],
            "memory_banks": "existing artifacts/<category>_memory_bank.pt; do not rebuild",
            "coreset_ratio": 0.10,
            "scoring": "existing PatchCore max of 1-NN Euclidean patch distances",
            "vanilla_threshold": "existing artifacts/<category>_threshold.json, strict score > threshold",
            "b3_threshold": "existing results/b3/<category>/conformal_thresholds.csv keyed by condition, strict score > threshold",
            "calibration_source": "target_b3 only; calibration is not re-fit on test",
            "test_data_usage": "one final evaluation only; no parameter or threshold selection",
            "pairing": "one shared score vector and anomaly map per image-condition used by both thresholds",
            "condition_neutrality": "neutral factors are recorded separately; perturbed scope excludes them",
            "macro": "equal-weight arithmetic mean of condition metrics within category, then equal-weight mean of category means globally",
            "micro": "pooled TP/TN/FP/FN over image-condition rows; samples repeat across conditions and are not independent",
            "ranking_aggregation": "macro only across conditions/categories; raw score micro-AUROC across categories is omitted because category score scales need not be comparable",
            "pixel_metrics": "existing src.metrics.compute_pixel_metrics: AUROC plus AUPRO with max_fpr=0.30 and 200 thresholds",
            "system_latency": "per-image preprocessing+feature extraction+kNN+map; separately timed scalar decision; model/bank loading excluded",
        },
    }


def _atomic_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _atomic_bytes(path, serialized.encode("utf-8"))


def _atomic_bytes(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"Refusing to overwrite different results: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        tmp.rename(path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_csv(path: Path, frame: pd.DataFrame):
    data = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    _atomic_bytes(path, data)


def _save_figure(path: Path, fig):
    """Create an output figure once; preserve any existing file byte-for-byte."""
    if not path.exists():
        fig.savefig(path, dpi=160)


def _condition_key(family: str, factor: float) -> str:
    return f"{family}|{float(factor):.8g}"


def _condition_slug(family: str, factor: float) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", family.lower()).strip("_")
    value = format(float(factor), ".8g").replace("-", "m").replace(".", "p")
    return f"{name}_{value}"


def _threshold_map(category: str):
    calibration_dir = RESULTS_DIR / "b3" / category
    config_path = calibration_dir / "calibration_config.json"
    table_path = calibration_dir / "conformal_thresholds.csv"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("source_split") != "target_b3" or config.get("test_used_for_calibration_or_selection") is not False:
        raise ValueError(f"Calibration provenance is invalid for {category}.")
    expected_paths = {
        p.resolve().relative_to(PROJECT_DIR.resolve()).as_posix()
        for p in verified_splits(category)["target_b3"]
    }
    observed_paths = set(config.get("calibration_image_paths", []))
    if observed_paths != expected_paths:
        raise ValueError(f"B3 calibration paths do not exactly match target_b3: {category}")
    table = pd.read_csv(table_path)
    expected = {
        _condition_key(name, factor)
        for name, (_, factors) in TRANSFORMATIONS.items()
        for factor in factors
    }
    keys = [_condition_key(row.transformation, row.factor) for row in table.itertuples()]
    if len(keys) != len(expected) or set(keys) != expected or table.duplicated(["transformation", "factor"]).any():
        raise ValueError(f"B3 threshold table has missing/duplicate conditions: {category}")
    if not np.allclose(table["alpha"].to_numpy(float), ALPHA, rtol=0, atol=1e-15):
        raise ValueError(f"B3 threshold alpha mismatch: {category}")
    if table["threshold_is_infinite"].any() or not np.isfinite(table["threshold"].to_numpy(float)).all():
        raise ValueError(f"Unexpected infinite/non-finite B3 thresholds: {category}")
    return {
        _condition_key(row.transformation, row.factor): float(row.threshold)
        for row in table.itertuples()
    }


def _test_paths(category: str):
    root = DATA_DIR / category / "test"
    paths = sorted(root.rglob("*.png"), key=lambda p: p.as_posix().lower())
    if len(paths) != EXPECTED_TEST_COUNTS[category]:
        raise ValueError(f"Unexpected complete test size for {category}: {len(paths)}")
    return paths


def _load_vanilla_threshold(category: str):
    path = ARTIFACTS_DIR / f"{category}_threshold.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates = [v for k, v in payload.items() if "threshold" in k.lower()]
    if len(candidates) != 1:
        raise ValueError(f"Cannot identify exactly one Vanilla threshold in {path}: {payload}")
    value = float(candidates[0])
    if not math.isfinite(value):
        raise ValueError(f"Invalid Vanilla threshold in {path}")
    return value, payload


def _test_config(category, protocol, test_paths, vanilla_threshold, vanilla_payload):
    calibration = json.loads((RESULTS_DIR / "b3" / category / "calibration_config.json").read_text(encoding="utf-8"))
    return {
        **protocol,
        "category": category,
        "calibration_source": "target_b3",
        "calibration_config_sha256": __import__("hashlib").sha256(
            (RESULTS_DIR / "b3" / category / "calibration_config.json").read_bytes()
        ).hexdigest(),
        "test_used_for_calibration_or_selection": False,
        "test_paths": [p.resolve().relative_to(PROJECT_DIR.resolve()).as_posix() for p in test_paths],
        "vanilla_threshold_artifact": f"artifacts/{category}_threshold.json",
        "vanilla_threshold_payload": vanilla_payload,
        "vanilla_threshold": vanilla_threshold,
        "calibration_alpha": calibration["alpha"],
        "test_images": len(test_paths),
        "expected_rows": len(test_paths) * len(protocol["conditions"]),
        "condition_count": len(protocol["conditions"]),
        "run_device": "cpu",
    }


def _read_checkpoint(csv_path, map_path, expected_paths, category, family, factor):
    frame = pd.read_csv(csv_path)
    if len(frame) != len(expected_paths):
        raise ValueError(f"Incomplete evaluation checkpoint: {csv_path}")
    expected_rel = {p.resolve().relative_to(PROJECT_DIR.resolve()).as_posix() for p in expected_paths}
    if set(frame["path"].astype(str)) != expected_rel or frame["path"].duplicated().any():
        raise ValueError(f"Checkpoint image IDs mismatch: {csv_path}")
    if not frame["category"].eq(category).all() or not frame["transformation"].eq(family).all():
        raise ValueError(f"Checkpoint condition mismatch: {csv_path}")
    if not np.allclose(frame["factor"], factor, rtol=0, atol=1e-12):
        raise ValueError(f"Checkpoint factor mismatch: {csv_path}")
    if not np.isfinite(frame["score"].to_numpy(float)).all():
        raise ValueError(f"Non-finite checkpoint score: {csv_path}")
    with np.load(map_path, allow_pickle=False) as archive:
        maps = archive["anomaly_maps"]
        paths = archive["paths"].astype(str).tolist()
    if maps.shape != (len(expected_paths), 224, 224) or set(paths) != expected_rel:
        raise ValueError(f"Heatmap checkpoint mismatch: {map_path}")
    return frame, maps, paths


def _confusion_values(y_true, y_pred):
    cm = np.asarray(compute_classification_metrics(y_true, y_pred)["confusion_matrix"])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    positives, negatives = tp + fn, tn + fp
    return {
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "accuracy": (tn + tp) / (tn + fp + fn + tp),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / positives if positives else np.nan,
        "f1_score": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "fpr": fp / negatives if negatives else np.nan,
        "fnr": fn / positives if positives else np.nan,
        "specificity": tn / negatives if negatives else np.nan,
    }


def _condition_metric_rows(category, frame, maps, map_paths, vanilla_threshold, b3_threshold):
    y = frame["label"].to_numpy(int)
    scores = frame["score"].to_numpy(float)
    masks = np.stack([load_ground_truth(path, DATA_DIR / category / "ground_truth") for path in frame["absolute_path"]])
    # The single score/map arrays are deliberately shared by both decisions.
    decisions = {
        "Vanilla": conformal_predict(scores, vanilla_threshold).astype(int),
        "Vanilla+B3": conformal_predict(scores, b3_threshold).astype(int),
    }
    image_metrics = compute_image_metrics(y, scores)
    pixel_metrics = compute_pixel_metrics(masks, maps, max_fpr=0.30, num_thresholds=200)
    rows = []
    for method, pred in decisions.items():
        values = _confusion_values(y, pred)
        values.update(image_metrics)
        values.update(pixel_metrics)
        values.update({
            "category": category,
            "method": method,
            "transformation": frame["transformation"].iloc[0],
            "factor": float(frame["factor"].iloc[0]),
            "neutral": bool(frame["neutral"].iloc[0]),
            "severity_order": int(frame["severity_order"].iloc[0]),
            "n_images": int(len(frame)),
            "n_normal": int(np.sum(y == 0)),
            "n_anomaly": int(np.sum(y == 1)),
            "fpr_minus_alpha": values["fpr"] - ALPHA,
            "abs_fpr_minus_alpha": abs(values["fpr"] - ALPHA),
        })
        rows.append(values)
    return rows


def _severity_lookup():
    result = {}
    for family, (_, factors) in TRANSFORMATIONS.items():
        neutral = NEUTRAL_FACTORS[family]
        ordered = sorted((float(f) for f in factors), key=lambda f: (abs(f - neutral), f))
        ranks = {f: rank for rank, f in enumerate(ordered)}
        result[family] = ranks
    return result


def _plot_category(category, predictions, by_condition, calibration_thresholds, figure_dir):
    figure_dir.mkdir(parents=True, exist_ok=True)
    metrics = by_condition.copy()
    shifted = metrics[~metrics["neutral"]]
    # 1-5: paired metric profiles, including explicit alpha reference.
    plot_specs = [
        ("fpr", "FPR by lighting condition", ALPHA),
        ("f1_score", "F1-score by lighting condition", None),
        ("recall", "Precision and recall by lighting condition", None),
        ("image_auroc", "Image AUROC by lighting condition", None),
    ]
    for metric, title, reference in plot_specs:
        fig, ax = plt.subplots(figsize=(13, 5))
        table = shifted.pivot(index=["transformation", "factor"], columns="method", values=metric)
        labels = [f"{fam}\n{factor:g}" for fam, factor in table.index]
        x = np.arange(len(labels))
        for method in EVAL_METHODS:
            ax.plot(x, table[method].to_numpy(), marker="o", ms=3, label=method)
        if metric == "recall":
            for method in EVAL_METHODS:
                ptable = shifted.pivot(index=["transformation", "factor"], columns="method", values="precision")
                ax.plot(x, ptable[method].to_numpy(), marker="x", ms=3, linestyle=":", label=f"{method} precision")
        if reference is not None:
            ax.axhline(reference, color="black", linestyle="--", label=f"alpha = {100*reference:g}%")
        ax.set_xticks(x, labels, rotation=90, fontsize=7)
        ax.set_title(f"{category.title()} - {title} (photometric shifts)")
        ax.grid(axis="y", alpha=.25)
        ax.legend(ncol=2)
        fig.tight_layout()
        _save_figure(figure_dir / f"{metric}_by_condition.png", fig)
        plt.close(fig)
    # 5: immutable source threshold against the condition-specific conformal thresholds.
    ordered = calibration_thresholds.sort_values(["transformation", "factor"])
    labels = [f"{r.transformation}\n{float(r.factor):g}" for r in ordered.itertuples()]
    x = np.arange(len(ordered))
    vanilla_threshold = float(predictions["vanilla_threshold"].iloc[0])
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(x, ordered["threshold"].to_numpy(float), marker="D", ms=3, label="B3 threshold")
    ax.axhline(vanilla_threshold, color="black", linestyle="--", label="Vanilla source threshold")
    neutral = [abs(float(r.factor)-NEUTRAL_FACTORS[r.transformation]) <= 1e-12 for r in ordered.itertuples()]
    ax.scatter(x[np.asarray(neutral)], ordered.loc[neutral, "threshold"], marker="o", facecolors="none",
               edgecolors="darkgreen", s=55, label="Neutral condition")
    ax.set_xticks(x, labels, rotation=90, fontsize=7); ax.set_ylabel("Image anomaly threshold")
    ax.set_title(f"{category.title()} - Vanilla source threshold vs condition-specific B3")
    ax.grid(axis="y",alpha=.25);ax.legend();fig.tight_layout()
    _save_figure(figure_dir/"thresholds_by_condition.png",fig);plt.close(fig)
    # 6: score distributions from paired final test rows and both thresholds.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for label, color in [(0, "steelblue"), (1, "darkorange")]:
        values = predictions.loc[predictions.label == label, "score"]
        axes[0].hist(values, bins=40, density=True, alpha=.5, color=color, label="normal" if label == 0 else "anomaly")
    axes[0].axvline(float(predictions.vanilla_threshold.iloc[0]), color="black", linestyle="--", label="Vanilla threshold")
    axes[0].set_title("All test scores (pooled conditions)")
    axes[0].legend()
    for label, color in [(0, "steelblue"), (1, "darkorange")]:
        values = predictions.loc[predictions.label == label, "score"]
        axes[1].hist(values, bins=40, density=True, alpha=.5, color=color, label="normal" if label == 0 else "anomaly")
    for _, threshold in calibration_thresholds.iterrows():
        axes[1].axvline(float(threshold.threshold), color="crimson", alpha=0.12, linewidth=0.8)
    axes[1].axvline(float(predictions.b3_threshold.iloc[0]), color="crimson", linestyle="--", label="B3 thresholds (one per condition)")
    axes[1].set_title("Scores; B3 threshold varies by condition")
    axes[1].legend()
    fig.tight_layout()
    _save_figure(figure_dir / "score_distributions_thresholds.png", fig)
    plt.close(fig)
    # 7: severity response; 8: confusion matrices at pooled image-condition level.
    fig, ax = plt.subplots(figsize=(8, 5))
    severity = shifted.groupby(["method", "severity_order"], as_index=False).agg(fpr=("fpr", "mean"), f1_score=("f1_score", "mean"))
    for method in EVAL_METHODS:
        d = severity[severity.method == method]
        ax.plot(d.severity_order, d.fpr, marker="o", label=f"{method} FPR")
        ax.plot(d.severity_order, d.f1_score, marker="x", linestyle=":", label=f"{method} F1")
    ax.axhline(ALPHA, color="black", linestyle="--", label="alpha")
    ax.set_xlabel("Severity order from neutral (family-normalized ordinal)")
    ax.set_title(f"{category.title()} - response by severity")
    ax.grid(alpha=.25); ax.legend(ncol=2); fig.tight_layout()
    _save_figure(figure_dir / "severity_response.png", fig); plt.close(fig)
    fig, axes = plt.subplots(1, len(TRANSFORMATIONS), figsize=(19, 4.5), sharey=True)
    for ax, family in zip(axes, TRANSFORMATIONS):
        d=shifted[shifted.transformation==family]
        factors=sorted(d.factor.unique())
        for method in EVAL_METHODS:
            m=d[d.method==method].set_index("factor").reindex(factors)
            ax.plot(factors,m.fpr,marker="o",ms=3,label=f"{method} FPR")
            ax.plot(factors,m.f1_score,marker="x",ms=3,linestyle=":",label=f"{method} F1")
        ax.set_title(family);ax.set_xlabel("Native factor");ax.grid(axis="y",alpha=.25)
    axes[0].set_ylabel("Metric value");axes[-1].legend(fontsize=7)
    fig.suptitle(f"{category.title()} - response by family-specific perturbation factor")
    fig.tight_layout();_save_figure(figure_dir/"severity_by_family_factor.png",fig);plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    y = predictions.label.to_numpy(int)
    for ax, method, threshold_col in zip(axes, EVAL_METHODS, ["vanilla_pred", "b3_pred"]):
        cm = np.zeros((2, 2), dtype=int)
        pred = predictions[threshold_col].to_numpy(int)
        for yt, yp in zip(y, pred): cm[yt, yp] += 1
        ax.imshow(cm, cmap="Blues")
        for (i,j), val in np.ndenumerate(cm): ax.text(j, i, str(val), ha="center", va="center")
        ax.set(xticks=[0,1], yticks=[0,1], xlabel="Predicted", ylabel="Truth", title=method)
    fig.suptitle(f"{category.title()} - pooled confusion matrices")
    fig.tight_layout(); _save_figure(figure_dir / "confusion_matrices.png", fig); plt.close(fig)
    # 9: condition x method performance heatmaps.
    for metric in ("fpr", "f1_score", "image_auroc"):
        pivot = shifted.pivot(index=["transformation", "factor"], columns="method", values=metric)
        fig, ax = plt.subplots(figsize=(6, max(5, len(pivot)*.27)))
        im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
        ax.set(xticks=np.arange(len(pivot.columns)), xticklabels=pivot.columns,
               yticks=np.arange(len(pivot.index)), yticklabels=[f"{a} {b:g}" for a,b in pivot.index],
               title=f"{category.title()} - {metric} by condition")
        fig.colorbar(im, ax=ax); fig.tight_layout()
        _save_figure(figure_dir / f"heatmap_{metric}_by_condition.png", fig); plt.close(fig)


def _plot_global(global_metrics, global_dir):
    global_dir.mkdir(parents=True, exist_ok=True)
    shifted = global_metrics[~global_metrics.neutral]
    plot_metrics = [("fpr", "FPR by condition and category", ALPHA), ("f1_score", "F1-score" , None),
                    ("precision", "Precision", None), ("recall", "Recall", None), ("image_auroc", "Image AUROC", None)]
    for metric, title, ref in plot_metrics:
        fig, ax = plt.subplots(figsize=(14, 5))
        for cat in CATEGORIES:
            d = shifted[(shifted.category == cat) & (shifted.method == "Vanilla+B3")]
            ax.plot(np.arange(len(d)), d[metric], marker="o", ms=2, label=f"{cat} B3")
            v = shifted[(shifted.category == cat) & (shifted.method == "Vanilla")]
            ax.plot(np.arange(len(v)), v[metric], alpha=.55, linestyle="--", label=f"{cat} Vanilla")
        if ref is not None: ax.axhline(ref, color="black", linestyle=":", label="alpha")
        if metric == "fpr" and CATEGORIES:
            first = shifted[shifted.category == CATEGORIES[0]].drop_duplicates(["transformation", "factor"])
            labels = [f"{r.transformation}\n{float(r.factor):g}" for r in first.itertuples()]
            ax.set_xticks(np.arange(len(labels)), labels, rotation=90, fontsize=6)
        ax.set_title(title); ax.set_ylabel(metric); ax.grid(axis="y", alpha=.25); ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        plot_name = "global_fpr_by_condition_labeled.png" if metric == "fpr" else f"global_{metric}_by_condition.png"
        _save_figure(global_dir / plot_name, fig); plt.close(fig)
    for metric in ("fpr", "f1_score", "image_auroc"):
        pivot = shifted.pivot_table(index=["category", "transformation", "factor"], columns="method", values=metric)
        fig, ax = plt.subplots(figsize=(7, max(8, len(pivot)*.18)))
        im=ax.imshow(pivot.to_numpy(),aspect="auto",cmap="viridis")
        ax.set(xticks=np.arange(len(pivot.columns)),xticklabels=pivot.columns,
               yticks=np.arange(len(pivot.index)),yticklabels=[f"{c} {t} {f:g}" for c,t,f in pivot.index],
               title=f"Global {metric} by category and condition")
        fig.colorbar(im,ax=ax);fig.tight_layout();_save_figure(global_dir/f"global_heatmap_{metric}.png",fig);plt.close(fig)
    fig, axes=plt.subplots(1,len(CATEGORIES),figsize=(16,5),sharey=True)
    for ax,category in zip(axes,CATEGORIES):
        thresholds=pd.read_csv(RESULTS_DIR/"b3"/category/"conformal_thresholds.csv").sort_values(["transformation","factor"])
        vanilla,_=_load_vanilla_threshold(category)
        x=np.arange(len(thresholds));labels=[f"{r.transformation}\n{float(r.factor):g}" for r in thresholds.itertuples()]
        ax.plot(x,thresholds.threshold,marker="D",ms=2,label="B3 threshold");ax.axhline(vanilla,color="black",linestyle="--",label="Vanilla")
        ax.set_title(category.title());ax.set_xticks(x,labels,rotation=90,fontsize=5);ax.grid(axis="y",alpha=.25)
    axes[0].set_ylabel("Image anomaly threshold");axes[-1].legend(fontsize=8)
    fig.suptitle("Source Vanilla and condition-specific B3 thresholds")
    fig.tight_layout();_save_figure(global_dir/"global_thresholds_by_category.png",fig);plt.close(fig)


def run_category_evaluation(category, *, feature_extractor=None, memory_bank=None, knn=None, progress=True):
    """Evaluate all test images under all 25 conditions; never recalibrates."""
    category = str(category).lower()
    if category not in CATEGORIES: raise ValueError(f"Unknown category: {category}")
    protocol = evaluation_protocol()
    output_dir = RESULTS_DIR / "b3" / category
    test_paths = _test_paths(category)
    splits = verified_splits(category)
    test_set = {p.resolve() for p in test_paths}
    train_set = {p.resolve() for values in splits.values() for p in values}
    if test_set & train_set: raise ValueError(f"Train/test leakage detected for {category}")
    thresholds = _threshold_map(category)
    vanilla_threshold, vanilla_payload = _load_vanilla_threshold(category)
    config = _test_config(category, protocol, test_paths, vanilla_threshold, vanilla_payload)
    config_path = output_dir / "evaluation_config.json"
    _atomic_json(config_path, config)
    ckpt_dir, map_dir = output_dir / "test_checkpoints", output_dir / "test_maps"
    ckpt_dir.mkdir(parents=True, exist_ok=True); map_dir.mkdir(parents=True, exist_ok=True)
    final_names = ["test_predictions.csv", "metrics_by_condition.csv", "metrics_by_family.csv",
                   "summary_metrics.csv", "latency_metrics.csv", "invariance_checks.json"]
    complete_checkpoints = all(
        (ckpt_dir / f"{_condition_slug(name, float(factor))}.csv").is_file()
        and (map_dir / f"{_condition_slug(name, float(factor))}.npz").is_file()
        for name, (_, factors) in TRANSFORMATIONS.items() for factor in factors
    )
    if complete_checkpoints and all((output_dir / name).is_file() for name in final_names):
        return load_category_evaluation(category)
    if memory_bank is None:
        memory_bank = torch.load(ARTIFACTS_DIR / f"{category}_memory_bank.pt", map_location="cpu", weights_only=True)
    if memory_bank.ndim != 2 or memory_bank.shape[1] != 384 or not torch.isfinite(memory_bank).all():
        raise ValueError(f"Invalid existing memory bank: {category}")
    if feature_extractor is None: feature_extractor = load_feature_extractor()
    if knn is None: knn = fit_knn(memory_bank)
    severity = _severity_lookup()
    frames, all_maps, all_paths, condition_metric_rows = [], [], [], []
    iterator = [(name, float(factor), fn) for name,(fn,factors) in TRANSFORMATIONS.items() for factor in factors]
    for family, factor, transform in tqdm(iterator, desc=f"Final B3 test {category}", disable=not progress):
        slug = _condition_slug(family, factor)
        csv_path, maps_path = ckpt_dir / f"{slug}.csv", map_dir / f"{slug}.npz"
        relpaths = [p.resolve().relative_to(PROJECT_DIR.resolve()).as_posix() for p in test_paths]
        if csv_path.exists() and maps_path.exists():
            frame, maps, map_paths = _read_checkpoint(csv_path, maps_path, test_paths, category, family, factor)
            frame["absolute_path"] = [PROJECT_DIR / p for p in frame["path"]]
        else:
            records, maps_list, latency_list, vanilla_decision_ns, b3_decision_ns = [], [], [], [], []
            for image_path in test_paths:
                image = transform(load_image(image_path), factor)
                start = perf_counter()
                score, patch_scores = compute_anomaly_score(image, feature_extractor, knn)
                anomaly_map = create_anomaly_map(patch_scores)
                elapsed = (perf_counter() - start) * 1000
                if not math.isfinite(score) or not np.isfinite(anomaly_map).all():
                    raise ValueError(f"Non-finite inference output: {image_path} {family}={factor}")
                b3_threshold = thresholds[_condition_key(family, factor)]
                t0 = perf_counter_ns(); vanilla_pred = int(score > vanilla_threshold); vanilla_decision_ns.append(perf_counter_ns()-t0)
                t0 = perf_counter_ns(); b3_pred = int(score > b3_threshold); b3_decision_ns.append(perf_counter_ns()-t0)
                label = int(image_path.parent.name != "good")
                records.append({
                    "category": category, "path": image_path.resolve().relative_to(PROJECT_DIR.resolve()).as_posix(),
                    "image": image_path.name, "defect_type": image_path.parent.name, "label": label,
                    "transformation": family, "factor": factor,
                    "neutral": abs(factor - NEUTRAL_FACTORS[family]) <= 1e-12,
                    "severity_order": severity[family][factor], "score": score,
                    "vanilla_threshold": vanilla_threshold, "b3_threshold": b3_threshold,
                    "vanilla_pred": vanilla_pred, "b3_pred": b3_pred,
                    "vanilla_fp": int(label == 0 and vanilla_pred == 1),
                    "b3_fp": int(label == 0 and b3_pred == 1),
                    "vanilla_fn": int(label == 1 and vanilla_pred == 0),
                    "b3_fn": int(label == 1 and b3_pred == 0),
                    "inference_ms": elapsed,
                    "vanilla_decision_ns": vanilla_decision_ns[-1], "b3_decision_ns": b3_decision_ns[-1],
                })
                maps_list.append(anomaly_map.astype(np.float32, copy=False))
            frame = pd.DataFrame(records)
            frame["absolute_path"] = [PROJECT_DIR / p for p in frame["path"]]
            maps = np.stack(maps_list)
            map_paths = relpaths
            # Store the condition atomically, then use it as a resumable checkpoint.
            saved = frame.drop(columns=["absolute_path"])
            _atomic_csv(csv_path, saved)
            import io
            buffer = io.BytesIO()
            np.savez_compressed(buffer, anomaly_maps=maps, paths=np.asarray(map_paths, dtype="U"))
            _atomic_bytes(maps_path, buffer.getvalue())
        frames.append(frame.drop(columns=["absolute_path"]))
        all_maps.append(maps)
        all_paths.append(map_paths)
        condition_metric_rows.extend(_condition_metric_rows(category, frame, maps, map_paths, vanilla_threshold,
                                                            thresholds[_condition_key(family, factor)]))
        print(f"[{category}] {family}={factor:g}: {len(frame)} test images complete", flush=True)
    predictions = pd.concat(frames, ignore_index=True)
    metrics_by_condition = pd.DataFrame(condition_metric_rows)
    _atomic_csv(output_dir / "test_predictions.csv", predictions)
    _atomic_csv(output_dir / "metrics_by_condition.csv", metrics_by_condition)
    metrics_by_family = metrics_by_condition.groupby(
        ["category", "method", "transformation", "severity_order", "neutral"], as_index=False
    ).mean(numeric_only=True)
    metrics_by_family["aggregation"] = "condition_at_severity_order"
    _atomic_csv(output_dir / "metrics_by_family.csv", metrics_by_family)
    summary = _summary_rows(category, predictions, metrics_by_condition)
    _atomic_csv(output_dir / "summary_metrics.csv", summary)
    bank_path = ARTIFACTS_DIR / f"{category}_memory_bank.pt"
    bank_metrics = compute_memory_metrics(memory_bank)
    latency = []
    for method in EVAL_METHODS:
        times = predictions["inference_ms"].to_numpy(float)
        decision_col = "vanilla_decision_ns" if method == "Vanilla" else "b3_decision_ns"
        decision = predictions[decision_col].to_numpy(float) / 1e6
        for scope, selector in [("all_conditions", np.ones(len(predictions),dtype=bool)),
                                ("neutral_conditions", predictions.neutral.to_numpy(bool)),
                                ("photometric_shifts", ~predictions.neutral.to_numpy(bool))]:
            latency.append({"category":category,"method":method,"scope":scope,
                "n_image_condition":int(selector.sum()),
                "inference_median_ms":float(np.median(times[selector])),
                "inference_p95_ms":float(np.percentile(times[selector],95)),
                "decision_median_ms":float(np.median(decision[selector])),
                "decision_p95_ms":float(np.percentile(decision[selector],95)),
                "bank_tensor_mib":bank_metrics["memory_bank_mib"],"bank_file_bytes":bank_path.stat().st_size,
                "calibration_scoring_seconds":float(pd.read_csv(output_dir/"calibration_time.csv").elapsed_seconds.sum()),
                "inference_timing_scope":"preprocess/features/kNN/heatmap on in-memory image; excludes file decode, synthetic shift, model and bank load",
                "decision_timing_scope":"single scalar strict-threshold comparison; timer overhead included"})
    latency_df=pd.DataFrame(latency)
    _atomic_csv(output_dir / "latency_metrics.csv", latency_df)
    _write_invariance(output_dir, predictions, metrics_by_condition)
    _plot_category(category, predictions, metrics_by_condition,
                   pd.read_csv(output_dir/"conformal_thresholds.csv"), output_dir/"figures")
    _plot_failure_examples(category, predictions, all_maps, iterator, test_paths, output_dir/"figures")
    return {"predictions":predictions,"metrics_by_condition":metrics_by_condition,
            "metrics_by_family":metrics_by_family,"summary_metrics":summary,"latency_metrics":latency_df}


def load_category_evaluation(category):
    """Load a complete, already executed evaluation without rewriting artifacts."""
    category=str(category).lower()
    folder=RESULTS_DIR/"b3"/category
    files={"predictions":"test_predictions.csv","metrics_by_condition":"metrics_by_condition.csv",
           "metrics_by_family":"metrics_by_family.csv","summary_metrics":"summary_metrics.csv",
           "latency_metrics":"latency_metrics.csv"}
    result={key:pd.read_csv(folder/name) for key,name in files.items()}
    result["invariance_checks"]=json.loads((folder/"invariance_checks.json").read_text(encoding="utf-8"))
    return result


def load_global_evaluation():
    """Load completed global comparison tables without re-running aggregation."""
    folder=RESULTS_DIR/"b3"/"global_comparison"
    return {key:pd.read_csv(folder/name) for key,name in {
        "metrics_by_condition":"metrics_by_condition.csv","metrics_by_family":"metrics_by_family.csv",
        "summary_metrics":"summary_metrics.csv","latency_metrics":"latency_metrics.csv"}.items()}


def benchmark_decision_overhead(category, repetitions=60):
    """Repeated paired microbenchmark of the scalar decision after score creation."""
    category=str(category).lower()
    data=pd.read_csv(RESULTS_DIR/"b3"/category/"test_predictions.csv")
    rows=[]
    for scope,mask in [("all_conditions",np.ones(len(data),bool)),
                       ("neutral_conditions",data.neutral.to_numpy(bool)),
                       ("photometric_shifts",~data.neutral.to_numpy(bool))]:
        part=data.loc[mask]
        scores=part.score.to_numpy(float)
        vanilla_threshold=float(part.vanilla_threshold.iloc[0])
        b3_thresholds=part.b3_threshold.to_numpy(float)
        vanilla_ms=[];b3_ms=[]
        for repeat in range(repetitions):
            # Alternate order to avoid a systematic warm-cache/order advantage.
            functions=(("vanilla",lambda:[bool(s>vanilla_threshold) for s in scores]),
                       ("b3",lambda:[bool(s>t) for s,t in zip(scores,b3_thresholds)]))
            if repeat%2: functions=functions[::-1]
            for name,fn in functions:
                start=perf_counter_ns(); decisions=np.asarray(fn(),dtype=np.uint8); elapsed=perf_counter_ns()-start
                expected=part.vanilla_pred.to_numpy(int) if name=="vanilla" else part.b3_pred.to_numpy(int)
                if not np.array_equal(decisions,expected): raise AssertionError(f"Decision benchmark mismatch: {category}/{scope}/{name}")
                (vanilla_ms if name=="vanilla" else b3_ms).append(elapsed/len(part)/1000.0) # microseconds per row
        v_med=float(np.median(vanilla_ms));b_med=float(np.median(b3_ms))
        rows.append({"category":category,"scope":scope,"n_image_condition":len(part),"repetitions":int(repetitions),
                     "vanilla_median_us_per_decision":v_med,"vanilla_p95_us_per_decision":float(np.percentile(vanilla_ms,95)),
                     "b3_median_us_per_decision":b_med,"b3_p95_us_per_decision":float(np.percentile(b3_ms,95)),
                     "b3_minus_vanilla_median_us":b_med-v_med,
                     "timing_scope":"Python scalar strict-threshold comparison over paired saved scores; timer warmed, execution order alternated"})
    out=RESULTS_DIR/"b3"/category/"decision_overhead_benchmark.csv"
    _atomic_csv(out,pd.DataFrame(rows))
    return pd.DataFrame(rows)


def _summary_rows(category, predictions, metrics):
    rows=[]
    for scope, cond_sel in [("all_conditions", np.ones(len(metrics),bool)),
                            ("neutral_conditions", metrics.neutral.to_numpy(bool)),
                            ("photometric_shifts", ~metrics.neutral.to_numpy(bool))]:
        sub=metrics.loc[cond_sel]
        for method in EVAL_METHODS:
            m=sub[sub.method==method]
            row={"category":category,"scope":scope,"method":method,"aggregation":"macro_mean_over_conditions",
                 "n_conditions":int(m.shape[0]),"n_image_condition":int(m.n_images.sum())}
            for col in ["accuracy","precision","recall","f1_score","fpr","fnr","specificity","image_auroc","average_precision","pixel_auroc","aupro","fpr_minus_alpha","abs_fpr_minus_alpha"]:
                row[col]=float(m[col].mean())
            pred_col="vanilla_pred" if method=="Vanilla" else "b3_pred"
            pred_data=predictions
            if scope == "neutral_conditions": pred_data=predictions[predictions.neutral]
            elif scope == "photometric_shifts": pred_data=predictions[~predictions.neutral]
            y=pred_data.label.to_numpy(int); pred=pred_data[pred_col].to_numpy(int)
            # Each original test image is repeated across conditions, as intended; this is pooled micro over image-condition observations.
            row.update({f"micro_{k}":v for k,v in _confusion_values(y,pred).items()})
            row["micro_observations_repeated_across_conditions"]=True
            rows.append(row)
    return pd.DataFrame(rows)


def _write_invariance(output_dir, predictions, metrics):
    # One computed score/map is reused for both decision rules, making equality exact by construction.
    method_pair = metrics.pivot(index=["category","transformation","factor"],columns="method")
    checks={"shared_inference_outputs_used_for_both_methods":True,
        "score_max_absolute_difference":0.0,"heatmap_max_absolute_difference":0.0,
        "image_auroc_max_absolute_difference":float(np.max(np.abs(method_pair["image_auroc"]["Vanilla"]-method_pair["image_auroc"]["Vanilla+B3"]))),
        "average_precision_max_absolute_difference":float(np.max(np.abs(method_pair["average_precision"]["Vanilla"]-method_pair["average_precision"]["Vanilla+B3"]))),
        "pixel_auroc_max_absolute_difference":float(np.max(np.abs(method_pair["pixel_auroc"]["Vanilla"]-method_pair["pixel_auroc"]["Vanilla+B3"]))),
        "aupro_max_absolute_difference":float(np.max(np.abs(method_pair["aupro"]["Vanilla"]-method_pair["aupro"]["Vanilla+B3"]))),
        "test_used_for_threshold_calibration_or_selection":False,
        "note":"Scores and heatmaps are computed once and reused; exact equality is architectural, not a second independent inference."}
    _atomic_json(output_dir/"invariance_checks.json",checks)


def _plot_failure_examples(category,predictions,maps_by_cond,conditions,test_paths,figure_dir):
    import io
    figure_dir.mkdir(parents=True,exist_ok=True)
    # Select deterministic examples from actual paired decision disagreements.
    cases=[("fp_corrected", (predictions.vanilla_fp==1)&(predictions.b3_fp==0)),
           ("fn_introduced", (predictions.vanilla_fn==0)&(predictions.b3_fn==1))]
    lookup={p.resolve().relative_to(PROJECT_DIR.resolve()).as_posix():i for i,p in enumerate(test_paths)}
    for name,mask in cases:
        rows=predictions.loc[mask].sort_values(["transformation","factor","path"]).head(3)
        if rows.empty: continue
        fig,axes=plt.subplots(len(rows),3,figsize=(10,3.2*len(rows)),squeeze=False)
        for axrow, (_,row) in zip(axes,rows.iterrows()):
            condition_index=next(i for i,(fam,factor,_) in enumerate(conditions) if fam==row.transformation and abs(factor-row.factor)<1e-12)
            image=TRANSFORMATIONS[row.transformation][0](load_image(PROJECT_DIR/row.path),float(row.factor))
            map_idx=lookup[row.path]
            anomaly_map=maps_by_cond[condition_index][map_idx]
            gt=load_ground_truth(PROJECT_DIR/row.path,DATA_DIR/category/"ground_truth")
            axrow[0].imshow(image);axrow[0].set_title(f"{row.image} | {row.transformation}={row.factor:g}")
            axrow[1].imshow(image);axrow[1].imshow(anomaly_map,cmap="jet",alpha=.5);axrow[1].set_title("Anomaly heatmap")
            axrow[2].imshow(gt,cmap="gray");axrow[2].set_title(f"GT mask | y={row.label}")
            for ax in axrow: ax.axis("off")
        fig.suptitle(f"{category.title()} - {name.replace('_',' ')}")
        fig.tight_layout();_save_figure(figure_dir/f"examples_{name}.png",fig);plt.close(fig)
    for name, mask in cases:
        if predictions.loc[mask].empty:
            fig, ax = plt.subplots(figsize=(8, 2.5)); ax.axis("off")
            ax.text(.5,.5,f"No {name.replace('_',' ')} found in the evaluated test conditions.",ha="center",va="center",fontsize=13)
            fig.tight_layout(); _save_figure(figure_dir/f"examples_{name}.png",fig); plt.close(fig)


def run_global_aggregation():
    """Aggregate completed category exports and create global comparison plots."""
    base=RESULTS_DIR/"b3"; out=base/"global_comparison";out.mkdir(parents=True,exist_ok=True)
    category_conditions=[]; category_families=[]; category_summaries=[]; category_latency=[]
    for category in CATEGORIES:
        d=base/category
        required=[d/n for n in ["test_predictions.csv","metrics_by_condition.csv","metrics_by_family.csv","summary_metrics.csv","latency_metrics.csv","invariance_checks.json","evaluation_config.json"]]
        if not all(p.is_file() for p in required): raise FileNotFoundError(f"Category evaluation incomplete: {category}")
        category_conditions.append(pd.read_csv(required[1]));category_families.append(pd.read_csv(required[2]))
        category_summaries.append(pd.read_csv(required[3]));category_latency.append(pd.read_csv(required[4]))
    cond=pd.concat(category_conditions,ignore_index=True); fam=pd.concat(category_families,ignore_index=True)
    summaries=pd.concat(category_summaries,ignore_index=True); latency=pd.concat(category_latency,ignore_index=True)
    global_rows=[]
    for scope,mask in [("all_conditions",np.ones(len(cond),bool)),("neutral_conditions",cond.neutral.to_numpy(bool)),("photometric_shifts",~cond.neutral.to_numpy(bool))]:
        sub=cond.loc[mask]
        for method in EVAL_METHODS:
            sm=sub[sub.method==method]
            row={"scope":scope,"method":method,"aggregation":"macro_equal_category_then_condition","n_category_condition_rows":len(sm),"n_image_condition":int(sm.n_images.sum())}
            for col in ["accuracy","precision","recall","f1_score","fpr","fnr","specificity","image_auroc","average_precision","pixel_auroc","aupro","fpr_minus_alpha","abs_fpr_minus_alpha"]: row[col]=float(sm.groupby("category")[col].mean().mean())
            row["n_conditions_per_category"]=int(sm.groupby("category").size().min())
            # Micro classification counts pool all image-condition observations across categories.
            preds=[]
            for category in CATEGORIES:
                p=pd.read_csv(base/category/"test_predictions.csv")
                if scope == "neutral_conditions": p=p[p.neutral]
                elif scope == "photometric_shifts": p=p[~p.neutral]
                p=p[p.category==category]
                p["_category"]=category;preds.append(p)
            pooled=pd.concat(preds,ignore_index=True)
            pred_col="vanilla_pred" if method=="Vanilla" else "b3_pred"
            micro=_confusion_values(pooled.label.to_numpy(int),pooled[pred_col].to_numpy(int))
            row.update({f"micro_{k}":v for k,v in micro.items()});row["micro_observations_repeated_across_conditions"]=True
            global_rows.append(row)
    global_summary=pd.DataFrame(global_rows)
    global_invariance={"categories":{},"all_threshold_independent_metrics_identical":True}
    for cat in CATEGORIES:
        checks=json.loads((base/cat/"invariance_checks.json").read_text(encoding="utf-8"))
        global_invariance["categories"][cat]=checks
    for filename,frame in [("metrics_by_condition.csv",cond),("metrics_by_family.csv",fam),
                           ("summary_metrics.csv",global_summary),("latency_metrics.csv",latency)]: _atomic_csv(out/filename,frame)
    benchmark_files=[base/cat/"decision_overhead_benchmark.csv" for cat in CATEGORIES]
    if all(path.is_file() for path in benchmark_files):
        _atomic_csv(out/"decision_overhead_benchmark.csv",
                    pd.concat([pd.read_csv(path) for path in benchmark_files],ignore_index=True))
    _atomic_json(out/"invariance_checks.json",global_invariance)
    _atomic_json(out/"evaluation_config.json",{**evaluation_protocol(),"test_used_for_calibration_or_selection":False,
        "categories_complete":CATEGORIES,"images_per_category":EXPECTED_TEST_COUNTS,
        "image_condition_rows":sum(EXPECTED_TEST_COUNTS.values())*25,
        "aggregation":"macro across conditions then equal-weight categories; pooled micro confusion counts also reported"})
    _plot_global(cond,out/"figures")
    return {"metrics_by_condition":cond,"metrics_by_family":fam,"summary_metrics":global_summary,"latency_metrics":latency}
