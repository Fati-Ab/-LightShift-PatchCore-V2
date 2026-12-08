"""Split conformal calibration for image-level anomaly scores."""

from decimal import Decimal, InvalidOperation, ROUND_CEILING
from numbers import Integral
import math

import numpy as np

from src.config import ALPHA


def _validated_alpha(alpha):
    if isinstance(alpha, (bool, np.bool_)):
        raise ValueError("alpha doit être un réel strictement compris entre 0 et 1.")
    try:
        value = Decimal(str(alpha))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError("alpha doit être un réel strictement compris entre 0 et 1.") from None
    if not value.is_finite() or not Decimal(0) < value < Decimal(1):
        raise ValueError("alpha doit être un réel strictement compris entre 0 et 1.")
    return value


def conformal_order_rank(n, alpha=ALPHA):
    """Return ceil((n + 1) * (1 - alpha)) using decimal arithmetic.

    The returned rank is one-based in ascending score order. A rank greater
    than ``n`` means the finite-sample conformal threshold is positive infinity.
    ``n=0`` is explicitly supported and therefore returns an infinite threshold.
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n < 0:
        raise ValueError("n doit être un entier positif ou nul.")

    alpha_decimal = _validated_alpha(alpha)
    rank = (Decimal(int(n) + 1) * (Decimal(1) - alpha_decimal)).to_integral_value(
        rounding=ROUND_CEILING
    )
    return int(rank)


def conformal_threshold(calibration_scores, alpha=ALPHA):
    """Compute the exact split-conformal upper order statistic.

    Scores must be a one-dimensional finite numeric array. The input is never
    modified. An empty sample, or any sample whose conformal rank exceeds its
    size, returns ``math.inf``. Predictions must use the strict rule
    ``anomaly_score > threshold``.
    """
    alpha_decimal = _validated_alpha(alpha)
    try:
        raw = np.asarray(calibration_scores)
        if np.iscomplexobj(raw):
            raise ValueError("Les scores de calibration doivent être réels.")
        scores = np.asarray(calibration_scores, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Les scores de calibration doivent être un tableau numérique réel.") from None

    if scores.ndim != 1:
        raise ValueError("Les scores de calibration doivent être un tableau unidimensionnel.")
    if not np.isfinite(scores).all():
        raise ValueError("Les scores de calibration doivent tous être finis.")

    rank = conformal_order_rank(len(scores), alpha_decimal)
    if rank > len(scores):
        return math.inf

    # np.partition returns a new array, preserving the caller's input ordering.
    return float(np.partition(scores, rank - 1)[rank - 1])


def conformal_predict(anomaly_scores, threshold):
    """Apply the project's strict image-level decision rule."""
    scores = np.asarray(anomaly_scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("Les scores d'anomalie doivent être finis.")
    if isinstance(threshold, (bool, np.bool_)):
        raise ValueError("Le seuil doit être un réel fini ou +inf.")
    try:
        value = float(threshold)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Le seuil doit être un réel fini ou +inf.") from None
    if math.isnan(value) or value == -math.inf:
        raise ValueError("Le seuil doit être un réel fini ou +inf.")
    return scores > value


def json_safe_threshold(threshold):
    """Represent +inf as JSON null; retain the flag in the calling record."""
    if isinstance(threshold, (bool, np.bool_)):
        raise ValueError("Le seuil doit être un réel fini ou +inf.")
    try:
        value = float(threshold)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Le seuil doit être un réel fini ou +inf.") from None
    if math.isnan(value) or value == -math.inf:
        raise ValueError("Le seuil doit être un réel fini ou +inf.")
    return None if value == math.inf else value
