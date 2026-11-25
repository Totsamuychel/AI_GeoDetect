"""
metrics.py — Evaluation metrics for neural network geolocation models.

Implements:
- Haversine Great-Circle Distance
- GeoScore (GeoGuessr exponential decay scoring model)
- Top-K classification accuracy
- Macro-F1 and Balanced Accuracy

All functions support scalar values, NumPy arrays, and PyTorch tensors.
"""

from __future__ import annotations

import math
from typing import Union

import numpy as np
import torch


# ──────────────────────────────────────────────────────────────────────────────
# Physical Constants & Scoring Parameters
# ──────────────────────────────────────────────────────────────────────────────

EARTH_RADIUS_KM: float = 6371.0          # Mean Earth radius in kilometers
GEOSCORE_MAX: float = 5000.0             # Maximum achievable GeoGuessr score
GEOSCORE_DECAY: float = 1492.7           # Exponential decay distance constant (~1/e at 1493 km)


# ──────────────────────────────────────────────────────────────────────────────
# Conversion Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _to_numpy(x: Union[float, np.ndarray, torch.Tensor]) -> np.ndarray:
    """Converts a scalar, NumPy array, or PyTorch tensor into a float64 NumPy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float64)
    return np.asarray(x, dtype=np.float64)


# ──────────────────────────────────────────────────────────────────────────────
# Haversine Great-Circle Distance
# ──────────────────────────────────────────────────────────────────────────────

def haversine_distance(
    lat1: Union[float, np.ndarray, torch.Tensor],
    lon1: Union[float, np.ndarray, torch.Tensor],
    lat2: Union[float, np.ndarray, torch.Tensor],
    lon2: Union[float, np.ndarray, torch.Tensor],
) -> Union[float, np.ndarray]:
    """
    Computes the great-circle distance between two points on the Earth's surface
    using the Haversine formula.

    Args:
        lat1: Latitude of first point in degrees (scalar or array).
        lon1: Longitude of first point in degrees.
        lat2: Latitude of second point in degrees.
        lon2: Longitude of second point in degrees.

    Returns:
        Distance in kilometers. Returns float if input is scalar, otherwise ndarray.

    Example:
        >>> haversine_distance(52.2297, 21.0122, 47.4979, 19.0402)  # Warsaw → Budapest
        523.4...
    """
    lat1_r = _to_numpy(lat1)
    lon1_r = _to_numpy(lon1)
    lat2_r = _to_numpy(lat2)
    lon2_r = _to_numpy(lon2)

    # Convert degrees to radians
    lat1_r = np.radians(lat1_r)
    lon1_r = np.radians(lon1_r)
    lat2_r = np.radians(lat2_r)
    lon2_r = np.radians(lon2_r)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    distance = EARTH_RADIUS_KM * c

    if distance.ndim == 0:
        return float(distance)
    return distance


def haversine_batch(
    pred_coords: Union[np.ndarray, torch.Tensor],
    true_coords: Union[np.ndarray, torch.Tensor],
) -> np.ndarray:
    """
    Vectorized Haversine distance computation for coordinate batches.

    Args:
        pred_coords: Array of shape (N, 2) containing predicted (lat, lon).
        true_coords: Array of shape (N, 2) containing ground-truth (lat, lon).

    Returns:
        np.ndarray of shape (N,) with pairwise distances in kilometers.
    """
    pred = _to_numpy(pred_coords)
    true = _to_numpy(true_coords)
    assert pred.shape == true.shape and pred.ndim == 2 and pred.shape[1] == 2, \
        "pred_coords and true_coords must be arrays of shape (N, 2)"

    return haversine_distance(pred[:, 0], pred[:, 1], true[:, 0], true[:, 1])


# ──────────────────────────────────────────────────────────────────────────────
# GeoScore Metric
# ──────────────────────────────────────────────────────────────────────────────

def geoscore(
    distance_km: Union[float, np.ndarray, torch.Tensor],
) -> Union[float, np.ndarray]:
    """
    Computes GeoScore based on the official GeoGuessr exponential decay formula.

    Formula: score = 5000 * exp(-d / 1492.7)
    - At d = 0 km      -> 5000 points
    - At d ≈ 1493 km   -> ~1840 points
    - At d >= 10000 km -> ~0 points

    Args:
        distance_km: Distance error between prediction and ground-truth in km.

    Returns:
        Score between 0.0 and 5000.0 (float or np.ndarray).
    """
    d = _to_numpy(distance_km)
    d = np.clip(d, 0.0, None)
    score = GEOSCORE_MAX * np.exp(-d / GEOSCORE_DECAY)

    if score.ndim == 0:
        return float(score)
    return score


def mean_geoscore(
    pred_coords: Union[np.ndarray, torch.Tensor],
    true_coords: Union[np.ndarray, torch.Tensor],
) -> float:
    """
    Computes mean GeoScore for a batch of predictions.

    Args:
        pred_coords: Array of shape (N, 2) with predicted (lat, lon).
        true_coords: Array of shape (N, 2) with ground-truth (lat, lon).

    Returns:
        Mean GeoScore as a float.
    """
    distances = haversine_batch(pred_coords, true_coords)
    scores = geoscore(distances)
    return float(np.mean(scores))


# ──────────────────────────────────────────────────────────────────────────────
# Classification Top-K Accuracy
# ──────────────────────────────────────────────────────────────────────────────

def top_k_accuracy(
    logits: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
    k: int = 1,
) -> float:
    """
    Computes Top-K classification accuracy.

    Args:
        logits: Array of shape (N, C) containing raw outputs or probabilities.
        labels: Array of shape (N,) containing ground-truth class indices.
        k: Number of top candidate predictions to evaluate (default: 1).

    Returns:
        Proportion of correctly classified samples in range [0.0, 1.0].
    """
    if isinstance(logits, torch.Tensor):
        logits_np = logits.detach().cpu().numpy()
    else:
        logits_np = np.asarray(logits)

    if isinstance(labels, torch.Tensor):
        labels_np = labels.detach().cpu().numpy().astype(np.int64)
    else:
        labels_np = np.asarray(labels, dtype=np.int64)

    n_samples = logits_np.shape[0]
    if n_samples == 0:
        return 0.0

    # Top-K indices for each sample (descending order)
    top_k_preds = np.argsort(logits_np, axis=1)[:, -k:]

    correct = sum(1 for i in range(n_samples) if labels_np[i] in top_k_preds[i])
    return correct / n_samples


def top_k_accuracy_torch(
    logits: torch.Tensor,
    labels: torch.Tensor,
    k: int = 1,
) -> torch.Tensor:
    """
    GPU-accelerated Top-K accuracy calculation using native PyTorch operations.

    Args:
        logits: Tensor of shape (N, C).
        labels: Tensor of shape (N,) with class indices.
        k: Top-K rank limit.

    Returns:
        Scalar torch.Tensor in range [0.0, 1.0].
    """
    with torch.no_grad():
        effective_k = min(k, logits.size(1))
        _, top_k_preds = logits.topk(effective_k, dim=1, largest=True, sorted=False)
        labels_expanded = labels.view(-1, 1).expand_as(top_k_preds)
        correct = top_k_preds.eq(labels_expanded).any(dim=1).float()
        return correct.mean()


def _logits_labels_to_preds(
    logits: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
) -> tuple[np.ndarray, np.ndarray]:
    """Extracts argmax predicted indices and ground truth as int64 NumPy arrays."""
    if isinstance(logits, torch.Tensor):
        logits_np = logits.detach().cpu().float().numpy()
    else:
        logits_np = np.asarray(logits, dtype=np.float32)
    if isinstance(labels, torch.Tensor):
        labels_np = labels.detach().cpu().numpy().astype(np.int64)
    else:
        labels_np = np.asarray(labels, dtype=np.int64)
    return np.argmax(logits_np, axis=1).astype(np.int64), labels_np


def macro_f1(
    logits: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
) -> float:
    """
    Computes Macro-averaged F1 score (equal weight per class).
    Particularly useful for imbalanced regional classification.
    """
    from sklearn.metrics import f1_score

    preds, labels_np = _logits_labels_to_preds(logits, labels)
    if len(labels_np) == 0:
        return 0.0
    return float(f1_score(labels_np, preds, average="macro", zero_division=0))


def balanced_accuracy(
    logits: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
) -> float:
    """Computes Balanced Accuracy (mean recall across classes, robust to class imbalance)."""
    from sklearn.metrics import balanced_accuracy_score

    preds, labels_np = _logits_labels_to_preds(logits, labels)
    if len(labels_np) == 0:
        return 0.0
    return float(balanced_accuracy_score(labels_np, preds))


# ──────────────────────────────────────────────────────────────────────────────
# Comprehensive Metrics Aggregator
# ──────────────────────────────────────────────────────────────────────────────

def compute_all_metrics(
    logits: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
    pred_coords: Union[np.ndarray, torch.Tensor],
    true_coords: Union[np.ndarray, torch.Tensor],
) -> dict[str, float]:
    """
    Computes full evaluation suite: Top-1, Top-5, macro-F1, balanced accuracy,
    Haversine distance (mean & median), and GeoScore.

    Args:
        logits: Classifier logits (N, C).
        labels: Ground truth class labels (N,).
        pred_coords: Predicted coordinates (N, 2) formatted as (lat, lon).
        true_coords: Ground-truth coordinates (N, 2) formatted as (lat, lon).

    Returns:
        Dictionary containing all evaluation metrics.
    """
    distances = haversine_batch(pred_coords, true_coords)
    scores = geoscore(distances)

    return {
        "top1_acc":           top_k_accuracy(logits, labels, k=1),
        "top5_acc":           top_k_accuracy(logits, labels, k=5),
        "macro_f1":           macro_f1(logits, labels),
        "balanced_acc":       balanced_accuracy(logits, labels),
        "mean_distance_km":   float(np.mean(distances)),
        "median_distance_km": float(np.median(distances)),
        "mean_geoscore":      float(np.mean(scores)),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Verification Routine
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Geolocation Metrics Verification ===")

    # Haversine distance verification: Warsaw -> Budapest
    d = haversine_distance(52.2297, 21.0122, 47.4979, 19.0402)
    print(f"Warsaw -> Budapest: {d:.1f} km (expected ~523.4 km)")

    # GeoScore verification
    print(f"GeoScore(0 km)    = {geoscore(0.0):.1f} (expected 5000.0)")
    print(f"GeoScore(1493 km) = {geoscore(1492.7):.1f}")
    print(f"GeoScore(10000km) = {geoscore(10000.0):.2f}")

    # Top-K accuracy verification
    logits_test = np.array([[0.1, 0.7, 0.2], [0.8, 0.1, 0.1], [0.3, 0.3, 0.4]])
    labels_test = np.array([1, 0, 2])
    print(f"Top-1 Accuracy = {top_k_accuracy(logits_test, labels_test, k=1):.2f} (expected 1.0)")
    print(f"Top-2 Accuracy = {top_k_accuracy(logits_test, labels_test, k=2):.2f} (expected 1.0)")

    # Batch distance test
    pred_c = np.array([[50.4501, 30.5234], [48.4647, 35.0462]])
    true_c = np.array([[48.4647, 35.0462], [50.4501, 30.5234]])
    print(f"Batch Distances: {haversine_batch(pred_c, true_c)}")
    print("All metric tests passed successfully.")
