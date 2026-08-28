import numpy as np
from scipy.spatial import KDTree
from typing import List, Optional


# ==============================
# Utility: ensure input is numpy array (compatible with Tensor)
# ==============================
def to_numpy(x):
    """Convert Tensor to numpy array (return directly if already numpy)"""
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy()
    elif hasattr(x, 'cpu'):
        return x.cpu().numpy()
    return np.asarray(x)


# ==============================
# 1. IoU (Intersection over Union) - dedicated for hard palate class
# ==============================
def calculate_iou(
        pred_label: np.ndarray,
        gt_label: np.ndarray,
        target_class: int = 1
) -> float:
    """
    Compute IoU for hard palate class (single sample, no batch)

    Parameters:
        pred_label: predicted labels [N]
        gt_label: ground truth labels [N]
        target_class: default 1

    Returns:
        IoU for the specified class for a single sample
    """
    pred_label = to_numpy(pred_label)
    gt_label = to_numpy(gt_label)

    # Force check that input is 1D single sample, prevent accidental batch input
    assert pred_label.ndim == 1 and gt_label.ndim == 1, "Only supports 1D single-sample input [N]"

    pred_mask = (pred_label == target_class)
    gt_mask = (gt_label == target_class)

    # Compute intersection and union
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()

    # Avoid division by zero: if both are empty (no hard palate points), IoU is defined as 1 (perfect match)
    if union == 0:
        iou=1.0
    else:
        iou=intersection / union

    return iou # return IoU


# ==============================
# 2. Dice Coefficient (F1-score) - dedicated for hard palate class
# ==============================
def calculate_dice(
    pred_label: np.ndarray,  # input shape: [N] single point cloud!
    gt_label: np.ndarray,    # input shape: [N]
    target_class: int = 1
) -> float:
    """
    Compute Dice coefficient for hard palate on a single point cloud sample
    Input must be 1D array: [N]
    """
    pred_label = to_numpy(pred_label)
    gt_label = to_numpy(gt_label)

    # Only for current single sample
    pred_mask = (pred_label == target_class)
    gt_mask = (gt_label == target_class)

    intersection = np.logical_and(pred_mask, gt_mask).sum()
    pred_sum = pred_mask.sum()
    gt_sum = gt_mask.sum()

    # Prevent division by zero
    if pred_sum + gt_sum == 0:
        return 1.0
    else:
        return 2 * intersection / (pred_sum + gt_sum + 1e-8)


# ==============================
# 3. Sensitivity (Recall) - core clinical safety metric
# ==============================
def calculate_sensitivity(
        pred_label: np.ndarray,
        gt_label: np.ndarray,
        target_class: int = 1
) -> float:
    """
    Compute sensitivity (recall) for hard palate class:
    proportion of true hard palate points correctly predicted (better to overdetect than miss)

    Parameters:
        pred_label: predicted labels [N]
        gt_label: ground truth labels [N]
        target_class: hard palate class ID

    Returns:
        average Sensitivity
    """
    pred_label = to_numpy(pred_label)
    gt_label = to_numpy(gt_label)

    pred_mask = (pred_label == target_class)
    gt_mask = (gt_label == target_class)

    tp = np.logical_and(pred_mask, gt_mask).sum()  # true positives
    fn = np.logical_and(~pred_mask, gt_mask).sum()  # false negatives (missed detections)

    # If there are no true hard palate points, Sensitivity is defined as 1 (no missed detections)
    if tp + fn == 0:
        sensitivity=1.0
    else:
        sensitivity=tp / (tp + fn + 1e-8)

    return sensitivity


# ==============================
# 4. Precision - prediction reliability metric
# ==============================
def calculate_precision(
        pred_label: np.ndarray,
        gt_label: np.ndarray,
        target_class: int = 1
) -> float:
    """
    Compute precision for hard palate class:
    proportion of points predicted as hard palate that are truly hard palate (reduce false positives)

    Parameters:
        pred_label: predicted labels [B, N] or [N]
        gt_label: ground truth labels [B, N] or [N]
        target_class: hard palate class ID

    Returns:
        average Precision
    """
    pred_label = to_numpy(pred_label)
    gt_label = to_numpy(gt_label)

    pred_mask = (pred_label == target_class)
    gt_mask = (gt_label == target_class)

    tp = np.logical_and(pred_mask, gt_mask).sum()  # true positives
    fp = np.logical_and(pred_mask, ~gt_mask).sum()  # false positives (misclassifications)

    # If no points predicted as hard palate, Precision is defined as 1 (no false positives)
    if tp + fp == 0:
        precision=1.0
    else:
        precision=tp / (tp + fp + 1e-8)

    return precision

def calculate_specificity(
        pred_label: np.ndarray,
        gt_label: np.ndarray,
        target_class: int = 1
) -> float:
    """
    Compute specificity for hard palate class:
    proportion of all true non-hard-palate background points that are correctly predicted as background.
    Measures the model's ability to distinguish normal background and avoid false positive segmentations.

    Parameters:
        pred_label: predicted labels [B, N] or [N]
        gt_label: ground truth labels [B, N] or [N]
        target_class: hard palate class ID

    Returns:
        average Specificity
    """
    pred_label = to_numpy(pred_label)
    gt_label = to_numpy(gt_label)

    # True target (hard palate), true background
    gt_pos = (gt_label == target_class)
    gt_neg = ~gt_pos
    # Predicted target (hard palate), predicted background
    pred_pos = (pred_label == target_class)
    pred_neg = ~pred_pos

    tn = np.logical_and(pred_neg, gt_neg).sum()  # true negatives: true background, predicted as background
    fp = np.logical_and(pred_pos, gt_neg).sum()  # false positives: true background, misclassified as hard palate

    # If the entire image has no background points, the metric is meaningless; set specificity to 1
    if tn + fp == 0:
        spec = 1.0
    else:
        spec = tn / (tn + fp + 1e-8)

    return spec


# ==============================
# 5. ASD (Average Symmetric Surface Distance) - geometric fidelity
# ==============================


# ==============================================================================
# 1. ASD (correct, your original logic is fine; I only standardized the empty value rule)
# ==============================================================================
def calculate_asd(
        xyz: np.ndarray,
        pred_label: np.ndarray,
        gt_label: np.ndarray,
        target_class: int = 1
) -> float:
    xyz = to_numpy(xyz)
    pred_label = to_numpy(pred_label)
    gt_label = to_numpy(gt_label)

    pred_mask = (pred_label == target_class)
    gt_mask = (gt_label == target_class)

    pred_points = xyz[pred_mask]
    gt_points = xyz[gt_mask]

    # Medical standard empty value rule
    if len(gt_points) == 0 and len(pred_points) == 0:
        return 0.0
    if len(gt_points) == 0 or len(pred_points) == 0:
        return 1000.0  # indicates complete mismatch

    tree_gt = KDTree(gt_points)
    dist_p2g, _ = tree_gt.query(pred_points)

    tree_pred = KDTree(pred_points)
    dist_g2p, _ = tree_pred.query(gt_points)

    return (np.mean(dist_p2g) + np.mean(dist_g2p)) / 2

# ==============================================================================
# 2. HD95 (fixed: 100% medical standard)
# ==============================================================================
def calculate_hd95(
        xyz: np.ndarray,
        pred_label: np.ndarray,
        gt_label: np.ndarray,
        target_class: int = 1,  # must be 1 here!
        percentile: int = 95
) -> float:
    xyz = to_numpy(xyz)
    pred_label = to_numpy(pred_label)
    gt_label = to_numpy(gt_label)

    pred_mask = (pred_label == target_class)
    gt_mask = (gt_label == target_class)

    pred_points = xyz[pred_mask]
    gt_points = xyz[gt_mask]

    if len(gt_points) == 0 and len(pred_points) == 0:
        return 0.0
    if len(gt_points) == 0 or len(pred_points) == 0:
        return 1000.0

    tree_gt = KDTree(gt_points)
    dist_p2g, _ = tree_gt.query(pred_points)

    tree_pred = KDTree(pred_points)
    dist_g2p, _ = tree_pred.query(gt_points)

    hd95_p = np.percentile(dist_p2g, percentile, interpolation='nearest')
    hd95_g = np.percentile(dist_g2p, percentile, interpolation='nearest')

    return max(hd95_p, hd95_g)

# ==============================================================================
# 3. Boundary Precision (the version actually used in the paper)
# ==============================================================================
def calculate_boundary_precision(
        xyz, pred_label, gt_label,
        target_class=1,
        dist_threshold=1.0
):
    xyz = to_numpy(xyz)
    pred_label = to_numpy(pred_label)
    gt_label = to_numpy(gt_label)

    pred_p = xyz[pred_label == target_class]
    gt_p = xyz[gt_label == target_class]
    other_p = xyz[gt_label != target_class]

    if len(pred_p) == 0 or len(gt_p) == 0 or len(other_p) == 0:
        return 0.0

    tree_other = KDTree(other_p)
    d_gt, _ = tree_other.query(gt_p)
    gt_boundary = gt_p[d_gt < dist_threshold]

    if len(gt_boundary) == 0:
        return 0.0

    d_pred, _ = tree_other.query(pred_p)
    pred_boundary = pred_p[d_pred < dist_threshold]

    if len(pred_boundary) == 0:
        return 0.0

    tree_gtb = KDTree(gt_boundary)
    d, _ = tree_gtb.query(pred_boundary)
    tp = (d < dist_threshold).sum()

    return tp / len(pred_boundary)


def calculate_all_class_accuracy(pred_np, target_np, num_classes):
    """
    General: compute Accuracy for each class
    :param pred_np: predicted labels
    :param target_np: ground truth labels
    :param num_classes: total number of classes (e.g., 2)
    :return: accuracy list for each class [class0_acc, class1_acc, ...]
    """
    class_acc = []  # store accuracy for each class

    # Loop over classes 0,1,2,...,num_classes-1
    for class_id in range(num_classes):

        # 1. Find all points where ground truth == current class
        mask_true = (target_np == class_id)

        # 2. Total number of points for this class
        total = np.sum(mask_true)

        # 3. Correctly predicted points: prediction == current class AND ground truth == current class
        correct = np.sum((pred_np == class_id) & mask_true)

        # 4. Compute accuracy (prevent division by zero, avoid NaN)
        if total == 0:
            acc = 1.0
        else:
            acc = correct / total

        class_acc.append(acc)

    return class_acc


def evaluate_single_segmentation(
        raw_xyz: np.ndarray,
        pred_label: np.ndarray,
        gt_label: np.ndarray,
        num_cls: int,
        target_class: int = 1,
        metric_list: list = None
) -> dict:
    """
    Single-sample 3D point cloud segmentation geometric metric evaluation (general for hard palate/teeth/organs)
    Compute specified metrics on demand to reduce redundant computation; distance units are millimeters (mm)

    Parameters
    ----------
    raw_xyz : np.ndarray
        Original 3D coordinates, shape (N, 3)
    pred_label : np.ndarray
        Model predicted point labels, shape (N,)
    gt_label : np.ndarray
        Ground truth labels, shape (N,)
    num_cls : int
        Total number of segmentation classes
    target_class : int
        Foreground class to evaluate (hard palate is usually 0)
    metric_list : list
        List of metric names to compute, optional all valid keys:
        ["acc", "iou", "dice", "sensitivity", "specificity",
         "precision", "asd", "hd95", "boundary_precision"]
        If not provided, all metrics are computed by default.

    Returns
    -------
    dict
        Only the key-value pairs for the metrics specified in metric_list
    """
    # Map all valid metrics to their computation functions
    metric_func_map = {
        "acc": lambda: calculate_all_class_accuracy(pred_label, gt_label, num_classes=num_cls),
        "iou": lambda: calculate_iou(pred_label, gt_label, target_class),
        "dice": lambda: calculate_dice(pred_label, gt_label, target_class),
        "sensitivity": lambda: calculate_sensitivity(pred_label, gt_label, target_class),
        "specificity": lambda: calculate_specificity(pred_label, gt_label, target_class),
        "precision": lambda: calculate_precision(pred_label, gt_label, target_class),
        "asd": lambda: calculate_asd(raw_xyz, pred_label, gt_label, target_class),
        "hd95": lambda: calculate_hd95(raw_xyz, pred_label, gt_label, target_class),
        "boundary_precision": lambda: calculate_boundary_precision(raw_xyz, pred_label, gt_label, target_class)
    }
    all_valid_keys = list(metric_func_map.keys())

    # Determine which metrics to compute this time
    if metric_list is None:
        calc_keys = all_valid_keys
    else:
        # Filter out invalid metric names
        calc_keys = [k for k in metric_list if k in all_valid_keys]

    metrics = {}
    # Only execute needed computations to avoid extra overhead
    for key in calc_keys:
        metrics[key] = metric_func_map[key]()

    return metrics


# ==============================
# Example: batch computation of all metrics (adapt for [batch,,])
# ==============================
import numpy as np

def evaluate_avg_segmentation_with_batch(
        raw_xyz: np.ndarray,
        pred_label: np.ndarray,
        gt_label: np.ndarray,
        num_cls: int,
        target_class: int = 1,
        metric_list: list = None
) -> dict:
    """
    Batch 3D point cloud segmentation metric evaluation, compute specified metrics on demand to reduce redundant computation.
    Supports: acc, precision, sensitivity, specificity, dice, hd95, asd, iou, boundary_precision
    All distance units: millimeters (mm)

    Parameters
    ----------
    raw_xyz : np.ndarray
        Original 3D coordinates, shape (B,N,3)
    pred_label : np.ndarray
        Model predicted point labels, shape (B,N,)
    gt_label : np.ndarray
        Ground truth labels, shape (B,N,)
    num_cls : int
        Total number of segmentation classes
    target_class : int
        Foreground target class (hard palate usually 0)
    metric_list : list
        List of metric names to compute and return, optional values:
        ["acc", "precision", "sensitivity", "specificity", "dice", "hd95", "asd", "iou", "boundary_precision"]
        If not provided, all metrics are computed by default.

    Returns
    -------
    dict
        keys are metric names, values are average metrics across all samples in batch
    """
    # Default compute all metrics
    all_metric_keys = [
        "acc", "precision", "sensitivity", "specificity",
        "dice", "hd95", "asd", "iou", "boundary_precision"
    ]
    if metric_list is None:
        calc_metrics = all_metric_keys
    else:
        # Filter out invalid metric names
        calc_metrics = [m for m in metric_list if m in all_metric_keys]

    B = raw_xyz.shape[0]
    # Initialize accumulation dictionary, only keep metrics to compute
    batch_sum = {k: 0.0 for k in calc_metrics}

    for b in range(B):
        # Single-sample metric computation
        metrics_i = evaluate_single_segmentation(
            raw_xyz[b, :, :3],
            pred_label[b],
            gt_label[b],
            num_cls=num_cls,
            target_class=target_class,
            metric_list=calc_metrics
        )


        # Only accumulate needed metrics
        for k in calc_metrics:
            if k =="acc":
                batch_sum[k] += metrics_i[k][target_class]
            else:
                batch_sum[k] += metrics_i[k]

    # Average over batch and construct return dictionary
    result = {k: batch_sum[k] / B for k in calc_metrics}
    return result