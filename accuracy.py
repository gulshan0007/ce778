"""
accuracy.py
-----------
Computes accuracy metrics for comparing water extraction methods.

Metrics implemented (same as the paper):
  - Precision  : TP / (TP + FP)  — How many detected water pixels are correct?
  - Recall     : TP / (TP + FN)  — How many actual water pixels did we find?
  - F1 Score   : Harmonic mean of Precision and Recall
  - IoU        : TP / (TP + FP + FN)  — Intersection over Union
  - Accuracy   : (TP + TN) / Total

The paper uses mIoU (mean IoU) as the primary metric.
  - NDWI achieved  3.28 mIoU on the paper's dataset
  - MNDWI achieved 10.44 mIoU on the paper's dataset
  - Best CNN (R2U-Net + PCT) achieved 76.024 mIoU
"""

import numpy as np


def compute_confusion_matrix(mask1, mask2):
    """
    Compute confusion matrix components between two binary masks.

    Parameters:
        mask1 (np.ndarray): First binary mask (reference/ground truth).
        mask2 (np.ndarray): Second binary mask (prediction).

    Returns:
        dict: Dictionary with TP, TN, FP, FN counts.
    """
    mask1 = mask1.astype(bool)
    mask2 = mask2.astype(bool)

    tp = np.sum(mask1 & mask2)       # Both say water
    tn = np.sum(~mask1 & ~mask2)     # Both say non-water
    fp = np.sum(~mask1 & mask2)      # Pred says water, ref says no
    fn = np.sum(mask1 & ~mask2)      # Ref says water, pred says no

    return {'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn)}


def compute_metrics(mask1, mask2, name1="Reference", name2="Prediction"):
    """
    Compute all accuracy metrics between two binary masks.

    Parameters:
        mask1 (np.ndarray): Reference mask.
        mask2 (np.ndarray): Prediction mask.
        name1 (str): Label for mask1.
        name2 (str): Label for mask2.

    Returns:
        dict: Dictionary with all metrics.
    """
    cm = compute_confusion_matrix(mask1, mask2)
    tp, tn, fp, fn = cm['TP'], cm['TN'], cm['FP'], cm['FN']
    total = tp + tn + fp + fn

    # Avoid division by zero
    eps = 1e-10

    precision = tp / (tp + fp + eps)
    recall    = tp / (tp + fn + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)
    iou       = tp / (tp + fp + fn + eps)
    accuracy  = (tp + tn) / (total + eps)

    metrics = {
        'Precision': precision * 100,
        'Recall': recall * 100,
        'F1 Score': f1 * 100,
        'IoU': iou * 100,
        'Accuracy': accuracy * 100,
        'TP': tp,
        'TN': tn,
        'FP': fp,
        'FN': fn
    }

    return metrics


def print_metrics(metrics, title="Metrics"):
    """
    Print metrics in a formatted table.

    Parameters:
        metrics (dict): Metrics dictionary from compute_metrics().
        title   (str) : Title for the table.
    """
    print(f"\n{'=' * 50}")
    print(f"  {title}")
    print(f"{'=' * 50}")
    print(f"  Precision : {metrics['Precision']:.2f}%")
    print(f"  Recall    : {metrics['Recall']:.2f}%")
    print(f"  F1 Score  : {metrics['F1 Score']:.2f}%")
    print(f"  IoU       : {metrics['IoU']:.2f}%")
    print(f"  Accuracy  : {metrics['Accuracy']:.2f}%")
    print(f"  TP={metrics['TP']}  TN={metrics['TN']}  "
          f"FP={metrics['FP']}  FN={metrics['FN']}")
    print(f"{'=' * 50}")


def print_comparison_table(results_dict):
    """
    Print a comparison table of multiple methods.

    Parameters:
        results_dict (dict): {method_name: metrics_dict}
    """
    print(f"\n{'=' * 70}")
    print(f"  COMPARISON: Index Methods vs Paper's CNN Results")
    print(f"{'=' * 70}")
    print(f"  {'Method':<25} {'IoU':>8} {'Precision':>10} "
          f"{'Recall':>8} {'F1':>8}")
    print(f"  {'-' * 62}")

    for method, metrics in results_dict.items():
        if isinstance(metrics, dict):
            print(f"  {method:<25} {metrics['IoU']:>7.2f}% "
                  f"{metrics['Precision']:>9.2f}% "
                  f"{metrics['Recall']:>7.2f}% "
                  f"{metrics['F1 Score']:>7.2f}%")
        else:
            # For paper results (just mIoU number)
            print(f"  {method:<25} {metrics:>7.2f}%  "
                  f"{'(from paper)':>28}")

    print(f"{'=' * 70}")


def compare_masks_summary(mask_ndwi, mask_mndwi):
    """
    Print a quick summary comparing NDWI and MNDWI masks.

    Parameters:
        mask_ndwi  (np.ndarray): NDWI binary mask.
        mask_mndwi (np.ndarray): MNDWI binary mask.
    """
    total = mask_ndwi.size

    ndwi_water = np.sum(mask_ndwi == 1)
    mndwi_water = np.sum(mask_mndwi == 1)

    # Agreement analysis
    both_water = np.sum((mask_ndwi == 1) & (mask_mndwi == 1))
    only_ndwi  = np.sum((mask_ndwi == 1) & (mask_mndwi == 0))
    only_mndwi = np.sum((mask_ndwi == 0) & (mask_mndwi == 1))
    agree      = np.sum(mask_ndwi == mask_mndwi)

    print(f"\n{'=' * 50}")
    print(f"  NDWI vs MNDWI Comparison")
    print(f"{'=' * 50}")
    print(f"  NDWI water pixels  : {ndwi_water:>8} ({ndwi_water/total*100:.2f}%)")
    print(f"  MNDWI water pixels : {mndwi_water:>8} ({mndwi_water/total*100:.2f}%)")
    print(f"  Both agree (water) : {both_water:>8} ({both_water/total*100:.2f}%)")
    print(f"  Only NDWI          : {only_ndwi:>8} ({only_ndwi/total*100:.2f}%)")
    print(f"  Only MNDWI         : {only_mndwi:>8} ({only_mndwi/total*100:.2f}%)")
    print(f"  Overall agreement  : {agree:>8} ({agree/total*100:.2f}%)")
    print(f"{'=' * 50}")
