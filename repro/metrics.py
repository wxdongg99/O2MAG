"""Reproduce eval/test-localization.py, including its different GT rules for AP and PRO."""

import numpy as np
from scipy.ndimage import label
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from eval.unet_utils.au_pro_util import trapezoid
from repro.common import require


def classify(labels, logits):
    prediction = np.argmax(logits, axis=1)
    require(len(labels) == len(logits) > 0 and np.isfinite(logits).all(), "Invalid logits")
    confusion = np.zeros((logits.shape[1], logits.shape[1]), dtype=int)
    np.add.at(confusion, (labels, prediction), 1)
    require((confusion.sum(1) > 0).all(), "Missing test class")
    return dict(
        accuracy=float(np.mean(labels == prediction)),
        correct=int(np.trace(confusion)),
        macro_recall=float((confusion.diagonal() / confusion.sum(1)).mean()),
        confusion=confusion.tolist(),
    )


def pixel_metrics(truth, pred):
    """Rank positives against sorted negatives. Preserve ties and sklearn AP exactly."""
    pos = np.sort(pred[truth])
    neg = np.sort(pred[~truth])
    require(len(pos) and len(neg), "Expected both pixel labels")
    scores, count = np.unique(pos, return_counts=True)
    lo = np.searchsorted(neg, scores, side="left")
    hi = np.searchsorted(neg, scores, side="right")
    roc = np.sum((lo + hi) * count) / (2.0 * len(pos) * len(neg))
    tp = count[::-1].cumsum()[::-1]
    ap = np.sum(count * (tp / (tp + len(neg) - lo))) / len(pos)
    # Official sweep is strict > on float64 scores, including both 0.00 and 1.00.
    thresholds = np.arange(0.0, 1.001, 0.01)
    hits = len(pos) - np.searchsorted(pos, thresholds, side="right")
    false = len(neg) - np.searchsorted(neg, thresholds, side="right")
    prec = hits / (hits + false + 1e-8)
    rec = hits / (len(pos) + 1e-8)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    return dict(auroc_p=float(roc), ap_p=float(ap), f1_p=float(f1.max()))


class Localization:
    """Cache the ground truth and region indices across epochs, never model outputs."""

    def __init__(self, labels, masks):
        self.labels = labels
        self.masks = masks
        # Source implementation takes uint8 after /255 for AP, any nonzero for PRO.
        self.binary = masks.astype(np.uint8).astype(bool)
        self.regions = []
        for i, mask in enumerate(masks):
            regions, n = label(mask, structure=np.ones((3, 3), dtype=int))
            for j in range(1, n + 1):
                self.regions.append((i, np.flatnonzero(regions == j)))
        require(len(self.regions) > 0 and len(masks) == len(labels), "Missing regions")
        self.ok = masks == 0
        self.positions = np.linspace(0, self.ok.sum() - 1, num=100, dtype=int)
        self.fprs = np.r_[1.0, 1.0 - (self.positions + 1) / self.ok.sum()][::-1]

    def pro(self, pred):
        # Same quantiles, <= exclusion and connected component weighting as au_pro_util.
        thresholds = np.sort(pred[self.ok])[self.positions]
        overlap = np.zeros(len(thresholds), dtype=float)
        for i, idx in self.regions:
            values = np.sort(pred[i].ravel()[idx])
            overlap += 1.0 - np.searchsorted(values, thresholds, side="right") / len(idx)
        pros = np.r_[1.0, overlap / len(self.regions)][::-1]
        return float(trapezoid(self.fprs, pros, x_max=0.3) / 0.3)

    def score(self, scores, maps):
        require(maps.shape == self.masks.shape and np.isfinite(maps).all(), "Invalid pixel predictions")
        precision, recall, _ = precision_recall_curve(self.labels, scores)
        f1 = np.max(2 * precision * recall / np.maximum(precision + recall, 1e-16))
        return dict(
            auroc_i=float(roc_auc_score(self.labels, scores)),
            ap_i=float(average_precision_score(self.labels, scores)),
            f1_i=float(f1),
            pro_p=self.pro(maps),
            **pixel_metrics(self.binary, maps),
        )

    def crosscheck(self, pred, metrics):
        from eval.unet_utils.au_pro_util import calculate_au_pro

        ground = self.binary.ravel()
        scores = pred.ravel()
        reference = dict(
            auroc_p=roc_auc_score(ground, scores),
            ap_p=average_precision_score(ground, scores),
            pro_p=calculate_au_pro(self.masks, pred)[0],
        )
        for k, v in reference.items():
            require(abs(metrics[k] - v) < 1e-9, f"{k} differs from upstream: {metrics[k]} vs {v}")


def selection(metrics):
    if "accuracy" in metrics:
        return metrics["accuracy"]
    return sum(metrics[k] for k in ("auroc_i", "auroc_p", "ap_p", "pro_p"))
