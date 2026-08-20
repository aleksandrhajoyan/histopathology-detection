"""Binary classification metrics, backed by scikit-learn.

The metric implementations come from scikit-learn rather than being written by hand.
ROC-AUC in particular is easy to get subtly wrong: a naive implementation mishandles tied
scores, which inflates the number on exactly the kind of model that outputs many
identical probabilities. Since ROC-AUC is this project's model-selection criterion, a
silent error there would corrupt every comparison that follows.

Threshold note
--------------
ROC-AUC is threshold-free and ranks predictions, so it is unaffected by where the
decision boundary sits. Accuracy, precision, recall, and F1 all depend on a threshold,
fixed here at 0.5. Given the 59.5 / 40.5 class balance, 0.5 is a defensible default, but
these four numbers should be read as "performance at this particular operating point",
not as intrinsic properties of the model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

DEFAULT_THRESHOLD = 0.5


@dataclass(frozen=True)
class BinaryMetrics:
    """Metrics for one evaluation pass, plus the raw confusion-matrix cells."""

    roc_auc: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    tn: int
    fp: int
    fn: int
    tp: int
    n_samples: int
    threshold: float

    @property
    def confusion_matrix(self) -> np.ndarray:
        """Rows are true classes, columns predicted: ``[[tn, fp], [fn, tp]]``."""
        return np.array([[self.tn, self.fp], [self.fn, self.tp]], dtype=int)

    def to_dict(self) -> dict:
        return asdict(self)

    def format_summary(self) -> str:
        return (
            f"roc_auc={self.roc_auc:.4f} acc={self.accuracy:.4f} "
            f"prec={self.precision:.4f} rec={self.recall:.4f} f1={self.f1:.4f}"
        )

    def format_confusion(self) -> str:
        total = max(self.n_samples, 1)
        return (
            "                 predicted 0   predicted 1\n"
            f"    actual 0   {self.tn:>11,}   {self.fp:>11,}\n"
            f"    actual 1   {self.fn:>11,}   {self.tp:>11,}\n"
            f"    (tn={self.tn:,} fp={self.fp:,} fn={self.fn:,} tp={self.tp:,}, "
            f"{self.n_samples:,} samples, "
            f"{(self.tn + self.tp) / total * 100:.2f}% correct)"
        )


def compute_binary_metrics(
    y_true,
    y_prob,
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> BinaryMetrics:
    """Compute all agreed metrics from ground truth labels and predicted probabilities.

    Args:
        y_true: Ground truth in {0, 1}, any shape that flattens to 1-D.
        y_prob: Predicted probability of the positive class in [0, 1]. Must already have
            had the sigmoid applied; passing raw logits would leave ROC-AUC correct
            (it is rank-based and sigmoid is monotonic) but silently break every
            threshold-dependent metric.
        threshold: Decision boundary for the hard-label metrics.
    """
    y_true = np.asarray(y_true).ravel().astype(int)
    y_prob = np.asarray(y_prob).ravel().astype(float)

    if y_true.shape != y_prob.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_prob {y_prob.shape}")
    if y_true.size == 0:
        raise ValueError("Cannot compute metrics on an empty array")

    y_pred = (y_prob >= threshold).astype(int)

    # ROC-AUC is undefined when only one class is present (no positive/negative pairs to
    # rank). Report NaN rather than crashing, so a degenerate subset does not abort a run.
    if len(np.unique(y_true)) < 2:
        roc_auc = float("nan")
    else:
        roc_auc = float(roc_auc_score(y_true, y_prob))

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return BinaryMetrics(
        roc_auc=roc_auc,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        n_samples=int(y_true.size),
        threshold=float(threshold),
    )
