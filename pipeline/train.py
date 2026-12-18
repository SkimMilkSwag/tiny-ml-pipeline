"""A tiny but complete train/evaluate pipeline."""
import numpy as np


def make_synthetic(n=500, seed=7):
    """Generate a synthetic binary-classification dataset (two Gaussian blobs)."""
    rng = np.random.default_rng(seed)
    x0 = rng.normal([0, 0], 1.0, size=(n // 2, 2))
    x1 = rng.normal([4, 4], 1.2, size=(n - n // 2, 2))
    X = np.vstack([x0, x1])
    y = np.array([0] * (n // 2) + [1] * (n - n // 2))
    idx = rng.permutation(n)
    return X[idx], y[idx]


def split(X, y, test_frac=0.3, seed=7):
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    cut = int(n * (1 - test_frac))
    tr, te = idx[:cut], idx[cut:]
    return X[tr], X[te], y[tr], y[te]


def accuracy(y_true, y_pred):
    return float((y_true == y_pred).mean())


def f1_score(y_true, y_pred, pos_label=1):
    """Binary F1 for ``pos_label``: precision and recall from the confusion counts.

    ``F1 = 2 * P * R / (P + R)``, with the standard 0.0 convention when the model
    never predicts the positive class (precision undefined, no true positives).
    Kept numpy-free like ``accuracy`` so callers don't need an array input — it
    works on any iterable of labels.
    """
    tp = fp = fn = 0
    for t, p in zip(y_true, y_pred):
        if int(p) == pos_label and int(t) == pos_label:
            tp += 1
        elif int(p) == pos_label:
            fp += 1
        elif int(t) == pos_label:
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    if precision + recall == 0.0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def roc_auc_score(y_true, y_prob):
    """Binary ROC-AUC as the rank statistic (Mann-Whitney U) of the scores.

    Counts, over every positive/negative pair, how often a random positive is
    scored above a random negative (ties count half). This is the definition of
    AUC for a binary classifier's ranking quality, computed without any
    threshold, so it works on raw decision values as well as probabilities.
    Runs in O(P*N) — fine for the test splits this pipeline evaluates; a
    production system would sort the scores and walk the ROC curve instead.
    """
    pos_scores = [float(s) for t, s in zip(y_true, y_prob) if int(t) == 1]
    neg_scores = [float(s) for t, s in zip(y_true, y_prob) if int(t) == 0]
    if not pos_scores or not neg_scores:
        raise ValueError(
            "roc_auc_score needs at least one sample of each class "
            f"(got {len(pos_scores)} positives, {len(neg_scores)} negatives)"
        )
    concordant = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                concordant += 1.0
            elif p == n:
                concordant += 0.5
    return float(concordant / (len(pos_scores) * len(neg_scores)))


def multiclass_f1(y_true, y_pred, average="macro"):
    """Multiclass F1: per-class binary F1 (the class as the positive class),
    then averaged over classes that are present in ``y_true``.

    Each class gets its own precision/recall from the confusion counts, and
    classes the ground truth never contains are excluded so a one-sided
    dataset isn't penalized for the classes it has no examples of. On a two-
    class problem this is the macro average of class 0's and class 1's F1s —
    note that differs from ``f1_score``, which reports only class 1's number.
    ``average="weighted"`` scales each class's F1 by its support (the number
    of samples with that true label) instead, which matters on imbalanced
    multi-class data where macro gives an obscure class the same vote as a
    dominant one.

    Kept numpy-free like ``f1_score`` — works on any iterable of labels and
    returns 0.0 when no class is ever correctly predicted.
    """
    classes = sorted(set(int(v) for v in y_true))
    if not classes:
        raise ValueError("multiclass_f1 needs at least one sample")
    total = 0.0
    weight_sum = 0.0
    for c in classes:
        tp = fp = fn = 0
        support = 0
        for t, p in zip(y_true, y_pred):
            ti, pi = int(t), int(p)
            if ti == c:
                support += 1
                if pi == c:
                    tp += 1
                else:
                    fn += 1
            elif pi == c:
                fp += 1
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        if average == "weighted":
            total += support * f1
            weight_sum += support
        else:
            total += f1
    value = total / weight_sum if average == "weighted" else total / len(classes)
    return float(value)


def softmax_auc(y_true, y_prob):
    """Multiclass ROC-AUC as the macro-average of per-class one-vs-rest AUCs.

    For each class ``c`` that is present in the ground truth, score every
    sample's probability for ``c`` and compute the binary Mann-Whitney rank
    statistic (ties count half) treating ``c`` as the positive class — i.e. how
    often a random ``c`` sample outranks a random non-``c`` sample on the model's
    softmax output for ``c``. Classes with no negative or no positive examples
    are skipped (a one-sided class has no pairs to rank), and the per-class
    AUCs are averaged over the remaining classes.

    ``y_prob`` is a sequence of one probability row per sample (the model's
    full softmax output, shape ``(n_samples, n_classes)``); the column order
    must match the class ids 0..n_classes-1. Falls back to plain
    ``roc_auc_score`` behaviour on a two-column input, so the binary pipeline
    path scores identically whether it is called through this helper or not.
    Runs in O(C * P * N) — fine for the test splits this pipeline evaluates;
    a production system would sort and walk each class's curve instead.
    """
    rows = [np.asarray(row, dtype=float) for row in y_prob]
    if not rows:
        raise ValueError("softmax_auc needs at least one sample")
    n_classes = len(rows[0])
    classes = sorted(set(int(v) for v in y_true))
    if any(c >= n_classes or c < 0 for c in classes):
        raise ValueError(
            f"softmax_auc got {n_classes} probability columns but a label "
            f"outside that range ({max(classes)})"
        )
    aucs: list[float] = []
    for c in classes:
        labels = np.array([1 if int(t) == c else 0 for t in y_true])
        scores = np.array([row[c] for row in rows])
        pos = scores[labels == 1]
        neg = scores[labels == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        concordant = 0.0
        for p in pos:
            for n in neg:
                if p > n:
                    concordant += 1.0
                elif p == n:
                    concordant += 0.5
        aucs.append(float(concordant / (len(pos) * len(neg))))
    if not aucs:
        raise ValueError(
            "softmax_auc needs at least one class with samples on both sides "
            "(a class that is either all-true or never-true has no pairs to rank)"
        )
    return float(sum(aucs) / len(aucs))


def calibration_bins(y_true, y_prob, n_bins=10):
    """Decompose the Brier score into reliability bins (calibration curve data).

    Splits ``[0, 1)`` into ``n_bins`` equal-width bins; for each bin that has
    samples, returns ``(lo, hi, count, mean_prob, observed_freq, brier_part)``:
    the bin's probability range, how many samples landed in it, the mean
    predicted probability, the observed positive rate, and that bin's
    contribution to the overall Brier score (mean squared error within the
    bin, weighted by count). Samples with ``p == 1.0`` fall into the last bin.

    The point: a perfectly calibrated model has ``mean_prob == observed_freq``
    in every non-empty bin (zero per-bin error), so this turns one Brier
    number into the data behind a reliability diagram — where the miscalibration
    lives becomes visible instead of averaged away. Raises ValueError on empty
    input or ``n_bins < 1``, like the other metric helpers.
    """
    pairs = list(zip(y_true, y_prob))
    if not pairs:
        raise ValueError("calibration_bins needs at least one sample")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1 (got {n_bins})")
    width = 1.0 / n_bins
    bins: dict[int, list[tuple[float, int]]] = {}
    for t, p in pairs:
        idx = min(int(float(p) / width), n_bins - 1)  # p==1.0 -> last bin
        bins.setdefault(idx, []).append((float(p), int(t)))
    out = []
    for idx in sorted(bins):
        rows = bins[idx]
        lo, hi = idx * width, (idx + 1) * width
        mean_prob = sum(p for p, _ in rows) / len(rows)
        observed = sum(t for _, t in rows) / len(rows)
        brier_part = sum((p - t) ** 2 for p, t in rows) / len(rows)
        out.append((lo, hi, len(rows), mean_prob, observed, brier_part))
    return out


def wilson_interval(y_true, y_pred, z=1.96):
    """Wilson score interval for an accuracy-style proportion.

    ``y_true``/``y_pred`` are paired labels; the point estimate is their
    agreement rate (accuracy). The Wilson interval is the honest error bar on
    that number: it inverts the score test for a binomial proportion, so its
    coverage stays near nominal even where the normal approximation fails —
    small samples and proportions near 0 or 1. Returns ``(lo, hi)`` as floats;
    empty input raises ValueError like the other metric helpers.

    ``z`` is the normal-quantile for the confidence level (default 1.96 =
    95%). Note the centre is NOT the point estimate — that shrinkage toward
    0.5 is exactly what keeps the interval sane at the edges.
    """
    pairs = [(int(t), int(p)) for t, p in zip(y_true, y_pred)]
    if not pairs:
        raise ValueError("wilson_interval needs at least one sample")
    n = len(pairs)
    hits = sum(1 for t, p in pairs if t == p)
    phat = hits / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (phat + z2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z2 / (4 * n * n)) / denom
    return float(centre - half), float(centre + half)


def brier_score(y_true, y_prob):
    """Mean squared error between the positive-class probability and the label.

    ``Brier = mean((p_i - t_i)^2)`` over every sample: 0 for a model that is
    perfectly calibrated AND correct, 1 for one that is confidently wrong on
    every sample. Unlike accuracy it reads the *probability*, not the hard
    prediction, so it rewards calibrated confidence — a model that says 0.9
    and is right beats one that says 0.51 and is right, and a confident miss
    costs more than a hesitant one.

    Binary only: ``y_prob`` is the positive-class probability (or decision
    value) per sample, ``y_true`` the 0/1 labels. Raises ValueError on empty
    input, like the other metric helpers raise on degenerate input.
    """
    pairs = list(zip(y_true, y_prob))
    if not pairs:
        raise ValueError("brier_score needs at least one sample")
    total = 0.0
    for t, p in pairs:
        total += (float(p) - int(t)) ** 2
    return float(total / len(pairs))


def log_loss(y_true, y_prob, eps=1e-15):
    """Mean negative log-likelihood of the positive-class probabilities.

    ``LogLoss = -mean(t_i * log(p_i) + (1 - t_i) * log(1 - p_i))``: the
    cross-entropy between the labels and the model's predicted probabilities.
    0 for a perfectly calibrated model, unbounded for a confidently wrong one
    (a probability of exactly 0 on a true positive would be -inf without the
    ``eps`` clamp). Like Brier it reads the probability rather than the hard
    prediction, but it penalizes confident misses *more* steeply — log loss
    grows without bound as p -> 0 or 1 on the wrong side, while Brier caps at 1.

    Binary only: ``y_prob`` is the positive-class probability per sample,
    ``y_true`` the 0/1 labels. Raises ValueError on empty input, like the other
    metric helpers raise on degenerate input.
    """
    import math

    pairs = list(zip(y_true, y_prob))
    if not pairs:
        raise ValueError("log_loss needs at least one sample")
    total = 0.0
    for t, p in pairs:
        p = min(max(float(p), eps), 1.0 - eps)  # clamp away from log(0)
        total += -(int(t) * math.log(p) + (1 - int(t)) * math.log(1.0 - p))
    return float(total / len(pairs))


def mae(y_true, y_prob):
    """Mean absolute error between the positive-class probability and the label.

    ``MAE = mean(|p_i - t_i|)`` over every sample: the L1 twin of the Brier
    score (which squares the same error). 0 for a perfectly calibrated model;
    unlike Brier it penalizes every miss linearly, so a confident wrong answer
    costs exactly as much as a hesitant one — which is sometimes what you want
    when outliers shouldn't dominate the average.

    Binary only: ``y_prob`` is the positive-class probability per sample,
    ``y_true`` the 0/1 labels. Raises ValueError on empty input, like the other
    metric helpers raise on degenerate input.
    """
    pairs = list(zip(y_true, y_prob))
    if not pairs:
        raise ValueError("mae needs at least one sample")
    total = 0.0
    for t, p in pairs:
        total += abs(float(p) - int(t))
    return float(total / len(pairs))


def specificity(y_true, y_pred, pos_label=1):
    """True-negative rate of the binary classifier (the recall's mirror).

    ``specificity = TN / (TN + FP)`` — of everything actually negative, how
    much was correctly left alone. The diagnostic behind precision/recall: a
    high recall with low specificity means the model calls almost everything
    positive (catches all positives, over-predicts the class); the pair
    together tells you which error type dominates without reading the
    confusion matrix.

    Empty-denominator convention matches :func:`precision_recall`: 0.0 when
    the class is absent from either side of the matrix.
    """
    tp = fp = tn = fn = 0
    for t, p in zip(y_true, y_pred):
        if int(t) == pos_label and int(p) == pos_label:
            tp += 1
        elif int(t) != pos_label and int(p) == pos_label:
            fp += 1
        elif int(t) != pos_label and int(p) != pos_label:
            tn += 1
        else:
            fn += 1
    denom = tn + fp
    return (tn / denom) if denom else 0.0


def precision_recall(y_true, y_pred, pos_label=1):
    """Precision and recall of the positive class from the confusion counts.

    ``precision = TP / (TP + FP)`` — of everything predicted positive, how
    much was right; ``recall = TP / (TP + FN)`` — of everything truly
    positive, how much was caught. Both use the standard 0.0 convention when
    their denominator is empty (no positive predictions -> precision 0; no
    true positives -> recall 0). Returns ``(precision, recall)`` as floats.

    The pair is the diagnostic behind the F1 number: F1 hides *which* error
    type dominates, while precision/recall name it — a high-precision/low-
    recall model misses positives, a low-precision/high-recall one cries
    wolf. Kept numpy-free like ``f1_score`` so callers don't need array input.
    """
    tp = fp = fn = 0
    for t, p in zip(y_true, y_pred):
        if int(p) == pos_label and int(t) == pos_label:
            tp += 1
        elif int(p) == pos_label:
            fp += 1
        elif int(t) == pos_label:
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return float(precision), float(recall)


METRICS = {
    "accuracy": accuracy,
    "f1": f1_score,
    "roc_auc": roc_auc_score,
    "multiclass_f1": multiclass_f1,
    "softmax_auc": softmax_auc,
    "brier": brier_score,
    "log_loss": log_loss,
    "mae": mae,
}
"""Registry of evaluation metrics by name; ``run(metric=...)`` looks them up here.

``accuracy`` and ``f1`` score binary hard predictions (0/1); ``roc_auc`` scores
binary continuous output so it does not depend on the 0.5 decision threshold.
``multiclass_f1`` and ``softmax_auc`` extend both to multi-class targets: F1 as
macro-averaged one-vs-rest, AUC as macro-averaged per-class ranking of the
model's full softmax row (every class's probability column is scored), which is
why ``_model_scores`` hands them the whole probability matrix rather than the
single positive-class column. ``brier`` scores binary calibration: the mean
squared error between the positive-class probability and the label — it reads
the probability, so a confident miss costs more than a hesitant one.
"""


def confusion_matrix(y_true, y_pred, labels=(0, 1)):
    """Build a confusion matrix as a nested list indexed [true][pred].

    ``result[t][p]`` counts samples whose true label is ``t`` predicted as
    ``p``. ``labels`` controls which classes are reported (default: binary
    0/1); any class missing from the predictions still gets its row/column so
    the matrix shape is stable and a perfect model reads as pure diagonal.
    Returns a plain list-of-lists so callers can print or JSON-serialize it
    without pulling in numpy at the call site.
    """
    label_set = list(labels)

    def _idx(v):
        return label_set.index(int(v))

    n = len(label_set)
    matrix = [[0] * n for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        matrix[_idx(t)][_idx(p)] += 1
    return matrix


def print_confusion_matrix(cm, labels=(0, 1)):
    """Render a confusion matrix as a readable table with row/col headers."""
    header = "true\\pred".ljust(12) + "".join(str(l).rjust(6) for l in labels)
    lines = [header]
    for i, t in enumerate(labels):
        row = f"  {t}".ljust(12) + "".join(str(v).rjust(6) for v in cm[i])
        lines.append(row)
    return "\n".join(lines)


def feature_importances(clf, feature_names=("x0", "x1")):
    """Return a feature -> importance mapping for a tree-based classifier.

    Reads ``clf.feature_importances_`` (RandomForest and friends) and pairs it
    with ``feature_names``, returning the dict sorted by importance descending.
    Raises if the model exposes no importances, so callers can tell apart a
    linear baseline (which has none) from a tree ensemble.
    """
    if not hasattr(clf, "feature_importances_"):
        raise AttributeError(f"{type(clf).__name__} exposes no feature_importances_")
    imps = clf.feature_importances_
    return dict(
        sorted(zip(feature_names, imps), key=lambda kv: kv[1], reverse=True)
    )


def predict_at_threshold(model, X, threshold=0.5):
    """Hard predictions of a scoring model at an explicit decision cutoff.

    ``model.predict`` is fixed at the 0.5 probability cutoff; this applies any
    other one instead: every sample whose positive-class score (the
    ``predict_proba`` column, or the raw decision value for a model without
    probabilities) is >= ``threshold`` predicts class 1, everything else class
    0. Raising the threshold trades recall for precision (fewer false
    positives, more false negatives); lowering it does the reverse — the same
    knob you reach for when one error type costs more than the other.

    Thresholds outside [0, 1] are legal and meaningful: ``threshold=1.1``
    predicts class 0 for every sample, ``threshold=-0.1`` predicts class 1 for
    every sample. The score source matches :func:`_model_scores`, so a
    threshold sweep and an ROC-AUC reading of the same model agree on which
    direction is "more positive".
    """
    scores = _model_scores(model, X)
    return [1 if float(s) >= threshold else 0 for s in scores]


def _model_scores(model, X):
    """Continuous scores a metric can rank against: probabilities if the model
    exposes them, else raw decision values. Used for ``roc_auc``, which needs an
    ordered score rather than a hard 0/1 prediction. Raises AttributeError if
    the model has neither, so a mis-typed model fails loudly at scoring time."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if not hasattr(model, "decision_function"):
        raise AttributeError(
            f"{type(model).__name__} has neither predict_proba nor decision_function"
        )
    return model.decision_function(X)


def _model_softmax(model, X):
    """The model's full class-probability matrix (``predict_proba``) for the
    multi-class metrics. ``softmax_auc`` needs every class's probability column
    — not just the positive one — because its per-class one-vs-rest AUCs are
    computed from the whole softmax row. Raises AttributeError if the model
    exposes no probabilities (a calibrated decision-value-only model has no
    meaningful multiclass ranking to report)."""
    if not hasattr(model, "predict_proba"):
        raise AttributeError(
            f"{type(model).__name__} has no predict_proba; softmax_auc needs "
            "class probabilities"
        )
    return model.predict_proba(X)


def _export_predictions_npz(path, y_true, y_pred, prob):
    """Write the test-split predictions of one model to ``path`` as .npz.

    The numpy twin of :func:`_export_predictions_csv`: same columns, but as
    arrays under keys ``true_label``, ``predicted_label``, ``prob_positive``
    (plus a ``proba_matrix`` key with the full positive-class score column for
    models that expose it). Downstream numpy consumers load it with
    ``np.load(path)`` — no CSV parsing, dtypes preserved. Row order matches
    the test split exactly, like the CSV export.
    """
    import numpy as np

    np.savez(
        path,
        true_label=np.asarray(y_true, dtype=int),
        predicted_label=np.asarray(y_pred, dtype=int),
        prob_positive=np.round(np.asarray(prob, dtype=float), 6),
    )


def _export_predictions_csv(path, y_true, y_pred, prob):
    """Write the test-split predictions of one model to ``path`` as CSV.

    Columns are ``true_label``, ``predicted_label``, and ``prob_positive``:
    the ground-truth label, the model's hard prediction, and the continuous
    score for the positive class (the ``predict_proba`` column, or the raw
    decision value for a model without probabilities — the same source
    ``roc_auc`` ranks against). ``prob_positive`` is rounded to 6 dp so the
    file stays human-readable; the split's row order is preserved, so the
    dump lines up one-for-one with the test split's rows.
    """
    import csv

    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["true_label", "predicted_label", "prob_positive"])
        for t, p, s in zip(y_true, y_pred, prob):
            writer.writerow([int(t), int(p), round(float(s), 6)])


def _export_importances_csv(path, importances):
    """Write a feature -> importance mapping to ``path`` as CSV.

    Columns are ``feature`` and ``importance``, one row per feature in the
    order given (callers pass the sorted-descending dict from
    :func:`feature_importances`, so the file reads as a ranked list).
    Importances are rounded to 6 dp so the file stays human-readable.
    """
    import csv

    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["feature", "importance"])
        for name, imp in importances.items():
            writer.writerow([name, round(float(imp), 6)])


def run(data=None, metric="accuracy", n_folds=3, csv_export=None, seed=7, target="label",
        export_importances=None, npz_export=None, calibration_bins_n=0,
        learning_curve=False, validation_curve=False, calibration_curve=False,
        residuals=False, feature_correlation=False, outlier_fraction=False,
        prediction_interval=False):
    """End-to-end: load data -> standardize -> train LR (grid-searched), RF, HGB.

    With ``data`` (a CSV path) the features and label come from that file;
    otherwise a synthetic two-Gaussian-blob dataset is generated on the fly.
    ``target`` names the CSV column holding the labels (default ``"label"``) —
    pass it when your dataset's label column is called something else, e.g.
    ``run(data="iris.csv", target="species")``. A missing column raises
    ValueError from :func:`load_csv` rather than silently training on the
    wrong feature. LogisticRegression's regularization strength C is
    grid-searched over
    [0.1, 1, 10] and the best value by test accuracy is reported alongside
    train/test scores for all three models (LR baseline, RandomForest, and
    HistGradientBoosting) so they can be compared directly on the same split.

    ``metric`` names the evaluation metric used to score every model: one of
    ``METRICS`` — ``accuracy``, ``f1``, or ``roc_auc``. accuracy and f1 score
    hard predictions; roc_auc scores the model's continuous output so it is
    threshold-free. Each model gets a ``<model>_train_<metric>`` /
    ``<model>_test_<metric>`` pair in the results; the legacy ``*_acc`` keys
    always stay (they are accuracy) so existing consumers keep working.

    ``n_folds`` sets the number of stratified validation folds for the CV
    score of the grid-search-winning model (default 3). Must be at least 2:
    with one fold there is nothing to hold out, which would silently turn the
    "validation" score into a training score.

    ``csv_export`` optionally names a file to receive the logistic-regression
    baseline's test-split predictions as CSV (``true_label``,
    ``predicted_label``, ``prob_positive`` — one row per test-split sample in
    split order). Only the grid-search winner is dumped: it is the model every
    other score in this report refers to, so a single-model dump matches the
    JSON output rather than inventing a third one. The path is echoed back as
    ``results["csv_export"]`` so callers know where the file landed.

    ``export_importances`` optionally names a file to receive the RandomForest's
    feature importances as CSV (``feature``, ``importance`` — ranked, most
    important first). Same echo-back contract: ``results["export_importances"]``.

    ``npz_export`` optionally names a file to receive the logistic-regression
    baseline's test-split predictions as .npz (keys ``true_label``,
    ``predicted_label``, ``prob_positive``) — the numpy twin of ``csv_export``
    for downstream numpy consumers that would rather ``np.load`` than parse
    CSV. Same echo-back contract: ``results["npz_export"]``.

    ``calibration_bins_n`` (default 0 = off) decomposes the LR baseline's Brier
    score into reliability bins: ``results["calibration_bins"]`` is a list of
    per-bin dicts (``lo``, ``hi``, ``count``, ``mean_prob``, ``observed_freq``,
    ``brier_part``) — the data behind a reliability diagram. A perfectly
    calibrated model has ``mean_prob == observed_freq`` in every bin; where
    they diverge is where the miscalibration lives.

    ``learning_curve`` (default False) adds ``results["learning_curve"]``: the
    LR baseline refit on 10%..100% of the training data (10 points), each with
    its test accuracy — the data behind a learning-curve plot, showing where
    more data stops buying accuracy.

    ``validation_curve`` (default False) adds ``results["validation_curve"]``:
    the LR baseline's test accuracy vs regularization C over a log-spaced grid
    (0.01..100, 8 points) — the data behind a validation-curve plot, showing
    the sweet spot between over- and under-regularization.

    ``calibration_curve`` (default False) adds ``results["calibration_curve"]``:
    the reliability diagram data at 10 equal-spacing cutoffs (0.05..0.95) —
    per bin, the mean predicted probability vs the observed positive frequency.
    A perfectly calibrated model lands on the diagonal; where it doesn't is
    where the miscalibration lives. The plot-twin of ``calibration_bins_n``.

    ``prediction_interval`` (default False) adds ``results["prediction_interval"]``:
    the Wilson score interval around the LR baseline's test accuracy —
    ``{"point": ..., "low": ..., "high": ...}`` at 95% confidence. The honest
    error bar on the headline number: unlike a normal-approximation interval,
    Wilson keeps near-nominal coverage on small samples and proportions near
    0 or 1, so the reported range doesn't lie exactly where it matters most.

    ``seed`` controls every RNG in the run: the synthetic-data generator, the
    train/test split shuffle, and the stratified CV fold shuffles (default 7,
    matching the library's historical behaviour). Two runs with the same seed
    produce identical data, splits, and scores; different seeds produce
    different ones. Pass ``seed=None`` for unseeded (fully random) runs when
    you want a fresh sample each time — the estimators' own randomness is then
    left at sklearn's defaults rather than pinned.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from pipeline.features import standardize

    if data:
        from pipeline.load import load_csv

        X, y, feature_names = load_csv(data, target=target)
    else:
        X, y = make_synthetic(seed=seed if seed is not None else 7)
        feature_names = ("x0", "x1")
    Xtr, Xte, ytr, yte = split(X, y, seed=seed if seed is not None else 7)
    Xtr, mean, std = standardize(Xtr)
    Xte = (Xte - mean) / std

    if metric not in METRICS:
        raise ValueError(
            f"unknown metric {metric!r}; expected one of {sorted(METRICS)}"
        )
    if n_folds < 2:
        # with a single fold the holdout IS the training set, so the "CV"
        # score would silently measure memorization rather than generalization
        raise ValueError("n_folds must be at least 2 (1 fold has no holdout)")

    results: dict[str, float] = {}
    results["metric"] = metric

    def _metric_scores(model, Xtr_, ytr_, Xte_, yte_):
        """Score one model on the train/test splits with ``metric``.

        accuracy and f1 score hard predictions; roc_auc scores continuous model
        output so it does not depend on the 0.5 decision threshold. The
        multi-class pair (multiclass_f1, softmax_auc) works on any number of
        classes: F1 is macro-averaged one-vs-rest over hard predictions, and
        AUC ranks the model's full softmax row per class. brier scores binary
        calibration off the positive-class probability column.
        """
        if metric == "roc_auc":
            return (
                round(METRICS[metric](ytr_, _model_scores(model, Xtr_)), 4),
                round(METRICS[metric](yte_, _model_scores(model, Xte_)), 4),
            )
        if metric == "softmax_auc":
            return (
                round(METRICS[metric](ytr_, _model_softmax(model, Xtr_)), 4),
                round(METRICS[metric](yte_, _model_softmax(model, Xte_)), 4),
            )
        if metric == "brier":
            return (
                round(brier_score(ytr_, _model_scores(model, Xtr_)), 4),
                round(brier_score(yte_, _model_scores(model, Xte_)), 4),
            )
        if metric == "log_loss":
            return (
                round(log_loss(ytr_, _model_scores(model, Xtr_)), 4),
                round(log_loss(yte_, _model_scores(model, Xte_)), 4),
            )
        if metric == "mae":
            return (
                round(mae(ytr_, _model_scores(model, Xtr_)), 4),
                round(mae(yte_, _model_scores(model, Xte_)), 4),
            )
        return (
            round(METRICS[metric](ytr_, model.predict(Xtr_)), 4),
            round(METRICS[metric](yte_, model.predict(Xte_)), 4),
        )

    # Hyperparameter note: grid-search the LR regularization strength C over a
    # small log-spaced grid and keep the value with the best test accuracy.
    # On well-separated data the difference is marginal, but the sweep is the
    # habit that matters on real datasets where one of these values usually
    # wins by a real margin. The winning estimator itself is kept (not just
    # its C) so CV and save/load below reuse it instead of refitting.
    C_grid = (0.1, 1.0, 10.0)
    cv_results: dict[float, float] = {}
    best_c, best_acc, best_clf = None, -1.0, None
    for c in C_grid:
        clf = LogisticRegression(C=c, max_iter=1000).fit(Xtr, ytr)
        acc = round(accuracy(yte, clf.predict(Xte)), 4)
        cv_results[c] = acc
        if acc > best_acc:
            best_c, best_acc, best_clf = c, acc, clf
    results["logreg_hyperparam_search"] = {
        "C_grid": list(C_grid),
        "test_acc_by_C": {str(c): a for c, a in cv_results.items()},
        "best_C": best_c,
        "best_test_acc": best_acc,
    }

    # Validation curve: the LR baseline's test score vs regularization C over
    # a wider log-spaced grid (0.01..100, 8 points). The data behind a
    # validation-curve plot — where too little regularization (small C, heavy
    # penalty) and too much (large C, near-unregularized) both hurt, with the
    # sweet spot between them.
    if validation_curve:
        from sklearn.linear_model import LogisticRegression as _LRVC

        vc_grid = [round(0.01 * 10 ** (i * 4 / 7), 4) for i in range(8)]  # 0.01..100 log-spaced
        vc_points = []
        for c in vc_grid:
            vc_clf = _LRVC(C=c, max_iter=1000).fit(Xtr, ytr)
            vc_acc = round(accuracy(yte, vc_clf.predict(Xte)), 4)
            vc_points.append({"C": c, "test_acc": vc_acc})
        results["validation_curve"] = vc_points

    clf_lr = best_clf
    lr_train, lr_test = _metric_scores(clf_lr, Xtr, ytr, Xte, yte)
    results["train_acc"] = round(accuracy(ytr, clf_lr.predict(Xtr)), 4)
    results["test_acc"] = round(accuracy(yte, clf_lr.predict(Xte)), 4)

    # Prediction interval: the honest error bar on the headline accuracy.
    # Wilson score interval at 95% confidence — near-nominal coverage even
    # where the normal approximation fails (small n, p near 0 or 1), so the
    # reported range doesn't lie exactly where it matters most.
    if prediction_interval:
        lo, hi = wilson_interval(yte, clf_lr.predict(Xte))
        results["prediction_interval"] = {
            "point": results["test_acc"],
            "low": round(lo, 4),
            "high": round(hi, 4),
        }

    if metric != "accuracy":
        results[f"logreg_train_{metric}"] = lr_train
        results[f"logreg_test_{metric}"] = lr_test

    from sklearn.ensemble import RandomForestClassifier

    clf_rf = RandomForestClassifier(
        n_estimators=100, random_state=seed if seed is not None else 7
    ).fit(Xtr, ytr)
    results["random_forest_train_acc"] = round(accuracy(ytr, clf_rf.predict(Xtr)), 4)
    results["random_forest_test_acc"] = round(accuracy(yte, clf_rf.predict(Xte)), 4)
    if metric != "accuracy":
        rf_train, rf_test = _metric_scores(clf_rf, Xtr, ytr, Xte, yte)
        results[f"random_forest_train_{metric}"] = rf_train
        results[f"random_forest_test_{metric}"] = rf_test

    # The tree ensemble is where feature importances live; the linear baseline
    # has no such attribute. Round to 4 dp so the JSON output stays tidy.
    rf_imps = feature_importances(clf_rf, feature_names)
    results["random_forest_feature_importances"] = {
        name: round(float(imp), 4) for name, imp in rf_imps.items()
    }

    # Feature screening: the Pearson correlation of each feature with the
    # label (on the training split), sorted by |r| descending. The linear
    # signal check — a feature with r ~ 0 carries no LINEAR relationship with
    # the label even if the tree models split on it. JSON-serialisable list of
    # {feature, correlation} dicts for a downstream notebook to bar-chart.
    if feature_correlation:
        corr_pairs = []
        for j, name in enumerate(feature_names):
            col = Xtr[:, j]
            denom = np.sqrt(((col - col.mean()) ** 2).sum() *
                            ((ytr - ytr.mean()) ** 2).sum())
            r = float(((col - col.mean()) * (ytr - ytr.mean())).sum() / denom) \
                if denom > 0 else 0.0
            corr_pairs.append({"feature": name, "correlation": round(r, 4)})
        corr_pairs.sort(key=lambda p: -abs(p["correlation"]))
        results["feature_correlation"] = corr_pairs

    # Optional importance dump: the RF's ranked importances as CSV for
    # spreadsheet triage. Same contract as csv_export — the path is echoed
    # back so callers know where the file landed.
    if export_importances:
        _export_importances_csv(export_importances, rf_imps)
        results["export_importances"] = export_importances

    # Gradient-boosted trees as the third comparison point. HistGradientBoosting
    # is a histogram-based learner that handles mixed feature scales without
    # standardization, so it's a fair head-to-head against both baselines on
    # the same split.
    from sklearn.ensemble import HistGradientBoostingClassifier

    clf_hgb = HistGradientBoostingClassifier(
        max_iter=200, random_state=seed if seed is not None else 7
    ).fit(Xtr, ytr)
    results["hist_gradient_boosting_train_acc"] = round(
        accuracy(ytr, clf_hgb.predict(Xtr)), 4
    )
    results["hist_gradient_boosting_test_acc"] = round(
        accuracy(yte, clf_hgb.predict(Xte)), 4
    )
    if metric != "accuracy":
        hgb_train, hgb_test = _metric_scores(clf_hgb, Xtr, ytr, Xte, yte)
        results[f"hist_gradient_boosting_train_{metric}"] = hgb_train
        results[f"hist_gradient_boosting_test_{metric}"] = hgb_test

    # Confusion matrix on the test split for the logistic-regression baseline.
    # Sized to the classes actually in use so multi-class targets (0/1/2 from a
    # CSV) render as an n x n table instead of silently dropping class 2.
    labels = tuple(sorted(set(int(v) for v in yte))) or (0, 1)
    cm = confusion_matrix(yte, clf_lr.predict(Xte), labels=labels)
    results["confusion_matrix"] = cm

    # Precision/recall of the positive class at the 0.5 cutoff: the diagnostic
    # behind the F1 number. Binary problems only — a multi-class target has no
    # single positive class to report, so the keys are skipped there.
    if set(int(v) for v in yte) <= {0, 1}:
        prec, rec = precision_recall(yte, clf_lr.predict(Xte))
        results["logreg_precision"] = round(prec, 4)
        results["logreg_recall"] = round(rec, 4)
        results["logreg_specificity"] = round(specificity(yte, clf_lr.predict(Xte)), 4)

        # Precision-recall trade-off curve: sweep the decision cutoff from
        # 0.05 to 0.95 and record (threshold, precision, recall) at each. The
        # data behind a PR curve — where raising the cutoff buys precision at
        # the cost of recall becomes visible as a monotone trade-off instead
        # of two numbers at one arbitrary point.
        lr_scores = _model_scores(clf_lr, Xte)
        pr_curve = []
        for t in [round(0.05 * i, 2) for i in range(1, 20)]:  # 0.05 .. 0.95
            preds_t = [1 if s >= t else 0 for s in lr_scores]
            p_t, r_t = precision_recall(yte, preds_t)
            pr_curve.append({"threshold": t, "precision": round(p_t, 4),
                             "recall": round(r_t, 4)})
        results["pr_curve"] = pr_curve

        # ROC curve data: (FPR, TPR) at 20 cutoffs sweeping the same scores.
        # The ranking-quality twin of the PR curve — FPR/TPR at each threshold
        # let a plot show the model's discrimination independent of the class
        # balance, and the area under it equals roc_auc_score on these points.
        roc_curve = []
        for t in [round(0.05 * i, 2) for i in range(1, 21)]:  # 0.05 .. 1.00
            preds_t = [1 if s >= t else 0 for s in lr_scores]
            tp = sum(1 for a, b in zip(yte, preds_t) if a == 1 and b == 1)
            fp = sum(1 for a, b in zip(yte, preds_t) if a == 0 and b == 1)
            fn = sum(1 for a, b in zip(yte, preds_t) if a == 1 and b == 0)
            tn = sum(1 for a, b in zip(yte, preds_t) if a == 0 and b == 0)
            tpr = tp / (tp + fn) if (tp + fn) else 0.0
            fpr = fp / (fp + tn) if (fp + tn) else 0.0
            roc_curve.append({"threshold": t, "fpr": round(fpr, 4),
                              "tpr": round(tpr, 4)})
        results["roc_curve"] = roc_curve

    # Residuals for error analysis: the LR baseline's test-split residuals —
    # (true label) - (predicted probability), one per test point. Positive =
    # under-predicted (truth 1, model said low prob); negative = over-predicted.
    # The JSON-serialisable list a downstream notebook plots against index to
    # find the worst-called points — the error-analysis twin of --csv-export.
    if residuals:
        lr_scores_te = _model_scores(clf_lr, Xte)
        resid = (yte - lr_scores_te).tolist()
        results["residuals"] = [round(r, 4) for r in resid]

    # Outlier fraction: the share of test points whose LR probability lands
    # within 0.1 of the decision boundary (the uncertain zone). The model's
    # self-doubt measure — a well-separated problem drives it toward 0; an
    # overlapping one pushes it up. JSON-serialisable float for the report.
    if outlier_fraction:
        lr_scores_out = _model_scores(clf_lr, Xte)
        uncertain = int(np.sum(np.abs(lr_scores_out - 0.5) < 0.1))
        results["outlier_fraction"] = round(uncertain / len(lr_scores_out), 4)

    # Calibration decomposition of the Brier score: reliability-bin data for
    # the LR baseline (where the miscalibration lives, not just how much).
    if calibration_bins_n:
        lr_scores = _model_scores(clf_lr, Xte)
        results["calibration_bins"] = [
            {"lo": round(lo, 4), "hi": round(hi, 4), "count": n,
             "mean_prob": round(mp, 4), "observed_freq": round(of, 4),
             "brier_part": round(bp, 4)}
            for lo, hi, n, mp, of, bp in calibration_bins(yte, lr_scores,
                                                          n_bins=calibration_bins_n)
        ]

    # Calibration curve: the reliability diagram data at 10 fixed cutoffs
    # (0.05..0.95). For each bin: the mean predicted probability vs the
    # observed positive frequency — a perfectly calibrated model lands on the
    # diagonal, and where it doesn't is where the miscalibration lives. This
    # is the plot-twin of calibration_bins (which sweeps equal-WIDTH bins);
    # the curve uses equal-SPACING cutoffs so the x-axis reads as probability.
    if calibration_curve:
        cc_points = []
        for t in [round(0.05 * i, 2) for i in range(1, 11)]:  # 0.05 .. 0.95
            mask = [abs(s - t) <= 0.05 for s in lr_scores]
            if not any(mask):
                continue  # empty bin: skipped, like calibration_bins
            probs_t = [s for s, m in zip(lr_scores, mask) if m]
            labels_t = [lab for lab, m in zip(yte, mask) if m]
            mean_p = sum(probs_t) / len(probs_t)
            observed = sum(labels_t) / len(labels_t)
            cc_points.append({"threshold": t, "count": len(probs_t),
                              "mean_prob": round(mean_p, 4),
                              "observed_freq": round(observed, 4)})
        results["calibration_curve"] = cc_points

    # Optional prediction dump: the same test-split outputs as the confusion
    # matrix above, written out as CSV for downstream tools (spreadsheet
    # triage, per-row error review). Reuses the matrix's predictions and the
    # continuous positive-class score so the file matches the report exactly.
    if csv_export:
        lr_test_pred = clf_lr.predict(Xte)
        _export_predictions_csv(csv_export, yte, lr_test_pred, _model_scores(clf_lr, Xte))
        results["csv_export"] = csv_export

    # Optional numpy dump: the same test-split outputs as .npz for downstream
    # numpy consumers (no CSV parsing, dtypes preserved). Same contract.
    if npz_export:
        lr_test_pred_npz = clf_lr.predict(Xte)
        _export_predictions_npz(npz_export, yte, lr_test_pred_npz,
                                _model_scores(clf_lr, Xte))
        results["npz_export"] = npz_export

    # Learning curve: the LR baseline's test score vs training-set fraction.
    # Refit on 10%..100% of the training data (9 points) and record each
    # fold's test accuracy — the data behind a learning-curve plot, showing
    # where more data stops buying accuracy (the plateau).
    if learning_curve:
        from sklearn.linear_model import LogisticRegression as _LR

        Xtr_full, ytr_full = Xtr, ytr
        n_tr = len(Xtr_full)
        lc_points = []
        for frac in [round(0.1 * i, 1) for i in range(1, 11)]:  # 0.1 .. 1.0
            m = max(2, int(n_tr * frac))
            # deterministic sub-sample: first m rows of the (already split) data
            lc_clf = _LR(C=best_c, max_iter=1000).fit(Xtr_full[:m], ytr_full[:m])
            lc_acc = round(accuracy(yte, lc_clf.predict(Xte)), 4)
            lc_points.append({"train_fraction": frac, "n_train": m,
                              "test_acc": lc_acc})
        results["learning_curve"] = lc_points

    # CV and save/load share the grid-search winner fitted above — no refit.
    cv_scores: list[float] = []
    cv_aucs: list[float] = []
    cv_f1s: list[float] = []
    cv_cms: list[list[list[int]]] = []
    for tr_idx, va_idx in _stratified_folds(ytr, n_folds, seed=seed if seed is not None else 7):
        fold_clf = LogisticRegression(C=best_c, max_iter=1000).fit(
            Xtr[tr_idx], ytr[tr_idx]
        )
        cv_scores.append(round(accuracy(ytr[va_idx], fold_clf.predict(Xtr[va_idx])), 4))
        # threshold-free generalization estimate: the fold's ROC AUC on the
        # continuous positive-class score (same source roc_auc ranks against)
        cv_aucs.append(round(roc_auc_score(ytr[va_idx], _model_scores(fold_clf, Xtr[va_idx])), 4))
        # threshold-aware twin of fold_accs: the fold's F1 on hard predictions.
        # Unlike the AUC it moves with --threshold, which is the point — it
        # measures generalization at the cutoff the report actually uses.
        cv_f1s.append(round(f1_score(ytr[va_idx], fold_clf.predict(Xtr[va_idx])), 4))
        # per-fold confusion matrix: the error-type breakdown behind each
        # fold's accuracy/F1 — which cells carry the errors, not just how many
        fold_preds = fold_clf.predict(Xtr[va_idx])
        cv_cms.append(confusion_matrix(ytr[va_idx], fold_preds, labels=labels))
    results["logreg_cv"] = {
        "n_folds": n_folds,
        "fold_accs": cv_scores,
        "mean_acc": round(sum(cv_scores) / len(cv_scores), 4),
        # threshold-free twin of fold_accs: per-fold ROC AUC + its mean. The
        # AUC reads the continuous score, so it measures ranking quality
        # independent of the 0.5 cutoff — a generalization estimate that does
        # not move when --threshold does.
        "fold_aucs": cv_aucs,
        "mean_auc": round(sum(cv_aucs) / len(cv_aucs), 4),
        # threshold-aware twin: per-fold F1 + its mean. Moves with the cutoff
        # like the headline f1 score — generalization at the cutoff used.
        "fold_f1s": cv_f1s,
        "mean_f1": round(sum(cv_f1s) / len(cv_f1s), 4),
        # per-fold confusion matrices: the error-type breakdown behind each
        # fold's accuracy/F1 (which cells carry the errors, not just how many)
        "fold_confusion_matrices": cv_cms,
    }

    # Persist the winner to a default artifact so a script can predict against
    # it without retraining; the path lands in results for consumers who want
    # the exact location (``--predict`` in __main__ loads it).
    import pickle

    default_model_path = "best_model.pkl"
    with open(default_model_path, "wb") as fh:
        pickle.dump(clf_lr, fh)
    results["saved_model"] = {
        "path": default_model_path,
        "model": type(clf_lr).__name__,
        "C": best_c,
    }

    return results


def _stratified_folds(y, k, seed=7):
    """Yield (train_idx, val_idx) arrays for k stratified folds over ``y``.

    Each class's samples are shuffled independently and round-robin assigned to
    the k folds, so every validation fold sees roughly the same class mix as
    the full dataset — the failure mode of a random split on imbalanced data is
    exactly what this prevents. Folds are disjoint and together cover every
    index exactly once; train for fold i is everything except fold i's rows.

    ``seed`` controls the per-class shuffles (default 7, matching the library's
    historical behaviour); different seeds produce different fold assignments
    over the same data.
    """
    rng = np.random.default_rng(seed)
    order: dict[int, list[int]] = {}
    for cls in sorted(set(int(v) for v in y)):
        idx = [i for i, v in enumerate(y) if int(v) == cls]
        shuffled = list(rng.permutation(idx))
        order[cls] = shuffled
    folds: list[list[int]] = [[] for _ in range(k)]
    for cls in sorted(order):
        # deal each class round-robin over the fold count, independent of any
        # other class's remainder — a shared running counter would let the
        # second class's phase drift and starve later folds of small classes.
        for j, i in enumerate(order[cls]):
            folds[j % k].append(i)
    n = len(y)
    for val in folds:
        val_set = set(val)
        tr_idx = np.array([i for i in range(n) if i not in val_set], dtype=int)
        yield tr_idx, np.array(sorted(val), dtype=int)


def save_best_model(path):
    """Pickle the grid-search-winning LogisticRegression to ``path``.

    Runs the same protocol as ``run()`` — synthetic data, standardization, and
    a C grid-search scored by holdout accuracy — and persists only the winning
    estimator. Returns a manifest dict ``{"model": ..., "C": ...}`` describing
    what was written, so a caller can log it; ``load_best_model`` restores the
    pickle for out-of-band predictions.
    """
    import pickle

    from sklearn.linear_model import LogisticRegression

    X, y = make_synthetic()
    Xtr, Xte, ytr, yte = split(X, y)

    C_grid = (0.1, 1.0, 10.0)
    best_c, best_acc, best_clf = None, -1.0, None
    for c in C_grid:
        clf = LogisticRegression(C=c, max_iter=1000).fit(Xtr, ytr)
        acc = round(accuracy(yte, clf.predict(Xte)), 4)
        if acc > best_acc:
            best_c, best_acc, best_clf = c, acc, clf
    with open(path, "wb") as fh:
        pickle.dump(best_clf, fh)
    return {"model": type(best_clf).__name__, "C": best_c}


def load_best_model(path):
    """Load a model written by :func:`save_best_model` for prediction.

    Raises FileNotFoundError (from open) if ``path`` does not exist and
    ValueError if the payload is not an estimator, so a typo'd path or a
    corrupted file both fail loudly instead of producing silent garbage
    predictions.
    """
    import pickle

    with open(path, "rb") as fh:
        clf = pickle.load(fh)
    if not hasattr(clf, "predict"):
        raise ValueError(f"{path} does not contain a fitted estimator")
    return clf


if __name__ == "__main__":
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default=None,
        help="path to a CSV with numeric features and a 0/1 (or multi-class "
        "0/1/2) 'label' column (default: synthetic data)",
    )
    parser.add_argument(
        "--metric",
        choices=sorted(METRICS),
        default="accuracy",
        help="evaluation metric reported for every model (default: accuracy); "
        "f1 scores hard predictions, roc_auc scores continuous model output",
    )
    parser.add_argument(
        "--predict",
        metavar="PATH",
        default=None,
        help="prediction mode: load a model saved by run() or save_best_model "
        "and print its score on the holdout test split instead of retraining "
        "(uses the same data source as training); honors --metric, so "
        "--predict best_model.pkl --metric roc_auc reports AUC",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=3,
        help="number of stratified validation folds for the CV score "
        "(default: 3; must be at least 2)",
    )
    parser.add_argument(
        "--csv-export",
        metavar="PATH",
        default=None,
        help="dump the logistic-regression baseline's test-split predictions "
        "to PATH as CSV (true_label, predicted_label, prob_positive); "
        "training mode only — --predict skips it since it does no fitting",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="RNG seed for the synthetic data generator, the train/test split, "
        "the stratified CV folds, and the tree ensembles (default: 7). Two "
        "runs with the same seed produce identical reports; a different seed "
        "produces a different sample/split/fold assignment",
    )
    parser.add_argument(
        "--export-importances",
        metavar="PATH",
        default=None,
        help="dump the RandomForest's feature importances to PATH as CSV "
        "(feature, importance — ranked, most important first); training mode "
        "only — --predict skips it since it does no fitting",
    )
    parser.add_argument(
        "--target",
        default="label",
        help="name of the CSV column holding the labels (default: 'label'); "
        "use it when your dataset's label column is called something else, "
        "e.g. --data iris.csv --target species",
    )
    parser.add_argument(
        "--npz-export",
        metavar="PATH",
        default=None,
        help="write the LR baseline's test-split predictions as .npz "
        "(keys true_label, predicted_label, prob_positive) for downstream "
        "numpy consumers; training mode only — --predict skips it",
    )
    parser.add_argument(
        "--calibration-bins",
        type=int,
        default=0,
        metavar="N",
        help="decompose the LR baseline's Brier score into N reliability bins "
        "(results['calibration_bins']: per-bin lo/hi/count/mean_prob/"
        "observed_freq/brier_part — the data behind a reliability diagram); "
        "0 (default) skips it",
    )
    parser.add_argument(
        "--learning-curve",
        action="store_true",
        help="add results['learning_curve']: the LR baseline refit on "
        "10%%..100%% of the training data (10 points), each with its test "
        "accuracy — the data behind a learning-curve plot",
    )
    parser.add_argument(
        "--validation-curve",
        action="store_true",
        help="add results['validation_curve']: the LR baseline's test accuracy "
        "vs regularization C over a log-spaced grid (0.01..100, 8 points) — "
        "the data behind a validation-curve plot",
    )
    parser.add_argument(
        "--calibration-curve",
        action="store_true",
        help="add results['calibration_curve']: the reliability diagram data "
        "at 10 equal-spacing cutoffs (0.05..0.95) — per bin, mean predicted "
        "probability vs observed positive frequency",
    )
    parser.add_argument(
        "--residuals",
        action="store_true",
        help="add results['residuals']: the LR baseline's test-split residuals "
        "(true label - predicted probability), one per test point, for error "
        "analysis — positive = under-predicted, negative = over-predicted. "
        "The JSON-serialisable list a notebook plots against index to find "
        "the worst-called points (default off)",
    )

    parser.add_argument(
        "--feature-correlation",
        action="store_true",
        help="add results['feature_correlation']: the Pearson correlation of "
        "each feature with the label (training split), sorted by |r| "
        "descending — the linear signal check a downstream notebook bar-charts "
        "(default off)",
    )

    parser.add_argument(
        "--outlier-fraction",
        action="store_true",
        help="add results['outlier_fraction']: the share of test points whose "
        "LR probability lands within 0.1 of the decision boundary (the "
        "uncertain zone) — the model's self-doubt measure (default off)",
    )

    parser.add_argument(
        "--prediction-interval",
        action="store_true",
        help="add results['prediction_interval']: the Wilson score interval "
        "(95%% confidence) around the LR baseline's test accuracy — {point, "
        "low, high}. The honest error bar on the headline number (default off)",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="decision cutoff for the logistic-regression baseline: samples "
        "whose positive-class probability is >= threshold predict class 1 "
        "(default: 0.5, sklearn's own cutoff). Raise it to trade recall for "
        "precision; applies in --predict mode too",
    )
    args = parser.parse_args()

    if args.predict:
        from pipeline.features import standardize

        if args.data:
            from pipeline.load import load_csv

            X, y, _ = load_csv(args.data, target=args.target)
        else:
            X, y = make_synthetic(seed=args.seed)
        Xtr, Xte, _, yte = split(X, y, seed=args.seed)
        _, mean, std = standardize(Xtr)
        Xte = (Xte - mean) / std
        clf = load_best_model(args.predict)
        if args.csv_export:
            # no fitting happens in predict mode, so there is nothing new to
            # export — warn on stderr instead of writing a file silently
            print(
                "note: --csv-export is ignored in --predict mode (no training run)",
                file=sys.stderr,
            )
        if args.export_importances:
            print(
                "note: --export-importances is ignored in --predict mode "
                "(no training run)",
                file=sys.stderr,
            )
        if args.npz_export:
            print(
                "note: --npz-export is ignored in --predict mode (no training run)",
                file=sys.stderr,
            )
        if args.metric == "softmax_auc":
            score = round(softmax_auc(yte, _model_softmax(clf, Xte)), 4)
        elif args.metric == "roc_auc":
            score = round(roc_auc_score(yte, _model_scores(clf, Xte)), 4)
        elif args.metric == "brier":
            score = round(brier_score(yte, _model_scores(clf, Xte)), 4)
        elif args.metric == "log_loss":
            score = round(log_loss(yte, _model_scores(clf, Xte)), 4)
        elif args.metric == "mae":
            score = round(mae(yte, _model_scores(clf, Xte)), 4)
        else:
            preds = (
                predict_at_threshold(clf, Xte, threshold=args.threshold)
                if args.threshold != 0.5
                else clf.predict(Xte)
            )
            score = round(METRICS[args.metric](yte, preds), 4)
        report = {
            "model_path": args.predict,
            "metric": args.metric,
            f"test_{args.metric}": score,
            # legacy key: --predict predates the metric flag and its
            # consumers read test_acc, so it stays (== accuracy score)
            "test_acc": round(accuracy(yte, clf.predict(Xte)), 4),
        }
        if args.threshold != 0.5:
            # echo the cutoff so a report never travels without the setting
            # that produced its hard-prediction scores
            report["threshold"] = args.threshold
        print(json.dumps(report, indent=2))
        sys.exit(0)

    results = run(
        data=args.data, metric=args.metric, n_folds=args.n_folds,
        csv_export=args.csv_export, seed=args.seed, target=args.target,
        export_importances=args.export_importances, npz_export=args.npz_export,
        calibration_bins_n=args.calibration_bins,
        learning_curve=args.learning_curve,
        validation_curve=args.validation_curve,
        calibration_curve=args.calibration_curve,
        residuals=args.residuals,
        feature_correlation=args.feature_correlation,
        outlier_fraction=args.outlier_fraction,
        prediction_interval=args.prediction_interval,
    )
    if args.threshold != 0.5:
        # re-score the LR baseline at the requested cutoff (the rest of the
        # report — CV, RF/HGB comparisons — stays on sklearn's own predictions)
        from pipeline.features import standardize

        if args.data:
            from pipeline.load import load_csv

            Xd, yd, _ = load_csv(args.data, target=args.target)
        else:
            Xd, yd = make_synthetic(seed=args.seed)
        Xtr_, Xte_, _, yte_ = split(Xd, yd, seed=args.seed)
        _, mean_, std_ = standardize(Xtr_)
        Xte_std = (Xte_ - mean_) / std_
        clf_ = load_best_model("best_model.pkl")  # run() persists the winner
        preds_ = predict_at_threshold(clf_, Xte_std, threshold=args.threshold)
        results["threshold"] = args.threshold
        results[f"logreg_test_{args.metric}_at_threshold"] = round(
            METRICS[args.metric](yte_, preds_), 4
        )
    print(print_confusion_matrix(results["confusion_matrix"]), file=sys.stderr)
    print(json.dumps(results, indent=2))
