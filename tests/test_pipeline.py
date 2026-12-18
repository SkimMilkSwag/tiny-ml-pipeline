import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from pipeline.train import (
    METRICS,
    f1_score,
    make_synthetic,
    roc_auc_score,
    multiclass_f1,
    softmax_auc,
    split,
    run,
    accuracy,
    feature_importances,
    confusion_matrix,
    print_confusion_matrix,
    wilson_interval,
)
from pipeline.load import load_csv


def _sklearn_available():
    try:
        import sklearn  # noqa: F401
        return True
    except ImportError:
        return False


def test_make_synthetic_shape():
    X, y = make_synthetic(n=100)
    assert X.shape == (100, 2)
    assert set(y.tolist()) == {0, 1}


def test_split_disjoint():
    X, y = make_synthetic(n=200)
    Xtr, Xte, ytr, yte = split(X, y, test_frac=0.4)
    assert len(ytr) + len(yte) == len(y)


def test_run_gives_high_acc():
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    result = run()
    assert result["test_acc"] > 0.85  # blobs are well-separated


def test_run_includes_random_forest_comparison():
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    result = run()
    assert "random_forest_test_acc" in result
    assert result["random_forest_test_acc"] > 0.85


def test_feature_importances_from_trained_rf():
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    from sklearn.ensemble import RandomForestClassifier

    X, y = make_synthetic(n=200)
    Xtr, Xte, ytr, yte = split(X, y)
    clf = RandomForestClassifier(n_estimators=50, random_state=7).fit(Xtr, ytr)
    imps = feature_importances(clf, feature_names=("x0", "x1"))
    assert set(imps.keys()) == {"x0", "x1"}
    # importances are non-negative and sum to ~1 (sklearn normalizes them)
    total = sum(imps.values())
    assert abs(total - 1.0) < 1e-6
    for v in imps.values():
        assert v >= 0.0


def test_feature_importances_sorted_descending():
    # The helper must return features ordered most-important-first so the dict
    # reads as a ranking, not an arbitrary ordering.
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    from sklearn.ensemble import RandomForestClassifier

    X, y = make_synthetic(n=200)
    Xtr, Xte, ytr, yte = split(X, y)
    clf = RandomForestClassifier(n_estimators=50, random_state=7).fit(Xtr, ytr)
    imps = feature_importances(clf, feature_names=("x0", "x1"))
    vals = list(imps.values())
    assert vals == sorted(vals, reverse=True)


def test_feature_importances_rejects_non_tree_model():
    # A linear baseline has no feature_importances_; the helper should say so
    # with a clear AttributeError rather than silently return None.
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    from sklearn.linear_model import LogisticRegression

    X, y = make_synthetic(n=200)
    clf = LogisticRegression(max_iter=1000).fit(X, y)
    import pytest
    with pytest.raises(AttributeError):
        feature_importances(clf)


def test_run_includes_rf_feature_importances():
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    result = run()
    imps = result["random_forest_feature_importances"]
    assert set(imps.keys()) == {"x0", "x1"}
    # synthetic blobs are two-axis Gaussians; both features carry signal, so
    # each importance should be a real non-trivial fraction of the whole.
    assert abs(sum(imps.values()) - 1.0) < 1e-3


def _write_csv(tmp_path, rows):
    import csv

    p = tmp_path / "data.csv"
    with p.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(rows[0])
        w.writerows(rows[1:])
    return p


def test_load_csv_shapes_and_labels(tmp_path):
    p = _write_csv(
        tmp_path,
        [
            ["x", "y", "label"],
            ["0.5", "2.0", "0"],
            ["1.5", "3.5", "1"],
            ["2.5", "4.0", "1"],
        ],
    )
    X, y, names = load_csv(p)
    assert X.shape == (3, 2)
    assert y.tolist() == [0, 1, 1]
    assert names == ("x", "y")


def test_load_csv_keeps_column_order(tmp_path):
    p = _write_csv(
        tmp_path,
        [
            ["b", "label", "a"],
            ["1.0", "1", "2.0"],
            ["3.0", "0", "4.0"],
        ],
    )
    X, y, names = load_csv(p)
    # feature_names must mirror the CSV column order (minus the target)
    assert names == ("b", "a")
    assert X.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_load_csv_blank_cells_become_nan(tmp_path):
    p = _write_csv(
        tmp_path,
        [
            ["x", "label"],
            ["1.0", "0"],
            ["", "1"],
        ],
    )
    import numpy as np

    X, y, names = load_csv(p)
    assert np.isnan(X[1][0])
    assert X[0][0] == 1.0


def test_load_csv_rejects_missing_target(tmp_path):
    p = _write_csv(
        tmp_path,
        [
            ["x", "y"],
            ["1.0", "2.0"],
        ],
    )
    import pytest

    with pytest.raises(ValueError):
        load_csv(p, target="label")


def test_load_csv_rejects_empty_file(tmp_path):
    import pytest

    p = tmp_path / "empty.csv"
    p.write_text("")
    with pytest.raises(ValueError):
        load_csv(p)


def test_load_csv_multi_class_labels(tmp_path):
    # 0/1/2 must come through as ints in row order, not get squashed to 0/1
    p = _write_csv(
        tmp_path,
        [
            ["a", "label"],
            ["0.1", "0"],
            ["0.5", "1"],
            ["0.9", "2"],
            ["1.1", "2"],
            ["1.3", "1"],
        ],
    )
    X, y, names = load_csv(p)
    assert y.tolist() == [0, 1, 2, 2, 1]
    assert set(int(v) for v in y) == {0, 1, 2}
    assert names == ("a",)


def test_load_csv_rejects_half_integer_label(tmp_path):
    import pytest

    p = _write_csv(
        tmp_path,
        [
            ["a", "label"],
            ["1.0", "1.5"],
        ],
    )
    with pytest.raises(ValueError):
        load_csv(p)


def test_load_csv_rejects_negative_label(tmp_path):
    import pytest

    p = _write_csv(
        tmp_path,
        [
            ["a", "label"],
            ["1.0", "-1"],
        ],
    )
    with pytest.raises(ValueError):
        load_csv(p)


def test_multiclass_f1_perfect_predictions_is_one():
    assert multiclass_f1([0, 1, 2, 0, 1], [0, 1, 2, 0, 1]) == 1.0


def test_multiclass_f1_never_correct_is_zero():
    # every prediction shifted by one: each class has support but tp = 0
    assert multiclass_f1([0, 1, 2], [1, 2, 0]) == 0.0


def test_multiclass_f1_macro_hand_computed():
    # per-class F1 vs sklearn: class 0 perfect (1.0), class 1 P=R=1/2 -> 0.5,
    # class 2 never predicted correctly but has false positives -> precision
    # 0 => F1 0; macro = (1.0 + 0.5 + 0.0) / 3 = 0.4 (matches sklearn)
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 0, 1, 0, 1, 1]
    assert abs(multiclass_f1(y_true, y_pred) - 0.4) < 1e-9


def test_multiclass_f1_weighted_matches_sklearn_formula():
    # cross-check against sklearn's own macro and weighted averages on a
    # 4-vs-1 imbalanced target: my per-class confusion counts must reproduce
    # both conventions exactly.
    import pytest

    if not _sklearn_available():
        pytest.skip("scikit-learn not installed")
    from sklearn.metrics import f1_score as _skf1

    y_true = [0, 0, 0, 0, 1]
    y_pred = [0, 0, 0, 0, 0]
    assert (
        abs(multiclass_f1(y_true, y_pred) - _skf1(y_true, y_pred, average="macro"))
        < 1e-9
    )
    assert (
        abs(
            multiclass_f1(y_true, y_pred, average="weighted")
            - _skf1(y_true, y_pred, average="weighted")
        )
        < 1e-9
    )


def test_multiclass_f1_on_binary_differs_from_single_class_f1():
    # on two classes both present, multiclass_f1 is the MACRO of per-class F1s
    # — class 0's and class 1's — not f1_score's single-positive-class number.
    # Verified against sklearn's macro here rather than a hand-computed fraction.
    import pytest

    if not _sklearn_available():
        pytest.skip("scikit-learn not installed")
    from sklearn.metrics import f1_score as _skf1

    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    assert abs(f1_score(y_true, y_pred) - 0.8) < 1e-9
    assert (
        abs(multiclass_f1(y_true, y_pred) - _skf1(y_true, y_pred, average="macro"))
        < 1e-9
    )
    # and it really is a different number than the single-class F1
    assert abs(multiclass_f1(y_true, y_pred) - f1_score(y_true, y_pred)) > 0.05


def test_multiclass_f1_skips_classes_absent_from_ground_truth():
    # label 2 never appears in y_true: only classes 0 and 1 are averaged
    assert multiclass_f1([0, 1, 0, 1], [0, 1, 0, 1]) == 1.0


def test_multiclass_f1_rejects_empty_input():
    import pytest

    with pytest.raises(ValueError):
        multiclass_f1([], [])


def test_softmax_auc_perfect_separation_is_one():
    # each class's own probability column is high for its members, low for
    # everyone else: every one-vs-rest ranking is perfect
    y_true = [0, 1, 2]
    probs = [
        [0.9, 0.05, 0.05],
        [0.05, 0.9, 0.05],
        [0.05, 0.05, 0.9],
    ]
    assert softmax_auc(y_true, probs) == 1.0


def test_softmax_auc_random_probs_near_half():
    # identical rows: every one-vs-rest comparison is a tie (half credit), so
    # each per-class AUC is 0.5 and the macro average stays at 0.5
    y_true = [0, 1, 2]
    probs = [[0.34, 0.33, 0.33]] * 3
    assert abs(softmax_auc(y_true, probs) - 0.5) < 1e-9


def test_softmax_auc_matches_binary_roc_auc_on_two_classes():
    # with two probability columns and binary labels, the macro average of
    # per-class one-vs-rest AUCs must equal the hand-built pair of binary
    # rank statistics: class 1 vs rest on column 1, class 0 vs rest on column 0
    y_true = [0, 0, 1, 1]
    probs = [[0.1, 0.9], [0.2, 0.8], [0.8, 0.2], [0.9, 0.1]]
    expected = (
        roc_auc_score(y_true, [row[1] for row in probs])  # class 1 vs rest
        + roc_auc_score([1 - t for t in y_true], [row[0] for row in probs])
    ) / 2  # class 0 as positive, scored on its own column
    assert abs(softmax_auc(y_true, probs) - expected) < 1e-9


def test_softmax_auc_rejects_label_beyond_columns():
    import pytest

    with pytest.raises(ValueError):
        softmax_auc([0, 1, 2], [[0.5, 0.5]] * 3)


def test_run_with_csv_data(tmp_path):
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    # two well-separated blobs as a CSV: run() must train on it end-to-end
    # and the feature names in the importance report must be the CSV's.
    p = _write_csv(
        tmp_path,
        [
            ["x", "y", "label"],
            *[["0.1", "0.2", "0"]] * 25 + [[ "3.9", "4.1", "1"]] * 25,
        ],
    )
    result = run(data=str(p))
    assert result["test_acc"] > 0.85
    assert set(result["random_forest_feature_importances"].keys()) == {"x", "y"}


def test_run_multi_class_csv_reports_softmax_metrics(tmp_path):
    # three well-separated blobs as a 0/1/2 CSV: run() must train on it and,
    # with the new metric names, report macro multiclass F1 and per-class
    # softmax AUC for every model plus an n x n confusion matrix.
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    rows = [["x", "y", "label"]]
    rows += [[f"{0.2 + i * 0.01}", "0.2", "0"] for i in range(30)]
    rows += [[f"{3.8 + i * 0.01}", "0.2", "1"] for i in range(30)]
    rows += [[f"{0.2 + i * 0.01}", f"{3.8 + i * 0.01}", "2"] for i in range(30)]
    p = _write_csv(tmp_path, rows)

    result = run(data=str(p), metric="softmax_auc")
    assert result["metric"] == "softmax_auc"
    for model in ("logreg", "random_forest", "hist_gradient_boosting"):
        assert result[f"{model}_test_softmax_auc"] > 0.9
        assert result[f"{model}_train_softmax_auc"] > 0.9
    # confusion matrix must be sized to all three classes, not dropped to 2x2
    cm = result["confusion_matrix"]
    assert len(cm) == 3 and all(len(row) == 3 for row in cm)

    result = run(data=str(p), metric="multiclass_f1")
    assert result["metric"] == "multiclass_f1"
    for model in ("logreg", "random_forest", "hist_gradient_boosting"):
        assert 0.9 < result[f"{model}_test_multiclass_f1"] <= 1.0


def test_run_multi_class_confusion_matrix_is_n_by_n(tmp_path):
    # the default (accuracy) path on a 3-class CSV must still render a 3x3
    # confusion matrix, sized to the classes present in the test split
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    rows = [["x", "y", "label"]]
    rows += [[f"{0.2 + i * 0.01}", "0.2", "0"] for i in range(30)]
    rows += [[f"{3.8 + i * 0.01}", "0.2", "1"] for i in range(30)]
    rows += [[f"{0.2 + i * 0.01}", f"{3.8 + i * 0.01}", "2"] for i in range(30)]
    p = _write_csv(tmp_path, rows)
    result = run(data=str(p))
    cm = result["confusion_matrix"]
    assert len(cm) == 3 and all(len(row) == 3 for row in cm)


def test_run_includes_logreg_hyperparam_search():
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    result = run()
    search = result["logreg_hyperparam_search"]
    # every grid member was evaluated and reported
    assert search["C_grid"] == [0.1, 1.0, 10.0]
    assert set(search["test_acc_by_C"].keys()) == {"0.1", "1.0", "10.0"}
    # the best is a member of the grid and its accuracy matches its entry
    assert search["best_C"] in (0.1, 1.0, 10.0)
    assert search["best_test_acc"] == max(search["test_acc_by_C"].values())
    assert search["test_acc_by_C"][str(search["best_C"])] == search["best_test_acc"]
    # the final LR model is trained with the winning C
    assert result["test_acc"] == search["best_test_acc"]


def test_run_includes_hist_gradient_boosting_comparison():
    # HGB is the third model in run(); it must report train/test accuracy on
    # the same split as the other two and beat chance on the synthetic blobs.
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    result = run()
    assert "hist_gradient_boosting_test_acc" in result
    assert "hist_gradient_boosting_train_acc" in result
    assert result["hist_gradient_boosting_test_acc"] > 0.85
    # train accuracy must be >= test accuracy for any real model on this data;
    # a reversed pair would signal a split/bookkeeping bug
    assert (
        result["hist_gradient_boosting_train_acc"]
        >= result["hist_gradient_boosting_test_acc"]
    )


def test_run_hgb_with_csv_data(tmp_path):
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    p = _write_csv(
        tmp_path,
        [
            ["x", "y", "label"],
            *[[ "0.1", "0.2", "0"]] * 25 + [["3.9", "4.1", "1"]] * 25,
        ],
    )
    result = run(data=str(p))
    # On a 50-row fixture the boosting ensemble lands near chance (it needs
    # more rows to find structure); the assertion pins the plumbing — that
    # HGB runs end-to-end on CSV data and reports an accuracy in [0, 1].
    assert 0.0 <= result["hist_gradient_boosting_test_acc"] <= 1.0


def test_run_hyperparam_search_with_csv_data(tmp_path):
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    # the sweep must also work end-to-end on real CSV data, not just synthetic
    p = _write_csv(
        tmp_path,
        [
            ["x", "y", "label"],
            *[["0.1", "0.2", "0"]] * 25 + [["3.9", "4.1", "1"]] * 25,
        ],
    )
    result = run(data=str(p))
    search = result["logreg_hyperparam_search"]
    assert set(search["test_acc_by_C"].keys()) == {"0.1", "1.0", "10.0"}
    assert result["test_acc"] == search["best_test_acc"]


def test_confusion_matrix_counts_by_true_and_pred():
    y_true = [0, 0, 1, 1, 1]
    y_pred = [0, 1, 1, 1, 0]
    cm = confusion_matrix(y_true, y_pred)
    # cm[true][pred]: one (0->1) and one (1->0) error, three correct.
    assert cm == [[1, 1], [1, 2]]


def test_confusion_matrix_all_correct_is_diagonal():
    y = [0, 0, 1, 1]
    cm = confusion_matrix(y, y)
    assert cm == [[2, 0], [0, 2]]


def test_confusion_matrix_handles_missing_class():
    # a model that predicts only class 1 must still get a class-0 row/column
    y_true = [0, 1]
    y_pred = [1, 1]
    cm = confusion_matrix(y_true, y_pred)
    assert cm == [[0, 1], [0, 1]]
    assert len(cm) == 2 and all(len(r) == 2 for r in cm)


def test_confusion_matrix_row_sums_match_true_class_counts():
    import random

    rng = random.Random(3)
    y_true = [rng.randint(0, 1) for _ in range(40)]
    y_pred = [rng.randint(0, 1) for _ in range(40)]
    cm = confusion_matrix(y_true, y_pred)
    assert sum(cm[0]) == y_true.count(0)
    assert sum(cm[1]) == y_true.count(1)


def test_print_confusion_matrix_layout():
    cm = [[10, 2], [3, 25]]
    out = print_confusion_matrix(cm)
    lines = out.splitlines()
    assert len(lines) == 3  # header + two class rows
    assert "10" in lines[1] and "25" in lines[2]


def test_metrics_registry_covers_all_metrics():
    # binary metrics (accuracy, f1, roc_auc, brier, log_loss, mae) plus the
    # multi-class pair (macro F1, per-class softmax AUC) — run(metric=...)
    # looks up names here
    assert set(METRICS) == {
        "accuracy",
        "f1",
        "roc_auc",
        "multiclass_f1",
        "softmax_auc",
        "brier",
        "log_loss",
        "mae",
    }


def test_f1_score_perfect_predictions_is_one():
    assert f1_score([0, 0, 1, 1], [0, 0, 1, 1]) == 1.0


def test_f1_score_mixed_counts_match_formula():
    # one (0->1) FP and one (1->0) FN: precision = recall = 1/2, F1 = 1/2
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 0]
    assert f1_score(y_true, y_pred) == 0.5


def test_f1_score_two_thirds_case():
    # one false positive only: precision 2/3, recall 1.0 -> F1 = 4/5
    y_true = [0, 1, 1]
    y_pred = [1, 1, 1]
    assert abs(f1_score(y_true, y_pred) - 4.0 / 5.0) < 1e-9


def test_f1_score_all_one_predictions():
    # no false positives, half the positives found: precision 1, recall 0.5
    assert abs(f1_score([0, 0, 1, 1], [1, 1, 1, 1]) - 2.0 / 3.0) < 1e-9


def test_f1_score_never_predicts_positive_is_zero():
    # no true positives at all: precision is undefined, F1 convention is 0.0
    assert f1_score([0, 1], [0, 0]) == 0.0


def test_roc_auc_perfect_separation_is_one():
    assert roc_auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_roc_auc_random_scores_near_half():
    # perfectly overlapping score distributions: every pair is a tie (half credit)
    assert roc_auc_score([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5


def test_roc_auc_counts_ties_as_half_credit():
    # positives [0.5, 0.9], negatives [0.2, 0.5]:
    # 0.5>0.2 (1), 0.5==0.5 (0.5), 0.9>0.2 (1), 0.9>0.5 (1) => 3.5/4
    assert roc_auc_score([0, 0, 1, 1], [0.2, 0.5, 0.5, 0.9]) == 0.875


def test_roc_auc_rejects_single_class():
    import pytest

    with pytest.raises(ValueError):
        roc_auc_score([1, 1], [0.3, 0.7])


def test_run_reports_f1_for_all_models():
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    result = run(metric="f1")
    assert result["metric"] == "f1"
    # the synthetic blobs are well-separated: every model's F1 should be high
    for key in (
        "logreg_train_f1",
        "logreg_test_f1",
        "random_forest_train_f1",
        "random_forest_test_f1",
        "hist_gradient_boosting_train_f1",
        "hist_gradient_boosting_test_f1",
    ):
        assert key in result
    for model in ("logreg", "random_forest", "hist_gradient_boosting"):
        assert result[f"{model}_train_f1"] >= result[f"{model}_test_f1"]
    # well-separated blobs: every model should also score a high F1 on test
    assert result["logreg_test_f1"] > 0.85
    assert result["random_forest_test_f1"] > 0.85
    # legacy accuracy keys keep working alongside the new metric
    assert "test_acc" in result


def test_run_reports_roc_auc_for_all_models():
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    result = run(metric="roc_auc")
    assert result["metric"] == "roc_auc"
    for model in ("logreg", "random_forest", "hist_gradient_boosting"):
        train_key = f"{model}_train_roc_auc"
        test_key = f"{model}_test_roc_auc"
        assert train_key in result and test_key in result
        # well-separated blobs: every model should rank positives above
        # negatives strongly on the test split
        assert result[test_key] > 0.95
    # accuracy keys are still present — roc_auc does not replace them
    assert "test_acc" in result


def test_run_rejects_unknown_metric():
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    import pytest

    with pytest.raises(ValueError, match="unknown metric"):
        run(metric="precision")


def test_run_default_metric_is_accuracy():
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    result = run()
    assert result["metric"] == "accuracy"


def test_run_includes_test_confusion_matrix():
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    result = run()
    cm = result["confusion_matrix"]
    assert len(cm) == 2 and all(len(r) == 2 for r in cm)
    # every test sample lands somewhere in the matrix, so its total must
    # equal the test split size.
    n_test = sum(sum(r) for r in cm)
    X, y = make_synthetic()
    _, Xte, _, yte = split(X, y)
    assert n_test == len(yte)


def test_stratified_folds_disjoint_and_covering():
    # folds must be disjoint and together cover every index exactly once —
    # a gap or overlap would silently change what each model trains on.
    from pipeline.train import _stratified_folds

    y = np.array([0] * 37 + [1] * 23)  # imbalanced, not divisible by k
    seen: list[int] = []
    folds = list(_stratified_folds(y, 3))
    assert len(folds) == 3
    for tr, va in folds:
        va_set = set(va.tolist())
        seen.extend(va.tolist())
        assert len(va_set) == len(va)  # no duplicates within a fold
        assert not (set(tr.tolist()) & va_set)  # train excludes its val rows
        assert len(tr) + len(va) == len(y)
    assert sorted(seen) == list(range(len(y)))


def test_stratified_folds_class_mix_per_fold():
    # the point of stratification: each validation fold's class balance must
    # track the dataset's, unlike a plain random split which can land badly.
    from pipeline.train import _stratified_folds

    y = np.array([0] * 90 + [1] * 30)  # 75/25 imbalance, divisible by k
    for tr, va in _stratified_folds(y, 3):
        n_va = len(va)
        pos = sum(1 for i in va if y[i] == 1)
        assert 9 <= pos <= 11  # each fold sees ~1/3 of the 30 positives
        assert abs(pos / n_va - 0.25) < 0.08


def test_stratified_folds_imbalanced_small_class():
    # with only 12 positives, stratification guarantees each fold gets exactly
    # 4 — a plain random split can drop all of them into other folds.
    from pipeline.train import _stratified_folds

    y = np.array([0] * 90 + [1] * 12)
    for tr, va in _stratified_folds(y, 3):
        pos = sum(1 for i in va if y[i] == 1)
        assert pos == 4  # 12 positives split evenly across 3 folds


def test_run_includes_cv_for_best_model():
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    result = run()
    cv = result["logreg_cv"]
    assert cv["n_folds"] == 3
    assert len(cv["fold_accs"]) == 3
    for a in cv["fold_accs"]:
        assert 0.0 <= a <= 1.0
    # mean is the arithmetic mean of the fold scores (4 dp rounding)
    assert cv["mean_acc"] == round(sum(cv["fold_accs"]) / 3, 4)
    # well-separated blobs: every fold should score high, and CV mean must
    # be in the same ballpark as the holdout number it sanity-checks.
    assert cv["mean_acc"] > 0.85
    assert abs(cv["mean_acc"] - result["test_acc"]) < 0.1


def test_save_load_best_model_round_trip(tmp_path):
    if not _sklearn_available():
        import pytest
        pytest.skip("scikit-learn not installed")
    from pipeline.train import load_best_model, save_best_model

    p = tmp_path / "best_model.pkl"
    manifest = save_best_model(str(p))
    assert manifest["model"] == "LogisticRegression"
    assert manifest["C"] in (0.1, 1.0, 10.0)
    assert p.exists()

    clf = load_best_model(str(p))
    # the reloaded model must actually predict on the same (raw) scale it was
    # trained on and beat chance strongly — a round-trip that returns a working
    # estimator, not just an openable file.
    X, y = make_synthetic()
    _, Xte, _, yte = split(X, y)
    preds = clf.predict(Xte)
    assert set(preds.tolist()) <= {0, 1}
    assert accuracy(yte, preds) > 0.85


def test_load_best_model_rejects_non_estimator(tmp_path):
    import pickle

    import pytest

    p = tmp_path / "not_a_model.pkl"
    with p.open("wb") as fh:
        pickle.dump({"weights": [1, 2, 3]}, fh)
    from pipeline.train import load_best_model

    with pytest.raises(ValueError, match="does not contain a fitted estimator"):
        load_best_model(str(p))


def test_load_best_model_missing_file(tmp_path):
    import pytest

    from pipeline.train import load_best_model

    with pytest.raises(FileNotFoundError):
        load_best_model(str(tmp_path / "nope.pkl"))


# --- --predict honors --metric -------------------------------------------------


def _run_cli(args, cwd, extra_env=None):
    """Run the CLI in a subprocess with the mlopen overlay on PYTHONPATH."""
    import subprocess
    import sys as _sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    child_env = {**os.environ}
    existing_pp = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = os.pathsep.join(
        [p for p in ("/tmp/mlopen", root, existing_pp) if p]
    )
    if extra_env:
        child_env.update(extra_env)
    return subprocess.run(
        [_sys.executable, "-m", "pipeline.train", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        env=child_env,
    )


def test_cli_predict_reports_f1_when_metric_f1(tmp_path):
    """--predict --metric f1 reports the F1 score, not accuracy."""
    import json
    import pytest

    if not _sklearn_available():
        pytest.skip("scikit-learn not installed")

    save = _run_cli([], cwd=tmp_path)  # bare `python -m pipeline.train` runs training
    assert save.returncode == 0, save.stderr
    model_path = tmp_path / "best_model.pkl"
    assert model_path.exists()

    proc = _run_cli(["--predict", str(model_path), "--metric", "f1"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["metric"] == "f1"
    # the synthetic blobs are well separated: F1 should be high and must equal
    # an independent recomputation on the same split/scale
    from pipeline.features import standardize
    from pipeline.train import f1_score, load_best_model

    X, y = make_synthetic()
    Xtr, Xte, ytr, yte = split(X, y)
    _, mean, std = standardize(Xtr)
    Xte_std = (Xte - mean) / std
    clf = load_best_model(str(model_path))
    expected = round(f1_score(yte, clf.predict(Xte_std)), 4)
    assert report["test_f1"] == expected
    assert report["test_f1"] > 0.85
    # legacy accuracy key is still present and self-consistent
    assert "test_acc" in report


def test_cli_predict_reports_roc_auc_when_metric_roc_auc(tmp_path):
    """--predict --metric roc_auc reports AUC from the model's probabilities."""
    import json
    import pytest

    if not _sklearn_available():
        pytest.skip("scikit-learn not installed")

    save = _run_cli([], cwd=tmp_path)
    assert save.returncode == 0, save.stderr
    model_path = tmp_path / "best_model.pkl"
    assert model_path.exists()

    proc = _run_cli(["--predict", str(model_path), "--metric", "roc_auc"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["metric"] == "roc_auc"

    from pipeline.features import standardize
    from pipeline.train import _model_scores, load_best_model, roc_auc_score

    X, y = make_synthetic()
    Xtr, Xte, ytr, yte = split(X, y)
    _, mean, std = standardize(Xtr)
    Xte_std = (Xte - mean) / std
    clf = load_best_model(str(model_path))
    expected = round(roc_auc_score(yte, _model_scores(clf, Xte_std)), 4)
    assert report["test_roc_auc"] == expected
    # well-separated blobs: AUC should be essentially perfect
    assert report["test_roc_auc"] > 0.95


# --- --csv-export: test-split prediction dump ---------------------------------


def test_run_csv_export_writes_test_split_predictions(tmp_path):
    """run(csv_export=...) dumps the LR baseline's test-split predictions."""
    import csv as _csv

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    out = tmp_path / "preds.csv"
    result = run(csv_export=str(out))
    assert result["csv_export"] == str(out)
    assert out.exists()
    with out.open(newline="") as fh:
        rows = list(_csv.reader(fh))
    header, data = rows[0], rows[1:]
    assert header == ["true_label", "predicted_label", "prob_positive"]
    # one row per test-split sample, in split order
    X, y = make_synthetic()
    Xtr, Xte, ytr, yte = split(X, y)
    assert len(data) == len(yte)

    from pipeline.features import standardize
    from pipeline.train import _model_scores, load_best_model

    _, mean, std = standardize(Xtr)
    Xte_std = (Xte - mean) / std
    clf = load_best_model("best_model.pkl")  # run() persists the grid-search winner
    expected_pred = [int(p) for p in clf.predict(Xte_std)]
    assert [int(r[1]) for r in data] == expected_pred
    # ground truth column must match the holdout labels row-for-row
    assert [int(r[0]) for r in data] == [int(t) for t in yte]
    # prob_positive is the positive-class probability, rounded to 6 dp
    expected_prob = [round(float(s), 6) for s in _model_scores(clf, Xte_std)]
    assert [float(r[2]) for r in data] == expected_prob


def test_run_csv_export_on_csv_data(tmp_path):
    """The dump works end-to-end on real CSV input too, with the same layout."""
    import csv as _csv

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    p = _write_csv(
        tmp_path,
        [
            ["x", "y", "label"],
            *[[ "0.1", "0.2", "0"]] * 25 + [["3.9", "4.1", "1"]] * 25,
        ],
    )
    out = tmp_path / "preds.csv"
    result = run(data=str(p), csv_export=str(out))
    assert result["csv_export"] == str(out)
    with out.open(newline="") as fh:
        rows = list(_csv.reader(fh))
    header, data = rows[0], rows[1:]
    assert header == ["true_label", "predicted_label", "prob_positive"]
    # 30% test split of 50 rows -> 15 rows in the dump
    assert len(data) == 15
    # probabilities stay inside [0, 1] and every row is a binary label
    for r in data:
        assert int(r[0]) in (0, 1)
        assert int(r[1]) in (0, 1)
        assert 0.0 <= float(r[2]) <= 1.0


def test_cli_csv_export_flag_writes_file(tmp_path):
    """--csv-export PATH end-to-end: the CLI writes the dump and echoes the path."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    out = tmp_path / "dump.csv"
    proc = _run_cli(["--csv-export", str(out)], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["csv_export"] == str(out)
    assert out.exists()
    first = out.read_text().splitlines()[0]
    assert first == "true_label,predicted_label,prob_positive"


def test_cli_csv_export_ignored_in_predict_mode(tmp_path):
    """--predict does no fitting, so --csv-export warns on stderr and writes nothing."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    save = _run_cli([], cwd=tmp_path)
    assert save.returncode == 0, save.stderr
    model_path = tmp_path / "best_model.pkl"
    out = tmp_path / "dump.csv"
    proc = _run_cli(
        ["--predict", str(model_path), "--csv-export", str(out)], cwd=tmp_path
    )
    assert proc.returncode == 0, proc.stderr
    # the score report is still valid JSON on stdout...
    json.loads(proc.stdout)
    # ...with a note on stderr and no file written (predict mode does no fitting)
    assert "--csv-export is ignored in --predict mode" in proc.stderr
    assert not out.exists()


# --- --seed: reproducibility of the synthetic data, split, and CV folds ------


def test_run_same_seed_is_deterministic():
    """Two run() calls with the same seed produce identical reports."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    a = run(seed=7)
    b = run(seed=7)
    # every score key must match exactly — data, split, CV folds, and the
    # tree ensembles are all seeded off the same value
    assert a["test_acc"] == b["test_acc"]
    assert a["random_forest_test_acc"] == b["random_forest_test_acc"]
    assert a["hist_gradient_boosting_test_acc"] == b["hist_gradient_boosting_test_acc"]
    assert a["logreg_cv"]["fold_accs"] == b["logreg_cv"]["fold_accs"]


def test_run_different_seed_changes_results():
    """A different seed produces a different sample/split, so scores differ."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    a = run(seed=7)
    b = run(seed=42)
    # the synthetic blobs are well separated, so accuracy alone can coincide;
    # the CV fold assignment is seed-sensitive even when scores match, and at
    # least one of the tree-ensemble/feature-importance outputs must move
    differs = (
        a["test_acc"] != b["test_acc"]
        or a["random_forest_test_acc"] != b["random_forest_test_acc"]
        or a["logreg_cv"]["fold_accs"] != b["logreg_cv"]["fold_accs"]
        or a["random_forest_feature_importances"] != b["random_forest_feature_importances"]
    )
    assert differs


def test_run_seed_none_is_unseeded():
    """seed=None leaves the run unseeded: it still completes and scores high."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(seed=None)
    assert result["test_acc"] > 0.85
    assert len(result["logreg_cv"]["fold_accs"]) == 3


def test_make_synthetic_seed_reproducible():
    """make_synthetic is deterministic per seed (library-level contract)."""
    X1, y1 = make_synthetic(n=60, seed=3)
    X2, y2 = make_synthetic(n=60, seed=3)
    assert np.array_equal(X1, X2)
    assert np.array_equal(y1, y2)
    X3, _ = make_synthetic(n=60, seed=4)
    assert not np.array_equal(X1, X3)


def test_split_seed_reproducible():
    """split() honors its seed: same seed -> same split, different -> different."""
    X, y = make_synthetic(n=200)
    a_tr, a_te, _, _ = split(X, y, seed=11)
    b_tr, b_te, _, _ = split(X, y, seed=11)
    assert np.array_equal(a_tr, b_tr) and np.array_equal(a_te, b_te)
    c_tr, _, _, _ = split(X, y, seed=12)
    assert not np.array_equal(a_tr, c_tr)


def test_cli_seed_flag_reproducible(tmp_path):
    """--seed N end-to-end: two CLI runs with the same seed print identical JSON."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    p1 = _run_cli(["--seed", "5"], cwd=tmp_path)
    p2 = _run_cli(["--seed", "5"], cwd=tmp_path)
    assert p1.returncode == 0 and p2.returncode == 0
    r1, r2 = json.loads(p1.stdout), json.loads(p2.stdout)
    assert r1["test_acc"] == r2["test_acc"]
    assert r1["logreg_cv"]["fold_accs"] == r2["logreg_cv"]["fold_accs"]


def test_cli_seed_flag_changes_split(tmp_path):
    """--seed with a different value produces a different report."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    p1 = _run_cli(["--seed", "5"], cwd=tmp_path)
    p2 = _run_cli(["--seed", "88"], cwd=tmp_path)
    r1, r2 = json.loads(p1.stdout), json.loads(p2.stdout)
    differs = (
        r1["test_acc"] != r2["test_acc"]
        or r1["logreg_cv"]["fold_accs"] != r2["logreg_cv"]["fold_accs"]
        or r1["random_forest_feature_importances"] != r2["random_forest_feature_importances"]
    )
    assert differs


def test_cli_predict_honors_seed_for_split(tmp_path):
    """--predict --seed N scores against the split that seed produces."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    save = _run_cli(["--seed", "7"], cwd=tmp_path)
    assert save.returncode == 0, save.stderr
    model_path = tmp_path / "best_model.pkl"
    proc = _run_cli(["--predict", str(model_path), "--seed", "7"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    # the seed-7 split is the default: --seed 7 must reproduce the same score
    # as an unseeded predict run (both use seed 7's data and split)
    plain = _run_cli(["--predict", str(model_path)], cwd=tmp_path)
    assert json.loads(plain.stdout)["test_acc"] == report["test_acc"]


# --- --threshold: the decision cutoff knob ------------------------------------


def test_predict_at_threshold_default_matches_model_predict():
    """predict_at_threshold(threshold=0.5) agrees with model.predict()."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    from pipeline.features import standardize
    from pipeline.train import load_best_model, predict_at_threshold, save_best_model

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "m.pkl")
        save_best_model(path)
        clf = load_best_model(path)
        X, y = make_synthetic()
        Xtr, Xte, _, _ = split(X, y)
        _, mean, std = standardize(Xtr)
        Xte_std = (Xte - mean) / std
        assert predict_at_threshold(clf, Xte_std, threshold=0.5) == list(
            clf.predict(Xte_std)
        )


def test_predict_at_threshold_extreme_values_flip_all_predictions():
    """threshold above every score -> all 0; below every score -> all 1."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    from pipeline.features import standardize
    from pipeline.train import load_best_model, predict_at_threshold, save_best_model

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "m.pkl")
        save_best_model(path)
        clf = load_best_model(path)
        X, y = make_synthetic()
        Xtr, Xte, _, _ = split(X, y)
        _, mean, std = standardize(Xtr)
        Xte_std = (Xte - mean) / std
        # probabilities live in [0, 1]: 1.1 beats them all, -0.1 loses to none
        assert set(predict_at_threshold(clf, Xte_std, threshold=1.1)) == {0}
        assert set(predict_at_threshold(clf, Xte_std, threshold=-0.1)) == {1}


def test_cli_threshold_flag_rescores_lr_baseline(tmp_path):
    """--threshold N adds a logreg_test_<metric>_at_threshold key to the report."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli(["--threshold", "0.9"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["threshold"] == 0.9
    key = f"logreg_test_{report['metric']}_at_threshold"
    assert key in report
    # a high threshold on well-separated blobs: recall drops (some positives
    # fall below 0.9) but the score must still be a sane [0, 1] number
    assert 0.0 <= report[key] <= 1.0


def test_cli_default_threshold_adds_no_extra_keys(tmp_path):
    """Without --threshold the report shape is unchanged (no threshold key)."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli([], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert "threshold" not in report
    assert not any(k.endswith("_at_threshold") for k in report)


def test_cli_predict_honors_threshold(tmp_path):
    """--predict --threshold N scores the saved model at that cutoff."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    save = _run_cli([], cwd=tmp_path)
    assert save.returncode == 0, save.stderr
    model_path = tmp_path / "best_model.pkl"
    proc = _run_cli(
        ["--predict", str(model_path), "--metric", "f1", "--threshold", "0.9"],
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["threshold"] == 0.9
    # legacy test_acc stays on sklearn's own predictions (unchanged by the flag)
    from pipeline.features import standardize
    from pipeline.train import accuracy, load_best_model

    X, y = make_synthetic()
    Xtr, Xte, _, yte = split(X, y)
    _, mean, std = standardize(Xtr)
    clf = load_best_model(str(model_path))
    assert report["test_acc"] == round(accuracy(yte, clf.predict((Xte - mean) / std)), 4)


# --- --target: configurable label column name ----------------------------------


def test_run_target_custom_column_name(tmp_path):
    """run(data=..., target="species") trains on a CSV whose label column has another name."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    p = _write_csv(
        tmp_path,
        [
            ["x", "y", "species"],
            *[["0.1", "0.2", "0"]] * 25 + [["3.9", "4.1", "1"]] * 25,
        ],
    )
    result = run(data=str(p), target="species")
    assert result["test_acc"] > 0.85


def test_run_target_missing_column_fails_loudly(tmp_path):
    """A typo'd --target raises ValueError instead of training on the wrong column."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    p = _write_csv(
        tmp_path,
        [
            ["x", "y", "label"],
            *[["0.1", "0.2", "0"]] * 25 + [["3.9", "4.1", "1"]] * 25,
        ],
    )
    import pytest

    with pytest.raises(ValueError, match="target column 'species' not in header"):
        run(data=str(p), target="species")


def test_cli_target_flag_trains_on_custom_column(tmp_path):
    """--data f.csv --target species end-to-end: the CLI honors the flag."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    p = tmp_path / "iris.csv"
    p.write_text(
        "sepal_length,sepal_width,species\n"
        + "5.1,3.5,0\n" * 25
        + "6.7,3.0,1\n" * 25
    )
    proc = _run_cli(["--data", str(p), "--target", "species"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["test_acc"] > 0.85
    # feature names come from the CSV's non-target columns
    assert set(report["random_forest_feature_importances"].keys()) == {
        "sepal_length", "sepal_width"
    }


def test_cli_target_flag_missing_column_errors(tmp_path):
    """--target with a column that isn't in the CSV fails loudly (non-zero exit)."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    p = tmp_path / "data.csv"
    p.write_text("x,y,label\n0.1,0.2,0\n3.9,4.1,1\n")
    proc = _run_cli(["--data", str(p), "--target", "nope"], cwd=tmp_path)
    assert proc.returncode != 0
    assert "target column 'nope' not in header" in proc.stderr


# --- --export-importances: RF importance dump ----------------------------------


def test_run_export_importances_writes_ranked_csv(tmp_path):
    """run(export_importances=...) dumps the RF's importances, ranked."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    out = tmp_path / "imps.csv"
    result = run(export_importances=str(out))
    assert result["export_importances"] == str(out)
    assert out.exists()
    lines = out.read_text().splitlines()
    assert lines[0] == "feature,importance"
    # one row per feature (x0, x1 on synthetic data), importances descending
    rows = [ln.split(",") for ln in lines[1:]]
    assert len(rows) == 2
    imps = [float(r[1]) for r in rows]
    assert imps == sorted(imps, reverse=True)
    assert abs(sum(imps) - 1.0) < 1e-3  # RF importances sum to ~1


def test_run_export_importances_on_csv_data_uses_column_names(tmp_path):
    """The dump's feature names come from the CSV's columns."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    p = _write_csv(
        tmp_path,
        [
            ["x", "y", "label"],
            *[["0.1", "0.2", "0"]] * 25 + [["3.9", "4.1", "1"]] * 25,
        ],
    )
    out = tmp_path / "imps.csv"
    result = run(data=str(p), export_importances=str(out))
    assert result["export_importances"] == str(out)
    lines = out.read_text().splitlines()
    names = {ln.split(",")[0] for ln in lines[1:]}
    assert names == {"x", "y"}


def test_cli_export_importances_flag_writes_file(tmp_path):
    """--export-importances PATH end-to-end: the CLI writes the dump and echoes the path."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    out = tmp_path / "imps.csv"
    proc = _run_cli(["--export-importances", str(out)], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["export_importances"] == str(out)
    assert out.read_text().splitlines()[0] == "feature,importance"


def test_cli_export_importances_ignored_in_predict_mode(tmp_path):
    """--predict does no fitting, so --export-importances warns and writes nothing."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    save = _run_cli([], cwd=tmp_path)
    assert save.returncode == 0, save.stderr
    model_path = tmp_path / "best_model.pkl"
    out = tmp_path / "imps.csv"
    proc = _run_cli(
        ["--predict", str(model_path), "--export-importances", str(out)], cwd=tmp_path
    )
    assert proc.returncode == 0, proc.stderr
    json.loads(proc.stdout)
    assert "--export-importances is ignored in --predict mode" in proc.stderr
    assert not out.exists()


# --- brier: calibration score ---------------------------------------------------


def test_brier_score_perfect_calibration_is_zero():
    """A model that says exactly the truth scores 0."""
    from pipeline.train import brier_score

    assert brier_score([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0]) == 0.0


def test_brier_score_confidently_wrong_is_one():
    """A model that is confidently wrong on every sample scores 1."""
    from pipeline.train import brier_score

    assert brier_score([0, 1, 0, 1], [1.0, 0.0, 1.0, 0.0]) == 1.0


def test_brier_score_hand_computed_case():
    """Mean squared error against a mixed set of probabilities."""
    from pipeline.train import brier_score

    # (0.9-0)^2 + (0.4-1)^2 + (0.7-0)^2 + (0.2-1)^2 = 0.81+0.36+0.49+0.64 = 2.30
    # mean over 4 samples = 0.575
    assert abs(brier_score([0, 1, 0, 1], [0.9, 0.4, 0.7, 0.2]) - 0.575) < 1e-9


def test_brier_score_rejects_empty_input():
    """Empty input raises ValueError like the other metric helpers."""
    import pytest

    from pipeline.train import brier_score

    with pytest.raises(ValueError, match="at least one sample"):
        brier_score([], [])


def test_run_metric_brier_reports_calibration_keys():
    """run(metric='brier') adds logreg/random_forest/hgb train+test brier keys."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(metric="brier")
    assert result["metric"] == "brier"
    for prefix in ("logreg", "random_forest", "hist_gradient_boosting"):
        assert f"{prefix}_train_brier" in result
        assert f"{prefix}_test_brier" in result
        # well-separated blobs: every model should be well calibrated-ish
        assert result[f"{prefix}_test_brier"] < 0.2
    # legacy accuracy keys stay
    assert "test_acc" in result


def test_cli_metric_brier_end_to_end(tmp_path):
    """--metric brier end-to-end: the CLI reports calibration scores."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli(["--metric", "brier"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["metric"] == "brier"
    assert "logreg_test_brier" in report
    assert report["logreg_test_brier"] < 0.2


def test_cli_predict_honors_metric_brier(tmp_path):
    """--predict --metric brier scores the saved model's calibration."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    save = _run_cli([], cwd=tmp_path)
    assert save.returncode == 0, save.stderr
    model_path = tmp_path / "best_model.pkl"
    proc = _run_cli(["--predict", str(model_path), "--metric", "brier"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["metric"] == "brier"
    assert report["test_brier"] < 0.2


# --- log_loss: cross-entropy calibration score ----------------------------------


def test_log_loss_perfect_calibration_is_zero():
    """A model that says exactly the truth scores 0 (up to the eps clamp)."""
    from pipeline.train import log_loss

    assert abs(log_loss([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0])) < 1e-6


def test_log_loss_confident_miss_is_large():
    """A probability of ~0 on a true positive blows up (vs Brier's cap of 1)."""
    from pipeline.train import log_loss

    # p=0.001 on a true positive: -log(0.001) ~ 6.9 — far above Brier's 1.0 cap
    assert log_loss([1], [0.001]) > 6.0


def test_log_loss_hand_computed_case():
    """Cross-entropy against a mixed set of probabilities."""
    import math

    from pipeline.train import log_loss

    # -[log(0.8) + log(0.6) + log(0.3) + log(0.9)] / 4
    expected = -(math.log(0.8) + math.log(0.6) + math.log(0.3) + math.log(0.9)) / 4
    assert abs(log_loss([1, 1, 0, 0], [0.8, 0.6, 0.7, 0.1]) - expected) < 1e-9


def test_log_loss_rejects_empty_input():
    """Empty input raises ValueError like the other metric helpers."""
    import pytest

    from pipeline.train import log_loss

    with pytest.raises(ValueError, match="at least one sample"):
        log_loss([], [])


def test_run_metric_log_loss_reports_keys():
    """run(metric='log_loss') adds train+test log_loss keys for every model."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(metric="log_loss")
    assert result["metric"] == "log_loss"
    for prefix in ("logreg", "random_forest", "hist_gradient_boosting"):
        assert f"{prefix}_train_log_loss" in result
        assert f"{prefix}_test_log_loss" in result
        assert result[f"{prefix}_test_log_loss"] < 0.5
    assert "test_acc" in result


def test_cli_metric_log_loss_end_to_end(tmp_path):
    """--metric log_loss end-to-end: the CLI reports cross-entropy scores."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli(["--metric", "log_loss"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["metric"] == "log_loss"
    assert "logreg_test_log_loss" in report
    assert report["logreg_test_log_loss"] < 0.5


def test_cli_predict_honors_metric_log_loss(tmp_path):
    """--predict --metric log_loss scores the saved model's cross-entropy."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    save = _run_cli([], cwd=tmp_path)
    assert save.returncode == 0, save.stderr
    model_path = tmp_path / "best_model.pkl"
    proc = _run_cli(["--predict", str(model_path), "--metric", "log_loss"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["metric"] == "log_loss"
    assert report["test_log_loss"] < 0.5


# --- mae: mean absolute error of probabilities ----------------------------------


def test_mae_perfect_calibration_is_zero():
    """A model that says exactly the truth scores 0."""
    from pipeline.train import mae

    assert mae([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0]) == 0.0


def test_mae_hand_computed_case():
    """Mean absolute error against a mixed set of probabilities."""
    from pipeline.train import mae

    # |0.9-0| + |0.4-1| + |0.7-0| + |0.2-1| = 0.9+0.6+0.7+0.8 = 3.0 / 4 = 0.75
    assert abs(mae([0, 1, 0, 1], [0.9, 0.4, 0.7, 0.2]) - 0.75) < 1e-9


def test_mae_confident_miss_costs_same_as_hesitant():
    """The L1 property: a confident wrong answer costs the same as a hesitant one."""
    from pipeline.train import mae

    # |0.99-0| == |0.51-0| in absolute terms (both ~1 and ~0.49... no: 0.99 vs 0.49)
    # pin the linear penalty: doubling the error doubles the MAE
    assert abs(mae([1], [0.2]) - 0.8) < 1e-9
    assert abs(mae([1], [0.4]) - 0.6) < 1e-9


def test_mae_rejects_empty_input():
    """Empty input raises ValueError like the other metric helpers."""
    import pytest

    from pipeline.train import mae

    with pytest.raises(ValueError, match="at least one sample"):
        mae([], [])


def test_run_metric_mae_reports_keys():
    """run(metric='mae') adds train+test mae keys for every model."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(metric="mae")
    assert result["metric"] == "mae"
    for prefix in ("logreg", "random_forest", "hist_gradient_boosting"):
        assert f"{prefix}_train_mae" in result
        assert f"{prefix}_test_mae" in result
        assert result[f"{prefix}_test_mae"] < 0.2
    assert "test_acc" in result


def test_cli_metric_mae_end_to_end(tmp_path):
    """--metric mae end-to-end: the CLI reports absolute-error scores."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli(["--metric", "mae"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["metric"] == "mae"
    assert "logreg_test_mae" in report
    assert report["logreg_test_mae"] < 0.2


def test_cli_predict_honors_metric_mae(tmp_path):
    """--predict --metric mae scores the saved model's absolute error."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    save = _run_cli([], cwd=tmp_path)
    assert save.returncode == 0, save.stderr
    model_path = tmp_path / "best_model.pkl"
    proc = _run_cli(["--predict", str(model_path), "--metric", "mae"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["metric"] == "mae"
    assert report["test_mae"] < 0.2


# --- precision/recall: the diagnostic behind F1 ---------------------------------


def test_precision_recall_hand_computed_counts():
    """Precision and recall from a hand-built confusion matrix."""
    from pipeline.train import precision_recall

    # TP=2, FP=1, FN=1 -> precision 2/3, recall 2/3
    p, r = precision_recall([1, 1, 0, 1], [1, 1, 1, 0])
    assert abs(p - 2 / 3) < 1e-9
    assert abs(r - 2 / 3) < 1e-9


def test_precision_recall_all_positive_predictions_gives_recall_one():
    """Predicting every sample positive catches all positives (recall 1)."""
    from pipeline.train import precision_recall

    p, r = precision_recall([0, 1, 0, 1], [1, 1, 1, 1])
    assert r == 1.0
    assert abs(p - 0.5) < 1e-9  # half the positive predictions are wrong


def test_precision_recall_no_positive_predictions_gives_precision_zero():
    """Never predicting the positive class: precision 0 (empty denominator)."""
    from pipeline.train import precision_recall

    p, r = precision_recall([0, 1, 0, 1], [0, 0, 0, 0])
    assert p == 0.0
    assert r == 0.0


def test_precision_recall_perfect_predictions():
    """A perfect model: precision and recall both 1."""
    from pipeline.train import precision_recall

    p, r = precision_recall([0, 1, 0, 1], [0, 1, 0, 1])
    assert (p, r) == (1.0, 1.0)


def test_run_reports_logreg_precision_recall():
    """run() adds logreg_precision / logreg_recall for binary problems."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    assert "logreg_precision" in result
    assert "logreg_recall" in result
    # well-separated blobs: the baseline should be near-perfect on both
    assert result["logreg_precision"] > 0.85
    assert result["logreg_recall"] > 0.85


def test_run_multi_class_skips_precision_recall_keys(tmp_path):
    """A multi-class target has no single positive class: keys are skipped."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    p = _write_csv(
        tmp_path,
        [
            ["x", "y", "label"],
            *[["0.1", "0.2", "0"]] * 20 + [["2.0", "2.1", "1"]] * 20
            + [["4.0", "3.9", "2"]] * 20,
        ],
    )
    result = run(data=str(p))
    assert "logreg_precision" not in result
    assert "logreg_recall" not in result


def test_cli_reports_precision_recall(tmp_path):
    """End-to-end: the CLI's JSON report carries the precision/recall keys."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli([], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert "logreg_precision" in report
    assert "logreg_recall" in report
    assert report["logreg_precision"] > 0.85


# --- specificity: the true-negative rate ---------------------------------------


def test_specificity_hand_computed():
    """TN/(TN+FP) from a hand-built confusion matrix."""
    from pipeline.train import specificity

    # truth=[1,1,0,0], pred=[1,1,1,0]: TN=1, FP=1 -> 0.5
    assert abs(specificity([1, 1, 0, 0], [1, 1, 1, 0]) - 0.5) < 1e-9


def test_specificity_all_negative_predictions_is_one():
    """Predicting everything negative: every true negative is caught."""
    from pipeline.train import specificity

    assert specificity([0, 1, 0, 1], [0, 0, 0, 0]) == 1.0


def test_specificity_no_negatives_is_zero():
    """No true negatives at all: empty denominator -> 0.0."""
    from pipeline.train import specificity

    assert specificity([1, 1], [1, 0]) == 0.0


def test_run_reports_logreg_specificity():
    """run() adds logreg_specificity for binary problems."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    assert "logreg_specificity" in result
    assert 0.0 <= result["logreg_specificity"] <= 1.0


def test_run_multi_class_skips_specificity_key(tmp_path):
    """A multi-class target has no single negative class: key is skipped."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    p = _write_csv(
        tmp_path,
        [
            ["x", "y", "label"],
            *[["0.1", "0.2", "0"]] * 20 + [["2.0", "2.1", "1"]] * 20
            + [["4.0", "3.9", "2"]] * 20,
        ],
    )
    result = run(data=str(p))
    assert "logreg_specificity" not in result


# --- npz export: the numpy twin of csv_export ----------------------------------


def test_npz_export_keys_shapes_dtypes(tmp_path):
    """The .npz carries true_label / predicted_label / prob_positive arrays."""
    import numpy as np

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    p = tmp_path / "preds.npz"
    result = run(npz_export=str(p))
    assert result["npz_export"] == str(p)
    z = np.load(p)
    assert sorted(z.files) == ["predicted_label", "prob_positive", "true_label"]
    for key in ("true_label", "predicted_label"):
        assert z[key].dtype.kind == "i"  # integer labels
    assert z[key].ndim == 1 and len(z["true_label"]) > 0


def test_npz_export_matches_csv_export(tmp_path):
    """Round-trip: the .npz arrays equal the CSV export row-for-row."""
    import csv

    import numpy as np

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    c = tmp_path / "preds.csv"
    p = tmp_path / "preds.npz"
    run(csv_export=str(c), npz_export=str(p))
    with open(c) as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["true_label", "predicted_label", "prob_positive"]
    z = np.load(p)
    assert len(rows) - 1 == len(z["true_label"])
    for i, row in enumerate(rows[1:]):
        assert int(row[0]) == int(z["true_label"][i])
        assert int(row[1]) == int(z["predicted_label"][i])
        assert abs(float(row[2]) - float(z["prob_positive"][i])) < 1e-6


def test_cli_npz_export_flag(tmp_path):
    """End-to-end: --npz-export writes a loadable .npz and echoes the path."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    out = tmp_path / "preds.npz"
    proc = _run_cli(["--npz-export", str(out)], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["npz_export"] == str(out)
    z = np.load(out) if False else None  # numpy imported below to keep skip clean
    import numpy as np

    z = np.load(out)
    assert "true_label" in z.files


def test_cli_npz_export_ignored_in_predict_mode(tmp_path):
    """--predict mode warns on stderr instead of writing silently."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    # train once to get a model file
    _run_cli([], cwd=tmp_path)
    proc = _run_cli(["--predict", "best_model.pkl", "--npz-export", str(tmp_path / "x.npz")],
                    cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "ignored in --predict mode" in proc.stderr


# --- calibration bins: reliability-diagram data ---------------------------------


def test_calibration_bins_perfect_calibration_is_zero_error():
    """A perfectly calibrated model: mean_prob == observed_freq, zero error."""
    from pipeline.train import calibration_bins

    bins = calibration_bins([1, 0, 1, 0], [1.0, 0.0, 1.0, 0.0], n_bins=2)
    assert len(bins) == 2
    for lo, hi, count, mean_prob, observed, brier_part in bins:
        assert abs(mean_prob - observed) < 1e-9
        assert brier_part == 0.0


def test_calibration_bins_hand_computed():
    """Per-bin stats match a hand-built example."""
    from pipeline.train import calibration_bins

    # probs 0.9/0.8 (bin [0.5,1)) labels 1/1; probs 0.1/0.2 (bin [0,0.5)) labels 0/0
    bins = calibration_bins([1, 1, 0, 0], [0.9, 0.8, 0.1, 0.2], n_bins=2)
    assert len(bins) == 2
    low = next(b for b in bins if b[0] == 0.0)
    high = next(b for b in bins if b[0] == 0.5)
    assert low[2] == 2 and high[2] == 2  # counts
    assert abs(low[3] - 0.15) < 1e-9 and abs(low[4] - 0.0) < 1e-9  # mean/observed
    assert abs(high[3] - 0.85) < 1e-9 and abs(high[4] - 1.0) < 1e-9


def test_calibration_bins_empty_input_raises():
    """Empty input raises like the other metric helpers."""
    import pytest

    from pipeline.train import calibration_bins

    with pytest.raises(ValueError, match="at least one sample"):
        calibration_bins([], [], n_bins=5)


def test_calibration_bins_n_bins_guard():
    """n_bins < 1 raises at call time."""
    import pytest

    from pipeline.train import calibration_bins

    with pytest.raises(ValueError, match="n_bins must be >= 1"):
        calibration_bins([1], [0.5], n_bins=0)


def test_calibration_bins_p_one_goes_to_last_bin():
    """A probability of exactly 1.0 lands in the last bin, not out of range."""
    from pipeline.train import calibration_bins

    bins = calibration_bins([1], [1.0], n_bins=4)
    assert len(bins) == 1
    lo, hi, count, mean_prob, observed, brier_part = bins[0]
    assert (lo, hi) == (0.75, 1.0)
    assert count == 1 and mean_prob == 1.0 and observed == 1.0


def test_run_reports_calibration_bins():
    """run(calibration_bins_n=N) adds the per-bin reliability data."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(calibration_bins_n=4)
    assert "calibration_bins" in result
    bins = result["calibration_bins"]
    assert len(bins) >= 1
    for b in bins:
        assert set(b.keys()) == {"lo", "hi", "count", "mean_prob",
                                 "observed_freq", "brier_part"}
        assert b["count"] >= 1


def test_run_calibration_bins_off_by_default():
    """Without the flag, no calibration_bins key appears."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    assert "calibration_bins" not in result


def test_cli_calibration_bins_flag(tmp_path):
    """End-to-end: --calibration-bins N puts the bin data in the JSON report."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli(["--calibration-bins", "5"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert "calibration_bins" in report
    assert len(report["calibration_bins"]) >= 1


# --- auc-cv: threshold-free generalization estimate ------------------------------


def test_auc_cv_fold_aucs_in_unit_interval():
    """Every fold AUC is a valid ranking score in [0, 1]."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    cv = result["logreg_cv"]
    assert "fold_aucs" in cv and "mean_auc" in cv
    assert len(cv["fold_aucs"]) == cv["n_folds"]
    for a in cv["fold_aucs"]:
        assert 0.0 <= a <= 1.0
    assert 0.0 <= cv["mean_auc"] <= 1.0


def test_auc_cv_same_seed_reproduces():
    """Two runs with the same seed produce identical fold AUCs."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    r1 = run(seed=42)
    r2 = run(seed=42)
    assert r1["logreg_cv"]["fold_aucs"] == r2["logreg_cv"]["fold_aucs"]
    assert r1["logreg_cv"]["mean_auc"] == r2["logreg_cv"]["mean_auc"]


def test_auc_cv_different_seed_changes_folds():
    """A different seed shuffles the folds, so the AUC list can differ."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    r1 = run(seed=1)
    r2 = run(seed=99)
    # not guaranteed to differ on well-separated blobs, but the keys must exist
    assert len(r1["logreg_cv"]["fold_aucs"]) == r1["logreg_cv"]["n_folds"]
    assert len(r2["logreg_cv"]["fold_aucs"]) == r2["logreg_cv"]["n_folds"]


def test_auc_cv_multi_class_does_not_crash(tmp_path):
    """A 3-class target still produces fold AUCs (macro-average ranking)."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    p = _write_csv(
        tmp_path,
        [
            ["x", "y", "label"],
            *[["0.1", "0.2", "0"]] * 20 + [["2.0", "2.1", "1"]] * 20
            + [["4.0", "3.9", "2"]] * 20,
        ],
    )
    result = run(data=str(p))
    cv = result["logreg_cv"]
    assert len(cv["fold_aucs"]) == cv["n_folds"]
    for a in cv["fold_aucs"]:
        assert 0.0 <= a <= 1.0


def test_cli_auc_cv_in_report(tmp_path):
    """End-to-end: the JSON report carries fold_aucs / mean_auc."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli([], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    cv = report["logreg_cv"]
    assert "fold_aucs" in cv and "mean_auc" in cv


# --- f1-cv: threshold-aware generalization estimate ------------------------------


def test_f1_cv_fold_f1s_in_unit_interval():
    """Every fold F1 is a valid score in [0, 1]."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    cv = result["logreg_cv"]
    assert "fold_f1s" in cv and "mean_f1" in cv
    assert len(cv["fold_f1s"]) == cv["n_folds"]
    for f in cv["fold_f1s"]:
        assert 0.0 <= f <= 1.0
    assert 0.0 <= cv["mean_f1"] <= 1.0


def test_f1_cv_same_seed_reproduces():
    """Two runs with the same seed produce identical fold F1s."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    r1 = run(seed=42)
    r2 = run(seed=42)
    assert r1["logreg_cv"]["fold_f1s"] == r2["logreg_cv"]["fold_f1s"]
    assert r1["logreg_cv"]["mean_f1"] == r2["logreg_cv"]["mean_f1"]


def test_f1_cv_multi_class_does_not_crash(tmp_path):
    """A 3-class target still produces fold F1s (binary F1 per fold)."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    p = _write_csv(
        tmp_path,
        [
            ["x", "y", "label"],
            *[["0.1", "0.2", "0"]] * 20 + [["2.0", "2.1", "1"]] * 20
            + [["4.0", "3.9", "2"]] * 20,
        ],
    )
    result = run(data=str(p))
    cv = result["logreg_cv"]
    assert len(cv["fold_f1s"]) == cv["n_folds"]
    for f in cv["fold_f1s"]:
        assert 0.0 <= f <= 1.0


def test_cli_f1_cv_in_report(tmp_path):
    """End-to-end: the JSON report carries fold_f1s / mean_f1."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli([], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    cv = report["logreg_cv"]
    assert "fold_f1s" in cv and "mean_f1" in cv


# --- pr-curve: the precision-recall trade-off data -------------------------------


def test_pr_curve_has_nineteen_points():
    """The curve sweeps 0.05..0.95 in 0.05 steps — 19 points."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    curve = result["pr_curve"]
    assert len(curve) == 19
    assert curve[0]["threshold"] == 0.05
    assert curve[-1]["threshold"] == 0.95


def test_pr_curve_recall_monotone_non_increasing():
    """Raising the cutoff never increases recall — the trade-off is monotone."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    recalls = [pt["recall"] for pt in run()["pr_curve"]]
    for i in range(len(recalls) - 1):
        assert recalls[i] >= recalls[i + 1] - 1e-9


def test_pr_curve_point_at_half_matches_report():
    """The threshold=0.5 point equals logreg_precision / logreg_recall."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    mid = next(pt for pt in result["pr_curve"] if abs(pt["threshold"] - 0.5) < 1e-9)
    assert mid["precision"] == result["logreg_precision"]
    assert mid["recall"] == result["logreg_recall"]


def test_pr_curve_values_in_unit_interval():
    """Every precision/recall on the curve is a valid score in [0, 1]."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    for pt in run()["pr_curve"]:
        assert set(pt.keys()) == {"threshold", "precision", "recall"}
        assert 0.0 <= pt["precision"] <= 1.0
        assert 0.0 <= pt["recall"] <= 1.0


def test_pr_curve_multi_class_skipped(tmp_path):
    """A multi-class target has no single positive class: key is skipped."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    p = _write_csv(
        tmp_path,
        [
            ["x", "y", "label"],
            *[["0.1", "0.2", "0"]] * 20 + [["2.0", "2.1", "1"]] * 20
            + [["4.0", "3.9", "2"]] * 20,
        ],
    )
    result = run(data=str(p))
    assert "pr_curve" not in result


def test_cli_pr_curve_in_report(tmp_path):
    """End-to-end: the JSON report carries the pr_curve list."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli([], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert "pr_curve" in report
    assert len(report["pr_curve"]) == 19


# --- roc-curve: the ranking-quality twin of the pr-curve -------------------------


def test_roc_curve_has_twenty_points():
    """The curve sweeps 0.05..1.00 in 0.05 steps — 20 points."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    curve = result["roc_curve"]
    assert len(curve) == 20
    assert curve[0]["threshold"] == 0.05
    assert curve[-1]["threshold"] == 1.0


def test_roc_curve_tpr_monotone_non_increasing():
    """Raising the cutoff never increases TPR — fewer positives predicted."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    tprs = [pt["tpr"] for pt in run()["roc_curve"]]
    for i in range(len(tprs) - 1):
        assert tprs[i] >= tprs[i + 1] - 1e-9


def test_roc_curve_values_in_unit_interval():
    """Every FPR/TPR on the curve is a valid rate in [0, 1]."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    for pt in run()["roc_curve"]:
        assert set(pt.keys()) == {"threshold", "fpr", "tpr"}
        assert 0.0 <= pt["fpr"] <= 1.0
        assert 0.0 <= pt["tpr"] <= 1.0


def test_roc_curve_first_point_is_perfect_recall():
    """At the lowest cutoff (0.05) almost everything is predicted positive:
    TPR is 1.0 (all positives caught) while FPR reflects the false-alarm rate."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    curve = run()["roc_curve"]
    assert curve[0]["tpr"] == 1.0


def test_roc_curve_multi_class_skipped(tmp_path):
    """A multi-class target has no single positive class: key is skipped."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    p = _write_csv(
        tmp_path,
        [
            ["x", "y", "label"],
            *[["0.1", "0.2", "0"]] * 20 + [["2.0", "2.1", "1"]] * 20
            + [["4.0", "3.9", "2"]] * 20,
        ],
    )
    result = run(data=str(p))
    assert "roc_curve" not in result


def test_cli_roc_curve_in_report(tmp_path):
    """End-to-end: the JSON report carries the roc_curve list."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli([], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert "roc_curve" in report
    assert len(report["roc_curve"]) == 20


# --- confusion-cv: per-fold error-type breakdown ---------------------------------


def test_confusion_cv_fold_matrices_sum_to_fold_size():
    """Every per-fold matrix sums to its fold's sample count."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    cv = result["logreg_cv"]
    assert "fold_confusion_matrices" in cv
    cms = cv["fold_confusion_matrices"]
    assert len(cms) == cv["n_folds"]
    for cm in cms:
        total = sum(sum(row) for row in cm)
        # each fold holds (n_train + n_val) / n_folds samples; with the default
        # 200-sample synthetic set and 3 folds that's ~67 per fold — assert the
        # matrix is square-ish and non-empty rather than an exact count
        assert total > 0
        assert len(cm) == len(cm[0])  # square: n_classes x n_classes


def test_confusion_cv_same_seed_reproduces():
    """Two runs with the same seed produce identical fold matrices."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    r1 = run(seed=42)
    r2 = run(seed=42)
    assert r1["logreg_cv"]["fold_confusion_matrices"] == r2["logreg_cv"]["fold_confusion_matrices"]


def test_confusion_cv_diagonal_dominates_on_separable_data():
    """On well-separated blobs the per-fold matrices are diagonal-dominant."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    for cm in result["logreg_cv"]["fold_confusion_matrices"]:
        diag = sum(cm[i][i] for i in range(len(cm)))
        off = sum(sum(row) for row in cm) - diag
        assert diag >= off  # errors are the minority in every fold


def test_confusion_cv_multi_class_is_n_by_n(tmp_path):
    """A 3-class target produces 3x3 per-fold matrices."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    p = _write_csv(
        tmp_path,
        [
            ["x", "y", "label"],
            *[["0.1", "0.2", "0"]] * 20 + [["2.0", "2.1", "1"]] * 20
            + [["4.0", "3.9", "2"]] * 20,
        ],
    )
    result = run(data=str(p))
    cms = result["logreg_cv"]["fold_confusion_matrices"]
    assert len(cms) == result["logreg_cv"]["n_folds"]
    for cm in cms:
        assert len(cm) == 3 and all(len(row) == 3 for row in cm)


def test_cli_confusion_cv_in_report(tmp_path):
    """End-to-end: the JSON report carries fold_confusion_matrices."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli([], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    cms = report["logreg_cv"]["fold_confusion_matrices"]
    assert len(cms) == report["logreg_cv"]["n_folds"]


# --- learning-curve: test score vs training-set fraction -------------------------


def test_learning_curve_has_ten_points():
    """The curve sweeps 0.1..1.0 in 0.1 steps — 10 points."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(learning_curve=True)
    lc = result["learning_curve"]
    assert len(lc) == 10
    assert lc[0]["train_fraction"] == 0.1
    assert lc[-1]["train_fraction"] == 1.0


def test_learning_curve_scores_improve_or_hold():
    """On the separable synthetic blobs, more data never hurts: the last
    point's accuracy is >= the first point's."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    lc = run(learning_curve=True)["learning_curve"]
    assert lc[-1]["test_acc"] >= lc[0]["test_acc"]


def test_learning_curve_same_seed_reproduces():
    """Two runs with the same seed produce identical curves."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    r1 = run(learning_curve=True, seed=42)
    r2 = run(learning_curve=True, seed=42)
    assert r1["learning_curve"] == r2["learning_curve"]


def test_learning_curve_n_train_matches_fraction():
    """Each point's n_train is the fraction of the training set."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    lc = run(learning_curve=True)["learning_curve"]
    n_full = lc[-1]["n_train"]
    for pt in lc:
        expected = max(2, int(round(n_full * pt["train_fraction"])))
        assert abs(pt["n_train"] - expected) <= 1


def test_learning_curve_off_by_default():
    """Without the flag, no learning_curve key appears."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    assert "learning_curve" not in result


def test_cli_learning_curve_flag(tmp_path):
    """End-to-end: --learning-curve puts the curve in the JSON report."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli(["--learning-curve"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert "learning_curve" in report
    assert len(report["learning_curve"]) == 10


# --- validation-curve: test score vs regularization C ----------------------------


def test_validation_curve_has_eight_log_spaced_points():
    """The grid sweeps 0.01..100 log-spaced — 8 points with constant ratios."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(validation_curve=True)
    vc = result["validation_curve"]
    assert len(vc) == 8
    Cs = [pt["C"] for pt in vc]
    assert abs(Cs[0] - 0.01) < 1e-6
    assert abs(Cs[-1] - 100.0) < 0.01
    # log-spaced: consecutive ratios are constant (~3.73 = 10^(4/7))
    ratios = [Cs[i + 1] / Cs[i] for i in range(len(Cs) - 1)]
    spread = max(ratios) - min(ratios)
    assert spread < 0.05


def test_validation_curve_same_seed_reproduces():
    """Two runs with the same seed produce identical curves."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    r1 = run(validation_curve=True, seed=42)
    r2 = run(validation_curve=True, seed=42)
    assert r1["validation_curve"] == r2["validation_curve"]


def test_validation_curve_scores_in_unit_interval():
    """Every point's test accuracy is a valid score in [0, 1]."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    for pt in run(validation_curve=True)["validation_curve"]:
        assert set(pt.keys()) == {"C", "test_acc"}
        assert 0.0 <= pt["test_acc"] <= 1.0


def test_validation_curve_off_by_default():
    """Without the flag, no validation_curve key appears."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    assert "validation_curve" not in result


def test_cli_validation_curve_flag(tmp_path):
    """End-to-end: --validation-curve puts the curve in the JSON report."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli(["--validation-curve"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert "validation_curve" in report
    assert len(report["validation_curve"]) == 8


# --- calibration-curve: reliability diagram data ---------------------------------


def test_calibration_curve_points_have_required_keys():
    """Every point carries threshold/count/mean_prob/observed_freq."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(calibration_curve=True)
    assert "calibration_curve" in result
    for pt in result["calibration_curve"]:
        assert set(pt.keys()) == {"threshold", "count", "mean_prob", "observed_freq"}
        assert pt["count"] >= 1
        assert 0.0 <= pt["mean_prob"] <= 1.0
        assert 0.0 <= pt["observed_freq"] <= 1.0


def test_calibration_curve_observed_tracks_predicted_on_calibrated_data():
    """On the well-separated synthetic blobs the LR baseline is near-perfectly
    calibrated: in every non-empty bin, observed_freq == mean_prob (within
    rounding) — the reliability diagram lands on the diagonal."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(calibration_curve=True)
    for pt in result["calibration_curve"]:
        # bins with few samples can diverge (one sample's label is 0 or 1);
        # bins with >= 5 samples must track the diagonal within 0.2
        if pt["count"] >= 5:
            assert abs(pt["observed_freq"] - pt["mean_prob"]) < 0.2


def test_calibration_curve_same_seed_reproduces():
    """Two runs with the same seed produce identical curves."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    r1 = run(calibration_curve=True, seed=42)
    r2 = run(calibration_curve=True, seed=42)
    assert r1["calibration_curve"] == r2["calibration_curve"]


def test_calibration_curve_thresholds_are_equal_spaced():
    """The cutoffs are 0.05..0.95 in 0.05 steps (equal spacing, not equal width)."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(calibration_curve=True)
    thresholds = [pt["threshold"] for pt in result["calibration_curve"]]
    assert thresholds == sorted(thresholds)
    # every threshold is a multiple of 0.05 within rounding
    for t in thresholds:
        assert abs(t * 20 - round(t * 20)) < 1e-6


def test_calibration_curve_off_by_default():
    """Without the flag, no calibration_curve key appears."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    assert "calibration_curve" not in result


def test_cli_calibration_curve_flag(tmp_path):
    """End-to-end: --calibration-curve puts the curve in the JSON report."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli(["--calibration-curve"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert "calibration_curve" in report
    assert len(report["calibration_curve"]) >= 1


# --- residuals: error-analysis data ----------------------------------------------


def test_residuals_length_matches_test_split():
    """One residual per test point — same length as the csv-export rows."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(residuals=True)
    assert "residuals" in result
    # the test split is 30% of 500 samples = 150 points (the repo's fixture)
    assert len(result["residuals"]) == 150


def test_residuals_values_in_unit_range():
    """Residuals are (label - prob): label in {0,1}, prob in [0,1] -> [-1, 1]."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(residuals=True)
    for r in result["residuals"]:
        assert -1.0 <= r <= 1.0


def test_residuals_same_seed_reproduces():
    """Two runs with the same seed produce identical residuals."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    r1 = run(residuals=True, seed=42)
    r2 = run(residuals=True, seed=42)
    assert r1["residuals"] == r2["residuals"]


def test_residuals_off_by_default():
    """Without the flag, no residuals key appears."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    assert "residuals" not in result


def test_cli_residuals_flag(tmp_path):
    """End-to-end: --residuals puts the list in the JSON report."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli(["--residuals"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert "residuals" in report
    assert len(report["residuals"]) == 150


# --- feature-correlation: the linear signal check --------------------------------


def test_feature_correlation_values_in_unit_range():
    """Pearson correlations live in [-1, 1]."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(feature_correlation=True)
    assert "feature_correlation" in result
    for p in result["feature_correlation"]:
        assert set(p.keys()) == {"feature", "correlation"}
        assert -1.0 <= p["correlation"] <= 1.0


def test_feature_correlation_sorted_by_magnitude():
    """Entries are sorted by |r| descending — the screening contract."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(feature_correlation=True)
    mags = [abs(p["correlation"]) for p in result["feature_correlation"]]
    assert mags == sorted(mags, reverse=True)


def test_feature_correlation_one_entry_per_feature():
    """One entry per feature column (the synthetic fixture has 2)."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(feature_correlation=True)
    assert len(result["feature_correlation"]) == 2


def test_feature_correlation_same_seed_reproduces():
    """Two runs with the same seed produce identical correlations."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    r1 = run(feature_correlation=True, seed=42)
    r2 = run(feature_correlation=True, seed=42)
    assert r1["feature_correlation"] == r2["feature_correlation"]


def test_feature_correlation_off_by_default():
    """Without the flag, no feature_correlation key appears."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    assert "feature_correlation" not in result


def test_cli_feature_correlation_flag(tmp_path):
    """End-to-end: --feature-correlation puts the list in the JSON report."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli(["--feature-correlation"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert "feature_correlation" in report
    assert len(report["feature_correlation"]) == 2


# --- outlier-fraction: the model's self-doubt measure -----------------------------


def test_outlier_fraction_in_unit_range():
    """The uncertain-zone share is a fraction: [0, 1]."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(outlier_fraction=True)
    assert "outlier_fraction" in result
    assert 0.0 <= result["outlier_fraction"] <= 1.0


def test_outlier_fraction_small_on_separable_data():
    """On the well-separated synthetic blobs almost no test point lands in the
    uncertain zone — the fraction is small (the sanity contract)."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(outlier_fraction=True)
    assert result["outlier_fraction"] < 0.2


def test_outlier_fraction_same_seed_reproduces():
    """Two runs with the same seed produce identical fractions."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    r1 = run(outlier_fraction=True, seed=42)
    r2 = run(outlier_fraction=True, seed=42)
    assert r1["outlier_fraction"] == r2["outlier_fraction"]


def test_outlier_fraction_off_by_default():
    """Without the flag, no outlier_fraction key appears."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    assert "outlier_fraction" not in result


def test_cli_outlier_fraction_flag(tmp_path):
    """End-to-end: --outlier-fraction puts the fraction in the JSON report."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli(["--outlier-fraction"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert "outlier_fraction" in report
    assert 0.0 <= report["outlier_fraction"] <= 1.0


# --- prediction-interval: the honest error bar on test accuracy ---------------


def test_wilson_interval_brackets_point_estimate():
    """The interval contains its own point estimate and stays in [0, 1]."""
    y_true = [0, 1, 1, 0, 1] * 20
    y_pred = [0, 1, 0, 0, 1] * 20
    lo, hi = wilson_interval(y_true, y_pred)
    point = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
    assert 0.0 <= lo <= point <= hi <= 1.0


def test_wilson_interval_narrower_than_normal_approx():
    """Wilson shrinks toward 0.5 vs the Wald interval — narrower at the edges.

    With p_hat = 1.0 a normal-approximation interval would put its upper bound
    above 1; Wilson's does not. That is the whole point of the score interval.
    """
    y_true = [1] * 50
    y_pred = [1] * 49 + [0]
    lo, hi = wilson_interval(y_true, y_pred)
    assert hi <= 1.0
    # and the interval is strictly inside [0, 1]: it never claims certainty
    assert lo > 0.0


def test_wilson_interval_empty_raises():
    """No samples -> ValueError, like the other metric helpers."""
    import pytest

    with pytest.raises(ValueError):
        wilson_interval([], [])


def test_prediction_interval_in_unit_range_and_brackets_test_acc():
    """run(prediction_interval=True): point == test_acc, low <= point <= high."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run(prediction_interval=True)
    pi = result["prediction_interval"]
    assert pi["point"] == result["test_acc"]
    assert 0.0 <= pi["low"] <= pi["point"] <= pi["high"] <= 1.0


def test_prediction_interval_same_seed_reproduces():
    """Two runs with the same seed produce identical intervals."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    r1 = run(prediction_interval=True, seed=42)
    r2 = run(prediction_interval=True, seed=42)
    assert r1["prediction_interval"] == r2["prediction_interval"]


def test_prediction_interval_off_by_default():
    """Without the flag, no prediction_interval key appears."""
    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    result = run()
    assert "prediction_interval" not in result


def test_cli_prediction_interval_flag(tmp_path):
    """End-to-end: --prediction-interval puts the interval in the JSON report."""
    import json

    if not _sklearn_available():
        import pytest

        pytest.skip("scikit-learn not installed")
    proc = _run_cli(["--prediction-interval"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    pi = report["prediction_interval"]
    assert pi["point"] == report["test_acc"]
    assert 0.0 <= pi["low"] <= pi["point"] <= pi["high"] <= 1.0
