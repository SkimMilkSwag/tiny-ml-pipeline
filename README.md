# tiny-ml-pipeline

A deliberately small but *complete* machine-learning pipeline: synthetic data
generation, feature standardization, train/test split, model fitting
(LogisticRegression + RandomForestClassifier), and evaluation. The point is the shape
of a real pipeline — not the models — so it's easy to extend with your own
data and learner.

## Install

```bash
pip install -e .
```

## Run

```bash
python -m pipeline.train
# stderr: the test-split confusion matrix for the logistic-regression baseline
# stdout: {"train_acc": 1.0, "test_acc": 1.0, ..., "confusion_matrix": [[a, b], [c, d]]}
# binary runs also report logreg_precision / logreg_recall / logreg_specificity
# at the 0.5 cutoff — the diagnostics behind the F1 number (which error type
# dominates: over-prediction shows as low precision, under-prediction as low
# recall, over-conservatism as low specificity)

# dump the LR baseline's test-split predictions as .npz for numpy consumers:
python -m pipeline.train --npz-export preds.npz
# keys: true_label, predicted_label, prob_positive (same rows/order as --csv-export)

# decompose the Brier score into reliability bins (calibration curve data):
python -m pipeline.train --calibration-bins 5
# results['calibration_bins']: per-bin lo/hi/count/mean_prob/observed_freq/brier_part

# threshold-free generalization estimate: the LR baseline's ROC AUC under
# stratified CV lives in results['logreg_cv'] as fold_aucs / mean_auc — it
# reads the continuous score, so it does not move when --threshold does.
# The threshold-aware twin is fold_f1s / mean_f1: per-fold F1 on hard
# predictions, which moves with the cutoff like the headline f1 score

# precision-recall trade-off curve: results['pr_curve'] sweeps the LR
# baseline's decision cutoff 0.05..0.95 and records (threshold, precision,
# recall) at each — the data behind a PR curve, with recall monotone
# non-increasing in the threshold

# ROC curve data: results['roc_curve'] records (FPR, TPR) at 20 cutoffs
# (0.05..1.00) — the ranking-quality twin of the PR curve; its area equals
# roc_auc_score, and TPR is monotone non-increasing in the threshold

# per-fold error-type breakdown: results['logreg_cv']['fold_confusion_matrices']
# holds one confusion matrix per CV fold — which cells carry the errors, not
# just how many (diagonal-dominant on separable data)

# learning curve: --learning-curve adds results['learning_curve'] — the LR
# baseline refit on 10%..100% of the training data (10 points), each with its
# test accuracy: the data behind a learning-curve plot, showing where more
# data stops buying accuracy

# validation curve: --validation-curve adds results['validation_curve'] — the
# LR baseline's test accuracy vs regularization C over a log-spaced grid
# (0.01..100, 8 points): the data behind a validation-curve plot, showing the
# sweet spot between over- and under-regularization

# calibration curve: --calibration-curve adds results['calibration_curve'] —
# the reliability diagram data at 10 equal-spacing cutoffs (0.05..0.95): per
# bin, mean predicted probability vs observed positive frequency. A perfectly
# calibrated model lands on the diagonal; where it doesn't is where the
# miscalibration lives (the plot-twin of --calibration-bins)

# residuals: --residuals adds results['residuals'] — the LR baseline's
# test-split residuals (true label - predicted probability), one per test
# point. Positive = under-predicted, negative = over-predicted. The list a
# notebook plots against index to find the worst-called points — the
# error-analysis twin of --csv-export

# feature correlation: --feature-correlation adds results['feature_correlation']
# — the Pearson correlation of each feature with the label (training split),
# sorted by |r| descending. The linear signal check: a feature with r ~ 0 has
# no LINEAR relationship with the label even if the trees split on it

# outlier fraction: --outlier-fraction adds results['outlier_fraction'] — the
# share of test points whose LR probability lands within 0.1 of the decision
# boundary (the uncertain zone). The model's self-doubt measure: well-
# separated problems drive it toward 0, overlapping ones push it up

# prediction interval: --prediction-interval adds results['prediction_interval']
# — the Wilson score interval (95% confidence) around the LR baseline's test
# accuracy: {point, low, high}. The honest error bar on the headline number;
# unlike a normal-approximation interval it stays sane at small samples and
# proportions near 0 or 1

# train on your own data instead of the synthetic blobs:
python -m pipeline.train --data path/to/data.csv

# report F1 or ROC-AUC for every model instead of accuracy:
python -m pipeline.train --metric f1      # hard-prediction metric
python -m pipeline.train --metric roc_auc # threshold-free ranking score
python -m pipeline.train --metric brier   # calibration: mean squared probability error
python -m pipeline.train --metric log_loss # cross-entropy: steeper penalty on confident misses
python -m pipeline.train --metric mae      # L1 calibration: linear penalty on every miss

# run() persists the grid-search winner to best_model.pkl; predict against it
# without retraining (same data source, same split protocol):
python -m pipeline.train --predict best_model.pkl

# dump the RandomForest's feature importances as CSV for spreadsheet triage:
python -m pipeline.train --export-importances imps.csv
# imps.csv: feature,importance — one row per feature, most important first
```

`--data` expects a CSV with numeric feature columns plus a `label` column of
`0`/`1` values. The feature names flow through into the importance report, so
you get a ranked list for your own dataset.

When your label column is called something else, say so with `--target` —
otherwise the loader looks for `label` and fails loudly on a missing column:

```bash
python -m pipeline.train --data iris.csv --target species
```

In the library it's `run(data="iris.csv", target="species")`. A typo'd name
raises `ValueError: target column 'species' not in header [...]` instead of
silently training on the wrong feature.

`--metric` (default `accuracy`) switches the per-model evaluation to `f1`,
`roc_auc`, `brier`, `log_loss`, or `mae`. Accuracy and F1 score hard 0/1
predictions; ROC-AUC scores the model's continuous output (probability of the
positive class), so it does not depend on the 0.5 decision threshold. Brier
scores *calibration*: the mean squared error between each sample's
positive-class probability and its label — 0 for a perfectly calibrated model,
1 for one confidently wrong on every sample. Log loss is the cross-entropy
twin: same probability reading, but it penalizes confident misses without bound
(a p=0.001 on a true positive costs ~6.9, where Brier caps at 1). MAE is the L1
twin: every miss costs linearly, so a confident wrong answer costs exactly as
much as a hesitant one — useful when outliers shouldn't dominate the average.
Unlike accuracy all three reward calibrated confidence: a model that says 0.9
and is right beats one that says 0.51 and is right. Each non-default metric adds a
`<model>_train_<metric>` / `<model>_test_<metric>` pair to the JSON report while
the legacy `*_acc` keys stay, and the chosen metric is echoed as `"metric"` in
the output. The flag applies to `--predict` mode too:

```bash
python -m pipeline.train --predict best_model.pkl --metric roc_auc
```

### Reproducibility (`--seed`)

Every RNG in a training run is controlled by one seed: the synthetic-data
generator, the train/test split shuffle, the stratified CV fold shuffles, and
the tree ensembles' own randomness. The default is `7` (the library's
historical value), so existing scripts keep producing identical reports:

```bash
python -m pipeline.train                # seed 7 — deterministic
python -m pipeline.train --seed 42      # a different sample, split, and folds
python -m pipeline.train --seed 5       # two runs with the same seed match exactly
```

Two runs with the same seed produce byte-identical JSON reports; a different
seed produces a different sample/split/fold assignment (and therefore
different scores and feature importances). `--seed` applies to `--predict`
mode too, so you can score a saved model against a specific split. In the
library: `run(seed=42)` — pass `seed=None` for a fully unseeded run when you
want a fresh sample each time.

### Moving the decision cutoff (`--threshold`)

`model.predict` cuts at probability 0.5; `--threshold` moves that cutoff. A
sample whose positive-class probability is >= the threshold predicts class 1,
everything else class 0 — so raising it trades recall for precision (fewer
false positives, more false negatives) and lowering it does the reverse:

```bash
python -m pipeline.train --threshold 0.9   # conservative: predict 1 only when confident
python -m pipeline.train --threshold 0.2   # permissive: catch nearly every positive
```

The report gains a `threshold` key and a
`logreg_test_<metric>_at_threshold` score for the LR baseline at that cutoff
(the rest of the report — CV, RF/HGB comparisons — stays on sklearn's own
predictions). It applies in `--predict` mode too:

```bash
python -m pipeline.train --predict best_model.pkl --metric f1 --threshold 0.9
```

In the library: `predict_at_threshold(model, X, threshold=0.5)`. Thresholds
outside [0, 1] are legal — `1.1` predicts class 0 for every sample, `-0.1`
predicts class 1 for every one — which makes the extreme cases useful as
sanity checks when sweeping the cutoff by hand.

## Structure

- `pipeline/features.py` — standardization + one-hot helpers
- `pipeline/load.py` — CSV loader (`load_csv`) for real datasets
- `pipeline/train.py` — data generation, splitting, fit/evaluate, and the `run()` entry point (accepts `--data path/to.csv`)

## Extending it

Swap `make_synthetic()` for your own loader, replace the model in `run()`, and
the split/standardize/evaluate scaffolding keeps working.

## Tests

```bash
python -m pytest tests/ -v
```

## License

MIT — see [LICENSE](LICENSE).
