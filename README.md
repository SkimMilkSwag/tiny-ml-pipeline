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

# train on your own data instead of the synthetic blobs:
python -m pipeline.train --data path/to/data.csv

# report F1 or ROC-AUC for every model instead of accuracy:
python -m pipeline.train --metric f1      # hard-prediction metric
python -m pipeline.train --metric roc_auc # threshold-free ranking score

# run() persists the grid-search winner to best_model.pkl; predict against it
# without retraining (same data source, same split protocol):
python -m pipeline.train --predict best_model.pkl
```

`--data` expects a CSV with numeric feature columns plus a `label` column of
`0`/`1` values. The feature names flow through into the importance report, so
you get a ranked list for your own dataset.

`--metric` (default `accuracy`) switches the per-model evaluation to `f1` or
`roc_auc`. Accuracy and F1 score hard 0/1 predictions; ROC-AUC scores the model's
continuous output (probability of the positive class), so it does not depend on
the 0.5 decision threshold. Each non-default metric adds a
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
