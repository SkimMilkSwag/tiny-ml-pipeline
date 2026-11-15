"""Data loading: bring a real CSV into the pipeline as (X, y, feature_names)."""
import csv
from pathlib import Path

import numpy as np


def load_csv(path, target="label"):
    """Load a CSV file as a classification dataset (binary or multi-class).

    The ``target`` column becomes ``y``; every other column is treated as a
    numeric feature. Values are coerced to floats (empty cells become NaN so
    a caller can decide what to do with them) and the result is returned as
    ``(X, y, feature_names)`` where ``feature_names`` preserves the CSV's
    original column order.

    Labels may be any non-negative integer — 0/1 for binary classification,
    0/1/2 (or more) for multi-class. A label cell that is not a whole number
    (e.g. ``"1.5"`` or ``"a"``) raises ValueError: a half-integer class has no
    meaning downstream and a silent float coercion would train on garbage.
    Raises ValueError if the file has no usable rows or if ``target`` is not
    one of its columns, so a typo in ``--target`` fails loudly rather than
    silently training on the wrong label.
    """
    p = Path(path)
    with p.open(newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            raise ValueError(f"CSV file {p} has no header row")
        if target not in header:
            raise ValueError(
                f"target column {target!r} not in header {header}"
            )
        target_idx = header.index(target)
        feat_idx = [i for i in range(len(header)) if i != target_idx]
        rows = [row for row in reader if any(cell.strip() for cell in row)]
        if not rows:
            raise ValueError(f"CSV file {p} has no data rows")

    def _cells(row):
        return [
            float(row[i]) if row[i].strip() != "" else np.nan for i in feat_idx
        ]

    X = np.array([_cells(row) for row in rows], dtype=float)
    y_list: list[int] = []
    for row in rows:
        raw = row[target_idx].strip()
        label = int(float(raw))
        # reject "1.5", "-2", and non-numeric cells: a class id must be a
        # non-negative whole number, and the int(float(...)) coercion above
        # would otherwise round or crash in ways that hide the typo
        if float(raw) != label or label < 0:
            raise ValueError(
                f"label value {raw!r} is not a non-negative integer "
                "(expected e.g. 0, 1, 2 for multi-class)"
            )
        y_list.append(label)
    y = np.array(y_list, dtype=int)
    feature_names = tuple(header[i] for i in feat_idx)
    return X, y, feature_names
