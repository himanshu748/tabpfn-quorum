"""Audit predictions without loading a model or downloading benchmark files."""

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score


def score(d):
    keys = list(d.columns[4:])
    assert keys[:2] == ["drop", "svd"] and len(keys) == 5
    assert not d.duplicated(["table", "row"]).any()
    assert d[keys].ge(0).all().all() and d[keys].le(1).all().all()
    assert d.table.nunique() == 3 and set(d.fold) == {0, 1, 2} and len(d) == 2160
    results = []
    for (table, fold), group in d.groupby(["table", "fold"]):
        assert len(group) == 240 and set(group.label) == {0, 1}
        y = group.label.to_numpy()
        a = group[keys].to_numpy()
        auc = [roc_auc_score(y, p) for p in a.T]
        brier = ((a - y[:, None]) ** 2).mean(axis=0)
        results.append(
            dict(
                table=table,
                fold=fold,
                **dict(zip(keys, auc)),
                gain=auc[-1] - auc[0],
                vs_svd=auc[-1] - auc[1],
                drop_brier=brier[0],
                full_brier=brier[-1],
            )
        )
    return pd.DataFrame(results)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("predictions.csv")
    summary = score(pd.read_csv(path))
    print(summary.round(5).to_string(index=False))
    print(summary.drop(columns="fold").groupby("table").mean().round(5).to_string())
    print("Macro means", summary.mean(numeric_only=True).round(5))
