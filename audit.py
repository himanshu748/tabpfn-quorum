"""Paired uncertainty for test rows, conditional on fixed trained models."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from report import score


def interval(frame, reps=1000):
    rng = np.random.default_rng(179)
    changes = []
    for _, g in frame.groupby(["table", "fold"]):
        y = g.label.to_numpy()
        pos, neg = [np.flatnonzero(y == c) for c in (1, 0)]
        ix = np.column_stack([rng.choice(s, size=(reps, len(s))) for s in (pos, neg)])
        a = len(pos)

        def auc(values, ix=ix, a=a, neg=neg):
            ranks = rankdata(values[ix], axis=1)
            return (ranks[:, :a].sum(1) - a * (a + 1) / 2) / (a * len(neg))

        changes.append(auc(g.iloc[:, -1].to_numpy()) - auc(g["drop"].to_numpy()))
    return np.quantile(np.mean(changes, axis=0), [0.025, 0.975])


if __name__ == "__main__":
    frame = pd.read_csv("predictions.csv")
    score(frame)
    print("95% paired stratified bootstrap interval for macro AUC difference")
    for name, subset in frame.groupby("table"):
        print(name, interval(subset))
    print("Macro", interval(frame))
