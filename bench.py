"""Fixed CPU track. Every transform is fit without the outer held-out rows."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OrdinalEncoder
from tabpfn import TabPFNClassifier

# Each schema declares structured, numeric, date, and document columns.
SCHEMA = {
    "cohort-default-rate": (
        ["State", "Prog Length", "School Type", "Region"],
        [],
        [],
        ["Name"],
    ),
    "prepaid-financial-product": (
        ["prepaid_product_type", "program_manager_exists"],
        [],
        ["agreement_effective_date", "created_date"],
        ["issuer_name", "product_name", "program_manager", "other_relevant_parties"],
    ),
    "rasnf_notification_list": (
        [
            "Type of alert",
            "Type",
            "Alert submitted by",
            "Country of origin",
            "Counterfeit",
            "Risk type",
            "Category",
            "OECD Portal category",
        ],
        [],
        [],
        ["Product", "Name", "Description", "Brand", "Risk"],
    ),
}


def sample(table, fold, root=Path("data")):
    target = json.loads((root / (table + ".config.json")).read_text())["target_name"]
    d = pd.read_parquet(root / (table + ".data.parquet"))
    y = np.unique(d.pop(target), return_inverse=True)[1]
    outer = pd.read_parquet(root / (table + ".fold"))["outer_fold"].to_numpy()
    assert len(d) == len(outer) and set(outer) == {0, 1, 2}
    rng = np.random.default_rng(31415 + fold)
    train = rng.choice(np.flatnonzero(outer != fold), 480, replace=False)
    test = rng.choice(np.flatnonzero(outer == fold), 240, replace=False)
    assert not np.intersect1d(train, test).size
    idx = np.r_[train, test]
    cat, num, dates, fields = SCHEMA[table]
    sub = d.iloc[idx]
    cats = sub[cat].astype("string").fillna("<na>").to_numpy(dtype=str)
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    x = encoder.fit(cats[:480]).transform(cats)
    for key in num + dates:
        if key in dates:
            date = pd.to_datetime(sub[key].astype(str), format="mixed", errors="coerce")
            v = (date - pd.Timestamp("1970-01-01")).dt.days
        else:
            v = pd.to_numeric(sub[key], errors="coerce")
        x = np.column_stack([x, v.fillna(v.iloc[:480].median()).astype(float)])
    docs = sub[fields].fillna("").astype(str).agg(" ␞ ".join, axis=1).to_numpy()
    return x, docs, y[idx], idx


def standard(docs, n):
    vocab = TfidfVectorizer(min_df=2, sublinear_tf=True)
    a = vocab.fit_transform(docs[:n])
    svd = TruncatedSVD(n_components=8, random_state=17).fit(a)
    return svd.transform(vocab.transform(docs))


def predict(x, labels):
    assert np.isfinite(x).all() and x.shape[1] <= 100
    model = TabPFNClassifier(
        base_path=Path("data").resolve(),
        device="cpu",
        N_ensemble_configurations=3,
        seed=17,
    )
    model.fit(x[: len(labels)], labels)
    return model.predict_proba(x[len(labels) :])[:, 1]


def run(table, fold, arms, root=Path("data")):
    x, docs, y, idx = sample(table, fold, root)
    n = 480
    routes = {}
    if "drop" in arms:
        routes["drop"] = x
        routes["svd"] = np.c_[x, standard(docs, n)]
    for arm in set(arms) - {"drop"}:
        import importlib

        module = importlib.import_module(arm)
        for name, a in module.encode(docs, x, y[:n]).items():
            routes[arm + "_" + name] = np.c_[x, a]
        from field import encode as hybrid

        routes["field_hybrid"] = np.c_[x, hybrid(docs, x, y[:n])["hybrid"]]
    pred = pd.DataFrame({"row": idx[n:], "label": y[n:]})
    for name, features in routes.items():
        p = predict(features, y[:n])
        pred[name] = p
        print(
            table,
            fold,
            name,
            features.shape[1],
            round(roc_auc_score(y[n:], p), 4),
            flush=True,
        )
    return pred


if __name__ == "__main__":
    from fetch import prepare

    prepare()
    runs = []
    for t in SCHEMA:
        for k in range(3):
            frame = run(t, k, ["drop", "quorum"])
            frame.insert(0, "fold", k)
            frame.insert(0, "table", t)
            runs.append(frame)
    pd.concat(runs, ignore_index=True).to_csv("replay.csv", index=False)
