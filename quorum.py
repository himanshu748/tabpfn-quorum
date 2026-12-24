"""Quorum. Compress a neighborhood into class support at multiple scales."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold


def ballot(ref, query, labels):
    # Character shingles retain word fragments, including truncated names.
    v = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=24000,
        sublinear_tf=True,
    )
    library = v.fit_transform(ref)
    similarity = (v.transform(query) @ library.T).toarray()

    # Compare like ranks on each side instead of counting the majority.
    def side(c):
        s = np.sort(similarity[:, labels == c], axis=1)[:, ::-1]
        return np.stack([s[:, 0], s[:, :5].mean(1), s[:, :20].mean(1)], axis=1)

    no, yes = side(0), side(1)
    margin = yes - no
    peak = np.maximum(no, yes)
    return np.c_[margin, peak, margin[:, 0] - margin[:, 2], peak[:, 0] - peak[:, 2]]


def encode(docs, x, labels):
    docs = np.array([s.replace(" ␞ ", " | ") for s in docs])
    n = len(labels)
    features = np.empty((len(docs), 8))
    for support, held in KFold(5, shuffle=True, random_state=71).split(labels):
        features[held] = ballot(docs[support], docs[held], labels[support])
    features[n:] = ballot(docs[:n], docs[n:], labels)
    return {"nearest": features[:, [0, 3]], "full": features}
