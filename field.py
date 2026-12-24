"""Test whether pooling field-level matches preserves rare exact matches."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold


def rank_fields(ref, query, labels):
    # Avoid matching a short product name against a much longer legal notice.
    blocks = []
    for a, b in zip(
        zip(*(s.split(" ␞ ") for s in ref)), zip(*(s.split(" ␞ ") for s in query))
    ):
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=16000)
        z = v.fit_transform(a)
        blocks.append((v.transform(b) @ z.T).toarray())
    sims = np.stack(blocks)

    def vote(s):
        # Use the same number of neighbors per class.
        return np.stack(
            [np.sort(s[:, labels == i], axis=1)[:, -4:].mean(1) for i in (0, 1)], axis=1
        )

    votes = np.stack([vote(s) for s in sims])
    deltas = votes[:, :, 1] - votes[:, :, 0]
    avg = vote(sims.mean(0))
    return np.c_[deltas.min(0), deltas.max(0), avg[:, 1] - avg[:, 0], avg.max(1)]


def encode(docs, x, labels):
    from bench import standard

    n = len(labels)
    votes = np.zeros((len(docs), 4))
    for support, held in KFold(5, shuffle=True, random_state=71).split(labels):
        votes[held] = rank_fields(docs[support], docs[held], labels[support])
    votes[n:] = rank_fields(docs[:n], docs[n:], labels)
    return {"hybrid": np.c_[standard(docs, n)[:, :4], votes]}
