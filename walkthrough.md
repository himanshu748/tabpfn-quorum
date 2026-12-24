# Quorum · silent video transcript

### 0:00 · Can a short name survive a long document?

0.7877   →   0.8280 · Himanshu Kumar    /    Advent of TabPFN-4    /    Door 24

This is a local TabPFN v1 experiment. The same rows appear on both sides of every comparison. Follow the wins and the failures.

### 0:15 · Compare like fields

Name to name   /   Terms to terms · The structured columns stay in every model.

Imagine a product name beside a long agreement. Joining them lets boilerplate dominate. Search each field on its own instead.

### 0:30 · Four votes plus four topics

4 retrieval statistics   +   4 SVD axes · Exploratory hybrid after an initial whole-record comparison.

Compare the four closest matches per class using character TF-IDF. Keep the strongest shifts in either direction and two pooled signals.

### 0:45 · Hold the test rows apart

480 train    ·    240 test · Each comparison covers 2,160 held-out predictions across nine splits.

Sample without replacement inside the official fold boundaries. Fit encoders on the training side. TabPFN predicts probabilities for the other side.

### 1:00 · School cohorts

Drop text 0.7793 · SVD 8 0.7905 · Nearest 0.7536 · Multi-scale 0.7636 · Field hybrid 0.7960

Adding text changed AUC by +0.0166 versus dropping it and +0.0055 versus SVD. It beat the drop baseline in 2 of three folds.

### 1:15 · Prepaid products

Drop text 0.8347 · SVD 8 0.9281 · Nearest 0.8957 · Multi-scale 0.9040 · Field hybrid 0.9418

Adding text changed AUC by +0.1072 versus dropping it and +0.0138 versus SVD. It beat the drop baseline in 3 of three folds.

### 1:30 · Product alerts

Drop text 0.7492 · SVD 8 0.7739 · Nearest 0.7515 · Multi-scale 0.7596 · Field hybrid 0.7462

Adding text changed AUC by -0.0030 versus dropping it and -0.0276 versus SVD. It beat the drop baseline in 2 of three folds.

### 1:45 · What did the extra features buy?

Drop text 0.7877 · SVD 8 0.8308 · Nearest 0.8002 · Multi-scale 0.8090 · Field hybrid 0.8280

Retrieval alone helped. Field votes plus topics helped more overall. SVD still led the macro average by a small margin.

### 2:00 · One prediction that got worse

0.289   →   0.993 · Predicted probability of class 1    /    Drop text to proposed model

This is the largest increase in squared error. The true label is 0. Inspect this row and every other prediction in the viewer below the film.

### 2:15 · What to carry forward

+0.0403    [+0.0226, +0.0568] · Conditional on these fits and test samples. Training variability is excluded.

The strongest case is prepaid products. For product alerts, eight SVD axes worked better than splitting the budget. Run report.py for the scores and bench.py for fresh CPU inference.
