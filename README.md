# Quorum

**Can a short name survive a long document?** Imagine a product name beside a long agreement. Joining them lets boilerplate dominate. Search each field on its own instead.

[Watch the silent walkthrough and inspect individual predictions](https://himanshu748.github.io/tabpfn-workshop/tabpfn-quorum/) · [Direct MP4](https://himanshu748.github.io/tabpfn-workshop/tabpfn-quorum/film.mp4) · [Fold scores](scores.csv) · [Held-out probabilities](predictions.csv)

## Results on three STRABLE tables

TabPFN v1 on CPU gained **+0.0403 mean ROC-AUC** over dropping the document columns. The last model column is the proposed representation. Higher ROC-AUC means better ranking. Each cell averages three folds with equal weight.

| Table | Drop text | SVD 8 | Nearest | Multi-scale | Field hybrid | Change vs drop |
|---|---:|---:|---:|---:|---:|---:|
| cohort-default-rate | 0.7793 | 0.7905 | 0.7536 | 0.7636 | 0.7960 | +0.0166 |
| prepaid-financial-product | 0.8347 | 0.9281 | 0.8957 | 0.9040 | 0.9418 | +0.1072 |
| rasnf_notification_list | 0.7492 | 0.7739 | 0.7515 | 0.7596 | 0.7462 | -0.0030 |
| Macro | 0.7877 | 0.8308 | 0.8002 | 0.8090 | 0.8280 | +0.0403 |

Prepaid products gained most. Field separation and topic features together beat eight SVD axes there on all three folds. The hybrid lost to SVD on every product-alert fold. Those records may depend on the larger vocabulary. The hybrid was developed after inspecting the first comparison on these same folds. Its numbers are exploratory and need a fresh evaluation. The design changes pooling and topic count together, so it cannot isolate the effect of pooling.

Brier score moved from 0.1285 to 0.1102 on average, where lower is better. The paired 95% bootstrap interval for the macro AUC change is [+0.0226, +0.0568]. We resample test rows 1,000 times within each fold and class, keeping each pair of predictions together. This describes test-row uncertainty conditional on these fits. It omits model refitting, overlapping training samples, related entities, table selection and any design iteration.

## How it works

The first experiment matched whole records with character 3–5 gram TF-IDF. It kept class similarity differences and peak support at ranks 1, 5 and 20, plus two contrasts across scales. Nearest keeps just the first pair. A short field can disappear in a long document, so the exploratory hybrid in field.py searches each field separately. It measures mean similarity of the best four records per class. Two extrema of the field margins, the margin and peak of the pooled similarity vote, and four word SVD axes fill eight slots. Query rows are never in the retrieval index. Training votes use five shuffled cross-fitting blocks. The unsupervised SVD fits all context documents.

All model arms use the same TabPFNClassifier with three ensemble configurations and seed 17. Drop keeps declared structured columns. SVD 8 adds eight truncated SVD axes from training word TF-IDF. TabPFN produces every probability in the comparison. The public v1 checkpoint keeps inference local. These are not TabPFN-4 results.

## Input contract

[STRABLE source](https://huggingface.co/datasets/inria-soda/STRABLE-benchmark/tree/335c0a77595d4a9ddd86f46dc9c3b414f63a09a8) · [Official fold files](https://github.com/soda-inria/strable/tree/main/strable/data/folds) · [Exact public URLs and SHA-256 checksums](sources.json)

### cohort-default-rate

- Target `Average or Greater than 30` with positive class `1`
- Structured fields retained in every arm — State, Prog Length, School Type, Region
- Document fields added in text arms — Name

### prepaid-financial-product

- Target `current_status` with positive class `Withdrawn`
- Structured fields retained in every arm — prepaid_product_type, program_manager_exists, agreement_effective_date, created_date
- Document fields added in text arms — issuer_name, product_name, program_manager, other_relevant_parties

### rasnf_notification_list

- Target `num_countries_affected` with positive class `One country`
- Structured fields retained in every arm — Type of alert, Type, Alert submitted by, Country of origin, Counterfeit, Risk type, Category, OECD Portal category
- Document fields added in text arms — Product, Name, Description, Brand, Risk

All remaining fields are excluded, including IDs and any undeclared columns. The selected schemas in [bench.py](bench.py) define a controlled comparison. Categories are ordinal-encoded on the context with unseen values mapped to −1. Numeric and date gaps use context medians. Missing texts become empty strings. The positive label is last in sorted order.

For each official outer fold 0–2, we sample 480 training rows and 240 test rows without replacement from their respective partitions using NumPy seed 31415 plus fold. The 2,160 held-out records per project are unique within table. Row indices are zero-based positions in the pinned Parquet files. This is a CPU subset experiment, not a full STRABLE leaderboard run. Repeated names and templates can occur on both sides. The evaluation measures retrospective classification only.

## Reproduce on Linux with Python 3.12

Use a clean environment with curl. No account, service API, GPU or API key is needed. The first model run downloads public data, official folds and a roughly 99 MiB checkpoint into `data/` and validates their digests before use.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest -v test_run
python report.py
python audit.py
python smoke.py
python bench.py
python report.py replay.csv
```

The first three checks work offline after installation. Tests check row isolation, label leakage into a row's own encoding and score consistency. The smoke run compares one full split against archived probabilities. The complete run writes `replay.csv` separately. Small floating-point differences are possible across processors. Start with [the encoder](quorum.py) and use [the evidence viewer](index.html) beside the MP4 or open the hosted version above.

## Credits and scope

Himanshu Kumar · Advent of TabPFN-4 · Door 24. Developed with AI coding assistance. The projects share a controlled evaluation harness and use different encoders and dataset panels. Original code and demo materials are under [Apache 2.0](LICENSE). Third-party datasets, [TabPFN](https://github.com/PriorLabs/TabPFN/tree/v1.0.0), checkpoint and dependencies retain their own terms. Raw documents and model weights are not redistributed.
