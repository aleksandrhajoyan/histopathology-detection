# Data

## Location

The Kaggle competition data is kept unmodified at the repository root:

```
train/                  # training .tif patches (96x96 RGB)
test/                   # test .tif patches
train_labels.csv        # id,label
sample_submission.csv   # id,label
```

This folder holds derived artifacts only (splits, cached statistics, subsets). Almost
none of it is committed: the split CSVs and the EDA scan tables are regenerable and are
ignored. The two exceptions are `split_metadata.json` and `dataset_manifest.json`, which
are small provenance records — the seed and procedure behind the split, and the file
counts and hashes the raw data is checked against.

## Rules

- Never modify, move, or rename the original competition files.
- Write derived files to `data/` or `outputs/`, never back into `train/` or `test/`.
