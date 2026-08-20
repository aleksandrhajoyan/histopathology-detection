# Data

## Location

The Kaggle competition data is kept unmodified at the repository root:

```
train/                  # training .tif patches (96x96 RGB)
test/                   # test .tif patches
train_labels.csv        # id,label
sample_submission.csv   # id,label
```

This folder holds derived artifacts only (fold splits, cached statistics, subsets).
Nothing here is committed to git.

## Rules

- Never modify, move, or rename the original competition files.
- Write derived files to `data/` or `outputs/`, never back into `train/` or `test/`.
