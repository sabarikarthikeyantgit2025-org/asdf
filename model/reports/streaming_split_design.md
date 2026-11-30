# NeuroShield Deterministic Streaming Split Design

**Status:** DESIGN ONLY — NOT EXECUTED

## Dataset partition plan

| Dataset | Training | Validation | Test |
|---|---:|---:|---:|
| CICIDS2017 | 70% | 15% | 15% |
| CICIDS2018 | 70% | 15% | 15% |
| CICIoT2023 | 70% | 15% | 15% |
| UNSW-NB15 | 85% of provided training set | 15% of provided training set | Original provided test set |

## Assignment method

Use a deterministic hash based on dataset ID, normalized relative source-file path,
and zero-based row ordinal. Assignment must be independent of batch boundaries.
The three CIC datasets use buckets [0,.70), [.70,.85), and [.85,1.00).
UNSW-NB15 reserves [.00,.15) of its original training partition for validation
and uses [.15,1.00) for training. Its provided test partition remains untouched.

## Streaming constraints

- Maximum batch size: 50,000 rows.
- Never load a complete dataset into memory.
- Do not materialize split files at this design stage.
- Keep original Parquet files read-only.
- Audit class distribution and class coverage in each partition.
- Verify counts, disjointness, reproducibility, and source integrity.

## Preprocessing constraints

- Fit missing-value medians on the training partition only.
- Replace infinities with missing values before imputation.
- Fit RobustScaler on the training partition only.
- Fit categorical vocabularies on training data only.
- Preserve existing fixed feature ordering.
- Never use test data for fitting or model selection.

## Important limitations

Hash assignment is approximate rather than exact and is not inherently stratified.
Class distribution and rare-class coverage must pass a separate audit before training
can be considered. No artificial temporal sequences are permitted.

## Safety status

- Training enabled: FALSE
- Training authorized: FALSE
- Parquet rows read: NO
- Split files created: NO
- Training samples created: NO
- Source data modified: NO
