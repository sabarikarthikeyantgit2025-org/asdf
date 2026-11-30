# NeuroShield Streaming Split Audit Design

Status: DESIGN ONLY — NOT EXECUTED

## Safety
- Training enabled: FALSE
- Training authorized: FALSE
- Parquet rows read: NO
- Split files created: NO
- Training samples created: NO
- Source data: READ-ONLY
- Maximum batch size: 50,000 rows

## Required audits
- Partition counts and percentage deviation
- Class distribution and missing classes per partition
- Target-label validity
- Deterministic repeatability
- Row identity overlap
- Duplicate feature leakage across partitions
- Source file integrity and inventory
- UNSW-NB15 original test-set preservation
- Memory-bounded streaming

## Preprocessing safeguards
- Fit imputation medians on training partition only.
- Fit scalers on training partition only.
- Fit categorical vocabularies on training partition only.
- Never fit preprocessing on validation or testing data.
- Preserve fixed feature ordering.

## Important limitations
- Hash-based row splitting is not stratified.
- Exact partition percentages are not guaranteed.
- Duplicate or related flows may cross partitions.
- Random row splitting alone does not establish zero-day generalization.

## Dataset strategies
- CICIDS2017: 70/15/15 deterministic hash split.
- CICIDS2018: 70/15/15 deterministic hash split.
- CICIoT2023: 70/15/15 deterministic hash split.
- UNSW-NB15: preserve original test set; split supplied training set 85/15.

This document defines future audit requirements only. It does not execute a split.
