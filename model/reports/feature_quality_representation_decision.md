# NeuroShield Feature Quality & Representation Decision Report

**Project:** NeuroShield  
**Version:** 1.0  
**Status:** Final decision for data-quality / representation design stage  
**Training status:** Not started  
**Training samples:** Not prepared  
**Dataset modification:** None during these audits

## 1. Scope

This report consolidates the completed read-only audits of the four cleaned and validated datasets:

- CICIDS2017
- CICIDS2018
- CICIoT2023
- UNSW-NB15

The purpose is to decide how the existing cleaned data should be represented and handled before any future training preparation.

## 2. Dataset readiness

All four datasets have completed cleaning and validation successfully.

| Dataset | Files | Rows | Main feature structure | Status |
|---|---:|---:|---|---|
| CICIDS2017 | 8 | 2,830,743 | 78 numeric + Label | PASS |
| CICIDS2018 | 10 | 16,232,943 | 79 numeric + Label, Timestamp/metadata | PASS |
| CICIoT2023 | 169 | 46,686,579 | 46 numeric + label | PASS |
| UNSW-NB15 | 2 | 257,673 | 31 numeric + 3 categorical + targets | PASS |

Master readiness reported **189 files, 66,007,938 rows, and 0 inspection errors**.

## 3. Feature compatibility decision

There is no common identically named feature set across all four datasets.

- CICIDS2017 and CICIDS2018 share 27 feature names.
- The other dataset pairs have no common feature names apart from target-related `label`.
- Therefore, a single raw-column feature space must not be assumed across all four datasets.

### Decision

Use a dataset-specific feature representation followed by a documented common representation layer.

Do not merge the four datasets by blindly matching column names.

Any semantic cross-dataset mapping must be explicitly documented and validated before it is used.

## 4. CNN representation decision

CNN processing is appropriate for the numeric feature representation of all four datasets.

A fixed, documented feature order must be used for each dataset representation.

Feature ordering must never depend on arbitrary Parquet column order.

Constant and redundant features should be handled through the final feature-selection policy rather than by modifying the cleaned source datasets.

## 5. LSTM / temporal representation decision

A global LSTM sequence representation is **not justified for all four datasets**.

- CICIDS2017 has no common timestamp/flow ID.
- CICIDS2018 has Timestamp, but no common reliable flow identifier and timestamps are not globally ordered.
- CICIoT2023 has no common timestamp.
- UNSW-NB15 has useful protocol/port metadata but no common event timestamp.

CICIDS2018 also contains 14 suspicious pre-2000 timestamps found during the audit. These were not automatically deleted.

### Decision

Keep LSTM as a **conditional / auxiliary branch**, not as a forced sequence construction over every dataset.

Do not invent sequences by arbitrarily sorting rows or treating adjacent rows as temporal sequences when reliable sequence identity is unavailable.

## 6. Autoencoder representation decision

The autoencoder is appropriate for learning compact representations and/or reconstruction-based anomaly information from the numeric feature space.

Categorical UNSW-NB15 features require explicit handling.

The autoencoder must not receive target columns as input.

## 7. Feature-quality findings

### CICIDS2017

Eight constant features were identified:

- Bwd Avg Bulk Rate
- Bwd Avg Bytes/Bulk
- Bwd Avg Packets/Bulk
- Bwd PSH Flags
- Bwd URG Flags
- Fwd Avg Bulk Rate
- Fwd Avg Bytes/Bulk
- Fwd Avg Packets/Bulk

Many highly correlated feature pairs and duplicate-value candidates were also found.

Important examples:

- Avg Bwd Segment Size ↔ Bwd Packet Length Mean
- Avg Fwd Segment Size ↔ Fwd Packet Length Mean
- Subflow Bwd Bytes ↔ Total Length of Bwd Packets
- Subflow Fwd Bytes ↔ Total Length of Fwd Packets
- Subflow Fwd Packets ↔ Total Fwd Packets

Several unusual negative/range values were also detected.

### Decision

Treat constants and highly redundant pairs as feature-selection candidates.

Investigate unusual values during preprocessing/feature transformation, but do not delete rows or alter the cleaned source data based solely on the audit.

### CICIDS2018

Eight constant features were identified:

- Bwd Blk Rate Avg
- Bwd Byts/b Avg
- Bwd PSH Flags
- Bwd Pkts/b Avg
- Bwd URG Flags
- Fwd Blk Rate Avg
- Fwd Byts/b Avg
- Fwd Pkts/b Avg

There were 42 highly correlated sampled pairs.

Unusual negative/overflow-like values were found in duration/IAT fields and initial window fields.

The dataset also has an 84-column schema variation in `02-20-2018`.

### Decision

Apply documented feature-quality handling during future training preparation.

Do not modify the cleaned Parquet files.

### CICIoT2023

No constant features were identified.

Near-constant candidates:

- IRC
- SMTP
- Telnet

Strong correlations included:

- Rate ↔ Srate
- IPv ↔ LLC
- Number ↔ Weight
- Radius ↔ Std
- IAT ↔ Weight
- IAT ↔ Number

Several exact duplicate-value candidates were also found.

### Decision

Do not remove these features from the cleaned dataset now.

Mark them as candidates for the final representation/selection stage.

### UNSW-NB15

Strong redundancy was found between:

- ct_ftp_cmd ↔ is_ftp_login
- dloss ↔ dpkts

The row-level investigation found **8 mismatches** in `UNSW_NB15_testing-set.parquet`.

Six rows had:

`ct_ftp_cmd = 2`, `is_ftp_login = 1`

Two rows had:

`ct_ftp_cmd = 1`, `is_ftp_login = 0`

All eight rows were:

- TCP
- FTP service
- Normal traffic
- label = 0

The mismatch rate is approximately **0.0097%** of the 82,332 testing rows.

### Decision

`ct_ftp_cmd` and `is_ftp_login` are **near-duplicate rather than exact duplicate features**.

They should not be automatically deleted from the cleaned dataset.

One may be removed later if the final feature-selection policy requires redundancy reduction.

## 8. Label handling decision

The four datasets do not share a naturally identical attack-label taxonomy.

The existing attack-label compatibility analysis produced a provisional mapping with:

- 76 mapping rows
- 62 Approved
- 13 Needs Review
- 1 Keep Separate

### Decision

Approved mappings may be used as candidates for a common label representation.

The 13 uncertain mappings must remain explicitly marked for review and must not be silently treated as scientifically equivalent.

## 9. Recommended hybrid architecture representation

The selected architecture remains:

**CNN + conditional LSTM + Autoencoder**

Conceptual flow:

1. Dataset-specific input schema
2. Target separation
3. Dataset-specific categorical handling where required
4. Numeric normalization/scaling
5. Fixed feature ordering
6. CNN feature extraction
7. Conditional temporal branch when reliable sequences are available
8. Autoencoder representation/reconstruction branch
9. Fusion layer
10. Classification / anomaly decision layer

The LSTM branch remains optional for datasets where valid sequence information cannot be established.

## 10. Data integrity policy

The following rules are mandatory:

- Do not modify the cleaned source Parquet files because of audit findings.
- Do not delete suspicious rows solely because values are unusual.
- Do not invent temporal sequences.
- Do not include target columns in feature inputs.
- Do not silently merge semantically different features.
- Keep feature-selection decisions reproducible and documented.
- Preserve the cleaned datasets as the immutable source layer.

## 11. Training gate

This report does **not** authorize training.

Current state:

**Training enabled: FALSE**

The project may proceed to controlled preprocessing and representation design.

Model training should begin only after explicit user authorization.

## 12. Final conclusion

The four datasets are sufficiently cleaned, validated, audited, and understood to move beyond the data-quality audit stage.

The remaining work before training is **controlled preprocessing and representation design**, not open-ended dataset auditing.

The hybrid CNN + conditional LSTM + Autoencoder architecture is retained, with dataset-specific feature handling and strict avoidance of fabricated temporal sequences.

**FINAL STATUS: READY FOR PREPROCESSING / REPRESENTATION DESIGN — NOT AUTHORIZED FOR TRAINING.**
