# NEUROSHIELD TEMPORAL ARCHITECTURE DECISION

Status: DESIGN REVIEW
Training: DISABLED

## 1. Audit Results

CICIDS2017:
- Timestamp: Not available in common schema.
- Flow identifiers: Not available.
- LSTM: Not established.

CICIDS2018:
- Timestamp: Available in all 10 files.
- Destination port and protocol: Common to all files.
- Flow ID, source IP, destination IP and source port:
  Not common to all files.
- 14 pre-2000 timestamps identified in two files.
- Significant out-of-order timestamps identified.
- LSTM: Conditional; sequence grouping requires further justification.

CICIoT2023:
- Timestamp: Not available in common schema.
- Protocol Type: Available.
- Flow identifiers: Not available.
- LSTM: Not established.

UNSW-NB15:
- Timestamp: Not available in common schema.
- Protocol and connection statistical features: Available.
- Flow identifiers: Not available.
- LSTM: Not established.

## 2. Architecture Decision

CNN:
Retain as the feature-learning branch.

Autoencoder:
Retain as the anomaly-learning branch.

LSTM:
Keep as a conditional architecture component.
Do not enable it until genuine temporal sequences,
ordering and grouping have been scientifically justified.

Feature Fusion:
Combine representations from the branches that are
validated and enabled for each dataset.

## 3. Important Restrictions

- Do not create artificial sequences.
- Do not group traffic using destination port and protocol alone.
- Do not assume timestamps alone identify network flows.
- Do not silently correct suspicious timestamps.
- Preserve original cleaned datasets.
- Do not train until architecture and preprocessing decisions
  are reviewed and approved.

## 4. Final Current Status

Dataset cleaning: Completed.
Dataset validation: Completed.
Feature compatibility audit: Completed.
Attack-label compatibility audit: Completed.
Temporal metadata audit: Completed.
Architecture design: In progress.
Model implementation: Not started.
Model training: Disabled.
