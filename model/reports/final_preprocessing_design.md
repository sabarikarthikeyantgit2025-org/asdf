# NeuroShield Final Preprocessing Implementation Design

Status: DESIGN ONLY — NOT EXECUTED

- Training disabled and unauthorized.
- No Parquet rows read.
- No preprocessing executed.
- Maximum batch size: 50,000.
- Reader: PyArrow ParquetFile.iter_batches.
- Numeric infinity values become missing.
- Imputation medians fitted on training partition only.
- RobustScaler fitted on training partition only.
- Statistics use a deterministic bounded sample, maximum 100,000 rows.
- Categorical vocabularies fitted on training partition only.
- Unknown categories use a reserved token.
- Fixed feature order and target separation are mandatory.
- Validation and testing are transform-only.
- Existing setup-stage scalers are not final training-fitted scalers.
- Original datasets remain read-only.

This is a design specification, not permission to execute preprocessing or training.
