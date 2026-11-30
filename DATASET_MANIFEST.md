# Dataset manifest

| Key | Kaggle dataset slug | Intended role |
|---|---|---|
| `cicids2017` | `chethuhn/network-intrusion-dataset` | Supervised normal/attack and attack-family classification |
| `unsw_nb15` | `dhoogla/unswnb15` | Independent benchmark and multi-class classification |
| `cicids2018` | `solarmainframe/ids-intrusion-csv` | Larger-scale cross-dataset/generalization evaluation |
| `ciciot2023` | `akashdogra/cic-iot-2023` | IoT traffic and additional attack-pattern evaluation |

Important: these datasets do not necessarily share identical features, units, label names, or collection conditions. Do not concatenate raw CSVs blindly. Preserve each source and create a documented feature-mapping/preprocessing pipeline. Confirm current availability, access requirements, and license on each Kaggle dataset page before use.
