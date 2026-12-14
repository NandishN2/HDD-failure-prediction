# Hard Drive Failure Early-Warning System

Predicts whether a Seagate ST12000NM0008 drive will fail within the next 30 days, using daily SMART data from [Backblaze](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data).

## Workflow

```mermaid
flowchart LR
    A[Daily SMART data] --> B[30-day failure label]
    B --> C[7 and 30 day features]
    C --> D[LightGBM]
    D --> E[Alert if score >= 0.612]
```

## Data split

| Part | Period |
|---|---|
| Train | January to May 2025 |
| Gap | June 2025 |
| Validation | July to August 2025 |
| Test | January to May 2026 |

Healthy rows are downsampled to 50 per failure row in training only.

## Results (drive level)

| Metric | Validation | 2026 test |
|---|---|---|
| Failing drives detected | 76 of 128 | 178 of 266 |
| False-alarm drives | 96 | 159 |
| Median warning days | 19.5 | 22 |
| Average precision (row level) | 0.210 | 0.217 |
| SMART 197 baseline AP | 0.060 | 0.099 |

A detected drive has at least one alert in the 30 days before failure. A false-alarm drive was alerted and had no failure in that sense during the period. Drives that did fail but were alerted only more than 30 days earlier count as neither.

## Threshold trade-off (validation)

| Threshold | Detected | False-alarm drives |
|---|---|---|
| 0.5 | 81 of 128 | 142 |
| 0.612 | 76 of 128 | 96 |
| 0.7 | 64 of 128 | 54 |
| 0.8 | 43 of 128 | 28 |

0.612 gave the best row-level F1 on validation data and was fixed before this model was tested.

## Limitations

- About one in three failing drives in the test set was missed.
- Many alerts are false, so use them to prioritise checks and backups.
- One drive model only.
- An earlier version of this project had already looked at 2026 data.
- Scores are not calibrated probabilities.

## How to run

1. Download the quarterly ZIP files for Q1 to Q3 2025 and Q1 to Q2 2026 into `data/raw/archives/`.
2. Install packages: `pip install -r requirements.txt`
3. Run: `python run.py`
