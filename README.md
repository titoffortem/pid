# Neuro-regulator (LSTM)

This repository provides a Python training pipeline for a neural-network regulator that predicts the PID control output (`PID_OUT`) from compressor suction telemetry. The loader trims everything before the date column and uses the fields that follow the date/time, as in the dataset example provided.

## Dataset expectations
The loader searches each line for a date token in `dd.mm.yyyy` format, trims everything before it, detects the delimiter (prefers tab, then semicolon, then comma), and then expects the following columns:

1. `Date`
2. `Time`
3. `Suction_P`
4. `PID_OUT`
5. `Valve_ZT`
6. `Disch_P`
7. `Suction_T`
8. `Disch_T`
9. `Current`
10. `Limiter_P`
11. `Status_Text`
12. `Fuel_Type`

Any leading columns before the date are ignored, and placeholder values like `??????????` or `########` are dropped. This matches the `UPM3.csv` format where the useful columns start after the date.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training

```bash
python neuro_regulator/neuro_regulator.py path/to/dataset.txt --output artifacts
```

Artifacts are written to the `artifacts/` folder:
- `lstm_regulator.pt` – model weights
- `model_metadata.json` – feature list, scaler parameters, and training history

## Notes

- The script standardizes numeric features and one-hot encodes `Status_Text` and `Fuel_Type`.
- Adjust `--window`, `--epochs`, `--batch-size`, and `--lr` to match your data volume.
