#!/usr/bin/env python3
"""Train an LSTM-based neuro-regulator for compressor suction pressure control."""
from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

DATE_PATTERN = re.compile(r"\b\d{2}\.\d{2}\.\d{4}\b")


@dataclass
class ParsedRow:
    date: str
    values: List[str]


def _detect_delimiter(sample: str) -> str | None:
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters="\t;,")
        return dialect.delimiter
    except csv.Error:
        return None


def _split_after_date(line: str) -> ParsedRow | None:
    match = DATE_PATTERN.search(line)
    if not match:
        return None
    date_start = match.start()
    trimmed = line[date_start:].strip()
    delimiter = _detect_delimiter(trimmed)
    if delimiter:
        tokens = next(csv.reader([trimmed], delimiter=delimiter))
    else:
        tokens = trimmed.split()
    if not tokens:
        return None
    date = tokens[0].strip()
    return ParsedRow(date=date, values=tokens[1:])


def _normalize_number(value: str) -> float | None:
    cleaned = value.strip().replace(",", ".")
    if cleaned in {"", "??????????", "########", "#N/A"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def load_dataset(path: Path) -> pd.DataFrame:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            parsed = _split_after_date(raw)
            if not parsed:
                continue
            if len(parsed.values) < 9:
                continue
            values = parsed.values
            def _value(idx: int) -> str:
                return values[idx] if idx < len(values) else ""
            row = {
                "Date": parsed.date,
                "Time": _normalize_number(_value(0)),
                "Suction_P": _normalize_number(_value(1)),
                "PID_OUT": _normalize_number(_value(2)),
                "Valve_ZT": _normalize_number(_value(3)),
                "Disch_P": _normalize_number(_value(4)),
                "Suction_T": _normalize_number(_value(5)),
                "Disch_T": _normalize_number(_value(6)),
                "Current": _normalize_number(_value(7)),
                "Limiter_P": _normalize_number(_value(8)),
                "Status_Text": _value(9).strip(),
                "Fuel_Type": _value(10).strip(),
            }
            rows.append(row)
    if not rows:
        raise ValueError("No usable rows found. Check delimiter/date formatting.")
    frame = pd.DataFrame(rows)
    frame = frame.dropna(subset=[
        "Time",
        "Suction_P",
        "PID_OUT",
        "Valve_ZT",
        "Disch_P",
        "Suction_T",
        "Disch_T",
        "Current",
        "Limiter_P",
    ])
    frame["Date"] = pd.to_datetime(frame["Date"], format="%d.%m.%Y", errors="coerce")
    frame = frame.dropna(subset=["Date"])
    frame = frame.sort_values(["Date", "Time"]).reset_index(drop=True)
    return frame


def build_features(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    categorical = frame[["Status_Text", "Fuel_Type"]].fillna("")
    encoded = pd.get_dummies(categorical, prefix=["Status", "Fuel"], dtype=float)
    numeric = frame[[
        "Time",
        "Suction_P",
        "Valve_ZT",
        "Disch_P",
        "Suction_T",
        "Disch_T",
        "Current",
        "Limiter_P",
    ]].astype(float)
    features = pd.concat([numeric, encoded], axis=1)
    target = frame["PID_OUT"].astype(float)
    return features, target


class SequenceDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray, window: int):
        self.features = features
        self.targets = targets
        self.window = window

    def __len__(self) -> int:
        return max(len(self.features) - self.window, 0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx
        end = idx + self.window
        x = self.features[start:end]
        y = self.targets[end]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


class LSTMRegulator(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        last = output[:, -1, :]
        return self.head(last).squeeze(-1)


def train_model(
    features: pd.DataFrame,
    targets: pd.Series,
    output_dir: Path,
    window: int,
    epochs: int,
    batch_size: int,
    lr: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features.values)

    x_train, x_val, y_train, y_val = train_test_split(
        features_scaled,
        targets.values,
        test_size=0.2,
        shuffle=False,
    )

    train_dataset = SequenceDataset(x_train, y_train, window)
    val_dataset = SequenceDataset(x_val, y_val, window)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    model = LSTMRegulator(input_size=features.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    history = {"train": [], "val": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: List[float] = []
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = loss_fn(preds, batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses: List[float] = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                preds = model(batch_x)
                loss = loss_fn(preds, batch_y)
                val_losses.append(loss.item())

        train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        val_loss = float(np.mean(val_losses)) if val_losses else 0.0
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        print(f"Epoch {epoch:03d} | train={train_loss:.6f} | val={val_loss:.6f}")

    torch.save(model.state_dict(), output_dir / "lstm_regulator.pt")
    metadata = {
        "window": window,
        "feature_columns": list(features.columns),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "history": history,
    }
    (output_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an LSTM neuro-regulator.")
    parser.add_argument("data", type=Path, help="Path to raw dataset file.")
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = load_dataset(args.data)
    features, target = build_features(frame)
    train_model(
        features,
        target,
        output_dir=args.output,
        window=args.window,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
