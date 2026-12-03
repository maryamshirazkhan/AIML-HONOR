"""Part E-3 (Unit V / CO4): the same classifier in PyTorch and in Keras.

Both frameworks share one data-preparation step. Scaling statistics come from
the TRAINING rows only, and the split is stratified, so the test set stays unseen.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Keras 3 needs a backend. PyTorch is already required, so default to it;
# set KERAS_BACKEND=tensorflow yourself to override.
os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from keras import layers
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from .config import OUTPUT_DIR, SEED

NUM_COLS = ["amount", "days_since_purchase", "customer_returns"]


@dataclass
class DLData:
    xn_tr: np.ndarray
    xr_tr: np.ndarray
    y_tr: np.ndarray
    xn_te: np.ndarray
    xr_te: np.ndarray
    y_te: np.ndarray
    n_reasons: int

    @property
    def majority_baseline(self) -> float:
        p = float(self.y_te.mean())
        return max(p, 1 - p)


def prepare_data(df: pd.DataFrame) -> DLData:
    df = df.copy()
    df["customer_returns"] = df.groupby("customer_id")["order_id"].transform("count")

    reasons = sorted(df["reason"].unique())
    reason_id = df["reason"].map({r: i for i, r in enumerate(reasons)}).to_numpy()
    X_num = df[NUM_COLS].to_numpy(dtype=np.float32)
    y = df["worn_flag"].to_numpy(dtype=np.float32)

    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.25,
                                      random_state=SEED, stratify=y)
    mean, std = X_num[idx_tr].mean(axis=0), X_num[idx_tr].std(axis=0)
    X_num = (X_num - mean) / std

    return DLData(X_num[idx_tr], reason_id[idx_tr].astype(np.int64), y[idx_tr],
                  X_num[idx_te], reason_id[idx_te].astype(np.int64), y[idx_te],
                  n_reasons=len(reasons))


# --------------------------------------------------------------------------- #
# PyTorch
# --------------------------------------------------------------------------- #
class ReturnNet(nn.Module):
    def __init__(self, n_reasons: int, n_num: int = len(NUM_COLS)):
        super().__init__()
        self.emb = nn.Embedding(n_reasons, 4)
        self.net = nn.Sequential(nn.Linear(n_num + 4, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, xn, xr):
        return self.net(torch.cat([xn, self.emb(xr)], dim=1))


def train_pytorch(data: DLData, out_dir: Path, epochs: int = 30, batch_size: int = 32) -> float:
    torch.manual_seed(SEED)
    ds = TensorDataset(torch.tensor(data.xn_tr), torch.tensor(data.xr_tr),
                       torch.tensor(data.y_tr).unsqueeze(1))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    model = ReturnNet(data.n_reasons)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(epochs):
        total = 0.0
        for xn, xr, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xn, xr), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"  epoch {epoch:2d}  loss {total / len(ds):.4f}")

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(data.xn_te), torch.tensor(data.xr_te))
        pred = (torch.sigmoid(logits) > 0.5).float().squeeze(1).numpy()
    acc = float((pred == data.y_te).mean())
    torch.save(model.state_dict(), Path(out_dir) / "return_model.pt")
    return acc


# --------------------------------------------------------------------------- #
# Keras
# --------------------------------------------------------------------------- #
def train_keras(data: DLData, out_dir: Path, epochs: int = 30, batch_size: int = 32) -> float:
    keras.utils.set_random_seed(SEED)
    xr_tr = data.xr_tr.astype("int32").reshape(-1, 1)
    xr_te = data.xr_te.astype("int32").reshape(-1, 1)

    num_in = keras.Input(shape=(len(NUM_COLS),))
    reason_in = keras.Input(shape=(1,), dtype="int32")
    emb = layers.Flatten()(layers.Embedding(data.n_reasons, 4)(reason_in))
    x = layers.Concatenate()([num_in, emb])
    x = layers.Dense(16, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model([num_in, reason_in], out)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit([data.xn_tr, xr_tr], data.y_tr, epochs=epochs,
              batch_size=batch_size, verbose=0)
    _, acc = model.evaluate([data.xn_te, xr_te], data.y_te, verbose=0)
    model.save(Path(out_dir) / "return_model.keras")
    return float(acc)


def run(out_dir: Path = OUTPUT_DIR) -> dict:
    data = prepare_data(pd.read_csv(Path(out_dir) / "merged.csv"))
    print(f"Train rows: {len(data.y_tr)} | test rows: {len(data.y_te)} | "
          f"majority-class baseline accuracy: {data.majority_baseline:.3f}")
    print("PyTorch training:")
    torch_acc = train_pytorch(data, out_dir)
    print(f"PyTorch test accuracy: {torch_acc:.3f}")
    keras_acc = train_keras(data, out_dir)
    print(f"Keras ({keras.backend.backend()} backend) test accuracy: {keras_acc:.3f}")
    return {"pytorch_acc": torch_acc, "keras_acc": keras_acc,
            "baseline": data.majority_baseline}
