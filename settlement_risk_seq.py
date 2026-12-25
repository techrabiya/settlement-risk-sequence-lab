from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_settlement_dataset(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    merchants = [f"M_{i:03d}" for i in range(1, 31)]
    hubs = ["Mumbai", "Pune", "Delhi", "Bengaluru", "Chennai"]
    merchant_risk = {m: float(rng.uniform(0.06, 0.36)) for m in merchants}
    hub_risk = {
        "Mumbai": 0.03,
        "Pune": 0.00,
        "Delhi": 0.05,
        "Bengaluru": -0.02,
        "Chennai": 0.01,
    }

    start_date = pd.Timestamp("2026-01-01")
    day_offsets = np.sort(rng.integers(0, 240, size=n_rows))
    settlement_dates = [start_date + pd.Timedelta(days=int(d)) for d in day_offsets]

    rows = []
    for i in range(n_rows):
        m_id = str(rng.choice(merchants))
        hub = str(rng.choice(hubs))
        invoice_amt = float(np.round(rng.lognormal(mean=9.4, sigma=0.65), 2))
        expected_days = int(rng.choice([2, 3, 4, 5], p=[0.25, 0.40, 0.25, 0.10]))
        disputes = int(rng.binomial(n=2, p=min(0.45, merchant_risk[m_id] * 0.85)))

        prob = np.clip(
            merchant_risk[m_id] * 0.55 + hub_risk[hub] + 0.07 * disputes - 0.04,
            0.03,
            0.65,
        )
        is_breach = int(rng.binomial(n=1, p=prob))

        if is_breach == 1:
            actual_days = expected_days + int(rng.integers(1, 6))
            status = str(
                rng.choice(
                    ["SETTLED", "HELD", "CHARGEBACK", "REVERSED"],
                    p=[0.50, 0.25, 0.15, 0.10],
                )
            )
        else:
            actual_days = max(1, expected_days - int(rng.integers(0, 2)))
            status = "SETTLED"

        if status in {"CHARGEBACK", "REVERSED"}:
            drift_loss = float(np.round(invoice_amt * rng.uniform(0.5, 1.0), 2))
        elif status == "HELD":
            drift_loss = float(np.round(invoice_amt * 0.15, 2))
        elif actual_days > expected_days:
            drift_loss = float(
                np.round(invoice_amt * 0.04 * (actual_days - expected_days), 2)
            )
        else:
            drift_loss = 0.0

        rows.append(
            {
                "txn_id": f"TXN_{i:05d}",
                "merchant_id": m_id,
                "hub_city": hub,
                "status": status,
                "invoice_amt": invoice_amt,
                "expected_days": expected_days,
                "actual_days": actual_days,
                "disputes": disputes,
                "settlement_date": settlement_dates[i].strftime("%Y-%m-%d"),
                "drift_loss": drift_loss,
                "is_breach": is_breach,
            }
        )

    df = pd.DataFrame(rows)
    return df.sort_values(["merchant_id", "settlement_date", "txn_id"]).reset_index(drop=True)


def build_sliding_windows(
    df: pd.DataFrame, seq_len: int = 6
) -> pd.DataFrame:
    num_cols = ["invoice_amt", "expected_days", "disputes"]
    ordered = df.sort_values(["merchant_id", "settlement_date", "txn_id"]).reset_index(drop=True)

    windows = []
    for merchant_id, grp in ordered.groupby("merchant_id", sort=False):
        grp = grp.reset_index(drop=True)
        if len(grp) <= seq_len:
            continue

        num_vals = grp[num_cols].to_numpy(dtype=np.float32)
        hub_vals = grp["hub_city"].astype(str).to_numpy()
        dates_vals = grp["settlement_date"].astype(str).to_numpy()
        txn_vals = grp["txn_id"].astype(str).to_numpy()
        targets = grp["is_breach"].to_numpy(dtype=np.int64)

        for t in range(seq_len, len(grp)):
            win_start_date = dates_vals[t - seq_len]
            win_end_date = dates_vals[t - 1]
            target_date = dates_vals[t]

            windows.append(
                {
                    "merchant_id": merchant_id,
                    "target_txn_id": txn_vals[t],
                    "win_start_date": win_start_date,
                    "win_end_date": win_end_date,
                    "target_date": target_date,
                    "seq_num": num_vals[t - seq_len : t],
                    "seq_hub": hub_vals[t - seq_len : t],
                    "last_hub": hub_vals[t - 1],
                    "last_invoice_amt": float(num_vals[t - 1, 0]),
                    "last_expected_days": float(num_vals[t - 1, 1]),
                    "last_disputes": float(num_vals[t - 1, 2]),
                    "mean_invoice_amt": float(np.mean(num_vals[t - seq_len : t, 0])),
                    "mean_expected_days": float(np.mean(num_vals[t - seq_len : t, 1])),
                    "sum_disputes": float(np.sum(num_vals[t - seq_len : t, 2])),
                    "target_is_breach": int(targets[t]),
                }
            )

    return pd.DataFrame(windows)


def strict_window_time_split(
    win_df: pd.DataFrame, train_frac: float = 0.80
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = win_df.sort_values(["target_date", "win_end_date", "target_txn_id"]).reset_index(drop=True)
    split_idx = int(len(ordered) * train_frac)
    boundary_date = ordered.iloc[split_idx]["target_date"]

    train_win = ordered[ordered["win_end_date"] < boundary_date].copy().reset_index(drop=True)
    test_win = ordered[ordered["target_date"] >= boundary_date].copy().reset_index(drop=True)
    return train_win, test_win


def fit_categorical_maps(
    train_win: pd.DataFrame, seq_len: int
) -> tuple[dict[str, int], dict[str, int]]:
    hubs = sorted(
        {
            h
            for arr in train_win["seq_hub"]
            for h in arr
        }
    )
    merchants = sorted(train_win["merchant_id"].astype(str).unique().tolist())

    hub_map = {h: i + 1 for i, h in enumerate(hubs)}
    merchant_map = {m: i + 1 for i, m in enumerate(merchants)}
    return hub_map, merchant_map


def transform_sequences(
    win_df: pd.DataFrame,
    scaler: Pipeline,
    hub_map: dict[str, int],
    merchant_map: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_samples = len(win_df)
    seq_len = win_df.iloc[0]["seq_num"].shape[0]
    n_num = win_df.iloc[0]["seq_num"].shape[1]

    flat_num = np.vstack(win_df["seq_num"].to_numpy()).astype(np.float32)
    scaled_flat = scaler.transform(flat_num).astype(np.float32)
    x_num = scaled_flat.reshape(n_samples, seq_len, n_num)

    x_hub = np.array(
        [[hub_map.get(str(h), 0) for h in arr] for arr in win_df["seq_hub"]],
        dtype=np.int64,
    )
    x_merch = np.array(
        [merchant_map.get(str(m), 0) for m in win_df["merchant_id"]],
        dtype=np.int64,
    )
    y = win_df["target_is_breach"].to_numpy(dtype=np.float32)
    return x_num, x_hub, x_merch, y


class SettlementGRU(nn.Module):
    def __init__(
        self,
        num_features: int,
        hub_vocab: int,
        merchant_vocab: int,
        hub_emb_dim: int = 8,
        merchant_emb_dim: int = 12,
        hidden_size: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.hub_emb = nn.Embedding(hub_vocab, hub_emb_dim, padding_idx=0)
        self.merchant_emb = nn.Embedding(merchant_vocab, merchant_emb_dim, padding_idx=0)

        input_size = num_features + hub_emb_dim + merchant_emb_dim
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        x_num: torch.Tensor,
        x_hub: torch.Tensor,
        x_merch: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = x_num.size(1)
        h_emb = self.hub_emb(x_hub)
        m_emb = self.merchant_emb(x_merch).unsqueeze(1).expand(-1, seq_len, -1)
        x = torch.cat([x_num, h_emb, m_emb], dim=-1)
        out, _ = self.gru(x)
        last_hidden = out[:, -1, :]
        return self.head(last_hidden).squeeze(1)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, object]:
    preds = (probs >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, preds).tolist(),
    }


def main() -> None:
    set_seed(42)
    seq_len = 6
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    forbidden_features = {"drift_loss", "status", "actual_days"}
    seq_numeric_features = ["invoice_amt", "expected_days", "disputes"]
    assert forbidden_features.isdisjoint(set(seq_numeric_features))

    raw_df = build_settlement_dataset(n_rows=5000, seed=42)
    print(f"Raw dataset rows: {len(raw_df)}, breach rate: {raw_df['is_breach'].mean():.2%}")

    win_df = build_sliding_windows(raw_df, seq_len=seq_len)
    train_win, test_win = strict_window_time_split(win_df, train_frac=0.80)
    assert train_win["win_end_date"].max() < test_win["target_date"].min()

    scaler = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    train_flat_num = np.vstack(train_win["seq_num"].to_numpy()).astype(np.float32)
    scaler.fit(train_flat_num)

    hub_map, merchant_map = fit_categorical_maps(train_win, seq_len=seq_len)

    x_num_tr, x_hub_tr, x_merch_tr, y_tr = transform_sequences(
        train_win, scaler, hub_map, merchant_map
    )
    x_num_te, x_hub_te, x_merch_te, y_te = transform_sequences(
        test_win, scaler, hub_map, merchant_map
    )

    base_num_cols = [
        "last_invoice_amt",
        "last_expected_days",
        "last_disputes",
        "mean_invoice_amt",
        "mean_expected_days",
        "sum_disputes",
    ]
    base_cat_cols = ["merchant_id", "last_hub"]
    base_prep = ColumnTransformer(
        [
            ("num", StandardScaler(), base_num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), base_cat_cols),
        ]
    )
    X_tr_base = base_prep.fit_transform(train_win[base_num_cols + base_cat_cols])
    X_te_base = base_prep.transform(test_win[base_num_cols + base_cat_cols])

    logreg = LogisticRegression(max_iter=1000, class_weight="balanced")
    logreg.fit(X_tr_base, y_tr.astype(int))
    logreg_probs = logreg.predict_proba(X_te_base)[:, 1]
    logreg_metrics = compute_metrics(y_te.astype(int), logreg_probs)

    train_ds = TensorDataset(
        torch.tensor(x_num_tr, dtype=torch.float32),
        torch.tensor(x_hub_tr, dtype=torch.long),
        torch.tensor(x_merch_tr, dtype=torch.long),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    model = SettlementGRU(
        num_features=len(seq_numeric_features),
        hub_vocab=len(hub_map) + 1,
        merchant_vocab=len(merchant_map) + 1,
        hidden_size=64,
        dropout=0.25,
    ).to(device)

    pos_count = float(y_tr.sum())
    neg_count = float(len(y_tr) - pos_count)
    pos_weight = torch.tensor([neg_count / max(pos_count, 1.0)], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    for _ in range(15):
        model.train()
        for bx_num, bx_hub, bx_merch, by in train_loader:
            bx_num = bx_num.to(device)
            bx_hub = bx_hub.to(device)
            bx_merch = bx_merch.to(device)
            by = by.to(device)

            optimizer.zero_grad()
            logits = model(bx_num, bx_hub, bx_merch)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        test_logits = model(
            torch.tensor(x_num_te, dtype=torch.float32, device=device),
            torch.tensor(x_hub_te, dtype=torch.long, device=device),
            torch.tensor(x_merch_te, dtype=torch.long, device=device),
        )
        gru_probs = torch.sigmoid(test_logits).cpu().numpy()

    gru_metrics = compute_metrics(y_te.astype(int), gru_probs)

    print("\nComparison (Test Windows):")
    print(f"LogisticRegression Baseline -> {logreg_metrics}")
    print(f"GRU Sequence Model         -> {gru_metrics}")

    eval_df = test_win[["merchant_id", "target_txn_id", "last_hub", "target_date", "last_disputes", "target_is_breach"]].copy()
    eval_df["prob"] = gru_probs
    eval_df["pred"] = (gru_probs >= 0.5).astype(int)

    fps = eval_df[(eval_df["pred"] == 1) & (eval_df["target_is_breach"] == 0)]
    fns = eval_df[(eval_df["pred"] == 0) & (eval_df["target_is_breach"] == 1)]

    if not fps.empty:
        row = fps.sort_values("prob", ascending=False).iloc[0]
        print(
            f"\nFalse Positive: {row['target_txn_id']} ({row['merchant_id']}, {row['last_hub']}, prob={row['prob']:.3f})\n"
            "GRU ने पिछली विंडो में बार-बार विवाद व उच्च जोखिम देखकर ब्रीच माना, पर अगले स्टेप में सेटलमेंट समय पर हो गया।"
        )

    if not fns.empty:
        row = fns.sort_values("prob", ascending=True).iloc[0]
        print(
            f"\nFalse Negative: {row['target_txn_id']} ({row['merchant_id']}, {row['last_hub']}, prob={row['prob']:.3f})\n"
            "विंडो में हालिया देरी/विवाद कम दिखने के कारण GRU ने इसे सुरक्षित माना, पर लक्ष्य चरण में अचानक ब्रीच हुआ।"
        )


if __name__ == "__main__":
    main()
