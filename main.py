import os
import zipfile
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. EXTRACT ARCHIVE & LOAD EMPIRICAL TELEMETRY (ELIA GROUP, 2023, 15-MIN)
if os.path.exists("ods032.zip"):
    with zipfile.ZipFile("ods032.zip", "r") as zf:
        zf.extractall(".")

df_w = pd.read_csv("ods031.csv", sep=";")
df_s = pd.read_csv("ods032.csv", sep=";")
df_w.columns = [c.strip().lower() for c in df_w.columns]
df_s.columns = [c.strip().lower() for c in df_s.columns]

def get_series(df_in):
    dt_col = [c for c in df_in.columns if "date" in c][0]
    val_col = [c for c in df_in.columns if "measured" in c][0]
    df_in[val_col] = pd.to_numeric(df_in[val_col], errors="coerce")
    return df_in.groupby(dt_col)[val_col].sum()

df = pd.DataFrame({"wind_mw": get_series(df_w), "solar_mw": get_series(df_s)})
df.index = pd.to_datetime(df.index, utc=True)
df = df.sort_index().resample("15min").mean().interpolate(method="linear", limit=2).dropna()
df["total_mw"] = df["wind_mw"] + df["solar_mw"]

# 2. LEAKAGE-FREE CHRONOLOGICAL PARTITIONING (70% TRAIN / 15% VAL / 15% TEST)
LOOKBACK, HORIZON = 16, 1
n_total = len(df)
n_train = int(0.70 * n_total)
n_val = int(0.15 * n_total)

p_rated = df["total_mw"].iloc[:n_train].max()
norm_vals = (df["total_mw"] / p_rated).values
hours = df.index.hour + df.index.minute / 60.0
sin_h, cos_h = np.sin(2 * np.pi * hours / 24.0), np.cos(2 * np.pi * hours / 24.0)

X_list, y_list = [], []
for i in range(LOOKBACK, len(norm_vals) - HORIZON + 1):
    w = norm_vals[i - LOOKBACK:i]
    X_list.append(np.concatenate([w, [np.mean(w), np.std(w), w[-1] - w[-2], sin_h[i], cos_h[i]]]))
    y_list.append(norm_vals[i + HORIZON - 1])

X_all, y_all = np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)
tr_end, va_end = n_train - LOOKBACK, n_train + n_val - LOOKBACK

X_train, y_train = X_all[:tr_end], y_all[:tr_end]
X_val, y_val = X_all[tr_end:va_end], y_all[tr_end:va_end]
X_test, y_test = X_all[va_end:], y_all[va_end:]
y_test_mw = y_test * p_rated
test_dates = df.index[LOOKBACK + va_end : LOOKBACK + va_end + len(y_test)]

# 3. PROBABILISTIC NEURAL NETWORK (128-64 MISH + MC DROPOUT)
class TorchPNN(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.Mish(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.Mish(), nn.Dropout(0.1),
            nn.Linear(64, 3)
        )
    def forward(self, x):
        return self.net(x)

def pinball_loss(preds, target):
    loss = 0.0
    for i, q in enumerate((0.1, 0.5, 0.9)):
        err = target - preds[:, i]
        loss += torch.mean(torch.maximum(q * err, (q - 1.0) * err))
    return loss

def predict_mc(model, X_np, n_samples=25):
    model.train()
    xt = torch.tensor(X_np, device=device)
    with torch.no_grad():
        outs = torch.stack([model(xt) for _ in range(n_samples)], dim=0)
    mq = torch.sort(outs.mean(dim=0), dim=1).values.cpu().numpy()
    return mq[:, 0], mq[:, 1], mq[:, 2]

# 4. EVALUATION METRICS & DIEBOLD-MARIANO STATISTICAL TEST
def compute_metrics(y_true, y_pred, q10=None, q90=None):
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    mae = np.mean(np.abs(y_true - y_pred))
    nrmse = (rmse / p_rated) * 100.0
    mask = y_true > 0.05 * p_rated
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0
    out = {"RMSE_MW": rmse, "MAE_MW": mae, "nRMSE_%": nrmse, "MAPE_%": mape}
    if q10 is not None:
        picp = np.mean((y_true >= q10) & (y_true <= q90)) * 100.0
        winkler = np.mean((q90 - q10) + 10.0 * np.maximum(0, q10 - y_true) + 10.0 * np.maximum(0, y_true - q90))
        crps = 2.0 * np.mean([
            np.mean(np.maximum(q * (y_true - qp), (q - 1) * (y_true - qp)))
            for q, qp in zip((0.1, 0.5, 0.9), (q10, y_pred, q90))
        ])
        out.update({"PICP_%": picp, "Winkler_MW": winkler, "CRPS_MW": crps})
    return out

def dm_test(y_true, pred_base, pred_prop):
    d = (y_true - pred_base)**2 - (y_true - pred_prop)**2
    stat = np.mean(d) / np.sqrt(np.var(d, ddof=1) / len(d) + 1e-12)
    return stat, 2 * stats.norm.cdf(-abs(stat))

# 5. MULTI-SEED BENCHMARK & CAUSAL ONLINE AGGREGATION (THEOREM 1)
SEEDS = [42, 102, 202, 302, 402]
rows, saved_weights = [], None

for seed in SEEDS:
    print(f"Running seed={seed}...")
    np.random.seed(seed)
    torch.manual_seed(seed)

    gbr = GradientBoostingRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=seed).fit(X_train, y_train)
    gbr_val, gbr_test = gbr.predict(X_val), gbr.predict(X_test)

    qrf10 = GradientBoostingRegressor(loss="quantile", alpha=0.1, n_estimators=100, max_depth=4, random_state=seed).fit(X_train, y_train).predict(X_test)
    qrf50 = GradientBoostingRegressor(loss="quantile", alpha=0.5, n_estimators=100, max_depth=4, random_state=seed).fit(X_train, y_train).predict(X_test)
    qrf90 = GradientBoostingRegressor(loss="quantile", alpha=0.9, n_estimators=100, max_depth=4, random_state=seed).fit(X_train, y_train).predict(X_test)

    pnn = TorchPNN(X_train.shape[1]).to(device)
    opt = torch.optim.AdamW(pnn.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
    loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train)), batch_size=256, shuffle=True)
    for _ in range(35):
        pnn.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = pinball_loss(pnn(bx), by)
            loss.backward()
            opt.step()
        sched.step()

    _, pnn_q50_val, _ = predict_mc(pnn, X_val, 20)
    t0 = time.perf_counter()
    pnn_q10, pnn_q50, pnn_q90 = predict_mc(pnn, X_test, 25)
    lat_ms = ((time.perf_counter() - t0) / len(X_test)) * 1000.0

    ws = np.linspace(0, 1, 101)
    best_w = ws[np.argmin([np.mean((y_val - (w * gbr_val + (1 - w) * pnn_q50_val))**2) for w in ws])]
    stat_test = best_w * gbr_test + (1 - best_w) * pnn_q50

    l_max = np.percentile(np.maximum((y_val - gbr_val)**2, (y_val - pnn_q50_val)**2), 99)
    eta = np.sqrt(8 * np.log(2) / 24)
    wd, wp = 0.5, 0.5
    adapt_test, adapt_q10, adapt_q90, wd_trace = np.zeros_like(y_test), np.zeros_like(y_test), np.zeros_like(y_test), np.zeros_like(y_test)

    for t in range(len(y_test)):
        if t >= HORIZON:
            ld = min(1.0, ((y_test[t - HORIZON] - gbr_test[t - HORIZON])**2) / l_max)
            lp = min(1.0, ((y_test[t - HORIZON] - pnn_q50[t - HORIZON])**2) / l_max)
            wd_n, wp_n = wd * np.exp(-eta * ld), wp * np.exp(-eta * lp)
            wd, wp = wd_n / (wd_n + wp_n), 1.0 - (wd_n / (wd_n + wp_n))
        wd_trace[t] = wd
        adapt_test[t] = wd * gbr_test[t] + wp * pnn_q50[t]
        shift = adapt_test[t] - pnn_q50[t]
        adapt_q10[t], adapt_q90[t] = pnn_q10[t] + shift, pnn_q90[t] + shift

    if seed == 42:
        saved_weights = wd_trace

    _, p_vs_gbr = dm_test(y_test_mw, gbr_test * p_rated, adapt_test * p_rated)
    _, p_vs_stat = dm_test(y_test_mw, stat_test * p_rated, adapt_test * p_rated)

    for mname, pred, q10, q90 in [
        ("GBR", gbr_test * p_rated, None, None),
        ("QRF", qrf50 * p_rated, qrf10 * p_rated, qrf90 * p_rated),
        ("PNN (MC-Dropout)", pnn_q50 * p_rated, pnn_q10 * p_rated, pnn_q90 * p_rated),
        ("Static Hybrid", stat_test * p_rated, None, None),
        ("Adaptive Hybrid (Ours)", adapt_test * p_rated, adapt_q10 * p_rated, adapt_q90 * p_rated)
    ]:
        res = compute_metrics(y_test_mw, pred, q10, q90)
        res.update({
            "Model": mname, "Seed": seed, "CPU_Latency_ms": lat_ms,
            "p_vs_GBR": p_vs_gbr if mname == "Adaptive Hybrid (Ours)" else np.nan,
            "p_vs_Static": p_vs_stat if mname == "Adaptive Hybrid (Ours)" else np.nan
        })
        rows.append(res)

df_res = pd.DataFrame(rows)
summary = df_res.groupby("Model").agg(["mean", "std"])
summary.to_csv("summary_metrics_5seeds.csv")

plt.figure(figsize=(10, 3.5))
plt.plot(test_dates[:672], saved_weights[:672], label="$w_d(t)$ (GBR)", linewidth=1.2)
plt.plot(test_dates[:672], 1 - saved_weights[:672], label="$w_p(t)$ (PNN)", linewidth=1.2, alpha=0.85)
plt.ylabel("Ensemble Weight")
plt.xlabel("Timestamp (UTC)")
plt.title("Online Evolution of Adaptive Ensemble Weights (First 7 Days of Test Set)")
plt.ylim(0, 1)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fig5b_weights.png", dpi=300)

print("\n=== SUMMARY RESULTS (MEAN ± STD ACROSS 5 SEEDS) ===")
print(summary[["RMSE_MW", "MAE_MW", "nRMSE_%", "MAPE_%", "PICP_%", "CRPS_MW", "Winkler_MW"]].to_string())
print(f"\nAverage Inference Latency per Step: {df_res['CPU_Latency_ms'].mean():.4f} ms")
