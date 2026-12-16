from pathlib import Path
import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARTIFACT = joblib.load(HERE / "model.pkl")

MODEL = ARTIFACT["model"]
SCALER = ARTIFACT["scaler"]
NN5_IDX = ARTIFACT["nn5_idx"]
NN10_IDX = ARTIFACT["nn10_idx"]
NN25_IDX = ARTIFACT["nn25_idx"]
STAT_CLUSTERS = ARTIFACT["stat_clusters"]
STAT_MEAN = ARTIFACT["stat_full_mean"]
STAT_PCA = ARTIFACT["stat_pca_full"]
SENSOR_IDS = ARTIFACT["sensor_ids"]


def forecast(history: pd.DataFrame, issue_time: pd.Timestamp) -> pd.Series:
    """
    Predicts PM2.5 at issue_time + 24h for all 468 Bihar stations using only data <= issue_time.
    """
    hist = history.loc[:issue_time, SENSOR_IDS]
    W_vals = hist.to_numpy(dtype=float)
    r_issue = W_vals.shape[0] - 1

    if r_issue < 168:
        pred = W_vals[max(0, r_issue - 23) : r_issue + 1, :].mean(axis=0)
        return pd.Series(np.clip(pred, 0.0, None), index=SENSOR_IDS, name="pm25_forecast")

    # Group 1: Base 24h hourly lags + seasonal cycles
    lags_24 = W_vals[r_issue - 23 : r_issue + 1, :][::-1, :].T
    d = (issue_time.floor("D") - pd.Timestamp("2024-01-01")).days
    dow = issue_time.dayofweek
    g1_base = np.hstack([
        lags_24,
        np.full((468, 1), np.sin(2.0 * np.pi * d / 365.0)),
        np.full((468, 1), np.cos(2.0 * np.pi * d / 365.0)),
        np.full((468, 1), np.sin(2.0 * np.pi * dow / 7.0)),
        np.full((468, 1), np.cos(2.0 * np.pi * dow / 7.0)),
    ])

    # Group 2: Multi-Day Noon History & Rolling Windows
    noon_lags = np.column_stack([W_vals[r_issue - 24 * k, :] for k in range(1, 8)])
    mean_48h  = W_vals[r_issue - 47 : r_issue + 1, :].mean(axis=0)[:, None]
    mean_72h  = W_vals[r_issue - 71 : r_issue + 1, :].mean(axis=0)[:, None]
    mean_168h = W_vals[r_issue - 167 : r_issue + 1, :].mean(axis=0)[:, None]
    std_24h   = lags_24.std(axis=1, keepdims=True)
    min_24h   = lags_24.min(axis=1, keepdims=True)
    max_24h   = lags_24.max(axis=1, keepdims=True)
    g2_multiday = np.hstack([noon_lags, mean_48h, mean_72h, mean_168h, std_24h, min_24h, max_24h])

    # Group 3: Temporal Trends & Momentum
    cur_t       = W_vals[r_issue, :][:, None]
    t_minus_3   = W_vals[r_issue - 3, :][:, None]
    t_minus_6   = W_vals[r_issue - 6, :][:, None]
    t_minus_12  = W_vals[r_issue - 12, :][:, None]
    t_minus_24  = W_vals[r_issue - 24, :][:, None]
    t_minus_48  = W_vals[r_issue - 48, :][:, None]
    mean_prev24 = W_vals[r_issue - 47 : r_issue - 23, :].mean(axis=0)[:, None]
    g3_trends   = np.hstack([
        cur_t - t_minus_3, cur_t - t_minus_6, cur_t - t_minus_12,
        cur_t - t_minus_24, t_minus_24 - t_minus_48, lags_24.mean(axis=1, keepdims=True) - mean_prev24
    ])

    # Group 4: Multi-Scale Spatial Neighbourhoods
    cur_flat = W_vals[r_issue, :]
    m24_flat = lags_24.mean(axis=1)
    nn5_t    = cur_flat[NN5_IDX].mean(axis=1, keepdims=True)
    nn10_t   = cur_flat[NN10_IDX].mean(axis=1, keepdims=True)
    nn25_t   = cur_flat[NN25_IDX].mean(axis=1, keepdims=True)
    nn5_24h  = m24_flat[NN5_IDX].mean(axis=1, keepdims=True)
    nn10_24h = m24_flat[NN10_IDX].mean(axis=1, keepdims=True)
    nn25_24h = m24_flat[NN25_IDX].mean(axis=1, keepdims=True)
    spatial_anomaly = cur_t - nn10_t
    cluster_means   = np.zeros((468, 1))
    for c_id in range(6):
        c_mask = STAT_CLUSTERS == c_id
        cluster_means[c_mask, 0] = cur_flat[c_mask].mean()
    g4_spatial = np.hstack([nn5_t, nn10_t, nn25_t, nn5_24h, nn10_24h, nn25_24h, spatial_anomaly, cluster_means])

    # Group 5: Network-Wide Regime
    net_t         = np.full((468, 1), cur_flat.mean())
    net_std_t     = np.full((468, 1), cur_flat.std())
    net_24h       = np.full((468, 1), m24_flat.mean())
    net_prev24h   = np.full((468, 1), mean_prev24.mean())
    net_trend_24h = np.full((468, 1), cur_flat.mean() - W_vals[r_issue - 24, :].mean())
    net_7d        = np.full((468, 1), mean_168h.mean())
    g5_network    = np.hstack([net_t, net_std_t, net_24h, net_prev24h, net_trend_24h, net_7d])

    # Group 6: Log Transforms & Station PCA
    log_cur  = np.log1p(np.maximum(0.0, cur_t))
    log_m24  = np.log1p(np.maximum(0.0, lags_24.mean(axis=1, keepdims=True)))
    log_nn10 = np.log1p(np.maximum(0.0, nn10_t))
    log_net  = np.log1p(np.maximum(0.0, net_t))
    g6_nonlin_stat = np.hstack([log_cur, log_m24, log_nn10, log_net, STAT_MEAN, STAT_PCA])

    X_feat = np.hstack([g1_base, g2_multiday, g3_trends, g4_spatial, g5_network, g6_nonlin_stat])
    X_scaled = SCALER.transform(X_feat)
    preds = np.clip(MODEL.predict(X_scaled), 0.0, None)

    return pd.Series(preds, index=SENSOR_IDS, name="pm25_forecast")