import os
import warnings

# Use non-interactive headless backend to prevent Windows Python 3.13 Tkinter thread crashes
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")
np.random.seed(42)

def to_km(lon, lat):
    x = (lon - 85.5) * 100.3
    y = (lat - 25.7) * 110.6
    return x, y

def compute_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return rmse, mae

# =====================================================================
# PART 0: KANPUR DATA CLEANING
# =====================================================================
print("=== PART 0: KANPUR DATA CLEANING ===")
k_path = "data/kanpur_pm25_raw_jul_aug_2026.csv" if os.path.exists("data/kanpur_pm25_raw_jul_aug_2026.csv") else "kanpur_pm25_raw_jul_aug_2026.csv"
raw_kanpur = pd.read_csv(k_path)
raw_kanpur["timestamp_utc"] = pd.to_datetime(raw_kanpur["timestamp_utc"])

pm_cols = [c for c in raw_kanpur.columns if c.endswith("_pm25")]
sensor_ids_k = [c[:-5] for c in pm_cols]
print(f"Total sensors: {len(sensor_ids_k)}")

sensor_meta = []
for s in sensor_ids_k:
    lat_s = raw_kanpur[f"{s}_latitude"].dropna()
    lon_s = raw_kanpur[f"{s}_longitude"].dropna()
    pm_s = raw_kanpur[f"{s}_pm25"].dropna()
    style = "10-digit" if (len(s) == 10 and s.isdigit()) else ("8-char" if len(s) == 8 else "12-hex")
    sensor_meta.append({
        "sensor_id": s,
        "style": style,
        "raw_reports": len(pm_s),
        "lat": lat_s.iloc[0],
        "lon": lon_s.iloc[0],
        "lat_moved": (lat_s.max() - lat_s.min()) > 1e-5,
        "lon_moved": (lon_s.max() - lon_s.min()) > 1e-5,
        "is_int": np.all(np.mod(pm_s.values, 1) == 0),
        "median_pm": pm_s.median()
    })
meta_df = pd.DataFrame(sensor_meta).set_index("sensor_id")

raw_kanpur["hour_utc"] = raw_kanpur["timestamp_utc"].dt.floor("h")
hr_grouped = raw_kanpur.groupby("hour_utc")

long_list = []
for s in sensor_ids_k:
    lat_v, lon_v = meta_df.loc[s, "lat"], meta_df.loc[s, "lon"]
    pm_hr = hr_grouped[f"{s}_pm25"].mean()
    long_list.append(pd.DataFrame({
        "sensor_id": s,
        "timestamp_utc": pm_hr.index.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "latitude": lat_v,
        "longitude": lon_v,
        "pm25": pm_hr.values
    }))

kanpur_long = pd.concat(long_list, ignore_index=True)

# Outage check
hr_counts = kanpur_long.dropna(subset=["pm25"]).groupby("timestamp_utc")["pm25"].count()
all_hours_utc = kanpur_long["timestamp_utc"].unique()
hr_counts = hr_counts.reindex(all_hours_utc, fill_value=0)
outage_hours = set(hr_counts[hr_counts < 0.10 * len(sensor_ids_k)].index)
print(f"Network outage hours (<10% reporting): {len(outage_hours)}")

flags = []
dropped_sensors = []
for s, grp in kanpur_long.groupby("sensor_id", sort=False):
    pm_vals = grp["pm25"].values
    s_flags = np.full(len(pm_vals), "ok", dtype=object)
    
    is_na = np.isnan(pm_vals)
    s_flags[is_na] = "missing"
    
    valid_idx = np.where(~is_na)[0]
    valid_vals = pm_vals[valid_idx]
    
    stuck_valid = np.zeros(len(valid_vals), dtype=bool)
    if len(valid_vals) > 0:
        cur_v = valid_vals[0]
        start_i = 0
        for i in range(1, len(valid_vals)):
            if not np.isclose(valid_vals[i], cur_v, atol=1e-6):
                if (i - start_i) >= 24:
                    stuck_valid[start_i:i] = True
                cur_v = valid_vals[i]
                start_i = i
        if (len(valid_vals) - start_i) >= 24:
            stuck_valid[start_i:] = True
            
    for idx_pos, orig_idx in enumerate(valid_idx):
        v = valid_vals[idx_pos]
        if v >= 500.0 or v < 0.0:
            s_flags[orig_idx] = "error_code"
        elif v == 0.0:
            s_flags[orig_idx] = "zero"
        elif stuck_valid[idx_pos]:
            s_flags[orig_idx] = "stuck"
            
    n_reported = len(valid_idx)
    n_bad = np.sum(np.isin(s_flags[valid_idx], ["error_code", "zero", "stuck"]))
    if n_reported > 0 and (n_bad / n_reported) > 0.50:
        dropped_sensors.append(s)
        s_flags[valid_idx] = "dropped_sensor"
        
    flags.append(pd.Series(s_flags, index=grp.index))

kanpur_long["flag"] = pd.concat(flags).sort_index()
print("Dropped sensors (>50% flagged):", dropped_sensors)
print("Flag counts across reported readings:")
print(kanpur_long[kanpur_long["pm25"].notna()]["flag"].value_counts())

kanpur_long.to_csv("kanpur_hourly_clean.csv", index=False)
print("Saved kanpur_hourly_clean.csv successfully.")

# Calibration check
meta_df["x_km"], meta_df["y_km"] = to_km(meta_df["lon"], meta_df["lat"])
s_10 = meta_df[meta_df["style"] == "10-digit"]
s_8 = meta_df[meta_df["style"] == "8-char"]

pairs = []
for id10, row10 in s_10.iterrows():
    dists = np.sqrt((s_8["x_km"] - row10["x_km"])**2 + (s_8["y_km"] - row10["y_km"])**2)
    min_id8 = dists.idxmin()
    if dists[min_id8] <= 3.0:
        pairs.append((id10, min_id8, dists[min_id8]))
print(f"Found {len(pairs)} sensor pairs within 3 km.")

ok_long = kanpur_long[kanpur_long["flag"] == "ok"]
wide_ok = ok_long.pivot(index="timestamp_utc", columns="sensor_id", values="pm25")
wide_ok.index = pd.to_datetime(wide_ok.index)

july_mask = wide_ok.index.month == 7
aug_mask = wide_ok.index.month == 8

pair_july_x, pair_july_y = [], []
pair_aug_x, pair_aug_y = [], []
for id10, id8, _ in pairs:
    if id10 in wide_ok.columns and id8 in wide_ok.columns:
        sub_jul = wide_ok.loc[july_mask, [id10, id8]].dropna()
        sub_aug = wide_ok.loc[aug_mask, [id10, id8]].dropna()
        pair_july_x.append(sub_jul[id10].values)
        pair_july_y.append(sub_jul[id8].values)
        pair_aug_x.append(sub_aug[id10].values)
        pair_aug_y.append(sub_aug[id8].values)

X_jul = np.concatenate(pair_july_x).reshape(-1, 1)
y_jul = np.concatenate(pair_july_y)
X_aug = np.concatenate(pair_aug_x).reshape(-1, 1)
y_aug = np.concatenate(pair_aug_y)

cal_model = Ridge(alpha=1.0).fit(X_jul, y_jul)
y_aug_pred = cal_model.predict(X_aug)

rmse_before, mae_before = compute_metrics(y_aug, X_aug.ravel())
rmse_after, mae_after = compute_metrics(y_aug, y_aug_pred)
print(f"Calibration on August: Before RMSE={rmse_before:.2f}, MAE={mae_before:.2f} | After RMSE={rmse_after:.2f}, MAE={mae_after:.2f}")

ok_ist = wide_ok.copy()
ok_ist.index = ok_ist.index + pd.Timedelta(hours=5, minutes=30)
diurnal_kanpur = ok_ist.mean(axis=1).groupby(ok_ist.index.hour).mean()

plt.figure(figsize=(7, 4))
plt.plot(diurnal_kanpur.index, diurnal_kanpur.values, marker="o", linewidth=2, color="teal")
plt.title("Kanpur Clean Network Average Daily Cycle (Jul-Aug 2026, IST)")
plt.xlabel("Hour of Day (IST)")
plt.ylabel("PM2.5 (ug/m3)")
plt.xticks(range(0, 24, 2))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("kanpur_daily_cycle.png", dpi=150)
plt.close()

# =====================================================================
# PART 1: REQUIRED BASELINES (BIHAR)
# =====================================================================
print("\n=== PART 1: REQUIRED BASELINES (BIHAR) ===")
bihar_path = "data/bihar_pm25_hourly_jan_nov_2024.csv" if os.path.exists("data/bihar_pm25_hourly_jan_nov_2024.csv") else "bihar_pm25_hourly_jan_nov_2024.csv"
stat_path = "data/bihar_stations.csv" if os.path.exists("data/bihar_stations.csv") else "bihar_stations.csv"

W = pd.read_csv(bihar_path, index_col="timestamp", parse_dates=True)
W.columns = W.columns.astype(str)
stations = pd.read_csv(stat_path, dtype={"sensor_id": str}).set_index("sensor_id")
assert list(stations.index) == list(W.columns)

stations["x_km"], stations["y_km"] = to_km(stations["longitude"].values, stations["latitude"].values)
coords_km = stations[["x_km", "y_km"]].values
dist_matrix = np.sqrt(((coords_km[:, None, :] - coords_km[None, :, :]) ** 2).sum(axis=2))

nn10_idx = np.argsort(dist_matrix, axis=1)[:, 1:11]
nn25_idx = np.argsort(dist_matrix, axis=1)[:, 1:26]
nn5_idx  = np.argsort(dist_matrix, axis=1)[:, 1:6]

noon_times = W.index[W.index.hour == 12]
W_vals = W.values
time_to_row = {t: i for i, t in enumerate(W.index)}

def build_part1_features_for_issue(row_idx, issue_ts, lead_hours=24):
    lags_24 = W_vals[row_idx - 23 : row_idx + 1, :][::-1, :].T
    cur_vals = W_vals[row_idx, :]
    nn10_at_t = cur_vals[nn10_idx].mean(axis=1, keepdims=True)
    mean_24_per_stat = lags_24.mean(axis=1)
    nn10_24h = mean_24_per_stat[nn10_idx].mean(axis=1, keepdims=True)
    net_mean_t = np.full((468, 1), cur_vals.mean())
    d = (issue_ts.floor("D") - pd.Timestamp("2024-01-01")).days
    sin_d = np.full((468, 1), np.sin(2.0 * np.pi * d / 365.0))
    cos_d = np.full((468, 1), np.cos(2.0 * np.pi * d / 365.0))
    return np.hstack([lags_24, nn10_at_t, nn10_24h, net_mean_t, sin_d, cos_d])

X_train_p1, y_train_p1 = [], []
X_val_p1, y_val_p1, val_target_dates, persistence_val = [], [], [], []

for issue_ts in noon_times:
    target_ts = issue_ts + pd.Timedelta(hours=24)
    if target_ts not in time_to_row:
        continue
    r_issue = time_to_row[issue_ts]
    r_target = time_to_row[target_ts]
    if r_issue < 23:
        continue
    X_day = build_part1_features_for_issue(r_issue, issue_ts)
    y_day = W_vals[r_target, :]
    if target_ts <= pd.Timestamp("2024-08-31 23:59:00"):
        X_train_p1.append(X_day)
        y_train_p1.append(y_day)
    elif pd.Timestamp("2024-09-01 00:00:00") <= target_ts <= pd.Timestamp("2024-11-30 23:59:00"):
        X_val_p1.append(X_day)
        y_val_p1.append(y_day)
        persistence_val.append(W_vals[r_issue, :])
        val_target_dates.append(target_ts)

X_train_p1 = np.vstack(X_train_p1)
y_train_p1 = np.concatenate(y_train_p1)
X_val_p1 = np.vstack(X_val_p1)
y_val_p1 = np.concatenate(y_val_p1)
persistence_val = np.concatenate(persistence_val)

print(f"Part 1 Training rows: {X_train_p1.shape[0]} ({X_train_p1.shape[0]//468} days x 468 stations)")
print(f"Part 1 Validation rows: {X_val_p1.shape[0]} ({X_val_p1.shape[0]//468} days x 468 stations)")

ridge_p1 = Ridge(alpha=1.0).fit(X_train_p1, y_train_p1)
pred_val_p1 = np.clip(ridge_p1.predict(X_val_p1), 0.0, None)

val_months = np.repeat([ts.month for ts in val_target_dates], 468)

def print_eval_table(name, y_true, y_pred, months):
    rmse_all, mae_all = compute_metrics(y_true, y_pred)
    row_str = f"{name:<22} | Overall: RMSE={rmse_all:6.2f}, MAE={mae_all:6.2f}"
    for m, m_name in [(9, "Sep"), (10, "Oct"), (11, "Nov")]:
        mask = months == m
        r_m, a_m = compute_metrics(y_true[mask], y_pred[mask])
        row_str += f" | {m_name}: RMSE={r_m:6.2f}, MAE={a_m:6.2f}"
    print(row_str)

print_eval_table("Persistence Baseline", y_val_p1, persistence_val, val_months)
print_eval_table("Part 1 Ridge (a=1.0)", y_val_p1, pred_val_p1, val_months)

# =====================================================================
# PART 2: IMPROVED FORECAST & ABLATION STUDY
# =====================================================================
print("\n=== PART 2: IMPROVED FORECAST & ABLATION STUDY ===")
train_end_ts = pd.Timestamp("2024-08-31 12:00:00")
W_train_only = W.loc[:train_end_ts]

stat_train_mean = W_train_only.mean(axis=0).values[:, None]
stat_train_std  = W_train_only.std(axis=0).values[:, None]

noon_train_matrix = W_train_only[W_train_only.index.hour == 12].values.T
scaler_pca = StandardScaler()
noon_train_scaled = scaler_pca.fit_transform(noon_train_matrix)
pca_spatial = PCA(n_components=3, random_state=42)
stat_pca_embeds = pca_spatial.fit_transform(noon_train_scaled)

kmeans_spatial = KMeans(n_clusters=6, random_state=42, n_init=10)
stat_clusters = kmeans_spatial.fit_predict(coords_km)

def build_part2_feature_groups(row_idx, issue_ts, stat_mean_vec, stat_pca_mat):
    lags_24 = W_vals[row_idx - 23 : row_idx + 1, :][::-1, :].T
    d = (issue_ts.floor("D") - pd.Timestamp("2024-01-01")).days
    dow = issue_ts.dayofweek
    g1_base = np.hstack([
        lags_24,
        np.full((468, 1), np.sin(2.0 * np.pi * d / 365.0)),
        np.full((468, 1), np.cos(2.0 * np.pi * d / 365.0)),
        np.full((468, 1), np.sin(2.0 * np.pi * dow / 7.0)),
        np.full((468, 1), np.cos(2.0 * np.pi * dow / 7.0)),
    ])
    
    noon_lags = np.column_stack([W_vals[row_idx - 24 * k, :] for k in range(1, 8)])
    mean_48h  = W_vals[row_idx - 47 : row_idx + 1, :].mean(axis=0)[:, None]
    mean_72h  = W_vals[row_idx - 71 : row_idx + 1, :].mean(axis=0)[:, None]
    mean_168h = W_vals[row_idx - 167 : row_idx + 1, :].mean(axis=0)[:, None]
    std_24h   = lags_24.std(axis=1, keepdims=True)
    min_24h   = lags_24.min(axis=1, keepdims=True)
    max_24h   = lags_24.max(axis=1, keepdims=True)
    g2_multiday = np.hstack([noon_lags, mean_48h, mean_72h, mean_168h, std_24h, min_24h, max_24h])
    
    cur_t = W_vals[row_idx, :][:, None]
    t_minus_3  = W_vals[row_idx - 3, :][:, None]
    t_minus_6  = W_vals[row_idx - 6, :][:, None]
    t_minus_12 = W_vals[row_idx - 12, :][:, None]
    t_minus_24 = W_vals[row_idx - 24, :][:, None]
    t_minus_48 = W_vals[row_idx - 48, :][:, None]
    mean_prev24 = W_vals[row_idx - 47 : row_idx - 23, :].mean(axis=0)[:, None]
    g3_trends = np.hstack([
        cur_t - t_minus_3, cur_t - t_minus_6, cur_t - t_minus_12,
        cur_t - t_minus_24, t_minus_24 - t_minus_48, lags_24.mean(axis=1, keepdims=True) - mean_prev24
    ])
    
    cur_flat = W_vals[row_idx, :]
    m24_flat = lags_24.mean(axis=1)
    nn5_t    = cur_flat[nn5_idx].mean(axis=1, keepdims=True)
    nn10_t   = cur_flat[nn10_idx].mean(axis=1, keepdims=True)
    nn25_t   = cur_flat[nn25_idx].mean(axis=1, keepdims=True)
    nn5_24h  = m24_flat[nn5_idx].mean(axis=1, keepdims=True)
    nn10_24h = m24_flat[nn10_idx].mean(axis=1, keepdims=True)
    nn25_24h = m24_flat[nn25_idx].mean(axis=1, keepdims=True)
    spatial_anomaly = cur_t - nn10_t
    cluster_means = np.zeros((468, 1))
    for c_id in range(6):
        c_mask = stat_clusters == c_id
        cluster_means[c_mask, 0] = cur_flat[c_mask].mean()
    g4_spatial = np.hstack([nn5_t, nn10_t, nn25_t, nn5_24h, nn10_24h, nn25_24h, spatial_anomaly, cluster_means])
    
    net_t = np.full((468, 1), cur_flat.mean())
    net_std_t = np.full((468, 1), cur_flat.std())
    net_24h = np.full((468, 1), m24_flat.mean())
    net_prev24h = np.full((468, 1), mean_prev24.mean())
    net_trend_24h = np.full((468, 1), cur_flat.mean() - W_vals[row_idx - 24, :].mean())
    net_7d = np.full((468, 1), mean_168h.mean())
    g5_network = np.hstack([net_t, net_std_t, net_24h, net_prev24h, net_trend_24h, net_7d])
    
    log_cur  = np.log1p(np.maximum(0.0, cur_t))
    log_m24  = np.log1p(np.maximum(0.0, lags_24.mean(axis=1, keepdims=True)))
    log_nn10 = np.log1p(np.maximum(0.0, nn10_t))
    log_net  = np.log1p(np.maximum(0.0, net_t))
    g6_nonlin_stat = np.hstack([log_cur, log_m24, log_nn10, log_net, stat_mean_vec, stat_pca_mat])
    
    return {
        "G1_Base24h_Season": g1_base,
        "G2_MultiDay_Rolling": g2_multiday,
        "G3_Trends_Momentum": g3_trends,
        "G4_Spatial_MultiRadius": g4_spatial,
        "G5_Network_Regime": g5_network,
        "G6_Log_StationPCA": g6_nonlin_stat
    }

train_groups_list, y_train_p2 = [], []
val_groups_list, y_val_p2 = [], []

for issue_ts in noon_times:
    target_ts = issue_ts + pd.Timedelta(hours=24)
    if target_ts not in time_to_row:
        continue
    r_issue = time_to_row[issue_ts]
    r_target = time_to_row[target_ts]
    if r_issue < 168:
        continue
    grp_dict = build_part2_feature_groups(r_issue, issue_ts, stat_train_mean, stat_pca_embeds)
    y_day = W_vals[r_target, :]
    if target_ts <= pd.Timestamp("2024-08-31 23:59:00"):
        train_groups_list.append(grp_dict)
        y_train_p2.append(y_day)
    elif pd.Timestamp("2024-09-01 00:00:00") <= target_ts <= pd.Timestamp("2024-11-30 23:59:00"):
        val_groups_list.append(grp_dict)
        y_val_p2.append(y_day)

group_names = list(train_groups_list[0].keys())
X_train_groups = {g: np.vstack([d[g] for d in train_groups_list]) for g in group_names}
X_val_groups   = {g: np.vstack([d[g] for d in val_groups_list]) for g in group_names}
y_train_p2 = np.concatenate(y_train_p2)
y_val_p2   = np.concatenate(y_val_p2)

X_train_full = np.hstack([X_train_groups[g] for g in group_names])
X_val_full   = np.hstack([X_val_groups[g] for g in group_names])

scaler_p2 = StandardScaler()
X_train_scaled = scaler_p2.fit_transform(X_train_full)
X_val_scaled   = scaler_p2.transform(X_val_full)

best_alpha = 1000.0
final_ridge_p2 = Ridge(alpha=best_alpha).fit(X_train_scaled, y_train_p2)
pred_val_p2 = np.clip(final_ridge_p2.predict(X_val_scaled), 0.0, None)
best_val_rmse, _ = compute_metrics(y_val_p2, pred_val_p2)

print_eval_table("Part 2 Improved Ridge", y_val_p2, pred_val_p2, val_months)

# Run Tree Ensemble without threading crash
hgb = HistGradientBoostingRegressor(max_iter=100, max_depth=5, learning_rate=0.08, random_state=42)
hgb.fit(X_train_scaled[::2], y_train_p2[::2])
hgb_train_rmse, _ = compute_metrics(y_train_p2[::2], np.clip(hgb.predict(X_train_scaled[::2]), 0, None))
hgb_val_rmse, hgb_val_mae = compute_metrics(y_val_p2, np.clip(hgb.predict(X_val_scaled), 0, None))
print(f"Tree Ensemble (GBR) -> Train RMSE: {hgb_train_rmse:.2f} | Val RMSE: {hgb_val_rmse:.2f}, Val MAE: {hgb_val_mae:.2f}")

print("\n--- Ablation Study (Drop-One-Group at a time) ---")
print(f"{'Dropped Group':<26} | {'Num Feats':<9} | {'Val RMSE':<8} | {'Delta RMSE':<10}")
for g_drop in group_names:
    keep_names = [g for g in group_names if g != g_drop]
    X_tr_sub = np.hstack([X_train_groups[g] for g in keep_names])
    X_va_sub = np.hstack([X_val_groups[g] for g in keep_names])
    sc_sub = StandardScaler()
    X_tr_sub_s = sc_sub.fit_transform(X_tr_sub)
    X_va_sub_s = sc_sub.transform(X_va_sub)
    m_sub = Ridge(alpha=best_alpha).fit(X_tr_sub_s, y_train_p2)
    p_sub = np.clip(m_sub.predict(X_va_sub_s), 0.0, None)
    r_sub, _ = compute_metrics(y_val_p2, p_sub)
    delta = r_sub - best_val_rmse
    print(f"{g_drop:<26} | {X_train_groups[g_drop].shape[1]:<9} | {r_sub:8.3f} | {delta:+10.3f}")

# =====================================================================
# PART 3: LEAD TIME ANALYSIS (1h, 3h, 6h, 12h, 24h)
# =====================================================================
print("\n=== PART 3: LEAD TIME ANALYSIS ===")
leads = [1, 3, 6, 12, 24]
lead_results = {ld: {} for ld in leads}

for ld in leads:
    X_tr_l1, y_tr_l1, X_va_l1, y_va_l1, pers_va = [], [], [], [], []
    X_tr_l2, X_va_l2 = [], []
    for target_ts in noon_times:
        issue_ts = target_ts - pd.Timedelta(hours=ld)
        if issue_ts not in time_to_row or target_ts not in time_to_row:
            continue
        r_issue = time_to_row[issue_ts]
        r_target = time_to_row[target_ts]
        if r_issue < 168:
            continue
        x1 = build_part1_features_for_issue(r_issue, issue_ts, lead_hours=ld)
        g2_dict = build_part2_feature_groups(r_issue, issue_ts, stat_train_mean, stat_pca_embeds)
        x2 = np.hstack([g2_dict[g] for g in group_names])
        y_t = W_vals[r_target, :]
        if target_ts <= pd.Timestamp("2024-08-31 23:59:00"):
            X_tr_l1.append(x1); X_tr_l2.append(x2); y_tr_l1.append(y_t)
        elif pd.Timestamp("2024-09-01 00:00:00") <= target_ts <= pd.Timestamp("2024-11-30 23:59:00"):
            X_va_l1.append(x1); X_va_l2.append(x2); y_va_l1.append(y_t)
            pers_va.append(W_vals[r_issue, :])
            
    X_tr_l1 = np.vstack(X_tr_l1); y_tr_l1 = np.concatenate(y_tr_l1)
    X_va_l1 = np.vstack(X_va_l1); y_va_l1 = np.concatenate(y_va_l1)
    pers_va = np.concatenate(pers_va)
    
    r_pers, m_pers = compute_metrics(y_va_l1, pers_va)
    
    m1 = Ridge(alpha=1.0).fit(X_tr_l1, y_tr_l1)
    p1 = np.clip(m1.predict(X_va_l1), 0.0, None)
    r_p1, m_p1 = compute_metrics(y_va_l1, p1)
    
    sc_l2 = StandardScaler()
    X_tr_l2_s = sc_l2.fit_transform(np.vstack(X_tr_l2))
    X_va_l2_s = sc_l2.transform(np.vstack(X_va_l2))
    m2 = Ridge(alpha=best_alpha).fit(X_tr_l2_s, y_tr_l1)
    p2 = np.clip(m2.predict(X_va_l2_s), 0.0, None)
    r_p2, m_p2 = compute_metrics(y_va_l1, p2)
    
    lead_results[ld] = {"Persistence": r_pers, "Part1_Ridge": r_p1, "Part2_Model": r_p2,
                        "MAE_Pers": m_pers, "MAE_P1": m_p1, "MAE_P2": m_p2}
    print(f"Lead {ld:2d}h | Persistence RMSE={r_pers:6.2f} (MAE={m_pers:5.2f}) | Part1 Ridge RMSE={r_p1:6.2f} | Part2 Model RMSE={r_p2:6.2f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(leads, [lead_results[l]["Persistence"] for l in leads], "o--", label="Persistence", color="crimson", lw=2)
axes[0].plot(leads, [lead_results[l]["Part1_Ridge"] for l in leads], "s-", label="Part 1 Ridge", color="royalblue", lw=2)
axes[0].plot(leads, [lead_results[l]["Part2_Model"] for l in leads], "^-", label="Part 2 Improved Model", color="darkgreen", lw=2)
axes[0].set_xlabel("Forecast Lead Time (Hours before 12:00 IST Target)")
axes[0].set_ylabel("Validation RMSE (ug/m3)")
axes[0].set_title("Validation RMSE vs. Forecast Lead Time")
axes[0].set_xticks(leads)
axes[0].grid(True, alpha=0.3)
axes[0].legend()

bihar_diurnal = W.mean(axis=1).groupby(W.index.hour).mean()
axes[1].plot(bihar_diurnal.index, bihar_diurnal.values, "o-", color="darkorange", lw=2)
axes[1].axvline(12, color="black", linestyle=":", label="Target Hour (12:00 IST)")
axes[1].set_xlabel("Hour of Day (IST)")
axes[1].set_ylabel("Mean PM2.5 (ug/m3)")
axes[1].set_title("Bihar Average Diurnal PM2.5 Cycle")
axes[1].set_xticks(range(0, 24, 3))
axes[1].grid(True, alpha=0.3)
axes[1].legend()
plt.tight_layout()
plt.savefig("lead_time_analysis.png", dpi=150)
plt.close()

# =====================================================================
# PART 4: FORECAST MAPS VS OBSERVED MAPS (IDW p=2)
# =====================================================================
print("\n=== PART 4: FORECAST MAPS VS OBSERVED MAPS ===")
grid_path = "data/bihar_grid_005deg.csv" if os.path.exists("data/bihar_grid_005deg.csv") else "bihar_grid_005deg.csv"
bound_path = "data/bihar_boundary.csv" if os.path.exists("data/bihar_boundary.csv") else "bihar_boundary.csv"

grid_df = pd.read_csv(grid_path)
bound_df = pd.read_csv(bound_path)

gx, gy = to_km(grid_df["longitude"].values, grid_df["latitude"].values)
sx, sy = stations["x_km"].values, stations["y_km"].values

d2_grid_stat = (gx[:, None] - sx[None, :]) ** 2 + (gy[:, None] - sy[None, :]) ** 2
d2_grid_stat = np.maximum(d2_grid_stat, 1e-12)
weights_idw = 1.0 / d2_grid_stat
weights_idw /= weights_idw.sum(axis=1, keepdims=True)

n_val_days = len(val_target_dates)
Y_obs_days  = y_val_p2.reshape(n_val_days, 468)
Y_mod_days  = pred_val_p2.reshape(n_val_days, 468)
Y_pers_days = persistence_val.reshape(n_val_days, 468)

Map_obs  = Y_obs_days @ weights_idw.T
Map_mod  = Y_mod_days @ weights_idw.T
Map_pers = Y_pers_days @ weights_idw.T

daily_stat_rmse_mod  = np.sqrt(np.mean((Y_mod_days - Y_obs_days) ** 2, axis=1))
daily_stat_rmse_pers = np.sqrt(np.mean((Y_pers_days - Y_obs_days) ** 2, axis=1))

daily_map_rmse_mod  = np.sqrt(np.mean((Map_mod - Map_obs) ** 2, axis=1))
daily_map_rmse_pers = np.sqrt(np.mean((Map_pers - Map_obs) ** 2, axis=1))

def pattern_corr(A, B):
    a_c = A - A.mean(axis=1, keepdims=True)
    b_c = B - B.mean(axis=1, keepdims=True)
    num = (a_c * b_c).sum(axis=1)
    den = np.sqrt((a_c ** 2).sum(axis=1) * (b_c ** 2).sum(axis=1))
    return num / np.maximum(den, 1e-12)

daily_pcorr_mod  = pattern_corr(Map_mod, Map_obs)
daily_pcorr_pers = pattern_corr(Map_pers, Map_obs)

print(f"Average across {n_val_days} Validation Days:")
print(f"  Persistence -> Station RMSE (daily avg): {daily_stat_rmse_pers.mean():.2f} (pooled: {np.sqrt(np.mean((Y_pers_days-Y_obs_days)**2)):.2f}) | Map RMSE: {daily_map_rmse_pers.mean():.2f} | Pattern Corr: {daily_pcorr_pers.mean():.4f}")
print(f"  Part2 Model -> Station RMSE (daily avg): {daily_stat_rmse_mod.mean():.2f} (pooled: {np.sqrt(np.mean((Y_mod_days-Y_obs_days)**2)):.2f}) | Map RMSE: {daily_map_rmse_mod.mean():.2f} | Pattern Corr: {daily_pcorr_mod.mean():.4f}")

idx_worst = int(np.argmax(daily_stat_rmse_mod))
idx_clean = int(np.argmin(Y_obs_days.mean(axis=1)))
mean_poll = Y_obs_days.mean(axis=1).copy()
mean_poll[idx_worst] = -1.0
idx_polluted = int(np.argmax(mean_poll))

selected_days = [
    ("Clean Day", idx_clean),
    ("Polluted Day", idx_polluted),
    ("Worst Model RMSE Day", idx_worst)
]

fig, axes = plt.subplots(3, 4, figsize=(18, 12))
for row_i, (label, d_idx) in enumerate(selected_days):
    dt_str = val_target_dates[d_idx].strftime("%d %b %Y 12:00 IST")
    obs_m = Map_obs[d_idx]
    mod_m = Map_mod[d_idx]
    per_m = Map_pers[d_idx]
    err_m = mod_m - obs_m
    
    vmin = min(obs_m.min(), mod_m.min(), per_m.min())
    vmax = max(obs_m.max(), mod_m.max(), per_m.max())
    emax = max(abs(err_m.min()), abs(err_m.max()))
    
    panels = [
        (obs_m, f"{label}: Observed\n({dt_str})", "YlOrRd", vmin, vmax),
        (mod_m, f"Part 2 Forecast\n(Stat RMSE={daily_stat_rmse_mod[d_idx]:.1f})", "YlOrRd", vmin, vmax),
        (per_m, f"Persistence Forecast\n(Stat RMSE={daily_stat_rmse_pers[d_idx]:.1f})", "YlOrRd", vmin, vmax),
        (err_m, f"Forecast - Observed\n(Map RMSE={daily_map_rmse_mod[d_idx]:.1f})", "coolwarm", -emax, emax)
    ]
    for col_i, (vals_g, title_s, cmap_s, v0, v1) in enumerate(panels):
        ax = axes[row_i, col_i]
        sc = ax.scatter(grid_df["longitude"], grid_df["latitude"], c=vals_g, cmap=cmap_s, vmin=v0, vmax=v1, s=6, marker="s")
        ax.plot(bound_df["longitude"], bound_df["latitude"], color="black", linewidth=1.0)
        ax.scatter(stations["longitude"], stations["latitude"], color="black", s=2, alpha=0.5)
        ax.set_title(title_s, fontsize=9.5)
        ax.set_xlabel("Longitude (deg E)", fontsize=8)
        if col_i == 0:
            ax.set_ylabel("Latitude (deg N)", fontsize=8)
        cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("PM2.5 (ug/m3)", fontsize=7)

plt.tight_layout()
plt.savefig("part4_comparison_maps.png", dpi=150)
plt.close()

# =====================================================================
# PART 5: REFIT FINAL MODEL ON ALL TARGETS UP TO 30 NOV
# =====================================================================
print("\n=== PART 5: REFITTING ON ALL DATA UP TO 30 NOV ===")
stat_full_mean = W.mean(axis=0).values[:, None]
noon_full_matrix = W[W.index.hour == 12].values.T
scaler_pca_full = StandardScaler()
stat_pca_full = PCA(n_components=3, random_state=42).fit_transform(scaler_pca_full.fit_transform(noon_full_matrix))

X_all_groups = []
y_all_nov = []
for issue_ts in noon_times:
    target_ts = issue_ts + pd.Timedelta(hours=24)
    if target_ts not in time_to_row:
        continue
    r_issue = time_to_row[issue_ts]
    r_target = time_to_row[target_ts]
    if r_issue < 168:
        continue
    g_dict = build_part2_feature_groups(r_issue, issue_ts, stat_full_mean, stat_pca_full)
    X_all_groups.append(np.hstack([g_dict[g] for g in group_names]))
    y_all_nov.append(W_vals[r_target, :])

X_all_nov = np.vstack(X_all_groups)
y_all_nov = np.concatenate(y_all_nov)

scaler_final = StandardScaler()
X_all_scaled = scaler_final.fit_transform(X_all_nov)
model_final = Ridge(alpha=best_alpha).fit(X_all_scaled, y_all_nov)

artifact = {
    "model": model_final,
    "scaler": scaler_final,
    "nn5_idx": nn5_idx,
    "nn10_idx": nn10_idx,
    "nn25_idx": nn25_idx,
    "stat_clusters": stat_clusters,
    "stat_full_mean": stat_full_mean,
    "stat_pca_full": stat_pca_full,
    "sensor_ids": list(W.columns)
}
joblib.dump(artifact, "model.pkl")
print("Saved final refitted model artifact to model.pkl successfully!")