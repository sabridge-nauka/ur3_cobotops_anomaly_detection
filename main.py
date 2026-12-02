from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)


# Settings
DATA_PATH = Path("data/dataset_02052023.xlsx")
RANDOM_STATE = 42
BUFFER_K = 2
ALERT_Q = 0.95
Path("figures").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)


def parse_target(series):
    """Parse binary labels and preserve missing values as unknown."""
    values = series.astype("string").str.strip().str.lower()
    mapping = {"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}
    parsed = values.map(mapping)
    invalid = series.notna() & parsed.isna()
    if invalid.any():
        raise ValueError(f"Unexpected values in {series.name}: {series[invalid].unique().tolist()}")
    return parsed.astype("Int64")


def anomaly_scores(model, X):
    """Return scores where larger values indicate stronger anomalies."""
    if isinstance(model, LocalOutlierFactor):
        # novelty=True: score_samples is used only for unseen rows
        return -model.score_samples(X)
    return -model.decision_function(X)


def known_labels(y):
    mask = y.notna().to_numpy(dtype=bool)
    return mask, y.loc[mask].astype("int8").to_numpy()


def check_classes(y, split, event):
    if y.size == 0 or np.unique(y).size != 2:
        raise ValueError(f"{split} data for {event} must contain both known classes.")


def get_event_blocks(y_true):
    """Return a list of index arrays; each array = one contiguous positive run (one event)."""
    blocks = []
    i, n = 0, len(y_true)
    while i < n:
        if y_true[i] == 1:
            j = i
            while j < n and y_true[j] == 1:
                j += 1
            blocks.append(np.arange(i, j))
            i = j
        else:
            i += 1
    return blocks


def block_bootstrap_ap(y_true, scores, blocks, n_boot=2000, seed=RANDOM_STATE):
    """95% CI for AP via block bootstrap over events (normal points kept fixed)."""
    if len(blocks) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    normal_idx = np.flatnonzero(y_true == 0)
    aps = []
    for _ in range(n_boot):
        sampled = rng.integers(0, len(blocks), size=len(blocks))
        pos_idx = np.concatenate([blocks[b] for b in sampled])
        idx = np.concatenate([normal_idx, pos_idx])
        if y_true[idx].sum() == 0:
            continue
        aps.append(average_precision_score(y_true[idx], scores[idx]))
    if not aps:
        return float("nan"), float("nan")
    lo, hi = np.percentile(aps, [2.5, 97.5])
    return float(lo), float(hi)


def make_configs():
    """Return the nine predefined configurations with fresh estimators."""
    return [
        ("IsolationForest", IsolationForest(max_samples=128, random_state=RANDOM_STATE), "max_samples=128"),
        ("IsolationForest", IsolationForest(max_samples=256, random_state=RANDOM_STATE), "max_samples=256"),
        ("IsolationForest", IsolationForest(max_samples=512, random_state=RANDOM_STATE), "max_samples=512"),
        ("OneClassSVM", OneClassSVM(nu=0.02, kernel="rbf", gamma="scale"), "nu=0.02"),
        ("OneClassSVM", OneClassSVM(nu=0.05, kernel="rbf", gamma="scale"), "nu=0.05"),
        ("OneClassSVM", OneClassSVM(nu=0.10, kernel="rbf", gamma="scale"), "nu=0.10"),
        ("LOF", LocalOutlierFactor(n_neighbors=5, novelty=True), "k=5"),
        ("LOF", LocalOutlierFactor(n_neighbors=20, novelty=True), "k=20"),
        ("LOF", LocalOutlierFactor(n_neighbors=50, novelty=True), "k=50"),
    ]


# 1. Load and sort the dataset
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_excel(DATA_PATH, sheet_name="data")
required = {"Timestamp", "Robot_ProtectiveStop", "grip_lost", "Tool_current"}
missing = required.difference(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"].astype(str).str.strip('"'),
    format="mixed", utc=True, errors="coerce"
)
if df["Timestamp"].isna().any():
    raise ValueError("Missing or invalid timestamps found.")
df = df.sort_values("Timestamp", kind="stable").reset_index(drop=True)

# Preserve missing event labels instead of converting them to negatives
y_stop = parse_target(df["Robot_ProtectiveStop"])
y_grip = parse_target(df["grip_lost"])

features = [
    c for c in df.columns
    if c.startswith(("Current_", "Temperature_", "Speed_"))
] + ["Tool_current"]
if len(features) != 19:
    raise ValueError(f"Expected 19 sensor features, found {len(features)}: {features}")

print("Dataset size:", len(df))
print("Sensor features:", len(features))
print("Missing Protective Stop labels:", int(y_stop.isna().sum()))
print("Missing Grip Loss labels:", int(y_grip.isna().sum()))


# 2. Chronological 60/20/20 split
n = len(df)
train_end = int(n * 0.60)
val_end = int(n * 0.80)
train_region = np.arange(n) < train_end
val_region = (np.arange(n) >= train_end) & (np.arange(n) < val_end)
test_region = np.arange(n) >= val_end

positive_any = (
    y_stop.eq(1).fillna(False).to_numpy(dtype=bool)
    | y_grip.eq(1).fillna(False).to_numpy(dtype=bool)
)
unknown_any = (y_stop.isna() | y_grip.isna()).to_numpy(dtype=bool)
known_normal = (
    y_stop.notna() & y_grip.notna()
    & y_stop.eq(0).fillna(False) & y_grip.eq(0).fillna(False)
).to_numpy(dtype=bool)
buffer_sources = positive_any | unknown_any

# Exclude event/unknown-label neighborhoods from training
train_buffer = np.zeros(n, dtype=bool)
for i in np.flatnonzero(buffer_sources[:train_end]):
    train_buffer[max(0, i - BUFFER_K):min(train_end, i + BUFFER_K + 1)] = True
train_buffer[max(0, train_end - BUFFER_K):train_end] = True
train_mask = train_region & known_normal & ~train_buffer

# Validation threshold calibration also excludes event/unknown-label neighborhoods
val_buffer = np.zeros(n, dtype=bool)
for i in np.flatnonzero(buffer_sources[train_end:val_end]):
    i = train_end + i
    val_buffer[max(train_end, i - BUFFER_K):min(val_end, i + BUFFER_K + 1)] = True
val_normal = val_region & known_normal & ~val_buffer

if train_mask.sum() < 512:
    raise ValueError("Insufficient known-normal training observations.")
if val_normal.sum() == 0:
    raise ValueError("No stable known-normal validation observations for threshold calibration.")

print("\nData split:")
print("Known-normal training observations:", int(train_mask.sum()))
print("Validation observations:", int(val_region.sum()))
print("Known-normal validation calibration observations:", int(val_normal.sum()))
print("Test observations:", int(test_region.sum()))


# 3. Imputation and standardization, fitted on training data only
X_df = df[features].apply(pd.to_numeric, errors="coerce")
X_df = X_df.replace([np.inf, -np.inf], np.nan)
medians = X_df.loc[train_mask].median()
if medians.isna().any():
    raise ValueError("At least one feature has no valid training observations.")

# pandas fillna avoids modifying a read-only NumPy view.
X_all = X_df.fillna(medians).to_numpy(dtype=float)
if not np.isfinite(X_all).all():
    raise ValueError("Non-finite feature values remain after imputation.")

scaler = StandardScaler().fit(X_all[train_mask])
X_train = scaler.transform(X_all[train_mask])
X_val = scaler.transform(X_all[val_region])
X_test = scaler.transform(X_all[test_region])

# Targets are aligned with validation and test rows.
y_stop_val = y_stop.loc[val_region].reset_index(drop=True)
y_grip_val = y_grip.loc[val_region].reset_index(drop=True)
y_stop_test = y_stop.loc[test_region].reset_index(drop=True)
y_grip_test = y_grip.loc[test_region].reset_index(drop=True)
val_normal_local = val_normal[val_region]


# 4. Fit all configurations and select by validation AP
configs = make_configs()
validation_rows = []
fitted = {}

known_val_stop, y_val_stop = known_labels(y_stop_val)
known_val_grip, y_val_grip = known_labels(y_grip_val)
check_classes(y_val_stop, "Validation", "Protective Stop")
check_classes(y_val_grip, "Validation", "Grip Loss")

for model_name, model, config in configs:
    model.fit(X_train)
    val_scores = anomaly_scores(model, X_val)
    if not np.isfinite(val_scores).all():
        raise ValueError(f"Invalid validation scores for {model_name} ({config}).")

    # Calibrate the threshold using unseen, known-normal validation rows.
    threshold = float(np.quantile(val_scores[val_normal_local], ALERT_Q))

    ap_stop = average_precision_score(y_val_stop, val_scores[known_val_stop])
    ap_grip = average_precision_score(y_val_grip, val_scores[known_val_grip])
    validation_rows.append({
        "Model": model_name,
        "Configuration": config,
        "Validation_AP_ProtectiveStop": ap_stop,
        "Validation_AP_GripLoss": ap_grip,
        "Threshold": threshold,
        "N_calibration_normal": int(val_normal_local.sum()),
    })
    fitted[(model_name, config)] = {"model": model, "threshold": threshold}

validation = pd.DataFrame(validation_rows)
validation.to_csv("results/validation_metrics.csv", index=False)

best_configs = {}
for model_name in ["IsolationForest", "OneClassSVM", "LOF"]:
    candidates = validation[validation["Model"] == model_name]
    best = candidates.loc[candidates["Validation_AP_ProtectiveStop"].idxmax()]
    best_configs[model_name] = best["Configuration"]

print("\nSelected configurations (validation AP for Protective Stop):")
for model_name, config in best_configs.items():
    ap = validation.loc[
        (validation["Model"] == model_name)
        & (validation["Configuration"] == config),
        "Validation_AP_ProtectiveStop",
    ].iloc[0]
    print(f"{model_name}: {config}; validation AP={ap:.4f}")


# 5. Final evaluation on the untouched test period
events = {
    "Protective Stop": y_stop_test,
    "Grip Loss": y_grip_test,
}
test_scores = {}
result_rows = []

for model_name in ["IsolationForest", "OneClassSVM", "LOF"]:
    config = best_configs[model_name]
    model = fitted[(model_name, config)]["model"]
    threshold = fitted[(model_name, config)]["threshold"]
    scores_all = anomaly_scores(model, X_test)
    if not np.isfinite(scores_all).all():
        raise ValueError(f"Invalid test scores for {model_name}.")
    test_scores[model_name] = scores_all

    for event_name, y_event in events.items():
        known = y_event.notna().to_numpy(dtype=bool)
        y_true = y_event.loc[known].astype("int8").to_numpy()
        scores = scores_all[known]
        if y_true.size == 0 or np.unique(y_true).size != 2:
            raise ValueError(f"Test data for {event_name} must contain both known classes.")

        y_pred = (scores > threshold).astype("int8")
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

        # define event blocks and estimate 95% CI for AP via block bootstrap
        blocks = get_event_blocks(y_true)
        ci_low, ci_high = block_bootstrap_ap(y_true, scores, blocks)

        result_rows.append({
            "Model": model_name,
            "Configuration": config,
            "Event": event_name,
            "AP": average_precision_score(y_true, scores),
            "ROC_AUC": roc_auc_score(y_true, scores),
            "F1": f1_score(y_true, y_pred, zero_division=0),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "N_known": int(len(y_true)),
            "N_positive": int(y_true.sum()),
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
            "Threshold": threshold,
            # fields
            "N_events": len(blocks),
            "AP_CI_low": ci_low,
            "AP_CI_high": ci_high,
        })

results = pd.DataFrame(result_rows)
results.to_csv("results/final_test_metrics.csv", index=False)
print("\nFinal test results:")
print(results.round(4).to_string(index=False))

# compact summary of N_positive and N_events per event type
event_summary = results.groupby("Event").agg(
    N_positive=("N_positive", "first"),
    N_events=("N_events", "first"),
).reset_index()
event_summary.to_csv("results/test_event_summary.csv", index=False)
print("\nTest event summary:")
print(event_summary.to_string(index=False))


# 6. Figure 1: PR curves, arranged vertically
labels = {
    "IsolationForest": "Isolation Forest",
    "OneClassSVM": "One-Class SVM",
    "LOF": "LOF",
}
fig, axes = plt.subplots(2, 1, figsize=(7, 9), sharex=True, sharey=True)

for ax, (event_name, y_event) in zip(axes, events.items()):
    known = y_event.notna().to_numpy(dtype=bool)
    y_true = y_event.loc[known].astype("int8").to_numpy()
    for model_name in ["IsolationForest", "OneClassSVM", "LOF"]:
        scores = test_scores[model_name][known]
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        ax.plot(recall, precision, label=f"{labels[model_name]} (AP={ap:.3f})")

    baseline = float(y_true.mean())
    ax.axhline(baseline, color="gray", linestyle="--", label=f"Baseline ({baseline:.3f})")
    ax.set_title(f"Precision-Recall Curve - {event_name}")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

axes[-1].set_xlabel("Recall")
fig.tight_layout()
fig.savefig("figures/pr_curves_best.png", dpi=300, bbox_inches="tight")
plt.close(fig)


# 7. Figure 2: AP and F1 bar charts
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
model_order = ["IsolationForest", "OneClassSVM", "LOF"]
event_order = ["Protective Stop", "Grip Loss"]

for ax, metric in zip(axes, ["AP", "F1"]):
    pivot = results.pivot(index="Model", columns="Event", values=metric)
    pivot = pivot.reindex(index=model_order, columns=event_order)
    pivot = pivot.rename(index=labels)
    pivot.plot(kind="bar", ax=ax, rot=0)
    ax.set_title(f"{metric} (Selected Configuration)")
    ax.set_xlabel("Model")
    ax.set_ylabel(metric)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(title="Event", fontsize=8)

fig.tight_layout()
fig.savefig("figures/metrics_bar_best.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("\nSaved:")
print("results/validation_metrics.csv")
print("results/final_test_metrics.csv")
print("results/test_event_summary.csv")
print("figures/pr_curves_best.png")
print("figures/metrics_bar_best.png")