import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
FEATURES = ["message_rate", "timing_jitter_ms", "sensor_delta", "auth_failures", "network_error_rate"]
LABELS = {"message_rate": ("Network message activity", "Synthetic message-rate units"),
          "timing_jitter_ms": ("Communication timing variation", "Milliseconds"),
          "sensor_delta": ("Sensor reading variation", "Synthetic sensor-delta units"),
          "auth_failures": ("Authentication failures", "Simulated count"),
          "network_error_rate": ("Network error-rate feature", "Synthetic fraction")}
SCENARIOS = {
    "Normal vehicle communication": "Select a normal-labeled event from the held-out synthetic dataset. The model may still flag it.",
    "Abnormal network traffic": "Select a synthetic network anomaly. The model prediction is independent of this selection.",
    "Sensor data anomaly": "Select a synthetic sensor anomaly. The model prediction is independent of this selection.",
}
STAGES = [("📥", "Ingest", "Load the selected synthetic event"),
          ("🔎", "Validate", "Check required fields and numeric values"),
          ("🧠", "Detect", "Retrieve the trained model's holdout prediction"),
          ("🛡️", "Assess", "Compare telemetry to normal synthetic baselines"),
          ("📋", "Recommend", "Translate evidence into an analyst recommendation"),
          ("💾", "Record", "Prepare reproducible result and CSV/JSON exports")]

def make_data(seed, count, fraction):
    rng = np.random.default_rng(seed)
    labels = (rng.random(count) < fraction).astype(int)
    data = pd.DataFrame({
        "message_rate": rng.normal(65, 9, count).clip(1),
        "timing_jitter_ms": rng.gamma(2, 1.5, count),
        "sensor_delta": abs(rng.normal(0.8, 0.35, count)),
        "auth_failures": rng.poisson(0.3, count),
        "network_error_rate": rng.beta(1.5, 25, count),
    })
    idx = np.flatnonzero(labels)
    kinds = rng.choice(["network", "sensor"], len(idx))
    net = idx[kinds == "network"]
    sensor = idx[kinds == "sensor"]
    data["kind"] = "normal"
    data.loc[net, "kind"] = "network"
    data.loc[sensor, "kind"] = "sensor"
    data.loc[net, "message_rate"] += rng.normal(55, 15, len(net))
    data.loc[net, "timing_jitter_ms"] += rng.uniform(6, 20, len(net))
    data.loc[sensor, "sensor_delta"] += rng.uniform(2, 5, len(sensor))
    data.loc[net, "auth_failures"] += rng.integers(2, 8, len(net))
    data.loc[net, "network_error_rate"] += rng.uniform(0.12, 0.45, len(net))
    data["synthetic_label"] = labels
    data.insert(0, "event_id", np.arange(1, count + 1))
    return data

def evaluate(seed, count, fraction, contamination):
    data = make_data(seed, count, fraction)
    train_idx, test_idx = train_test_split(np.arange(len(data)), test_size=0.30,
                                           random_state=seed, stratify=data["synthetic_label"])
    scaler = StandardScaler().fit(data.iloc[train_idx][FEATURES])
    model = IsolationForest(n_estimators=150, contamination=contamination, random_state=seed)
    model.fit(scaler.transform(data.iloc[train_idx][FEATURES]))
    holdout = data.iloc[test_idx].copy().reset_index(drop=True)
    x = scaler.transform(holdout[FEATURES])
    holdout["flagged"] = (model.predict(x) == -1).astype(int)
    holdout["anomaly_score"] = -model.decision_function(x)
    normal_train = data.iloc[train_idx].loc[data.iloc[train_idx]["synthetic_label"] == 0, FEATURES]
    baseline = normal_train.agg(["mean", "std"]).to_dict()
    truth, pred = holdout["synthetic_label"], holdout["flagged"]
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
    metrics = {"precision": float(precision_score(truth, pred, zero_division=0)),
               "recall": float(recall_score(truth, pred, zero_division=0)),
               "f1": float(f1_score(truth, pred, zero_division=0)),
               "true_positives": int(tp), "false_positives": int(fp),
               "false_negatives": int(fn), "true_negatives": int(tn)}
    return holdout, baseline, metrics

def select_event(holdout, scenario):
    if scenario == "Normal vehicle communication":
        pool = holdout[holdout["synthetic_label"] == 0]
        return pool.sort_values("event_id").iloc[0].to_dict() if not pool.empty else None
    if scenario == "Abnormal network traffic":
        pool = holdout[holdout["kind"] == "network"]
        return pool.sort_values("event_id").iloc[0].to_dict() if not pool.empty else None
    pool = holdout[holdout["kind"] == "sensor"]
    return pool.sort_values("event_id").iloc[0].to_dict() if not pool.empty else None

def validate_event(event):
    missing = [k for k in FEATURES if k not in event]
    if missing: raise ValueError("Missing telemetry features: " + ", ".join(missing))
    if not all(np.isfinite(float(event[k])) for k in FEATURES):
        raise ValueError("Telemetry contains non-finite values")
    if any(float(event[k]) < 0 for k in FEATURES):
        raise ValueError("Telemetry contains a negative value")
    return True

