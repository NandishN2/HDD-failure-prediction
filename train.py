from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, precision_recall_curve

data = pd.read_parquet("data/processed/features_2025.parquet")
X_cols = [c for c in data.columns if c not in ("serial_number", "date", "label")]

train = data[data["date"] <= "2025-05-31"]
val = data[data["date"].between("2025-07-01", "2025-08-31")].copy()

# downsample healthy rows in training only
pos = train[train["label"] == 1]
neg = train[train["label"] == 0].sample(n=len(pos) * 50, random_state=42)
train = pd.concat([pos, neg])

model = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.05,
                           random_state=42, metric="average_precision")
model.fit(train[X_cols], train["label"],
          eval_set=[(val[X_cols], val["label"])],
          callbacks=[lgb.early_stopping(30)])

val["score"] = model.predict_proba(val[X_cols])[:, 1]
p, r, t = precision_recall_curve(val["label"], val["score"])
f1 = 2 * p * r / (p + r + 1e-12)
threshold = t[np.argmax(f1[:-1])]
val["alert"] = val["score"] >= threshold

failing = set(val.loc[val["label"] == 1, "serial_number"])
hits = val[val["alert"] & (val["label"] == 1)]
false_drives = set(val.loc[val["alert"], "serial_number"]) - failing

raw = pd.read_parquet("data/processed/drives_2025.parquet",
                      columns=["serial_number", "date", "failure"])
fail_date = pd.to_datetime(raw[raw["failure"] == 1].set_index("serial_number")["date"])
first = hits.groupby("serial_number")["date"].min()
warning = (fail_date.loc[first.index] - first).dt.days

print("Validation AP:", round(average_precision_score(val["label"], val["score"]), 4))
print("SMART 197 AP:", round(average_precision_score(val["label"], val["smart_197_raw"].fillna(0)), 4))
print("Threshold:", round(float(threshold), 4))
print("Failed drives detected:", len(first), "of", len(failing))
print("False-alarm drives:", len(false_drives))
print("Median warning days:", warning.median())

Path("models").mkdir(exist_ok=True)
model.booster_.save_model("models/model.txt")