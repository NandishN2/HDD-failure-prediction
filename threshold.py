import pandas as pd
import lightgbm as lgb

data = pd.read_parquet("data/processed/features_2025.parquet")
val = data[data["date"].between("2025-07-01", "2025-08-31")].copy()

model = lgb.Booster(model_file="models/model.txt")
val["score"] = model.predict(val[model.feature_name()])
failing = set(val.loc[val["label"] == 1, "serial_number"])

for t in (0.5, 0.612, 0.7, 0.8, 0.9, 0.95):
    alerts = val[val["score"] >= t]
    alerted = set(alerts["serial_number"])
    hits = set(alerts.loc[alerts["label"] == 1, "serial_number"])
    precision = len(hits) / len(alerted) if alerted else 0
    print(f"threshold {t}: caught {len(hits)}/{len(failing)}, "
          f"false drives {len(alerted - failing)}, precision {precision:.0%}")