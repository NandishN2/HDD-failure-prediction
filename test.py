from zipfile import ZipFile
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score

cols = ["date", "serial_number", "model", "capacity_bytes", "failure"]
smart = [f"smart_{n}_raw" for n in (5, 9, 187, 188, 194, 197, 198)]
keys = ["serial_number", "date"]

parts = []
for q in (1, 2):
    with ZipFile(f"data/raw/archives/data_Q{q}_2026.zip") as z:
        for name in sorted(z.namelist()):
            if name.endswith(".csv") and "__MACOSX" not in name:
                with z.open(name) as f:
                    day = pd.read_csv(f, usecols=cols + smart)
                parts.append(day[day["model"] == "ST12000NM0008"])
                print(name)

df = pd.concat(parts, ignore_index=True)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(keys).reset_index(drop=True)

for days in (7, 30):
    past = df[keys + smart].copy()
    past["date"] += pd.Timedelta(days=days)
    old = df[keys].merge(past, on=keys, how="left")
    for c in smart:
        df[f"{c}_change_{days}d"] = df[c] - old[c]
    peak = df.set_index("date").groupby("serial_number")[smart].rolling(f"{days}D").max()
    for c in smart:
        df[f"{c}_max_{days}d"] = peak[c].to_numpy()

fail_date = df[df["failure"] == 1].groupby("serial_number")["date"].min()
to_fail = (df["serial_number"].map(fail_date) - df["date"]).dt.days
last_seen = df.groupby("serial_number")["date"].transform("max")
df["label"] = to_fail.between(1, 30).astype(int)

keep = df["date"] <= df["date"].max() - pd.Timedelta(days=30)
keep &= (df["label"] == 1) | ((last_seen - df["date"]).dt.days >= 30)
keep &= ~(to_fail <= 0)
test = df[keep].copy()

model = lgb.Booster(model_file="models/model.txt")
test["score"] = model.predict(test[model.feature_name()])
test["alert"] = test["score"] >= 0.612

failing = set(test.loc[test["label"] == 1, "serial_number"])
hits = test[test["alert"] & (test["label"] == 1)]
false_drives = set(test.loc[test["alert"], "serial_number"]) - failing
first = hits.groupby("serial_number")["date"].min()

print("Test AP:", round(average_precision_score(test["label"], test["score"]), 4))
print("SMART 197 AP:", round(average_precision_score(test["label"], test["smart_197_raw"].fillna(0)), 4))
print("Failed drives detected:", len(first), "of", len(failing))
print("False-alarm drives:", len(false_drives))
print("Median warning days:", (fail_date.loc[first.index] - first).dt.days.median())
print("Alerted drives:", test.loc[test["alert"], "serial_number"].nunique())