import pandas as pd

df = pd.read_parquet("data/processed/drives_2025.parquet")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["serial_number", "date"]).reset_index(drop=True)

smart = [f"smart_{n}_raw" for n in (5, 9, 187, 188, 194, 197, 198)]
keys = ["serial_number", "date"]

for days in (7, 30):
    # change compared with the value `days` ago
    past = df[keys + smart].copy()
    past["date"] += pd.Timedelta(days=days)
    old = df[keys].merge(past, on=keys, how="left")
    for c in smart:
        df[f"{c}_change_{days}d"] = df[c] - old[c]

    # highest value in the last `days` days, including today
    peak = df.set_index("date").groupby("serial_number")[smart].rolling(f"{days}D").max()
    for c in smart:
        df[f"{c}_max_{days}d"] = peak[c].to_numpy()

labels = pd.read_parquet("data/processed/labeled_2025.parquet",
                         columns=keys + ["label"])
data = df.drop(columns=["failure", "model"]).merge(labels, on=keys)
data.to_parquet("data/processed/features_2025.parquet", index=False)

print("Rows:", len(data))
print("Positive rows:", data["label"].sum())
print("Features:", data.shape[1] - 3)