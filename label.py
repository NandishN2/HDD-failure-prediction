import pandas as pd

df = pd.read_parquet("data/processed/drives_Q1_2025.parquet")
df["date"] = pd.to_datetime(df["date"])

fail_date = df[df["failure"] == 1].groupby("serial_number")["date"].min()
df["days_to_failure"] = (df["serial_number"].map(fail_date) - df["date"]).dt.days
df["last_seen"] = df.groupby("serial_number")["date"].transform("max")

df["label"] = df["days_to_failure"].between(1, 30).astype(int)

# keep only rows where we can know the answer
cutoff = df["date"].max() - pd.Timedelta(days=30)
observed = (df["last_seen"] - df["date"]).dt.days >= 30
keep = (df["date"] <= cutoff) & ((df["label"] == 1) | observed)
keep &= ~(df["days_to_failure"] <= 0)   # drop failure day and later

out = df[keep].drop(columns=["days_to_failure", "last_seen", "failure"])
out.to_parquet("data/processed/labeled_Q1_2025.parquet", index=False)

print("Rows:", len(out))
print("Positive rows:", out["label"].sum())
print("Drives with a positive row:", out.loc[out["label"] == 1, "serial_number"].nunique())
print("Last date:", out["date"].max().date())