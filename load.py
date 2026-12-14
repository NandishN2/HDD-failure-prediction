from pathlib import Path
from zipfile import ZipFile
import pandas as pd

ZIP_PATH = Path("data/raw/archives/data_Q1_2025.zip")

cols = ["date", "serial_number", "model", "capacity_bytes", "failure",
        "smart_5_raw", "smart_9_raw", "smart_187_raw", "smart_188_raw",
        "smart_194_raw", "smart_197_raw", "smart_198_raw"]

parts = []
for q in (1, 2, 3):
    with ZipFile(f"data/raw/archives/data_Q{q}_2025.zip") as z:
        names = sorted(n for n in z.namelist()
                       if n.endswith(".csv") and "__MACOSX" not in n)
        for name in names:
            with z.open(name) as f:
                day = pd.read_csv(f, usecols=cols)
            parts.append(day[day["model"] == "ST12000NM0008"])
            print(name)

df = pd.concat(parts, ignore_index=True)
Path("data/processed").mkdir(parents=True, exist_ok=True)
df.to_parquet("data/processed/drives_Q1_2025.parquet", index=False)

print("Rows:", len(df))
print("Drives:", df["serial_number"].nunique())
print("Failures:", int(df["failure"].sum()))
print("Dates:", df["date"].min(), "to", df["date"].max())