"""Draw a 300k sample from raw HMDA 2025 (action_taken 1 and 2 = approved, 3 = denied) with the same cleaning as the
audit pipeline, plus tract_minority_population_percent for proxy injection.
Imputation is left to the experiment scripts (train-split medians).
Usage (from data/): python extract_300k.py "<path to raw HMDA 2025 LAR csv>"
"""
import sys
import numpy as np
import pandas as pd

RAW = sys.argv[1]
COLS = ["derived_ethnicity", "derived_race", "derived_sex", "applicant_age", "action_taken",
        "derived_dwelling_category", "loan_purpose", "conforming_loan_limit", "loan_amount",
        "loan_to_value_ratio", "loan_term", "property_value", "occupancy_type", "income",
        "debt_to_income_ratio", "tract_minority_population_percent"]
DTI = {"<20%": 10.0, "20%-<30%": 25.0, "30%-<36%": 33.0, "50%-60%": 55.0, ">60%": 65.0}

df = pd.read_csv(RAW, usecols=COLS, dtype=str, engine="pyarrow")
df = df[df.action_taken.isin(["1", "2", "3"])]
print("rows action 1/2/3:", len(df))
df = df.sample(300_000, random_state=0).reset_index(drop=True)

num = lambda s: pd.to_numeric(s, errors="coerce")  # "Exempt"/"NA" -> NaN
for c in ["loan_amount", "loan_to_value_ratio", "loan_term", "property_value", "income",
          "tract_minority_population_percent"]:
    df[c] = num(df[c])
df["debt_to_income_ratio"] = num(df.debt_to_income_ratio.map(DTI).fillna(df.debt_to_income_ratio))
df.loc[df.income < 0, "income"] = np.nan
df.loc[df.loan_term > 600, "loan_term"] = np.nan
df["applicant_age"] = df.applicant_age.replace("8888", "Age Not Available")
df["conforming_loan_limit"] = df.conforming_loan_limit.fillna("Unknown")
df["target"] = (df.pop("action_taken") != "3").astype(int)

print(df.isna().mean().round(3).to_string())
print(df.derived_race.value_counts().to_string())
df.to_csv("hmda2025_300k.csv.gz", index=False)
