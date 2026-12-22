"""Descriptive approval gaps on the 100k sample (Sect. 5.1). Run from baseline/."""
import pandas as pd

d = pd.read_csv("../data/hmda2025_100k.csv.gz")
low = d[(d.debt_to_income_ratio <= 36) & (d.loan_to_value_ratio <= 80)]
for name, x in (("All applicants", d), ("Low risk (DTI<=36, LTV<=80)", low)):
    r = x.groupby("derived_race").target.mean()
    w, b, a = r["White"], r["Black or African American"], r["American Indian or Alaska Native"]
    print(f"{name}: n={len(x):,}  White {w:.1%}  Black {b:.1%}  gap {100 * (w - b):.1f} pp  "
          f"Black/White {b / w:.3f}  AIAN/White {a / w:.3f}")
