# Can We Trust a Fairness Audit?

Code, data samples and saved results for the paper *Can We Trust a Fairness Audit? Proxy Bias and the Side Effects of Bias Mitigation in Mortgage Credit Decisions*.

We train a race-blind "fair lender" on 2025 HMDA mortgage applications, add racial bias of known size, and check (1) when common fairness audits detect it and (2) whose decisions change when bias mitigation is applied.

## Contents

| Folder | What it does | Paper |
|---|---|---|
| `data/` | 100k and 300k samples of public HMDA 2025 data, and the script that drew the 300k sample | Sect. 4 |
| `baseline/` | Approval gaps and the baseline XGBoost audit on the 100k sample | Sect. 5.1 |
| `injection/` | Injects direct and proxy bias, then runs bootstrap audits | Sect. 5.2-5.3, Tables 1-2 |
| `mitigation/` | Compares five mitigation methods with the fair lender; proxy check | Sect. 5.3-5.4, Table 3 |
| `figures/` | Builds the three paper figures from the saved results | Figs. 1-3 |
| `supporting/` | Two smaller checks quoted in the discussion | Sect. 6 |

## Setup

Tested with Python 3.14.

```
pip install -r requirements.txt
```

## Reproduce

Run each script from inside its own folder.

```
cd baseline   && python descriptive.py
cd injection  && python run.py && python summarize.py
cd mitigation && python run.py && python summarize.py && python proxy.py
cd figures    && python make_figures.py
```

- `baseline/baseline_audit_100k.ipynb` holds the baseline model and audit, with its saved output.
- `injection/run.py` writes a file of about 60 MB, `results/draws_neutral.csv.gz`, which is not stored here. `summarize.py` needs it.
- `mitigation/run.py` took about 100 minutes on a 12-core machine.
- For a quick check, use `python run.py --seeds 1 --B 20 --label_s 0 --score_s 0,1 --out results/draws_test.csv.gz` in `injection/`, and `python run.py --seeds 1 --deltas 0 --methods baseline,reweigh --out <other folder>` in `mitigation/`. Without `--out`, the mitigation run overwrites the saved results.

## Data

The samples come from the public 2025 HMDA Loan Application Register (CFPB/FFIEC). They contain originated loans (`action_taken` = 1, labelled approved) and denied applications (= 3, labelled denied). Loans approved but not accepted (= 2) are not included. Public HMDA has no credit score.

To redraw the 300k sample, download the national file and run `python extract_300k.py "<path to csv>"` in `data/`. The 100k sample is provided as used.

## Supporting checks

- `supporting/german_credit/`: audits two similar models on the UCI German Credit data. Run `python -m fairness_engine.pipeline` in that folder.
- `supporting/permutation_null.py`: compares a subgroup scan with shuffled labels on a 25,000-row synthetic credit set. That dataset is not distributed here.

## Limits

"Creditworthy" in the results means "approved by the feature-only fair lender", not "would repay". The injected penalties are stylised. This is research code, not a compliance tool.

## AI assistance

Claude (Anthropic) assisted with writing the scripts in this repository.
