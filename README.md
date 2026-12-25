# Reliability of Fairness Audits: Proxy Bias and the Side Effects of Bias Mitigation in Mortgage Credit Decisions

Code, data samples and results for our paper on fairness audits in mortgage lending.

We build a lender that never sees race from 2025 US mortgage applications (public HMDA data), add bias of a known size, and check two things: do common fairness audits notice the bias, and who gains or loses when a bias-reduction method is applied?

| Folder | Contents |
|---|---|
| `data/` | 100k and 300k application samples |
| `baseline/` | First look at the data and baseline model |
| `injection/` | Experiment 1: can audits see the bias? |
| `mitigation/` | Experiment 2: what do the fixes do? Also finds the example cases |
| `figures/` | Paper figures |
| `supporting/` | Extra checks |

## Run

```
pip install -r requirements.txt
cd injection  && python run.py && python summarize.py
cd mitigation && python run.py && python summarize.py
cd figures    && python make_figures.py
```

Start each line from the main folder. The mitigation run takes about 100 minutes; saved results are included.

Loans that were issued, or approved but not accepted, count as approved. Public HMDA data has no credit scores, so "creditworthy" here means "approved by our fair lender", not "would repay". This is research code, not a compliance tool.
