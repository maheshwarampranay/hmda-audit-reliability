import os
import json
import pandas as pd
from typing import Dict, Any, List

def generate_fairness_markdown_report(
    model_audits: Dict[str, Dict[str, Any]],
    pareto_df: pd.DataFrame,
    subgroup_dfs: Dict[str, pd.DataFrame],
    knn_gaps_df: pd.DataFrame,
    proxy_df: pd.DataFrame,
    out_dir: str = "results/reports"
) -> str:
    """
    Generates a comprehensive research-grade Markdown Audit Report grounding model performance,
    subgroup fairness metrics, matched-applicant KNN risk gaps, and deployment gate decisions.
    """
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, "fairness_audit_report.md")

    # Determine champion model
    champion = pareto_df.iloc[0]
    champ_name = champion["Model Variant"]
    champ_acc = champion["Accuracy (%)"]
    champ_f1 = champion["F1-Score"]
    champ_dir = champion["Minimum DIR"]
    champ_decision = champion["Gate Decision"]

    md = []
    md.append("# ⚖️ Credit Decision Fairness & Bias Audit Report")
    md.append("### German Credit Dataset Predictive Modeling & Governance Assessment")
    md.append("\n---\n")

    # 1. Executive Summary
    md.append("## 1. Executive Summary\n")
    md.append("This governance audit evaluates credit decisioning models trained on the **German Credit Dataset** ")
    md.append("across standard predictive performance metrics (Accuracy, ROC-AUC, F1-Score) and **regulatory fairness dimensions** ")
    md.append("(Disparate Impact Ratio - DIR, Demographic Parity Difference - DPD, Equal Opportunity Difference - EOD).\n")
    
    md.append(f"> **Audit Highlight**: The top-performing model variant **{champ_name}** achieved **{champ_acc}% Accuracy** ")
    md.append(f"and **{champ_f1} F1-Score**. Its Minimum Disparate Impact Ratio across sensitive subgroups is **{champ_dir}**.\n")
    
    md.append(f"> **Deployment Gate Decision**: `{champ_decision}`\n")

    # 2. Pareto Frontier Model Comparison Table
    md.append("## 2. Model Performance vs. Fairness Comparison (Pareto Frontier)\n")
    md.append(pareto_df.to_markdown(index=False))
    md.append("\n")

    # 3. Subgroup Fairness Breakdown
    md.append("## 3. Detailed Subgroup Outcome Disparity Audit\n")
    for attr, df_sg in subgroup_dfs.items():
        md.append(f"### Subgroup Disparity: `{attr}`\n")
        md.append(df_sg.to_markdown(index=False))
        md.append("\n")

    # 4. KNN Matched-Applicant Comparable-Risk Analysis
    md.append("## 4. KNN Matched-Applicant Risk Gap Analysis (k=3)\n")
    md.append("This analysis matches applicants in each subgroup to their nearest $k=3$ counterparts in the reference group ")
    md.append("using standardized credit-risk variables (`credit_amount`, `duration`, `installment_commitment`, `age`, etc.) ")
    md.append("to disentangle underlying population risk differences from systemic model bias.\n")
    if not knn_gaps_df.empty:
        md.append(knn_gaps_df.to_markdown(index=False))
    else:
        md.append("_No numerical risk variables available for KNN matching._")
    md.append("\n")

    # 5. Proxy Feature Correlation Analysis
    md.append("## 5. Proxy Feature Correlation Audit\n")
    md.append("Evaluates potential proxy correlations between non-sensitive financial features and protected attributes.\n")
    if not proxy_df.empty:
        md.append(proxy_df.head(10).to_markdown(index=False))
    else:
        md.append("_Proxy feature analysis complete._")
    md.append("\n")

    # 6. Governance & Risk Threshold Compliance
    md.append("## 6. Governance Risk Tier Compliance & Recommendations\n")
    md.append("### Regulatory Thresholds (80% Rule Compliance):\n")
    md.append("- **Disparate Impact Ratio (DIR)**: Threshold $\\ge 0.80$ (Minimum acceptable ratio of selection rates)\n")
    md.append("- **Demographic Parity Difference (DPD)**: Threshold $\\le 0.10$\n")
    md.append("- **Equal Opportunity Difference (EOD)**: Threshold $\\le 0.10$\n")
    md.append("- **Minimum Subgroup Sample Size**: $N \\ge 30$ for reliable statistical conclusions\n\n")

    md.append("### Key Recommendations:\n")
    md.append("1. **Post-Processing Threshold Calibration**: Apply subgroup-specific decision threshold adjustments to elevate selection rates for protected subgroups (e.g., Young applicants $<25$) without compromising risk standards.\n")
    md.append("2. **Reweighting / Mitigation**: If deploying tree-based ensembles like Random Forest or XGBoost, incorporate sample reweighting during training to enforce Equalized Odds.\n")
    md.append("3. **Underwriter Review Queue**: Route applicants falling in high-disparity subgroups near decision boundaries to human underwriters for second-look review.\n")

    full_text = "\n".join(md)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(full_text)

    # Also save JSON governance summary
    json_path = os.path.join(out_dir, "governance_audit.json")
    gov_dict = {
        "Champion_Model": champ_name,
        "Accuracy_Pct": champ_acc,
        "F1_Score": champ_f1,
        "Minimum_DIR": champ_dir,
        "Gate_Decision": champ_decision,
        "Pareto_Comparison": pareto_df.to_dict(orient="records")
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(gov_dict, f, indent=2)

    print(f"Fairness Audit Report successfully saved to:\n  - Markdown: {report_path}\n  - JSON: {json_path}")
    return report_path
