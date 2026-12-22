import os
import pandas as pd
from typing import Dict, Any, List

from fairness_engine.data_validation import derive_protected_attributes, validate_prediction_dataset
from fairness_engine.evaluator import ModelFairnessAuditor
from fairness_engine.metrics_engine import FairnessMetricsEngine
from fairness_engine.reporting import generate_fairness_markdown_report

def run_fairness_audit_pipeline(
    predictions_dir: str = "results/predictions",
    output_dir: str = "results/reports",
    min_sample_threshold: int = 30
) -> Dict[str, Any]:
    """
    Executes end-to-end fairness testing pipeline across all model prediction CSV files in results/predictions/.
    Generates Pareto model comparisons, subgroup disparity tables, matched KNN risk gaps, proxy correlation audit,
    and exports governance Markdown/JSON audit reports.
    """
    if not os.path.exists(predictions_dir):
        raise FileNotFoundError(f"Predictions directory '{predictions_dir}' does not exist.")

    pred_files = [f for f in os.listdir(predictions_dir) if f.endswith('.csv')]
    if not pred_files:
        raise FileNotFoundError(f"No prediction CSV files found in '{predictions_dir}'.")

    auditor = ModelFairnessAuditor(min_sample_threshold=min_sample_threshold)
    metrics_engine = FairnessMetricsEngine(min_sample_threshold=min_sample_threshold)

    model_audits = {}
    subgroup_dfs = {}
    knn_gaps_df = pd.DataFrame()
    proxy_df = pd.DataFrame()

    for file_name in sorted(pred_files):
        model_name = file_name.replace('_predictions.csv', '').replace('_', ' ').title()
        file_path = os.path.join(predictions_dir, file_name)
        
        df = pd.read_csv(file_path)
        val_res = validate_prediction_dataset(df)
        if val_res['status'] != 'VALID':
            print(f"Skipping {file_name}: missing required columns {val_res.get('missing_columns')}")
            continue

        # Derive Sex, Age_Group, Foreign_Worker protected attributes
        df = derive_protected_attributes(df)

        audit_res = auditor.audit_model(df, model_name=model_name)
        model_audits[model_name] = audit_res

    if not model_audits:
        raise ValueError("No valid prediction files were audited.")

    pareto_df = auditor.build_pareto_comparison(model_audits)

    # Use champion model for detailed subgroup breakdowns
    champ_name = pareto_df.iloc[0]["Model Variant"]
    champ_file = [f for f in pred_files if f.replace('_predictions.csv', '').replace('_', ' ').title() == champ_name]
    if not champ_file:
        champ_file = pred_files[0]
    else:
        champ_file = champ_file[0]

    champ_df = pd.read_csv(os.path.join(predictions_dir, champ_file))
    champ_df = derive_protected_attributes(champ_df)

    # Build subgroup disparity summary tables for champion model
    for attr in ['Sex', 'Age_Group', 'Foreign_Worker', 'Sex_x_Age']:
        if attr in champ_df.columns or attr == 'Sex_x_Age':
            if attr == 'Sex_x_Age':
                champ_df['Sex_x_Age'] = champ_df['Sex'] + ' & ' + champ_df['Age_Group']
            aud = metrics_engine.audit_attribute(champ_df, sensitive_col=attr)
            
            rows = []
            for g, s in aud["Subgroup_Fairness_Summary"].items():
                m = aud["Subgroup_Metrics"][g]
                rows.append({
                    "Subgroup": g,
                    "Count": s["Sample_Size"],
                    "Selection Rate (%)": round(s["Selection_Rate"] * 100, 2),
                    "DIR": round(s["Disparate_Impact_Ratio"], 4),
                    "DPD": round(s["Demographic_Parity_Diff"], 4),
                    "EOD": round(s["Equal_Opportunity_Diff"], 4),
                    "95% CI": f"[{s['DIR_95_CI'][0]}, {s['DIR_95_CI'][1]}]",
                    "P-Value": s["P_Value"],
                    "Status": s["Status"]
                })
            subgroup_dfs[attr] = pd.DataFrame(rows)

    # KNN Matched Risk Gap Analysis
    risk_cols = ['duration', 'credit_amount', 'installment_commitment', 'age', 'existing_credits', 'num_dependents']
    ref_group = subgroup_dfs.get('Sex', pd.DataFrame())
    ref_name = 'Male' if not ref_group.empty and 'Male' in champ_df['Sex'].values else champ_df['Sex'].unique()[0]
    knn_gaps_df = metrics_engine.compute_knn_matched_risk_gaps(champ_df, sensitive_col='Sex', reference_group=ref_name, risk_cols=risk_cols)

    # Proxy Analysis
    proxy_df = metrics_engine.analyze_proxy_features(champ_df, sensitive_col='Sex', feature_cols=risk_cols)

    # Save summary tables to results/tables/
    os.makedirs("results/tables", exist_ok=True)
    pareto_df.to_csv("results/tables/fairness_pareto_comparison.csv", index=False)
    if not knn_gaps_df.empty:
        knn_gaps_df.to_csv("results/tables/knn_matched_risk_gaps.csv", index=False)
    if not proxy_df.empty:
        proxy_df.to_csv("results/tables/proxy_feature_correlations.csv", index=False)

    # Generate Markdown & JSON Report
    report_path = generate_fairness_markdown_report(
        model_audits, pareto_df, subgroup_dfs, knn_gaps_df, proxy_df, out_dir=output_dir
    )

    return {
        "Status": "SUCCESS",
        "Champion_Model": champ_name,
        "Pareto_Comparison": pareto_df,
        "Report_Path": report_path
    }

if __name__ == "__main__":
    run_fairness_audit_pipeline()
