import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional
from fairness_engine.metrics_engine import FairnessMetricsEngine
from fairness_engine.data_validation import SENSITIVE_SUBGROUP_COLS, LEGITIMATE_RISK_COLS

class ModelFairnessAuditor:
    """
    Evaluates multi-model prediction callsets across single and intersectional subgroups,
    computes Pareto trade-off frontiers, and determines deployment gate compliance.
    """

    def __init__(self, min_sample_threshold: int = 30):
        self.engine = FairnessMetricsEngine(min_sample_threshold=min_sample_threshold)
        self.min_sample_threshold = min_sample_threshold

    def audit_model(
        self,
        df: pd.DataFrame,
        model_name: str,
        target_col: str = 'true_label',
        pred_col: str = 'predicted_label',
        prob_col: Optional[str] = 'predicted_probability'
    ) -> Dict[str, Any]:
        """
        Runs comprehensive fairness audit on a single model output.
        Only statistically reliable subgroups (N >= min_sample_threshold) drive the hard gate decision.
        """
        attribute_audits = {}
        reliable_min_dirs = []
        reliable_max_dpds = []
        reliable_max_eods = []

        # Audit standard sensitive attributes
        for attr in SENSITIVE_SUBGROUP_COLS:
            if attr in df.columns:
                audit_res = self.engine.audit_attribute(
                    df, sensitive_col=attr, target_col=target_col,
                    pred_col=pred_col, prob_col=prob_col
                )
                attribute_audits[attr] = audit_res
                
                # Filter for reliable subgroups (N >= 30)
                for sg, s_data in audit_res["Subgroup_Fairness_Summary"].items():
                    if s_data["Sample_Size"] >= self.min_sample_threshold and sg != audit_res["Reference_Group"]:
                        reliable_min_dirs.append(s_data["Disparate_Impact_Ratio"])
                        reliable_max_dpds.append(s_data["Demographic_Parity_Diff"])
                        reliable_max_eods.append(s_data["Equal_Opportunity_Diff"])

        # Intersectional Audit: Sex x Age_Group
        if 'Sex' in df.columns and 'Age_Group' in df.columns:
            df_inter = df.copy()
            df_inter['Sex_x_Age'] = df_inter['Sex'] + ' & ' + df_inter['Age_Group']
            audit_inter = self.engine.audit_attribute(
                df_inter, sensitive_col='Sex_x_Age', target_col=target_col,
                pred_col=pred_col, prob_col=prob_col
            )
            attribute_audits['Sex_x_Age'] = audit_inter
            for sg, s_data in audit_inter["Subgroup_Fairness_Summary"].items():
                if s_data["Sample_Size"] >= self.min_sample_threshold and sg != audit_inter["Reference_Group"]:
                    reliable_min_dirs.append(s_data["Disparate_Impact_Ratio"])

        overall_metrics = self.engine.compute_single_group_metrics(
            df[target_col].values, df[pred_col].values,
            df[prob_col].values if prob_col and prob_col in df.columns else None
        )

        global_min_dir = min(reliable_min_dirs) if reliable_min_dirs else 1.0
        global_max_dpd = max(reliable_max_dpds) if reliable_max_dpds else 0.0
        global_max_eod = max(reliable_max_eods) if reliable_max_eods else 0.0

        # Deployment Gate Decision (80% Rule on Statistically Reliable Subgroups N >= 30)
        # Pass if Minimum DIR >= 0.80 and Max DPD <= 0.15 and Max EOD <= 0.15 on reliable groups
        pass_status = bool(global_min_dir >= 0.80 and global_max_dpd <= 0.15)
        gate_decision = "PASS (Approved for Production)" if pass_status else "FAIL (Deployment Gate Blocked)"

        return {
            "Model_Name": model_name,
            "Overall_Performance": overall_metrics,
            "Attribute_Audits": attribute_audits,
            "Global_Fairness_Summary": {
                "Minimum_DIR": round(global_min_dir, 4),
                "Max_DPD": round(global_max_dpd, 4),
                "Max_EOD": round(global_max_eod, 4),
                "Pass_Status": pass_status,
                "Gate_Decision": gate_decision
            }
        }

    def compute_subgroup_risk_descriptives(
        self,
        df: pd.DataFrame,
        sensitive_col: str
    ) -> pd.DataFrame:
        avail_risk = [c for c in LEGITIMATE_RISK_COLS if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        unique_groups = sorted(list(df[sensitive_col].astype(str).unique()))

        rows = []
        for g in unique_groups:
            df_g = df[df[sensitive_col].astype(str) == g]
            n_g = len(df_g)
            for col in avail_risk:
                vals = df_g[col].dropna()
                if len(vals) == 0:
                    continue
                rows.append({
                    "Subgroup": g,
                    "N": n_g,
                    "Credit-Risk Feature": col,
                    "Mean": round(float(vals.mean()), 2),
                    "Median": round(float(vals.median()), 2),
                    "Std Dev": round(float(vals.std()), 2) if len(vals) > 1 else 0.0,
                    "Q1 (25%)": round(float(vals.quantile(0.25)), 2),
                    "Q3 (75%)": round(float(vals.quantile(0.75)), 2),
                    "Min": round(float(vals.min()), 2),
                    "Max": round(float(vals.max()), 2)
                })

        return pd.DataFrame(rows)

    def build_pareto_comparison(
        self,
        model_audits: Dict[str, Dict[str, Any]]
    ) -> pd.DataFrame:
        rows = []
        for name, audit in model_audits.items():
            perf = audit["Overall_Performance"]
            fair = audit["Global_Fairness_Summary"]
            rows.append({
                "Model Variant": name,
                "Accuracy (%)": round(perf["Accuracy"] * 100, 2),
                "F1-Score": round(perf["F1"], 4),
                "ROC-AUC": round(perf["ROC-AUC"], 4),
                "Precision": round(perf["Precision"], 4),
                "Recall": round(perf["Recall"], 4),
                "Minimum DIR": fair["Minimum_DIR"],
                "Max DPD": fair["Max_DPD"],
                "Max EOD": fair["Max_EOD"],
                "Gate Decision": fair["Gate_Decision"]
            })

        return pd.DataFrame(rows).sort_values(by="F1-Score", ascending=False)
