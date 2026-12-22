import numpy as np
import pandas as pd
import scipy.stats as stats
from typing import Dict, Any, List, Optional, Tuple
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

class FairnessMetricsEngine:
    """
    Core engine for computing classification metrics, subgroup outcome disparities,
    95% log-normal confidence intervals, Chi-Square significance, KNN matched-risk gaps, and proxy correlations.
    """

    def __init__(self, min_sample_threshold: int = 30):
        self.min_sample_threshold = min_sample_threshold

    def compute_single_group_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        n = len(y_true)
        if n == 0:
            return {
                "Accuracy": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0,
                "ROC-AUC": 0.0, "TPR": 0.0, "FPR": 0.0, "FNR": 0.0,
                "Selection_Rate": 0.0, "Count": 0, "Approval_Count": 0
            }

        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        auc = 0.0
        if y_prob is not None and len(np.unique(y_true)) > 1:
            try:
                auc = float(roc_auc_score(y_true, y_prob))
            except Exception:
                auc = 0.0

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        approval_count = int((y_pred == 1).sum())
        selection_rate = float((y_pred == 1).mean())

        return {
            "Accuracy": float(acc),
            "Precision": float(prec),
            "Recall": float(rec),
            "F1": float(f1),
            "ROC-AUC": float(auc),
            "TPR": float(tpr),
            "FPR": float(fpr),
            "FNR": float(fnr),
            "Selection_Rate": selection_rate,
            "Approval_Count": approval_count,
            "Count": n
        }

    @staticmethod
    def calculate_dir_confidence_interval(
        p_sub: float, n_sub: int,
        p_ref: float, n_ref: int,
        alpha: float = 0.05
    ) -> Tuple[float, float]:
        """Computes 95% Log-Normal confidence interval for Disparate Impact Ratio."""
        if p_sub <= 0 or p_ref <= 0 or n_sub <= 0 or n_ref <= 0:
            return 0.0, 0.0

        dir_val = p_sub / p_ref
        log_dir = np.log(dir_val)

        se_log_dir = np.sqrt((1 - p_sub) / (p_sub * n_sub) + (1 - p_ref) / (p_ref * n_ref))
        z = stats.norm.ppf(1 - alpha / 2)

        ci_lower = np.exp(log_dir - z * se_log_dir)
        ci_upper = np.exp(log_dir + z * se_log_dir)

        return float(ci_lower), float(ci_upper)

    @staticmethod
    def calculate_chi_square(
        n_sub_approved: int, n_sub_total: int,
        n_ref_approved: int, n_ref_total: int
    ) -> Tuple[float, float]:
        """Computes Chi-Square statistic and p-value for independence of outcomes."""
        if n_sub_total == 0 or n_ref_total == 0:
            return 0.0, 1.0

        n_sub_rejected = n_sub_total - n_sub_approved
        n_ref_rejected = n_ref_total - n_ref_approved

        contingency = np.array([
            [n_sub_approved, n_sub_rejected],
            [n_ref_approved, n_ref_rejected]
        ])

        if np.any(contingency < 0):
            return 0.0, 1.0

        try:
            chi2, p_val, _, _ = stats.chi2_contingency(contingency)
            return float(chi2), float(p_val)
        except Exception:
            return 0.0, 1.0

    def audit_attribute(
        self,
        df: pd.DataFrame,
        sensitive_col: str,
        target_col: str = 'true_label',
        pred_col: str = 'predicted_label',
        prob_col: Optional[str] = 'predicted_probability',
        reference_group: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Audits outcome disparity across all categories of a sensitive attribute.
        Calculates Selection Rate, DIR, DPD, TPR, FPR, EOD, 95% CIs, and Chi-Square.
        """
        y_true = df[target_col].values
        y_pred = df[pred_col].values
        y_prob = df[prob_col].values if prob_col and prob_col in df.columns else None

        groups = df[sensitive_col].astype(str).values
        unique_groups = sorted(list(set(groups)))

        overall = self.compute_single_group_metrics(y_true, y_pred, y_prob)

        group_metrics = {}
        for g in unique_groups:
            mask = (groups == g)
            y_t_g, y_p_g = y_true[mask], y_pred[mask]
            y_pr_g = y_prob[mask] if y_prob is not None else None
            group_metrics[g] = self.compute_single_group_metrics(y_t_g, y_p_g, y_pr_g)

        if reference_group is None or reference_group not in group_metrics:
            valid_groups = [g for g in unique_groups if group_metrics[g]["Count"] >= self.min_sample_threshold]
            if not valid_groups:
                valid_groups = unique_groups
            # Reference group = highest selection rate group
            reference_group = max(valid_groups, key=lambda g: group_metrics[g]["Selection_Rate"])

        ref_metrics = group_metrics[reference_group]
        ref_sr = ref_metrics["Selection_Rate"]
        ref_tpr = ref_metrics["TPR"]

        fairness_summary = {}
        max_dpd = 0.0
        max_eod = 0.0
        min_dir = 1.0

        for g, m in group_metrics.items():
            sr = m["Selection_Rate"]
            tpr = m["TPR"]

            dir_g = sr / ref_sr if ref_sr > 0 else 0.0
            dpd_g = abs(ref_sr - sr)
            eod_g = abs(ref_tpr - tpr)

            ci_low, ci_high = self.calculate_dir_confidence_interval(
                sr, m["Count"], ref_sr, ref_metrics["Count"]
            )
            chi2, p_val = self.calculate_chi_square(
                m["Approval_Count"], m["Count"],
                ref_metrics["Approval_Count"], ref_metrics["Count"]
            )

            if dir_g < min_dir and m["Count"] >= self.min_sample_threshold:
                min_dir = dir_g
            if dpd_g > max_dpd:
                max_dpd = dpd_g
            if eod_g > max_eod:
                max_eod = eod_g

            # Classification
            if m["Count"] < self.min_sample_threshold:
                status = "Low Sample Size (N<30)"
                classif = "Unreliable due to N<30"
            elif dir_g >= 0.80 and eod_g <= 0.10:
                status = "PASS"
                classif = "No meaningful disparity"
            elif dir_g < 0.60 or eod_g > 0.20:
                status = "FAIL (Severe Disparity)"
                classif = "Potential fairness concern"
            else:
                status = "FAIL (Moderate Disparity)"
                classif = "Persistent disparity requiring investigation"

            fairness_summary[g] = {
                "Selection_Rate": sr,
                "Disparate_Impact_Ratio": float(dir_g),
                "Demographic_Parity_Diff": float(dpd_g),
                "Equal_Opportunity_Diff": float(eod_g),
                "DIR_95_CI": [round(ci_low, 4), round(ci_high, 4)],
                "Chi2_Stat": round(float(chi2), 4),
                "P_Value": round(float(p_val), 4),
                "Sample_Size": m["Count"],
                "Approval_Count": m["Approval_Count"],
                "Status": status,
                "Classification": classif
            }

        fairness_pass = bool(min_dir >= 0.80)

        return {
            "Attribute": sensitive_col,
            "Reference_Group": reference_group,
            "Overall_Metrics": overall,
            "Subgroup_Metrics": group_metrics,
            "Subgroup_Fairness_Summary": fairness_summary,
            "Global_Fairness_Metrics": {
                "Minimum_DIR": float(min_dir),
                "Max_DPD": float(max_dpd),
                "Max_EOD": float(max_eod),
                "Fairness_Pass_Status": fairness_pass
            }
        }

    def compute_knn_matched_risk_gaps(
        self,
        df: pd.DataFrame,
        sensitive_col: str,
        reference_group: str,
        risk_cols: List[str],
        pred_col: str = 'predicted_label',
        n_neighbors: int = 3
    ) -> pd.DataFrame:
        """
        KNN Comparable-Risk Analysis (k=3).
        Matches applicants in each subgroup to their nearest counterparts in the reference group.
        Disentangles genuine credit risk from systemic bias.
        """
        avail_risk = [c for c in risk_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        if not avail_risk:
            return pd.DataFrame()

        df_ref = df[df[sensitive_col].astype(str) == reference_group]
        if len(df_ref) < 5:
            return pd.DataFrame()

        scaler = StandardScaler()
        X_ref_scaled = scaler.fit_transform(df_ref[avail_risk].fillna(0))

        nn = NearestNeighbors(n_neighbors=n_neighbors, metric='euclidean')
        nn.fit(X_ref_scaled)

        unique_groups = sorted(list(df[sensitive_col].astype(str).unique()))
        rows = []

        for g in unique_groups:
            df_g = df[df[sensitive_col].astype(str) == g]
            if len(df_g) == 0:
                continue

            X_g_scaled = scaler.transform(df_g[avail_risk].fillna(0))
            distances, indices = nn.kneighbors(X_g_scaled)

            # Matched reference approval rate
            ref_preds = df_ref[pred_col].values[indices.flatten()]
            matched_ref_approval_rate = float(np.mean(ref_preds))
            subgroup_approval_rate = float(df_g[pred_col].mean())

            matched_gap = (subgroup_approval_rate - matched_ref_approval_rate) * 100.0

            rows.append({
                "Subgroup": g,
                "Reference Group": reference_group,
                "Subgroup Sample Size": len(df_g),
                "Raw Approval Rate (%)": round(subgroup_approval_rate * 100, 2),
                "Matched Ref Approval Rate (%)": round(matched_ref_approval_rate * 100, 2),
                "Matched Risk Gap (%)": round(matched_gap, 2),
                "Interpretation": "Risk-Adjusted Disparity" if abs(matched_gap) > 3.0 else "Explained by Credit Risk"
            })

        return pd.DataFrame(rows)

    @staticmethod
    def analyze_proxy_features(
        df: pd.DataFrame,
        sensitive_col: str,
        feature_cols: List[str]
    ) -> pd.DataFrame:
        """
        Proxy Feature Analysis: Computes absolute correlation between non-sensitive features and sensitive group.
        """
        if sensitive_col not in df.columns:
            return pd.DataFrame()

        sens_numeric, _ = pd.factorize(df[sensitive_col])
        rows = []

        for col in feature_cols:
            if col in df.columns and col != sensitive_col and pd.api.types.is_numeric_dtype(df[col]):
                corr = abs(float(np.corrcoef(df[col].fillna(0), sens_numeric)[0, 1]))
                status = "Potential Proxy Candidate" if corr >= 0.15 else "Low Proxy Risk"
                rows.append({
                    "Feature": col,
                    "Sensitive_Attribute": sensitive_col,
                    "Correlation": round(corr, 4),
                    "Proxy_Status": status
                })

        return pd.DataFrame(rows).sort_values(by="Correlation", ascending=False)
