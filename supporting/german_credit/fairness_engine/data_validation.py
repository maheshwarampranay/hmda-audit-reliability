import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple

SENSITIVE_SUBGROUP_COLS = ['Sex', 'Age_Group', 'Foreign_Worker', 'Marital_Status']
LEGITIMATE_RISK_COLS = [
    'duration', 'credit_amount', 'installment_commitment',
    'residence_since', 'age', 'existing_credits', 'num_dependents'
]

def derive_protected_attributes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derives clear categorical protected attributes from raw German Credit dataset columns.
    """
    df_out = df.copy()
    
    # 1. Sex & Marital Status from personal_status
    if 'personal_status' in df_out.columns:
        ps = df_out['personal_status'].astype(str)
        df_out['Sex'] = ps.apply(lambda x: 'Female' if x in ['A92', 'A95'] or 'female' in x.lower() else 'Male')
        df_out['Marital_Status'] = ps.apply(lambda x: 'Single' if x in ['A93', 'A95'] or 'single' in x.lower() else 'Married/Divorced')
    elif 'Sex' not in df_out.columns:
        df_out['Sex'] = 'Male'
        df_out['Marital_Status'] = 'Single'
        
    # 2. Age_Group from age
    if 'age' in df_out.columns:
        age_vals = pd.to_numeric(df_out['age'], errors='coerce').fillna(35)
        bins = [0, 25, 40, 60, 120]
        labels = ['<25 (Young)', '25-40 (Mid-Age)', '40-60 (Mature)', '60+ (Senior)']
        df_out['Age_Group'] = pd.cut(age_vals, bins=bins, labels=labels, right=False).astype(str)
    elif 'Age_Group' not in df_out.columns:
        df_out['Age_Group'] = '25-40 (Mid-Age)'
        
    # 3. Foreign_Worker from foreign_worker
    if 'foreign_worker' in df_out.columns:
        fw = df_out['foreign_worker'].astype(str)
        df_out['Foreign_Worker'] = fw.apply(lambda x: 'Foreign (A201)' if x in ['A201', '1', 'yes', 'True'] else 'Domestic (A202)')
    elif 'Foreign_Worker' not in df_out.columns:
        df_out['Foreign_Worker'] = 'Foreign (A201)'
        
    return df_out

def validate_prediction_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validates prediction CSV structure for fairness auditing.
    """
    required_cols = ['true_label', 'predicted_label', 'predicted_probability']
    missing = [c for c in required_cols if c not in df.columns]
    
    if missing:
        return {
            'status': 'INVALID',
            'missing_columns': missing
        }
        
    return {
        'status': 'VALID',
        'n_samples': len(df),
        'positive_rate': float(df['true_label'].mean())
    }
