"""Permutation null for an exhaustive 1- to 4-way subgroup scan on a 25,000-row synthetic credit set.
The data file is not distributed. Usage: python permutation_null.py <path to csv>"""
import sys
import pandas as pd, numpy as np, itertools, statsmodels.formula.api as smf
from scipy import stats
d=pd.read_csv(sys.argv[1])
d['Age_Bracket']=pd.cut(d.Age,[0,29,50,200],labels=['Y','M','S']).astype(str)
d['Income_Tier']=pd.qcut(d.Annual_Income,3,labels=['L','M','H']).astype(str)
fin='Credit_Score+Debt_To_Income_Pct+Loan_To_Value_Pct+Past_Delinquencies+Loan_Tenure_Years+Interest_Rate_Offered+np.log(Annual_Income)+Bureau_Enquiries_6M+Existing_Loans_Count+Credit_Utilisation_Pct+Employment_Years'
prox='C(City_Tier)+C(Employment_Type)+C(Education)+C(Marital_Status)+C(State)+Age'
m0=smf.logit('Approval_Decision~'+fin,d).fit(disp=0); m1=smf.logit('Approval_Decision~'+fin+'+'+prox,d).fit(disp=0)
lr=2*(m1.llf-m0.llf); df_=m1.df_model-m0.df_model
print('APPROVAL: LR test proxies|financials: chi2=%.2f df=%d p=%.4g'%(lr,df_,stats.chi2.sf(lr,df_)))
print(m1.params.filter(like='C(').round(3).to_dict()); print(m1.pvalues.filter(like='C(').round(3).to_dict())
from sklearn.metrics import roc_auc_score; print('AUC fin',roc_auc_score(d.Approval_Decision,m0.predict(d)))
# Default
g0=smf.logit('Default_12M~'+fin,d).fit(disp=0); g1=smf.logit('Default_12M~'+fin+'+'+prox,d).fit(disp=0)
lr=2*(g1.llf-g0.llf); print('DEFAULT LR proxies: chi2=%.2f p=%.4g'%(lr,stats.chi2.sf(lr,g1.df_model-g0.df_model)))
# Raw proxy chi2 with approval
for p in ['City_Tier','Employment_Type','Education','Marital_Status','State','Age_Bracket','Income_Tier']:
    print(p,'chi2 p=%.3f'%stats.chi2_contingency(pd.crosstab(d[p],d.Approval_Decision))[1])
# exhaustive scan with max-ref DIR vs permutation null
attrs=['City_Tier','Employment_Type','Education','Marital_Status','State','Age_Bracket','Income_Tier']
def scan(df,y):
    out=[]
    for k in range(1,5):
        for combo in itertools.combinations(attrs,k):
            g=df.groupby(list(combo))[y].agg(['mean','size']); g=g[g['size']>=30]
            if len(g)<2: continue
            ref=g['mean'].max(); out.append(((g['mean']/ref)<0.8).sum()); 
    return sum(out)
obs=scan(d,'Approval_Decision'); print('observed violations (max-ref, N>=30):',obs)
rng=np.random.default_rng(0); nulls=[]
for i in range(5):
    e=d.copy(); e['yp']=rng.permutation(e.Approval_Decision.values); nulls.append(scan(e,'yp'))
print('permuted-label violations:',nulls)
