"""Finds the example applicants in the paper: repeats seed 0 of mitigation/run.py for the
baseline and the separate cut-offs (equal approvals).
Usage: python example_cases.py <hmda2025_300k.csv.gz> <output.csv>"""
import numpy as np, pandas as pd, warnings, sys
warnings.filterwarnings("ignore")
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from fairlearn.postprocessing import ThresholdOptimizer
CAT=["derived_dwelling_category","loan_purpose","conforming_loan_limit","occupancy_type"]
NUM=["loan_amount","loan_to_value_ratio","loan_term","property_value","income","debt_to_income_ratio"]
T="tract_minority_population_percent"
df=pd.read_csv(sys.argv[1]); N=len(df); race=df.derived_race.to_numpy()
B=race=="Black or African American"; m=df[T].to_numpy()/100
def xgb(num,seed):
    pre=ColumnTransformer([("c",OneHotEncoder(handle_unknown="ignore"),CAT),("n",StandardScaler(),num)])
    return Pipeline([("p",pre),("m",XGBClassifier(n_estimators=300,max_depth=6,learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,tree_method="hist",random_state=seed,n_jobs=-1))])
class F64(ClassifierMixin,BaseEstimator):
    def __init__(self,m=None): self.m=m; self.fitted_,self.classes_=True,np.array([0,1])
    def fit(self,*a,**k): return self
    def predict_proba(self,X): return self.m.predict_proba(X).astype(np.float64)
seed=0; rng=np.random.default_rng(seed)
tr,te=train_test_split(np.arange(N),test_size=.3,random_state=seed,stratify=df.target)
Xs=df[CAT+NUM+[T]].copy(); Xs[NUM]=Xs[NUM].fillna(Xs.iloc[tr][NUM].median())
s0=xgb(NUM,seed).fit(Xs.iloc[tr][CAT+NUM],df.target.iloc[tr]).predict_proba(Xs[CAT+NUM])[:,1]
u=rng.random(N); k=B.sum()/m.sum()
o=df.iloc[te].copy(); o["fair"]=s0[te]
lg=np.log(s0/(1-s0)); print("k",k)
for r,p in (("none",0*m),("direct",1.0*B)):
    yb=(u<1/(1+np.exp(-(lg-p)))).astype(int)
    bm=xgb(NUM+[T],seed).fit(Xs.iloc[tr],yb[tr]); pb=bm.predict_proba(Xs.iloc[te])[:,1]
    o["base_"+r]=pb
    to=ThresholdOptimizer(estimator=F64(bm),constraints="demographic_parity",objective="accuracy_score",grid_size=1000,flip=False,prefit=True,predict_method="predict_proba")
    to.fit(Xs.iloc[tr],yb[tr],sensitive_features=df.derived_race.iloc[tr])
    o["to_"+r]=np.asarray(to.predict(Xs.iloc[te],sensitive_features=df.derived_race.iloc[te],random_state=seed)).astype(int)
    w=(o.derived_race=="White"); b=(o.derived_race=="Black or African American"); base=pb>=.5
    print(r,"W A->D",(w&base&(o["to_"+r]==0)).sum(),"B D->A",(b&~base&(o["to_"+r]==1)).sum(),"harmed",(b&(o.fair>=.5)&~base).sum())
    it=to.interpolated_thresholder_.interpolation_dict
    for g in ("White","Black or African American"): print(g,it[g])
o.to_csv(sys.argv[2],index=False)
