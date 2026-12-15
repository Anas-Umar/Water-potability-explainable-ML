
import os, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, log_loss
from xgboost import XGBClassifier
from scipy.special import logit
import statsmodels.api as sm

for p in ['water_potability.csv','data/water_potability.csv','Water_potability.csv']:
    if os.path.exists(p): DATA=p; break
else: raise FileNotFoundError('water_potability.csv not found')

df = pd.read_csv(DATA)
X = df.drop(columns=['Potability']); y = df['Potability'].astype(int)
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
spw = (ytr==0).sum()/(ytr==1).sum()

def pipe(clf): return Pipeline([('imp',SimpleImputer(strategy='median')),
                                ('sc',StandardScaler()),('clf',clf)])

models = {
 'LR':  pipe(LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42)),
 'RF':  pipe(RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=42,n_jobs=-1)),
 'XGB': pipe(XGBClassifier(n_estimators=300,max_depth=5,learning_rate=0.05,
                           scale_pos_weight=spw,eval_metric='logloss',random_state=42,n_jobs=-1)),
}

preds={}
for k,m in models.items():
    m.fit(Xtr,ytr); preds[k]=m.predict_proba(Xte)[:,1]

def calib(ytrue,p):
    p=np.clip(p,1e-12,1-1e-12); lp=logit(p)
    brier=brier_score_loss(ytrue,p); ll=log_loss(ytrue,p,labels=[0,1])
    lr=LogisticRegression(C=1e12,max_iter=1000).fit(lp.reshape(-1,1),ytrue)
    slope=lr.coef_[0,0]
    m=sm.GLM(ytrue,np.ones((len(ytrue),1)),family=sm.families.Binomial(),offset=lp).fit()
    return dict(Brier=brier,LogLoss=ll,CalibIntercept=float(m.params[0]),CalibSlope=slope)

rng=np.random.RandomState(42); B=2000; n=len(yte); rows=[]
for k,p in preds.items():
    pt=calib(yte.values,p); boots={m:[] for m in pt}
    for _ in range(B):
        idx=rng.choice(n,n,replace=True)
        try:
            mm=calib(yte.values[idx],p[idx])
            for m,v in mm.items():
                if not np.isnan(v): boots[m].append(v)
        except Exception: pass
    for m,v in pt.items():
        rows.append({'Model':k,'Metric':m,'Estimate':v,
                     'CI_low':np.percentile(boots[m],2.5) if boots[m] else np.nan,
                     'CI_high':np.percentile(boots[m],97.5) if boots[m] else np.nan})
pd.DataFrame(rows).to_csv('table2_calibration_pinned.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
print("Saved table2_calibration_pinned.csv")
