
import os, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, brier_score_loss
from xgboost import XGBClassifier

for p in ['water_potability.csv','data/water_potability.csv','Water_potability.csv']:
    if os.path.exists(p): DATA=p; break
else: raise FileNotFoundError('water_potability.csv not found')

df = pd.read_csv(DATA)
X = df.drop(columns=['Potability']); y = df['Potability'].astype(int)
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
spw = (ytr==0).sum()/(ytr==1).sum()

# split-specific missingness
rows=[]
for f in X.columns:
    rows.append({'Feature':f,
                 'Train_missing_pct':round(Xtr[f].isna().mean()*100,2),
                 'Test_missing_pct':round(Xte[f].isna().mean()*100,2),
                 'Train_n_missing':int(Xtr[f].isna().sum()),
                 'Test_n_missing':int(Xte[f].isna().sum())})
rows.append({'Feature':'ANY',
             'Train_missing_pct':round(Xtr.isna().any(axis=1).mean()*100,2),
             'Test_missing_pct':round(Xte.isna().any(axis=1).mean()*100,2),
             'Train_n_missing':int(Xtr.isna().any(axis=1).sum()),
             'Test_n_missing':int(Xte.isna().any(axis=1).sum())})
pd.DataFrame(rows).to_csv('missingness_by_split.csv',index=False)
print("=== Missingness by split ===")
print(pd.DataFrame(rows).to_string(index=False))

def clf(name):
    if name=='LR': return LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42)
    if name=='RF': return RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=42,n_jobs=-1)
    if name=='XGB': return XGBClassifier(n_estimators=300,max_depth=5,learning_rate=0.05,
                                          scale_pos_weight=spw,eval_metric='logloss',random_state=42,n_jobs=-1)

rows=[]
for name in ['LR','RF','XGB']:
    for add in [False,True]:
        p=Pipeline([('imp',SimpleImputer(strategy='median',add_indicator=add)),
                    ('sc',StandardScaler()),('clf',clf(name))])
        p.fit(Xtr,ytr); pr=p.predict_proba(Xte)[:,1]
        rows.append({'Model':name,'Add_indicator':add,
                     'AUC':round(roc_auc_score(yte,pr),4),
                     'Brier':round(brier_score_loss(yte,pr),4)})
sens=pd.DataFrame(rows); sens.to_csv('missingness_indicator_sensitivity.csv',index=False)
print("\n=== Indicator sensitivity ===")
print(sens.to_string(index=False))
