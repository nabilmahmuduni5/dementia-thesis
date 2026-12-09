import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
d=pd.read_csv('https://raw.githubusercontent.com/himanshu1729ch/Detecting-Early-Alzheimer-Classification-Healthcare/main/MMSE%20Dataset.csv')
y=d.Group.astype('category').cat.codes.values
full=['IntraCranialVol','CortexVol','TotalGrayVol','CorticalWhiteMatterVol','TOTAL_HIPPOCAMPUS_VOLUME','mmse','cdr','apoe','Age','Education']
clean=[c for c in full if c not in ('mmse','cdr')]
for name,cols,grp in [('ORIGINAL (mmse+cdr, row split)',full,False),('cdr only removed? no: drop mmse, keep cdr, row split',[c for c in full if c!='mmse'],False),('FIXED (no mmse/cdr, patient split)',clean,True)]:
    X=d[cols].fillna(d[cols].median()).values
    if grp:
        tr,te=next(GroupShuffleSplit(test_size=0.2,random_state=42).split(X,y,d.Subject))
    else:
        tr,te=train_test_split(np.arange(len(y)),test_size=0.2,random_state=42)
    m=RandomForestClassifier(500,random_state=0,class_weight='balanced').fit(X[tr],y[tr]); p=m.predict(X[te])
    print(f'{name:55s} acc={accuracy_score(y[te],p):.3f} balAcc={balanced_accuracy_score(y[te],p):.3f} macroF1={f1_score(y[te],p,average="macro"):.3f}')
tr,te=train_test_split(np.arange(len(y)),test_size=0.2,random_state=42)
print('patients in both train & test (row split):', len(set(d.Subject.iloc[tr])&set(d.Subject.iloc[te])))
