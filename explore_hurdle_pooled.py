"""EXPLORATORY (not part of the primary protocol): pooled AP over all test pairs, with a condition-level gate.
Fold-evals are correlated and there is no CI; treat as descriptive only."""
import sys; sys.path.insert(0,'/home/user/WPS')
import numpy as np, eval_protocol as ep
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
conds,reads,Y,_=ep.load_labels('dualfdr'); g=np.array(conds); X=ep.go_features(list(g))
res=[]
for r in range(3):
    perm=np.random.default_rng(20261129+r).permutation(len(g))
    for tr,te in GroupKFold(10).split(perm,groups=g[perm]):
        tr,te=perm[tr],perm[te]; marg=Y[tr].mean(0)
        knn=ep.predict('knn',X[tr],Y[tr],X[te],marg)
        gate=np.clip(ep.gate_scores(X[tr],(Y[tr].sum(1)>=ep.RESP_MIN).astype(float),X[te]),1e-3,1)
        truth=(Y[te].sum(1)>=ep.RESP_MIN).astype(float)
        y=Y[te].ravel()
        row={}
        for name,s in {'marginal':np.tile(marg,(len(te),1)),'knn':knn,'gate*marginal':gate[:,None]*marg,
                       'hurdle gate*knn':gate[:,None]*knn,'ORACLE gate*knn':(truth[:,None]*0.99+0.01)*knn}.items():
            row[name]=average_precision_score(y,s.ravel())
        res.append(row)
import pandas as pd
d=pd.DataFrame(res); print('pooled AP over all test pairs (incl. non-responsive conditions), 30 fold-evals; base rate',round(Y.mean(),4))
print(pd.DataFrame({'mean':d.mean(),'sd':d.std()}).round(4).to_string())
print('hurdle > knn in',(d['hurdle gate*knn']>d['knn']).mean().round(2),'of folds; oracle>hurdle',(d['ORACLE gate*knn']>d['hurdle gate*knn']).mean().round(2))
