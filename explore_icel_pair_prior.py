"""EXPLORATORY (first 4 outer folds, no inner CV): does an iCEL pair prior help the neighbour-transfer score?
Part 1: multiplier (1+M)^theta with M = heat proximity (what eval_icel.py module B uses) -> hurts.
Part 2: multiplier 1 + t1*[1 hop] + t2*[2 hops], shaped by the measured enrichment -> no gain.
Run from the repo root: python explore_icel_pair_prior.py"""
import sys, numpy as np
sys.path.insert(0,'.')
import eval_icel as ei, eval_tree as et, eval_kernels as ek, eval_protocol as ep
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score as aps
groups,ro,Y,_=ep.load_labels('dualfdr',0.05); groups=np.array(groups); ro=np.array(ro)
et.pos_all={}
for i,g in enumerate(groups): et.pos_all.setdefault(g,[]).append(i)
Kgo,Kt,_=ek.build_kernels(groups); wc,wp,a,b,comb=et.build_hier(list(groups),None); Kw=comb(wp,0.5)
Kicel,M,_,_=ei.build_icel(groups,ro); K=0.5*Kt+0.5*Kw
inic=(M[5.0]>0).any(0)                      # readouts that have an iCEL proximity entry
res={('base',):[], }
perm=np.random.default_rng(20261129).permutation(len(groups))
folds=list(GroupKFold(10).split(perm,groups=groups[perm]))[:4]
out=collections.defaultdict(list) if False else {}
import collections; out=collections.defaultdict(list)
for tr,te in folds:
    tr,te=perm[tr],perm[te]; Ytr=Y[tr].astype(float); mu=Ytr.mean(0)
    P=ek.knn_pred(K[np.ix_(te,tr)],Ytr,len(tr),3.0,0.0,mu)
    for a_,i in enumerate(te):
        if Y[i].sum()<10: continue
        y=Y[i]
        for name,sc in [('base',P[a_])]+[(f'B th={th} be={be}',P[a_]*(1+M[be][i])**th) for be in (2.0,5.0,10.0) for th in (0.5,1.0,2.0)]:
            out[name].append(aps(y,sc+1e-6*mu))
            m=inic
            out[name+' |iCELreadouts'].append(aps(y[m],(sc+1e-6*mu)[m]))
b=np.mean(out['base']); bi=np.mean(out['base |iCELreadouts'])
print('4 outer folds; base AP %.4f (iCEL-readout-only AP %.4f)'%(b,bi))
for k in out:
    if k.startswith('B') and '|' not in k: print('%-22s dAP %+.4f | on iCEL readouts only %+.4f'%(k,np.mean(out[k])-b,np.mean(out[k+' |iCELreadouts'])-bi))
# how much of the calls does the kNN score already place near p?  mean M at called vs uncalled iCEL pairs (5.0)
Mm=M[5.0]; ok=(Mm.sum(1)>0); sub=Y[ok][:,inic]; mm=Mm[ok][:,inic]
print('mean M at called pairs %.3f vs uncalled %.3f (iCEL pairs)'%(mm[sub==1].mean(),mm[sub==0].mean()))

print('\n--- hop-indicator prior (post hoc, shaped by the measured 1.6x / 1.14x enrichment) ---')
from scipy.sparse.csgraph import shortest_path
import icel_graph as ig
genes,A=ig.gene_graph(40); D=shortest_path(A,unweighted=True,directed=False); gi={g:i for i,g in enumerate(genes)}
pi=np.array([gi.get(g,-1) for g in groups]); ri=np.array([gi.get(g,-1) for g in ro])
Hop=np.full((len(groups),len(ro)),np.inf,np.float32); okp=pi>=0; okr=ri>=0
Hop[np.ix_(okp,okr)]=D[np.ix_(pi[okp],ri[okr])]
Hop[np.array(ro)[None,:]==groups[:,None]]=np.inf
out2=collections.defaultdict(list)
for tr,te in folds:
    tr,te=perm[tr],perm[te]; Ytr=Y[tr].astype(float); mu=Ytr.mean(0)
    P=ek.knn_pred(K[np.ix_(te,tr)],Ytr,len(tr),3.0,0.0,mu)
    for a_,i in enumerate(te):
        if Y[i].sum()<10: continue
        y=Y[i]; out2['base'].append(aps(y,P[a_]+1e-6*mu))
        for th1,th2 in ((0.3,0.0),(0.6,0.0),(1.0,0.0),(0.6,0.14),(1.0,0.3)):
            mult=1+th1*(Hop[i]==1)+th2*(Hop[i]==2)
            out2[f'1hop+{th1} 2hop+{th2}'].append(aps(y,P[a_]*mult+1e-6*mu))
b=np.mean(out2['base'])
for k in out2:
    if k!='base': print('%-20s dAP %+.4f'%(k,np.mean(out2[k])-b))
