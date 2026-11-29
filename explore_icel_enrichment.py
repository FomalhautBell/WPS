"""EXPLORATORY: are DE calls enriched among readouts metabolically close to the perturbed gene (iCEL1314)?

Gene graph: two genes are adjacent if their reactions share a non-currency metabolite (compartments merged;
metabolites in >= CUT reactions are treated as currency and removed). Enrichment = observed calls / calls expected
under row-rate x column-rate independence, by hop distance; CI by bootstrap over perturbed WBIDs.
Usage: python explore_icel_enrichment.py [CUT=40]
"""
import json, re, collections, numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
import eval_protocol as ep
m=json.load(open('data/iCEL1314.json'))
genes=[g['id'] for g in m['genes']]; gi={g:i for i,g in enumerate(genes)}
base=lambda x: re.sub(r'_[a-z]$','',x)           # merge compartments
deg=collections.Counter()
for r in m['reactions']:
    for mid in set(map(base,r['metabolites'])): deg[mid]+=1
CUT=int(__import__('sys').argv[1]) if len(__import__('sys').argv)>1 else 40
cur={k for k,v in deg.items() if v>=CUT}
print('currency metabolites removed (degree>=%d): %d ->'%(CUT,len(cur)),sorted(cur,key=lambda k:-deg[k])[:14])
mets=sorted({base(x) for r in m['reactions'] for x in r['metabolites']}-cur); mi={x:i for i,x in enumerate(mets)}
GR=sp.lil_matrix((len(genes),len(m['reactions']))); RM=sp.lil_matrix((len(m['reactions']),len(mets)))
for j,r in enumerate(m['reactions']):
    for g in set(re.findall(r'WBGene\d+',r['gene_reaction_rule'])):
        if g in gi: GR[gi[g],j]=1
    for x in r['metabolites']:
        b=base(x)
        if b in mi: RM[j,mi[b]]=1
GM=(GR.tocsr()@RM.tocsr()); GM.data[:]=1                    # gene -> metabolites it touches
A=(GM@GM.T).tocsr(); A.setdiag(0); A.eliminate_zeros(); A.data[:]=1   # genes sharing >=1 non-currency metabolite
print('gene graph: nodes',A.shape[0],'edges',A.nnz//2,'isolated',int((A.sum(1)==0).sum()),'mean degree',round(A.sum()/A.shape[0],1))
D=shortest_path(A,unweighted=True,directed=False)
groups,readouts,Y,_=ep.load_labels('dualfdr'); groups=np.array(groups); readouts=np.array(readouts)
pi=np.array([gi.get(g,-1) for g in groups]); ri=np.array([gi.get(g,-1) for g in readouts])
print('perturbed constructs in iCEL: %d/%d | readouts in iCEL: %d/%d'%((pi>=0).sum(),len(pi),(ri>=0).sum(),len(ri)))
pm=pi>=0; rm=ri>=0
Ysub=Y[np.ix_(pm,rm)].astype(float); Dsub=D[np.ix_(pi[pm],ri[rm])]
rowr=Ysub.mean(1,keepdims=True); colr=Ysub.mean(0,keepdims=True); tot=Ysub.mean()
E=rowr*colr/tot                                              # independence expectation
wb=groups[pm]; ids,inv=np.unique(wb,return_inverse=True)
bins=[('1 hop',(Dsub==1)),('2 hops',(Dsub==2)),('3 hops',(Dsub==3)),('4+ hops',(Dsub>=4)&np.isfinite(Dsub)),('unreachable',~np.isfinite(Dsub))]
rng=np.random.default_rng(0)
print('%-12s %9s %9s %9s %s'%('distance','pairs','obs rate','enrich','95% CI (bootstrap over WBIDs)'))
for name,mask in bins:
    o=np.array([ (Ysub*mask)[inv==k].sum() for k in range(len(ids))]); e=np.array([ (E*mask)[inv==k].sum() for k in range(len(ids))])
    n=mask.sum(); ratio=o.sum()/e.sum()
    bs=[ (lambda s:(o[s].sum()/e[s].sum()))(rng.integers(0,len(ids),len(ids))) for _ in range(1000)]
    print('%-12s %9d %9.4f %9.2f [%.2f, %.2f]'%(name,n,(Ysub*mask).sum()/max(n,1),ratio,np.percentile(bs,2.5),np.percentile(bs,97.5)))
