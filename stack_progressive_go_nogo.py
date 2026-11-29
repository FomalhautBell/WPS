#!/usr/bin/env python3
"""Progressive OOF stacking with strict stage-wise go/no-go decisions.

Stage 1 is always evaluated. Later stages are intentionally gated: a stage is
not entered unless the previous stage has a positive paired condition-bootstrap
delta whose 95% CI excludes zero and pooled AP does not significantly decline.
No base learner is trained by this program.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import randomized_svd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

import evaluate_reliability_weighted_soft_lfdr as ev
import evaluate_soft_lfdr_models_fixed as compare
import train_soft_lfdr_dag_deepsets as core


BASE_MODELS = ("knn_one_sided", "ridge", "mlp_base", "mlp_svd_profile", "gnn_svd_profile", "marginal")
EPS = 1e-6


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base-results", type=Path, default=Path("results/reliability_weighted_dualfdr_expanded_v2"))
    p.add_argument("--output-dir", type=Path, default=Path("results/stack_progressive_v1"))
    p.add_argument("--sparse-matrix", type=Path, default=Path("data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz"))
    p.add_argument("--dualfdr", type=Path, default=Path("data/z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz"))
    p.add_argument("--dualfdr-c", type=float, default=.5)
    p.add_argument("--legacy-root", type=Path, default=Path("results/recall_priority_lfdr_soft_3x10"))
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--folds", type=int, nargs="*", default=list(range(1, 11)))
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20260903)
    p.add_argument("--stratum-low", type=float, default=.05)
    p.add_argument("--stratum-high", type=float, default=.3)
    p.add_argument("--stage2-max-iter", type=int, default=15)
    # Annotation paths are retained for later-stage max-DAG-sim features.
    p.add_argument("--gaf", type=Path, default=Path("worm_go/CAEEL-mod.gaf.gz"))
    p.add_argument("--go-obo", type=Path, default=Path("worm_go/go-basic.obo"))
    p.add_argument("--wormpath-xls", type=Path, default=Path("wormpath/GeneSetsAtFourLevels_WBID.xls"))
    p.add_argument("--wormpath-levels", type=Path, default=Path("wormpath/CategoriesAtFourLevels.tsv"))
    p.add_argument("--wormcat-dir", type=Path, default=Path("wormcat"))
    return p.parse_args()


def logit(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, EPS, 1-EPS)
    return np.log(x)-np.log1p(-x)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return (1/(1+np.exp(-np.clip(x, -40, 40)))).astype(np.float32)


def row_rank01(x: np.ndarray) -> np.ndarray:
    order=np.argsort(x,axis=1,kind="stable")
    ranks=np.empty_like(order,dtype=np.float32)
    ranks[np.arange(len(x))[:,None],order]=np.arange(x.shape[1],dtype=np.float32)
    return ranks/max(x.shape[1]-1,1)


def load_inputs(args: argparse.Namespace):
    label_args=argparse.Namespace(sparse_matrix=args.sparse_matrix,dualfdr=args.dualfdr,dualfdr_c=args.dualfdr_c)
    conditions,readouts,y,tested,fdr=ev.build_dualfdr_labels(label_args)
    n,m=y.shape; scores={k:np.empty((n,m),np.float32) for k in BASE_MODELS}; fold_of=np.full(n,-1,np.int16)
    for fold in args.folds:
        z=np.load(args.base_results/f"repeat_{args.repeat}"/f"fold_{fold}"/"scores.npz")
        rows=z["test_rows"].astype(int);fold_of[rows]=fold
        for model in BASE_MODELS:scores[model][rows]=z[model]
    if np.any(fold_of<0):raise ValueError("OOF folds do not cover every condition row")
    rel=pd.read_csv(args.base_results/"condition_reliability.csv").sort_values("row")
    if not np.array_equal(rel.row.to_numpy(),np.arange(n)):raise ValueError("condition_reliability row mismatch")
    weight=rel.weight.to_numpy(float); strata=rel.stratum.to_numpy(str); lam=rel.lambda_hat.to_numpy(float)
    return conditions,readouts,y,tested,fdr,scores,fold_of,weight,strata,lam


def weighted_macro_ap(y: np.ndarray,s: np.ndarray,w: np.ndarray,rows: np.ndarray|None=None):
    if rows is None:rows=np.arange(len(y))
    ap=ev.row_metrics(y[rows],s[rows]).soft_ap.to_numpy(float); ww=w[rows]
    ok=np.isfinite(ap)&(ww>0)
    return float(np.sum(ap[ok]*ww[ok])/np.sum(ww[ok]))


def stage1_scores(y,scores,fold_of,w):
    knn=scores["knn_one_sided"]; mlp=scores["mlp_svd_profile"]; ridge=scores["ridge"]
    lk,lm,lr=logit(knn),logit(mlp),logit(ridge)
    out={}
    out["rank_avg_knn_mlp_svd"]=(.5*row_rank01(knn)+.5*row_rank01(mlp)).astype(np.float32)
    ksum=np.maximum(knn.sum(1,keepdims=True),EPS); msum=mlp.sum(1,keepdims=True)
    out["knn_shape_x_mlp_scale"]=np.clip((knn/ksum)*msum,0,1).astype(np.float32)
    geo=np.empty_like(knn); geo3=np.empty_like(knn); selected_geo={};selected_geo3={}
    grid3=[(a/10,b/10,1-(a+b)/10) for a in range(11) for b in range(11-a)]
    def select_fold(fold):
        tr=np.where(fold_of!=fold)[0];te=np.where(fold_of==fold)[0]
        vals=[]
        for a in (.3,.5,.7):
            cand=sigmoid(a*lk[tr]+(1-a)*lm[tr]);vals.append((weighted_macro_ap(y[tr],cand,w[tr]),a))
        _,ageo=max(vals,key=lambda q:q[0])
        vals=[]
        for a,b,c in grid3:
            cand=sigmoid(a*lk[tr]+b*lm[tr]+c*lr[tr])
            vals.append((weighted_macro_ap(y[tr],cand,w[tr]),a,b,c))
        _,a3,b3,c3=max(vals,key=lambda q:q[0])
        return int(fold),te,ageo,a3,b3,c3
    folds=sorted(np.unique(fold_of))
    with ThreadPoolExecutor(max_workers=min(5,len(folds))) as pool:
        chosen=list(pool.map(select_fold,folds))
    for fold,te,a,a3,b3,c3 in chosen:
        selected_geo[fold]=a;geo[te]=sigmoid(a*lk[te]+(1-a)*lm[te])
        selected_geo3[fold]=[a3,b3,c3]
        geo3[te]=sigmoid(a3*lk[te]+b3*lm[te]+c3*lr[te])
    out["geo_knn_mlp_svd"]=geo;out["geo3_knn_mlp_svd_ridge"]=geo3
    params={"rank_avg_knn_mlp_svd":{},"knn_shape_x_mlp_scale":{},
            "geo_knn_mlp_svd":selected_geo,"geo3_knn_mlp_svd_ridge":selected_geo3}
    return out,params


def metric_record(name,y,s,fdr,w,strata,oracle_rows,oracle_scores,nboot,rng,params):
    per=ev.row_metrics(y,s);ap=per.soft_ap.to_numpy(float);mass=y.sum(1);ok=np.isfinite(ap)&(w>0)
    point,lo,hi=ev.bootstrap_mean(ap,w,nboot,rng)
    high=(strata=="high")&(mass>=5);hp,hlo,hhi=ev.bootstrap_mean(np.where(high,ap,np.nan),None,nboot,rng)
    hard=(np.isfinite(fdr)&(fdr<.1)).astype(np.float32)
    rec={"candidate":name,"macro_soft_ap_lambda_weighted":point,"ci_low":lo,"ci_high":hi,
         "pooled_soft_ap":ev.pooled_soft_ap(y,s),"hard_ap_fdr_lt_0_1":ev.hard_ap(hard,s),
         "high_soft_ap":hp,"high_ci_low":hlo,"high_ci_high":hhi,
         "selected_parameters_by_fold":json.dumps(params,sort_keys=True)}
    if len(oracle_rows):
        model_ap=ev.row_metrics(y[oracle_rows],s[oracle_rows]).soft_ap.mean()
        oracle_ap=ev.row_metrics(y[oracle_rows],oracle_scores).soft_ap.mean()
        rec.update({"repeat_target_ap":model_ap,"oracle_ap":oracle_ap,"model_over_oracle":model_ap/oracle_ap})
    return rec,ap


def paired_macro_delta(ap_new,ap_old,w,nboot,rng):
    d=ap_new-ap_old;return ev.bootstrap_mean(d,w,nboot,rng)


def binned_condition_stats(y,s,bins=256):
    # Quantile bins give a fast condition-bootstrap approximation to pooled AP.
    edges=np.unique(np.quantile(s,np.linspace(0,1,bins+1)))
    if len(edges)<3:edges=np.linspace(float(s.min()),float(s.max())+EPS,bins+1)
    idx=np.searchsorted(edges[1:-1],s,side="right")
    mass=np.zeros((len(y),len(edges)-1),np.float64);count=np.zeros_like(mass)
    for i in range(len(y)):
        mass[i]=np.bincount(idx[i],weights=y[i],minlength=mass.shape[1]);count[i]=np.bincount(idx[i],minlength=mass.shape[1])
    return mass,count


def pooled_from_hist(mass,count,mult):
    mm=(mult@mass)[:,::-1];cc=(mult@count)[:,::-1]
    cm=np.cumsum(mm,1);cn=np.cumsum(cc,1)
    return np.sum((cm/np.maximum(cn,1))*mm,1)/np.maximum(cm[:,-1],EPS)


def paired_pooled_delta(y,new,old,nboot,rng):
    mn,cn=binned_condition_stats(y,new);mo,co=binned_condition_stats(y,old);n=len(y);draw=[]
    for start in range(0,nboot,50):
        q=min(50,nboot-start);mult=rng.multinomial(n,np.full(n,1/n),size=q).astype(np.float32)
        draw.extend((pooled_from_hist(mn,cn,mult)-pooled_from_hist(mo,co,mult)).tolist())
    point=ev.pooled_soft_ap(y,new)-ev.pooled_soft_ap(y,old);lo,hi=np.quantile(draw,[.025,.975])
    return float(point),float(lo),float(hi)


def replicate_oracle(conditions,y):
    groups=defaultdict(list)
    for i,g in enumerate(conditions):groups[g].append(i)
    rows=[];scores=[]
    for positions in groups.values():
        if len(positions)<2:continue
        for p in positions:
            rows.append(p);scores.append(y[[q for q in positions if q!=p]].mean(0))
    return np.asarray(rows,int),np.asarray(scores,np.float32)


FEATURE_NAMES={
    "F1":[f"logit_{m}" for m in BASE_MODELS],
    "F2":[f"logit_{m}" for m in BASE_MODELS]+["readout_marginal_logit","log1p_readout_train_mass",
          "log1p_knn_row_sum","max_train_dag_similarity"]+[f"readout_svd_{i+1}" for i in range(8)],
}
FEATURE_NAMES["F3"]=FEATURE_NAMES["F2"]+["knn_x_mlp_svd","knn_x_max_sim"]


def max_dag_similarity(query_rows,train_rows,conditions,gene_term,g2r,exclude_same):
    train_groups=sorted({conditions[i] for i in train_rows});query_groups=sorted({conditions[i] for i in query_rows})
    sim=(gene_term[[g2r[g] for g in query_groups]]@gene_term[[g2r[g] for g in train_groups]].T).toarray().astype(np.float32)
    if exclude_same:
        ti={g:i for i,g in enumerate(train_groups)}
        for qi,g in enumerate(query_groups):
            if g in ti:sim[qi,ti[g]]=-np.inf
    mx=np.maximum(np.max(sim,axis=1),0);lookup={g:mx[i] for i,g in enumerate(query_groups)}
    return np.asarray([lookup[conditions[i]] for i in query_rows],np.float32)


def make_context(train_rows,query_rows,y,base,conditions,gene_term,g2r,seed,train_query=False,readout_override=None):
    yt=y[train_rows]
    if readout_override is None:
        marginal=np.clip(yt.mean(0),EPS,1-EPS);readout_marg=logit(marginal).astype(np.float32)
        readout_mass=np.log1p(yt.sum(0)).astype(np.float32)
        _,_,vt=randomized_svd(yt,n_components=8,n_iter=3,random_state=seed)
        readout=np.column_stack((readout_marg,readout_mass,vt.T.astype(np.float32)))
    else:readout=readout_override
    rows=np.column_stack((np.log1p(np.maximum(base["knn_one_sided"][query_rows].sum(1),0)),
                          max_dag_similarity(query_rows,train_rows,conditions,gene_term,g2r,train_query))).astype(np.float32)
    row_pos=np.full(len(y),-1,int);row_pos[query_rows]=np.arange(len(query_rows))
    return {"readout":readout,"row":rows,"query_rows":np.asarray(query_rows),"row_pos":row_pos}


def sample_pairs(rows,y,row_weight,seed,negative_ratio=20):
    rng=np.random.default_rng(seed);rr=[];cc=[];corr=[]
    for row in rows:
        pos=np.flatnonzero(y[row]>0);zero=np.flatnonzero(y[row]<=0)
        if not len(pos) or row_weight[row]<=0:continue
        take=min(len(zero),negative_ratio*len(pos));neg=rng.choice(zero,take,replace=False) if take<len(zero) else zero
        rr.extend((np.full(len(pos),row,int),np.full(len(neg),row,int)));cc.extend((pos,neg))
        corr.extend((np.ones(len(pos),np.float32),np.full(len(neg),len(zero)/max(len(neg),1),np.float32)))
    rr=np.concatenate(rr);cc=np.concatenate(cc);corr=np.concatenate(corr)
    return rr,cc,(row_weight[rr]*corr).astype(np.float32)


def features_for_pairs(rr,cc,context,base,feature_set):
    x=np.column_stack([logit(base[m][rr,cc]) for m in BASE_MODELS]).astype(np.float32)
    if feature_set!="F1":
        rp=context["row_pos"][rr]
        row=context["row"][rp];x=np.column_stack((x,context["readout"][cc,:2],row,context["readout"][cc,2:]))
    if feature_set=="F3":x=np.column_stack((x,x[:,0]*x[:,3],x[:,0]*x[:,9]))
    return x.astype(np.float32,copy=False)


def fit_soft_logistic(x,yv,sw,C,seed,max_iter):
    scaler=StandardScaler().fit(x,sample_weight=sw);xs=scaler.transform(x).astype(np.float32)
    pos=yv>0;neg=yv<1
    xe=np.concatenate((xs[pos],xs[neg]));ye=np.concatenate((np.ones(pos.sum(),np.int8),np.zeros(neg.sum(),np.int8)))
    we=np.concatenate((sw[pos]*yv[pos],sw[neg]*(1-yv[neg]))).astype(np.float64);keep=we>0;xe=xe[keep];ye=ye[keep];we=we[keep]
    alpha=1.0/(C*max(float(we.sum()),1.0))
    model=SGDClassifier(loss="log_loss",penalty="l2",alpha=alpha,max_iter=max_iter,tol=1e-4,
                        average=True,random_state=seed,learning_rate="optimal").fit(xe,ye,sample_weight=we)
    return model,scaler


def predict_logistic(rows,context,base,feature_set,model,scaler,n_readouts):
    ans=np.empty((len(rows),n_readouts),np.float32);cols=np.arange(n_readouts)
    for i,row in enumerate(rows):
        rr=np.full(n_readouts,row,int);x=features_for_pairs(rr,cols,context,base,feature_set)
        ans[i]=model.predict_proba(scaler.transform(x))[:,1]
    return ans


def run_stage2(args,y,base,fold_of,w,conditions,readouts,gene_term,g2r):
    folds=sorted(np.unique(fold_of));outputs={f:np.empty_like(y) for f in ("F1","F2","F3")};chosen={f:{} for f in outputs};coeff=[]
    for oi,fold_raw in enumerate(folds):
        fold=int(fold_raw)
        outer=np.where(fold_of!=fold)[0];test=np.where(fold_of==fold)[0]
        val_fold=folds[(oi-1)%len(folds)];inner=np.where((fold_of!=fold)&(fold_of!=val_fold))[0];val=np.where(fold_of==val_fold)[0]
        ci_train=make_context(inner,inner,y,base,conditions,gene_term,g2r,args.seed+100*fold,True)
        ci_val=make_context(inner,val,y,base,conditions,gene_term,g2r,args.seed+100*fold,False,ci_train["readout"])
        rr,cc,sw=sample_pairs(inner,y,w,args.seed+fold);yv=y[rr,cc]
        co_train=make_context(outer,outer,y,base,conditions,gene_term,g2r,args.seed+1000+fold,True)
        co_test=make_context(outer,test,y,base,conditions,gene_term,g2r,args.seed+1000+fold,False,co_train["readout"])
        rr2,cc2,sw2=sample_pairs(outer,y,w,args.seed+1000+fold);yv2=y[rr2,cc2]
        for fs in ("F1","F2","F3"):
            xin=features_for_pairs(rr,cc,ci_train,base,fs);best=(-math.inf,None)
            for C in (.01,.1,1.0):
                model,scaler=fit_soft_logistic(xin,yv,sw,C,args.seed+fold,args.stage2_max_iter)
                pv=predict_logistic(val,ci_val,base,fs,model,scaler,len(readouts));score=weighted_macro_ap(y[val],pv,w[val])
                if score>best[0]:best=(score,C)
            C=best[1];chosen[fs][int(fold)]=C;xout=features_for_pairs(rr2,cc2,co_train,base,fs)
            model,scaler=fit_soft_logistic(xout,yv2,sw2,C,args.seed+1000+fold,args.stage2_max_iter)
            outputs[fs][test]=predict_logistic(test,co_test,base,fs,model,scaler,len(readouts))
            for name,value in zip(FEATURE_NAMES[fs],model.coef_[0]):coeff.append({"fold":fold,"feature_set":fs,"C":C,"feature":name,"coefficient_standardized":value})
            coeff.append({"fold":fold,"feature_set":fs,"C":C,"feature":"intercept","coefficient_standardized":model.intercept_[0]})
        print(json.dumps({"stage2_fold_done":int(fold),"selected_C":{fs:chosen[fs][int(fold)] for fs in chosen}}),flush=True)
    return outputs,chosen,pd.DataFrame(coeff)


def pr_curve(y,s):
    yy=y.ravel().astype(float);ss=s.ravel();sy=yy[np.argsort(-ss,kind="stable")]
    rec=np.cumsum(sy)/max(sy.sum(),EPS);pre=np.cumsum(sy)/np.arange(1,len(sy)+1)
    idx=np.unique(np.searchsorted(rec,np.linspace(0,1,1801),side="left").clip(0,len(rec)-1));keep=rec[idx]>0
    return np.r_[0,rec[idx][keep]],np.r_[1,pre[idx][keep]]


def plot_final(out,y,scores,strata,oracle_rows,oracle_scores,final_name):
    mpl.rcParams.update({"font.family":"sans-serif","font.size":8,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.3),constrained_layout=True)
    palette={"knn_one_sided":"#0072B2",final_name:"#D55E00","marginal":"#777777","oracle":"#009E73"}
    for ax,(title,sel) in zip(axes,(("A  All conditions",np.ones(len(y),bool)),("B  High reliability (r ≥ 0.3)",strata=="high"))):
        shown=[]
        for name in ("knn_one_sided",final_name,"marginal"):
            if name in shown:continue
            rr,pp=pr_curve(y[sel],scores[name][sel]);ax.plot(rr,pp,lw=1.55,color=palette[name],label=name);shown.append(name)
        osel=np.isin(oracle_rows,np.where(sel)[0]);rr,pp=pr_curve(y[oracle_rows[osel]],oracle_scores[osel]);ax.plot(rr,pp,lw=1.55,ls="--",color=palette["oracle"],label=f"oracle (replicates, n={osel.sum()})")
        ax.axhline(y[sel].mean(),color="#999999",ls=":",lw=.8,label=f"random {y[sel].mean():.4f}")
        ax.set(xlim=(0,1),ylim=(0,1),xlabel="Soft recall",ylabel="Soft precision",title=title);ax.grid(color="#DDDDDD",lw=.4,alpha=.5);ax.legend(frameon=False)
    fig.savefig(out/"pr_curves.pdf",bbox_inches="tight");fig.savefig(out/"pr_curves.png",dpi=350,bbox_inches="tight");plt.close(fig)


def skipped(path:Path,reason:str):
    pd.DataFrame([{"status":"skipped","reason":reason}]).to_csv(path,index=False)


def main():
    args=parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(args.seed)
    conditions,readouts,y,tested,fdr,base,fold_of,w,strata,lam=load_inputs(args)
    oracle_rows,oracle_scores=replicate_oracle(conditions,y)
    candidates,params=stage1_scores(y,base,fold_of,w)
    records=[];per_ap={}
    knn_rec,knn_ap=metric_record("knn_one_sided",y,base["knn_one_sided"],fdr,w,strata,oracle_rows,oracle_scores,args.bootstrap,rng,{})
    records.append(knn_rec);per_ap["knn_one_sided"]=knn_ap
    for name,s in candidates.items():
        rec,ap=metric_record(name,y,s,fdr,w,strata,oracle_rows,oracle_scores,args.bootstrap,rng,params[name]);records.append(rec);per_ap[name]=ap
    res=pd.DataFrame(records).sort_values("macro_soft_ap_lambda_weighted",ascending=False);res.to_csv(out/"stage1_results.csv",index=False)
    best=res[res.candidate!="knn_one_sided"].iloc[0].candidate;pair_rows=[]
    for name in candidates:
        dp,dlo,dhi=paired_macro_delta(per_ap[name],knn_ap,w,args.bootstrap,rng)
        pp,plo,phi=paired_pooled_delta(y,candidates[name],base["knn_one_sided"],args.bootstrap,rng)
        pair_rows.append({"stage":1,"candidate":name,"previous":"knn_one_sided","metric":"lambda_weighted_macro_soft_ap","diff":dp,"ci_low":dlo,"ci_high":dhi,
                          "pooled_diff":pp,"pooled_diff_ci_low":plo,"pooled_diff_ci_high":phi})
    pairs=pd.DataFrame(pair_rows);b=pairs[pairs.candidate==best].iloc[0]
    go1=bool(b["diff"]>0 and b["ci_low"]>0 and b["pooled_diff_ci_high"]>=0)
    reason1=("GO: 主指标配对 bootstrap CI 全部高于 0，且 pooled AP 未显著下降。" if go1 else
            "NO-GO: 最优一级融合未同时满足主指标显著提高和 pooled AP 不显著下降；按预注册止损规则不进入逻辑回归或 GBM。")
    stage2_res=None;best2=None;b2=None;go2=False;reason2="Stage 1 did not pass."
    if go1:
        genes=sorted(set(conditions).union(readouts));g2r={g:i for i,g in enumerate(genes)}
        assignments,_=core.build_dag_assignments(args,core.FixedConfig());gene_term,_=compare.annotation_matrix(genes,assignments)
        stage2_scores,stage2_params,coef=run_stage2(args,y,base,fold_of,w,conditions,readouts,gene_term,g2r)
        coef.to_csv(out/"stage2_coefficients.csv",index=False);r2=[];ap2={}
        for fs,s in stage2_scores.items():
            rec,ap=metric_record(fs,y,s,fdr,w,strata,oracle_rows,oracle_scores,args.bootstrap,rng,stage2_params[fs]);r2.append(rec);ap2[fs]=ap
        stage2_res=pd.DataFrame(r2).sort_values("macro_soft_ap_lambda_weighted",ascending=False);stage2_res.to_csv(out/"stage2_results.csv",index=False)
        best2=stage2_res.iloc[0].candidate
        for fs in stage2_scores:
            dp,dlo,dhi=paired_macro_delta(ap2[fs],per_ap[best],w,args.bootstrap,rng)
            pp,plo,phi=paired_pooled_delta(y,stage2_scores[fs],candidates[best],args.bootstrap,rng)
            pair_rows.append({"stage":2,"candidate":fs,"previous":best,"metric":"lambda_weighted_macro_soft_ap","diff":dp,"ci_low":dlo,"ci_high":dhi,
                              "pooled_diff":pp,"pooled_diff_ci_low":plo,"pooled_diff_ci_high":phi})
        pairs=pd.DataFrame(pair_rows);b2=pairs[(pairs.stage==2)&(pairs.candidate==best2)].iloc[0]
        go2=bool(b2["diff"]>0 and b2["ci_low"]>0 and b2["pooled_diff_ci_high"]>=0)
        reason2=("GO: 最优逻辑回归相对一级融合显著提高，且 pooled AP 未显著下降。" if go2 else
                 "NO-GO: 逻辑回归未同时满足主指标显著提高和 pooled AP 不显著下降；按规则跳过 GBM。")
    else:
        skipped(out/"stage2_results.csv",reason1)
        pd.DataFrame(columns=["fold","feature","coefficient_standardized","feature_set","C"]).to_csv(out/"stage2_coefficients.csv",index=False)
    pairs=pd.DataFrame(pair_rows);pairs.to_csv(out/"paired_vs_previous_stage.csv",index=False)
    if go2:
        skipped(out/"stage3_results.csv","PENDING: Stage 2 passed; GBM gate must run next.")
        final_name=best2;final_scores=stage2_scores[best2]
    elif go1:
        skipped(out/"stage3_results.csv",reason2);final_name=best;final_scores=candidates[best]
    else:
        skipped(out/"stage3_results.csv",reason1);final_name="knn_one_sided";final_scores=base["knn_one_sided"]
    np.save(out/"final_stack_scores.npy",final_scores.astype(np.float32))
    plot_scores={**base,**candidates};
    if go1:plot_scores.update(stage2_scores)
    plot_final(out,y,plot_scores,strata,oracle_rows,oracle_scores,final_name)
    lines=["# Progressive stacking go/no-go log","","## Stage 1","",f"Best fusion candidate: `{best}`.",
           f"Paired weighted macro ΔAP: {b['diff']:.6f} (95% CI {b['ci_low']:.6f}, {b['ci_high']:.6f}).",
           f"Paired pooled ΔAP: {b['pooled_diff']:.6f} (approximate 95% CI {b['pooled_diff_ci_low']:.6f}, {b['pooled_diff_ci_high']:.6f}).",
           f"Decision: **{'GO' if go1 else 'NO-GO'}**. {reason1}","","## Stage 2","",
           (f"Best feature set: `{best2}`. Paired ΔAP {b2['diff']:.6f} (95% CI {b2['ci_low']:.6f}, {b2['ci_high']:.6f}). Decision: **{'GO' if go2 else 'NO-GO'}**. {reason2}" if go1 else "Skipped."),
           "","## Final","",
           f"Selected output: `{final_name}`. `final_stack_scores.npy` contains this OOF matrix.",
           "No base learner was retrained in the progressive OOF comparison. Strict nested verification is pending until the final accepted stage is known.","",
           "Pooled bootstrap differences use 256 quantile-bin sufficient statistics; point estimates are exact."]
    (out/"go_nogo_log.md").write_text("\n".join(lines)+"\n")
    print(res[["candidate","macro_soft_ap_lambda_weighted","ci_low","ci_high","pooled_soft_ap","hard_ap_fdr_lt_0_1","high_soft_ap","model_over_oracle"]].to_string(index=False),flush=True)
    if stage2_res is not None:print(stage2_res[["candidate","macro_soft_ap_lambda_weighted","ci_low","ci_high","pooled_soft_ap","hard_ap_fdr_lt_0_1","high_soft_ap","model_over_oracle"]].to_string(index=False),flush=True)
    print(json.dumps({"stage1_best":best,"stage1_go":go1,"stage2_best":best2,"stage2_go":go2,"stage2_reason":reason2},ensure_ascii=False),flush=True)


if __name__=="__main__":main()
