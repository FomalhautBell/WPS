#!/usr/bin/env python3
"""Two-fold strict nested audit for the accepted stage-1 stack.

Audit folds 1/2 are never used in any base learner or stack-weight selection.
Within development folds 3..10, base OOF predictions are rebuilt by training on
the other seven folds; each base fit selects its hyperparameter on a held-out
fold inside its own training folds. Only KNN, Ridge and MLP-SVD are rebuilt,
because the accepted geo3 stack uses no other base learner.
"""
from __future__ import annotations
import argparse,json,math,os
from pathlib import Path
import numpy as np
import pandas as pd
import torch

import stack_progressive_go_nogo as st
import evaluate_reliability_weighted_soft_lfdr as ev
import evaluate_modular_lowrank_soft_lfdr as modular
import evaluate_soft_lfdr_models_fixed as compare
import train_soft_lfdr_dag_deepsets as core


def args():
    p=st.parse_args()
    p.device=os.environ.get("NESTED_DEVICE","cuda");p.base_result_dir=Path("results/soft_lfdr_four_models_fixed_v1")
    p.rebuild_embedding=False;p.seed=20260903
    return p


def main():
    a=args();out=a.output_dir/"nested_audit";out.mkdir(parents=True,exist_ok=True)
    conditions,readouts,y,tested,fdr,base,fold_of,oof_w,strata,lam=st.load_inputs(a);mass=y.sum(1)
    genes=sorted(set(conditions).union(readouts));g2r={g:i for i,g in enumerate(genes)}
    ea=argparse.Namespace(**vars(a));ea.output_dir=a.base_result_dir
    embedding,_=core.build_or_load_embedding(genes,ea,core.FixedConfig())
    assignments,_=core.build_dag_assignments(a,core.FixedConfig());gene_term,_=compare.annotation_matrix(genes,assignments)
    c_nodes=np.asarray([g2r[g] for g in conditions]);r_nodes=np.asarray([g2r[g] for g in readouts]);r_index={g:i for i,g in enumerate(readouts)}
    cfg=ev.ReliabilityConfig(mlp_max_epochs=60);torch.set_num_threads(min(32,torch.get_num_threads()))
    device=torch.device(a.device if a.device!="cuda" or torch.cuda.is_available() else "cpu")
    dev_folds=list(range(3,11));audit_folds=[1,2]

    def train_predict(train_folds,query_folds,tag):
        path=out/f"{tag}.npz"
        if path.exists():
            z=np.load(path);return z["query_rows"],{k:z[k] for k in ("knn","ridge","mlp")},json.loads(str(z["selected"]))
        train=np.where(np.isin(fold_of,train_folds))[0];query=np.where(np.isin(fold_of,query_folds))[0]
        val_fold=train_folds[-1];sub=np.where(np.isin(fold_of,train_folds[:-1]))[0];val=np.where(fold_of==val_fold)[0]
        ws,_=ev.reliability_weights(lam,sub,sub,1.0,mass[sub]);wv,_=ev.reliability_weights(lam,val,sub,1.0,mass[val])
        wt,_=ev.reliability_weights(lam,train,train,1.0,mass[train])
        sg=[conditions[i] for i in sub];vg=[conditions[i] for i in val];tg=[conditions[i] for i in train];qg=[conditions[i] for i in query]
        best=(-math.inf,None)
        for k in cfg.condition_neighbors:
            pred=compare.predict_knn(y[sub],sg,vg,gene_term,g2r,k);v=ev.weighted_validation(y[val],pred,wv)
            if v>best[0]:best=(v,k)
        k=best[1];knn=compare.predict_knn(y[train],tg,qg,gene_term,g2r,k)
        best=(-math.inf,None)
        for alpha in cfg.ridge_alphas:
            pred=ev.ridge_weighted(y[sub],embedding[c_nodes[sub]],embedding[c_nodes[val]],alpha,ws);v=ev.weighted_validation(y[val],pred,wv)
            if v>best[0]:best=(v,alpha)
        alpha=best[1];ridge=ev.ridge_weighted(y[train],embedding[c_nodes[train]],embedding[c_nodes[query]],alpha,wt)
        prof_sub,_=modular.fold_profile_embedding(y[sub],genes,readouts,g2r,embedding,cfg.readout_rank,core.stable_seed(a.seed,tag,"sub"))
        model,ctx,epoch,_=ev.train_mlp_weighted(y[sub],sub,prof_sub,c_nodes,r_nodes,conditions,ws,None,60,
            core.stable_seed(a.seed,tag,"select"),1.0,device,cfg,y_val=y[val],val_rows=val,val_weights=wv,self_enabled=False,readout_index=r_index)
        del model,ctx
        prof_train,_=modular.fold_profile_embedding(y[train],genes,readouts,g2r,embedding,cfg.readout_rank,core.stable_seed(a.seed,tag,"train"))
        model,ctx,_,_=ev.train_mlp_weighted(y[train],train,prof_train,c_nodes,r_nodes,conditions,wt,None,epoch,
            core.stable_seed(a.seed,tag,"refit"),1.0,device,cfg)
        mlp=ev.predict_mlp(model,ctx,prof_train,c_nodes,query,r_nodes,device);del model,ctx
        selected={"k":int(k),"alpha":float(alpha),"mlp_epoch":int(epoch),"inner_val_fold":int(val_fold)}
        np.savez_compressed(path,query_rows=query,knn=knn,ridge=ridge,mlp=mlp,selected=json.dumps(selected))
        print(json.dumps({"nested_task_done":tag,"selected":selected}),flush=True)
        return query,{"knn":knn,"ridge":ridge,"mlp":mlp},selected

    worker=os.environ.get("NESTED_TASK","")
    if worker:
        if worker=="audit":train_predict(dev_folds,audit_folds,"audit_folds_1_2")
        elif worker.startswith("oof_"):
            held=int(worker.split("_")[1]);train_predict([f for f in dev_folds if f!=held],[held],f"oof_fold_{held}")
        else:raise ValueError(f"Unknown NESTED_TASK={worker}")
        return
    nested={m:np.empty_like(y) for m in ("knn","ridge","mlp")};selections={}
    for held in dev_folds:
        tr=[f for f in dev_folds if f!=held];rows,pred,sel=train_predict(tr,[held],f"oof_fold_{held}");selections[f"oof_{held}"]=sel
        for m in nested:nested[m][rows]=pred[m]
    dev=np.where(np.isin(fold_of,dev_folds))[0];lk=st.logit(nested["knn"]);lm=st.logit(nested["mlp"]);lr=st.logit(nested["ridge"])
    best=(-math.inf,None)
    for ai in range(11):
        for bi in range(11-ai):
            aa,bb,cc=ai/10,bi/10,1-(ai+bi)/10;s=st.sigmoid(aa*lk[dev]+bb*lm[dev]+cc*lr[dev]);v=st.weighted_macro_ap(y[dev],s,oof_w[dev])
            if v>best[0]:best=(v,(aa,bb,cc))
    weights=best[1]
    audit=np.where(np.isin(fold_of,audit_folds))[0];rows,pred,sel=train_predict(dev_folds,audit_folds,"audit_folds_1_2");selections["audit"]=sel
    nested_score=st.sigmoid(weights[0]*st.logit(pred["knn"])+weights[1]*st.logit(pred["mlp"])+weights[2]*st.logit(pred["ridge"]))
    nonnested=np.load(a.output_dir/"final_stack_scores.npy")[audit]
    wa,_=ev.reliability_weights(lam,audit,dev,1.0,mass[audit])
    nested_ap=st.weighted_macro_ap(y[audit],nested_score,wa);nonnested_ap=st.weighted_macro_ap(y[audit],nonnested,wa);diff=nested_ap-nonnested_ap
    report={"audit_folds":audit_folds,"development_folds":dev_folds,"n_audit_conditions":len(audit),
            "strict_nested_stack_weights":{"knn":weights[0],"mlp_svd":weights[1],"ridge":weights[2]},
            "nested_weighted_macro_soft_ap":nested_ap,"non_nested_weighted_macro_soft_ap":nonnested_ap,
            "nested_minus_non_nested":diff,"absolute_difference_gt_0_01":abs(diff)>0.01,
            "action":"full_nested_required" if abs(diff)>0.01 else "retain_non_nested","base_selections":selections}
    (out/"nested_verification.json").write_text(json.dumps(report,indent=2)+"\n")
    np.save(out/"nested_audit_scores.npy",nested_score);print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":main()
