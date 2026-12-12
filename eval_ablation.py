"""Fixed exploratory ablations against text + WormPath. Run from repository root."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.cluster import KMeans
from sklearn.utils.extmath import randomized_svd

import eval_kernels as ek
import eval_protocol as ep
import eval_tree as et
import readout_modules as rm
from eval_pert_modules import loo_centroid
from eval_programs import icel_features
from eval_programs_flux import flux_features
from eval_stratum import load, TAU, library_folds
from icel_graph import gene_graph, heat_kernel
from laplacian_kernel import knn_graph, regularised_laplacian
from string_graph import load_graph

OUT = Path('results/eval_v2/eval_ablation_dualfdr')
SEED = 20261129


def kernels(g):
    go, text, _ = ek.build_kernels(g)
    wc, wp, _, _, combine = et.build_hier(list(g), None)
    path = combine(wp, .5)
    tw = (text + path) / 2
    extra = dict(GO=go, WormCat=combine(wc, .5),
                 Laplacian=regularised_laplacian(knn_graph(text, 10), 1000))
    idx = pd.Index(pd.read_csv('data/coexpr_genes.csv').wbgene).get_indexer(g)
    assert min(idx) >= 0
    for label, source in [('G', 'genemania41'), ('SPELL', 'compendium_median')]:
        x = np.load(f'data/coexpr_{source}.npy')
        extra[label] = ek.cosine_kernel(np.nan_to_num(x).astype(np.float32)[idx])
    for label, sets in [('met', icel_features(g)[2]), ('flux', flux_features(g)[1])]:
        extra[label] = ek.cosine_kernel(MultiLabelBinarizer().fit_transform(sets))
    _, ix, graph, _ = load_graph(g)
    extra['STRING'] = ek.cosine_kernel(graph[[ix[x] for x in g]].toarray().astype('f'))
    genes, adj = gene_graph()
    h = heat_kernel(adj, 5)
    d = np.sqrt(h.diagonal())
    pos = pd.Index(genes).get_indexer(g)
    extra['heat'] = np.pad(h / d[:, None] / d, (0, 1))[np.ix_(pos, pos)]
    for file in ('alliance_features_970', 'roux_day1_four_tissue_970',
                 'cao_tissue_expression_970', 'cengen_tissue_profile_970',
                 'ctrl_expression_427'):
        suffix = '.csv.gz' if file.startswith('ctrl') else '.csv'
        x = pd.read_csv('data/' + file + suffix, index_col=0).reindex(g)
        assert x.notna().any().any()
        extra[file.split('_')[0]] = rbf_kernel(((x-x.mean())/x.std()).fillna(0))
    models = dict(TW=tw, text=text, WormPath=path)
    for name, k in extra.items():
        models[name] = (tw + k) / 2
    for label, keys in [('joint', ['G','GO','met','flux']),
                        ('strength', ['STRING','alliance','cengen'])]:
        for key in keys:
            models['small_'+key] = tw + (extra[key]-tw)/(2*len(keys))
        for omit in [None] + keys:
            selected = [extra[k] for k in keys if k != omit]
            models[label if omit is None else label+'-'+omit] = (
                tw + sum((k-tw) / (2*len(keys)) for k in selected))
    assert all(np.isfinite(k).all() for k in models.values())
    return models


def normalize(w):
    s = w.sum(1, keepdims=True)
    return np.where(s > 0, w / np.maximum(s, 1e-12), 1/w.shape[1])


def overlap():
    """Compare the same dose alone and in the presence of the other sources."""
    rows = []
    for split in ('v2', 'library'):
        ap = pd.read_csv(OUT/f'{split}_ap.csv.gz')
        v = ap.groupby(['gene','i'])[ap.columns[5:]].mean().groupby(level=0).mean()
        for col in v:
            if '-' not in col:
                continue
            joint, source = col.split('-')
            alone = v['small_'+source]-v.TW
            conditional = v[joint]-v[col]
            rows.append([split, joint, source, alone.mean(), conditional.mean(),
                         *ep._cluster_boot((conditional-alone).values, np.arange(len(v)))])
    pd.DataFrame(rows, columns='split group source alone conditional difference lo hi'.split()).to_csv(
        OUT/'overlap.csv', index=False, float_format='%.8f')


def main():
    g, readouts, y, lib, _, _ = load(TAU)
    y = y.astype(float)
    n = y.sum(1)
    active = n >= TAU
    models = kernels(g)
    ug, inv = np.unique(g, return_inverse=True)
    prior = {'path': rm.membership_wormpath(ug, 3)[inv],
             'cat': rm.membership_wormcat(ug, 3)[inv]}
    read = rm.membership_wormpath(readouts, 3)
    print(y.shape, len(ug), active.sum(), read.sum(), flush=True)

    def score(task):
        r, f, tr, te, _ = task
        assert set(g[tr]).isdisjoint(g[te])
        yt = y[tr]
        mu = yt.mean(0)
        keep = n[te] >= 10
        targets = y[te[keep]]
        a = active[tr]
        logn = np.log1p(n[tr])
        df = dict(rep=r, fold=f, i=te, gene=g[te], calls=n[te])
        aps = {}

        def ap(name, p):
            aps[name] = [ek.fast_ap(t, s) for t, s in zip(targets, p+1e-6*mu)]

        for name, k in models.items():
            w = np.maximum(k[np.ix_(te, tr)], 0)**3
            z = normalize(w)
            df[name+'_gate'] = z @ a
            df[name+'_within'] = normalize(w[:, a]) @ logn[a]
            df[name+'_all'] = z @ logn
            ap(name, z[keep] @ yt)
            if name == 'G':
                gw = z[keep]
            if name == 'TW':
                base = z[keep]
        for name, weight in [('hard', a), ('soft', n[tr]/(n[tr]+TAU))]:
            ap(name, normalize(base*weight) @ yt)
        p = base @ yt
        ap('read_path', rm.module_blend(p, read, .25))
        u, s, vt = randomized_svd(yt-mu, 50, random_state=0)
        ap('lowrank', .75*p+.25*((p-mu)@vt.T@vt+mu))
        labels = KMeans(20, n_init=3, random_state=0).fit_predict(u*s)
        modules = {key: m[tr] for key, m in prior.items()}
        modules['data'] = np.eye(20)[labels]
        for key, m in modules.items():
            operator = loo_centroid(m, np.eye(len(tr)))
            weights = base @ operator
            if key == 'data':
                ap('G_module', (.75*gw+.25*gw@operator) @ yt)
            ap('module_'+key, (.75*base+.25*weights) @ yt)
        df = pd.DataFrame(df)
        return df, pd.concat([df.loc[keep, ['rep','fold','i','gene','calls']].reset_index(drop=True),
                              pd.DataFrame(aps)], axis=1)

    OUT.mkdir(parents=True, exist_ok=True)
    rows, strength = [], []
    for split in ['v2', 'library']:
        tasks = ep.outer_tasks(g, 3, 10, SEED)
        if split == 'library':
            tasks = [(0, j, np.where(~np.isin(lib, lib[t]) & ~np.isin(g, g[t]))[0], t, None)
                     for j, t in enumerate(library_folds(lib, 10, SEED))]
        with ThreadPoolExecutor(4) as pool:
            df, ap = [pd.concat(frames, ignore_index=True) for frames in zip(*pool.map(score, tasks))]
        for label, frame in [('strength', df), ('ap', ap)]:
            frame.to_csv(OUT/f'{split}_{label}.csv.gz', index=False, float_format='%.10g',
                         compression=dict(method='gzip', mtime=0))
        for r, b in df.groupby('rep'):
            assert sorted(b.i) == list(range(len(g)))
            a = b.calls >= TAU
            for name in models:
                strength.append([split,r,name,roc_auc_score(a,b[name+'_gate']),
                                 spearmanr(b.calls,b[name+'_all']).statistic,
                                 spearmanr(b.calls[a],b.loc[a,name+'_within']).statistic])
        for cutoff in (10, TAU):
            v = ap[ap.calls >= cutoff].groupby(['gene','i'])[ap.columns[5:]].mean().groupby(level=0).mean()
            for name in v:
                ref = name.split('-')[0] if '-' in name else 'TW'
                if name == 'G_module':
                    ref = 'G'
                diff = v[ref]-v[name] if '-' in name else v[name]-v[ref]
                rows.append([split,cutoff,len(v),name,v[name].mean(),ref,
                             *ep._cluster_boot(diff.values,np.arange(len(v)))])
        print(split, 'done', flush=True)
    pd.DataFrame(rows,columns='split min_calls genes model AP reference gain lo hi'.split()).to_csv(
        OUT/'summary.csv',index=False,float_format='%.8f')
    pd.DataFrame(strength,columns='split rep model auc rho_all rho_within'.split()).to_csv(
        OUT/'strength.csv',index=False,float_format='%.8f')


if __name__ == '__main__':
    main()
    overlap()
