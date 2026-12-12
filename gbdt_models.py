#!/usr/bin/env python
"""Dark Fleet: multi-seed LightGBM + CatBoost on the per-ship features (feats_v2_*.parquet).

    python gbdt_models.py --data /path/to/dark-fleet-data --folds folds.csv --feats . --out out_gbdt [--cat_gpu]

Same frozen folds as seq_model.py. fold == -1 is the untouched holdout.
Outputs: train_pred_lgb.npy, test_pred_lgb.npy, train_pred_cat.npy, test_pred_cat.npy, train_ids.txt, test_ids.txt, log.txt
"""
import argparse
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

SEA = ['wind', 'wave', 'current', 'depth_med', 'shore_med', 'shore_min', 'slow_fishspd_shoreish']
CATS = ['vessel_type', 'pair_oth_type']


def log(msg, path):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(path, 'a') as fh:
        fh.write(line + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--folds', required=True)
    ap.add_argument('--feats', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--cat_gpu', action='store_true')
    ap.add_argument('--lgb_trees', type=int, default=700)
    ap.add_argument('--cat_iters', type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lp = f'{a.out}/log.txt'

    tr = pd.read_parquet(f'{a.feats}/feats_v2_train.parquet')
    te = pd.read_parquet(f'{a.feats}/feats_v2_test.parquet')
    for c in CATS:
        cats = sorted(set(tr[c].astype(str)) | set(te[c].astype(str)))
        tr[c] = pd.Categorical(tr[c].astype(str), categories=cats)
        te[c] = pd.Categorical(te[c].astype(str), categories=cats)
    cols = [c for c in tr.columns if c not in SEA]
    labels = pd.read_csv(f'{a.data}/train_labels.csv').set_index('ship_id').label
    classes = sorted(labels.unique())
    y = labels.reindex(tr.index).map({c: i for i, c in enumerate(classes)})
    if y.isna().any():
        raise ValueError('feature rows without labels')
    y = y.to_numpy()
    fo = pd.read_csv(a.folds).set_index('ship_id').fold.reindex(tr.index)
    if fo.isna().any():
        raise ValueError('ships missing from folds file')
    fo = fo.to_numpy().astype(int)
    cv, ho = fo >= 0, np.flatnonzero(fo == -1)

    def run(name, fit_predict):
        trp = np.zeros((len(tr), len(classes)))
        tep = np.zeros((len(te), len(classes)))
        for k in range(5):
            a_, b_ = np.flatnonzero(cv & (fo != k)), np.flatnonzero(fo == k)
            pb, ph, pt = fit_predict(a_, [b_, ho, None], k)
            trp[b_] = pb
            trp[ho] += ph / 5
            tep += pt / 5
            log(f'{name} fold {k}: {f1_score(y[b_], pb.argmax(1), average="macro"):.4f}', lp)
        log(f'{name} CV {f1_score(y[cv], trp[cv].argmax(1), average="macro"):.4f}  holdout {f1_score(y[ho], trp[ho].argmax(1), average="macro"):.4f}', lp)
        np.save(f'{a.out}/train_pred_{name}.npy', trp)
        np.save(f'{a.out}/test_pred_{name}.npy', tep)

    P = dict(n_estimators=a.lgb_trees, learning_rate=0.03, num_leaves=31, min_child_samples=25, feature_fraction=0.7,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, class_weight='balanced', verbose=-1, n_jobs=-1)

    def lgb_fp(idx, outs, k):
        res = [0, 0, 0]
        for s in range(a.seeds):
            m = lgb.LGBMClassifier(**P, random_state=1000 * s + k).fit(tr[cols].iloc[idx], y[idx])
            for j, o in enumerate(outs):
                X = te[cols] if o is None else tr[cols].iloc[o]
                res[j] = res[j] + m.predict_proba(X) / a.seeds
        return res

    run('lgb', lgb_fp)

    from catboost import CatBoostClassifier
    cnt = np.bincount(y, minlength=len(classes))
    cw = list(cnt.sum() / (len(classes) * cnt))
    Xtr, Xte = tr[cols].copy(), te[cols].copy()
    for c in CATS:
        Xtr[c], Xte[c] = Xtr[c].astype(str), Xte[c].astype(str)

    def cat_fp(idx, outs, k):
        m = CatBoostClassifier(iterations=a.cat_iters, learning_rate=0.05, depth=7, loss_function='MultiClass',
                               class_weights=cw, random_seed=k, verbose=0, cat_features=CATS,
                               task_type='GPU' if a.cat_gpu else 'CPU')
        m.fit(Xtr.iloc[idx], y[idx])
        return [m.predict_proba(Xte if o is None else Xtr.iloc[o]) for o in outs]

    run('cat', cat_fp)
    np.savetxt(f'{a.out}/train_ids.txt', tr.index.to_numpy(), fmt='%s')
    np.savetxt(f'{a.out}/test_ids.txt', te.index.to_numpy(), fmt='%s')
    log('done', lp)


if __name__ == '__main__':
    main()
