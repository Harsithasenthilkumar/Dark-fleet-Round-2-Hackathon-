"""Per-fold LightGBM scores for the 25,000 unlabelled test-sea ships (teacher input for seq_pseudo.py).

    DF_DATA=/path/to/data python src/make_unlabelled_gbdt.py --work work --folds configs/folds.csv
"""
import argparse
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--work', default='work')
ap.add_argument('--folds', default='configs/folds.csv')
a = ap.parse_args()
D = os.environ.get('DF_DATA', 'data')
SEA = ['wind', 'wave', 'current', 'depth_med', 'shore_med', 'shore_min', 'slow_fishspd_shoreish']
tr = pd.read_parquet(f'{a.work}/feats_v2_train.parquet'); un = pd.read_parquet(f'{a.work}/feats_v2_unlabelled.parquet')
te = pd.read_parquet(f'{a.work}/feats_v2_test.parquet')
cols = [c for c in tr.columns if c not in SEA]
for c in ['vessel_type', 'pair_oth_type']:
    cats = sorted(set(tr[c].astype(str)) | set(un[c].astype(str)) | set(te[c].astype(str)))
    for d in (tr, un):
        d[c] = pd.Categorical(d[c].astype(str), categories=cats)
lab = pd.read_csv(f'{D}/train_labels.csv').set_index('ship_id').label.reindex(tr.index)
classes = sorted(lab.unique()); y = lab.map({c: i for i, c in enumerate(classes)}).values
fo = pd.read_csv(a.folds).set_index('ship_id').fold.reindex(tr.index).values
P = dict(n_estimators=500, learning_rate=0.04, num_leaves=31, min_child_samples=25, feature_fraction=0.7, bagging_fraction=0.8,
         bagging_freq=1, lambda_l2=1.0, class_weight='balanced', verbose=-1, n_jobs=-1)
UN = np.zeros((5, len(un), len(classes)), np.float32)
for k in range(5):
    idx = np.flatnonzero((fo >= 0) & (fo != k))
    UN[k] = lgb.LGBMClassifier(**P, random_state=k).fit(tr[cols].iloc[idx], y[idx]).predict_proba(un[cols])
    print('fold', k, flush=True)
np.savez(f'{a.work}/un_gbdt_folds.npz', ids=un.index.values.astype(str), probs=UN, classes=np.array(classes))
